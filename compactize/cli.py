"""The `compactize` command."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

from . import __version__
from .memory import PRECISIONS, PlanError, format_size, parse_size, plan

COMMANDS = ("run", "chat", "estimate", "pack", "bench", "doctor")
_DTYPE_ALIASES = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}
_NAMES = {"none": "full", "8bit": "8-bit", "4bit": "4-bit"}


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _positive_number(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _size(text):
    try:
        return parse_size(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _dtype(text):
    return _DTYPE_ALIASES.get(text, text)


def _add_dtype(parser):
    parser.add_argument(
        "--dtype",
        type=_dtype,
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="compute dtype for everything that is not quantized",
    )


def _add_load_options(parser, quantization=True):
    group = parser.add_argument_group("memory")
    if quantization:
        group.add_argument(
            "--quantization",
            choices=("auto", "4bit", "8bit", "none"),
            default="auto",
            help="auto is 4-bit, the fastest; none and 8bit keep more quality",
        )
    _add_dtype(group)
    group.add_argument(
        "--stream",
        choices=("auto", "always", "never"),
        default="auto",
        help="keep layers in system RAM and copy them in as needed",
    )
    group.add_argument(
        "--max-gpu-memory", type=_size, metavar="SIZE", help="cap GPU use, for example 16GB"
    )
    group.add_argument("--context", type=_positive, help="tokens of KV cache to leave room for")
    group.add_argument("--prefetch", type=_positive, default=1, help="streamed layers copied ahead")
    group.add_argument("--device", default="auto", help="cuda, cuda:1 or cpu")
    experts = parser.add_argument_group("mixture-of-experts models")
    experts.add_argument(
        "--target-speed",
        type=_positive_number,
        metavar="TOKENS",
        help="use the least GPU memory that is still expected to write this many tokens a second",
    )
    experts.add_argument(
        "--expert-cache",
        type=_positive,
        metavar="N",
        help="experts each layer keeps on the GPU when the rest stay in RAM (default: twice "
        "the number a token uses)",
    )
    experts.add_argument(
        "--bandwidth",
        type=float,
        metavar="GB/S",
        help="host to GPU copy speed to plan with (default: measured)",
    )


def _add_generation_options(parser):
    group = parser.add_argument_group("generation")
    group.add_argument("--max-new-tokens", type=_positive, default=256)
    group.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    group.add_argument("--top-p", type=float)
    group.add_argument("--top-k", type=_positive)
    group.add_argument("--repetition-penalty", type=float)
    group.add_argument("--seed", type=int)
    group.add_argument("--system", help="system prompt")
    group.add_argument("--raw", action="store_true", help="skip the chat template")
    group.add_argument(
        "--draft",
        metavar="MODEL",
        help="small model that guesses ahead; big speed-up for streamed models",
    )
    group.add_argument(
        "--prompt-lookup",
        type=_positive,
        default=0,
        metavar="N",
        help="guess N tokens from text already seen (summaries, edits)",
    )

    group.add_argument(
        "--no-replay", action="store_true", help="do not record and replay the decode step"
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="compactize", description="Run language models that are bigger than your GPU."
    )
    parser.add_argument("--version", action="version", version=f"compactize {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    model_help = "Hugging Face model ID, local model directory or packed directory"

    run = commands.add_parser("run", help="answer a prompt (the default command)")
    run.add_argument("model", help=model_help)
    run.add_argument("prompt", nargs="?", help='the prompt, or "-" to read standard input')
    run.add_argument("--prompts-file", help="answer every non-empty line, in batches")
    run.add_argument("--batch-size", type=_positive, default=8)
    run.add_argument("--quiet", action="store_true", help="print only the reply")
    _add_load_options(run)
    _add_generation_options(run)

    chat = commands.add_parser("chat", help="talk to a model")
    chat.add_argument("model", help=model_help)
    chat.add_argument("--quiet", action="store_true")
    _add_load_options(chat)
    _add_generation_options(chat)

    estimate = commands.add_parser(
        "estimate", help="what a model needs, without downloading its weights"
    )
    estimate.add_argument("model", help=model_help)
    estimate.add_argument("--context", type=_positive, default=4096)
    estimate.add_argument("--batch-size", type=_positive, default=1)
    estimate.add_argument(
        "--gpu-memory",
        type=_size,
        metavar="SIZE",
        help="plan for this much (default: what is free)",
    )
    estimate.add_argument(
        "--bandwidth",
        type=float,
        metavar="GB/S",
        help="host to GPU copy speed (default: measured, or 18 without a GPU)",
    )
    estimate.add_argument("--expert-cache", type=_positive, metavar="N")
    estimate.add_argument(
        "--target-speed",
        type=_positive_number,
        metavar="TOKENS",
        help="for models with experts: the least GPU memory that is still this fast",
    )
    _add_dtype(estimate)

    packing = commands.add_parser(
        "pack", help="quantize once and save, so later loads skip the work"
    )
    packing.add_argument("model", help=model_help)
    packing.add_argument("output", help="directory to create")
    packing.add_argument("--quantization", choices=("4bit", "8bit"), default="4bit")
    packing.add_argument("--device", default="auto")
    packing.add_argument("--quiet", action="store_true")
    _add_dtype(packing)

    bench = commands.add_parser("bench", help="measure load time, memory and speed")
    bench.add_argument("model", help=model_help)
    bench.add_argument(
        "--quantization", nargs="+", choices=("4bit", "8bit", "none"), default=["4bit", "8bit"]
    )
    bench.add_argument("--prompt", default="Explain how a transformer language model works.")
    bench.add_argument("--max-new-tokens", type=_positive, default=64)
    bench.add_argument("--json", action="store_true", help="machine-readable results")
    _add_load_options(bench, quantization=False)

    commands.add_parser("doctor", help="check GPU, libraries and copy speed")
    return parser


def normalize(argv):
    """Let `compactize MODEL PROMPT` keep meaning `compactize run MODEL PROMPT`."""
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version"):
        return ["run", *argv]
    return argv


class _Status:
    """Progress and statistics on stderr, so stdout carries only the reply."""

    def __init__(self, quiet):
        self.quiet = quiet
        self.live = sys.stderr.isatty()
        self.dirty = False

    def __call__(self, message):
        if self.quiet:
            return
        if message.startswith("loaded layer"):
            if self.live:
                print(f"\r{message}", end="", file=sys.stderr, flush=True)
                self.dirty = True
            return
        if self.dirty:
            print(file=sys.stderr)
            self.dirty = False
        print(message, file=sys.stderr, flush=True)


def _write(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def _quiet_libraries(quiet):
    """Progress bars belong on a terminal, not in a pipe or a log."""
    if sys.stderr.isatty() and not quiet:
        return
    try:
        import huggingface_hub.utils
        from transformers.utils import logging as transformers_logging
    except ImportError:
        return
    huggingface_hub.utils.disable_progress_bars()
    transformers_logging.disable_progress_bar()
    if quiet:
        transformers_logging.set_verbosity_error()


def _load_options(args, context, batch_size=1, quantization=None):
    from .loader import LoadOptions

    return LoadOptions(
        quantization=quantization or args.quantization,
        dtype=args.dtype,
        stream=args.stream,
        max_gpu_memory=args.max_gpu_memory,
        context=context,
        batch_size=batch_size,
        prefetch=args.prefetch,
        device=args.device,
        expert_slots=args.expert_cache,
        target_speed=args.target_speed,
        bandwidth=args.bandwidth,
    )


def _generation_options(args):
    from .generate import GenerationOptions

    return GenerationOptions(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        prompt_lookup=args.prompt_lookup,
        replay=not args.no_replay,
    )


def _tokenizer_and_limit(reference):
    """The tokenizer and the model's longest context, without touching the weights."""
    from transformers import AutoTokenizer

    from .loader import resolve_model
    from .skeleton import load_config

    directory = resolve_model(reference, weights=False)
    config = load_config(directory).get_text_config()
    limit = getattr(config, "max_position_embeddings", None) or 1 << 20
    return AutoTokenizer.from_pretrained(directory, trust_remote_code=False), limit


def _load_models(args, context, batch_size, status):
    """The draft model (if any) is loaded first, so the plan for the big one counts it."""
    from .loader import LoadOptions, load

    draft = None
    if args.draft:
        status(f"draft model {args.draft}:")
        draft = load(
            args.draft,
            LoadOptions(
                context=context,
                device=args.device,
                stream="never",
                max_gpu_memory=args.max_gpu_memory,
            ),
            status,
        )
        status(f"main model {args.model}:")
    options = _load_options(args, context, batch_size)
    if draft and options.max_gpu_memory:  # the cap covers both models
        left = max(1, options.max_gpu_memory - draft.plan.device_bytes)
        options = replace(options, max_gpu_memory=left)
    loaded = load(args.model, options, status)
    status(f"loaded in {loaded.load_seconds:.1f} s")
    if draft and not loaded.plan.streams:
        status(
            "note: --draft only speeds up streamed models; this one runs entirely on the "
            "GPU, so expect it to be slower"
        )
    return loaded, draft


def _report(result, status, loaded=None):
    status(
        f"[{result.new_tokens} tokens in {result.seconds:.1f} s, "
        f"{result.tokens_per_second:.1f} tok/s, first after {result.first_token_seconds:.2f} s]"
    )
    if loaded:
        from .experts import cache_report

        cache = cache_report(loaded.model)
        if cache:
            status(cache)


def _read_prompts(args):
    if args.prompts_file:
        if args.prompt is not None:
            raise ValueError("give either a prompt or --prompts-file, not both")
        with open(args.prompts_file, encoding="utf-8") as handle:
            prompts = [line.strip() for line in handle if line.strip()]
    elif args.prompt == "-" or (args.prompt is None and not sys.stdin.isatty()):
        prompts = [sys.stdin.read().strip()]
    else:
        prompts = [args.prompt] if args.prompt is not None else []
    if not any(prompts):
        raise ValueError("no prompt given")
    return prompts


def _run(args):
    from .generate import encode, generate

    prompts = _read_prompts(args)
    status = _Status(args.quiet)
    tokenizer, limit = _tokenizer_and_limit(args.model)
    size = min(args.batch_size, len(prompts)) if args.prompts_file else 1
    batches = [prompts[i : i + size] for i in range(0, len(prompts), size)]
    encoded = [encode(tokenizer, batch, args.system, args.raw) for batch in batches]

    needed = max(e["input_ids"].shape[1] for e in encoded) + args.max_new_tokens
    context = args.context or min(limit, -(-needed // 256) * 256)
    if needed > context:
        raise ValueError(f"this needs {needed} tokens of context, but only {context} is available")

    loaded, draft = _load_models(args, context, size, status)
    options = _generation_options(args)
    for batch, inputs in zip(batches, encoded, strict=True):
        if args.prompts_file:
            result = generate(loaded, inputs, options, draft=draft)
            for prompt, text in zip(batch, result.texts, strict=True):
                _write(f"=== {prompt}\n{text}\n")
        else:
            result = generate(loaded, inputs, options, on_text=_write, draft=draft)
            _write("\n")
        _report(result, status, loaded)
    return 0


def _chat(args):
    from .generate import GenerationError, encode_conversations, generate

    status = _Status(args.quiet)
    _, limit = _tokenizer_and_limit(args.model)
    context = min(limit, args.context or 4096)
    loaded, draft = _load_models(args, context, 1, status)
    options = _generation_options(args)
    preamble = [{"role": "system", "content": args.system}] if args.system else []
    history = list(preamble)
    status("type a message, /reset to start over, /exit to leave")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line == "/exit":
            break
        if line == "/reset":
            history = list(preamble)
            status("history cleared")
            continue
        if not line:
            continue
        history.append({"role": "user", "content": line})
        inputs = encode_conversations(loaded.tokenizer, [history])
        # Forget the oldest exchange until the next reply has room.
        while (
            inputs["input_ids"].shape[1] + args.max_new_tokens > context
            and len(history) > len(preamble) + 1
        ):
            del history[len(preamble) : len(preamble) + 2]
            status("(dropped the oldest exchange to stay within --context)")
            inputs = encode_conversations(loaded.tokenizer, [history])
        try:
            result = generate(loaded, inputs, options, on_text=_write, draft=draft)
        except KeyboardInterrupt:
            history.pop()
            _write("\n")
            continue
        except GenerationError as error:
            history.pop()
            print(f"error: {error}", file=sys.stderr)
            continue
        _write("\n")
        _report(result, status, loaded)
        history.append({"role": "assistant", "content": result.texts[0]})
    return 0


def _estimate(args):
    import torch

    from .loader import DTYPES, device_budget, resolve_device, resolve_model, usable
    from .skeleton import build_skeleton, describe
    from .system import available_ram

    ram = available_ram()

    dtype = DTYPES["bf16" if args.dtype == "auto" else args.dtype]
    if args.gpu_memory:
        budget = usable(args.gpu_memory)
    elif torch.cuda.is_available():
        budget = device_budget(resolve_device("auto"))
    else:
        raise ValueError("no GPU here: say what to plan for with --gpu-memory 24GB")

    shape = describe(build_skeleton(resolve_model(args.model, weights=False), dtype))
    parameters = sum(
        group.other
        + sum(numel for numel, _ in group.linear)
        + (group.experts.count * sum(n for n, _ in group.experts.matrices) if group.experts else 0)
        for group in (shape.fixed, *shape.layers)
    )
    has_experts = any(layer.experts for layer in shape.layers)
    bandwidth = args.bandwidth
    if not bandwidth and torch.cuda.is_available():
        from .doctor import copy_speed

        bandwidth = copy_speed()
    bandwidth = bandwidth or 18.0
    print(
        f"{args.model}: {parameters / 1e9:.2f}B parameters, {len(shape.layers)} layers\n"
        f"planning for {format_size(budget)} of usable GPU memory, "
        f"{args.context} tokens of context, batch {args.batch_size}\n"
    )
    header = ("precision", "weights", "KV cache", "on GPU", "layers", "RAM", "speed limit")
    rows = [header]
    for precision in PRECISIONS:
        try:
            chosen = plan(
                shape,
                budget,
                precision,
                context=args.context,
                batch=args.batch_size,
                dtype_bytes=dtype.itemsize,
                expert_slots=args.expert_cache,
                target_speed=args.target_speed,
                bandwidth=bandwidth * 1e9,
            )
        except PlanError:
            total = shape.fixed.bytes(precision, dtype.itemsize) + sum(
                layer.bytes(precision, dtype.itemsize) for layer in shape.layers
            )
            rows.append((_NAMES[precision], format_size(total), "-", "does not fit", "", "", ""))
            continue
        if chosen.expert_offload or chosen.streams:
            if chosen.expert_offload:
                layers = f"experts of {len(chosen.expert_offload)}/{len(chosen.layer_bytes)} in RAM"
            else:
                layers = f"{len(chosen.streamed)}/{len(chosen.layer_bytes)} streamed"
            speed = f"{chosen.speed(bandwidth * 1e9):.1f} tok/s"
            host = format_size(chosen.host_bytes)
            if ram and chosen.host_bytes > ram:
                host, speed = f"{host}: not enough RAM", "-"
        else:
            layers, speed, host = "all on GPU", "GPU speed", "-"
        rows.append(
            (
                _NAMES[precision],
                format_size(chosen.weight_bytes),
                format_size(chosen.kv_bytes),
                format_size(chosen.device_bytes),
                layers,
                host,
                speed,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )
    if has_experts:
        print(
            "\nExperts in RAM: only the experts a token picks are copied, so the speed shown is "
            "a floor; experts that are still cached on the GPU from the last token are free."
        )
    if ram:
        print(f"\nRAM free on this machine: {format_size(ram)}")
    return 0


def _pack(args):
    from .pack import pack

    directory = pack(
        args.model, args.output, args.quantization, args.dtype, args.device, _Status(args.quiet)
    )
    size = sum(f.stat().st_size for f in directory.iterdir() if f.is_file())
    print(f"packed to {directory} ({format_size(size)})")
    return 0


def _bench(args):
    from .bench import format_table, run_benchmark

    rows = run_benchmark(
        args.model,
        [_load_options(args, args.context or 2048, quantization=q) for q in args.quantization],
        args.prompt,
        args.max_new_tokens,
        _Status(False),
    )
    if args.json:
        import json

        print(json.dumps(rows, indent=2))
    else:
        print(format_table(rows))
    return 0 if any("error" not in row for row in rows) else 1


def _doctor(args):
    from .doctor import diagnose

    return diagnose(print)


def main(argv=None):
    argv = normalize(list(sys.argv[1:] if argv is None else argv))
    args = build_parser().parse_args(argv)

    # Imported here so `--help` works before torch is installed.
    handlers = {
        "run": _run,
        "chat": _chat,
        "estimate": _estimate,
        "pack": _pack,
        "bench": _bench,
        "doctor": _doctor,
    }
    try:
        _quiet_libraries(getattr(args, "quiet", False))
        return handlers[args.command](args)
    except KeyboardInterrupt:
        return 130
    except ImportError as error:
        print(
            f"error: missing dependency ({error}); run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    except Exception as error:
        if os.environ.get("COMPACTIZE_DEBUG"):
            raise
        message = str(error).strip() or type(error).__name__
        if type(error).__name__ == "OutOfMemoryError":
            message = "out of GPU memory; lower --max-gpu-memory or --context, or add --stream auto"
        print(f"error: {message}", file=sys.stderr)
        return 1
