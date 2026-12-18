"""Load a causal language model so that it fits the device, streaming layers if it must."""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)
from transformers.pytorch_utils import Conv1D

from .checkpoint import Checkpoint, read_manifest
from .experts import ExpertBank, find_experts
from .memory import (
    GIB,
    PRECISIONS,
    ModelShape,
    Plan,
    PlanError,
    auto_plan,
    format_size,
    plan,
)
from .skeleton import LINEAR_TYPES, build_skeleton, describe, find_layers
from .streaming import Streamer
from .system import available_ram

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# Left free on the GPU for activations, the CUDA context and other programs. When the
# others grow, Windows pages GPU memory to RAM without saying so, so leave more there.
DEVICE_RESERVE = 1 * GIB
WINDOWS_DEVICE_RESERVE = 2 * GIB

_METADATA_FILES = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"]


class LoadError(Exception):
    """The model cannot be loaded as asked."""


@dataclass(frozen=True)
class LoadOptions:
    quantization: str = "auto"  # auto, none, 8bit or 4bit
    dtype: str = "auto"  # auto, bf16, fp16 or fp32
    stream: str = "auto"  # auto, always or never
    max_gpu_memory: int | None = None
    context: int = 4096  # tokens of KV cache to leave room for
    batch_size: int = 1
    prefetch: int = 1
    device: str = "auto"
    expert_slots: int | None = None  # experts cached on the device, per offloaded layer
    target_speed: float | None = None  # tokens per second to stay above, with the least memory
    bandwidth: float | None = None  # host to device GB/s; measured when not given


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: object
    plan: Plan
    device: torch.device
    dtype: torch.dtype
    load_seconds: float
    context: int  # tokens of KV cache the plan left room for, per prompt
    batch_size: int
    streamer: Streamer | None = None

    def close(self) -> None:
        if self.streamer:
            self.streamer.remove()
        self.model = self.streamer = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def resolve_model(reference: str, weights: bool = True) -> Path:
    """A local directory for `reference`, downloading from the Hub if needed."""
    path = Path(reference)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    patterns = _METADATA_FILES + (["*.safetensors"] if weights else [])
    # A progress bar is worth it for gigabytes of weights, not for a few JSON files.
    bars = {} if weights else {"tqdm_class": _silent_bar()}
    try:
        directory = snapshot_download(
            reference,
            allow_patterns=patterns,
            # Some repos ship the same weights twice.
            ignore_patterns=["consolidated*", "original/*"],
            **bars,
        )
        return Path(directory)
    except Exception as error:  # network, auth, unknown repo: all end the same way
        raise LoadError(f"cannot fetch {reference!r}: {error}") from error


def _silent_bar():
    from huggingface_hub.utils import tqdm

    class SilentBar(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "disable": True})

    return SilentBar


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    return torch.device("cuda:0") if device == torch.device("cuda") else device


def compute_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested != "auto":
        return DTYPES[requested]
    if device.type == "cpu":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def usable(capacity: int) -> int:
    """What the planner may fill of `capacity` bytes of GPU memory."""
    reserve = WINDOWS_DEVICE_RESERVE if sys.platform == "win32" else DEVICE_RESERVE
    return capacity - min(reserve, capacity // 8)


def device_budget(device: torch.device, limit: int | None = None) -> int:
    """Bytes the planner may fill."""
    if device.type != "cuda":
        return limit or int((available_ram() or 8 * GIB) * 0.8)
    free, total = torch.cuda.mem_get_info(device)
    cap = min(free, limit) if limit else free
    # Never let the process take more than was free (or than asked): on Windows the excess
    # would silently go to RAM, many times slower. The fraction covers the whole process,
    # so add what it already holds.
    held = torch.cuda.memory_reserved(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, (cap + held) / total), device)
    return usable(cap)


def make_plan(
    shape: ModelShape,
    budget: int,
    precision: str,
    options: LoadOptions,
    dtype: torch.dtype,
    device: torch.device,
    bandwidth: float | None = None,
) -> Plan:
    settings = {
        "context": options.context,
        "batch": options.batch_size,
        "dtype_bytes": dtype.itemsize,
        "prefetch": options.prefetch,
        "allow_stream": options.stream != "never",
        "force_stream": options.stream == "always",
        "expert_slots": options.expert_slots,
        "target_speed": options.target_speed,
        "bandwidth": bandwidth,
    }
    if precision == "auto":
        if device.type != "cpu":
            return auto_plan(shape, budget, **settings)
        precision = "none"  # bitsandbytes is a GPU feature first
    return plan(shape, budget, precision, **settings)


def choose_placement(
    shape: ModelShape,
    budgets: list[int],
    precision: str,
    options: LoadOptions,
    dtype: torch.dtype,
    device: torch.device,
    bandwidth: float | None = None,
) -> tuple[Plan, bool]:
    """A plan, and whether it spreads the layers over every GPU.

    Spreading wins when it avoids streaming or keeps more precision than one GPU can.
    Streaming itself always uses the first device.
    """
    single = failure = None
    try:
        single = make_plan(shape, budgets[0], precision, options, dtype, device, bandwidth)
    except PlanError as error:
        failure = error
    if len(budgets) > 1 and options.stream != "always":
        whole = replace(options, stream="never")
        try:
            spread = make_plan(shape, sum(budgets), precision, whole, dtype, device, bandwidth)
        except PlanError:
            pass
        else:
            better = (
                single is None
                or single.streams
                or (PRECISIONS.index(spread.precision) < PRECISIONS.index(single.precision))
            )
            if better:
                return spread, True
    if single is None:
        raise failure
    return single, False


def load(
    reference: str,
    options: LoadOptions = LoadOptions(),
    status: Callable[[str], None] = lambda message: None,
) -> LoadedModel:
    started = time.perf_counter()
    device = resolve_device(options.device)
    metadata = resolve_model(reference, weights=False)
    manifest = read_manifest(metadata)

    precision, dtype = options.quantization, compute_dtype(device, options.dtype)
    if manifest:
        if precision not in ("auto", manifest["quantization"]):
            raise LoadError(
                f"this model is already packed as {manifest['quantization']}; "
                "drop --quantization or pack it again from the original"
            )
        precision, dtype = manifest["quantization"], DTYPES[manifest["dtype"]]

    skeleton = build_skeleton(metadata, dtype)
    has_experts = bool(find_experts(skeleton))
    budgets = [device_budget(device, options.max_gpu_memory)]
    spreading = device.type == "cuda" and options.device == "auto" and not options.max_gpu_memory
    if spreading and not has_experts:  # experts are packed layer by layer, on one device
        budgets += [
            device_budget(torch.device(f"cuda:{index}"))
            for index in range(1, torch.cuda.device_count())
        ]
    bandwidth = _link_speed(options, device) if has_experts else None
    chosen, spread = choose_placement(
        describe(skeleton), budgets, precision, options, dtype, device, bandwidth
    )
    layerwise = chosen.streams or has_experts
    if layerwise and device.type == "cuda" and chosen.precision != "none":
        _require_bitsandbytes()
    if layerwise and device.type != "cuda" and chosen.precision != "none":
        raise LoadError("quantized weights need a CUDA GPU when layers or experts are packed")

    streamer = None
    if layerwise:
        ram = available_ram()
        if ram and chosen.host_bytes > ram:
            raise PlanError(
                f"does not fit: streaming needs {format_size(chosen.host_bytes)} of system RAM, "
                f"only {format_size(ram)} is free"
            )
        status(describe_plan(chosen))
        directory = resolve_model(reference)
        model, streamer = _load_layerwise(
            skeleton, directory, chosen, device, dtype, bool(manifest), status
        )
    else:
        status(describe_plan(chosen))
        device_map = "auto" if spread else {"": device}
        model = _load_whole(reference, chosen, device_map, dtype, bool(manifest))

    tokenizer = AutoTokenizer.from_pretrained(metadata, trust_remote_code=False)
    if device.type == "cuda":  # quantizing leaves freed blocks behind: hand them back
        torch.cuda.empty_cache()
    seconds = time.perf_counter() - started
    return LoadedModel(
        model,
        tokenizer,
        chosen,
        device,
        dtype,
        seconds,
        options.context,
        options.batch_size,
        streamer,
    )


def _link_speed(options: LoadOptions, device: torch.device) -> float | None:
    """Bytes per second from host memory to the device, if that matters and can be known."""
    if options.bandwidth:
        return options.bandwidth * 1e9
    if device.type != "cuda":
        return None
    from .doctor import copy_speed

    return copy_speed(device) * 1e9


def describe_plan(chosen: Plan) -> str:
    precision = {"none": "full precision", "8bit": "8-bit", "4bit": "4-bit"}[chosen.precision]
    total = len(chosen.layer_bytes)
    if chosen.expert_offload:
        return (
            f"{precision}, the experts of {len(chosen.expert_offload)} of {total} layers in RAM "
            f"with {chosen.expert_slots} cached on the device each "
            f"({format_size(chosen.device_bytes)} device, {format_size(chosen.host_bytes)} RAM)"
        )
    if not chosen.streams:
        return (
            f"{precision}, all {total} layers on the device "
            f"({format_size(chosen.device_bytes)} with KV cache)"
        )
    return (
        f"{precision}, {len(chosen.resident)} of {total} layers on the device and "
        f"{len(chosen.streamed)} streamed from RAM "
        f"({format_size(chosen.device_bytes)} device, {format_size(chosen.host_bytes)} RAM)"
    )


def _require_bitsandbytes():
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as error:
        raise LoadError("quantization needs bitsandbytes: pip install bitsandbytes") from error


def quantization_config(precision: str, dtype: torch.dtype) -> BitsAndBytesConfig:
    if precision == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def _load_whole(reference, chosen, device_map, dtype, packed):
    kwargs = {
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
        "device_map": device_map,
    }
    if chosen.precision != "none" and not packed:
        _require_bitsandbytes()
        kwargs["quantization_config"] = quantization_config(chosen.precision, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            reference, attn_implementation="sdpa", **kwargs
        )
    except ValueError as error:
        if "attention" not in str(error).lower() and "sdpa" not in str(error).lower():
            raise
        model = AutoModelForCausalLM.from_pretrained(reference, **kwargs)
    return model.eval()


def _load_layerwise(model, directory, chosen, device, dtype, packed, status):
    """Fill a skeleton one layer at a time, offloading streamed layers as they are built."""
    _, layers = find_layers(model)
    streamer = Streamer(layers, (), device, chosen.prefetch)
    streamed = set(chosen.streamed)
    experts = (frozenset(chosen.expert_offload), chosen.expert_slots)

    def place(index, name, layer):
        if index in streamed:
            streamer.add(layer)
        status(f"loaded layer {index + 1}/{len(layers)}")

    fill_model(model, directory, chosen.precision, device, dtype, packed, place, experts)

    model.eval().requires_grad_(False)
    if (directory / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(directory)
    return model, streamer if streamer.blocks else None


def fill_model(
    model, directory, precision, device, dtype, packed, on_layer, experts=(frozenset(), 0)
):
    """Give a skeleton its weights, quantized as asked, one layer at a time.

    `on_layer(index, name, layer)` runs as soon as a layer is complete, so it can be
    moved out of the way before the next one needs the memory. `experts` is the layers
    whose experts stay in host memory, and how many each caches on the device.
    """
    checkpoint = Checkpoint(directory)
    layers_name, layers = find_layers(model)
    output = model.get_output_embeddings()
    if precision != "none":
        _swap_in_quantized_linears(model, precision, dtype, keep=output)
    _swap_in_expert_banks(model, layers_name, precision, dtype, *experts)
    filler = _Filler(checkpoint, model.base_model_prefix, device, dtype, packed)

    # Everything outside the layers stays on the device.
    for name, module in list(model.named_modules()):
        if name != layers_name and not name.startswith(f"{layers_name}."):
            filler.fill(name, module)
    if model.config.get_text_config().tie_word_embeddings and output.weight.is_meta:
        embeddings = model.get_input_embeddings().weight
        output.weight = embeddings
        filler.missing = [n for n in filler.missing if model.get_parameter(n) is not embeddings]

    for index, layer in enumerate(layers):
        prefix = f"{layers_name}.{index}"
        for name, module in list(layer.named_modules(prefix=prefix)):
            filler.fill(name, module)
        filler.check()
        on_layer(index, prefix, layer)
    filler.check()
    checkpoint.close()


def _swap_in_expert_banks(model, layers_name, precision, dtype, offloaded, slots):
    """Replace each experts module with a bank that packs it, and only unpacks what is used."""
    for name, module in find_experts(model):
        layer = name.removeprefix(f"{layers_name}.").split(".")[0]
        keep = slots if layer.isdigit() and int(layer) in offloaded else None
        bank = ExpertBank.like(module, precision, dtype, slots=keep)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, bank)


def _swap_in_quantized_linears(model, precision, dtype, keep):
    import bitsandbytes as bnb

    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if child is keep or not isinstance(child, LINEAR_TYPES):
                continue
            transposed = isinstance(child, Conv1D)
            if transposed:
                inputs, outputs = child.weight.shape
            else:
                outputs, inputs = child.weight.shape
            bias = child.bias is not None
            if precision == "4bit":
                replacement = bnb.nn.Linear4bit(
                    inputs,
                    outputs,
                    bias=bias,
                    compute_dtype=dtype,
                    compress_statistics=True,
                    quant_type="nf4",
                    device="meta",
                )
            else:
                replacement = bnb.nn.Linear8bitLt(
                    inputs,
                    outputs,
                    bias=bias,
                    has_fp16_weights=False,
                    threshold=6.0,
                    device="meta",
                )
            replacement.compactize_transposed = transposed
            setattr(parent, name, replacement)


class _Filler:
    """Replaces a module's meta tensors with real ones from the checkpoint."""

    def __init__(self, checkpoint, prefix, device, dtype, packed):
        self.checkpoint = checkpoint
        self.prefix = prefix
        self.device = device
        self.dtype = dtype
        self.packed = packed
        self.missing: list[str] = []
        self._statistics: dict[str, list[str]] = {}
        if packed:  # 4-bit statistics are stored under "<weight key>.<name>"
            for key in checkpoint.names():
                stem, found, _ = key.partition(".weight.")
                if found:
                    self._statistics.setdefault(f"{stem}.weight", []).append(key)

    def check(self) -> None:
        if self.missing:
            shown = ", ".join(self.missing[:5])
            more = f" and {len(self.missing) - 5} more" if len(self.missing) > 5 else ""
            raise LoadError(f"the checkpoint has no weights for: {shown}{more}")

    def _read(self, key):
        value = self.checkpoint.get(key)
        dtype = self.dtype if value.is_floating_point() else value.dtype
        return value.to(self.device, dtype=dtype, copy=True)

    def _fill_bank(self, name, bank) -> None:
        read = _expert_reader(self.checkpoint, name, self.prefix)
        bank.allocate(self.device)
        for number in range(bank.num_experts):
            gate_up, down = (tensor.to(self.device, self.dtype) for tensor in read(number))
            bank.set_expert(number, gate_up, down)

    def fill(self, name, module) -> None:
        if isinstance(module, ExpertBank):
            self._fill_bank(name, module)
            return
        for leaf, parameter in list(module._parameters.items()):
            if parameter is None or not parameter.is_meta:
                continue
            full = f"{name}.{leaf}" if name else leaf
            key = self.checkpoint.resolve(full, self.prefix)
            if key is None:
                self.missing.append(full)
            elif leaf == "weight" and hasattr(module, "compactize_transposed"):
                self._fill_quantized(module, key)
            else:
                value = self._read(key)
                if value.shape != parameter.shape:
                    raise LoadError(
                        f"{full} is {tuple(value.shape)} in the checkpoint, "
                        f"expected {tuple(parameter.shape)}"
                    )
                module._parameters[leaf] = nn.Parameter(value, requires_grad=False)
        for leaf, buffer in list(module._buffers.items()):
            if buffer is None:
                continue
            if not buffer.is_meta:
                module._buffers[leaf] = buffer.to(self.device)
                continue
            full = f"{name}.{leaf}" if name else leaf
            key = self.checkpoint.resolve(full, self.prefix)
            if key is None:
                self.missing.append(full)
            else:
                module._buffers[leaf] = self._read(key)

    def _fill_quantized(self, module, key) -> None:
        import bitsandbytes as bnb

        four_bit = isinstance(module, bnb.nn.Linear4bit)
        if self.packed and four_bit:
            module.weight = bnb.nn.Params4bit.from_prequantized(
                data=self.checkpoint.get(key),
                quantized_stats={k: self.checkpoint.get(k) for k in self._statistics[key]},
                requires_grad=False,
                device=self.device,
                module=module,
            )
            return
        if self.packed:
            data = self.checkpoint.get(key).to(self.device, copy=True)
            scales = self.checkpoint.get(f"{key.removesuffix('weight')}SCB")
            module.weight = bnb.nn.Int8Params(
                data,
                requires_grad=False,
                has_fp16_weights=False,
                CB=data,
                SCB=scales.to(self.device, copy=True),
            )
            module.init_8bit_state()
            return
        weight = self.checkpoint.get(key).to(self.dtype)
        if module.compactize_transposed:
            weight = weight.t()
        weight = weight.contiguous()
        # Moving a fresh parameter to the device is what quantizes it.
        if four_bit:
            module.weight = bnb.nn.Params4bit(
                weight,
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
                module=module,
            ).to(self.device)
        else:
            module.weight = bnb.nn.Int8Params(
                weight, requires_grad=False, has_fp16_weights=False
            ).to(self.device)
            module.init_8bit_state()


# How checkpoints name an expert's three matrices: gate, up, down.
_EXPERT_NAMES = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))


def _stacked_keys(checkpoint, path, prefix):
    """The checkpoint's two stacked tensors (gate and up joined, down), if it has them."""
    beside = path.rsplit(".", 1)[0]
    for place, names, suffix in (
        (path, ("gate_up_proj", "down_proj"), ""),
        (beside, ("input_linear", "output_linear"), ".weight"),  # granite
    ):
        keys = [checkpoint.resolve(f"{place}.{name}{suffix}", prefix) for name in names]
        if all(keys):
            return keys
    return None


def _expert_reader(checkpoint, path, prefix):
    """A function from an expert's number to its (gate and up joined, down) weights.

    Checkpoints store experts one by one, as transformers' own loader expects, or already
    stacked as `gate_up_proj` and `down_proj`.
    """
    stacked = _stacked_keys(checkpoint, path, prefix)
    if stacked:
        held = {}

        def read_stacked(number):
            for key in stacked:
                held.setdefault(key, checkpoint.get(key))
            return held[stacked[0]][number], held[stacked[1]][number]

        return read_stacked

    for gate, up, down in _EXPERT_NAMES:
        first = checkpoint.resolve(f"{path}.0.{gate}.weight", prefix)
        if first is None:
            continue
        stem = first.removesuffix(f".0.{gate}.weight")

        def read(number, stem=stem, gate=gate, up=up, down=down):
            def weight(name):
                return checkpoint.get(f"{stem}.{number}.{name}.weight")

            return torch.cat([weight(gate), weight(up)], dim=0), weight(down)

        return read
    raise LoadError(f"the checkpoint has no experts for {path}")
