"""Turn prompts into text with a loaded model."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from transformers import TextStreamer

from .experts import reset_cache_stats
from .replay import replayable, replaying


class GenerationError(Exception):
    """The request does not fit what the model was loaded for."""


@dataclass(frozen=True)
class GenerationOptions:
    max_new_tokens: int = 256
    temperature: float = 0.0  # 0 is greedy decoding
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    prompt_lookup: int = 0  # draft tokens by matching text already seen
    min_new_tokens: int | None = None  # for benchmarks that need a fixed length
    replay: bool = True  # record the decode step and replay it where the model allows


@dataclass
class Result:
    texts: list[str]
    prompt_tokens: int
    new_tokens: int
    first_token_seconds: float
    seconds: float
    replayed: bool = False

    @property
    def tokens_per_second(self) -> float:
        """Decoding speed, leaving out the time to the first token."""
        remaining = self.seconds - self.first_token_seconds
        if self.new_tokens > 1 and remaining > 0:
            return (self.new_tokens - 1) / remaining
        return self.new_tokens / self.seconds if self.seconds else 0.0


def encode_conversations(tokenizer, conversations: list[list[dict]]):
    """Token ids for a batch of chats, ready for the reply."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
        )
    texts = [
        "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
        for messages in conversations
    ]
    return tokenizer(texts, return_tensors="pt", padding=True)


def encode(tokenizer, prompts: list[str], system: str | None = None, raw: bool = False):
    """Token ids for a batch of prompts, wrapped in the model's chat template."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if raw or not tokenizer.chat_template:
        return tokenizer(list(prompts), return_tensors="pt", padding=True)
    preamble = [{"role": "system", "content": system}] if system else []
    return encode_conversations(
        tokenizer, [[*preamble, {"role": "user", "content": p}] for p in prompts]
    )


class _TimedStreamer(TextStreamer):
    def __init__(self, tokenizer, on_text):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.on_text = on_text
        self.first_token_at = None

    def put(self, value):
        if not self.next_tokens_are_prompt and self.first_token_at is None:
            self.first_token_at = time.perf_counter()
        super().put(value)

    def on_finalized_text(self, text, stream_end=False):
        if text:
            self.on_text(text)


def _arguments(options: GenerationOptions) -> dict:
    arguments = {"max_new_tokens": options.max_new_tokens, "use_cache": True}
    if options.temperature > 0:
        arguments.update(do_sample=True, temperature=options.temperature)
        if options.top_p is not None:
            arguments["top_p"] = options.top_p
        if options.top_k is not None:
            arguments["top_k"] = options.top_k
    else:
        arguments.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    if options.repetition_penalty is not None:
        arguments["repetition_penalty"] = options.repetition_penalty
    if options.prompt_lookup:
        arguments["prompt_lookup_num_tokens"] = options.prompt_lookup
    if options.min_new_tokens:
        arguments["min_new_tokens"] = options.min_new_tokens
    return arguments


def generate(
    loaded,
    inputs,
    options: GenerationOptions,
    on_text: Callable[[str], None] | None = None,
    draft=None,
) -> Result:
    """Generate a reply for each row of `inputs`; `on_text` receives a single reply live."""
    batch, prompt_length = inputs["input_ids"].shape
    needed = prompt_length + options.max_new_tokens
    if batch * needed > loaded.context * loaded.batch_size:
        raise GenerationError(
            f"a {prompt_length}-token prompt plus {options.max_new_tokens} new tokens needs "
            f"{needed} tokens of context per prompt; raise --context (loaded for {loaded.context})"
        )
    if (draft or options.prompt_lookup) and batch > 1:
        raise GenerationError("--draft and --prompt-lookup work on one prompt at a time")

    tokenizer = loaded.tokenizer
    arguments = _arguments(options)
    arguments["pad_token_id"] = tokenizer.pad_token_id
    if draft:
        arguments["assistant_model"] = draft.model
        if draft.model.config.get_text_config().vocab_size != (
            loaded.model.config.get_text_config().vocab_size
        ):
            arguments.update(tokenizer=tokenizer, assistant_tokenizer=draft.tokenizer)
    streamer = None
    if batch == 1:
        streamer = _TimedStreamer(tokenizer, on_text or (lambda text: None))
    if options.seed is not None:
        torch.manual_seed(options.seed)

    if loaded.streamer:
        loaded.streamer.reset()
    reset_cache_stats(loaded.model)
    inputs = inputs.to(loaded.device)
    cuda = loaded.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(loaded.device)
    started = time.perf_counter()
    record = (
        options.replay
        and batch == 1
        and not draft
        and not options.prompt_lookup
        and loaded.streamer is None
        and replayable(loaded.model)
    )
    replayed = False
    with torch.inference_mode():
        if record:
            with replaying(loaded.model, needed) as replayer:
                output = loaded.model.generate(
                    **inputs,
                    **arguments,
                    streamer=streamer,
                    **{replayer.cache_argument: replayer.cache},
                    cache_implementation=None,
                    disable_compile=True,
                )
            replayed = replayer.replays > 0
        else:
            output = loaded.model.generate(**inputs, **arguments, streamer=streamer)
    if cuda:
        torch.cuda.synchronize(loaded.device)
    seconds = time.perf_counter() - started

    new = output[:, prompt_length:]
    count = new.shape[1] if batch == 1 else int((new != tokenizer.pad_token_id).sum())
    first = streamer.first_token_at - started if streamer and streamer.first_token_at else seconds
    texts = tokenizer.batch_decode(new, skip_special_tokens=True)
    return Result(texts, prompt_length, count, first, seconds, replayed)
