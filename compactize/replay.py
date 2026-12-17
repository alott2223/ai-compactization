"""Record one decode step as a CUDA graph, then replay it for every later token.

One token of a decoder launches hundreds of small GPU operations, each with its own
Python overhead, and for many models that overhead rather than the GPU sets the speed.
A recording launches them all at once.

`transformers` stays in charge of generation (sampling, stopping, streaming); only the
model's forward for a single new token is swapped for the recording.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from contextlib import contextmanager

import torch
from transformers import StaticCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .experts import ExpertBank

# A step reads the whole cache it is shown, so show it at most about twice what is in
# use, and record again when that fills up.
FIRST_CAPACITY = 256
# transformers renamed this field too.
_OUTPUT_CACHE = (
    "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"
)


class ReplayError(Exception):
    """The decode step could not be recorded."""


def replayable(model) -> bool:
    """Whether one decode step of `model` can be recorded and give the same result."""
    text = model.config.get_text_config()
    sliding = getattr(text, "sliding_window", None) and getattr(text, "use_sliding_window", True)
    devices = {parameter.device.type for parameter in model.parameters()}
    return (
        getattr(model, "_can_compile_fullgraph", False)  # no data-dependent branches
        and devices == {"cuda"}
        and len({parameter.device for parameter in model.parameters()}) == 1
        and not sliding  # the replayed attention mask sees the whole history
        and all(kind == "full_attention" for kind in getattr(text, "layer_types", None) or ())
        # bitsandbytes reads data back to the host in 8-bit, which a recording cannot.
        and not any(type(module).__name__ == "Linear8bitLt" for module in model.modules())
        # Experts in host memory are fetched once the router has chosen them.
        and not any(isinstance(m, ExpertBank) and m.slots for m in model.modules())
    )


class Replayer:
    """Stands in for a model's forward while one sequence is generated."""

    def __init__(self, model, max_length: int):
        embeddings = model.get_input_embeddings().weight
        device, dtype = embeddings.device, embeddings.dtype
        self.cache = StaticCache(config=model.config, max_cache_len=max_length)
        self.capacity = max_length  # how much of the cache the step is shown
        self._max_length = max_length
        self._buffers = None  # each layer's full keys and values
        self._used = 0  # cache slots taken
        self.replays = 0
        self.forward = model.forward
        parameters = inspect.signature(self.forward).parameters
        # transformers renamed the argument; `generate` takes it under the same name.
        self.cache_argument = "cache" if "cache" in parameters else "past_key_values"
        self._token = torch.zeros((1, 1), dtype=torch.long, device=device)
        self._position = torch.zeros(1, dtype=torch.long, device=device)  # next cache slot
        self._mask = torch.full(
            (1, 1, 1, max_length), torch.finfo(dtype).min, dtype=dtype, device=device
        )
        self._logits = None
        self._graph = None
        self._checked = False
        self._failed = False

    def __call__(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        cache = kwargs.get("past_key_values", kwargs.get("cache"))
        single = input_ids is not None and input_ids.shape == (1, 1)
        if self._failed or not single or cache is not self.cache:
            return self.forward(*args, **kwargs)
        if self._logits is None:  # the first step runs normally, so lazy setup is done
            output = self.forward(*args, **kwargs)
            self._logits = torch.empty_like(output.logits[:, -1:])
            return output
        self._token.copy_(input_ids)
        if not self._checked:
            if not self._check():
                return self.forward(*args, **kwargs)
        else:
            self._fit(self._used)
            if self._graph is None:
                self._graph = self._record()
            self._graph.replay()
            self.replays += 1
        self._used += 1
        return CausalLMOutputWithPast(logits=self._logits, **{_OUTPUT_CACHE: self.cache})

    def _fit(self, used: int) -> None:
        """Show the step enough of the cache to hold one more token than `used`."""
        capacity = FIRST_CAPACITY
        while capacity <= used:
            capacity *= 2
        self._show(min(capacity, self._max_length))

    def _show(self, capacity: int) -> None:
        if capacity == self.capacity:
            return
        if self._buffers is None:
            self._buffers = [(layer.keys, layer.values) for layer in self.cache.layers]
        for layer, (keys, values) in zip(self.cache.layers, self._buffers, strict=True):
            layer.keys, layer.values = keys[:, :, :capacity], values[:, :, :capacity]
        self.capacity = capacity
        self._graph = None  # it was recorded with the old size

    def _check(self) -> bool:
        """Take one real step while forbidding anything that waits for the GPU.

        A recording cannot wait, and a failed recording leaves CUDA's random generator
        unusable, so a model that does has to be found out before recording.
        """
        self._used = int(self.cache.get_seq_length())
        self._position.fill_(self._used)
        self._mask[..., : self._used] = 0
        self._fit(self._used)
        mode = torch.cuda.get_sync_debug_mode()
        with warnings.catch_warnings():  # torch calls the mode a prototype: nothing to act on
            warnings.filterwarnings("ignore", message="Synchronization debug mode")
            torch.cuda.set_sync_debug_mode("error")
        try:
            self._step()
        except RuntimeError:
            for layer in self.cache.layers:  # some may already hold the new token
                layer.cumulative_length.fill_(self._used)
            self._show(self._max_length)  # the ordinary path wants all of it
            self._failed = True
            return False
        finally:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Synchronization debug mode")
                torch.cuda.set_sync_debug_mode(mode)
        self._checked = True
        return True

    def _record(self) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                self._step()
        except RuntimeError as error:  # the check missed something; CUDA cannot be trusted now
            raise ReplayError(
                "recording the decode step failed for this model; run it again with --no-replay"
            ) from error
        return graph

    def _step(self):
        self._mask.index_fill_(3, self._position, 0.0)
        output = self.forward(
            input_ids=self._token,
            attention_mask=self._mask[..., : self.capacity],
            position_ids=self._position[None],
            use_cache=True,
            logits_to_keep=1,
            **{self.cache_argument: self.cache},
        )
        self._logits.copy_(output.logits)
        self._position.add_(1)


@contextmanager
def replaying(model, max_length: int):
    """While active, one-token steps of `model` that use the yielded cache are replayed."""
    replayer = Replayer(model, max_length)
    previous = model.__dict__.get("forward")

    @functools.wraps(replayer.forward)  # `generate` inspects the signature
    def forward(*args, **kwargs):
        return replayer(*args, **kwargs)

    model.forward = forward
    try:
        yield replayer
    finally:
        if previous is None:
            del model.forward
        else:
            model.forward = previous
