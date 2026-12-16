"""Run layers that do not fit on the device by copying them in just before they are used."""

from __future__ import annotations

from collections import deque
from functools import partial

import torch

from .blocks import TensorBlock


class Streamer:
    """Hooks that bring each streamed layer to the device for its forward pass.

    While one layer computes, the next `prefetch` layers are already being copied,
    wrapping around so the first layer is on its way before the next token starts.
    The layers take turns in `prefetch + 1` device buffers, so memory use stays put.
    """

    def __init__(self, layers, indices, device, prefetch: int = 1):
        self.device = torch.device(device)
        self.prefetch = prefetch
        self.peak_fetched = 0
        self.buffers_allocated = 0
        # Free device buffers, each with the event at which its last reader is done.
        self._free: deque = deque()
        self.blocks: list[TensorBlock] = []
        self._handles = []
        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        for index in sorted(indices):
            self.add(layers[index])

    def add(self, layer: torch.nn.Module) -> None:
        """Offload `layer` to host memory and stream it from now on.

        Layers must be added in the order the model runs them.
        """
        position = len(self.blocks)
        self.blocks.append(TensorBlock(layer, self.device))
        self._handles.append(layer.register_forward_pre_hook(partial(self._before, position)))
        self._handles.append(
            layer.register_forward_hook(partial(self._after, position), always_call=True)
        )

    @property
    def host_bytes(self) -> int:
        return sum(block.nbytes for block in self.blocks)

    def _before(self, position, module, args):
        for step in range(self.prefetch + 1):
            self._fetch(self.blocks[(position + step) % len(self.blocks)])
        self.peak_fetched = max(self.peak_fetched, sum(b.fetched for b in self.blocks))
        self.blocks[position].activate()

    def _after(self, position, module, args, output):
        self._release(self.blocks[position])

    def _fetch(self, block):
        if block.fetched:
            return
        buffer, busy = self._free.popleft() if self._free else (None, None)
        if buffer is None or buffer.numel() < block.nbytes:
            largest = max(b.nbytes for b in self.blocks)
            buffer = torch.empty(largest, dtype=torch.uint8, device=self.device)
            self.buffers_allocated += 1
            busy = self._mark()  # the memory may be recycled: let queued work finish
        if busy is not None:
            self._stream.wait_event(busy)
        block.fetch(self._stream, into=buffer)

    def _release(self, block):
        buffer = block.release()
        if buffer is not None:
            self._free.append((buffer, self._mark()))

    def _mark(self):
        """An event that passes once the compute queued so far has run."""
        if self._stream is None:
            return None
        return torch.cuda.current_stream(self.device).record_event()

    def reset(self) -> None:
        """Take every layer off the device. An interrupt skips the hooks that would."""
        for block in self.blocks:
            self._release(block)

    def remove(self) -> None:
        """Detach the hooks; the layers stay in host memory."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.reset()
        if self._stream is not None:
            self._stream.synchronize()  # no copy may still be writing to the buffers
        self._free.clear()
