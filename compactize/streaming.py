"""Run layers that do not fit on the device by copying them in just before they are used."""

from __future__ import annotations

from functools import partial

import torch

from .blocks import TensorBlock


class Streamer:
    """Hooks that bring each streamed layer to the device for its forward pass.

    While one layer computes, the next `prefetch` layers are already being copied,
    wrapping around so the first layer is on its way before the next token starts.
    """

    def __init__(self, layers, indices, device, prefetch: int = 1):
        self.device = torch.device(device)
        self.prefetch = prefetch
        self.peak_fetched = 0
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
            self.blocks[(position + step) % len(self.blocks)].fetch(self._stream)
        self.peak_fetched = max(self.peak_fetched, sum(b.fetched for b in self.blocks))
        self.blocks[position].activate()

    def _after(self, position, module, args, output):
        self.blocks[position].release()

    def reset(self) -> None:
        """Drop every device copy. An interrupt skips the hooks that would."""
        for block in self.blocks:
            block.release()

    def remove(self) -> None:
        """Detach the hooks; the layers stay in host memory."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.reset()
