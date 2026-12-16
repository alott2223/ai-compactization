"""Keep every tensor of a module in one host buffer and copy it to the device on demand."""

from __future__ import annotations

import torch

# Keeps every tensor's offset valid for its dtype and friendly to CUDA kernels.
_ALIGNMENT = 256


def tensor_refs(module: torch.nn.Module):
    """Yield (owner, attribute) for every tensor a module needs in order to run.

    Besides parameters and buffers this covers the statistics bitsandbytes keeps
    outside them: the quant state of 4-bit weights and the scales of 8-bit ones.
    """
    for child in module.modules():
        for parameter in child._parameters.values():
            if parameter is None:
                continue
            yield parameter, "data"
            state = getattr(parameter, "quant_state", None)
            if state is None:
                continue
            for name in ("absmax", "code", "offset"):
                if getattr(state, name, None) is not None:
                    yield state, name
            if getattr(state, "state2", None) is not None:
                yield state.state2, "absmax"
                yield state.state2, "code"
        for name, buffer in child._buffers.items():
            if buffer is not None:
                yield child, name
        state = getattr(child, "state", None)
        if type(state).__name__ == "MatmulLtState":  # bitsandbytes Linear8bitLt
            for name in ("CB", "SCB"):
                if isinstance(getattr(state, name, None), torch.Tensor):
                    yield state, name


class TensorBlock:
    """One module's tensors, packed so that a single copy moves all of them.

    At rest the module points at views of the host buffer. `fetch` starts a copy
    to the device, `activate` points the module at that copy, and `release` points
    it back and drops the copy. Weights never change, so nothing is copied back.
    """

    def __init__(self, module: torch.nn.Module, device, pin: bool | None = None):
        self.device = torch.device(device)
        pin = self.device.type == "cuda" if pin is None else pin

        refs = list({(id(o), a): (o, a) for o, a in tensor_refs(module)}.values())
        tensors = [getattr(owner, name).detach() for owner, name in refs]

        layout, sources, slots = [], [], {}
        self._refs = []
        size = 0
        for (owner, name), tensor in zip(refs, tensors, strict=True):
            # Two names for one tensor (8-bit weights have several) share one slot.
            key = (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tensor.shape,
                tensor.stride(),
                tensor.dtype,
            )
            if key not in slots:
                slots[key] = len(layout)
                nbytes = tensor.numel() * tensor.element_size()
                layout.append((size, nbytes, tensor.dtype, tensor.shape))
                sources.append(tensor)
                size += -(-nbytes // _ALIGNMENT) * _ALIGNMENT
            self._refs.append((owner, name, slots[key]))

        self._layout = layout
        self.nbytes = size
        self.host = _host_buffer(size, pin)
        for view, source in zip(self._views(self.host), sources, strict=True):
            view.copy_(source)
        self._pending = None
        self._bind(self.host)

    def _views(self, buffer):
        return [
            buffer[offset : offset + nbytes].view(dtype).view(shape)
            for offset, nbytes, dtype, shape in self._layout
        ]

    def _bind(self, buffer):
        views = self._views(buffer)
        for owner, name, slot in self._refs:
            setattr(owner, name, views[slot])

    @property
    def fetched(self) -> bool:
        return self._pending is not None

    def fetch(self, stream=None, into: torch.Tensor | None = None) -> None:
        """Start copying to the device; on `stream` the copy runs beside compute.

        `into` is a device buffer to reuse, at least `nbytes` long; without one a
        buffer is allocated. The caller must know that nothing still reads it.
        """
        if self._pending is not None:
            return
        if into is None:
            into = torch.empty(self.nbytes, dtype=torch.uint8, device=self.device)
        if stream is None:
            into[: self.nbytes].copy_(self.host)
            self._pending = (into, None)
            return
        with torch.cuda.stream(stream):
            into[: self.nbytes].copy_(self.host, non_blocking=True)
            self._pending = (into, stream.record_event())

    def activate(self) -> None:
        self.fetch()
        buffer, event = self._pending
        if event is not None:
            torch.cuda.current_stream(self.device).wait_event(event)
        self._bind(buffer)

    def release(self) -> torch.Tensor | None:
        """Point back at the host copy; returns the device buffer that held the layer."""
        self._bind(self.host)
        pending, self._pending = self._pending, None
        return pending[0] if pending else None


def _host_buffer(size: int, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(size, dtype=torch.uint8, pin_memory=True)
        except RuntimeError:  # the OS refused to lock more pages; copies are just slower
            pass
    return torch.empty(size, dtype=torch.uint8)
