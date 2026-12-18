"""Mixture-of-experts layers that decode only the experts a token picks.

A token uses a few of a layer's many experts, so the others never need to be on the
device, or even decoded. A bank keeps every expert of one layer packed (4-bit, 8-bit or
as they are) in a single table, one row per expert. Decoding gathers the rows that were
picked. When the table does not fit on the device it stays in host memory, and the
device keeps a cache of the experts used most recently.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

#: The 16 values bitsandbytes' NF4 rounds to, so the packing here is the same as theirs.
NF4_TABLE = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
BLOCK = 64  # values that share one NF4 scale
_ALIGNMENT = 16  # of every stored array inside a row
# Decoding every pick of a step at once costs memory in proportion to the picks.
_BATCH_BYTES = 512 * 1024**2
_DECAY_EVERY = 64  # per expert: a layer's usage counts halve after this many requests each


@cache
def _table(device: torch.device) -> torch.Tensor:
    """The NF4 values on `device`. Made once: a recording cannot copy from the host."""
    return torch.tensor(NF4_TABLE, device=device)


class UnsupportedExperts(Exception):
    """The experts are laid out in a way a bank cannot reproduce."""


# -- how one expert's matrix is packed ------------------------------------------------


class _Raw:
    def __init__(self, dtype):
        self.dtype = dtype

    def parts(self, shape):
        return [(self.dtype, tuple(shape))]

    def encode(self, weights):
        return [weights.to(self.dtype)]

    def decode(self, parts, shape, dtype):
        return parts[0].to(dtype)


class _Int8:
    """One byte per value and a scale per row."""

    def parts(self, shape):
        return [(torch.int8, tuple(shape)), (torch.float16, (shape[0],))]

    def encode(self, weights):
        rows = weights.reshape(weights.shape[0], weights.shape[1], -1).float()
        scale = (rows.abs().amax(-1) / 127).half()
        divisor = torch.where(scale == 0, torch.ones_like(scale), scale).float()
        quantized = (rows / divisor[..., None]).round().clamp(-127, 127).to(torch.int8)
        return [quantized.reshape(weights.shape), scale]

    def decode(self, parts, shape, dtype):
        values, scale = parts
        wide = values.reshape(values.shape[0], shape[0], -1).to(dtype)
        return (wide * scale.to(dtype)[..., None]).reshape(values.shape[0], *shape)


class _NF4:
    """Four bits per value and a scale per 64 values, as bitsandbytes lays them out."""

    def parts(self, shape):
        count = math.prod(shape)
        if count % BLOCK:
            raise UnsupportedExperts(f"4-bit needs matrices of a multiple of {BLOCK} values")
        return [(torch.uint8, (count // 2,)), (torch.float16, (count // BLOCK,))]

    def encode(self, weights):
        experts = weights.shape[0]
        blocks = weights.reshape(experts, -1, BLOCK).float()
        scale = blocks.abs().amax(-1).half()
        divisor = torch.where(scale == 0, torch.ones_like(scale), scale).float()
        table = _table(weights.device)
        edges = (table[1:] + table[:-1]) / 2
        codes = torch.bucketize((blocks / divisor[..., None]).clamp(-1, 1), edges).to(torch.uint8)
        codes = codes.reshape(experts, -1)
        return [(codes[:, 0::2] << 4) | codes[:, 1::2], scale]

    def decode(self, parts, shape, dtype):
        packed, scale = parts
        count = packed.shape[0]
        if packed.is_cuda:
            decoded = _decode_with_bitsandbytes(packed, scale, count, shape, dtype)
            if decoded is not None:
                return decoded
        codes = torch.stack((packed >> 4, packed & 15), dim=-1).reshape(count, -1, BLOCK)
        table = _table(packed.device)
        values = table[codes.long()] * scale.float()[..., None]
        return values.to(dtype).reshape(count, *shape)


def _decode_with_bitsandbytes(packed, scale, count, shape, dtype):
    """bitsandbytes' own kernel, which is several times faster than plain torch."""
    try:
        from bitsandbytes.functional import QuantState, dequantize_4bit
    except ImportError:
        return None
    state = QuantState(
        absmax=scale.float().reshape(-1).contiguous(),
        shape=torch.Size((count, *shape)),
        code=_table(packed.device),
        blocksize=BLOCK,
        quant_type="nf4",
        dtype=dtype,
    )
    return dequantize_4bit(packed.reshape(-1, 1).contiguous(), state)


def codec_for(precision: str, dtype: torch.dtype = torch.bfloat16):
    if precision == "4bit":
        return _NF4()
    if precision == "8bit":
        return _Int8()
    if precision == "none":
        return _Raw(dtype)
    raise ValueError(f"unknown precision: {precision}")


# -- finding experts in a model -------------------------------------------------------


def is_experts(module) -> bool:
    """transformers' fused experts: two 3D weights and a call of (hidden, index, weights)."""
    parameters = module._parameters
    up, down = parameters.get("gate_up_proj"), parameters.get("down_proj")
    return (
        up is not None
        and down is not None
        and up.ndim == 3
        and down.ndim == 3
        and getattr(module, "num_experts", None) == up.shape[0]
    )


def find_experts(model) -> list[tuple[str, nn.Module]]:
    """Every experts module of `model` that a bank can stand in for."""
    found = []
    for name, module in model.named_modules():
        if is_experts(module) and _standard_layout(module):
            found.append((name, module))
    return found


def _standard_layout(module) -> bool:
    return (
        set(module._parameters) == {"gate_up_proj", "down_proj"}
        and getattr(module, "has_gate", True)
        and not getattr(module, "has_bias", False)
        and not getattr(module, "is_transposed", False)
        and getattr(module, "is_concatenated", True)
        and not getattr(module, "has_post_expert_norm", False)
        and callable(getattr(module, "act_fn", None))
    )


# -- the bank -------------------------------------------------------------------------


def _align(size: int) -> int:
    return -(-size // _ALIGNMENT) * _ALIGNMENT


def _host_table(shape, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        except RuntimeError:  # the OS refused to lock more pages; copies are just slower
            pass
    return torch.empty(shape, dtype=torch.uint8)


class ExpertBank(nn.Module):
    """Stands in for a transformers experts module, with every expert packed.

    With `slots` unset the table lives on `device` and moves with the layer that holds
    it. With `slots` set it stays in host memory and `slots` experts are cached on the
    device: the ones that have been picked most, recent use breaking ties.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        inter_dim: int,
        act_fn,
        precision: str,
        dtype: torch.dtype,
        device=None,
        slots: int | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.act_fn = act_fn
        self.dtype = dtype
        self.slots = None if slots is None else min(slots, num_experts)
        self.precision = precision
        self.copied = 0  # experts moved to the device because they were not cached
        self.requested = 0  # experts asked for, cached or not
        codec = codec_for(precision, dtype)
        self._matrices = []  # (codec, shape, [(offset, bytes, dtype, shape)] of each part)
        end = 0
        for shape in ((2 * inter_dim, hidden_dim), (hidden_dim, inter_dim)):
            layout = []
            for part_dtype, part_shape in codec.parts(shape):
                size = math.prod(part_shape) * part_dtype.itemsize
                layout.append((end, size, part_dtype, part_shape))
                end += _align(size)
            self._matrices.append((codec, shape, layout))
        self.bytes_per_expert = end
        values = sum(math.prod(shape) for _, shape, _ in self._matrices)
        # Decoding one pick makes this many bytes of weights in the compute dtype.
        self.batched_limit = max(1, _BATCH_BYTES // (values * dtype.itemsize))

        self.register_buffer("table", None, persistent=False)
        self._host = self._cache = None
        self._where: OrderedDict[int, int] = OrderedDict()  # expert -> slot, oldest first
        self._unused: list[int] = []
        self._uses = [0] * num_experts  # how often each was picked lately, cached or not
        self._requests_since_decay = 0
        if device is not None:
            self.allocate(device)

    def allocate(self, device) -> None:
        """Make room for the experts: on `device`, or in host memory with a cache on it."""
        device = torch.device(device)
        shape = (self.num_experts, self.bytes_per_expert)
        if self.slots is None:
            self.table = torch.empty(shape, dtype=torch.uint8, device=device)
            return
        self._host = _host_table(shape, device.type == "cuda")
        self._cache = torch.empty(
            (self.slots, self.bytes_per_expert), dtype=torch.uint8, device=device
        )
        self._where.clear()
        self._unused = list(range(self.slots))
        self._uses = [0] * self.num_experts

    @classmethod
    def like(cls, module, precision, dtype, device=None, slots=None):
        """A bank shaped like a transformers experts module (which may be on meta).

        It has no room for the experts until `allocate`, unless a device is given.
        """
        experts, double_inter, hidden = module.gate_up_proj.shape
        if module.down_proj.shape != (experts, hidden, double_inter // 2):
            raise UnsupportedExperts("the experts' weights do not have the usual shapes")
        return cls(
            experts, hidden, double_inter // 2, module.act_fn, precision, dtype, device, slots
        )

    @classmethod
    def from_module(cls, module, precision, dtype, device="cpu", slots=None):
        bank = cls.like(module, precision, dtype, device, slots)
        for number in range(bank.num_experts):
            bank.set_expert(number, module.gate_up_proj[number], module.down_proj[number])
        return bank

    @property
    def nbytes(self) -> int:
        return self.num_experts * self.bytes_per_expert

    @property
    def _store(self) -> torch.Tensor:
        store = self.table if self.slots is None else self._host
        if store is None:
            raise RuntimeError("the bank has no room for its experts yet: call allocate")
        return store

    def set_expert(self, number: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        row = self._store[number : number + 1]
        for (codec, _, _), parts, weights in zip(
            self._matrices, self._views(row), (gate_up, down), strict=True
        ):
            for target, source in zip(parts, codec.encode(weights[None]), strict=True):
                target.copy_(source.to(target.device))

    def expert(self, number: int, dtype: torch.dtype | None = None):
        """One expert's (gate_up, down) as the bank decodes them."""
        gate_up, down = self._decode(self._store[number : number + 1], dtype or self.dtype)
        return gate_up[0], down[0]

    def _views(self, rows: torch.Tensor):
        """For each matrix, its stored arrays as views of `rows` (one row per expert)."""
        count = rows.shape[0]
        return [
            [
                rows[:, offset : offset + size].view(dtype).reshape(count, *shape)
                for offset, size, dtype, shape in layout
            ]
            for _, _, layout in self._matrices
        ]

    def _decode(self, rows: torch.Tensor, dtype: torch.dtype):
        return tuple(
            codec.decode(parts, shape, dtype)
            for (codec, shape, _), parts in zip(self._matrices, self._views(rows), strict=True)
        )

    def forward(self, hidden_states, top_k_index, top_k_weights):
        tokens, picks = top_k_index.shape
        if tokens * picks <= max(self.batched_limit, picks):
            if self.slots is None:
                return self._together(hidden_states, top_k_index, top_k_weights, self.table)
            picked = top_k_index.reshape(-1).tolist()  # the one wait: which experts to fetch
            distinct = sorted(set(picked))
            if len(distinct) <= self.slots:
                _, positions = self._rows_for(distinct)
                slot = dict(zip(distinct, positions, strict=True))
                where = torch.tensor([slot[number] for number in picked], device=top_k_index.device)
                return self._together(
                    hidden_states, where.reshape(tokens, picks), top_k_weights, self._cache
                )
        return self._one_by_one(hidden_states, top_k_index, top_k_weights)

    def _together(self, hidden_states, top_k_index, top_k_weights, table):
        """Decode every pick at once. Nothing waits on the device, so a recording can run it."""
        tokens, picks = top_k_index.shape
        rows = table[top_k_index.reshape(-1)]
        gate_up, down = self._decode(rows, hidden_states.dtype)
        x = hidden_states.repeat_interleave(picks, dim=0).unsqueeze(-1)
        gate, up = torch.bmm(gate_up, x).squeeze(-1).chunk(2, dim=-1)
        y = torch.bmm(down, (self.act_fn(gate) * up).unsqueeze(-1)).squeeze(-1)
        y = y * top_k_weights.reshape(-1, 1)
        return y.reshape(tokens, picks, -1).sum(1).to(hidden_states.dtype)

    def _one_by_one(self, hidden_states, top_k_index, top_k_weights):
        tokens, picks = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = flat.argsort(stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        starts = [0]
        for count in counts:
            starts.append(starts[-1] + count)
        hit = [number for number, count in enumerate(counts) if count]
        result = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)

        step = self.slots or len(hit) or 1
        for begin in range(0, len(hit), step):
            chosen = hit[begin : begin + step]
            rows, positions = self._rows_for(chosen)
            for number, position in zip(chosen, positions, strict=True):
                pairs = order[starts[number] : starts[number + 1]]
                token, pick = pairs // picks, pairs % picks
                gate_up, down = self._decode(rows[position : position + 1], hidden_states.dtype)
                gate, up = F.linear(hidden_states[token], gate_up[0]).chunk(2, dim=-1)
                y = F.linear(self.act_fn(gate) * up, down[0]) * top_k_weights[token, pick, None]
                result.index_add_(0, token, y.float())
        return result.to(hidden_states.dtype)

    def _rows_for(self, chosen: list[int]):
        """A table of rows holding `chosen`, and where in it each one is."""
        if self.slots is None:
            return self.table, chosen
        wanted = set(chosen)
        positions = []
        self.requested += len(chosen)
        self._count_uses(chosen)
        for number in chosen:
            if number in self._where:
                self._where.move_to_end(number)
            else:
                slot = self._unused.pop() if self._unused else self._evict(wanted)
                self._cache[slot].copy_(self._host[number], non_blocking=True)
                self._where[number] = slot
                self.copied += 1
            positions.append(self._where[number])
        return self._cache, positions

    def _count_uses(self, chosen: list[int]) -> None:
        for number in chosen:
            self._uses[number] += 1
        self._requests_since_decay += len(chosen)
        if self._requests_since_decay >= _DECAY_EVERY * self.num_experts:
            self._uses = [count // 2 for count in self._uses]  # old habits fade
            self._requests_since_decay = 0

    def _evict(self, keep: set[int]) -> int:
        """Free the slot of the least picked cached expert (the oldest of equals)."""
        victim = min(
            (number for number in self._where if number not in keep),
            key=self._uses.__getitem__,
        )
        return self._where.pop(victim)


def _offloaded(model) -> list[ExpertBank]:
    return [m for m in model.modules() if isinstance(m, ExpertBank) and m.slots is not None]


def reset_cache_stats(model) -> None:
    for bank in _offloaded(model):
        bank.copied = bank.requested = 0


def cache_report(model) -> str | None:
    """How often the experts a token needed were already on the device, if any are cached."""
    banks = _offloaded(model)
    requested = sum(bank.requested for bank in banks)
    if not requested:
        return None
    copied = sum(bank.copied for bank in banks)
    return (
        f"expert cache: {1 - copied / requested:.0%} of the experts needed were already on "
        f"the GPU ({copied} of {requested} copied)"
    )
