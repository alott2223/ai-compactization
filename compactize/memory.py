"""Memory arithmetic: what a model costs at each precision, and where its layers go.

Nothing here imports torch, so plans can be computed and tested anywhere.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

GIB = 1024**3
MIB = 1024**2

#: Highest quality first; "auto" takes the first one that fits without streaming.
PRECISIONS = ("none", "8bit", "4bit")

_UNITS = {"": 1, "k": 1024, "m": MIB, "g": GIB, "t": 1024**4}

# Roughly how many activation tensors of one layer are alive at once in a forward pass.
_ACTIVATIONS = 4

# bitsandbytes NF4 keeps two small lookup tables and an offset beside every weight.
_NF4_TABLE_BYTES = 16 * 4 + 256 * 4 + 4


class PlanError(Exception):
    """The model cannot be placed within the memory budget."""


def parse_size(text: str) -> int:
    """Turn "20GB", "512 MiB" or a plain byte count into bytes (1 GB = 1024**3)."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:([kmgt])i?b?)?\s*", text, re.IGNORECASE)
    if match:
        size = int(float(match[1]) * _UNITS[(match[2] or "").lower()])
        if size > 0:
            return size
    raise ValueError(f"not a memory size: {text!r} (try 20GB or 512MB)")


def format_size(size: int) -> str:
    if size >= GIB:
        return f"{size / GIB:.1f} GB"
    if size >= MIB:
        return f"{size / MIB:.0f} MB"
    return f"{size / 1024:.0f} KB"


def weight_bytes(numel: int, rows: int, precision: str, dtype_bytes: int = 2) -> int:
    """Bytes taken by one linear weight of `numel` values and `rows` output rows."""
    if precision == "4bit":
        # Half a byte per value, one scale byte per 64 values, and that scale's own scale.
        blocks = math.ceil(numel / 64)
        return math.ceil(numel / 2) + blocks + 4 * math.ceil(blocks / 256) + _NF4_TABLE_BYTES
    if precision == "8bit":
        return numel + 4 * rows
    if precision == "none":
        return numel * dtype_bytes
    raise ValueError(f"unknown precision: {precision}")


@dataclass(frozen=True)
class ModuleShape:
    """Sizes of one group of weights."""

    linear: tuple[tuple[int, int], ...]  # (numel, rows) of each quantizable weight
    other: int  # values that always stay in the compute dtype

    def bytes(self, precision: str, dtype_bytes: int = 2) -> int:
        quantizable = sum(
            weight_bytes(numel, rows, precision, dtype_bytes) for numel, rows in self.linear
        )
        return quantizable + self.other * dtype_bytes


@dataclass(frozen=True)
class ModelShape:
    layers: tuple[ModuleShape, ...]
    fixed: ModuleShape  # embeddings, output head, final norm: always on the device
    kv_values_per_token: int  # keys plus values cached for one token, over all layers
    hidden_size: int = 0  # width of the activations, for working memory


@dataclass(frozen=True)
class Plan:
    precision: str
    layer_bytes: tuple[int, ...]
    resident: tuple[int, ...]
    streamed: tuple[int, ...]
    fixed_bytes: int
    kv_bytes: int
    prefetch: int = 1
    workspace_bytes: int = 0  # activations while a prompt is processed

    @property
    def streams(self) -> bool:
        return bool(self.streamed)

    @property
    def buffer_bytes(self) -> int:
        """Device memory for the streamed layers that are in flight at once."""
        if not self.streamed:
            return 0
        in_flight = min(self.prefetch + 1, len(self.streamed))
        return in_flight * max(self.layer_bytes[i] for i in self.streamed)

    @property
    def device_bytes(self) -> int:
        resident = sum(self.layer_bytes[i] for i in self.resident)
        overhead = self.fixed_bytes + self.kv_bytes + self.workspace_bytes
        return overhead + resident + self.buffer_bytes

    @property
    def host_bytes(self) -> int:
        """System RAM that holds the streamed layers."""
        return sum(self.layer_bytes[i] for i in self.streamed)

    @property
    def weight_bytes(self) -> int:
        return self.fixed_bytes + sum(self.layer_bytes)


def _spread(total: int, count: int) -> tuple[int, ...]:
    """`count` of `total` positions, evenly apart."""
    return tuple(int((i + 0.5) * total / count) for i in range(count))


def place_layers(
    sizes: list[int] | tuple[int, ...], available: int, prefetch: int = 1
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split layer indices into (resident, streamed) so the device use fits `available`.

    As few layers as possible are streamed. Streamed layers are spread out so that
    each transfer can overlap with the compute of the resident layers around it.
    """
    total = len(sizes)
    if sum(sizes) <= available:
        return tuple(range(total)), ()
    for count in range(1, total + 1):
        streamed = _spread(total, count)
        chosen = set(streamed)
        resident = tuple(i for i in range(total) if i not in chosen)
        in_flight = min(prefetch + 1, count) * max(sizes[i] for i in streamed)
        if sum(sizes[i] for i in resident) + in_flight <= available:
            return resident, streamed
    raise PlanError(
        f"does not fit: {format_size(max(available, 0))} is left for layers, "
        f"less than the {format_size((prefetch + 1) * max(sizes))} needed just to stream them"
    )


def kv_bytes(shape: ModelShape, context: int, batch: int = 1, dtype_bytes: int = 2) -> int:
    return shape.kv_values_per_token * context * batch * dtype_bytes


def plan(
    shape: ModelShape,
    budget: int,
    precision: str,
    context: int,
    batch: int = 1,
    dtype_bytes: int = 2,
    prefetch: int = 1,
    allow_stream: bool = True,
    force_stream: bool = False,
) -> Plan:
    """Place a model at one precision within `budget` bytes of device memory."""
    layer_bytes = tuple(layer.bytes(precision, dtype_bytes) for layer in shape.layers)
    fixed = shape.fixed.bytes(precision, dtype_bytes)
    cache = kv_bytes(shape, context, batch, dtype_bytes)
    workspace = _ACTIVATIONS * batch * context * shape.hidden_size * dtype_bytes
    available = budget - fixed - cache - workspace
    everything = tuple(range(len(layer_bytes)))
    too_big = (
        f"does not fit: {precision} weights, KV cache and activations need "
        f"{format_size(fixed + sum(layer_bytes) + cache + workspace)}, "
        f"budget is {format_size(budget)}"
    )

    if force_stream:
        resident, streamed = (), everything
        if min(prefetch + 1, len(everything)) * max(layer_bytes) > available:
            raise PlanError(too_big)
    elif sum(layer_bytes) <= available:
        resident, streamed = everything, ()
    elif not allow_stream:
        raise PlanError(too_big)
    else:
        resident, streamed = place_layers(layer_bytes, available, prefetch)

    return Plan(precision, layer_bytes, resident, streamed, fixed, cache, prefetch, workspace)


def auto_plan(
    shape: ModelShape,
    budget: int,
    context: int,
    batch: int = 1,
    dtype_bytes: int = 2,
    prefetch: int = 1,
    allow_stream: bool = True,
    force_stream: bool = False,
) -> Plan:
    """Keep the best quality that fits on the device; otherwise stream 4-bit."""
    options = {
        "context": context,
        "batch": batch,
        "dtype_bytes": dtype_bytes,
        "prefetch": prefetch,
    }
    if not force_stream:
        for precision in PRECISIONS:
            try:
                return plan(shape, budget, precision, allow_stream=False, **options)
            except PlanError:
                if precision == PRECISIONS[-1] and not allow_stream:
                    raise
    return plan(shape, budget, "4bit", force_stream=force_stream, **options)
