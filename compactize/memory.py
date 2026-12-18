"""Memory arithmetic: what a model costs at each precision, and where its layers go.

Nothing here imports torch, so plans can be computed and tested anywhere.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

GIB = 1024**3
# Seconds a layer whose experts are in RAM spends every token waiting to learn which ones it
# needs, before it can fetch them. Measured on Qwen3-30B-A3B; the copies come on top.
EXPERT_WAIT = 1.0e-3
# Seconds one layer takes when the model cannot be recorded as a CUDA graph, which is so
# as soon as any layer's experts are in RAM (a graph cannot wait for the router). Measured on
# an RTX 4090: Qwen3-30B-A3B ran its 48 layers in 66 ms (15 tok/s) with 4 layers offloaded,
# against 39 ms (26 tok/s) as a graph with none.
EXPERT_LAYER_SECONDS = 1.4e-3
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


def expert_weight_bytes(numel: int, rows: int, precision: str, dtype_bytes: int = 2) -> int:
    """Bytes of one expert matrix of `numel` values in `rows` rows, packed as a bank packs it."""
    if precision == "4bit":
        return math.ceil(numel / 2) + 2 * math.ceil(numel / 64)  # a 16-bit scale per 64 values
    if precision == "8bit":
        return numel + 2 * rows  # a 16-bit scale per row
    if precision == "none":
        return numel * dtype_bytes
    raise ValueError(f"unknown precision: {precision}")


@dataclass(frozen=True)
class ExpertShape:
    """The experts of one layer: `count` copies of the same few matrices."""

    count: int
    matrices: tuple[tuple[int, int], ...]  # (numel, rows) of one expert's weights
    top_k: int  # how many a token uses

    def each(self, precision: str, dtype_bytes: int = 2) -> int:
        return sum(
            expert_weight_bytes(numel, rows, precision, dtype_bytes)
            for numel, rows in self.matrices
        )

    def bytes(self, precision: str, dtype_bytes: int = 2) -> int:
        return self.count * self.each(precision, dtype_bytes)

    def decoded(self, dtype_bytes: int = 2) -> int:
        """Bytes of one expert once unpacked."""
        return sum(numel for numel, _ in self.matrices) * dtype_bytes


@dataclass(frozen=True)
class ModuleShape:
    """Sizes of one group of weights."""

    linear: tuple[tuple[int, int], ...]  # (numel, rows) of each quantizable weight
    other: int  # values that always stay in the compute dtype
    experts: ExpertShape | None = None

    def bytes(self, precision: str, dtype_bytes: int = 2) -> int:
        quantizable = sum(
            weight_bytes(numel, rows, precision, dtype_bytes) for numel, rows in self.linear
        )
        experts = self.experts.bytes(precision, dtype_bytes) if self.experts else 0
        return quantizable + self.other * dtype_bytes + experts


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
    # Layers whose experts stay in host memory, with a few cached on the device.
    expert_offload: tuple[int, ...] = ()
    expert_slots: int = 0  # experts cached on the device, per offloaded layer
    expert_host_bytes: int = 0
    expert_cache_bytes: int = 0  # the part of `layer_bytes` that is those caches
    expert_moved: int = 0  # bytes copied per token for them when nothing is cached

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
        """System RAM that holds the streamed layers and the offloaded experts."""
        return sum(self.layer_bytes[i] for i in self.streamed) + self.expert_host_bytes

    @property
    def moved_per_token(self) -> int:
        """Bytes that cross to the device for every token, if nothing was cached."""
        return sum(self.layer_bytes[i] for i in self.streamed) + self.expert_moved

    def speed(
        self, bandwidth: float, wait: float = EXPERT_WAIT, layer: float = EXPERT_LAYER_SECONDS
    ) -> float | None:
        """Tokens per second to expect, or None when nothing but the GPU limits it.

        `bandwidth` is bytes per second. Layers with experts in RAM each add `wait` seconds,
        and then every layer adds `layer` seconds of computing.
        """
        seconds = self.moved_per_token / bandwidth + len(self.expert_offload) * wait
        if self.expert_offload:
            seconds += len(self.layer_bytes) * layer
        return 1 / seconds if seconds else None

    @property
    def weight_bytes(self) -> int:
        return (
            self.fixed_bytes
            + sum(self.layer_bytes)
            - self.expert_cache_bytes
            + (self.expert_host_bytes)
        )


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


def _expert_workspace(shape: ModelShape, dtype_bytes: int) -> int:
    """Memory for unpacking the experts a step picks, plus a few being worked on."""
    return (
        max(
            ((layer.experts.top_k + 3) * layer.experts.decoded(dtype_bytes))
            for layer in shape.layers
            if layer.experts
        )
        if any(layer.experts for layer in shape.layers)
        else 0
    )


def _offload_experts(
    shape, layer_bytes, precision, dtype_bytes, available, parts, options
) -> Plan | None:
    """Keep experts in host memory, a few cached on the device; None if that does not fit.

    Without a speed target, as many layers as fit keep every expert on the device.
    With one, as few do as still reach the speed (assuming the worst: nothing cached).
    """
    fixed, cache, workspace, prefetch = parts
    slots, force, target_speed, bandwidth, wait, layer = options
    moe = [i for i, layer in enumerate(shape.layers) if layer.experts]
    each = {i: shape.layers[i].experts.each(precision, dtype_bytes) for i in moe}
    kept = {
        i: min(shape.layers[i].experts.count, slots or 2 * shape.layers[i].experts.top_k)
        for i in moe
    }
    whole = {i: shape.layers[i].experts.count * each[i] for i in moe}
    offloaded_bytes = {i: layer_bytes[i] - whole[i] + kept[i] * each[i] for i in moe}
    extra = {i: whole[i] - kept[i] * each[i] for i in moe}
    moved = {i: shape.layers[i].experts.top_k * each[i] for i in moe}

    needed = sum(layer_bytes) - sum(layer_bytes[i] for i in moe) + sum(offloaded_bytes.values())
    spare = available - needed
    if spare < 0:
        return None

    offloaded = set(moe)
    limit = 1 / target_speed if target_speed and bandwidth else None
    cost = {i: moved[i] / bandwidth + wait for i in moe} if limit else {}
    seconds = len(layer_bytes) * layer + sum(cost.values())
    if not force:
        for i in moe:
            if limit is not None and seconds <= limit * (1 + 1e-9):  # rounding of the sums
                break
            if extra[i] > spare:
                continue
            offloaded.discard(i)
            spare -= extra[i]
            seconds -= cost.get(i, 0)

    adjusted = tuple(
        offloaded_bytes[i] if i in offloaded else layer_bytes[i] for i in range(len(layer_bytes))
    )
    return Plan(
        precision,
        adjusted,
        tuple(range(len(layer_bytes))),
        (),
        fixed,
        cache,
        prefetch,
        workspace,
        expert_offload=tuple(sorted(offloaded)),
        expert_slots=max((kept[i] for i in offloaded), default=0),
        expert_host_bytes=sum(whole[i] for i in offloaded),
        expert_cache_bytes=sum(kept[i] * each[i] for i in offloaded),
        expert_moved=sum(moved[i] for i in offloaded),
    )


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
    expert_slots: int | None = None,
    target_speed: float | None = None,
    bandwidth: float | None = None,
    expert_wait: float = EXPERT_WAIT,
    layer_seconds: float = EXPERT_LAYER_SECONDS,
) -> Plan:
    """Place a model at one precision within `budget` bytes of device memory.

    For a model with experts, `expert_slots` sets how many each offloaded layer caches,
    and `target_speed` (tokens per second, at `bandwidth` bytes per second) asks for the
    least device memory that is still fast enough. Layers without experts cannot skip
    any bytes, so a target changes nothing for them.
    """
    layer_bytes = tuple(layer.bytes(precision, dtype_bytes) for layer in shape.layers)
    fixed = shape.fixed.bytes(precision, dtype_bytes)
    cache = kv_bytes(shape, context, batch, dtype_bytes)
    workspace = _ACTIVATIONS * batch * context * shape.hidden_size * dtype_bytes
    workspace += _expert_workspace(shape, dtype_bytes)
    available = budget - fixed - cache - workspace
    if allow_stream and any(layer.experts for layer in shape.layers):
        wanted = force_stream or sum(layer_bytes) > available or (target_speed and bandwidth)
        offload = (
            _offload_experts(
                shape,
                layer_bytes,
                precision,
                dtype_bytes,
                available,
                (fixed, cache, workspace, prefetch),
                (expert_slots, force_stream, target_speed, bandwidth, expert_wait, layer_seconds),
            )
            if wanted
            else None
        )
        if offload is not None:
            return offload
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
    **experts,
) -> Plan:
    """4-bit, by far the fastest: all on the device if it fits, streamed if it does not.

    Full precision and 8-bit keep more quality but are slower, so they are only used on request.
    """
    return plan(
        shape,
        budget,
        "4bit",
        context=context,
        batch=batch,
        dtype_bytes=dtype_bytes,
        prefetch=prefetch,
        allow_stream=allow_stream,
        force_stream=force_stream,
        **experts,
    )
