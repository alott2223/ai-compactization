from itertools import pairwise

import pytest

from compactize.memory import (
    GIB,
    ModelShape,
    ModuleShape,
    PlanError,
    auto_plan,
    format_size,
    parse_size,
    place_layers,
    plan,
    weight_bytes,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("20GB", 20 * GIB),
        ("20 GiB", 20 * GIB),
        ("1.5g", int(1.5 * GIB)),
        ("512MB", 512 * 1024**2),
        ("4096", 4096),
    ],
)
def test_parse_size(text, expected):
    assert parse_size(text) == expected


@pytest.mark.parametrize("text", ["", "lots", "-1GB", "0", "5TBB"])
def test_parse_size_rejects_nonsense(text):
    with pytest.raises(ValueError):
        parse_size(text)


def test_format_size():
    assert format_size(int(19.25 * GIB)) == "19.2 GB"
    assert format_size(3 * 1024**2) == "3 MB"


def test_4bit_weights_cost_a_little_over_half_a_byte_each():
    numel = 8192 * 8192
    assert weight_bytes(numel, 8192, "4bit") == pytest.approx(numel * 0.5161, rel=0.001)


def test_8bit_weights_cost_one_byte_plus_a_scale_per_row():
    assert weight_bytes(1000, 10, "8bit") == 1000 + 40


def test_unquantized_weights_use_the_compute_dtype():
    assert weight_bytes(1000, 10, "none", dtype_bytes=2) == 2000


def test_everything_resident_when_it_fits():
    resident, streamed = place_layers([10] * 4, available=40)
    assert resident == (0, 1, 2, 3)
    assert streamed == ()


def test_streamed_layers_leave_room_for_two_in_flight():
    resident, streamed = place_layers([10] * 10, available=65, prefetch=1)
    assert len(resident) == 4
    assert len(streamed) == 6
    assert sorted(resident + streamed) == list(range(10))


def test_streamed_layers_are_spread_between_resident_ones():
    # Transfers overlap with compute only if resident layers sit between streamed ones.
    resident, streamed = place_layers([10] * 12, available=80, prefetch=1)
    assert len(resident) == 6
    assert all(b - a == 2 for a, b in pairwise(streamed))


def test_placement_fails_when_not_even_the_buffers_fit():
    with pytest.raises(PlanError):
        place_layers([10] * 4, available=19, prefetch=1)


def _shape(layers=10, numel=1_000_000):
    layer = ModuleShape(linear=((numel, 1000),), other=1000)
    fixed = ModuleShape(linear=(), other=100_000)
    return ModelShape(layers=(layer,) * layers, fixed=fixed, kv_values_per_token=100)


def test_auto_plan_prefers_full_precision():
    chosen = auto_plan(_shape(), budget=1 * GIB, context=10)
    assert chosen.precision == "none"
    assert not chosen.streamed


def test_auto_plan_quantizes_before_it_streams():
    # ~20 MB unquantized, ~10 MB in 8-bit, ~5 MB in 4-bit
    chosen = auto_plan(_shape(), budget=11 * 1024**2, context=10)
    assert chosen.precision == "8bit"
    assert not chosen.streamed


def test_auto_plan_streams_4bit_when_nothing_fits():
    chosen = auto_plan(_shape(), budget=3 * 1024**2, context=10)
    assert chosen.precision == "4bit"
    assert chosen.streamed
    assert chosen.device_bytes <= 3 * 1024**2
    assert chosen.host_bytes == sum(chosen.layer_bytes[i] for i in chosen.streamed)


def test_plan_counts_the_kv_cache_against_the_budget():
    short = plan(_shape(), 8 * 1024**2, "4bit", context=10)
    long = plan(_shape(), 8 * 1024**2, "4bit", context=20_000)
    assert long.kv_bytes == 100 * 20_000 * 2
    assert len(long.streamed) > len(short.streamed)


def test_plan_can_forbid_streaming():
    with pytest.raises(PlanError, match="does not fit"):
        plan(_shape(), 3 * 1024**2, "4bit", context=10, allow_stream=False)


def test_plan_can_force_streaming():
    chosen = plan(_shape(), 1 * GIB, "4bit", context=10, force_stream=True)
    assert chosen.resident == ()
    assert len(chosen.streamed) == 10


def test_activations_grow_with_batch_and_prompt_length():
    layer = ModuleShape(linear=((1_000_000, 1000),), other=1000)
    shape = ModelShape((layer,) * 4, ModuleShape((), 1000), 100, hidden_size=1000)

    small = plan(shape, 1 * GIB, "4bit", context=100)
    large = plan(shape, 1 * GIB, "4bit", context=100, batch=8)

    assert small.workspace_bytes == 4 * 1000 * 100 * 2
    assert large.workspace_bytes == 8 * small.workspace_bytes
    assert large.device_bytes - large.kv_bytes - large.workspace_bytes == (
        small.device_bytes - small.kv_bytes - small.workspace_bytes
    )
