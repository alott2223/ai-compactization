from itertools import pairwise

import pytest

from compactize.memory import (
    EXPERT_LAYER_SECONDS,
    EXPERT_WAIT,
    GIB,
    ExpertShape,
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


def test_auto_plan_picks_4bit_even_when_more_would_fit():
    # 4-bit is by far the fastest: 68 tok/s against 40 (full) and 7 (8-bit) on a 4B model.
    chosen = auto_plan(_shape(), budget=1 * GIB, context=10)
    assert chosen.precision == "4bit"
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


# -- models with experts ------------------------------------------------------------

# Unquantized, 2 bytes a value: a layer is 8000 bytes of attention and 16 experts of 3000.
EXPERTS = ExpertShape(count=16, matrices=((1000, 10), (500, 5)), top_k=2)
LAYER = ModuleShape(((4000, 40),), 0, EXPERTS)
MOE = ModelShape((LAYER,) * 8, ModuleShape((), 1000), kv_values_per_token=0)
ATTENTION, EXPERT, LAYER_TOTAL = 8000, 3000, 8000 + 16 * 3000
FREE = {"expert_wait": 0, "layer_seconds": 0}  # only the copies take time


def moe_plan(budget, **options):
    return plan(MOE, budget, "none", context=1, **options)


def test_every_expert_counts_when_the_whole_model_fits():
    chosen = moe_plan(10**7)

    assert chosen.device_bytes - chosen.workspace_bytes == 2000 + 8 * LAYER_TOTAL
    assert chosen.expert_offload == () and not chosen.streams


def test_experts_are_offloaded_before_layers_are_streamed():
    chosen = moe_plan(300_000)  # a whole model needs 450_000

    assert not chosen.streams  # no layer is copied wholesale
    assert chosen.device_bytes <= 300_000
    assert len(chosen.expert_offload) == 5  # all it can keep resident is 3 layers of experts
    assert chosen.expert_host_bytes == 5 * 16 * EXPERT
    assert chosen.host_bytes == chosen.expert_host_bytes


def test_offloaded_experts_cost_a_few_slots_on_the_device():
    chosen = moe_plan(250_000, expert_slots=6)

    cached = ATTENTION + 6 * EXPERT
    assert chosen.expert_slots == 6
    assert len(chosen.expert_offload) == 8
    assert chosen.device_bytes >= 2000 + 8 * cached


def test_only_the_picked_experts_move_each_token():
    chosen = moe_plan(200_000)

    assert chosen.moved_per_token == len(chosen.expert_offload) * 2 * EXPERT
    assert chosen.speed(1e6, wait=0, layer=0) == pytest.approx(1e6 / chosen.moved_per_token)


def test_a_speed_target_takes_the_least_memory_that_reaches_it():
    everything_offloaded = 8 * 2 * EXPERT  # bytes a token moves with no experts on the device
    bandwidth = 30 * everything_offloaded

    slow_enough = moe_plan(10**7, target_speed=25, bandwidth=bandwidth, **FREE)
    quicker = moe_plan(10**7, target_speed=60, bandwidth=bandwidth, **FREE)
    fastest = moe_plan(10**7)

    assert len(slow_enough.expert_offload) == 8  # nothing needs to stay
    assert len(quicker.expert_offload) == 4  # half the layers keep their experts
    assert quicker.speed(bandwidth, wait=0, layer=0) >= 60
    assert slow_enough.device_bytes < quicker.device_bytes < fastest.device_bytes


def test_a_speed_target_that_cannot_be_reached_still_gets_the_fastest_plan_that_fits():
    bandwidth = 30 * 8 * 2 * EXPERT

    chosen = moe_plan(200_000, target_speed=10_000, bandwidth=bandwidth, **FREE)

    assert chosen.device_bytes <= 200_000
    assert chosen.speed(bandwidth, wait=0, layer=0) < 10_000
    assert len(chosen.expert_offload) < 8 or chosen.speed(
        bandwidth, wait=0, layer=0
    ) == pytest.approx(30)


def test_every_layer_with_experts_in_ram_waits_each_token_even_when_copying_is_free():
    chosen = moe_plan(10**7, force_stream=True)

    assert chosen.speed(1e15, layer=0) == pytest.approx(1 / (8 * EXPERT_WAIT), rel=1e-3)


def test_the_estimate_includes_the_time_every_layer_takes_to_compute():
    chosen = moe_plan(10**7, force_stream=True)

    seconds = 8 * EXPERT_LAYER_SECONDS + 8 * EXPERT_WAIT
    assert chosen.speed(1e15) == pytest.approx(1 / seconds, rel=1e-3)


def test_a_speed_target_counts_the_wait_of_every_layer_it_offloads():
    # Room for two layers to wait, not three.
    target = 1 / (8 * EXPERT_LAYER_SECONDS + 2.5 * EXPERT_WAIT)

    chosen = moe_plan(10**7, target_speed=target, bandwidth=1e15)

    assert len(chosen.expert_offload) == 2
    assert chosen.speed(1e15) >= target


def test_stream_always_offloads_every_expert():
    chosen = moe_plan(10**7, force_stream=True)

    assert chosen.expert_offload == tuple(range(8))
    assert not chosen.streams


def test_experts_stay_on_the_device_when_streaming_is_not_allowed():
    with pytest.raises(PlanError):
        moe_plan(300_000, allow_stream=False)


def test_layers_are_streamed_when_even_the_cached_experts_do_not_fit():
    chosen = moe_plan(140_000)  # all offloaded would need 177_000

    assert chosen.expert_offload == ()
    assert chosen.streams
