"""An expert bank keeps every expert packed and decodes only the ones a token picks."""

import pytest
import torch
from transformers import MixtralConfig

from compactize.experts import BLOCK as BLOCK_SIZE
from compactize.experts import NF4_TABLE, ExpertBank, codec_for
from compactize.memory import expert_weight_bytes

modeling = pytest.importorskip("transformers.models.mixtral.modeling_mixtral")
if not hasattr(modeling, "MixtralExperts"):
    pytest.skip("needs a transformers that fuses experts", allow_module_level=True)

HIDDEN, INTER, EXPERTS, TOP_K = 64, 64, 6, 2


def reference(seed=0):
    """A transformers experts module with random weights."""
    torch.manual_seed(seed)
    config = MixtralConfig(
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
    )
    experts = modeling.MixtralExperts(config)
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.05)
        experts.down_proj.normal_(0, 0.05)
    return experts


def routing(tokens, seed=1):
    """Hidden states, and the experts and weights a router might pick for them."""
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(tokens, HIDDEN, generator=generator)
    weights, index = torch.rand(tokens, EXPERTS, generator=generator).softmax(-1).topk(TOP_K)
    return hidden, index, weights / weights.sum(-1, keepdim=True)


def bank_of(experts, precision, **options):
    return ExpertBank.from_module(experts, precision, torch.float32, **options)


@pytest.mark.parametrize("tokens", [1, 3, 40])  # decoding, a few tokens, a prompt
def test_unquantized_bank_gives_what_transformers_gives(tokens):
    experts = reference()
    hidden, index, weights = routing(tokens)

    result = bank_of(experts, "none")(hidden, index, weights)

    assert torch.allclose(result, experts(hidden, index, weights), atol=1e-5)


@pytest.mark.parametrize("tokens", [1, 30])
@pytest.mark.parametrize("precision, tolerance", [("8bit", 0.02), ("4bit", 0.2)])
def test_quantized_bank_uses_exactly_the_weights_it_stored(precision, tolerance, tokens):
    experts = reference()
    bank = bank_of(experts, precision)
    stored = reference()
    with torch.no_grad():
        for number in range(EXPERTS):
            stored.gate_up_proj[number], stored.down_proj[number] = bank.expert(number)
    hidden, index, weights = routing(tokens)

    result = bank(hidden, index, weights)

    assert torch.allclose(result, stored(hidden, index, weights), atol=1e-4)
    original = experts(hidden, index, weights)
    assert (result - original).norm() / original.norm() < tolerance  # and it is still close


def test_the_decoding_path_and_the_prompt_path_agree():
    bank = bank_of(reference(), "4bit")
    hidden, index, weights = routing(6)

    bank.batched_limit = 0  # always one expert at a time
    one_by_one = bank(hidden, index, weights)
    bank.batched_limit = 10**6  # always every pick at once
    together = bank(hidden, index, weights)

    assert torch.allclose(one_by_one, together, atol=1e-5)


def test_nf4_decodes_its_own_table_exactly():
    codec = codec_for("4bit")
    table = torch.tensor(NF4_TABLE)
    # Two blocks of 64: the first has largest value 1, the second 3.
    weights = torch.stack([table.repeat(4), 3 * table.repeat(4)]).reshape(1, 2, 64)

    parts = codec.encode(weights)

    assert parts[0][0, :2].tolist() == [0x01, 0x23]  # first value in the high nibble
    assert torch.equal(codec.decode(parts, (2, 64), torch.float32), weights)


@pytest.mark.parametrize("precision", ["none", "8bit", "4bit"])
def test_the_planner_counts_what_the_bank_stores(precision):
    bank = bank_of(reference(), precision)
    numels = (2 * INTER * HIDDEN, HIDDEN * INTER)
    rows = (2 * INTER, HIDDEN)

    expected = sum(
        expert_weight_bytes(numel, row, precision, 4)
        for numel, row in zip(numels, rows, strict=True)
    )

    assert expected <= bank.bytes_per_expert <= expected + 64  # a little padding


def test_smaller_precision_takes_less_memory():
    sizes = [bank_of(reference(), p).bytes_per_expert for p in ("none", "8bit", "4bit")]

    assert sizes[0] > sizes[1] > sizes[2]


def test_a_resident_bank_moves_with_its_layer_but_an_offloaded_one_stays_put():
    # A streamed layer is copied wholesale: its tensors must be buffers to go along.
    assert len(list(bank_of(reference(), "8bit").buffers())) == 1
    assert len(list(bank_of(reference(), "8bit", slots=3).buffers())) == 0


def test_an_offloaded_bank_matches_a_resident_one_and_reuses_what_it_loaded():
    experts = reference()
    resident = bank_of(experts, "8bit")
    offloaded = bank_of(experts, "8bit", slots=3)

    for step in range(12):  # one token at a time, as when writing
        inputs = routing(1, seed=step)
        assert torch.allclose(offloaded(*inputs), resident(*inputs), atol=1e-5)
    copied = offloaded.copied
    offloaded(*routing(1, seed=11))  # the same two experts as the last step

    assert copied > 0
    assert offloaded.copied == copied


def test_an_offloaded_bank_handles_a_prompt_that_needs_every_expert():
    experts = reference()
    resident = bank_of(experts, "4bit")
    offloaded = bank_of(experts, "4bit", slots=2)  # fewer slots than experts
    inputs = routing(50)

    assert torch.allclose(offloaded(*inputs), resident(*inputs), atol=1e-5)
    assert offloaded.copied >= EXPERTS


def test_an_offloaded_bank_still_works_with_fewer_slots_than_picks_per_token():
    experts = reference()
    resident = bank_of(experts, "8bit")
    offloaded = bank_of(experts, "8bit", slots=1)
    inputs = routing(1)

    assert torch.allclose(offloaded(*inputs), resident(*inputs), atol=1e-5)


def test_experts_that_are_not_picked_are_never_copied():
    offloaded = bank_of(reference(), "8bit", slots=4)
    hidden, _, weights = routing(1)
    index = torch.tensor([[2, 4]])

    offloaded(hidden, index, weights)

    assert offloaded.copied == 2


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@gpu
def test_the_nf4_table_is_the_one_bitsandbytes_uses():
    functional = pytest.importorskip("bitsandbytes.functional")

    assert torch.allclose(functional.get_4bit_type("nf4").cpu(), torch.tensor(NF4_TABLE), atol=1e-6)


@gpu
def test_bitsandbytes_decodes_what_plain_torch_decodes():
    pytest.importorskip("bitsandbytes")
    codec = codec_for("4bit")
    weights = torch.randn(5, 96, 64)
    parts = codec.encode(weights)

    fast = codec.decode([part.cuda() for part in parts], (96, 64), torch.float32)
    plain = codec.decode(parts, (96, 64), torch.float32)

    assert torch.allclose(fast.cpu(), plain, atol=1e-6)


@gpu
def test_bitsandbytes_reads_what_the_bank_packs():
    functional = pytest.importorskip("bitsandbytes.functional")
    codec = codec_for("4bit")
    weights = torch.randn(1, 64, 64, device="cuda") * 0.05

    packed, state = functional.quantize_4bit(weights[0], blocksize=BLOCK_SIZE, quant_type="nf4")
    mine = codec.encode(weights)[0].reshape(-1)

    assert (packed.reshape(-1) == mine).float().mean() > 0.999  # ties may round either way


@gpu
@pytest.mark.parametrize("precision", ["none", "8bit", "4bit"])
def test_an_offloaded_bank_on_the_gpu_matches_a_resident_one(precision):
    experts = reference()
    resident = ExpertBank.from_module(experts, precision, torch.bfloat16, device="cuda")
    offloaded = ExpertBank.from_module(experts, precision, torch.bfloat16, device="cuda", slots=3)

    for seed in (0, 1, 2, 3):
        hidden, index, weights = routing(1 if seed < 3 else 40, seed=seed)
        inputs = hidden.cuda().bfloat16(), index.cuda(), weights.cuda()
        assert torch.equal(offloaded(*inputs), resident(*inputs))
    assert offloaded.copied > 0


@gpu
def test_the_decoding_path_can_be_recorded_and_replayed():
    bank = ExpertBank.from_module(reference(), "4bit", torch.bfloat16, device="cuda")
    hidden, index, weights = routing(1)
    held = [hidden.cuda().bfloat16(), index.cuda(), weights.cuda()]
    bank(*held)  # warm up
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = bank(*held)

    for seed in (5, 6, 7):
        hidden, index, weights = routing(1, seed=seed)
        held[0].copy_(hidden), held[1].copy_(index), held[2].copy_(weights)
        graph.replay()
        assert torch.equal(recorded, bank(*held))


def test_the_cache_keeps_the_experts_used_most_not_just_the_ones_used_last():
    bank = bank_of(reference(), "8bit", slots=3)
    hidden, _, weights = routing(1)

    def step(*picks):
        bank(hidden, torch.tensor([list(picks)]), weights)

    for _ in range(10):  # experts 0 and 1 are the busy ones
        step(0, 1)
    for fresh in (2, 3, 4, 5):  # a burst of one-off experts, each with busy expert 0
        step(fresh, 0)
    copied = bank.copied

    step(0, 1)  # back to the busy pair

    assert bank.copied == copied  # expert 1 was not pushed out by the burst


def test_offloaded_decoding_unpacks_all_the_picks_at_once(monkeypatch):
    experts = reference()
    resident = bank_of(experts, "8bit")
    offloaded = bank_of(experts, "8bit", slots=3)
    inputs = routing(1)
    expected = resident(*inputs)

    def refuse(*args, **kwargs):
        pytest.fail("a token was decoded one expert at a time")

    monkeypatch.setattr(ExpertBank, "_one_by_one", refuse)

    assert torch.allclose(offloaded(*inputs), expected, atol=1e-5)


def test_a_token_with_more_picks_than_slots_still_works_when_offloaded():
    experts = reference()
    resident = bank_of(experts, "8bit")
    offloaded = bank_of(experts, "8bit", slots=1)  # two picks, one slot
    inputs = routing(1, seed=4)

    assert torch.allclose(offloaded(*inputs), resident(*inputs), atol=1e-5)
