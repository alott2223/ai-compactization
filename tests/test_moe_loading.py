"""Models with experts load through expert banks and still match stock transformers."""

import pytest
import torch
from conftest import INPUT_IDS
from transformers import AutoModelForCausalLM

from compactize.experts import ExpertBank
from compactize.generate import GenerationOptions, encode, generate
from compactize.loader import LoadOptions, load
from compactize.skeleton import build_skeleton, describe

MODELS = ["mixtral_dir", "qwen3_moe_dir", "qwen2_moe_dir"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUTS = INPUT_IDS.to(DEVICE)
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def banked(directory, **options):
    settings = {"quantization": "none", "dtype": "fp32", "context": 64, **options}
    return load(str(directory), LoadOptions(**settings))


def banks(loaded):
    return [module for module in loaded.model.modules() if isinstance(module, ExpertBank)]


def logits(model):
    with torch.inference_mode():
        return model(INPUTS).logits.float()


def stock_logits(directory):
    model = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="sdpa"
    )
    return logits(model.to(DEVICE).eval())


def say(loaded, **options):
    settings = {"max_new_tokens": 12, "min_new_tokens": 12, **options}
    return generate(
        loaded, encode(loaded.tokenizer, ["hello there"]), GenerationOptions(**settings)
    )


@pytest.mark.parametrize("model_dir", MODELS)
def test_a_model_with_experts_matches_stock_transformers(model_dir, request):
    directory = request.getfixturevalue(model_dir)

    loaded = banked(directory)

    assert torch.allclose(logits(loaded.model), stock_logits(directory), atol=1e-4)


@pytest.mark.parametrize("model_dir", MODELS)
def test_every_layers_experts_became_a_bank(model_dir, request):
    loaded = banked(request.getfixturevalue(model_dir))

    assert len(banks(loaded)) == 3
    assert not [n for n, _ in loaded.model.named_parameters() if "gate_up_proj" in n]


@pytest.mark.parametrize("model_dir", MODELS)
def test_the_planner_sees_the_experts(model_dir, request):
    shape = describe(build_skeleton(request.getfixturevalue(model_dir), torch.float32))

    experts = shape.layers[0].experts
    assert (experts.count, experts.top_k, len(experts.matrices)) == (4, 2, 2)
    assert all(layer.experts == experts for layer in shape.layers)


@pytest.mark.parametrize("model_dir", MODELS)
def test_offloaded_experts_give_the_same_logits(model_dir, request):
    directory = request.getfixturevalue(model_dir)

    loaded = banked(directory, stream="always", expert_slots=2)
    result = logits(loaded.model)

    assert all(bank.slots == 2 for bank in banks(loaded))
    assert torch.allclose(result, stock_logits(directory), atol=1e-4)
    assert sum(bank.copied for bank in banks(loaded)) > 0


def test_a_speed_target_decides_which_layers_keep_their_experts(mixtral_dir):
    # With a link this fast every layer can live in host memory and still reach 10 tokens a second.
    easy = banked(mixtral_dir, target_speed=10, bandwidth=1000.0)
    # With a link this slow, none can.
    hard = banked(mixtral_dir, target_speed=10, bandwidth=1e-6)

    assert all(bank.slots is not None for bank in banks(easy))
    assert all(bank.slots is None for bank in banks(hard))


def test_text_is_the_same_whether_experts_are_cached_or_not(qwen3_moe_dir):
    resident = say(banked(qwen3_moe_dir))
    offloaded = say(banked(qwen3_moe_dir, stream="always", expert_slots=2))

    assert offloaded.texts == resident.texts


@gpu
@pytest.mark.parametrize("precision, similarity", [("8bit", 0.999), ("4bit", 0.98)])
def test_quantized_experts_stay_close_to_full_precision(precision, similarity, qwen3_moe_dir):
    pytest.importorskip("bitsandbytes")
    exact = logits(banked(qwen3_moe_dir).model)

    loaded = banked(qwen3_moe_dir, quantization=precision, dtype="bf16")
    measured = torch.nn.functional.cosine_similarity(
        logits(loaded.model).flatten(), exact.flatten(), dim=0
    )

    assert measured > similarity
    assert banks(loaded)[0].precision == precision


@gpu
def test_resident_experts_are_replayed_and_offloaded_ones_are_not(qwen3_moe_dir):
    resident = banked(qwen3_moe_dir)
    offloaded = banked(qwen3_moe_dir, stream="always", expert_slots=2)

    assert say(resident).replayed
    assert say(resident).texts == say(resident, replay=False).texts
    assert not say(offloaded).replayed
