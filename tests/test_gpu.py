"""Quantized streaming against stock bitsandbytes loading. Needs a CUDA GPU."""

import pytest
import torch
from conftest import INPUT_IDS
from transformers import AutoModelForCausalLM

from compactize.loader import LoadOptions, load, quantization_config

pytest.importorskip("bitsandbytes")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

INPUTS = INPUT_IDS.to("cuda") if torch.cuda.is_available() else INPUT_IDS


def stock(directory, precision):
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}, "attn_implementation": "sdpa"}
    if precision != "none":
        kwargs["quantization_config"] = quantization_config(precision, torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(directory, **kwargs).eval()


def logits(model):
    with torch.inference_mode():
        return model(INPUTS).logits.float()


@pytest.mark.parametrize("model_dir", ["llama_dir", "tied_dir", "gpt2_dir"])
@pytest.mark.parametrize("precision", ["4bit", "8bit", "none"])
def test_streamed_quantized_model_matches_stock_loading(model_dir, precision, request):
    directory = request.getfixturevalue(model_dir)
    expected = logits(stock(directory, precision))

    options = LoadOptions(quantization=precision, stream="always", dtype="bf16")
    loaded = load(str(directory), options)

    torch.testing.assert_close(logits(loaded.model), expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(logits(loaded.model), expected, rtol=0, atol=1e-5)
    loaded.close()


@pytest.mark.parametrize("precision", ["4bit", "8bit"])
def test_streamed_generation_matches_stock_generation(llama_dir, precision):
    options = {"max_new_tokens": 16, "do_sample": False, "pad_token_id": 0}
    expected = stock(llama_dir, precision).generate(INPUTS, **options)

    loaded = load(
        str(llama_dir), LoadOptions(quantization=precision, stream="always", dtype="bf16")
    )

    assert torch.equal(loaded.model.generate(INPUTS, **options), expected)
    loaded.close()


def test_streamed_layers_do_not_stay_on_the_device(llama_dir):
    loaded = load(str(llama_dir), LoadOptions(quantization="4bit", stream="always", dtype="bf16"))
    logits(loaded.model)

    leftover = [
        name
        for name, parameter in loaded.model.named_parameters()
        if ".layers." in name and parameter.device.type != "cpu"
    ]

    assert not leftover
    loaded.close()


def test_device_memory_stays_flat_across_passes(llama_dir):
    loaded = load(str(llama_dir), LoadOptions(quantization="8bit", stream="always", dtype="bf16"))
    logits(loaded.model)
    torch.cuda.synchronize()
    after_one = torch.cuda.memory_allocated()
    for _ in range(5):
        logits(loaded.model)
    torch.cuda.synchronize()

    assert torch.cuda.memory_allocated() <= after_one
    loaded.close()


def test_loading_hands_cached_memory_back(llama_dir):
    scratch = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    del scratch  # stays reserved by the allocator
    before = torch.cuda.memory_reserved()

    loaded = load(str(llama_dir), LoadOptions(quantization="4bit", stream="always", context=64))

    assert torch.cuda.memory_reserved() < before
    loaded.close()
