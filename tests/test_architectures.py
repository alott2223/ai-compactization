"""Streamed and resident loading must match transformers for many architectures.

Each case is a tiny random model; a case here is a promise that the architecture works.
"""

import pytest
import torch
import transformers
from conftest import save_model
from transformers import AutoModelForCausalLM

from compactize.loader import LoadOptions, load
from compactize.skeleton import UnsupportedModel

BASE = {
    "vocab_size": 103,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 128,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": 2,
    "tie_word_embeddings": False,
}
EXPERTS = {"num_experts_per_tok": 2}

CASES = {
    "mistral": ("MistralConfig", {}),
    "mistral-sliding-window": ("MistralConfig", {"sliding_window": 8}),
    "qwen2": ("Qwen2Config", {}),
    "qwen2-sliding-window": (
        "Qwen2Config",
        {"use_sliding_window": True, "sliding_window": 8, "max_window_layers": 1},
    ),
    "qwen3": ("Qwen3Config", {"head_dim": 16}),
    "gemma": ("GemmaConfig", {"head_dim": 16}),
    "gemma2": ("Gemma2Config", {"head_dim": 16, "sliding_window": 8}),
    "gemma3": ("Gemma3TextConfig", {"head_dim": 16, "sliding_window": 8}),
    "phi3": ("Phi3Config", {}),
    "olmo2": ("Olmo2Config", {}),
    "cohere2": ("Cohere2Config", {"sliding_window": 8}),
    "falcon": ("FalconConfig", {"num_kv_heads": 2, "new_decoder_architecture": True}),
    "gpt-neox": ("GPTNeoXConfig", {}),
    "gpt-j": (
        "GPTJConfig",
        {"n_embd": 64, "n_layer": 3, "n_head": 4, "n_positions": 128, "rotary_dim": 8},
    ),
    "opt": ("OPTConfig", {"ffn_dim": 128, "word_embed_proj_dim": 64}),
    "bloom": ("BloomConfig", {"n_layer": 3, "n_head": 4}),
    "mpt": ("MptConfig", {"n_layers": 3, "n_heads": 4, "d_model": 64}),
    "olmoe": ("OlmoeConfig", {"num_experts": 4, **EXPERTS}),
    "granite-moe": ("GraniteMoeConfig", {"num_local_experts": 4, **EXPERTS}),
}


def gemma3_with_vision():
    """The checkpoints google publishes: a text model with a vision tower beside it."""
    text = transformers.Gemma3TextConfig(
        **{**BASE, "head_dim": 16, "sliding_window": 8, "tie_word_embeddings": True}
    )
    vision = transformers.SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
    )
    return transformers.Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4)


CASES["gemma3-with-vision"] = gemma3_with_vision
INPUT = torch.tensor([[2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 11, 22]])
CPU = {"device": "cpu", "dtype": "fp32", "context": 64}


def build(name, directory):
    """Save the tiny random model of case `name` in `directory`."""
    torch.manual_seed(0)
    if callable(CASES[name]):
        config = CASES[name]()
    else:
        config_name, overrides = CASES[name]
        config = getattr(transformers, config_name)(**{**BASE, **overrides})
    return save_model(AutoModelForCausalLM.from_config(config).eval(), directory)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    made = {}

    def make(name):
        if name not in made:
            made[name] = build(name, tmp_path_factory.mktemp(name))
        return made[name]

    return make


@pytest.mark.parametrize("stream", ["never", "always"])
@pytest.mark.parametrize("name", CASES)
def test_the_architecture_gives_the_same_logits_and_tokens_as_transformers(name, stream, built):
    directory = built(name)
    stock = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
    options = {"max_new_tokens": 6, "do_sample": False, "pad_token_id": 0}
    with torch.inference_mode():
        expected = stock(INPUT).logits
        expected_tokens = stock.generate(INPUT, **options)

    loaded = load(str(directory), LoadOptions(stream=stream, **CPU))

    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(INPUT).logits, expected, rtol=0, atol=1e-5)
        assert torch.equal(loaded.model.generate(INPUT, **options), expected_tokens)


def test_a_model_that_is_not_a_text_generator_is_refused_in_plain_words(tmp_path):
    config = transformers.T5Config(
        vocab_size=103, d_model=64, d_ff=128, num_layers=2, num_heads=4, d_kv=16
    )
    directory = save_model(transformers.T5ForConditionalGeneration(config), tmp_path)

    with pytest.raises(UnsupportedModel, match=r"t5.*decoder-only"):
        load(str(directory), LoadOptions(**CPU))
