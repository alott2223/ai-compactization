"""Streamed and resident loading must match transformers for many architectures.

Each case is a tiny random model; a case here is a promise that the architecture works.
"""

import pytest
import torch
import transformers
from conftest import save_model
from transformers import AutoModelForCausalLM

from compactize.loader import LoadOptions, load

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
INPUT = torch.tensor([[2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 11, 22]])
CPU = {"device": "cpu", "dtype": "fp32", "context": 64}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    made = {}

    def build(name):
        if name not in made:
            config_name, overrides = CASES[name]
            torch.manual_seed(0)
            config = getattr(transformers, config_name)(**{**BASE, **overrides})
            model = AutoModelForCausalLM.from_config(config).eval()
            made[name] = save_model(model, tmp_path_factory.mktemp(name))
        return made[name]

    return build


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
