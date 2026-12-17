"""Tiny random models, built locally so the tests need no downloads."""

import string

import pytest
import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2MoeConfig,
    Qwen2MoeForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

SPECIALS = ["<pad>", "<eos>", "<unk>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}[assistant]{% endif %}"
)


def make_tokenizer():
    """One token per character."""
    vocab = {token: i for i, token in enumerate(SPECIALS + list(string.printable))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    fast.chat_template = CHAT_TEMPLATE
    return fast


def llama_config(**overrides):
    values = {
        "vocab_size": 103,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": None,
    }
    return LlamaConfig(**{**values, **overrides})


def save_model(model, directory):
    model.save_pretrained(directory, max_shard_size="100KB")
    make_tokenizer().save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def llama_dir(tmp_path_factory):
    torch.manual_seed(0)
    model = LlamaForCausalLM(llama_config())
    return save_model(model, tmp_path_factory.mktemp("llama"))


@pytest.fixture(scope="session")
def tied_dir(tmp_path_factory):
    torch.manual_seed(1)
    model = LlamaForCausalLM(llama_config(tie_word_embeddings=True))
    return save_model(model, tmp_path_factory.mktemp("tied"))


@pytest.fixture(scope="session")
def gpt2_dir(tmp_path_factory):
    torch.manual_seed(2)
    config = GPT2Config(
        vocab_size=103,
        n_positions=256,
        n_embd=128,
        n_layer=3,
        n_head=4,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    return save_model(GPT2LMHeadModel(config), tmp_path_factory.mktemp("gpt2"))


def moe_config(cls, **overrides):
    """A tiny model whose layers each have 4 experts, of which a token uses 2."""
    values = {
        "vocab_size": 103,
        "hidden_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": None,
        "num_experts_per_tok": 2,
    }
    return cls(**{**values, **overrides})


@pytest.fixture(scope="session")
def mixtral_dir(tmp_path_factory):  # experts named w1, w2, w3 under block_sparse_moe
    torch.manual_seed(3)
    config = moe_config(MixtralConfig, intermediate_size=64, num_local_experts=4)
    return save_model(MixtralForCausalLM(config), tmp_path_factory.mktemp("mixtral"))


@pytest.fixture(scope="session")
def qwen3_moe_dir(tmp_path_factory):  # experts named gate_proj, up_proj, down_proj under mlp
    torch.manual_seed(4)
    config = moe_config(
        Qwen3MoeConfig,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_experts=4,
        head_dim=16,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    return save_model(Qwen3MoeForCausalLM(config), tmp_path_factory.mktemp("qwen3moe"))


@pytest.fixture(scope="session")
def qwen2_moe_dir(tmp_path_factory):  # as above, plus an expert that every token uses
    torch.manual_seed(5)
    config = moe_config(
        Qwen2MoeConfig,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    return save_model(Qwen2MoeForCausalLM(config), tmp_path_factory.mktemp("qwen2moe"))


INPUT_IDS = torch.tensor([[5, 17, 42, 8, 99, 23, 61, 7]])
