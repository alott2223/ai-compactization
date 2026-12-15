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
    PreTrainedTokenizerFast,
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


INPUT_IDS = torch.tensor([[5, 17, 42, 8, 99, 23, 61, 7]])
