"""Build a model's modules without its weights, and measure them."""

from __future__ import annotations

import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.pytorch_utils import Conv1D

from .memory import ModelShape, ModuleShape

LINEAR_TYPES = (nn.Linear, Conv1D)  # GPT-2 writes its linear layers as Conv1D


class UnsupportedModel(Exception):
    """The architecture cannot be handled layer by layer."""


def load_config(source):
    return AutoConfig.from_pretrained(source, trust_remote_code=False)


def build_skeleton(source, dtype: torch.dtype):
    """The model with every parameter on the "meta" device: shapes but no memory."""
    config = load_config(source)
    with init_empty_weights():
        try:
            model = AutoModelForCausalLM.from_config(
                config, attn_implementation="sdpa", dtype=dtype, trust_remote_code=False
            )
        except ValueError as error:
            if "attention" not in str(error).lower() and "sdpa" not in str(error).lower():
                raise
            model = AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=False)
    if config.get_text_config().tie_word_embeddings:
        # init_empty_weights gives each assignment its own parameter, which unties them.
        model.get_output_embeddings().weight = model.get_input_embeddings().weight
    return model


def find_layers(model) -> tuple[str, nn.ModuleList]:
    """The stack of decoder layers, which is what gets streamed."""
    count = model.config.get_text_config().num_hidden_layers
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == count:
            return name, module
    raise UnsupportedModel(f"cannot find the {count} decoder layers in {type(model).__name__}")


def describe(model) -> ModelShape:
    """Measure a model (a skeleton is enough) for memory planning."""
    _, layers = find_layers(model)
    output = model.get_output_embeddings()
    seen: set[int] = set()

    def measure(modules) -> ModuleShape:
        linear, other = [], 0
        for module in modules:
            for name, parameter in module._parameters.items():
                if parameter is None or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                if name == "weight" and isinstance(module, LINEAR_TYPES) and module is not output:
                    rows = parameter.shape[1 if isinstance(module, Conv1D) else 0]
                    linear.append((parameter.numel(), rows))
                else:
                    other += parameter.numel()
        return ModuleShape(tuple(linear), other)

    per_layer = tuple(measure(layer.modules()) for layer in layers)
    fixed = measure(model.modules())  # whatever the layers did not already claim

    text = model.config.get_text_config()
    head_dim = getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads
    kv_heads = getattr(text, "num_key_value_heads", None) or text.num_attention_heads
    kv_values = len(layers) * 2 * kv_heads * head_dim
    return ModelShape(per_layer, fixed, kv_values, text.hidden_size)
