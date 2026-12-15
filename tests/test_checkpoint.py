import json

import pytest
import torch
from safetensors.torch import save_file

from compactize.checkpoint import Checkpoint, CheckpointError


def test_reads_tensors_across_shards(tmp_path):
    save_file({"model.a": torch.ones(2)}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"lm_head.weight": torch.zeros(3)}, tmp_path / "model-00002-of-00002.safetensors")
    index = {
        "weight_map": {
            "model.a": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    checkpoint = Checkpoint(tmp_path)

    assert torch.equal(checkpoint.get("model.a"), torch.ones(2))
    assert torch.equal(checkpoint.get("lm_head.weight"), torch.zeros(3))


def test_resolves_names_with_or_without_the_base_model_prefix(tmp_path):
    # GPT-2 checkpoints leave the "transformer." prefix off their keys.
    save_file({"h.0.weight": torch.ones(2)}, tmp_path / "model.safetensors")
    checkpoint = Checkpoint(tmp_path)

    assert checkpoint.resolve("transformer.h.0.weight", "transformer") == "h.0.weight"
    assert checkpoint.resolve("h.0.weight", "transformer") == "h.0.weight"
    assert checkpoint.resolve("transformer.h.1.weight", "transformer") is None


def test_refuses_pickle_only_checkpoints(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"not loaded")

    with pytest.raises(CheckpointError, match="safetensors"):
        Checkpoint(tmp_path)


def test_index_cannot_point_outside_the_model_directory(tmp_path):
    index = {"weight_map": {"model.a": "../elsewhere.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    with pytest.raises(CheckpointError, match="outside"):
        Checkpoint(tmp_path)
