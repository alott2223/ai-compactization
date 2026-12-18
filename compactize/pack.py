"""Quantize a model once and save it, so later loads skip the download and the work."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

from safetensors.torch import save_file
from torch import nn
from transformers import AutoTokenizer

from .checkpoint import FORMAT_VERSION, MANIFEST, read_manifest
from .experts import find_experts
from .loader import (
    DTYPES,
    compute_dtype,
    fill_model,
    quantization_config,
    resolve_device,
    resolve_model,
)
from .memory import GIB
from .skeleton import build_skeleton, find_layers, load_config

SHARD_BYTES = 4 * GIB


class PackError(Exception):
    """The model cannot be packed."""


class _ShardWriter:
    """Collects tensors and writes a safetensors shard whenever enough have piled up."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.shards: list[list[str]] = []
        self.pending: dict = {}
        self.pending_bytes = 0
        self.total_bytes = 0

    def add(self, state: dict) -> None:
        for key, value in state.items():
            # A private copy: safetensors refuses tensors that share memory.
            tensor = value.detach().cpu().contiguous().clone()
            self.pending[key] = tensor
            self.pending_bytes += tensor.numel() * tensor.element_size()
        if self.pending_bytes >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        path = self.directory / f"shard-{len(self.shards)}.tmp"
        save_file(self.pending, path, metadata={"format": "pt"})
        self.shards.append(list(self.pending))
        self.total_bytes += self.pending_bytes
        self.pending, self.pending_bytes = {}, 0

    def close(self) -> None:
        self.flush()
        weight_map = {}
        for number, keys in enumerate(self.shards):
            name = f"model-{number + 1:05d}-of-{len(self.shards):05d}.safetensors"
            (self.directory / f"shard-{number}.tmp").replace(self.directory / name)
            weight_map.update(dict.fromkeys(keys, name))
        index = {"metadata": {"total_size": self.total_bytes}, "weight_map": weight_map}
        (self.directory / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2), encoding="utf-8"
        )


def pack(
    reference: str,
    output,
    quantization: str = "4bit",
    dtype: str = "auto",
    device: str = "auto",
    status: Callable[[str], None] = lambda message: None,
) -> Path:
    """Write `reference`, already quantized, to the new directory `output`.

    Only one layer is held at a time, so models far larger than RAM can be packed.
    """
    device = resolve_device(device)
    metadata = resolve_model(reference, weights=False)
    if find_experts(build_skeleton(metadata, compute_dtype(device, dtype))):
        raise PackError(
            "this model has experts, which cannot be packed yet; load it directly, "
            "which already keeps them packed in memory"
        )
    if device.type != "cuda":
        raise PackError("packing quantizes the weights on a CUDA GPU, and none is selected")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise PackError(f"{output} exists and is not empty")

    source = resolve_model(reference)
    if read_manifest(source):
        raise PackError(f"{reference} is already packed")
    dtype = compute_dtype(device, dtype)
    model = build_skeleton(source, dtype)
    _, layers = find_layers(model)

    existed = output.exists()
    output.mkdir(parents=True, exist_ok=True)
    try:
        _write_packed(model, layers, source, output, device, dtype, quantization, status)
        _write_manifest(output, quantization, dtype, reference)
    except BaseException:  # including Ctrl+C: a partial model is only in the way
        for path in output.iterdir():  # all ours: the directory was empty
            path.unlink()
        if not existed:
            output.rmdir()
        raise
    return output


def _write_packed(model, layers, source, output, device, dtype, quantization, status):
    writer = _ShardWriter(output)

    def save_layer(index, name, layer):
        writer.add(layer.state_dict(prefix=f"{name}."))
        layers[index] = nn.Identity()  # written out: give its memory back
        status(f"loaded layer {index + 1}/{len(layers)}")

    fill_model(model, source, quantization, device, dtype, False, save_layer)

    rest = model.state_dict()
    config = load_config(source)
    if config.get_text_config().tie_word_embeddings:
        head = model.get_output_embeddings()
        for name, module in model.named_modules():
            if module is head:
                rest.pop(f"{name}.weight", None)  # transformers re-ties it on load
    writer.add(rest)
    writer.close()

    config.quantization_config = quantization_config(quantization, dtype)
    config.dtype = dtype
    config.save_pretrained(output)
    AutoTokenizer.from_pretrained(source, trust_remote_code=False).save_pretrained(output)
    for extra in ("generation_config.json", "LICENSE"):
        if (source / extra).is_file():
            shutil.copyfile(source / extra, output / extra)


def _write_manifest(output, quantization, dtype, reference):
    # Written last: its presence means everything else is complete.
    manifest = {
        "format": FORMAT_VERSION,
        "quantization": quantization,
        "dtype": next(name for name, value in DTYPES.items() if value == dtype),
        "source": str(reference),
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
