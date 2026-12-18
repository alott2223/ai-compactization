"""Read single tensors out of a safetensors checkpoint without loading the rest."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from safetensors import safe_open

MANIFEST = "compactize.json"
FORMAT_VERSION = 1
# An open shard is memory-mapped, which on Windows commits its whole size and fills RAM
# as it is read. A layer's tensors can straddle two shards, so keep two open.
_OPEN_SHARDS = 2
# Names transformers gives modules that older checkpoints spell differently.
_ALIASES = (
    (".mlp.", ".block_sparse_moe."),  # mixtral
    ("lm_head.", "embed_out."),  # gpt-neox
    (".router.weight", ".router.layer.weight"),  # granite
    # Text models with a vision tower beside them (gemma3): how google lays out the files.
    ("model.language_model.", "language_model.model."),
    ("lm_head.", "language_model.lm_head."),
    ("model.vision_tower.", "vision_tower."),
    ("model.multi_modal_projector.", "multi_modal_projector."),
)


class CheckpointError(Exception):
    """The model directory cannot be read."""


def read_manifest(directory) -> dict | None:
    """What `compactize pack` recorded, or None for an ordinary model directory."""
    path = Path(directory) / MANIFEST
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_VERSION:
        raise CheckpointError(f"{path} was written by an incompatible version of compactize")
    return manifest


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        index = self.directory / "model.safetensors.index.json"
        single = self.directory / "model.safetensors"
        self._handles = OrderedDict()
        if index.is_file():
            self._files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        elif single.is_file():
            self._files = dict.fromkeys(self._open(single.name).keys(), single.name)
        else:
            raise CheckpointError(
                f"{self.directory} has no safetensors weights "
                "(pickle files such as pytorch_model.bin are not loaded)"
            )
        for name in set(self._files.values()):
            if Path(name).name != name:
                raise CheckpointError(f"index points outside the model directory: {name}")

    @property
    def open_files(self) -> int:
        return len(self._handles)

    def _open(self, name):
        if name in self._handles:
            self._handles.move_to_end(name)
        else:
            if len(self._handles) >= _OPEN_SHARDS:
                self._handles.popitem(last=False)[1].__exit__(None, None, None)
            self._handles[name] = safe_open(self.directory / name, framework="pt", device="cpu")
        return self._handles[name]

    def names(self):
        return list(self._files)

    def resolve(self, name: str, prefix: str) -> str | None:
        """Find `name` as the checkpoint spells it, with or without the base model prefix."""
        candidates = [name]
        if prefix:
            stem = f"{prefix}."
            candidates.append(name[len(stem) :] if name.startswith(stem) else stem + name)
        for new, old in _ALIASES:
            candidates += [c.replace(new, old, 1) for c in candidates if new in c]
        return next((c for c in candidates if c in self._files), None)

    def get(self, key: str):
        return self._open(self._files[key]).get_tensor(key)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.__exit__(None, None, None)
        self._handles.clear()
