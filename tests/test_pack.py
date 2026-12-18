import json

import pytest
import torch
from conftest import INPUT_IDS
from transformers import AutoModelForCausalLM

from compactize.cli import main
from compactize.loader import LoadError, LoadOptions, load
from compactize.pack import PackError, pack

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def logits(model):
    with torch.inference_mode():
        return model(INPUT_IDS.to("cuda")).logits.float()


def test_packing_without_a_gpu_is_refused(llama_dir, tmp_path):
    with pytest.raises(PackError, match="GPU"):
        pack(str(llama_dir), tmp_path / "out", device="cpu")


@needs_gpu
def test_packing_never_overwrites(llama_dir, tmp_path):
    (tmp_path / "keep.txt").write_text("mine")

    with pytest.raises(PackError, match="not empty"):
        pack(str(llama_dir), tmp_path)

    assert (tmp_path / "keep.txt").read_text() == "mine"


@needs_gpu
@pytest.mark.parametrize("precision", ["4bit", "8bit"])
@pytest.mark.parametrize("model_dir", ["llama_dir", "tied_dir", "gpt2_dir"])
def test_packed_model_gives_identical_outputs(model_dir, precision, request, tmp_path):
    directory = request.getfixturevalue(model_dir)
    original = load(
        str(directory), LoadOptions(quantization=precision, stream="never", dtype="bf16")
    )
    expected = logits(original.model)
    original.close()

    packed = pack(str(directory), tmp_path / "packed", precision, dtype="bf16")

    for stream in ("always", "never"):
        loaded = load(str(packed), LoadOptions(stream=stream))
        assert loaded.plan.precision == precision
        torch.testing.assert_close(logits(loaded.model), expected, rtol=0, atol=1e-5)
        loaded.close()
    # The result is an ordinary bitsandbytes checkpoint: transformers alone can read it.
    vanilla = AutoModelForCausalLM.from_pretrained(packed, device_map={"": 0}).eval()
    torch.testing.assert_close(logits(vanilla), expected, rtol=0, atol=1e-5)


@needs_gpu
def test_packed_model_is_smaller_and_records_its_origin(llama_dir, tmp_path):
    packed = pack(str(llama_dir), tmp_path / "packed", "4bit", dtype="bf16")

    manifest = json.loads((packed / "compactize.json").read_text())
    size = sum(f.stat().st_size for f in packed.glob("*.safetensors"))

    assert manifest["quantization"] == "4bit"
    assert manifest["source"] == str(llama_dir)
    assert size < 0.6 * sum(f.stat().st_size for f in llama_dir.glob("*.safetensors"))


@needs_gpu
def test_packed_precision_cannot_be_changed_at_load(llama_dir, tmp_path):
    packed = pack(str(llama_dir), tmp_path / "packed", "4bit")

    with pytest.raises(LoadError, match="already packed"):
        load(str(packed), LoadOptions(quantization="8bit"))


def test_pack_command_reports_errors_in_one_line(llama_dir, tmp_path, capsys):
    assert main(["pack", str(llama_dir), str(tmp_path / "o"), "--device", "cpu"]) == 1
    assert "error:" in capsys.readouterr().err


@needs_gpu
def test_a_failed_pack_leaves_nothing_behind(llama_dir, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("compactize.pack.AutoTokenizer.from_pretrained", fail)
    output = tmp_path / "out"

    with pytest.raises(KeyboardInterrupt):
        pack(str(llama_dir), output)

    assert not output.exists()


def test_a_model_with_experts_is_not_packed_rather_than_packed_without_them(mixtral_dir, tmp_path):
    with pytest.raises(PackError, match="experts"):
        pack(str(mixtral_dir), tmp_path / "out", device="cpu")

    assert not (tmp_path / "out").exists()
