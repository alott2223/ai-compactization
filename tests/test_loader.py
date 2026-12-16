"""The streaming loader must give the same numbers as transformers (CPU, unquantized)."""

import shutil

import pytest
import torch
from conftest import INPUT_IDS
from transformers import AutoModelForCausalLM

from compactize.loader import LoadError, LoadOptions, load
from compactize.memory import PlanError
from compactize.skeleton import build_skeleton, describe

CPU = {"device": "cpu", "dtype": "fp32", "context": 64}


def reference_logits(directory, input_ids=INPUT_IDS):
    model = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    with torch.inference_mode():
        return model(input_ids).logits


@pytest.mark.parametrize("model_dir", ["llama_dir", "tied_dir", "gpt2_dir"])
def test_streamed_model_matches_transformers(model_dir, request):
    directory = request.getfixturevalue(model_dir)

    loaded = load(str(directory), LoadOptions(stream="always", **CPU))

    assert loaded.plan.streamed == tuple(range(len(loaded.plan.layer_bytes)))
    with torch.inference_mode():
        first = loaded.model(INPUT_IDS).logits
        second = loaded.model(INPUT_IDS).logits
    torch.testing.assert_close(first, reference_logits(directory), rtol=0, atol=1e-6)
    assert torch.equal(first, second)
    assert loaded.streamer.peak_fetched == 2


def test_partly_streamed_model_generates_the_same_tokens(llama_dir):
    reference = AutoModelForCausalLM.from_pretrained(llama_dir, dtype=torch.float32).eval()
    whole = load(str(llama_dir), LoadOptions(stream="never", **CPU))
    budget = whole.plan.device_bytes - whole.plan.layer_bytes[0] // 2

    loaded = load(str(llama_dir), LoadOptions(max_gpu_memory=budget, **CPU))

    assert loaded.plan.streamed and loaded.plan.resident
    options = {"max_new_tokens": 12, "do_sample": False, "pad_token_id": 0}
    expected = reference.generate(INPUT_IDS, **options)
    assert torch.equal(loaded.model.generate(INPUT_IDS, **options), expected)


def test_budget_too_small_without_streaming_is_refused(llama_dir):
    with pytest.raises(PlanError, match="does not fit"):
        load(str(llama_dir), LoadOptions(stream="never", max_gpu_memory=100_000, **CPU))


def test_missing_weights_are_reported_by_name(llama_dir, tmp_path):
    from safetensors.torch import load_file, save_file

    broken = tmp_path / "broken"
    shutil.copytree(llama_dir, broken)
    for name in broken.glob("*.safetensors*"):
        name.unlink()
    state = AutoModelForCausalLM.from_pretrained(llama_dir).state_dict()
    del state["model.layers.2.mlp.up_proj.weight"]
    save_file({k: v.clone() for k, v in state.items()}, broken / "model.safetensors")
    assert load_file(broken / "model.safetensors")

    with pytest.raises(LoadError, match=r"model\.layers\.2\.mlp\.up_proj\.weight"):
        load(str(broken), LoadOptions(stream="always", **CPU))


def test_skeleton_needs_no_weights_and_keeps_tied_weights_tied(tied_dir):
    model = build_skeleton(tied_dir, torch.float32)

    assert all(p.is_meta for p in model.parameters())
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_described_shape_matches_the_real_parameter_count(llama_dir):
    real = AutoModelForCausalLM.from_pretrained(llama_dir)
    shape = describe(build_skeleton(llama_dir, torch.float32))

    counted = shape.fixed.other + sum(
        layer.other + sum(numel for numel, _ in layer.linear) for layer in shape.layers
    )
    assert counted == sum(p.numel() for p in real.parameters())
    assert len(shape.layers) == 4
    assert shape.kv_values_per_token == 4 * 2 * 2 * 32


def _placement(budgets, **options):
    from compactize.loader import choose_placement
    from compactize.memory import ModelShape, ModuleShape

    layer = ModuleShape(linear=((1_000_000, 1000),), other=1000)
    shape = ModelShape((layer,) * 10, ModuleShape((), 1000), kv_values_per_token=100)
    return choose_placement(
        shape,
        budgets,
        "none",
        LoadOptions(context=10, **options),
        torch.bfloat16,
        torch.device("cuda:0"),
    )


def test_a_model_that_fits_one_gpu_stays_on_it():
    chosen, spread = _placement([30 * 1024**2, 30 * 1024**2])

    assert not spread and not chosen.streams


def test_a_model_too_big_for_one_gpu_is_spread_over_several():
    chosen, spread = _placement([12 * 1024**2, 12 * 1024**2])

    assert spread and not chosen.streams


def test_a_model_too_big_for_all_gpus_streams_on_the_first():
    chosen, spread = _placement([6 * 1024**2, 6 * 1024**2])

    assert not spread and chosen.streams


def test_a_memory_cap_counts_what_the_process_already_holds(monkeypatch):
    from compactize import loader

    fractions = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20 * 2**30, 24 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2 * 2**30)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, device: fractions.append(f)
    )

    loader.device_budget(torch.device("cuda:0"), 10 * 2**30)

    assert fractions == [12 / 24]


def test_duplicate_weight_files_are_not_downloaded(monkeypatch, tmp_path):
    import huggingface_hub

    from compactize.loader import resolve_model

    asked = {}

    def fake(reference, **kwargs):
        asked.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)

    resolve_model("org/model")

    assert "consolidated*" in asked["ignore_patterns"]


def test_4bit_means_nf4_with_double_quantization():
    from compactize.loader import quantization_config

    config = quantization_config("4bit", torch.float16)

    assert (config.load_in_4bit, config.bnb_4bit_quant_type) == (True, "nf4")
    assert config.bnb_4bit_use_double_quant
    assert config.bnb_4bit_compute_dtype == torch.float16


def fake_gpu(monkeypatch, free, held=0):
    fractions = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * 2**30, 24 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: held * 2**30)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, device: fractions.append(f)
    )
    return fractions


def test_the_process_may_never_take_more_than_was_free(monkeypatch):
    from compactize import loader

    fractions = fake_gpu(monkeypatch, free=20, held=2)

    loader.device_budget(torch.device("cuda:0"))

    assert fractions == [22 / 24]


@pytest.mark.parametrize("platform,spare", [("win32", 2), ("linux", 1)])
def test_windows_leaves_more_gpu_memory_for_other_programs(monkeypatch, platform, spare):
    from compactize import loader

    fake_gpu(monkeypatch, free=20)
    monkeypatch.setattr(loader.sys, "platform", platform)

    assert loader.device_budget(torch.device("cuda:0")) == (20 - spare) * 2**30
