"""Replaying a recorded decode step must give what the ordinary loop gives, only faster."""

import logging
import warnings

import pytest
import torch
from conftest import INPUT_IDS

from compactize.generate import GenerationOptions, encode, generate
from compactize.loader import LoadOptions, load
from compactize.replay import replaying

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def load_tiny(directory, **options):
    settings = {"quantization": "none", "dtype": "fp32", "context": 128, **options}
    return load(str(directory), LoadOptions(**settings))


def reply(loaded, replay, prompt="hello there", **options):
    settings = {"max_new_tokens": 24, "min_new_tokens": 24, "replay": replay, **options}
    return generate(loaded, encode(loaded.tokenizer, [prompt]), GenerationOptions(**settings))


@pytest.mark.parametrize("model_dir", ["llama_dir", "tied_dir", "gpt2_dir"])
def test_replayed_generation_writes_the_same_text(model_dir, request):
    loaded = load_tiny(request.getfixturevalue(model_dir))
    own_forward = loaded.model.__dict__.get("forward")

    plain, replayed = reply(loaded, False), reply(loaded, True)

    assert (plain.replayed, replayed.replayed) == (False, True)
    assert replayed.texts == plain.texts
    assert loaded.model.__dict__.get("forward") is own_forward  # nothing left patched


def test_a_second_reply_of_another_length_is_replayed_too(llama_dir):
    loaded = load_tiny(llama_dir)
    reply(loaded, True)
    longer = "a much longer prompt than the first one"

    result = reply(loaded, True, prompt=longer, max_new_tokens=40, min_new_tokens=40)

    assert result.replayed
    assert result.texts == reply(loaded, False, longer, max_new_tokens=40, min_new_tokens=40).texts


def test_sampling_is_unchanged_by_replay(llama_dir):
    loaded = load_tiny(llama_dir)
    sampled = {"temperature": 1.0, "top_p": 0.9, "seed": 7}

    assert reply(loaded, True, **sampled).texts == reply(loaded, False, **sampled).texts


def test_replayed_4bit_scores_match_a_full_pass(llama_dir):
    loaded = load_tiny(llama_dir, quantization="4bit")
    ids = torch.cat([INPUT_IDS, INPUT_IDS.flip(1)], dim=1).cuda()
    prompt = 5

    with torch.inference_mode():
        full = loaded.model(ids, use_cache=False).logits[0, prompt - 1 :]
        with replaying(loaded.model, ids.shape[1]) as replayer:
            step = {replayer.cache_argument: replayer.cache, "use_cache": True}
            rows = [loaded.model(ids[:, :prompt], **step).logits[0, -1]]
            for index in range(prompt, ids.shape[1]):
                rows.append(loaded.model(ids[:, index : index + 1], **step).logits[0, -1].clone())

    assert replayer.replays == ids.shape[1] - prompt - 2  # not the warm-up and check steps
    assert torch.allclose(torch.stack(rows).float(), full.float(), atol=1e-4)


def test_a_step_that_cannot_be_recorded_falls_back(llama_dir):
    loaded = load_tiny(llama_dir)
    sampled = {"temperature": 1.0, "seed": 3}  # sampling: the GPU's generator must survive
    expected = reply(loaded, False, **sampled).texts

    def read_a_value(module, args):
        args[0].sum().item()  # waits for the GPU to answer, which a recording cannot do

    handle = loaded.model.model.layers[1].register_forward_pre_hook(read_a_value)
    result = reply(loaded, True, **sampled)
    handle.remove()

    assert not result.replayed
    assert result.texts == expected
    assert reply(loaded, True, **sampled).texts == expected  # and recording still works
    assert torch.randn(4, device="cuda").shape == (4,)


@pytest.mark.parametrize("options", [{"stream": "always"}, {"quantization": "8bit"}])
def test_streamed_and_8bit_models_are_not_replayed(llama_dir, options):
    loaded = load_tiny(llama_dir, **options)

    assert not reply(loaded, True).replayed
    loaded.close()


def test_replay_adds_no_warnings(llama_dir):
    loaded = load_tiny(llama_dir)
    always = torch.is_warn_always_enabled()
    torch.set_warn_always(True)  # some warnings otherwise show only once per process
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reply(loaded, True)
    finally:
        torch.set_warn_always(always)

    messages = [str(warning.message) for warning in caught]
    assert not [m for m in messages if "past_key_values" in m or "Synchronization" in m]


def test_the_step_scans_only_as_much_cache_as_it_needs(llama_dir, monkeypatch):
    # Every cache entry is read at every step, so room for a long reply must not cost speed.
    monkeypatch.setattr("compactize.replay.FIRST_CAPACITY", 16)
    loaded = load_tiny(llama_dir)
    ids = INPUT_IDS.repeat(1, 6).cuda()  # 48 tokens: outgrows 16, then 32

    with torch.inference_mode():
        full = loaded.model(ids, use_cache=False).logits[0, 4:]
        with replaying(loaded.model, 128) as replayer:
            step = {replayer.cache_argument: replayer.cache, "use_cache": True}
            rows, seen = [loaded.model(ids[:, :5], **step).logits[0, -1]], []
            for index in range(5, ids.shape[1]):
                rows.append(loaded.model(ids[:, index : index + 1], **step).logits[0, -1].clone())
                seen.append(replayer.capacity)

    assert (seen[1], seen[-1]) == (16, 64)
    assert torch.allclose(torch.stack(rows).float(), full.float(), atol=1e-4)


def test_replay_logs_no_deprecation_messages(llama_dir):
    loaded = load_tiny(llama_dir)
    logging.Logger.warning_once.cache_clear()  # transformers otherwise says each thing once
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logging.getLogger("transformers").addHandler(handler)
    try:
        reply(loaded, True)
    finally:
        logging.getLogger("transformers").removeHandler(handler)

    assert not [message for message in messages if "past_key_values" in message]


WINDOWED = [
    "gemma2",
    "gemma3",
    "gemma3-with-vision",
    "cohere2",
    "qwen2-sliding-window",
    "mistral-sliding-window",
]


@pytest.mark.parametrize("name", WINDOWED)
def test_a_model_with_a_sliding_window_is_replayed_and_writes_the_same_text(name, tmp_path_factory):
    from test_architectures import CASES, build

    directory = build(name, tmp_path_factory.mktemp(name))
    loaded = load_tiny(directory)
    long_reply = {"max_new_tokens": 48, "min_new_tokens": 48}  # far past the window of 8

    plain = reply(loaded, False, **long_reply)
    replayed = reply(loaded, True, **long_reply)

    assert name in CASES
    assert replayed.replayed
    assert replayed.texts == plain.texts
