import pytest
import torch
from conftest import make_tokenizer

from compactize.generate import GenerationError, GenerationOptions, encode, generate
from compactize.loader import LoadOptions, load


@pytest.fixture(scope="module")
def tokenizer():
    return make_tokenizer()


@pytest.fixture(scope="module")
def loaded(llama_dir):
    return load(str(llama_dir), LoadOptions(device="cpu", dtype="fp32", context=128))


def test_prompts_go_through_the_chat_template(tokenizer):
    inputs = encode(tokenizer, ["hi"])

    assert tokenizer.decode(inputs["input_ids"][0]) == "[user]hi[assistant]"


def test_system_prompt_comes_first(tokenizer):
    inputs = encode(tokenizer, ["hi"], system="be brief")

    assert tokenizer.decode(inputs["input_ids"][0]) == "[system]be brief[user]hi[assistant]"


def test_raw_prompts_are_not_wrapped(tokenizer):
    inputs = encode(tokenizer, ["hi"], raw=True)

    assert tokenizer.decode(inputs["input_ids"][0]) == "hi"


def test_batches_are_padded_on_the_left(tokenizer):
    inputs = encode(tokenizer, ["a", "abcd"], raw=True)

    assert inputs["input_ids"].shape == (2, 4)
    assert inputs["attention_mask"][0].tolist() == [0, 0, 0, 1]


def test_streamed_text_matches_the_result(loaded):
    pieces = []
    options = GenerationOptions(max_new_tokens=12)

    result = generate(loaded, encode(loaded.tokenizer, ["hello"]), options, on_text=pieces.append)

    assert "".join(pieces) == result.texts[0]
    assert result.new_tokens <= 12
    assert result.prompt_tokens == len("[user]hello[assistant]")
    assert result.seconds >= result.first_token_seconds > 0


def test_sampling_is_reproducible_with_a_seed(loaded):
    options = GenerationOptions(max_new_tokens=12, temperature=1.5, seed=7)
    inputs = encode(loaded.tokenizer, ["hello"])

    first = generate(loaded, inputs, options)
    second = generate(loaded, inputs, options)

    assert first.texts == second.texts


def test_batch_returns_one_text_per_prompt(loaded):
    inputs = encode(loaded.tokenizer, ["a", "a longer prompt"])

    result = generate(loaded, inputs, GenerationOptions(max_new_tokens=5))

    assert len(result.texts) == 2


def test_asking_for_more_than_the_planned_context_is_refused(loaded):
    inputs = encode(loaded.tokenizer, ["hello"])

    with pytest.raises(GenerationError, match="--context"):
        generate(loaded, inputs, GenerationOptions(max_new_tokens=500))


def test_draft_model_gives_the_same_greedy_text(loaded, llama_dir):
    draft = load(str(llama_dir), LoadOptions(device="cpu", dtype="fp32", context=128))
    inputs = encode(loaded.tokenizer, ["hello"])
    options = GenerationOptions(max_new_tokens=10)

    with torch.inference_mode():
        plain = generate(loaded, inputs, options)
        assisted = generate(loaded, inputs, options, draft=draft)

    assert assisted.texts == plain.texts
