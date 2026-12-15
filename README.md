# ai-compactization

Run language models that are bigger than your GPU.

`compactize` keeps as many layers on the GPU as fit and streams the rest in from
system RAM, quantized, just before each one is used. It plans that split for you,
and tells you what a model needs before you download it.

<!-- headline -->

## Install

Python 3.10 or later. Install [PyTorch for your hardware](https://pytorch.org/get-started/locally/)
first, then:

```sh
python -m pip install -e .
compactize doctor
```

`doctor` checks the GPU, the libraries and how fast memory copies to your GPU.

## Quick start

```sh
# What would it take? Downloads only the model's config, not its weights.
compactize estimate Qwen/Qwen2.5-72B-Instruct

# Answer one prompt. Precision and placement are chosen for you.
compactize run Qwen/Qwen2.5-3B-Instruct "Explain quantization in one sentence."

# Talk to it.
compactize chat Qwen/Qwen2.5-3B-Instruct
```

`python compactize.py MODEL PROMPT` still works, and `compactize MODEL PROMPT` means `run`.

## How it decides

With `--quantization auto` (the default), the first of these that fits wins:

1. full precision, all on the GPU
2. 8-bit, all on the GPU
3. 4-bit NF4, all on the GPU
4. 4-bit, with some layers streamed from system RAM

Choose for yourself with `--quantization 4bit|8bit|none` and `--stream auto|always|never`.
`--max-gpu-memory 12GB` caps GPU use, for when something else needs the card.

## How streaming works

A transformer runs its layers one after another, so they do not all have to be on the
GPU at once. Layers that fit stay there. Each remaining layer lives in one pinned buffer
in system RAM and is copied over, on a second CUDA stream, while earlier layers compute.
Weights never change, so nothing is ever copied back.

The output is the same as running the whole model on the GPU: the tests compare logits
against plain transformers + bitsandbytes for 4-bit, 8-bit and unquantized weights.

The price is speed. Every token has to move every streamed layer across PCIe, so the
limit is roughly **copy speed ÷ streamed bytes**: at 24 GB/s, 12 GB of streamed layers
allows about 2 tokens per second.

## Getting more speed from a streamed model

Each trip across the bus can produce more than one token:

| Option | What it does | Measured (4B model, every layer streamed) |
| --- | --- | --- |
| `--prompts-file f.txt` | answers many prompts at once, sharing each copy | 12 → 87 tok/s total, 8 prompts |
| `--draft SMALL_MODEL` | a small model guesses ahead, the big one checks in one pass | 12 → 17 tok/s |
| `--prompt-lookup 3` | guesses from text already in the prompt | 12 → 13 tok/s; more for edits and summaries |

`--draft` and `--prompt-lookup` handle one prompt at a time. A draft model *slows down*
a model that already fits on the GPU. With quantized weights, assisted decoding can pick
a different word than plain decoding where two are nearly tied; streaming itself does not.

## Pack once, load fast

Quantizing a large model on every start is wasted work. Save it quantized instead:

```sh
compactize pack Qwen/Qwen2.5-72B-Instruct ./qwen72b-4bit
compactize run ./qwen72b-4bit "Hello"
```

Packing holds one layer at a time, so the model may be far larger than your RAM. The
result is an ordinary bitsandbytes checkpoint that plain transformers can also load.

## Commands

| Command | Purpose |
| --- | --- |
| `run MODEL [PROMPT]` | one prompt, a `--prompts-file`, or standard input |
| `chat MODEL` | interactive; `/reset`, `/exit` |
| `estimate MODEL` | memory, streamed layers and speed limit per precision; `--gpu-memory 12GB` plans for another card |
| `pack MODEL DIR` | save a quantized copy |
| `bench MODEL` | load time, peak memory and speed per precision; `--json` |
| `doctor` | check the setup |

`compactize COMMAND --help` lists every option. Replies go to standard output, progress
and statistics to standard error; `--quiet` silences the latter.

## Limits

- Streaming uses one NVIDIA GPU. Without streaming, a model is spread over several GPUs
  if it needs them (this path has not been tried on real multi-GPU hardware).
- Streamed layers must fit in system RAM. `estimate` says how much that is.
- Text-only causal language models with a standard stack of decoder layers.
- Streaming and packing read safetensors only, and `trust_remote_code` is never enabled.
- transformers' downloadable GPU "kernels" are switched off (they run code fetched at load
  time and fail on Windows). Set `USE_HUB_KERNELS=YES` to turn them back on.
- If a Hugging Face download stalls, set `HF_HUB_DISABLE_XET=1` and run it again.

## Develop

```sh
python -m pip install -e ".[dev]"
pytest
ruff check .
```

The tests build tiny random models locally, so they need no downloads. GPU tests skip
themselves without CUDA.
