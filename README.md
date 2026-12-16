# ai-compactization

Run large language models on one GPU: fast when they fit, and at all when they don't.

`compactize` quantizes to 4-bit and, when the model fits, records the decode step and
replays it. When it doesn't fit, it keeps as many layers on the GPU as it can and streams
the rest from system RAM. It plans that split for you, and tells you what a model needs
before you download it. A 72B model runs on a 24 GB RTX 4090 this way, slowly.

## What speed to expect

Measured on an RTX 4090 in 4-bit, while other programs were also using the GPU:

| Model | Where it runs | Tokens per second | Without replay |
| --- | --- | --- | --- |
| Qwen3-4B | GPU | 61 | 26 |
| 8B | GPU | 52 | 31 |
| 9B | GPU | 54 | 50 |
| 13B | GPU | 36 | 36 |
| 32B | GPU | about 14 | |
| Qwen2.5-72B | 46 of 80 layers streamed | 0.8 | |

Qwen3-4B and Qwen2.5-72B are the real models. The other sizes are random weights in a
real model's layout, which is enough to time it.

**For 30 tokens per second or more, use a model that fits on the GPU: up to about 13B on a
24 GB card.** Beyond what fits, no setting gets close: every token must copy the streamed
layers over PCIe.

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

With `--quantization auto` (the default) a model is loaded in 4-bit NF4: all on the GPU if
it fits, with some layers streamed from system RAM if it does not. 4-bit is also the
fastest here:

| Same model | 4-bit | Full precision | 8-bit |
| --- | --- | --- | --- |
| Qwen3-4B, tokens per second | 68 | 40 | 7 |

Full precision and 8-bit keep more quality, so ask for them when that matters more.
Choose for yourself with `--quantization 4bit|8bit|none` and `--stream auto|always|never`.
`--max-gpu-memory 12GB` caps GPU use, for when something else needs the card. On Windows,
2 GB is left free, because GPU memory that overflows is silently moved to RAM and crawls.

## Replay

One token of a model launches hundreds of small GPU operations, each with Python overhead
in front of it. When a whole model is on one GPU, `compactize` records that step as a CUDA
graph and replays it for every later token. transformers still does the sampling, stopping
and streaming. The tests check the replayed scores against a full pass.

It applies to one prompt at a time, and not to streamed or 8-bit models, sliding-window
attention, or models whose step branches on data; those run the ordinary way. It helps
most with small and mid-sized models. `--no-replay` turns it off.

## How streaming works

A transformer runs its layers one after another, so they do not all have to be on the
GPU at once. Layers that fit stay there. Each remaining layer lives in one pinned buffer
in system RAM and is copied over, on a second CUDA stream, while earlier layers compute.
Weights never change, so nothing is ever copied back.

The output is the same as running the whole model on the GPU: the tests compare logits
against plain transformers + bitsandbytes for 4-bit, 8-bit and unquantized weights.

The price is speed. Every token has to move every streamed layer across PCIe, so the
limit is roughly **copy speed ÷ streamed bytes**: at 24 GB/s, 12 GB of streamed layers
allows about 2 tokens per second. Qwen2.5-72B streams 21 GB, loads in about two minutes
and writes 0.8 tokens per second.

## Getting more speed from a streamed model

Each trip across the bus can produce more than one token:

| Option | What it does | Measured (4B model, every layer streamed) |
| --- | --- | --- |
| `--prompts-file f.txt` | answers many prompts at once, sharing each copy | 12 → 87 tok/s total, 8 prompts |
| `--draft SMALL_MODEL` | a small model guesses ahead, the big one checks in one pass | 12 → 17 tok/s |
| `--prompt-lookup 3` | guesses from text already in the prompt | 12 → 13 tok/s; more for edits and summaries |

`--draft` and `--prompt-lookup` handle one prompt at a time. A draft model *slows down*
a model that already fits on the GPU, and turns replay off. With quantized weights, assisted decoding can pick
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
