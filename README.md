# ai-compactization

Run large language models on one GPU: fast when they fit, and at all when they don't.

`compactize` quantizes to 4-bit and, when the model fits, records the decode step and
replays it. When it doesn't fit, it keeps as many layers on the GPU as it can and streams
the rest from system RAM. It plans that split for you, and tells you what a model needs
before you download it. A 72B model runs on a 24 GB RTX 4090 this way, slowly.

Mixture-of-experts models (Qwen3-MoE, Mixtral, OLMoE, Granite-MoE and others) get a
cheaper trick: a token uses only a few of a layer's experts, so the rest can wait in system
RAM and only the picked ones are copied over. See [Models with experts](#models-with-experts).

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
| OLMoE-1B-7B (7B, experts) | GPU, 4.1 GB | 71 to 74 | |
| Qwen3-30B-A3B (31B, experts) | GPU, 16.4 GB | 25.6 | |
| Qwen3-30B-A3B | experts of 10 of 48 layers in RAM, 13.8 GB on the GPU | 13.7 | |
| Qwen3-30B-A3B | experts of 16 of 48 layers in RAM, 12.2 GB on the GPU | 12.8 | |
| Qwen3-30B-A3B | experts of all 48 layers in RAM, 3.8 GB on the GPU (14.3 GB RAM) | 9.2 | |

Qwen3-4B, OLMoE, Qwen3-30B-A3B and Qwen2.5-72B are the real models. The other sizes are
random weights in a real model's layout, which is enough to time it.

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

It applies to one prompt at a time, and not to streamed or 8-bit models, models with
experts in RAM, or models whose step branches on data; those run the ordinary way. Sliding
window attention (Gemma 2 and 3, Cohere 2, Mistral, Qwen2 with a window) is replayed: the
window is applied through the attention mask, which the recording builds from the current
position. It helps most with small and mid-sized models. `--no-replay` turns it off.

## Models with experts

A mixture-of-experts layer holds many feed-forward "experts" (128 in Qwen3-30B-A3B) and a
router that sends each token to a few of them (8). Most of the weights sit idle on any
one token, which is what makes it possible to load only what is needed.

`compactize` stores every layer's experts as one packed table (4-bit NF4, 8-bit, or full
precision) that a token indexes directly. Two ways to place it:

- **On the GPU** (the default when it fits): fastest, and replayed as a CUDA graph.
- **In RAM**, with a few experts per layer cached on the GPU: only the experts a token
  picks and does not already have are copied. The cache keeps the experts picked most, with
  recent use breaking ties, and the run prints how often it already had what was needed.

```sh
compactize estimate Qwen/Qwen3-30B-A3B-Instruct-2507 --target-speed 12
compactize run Qwen/Qwen3-30B-A3B-Instruct-2507 "Hello" --target-speed 12 --expert-cache 16
```

`--target-speed N` asks for the least GPU memory that is still expected to reach N tokens a
second; `--expert-cache N` sets how many experts each such layer caches (default: twice the
number a token uses); `--bandwidth GB/S` overrides the measured copy speed. The estimate
is deliberately cautious. It assumes nothing is cached and counts two costs the copies
hide:

- A layer cannot fetch its experts until its router has chosen them, so it waits for the GPU
  every token (about 1 ms).
- A model that waits like that cannot be recorded as a CUDA graph, so **every** layer
  runs step by step: 1.4 ms instead of 0.8 ms.

That is why offloading pays little near full speed: on Qwen3-30B-A3B, 4 layers in RAM
already cost 26 tok/s down to 15, and the planner will not offload anything for a target
above about 14. Experts in RAM are for fitting a model on a smaller card, not for going
faster. Models with experts always load layer by layer; `pack` refuses them for now.

**Which weights does a dense model use?** A dense model has no router, so there is nothing
to skip by choice. We measured whether tracking what it uses can stand in for one: the extra
loss on held-out text (Qwen3-4B, perplexity 10.7) when each feed-forward layer keeps only
a fraction of its neurons:

| Neurons kept | A fixed set, chosen from earlier text | The ones recent tokens used | The best ones for this token |
| --- | --- | --- | --- |
| 80% | +0.11 | +0.13 | 0.00 |
| 50% | +1.01 | +0.69 | +0.02 |
| 30% | +2.90 | +1.88 | +0.05 |

Which neurons matter depends on the token, so a tracked set cannot be trusted at any
useful size (+1 loss is garbled output). The last column shows a token really needs few
neurons, but it is chosen after computing all of them, which is exactly the work we want to
avoid; skipping the weights of the down projection that way is the one exact saving, about
a third of a feed-forward layer, and it needs a custom kernel that is not built.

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
| `estimate MODEL` | memory, streamed layers or experts in RAM, and expected speed per precision; `--gpu-memory 12GB` plans for another card |
| `pack MODEL DIR` | save a quantized copy (not for models with experts yet) |
| `bench MODEL` | load time, peak memory and speed per precision; `--json` |
| `doctor` | check the setup |

`compactize COMMAND --help` lists every option. Replies go to standard output, progress
and statistics to standard error; `--quiet` silences the latter.

## Limits

- Streaming uses one NVIDIA GPU. Without streaming, a model is spread over several GPUs
  if it needs them (this path has not been tried on real multi-GPU hardware).
- Streamed layers must fit in system RAM. `estimate` says how much that is.
- Decoder-only causal language models with a standard stack of decoder layers. The tests
  load and compare these against plain transformers: Llama, Mistral (with and without a
  window), Qwen2, Qwen2 with a window, Qwen3, Gemma, Gemma 2, Gemma 3 (also the version
  with a vision tower, run as text), Phi 3, OLMo 2, Cohere 2, Falcon, GPT-2, GPT-J, GPT-NeoX,
  OPT, Bloom, MPT, Qwen3-MoE, Mixtral, OLMoE and Granite-MoE. Others such as Gemma, Phi,
  Cohere, Granite, StarCoder 2, StableLM, SmolLM 3, GLM, Helium, Nemotron and Mamba loaded
  in a one-off check but are not in the test suite.
- Not supported: encoder-decoder models (T5), vision-language models that transformers does
  not load as a causal LM (Llava, Mistral 3, Qwen-VL), and gpt-oss (its experts use another
  layout). Each says so in a sentence.
- Models with experts: the experts of a layer must be stored one by one or stacked as
  `gate_up_proj` and `down_proj`; the offloaded cache cannot be replayed.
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
