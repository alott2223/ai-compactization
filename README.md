# ai-compactization

A small command-line runner for causal language models. It defaults to 4-bit
NF4 weights to reduce model-weight VRAM use, supports 8-bit or full-precision
loading, and enables automatic device placement, SDPA attention, and the
generation KV cache.

## Install

Use Python 3.10 or later. Install PyTorch using the command appropriate for your
hardware from [the PyTorch selector](https://pytorch.org/get-started/locally/),
then install the remaining requirements:

```sh
python -m pip install -r requirements.txt
```

4-bit and 8-bit loading use bitsandbytes. GPU support depends on the installed
PyTorch/CUDA build and hardware; 4-bit GPU inference is the default.

## Run

```sh
python compactize.py Qwen/Qwen2.5-3B-Instruct "Explain quantization in one sentence."
```

Choose another loading mode or limit generation length:

```sh
python compactize.py Qwen/Qwen2.5-3B-Instruct "Hello" --quantization 8bit
python compactize.py Qwen/Qwen2.5-3B-Instruct "Hello" --quantization none --dtype bfloat16
python compactize.py Qwen/Qwen2.5-3B-Instruct "Hello" --max-new-tokens 64
```

Quantization can reduce memory use substantially, but whether it improves
generation speed depends on the model, GPU, and workload.

Run the unit tests with:

```sh
python -m unittest
```
