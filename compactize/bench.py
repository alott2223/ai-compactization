"""Measure load time, memory and speed, one memory mode at a time."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .generate import GenerationOptions, encode, generate
from .loader import LoadOptions, load
from .memory import format_size


def run_benchmark(
    reference: str,
    modes: list[LoadOptions],
    prompt: str,
    max_new_tokens: int,
    status: Callable[[str], None] = lambda message: None,
) -> list[dict]:
    rows = []
    for options in modes:
        row = {"quantization": options.quantization}
        loaded = None
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            loaded = load(reference, options, status)
            inputs = encode(loaded.tokenizer, [prompt])
            generate(loaded, inputs, GenerationOptions(max_new_tokens=4))  # warm up
            # Every mode generates the same number of tokens, so speeds compare fairly.
            result = generate(
                loaded,
                inputs,
                GenerationOptions(max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens),
            )
            on_gpu = loaded.device.type == "cuda"
            row.update(
                load_seconds=round(loaded.load_seconds, 2),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(loaded.device) if on_gpu else 0,
                streamed_layers=len(loaded.plan.streamed),
                layers=len(loaded.plan.layer_bytes),
                new_tokens=result.new_tokens,
                first_token_seconds=round(result.first_token_seconds, 3),
                tokens_per_second=round(result.tokens_per_second, 2),
            )
        except Exception as error:  # one mode not fitting must not lose the others
            row["error"] = str(error) or type(error).__name__
        finally:
            if loaded:
                loaded.close()
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    header = ("quantization", "load", "peak GPU", "streamed", "first token", "speed")
    table = [header]
    for row in rows:
        if "error" in row:
            table.append((row["quantization"], row["error"]))
            continue
        table.append(
            (
                row["quantization"],
                f"{row['load_seconds']:.1f} s",
                format_size(row["peak_gpu_bytes"]) if row["peak_gpu_bytes"] else "-",
                f"{row['streamed_layers']}/{row['layers']}",
                f"{row['first_token_seconds']:.2f} s",
                f"{row['tokens_per_second']:.1f} tok/s",
            )
        )
    widths = [
        max(len(line[i]) for line in table if len(line) == len(header)) for i in range(len(header))
    ]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        if len(line) == len(header)
        else f"{line[0].ljust(widths[0])}  {line[1]}"
        for line in table
    )
