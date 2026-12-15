"""Report whether this machine can run quantized and streamed models."""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from importlib import metadata

from . import __version__
from .memory import format_size
from .system import available_ram


def copy_speed(device="cuda", size: int = 256 * 1024**2) -> float:
    """Measured host-to-device copy speed in GB/s; this is what limits streaming."""
    import torch

    source = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    source.to(device)  # warm up
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(4):
        source.to(device, non_blocking=True)
    torch.cuda.synchronize()
    return 4 * size / (time.perf_counter() - started) / 1e9


def _smoke_test_quantization() -> str:
    import bitsandbytes as bnb
    import torch

    layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type="nf4").to("cuda")
    layer(torch.ones(1, 64, dtype=torch.float16, device="cuda"))
    return "4-bit works"


def diagnose(write: Callable[[str], None]) -> int:
    """Print the findings; return 0 only if GPU quantization is ready."""
    write(f"compactize {__version__}, Python {platform.python_version()}, {platform.system()}")
    for package in ("torch", "transformers", "accelerate", "bitsandbytes"):
        try:
            write(f"{package:13} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            write(f"{package:13} NOT INSTALLED")

    ram = available_ram()
    write(f"RAM free      {format_size(ram) if ram else 'unknown'}")

    try:
        import torch
    except ImportError:
        write("torch cannot be imported: install it from https://pytorch.org/get-started/locally/")
        return 1
    if not torch.cuda.is_available():
        write("GPU           none visible to torch: models run on the CPU, without streaming")
        return 1

    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        write(
            f"GPU {index}         {torch.cuda.get_device_name(index)}, "
            f"{format_size(free)} free of {format_size(total)}"
        )
    write(f"copy speed    {copy_speed():.1f} GB/s host to GPU")
    try:
        write(f"quantization  {_smoke_test_quantization()}")
    except Exception as error:  # report whatever bitsandbytes says is wrong
        write(f"quantization  FAILED: {error}")
        return 1
    return 0
