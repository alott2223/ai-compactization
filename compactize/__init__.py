"""Run language models that are bigger than your GPU."""

import os

# transformers would otherwise download and run GPU "kernels" from the Hub while loading a
# model. That executes code the user did not ask for, and crashes without triton (Windows).
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# The Windows cache works without symlinks; the warning about it is noise here.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.2.0"
