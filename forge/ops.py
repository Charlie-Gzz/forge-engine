"""Forge's CUDA ops (`forge/_ops.so`, built from ops/), registered with PyTorch as torch.ops.forge.*."""

from __future__ import annotations

from pathlib import Path

ABI_VERSION = 6  # must equal abi_version() in ops/registration.cpp
_LIB = Path(__file__).with_name("_ops.so")
_loaded = False


def load():
    """Load the library once and return the `torch.ops.forge` namespace."""
    global _loaded
    import torch

    if not _loaded:
        if not _LIB.exists():
            raise ImportError("forge/_ops.so is not built: run `python -m forge.dev build` in the dev container")
        torch.ops.load_library(str(_LIB))
        _loaded = True
        built = torch.ops.forge.abi_version()
        if built != ABI_VERSION:
            raise ImportError(f"forge/_ops.so is stale (ABI {built}, expected {ABI_VERSION}): rebuild it")
    return torch.ops.forge
