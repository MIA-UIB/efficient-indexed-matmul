"""Indexed matrix multiplications of Neural Nearest Neighbors Networks (Plötz & Roth, NeurIPS 2018): a PyTorch custom
operator (CUDA kernels on the LibTorch stable ABI, a pure-PyTorch CPU implementation) and a pure-PyTorch function.
See indexed_matmul1 and indexed_matmul2 for the semantics."""

from pathlib import Path

import torch

_library = Path(__file__).with_name("_C.abi3.so")
if not _library.is_file():
    raise ImportError(
        f"{_library} is missing: efficient_indexed_matmul was not built (see the README, Building from source)"
    )
torch.ops.load_library(str(_library))  # the operator schemas and their CUDA kernels

from .ops import indexed_matmul1, indexed_matmul2  # noqa: E402
from .reference import indexed_matmul1_reference  # noqa: E402

__all__ = ["indexed_matmul1", "indexed_matmul1_reference", "indexed_matmul2"]
