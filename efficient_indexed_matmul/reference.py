"""Pure-PyTorch implementation of indexed_matmul1, built on torch.gather and torch.einsum.

It runs on any device and is differentiable through torch.autograd. The package uses it as the CPU kernel of the
operator, and the tests use it as the oracle of the CUDA kernels. The m rows are processed in chunks, so that the
gathered rows of x take a bounded amount of memory (about MAX_GATHERED elements) instead of b * m * o * e.
"""

import torch
from torch import Tensor

__all__ = ["indexed_matmul1_reference"]

MAX_GATHERED = 2**25  # elements of the gathered rows of one chunk: 128 MiB in float32


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    # the CUDA kernels compute in float32 for float32/float16/bfloat16 tensors, in float64 for float64 ones
    return torch.float64 if dtype == torch.float64 else torch.float32


def gather_rows(x: Tensor, I: Tensor) -> Tensor:
    """x[b, I[b, m, o], :] for x (b, n, f) and I (b, m, o): (b, m, o, f). An index outside [0, n) raises (on CUDA,
    torch.gather triggers a device-side assertion)."""
    b, m, o = I.shape
    f = x.size(2)
    index = I.reshape(b, m * o, 1).expand(b, m * o, f)
    return x.gather(1, index).reshape(b, m, o, f)


def row_chunks(m: int, rows: int) -> range:
    """Starts of the chunks of `rows` rows of m; one (empty) chunk when m = 0, so that results can be concatenated."""
    return range(0, max(m, 1), rows)


def rows_per_chunk(I: Tensor, e: int) -> int:
    """Rows of m per chunk, so that the gathered rows of x (b, chunk, o, e) take about MAX_GATHERED elements."""
    b, _, o = I.shape
    return max(1, MAX_GATHERED // max(1, b * o * e))


def _forward(x: Tensor, y: Tensor, I: Tensor) -> Tensor:
    dtype = _compute_dtype(x.dtype)
    xc, yc = x.to(dtype), y.to(dtype)
    rows = rows_per_chunk(I, x.size(2))
    out = [
        torch.einsum("bme,bmoe->bmo", yc[:, i : i + rows], gather_rows(xc, I[:, i : i + rows]))
        for i in row_chunks(I.size(1), rows)
    ]
    return torch.cat(out, dim=1).to(x.dtype)


def _backward(
    grad: Tensor, x: Tensor, y: Tensor, I: Tensor, x_requires_grad: bool, y_requires_grad: bool
) -> tuple[Tensor, Tensor]:
    """The gradients of _forward, without an autograd graph; unrequested gradients are empty (0,) tensors."""
    b, m, o = I.shape
    e = x.size(2)
    dtype = _compute_dtype(x.dtype)
    g, xc, yc = grad.to(dtype), x.to(dtype), y.to(dtype)
    rows = rows_per_chunk(I, e)
    grad_x = xc.new_zeros(x.shape) if x_requires_grad else x.new_empty(0)
    grad_y = []
    for i in row_chunks(m, rows):
        I_chunk, g_chunk = I[:, i : i + rows], g[:, i : i + rows]
        if y_requires_grad:
            grad_y.append(torch.einsum("bmo,bmoe->bme", g_chunk, gather_rows(xc, I_chunk)))
        if x_requires_grad:
            src = g_chunk[..., None] * yc[:, i : i + rows, None, :]  # (b, chunk, o, e)
            pairs = I_chunk.size(1) * o
            grad_x.scatter_add_(1, I_chunk.reshape(b, pairs, 1).expand(b, pairs, e), src.reshape(b, pairs, e))
    grad_x = grad_x.to(x.dtype)
    grad_y = torch.cat(grad_y, dim=1).to(y.dtype) if y_requires_grad else y.new_empty(0)
    return grad_x, grad_y


def indexed_matmul1_reference(x: Tensor, y: Tensor, I: Tensor) -> Tensor:
    """Same arguments and result as efficient_indexed_matmul.indexed_matmul1, in pure PyTorch (any device,
    differentiable with torch.autograd, deterministic on CPU)."""
    return _forward(x, y, I)
