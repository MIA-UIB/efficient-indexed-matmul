"""Python API and registrations of the efficient_indexed_matmul operators.

The schemas and the CUDA kernels of indexed_matmul1 come from the compiled extension (csrc/), loaded by __init__.py.
This module registers what the LibTorch stable ABI leaves to Python: the CPU kernels (the pure-PyTorch reference),
the fake kernels used by torch.compile, and the autograd formula. indexed_matmul2 is plain PyTorch.
"""

import warnings

import torch
from torch import Tensor

from . import reference

__all__ = ["indexed_matmul1", "indexed_matmul2"]

_ops = torch.ops.efficient_indexed_matmul
_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)


def indexed_matmul1(x: Tensor, y: Tensor, I: Tensor) -> Tensor:
    """Dot products of every row of y with the rows of x selected by I: the distances (up to the norms) between query
    and database items of a Neural Nearest Neighbors block (Plötz & Roth, NeurIPS 2018, sec. 3.3), without building
    the (b, m, o, e) tensor of gathered rows.

        out[b, m, o] = sum_e y[b, m, e] * x[b, I[b, m, o], e]

    Args:
        x: (b, n, e) database items, float32, float64, float16 or bfloat16.
        y: (b, m, e) query items, the dtype of x.
        I: (b, m, o) int64 indices into the n rows of x: the o candidates of every query. Every index must be in
            [0, n): an index outside raises on CPU and triggers a device-side assertion on CUDA ("device-side assert
            triggered", after which the CUDA context is unusable).

    Returns:
        (b, m, o), the dtype of x.

    Notes:
        - CUDA kernels accumulate in float32 (float64 for float64 tensors); CPU tensors use the pure-PyTorch
          reference (indexed_matmul1_reference), which gathers the rows in chunks of bounded memory.
        - Differentiable w.r.t. x and y (first derivatives only). On CUDA the gradient w.r.t. x uses atomic
          additions, so it is not bitwise deterministic: with torch.use_deterministic_algorithms(True) its computation
          raises (or warns, with warn_only=True).
        - Supports torch.compile (fake kernels are registered) and torch.library.opcheck.
    """
    return _ops.indexed_matmul1.default(x, y, I)


def _check_arguments(x: Tensor, y: Tensor, I: Tensor) -> None:
    """The checks of the CUDA kernels (csrc/cuda/matmul_kernel.cu, check_arguments), for the fake and CPU kernels."""
    torch._check(x.dim() == 3, lambda: f"indexed_matmul1: x must be 3D (b, n, e), got {x.dim()}D")
    torch._check(y.dim() == 3, lambda: f"indexed_matmul1: y must be 3D (b, m, e), got {y.dim()}D")
    torch._check(I.dim() == 3, lambda: f"indexed_matmul1: I must be 3D (b, m, o), got {I.dim()}D")
    torch._check(
        x.device == y.device == I.device, lambda: "indexed_matmul1: x, y and I must be on the same device"
    )
    torch._check(x.dtype in _DTYPES, lambda: f"indexed_matmul1: unsupported dtype {x.dtype}")
    torch._check(y.dtype == x.dtype, lambda: "indexed_matmul1: y must have the dtype of x")
    torch._check(I.dtype == torch.int64, lambda: f"indexed_matmul1: I must be int64, got {I.dtype}")
    torch._check(
        x.size(0) == y.size(0) == I.size(0),
        lambda: f"indexed_matmul1: batch sizes differ: x {x.size(0)}, y {y.size(0)}, I {I.size(0)}",
    )
    torch._check(y.size(2) == x.size(2), lambda: f"indexed_matmul1: y has {y.size(2)} features, x has {x.size(2)}")
    torch._check(I.size(1) == y.size(1), lambda: f"indexed_matmul1: I has {I.size(1)} rows, y has {y.size(1)}")


def _check_backward_arguments(grad: Tensor, x: Tensor, y: Tensor, I: Tensor) -> None:
    _check_arguments(x, y, I)
    torch._check(
        grad.shape == I.shape, lambda: "indexed_matmul1_backward: grad must have the shape of the output (b, m, o)"
    )
    torch._check(grad.dtype == x.dtype, lambda: "indexed_matmul1_backward: grad must have the dtype of x")
    torch._check(grad.device == x.device, lambda: "indexed_matmul1_backward: grad must be on the device of x")


def _check_indices(I: Tensor, n: int) -> None:
    """Indices outside [0, n) (the CUDA kernels assert on the device)."""
    if I.numel() > 0:
        low, high = (v.item() for v in torch.aminmax(I))
        torch._check_index(
            0 <= low and high < n, lambda: f"indexed_matmul1: I has indices in [{low}, {high}], outside [0, {n})"
        )


@torch.library.register_fake("efficient_indexed_matmul::indexed_matmul1")
def _(x, y, I):
    _check_arguments(x, y, I)
    return x.new_empty(I.shape)


@torch.library.register_fake("efficient_indexed_matmul::indexed_matmul1_backward")
def _(grad, x, y, I, x_requires_grad, y_requires_grad):
    _check_backward_arguments(grad, x, y, I)
    grad_x = x.new_empty(x.shape if x_requires_grad else (0,))
    grad_y = y.new_empty(y.shape if y_requires_grad else (0,))
    return grad_x, grad_y


# CPU kernels: the pure-PyTorch reference, after the checks of the CUDA kernels. Autocast is disabled inside: the
# kernels are made of torch ops, which an enclosing autocast region (e.g. a backward called inside it) would cast.
@torch.library.register_kernel("efficient_indexed_matmul::indexed_matmul1", "cpu")
def _(x, y, I):
    _check_arguments(x, y, I)
    _check_indices(I, x.size(1))
    with torch.autocast("cpu", enabled=False):
        return reference._forward(x, y, I)


@torch.library.register_kernel("efficient_indexed_matmul::indexed_matmul1_backward", "cpu")
def _(grad, x, y, I, x_requires_grad, y_requires_grad):
    _check_backward_arguments(grad, x, y, I)
    _check_indices(I, x.size(1))
    with torch.autocast("cpu", enabled=False):
        return reference._backward(grad, x, y, I, x_requires_grad, y_requires_grad)


def _alert_not_deterministic(device: torch.device):
    """torch.use_deterministic_algorithms: the CUDA gradient w.r.t. x adds with atomics in arbitrary order."""
    if device.type == "cuda" and torch.are_deterministic_algorithms_enabled():
        message = (
            "indexed_matmul1_backward (gradient w.r.t. x) does not have a deterministic CUDA implementation: it "
            "accumulates with atomic additions"
        )
        if torch.is_deterministic_algorithms_warn_only_enabled():
            warnings.warn(message, stacklevel=2)
        else:
            raise RuntimeError(message)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    x, y, I = ctx.saved_tensors
    x_requires_grad, y_requires_grad = ctx.needs_input_grad[:2]
    grad_x = grad_y = None
    if x_requires_grad or y_requires_grad:
        if x_requires_grad:
            _alert_not_deterministic(x.device)
        grad_x, grad_y = _ops.indexed_matmul1_backward.default(grad, x, y, I, x_requires_grad, y_requires_grad)
    return grad_x if x_requires_grad else None, grad_y if y_requires_grad else None, None


torch.library.register_autograd("efficient_indexed_matmul::indexed_matmul1", _backward, setup_context=_setup_context)
# Under autocast, x and y of different dtypes are both cast to float32 (as deform_neighbourhood_sampling and
# torchvision's deform_conv2d).
for _device_type in ("cuda", "cpu"):
    torch.library.register_autocast("efficient_indexed_matmul::indexed_matmul1", _device_type, torch.float32)


def _no_double_backward(ctx, *grads):
    raise RuntimeError("indexed_matmul1 supports first derivatives only (no double backward)")


torch.library.register_autograd("efficient_indexed_matmul::indexed_matmul1_backward", _no_double_backward)


def indexed_matmul2(x: Tensor, y: Tensor, I: Tensor, chunk_size: int | None = None) -> Tensor:
    """Weighted sums of the rows of x selected by I, one per weight column k: the aggregation of the k continuous
    nearest neighbours of a Neural Nearest Neighbors block (Plötz & Roth, NeurIPS 2018, sec. 3.2, eq. 6).

        out[b, m, f, k] = sum_o y[b, m, o, k] * x[b, I[b, m, o], f]

    Plain PyTorch (torch.gather + torch.einsum), so it runs on any device and dtype. The m rows are processed in
    chunks of chunk_size rows: the gathered rows of x take b * chunk_size * o * f elements (twice that in the
    backward), and the cost is O(b * m * o * f * k), independent of n.

    Args:
        x: (b, n, f) database items.
        y: (b, m, o, k) weights, the dtype of x.
        I: (b, m, o) int64 indices into the n rows of x, in [0, n) (an index outside raises; on CUDA, torch.gather
            triggers a device-side assertion).
        chunk_size: rows of m per chunk; None (default) chooses it so that a chunk gathers about 2^25 elements
            (128 MiB in float32).

    Returns:
        (b, m, f, k), the dtype of x.

    Notes:
        - Differentiable w.r.t. x and y. Autograd keeps only x, y and I: the backward gathers the rows again, chunk
          by chunk, with differentiable operations, so higher derivatives work too.
        - The gradient w.r.t. x is a scatter_add_, accumulated in float32 for float16/bfloat16 tensors: on CUDA its
          float additions run in arbitrary order, except under torch.use_deterministic_algorithms(True), where
          PyTorch uses a deterministic implementation.
        - Under torch.autocast, x and y are cast to float32 (as indexed_matmul1).
        - Supports torch.compile.
    """
    # plain checks: torch.compile cannot trace torch._check messages that capture tensors
    if x.dim() != 3 or y.dim() != 4 or I.dim() != 3:
        raise RuntimeError(f"indexed_matmul2: x, y and I must be 3D, 4D and 3D, got {x.dim()}D, {y.dim()}D, {I.dim()}D")
    if not x.device == y.device == I.device:
        raise RuntimeError("indexed_matmul2: x, y and I must be on the same device")
    if torch.is_autocast_enabled(x.device.type):  # like indexed_matmul1 under autocast: float32
        x, y = x.float(), y.float()
    if y.dtype != x.dtype:
        raise RuntimeError(f"indexed_matmul2: y must have the dtype of x, got {y.dtype} and {x.dtype}")
    if I.dtype != torch.int64:
        raise RuntimeError(f"indexed_matmul2: I must be int64, got {I.dtype}")
    if not x.size(0) == y.size(0) == I.size(0) or y.shape[1:3] != I.shape[1:]:
        raise RuntimeError(
            f"indexed_matmul2: x {tuple(x.shape)}, y {tuple(y.shape)} and I {tuple(I.shape)} do not match"
        )
    if chunk_size is None:
        chunk_size = reference.rows_per_chunk(I, x.size(2))
    if chunk_size <= 0:
        raise RuntimeError(f"indexed_matmul2: chunk_size must be positive, got {chunk_size}")
    return _IndexedMatmul2.apply(x, y, I, chunk_size)


def _indexed_matmul2_forward(x: Tensor, y: Tensor, I: Tensor, chunk_size: int) -> Tensor:
    out = [
        torch.einsum("bmok,bmof->bmfk", y[:, i : i + chunk_size], reference.gather_rows(x, I[:, i : i + chunk_size]))
        for i in reference.row_chunks(I.size(1), chunk_size)
    ]
    return torch.cat(out, dim=1)


def _indexed_matmul2_backward(
    grad: Tensor, x: Tensor, y: Tensor, I: Tensor, chunk_size: int, x_requires_grad: bool, y_requires_grad: bool
) -> tuple[Tensor | None, Tensor | None]:
    """grad_x[b, i, f] = sum_{(m, o) : I[b, m, o] = i} sum_k y[b, m, o, k] * grad[b, m, f, k] and
    grad_y[b, m, o, k] = sum_f grad[b, m, f, k] * x[b, I[b, m, o], f], chunk by chunk, with differentiable ops."""
    b, f = x.size(0), x.size(2)
    # grad_x adds up to m * o terms per row: in float32 for 16-bit tensors (on CUDA, scatter_add_ rounds every atomic
    # addition to the dtype of its destination), then one rounding
    acc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    grad_x = x.new_zeros(x.shape, dtype=acc_dtype) if x_requires_grad else None
    grad_y = []
    for i in reference.row_chunks(I.size(1), chunk_size):
        I_chunk, grad_chunk = I[:, i : i + chunk_size], grad[:, i : i + chunk_size]
        if y_requires_grad:
            grad_y.append(torch.einsum("bmfk,bmof->bmok", grad_chunk, reference.gather_rows(x, I_chunk)))
        if x_requires_grad:
            src = torch.einsum("bmok,bmfk->bmof", y[:, i : i + chunk_size], grad_chunk)
            pairs = I_chunk.size(1) * I_chunk.size(2)
            grad_x.scatter_add_(1, I_chunk.reshape(b, pairs, 1).expand(b, pairs, f), src.reshape(b, pairs, f).to(acc_dtype))
    grad_x = grad_x.to(x.dtype) if x_requires_grad else None
    return grad_x, torch.cat(grad_y, dim=1) if y_requires_grad else None


class _IndexedMatmul2(torch.autograd.Function):
    """Saves only x, y and I: plain autograd through the forward would keep every gathered chunk, b * m * o * f
    elements in total."""

    @staticmethod
    def forward(x: Tensor, y: Tensor, I: Tensor, chunk_size: int) -> Tensor:
        # in the dtype of x and y, also inside an autocast region (whose einsum would otherwise return another dtype,
        # and break the backward)
        with torch.autocast(x.device.type, enabled=False):
            return _indexed_matmul2_forward(x, y, I, chunk_size)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, y, I, ctx.chunk_size = inputs
        ctx.save_for_backward(x, y, I)

    @staticmethod
    def backward(ctx, grad):
        x, y, I = ctx.saved_tensors
        with torch.autocast(x.device.type, enabled=False):
            grad_x, grad_y = _indexed_matmul2_backward(
                grad.to(x.dtype), x, y, I, ctx.chunk_size, *ctx.needs_input_grad[:2]
            )
        return grad_x, grad_y, None, None
