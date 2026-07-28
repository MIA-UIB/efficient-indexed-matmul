import torch
from torch import Tensor

__all__ = ["indexed_matmul1", "indexed_matmul2"]


def indexed_matmul1(x: Tensor, y: Tensor, I: Tensor) -> Tensor:
    return torch.ops.efficient_indexed_matmul.indexed_matmul1.default(x, y, I)


@torch.library.register_fake("efficient_indexed_matmul::indexed_matmul1")
def _indexed_matmul1_fake(x, y, I):
    torch._check(x.ndimension() == 3)
    torch._check(y.ndimension() == 3)
    torch._check(I.ndimension() == 3)
    torch._check(x.size(0) == y.size(0) == I.size(0))
    torch._check(y.size(1) == I.size(1))
    torch._check(x.size(2) == y.size(2))
    torch._check(I.dtype == torch.int64)
    torch._check(x.dtype == y.dtype)
    return torch.empty(
        (I.size(0), I.size(1), I.size(2)), dtype=x.dtype, device=x.device
    )


def _indexed_matmul1_backward(ctx, grad):
    x, y, I = ctx.saved_tensors
    grad_x, grad_y = None, None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        grad_x, grad_y = (
            torch.ops.efficient_indexed_matmul.indexed_matmul1_backward.default(
                grad.contiguous(), x, y, I
            )
        )
    return grad_x, grad_y, None


def _indexed_matmul1_setup_context(ctx, inputs, output):
    x, y, I = inputs
    saved_x, saved_y, saved_I = None, None, None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        saved_x = x
        saved_y = y
        saved_I = I
    ctx.save_for_backward(saved_x, saved_y, saved_I)


torch.library.register_autograd(
    "efficient_indexed_matmul::indexed_matmul1",
    _indexed_matmul1_backward,
    setup_context=_indexed_matmul1_setup_context,
)


@torch.library.register_fake("efficient_indexed_matmul::indexed_matmul1_backward")
def _indexed_matmul1_backward_fake(grad, x, y, I):
    grad_x = torch.empty_like(x)
    grad_y = torch.empty_like(y)
    return grad_x, grad_y


def indexed_matmul2(x: Tensor, y: Tensor, I: Tensor, chunk_size: int = 256) -> Tensor:
    return _IndexedMatmul2.apply(x, y, I, chunk_size)


class _IndexedMatmul2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, I, chunk_size):
        ctx.chunk_size = chunk_size
        ctx.save_for_backward(x, y, I)

        b, m, o, k = y.shape
        n, e = x.shape[1:3]
        x_interm = x.view(b, 1, n, e).detach()
        z_chunks = []
        for m_offset in range(0, m, chunk_size):
            this_chunk = min(chunk_size, m - m_offset)
            I_chunk = I[:, m_offset : m_offset + this_chunk, :]
            y_chunk = y[:, m_offset : m_offset + this_chunk, :, :]

            If = I_chunk.view(b, 1, this_chunk, o).expand(b, k, this_chunk, o)
            y_full = torch.zeros(b, k, this_chunk, n, device=x.device, dtype=x.dtype)
            y_full = y_full.scatter_add(
                src=y_chunk.permute(0, 3, 1, 2), index=If, dim=3
            )
            z_interm = torch.cat(
                [
                    torch.matmul(y_full[:, i_k : i_k + 1, :, :], x_interm)
                    for i_k in range(k)
                ],
                1,
            )
            z_chunk = z_interm.permute(0, 2, 3, 1)
            z_chunks.append(z_chunk)
        z = torch.cat(z_chunks, 1)
        return z

    @staticmethod
    def backward(ctx, grad):
        x, y, I = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        b, m, o, k = y.shape
        n, e = x.shape[1:3]
        x_interm = x.view(b, 1, n, e).detach()
        grad_x = torch.zeros_like(x)
        grad_y_chunks = []

        for m_offset in range(0, m, chunk_size):
            this_chunk = min(chunk_size, m - m_offset)
            I_chunk = I[:, m_offset : m_offset + this_chunk, :]
            y_chunk = y[:, m_offset : m_offset + this_chunk, :, :]
            grad_chunk = grad[:, m_offset : m_offset + this_chunk, :, :].permute(
                0, 3, 2, 1
            )

            If = I_chunk.view(b, 1, this_chunk, o).expand(b, k, this_chunk, o)
            y_full = torch.zeros(b, k, this_chunk, n, device=x.device, dtype=x.dtype)
            y_full = y_full.scatter_add(
                src=y_chunk.permute(0, 3, 1, 2), index=If, dim=3
            )

            for i_k in range(k):
                grad_x += torch.matmul(
                    grad_chunk[:, i_k, :, :], y_full[:, i_k, :, :]
                ).permute(0, 2, 1)

            grad_y_full = torch.cat(
                [
                    torch.matmul(x_interm, grad_chunk[:, i_k : i_k + 1, :, :])
                    for i_k in range(k)
                ],
                1,
            )
            grad_y_chunk = grad_y_full.gather(2, If.permute(0, 1, 3, 2)).permute(
                0, 3, 2, 1
            )
            grad_y_chunks.append(grad_y_chunk)

        grad_y = torch.cat(grad_y_chunks, 1)
        return grad_x, grad_y, None, None
