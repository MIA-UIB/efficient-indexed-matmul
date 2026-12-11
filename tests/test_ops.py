"""Tests of indexed_matmul1 (registration (opcheck), CUDA kernels against the pure-PyTorch reference, gradients,
dtypes, layouts, edge cases, index bounds, torch.compile and determinism) and of indexed_matmul2 (against a naive
implementation, higher derivatives, torch.compile). CUDA tests are skipped without a GPU."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch.library import opcheck

import efficient_indexed_matmul
from efficient_indexed_matmul import indexed_matmul1, indexed_matmul1_reference, indexed_matmul2, reference

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]

# (b, n, m, e, o): the CUDA forward kernel uses 1, 4, 8 and 32 lanes per output for these e
CONFIGS = [
    (1, 1, 1, 1, 1),
    (2, 7, 5, 3, 4),
    (3, 50, 40, 37, 9),
    (2, 30, 45, 64, 17),
    (1, 100, 20, 1030, 5),
    (2, 9, 300, 20, 3),  # n < m: many repeated indices (contended atomics in the gradient w.r.t. x)
]


def make_inputs(b, n, m, e, o, *, device, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, e, generator=g)
    y = torch.randn(b, m, e, generator=g)
    I = torch.randint(0, max(n, 1), (b, m, o), generator=g)
    return x.to(device, dtype), y.to(device, dtype), I.to(device)


def forward_backward(fn, x, y, I, grad=None, seed=1):
    """Output and gradients w.r.t. x and y for a random output gradient (or the given one, cast to the output)."""
    x = x.detach().requires_grad_()
    y = y.detach().requires_grad_()
    out = fn(x, y, I)
    if grad is None:
        grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed))
    out.backward(grad.to(out))
    return out.detach(), x.grad, y.grad


def max_relative_error(a, b):
    """max |a - b| relative to max |b|."""
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


# Many repeated indices (n = 4 rows for m * o = 32000 pairs) in reduced precision, against float64 on the same rounded
# values. Tolerances relative to max |ref|, about twice the rounding error of the dtype (measured: at most ~4.5e-4
# for float16 and ~3.9e-3 for bfloat16).
REDUCED_PRECISION = [(torch.float16, 1e-3), (torch.bfloat16, 8e-3)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", CONFIGS)
def test_opcheck(device, config):
    x, y, I = make_inputs(*config, device=device)
    for requires_grad in [(True, True), (True, False), (False, True), (False, False)]:
        opcheck(
            torch.ops.efficient_indexed_matmul.indexed_matmul1.default,
            (x.clone().requires_grad_(requires_grad[0]), y.clone().requires_grad_(requires_grad[1]), I),
        )


@cuda
@pytest.mark.parametrize("config", CONFIGS)
def test_cuda_matches_reference_float64(config):
    x, y, I = make_inputs(*config, device="cuda", dtype=torch.float64)
    got = forward_backward(indexed_matmul1, x, y, I)
    want = forward_backward(indexed_matmul1_reference, x, y, I)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("config", CONFIGS)
def test_cpu_matches_reference(config):
    """The CPU kernels (the reference behind the operator, with its own backward) against autograd of the reference."""
    x, y, I = make_inputs(*config, device="cpu", dtype=torch.float64)
    got = forward_backward(indexed_matmul1, x, y, I)
    want = forward_backward(indexed_matmul1_reference, x, y, I)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@cuda
@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.float16, 2e-3), (torch.bfloat16, 1.6e-2)])
@pytest.mark.parametrize("config", CONFIGS[1:5])
def test_cuda_dtypes(config, dtype, tol):
    """Reduced precision against the float64 reference on the same (rounded) values: the kernels accumulate in
    float32, so the error is essentially the rounding of the results to the storage dtype."""
    x, y, I = make_inputs(*config, device="cuda", dtype=dtype)
    grad = torch.randn(I.shape, generator=torch.Generator().manual_seed(1)).to("cuda", dtype)
    got = forward_backward(indexed_matmul1, x, y, I, grad)
    want = forward_backward(indexed_matmul1_reference, x.double(), y.double(), I, grad.double())
    assert [t.dtype for t in got] == [dtype] * 3
    for a, b in zip(got, want):
        torch.testing.assert_close(a.double(), b, rtol=tol, atol=tol * b.abs().max().item())


@cuda
@pytest.mark.parametrize("dtype, tol", REDUCED_PRECISION)
def test_cuda_reduced_precision_contention(dtype, tol):
    """Thousands of atomic additions per row of grad_x: they must accumulate in float32, so that the error stays at
    the rounding of the result."""
    x, y, I = make_inputs(1, 4, 4000, 32, 8, device="cuda", dtype=dtype)
    grad = torch.randn(I.shape, generator=torch.Generator().manual_seed(1)).to("cuda", dtype)
    got = forward_backward(indexed_matmul1, x, y, I, grad)
    want = forward_backward(indexed_matmul1_reference, x.double(), y.double(), I, grad.double())
    for a, b in zip(got, want):
        assert max_relative_error(a, b) < tol


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck(device):
    x, y, I = make_inputs(2, 6, 5, 4, 3, device=device, dtype=torch.float64)
    I[0, 0] = 1  # repeated indices
    assert torch.autograd.gradcheck(
        lambda a, b: indexed_matmul1(a, b, I),
        (x.requires_grad_(), y.requires_grad_()),
        nondet_tol=1e-10,  # atomic additions in the CUDA gradient w.r.t. x
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "config, indices",
    [
        ((2, 5, 4, 3, 6), "equal"),
        ((2, 5, 4, 3, 6), "last"),  # the last row of x
        ((2, 5, 4, 3, 1), "random"),  # o = 1
        ((1, 4, 3, 1, 3), "random"),  # e = 1, 20, 100, 1100: 1, 4, 8 and 32 lanes per output in the forward
        ((1, 4, 3, 20, 3), "random"),
        ((1, 3, 2, 100, 3), "random"),
        ((1, 3, 2, 1100, 2), "random"),
    ],
)
def test_gradcheck_regimes(device, config, indices):
    """Index patterns and feature sizes that take other paths of the kernels than test_gradcheck."""
    b, n, m, e, o = config
    x, y, I = make_inputs(*config, device=device, dtype=torch.float64)
    if indices == "equal":
        I.fill_(2)
    elif indices == "last":
        I.fill_(n - 1)
    assert torch.autograd.gradcheck(
        lambda a, c: indexed_matmul1(a, c, I),
        (x.requires_grad_(), y.requires_grad_()),
        nondet_tol=1e-10,
        fast_mode=e >= 100,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("config", CONFIGS[1:])
def test_stride0_output_gradient(device, config):
    """out.sum().backward() passes an expanded (stride-0) gradient to the backward kernels."""
    x, y, I = make_inputs(*config, device=device, dtype=torch.float64)
    results = []
    for fn in [indexed_matmul1, indexed_matmul1_reference]:
        a, c = x.clone().requires_grad_(), y.clone().requires_grad_()
        fn(a, c, I).sum().backward()
        results.append((a.grad, c.grad))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_non_contiguous_inputs(device):
    x, y, I = make_inputs(2, 20, 15, 12, 6, device=device, dtype=torch.float64)
    x_strided = x.transpose(1, 2).contiguous().transpose(1, 2)
    y_strided = torch.stack([y, y], dim=-1)[..., 0]
    I_strided = I.transpose(1, 2).contiguous().transpose(1, 2)
    assert not (x_strided.is_contiguous() or y_strided.is_contiguous() or I_strided.is_contiguous())
    grad = torch.randn(2, 6, 15, dtype=torch.float64).to(device).transpose(1, 2)  # non-contiguous output gradient
    got = forward_backward(indexed_matmul1, x_strided, y_strided, I_strided, grad)
    want = forward_backward(indexed_matmul1, x, y, I, grad.contiguous())
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("requires_grad", [(True, False), (False, True)])
def test_partial_gradients(device, requires_grad):
    x, y, I = make_inputs(2, 10, 8, 5, 4, device=device, dtype=torch.float64)
    _, grad_x, grad_y = forward_backward(indexed_matmul1, x, y, I)
    x.requires_grad_(requires_grad[0])
    y.requires_grad_(requires_grad[1])
    out = indexed_matmul1(x, y, I)
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out))
    if requires_grad[0]:
        torch.testing.assert_close(x.grad, grad_x)
        assert y.grad is None
    else:
        torch.testing.assert_close(y.grad, grad_y)
        assert x.grad is None
    # the raw backward returns unrequested gradients as empty (0,) tensors
    raw = torch.ops.efficient_indexed_matmul.indexed_matmul1_backward(out.detach(), x, y, I, *requires_grad)
    assert raw[0].shape == (x.shape if requires_grad[0] else (0,))
    assert raw[1].shape == (y.shape if requires_grad[1] else (0,))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 5, 4, 3, 6), (2, 5, 0, 3, 6), (2, 5, 4, 3, 0), (2, 5, 4, 0, 6), (2, 0, 4, 3, 0)])
def test_empty(device, shape):
    b, n, m, e, o = shape
    x, y, I = make_inputs(*shape, device=device)
    x.requires_grad_()
    y.requires_grad_()
    out = indexed_matmul1(x, y, I)
    assert out.shape == (b, m, o)
    assert not out.any()  # e = 0: empty sums
    out.sum().backward()
    assert x.grad.shape == x.shape and y.grad.shape == y.shape
    assert not x.grad.any() and not y.grad.any()


@pytest.mark.parametrize("device", DEVICES)
def test_semantics_on_known_values(device):
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float64, device=device)  # (1, 3, 2)
    y = torch.tensor([[[1.0, 0.0], [1.0, -1.0]]], dtype=torch.float64, device=device)  # (1, 2, 2)
    I = torch.tensor([[[2, 0, 0], [1, 2, 1]]], device=device)  # (1, 2, 3)
    want = torch.tensor([[[5.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]], dtype=torch.float64, device=device)
    torch.testing.assert_close(indexed_matmul1(x, y, I), want)


@pytest.mark.parametrize("device", DEVICES)
def test_reference_chunks(device, monkeypatch):
    """The reference (and the CPU kernels) split m into chunks of bounded memory: results do not depend on them."""
    x, y, I = make_inputs(2, 30, 23, 7, 5, device=device, dtype=torch.float64)
    want = forward_backward(indexed_matmul1_reference, x, y, I)
    monkeypatch.setattr(reference, "MAX_GATHERED", 2 * 5 * 7 * 3)  # 3 rows per chunk
    assert reference.rows_per_chunk(I, 7) == 3
    for fn in [indexed_matmul1_reference, indexed_matmul1]:
        for a, b in zip(forward_backward(fn, x, y, I), want):
            torch.testing.assert_close(a, b)


@cuda
def test_torch_compile_fullgraph():
    x, y, I = make_inputs(2, 30, 20, 40, 9, device="cuda")

    def fn(a, b, index):
        return indexed_matmul1(a, b, index) * 2

    compiled = torch.compile(fn, fullgraph=True)
    for a, b in zip(forward_backward(compiled, x, y, I), forward_backward(fn, x, y, I)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@cuda
def test_deterministic_algorithms():
    x, y, I = make_inputs(1, 10, 8, 5, 4, device="cuda")
    try:
        torch.use_deterministic_algorithms(True)
        y.requires_grad_()
        indexed_matmul1(x, y, I).sum().backward()  # gradient w.r.t. y only: deterministic
        x.requires_grad_()
        with pytest.raises(RuntimeError, match="deterministic"):
            indexed_matmul1(x, y, I).sum().backward()
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.warns(UserWarning, match="deterministic"):
            indexed_matmul1(x, y, I).sum().backward()
    finally:
        torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("device", DEVICES)
def test_no_double_backward(device):
    x, y, I = make_inputs(1, 6, 4, 3, 5, device=device, dtype=torch.float64)
    x.requires_grad_()
    y.requires_grad_()
    (grad,) = torch.autograd.grad(indexed_matmul1(x, y, I).square().sum(), y, create_graph=True)
    with pytest.raises(RuntimeError, match="double backward"):
        grad.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
def test_argument_errors(device):
    x, y, I = make_inputs(2, 6, 4, 3, 5, device=device)
    with pytest.raises(RuntimeError, match="3D"):
        indexed_matmul1(x[0], y, I)
    with pytest.raises(RuntimeError, match="dtype"):
        indexed_matmul1(x, y.double(), I)
    with pytest.raises(RuntimeError, match="dtype"):
        indexed_matmul1(x.int(), y.int(), I)
    with pytest.raises(RuntimeError, match="int64"):
        indexed_matmul1(x, y, I.int())
    with pytest.raises(RuntimeError, match="batch"):
        indexed_matmul1(x[:1], y, I)
    with pytest.raises(RuntimeError, match="features"):
        indexed_matmul1(x[..., :2], y, I)
    with pytest.raises(RuntimeError, match="rows"):
        indexed_matmul1(x, y, I[:, :3])
    if device == "cuda":
        with pytest.raises(RuntimeError, match="CUDA|device"):
            indexed_matmul1(x, y, I.cpu())


@pytest.mark.parametrize("bad_index", [-1, 6])
def test_out_of_range_index_cpu(bad_index):
    x, y, I = make_inputs(2, 6, 4, 3, 5, device="cpu")
    I[1, 2, 3] = bad_index
    with pytest.raises(IndexError, match="outside"):
        indexed_matmul1(x, y, I)
    with pytest.raises(IndexError, match="outside"):
        torch.ops.efficient_indexed_matmul.indexed_matmul1_backward(torch.ones(2, 4, 5), x, y, I, True, True)
    with pytest.raises((IndexError, RuntimeError), match="out of bounds"):
        indexed_matmul2(x, torch.randn(2, 4, 5, 2), I)


@cuda
@pytest.mark.parametrize("op", ["forward", "backward"])
def test_out_of_range_index_cuda(op):
    """A device-side assertion: run in a subprocess, since it leaves the CUDA context unusable."""
    call = {
        "forward": "eim.indexed_matmul1(x, y, I)",
        "backward": "torch.ops.efficient_indexed_matmul.indexed_matmul1_backward(torch.ones(1, 2, 2, device='cuda'), "
        "x, y, I, True, True)",
    }[op]
    code = textwrap.dedent(f"""
        import torch
        import efficient_indexed_matmul as eim
        x, y = torch.randn(1, 5, 3, device="cuda"), torch.randn(1, 2, 3, device="cuda")
        I = torch.tensor([[[0, 5], [1, 2]]], device="cuda")
        {call}
        torch.cuda.synchronize()
    """)
    package_root = str(Path(efficient_indexed_matmul.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([package_root, os.environ.get("PYTHONPATH", "")])}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode != 0
    assert "device-side assert" in result.stderr


@cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 40 * 2**30,
    reason="requires a GPU with 40 GB",
)
def test_64bit_indexing():
    """An output above 2^30 elements switches the kernels to 64-bit indices."""
    n = 1000
    x = torch.randn(1, n, 8, device="cuda", dtype=torch.float16)
    y = torch.randn(1, 2**15, 8, device="cuda", dtype=torch.float16)
    I = torch.randint(0, n, (1, 2**15, 2**15 + 1), device="cuda")  # 8.6 GB of indices
    out = indexed_matmul1(x, y, I)
    want = indexed_matmul1(x, y[:, -2:], I[:, -2:])  # 32-bit path
    torch.testing.assert_close(out[:, -2:], want)


@cuda
def test_64bit_indexing_small_gpu():
    """x, then y, with 2^30 float16 elements (2 GiB) switch the forward, grad_y and grad_x to 64-bit indices; the
    last rows (beyond 2^31 bytes) must be read correctly."""
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 3.5 * 2**30:
        pytest.skip("requires 3.5 GiB of free GPU memory")
    n, e, m, o = 2**24, 64, 300, 5
    torch.manual_seed(0)
    x = torch.empty(1, n, e, device="cuda", dtype=torch.float16).normal_()
    y = torch.randn(1, m, e, device="cuda", dtype=torch.float16)
    I = torch.randint(0, n, (1, m, o), device="cuda")
    I[0, 0] = n - 1
    I[0, 1] = torch.arange(n - o, n)
    grad = torch.randn(1, m, o, device="cuda", dtype=torch.float16)
    out, _, grad_y = forward_backward(lambda a, c, index: indexed_matmul1(a.detach(), c, index), x, y, I, grad)
    x_rows = reference.gather_rows(x, I)[0].double()  # (m, o, e)
    assert max_relative_error(out[0], torch.einsum("me,moe->mo", y[0].double(), x_rows)) < 2e-3
    assert max_relative_error(grad_y[0], torch.einsum("mo,moe->me", grad[0].double(), x_rows)) < 2e-3
    del x, x_rows, out

    m, n = 2**24, 7
    y = torch.empty(1, m, e, device="cuda", dtype=torch.float16).normal_()
    x = torch.randn(1, n, e, device="cuda", dtype=torch.float16)
    I = torch.randint(0, n, (1, m, 1), device="cuda")
    grad = torch.randn(1, m, 1, device="cuda", dtype=torch.float16)
    _, grad_x, _ = forward_backward(lambda a, c, index: indexed_matmul1(a, c.detach(), index), x, y, I, grad)
    want = torch.zeros(n, e, device="cuda", dtype=torch.float64)
    for start in range(0, m, 2**19):  # 256 MiB of float64 per chunk
        rows = slice(start, start + 2**19)
        want.index_add_(0, I[0, rows, 0], grad[0, rows].double() * y[0, rows].double())
    assert max_relative_error(grad_x[0], want) < 2e-3


# indexed_matmul2


def indexed_matmul2_naive(x, y, I):
    """out[b, m, f, k] = sum_o y[b, m, o, k] * x[b, I[b, m, o], f], with advanced indexing and a broadcast product."""
    batch = torch.arange(x.size(0), device=x.device)[:, None, None]
    return (y[:, :, :, None, :] * x[batch, I][..., None]).sum(dim=2)


# (b, n, m, f, o, k)
CONFIGS2 = [(1, 1, 1, 1, 1, 1), (2, 7, 5, 3, 4, 2), (3, 50, 40, 6, 9, 7), (2, 9, 30, 4, 11, 3)]


def make_inputs2(b, n, m, f, o, k, *, device, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, f, generator=g)
    y = torch.randn(b, m, o, k, generator=g)
    I = torch.randint(0, max(n, 1), (b, m, o), generator=g)
    return x.to(device, dtype), y.to(device, dtype), I.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size", [None, 1, 7, 1000])
@pytest.mark.parametrize("config", CONFIGS2)
def test_indexed_matmul2_matches_naive(device, chunk_size, config):
    x, y, I = make_inputs2(*config, device=device)
    got = forward_backward(lambda a, b, index: indexed_matmul2(a, b, index, chunk_size), x, y, I)
    want = forward_backward(indexed_matmul2_naive, x, y, I)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_indexed_matmul2_higher_derivatives(device):
    x, y, I = make_inputs2(2, 6, 5, 3, 4, 2, device=device)
    I[0, 0] = 1  # repeated indices
    args = (x.requires_grad_(), y.requires_grad_())
    fn = lambda a, b: indexed_matmul2(a, b, I, 2)  # noqa: E731
    assert torch.autograd.gradcheck(fn, args, nondet_tol=1e-10)
    assert torch.autograd.gradgradcheck(fn, args, nondet_tol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_indexed_matmul2_layouts_and_empty(device):
    x, y, I = make_inputs2(2, 20, 15, 6, 5, 3, device=device)
    x_strided = x.transpose(1, 2).contiguous().transpose(1, 2)
    y_strided = y.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)
    for a, b in zip(
        forward_backward(indexed_matmul2, x_strided, y_strided, I), forward_backward(indexed_matmul2, x, y, I)
    ):
        torch.testing.assert_close(a, b)
    out, grad_x, grad_y = forward_backward(indexed_matmul2, x, y[:, :0], I[:, :0])
    assert out.shape == (2, 0, 6, 3) and not grad_x.any() and grad_y.shape == (2, 0, 5, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_indexed_matmul2_argument_errors(device):
    x, y, I = make_inputs2(2, 6, 4, 3, 5, 2, device=device)
    with pytest.raises(RuntimeError, match="4D"):
        indexed_matmul2(x, y[..., 0], I)
    with pytest.raises(RuntimeError, match="int64"):
        indexed_matmul2(x, y, I.int())
    with pytest.raises(RuntimeError, match="dtype"):
        indexed_matmul2(x, y.float(), I)
    with pytest.raises(RuntimeError, match="do not match"):
        indexed_matmul2(x, y, I[..., :4])
    with pytest.raises(RuntimeError, match="chunk_size"):
        indexed_matmul2(x, y, I, 0)


@cuda
def test_indexed_matmul2_torch_compile_fullgraph():
    x, y, I = make_inputs2(2, 30, 20, 8, 9, 3, device="cuda", dtype=torch.float32)

    def fn(a, b, index):
        return indexed_matmul2(a, b, index, 7) * 2

    compiled = torch.compile(fn, fullgraph=True)
    for a, b in zip(forward_backward(compiled, x, y, I), forward_backward(fn, x, y, I)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_indexed_matmul2_stride0_inputs(device):
    """Expanded (stride-0) x and y, transposed and expanded I, against the naive implementation, with the gradients
    flowing back through the expansions; gradgradcheck with heavily repeated indices (n = 3 rows)."""
    b, n, m, f, o, k = 2, 3, 6, 5, 4, 3
    x, y, I = make_inputs2(b, n, m, f, o, k, device=device)
    x0, weights = x[:1].clone(), y[..., 0].clone()  # (1, n, f), (b, m, o)
    grad = torch.randn(b, m, f, k, generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(device)

    def expanded(op, index):
        return lambda a, c: op(a.expand(b, n, f), c[..., None].expand(b, m, o, k), index)

    for index in [I.transpose(1, 2).contiguous().transpose(1, 2), I[:1].expand(b, m, o)]:
        results = []
        for op in [indexed_matmul2, indexed_matmul2_naive]:
            a, c = x0.clone().requires_grad_(), weights.clone().requires_grad_()
            out = expanded(op, index)(a, c)
            out.backward(grad)
            results.append((out.detach(), a.grad, c.grad))
        for a, c in zip(*results):
            torch.testing.assert_close(a, c, rtol=1e-10, atol=1e-10)
        fn = expanded(lambda a, c, index: indexed_matmul2(a, c, index, 4), index)
        args = (x0.clone().requires_grad_(), weights.clone().requires_grad_())
        assert torch.autograd.gradgradcheck(fn, args, nondet_tol=1e-10)


@cuda
@pytest.mark.parametrize("dtype, tol", REDUCED_PRECISION)
def test_indexed_matmul2_reduced_precision_contention(dtype, tol):
    """grad_x adds 8000 terms per row: scatter_add_ in the 16-bit dtype rounded every (atomic) addition, an error of
    ~2e-2 (float16) and ~2e-1 (bfloat16) relative to max |grad_x|; accumulated in float32, it is at rounding level."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 4, 32, generator=g).to("cuda", dtype)
    y = torch.randn(1, 4000, 8, 4, generator=g).softmax(dim=2).to("cuda", dtype)
    I = torch.randint(0, 4, (1, 4000, 8), generator=g).cuda()
    grad = torch.randn(1, 4000, 32, 4, generator=g).to("cuda", dtype)
    got = forward_backward(indexed_matmul2, x, y, I, grad)
    want = forward_backward(indexed_matmul2, x.double(), y.double(), I, grad.double())
    assert [t.dtype for t in got] == [dtype] * 3
    for a, b in zip(got, want):
        assert max_relative_error(a, b) < tol
    # the tolerance catches the old accumulation in the 16-bit dtype (the same terms, in one chunk)
    src = torch.einsum("bmok,bmfk->bmof", y, grad).reshape(1, -1, 32)
    old_grad_x = torch.zeros_like(x).scatter_add_(1, I.reshape(1, -1, 1).expand(-1, -1, 32), src)
    assert max_relative_error(old_grad_x, want[1]) > 3 * tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", [indexed_matmul1, indexed_matmul2])
@pytest.mark.parametrize("y_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backward_in_autocast", [False, True])
def test_autocast(device, op, y_dtype, backward_in_autocast):
    """Under bfloat16 autocast both operators compute in float32, also with a bfloat16 y (indexed_matmul2's einsums
    would otherwise return bfloat16 and break its backward) and with the backward called inside the autocast region
    (the CPU kernels are torch ops, which autocast would cast): the results of float32 inputs, in float32."""
    if op is indexed_matmul1:
        x, y, I = make_inputs(2, 9, 30, 20, 5, device=device)
    else:
        x, y, I = make_inputs2(2, 9, 30, 6, 5, 3, device=device, dtype=torch.float32)
    y = y.to(y_dtype)
    want = forward_backward(op, x, y.float(), I)
    a, c = x.clone().requires_grad_(), y.clone().requires_grad_()
    grad = torch.randn(want[0].shape, generator=torch.Generator().manual_seed(1)).to(device)
    with torch.autocast(device, dtype=torch.bfloat16):
        out = op(a, c, I)
        if backward_in_autocast:
            out.backward(grad)
    if not backward_in_autocast:
        out.backward(grad)
    assert [t.dtype for t in (out, a.grad, c.grad)] == [torch.float32, torch.float32, y_dtype]
    for got, b in zip((out, a.grad, c.grad), want):
        torch.testing.assert_close(got, b.to(got.dtype))
