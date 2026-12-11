# efficient-indexed-matmul

The two indexed matrix multiplications of Neural Nearest Neighbors Networks
([Plötz & Roth, NeurIPS 2018](https://arxiv.org/abs/1810.12575)): every query item interacts with o candidate
items selected by an index tensor, without building the (b, m, o, features) tensor of gathered candidates (or the
dense (b, m, n) matrix of all pairs).

- `indexed_matmul1`: a PyTorch custom operator with CUDA kernels built on the **LibTorch stable ABI**: one binary
  works with every PyTorch >= 2.14 and every CPython >= 3.10 (abi3). CPU support through a pure-PyTorch
  implementation (`indexed_matmul1_reference`).
- `indexed_matmul2`: plain PyTorch (gather + einsum in chunks of bounded memory), on any device and dtype; its
  gradient w.r.t. x accumulates in float32 for float16/bfloat16 tensors.
- Both are differentiable w.r.t. both tensor arguments and `torch.compile`-compatible; `indexed_matmul1` is checked
  with `torch.library.opcheck`.
- float32, float64, float16 and bfloat16 (`indexed_matmul1` accumulates in float32, float64 for float64).

## Usage

```python
import torch
from efficient_indexed_matmul import indexed_matmul1, indexed_matmul2

x = torch.randn(4, 1024, 64, device="cuda")                 # (b, n, e): database items
y = torch.randn(4, 1024, 64, device="cuda")                 # (b, m, e): query items
I = torch.randint(0, 1024, (4, 1024, 224), device="cuda")   # (b, m, o): int64 indices into the n items
scores = indexed_matmul1(x, y, I)                            # (b, m, o)

w = torch.softmax(scores, dim=2)[..., None]                  # (b, m, o, k): k = 1 weight per candidate
z = indexed_matmul2(x, w, I)                                 # (b, m, e, k)
```

```
indexed_matmul1(x, y, I)[b, m, o]    = sum_e y[b, m, e] * x[b, I[b, m, o], e]
indexed_matmul2(x, y, I)[b, m, f, k] = sum_o y[b, m, o, k] * x[b, I[b, m, o], f]
```

with x (b, n, e or f), y (b, m, e) or (b, m, o, k), and I (b, m, o) int64; outputs are contiguous, in the dtype
of x. In N3Net, `indexed_matmul1` gives the distances between queries and candidates (up to the squared norms, sec.
3.3) and `indexed_matmul2` aggregates the candidates with the k neighbour weights (eq. 6).

**Indices.** Every index must be in `[0, n)`. An index outside raises on CPU and triggers a device-side assertion
on CUDA (`CUDA error: device-side assert triggered`, after which the CUDA context of the process is
unusable): check untrusted indices before the call.

**CPU.** `indexed_matmul1` runs the pure-PyTorch reference (gather + einsum, processed in chunks of the m rows so
that the gathered rows take about 2^25 elements), after the same argument checks as the CUDA kernels.

**Memory and cost of `indexed_matmul2`.** The cost is O(b m o f k), independent of n. The m rows are processed in
chunks of `chunk_size` rows (default: about 2^25 gathered elements per chunk, 128 MiB in float32); autograd keeps
only x, y and I, and the backward gathers the rows again chunk by chunk.

**Autocast.** Under `torch.autocast` both operators compute in float32 (as torchvision's `deform_conv2d`), so
mixed dtypes from autocast regions are accepted.

**Determinism.** The forward passes and the gradient of `indexed_matmul1` w.r.t. y are deterministic. On CUDA the
gradient of `indexed_matmul1` w.r.t. x accumulates with atomic additions: under
`torch.use_deterministic_algorithms(True)` computing it raises (or warns with `warn_only=True`). The gradient of
`indexed_matmul2` w.r.t. x is a `scatter_add_`, for which PyTorch switches to a deterministic implementation.

**Derivatives.** `indexed_matmul1`: first derivatives only (double backward raises). `indexed_matmul2`: any order
(its backward is made of differentiable PyTorch operations).

## Installation

Prebuilt wheels (Linux x86_64, CUDA 13, any PyTorch >= 2.14 built for CUDA 13, any CPython >= 3.10) are attached
to the [GitHub releases](https://github.com/MIA-UIB/efficient-indexed-matmul/releases). With uv:

```toml
[tool.uv.sources]
efficient-indexed-matmul = { url = "https://github.com/MIA-UIB/efficient-indexed-matmul/releases/download/v1.0.0rc1/efficient_indexed_matmul-1.0.0rc1-cp310-abi3-manylinux_2_28_x86_64.whl" }
```

or `pip install <wheel URL>`. The wheel ships SASS for compute capabilities 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0
(plus PTX for newer GPUs) and uses the CUDA runtime that PyTorch installs.

### Building from source

Requirements: a CUDA toolkit with the same **major** version as the CUDA of your PyTorch (`torch.version.cuda`),
and a host compiler it supports.

```bash
export CUDA_HOME=/usr/local/cuda             # or: module load cuda/13.1 (a cluster)
export TORCH_CUDA_ARCH_LIST="8.9;9.0;10.0"   # only the GPUs you need: much faster to compile
export MAX_JOBS=8
pip install --no-build-isolation .           # against the installed torch (or let pip build in isolation)
```

With uv, from git: `uv add "efficient-indexed-matmul @ git+https://github.com/MIA-UIB/efficient-indexed-matmul@v1.0.0rc1"`
(the build needs `CUDA_HOME`; add the variables above to `[tool.uv] extra-build-variables` if they must be part of
the build cache key).

## Development

```bash
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 python setup.py build_ext --inplace   # DEBUG=1 for -O0 -g
pip install pytest expecttest numpy
PYTHONPATH=. pytest tests        # CUDA tests are skipped without a GPU; one test needs a 40 GB GPU
```

The tests compare the CUDA kernels with the pure-PyTorch reference (float64 to 1e-10, and every supported dtype) and
`indexed_matmul2` with a naive implementation, run `opcheck`, `gradcheck` and `gradgradcheck`, and cover
non-contiguous and empty tensors, out-of-range indices (the CUDA assertion in a subprocess), `torch.compile` and the
determinism checks.

Code: `csrc/matmul.cpp` (operator schemas), `csrc/cuda/matmul_kernel.cu` (CUDA kernels), `ops.py` (Python API,
CPU kernels, fake kernels, autograd, `indexed_matmul2`), `reference.py` (pure-PyTorch implementation).

## Changes in 1.0

- LibTorch stable ABI, abi3 wheels, PyTorch >= 2.14 (no longer pinned to one PyTorch and one Python version).
- `indexed_matmul1`: float16/bfloat16 support (float32 accumulation); kernels launched on the current CUDA stream;
  index bounds checked (out-of-range indices used to read and write out of bounds silently); empty tensors
  supported; argument checks in every path; backward computes only the requested gradients; determinism alert.
  2-3.6x faster forward and 4-6x faster forward + backward (RTX 4050, N3Net shapes, float32).
- `indexed_matmul2`: gather + einsum instead of a dense (b, k, chunk, n) scatter and a loop over k, so the cost no
  longer grows with n (up to 5x faster for n = m = 4096, f = 64; about 2x slower forward for f = 2048 with
  n = m = 961), bounded memory by default, higher derivatives.
- CPU implementation in pure PyTorch; new `indexed_matmul1_reference`.

## License

MIT (see LICENSE). The CUDA kernels are rewritten from the ones of the official N3Net implementation
(https://github.com/visinf/n3net, Tobias Plötz, TU Darmstadt, MIT).
