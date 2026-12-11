// CUDA kernels of efficient_indexed_matmul::indexed_matmul1 (forward and backward).
//
// Built against the LibTorch stable ABI (torch/csrc/stable, torch/headeronly): the binary runs on every torch >= the
// TORCH_TARGET_VERSION of setup.py.
//
// Semantics, for x (b, n, e), y (b, m, e) and I (b, m, o) with 0 <= I < n:
//   out[b, m, o] = sum_e y[b, m, e] * x[b, I[b, m, o], e],
//   grad_y[b, m, e] = sum_o grad[b, m, o] * x[b, I[b, m, o], e],
//   grad_x[b, i, e] = sum_{(m, o) : I[b, m, o] = i} grad[b, m, o] * y[b, m, e].
// An index outside [0, n) is an error: a device-side assertion ("device-side assert triggered").
//
// Parallelization:
// - forward: a group of kLanes consecutive threads (in one warp) computes one output (b, m, o): the lanes split the
//   dot product over e, so that consecutive lanes read consecutive elements of the gathered row of x, and reduce
//   with warp shuffles;
// - backward: one thread per (b, m, e) loops over the o indices of row (b, m), so consecutive threads (consecutive e)
//   read and update consecutive addresses of the gathered rows of x. grad_y is a plain store (deterministic); grad_x
//   is an atomic scatter (non-deterministic order of the float additions) into an acc_t buffer.
// Accumulations use float (double for double tensors), also for half/bfloat16 tensors.
//
// Rewritten from the kernels of Plötz & Roth, "Neural Nearest Neighbors Networks" (NeurIPS 2018),
// https://github.com/visinf/n3net (MIT).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <tuple>
#include <type_traits>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/Dispatch_v2.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

namespace efficient_indexed_matmul {
namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kThreads = 256;

// Arithmetic type of a storage type: float for float/half/bfloat16, double for double.
template <typename T>
using opmath_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename index_t>
struct Sizes {
  index_t batch, n, m, o, e;  // x (b, n, e), y (b, m, e), I (b, m, o)
};

// The row of x selected by I[pos], asserted to be in [0, n) (on the int64 value, before any narrowing).
template <typename index_t>
__device__ __forceinline__ index_t checked_row(const int64_t* __restrict__ I, index_t pos, index_t n) {
  const int64_t row = I[pos];
  CUDA_KERNEL_ASSERT(row >= 0 && row < static_cast<int64_t>(n));
  return static_cast<index_t>(row);
}

template <typename scalar_t, typename index_t, int kLanes>
__global__ void indexed_matmul1_forward_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ y,
                                               const int64_t* __restrict__ I, scalar_t* __restrict__ out,
                                               const Sizes<index_t> s, const index_t total) {
  using acc_t = opmath_t<scalar_t>;
  const int lane = threadIdx.x % kLanes;
  // The lanes of a group are aligned in the warp and always run the same iterations (total is a multiple of kLanes).
  const unsigned int mask =
      kLanes == 32 ? 0xffffffffu : ((1u << kLanes) - 1) << (threadIdx.x % 32 / kLanes * kLanes);

  for (index_t index = blockIdx.x * static_cast<index_t>(blockDim.x) + threadIdx.x; index < total;
       index += static_cast<index_t>(blockDim.x) * gridDim.x) {
    const index_t pos = index / kLanes;  // flat (b, m, o)
    const index_t row = pos / s.o;       // flat (b, m)
    const index_t batch = row / s.m;
    const scalar_t* xr = x + (batch * s.n + checked_row(I, pos, s.n)) * s.e;
    const scalar_t* yr = y + row * s.e;
    acc_t sum = 0;
    for (index_t i = lane; i < s.e; i += kLanes) {
      sum += static_cast<acc_t>(yr[i]) * static_cast<acc_t>(xr[i]);
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(mask, sum, offset, kLanes);
    }
    if (lane == 0) {
      out[pos] = static_cast<scalar_t>(sum);
    }
  }
}

template <typename scalar_t, typename index_t, bool kGradX, bool kGradY>
__global__ void indexed_matmul1_backward_kernel(const scalar_t* __restrict__ grad, const scalar_t* __restrict__ x,
                                                const scalar_t* __restrict__ y, const int64_t* __restrict__ I,
                                                opmath_t<scalar_t>* __restrict__ grad_x,
                                                scalar_t* __restrict__ grad_y, const Sizes<index_t> s,
                                                const index_t total) {
  using acc_t = opmath_t<scalar_t>;
  for (index_t index = blockIdx.x * static_cast<index_t>(blockDim.x) + threadIdx.x; index < total;
       index += static_cast<index_t>(blockDim.x) * gridDim.x) {
    const index_t row = index / s.e;  // flat (b, m)
    const index_t batch = row / s.m;
    const index_t offset = batch * s.n * s.e + index % s.e;  // element e of row 0 of batch b
    const acc_t y_value = kGradX ? static_cast<acc_t>(y[index]) : acc_t(0);
    acc_t sum = 0;
    for (index_t j = 0; j < s.o; ++j) {
      const index_t pos = row * s.o + j;
      const index_t element = offset + checked_row(I, pos, s.n) * s.e;
      const acc_t g = static_cast<acc_t>(grad[pos]);
      if constexpr (kGradY) {
        sum += g * static_cast<acc_t>(x[element]);
      }
      if constexpr (kGradX) {
        atomicAdd(grad_x + element, g * y_value);
      }
    }
    if constexpr (kGradY) {
      grad_y[index] = static_cast<scalar_t>(sum);
    }
  }
}

bool is_reduced_float(ScalarType t) { return t == ScalarType::Half || t == ScalarType::BFloat16; }

// Validates the arguments (the same checks as the fake kernels in ops.py) and returns the sizes.
Sizes<int64_t> check_arguments(const Tensor& x, const Tensor& y, const Tensor& I) {
  STD_TORCH_CHECK(x.dim() == 3, "indexed_matmul1: x must be 3D (b, n, e), got ", x.dim(), "D");
  STD_TORCH_CHECK(y.dim() == 3, "indexed_matmul1: y must be 3D (b, m, e), got ", y.dim(), "D");
  STD_TORCH_CHECK(I.dim() == 3, "indexed_matmul1: I must be 3D (b, m, o), got ", I.dim(), "D");
  STD_TORCH_CHECK(x.is_cuda() && y.is_cuda() && I.is_cuda(), "indexed_matmul1: x, y and I must be CUDA tensors");
  STD_TORCH_CHECK(x.get_device_index() == y.get_device_index() && x.get_device_index() == I.get_device_index(),
                  "indexed_matmul1: x, y and I must be on the same device");
  const ScalarType dtype = x.scalar_type();
  STD_TORCH_CHECK(dtype == ScalarType::Float || dtype == ScalarType::Double || is_reduced_float(dtype),
                  "indexed_matmul1: unsupported dtype, x must be float, double, half or bfloat16");
  STD_TORCH_CHECK(y.scalar_type() == dtype, "indexed_matmul1: y must have the dtype of x");
  STD_TORCH_CHECK(I.scalar_type() == ScalarType::Long, "indexed_matmul1: I must be int64");
  STD_TORCH_CHECK(y.size(0) == x.size(0) && I.size(0) == x.size(0), "indexed_matmul1: batch sizes differ: x ",
                  x.size(0), ", y ", y.size(0), ", I ", I.size(0));
  STD_TORCH_CHECK(y.size(2) == x.size(2), "indexed_matmul1: y has ", y.size(2), " features, x has ", x.size(2));
  STD_TORCH_CHECK(I.size(1) == y.size(1), "indexed_matmul1: I has ", I.size(1), " rows, y has ", y.size(1));
  return {x.size(0), x.size(1), y.size(1), I.size(2), x.size(2)};
}

template <typename index_t>
Sizes<index_t> narrow_sizes(const Sizes<int64_t>& s) {
  return {static_cast<index_t>(s.batch), static_cast<index_t>(s.n), static_cast<index_t>(s.m),
          static_cast<index_t>(s.o), static_cast<index_t>(s.e)};
}

// 32-bit indexing when every index and thread index fits, with room for the grid stride (index + stride must not
// overflow); the kernels then do cheaper integer arithmetic.
bool fits_int32(std::initializer_list<int64_t> sizes) {
  for (int64_t s : sizes) {
    if (s > std::numeric_limits<int32_t>::max() / 2) {
      return false;
    }
  }
  return true;
}

unsigned int num_blocks(int64_t total) {
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  return static_cast<unsigned int>(std::min<int64_t>(blocks, std::numeric_limits<int32_t>::max()));
}

cudaStream_t current_stream(const Tensor& t) {
  return static_cast<cudaStream_t>(torch::stable::accelerator::getCurrentStream(t.get_device_index()).nativeHandle());
}

// Lanes per output of the forward kernel: enough to read the rows of x in coalesced segments, few enough not to idle
// (the fastest choice, within 5%, for e = 4 ... 2048 on an RTX 4050).
int forward_lanes(int64_t e) { return e < 16 ? 1 : (e < 64 ? 4 : (e < 1024 ? 8 : 32)); }

template <typename F>
void dispatch_dtypes(const Tensor& x, F&& f) {
  THO_DISPATCH_V2(x.scalar_type(), "indexed_matmul1", AT_WRAP([&] { f(scalar_t{}); }), AT_EXPAND(AT_FLOATING_TYPES),
                  ScalarType::Half, ScalarType::BFloat16);
}

template <typename scalar_t, typename index_t, int kLanes>
void launch_forward(const scalar_t* x, const scalar_t* y, const int64_t* I, scalar_t* out, const Sizes<int64_t>& s,
                    cudaStream_t stream) {
  const int64_t total = s.batch * s.m * s.o * kLanes;
  indexed_matmul1_forward_kernel<scalar_t, index_t, kLanes>
      <<<num_blocks(total), kThreads, 0, stream>>>(x, y, I, out, narrow_sizes<index_t>(s), static_cast<index_t>(total));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor indexed_matmul1_cuda(const Tensor& x_, const Tensor& y_, const Tensor& I_) {
  const Sizes<int64_t> s = check_arguments(x_, y_, I_);
  torch::stable::accelerator::DeviceGuard guard(x_.get_device_index());
  const Tensor x = torch::stable::contiguous(x_);
  const Tensor y = torch::stable::contiguous(y_);
  const Tensor I = torch::stable::contiguous(I_);
  Tensor out = torch::stable::new_empty(x, {s.batch, s.m, s.o});
  if (out.numel() == 0) {
    return out;
  }
  const cudaStream_t stream = current_stream(x);
  const int lanes = forward_lanes(s.e);
  const bool int32 = fits_int32({x.numel(), y.numel(), out.numel() * lanes});
  dispatch_dtypes(x, [&](auto scalar_tag) {
    using scalar_t = decltype(scalar_tag);
    const auto* xp = x.const_data_ptr<scalar_t>();
    const auto* yp = y.const_data_ptr<scalar_t>();
    const auto* ip = I.const_data_ptr<int64_t>();
    auto* op = out.mutable_data_ptr<scalar_t>();
    auto launch = [&](auto index_tag) {
      using index_t = decltype(index_tag);
      switch (lanes) {
        case 32:
          launch_forward<scalar_t, index_t, 32>(xp, yp, ip, op, s, stream);
          break;
        case 8:
          launch_forward<scalar_t, index_t, 8>(xp, yp, ip, op, s, stream);
          break;
        case 4:
          launch_forward<scalar_t, index_t, 4>(xp, yp, ip, op, s, stream);
          break;
        default:
          launch_forward<scalar_t, index_t, 1>(xp, yp, ip, op, s, stream);
      }
    };
    if (int32) {
      launch(int32_t{});
    } else {
      launch(int64_t{});
    }
  });
  return out;
}

template <typename scalar_t, typename index_t, bool kGradX, bool kGradY>
void launch_backward(const scalar_t* grad, const scalar_t* x, const scalar_t* y, const int64_t* I,
                     opmath_t<scalar_t>* grad_x, scalar_t* grad_y, const Sizes<int64_t>& s, int64_t total,
                     cudaStream_t stream) {
  indexed_matmul1_backward_kernel<scalar_t, index_t, kGradX, kGradY><<<num_blocks(total), kThreads, 0, stream>>>(
      grad, x, y, I, grad_x, grad_y, narrow_sizes<index_t>(s), static_cast<index_t>(total));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

// Returns (grad_x, grad_y); a gradient that is not requested is returned as an empty (0,) tensor.
std::tuple<Tensor, Tensor> indexed_matmul1_backward_cuda(const Tensor& grad_, const Tensor& x_, const Tensor& y_,
                                                         const Tensor& I_, bool x_requires_grad,
                                                         bool y_requires_grad) {
  const Sizes<int64_t> s = check_arguments(x_, y_, I_);
  STD_TORCH_CHECK(grad_.dim() == 3 && grad_.size(0) == s.batch && grad_.size(1) == s.m && grad_.size(2) == s.o,
                  "indexed_matmul1_backward: grad must have the shape of the output (b, m, o)");
  STD_TORCH_CHECK(grad_.scalar_type() == x_.scalar_type(), "indexed_matmul1_backward: grad must have the dtype of x");
  STD_TORCH_CHECK(grad_.is_cuda() && grad_.get_device_index() == x_.get_device_index(),
                  "indexed_matmul1_backward: grad must be on the device of x");
  torch::stable::accelerator::DeviceGuard guard(x_.get_device_index());
  const Tensor grad = torch::stable::contiguous(grad_);
  const Tensor x = torch::stable::contiguous(x_);
  const Tensor y = torch::stable::contiguous(y_);
  const Tensor I = torch::stable::contiguous(I_);

  // grad_x is accumulated in float for half/bfloat16 tensors (float atomics, then one rounding)
  const ScalarType acc_dtype = x.scalar_type() == ScalarType::Double ? ScalarType::Double : ScalarType::Float;
  Tensor grad_x = x_requires_grad ? torch::stable::new_zeros(x, {s.batch, s.n, s.e}, acc_dtype)
                                  : torch::stable::new_empty(x, {0});
  Tensor grad_y = y_requires_grad ? torch::stable::new_empty(y, {s.batch, s.m, s.e}) : torch::stable::new_empty(y, {0});
  const int64_t total = s.batch * s.m * s.e;
  if (total > 0 && (x_requires_grad || y_requires_grad)) {
    const cudaStream_t stream = current_stream(x);
    const bool int32 = fits_int32({x.numel(), y.numel(), I.numel()});
    dispatch_dtypes(x, [&](auto scalar_tag) {
      using scalar_t = decltype(scalar_tag);
      using acc_t = opmath_t<scalar_t>;
      const auto* gp = grad.const_data_ptr<scalar_t>();
      const auto* xp = x.const_data_ptr<scalar_t>();
      const auto* yp = y.const_data_ptr<scalar_t>();
      const auto* ip = I.const_data_ptr<int64_t>();
      auto* gxp = x_requires_grad ? grad_x.mutable_data_ptr<acc_t>() : nullptr;
      auto* gyp = y_requires_grad ? grad_y.mutable_data_ptr<scalar_t>() : nullptr;
      auto launch = [&](auto index_tag) {
        using index_t = decltype(index_tag);
        if (x_requires_grad && y_requires_grad) {
          launch_backward<scalar_t, index_t, true, true>(gp, xp, yp, ip, gxp, gyp, s, total, stream);
        } else if (x_requires_grad) {
          launch_backward<scalar_t, index_t, true, false>(gp, xp, yp, ip, gxp, gyp, s, total, stream);
        } else {
          launch_backward<scalar_t, index_t, false, true>(gp, xp, yp, ip, gxp, gyp, s, total, stream);
        }
      };
      if (int32) {
        launch(int32_t{});
      } else {
        launch(int64_t{});
      }
    });
  }
  if (x_requires_grad && is_reduced_float(x.scalar_type())) {
    grad_x = torch::stable::to(grad_x, x.scalar_type());
  }
  return std::make_tuple(grad_x, grad_y);
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(efficient_indexed_matmul, CUDA, m) {
  m.impl("indexed_matmul1", TORCH_BOX(&indexed_matmul1_cuda));
  m.impl("indexed_matmul1_backward", TORCH_BOX(&indexed_matmul1_backward_cuda));
}

}  // namespace efficient_indexed_matmul
