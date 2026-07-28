// Author: Tobias Plötz, TU Darmstadt (tobias.ploetz@visinf.tu-darmstadt.de)
//
// This file is part of the implementation as described in the NIPS 2018 paper:
// Tobias Plötz and Stefan Roth, Neural Nearest Neighbors Networks.
// Please see the file LICENSE.txt for the license governing this code.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/library.h>

namespace efficient_indexed_matmul {

namespace {

const int N_THREADS_M = 256;
const int N_THREADS_O = 1024 / N_THREADS_M;

template <typename scalar_t>
__global__ void indexed_matmul1_forward_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ y,
    const int64_t* __restrict__ I,
    scalar_t* __restrict__ out,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  int64_t row = blockIdx.y * blockDim.y + threadIdx.y;
  int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t batch = blockIdx.z * blockDim.z + threadIdx.z;

  if (batch >= b || row >= m || col >= o) {
    return;
  }

  int64_t pos_i = (batch * m * o) + (row * o) + col;
  int64_t idx = I[pos_i];

  scalar_t sum = 0;
  for (int64_t i = 0; i < e; ++i) {
    int64_t pos_y = (batch * m * e) + (row * e) + i;
    int64_t pos_x = (batch * n * e) + (idx * e) + i;
    sum += y[pos_y] * x[pos_x];
  }
  out[pos_i] = sum;
}

template <typename scalar_t>
__global__ void indexed_matmul1_backward_x_kernel(
    const scalar_t* __restrict__ grad,
    const scalar_t* __restrict__ y,
    const int64_t* __restrict__ I,
    scalar_t* __restrict__ grad_x,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  int64_t row = blockIdx.y * blockDim.y + threadIdx.y;
  int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t batch = blockIdx.z * blockDim.z + threadIdx.z;

  if (batch >= b || row >= m || col >= o) {
    return;
  }

  int64_t pos_i = (batch * m * o) + (row * o) + col;
  int64_t idx = I[pos_i];
  scalar_t g = grad[pos_i];

  for (int64_t j = 0; j < e; ++j) {
    int64_t pos_y = (batch * m * e) + (row * e) + j;
    int64_t pos_ox = (batch * n * e) + (idx * e) + j;
    atomicAdd(grad_x + pos_ox, y[pos_y] * g);
  }
}

template <typename scalar_t>
__global__ void indexed_matmul1_backward_y_kernel(
    const scalar_t* __restrict__ grad,
    const scalar_t* __restrict__ x,
    const int64_t* __restrict__ I,
    scalar_t* __restrict__ grad_y,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  int64_t row = blockIdx.y * blockDim.y + threadIdx.y;
  int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t batch = blockIdx.z * blockDim.z + threadIdx.z;

  if (batch >= b || row >= m || col >= e) {
    return;
  }

  scalar_t sum = 0;
  for (int64_t i = 0; i < o; ++i) {
    int64_t pos_i = (batch * m * o) + (row * o) + i;
    int64_t xind = I[pos_i];
    int64_t pos_x = (batch * n * e) + (xind * e) + col;
    int64_t pos_g = (batch * m * o) + (row * o) + i;
    sum += x[pos_x] * grad[pos_g];
  }
  int64_t pos_o = (batch * m * e) + (row * e) + col;
  grad_y[pos_o] = sum;
}

at::Tensor indexed_matmul1_forward_cuda(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& I) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
  TORCH_CHECK(I.is_cuda(), "I must be a CUDA tensor");

  at::cuda::CUDAGuard device_guard(x.get_device());

  at::Tensor x_c = x.contiguous();
  at::Tensor y_c = y.contiguous();
  at::Tensor I_c = I.contiguous();

  auto b = x_c.size(0);
  auto n = x_c.size(1);
  auto e = x_c.size(2);
  auto m = y_c.size(1);
  auto o = I_c.size(2);

  auto out = at::zeros({b, m, o}, x_c.options());

  dim3 block(N_THREADS_O, N_THREADS_M, 1);
  dim3 grid(
      (int)ceil((float)o / N_THREADS_O),
      (int)ceil((float)m / N_THREADS_M),
      b);

  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "indexed_matmul1_forward", ([&] {
    indexed_matmul1_forward_kernel<scalar_t><<<grid, block>>>(
        x_c.data_ptr<scalar_t>(), y_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), out.data_ptr<scalar_t>(),
        b, m, n, e, o);
  }));

  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}

std::tuple<at::Tensor, at::Tensor> indexed_matmul1_backward_cuda(
    const at::Tensor& grad, const at::Tensor& x,
    const at::Tensor& y, const at::Tensor& I) {
  TORCH_CHECK(grad.is_cuda(), "grad must be a CUDA tensor");
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(y.is_cuda(), "y must be a CUDA tensor");
  TORCH_CHECK(I.is_cuda(), "I must be a CUDA tensor");

  at::cuda::CUDAGuard device_guard(x.get_device());

  at::Tensor grad_c = grad.contiguous();
  at::Tensor x_c = x.contiguous();
  at::Tensor y_c = y.contiguous();
  at::Tensor I_c = I.contiguous();

  auto b = x_c.size(0);
  auto n = x_c.size(1);
  auto e = x_c.size(2);
  auto m = y_c.size(1);
  auto o = I_c.size(2);

  auto grad_x = at::zeros({b, n, e}, x_c.options());
  auto grad_y = at::zeros({b, m, e}, y_c.options());

  dim3 block_xgrad(N_THREADS_O, N_THREADS_M, 1);
  dim3 grid_xgrad(
      (int)ceil((float)o / N_THREADS_O),
      (int)ceil((float)std::max(n, m) / N_THREADS_M),
      b);

  dim3 block_ygrad(N_THREADS_O, N_THREADS_M, 1);
  dim3 grid_ygrad(
      (int)ceil((float)e / N_THREADS_O),
      (int)ceil((float)std::max(n, m) / N_THREADS_M),
      b);

  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "indexed_matmul1_backward", ([&] {
    indexed_matmul1_backward_x_kernel<scalar_t><<<grid_xgrad, block_xgrad>>>(
        grad_c.data_ptr<scalar_t>(), y_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), grad_x.data_ptr<scalar_t>(),
        b, m, n, e, o);

    indexed_matmul1_backward_y_kernel<scalar_t><<<grid_ygrad, block_ygrad>>>(
        grad_c.data_ptr<scalar_t>(), x_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), grad_y.data_ptr<scalar_t>(),
        b, m, n, e, o);
  }));

  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return std::make_tuple(std::move(grad_x), std::move(grad_y));
}

} // namespace

TORCH_LIBRARY_IMPL(efficient_indexed_matmul, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME("efficient_indexed_matmul::indexed_matmul1"),
         TORCH_FN(indexed_matmul1_forward_cuda));
  m.impl(TORCH_SELECTIVE_NAME("efficient_indexed_matmul::indexed_matmul1_backward"),
         TORCH_FN(indexed_matmul1_backward_cuda));
}

} // namespace efficient_indexed_matmul
