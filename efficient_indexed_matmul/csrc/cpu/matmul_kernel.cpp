#include <ATen/ATen.h>
#include <torch/extension.h>
#include <torch/library.h>

namespace efficient_indexed_matmul {

namespace {

template <typename scalar_t>
void indexed_matmul1_forward_impl(
    const scalar_t* x, const scalar_t* y, const int64_t* I, scalar_t* out,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  for (int64_t batch = 0; batch < b; ++batch) {
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < o; ++col) {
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
    }
  }
}

template <typename scalar_t>
void indexed_matmul1_backward_x_impl(
    const scalar_t* grad, const scalar_t* y, const int64_t* I, scalar_t* grad_x,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  for (int64_t batch = 0; batch < b; ++batch) {
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < o; ++col) {
        int64_t pos_i = (batch * m * o) + (row * o) + col;
        int64_t idx = I[pos_i];
        scalar_t g = grad[pos_i];
        for (int64_t j = 0; j < e; ++j) {
          int64_t pos_y = (batch * m * e) + (row * e) + j;
          int64_t pos_ox = (batch * n * e) + (idx * e) + j;
          grad_x[pos_ox] += y[pos_y] * g;
        }
      }
    }
  }
}

template <typename scalar_t>
void indexed_matmul1_backward_y_impl(
    const scalar_t* grad, const scalar_t* x, const int64_t* I, scalar_t* grad_y,
    int64_t b, int64_t m, int64_t n, int64_t e, int64_t o) {
  for (int64_t batch = 0; batch < b; ++batch) {
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < e; ++col) {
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
    }
  }
}

at::Tensor indexed_matmul1_forward_kernel(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& I) {
  TORCH_CHECK(x.is_cpu(), "x must be a CPU tensor");
  TORCH_CHECK(y.is_cpu(), "y must be a CPU tensor");
  TORCH_CHECK(I.is_cpu(), "I must be a CPU tensor");

  at::Tensor x_c = x.contiguous();
  at::Tensor y_c = y.contiguous();
  at::Tensor I_c = I.contiguous();

  auto b = x_c.size(0);
  auto n = x_c.size(1);
  auto e = x_c.size(2);
  auto m = y_c.size(1);
  auto o = I_c.size(2);

  auto out = at::zeros({b, m, o}, x_c.options());

  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "indexed_matmul1_forward", ([&] {
    indexed_matmul1_forward_impl<scalar_t>(
        x_c.data_ptr<scalar_t>(), y_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), out.data_ptr<scalar_t>(),
        b, m, n, e, o);
  }));

  return out;
}

std::tuple<at::Tensor, at::Tensor> indexed_matmul1_backward_kernel(
    const at::Tensor& grad, const at::Tensor& x,
    const at::Tensor& y, const at::Tensor& I) {
  TORCH_CHECK(grad.is_cpu(), "grad must be a CPU tensor");
  TORCH_CHECK(x.is_cpu(), "x must be a CPU tensor");
  TORCH_CHECK(y.is_cpu(), "y must be a CPU tensor");
  TORCH_CHECK(I.is_cpu(), "I must be a CPU tensor");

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

  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "indexed_matmul1_backward", ([&] {
    indexed_matmul1_backward_x_impl<scalar_t>(
        grad_c.data_ptr<scalar_t>(), y_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), grad_x.data_ptr<scalar_t>(),
        b, m, n, e, o);
    indexed_matmul1_backward_y_impl<scalar_t>(
        grad_c.data_ptr<scalar_t>(), x_c.data_ptr<scalar_t>(),
        I_c.data_ptr<int64_t>(), grad_y.data_ptr<scalar_t>(),
        b, m, n, e, o);
  }));

  return std::make_tuple(std::move(grad_x), std::move(grad_y));
}

} // namespace

TORCH_LIBRARY_IMPL(efficient_indexed_matmul, CPU, m) {
  m.impl(TORCH_SELECTIVE_NAME("efficient_indexed_matmul::indexed_matmul1"),
         TORCH_FN(indexed_matmul1_forward_kernel));
  m.impl(TORCH_SELECTIVE_NAME("efficient_indexed_matmul::indexed_matmul1_backward"),
         TORCH_FN(indexed_matmul1_backward_kernel));
}

} // namespace efficient_indexed_matmul
