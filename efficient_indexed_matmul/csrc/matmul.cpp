#include "matmul.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch/types.h>

namespace efficient_indexed_matmul {

at::Tensor indexed_matmul1_forward(const at::Tensor& x, const at::Tensor& y, const at::Tensor& I) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("efficient_indexed_matmul::indexed_matmul1", "")
                       .typed<decltype(indexed_matmul1_forward)>();
  return op.call(x, y, I);
}

std::tuple<at::Tensor, at::Tensor> indexed_matmul1_backward(
    const at::Tensor& grad, const at::Tensor& x,
    const at::Tensor& y, const at::Tensor& I) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("efficient_indexed_matmul::indexed_matmul1_backward", "")
                       .typed<decltype(indexed_matmul1_backward)>();
  return op.call(grad, x, y, I);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}

TORCH_LIBRARY(efficient_indexed_matmul, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "efficient_indexed_matmul::indexed_matmul1(Tensor x, Tensor y, Tensor I) -> Tensor"));
  m.def(TORCH_SELECTIVE_SCHEMA(
      "efficient_indexed_matmul::indexed_matmul1_backward(Tensor grad, Tensor x, Tensor y, "
      "Tensor I) -> (Tensor, Tensor)"));
}

} // namespace efficient_indexed_matmul
