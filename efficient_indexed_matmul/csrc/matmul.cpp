// Schemas of the efficient_indexed_matmul operators (LibTorch stable ABI).
//
// The CUDA kernels are registered in cuda/matmul_kernel.cu. The CPU implementation, the fake (meta) kernels for
// torch.compile and the autograd formula are registered in Python (ops.py).

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(efficient_indexed_matmul, m) {
  m.def("indexed_matmul1(Tensor x, Tensor y, Tensor I) -> Tensor");
  // A gradient that is not requested is returned as an empty (0,) tensor.
  m.def(
      "indexed_matmul1_backward(Tensor grad, Tensor x, Tensor y, Tensor I, bool x_requires_grad, "
      "bool y_requires_grad) -> (Tensor, Tensor)");
}
