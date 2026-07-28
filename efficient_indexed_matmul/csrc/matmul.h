#pragma once

#include <ATen/ATen.h>

namespace efficient_indexed_matmul {

at::Tensor indexed_matmul1_forward(const at::Tensor& x, const at::Tensor& y, const at::Tensor& I);

std::tuple<at::Tensor, at::Tensor> indexed_matmul1_backward(
    const at::Tensor& grad, const at::Tensor& x,
    const at::Tensor& y, const at::Tensor& I);

} // namespace efficient_indexed_matmul
