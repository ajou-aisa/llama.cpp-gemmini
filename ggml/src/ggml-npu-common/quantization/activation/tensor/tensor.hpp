#pragma once

#include "types.hpp"

#include <cstddef>

struct ggml_tensor;
struct npu_matmul_args;

namespace ggml::npu::quants::act::tensor {
void set_config(Meta & meta);

// TENSOR quantization of one value set (RMD off): one symmetric scale, max|x| / QMAX (1 when all
// are zero), and each value rounded to nearest (lrint) and clipped to [QMIN, QMAX].
float scale_for(double max_abs);
int32_t quantize_value(float value, float scale);

bool quantize(const ggml_tensor * src, npu_matmul_args & args);

bool dequantize_activation(float *                     dst,
                           size_t                      dst_row_stride,
                           size_t                      dst_col_stride,
                           size_t                      rows,
                           size_t                      cols,
                           const npu_matmul_args & args);

} // namespace ggml::npu::quants::act::tensor
