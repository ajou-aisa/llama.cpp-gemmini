#pragma once

#include "rmd-types.hpp"

struct npu_matmul_args;

namespace ggml::npu::rmd {

struct ReferenceResidual {
    uint32_t local_row;
    uint32_t k; // original K
    int32_t  residual;
};

// Independent MXINT numerical oracle over validated packet grouping/order. It
// computes exact raw products per hardware fragment, applies SCU then Sat32
// add, and only then recomposes radix lanes using checked __int128.
RmdStatus reference_mxint_packet_correction(const npu_matmul_args &,
                                          const StripePacket &,
                                          std::vector<OutputValue> &);

// Explicit CPU-direct legacy oracle, not the MXINT NPU saturation oracle.
// Direct wide residual matmul in the block-scaled INT64 domain, without any
// radix decomposition. It intentionally remains separate from MXINT NPU
// semantics.
RmdStatus reference_direct_correction(const npu_matmul_args &            args,
                                      size_t                                 row_count,
                                      const std::vector<ReferenceResidual> & residuals,
                                      std::vector<OutputValue> &             correction);

// MXINT A4/A8 uses the hardware-equivalent fragment oracle. Other explicit
// reference routes retain their historical decomposition-only semantics.
RmdStatus reference_rmd_correction(const npu_matmul_args &            args,
                                   size_t                                 row_count,
                                   const std::vector<ReferenceResidual> & residuals,
                                   std::vector<OutputValue> &             correction);

} // namespace ggml::npu::rmd
