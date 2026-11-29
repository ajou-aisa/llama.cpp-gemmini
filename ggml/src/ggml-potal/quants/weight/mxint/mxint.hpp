#pragma once

// MXINT weights -> PoTal operands, through the common weight reader and route.
//
//   block_mxint4: packed qs[16]; block_mxint8: signed-byte qs[32].
//   Both store 32 codes, m int16, padding[2], and channel_scale f32.
//   value = decoded_code * channel_scale * 2^m (m = INT16_MIN -> 0)
//
//   qs             -> B[k][n], packed adjacent INT4 or signed INT8
//   m              -> SCU carrier                     (wreader::read_mxint_carrier_validated)
//   channel_scale  -> F32 reconstruction, per column  (wreader::read_column_scale_validated)
//
// Beyond the reader's block checks (padding, finite channel_scale, m >= 0 or
// INT16_MIN), PoTal reconstructs with one scale per output column, so every
// block of a row must carry the same channel_scale bits (the rule Gemmini's
// rmd-compose enforces), the scale must not be negative, and a row with scale
// 0 may only hold zero blocks. Nothing is dequantized and requantized.

#include "../../../../ggml-npu-common/quantization/common/weight_reader.hpp"

#include <cstddef>
#include <cstdint>

struct npu_matmul_args;

namespace ggml::potal::quants::weight::mxint {

namespace wreader = ggml::npu::quants::wreader;

constexpr uint32_t block_k = 32; // Stored MXINT scale-block extent, independent of NPU DIM.

enum class status {
    ok,
    invalid,        // null output, stride too small
    route,          // resolve_weight_route_plan() is not the MXINT SCU route
    metadata,       // wreader::validate() failed (see the reader status)
    channel_scale,  // negative, or 0 in a row with a non-zero block
    scale_mismatch, // blocks of one row carry different channel_scale bits
};

const char * status_name(status s);

struct stats {
    uint64_t blocks       = 0;
    uint64_t zero_blocks  = 0; // m = INT16_MIN (zero carrier)
    uint64_t shift_blocks = 0; // carrier > 0: the SCU shifts (not x1)
    uint64_t zero_rows    = 0; // channel_scale == 0
    int32_t  min_m        = 0; // over non-zero blocks
    int32_t  max_m        = 0;
    double   sum_m        = 0; // for the mean over non-zero blocks
    float    min_channel_scale = 0.0f; // over rows with a non-zero scale
    float    max_channel_scale = 0.0f;
};

// args: J = N rows (output columns), K, and the matching MXINT weight view.
// Writes validated codes to B[k * ldb + n] for INT8, or nibble n of
// B + k*(ldb/2) for packed INT4 (even logical ldb).
//   carriers[(k / block_k) * cstride + n]  = carrier(m)
//   channel_scale[n]                       = the row's channel_scale
// Outputs are partially written when the status is not ok.
status unpack(const npu_matmul_args & args, int8_t * B, size_t ldb, uint32_t * carriers, size_t cstride,
              float * channel_scale, stats * st, wreader::WeightReaderStatus * reader = nullptr);

} // namespace ggml::potal::quants::weight::mxint
