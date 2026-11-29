#include "mxint.hpp"

#include "../../../../ggml-npu-common/types/matmul.hpp"
#include "../../../../ggml-npu-common/quantization/common/mxint_scu.hpp"
#include "../../../../ggml-npu-common/quantization/common/weight_route.hpp"
#if defined(POTAL_W4A4)
#include "potal-int4.h"

#endif

#include <algorithm>
#include <cstring>

static_assert(QK4_HP == ggml::potal::quants::weight::mxint::block_k &&
              QK8_HP == ggml::potal::quants::weight::mxint::block_k,
              "MXINT scale block differs from its stored weight formats");

namespace ggml::potal::quants::weight::mxint {

namespace {

namespace wroute = ggml::npu::quants::wroute;

uint32_t float_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

} // namespace

const char * status_name(status s) {
    switch (s) {
        case status::ok:             return "ok";
        case status::invalid:        return "invalid";
        case status::route:          return "route";
        case status::metadata:       return "metadata";
        case status::channel_scale:  return "channel_scale";
        case status::scale_mismatch: return "scale_mismatch";
    }
    return "unknown";
}

status unpack(const npu_matmul_args & args, int8_t * B, size_t ldb, uint32_t * carriers, size_t cstride,
              float * channel_scale, stats * st, wreader::WeightReaderStatus * reader) {
    if (B == nullptr || carriers == nullptr || channel_scale == nullptr || st == nullptr || ldb < args.J ||
#if defined(POTAL_W4A4)
        cstride < args.J || (ldb & 1) ||
        args.weight_format != npu_matmul_args::weight_format_t::mxint4) {
#else
        cstride < args.J) {
#endif
        return status::invalid;
    }
    // The carrier domain the NPU consumes (as rmd-compose resolves it for MXINT).
    const wroute::WeightRoutePlan plan =
        wroute::resolve_weight_route_plan(args, wroute::WeightScaleInfoMode::ResidualMxintScu);
    if (!plan.valid) {
        // The resolver runs wreader::validate() on MXINT plans and keeps only the
        // route status. Repeat it on the rejected plan (reads are bounds-checked)
        // so a block metadata failure reports as metadata with its reader status.
        if (plan.mxint_carriers && plan.status == wroute::WeightRouteStatus::InvalidMetadata) {
            const wreader::WeightReaderStatus rs = wreader::validate(args, plan);
            if (rs != wreader::WeightReaderStatus::Success) {
                if (reader != nullptr) {
                    *reader = rs;
                }
                return status::metadata;
            }
        }
        return status::route;
    }
    if (!plan.mxint_carriers || plan.scales.block_size != block_k) {
        return status::route;
    }
    // A valid plan already passed wreader::validate() inside the resolver.
    if (reader != nullptr) {
        *reader = wreader::WeightReaderStatus::Success;
    }

#if defined(POTAL_W4A4)
    const size_t nb = args.native_blocks_per_row;
#else
    const size_t nb = args.mxint8_blocks_per_row;
#endif
    stats        s;
    bool         have_m     = false;
    bool         have_scale = false;
    for (size_t n = 0; n < args.J; ++n) {
#if defined(POTAL_W4A4)
        const wreader::ColumnScaleResult cs = wreader::read_column_scale_validated(args, plan, n, 0);
        if (!cs.ok()) {
#else
        const wreader::MxintCarrierResult first = wreader::read_mxint_carrier_validated(args, plan, n, 0);
        if (!first.ok()) {
#endif
            if (reader != nullptr) {
#if defined(POTAL_W4A4)
                *reader = cs.status;
#else
                *reader = first.status;
#endif
            }
            return status::metadata;
        }
#if defined(POTAL_W4A4)
        const float    row_scale  = cs.column_scale;
#else
        const float    row_scale  = first.column_scale;
#endif
        const uint32_t scale_bits = float_bits(row_scale);
        if ((scale_bits & 0x80000000u) != 0) {
            return status::channel_scale;
        }
        const bool zero_scale = scale_bits == 0;
        for (size_t b = 0; b < nb; ++b) {
#if defined(POTAL_W4A4)
            const wreader::MxintCarrierResult c = wreader::read_mxint_carrier_validated(args, plan, n, b);
#else
            const wreader::MxintCarrierResult c = b == 0 ? first : wreader::read_mxint_carrier_validated(args, plan, n, b);
#endif
            if (!c.ok()) {
                if (reader != nullptr) {
                    *reader = c.status;
                }
                return status::metadata;
            }
            if (float_bits(c.column_scale) != scale_bits) {
                return status::scale_mismatch;
            }
            if (c.carrier == ggml::npu::quants::mxint::zero_carrier) {
                s.zero_blocks++;
            } else {
                if (zero_scale) {
                    return status::channel_scale;
                }
                const int32_t m = static_cast<int32_t>(c.carrier);
                s.min_m         = have_m ? std::min(s.min_m, m) : m;
                s.max_m         = have_m ? std::max(s.max_m, m) : m;
                s.sum_m += m;
                s.shift_blocks += m > 0 ? 1 : 0;
                have_m = true;
            }
            carriers[b * cstride + n] = c.carrier;
        }
        s.blocks += nb;
        channel_scale[n] = row_scale;
        if (zero_scale) {
            s.zero_rows++;
        } else {
            s.min_channel_scale = have_scale ? std::min(s.min_channel_scale, row_scale) : row_scale;
            s.max_channel_scale = have_scale ? std::max(s.max_channel_scale, row_scale) : row_scale;
            have_scale          = true;
        }
    }

#if defined(POTAL_W4A4)
    // The validated reader decodes GGUF offset-binary half-block order.
    // Transpose logical J-by-K codes, then pack adjacent output columns.
    // Keep all metadata/row checks above: rejected inputs retain their partial
    // carrier/scale writes and never touch B. Validated storage is immutable.
    // Resolve a native block once per column and K tile, not once per code.
    static_assert(NPU_D >= 2 && NPU_D % 2 == 0, "packed column tiles must start on byte boundaries");
    constexpr size_t tile_k = NPU_D < block_k ? NPU_D : block_k;
    uint16_t local_k[NPU_D];
    int32_t values[NPU_D * NPU_D];
    for (size_t k0 = 0; k0 < args.K; k0 += tile_k) {
        const size_t nk = std::min(tile_k, args.K - k0);
        for (size_t i = 0; i < nk; ++i) {
            local_k[i] = static_cast<uint16_t>(k0 % block_k + i);
            std::memset(reinterpret_cast<uint8_t *>(B) + (k0 + i) * (ldb / 2), 0, ldb / 2);
        }
        for (size_t n0 = 0; n0 < args.J; n0 += NPU_D) {
            const size_t nn = std::min(static_cast<size_t>(NPU_D), args.J - n0);
            size_t resolutions = 0;
            const auto rs = wreader::read_code_tile_validated(
                args, plan, k0 / block_k, local_k, nk, n0, nn, values, resolutions);
            if (rs != wreader::WeightReaderStatus::Success) {
                if (reader != nullptr) *reader = rs;
                return status::metadata;
            }
            for (size_t i = 0; i < nk; ++i) {
                uint8_t * dst = reinterpret_cast<uint8_t *>(B) + (k0 + i) * (ldb / 2) + n0 / 2;
                size_t n = 0;
                for (; n + 1 < nn; n += 2) {
                    dst[n / 2] = potal_int4_pack_pair(static_cast<int8_t>(values[i * NPU_D + n]),
                                                    static_cast<int8_t>(values[i * NPU_D + n + 1]));
                }
                if (n < nn) {
                    dst[n / 2] = potal_int4_pack_pair(static_cast<int8_t>(values[i * NPU_D + n]), 0);
#else
    // qs -> B[k][n]. Every block passed the reader's checks above, so the qs
    // are read per block (as wreader::read_code_tile_validated does), not per
    // element through read_code_validated. Column tiles keep the transpose in
    // cache: each B row segment is written contiguously.
    constexpr size_t tile_n = 16;
    for (size_t n0 = 0; n0 < args.J; n0 += tile_n) {
        const size_t n1 = std::min(args.J, n0 + tile_n);
        for (size_t b = 0; b < nb; ++b) {
            const block_mxint8 * row_blocks[tile_n];
            for (size_t n = n0; n < n1; ++n) {
                row_blocks[n - n0] = args.mxint8_block(n, b);
                if (row_blocks[n - n0] == nullptr) {
                    return status::metadata; // unreachable after validation
                }
            }
            for (size_t i = 0; i < block_k; ++i) {
                int8_t * dst = B + (b * block_k + i) * ldb;
                for (size_t n = n0; n < n1; ++n) {
                    dst[n] = row_blocks[n - n0]->qs[i];
#endif
                }
            }
        }
    }
    *st = s;
    return status::ok;
}

} // namespace ggml::potal::quants::weight::mxint
