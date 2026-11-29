#include "stripe-residual.hpp"

#include "potal_hw_params.h"
#if defined(POTAL_W4A4)
#include "include/potal-int4.h"
#endif

#include "../../ggml-npu-common/residual/rmd/rmd-builder.hpp"
#include "trace/timeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#if defined(GGML_GEMMINI_TESTING)
#include <atomic>
#endif

namespace ggml::potal::residual {

namespace {

namespace exsia = ggml::npu::quants::act::exsia;

constexpr size_t HW_DIM = POTAL_HW_DIM; // not DIM: <gemmini_params.h> defines that macro
constexpr size_t RUN_K  = quants::weight::mxint::block_k; // execution K of one run: one MXINT scale block

static_assert(rmd::kBlockSize == RUN_K, "a residual run is one original weight block = one MXINT scale block");
static_assert(RUN_K % HW_DIM == 0, "a run is a whole number of DIM-wide passes");

#if defined(GGML_GEMMINI_TESTING)
std::atomic<uint64_t> decode_calls{ 0 };
#endif

struct decode_profile {
    size_t stripe;
    bool enabled;
    std::chrono::steady_clock::time_point start;

    explicit decode_profile(size_t id) : stripe(id) {
        const char * env = std::getenv("POTAL_PAIRED_PROFILE");
        enabled = env != nullptr && std::strcmp(env, "1") == 0;
        if (enabled) {
            start = std::chrono::steady_clock::now();
        }
    }

    ~decode_profile() {
        if (enabled) {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            std::fprintf(stderr, "[POTAL_DECODE_PROFILE] stripe=%zu elapsed_ms=%.6f\n", stripe, ms);
        }
    }
};

__extension__ typedef __int128 wide_t; // checked radix composition (no INT64 narrowing in between)

// Position of `lane` among the block's active lanes, or -1 when the block has no digit of it.
int lane_position(const rmd::BlockDescriptor & block, uint8_t lane) {
    for (uint8_t p = 0; p < block.active_lane_count; ++p) {
        if (block.lane_ids[p] == lane) {
            return p;
        }
    }
    return -1;
}

// Finite tests on the bits, as rmd-compose.cpp's finite_*_representation: an
// -ffast-math build may assume std::isfinite true.
bool finite_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const volatile uint32_t observed = bits;
    return (observed & 0x7f800000u) != 0x7f800000u;
}

bool finite_bits(double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const volatile uint64_t observed = bits;
    return (observed & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

// Prefill fast decode (GGML_POTAL_FAST_DECODE overrides the default): digit rows with the checks of
// rmd::read_packet_digit / read_group_digit evaluated once per (run, lane) instead of once per digit.
// Every check either holds for the whole (run, lane) or the function returns false, and the caller
// then runs the per-digit reference loop, so a malformed packet reports exactly the reference status.
// On true, out.rows / out.digits equal the reference loop's (same digits, same lane-major row order).
bool fast_decode_requested(size_t rows) {
    const char * env = std::getenv("GGML_POTAL_FAST_DECODE");
    if (env != nullptr) return std::strcmp(env, "ON") == 0 || std::strcmp(env, "1") == 0;
    // Mapping setup amortizes over prefill rows; sparse one-row decode keeps the reference loop.
    return rows >= 32;
}

// rmd-builder.cpp checked_activation_sizes (file-local there): one group's payload values and bytes.
bool activation_sizes(uint8_t digit_bits, size_t packed_rows, size_t padded_k_count, size_t & values, size_t & bytes) {
    const size_t group_rows = align_up(packed_rows, rmd::kArrayDim);
    if (group_rows == 0 || __builtin_mul_overflow(group_rows, padded_k_count, &values)) return false;
    if (digit_bits == 4 || digit_bits == 8) {
        bytes = values;
        return true;
    }
    return digit_bits == 16 && !__builtin_mul_overflow(values, sizeof(int16_t), &bytes);
}

bool fast_decode_rows(const rmd::StripePacket & packet, const std::vector<size_t> & offset, size_t k_compact,
                      const rmd::BalancedRadixContract & radix, decoded_packet & out) {
    if (packet.digit_storage != rmd::DigitStorage::signed_int8 || !packet.stacked_activation.signed_int16.empty() ||
        packet.stacked_activation.signed_int8.size() != packet.activation_value_count || radix.radix == 0 ||
        packet.lane_capacity != radix.lane_capacity || packet.row_count == 0) {
        return false;
    }
    const size_t rows = packet.row_count;
    const size_t runs = packet.blocks.size();
    const int8_t * payload = packet.stacked_activation.signed_int8.data();
    // Per (lane, run): the digits of every source row, -1 = no digit of this lane in this run.
    struct lane_run {
        bool                 present = false;
        std::vector<int64_t> row_base; // per source row: payload index of its group row, or -1 (absent row)
        std::vector<int32_t> k_slot;   // per compact k: group K rank, or -1 (absent K)
    };
    std::vector<lane_run> lr((size_t) packet.lane_capacity * runs);
    for (uint8_t lane = 0; lane < packet.lane_capacity; ++lane) {
        for (size_t r = 0; r < runs; ++r) {
            const rmd::BlockDescriptor & block = packet.blocks[r];
            const int                    pos   = lane_position(block, lane);
            if (pos < 0) continue;
            // read_packet_digit: argument and group checks.
            if ((size_t) pos >= block.active_lane_count || rows > block.rows_padded ||
                block.compact_k_count > block.padded_k_count) {
                return false;
            }
            const rmd::LaneGroupDescriptor * g  = nullptr;
            size_t                           gl = 0;
            for (const rmd::LaneGroupDescriptor & group : block.groups) {
                for (size_t i = 0; i < group.lane_positions.size(); ++i) {
                    if (group.lane_positions[i] == pos) {
                        if (g != nullptr) return false;
                        g  = &group;
                        gl = i;
                    }
                }
            }
            if (g == nullptr) return false;
            lane_run & e = lr[(size_t) lane * runs + r];
            e.k_slot.assign(block.compact_k_count, -1);
            for (size_t k = 0; k < block.compact_k_count; ++k) {
                const size_t index = (size_t) block.k_index_offset + k;
                if (index >= packet.k_indices.size() || packet.k_indices[index] >= rmd::kBlockSize) return false;
                const uint32_t bit = uint32_t{ 1 } << packet.k_indices[index];
                if ((g->k_mask & bit) != 0) e.k_slot[k] = __builtin_popcount(g->k_mask & (bit - 1));
                if ((size_t) std::max<int32_t>(e.k_slot[k], 0) >= g->padded_k_count) return false;
            }
            // read_group_digit: group metadata and payload extent checks.
            if (gl >= g->lane_positions.size() || block.active_lane_count == 0 ||
                block.active_lane_count > radix.lane_capacity ||
                block.rows_padded != align_up(packet.row_count, rmd::kArrayDim) ||
                g->lane_positions.size() > radix.lane_capacity || g->lane_positions[gl] >= block.active_lane_count ||
                block.lane_ids[g->lane_positions[gl]] >= radix.lane_capacity ||
                (block.active_lane_mask & static_cast<uint16_t>(1u << block.lane_ids[g->lane_positions[gl]])) == 0) {
                return false;
            }
            size_t values = 0, bytes = 0, value_end = 0, byte_end = 0;
            if (!activation_sizes(packet.digit_bits, g->row_ids.size(), g->padded_k_count, values, bytes) ||
                g->activation_byte_count != bytes || __builtin_add_overflow((size_t) g->activation_offset, values, &value_end) ||
                __builtin_add_overflow((size_t) g->activation_byte_offset, bytes, &byte_end) ||
                value_end > packet.activation_value_count || g->activation_byte_offset != g->activation_offset ||
                g->row_offsets.front() != 0 || g->row_offsets[g->lane_positions.size()] != g->row_ids.size()) {
                return false;
            }
            const size_t first = g->row_offsets[gl], last = g->row_offsets[gl + 1];
            if (first >= last || last > g->row_ids.size()) return false;
            // Every value a read can reach lies in [activation_offset, value_end): check the digit range once.
            for (size_t v = g->activation_offset; v < value_end; ++v) {
                if (payload[v] < radix.digit_min || payload[v] > radix.digit_max) return false;
            }
            e.row_base.assign(rows, -1);
            for (size_t i = first; i < last; ++i) {
                const size_t src = g->row_ids[i];
                if (src >= rows || (i > first && g->row_ids[i] <= g->row_ids[i - 1])) return false;
                e.row_base[src] = (int64_t) (g->activation_offset + i * g->padded_k_count);
            }
            e.present = true;
        }
    }
    std::vector<int8_t> row(k_compact);
    for (uint8_t lane = 0; lane < packet.lane_capacity; ++lane) {
        for (size_t src = 0; src < rows; ++src) {
            std::fill(row.begin(), row.end(), int8_t{ 0 });
            bool active = false;
            for (size_t r = 0; r < runs; ++r) {
                const lane_run & e = lr[(size_t) lane * runs + r];
                if (!e.present || e.row_base[src] < 0) continue; // no digit or an absent row: zeros
                const int8_t * base = payload + e.row_base[src];
                int8_t *       dst  = row.data() + offset[r];
                for (size_t k = 0; k < e.k_slot.size(); ++k) {
                    if (e.k_slot[k] < 0) continue;
                    dst[k] = base[e.k_slot[k]];
                    active = active || dst[k] != 0;
                }
            }
            if (active) {
                out.rows.push_back({ lane, (uint32_t) src });
                out.digits.insert(out.digits.end(), row.begin(), row.end());
            }
        }
    }
    return true;
}

} // namespace

#if defined(GGML_GEMMINI_TESTING)
void reset_decode_packet_calls() {
    decode_calls.store(0, std::memory_order_relaxed);
}

uint64_t decode_packet_calls() {
    return decode_calls.load(std::memory_order_relaxed);
}
#endif

request::~request() {
    for (void * p : blocks) {
        std::free(p);
    }
}

void request::abandon() {
    for (void *& p : blocks) {
        p = nullptr;
    }
}

void request::reset() {
    for (void *& p : blocks) {
        std::free(p);
        p = nullptr;
    }
    runs.clear();
    rows.clear();
    m = n = k_compact = k_execution = 0;
    a        = nullptr;
    b        = nullptr;
    carriers = nullptr;
    c        = nullptr;
    lda = ldb = cstride = ldc = 0;
    plan                      = {};
}

bool request::allocate(size_t m_rows, size_t n_cols, size_t k_exec, size_t runs_count, size_t weight_ldb,
                       size_t weight_cstride) {
    const size_t m_pad = align_up(m_rows, HW_DIM);
#if defined(POTAL_W4A4)
    lda                = 2 * align_up(potal_int4_row_bytes(k_exec), POTAL_HW_MAX_BYTES);
#else
    lda                = align_up(k_exec, POTAL_HW_MAX_BYTES);
#endif
    ldb                = weight_ldb;
    cstride            = weight_cstride;
    ldc                = align_up(n_cols, HW_DIM);
#if defined(POTAL_W4A4)
    a        = static_cast<int8_t *>(blocks[0] = dma_alloc(m_pad * (lda / 2)));
    b        = static_cast<int8_t *>(blocks[1] = dma_alloc(k_exec * (ldb / 2)));
#else
    a        = static_cast<int8_t *>(blocks[0] = dma_alloc(m_pad * lda));
    b        = static_cast<int8_t *>(blocks[1] = dma_alloc(k_exec * ldb));
#endif
    carriers = static_cast<uint32_t *>(blocks[2] = dma_alloc(runs_count * cstride * sizeof(uint32_t)));
    c        = static_cast<int32_t *>(blocks[3] = dma_alloc(m_pad * ldc * sizeof(int32_t)));
    return a && b && carriers && c;
}

#if defined(POTAL_W4A4)
rmd::RmdStatus decode_packet(const rmd::StripePacket & packet, const prepared_weight & w, decoded_packet & out) {
    if (packet.logical_j != w.n || packet.logical_k != w.k || w.b == nullptr || w.carriers == nullptr) {
        out = {};
        return rmd::RmdStatus::invalid_arguments;
    }
    return decode_packet(packet, out);
}

rmd::RmdStatus decode_packet(const rmd::StripePacket & packet, decoded_packet & out) try {
#else
rmd::RmdStatus decode_packet(const rmd::StripePacket & packet, const prepared_weight & w, decoded_packet & out) try {
#endif
#if defined(GGML_GEMMINI_TESTING)
    decode_calls.fetch_add(1, std::memory_order_relaxed);
#endif
    const decode_profile profile(packet.stripe_id);
    out = decoded_packet{};
    {
        ::potal::timeline::scoped_span span(::potal::timeline::active(), ::potal::timeline::stage::decode_validate, 0,
                                            0, (uint32_t) packet.stripe_id, ::potal::timeline::no_id);
        if (rmd::validate_packet(packet) != rmd::RmdStatus::success) {
            return rmd::RmdStatus::invalid_packet;
        }
    }
    ::potal::timeline::scoped_span rows_span(::potal::timeline::active(), ::potal::timeline::stage::decode_rows, 0, 0,
                                             (uint32_t) packet.stripe_id, ::potal::timeline::no_id);
    if (packet.digit_bits != 4 && packet.digit_bits != 8) {
        return rmd::RmdStatus::unsupported_route;
    }
#if !defined(POTAL_W4A4)
    if (packet.logical_j != w.n || packet.logical_k != w.k || w.b == nullptr || w.carriers == nullptr) {
        return rmd::RmdStatus::invalid_arguments;
    }
#endif
    const rmd::BalancedRadixContract radix = rmd::balanced_radix_contract(packet.digit_bits);

    // Runs: the packet's blocks (validated: block id ascending), their compact K.
    const size_t        runs = packet.blocks.size();
    std::vector<size_t> offset; // compact offset of each run
    out.runs.reserve(runs);
    for (const rmd::BlockDescriptor & block : packet.blocks) {
#if defined(POTAL_W4A4)
        if ((size_t) block.block_id > (packet.logical_k - 1) / RUN_K ||
#else
        if ((size_t) block.block_id > (w.k - RUN_K) / RUN_K ||
#endif
            block.k_index_offset + (size_t) block.compact_k_count > packet.k_indices.size()) {
            return rmd::RmdStatus::invalid_packet;
        }
        run r;
        r.block_id = block.block_id;
        for (size_t i = 0; i < block.compact_k_count; ++i) {
            const uint16_t local_k = packet.k_indices[block.k_index_offset + i];
            if (local_k >= RUN_K || (!r.local_k.empty() && local_k <= r.local_k.back())) {
                return rmd::RmdStatus::invalid_packet;
            }
            r.local_k.push_back(local_k);
        }
        offset.push_back(out.k_compact);
        out.k_compact += r.local_k.size();
        out.runs.push_back(std::move(r));
    }

    // Rows: lane-major, then source row; one compact digit row each.
    if (fast_decode_requested(packet.row_count)) {
        if (fast_decode_rows(packet, offset, out.k_compact, radix, out)) {
            return out.rows.empty() ? rmd::RmdStatus::invalid_packet : rmd::RmdStatus::success;
        }
        out.rows.clear(); // a hoisted check failed: the reference loop reports the exact status
        out.digits.clear();
    }
    std::vector<int8_t> row(out.k_compact);
    for (uint8_t lane = 0; lane < packet.lane_capacity; ++lane) {
        for (size_t src = 0; src < packet.row_count; ++src) {
            std::fill(row.begin(), row.end(), int8_t{ 0 });
            bool active = false;
            for (size_t r = 0; r < runs; ++r) {
                const rmd::BlockDescriptor & block = packet.blocks[r];
                const int                    pos   = lane_position(block, lane);
                if (pos < 0) {
                    continue; // no digit of this lane in this run: zeros
                }
                for (size_t k = 0; k < block.compact_k_count; ++k) {
                    int32_t              digit  = 0;
                    const rmd::RmdStatus status = rmd::read_packet_digit(packet, block, (uint8_t) pos, src, k, digit);
                    if (status != rmd::RmdStatus::success) {
                        return status;
                    }
                    if (digit < radix.digit_min || digit > radix.digit_max) {
                        return rmd::RmdStatus::overflow;
                    }
                    row[offset[r] + k] = (int8_t) digit;
                    active             = active || digit != 0;
                }
            }
            if (active) {
                out.rows.push_back({ lane, (uint32_t) src });
                out.digits.insert(out.digits.end(), row.begin(), row.end());
            }
        }
    }
    if (out.rows.empty()) {
        return rmd::RmdStatus::invalid_packet; // a sealed packet carries at least one nonzero digit
    }
    return rmd::RmdStatus::success;
} catch (const std::bad_alloc &) {
    return rmd::RmdStatus::allocation_failure;
} catch (const std::length_error &) {
    return rmd::RmdStatus::overflow;
}

rmd::RmdStatus build_request(const rmd::StripePacket & packet, const prepared_weight & w, request & out) {
    out.reset();
    decoded_packet       decoded;
    const rmd::RmdStatus status = decode_packet(packet, w, decoded);
    if (status != rmd::RmdStatus::success) {
        return status;
    }
    return build_request_from_decoded(std::move(decoded), w, out);
}

rmd::RmdStatus build_request_from_decoded(decoded_packet && decoded, const prepared_weight & w, request & out) try {
    out.reset();
    const size_t runs = decoded.runs.size();
    out.runs          = std::move(decoded.runs);
    out.rows          = std::move(decoded.rows);
    out.k_compact     = decoded.k_compact;
    out.k_execution   = RUN_K * runs;
    out.n             = w.n;
    out.m             = out.rows.size();

    if (!out.allocate(out.m, out.n, out.k_execution, runs, w.ldb, w.cstride)) {
        return rmd::RmdStatus::allocation_failure;
    }
    // K32 padded lowering: run r's compact digits first, then zero K.
#if defined(POTAL_W4A4)
    std::vector<int8_t> logical(out.k_execution, 0);
#endif
    for (size_t i = 0; i < out.m; ++i) {
        const int8_t * src = decoded.digits.data() + i * out.k_compact;
        for (size_t r = 0; r < runs; ++r) {
#if defined(POTAL_W4A4)
            std::memcpy(logical.data() + r * RUN_K, src, out.runs[r].local_k.size());
#else
            std::memcpy(out.a + i * out.lda + r * RUN_K, src, out.runs[r].local_k.size());
#endif
            src += out.runs[r].local_k.size();
#if defined(POTAL_W4A4)
        }
        if (potal_int4_pack_rows(reinterpret_cast<uint8_t *>(out.a) + i * (out.lda / 2),
                                out.lda / 2, out.lda / 2, logical.data(), out.k_execution,
                                1, out.k_execution) != POTAL_OK) {
            return rmd::RmdStatus::invalid_arguments;
#endif
        }
    }
    // Gather from the prepared weight: run r's compact K first, then zero K.
    for (size_t r = 0; r < runs; ++r) {
        const run & cur = out.runs[r];
        for (size_t kk = 0; kk < cur.local_k.size(); ++kk) {
            const size_t k_src = (size_t) cur.block_id * RUN_K + cur.local_k[kk];
#if defined(POTAL_W4A4)
            std::memcpy(out.b + (r * RUN_K + kk) * (out.ldb / 2),
                        w.b + k_src * (w.ldb / 2), potal_int4_row_bytes(w.n));
#else
            std::memcpy(out.b + (r * RUN_K + kk) * out.ldb, w.b + k_src * w.ldb, w.n);
#endif
        }
        std::memcpy(out.carriers + r * out.cstride, w.carriers + (size_t) cur.block_id * w.cstride,
                    w.n * sizeof(uint32_t));
    }

    // The residual plan: once, now that the packet fixed M_r and K_execution.
    if (potal_tile_select(out.m, out.n, out.k_execution, (uint32_t) (RUN_K / HW_DIM), &out.plan) != POTAL_OK) {
        return rmd::RmdStatus::unsupported_route;
    }
    return rmd::RmdStatus::success;
} catch (const std::bad_alloc &) {
    return rmd::RmdStatus::allocation_failure;
} catch (const std::length_error &) {
    return rmd::RmdStatus::overflow;
}

rmd::RmdStatus reconstruct(const rmd::StripePacket & packet, const request & req,
                           rmd::BlockScaledInt64Correction & out) {
    if (req.m != req.rows.size()) {
        return rmd::RmdStatus::invalid_arguments;
    }
    return reconstruct_rows(packet, req.rows, req.c, req.ldc, req.n, out);
}

rmd::RmdStatus reconstruct_rows(const rmd::StripePacket & packet, const std::vector<lane_row> & rows,
                                const int32_t * c_rows, size_t ldc, size_t n,
                                rmd::BlockScaledInt64Correction & out) try {
    const rmd::BalancedRadixContract radix = rmd::balanced_radix_contract(packet.digit_bits);
    size_t                           value_count = 0;
    if (radix.radix == 0 || c_rows == nullptr || ldc < n || n != packet.logical_j ||
        __builtin_mul_overflow(packet.row_count, n, &value_count)) {
        return rmd::RmdStatus::invalid_arguments;
    }
    std::vector<wide_t> wide(value_count, 0);
    for (size_t i = 0; i < rows.size(); ++i) {
        const lane_row & row = rows[i];
        if (row.lane >= radix.lane_capacity || row.source_row >= packet.row_count ||
            (i > 0 && (row.lane < rows[i - 1].lane ||
                       (row.lane == rows[i - 1].lane && row.source_row <= rows[i - 1].source_row)))) {
            return rmd::RmdStatus::invalid_packet;
        }
        wide_t place = 1;
        for (uint8_t lane = 0; lane < row.lane; ++lane) {
            if (__builtin_mul_overflow(place, (wide_t) radix.radix, &place)) {
                return rmd::RmdStatus::overflow;
            }
        }
        const int32_t * c   = c_rows + i * ldc;
        wide_t *        dst = wide.data() + (size_t) row.source_row * n;
        for (size_t col = 0; col < n; ++col) {
            wide_t term = c[col];
            if (__builtin_mul_overflow(term, place, &term) || __builtin_add_overflow(dst[col], term, &dst[col])) {
                return rmd::RmdStatus::overflow;
            }
        }
    }
    rmd::BlockScaledInt64Correction staged;
    staged.values.resize(value_count);
    for (size_t i = 0; i < value_count; ++i) {
        if (wide[i] > std::numeric_limits<int64_t>::max() || wide[i] < std::numeric_limits<int64_t>::min()) {
            return rmd::RmdStatus::overflow;
        }
        staged.values[i] = (int64_t) wide[i];
    }
    out = std::move(staged);
    return rmd::RmdStatus::success;
} catch (const std::bad_alloc &) {
    return rmd::RmdStatus::allocation_failure;
} catch (const std::length_error &) {
    return rmd::RmdStatus::overflow;
}

template<bool FromMain>
static rmd::RmdStatus merge_mxint(const prepared_weight & weight, size_t row_begin, size_t row_end,
                                  const exsia::StripeMetadataSnapshot & metadata,
                                  const rmd::BlockScaledInt64Correction & correction, float * out, size_t out_rows,
                                  size_t row_stride, size_t col_stride, size_t * nonzero,
                                  main_readback main) try {
    // Layout: rmd-compose.cpp prepare_merge_layout.
    const size_t n = weight.n;
    if (out == nullptr || weight.scale == nullptr || n == 0 || row_begin > row_end || row_end > out_rows ||
        row_stride == 0 || col_stride == 0) {
        return rmd::RmdStatus::invalid_arguments;
    }
    const size_t rows   = row_end - row_begin;
    if constexpr (FromMain) {
        size_t last_row = 0, last_cell = 0;
        if (main.data == nullptr || main.stride < n ||
            (rows != 0 && (__builtin_mul_overflow(rows - 1, main.stride, &last_row) ||
                           __builtin_add_overflow(last_row, n - 1, &last_cell)))) {
            return rmd::RmdStatus::invalid_arguments;
        }
    }
    size_t       values = 0, row_offset = 0, col_offset = 0, last = 0;
    if (__builtin_mul_overflow(rows, n, &values) || correction.values.size() != values) {
        return rmd::RmdStatus::invalid_arguments;
    }
    if (rows != 0 && (__builtin_mul_overflow(row_end - 1, row_stride, &row_offset) ||
                      __builtin_mul_overflow(n - 1, col_stride, &col_offset) ||
                      __builtin_add_overflow(row_offset, col_offset, &last))) {
        return rmd::RmdStatus::invalid_arguments;
    }

    // Column scales: validated with the whole weight by prepare_weight(), only
    // re-tested here as the Gemmini merge tests its prepared ones.
    for (size_t col = 0; col < n; ++col) {
        if (!finite_bits(weight.scale[col])) {
            return rmd::RmdStatus::unsupported_route;
        }
    }

    // ActivationMetadataView over this stripe's one theta: rows present, a
    // theta, and float(2^theta) finite and positive.
    if (rows == 0 || metadata.theta == std::numeric_limits<int16_t>::min()) {
        return rmd::RmdStatus::invalid_arguments;
    }
    const float activation_scale = std::ldexp(1.0f, metadata.theta);
    if (!finite_bits(activation_scale) || !(activation_scale > 0.0f)) {
        return rmd::RmdStatus::invalid_arguments;
    }

    // merge_rmd_correction_checked, integer route: count the raw corrections
    // (lane terms may cancel; a zero scale must not hide them), stage every
    // cell, then commit.
    std::vector<float> staged(values);
    size_t             staged_nonzero = 0;
    for (size_t row = 0; row < rows; ++row) {
        const float *   dst = out + (row_begin + row) * row_stride;
        const int64_t * src = correction.values.data() + row * n;
        float *         stg = staged.data() + row * n;
        for (size_t col = 0; col < n; ++col) {
            const int64_t value = src[col];
            staged_nonzero += value != 0;
            const double domain_value = static_cast<double>(value) * static_cast<double>(weight.scale[col]);
            const double scaled       = domain_value * static_cast<double>(activation_scale);
            const float  delta        = static_cast<float>(scaled);
            float main_value;
            if constexpr (FromMain) {
                main_value = static_cast<float>(static_cast<double>(main.data[row * main.stride + col]) *
                                                main.activation_scale * static_cast<double>(weight.scale[col]));
            } else {
                main_value = dst[col * col_stride];
            }
            const float  merged       = main_value + delta;
            if (!finite_bits(domain_value) || !finite_bits(scaled) || !finite_bits(delta) || !finite_bits(merged)) {
                return rmd::RmdStatus::overflow;
            }
            stg[col] = merged;
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        float *       dst = out + (row_begin + row) * row_stride;
        const float * stg = staged.data() + row * n;
        for (size_t col = 0; col < n; ++col) {
            dst[col * col_stride] = stg[col];
        }
    }
    if (nonzero != nullptr) {
        *nonzero = staged_nonzero;
    }
    return rmd::RmdStatus::success;
} catch (const std::bad_alloc &) {
    return rmd::RmdStatus::allocation_failure;
}

rmd::RmdStatus merge_prepared_mxint(const prepared_weight & weight, size_t row_begin, size_t row_end,
    const exsia::StripeMetadataSnapshot & metadata, const rmd::BlockScaledInt64Correction & correction,
    float * out, size_t out_rows, size_t row_stride, size_t col_stride, size_t * nonzero) {
    return merge_mxint<false>(weight, row_begin, row_end, metadata, correction, out, out_rows,
                            row_stride, col_stride, nonzero, {});
}

rmd::RmdStatus merge_main_residual_mxint(const prepared_weight & weight, size_t row_begin, size_t row_end,
    const exsia::StripeMetadataSnapshot & metadata, const rmd::BlockScaledInt64Correction & correction,
    main_readback main, float * out, size_t out_rows, size_t row_stride, size_t col_stride, size_t * nonzero) {
    return merge_mxint<true>(weight, row_begin, row_end, metadata, correction, out, out_rows,
                           row_stride, col_stride, nonzero, main);
}

} // namespace ggml::potal::residual
