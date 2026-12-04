#include "../ggml-gemmini-geometry.hpp"
#include "attention.hpp"
#include "../stage-span.hpp"
#if defined(GGML_GEMMINI_PB)
#include "../pb/pb-attention.hpp"
#endif
#include "../potal-sensitivity.hpp"

#include "npu-matmul-config.hpp"
#include "../ggml-gemmini-geometry.hpp"
#include "../../ggml-npu-common/quantization/activation/exsia/local.hpp"
#include "../../ggml-npu-common/quantization/activation/exsia/exsia_shift.hpp"
#include "../../ggml-npu-common/quantization/common/mxint_scu.hpp"
#include "../../ggml-npu-common/quantization/common/math.hpp"
#include "../../ggml-npu-common/residual/rmd/rmd-bitmap-builder.hpp"
#include "../residual/rmd/rmd-run-aware.hpp"
#if GGML_GEMMINI_TENSOR_ATTENTION
#include "execution.hpp"
#include "../../ggml-npu-common/quantization/activation/tensor/tensor.hpp"
#endif
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
#include "../../ggml-npu-common/evaluation/cuda-exact/ggml-cuda-potal-attention.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ggml::gemmini {
#if defined(GGML_GEMMINI_PB)
namespace {
uint64_t pb_completed_qk = 0, pb_completed_pv = 0;
}
bool attention_supported(const ggml_tensor * op) {
    return pb::attention_supported(op);
}
uint64_t attention_completed_nodes(ggml_gemmini_attention_role role) {
    return role == GGML_GEMMINI_ATTENTION_QK ? pb_completed_qk : pb_completed_pv;
}
int attention_anchor() { return 0; }
const char * attention_execution_backend() { return "gemmini_pb"; }
rmd::RmdStatus attention_execute(ggml_tensor * op, AttentionMetrics & metrics, AttentionCache *) {
    const auto status = pb::execute_attention(op);
    if (status != pb::Status::success)
        return status == pb::Status::allocation_failure ? rmd::RmdStatus::allocation_failure :
                                                        rmd::RmdStatus::invalid_arguments;
    const bool qk = ggml_gemmini_get_attention_role(op) == GGML_GEMMINI_ATTENTION_QK;
    ++(qk ? metrics.qk_nodes : metrics.pv_nodes);
    ++(qk ? pb_completed_qk : pb_completed_pv);
    return rmd::RmdStatus::success;
}
#else
#if GGML_GEMMINI_ENABLE_A4NKS_ATTENTION
namespace {
using rmd::RmdStatus;
namespace exsia = quants::act::exsia;
constexpr size_t bk = 32;
constexpr int pe_bits = GGML_GEMMINI_ACTIVATION_BITS;
constexpr int code_bits = 2 * pe_bits;
constexpr int radix = 1 << pe_bits;
constexpr int zero_point = radix / 2;
constexpr int16_t neg = std::numeric_limits<int16_t>::min();
std::atomic<uint64_t> completed_qk{0}, completed_pv{0};

void require(bool valid, RmdStatus status = RmdStatus::invalid_arguments) {
    if (!valid) throw status;
}

struct NearestRounding {
    int previous = std::fegetround();
    NearestRounding() { require(previous != -1 && std::fesetround(FE_TONEAREST) == 0); }
    ~NearestRounding() { std::fesetround(previous); }
};

float read_value(const ggml_tensor & t, size_t k, size_t row, size_t head, size_t batch) {
    const auto * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + head*t.nb[2] + batch*t.nb[3];
    float value;
    if (t.type == GGML_TYPE_F16) {
        ggml_fp16_t half;
        std::memcpy(&half, p, sizeof(half));
        value = ggml_fp16_to_fp32(half);
    } else {
        std::memcpy(&value, p, sizeof(value));
    }
    require(std::isfinite(value));
    return value;
}

void scaled_add(int64_t & accumulator, int64_t part, int shift) {
    if (!part) return;
    require(shift >= 0 && shift <= 63, RmdStatus::overflow);
    const __int128 sum = static_cast<__int128>(accumulator) +
                         static_cast<__int128>(part) * (static_cast<__int128>(1) << shift);
    require(sum >= std::numeric_limits<int64_t>::min() && sum <= std::numeric_limits<int64_t>::max(),
            RmdStatus::overflow);
    accumulator = static_cast<int64_t>(sum);
}

size_t stripe_rows(size_t rows, size_t columns, size_t k) {
    const auto geometry = make_potal_quantization_geometry({rows, columns, k}, pe_bits);
    require(geometry.ok());
    return geometry.geometry.stripe_rows;
}

using Stationary = AttentionStationary;

Stationary stationary(const ggml_tensor & t, size_t head, size_t batch, bool qk) {
    Stationary w;
    w.k = size_t(t.ne[0]);
    w.n = size_t(t.ne[1]);
    w.kp = rmd::align_up(w.k, bk);
    w.base.resize(w.n);
    w.carriers.resize(w.kp/bk*w.n);
    w.codes[0].resize(w.kp*w.n);
    if (qk) w.codes[1].resize(w.kp*w.n);
    std::array<float, bk> values{};
    std::vector<int32_t> codes(bk);
    std::vector<int16_t> theta(w.kp/bk);
    exsia::ExpScanner scanner;
    exsia::WideQuantizer quantizer;
    for (size_t j = 0; j < w.n; ++j) {
        w.base[j] = std::numeric_limits<int16_t>::max();
        for (size_t b = 0; b < w.kp/bk; ++b) {
            const size_t valid = std::min(bk, w.k-b*bk);
            int16_t e = neg;
            for (size_t k = 0; k < valid; ++k) {
                values[k] = read_value(t, b*bk+k, j, head, batch);
                e = std::max(e, scanner.unbiased_exp(values[k]));
            }
            theta[b] = e == neg ? neg : e - (qk ? code_bits-2 : pe_bits-2);
            if (e == neg) continue;
            w.base[j] = std::min(w.base[j], theta[b]);
            quantizer.quantize_block(values.data(), valid, theta[b], codes);
            for (size_t k = 0; k < valid; ++k) {
                const int32_t code = std::clamp(codes[k], qk ? -(1 << (code_bits-1)) : -zero_point,
                                                qk ? (1 << (code_bits-1))-zero_point-1 : zero_point-1);
                const size_t index = (b*bk+k)*w.n+j;
                w.codes[0][index] = qk ? lowdigit(code, pe_bits) : code;
                if (!w.codes[1].empty()) w.codes[1][index] = (code-w.codes[0][index])/radix;
            }
        }
        if (w.base[j] == std::numeric_limits<int16_t>::max()) w.base[j] = 0;
        for (size_t b = 0; b < theta.size(); ++b)
            require(quants::mxint::encode_carrier(theta[b] == neg ? neg : theta[b]-w.base[j],
                                                w.carriers[b*w.n+j]));
    }
    if (!qk) {
        w.colsum.resize(w.n);
        for (size_t b = 0; b < w.kp/bk; ++b) {
            for (size_t j = 0; j < w.n; ++j) {
                if (w.carriers[b*w.n+j] == quants::mxint::zero_carrier) continue;
                int64_t sum = 0;
                for (size_t k = 0; k < bk; ++k) sum += w.codes[0][(b*bk+k)*w.n+j];
                scaled_add(w.colsum[j], sum, w.carriers[b*w.n+j]);
            }
        }
    }
    return w;
}

struct StreamStripe {
    size_t rows, kp;
    int scale = 0;
    std::vector<int8_t> main;
    rmd::StripePacketHandle upper;
};

struct StreamWorkspace {
    std::vector<uint64_t> selected;
    rmd::RmdBitmapBuilder builder;
};

StreamStripe stream(const ggml_tensor & t, size_t head, size_t batch, size_t begin,
                    size_t rows, size_t n, bool qk, int selected_anchor,
                    StreamWorkspace * workspace = nullptr) {
    const size_t k = t.ne[0], kp = rmd::align_up(k, bk), blocks = kp/bk;
    StreamStripe st{rows, kp, 0, std::vector<int8_t>(rows*kp), {}};
    std::vector<float> values(rows*kp);
    for (size_t i = 0; i < rows; ++i)
        for (size_t c = 0; c < k; ++c) {
            values[i*kp+c] = read_value(t, c, begin+i, head, batch);
            require(qk || (values[i*kp+c] >= 0 && values[i*kp+c] <= 1));
        }
    std::vector<int32_t> codes(rows*kp);
    exsia::ExpScanner scanner;
    if (qk) {
        exsia::Meta meta;
        meta.rho = code_bits-2;
        exsia::ExSIAState state;
        state.B_size = bk;
        state.K_logical = k;
        state.K_padded = kp;
        state.blocks_per_row = blocks;
        exsia::StripeScratch scratch;
        require(scratch.prepare(bk), RmdStatus::allocation_failure);
        exsia::LocalStage local;
        exsia::StripeState stripe;
        std::vector<int16_t> exponents(rows*blocks);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t b = 0; b < blocks; ++b) {
                uint64_t mask_word = 0;
                exsia::BlockMask mask(&mask_word, bk);
#if EXSIA_BRANCH_COUNTS_ENABLED
                exsia::LocalBlockCycleSample sample;
#endif
                require(local.run_optimized(meta, state, values.data()+i*kp+b*bk, std::min(bk, k-b*bk),
                                           bk, i, b, scratch, mask, codes.data()+i*kp+b*bk, exponents[i*blocks+b]
#if EXSIA_BRANCH_COUNTS_ENABLED
                                           , sample
#endif
                                           ), RmdStatus::execution_failed);
                scanner.update_stripe_top3_exp(stripe, exponents[i*blocks+b]);
            }
        }
        const int16_t anchor = selected_anchor == 3 && stripe.e3 != neg
            ? stripe.e3 : stripe.e2 != neg ? stripe.e2 : stripe.e1 != neg ? stripe.e1 : 0;
        st.scale = anchor-meta.rho;
        for (size_t i = 0; i < rows; ++i)
            for (size_t c = 0; c < k; ++c) {
                const int16_t e = exponents[i*blocks+c/bk];
                const int16_t delta = e == neg ? 0 : e-anchor;
                codes[i*kp+c] = exsia::detail::shift_q_i32(codes[i*kp+c], delta);
            }
    } else {
        const float maximum = *std::max_element(values.begin(), values.end());
        st.scale = (maximum > 0 ? scanner.unbiased_exp(maximum) : 0)-(code_bits-1);
        exsia::WideQuantizer quantizer;
        quantizer.quantize_block(values.data(), values.size(), static_cast<int16_t>(st.scale), codes);
    }
    std::optional<StreamWorkspace> local_workspace;
    if (!workspace) local_workspace.emplace();
    auto & scratch = workspace ? *workspace : *local_workspace;
    scratch.selected.assign((rows*kp+63)/64, UINT64_MAX);
    auto & builder = scratch.builder;
    builder.reset(begin, begin, rows, k, n, pe_bits, scratch.selected, kp, workspace != nullptr);
    require(builder.status() == RmdStatus::success, builder.status());
    for (size_t i = 0; i < rows; ++i) {
        for (size_t c = 0; c < k; ++c) {
            const size_t index = i*kp+c;
            const int32_t code = qk ? codes[index] : std::clamp(codes[index], 0, (1 << code_bits)-1);
            const int32_t main = lowdigit(code - (qk ? 0 : zero_point), pe_bits);
            st.main[index] = static_cast<int8_t>(main);
            // Packet lane 0 represents original lane 1. Dividing by the radix avoids
            // overflowing INT32 when a positive saturated code has low digit -1.
            const int32_t upper = static_cast<int32_t>((int64_t(code)-main-(qk ? 0 : zero_point))/radix);
            if (upper && !builder.emit(i, c, upper)) throw builder.status();
        }
    }
    if (!builder.empty()) {
        st.upper = builder.finish();
        require(bool(st.upper), builder.status());
    }
    return st;
}

enum class QkSchedule { full, tile };

QkSchedule qk_schedule() {
    const char * value = std::getenv("GGML_GEMMINI_QK_SCHEDULE");
    if (!value || !*value || std::strcmp(value, "full") == 0) return QkSchedule::full;
    require(std::strcmp(value, "tile") == 0);
    return QkSchedule::tile;
}

struct QkMask {
    size_t tiles = 0;
    std::vector<uint8_t> live;

    QkMask(const ggml_tensor * mask, size_t rows, size_t columns, QkSchedule schedule) {
        if (!mask || schedule == QkSchedule::full) return;
        require(mask->data && (mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_F16) &&
                ggml_is_contiguous(mask) && ggml_is_matrix(mask) &&
                size_t(mask->ne[0]) == columns && size_t(mask->ne[1]) >= rows);
        tiles = (columns+rmd::kArrayDim-1)/rmd::kArrayDim;
        live.resize(rows*tiles);
        for (size_t i = 0; i < rows; ++i)
            for (size_t tile = 0; tile < tiles; ++tile)
                for (size_t j = tile*rmd::kArrayDim; j < std::min(columns, (tile+1)*rmd::kArrayDim); ++j) {
                    const char * p = static_cast<const char *>(mask->data) + i*mask->nb[1] + j*mask->nb[0];
                    float value;
                    if (mask->type == GGML_TYPE_F16) {
                        ggml_fp16_t half;
                        std::memcpy(&half, p, sizeof(half));
                        value = ggml_fp16_to_fp32(half);
                    } else std::memcpy(&value, p, sizeof(value));
                    if (value != -std::numeric_limits<float>::infinity()) {
                        live[i*tiles+tile] = 1;
                        break;
                    }
                }
        if (std::all_of(live.begin(), live.end(), [](uint8_t value) { return value != 0; })) live.clear();
    }
};

struct QkRegion {
    size_t row, rows, column, columns;
};

std::vector<QkRegion> qk_regions(const QkMask & mask, size_t begin, size_t rows, size_t columns,
                                  size_t group_rows, const std::vector<rmd::RunAwareRow> * row_map = nullptr) {
    std::vector<QkRegion> regions;
    for (size_t row = 0; row < rows; row += group_rows) {
        const size_t count = std::min(group_rows, rows-row);
        auto live = [&](size_t tile) {
            for (size_t i = row; i < row+count; ++i) {
                const size_t original_row = begin + (row_map ? (*row_map)[i].source_row : i);
                if (mask.live[original_row*mask.tiles+tile]) return true;
            }
            return false;
        };
        size_t first = 0;
        while (first < mask.tiles) {
            if (!live(first)) { ++first; continue; }
            size_t last = first+1;
            while (last < mask.tiles && live(last)) ++last;
            regions.push_back({row, count, first*rmd::kArrayDim,
                               std::min(columns, last*rmd::kArrayDim)-first*rmd::kArrayDim});
            first = last;
        }
    }
    return regions;
}

struct ScuGemm {
    const char * layer;
    explicit ScuGemm(const char * name) : layer(name) {
    }
    static void software(const int8_t * a, size_t rows, size_t stride, const int32_t * w,
                         size_t n, size_t k, size_t stationary_stride, const uint32_t * carriers,
                         std::vector<int64_t> & out, const std::vector<rmd::RunAwareRun> * runs = nullptr) {
        out.resize(rows*n);
        const size_t blocks = runs ? runs->size() : (k+bk-1)/bk;
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < n; ++j) {
                int32_t acc = 0;
                for (size_t b = 0; b < blocks; ++b) {
                    const size_t begin = runs ? (*runs)[b].compact_k_begin : b*bk;
                    const size_t count = runs ? (*runs)[b].compact_k_count : std::min(bk, k-begin);
                    for (size_t c0 = 0; c0 < count; c0 += rmd::kArrayDim) {
                        int32_t part = 0;
                        for (size_t c = c0; c < std::min(count, c0+rmd::kArrayDim); ++c) {
                            const size_t original_k = runs
                                ? (*runs)[b].original_global_k_begin + (*runs)[b].original_local_k[c]
                                : begin+c;
                            part += int32_t(a[i*stride+begin+c])*w[original_k*stationary_stride+j];
                        }
                        const size_t block = runs ? (*runs)[b].original_block_id : b;
                        acc = quants::mxint::accumulate(acc, quants::mxint::apply_validated(part, carriers[block*stationary_stride+j]));
                    }
                }
                out[i*n+j] = acc;
            }
    }
    static void cuda_dot(const int8_t * a, size_t rows, size_t stride, const Stationary & w,
                         size_t pass, const QkRegion & region, std::vector<int64_t> & out,
                         const std::vector<rmd::RunAwareRun> * runs = nullptr) {
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
        if (!w.gpu) {
            w.gpu.reset(ggml_cuda_potal_attention_create(w.codes[0].data(),
                w.codes[1].empty() ? nullptr : w.codes[1].data(), w.carriers.data(), w.packed_columns(), w.kp, pe_bits));
        }
        std::vector<ggml_cuda_potal_attention_fragment> fragments;
        if (runs) for (const auto & run : *runs) {
            for (size_t offset = 0; offset < run.compact_k_count; offset += bk) {
                ggml_cuda_potal_attention_fragment f{};
                f.compact_begin = uint32_t(run.compact_k_begin+offset);
                f.count = uint32_t(std::min(bk, run.compact_k_count-offset));
                f.original_block = run.original_block_id;
                for (size_t lane = 0; lane < f.count; ++lane)
                    f.original_k[lane] = run.original_global_k_begin+run.original_local_k[offset+lane];
                fragments.push_back(f);
            }
        }
        std::vector<int32_t> values(rows*region.columns);
        if (!w.gpu || !ggml_cuda_potal_attention_dot(w.gpu.get(), unsigned(pass), a, rows, stride,
                region.column, region.columns, runs ? fragments.data() : nullptr, fragments.size(),
                runs != nullptr, values.data())) {
            std::fprintf(stderr, "PoTal CUDA attention: %s\n", ggml_cuda_potal_attention_error());
            throw RmdStatus::execution_failed;
        }
        out.assign(values.begin(), values.end());
#else
        (void)a; (void)rows; (void)stride; (void)w; (void)pass; (void)region; (void)out; (void)runs;
        throw RmdStatus::unsupported_route;
#endif
    }
    void run(const StreamStripe & st, const Stationary & w, size_t pass,
             const QkRegion & region, size_t begin, std::vector<int64_t> & out) {
        (void)begin;
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
        if (ggml_cuda_potal_attention_enabled()) {
            cuda_dot(st.main.data()+region.row*st.kp, region.rows, st.kp, w, pass, region, out);
            return;
        }
#endif
        software(st.main.data()+region.row*st.kp, region.rows, st.kp, w.codes[pass].data()+region.column,
                 region.columns, w.k, w.packed_columns(), w.carriers.data()+region.column, out);
    }
    void run(const rmd::RunAwareRequest & request, const Stationary & w, size_t pass,
             const QkRegion & region, std::vector<int64_t> & out) {
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
        if (ggml_cuda_potal_attention_enabled()) {
            cuda_dot(request.activations.data()+region.row*request.k, region.rows, request.k,
                     w, pass, region, out, &request.runs);
            return;
        }
#endif
        software(request.activations.data()+region.row*request.k, region.rows, request.k,
                 w.codes[pass].data()+region.column, region.columns, request.k, w.packed_columns(),
                 w.carriers.data()+region.column, out, &request.runs);
    }
};

void multiply(ScuGemm & scu, const StreamStripe & st, const Stationary & w, bool qk, size_t begin,
              const QkMask & mask, float * output, AttentionMetrics & metrics) {
    std::vector<int64_t> acc(st.rows*w.n), part;
    auto merge = [&](size_t i, size_t source, int shift, const QkRegion & region) {
        for (size_t j = 0; j < region.columns; ++j)
            scaled_add(acc[i*w.n+region.column+j], part[source*region.columns+j], shift);
    };
    rmd::RunAwareRequest residual;
    uint64_t residual_k_fragments = 0;
    std::vector<QkRegion> main_regions, residual_regions;
    if (!mask.live.empty()) {
        main_regions = qk_regions(mask, begin, st.rows, w.n, rmd::kArrayDim);
    }
    if (st.upper && (mask.live.empty() || !main_regions.empty())) {
        const auto status = rmd::build_run_aware_activations(*st.upper, residual);
        require(status == RmdStatus::success, status);
        for (const auto & run : residual.runs)
            residual_k_fragments += (run.compact_k_count+rmd::kArrayDim-1)/rmd::kArrayDim;
        if (!mask.live.empty()) {
            residual_regions = qk_regions(mask, begin, residual.m, w.n, rmd::kArrayDim, &residual.rows);
        }
    }
    for (size_t pass = 0; pass < (w.codes[1].empty() ? 1u : 2u); ++pass) {
        auto main = [&](const QkRegion & region) {
            scu.run(st, w, pass, region, begin, part);
            ++metrics.main_dots;
            (pass ? metrics.residual_fragments : metrics.main_fragments) +=
                ((region.rows+rmd::kArrayDim-1)/rmd::kArrayDim)*
                ((region.columns+rmd::kArrayDim-1)/rmd::kArrayDim)*(w.kp/bk);
            for (size_t i = 0; i < region.rows; ++i) merge(region.row+i, i, int(pass)*pe_bits, region);
        };
        if (mask.live.empty()) main({0, st.rows, 0, w.n});
        else for (const auto & region : main_regions) main(region);
        if (residual.empty()) continue;
        auto upper = [&](const QkRegion & region) {
            scu.run(residual, w, pass, region, part);
            ++metrics.residual_dots;
            metrics.residual_fragments += ((region.rows+rmd::kArrayDim-1)/rmd::kArrayDim)*
                ((region.columns+rmd::kArrayDim-1)/rmd::kArrayDim)*residual_k_fragments;
            for (size_t i = 0; i < region.rows; ++i) {
                const auto & row = residual.rows[region.row+i];
                merge(row.source_row, i, pe_bits*(int(row.original_lane_id)+1+int(pass)), region);
            }
        };
        if (mask.live.empty()) upper({0, residual.m, 0, w.n});
        else for (const auto & region : residual_regions) upper(region);
    }
    // Finite F32 operand scales keep these factors and INT64 products normal in double.
    const bool share_scales = st.rows > 1;
    std::vector<double> scales(share_scales ? w.n : 0);
    if (share_scales)
        for (size_t j = 0; j < w.n; ++j)
            scales[j] = std::ldexp(1.0, st.scale+w.base[j]);
    for (size_t i = 0; i < st.rows; ++i)
        for (size_t j = 0; j < w.n; ++j) {
            if (!qk) scaled_add(acc[i*w.n+j], w.colsum[j], pe_bits-1);
            const double scaled = share_scales ? static_cast<double>(acc[i*w.n+j])*scales[j] :
                std::ldexp(static_cast<double>(acc[i*w.n+j]), st.scale+w.base[j]);
            const float value = static_cast<float>(scaled);
            require(std::isfinite(value), RmdStatus::overflow);
            output[i*w.n+j] = value;
        }
    if (!qk) metrics.add_ops += st.rows*w.n;
}
} // namespace

bool attention_supported(const ggml_tensor * op) {
    if (!op ||
        ggml_gemmini_get_attention_role(op) == GGML_GEMMINI_ATTENTION_NONE ||
        op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !op->src[0] || !op->src[1]) return false;
    const auto & a = *op->src[0];
    const auto & b = *op->src[1];
    if ((a.type != GGML_TYPE_F32 && a.type != GGML_TYPE_F16) || b.type != GGML_TYPE_F32) return false;
    for (int d = 0; d < 4; ++d)
        if (a.ne[d] <= 0 || b.ne[d] <= 0 || a.nb[d] < ggml_type_size(a.type) || b.nb[d] < sizeof(float)) return false;
    return a.ne[0] == b.ne[0] && b.ne[2]%a.ne[2] == 0 && b.ne[3]%a.ne[3] == 0 &&
           op->ne[0] == a.ne[1] && op->ne[1] == b.ne[1] && op->ne[2] == b.ne[2] && op->ne[3] == b.ne[3];
}

uint64_t attention_completed_nodes(ggml_gemmini_attention_role role) {
    return (role == GGML_GEMMINI_ATTENTION_QK ? completed_qk : completed_pv).load();
}

int attention_anchor() {
    return sensitivity::reported_anchor();
}

const char * attention_execution_backend() {
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
    if (ggml_cuda_potal_attention_enabled()) return "cuda_quantized_scu";
#endif
    return "cpu_quantized_scu";
}

rmd::RmdStatus attention_execute(ggml_tensor * op, AttentionMetrics & metrics, AttentionCache * cache) {
    if (!attention_supported(op)) return RmdStatus::unsupported_route;
    if (!op->data || !op->src[0]->data || !op->src[1]->data) return RmdStatus::invalid_arguments;
    try {
        NearestRounding rounding;
        ScuGemm scu(op->name);
        const auto & a = *op->src[0];
        const auto & b = *op->src[1];
        const int selected_anchor = sensitivity::anchor(op);
        const bool qk = ggml_gemmini_get_attention_role(op) == GGML_GEMMINI_ATTENTION_QK;
        const size_t rows = b.ne[1], n = a.ne[1], rs = stripe_rows(rows, n, b.ne[0]);
        // Single-query decode reuses scratch across heads/batches in this call.
        // Multi-row prefill keeps the original stripe-local lifetime.
        std::optional<StreamWorkspace> decode_workspace;
        if (rows == 1) decode_workspace.emplace();
        const auto schedule = qk ? qk_schedule() : QkSchedule::full;
        const QkMask mask(qk ? op->src[2] : nullptr, rows, n, schedule);
        const size_t head_repeat = b.ne[2]/a.ne[2], batch_repeat = b.ne[3]/a.ne[3];
        std::vector<float> staged(size_t(ggml_nelements(op)));
        AttentionMetrics pending = metrics;
        ggml_gemmini_kv_cache_info info{};
        const bool annotated = cache && ggml_gemmini_get_attention_kv_cache(op, &info);
        const size_t extent = qk ? size_t(a.ne[1]) : size_t(a.ne[0]);
        require(!annotated || info.end <= extent);
        if (annotated && cache->instance != info.instance) {
            cache->entries.clear();
            cache->instance = info.instance;
        }
        for (size_t ab = 0; ab < size_t(a.ne[3]); ++ab)
            for (size_t ah = 0; ah < size_t(a.ne[2]); ++ah) {
                Stationary fresh;
                Stationary * prepared = &fresh;
                if (annotated) {
                    prepared = &cache->entries[{info.layer, ah, ab, qk}];
                    const std::array<size_t, 4> strides{a.nb[0], a.nb[1], a.nb[2], a.nb[3]};
                    const bool reuse = prepared->packed_valid && prepared->epoch == info.epoch &&
                        prepared->revision != UINT64_MAX && prepared->revision+1 == info.revision &&
                        prepared->frontier == info.begin && prepared->source == a.data &&
                        prepared->type == a.type && prepared->strides == strides &&
                        (qk ? prepared->k == size_t(a.ne[0]) && prepared->n <= size_t(a.ne[1])
                            : prepared->n == size_t(a.ne[1]) && prepared->k <= size_t(a.ne[0]));
                    const size_t old_extent = qk ? prepared->n : prepared->k;
                    if (!reuse) *prepared = Stationary{};
                    const size_t begin = reuse ? info.begin : 0;
                    const size_t end = reuse && old_extent == extent ? info.end : extent;
                    const auto count = prepare_attention_stationary({a, ah, ab, qk, reuse, begin, end}, *prepared, 1);
                    prepared->epoch = info.epoch;
                    prepared->revision = info.revision;
                    prepared->frontier = info.end;
                    prepared->source = a.data;
                    prepared->type = a.type;
                    prepared->strides = strides;
                    pending.stationary_quantized_blocks += count.quantized_blocks;
                    pending.stationary_reused_blocks += count.reused_blocks;
                } else {
                    fresh = stationary(a, ah, ab, qk);
                }
                const auto & w = *prepared;
                if (!qk) pending.add_ops += w.k*w.n;
                for (size_t batch = ab*batch_repeat; batch < (ab+1)*batch_repeat; ++batch)
                    for (size_t head = ah*head_repeat; head < (ah+1)*head_repeat; ++head)
                        for (size_t begin = 0; begin < rows; begin += rs) {
                            const auto st = stream(b, head, batch, begin, std::min(rs, rows-begin), n, qk,
                                                   selected_anchor, decode_workspace ? &*decode_workspace : nullptr);
                            multiply(scu, st, w, qk, begin, mask,
                                     staged.data()+((batch*b.ne[2]+head)*rows+begin)*n, pending);
                        }
            }
        ++(qk ? pending.qk_nodes : pending.pv_nodes);
        std::memcpy(op->data, staged.data(), staged.size()*sizeof(float));
        metrics = pending;
        ++(qk ? completed_qk : completed_pv);
        return RmdStatus::success;
    } catch (RmdStatus status) {
        if (cache) cache->entries.clear();
        return status;
    } catch (const std::bad_alloc &) {
        if (cache) cache->entries.clear();
        return RmdStatus::allocation_failure;
    } catch (const std::length_error &) {
        if (cache) cache->entries.clear();
        return RmdStatus::overflow;
    }
}
#elif GGML_GEMMINI_TENSOR_ATTENTION
// Gemmini attention: KQ and KQV quantized as a linear layer's activations are (TENSOR, one scale
// per operand of the node) and multiplied head by head on Gemmini, int8 x int8 -> int32 (WS).
namespace {
std::atomic<uint64_t> tensor_completed_qk{0}, tensor_completed_pv{0};

// src[k, row, i2, i3] as ggml_mul_mat reads it, for an F16 or F32 view with any strides.
float element(const ggml_tensor & t, size_t k, size_t row, size_t i2, size_t i3) {
    const char * p = static_cast<const char *>(t.data) + k*t.nb[0] + row*t.nb[1] + i2*t.nb[2] + i3*t.nb[3];
    if (t.type == GGML_TYPE_F16) return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(p));
    return *reinterpret_cast<const float *>(p);
}

float operand_scale(const ggml_tensor & t) {
    DIO_SPAN("quant.scale");
    double max_abs = 0.0;
    const int64_t rows = t.ne[1]*t.ne[2]*t.ne[3];  // a maximum: any split of the rows gives the same
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel for reduction(max : max_abs)
#endif
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < t.ne[0]; ++k) {
            const float x = element(t, k, r % t.ne[1], (r / t.ne[1]) % t.ne[2], r / (t.ne[1]*t.ne[2]));
            if (std::isfinite(x)) max_abs = std::max(max_abs, std::fabs(double(x)));
        }
    return quants::act::tensor::scale_for(max_abs);
}

// Keeps the compiler from moving stores to a buffer past the Gemmini commands that read it.
inline void memory_barrier(const void * p) { asm volatile("" : : "r"(p) : "memory"); }
} // namespace

const char * attention_execution_backend() {
    return "gemmini_tensor";
}

int attention_anchor() {
    return 0;
}

uint64_t attention_completed_nodes(ggml_gemmini_attention_role role) {
    return (role == GGML_GEMMINI_ATTENTION_QK ? tensor_completed_qk : tensor_completed_pv).load();
}

bool attention_supported(const ggml_tensor * op) {
    if (!op || ggml_gemmini_get_attention_role(op) == GGML_GEMMINI_ATTENTION_NONE ||
        op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !op->src[0] || !op->src[1]) return false;
    const auto & a = *op->src[0];
    const auto & b = *op->src[1];
    if ((a.type != GGML_TYPE_F32 && a.type != GGML_TYPE_F16) || b.type != GGML_TYPE_F32) return false;
    return a.ne[0] == b.ne[0] && b.ne[2] % a.ne[2] == 0 && b.ne[3] % a.ne[3] == 0 &&
           op->ne[0] == a.ne[1] && op->ne[1] == b.ne[1] && op->ne[2] == b.ne[2] && op->ne[3] == b.ne[3];
}

rmd::RmdStatus attention_execute(ggml_tensor * op, AttentionMetrics & metrics, AttentionCache *) {
    if (!attention_supported(op)) return rmd::RmdStatus::unsupported_route;
    if (!op->data || !op->src[0]->data || !op->src[1]->data) return rmd::RmdStatus::invalid_arguments;
    const auto & a = *op->src[0];  // K or V: B of the product, K x J
    const auto & b = *op->src[1];  // Q or softmax(KQ): A of the product, I x K
    const size_t K = size_t(a.ne[0]), J = size_t(a.ne[1]), I = size_t(b.ne[1]);
    const size_t r2 = size_t(b.ne[2] / a.ne[2]), r3 = size_t(b.ne[3] / a.ne[3]);
    const float scale_a = operand_scale(a), scale_b = operand_scale(b);
    const float scale = scale_a * scale_b;
    try {
        const auto & transport = *gemmini_rocc_transport();
        // Linux sfence.vma does not reach Gemmini's TLB, and these buffers can land on remapped pages.
        gemmini_command_t command;
        const gemmini_flush_desc_t flush{false};
        {
            DIO_SPAN("npu.flush");
            require_command("attention flush encoding", gemmini_encode_flush(&flush, &command));
            require_command("attention flush", gemmini_issue(&transport, &command, nullptr));
        }
        StageSpan buffers("npu.alloc");
        std::vector<int8_t> packed_a(I*K), packed_b(K*J);
        std::vector<int32_t> c(I*J);
        size_t packed_head = SIZE_MAX;
        buffers.end();
        for (size_t i3 = 0; i3 < size_t(b.ne[3]); ++i3)
            for (size_t i2 = 0; i2 < size_t(b.ne[2]); ++i2) {
                const size_t head = (i3/r3)*size_t(a.ne[2]) + i2/r2;
                // Packing and scaling split their rows over the cores; Gemmini is commanded from here.
                if (head != packed_head) {  // grouped-query heads share their K or V head
                    DIO_SPAN("quant.weights");
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel for
#endif
                    for (size_t k = 0; k < K; ++k)
                        for (size_t j = 0; j < J; ++j)
                            packed_b[k*J+j] = int8_t(quants::act::tensor::quantize_value(
                                element(a, k, j, i2/r2, i3/r3), scale_a));
                    packed_head = head;
                }
                StageSpan pack("quant.activation");
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel for
#endif
                for (size_t i = 0; i < I; ++i)
                    for (size_t k = 0; k < K; ++k)
                        packed_a[i*K+k] = int8_t(quants::act::tensor::quantize_value(element(b, k, i, i2, i3), scale_b));
                memory_barrier(packed_a.data());
                memory_barrier(packed_b.data());
                pack.end();
                tiled_matmul_auto(transport, I, J, K, packed_a.data(), packed_b.data(), nullptr, c.data(),
                                  K, J, 0, J,
                                  MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                                  GEMMINI_ACT_NONE, ACC_SCALE_IDENTITY, 0,
                                  false, false, false, true, false, 0, WS);
                DIO_SPAN("npu.dequant");
                memory_barrier(c.data());
                auto * out = reinterpret_cast<char *>(op->data) + i2*op->nb[2] + i3*op->nb[3];
#if defined(GGML_GEMMINI_HAS_OPENMP)
#pragma omp parallel for
#endif
                for (size_t i = 0; i < I; ++i) {
                    auto * row = reinterpret_cast<float *>(out + i*op->nb[1]);
                    for (size_t j = 0; j < J; ++j) row[j] = float(c[i*J+j]) * scale;
                }
            }
    } catch (const std::bad_alloc &) {
        return rmd::RmdStatus::allocation_failure;
    }
    const bool qk = ggml_gemmini_get_attention_role(op) == GGML_GEMMINI_ATTENTION_QK;
    ++(qk ? metrics.qk_nodes : metrics.pv_nodes);
    ++(qk ? tensor_completed_qk : tensor_completed_pv);
    return rmd::RmdStatus::success;
}
#else
const char * attention_execution_backend() {
    return "disabled";
}

int attention_anchor() {
    return 0;
}

uint64_t attention_completed_nodes(ggml_gemmini_attention_role) {
    return 0;
}

bool attention_supported(const ggml_tensor *) {
    return false;
}

rmd::RmdStatus attention_execute(ggml_tensor *, AttentionMetrics &, AttentionCache *) {
    return rmd::RmdStatus::unsupported_route;
}
#endif
#endif // GGML_GEMMINI_PB
} // namespace ggml::gemmini
