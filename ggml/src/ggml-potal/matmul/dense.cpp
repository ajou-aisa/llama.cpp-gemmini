#include "dense.hpp"

#include "ggml-backend.h"
#include "potal_hw_params.h"
#if defined(POTAL_W4A4)
#include "potal-int4.h"
#endif

#include "../../ggml-npu-common/types/geometry.hpp"
#include "../../ggml-npu-common/quantization/activation/dispatch.hpp"
#include "../../ggml-npu-common/quantization/activation/quantize.hpp"
#include "../../ggml-npu-common/quantization/common/mxint_scu.hpp"
#include "../../ggml-npu-common/quantization/common/tensor_util.hpp"
#include "../../ggml-npu-common/residual/direct/direct-executor.hpp"
#include "../../ggml-npu-common/residual/rmd/rmd-compose.hpp"

#include <cstdlib>
#include <cstring>
#include <variant>

static_assert(ggml::npu::quants::act::block::kGroupSize == ggml::potal::quants::weight::mxint::block_k,
              "Block+block needs the activation group to be the MXINT scale block");

namespace ggml::potal {

namespace {

namespace act = ggml::npu::quants::act;

constexpr size_t HW_DIM = POTAL_HW_DIM; // not NPU_D: <gemmini_params.h> defines that macro
constexpr size_t ALIGN  = POTAL_HW_MAX_BYTES > HW_DIM * sizeof(int32_t)
                             ? POTAL_HW_MAX_BYTES : HW_DIM * sizeof(int32_t);

bool is_2d(const ggml_tensor * t) {
    return t->ne[2] == 1 && t->ne[3] == 1;
}

bool in_host_memory(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer == nullptr || ggml_backend_buffer_is_host(base->buffer);
}

void add_work(potal_ws_report & sum, const potal_ws_report & w) {
    sum.invocations += w.invocations;
    sum.validated_gemms += w.validated_gemms;
    sum.fences += w.fences;
    sum.scale_writes += w.scale_writes;
    sum.scale_releases += w.scale_releases;
    sum.tlb_flushes += w.tlb_flushes;
    sum.last_generation = w.last_generation != 0 ? w.last_generation : sum.last_generation;
    sum.max_scale_slots = sum.max_scale_slots > w.max_scale_slots ? sum.max_scale_slots : w.max_scale_slots;
    sum.scale_s += w.scale_s;
    sum.issue_s += w.issue_s;
    sum.fence_s += w.fence_s;
}

// One PoTal job over the K range [k0, k0 + k) of the staged operands.
tiled_job job_of(const npu_matmul_args & args, const matmul_operands & ops, size_t k0, size_t k) {
    const size_t block = k0 / quants::weight::mxint::block_k;
    return {
        args.I, args.J, k,
#if defined(POTAL_W4A4)
        ops.a + k0 / 2, ops.lda, ops.b + k0 * (ops.ldb / 2), ops.ldb,
#else
        ops.a + k0, ops.lda, ops.b + k0 * ops.ldb, ops.ldb,
#endif
        ops.carriers + block * ops.cstride, ops.cstride, quants::weight::mxint::block_k,
        ops.c, ops.ldc,
    };
}

} // namespace

size_t align_up(size_t v, size_t to) {
    return (v + to - 1) / to * to;
}

void * dma_alloc(size_t bytes) {
    if (bytes == 0 || bytes > SIZE_MAX - (ALIGN - 1)) return nullptr;
    void * p = std::aligned_alloc(ALIGN, align_up(bytes, ALIGN));
    if (p != nullptr) {
        std::memset(p, 0, align_up(bytes, ALIGN));
    }
    return p;
}

void reconstruct_row(const int32_t * c, size_t n, double activation_scale, const float * channel_scale, float * out,
                     size_t col_stride) {
    for (size_t j = 0; j < n; ++j) {
        out[j * col_stride] =
            static_cast<float>(static_cast<double>(c[j]) * activation_scale * static_cast<double>(channel_scale[j]));
    }
}

bool copy_activation_rows(const npu_matmul_args & args, size_t row_begin, size_t rows, int8_t * dst, size_t lda) {
    const auto &    A     = args.A;
    const uint8_t * codes = A.raw_data();
#if defined(POTAL_W4A4)
    if (lda & 1) return false;
    const size_t dst_pitch_bytes = lda / 2;
#else
    const size_t dst_pitch_bytes = lda;
#endif
    if (!dst || codes == nullptr || args.K == 0 || (A.bits != 4 && A.bits != 8) ||
        A.cols != args.K || A.row_stride_bytes < args.K ||
        lda < args.K || !rows || !dst_pitch_bytes || rows > SIZE_MAX / dst_pitch_bytes ||
        row_begin > A.rows || rows > A.rows - row_begin ||
        row_begin + rows > A.raw_size() / A.row_stride_bytes) {
        return false;
    }
#if defined(POTAL_W4A4)
    // Packing validates physical digit ranges before writing any destination.
    // Wider logical codes need a lowering step; no clipping is performed here.
    return potal_int4_pack_rows(reinterpret_cast<uint8_t *>(dst), rows * dst_pitch_bytes, dst_pitch_bytes,
        reinterpret_cast<const int8_t *>(codes + row_begin * A.row_stride_bytes),
        A.row_stride_bytes, rows, args.K) == POTAL_OK;
#else
    for (size_t r = 0; r < rows; ++r) {
        std::memcpy(dst + r * lda, codes + (row_begin + r) * A.row_stride_bytes, args.K);
    }
    return true;
#endif
}

ggml_potal_reject check_mul_mat_mxint(const ggml_tensor * op, bool require_data, matmul_shape * shape) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || w == nullptr || x == nullptr) {
        return GGML_POTAL_REJECT_OP;
    }
    for (size_t i = 1; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); ++i) {
        if (op->op_params[i] != 0) {
            return GGML_POTAL_REJECT_OP_PARAMS;
        }
    }
#if defined(POTAL_W4A4)
    if (w->type != GGML_TYPE_MXINT4 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
#else
    if (w->type != GGML_TYPE_MXINT8 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
#endif
        return GGML_POTAL_REJECT_TYPE;
    }
    const int64_t k = w->ne[0];
    const int64_t n = w->ne[1];
    const int64_t m = x->ne[1];
    if (k <= 0 || n <= 0 || m <= 0 || k % (int64_t) quants::weight::mxint::block_k != 0 || x->ne[0] != k ||
        op->ne[0] != n || op->ne[1] != m || !is_2d(w) || !is_2d(x) || !is_2d(op)) {
        return GGML_POTAL_REJECT_SHAPE;
    }
    // Whole-block weight rows; the Gemmini quantizers read src1 as a dense I x K tensor.
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return GGML_POTAL_REJECT_LAYOUT;
    }
    if (!in_host_memory(w) || !in_host_memory(x) || !in_host_memory(op) ||
        (require_data && (w->data == nullptr || x->data == nullptr || op->data == nullptr))) {
        return GGML_POTAL_REJECT_MEMORY;
    }
    if (shape != nullptr) {
        *shape = { m, n, k };
    }
    return GGML_POTAL_REJECT_NONE;
}

prepared_weight::~prepared_weight() {
    for (void * p : blocks) {
        std::free(p);
    }
}

void prepared_weight::abandon() {
    for (void *& p : blocks) {
        p = nullptr;
    }
}

bool prepared_weight::required_bytes(int64_t n, int64_t k, size_t & bytes) {
    if (n <= 0 || k <= 0 || k % quants::weight::mxint::block_k != 0 ||
        uint64_t(n) > SIZE_MAX - (HW_DIM - 1) || uint64_t(k) > SIZE_MAX) {
        return false;
    }
    const size_t padded = align_up(size_t(n), HW_DIM);
#if defined(POTAL_W4A4)
    if (padded > SIZE_MAX - 1 || padded > SIZE_MAX / sizeof(uint32_t) ||
#else
    if (padded > SIZE_MAX - (ALIGN - 1) || padded > SIZE_MAX / sizeof(uint32_t) ||
#endif
        padded > SIZE_MAX / sizeof(float)) return false;
#if defined(POTAL_W4A4)
    const size_t packed = potal_int4_row_bytes(padded);
    if (packed > SIZE_MAX - (ALIGN - 1)) return false;
    const size_t row = align_up(packed, ALIGN);
#else
    const size_t row = align_up(padded, ALIGN);
#endif
    const size_t groups = size_t(k) / quants::weight::mxint::block_k;
#if defined(POTAL_W4A4)
    if (row > SIZE_MAX / 2 || size_t(k) > SIZE_MAX / row ||
        groups > SIZE_MAX / (padded * sizeof(uint32_t))) return false;
#else
    if (size_t(k) > SIZE_MAX / row || groups > SIZE_MAX / (padded * sizeof(uint32_t))) return false;
#endif
    bytes = 0;
    for (size_t part : { size_t(k) * row, groups * padded * sizeof(uint32_t), padded * sizeof(float) }) {
#if defined(POTAL_W4A4)
        if (part > SIZE_MAX - (ALIGN - 1)) return false;
#else
        // The Q8 calloc base also needs ALIGN - 1 bytes to align its exposed view.
        if (part > SIZE_MAX - 2 * (ALIGN - 1)) return false;
#endif
        const size_t rounded = align_up(part, ALIGN);
        if (rounded > SIZE_MAX - bytes) return false;
        bytes += rounded;
    }
    return true;
}

bool prepared_weight::allocate(int64_t n_, int64_t k_) {
    size_t required;
    if (!required_bytes(n_, k_, required)) return false;
    n       = (size_t) n_;
    k       = (size_t) k_;
    n_pad   = align_up(n, HW_DIM);
#if defined(POTAL_W4A4)
    ldb     = 2 * align_up(potal_int4_row_bytes(n_pad), ALIGN);
#else
    ldb     = align_up(n_pad, ALIGN);
#endif
    cstride = n_pad;
    const size_t k_blocks = k / quants::weight::mxint::block_k;
#if defined(POTAL_W4A4)
    b        = static_cast<int8_t *>(blocks[0] = dma_alloc(k * (ldb / 2)));
    carriers = static_cast<uint32_t *>(blocks[1] = dma_alloc(k_blocks * cstride * sizeof(uint32_t)));
    scale    = static_cast<float *>(blocks[2] = dma_alloc(n_pad * sizeof(float)));
#else

    // Let calloc retain demand-zero pages for these large, static operands.
    // Keep the allocation base for free/abandon and align the exposed DMA view.
    const auto allocate_zeroed = [&](size_t index, size_t bytes) -> void * {
        if (bytes > SIZE_MAX - 2 * (ALIGN - 1)) {
            return nullptr;
        }
        blocks[index] = std::calloc(1, align_up(bytes, ALIGN) + ALIGN - 1);
        return blocks[index] == nullptr
                   ? nullptr
                   : reinterpret_cast<void *>(align_up(reinterpret_cast<uintptr_t>(blocks[index]), ALIGN));
    };
    b        = static_cast<int8_t *>(allocate_zeroed(0, k * ldb));
    carriers = static_cast<uint32_t *>(allocate_zeroed(1, k_blocks * cstride * sizeof(uint32_t)));
    scale    = static_cast<float *>(allocate_zeroed(2, n_pad * sizeof(float)));
#endif
    return b && carriers && scale;
}

size_t prepared_weight::bytes() const {
#if defined(POTAL_W4A4)
    return align_up(k * (ldb / 2), ALIGN) + align_up(k / quants::weight::mxint::block_k * cstride * sizeof(uint32_t), ALIGN) +
#else
    return align_up(k * ldb, ALIGN) + align_up(k / quants::weight::mxint::block_k * cstride * sizeof(uint32_t), ALIGN) +
#endif
           align_up(n_pad * sizeof(float), ALIGN);
}

matmul_operands::~matmul_operands() {
    for (void * p : blocks) {
        std::free(p);
    }
}

void matmul_operands::abandon() {
    for (void *& p : blocks) {
        p = nullptr;
    }
    own.abandon();
}

bool matmul_operands::allocate_dynamic(const matmul_shape & s) {
#if defined(POTAL_W4A4)
    if (s.m <= 0 || s.n <= 0 || s.k <= 0 ||
        (uint64_t)s.m > SIZE_MAX - HW_DIM ||
        (uint64_t)s.n > SIZE_MAX - HW_DIM ||
        (uint64_t)s.k > SIZE_MAX - 2 * ALIGN) return false;
#endif
    m_pad = align_up((size_t) s.m, HW_DIM);
    n_pad = align_up((size_t) s.n, HW_DIM);
#if defined(POTAL_W4A4)
    lda   = 2 * align_up(potal_int4_row_bytes((size_t) s.k), ALIGN);
#else
    lda   = align_up((size_t) s.k, ALIGN);
#endif
    ldc   = n_pad;
#if defined(POTAL_W4A4)
    if (m_pad > SIZE_MAX / (lda / 2) || ldc > SIZE_MAX / sizeof(int32_t) ||
        m_pad > SIZE_MAX / (ldc * sizeof(int32_t))) return false;
    a     = static_cast<int8_t *>(blocks[0] = dma_alloc(m_pad * (lda / 2)));
#else
    a     = static_cast<int8_t *>(blocks[0] = dma_alloc(m_pad * lda));
#endif
    c     = static_cast<int32_t *>(blocks[1] = dma_alloc(m_pad * ldc * sizeof(int32_t)));
    return a && c;
}

bool matmul_operands::allocate(const matmul_shape & s) {
    if (!own.allocate(s.n, s.k)) {
        return false;
    }
    return allocate(s, own);
}

bool matmul_operands::allocate(const matmul_shape & s, const prepared_weight & w) {
    if (w.n != (size_t) s.n || w.k != (size_t) s.k || w.b == nullptr) {
        return false;
    }
    b        = w.b;
    carriers = w.carriers;
    scale    = w.scale;
    ldb      = w.ldb;
    cstride  = w.cstride;
    return allocate_dynamic(s);
}

bool matmul_operands::allocate(const matmul_shape & s, const prepared_weight & w, const matmul_operands & activation) {
#if defined(POTAL_W4A4)
    if (s.m <= 0 || s.n <= 0 || s.k <= 0 ||
        (uint64_t)s.m > SIZE_MAX - HW_DIM || (uint64_t)s.n > SIZE_MAX - HW_DIM ||
        w.n != size_t(s.n) || w.k != size_t(s.k) || !w.b || !activation.a ||
        activation.m_pad < size_t(s.m) || activation.lda < size_t(s.k) || (activation.lda & 1)) {
#else
    if (s.m <= 0 || s.n <= 0 || s.k <= 0 || w.n != size_t(s.n) || w.k != size_t(s.k) ||
        !w.b || !activation.a || activation.m_pad < size_t(s.m) || activation.lda < size_t(s.k)) {
#endif
        return false;
    }
    m_pad = align_up(size_t(s.m), HW_DIM);
    n_pad = align_up(size_t(s.n), HW_DIM);
#if defined(POTAL_W4A4)
    ldc = n_pad;
    if (ldc > SIZE_MAX / sizeof(int32_t) || m_pad > SIZE_MAX / (ldc * sizeof(int32_t))) return false;
#endif
    a = activation.a;
    lda = activation.lda;
    b = w.b;
    ldb = w.ldb;
    carriers = w.carriers;
    cstride = w.cstride;
    scale = w.scale;
#if !defined(POTAL_W4A4)
    ldc = n_pad;
#endif
    c = static_cast<int32_t *>(blocks[1] = dma_alloc(m_pad * ldc * sizeof(int32_t)));
    return c != nullptr;
}

bool init_weight_args(const ggml_tensor * src0, npu_matmul_args & args) {
#if defined(POTAL_W4A4)
    if (src0 == nullptr || src0->type != GGML_TYPE_MXINT4 || !is_2d(src0) ||
        src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % QK4_HP != 0 ||
        uint64_t(src0->ne[0]) > SIZE_MAX / sizeof(block_mxint4) ||
        uint64_t(src0->ne[1]) > SIZE_MAX / (size_t(src0->ne[0]) / QK4_HP) ||
#else
    if (src0 == nullptr || src0->type != GGML_TYPE_MXINT8 || !is_2d(src0) ||
        src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[0] % QK8_HP != 0 ||
        uint64_t(src0->ne[0]) > SIZE_MAX / sizeof(block_mxint8) ||
        uint64_t(src0->ne[1]) > SIZE_MAX / (size_t(src0->ne[0]) / QK8_HP) ||
#endif
        src0->data == nullptr || (src0->view_src && src0->view_src->data == nullptr)) return false;
#if defined(POTAL_W4A4)
    const size_t row = size_t(src0->ne[0]) / QK4_HP * sizeof(block_mxint4);
    if (size_t(src0->ne[1]) > SIZE_MAX / row || src0->nb[0] != sizeof(block_mxint4) ||
#else
    const size_t row = size_t(src0->ne[0]) / QK8_HP * sizeof(block_mxint8);
    if (size_t(src0->ne[1]) > SIZE_MAX / row || src0->nb[0] != sizeof(block_mxint8) ||
#endif
        (src0->ne[1] != 1 && src0->nb[1] != row)) return false;
    args.J                     = size_t(src0->ne[1]);
    args.K                     = size_t(src0->ne[0]);
#if defined(POTAL_W4A4)
    args.weight_format         = npu_matmul_args::weight_format_t::mxint4;
    args.mxint4_blocks          = static_cast<const block_mxint4 *>(ggml::npu::tensor_data(src0));
    args.native_blocks_per_row = args.K / QK4_HP;
    args.native_block_count    = args.J * args.native_blocks_per_row;
#else
    args.weight_format         = npu_matmul_args::weight_format_t::mxint8;
    args.mxint8_blocks         = static_cast<const block_mxint8 *>(ggml::npu::tensor_data(src0));
    args.mxint8_blocks_per_row = args.K / QK8_HP;
    args.mxint8_block_count    = args.J * args.mxint8_blocks_per_row;
#endif
    args.native_weight_bytes   = ggml_nbytes(src0);
#if defined(POTAL_W4A4)
    args.block_size_k          = QK4_HP;
    args.folding_anchor        = 3;
#else
    args.block_size_k          = QK8_HP;
#endif
    return true;
}

bool init_args(const ggml_tensor * src0, ggml_tensor * dst, const matmul_shape & s, const char * model_arch,
               const char * layer, ggml::npu::residual::ResidualRoute residual_route,
               const potal_tile_plan & plan, npu_matmul_args & args) {
    if (s.m <= 0 || !init_weight_args(src0, args) || args.J != size_t(s.n) || args.K != size_t(s.k)) return false;
    args.I                     = (size_t) s.m;
    args.sA                    = args.K;
    args.sC                    = args.J;
    args.residual_route        = residual_route;
    args.f_out                 = static_cast<float *>(dst->data);
    args.col_stride_f_out      = 1;
    args.stride_f_out          = dst->nb[1] / sizeof(float);
    args.model_arch            = model_arch;
    args.matmul_layer          = layer != nullptr ? layer : "";
    // Tile counts of the PoTal plan, as gemmini_set_tile_ws() sets them for Gemmini.
    args.tile_I                = plan.tile_I;
    args.tile_J                = plan.tile_J;
    args.tile_K                = plan.tile_K;
    const auto geometry        = ggml::npu::make_npu_geometry(
        { { args.I, args.J, args.K }, { args.tile_I, args.tile_J, args.tile_K }, HW_DIM });
    if (!geometry.ok()) {
        return false;
    }
    args.activation_rows_per_stripe = geometry.geometry.stripe_rows;
    return args.A.allocate(args.I, args.K, GGML_GEMMINI_ACTIVATION_BITS);
}

bool quantize_activations(const ggml_tensor * src1, npu_matmul_args & args, matmul_operands & ops) {
    if (!ggml::npu::quants::quantize_activation(src1, args)) {
        return false;
    }
    return copy_activation_rows(args, 0, args.I, ops.a, ops.lda);
}

quants::weight::mxint::status unpack_weights(const npu_matmul_args & args, matmul_operands & ops,
                                           quants::weight::mxint::stats *                   stats,
                                           ggml::npu::quants::wreader::WeightReaderStatus * reader) {
    prepared_weight & w = ops.own;
    return quants::weight::mxint::unpack(args, w.b, w.ldb, w.carriers, w.cstride, w.scale, stats, reader);
}

quants::weight::mxint::status prepare_weight(const npu_matmul_args & args, prepared_weight & w,
                                           ggml::npu::quants::wreader::WeightReaderStatus * reader) {
    if (w.n != args.J || w.k != args.K) {
        return quants::weight::mxint::status::invalid;
    }
    return quants::weight::mxint::unpack(args, w.b, w.ldb, w.carriers, w.cstride, w.scale, &w.stats, reader);
}

const char * act_route_name(act_route r) {
    switch (r) {
        case act_route::tensor: return "Tensor";
        case act_route::token:  return "Token";
        case act_route::stripe: return "Stripe";
        case act_route::exsia:  return "ExSIA";
        case act_route::block:  return "Block";
    }
    return "unknown";
}

bool select_route(const npu_matmul_args & args, route_plan & route) {
    switch (args.act_quant.kind()) {
        case act::MetaKind::tensor: route = { act_route::tensor, "Tensor+block", false }; return true;
        case act::MetaKind::token:  route = { act_route::token, "Token+block", false };   return true;
        case act::MetaKind::stripe: route = { act_route::stripe, "Stripe+block", false }; return true;
        case act::MetaKind::exsia:  route = { act_route::exsia, "ExSIA+block", false };   return true;
        case act::MetaKind::block:  route = { act_route::block, "Block+block", true };    return true;
        case act::MetaKind::none:   break;
    }
    return false;
}

route_result execute_route(const route_plan & route, const npu_matmul_args & args, matmul_operands & ops,
                           const tiled_runner & run) {
    route_result r;
    const auto   fail = [&](const char * stage) {
        r.stage = stage;
        return r;
    };
    const auto   run_job = [&](size_t k0, size_t k) {
        r.last = run(job_of(args, ops, k0, k));
        r.jobs++;
        add_work(r.work, r.last.work);
        r.fatal = r.last.fatal;
        return r.last.ok;
    };

    if (!route.k_groups) {
        // Scale constant along K per row: one GEMM over the whole K.
        const std::vector<float> row_scale = act::activation_scales(args, args.I);
        if (row_scale.size() != args.I) {
            return fail("activation_scales");
        }
        if (!run_job(0, args.K)) {
            return fail("potal_gemm");
        }
        for (size_t m = 0; m < args.I; ++m) {
            reconstruct_row(ops.c + m * ops.ldc, args.J, static_cast<double>(row_scale[m]), ops.scale,
                            args.f_out + m * args.stride_f_out, args.col_stride_f_out);
        }
        r.ok = true;
        return r;
    }

    // Block+block: the activation scale changes every K group, so each group is
    // its own GEMM and the groups are summed after scaling (never in the ACC).
    const act::ActivationMetadataView view(args, args.activation_row_offset, args.activation_row_offset + args.I);
    if (!view.valid()) {
        return fail("activation_metadata");
    }
    std::vector<double> acc;
    std::vector<float>  group_scale(args.I);
    try {
        acc.assign(args.I * args.J, 0.0);
    } catch (const std::bad_alloc &) {
        return fail("alloc");
    }
    const size_t group = quants::weight::mxint::block_k;
    for (size_t k0 = 0; k0 < args.K; k0 += group) {
        for (size_t m = 0; m < args.I; ++m) {
            if (!view.scale(m, k0, group_scale[m])) {
                return fail("activation_metadata");
            }
        }
        if (!run_job(k0, group)) {
            return fail("potal_gemm");
        }
        r.k_groups++;
        for (size_t m = 0; m < args.I; ++m) {
            const int32_t * c   = ops.c + m * ops.ldc;
            double *        row = acc.data() + m * args.J;
            const double    s_m = static_cast<double>(group_scale[m]);
            for (size_t n = 0; n < args.J; ++n) {
                row[n] += static_cast<double>(c[n]) * s_m * static_cast<double>(ops.scale[n]);
            }
        }
    }
    for (size_t m = 0; m < args.I; ++m) {
        float * out = args.f_out + m * args.stride_f_out;
        for (size_t n = 0; n < args.J; ++n) {
            out[n * args.col_stride_f_out] = static_cast<float>(acc[m * args.J + n]);
        }
    }
    r.ok = true;
    return r;
}

compensation_result apply_compensation(const npu_matmul_args & args) {
    compensation_result r;
#if GGML_GEMMINI_ENABLE_RMD
    namespace rmd      = ggml::npu::rmd;
    namespace residual = ggml::npu::residual;
    const auto & packets = ggml::npu::quants::activation_rmd_packets(args);
    for (const auto & packet : packets) {
        if (packet != nullptr) {
            r.payloads++;
            r.ok     = false;
            r.detail = "ws_packet residual payload: the Gemmini WS residual executor is not part of PoTal";
            return r;
        }
    }
    for (const auto & payload : ggml::npu::quants::activation_direct_residuals(args)) {
        if (payload == nullptr) {
            continue;
        }
        r.payloads++;
        size_t row_end = 0;
        if (__builtin_add_overflow(payload->row_begin, payload->row_count, &row_end)) {
            r.ok     = false;
            r.detail = "residual payload rows overflow";
            return r;
        }
        // Same calls, in the same order, as the Gemmini dense cpu_direct route.
        rmd::Correction                  correction = rmd::BlockScaledInt64Correction{};
        residual::DirectExecutionMetrics metrics;
        if (const auto * meta = std::get_if<ggml::npu::quants::act::exsia::Meta>(&args.act_quant.storage())) {
            metrics.run_id = meta->run_id;
        }
        rmd::RmdStatus status = residual::execute_direct_stripe(args, *payload, correction, &metrics);
        if (status == rmd::RmdStatus::success) {
            size_t nonzero = 0;
            status         = rmd::merge_rmd_correction(args, payload->row_begin, row_end, correction, &nonzero);
            r.nonzero += nonzero;
        }
        if (status != rmd::RmdStatus::success) {
            r.ok     = false;
            r.detail = rmd::rmd_status_message(status);
            return r;
        }
        r.executed++;
        r.residuals += metrics.event_count;
    }
#else
    (void) args;
#endif
    return r;
}

void reference_gemm_i32(const int8_t * a, size_t lda, const int8_t * b, size_t ldb, const uint32_t * carriers,
                        size_t cstride, size_t block_k, size_t M, size_t N, size_t K, int32_t * c, size_t ldc) {
    namespace mxint = ggml::npu::quants::mxint; // PoTalSCU + Sat32 ACC
    const size_t passes = (K + HW_DIM - 1) / HW_DIM;
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (size_t p = 0; p < passes; ++p) {
                int32_t partial = 0; // |partial| <= NPU_D * 128 * 128 fits easily
                for (size_t k = p * HW_DIM; k < K && k < (p + 1) * HW_DIM; ++k) {
#if defined(POTAL_W4A4)
                    partial += static_cast<int32_t>(potal_int4_get(
                        reinterpret_cast<const uint8_t *>(a) + m * (lda / 2), k)) *
                        potal_int4_get(reinterpret_cast<const uint8_t *>(b) + k * (ldb / 2), n);
#else
                    partial += static_cast<int32_t>(a[m * lda + k]) * b[k * ldb + n];
#endif
                }
                const int32_t v = mxint::apply_validated(partial, carriers[(p * HW_DIM / block_k) * cstride + n]);
                acc             = p == 0 ? v : mxint::accumulate(acc, v);
            }
            c[m * ldc + n] = acc;
        }
    }
}

} // namespace ggml::potal
