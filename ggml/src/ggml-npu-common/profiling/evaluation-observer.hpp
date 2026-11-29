#pragma once

#include "../quantization/common/mxint_scu.hpp"
#include "../quantization/common/weight_reader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ggml::npu::evaluation {

#if GGML_GEMMINI_SCALE_METRICS
inline void observe_scu_block(const npu_matmul_args &             args,
                              const quants::wroute::WeightRoutePlan & plan,
                              size_t                                  stripe,
                              ScaleWorkType                           work_type,
                              size_t                                  block,
                              size_t                                  rows,
                              size_t                                  fragments) {
    if (!args.evaluation_context || !args.evaluation_context->scale_enabled())
        return;
    if (!plan.valid || !plan.mxint_carriers)
        throw std::runtime_error("evaluation metrics: SCALE requires a validated MXINT weight route");
    if (!rows || !fragments || rows > UINT64_MAX / fragments)
        throw std::runtime_error("evaluation metrics: invalid SCU partial sum extent");
    const uint64_t partials = rows * fragments;
    for (size_t column = 0; column < args.J; ++column) {
        const auto scale = quants::wreader::read_mxint_carrier_validated(args, plan, column, block);
        if (!scale.ok())
            throw std::runtime_error("evaluation metrics: SCALE requires MXINT carrier metadata");
        const bool     zero  = scale.carrier == quants::mxint::zero_carrier;
        const uint32_t shift = zero ? 0 : scale.carrier;
        const double   block_scale =
            zero ? 0 : std::ldexp(static_cast<double>(scale.column_scale), shift);
        args.evaluation_context->scale_alignment(stripe,
                                                 work_type,
                                                 column,
                                                 block,
                                                 block_scale,
                                                 scale.column_scale,
                                                 shift,
                                                 shift ? partials : 0,
                                                 partials,
                                                 zero);
    }
}

inline void observe_dense_scu(const npu_matmul_args & args, size_t stripe, size_t rows) {
    if (!args.evaluation_context || !args.evaluation_context->scale_enabled())
        return;
    const auto plan = quants::wroute::resolve_weight_route_plan(
        args, quants::wroute::WeightScaleInfoMode::ResidualMxintScu);
    for (size_t begin = 0; begin < args.K; begin += 32) {
        const size_t valid_k = std::min(size_t{32}, args.K - begin);
        observe_scu_block(
            args, plan, stripe, ScaleWorkType::Dense, begin / 32, rows, (valid_k + NPU_D - 1) / NPU_D);
    }
}
#endif

} // namespace ggml::npu::evaluation
