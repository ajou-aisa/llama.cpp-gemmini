#pragma once

#include "common.h"
#include "npu-matmul-config.hpp"
#include "../../ggml/src/ggml-npu-common/evaluation/gemmini/graph.hpp"
#include "../../ggml/src/ggml-gemmini/matmul/attention.hpp"
#include "../../ggml/src/ggml-gemmini/potal-sensitivity.hpp"
#include "../../ggml/src/ggml-npu-common/evaluation/cuda-exact/ggml-cuda-potal-attention.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

struct perplexity_cuda_cpu_exact_guard {
    ggml_backend_sched_eval_callback previous = nullptr;
    void * previous_data = nullptr;
    uint64_t float_start = 0, int_start = 0, before = 0;
    uint64_t residual_start = 0, attention_start = 0, attention_before = 0;
    uint64_t observed_attention = 0, verified_attention = 0;
    uint64_t observed = 0, verified = 0;
    uint64_t observed_q6_heads = 0, cpu_q6_head_matmuls = 0;
    uint64_t gpu_q6_head_matmuls = 0;
    uint64_t quant_before = 0, observed_qk = 0, observed_pv = 0, verified_quant = 0;
    bool active = false, failed = false;
    bool allow_q6_head = false;
    bool baseline_attention = false;

    static uint64_t calls() {
        return gemmini_gpu::float_calls() + gemmini_gpu::int_launches();
    }

    void install(common_params & params) {
        active = gemmini_gpu::enabled();
        if (!active) return;
        baseline_attention = gemmini_gpu::attention_is_rtn();
        const char * q6_head = std::getenv(gemmini_gpu::head_env);
        allow_q6_head = q6_head && std::strcmp(q6_head, "1") == 0;
        if (params.n_gpu_layers != 0 || params.warmup || params.ppl_stride != 0 ||
            params.hellaswag || params.winogrande || params.multiple_choice || params.kl_divergence) {
            throw std::runtime_error("CPU-exact GPU PPL requires -ngl 0 --no-warmup and standard PPL");
        }
        previous = params.cb_eval;
        previous_data = params.cb_eval_user_data;
        params.cb_eval = observe;
        params.cb_eval_user_data = this;
        float_start = gemmini_gpu::float_calls();
        int_start = gemmini_gpu::int_launches();
        residual_start = gemmini_gpu::residual_launches();
        attention_start = gemmini_gpu::attention_calls();
    }

    static bool observe(ggml_tensor * tensor, bool ask, void * user) {
        auto & guard = *static_cast<perplexity_cuda_cpu_exact_guard *>(user);
        const bool target = tensor->op == GGML_OP_MUL_MAT && tensor->src[0] &&
                            ggml_is_quantized(tensor->src[0]->type);
        const bool prior = guard.previous ? guard.previous(tensor, ask, guard.previous_data) : !ask;
        const auto role = ggml_gemmini_get_attention_role(tensor);
        if (role != GGML_GEMMINI_ATTENTION_NONE) {
            if (ask) {
                ++(role == GGML_GEMMINI_ATTENTION_QK ? guard.observed_qk : guard.observed_pv);
                guard.quant_before = ggml::gemmini::attention_completed_nodes(role);
                return true;
            }
            if (ggml::gemmini::attention_completed_nodes(role) == guard.quant_before +
                (ggml::gemmini::sensitivity::profiling() ? 2 : 1)) ++guard.verified_quant;
            else guard.failed = true;
        }
        if (gemmini_gpu::attention_supported(tensor)) {
            if (ask) {
                ++guard.observed_attention;
                guard.attention_before=gemmini_gpu::attention_calls();
                return true;
            }
            if (gemmini_gpu::attention_calls()==guard.attention_before+1) ++guard.verified_attention;
            else guard.failed=true;
        }
        if (target) {
            const bool q6_head = guard.allow_q6_head && tensor->src[0]->type == GGML_TYPE_Q6_K &&
                std::strcmp(tensor->name, "result_output") == 0 &&
                (std::strcmp(tensor->src[0]->name, "output.weight") == 0 ||
                 std::strcmp(tensor->src[0]->name, "token_embd.weight") == 0);
            const bool fp16 = std::strcmp(EVALUATION_EXACT_COMPUTE, "FLOAT") == 0 &&
                              gemmini_gpu::activation_fp16_enabled();
            const bool cpu_head = q6_head && !fp16;
            if (ask) {
                guard.before = calls();
                if (q6_head) ++guard.observed_q6_heads;
                if (cpu_head) return true;
                ++guard.observed;
                const bool mxint = std::strcmp(EVALUATION_EXACT_COMPUTE, "INT") == 0 &&
                                 std::strcmp(EVALUATION_EXACT_ACTIVATION, "EXSIA") == 0;
                const ggml_type expected = mxint
                    ? (EVALUATION_EXACT_BITS == 4 ? GGML_TYPE_MXINT4 : GGML_TYPE_MXINT8)
                    : (EVALUATION_EXACT_BITS == 4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0);
                guard.failed = guard.failed || (!q6_head && tensor->src[0]->type != expected);
                return true;
            }
            if (cpu_head) {
                if (calls() == guard.before) ++guard.cpu_q6_head_matmuls;
                else guard.failed = true;
            }
            else if (calls() > guard.before) {
                ++guard.verified;
                if (q6_head) ++guard.gpu_q6_head_matmuls;
            }
            else guard.failed = true;
        }
        guard.failed = guard.failed || (!ask && !prior);
        return ask ? prior : (prior && !guard.failed);
    }

    bool finish(bool complete, int tokens) const {
        if (!active) return true;
        const uint64_t floats = gemmini_gpu::float_calls() - float_start;
        const uint64_t ints = gemmini_gpu::int_launches() - int_start;
        const bool ok = complete && tokens > 0 && !failed && observed > 0 &&
                        observed == verified && floats + ints > 0 &&
                        observed_attention == verified_attention &&
                        observed_qk + observed_pv == verified_quant &&
                        observed_q6_heads == cpu_q6_head_matmuls + gpu_q6_head_matmuls &&
                        (!allow_q6_head || observed_q6_heads > 0);
        std::fprintf(stderr,
            "%s {\"schema\":\"%s-cpu-exact-ppl\",\"version\":%d,"
            "\"complete\":%s,\"graph\":\"%s_%s\",\"compute\":\"%s\","
            "\"activation\":\"%s\",\"bits\":%d,\"dim\":%d,\"scored_tokens\":%d,"
            "\"observed_matmuls\":%llu,\"verified_matmuls\":%llu,"
            "\"cpu_q6_head_matmuls\":%llu,"
            "\"gpu_q6_head_matmuls\":%llu,\"activation_fp16\":%s,"
            "\"float_gpu_calls\":%llu,\"integer_gpu_launches\":%llu,"
            "\"residual_gpu_launches\":%llu,\"attention_gpu_calls\":%llu,"
            "\"observed_attention_matmuls\":%llu,\"verified_attention_matmuls\":%llu,"
            "\"attention_backend\":\"%s\"}\n",
            gemmini_gpu::proof_prefix, gemmini_gpu::backend, baseline_attention ? 3 : 2,
            ok ? "true" : "false", baseline_attention ? "cpu_main_equivalent" : "cpu_equivalent",
            gemmini_gpu::backend, EVALUATION_EXACT_COMPUTE, EVALUATION_EXACT_ACTIVATION,
            EVALUATION_EXACT_BITS, EVALUATION_EXACT_DIM, tokens,
            (unsigned long long) observed, (unsigned long long) verified,
            (unsigned long long) cpu_q6_head_matmuls,
            (unsigned long long) gpu_q6_head_matmuls,
            std::strcmp(EVALUATION_EXACT_COMPUTE, "FLOAT") == 0 &&
                gemmini_gpu::activation_fp16_enabled() ? "true" : "false",
            (unsigned long long) floats, (unsigned long long) ints,
            (unsigned long long) (gemmini_gpu::residual_launches()-residual_start),
            (unsigned long long) (gemmini_gpu::attention_calls()-attention_start),
            (unsigned long long) observed_attention, (unsigned long long) verified_attention,
            baseline_attention ? "cuda_rtn_baseline" : "cpu_exact_gpu");
#if GGML_GEMMINI_ENABLE_A4NKS_ATTENTION
        const char * scope = std::getenv("GGML_GEMMINI_ATTENTION_SCOPE");
        std::fprintf(stderr,
            "POTAL_ATTENTION_PROOF {\"schema\":\"potal-attention-v1\",\"complete\":%s,"
            "\"scope\":\"%s\",\"bits\":%d,\"anchor\":%d,\"block_size\":32,"
            "\"backend\":\"%s\",\"qk_nodes\":%llu,\"pv_nodes\":%llu,"
            "\"verified_nodes\":%llu}\n",
            ok ? "true" : "false", scope ? scope : "both", EVALUATION_EXACT_BITS,
            ggml::gemmini::attention_anchor(), ggml::gemmini::attention_execution_backend(),
            (unsigned long long) observed_qk,
            (unsigned long long) observed_pv, (unsigned long long) verified_quant);
        if (ggml_cuda_potal_attention_enabled()) {
            const auto a = ggml_cuda_potal_attention_get_stats();
            std::fprintf(stderr,
                "POTAL_ATTENTION_CUDA_PROOF {\"schema\":\"potal-attention-cuda-v1\",\"complete\":%s,"
                "\"gemm\":\"cublas_int8_k32_scu\",\"main_dot_calls\":%llu,\"residual_dot_calls\":%llu,"
                "\"gemm_batches\":%llu,\"fragments\":%llu}\n",
                ok ? "true" : "false", (unsigned long long) a.main_dot_calls,
                (unsigned long long) a.residual_dot_calls, (unsigned long long) a.gemm_batches,
                (unsigned long long) a.fragments);
        }
#endif
#if defined(GGML_GEMMINI_CUDA_CPU_EXACT)
        if (ggml_mxint_scu_enabled()) {
            const auto s = ggml_cuda_mxint_scu_stats();
            std::fprintf(stderr,
                "MXINT_SCU_PROOF {\"schema\":\"mxint-scu-v1\",\"dim\":32,"
                "\"final_merge\":\"legacy_fp32_main_plus_residual\","
                "\"main_launches\":%llu,\"residual_launches\":%llu,"
                "\"main_fragments\":%llu,\"residual_fragments\":%llu,"
                "\"main_shift_saturations\":%llu,\"main_acc_saturations\":%llu,"
                "\"residual_shift_saturations\":%llu,\"residual_acc_saturations\":%llu}\n",
                (unsigned long long)s.main_launches, (unsigned long long)s.residual_launches,
                (unsigned long long)s.main_fragments, (unsigned long long)s.residual_fragments,
                (unsigned long long)s.main_shift_saturations, (unsigned long long)s.main_acc_saturations,
                (unsigned long long)s.residual_shift_saturations, (unsigned long long)s.residual_acc_saturations);
        }
#endif
        return ggml::gemmini::sensitivity::finish() && ok;
    }
};
