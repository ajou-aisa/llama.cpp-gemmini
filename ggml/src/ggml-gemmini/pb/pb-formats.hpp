#pragma once

#include "ggml.h"

// GGML type suffix, stored block layout, elements per block, linear kernel.
#define GGML_GEMMINI_PB_FORMATS(X) \
    X(Q8_0, block_q8_0, QK8_0, execute_linear_q8_0)

namespace ggml::gemmini::pb {

inline bool supports_weight_type(ggml_type type) {
#if defined(GGML_GEMMINI_PB_BLOCK_TYPE)
    switch (type) {
#define PB_TYPE(name, block, k, kernel) case GGML_TYPE_##name: return type == GGML_GEMMINI_PB_BLOCK_TYPE;
        GGML_GEMMINI_PB_FORMATS(PB_TYPE)
#undef PB_TYPE
        default: return false;
    }
#else
    // The fork's legacy MXINT8 route has its own storage and quantizer.
    return type == GGML_TYPE_MXINT8;
#endif
}

} // namespace ggml::gemmini::pb
