#pragma once

#include <stdint.h>

#include "ggml.h"

#if defined(DIO_INSTRUMENTATION) && DIO_INSTRUMENTATION
#include "diollama.h"
#else
static inline void dio_layer(uint32_t layer) { (void) layer; }
static inline void dio_metric(const char * name, int64_t value) { (void) name; (void) value; }
#define DIO_SPAN(name)
#endif

#ifdef __cplusplus
// Per-node op span (GGML_DIO_OPS=1) covering the enclosing scope.
struct ggml_dio_op_scope {
    const ggml_tensor * node;
    bool                open;
    ggml_dio_op_scope(const ggml_tensor * n, int index) : node(n), open(ggml_dio_op_begin(n, index)) {}
    ~ggml_dio_op_scope() { if (open) ggml_dio_op_end(node); }
    ggml_dio_op_scope(const ggml_dio_op_scope &) = delete;
    ggml_dio_op_scope & operator=(const ggml_dio_op_scope &) = delete;
};
#endif
