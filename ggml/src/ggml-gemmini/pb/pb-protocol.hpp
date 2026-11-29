#pragma once

#include "gemmini_protocol.h"
#include "../matmul/execution.hpp"
#if defined(GGML_GEMMINI_PB_PROTOCOL_TRACE)
#include "npu/trace-context.h"
#endif

namespace ggml::gemmini::pb {

// Job-owned backing spans, handed to the issuer before its first FLUSH.
struct ProtocolBuffers {
    int8_t * a[2];
    int8_t * b[2];
    int32_t * c;
    size_t a_bytes, b_bytes, c_bytes;
#if defined(GGML_GEMMINI_PB_PROTOCOL_TRACE)
    // Capture on the producing thread, before the dedicated issuer handoff.
    gemmini_trace_context trace = gemmini_trace_capture();
#endif
};

class ProtocolExecution {
public:
    ProtocolExecution(const gemmini_transport_t & consumer, const ProtocolBuffers & buffers) {
        require_command("PB protocol init",
                        gemmini_protocol_init(&context, gemmini_hw_config_build(), &consumer));
#if defined(GGML_GEMMINI_PB_PROTOCOL_TRACE)
        context.trace_id = buffers.trace.span_id;
        context.trace_captured = (buffers.trace.flags & GEMMINI_TRACE_CAPTURED) != 0;
#endif
        uint64_t id = 0, wire = 0x10000;
        const auto bind = [&](void * backing, size_t bytes, uint32_t access) {
            require_command("PB protocol buffer",
                            gemmini_protocol_register(&context, ++id, backing, backing, bytes, wire, access));
            wire += (uint64_t(bytes) + 63) & ~uint64_t(63);
        };
        for (size_t slot = 0; slot < 2; ++slot) {
            if (buffers.a[slot]) bind(buffers.a[slot], buffers.a_bytes, NPU_BUFFER_READ);
            if (buffers.b[slot]) bind(buffers.b[slot], buffers.b_bytes, NPU_BUFFER_READ);
        }
        bind(buffers.c, buffers.c_bytes, NPU_BUFFER_WRITE);
    }

    ~ProtocolExecution() {
        require_command("PB protocol close", gemmini_protocol_close(&context));
    }

    ProtocolExecution(const ProtocolExecution &) = delete;
    ProtocolExecution & operator=(const ProtocolExecution &) = delete;
    const gemmini_transport_t & transport() const { return context.transport; }

private:
    gemmini_protocol_t context{};
};

} // namespace ggml::gemmini::pb
