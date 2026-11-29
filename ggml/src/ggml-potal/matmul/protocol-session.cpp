#include "protocol-session.hpp"

namespace ggml::potal {
namespace {
std::mutex graph_mutex;
thread_local potal_protocol_client *current_client = nullptr;
thread_local potal_protocol_client *checked_client = nullptr;
thread_local potal_paired_session *checked_session = nullptr;
}

protocol_graph_scope::protocol_graph_scope(potal_protocol_client *p) : lock_(graph_mutex), client_(p) {
    if (ready()) current_client = p;
}
protocol_graph_scope::~protocol_graph_scope() { current_client = nullptr; }
bool protocol_graph_scope::ready() const {
    return client_ && client_->device.active && !client_->device.quarantined &&
           !client_->paired && !client_->direct_pending && !client_->device.outstanding && !client_->state.acquired;
}
potal_protocol_client *production_protocol_client() { return current_client; }
protocol_thread_scope::protocol_thread_scope(potal_protocol_client *p) { current_client = p; }
protocol_thread_scope::~protocol_thread_scope() { current_client = nullptr; }
potal_ws_ops production_protocol_ops(potal_protocol_client *p) {
    return {
        [](void *c, uint32_t s, uint32_t g, uint32_t col, uint32_t v) {
            return potal_protocol_scale_write(static_cast<potal_protocol_client *>(c), s, g, col, v);
        },
        [](void *c, uint32_t s, uint32_t g, uint32_t col) {
            return potal_protocol_scale_release(static_cast<potal_protocol_client *>(c), s, g, col);
        },
        [](void *c, const potal_gemm_ws *g) {
            return potal_protocol_gemm_ws_issue(static_cast<potal_protocol_client *>(c), g);
        },
        [](void *c, const potal_loop_ws *l) {
            return potal_protocol_loop_ws_issue(static_cast<potal_protocol_client *>(c), l);
        },
        [](void *c) { return potal_protocol_fence(static_cast<potal_protocol_client *>(c)); },
        [](void *c) { return potal_protocol_tlb_flush(static_cast<potal_protocol_client *>(c)); },
        p
    };
}
potal_status production_session_open(const potal_paired_sink *sink, potal_paired_session **out) {
    if (sink) return potal_paired_session_open(sink, out);
    if (!current_client) return POTAL_ERR_INVALID_ARGUMENT;
    potal_status status = potal_protocol_paired_open(current_client, out);
    if (status == POTAL_OK) {
        checked_client = current_client;
        checked_session = *out;
    }
    return status;
}
potal_status production_session_close(potal_paired_session **session, bool managed) {
    if (!session || !*session) return POTAL_ERR_INVALID_ARGUMENT;
    if (*session != checked_session)
        return managed ? potal_paired_h2_close(session) : potal_paired_session_close(*session);
    potal_status status = managed ? potal_protocol_h2_close(checked_client, session) :
                                    potal_protocol_paired_close(checked_client, session);
    if (!*session) {
        checked_session = nullptr;
        checked_client = nullptr;
    }
    return status;
}
potal_status production_bind_buffer(potal_paired_session *session, const void *data, size_t bytes, uint32_t access) {
    if (session != checked_session || !checked_client->memory.bind) return POTAL_OK;
    auto *p = checked_client;
    const auto status = p->memory.bind(p->memory.context, p->device.registry,
                                       const_cast<void *>(data), bytes, access);
    return status == NPU_OK ? POTAL_OK : status == NPU_ERROR_BUSY ? POTAL_ERR_BUSY : POTAL_ERR_INVALID_ARGUMENT;
}
potal_status production_resident_open(const potal_resident_ws_options *options, potal_paired_session **out) {
    if (options) return potal_paired_resident_open(options, out);
    if (!current_client || !current_client->memory.bind) return POTAL_ERR_INVALID_ARGUMENT;
    potal_status status = potal_protocol_resident_open(current_client, out);
    if (status == POTAL_OK) {
        checked_client = current_client;
        checked_session = *out;
    }
    return status;
}
potal_status production_resident_prepare(potal_paired_session *session) {
    potal_status status = potal_paired_resident_prepare(session);
    if (status != POTAL_OK || session != checked_session) return status;
    return potal_paired_resident_bind_dma(session,
        [](void *context, uint32_t, void *local, size_t bytes, uint32_t output) {
            auto *p = static_cast<potal_protocol_client *>(context);
            const auto bound = p->memory.bind(p->memory.context, p->device.registry, local, bytes,
                                               output ? NPU_BUFFER_WRITE : NPU_BUFFER_READ);
            return bound == NPU_OK ? POTAL_OK : bound == NPU_ERROR_BUSY ? POTAL_ERR_BUSY :
                                                                        POTAL_ERR_INVALID_ARGUMENT;
        }, checked_client);
}
potal_status production_resident_close(potal_paired_session **session) {
    if (!session || !*session) return POTAL_ERR_INVALID_ARGUMENT;
    if (*session != checked_session) return potal_paired_resident_close(session);
    potal_status status = potal_protocol_resident_close(checked_client, session);
    if (!*session) {
        checked_session = nullptr;
        checked_client = nullptr;
    }
    return status;
}
}
