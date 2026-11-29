#include "protocol-address.h"
#include "../ggml-npu-common/config/protocol-config.h"
#include <string.h>

npu_status_t potal_protocol_client_init(potal_protocol_client *p, uint32_t id, npu_registry_t *registry,
                                        uint64_t caps, npu_transport_t transport) {
    if (!p || !registry)
        return NPU_ERROR_ARGUMENT;
    if (caps & ~(POTAL_PROTOCOL_CAP_QUEUE | POTAL_PROTOCOL_CAP_RESIDENT | POTAL_PROTOCOL_CAP_STREAM))
        return NPU_ERROR_UNSUPPORTED;
    memset(p, 0, sizeof(*p));
    npu_config_t config = npu_protocol_build_config();
    config.capabilities = caps;
    return npu_device_init(&p->device, id, &config, transport, registry);
}
npu_status_t potal_protocol_open(potal_protocol_client *p, uint64_t session, uint32_t issuer,
                                 uint64_t *mismatch) {
    if (!p)
        return NPU_ERROR_ARGUMENT;
    return npu_session_open(&p->device, session, issuer, mismatch);
}
npu_status_t potal_protocol_close(potal_protocol_client *p) {
    if (!p)
        return NPU_ERROR_ARGUMENT;
    return p->paired ? NPU_ERROR_BUSY : npu_session_close(&p->device);
}
npu_status_t potal_protocol_drain(potal_protocol_client *p) {
    if (!p)
        return NPU_ERROR_ARGUMENT;
    if (p->paired)
        return NPU_ERROR_BUSY; /* checked sessions own completion */
    npu_status_t status = npu_session_drain(&p->device);
    if (status == NPU_OK) {
        if (p->state.acquired && p->memory.complete)
            status = p->memory.complete(p->memory.context, p->device.registry);
        if (status == NPU_OK) {
            status = potal_protocol_release_buffers(p->device.registry, &p->state);
            p->direct_pending = 0;
        } else
            p->device.quarantined = p->device.registry->quarantined = 1;
    }
    p->last_protocol_status = status;
    return status;
}
potal_status potal_protocol_paired_open(potal_protocol_client *p, potal_paired_session **out) {
    if (!p || !out || !p->device.active)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->device.quarantined)
        return POTAL_ERR_BAD_RESPONSE;
    if (p->paired || p->device.outstanding || p->direct_pending || p->state.acquired)
        return POTAL_ERR_BUSY;
    potal_status status = potal_protocol_identity(p);
    if (status != POTAL_OK)
        return status;
    potal_paired_sink sink = potal_protocol_sink(p);
    status = potal_paired_session_open(&sink, out);
    if (status == POTAL_OK)
        p->paired = 1;
    return status;
}
/* The checked resident session borrows this caller-owned client. Its required
 * context destructor releases the borrow; it must never free the client. */
static void resident_context_release(void *context) {
    potal_protocol_client *p = context;
    if (!p->device.quarantined && !p->device.outstanding)
        p->paired = 0;
}
potal_status potal_protocol_resident_open(potal_protocol_client *p, potal_paired_session **out) {
    if (!p || !out || !p->device.active)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->device.quarantined)
        return POTAL_ERR_BAD_RESPONSE;
    if (p->paired || p->direct_pending || p->device.outstanding || p->state.acquired)
        return POTAL_ERR_BUSY;
    if (!(p->device.config.capabilities & POTAL_PROTOCOL_CAP_RESIDENT))
        return POTAL_ERR_UNSUPPORTED;
    potal_resident_ws_options options;
    memset(&options, 0, sizeof(options));
    options.sink = potal_protocol_sink(p);
    options.counter = potal_protocol_counter;
    options.destroy_sink = resident_context_release;
    potal_status status = potal_paired_resident_open(&options, out);
    if (status == POTAL_OK)
        p->paired = 1;
    return status;
}
potal_status potal_protocol_resident_close(potal_protocol_client *p, potal_paired_session **session) {
    if (!p || !session || !p->paired)
        return POTAL_ERR_INVALID_ARGUMENT;
    potal_status status = potal_paired_resident_close(session);
    return status;
}
potal_status potal_protocol_paired_close(potal_protocol_client *p, potal_paired_session **session) {
    if (!p || !session || !p->paired)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->device.quarantined)
        return POTAL_ERR_BAD_RESPONSE;
    if (p->device.outstanding)
        return POTAL_ERR_BUSY;
    potal_paired_session_status before = potal_paired_session_query(*session);
    potal_status status = potal_paired_session_close(*session);
    if (status != POTAL_ERR_BUSY && status != POTAL_ERR_INVALID_ARGUMENT) {
        *session = NULL;
        if (!p->device.quarantined && !before.outstanding_loops && !before.outstanding_readbacks &&
            !before.live_scale_slots)
            p->paired = 0;
    }
    return status;
}
potal_status potal_protocol_h2_close(potal_protocol_client *p, potal_paired_session **session) {
    if (!p || !session || !p->paired)
        return POTAL_ERR_INVALID_ARGUMENT;
    potal_status status = potal_paired_h2_close(session);
    if (!*session && !p->device.quarantined && !p->device.outstanding && !p->state.acquired)
        p->paired = 0;
    return status;
}
