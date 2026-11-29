#include "protocol-address.h"
#include <string.h>

static potal_status send_record(void *context, const potal_paired_cmd_record *record, uint64_t *value) {
    potal_protocol_client *p = context;
    if (!p || !record || !p->device.active)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (record->funct > 127 || record->xd > 1)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->device.quarantined) {
        p->last_protocol_status = NPU_ERROR_QUARANTINED;
        return POTAL_ERR_BAD_RESPONSE;
    }
    potal_paired_cmd_record r = *record;
    npu_status_t status = potal_protocol_command_check(r.funct, p->device.config.capabilities);
    if (status == NPU_OK)
        status = potal_protocol_translate_bound(p->device.registry, &p->state, &p->device.config, &r, &p->memory);
    if (status != NPU_OK) {
        p->last_protocol_status = status;
        return potal_protocol_status_of(status);
    }
    npu_command_t c;
    npu_reply_t reply;
    memset(&c, 0, sizeof(c));
    c.architecture = p->device.config.architecture;
    c.isa_revision = p->device.config.isa_revision;
    c.opcode = 0x7b;
    c.funct7 = (uint8_t)r.funct;
    c.xd = (uint8_t)r.xd;
    c.xs1 = c.xs2 = 1;
    c.response_kind = potal_protocol_full64(r.funct) ? NPU_RESPONSE_VALUE64
                      : r.xd                         ? NPU_RESPONSE_STATUS
                                                     : NPU_RESPONSE_NONE;
    c.rs1 = r.rs1;
    c.rs2 = r.rs2;
    c.has_trace = p->trace_captured || p->trace_id != 0;
    c.trace_id = p->trace_id;
    status = npu_session_issue(&p->device, &c, &reply);
    p->last_protocol_status = status;
    if (status != NPU_OK) {
        if ((status == NPU_ERROR_COMPLETION || status == NPU_ERROR_EXECUTION) &&
            reply.response.execution_status)
            return (potal_status)reply.response.execution_status;
        if (status == NPU_ERROR_COMPLETION && reply.response.value &&
            reply.response.value <= POTAL_HW_BAD_COMMAND)
            return (potal_status)reply.response.value;
        return potal_protocol_status_of(status);
    }
    potal_protocol_stage(&p->state, record);
    if (reply.response.completed) {
        if (p->state.acquired && p->memory.complete) {
            status = p->memory.complete(p->memory.context, p->device.registry);
            if (status != NPU_OK) {
                p->last_protocol_status = status;
                p->device.quarantined = p->device.registry->quarantined = 1;
                return potal_protocol_status_of(status);
            }
        }
        status = potal_protocol_release_buffers(p->device.registry, &p->state);
        if (status != NPU_OK)
            return potal_protocol_status_of(status);
    }
    if (reply.response.execution_status)
        return (potal_status)reply.response.execution_status;
    if (value)
        *value = reply.response.value;
    if (potal_protocol_full64(r.funct))
        return POTAL_OK;
    return reply.response.value <= POTAL_HW_BAD_COMMAND ? (potal_status)reply.response.value
                                                        : POTAL_ERR_BAD_RESPONSE;
}
static potal_status send_cmd(void *p, const potal_paired_cmd_record *r) {
    return send_record(p, r, NULL);
}
potal_status potal_protocol_counter(void *p, const potal_paired_cmd_record *r, uint64_t *value) {
    if (!r || r->funct != POTAL_FUNCT_COUNTER || !value)
        return POTAL_ERR_INVALID_ARGUMENT;
    return send_record(p, r, value);
}
potal_paired_sink potal_protocol_sink(potal_protocol_client *p) {
    potal_paired_sink sink = {send_cmd, p, send_record};
    return sink;
}
static potal_status direct(potal_protocol_client *p, uint32_t f, uint64_t a, uint64_t b, int xd) {
    if (!p)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->paired)
        return POTAL_ERR_BUSY;
    const potal_paired_cmd_record r = {f, (uint32_t)xd, a, b};
    return send_record(p, &r, NULL);
}
potal_status potal_protocol_scale_write(potal_protocol_client *p, uint32_t slot, uint32_t generation,
                                        uint32_t column, uint32_t carrier) {
    uint64_t key;
    if (potal_scale_key_encode(slot, generation, column, &key) != POTAL_OK ||
        !potal_carrier_is_valid(carrier))
        return POTAL_ERR_INVALID_ARGUMENT;
    return direct(p, POTAL_FUNCT_SCALE_WRITE, key, carrier, 1);
}
potal_status potal_protocol_scale_release(potal_protocol_client *p, uint32_t slot, uint32_t generation,
                                          uint32_t column) {
    uint64_t key;
    potal_status status = potal_scale_key_encode(slot, generation, column, &key);
    return status != POTAL_OK ? status : direct(p, POTAL_FUNCT_SCALE_RELEASE, key, 0, 1);
}
potal_status potal_protocol_fence(potal_protocol_client *p) {
    potal_status status = direct(p, POTAL_FUNCT_FENCE, 0, 0, 1);
    if (status == POTAL_OK)
        p->direct_pending = 0;
    return status;
}
potal_status potal_protocol_tlb_flush(potal_protocol_client *p) {
    if (!p)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->direct_pending || p->state.acquired)
        return POTAL_ERR_BUSY;
    return direct(p, POTAL_FUNCT_FLUSH, 0, 0, 0);
}
potal_status potal_protocol_identity(potal_protocol_client *p) {
#ifdef POTAL_W4A4
    if (!p->identity_checked) {
        uint64_t value;
        const potal_paired_cmd_record r = {POTAL_FUNCT_COUNTER, 1, POTAL_STREAM_TAG, 0};
        potal_status status = potal_protocol_counter(p, &r, &value);
        if (status != POTAL_OK)
            return status;
        if (value != POTAL_STREAM_CAPABILITY)
            return POTAL_ERR_UNSUPPORTED;
        p->identity_checked = 1;
    }
#else
    (void)p;
#endif
    return POTAL_OK;
}
static potal_status program(potal_protocol_client *p, const potal_gemm_ws_program *g) {
    if (!p)
        return POTAL_ERR_INVALID_ARGUMENT;
    if (p->paired || p->direct_pending)
        return POTAL_ERR_BUSY;
    potal_status status = potal_protocol_identity(p);
    if (status != POTAL_OK)
        return status;
    p->direct_pending = 1;
    const potal_rocc_cmd words[] = {g->config_ld_a, g->config_ld_b, g->config_ex,  g->config_st,  g->bounds,
                                    g->addrs_ab,    g->addrs_dc,    g->strides_ab, g->strides_dc, g->loop_ws};
    const uint32_t funcs[] = {0, 0, 0, 0, 9, 10, 11, 12, 13, 8};
    for (unsigned i = 0; i < 10; ++i) {
        int xd = 0;
#ifdef POTAL_W4A4
        xd = i == 9;
#endif
        status = direct(p, funcs[i], words[i].rs1, words[i].rs2, xd);
        if (status != POTAL_OK)
            return status;
    }
    return POTAL_OK;
}
potal_status potal_protocol_gemm_ws_issue(potal_protocol_client *p, const potal_gemm_ws *g) {
    potal_gemm_ws_program encoded;
    potal_status status = potal_gemm_ws_encode(g, &encoded);
    return status != POTAL_OK ? status : program(p, &encoded);
}
potal_status potal_protocol_loop_ws_issue(potal_protocol_client *p, const potal_loop_ws *l) {
    potal_gemm_ws_program encoded;
    potal_status status = potal_loop_ws_encode(l, &encoded);
    return status != POTAL_OK ? status : program(p, &encoded);
}
