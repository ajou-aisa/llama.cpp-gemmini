#include "protocol-address.h"
#include "../ggml-npu-common/config/protocol-config.h"
#include <string.h>
#if defined(__riscv)
#include "potal_rocc.h"
#endif

static potal_status physical(const potal_paired_cmd_record *r, uint64_t *value) {
#if defined(__riscv)
    uint64_t a = r->rs1, b = r->rs2;
#define VOID_CASE(f, name)                                                                                   \
    case f:                                                                                                  \
        potal_rocc_##name(a, b);                                                                             \
        return POTAL_OK
#define VALUE_CASE(f, name)                                                                                  \
    case f:                                                                                                  \
        *value = potal_rocc_##name(a, b);                                                                    \
        return POTAL_OK
    switch (r->funct) {
        VOID_CASE(POTAL_FUNCT_CONFIG, config);
        VOID_CASE(POTAL_FUNCT_MVIN, mvin);
        VOID_CASE(POTAL_FUNCT_MVOUT, mvout);
        VOID_CASE(POTAL_FUNCT_FLUSH, flush);
        VOID_CASE(POTAL_FUNCT_LOOP_WS_CONFIG_BOUNDS, loop_ws_bounds);
        VOID_CASE(POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_AB, loop_ws_addrs_ab);
        VOID_CASE(POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_DC, loop_ws_addrs_dc);
        VOID_CASE(POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_AB, loop_ws_strides_ab);
        VOID_CASE(POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_DC, loop_ws_strides_dc);
    case POTAL_FUNCT_LOOP_WS:
#ifdef POTAL_W4A4
        *value = potal_rocc_loop_ws(a, b);
#else
        if (r->xd)
            *value = potal_rocc_resident_loop_ws(a, b);
        else
            potal_rocc_loop_ws(a, b);
#endif
        return POTAL_OK;
        VALUE_CASE(POTAL_FUNCT_SCALE_WRITE, scale_write);
        VALUE_CASE(POTAL_FUNCT_SCALE_RELEASE, scale_release);
    case POTAL_FUNCT_FENCE:
        *value = potal_rocc_fence(a, b);
        potal_cpu_fence_rw();
        return POTAL_OK;
        VALUE_CASE(POTAL_FUNCT_INDEX_WRITE, index_write);
        VALUE_CASE(POTAL_FUNCT_INDEX_CONFIG, index_config);
        VALUE_CASE(POTAL_FUNCT_RESIDENT_VIEW, resident_view);
        VALUE_CASE(POTAL_FUNCT_LDB_ONLY, ldb_only);
        VALUE_CASE(POTAL_FUNCT_STREAM, stream);
        VALUE_CASE(POTAL_FUNCT_COUNTER, counter);
    case 32:
        POTAL_ROCC_R_R_R(32, *value, a, b);
        return POTAL_OK;
    case 33:
        POTAL_ROCC_R_R_R(33, *value, a, b);
        return POTAL_OK;
    case 34:
        POTAL_ROCC_R_R_R(34, *value, a, b);
        return POTAL_OK;
    case 35:
        POTAL_ROCC_R_R_R(35, *value, a, b);
        return POTAL_OK;
    case 36:
        POTAL_ROCC_R_R_R(36, *value, a, b);
        return POTAL_OK;
    default:
        return POTAL_ERR_UNSUPPORTED;
    }
#undef VOID_CASE
#undef VALUE_CASE
#else
    (void)r;
    (void)value;
    return POTAL_ERR_NO_HARDWARE;
#endif
}
static npu_status_t receive_execute(void *context, const npu_command_t *c, npu_response_t *response) {
    potal_protocol_receiver *p = context;
    potal_paired_cmd_record r = {c->funct7, c->xd, c->rs1, c->rs2};
    npu_status_t status = potal_protocol_command_check(r.funct, p->endpoint.config.capabilities);
    if (status != NPU_OK)
        return status;
    if (c->opcode != 0x7b || !c->xs1 || !c->xs2 || c->has_cpu_context ||
        c->response_kind != (potal_protocol_full64(r.funct) ? NPU_RESPONSE_VALUE64
                             : r.xd                         ? NPU_RESPONSE_STATUS
                                                            : NPU_RESPONSE_NONE))
        return NPU_ERROR_PROTOCOL;
    status = potal_protocol_translate(p->registry, &p->state, &p->endpoint.config, &r, 1);
    if (status != NPU_OK)
        return status;
    potal_protocol_stage(&p->state, &(potal_paired_cmd_record){c->funct7, c->xd, c->rs1, c->rs2});
    uint64_t raw = 0;
    potal_status result;
    if (r.funct == POTAL_FUNCT_MVIN || r.funct == POTAL_FUNCT_MVOUT || r.funct == POTAL_FUNCT_LOOP_WS ||
        r.funct == POTAL_FUNCT_LDB_ONLY)
        p->state.pending = 1;
    if (!p->sink.cmd)
        result = physical(&r, &raw);
    else if (r.funct == POTAL_FUNCT_COUNTER)
        result = p->counter ? p->counter(p->sink.ctx, &r, &raw) : POTAL_ERR_UNSUPPORTED;
    else if (potal_protocol_full64(r.funct))
        result = p->sink.queue ? p->sink.queue(p->sink.ctx, &r, &raw) : POTAL_ERR_UNSUPPORTED;
    else {
        result = p->sink.cmd(p->sink.ctx, &r);
        if (result >= 0)
            raw = (uint64_t)result;
    }
    response->kind = c->response_kind;
    response->accepted = 1;
    response->execution_status = result < 0 ? result : 0;
    response->value = c->response_kind == NPU_RESPONSE_NONE ? 0 : raw;
    int completion = r.funct == POTAL_FUNCT_FENCE || r.funct == POTAL_FUNCT_SCALE_RELEASE;
    if (completion && (result != POTAL_OK || raw != 0)) {
        p->registry->busy = 1;
        p->registry->quarantined = 1;
        return NPU_ERROR_COMPLETION;
    }
    if (result < 0 ||
        (result > 0 && (potal_protocol_full64(r.funct) || c->response_kind == NPU_RESPONSE_NONE)))
        return NPU_ERROR_EXECUTION;
    if (completion)
        p->state.pending = 0;
    response->completed = !p->state.pending;
    if (response->completed)
        return potal_protocol_release_buffers(p->registry, &p->state);
    p->registry->busy = 1;
    return NPU_OK;
}
static npu_status_t receive_issue(void *context, const npu_command_t *c, npu_response_t *response) {
    potal_protocol_receiver *p = context;
    npu_status_t status = receive_execute(context, c, response);
    if (status != NPU_OK) {
        p->registry->quarantined = 1;
        p->registry->busy = 1;
    }
    return status;
}
static npu_status_t receive_drain(void *context) {
    potal_protocol_receiver *p = context;
    npu_command_t c;
    npu_response_t response;
    memset(&c, 0, sizeof(c));
    memset(&response, 0, sizeof(response));
    c.opcode = 0x7b;
    c.funct7 = POTAL_FUNCT_FENCE;
    c.xd = c.xs1 = c.xs2 = 1;
    c.response_kind = NPU_RESPONSE_STATUS;
    return receive_issue(p, &c, &response);
}
npu_status_t potal_protocol_receiver_init(potal_protocol_receiver *p, uint32_t id, npu_registry_t *registry,
                                          uint64_t caps, const potal_paired_sink *sink,
                                          potal_observation_counter_fn counter) {
    if (!p || !registry || (sink && !sink->cmd))
        return NPU_ERROR_ARGUMENT;
    if (caps & ~(POTAL_PROTOCOL_CAP_QUEUE | POTAL_PROTOCOL_CAP_RESIDENT | POTAL_PROTOCOL_CAP_STREAM))
        return NPU_ERROR_UNSUPPORTED;
    memset(p, 0, sizeof(*p));
    p->registry = registry;
    if (sink)
        p->sink = *sink;
    p->counter = counter;
    npu_config_t config = npu_protocol_build_config();
    config.capabilities = caps;
    npu_consumer_t consumer = {p, receive_issue, receive_drain};
    return npu_endpoint_init(&p->endpoint, id, &config, consumer);
}
