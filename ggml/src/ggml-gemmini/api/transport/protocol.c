#include "protocol-internal.h"
#include "gemmini_isa.h"
#include <string.h>

gemmini_status_t gemmini_protocol_status(npu_status_t status) {
    switch (status) {
    case NPU_OK:
        return GEMMINI_OK;
    case NPU_ERROR_ARGUMENT:
    case NPU_ERROR_BOUNDS:
    case NPU_ERROR_PERMISSION:
    case NPU_ERROR_NOT_FOUND:
        return GEMMINI_ERR_INVALID_ARGUMENT;
    case NPU_ERROR_CAPACITY:
        return GEMMINI_ERR_CAPACITY;
    case NPU_ERROR_UNSUPPORTED:
        return GEMMINI_ERR_UNSUPPORTED;
    default:
        return GEMMINI_ERR_TRANSPORT;
    }
}

static npu_status_t receive_issue(void *context, const npu_command_t *request, npu_response_t *response) {
    gemmini_protocol_receiver_t *receiver = context;
    gemmini_command_t command;
    uint64_t value = 0;
    gemmini_status_t status;
    npu_status_t mapped;
    if (request->opcode != GEMMINI_OPCODE || request->architecture != NPU_PROTOCOL_ARCH_GEMMINI ||
        !gemmini_funct_is_supported(request->funct7) ||
        request->xd != gemmini_funct_has_response(request->funct7) || request->xs1 != 1 ||
        request->xs2 != 1 ||
        request->response_kind != (request->xd ? NPU_RESPONSE_VALUE64 : NPU_RESPONSE_NONE))
        return NPU_ERROR_UNSUPPORTED;
    command.funct = request->funct7;
    command.xd = request->xd;
    command.xs1 = request->xs1;
    command.xs2 = request->xs2;
    command.rs1 = request->rs1;
    command.rs2 = request->rs2;
    mapped = gemmini_protocol_relocate(&receiver->addresses, receiver->registry, &command, 0);
    if (mapped != NPU_OK)
        return mapped;
    receiver->registry->busy = 1;
    status = gemmini_issue(receiver->transport, &command, request->xd ? &value : NULL);
    response->kind = request->response_kind;
    response->execution_status = status;
    if (status != GEMMINI_OK) {
        receiver->registry->quarantined = 1;
        return NPU_ERROR_EXECUTION;
    }
    response->accepted = 1;
    response->value = value;
    return NPU_OK;
}

static npu_status_t receive_drain(void *context) {
    gemmini_protocol_receiver_t *receiver = context;
    size_t i;
    const gemmini_status_t status = gemmini_drain(receiver->transport);
    if (status != GEMMINI_OK) {
        receiver->registry->quarantined = 1;
        return NPU_ERROR_COMPLETION;
    }
    receiver->registry->busy = 0;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if (receiver->registry->buffers[i].used)
            receiver->registry->buffers[i].visible = 1;
    return NPU_OK;
}

static gemmini_status_t issue(void *context, const gemmini_command_t *original, uint64_t *response) {
    gemmini_protocol_t *p = context;
    gemmini_command_t command = *original;
    npu_command_t request;
    npu_reply_t reply;
    npu_status_t status;
    gemmini_status_t prepared;
    if (p->failed)
        return GEMMINI_ERR_TRANSPORT;
    if (original->funct > 127 || original->xd > 1 || original->xs1 != 1 || original->xs2 != 1 ||
        original->xd != gemmini_funct_has_response(original->funct))
        return GEMMINI_ERR_INVALID_ARGUMENT;
    prepared = gemmini_protocol_prepare(p);
    if (prepared != GEMMINI_OK)
        return prepared;
    status = gemmini_protocol_relocate(&p->addresses, &p->source, &command, 1);
    if (status != NPU_OK) {
        p->failed = 1;
        return gemmini_protocol_status(status);
    }
    memset(&request, 0, sizeof(request));
    memset(&reply, 0, sizeof(reply));
    request.architecture = NPU_PROTOCOL_ARCH_GEMMINI;
    request.isa_revision = 1;
    request.opcode = GEMMINI_OPCODE;
    request.funct7 = (uint8_t)command.funct;
    request.xd = command.xd;
    request.xs1 = command.xs1;
    request.xs2 = command.xs2;
    request.rs1 = command.rs1;
    request.rs2 = command.rs2;
    request.response_kind = command.xd ? NPU_RESPONSE_VALUE64 : NPU_RESPONSE_NONE;
    request.has_trace = p->trace_captured || p->trace_id != 0;
    request.trace_id = p->trace_id;
    status = npu_session_issue(&p->device, &request, &reply);
    if (status != NPU_OK) {
        p->failed = 1;
        if (status == NPU_ERROR_EXECUTION && reply.response.execution_status < 0)
            return (gemmini_status_t)reply.response.execution_status;
        return gemmini_protocol_status(status);
    }
    if (response)
        *response = reply.response.value;
    return GEMMINI_OK;
}

static gemmini_status_t drain(void *context) {
    gemmini_protocol_t *p = context;
    const npu_status_t status = npu_session_drain(&p->device);
    gemmini_status_t result;
    if (status != NPU_OK) {
        p->failed = 1;
        return gemmini_protocol_status(status);
    }
    result = gemmini_protocol_complete(p);
    if (result != GEMMINI_OK)
        p->failed = 1;
    return result;
}

gemmini_status_t gemmini_protocol_init(gemmini_protocol_t *p, const gemmini_hw_config_t *hardware,
                                       const gemmini_transport_t *consumer) {
    npu_config_t config;
    npu_consumer_t receiver;
    npu_status_t status;
    uint64_t mismatch;
    if (!p || !consumer || !consumer->issue || !consumer->drain ||
        gemmini_hw_config_check(hardware) != GEMMINI_OK)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    memset(p, 0, sizeof(*p));
    memset(&config, 0, sizeof(config));
    config.architecture = NPU_PROTOCOL_ARCH_GEMMINI;
    config.isa_revision = 1;
    config.input_bits = config.weight_bits = (uint16_t)hardware->input_bits;
    config.accumulator_bits = config.output_bits = (uint16_t)(hardware->acc_bytes * 8);
    config.dimension = hardware->dim;
    config.spad_banks = hardware->spad_banks;
    config.spad_rows = hardware->spad_bank_rows;
    config.spad_total_rows = hardware->spad_banks * hardware->spad_bank_rows;
    config.acc_banks = hardware->acc_banks;
    config.acc_rows = hardware->acc_rows / hardware->acc_banks;
    config.acc_total_rows = hardware->acc_rows;
    config.dma_max_bytes = hardware->dma_max_bytes;
    npu_registry_init(&p->source);
    npu_registry_init(&p->target);
    p->addresses.config = p->receiver.addresses.config = *hardware;
    p->receiver.transport = consumer;
    p->receiver.registry = &p->target;
    receiver.context = &p->receiver;
    receiver.issue = receive_issue;
    receiver.drain = receive_drain;
    status = npu_endpoint_init(&p->endpoint, 0, &config, receiver);
    if (status == NPU_OK)
        status = npu_device_init(&p->device, 0, &config, npu_loopback_transport(&p->endpoint), &p->source);
    if (status == NPU_OK)
        status = npu_session_open(&p->device, 1, 0, &mismatch);
    if (status != NPU_OK)
        return gemmini_protocol_status(status);
    p->transport.context = p;
    p->transport.issue = issue;
    p->transport.drain = drain;
    return GEMMINI_OK;
}

gemmini_status_t gemmini_protocol_close(gemmini_protocol_t *p) {
    if (!p)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    return gemmini_protocol_status(npu_session_close(&p->device));
}
