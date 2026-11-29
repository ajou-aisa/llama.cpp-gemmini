#include "npu_protocol.h"
#include <string.h>

static npu_status_t state(uint8_t active, uint8_t quarantined) {
    if (quarantined) return NPU_ERROR_QUARANTINED;
    return active ? NPU_OK : NPU_ERROR_ARGUMENT;
}
npu_status_t npu_endpoint_init(npu_endpoint_t *e, uint32_t device_id,
                               const npu_config_t *config, npu_consumer_t consumer) {
    npu_status_t status;
    if (!e || !consumer.issue || !consumer.drain) return NPU_ERROR_ARGUMENT;
    status = npu_config_validate(config);
    if (status != NPU_OK) return status;
    memset(e, 0, sizeof(*e));
    e->config = *config; e->device_id = device_id; e->consumer = consumer;
    return NPU_OK;
}

static void dispatch(npu_endpoint_t *e, const npu_message_t *m, npu_reply_t *r) {
    const int command = m->kind == NPU_MESSAGE_COMMAND;
    const npu_identity_t *id = command ? &m->body.command.id : &m->body.control.id;
    const uint8_t operation = command ? 0 : m->body.control.operation;
    r->id = *id;
    r->response.kind = command ? m->body.command.response_kind : NPU_RESPONSE_NONE;
    if (id->device_id != e->device_id) { r->status = NPU_ERROR_CORRELATION; return; }
    if (e->quarantined) { r->status = NPU_ERROR_QUARANTINED; return; }
    if (operation == NPU_CONTROL_OPEN) {
        if (e->active) { r->status = NPU_ERROR_BUSY; return; }
        if (id->session_id <= e->last_session_id || id->order_id != 1 ||
            id->command_id != 1) { r->status = NPU_ERROR_CORRELATION; return; }
        r->status = npu_config_compare(&e->config, &m->body.control.config,
                                       &r->mismatch_fields);
        if (r->status != NPU_OK) return;
        e->active = 1; e->session_id = id->session_id;
        e->last_session_id = id->session_id; e->issuer_id = id->issuer_id;
        e->next_order = 2; e->last_command_id = 1;
        r->response.accepted = 1;
        return;
    }
    if (!e->active || id->session_id != e->session_id || id->issuer_id != e->issuer_id ||
        id->order_id != e->next_order || id->command_id <= e->last_command_id ||
        id->order_id == UINT64_MAX || id->command_id == UINT64_MAX) {
        r->status = NPU_ERROR_CORRELATION; return;
    }
    /* Consume identity before the side effect: even a lost/failed reply cannot
     * cause duplicate execution if someone resubmits the old bytes. */
    ++e->next_order; e->last_command_id = id->command_id;
    if (command) {
        const npu_command_t *c = &m->body.command;
        if (c->architecture != e->config.architecture ||
            c->isa_revision != e->config.isa_revision) {
            r->status = NPU_ERROR_CONFIG; return;
        }
        e->outstanding = 1;
        r->status = e->consumer.issue(e->consumer.context, c, &r->response);
        if (r->status == NPU_OK &&
            (r->response.kind != c->response_kind || !r->response.accepted ||
             r->response.accepted > 1 || r->response.completed > 1 ||
             (r->response.kind == NPU_RESPONSE_NONE && r->response.value)))
            r->status = NPU_ERROR_PROTOCOL;
        if (r->status == NPU_OK && r->response.completed) e->outstanding = 0;
    } else if (operation == NPU_CONTROL_DRAIN) {
        r->status = e->consumer.drain(e->consumer.context);
        if (r->status == NPU_OK) {
            e->outstanding = 0; r->response.accepted = 1; r->response.completed = 1;
        }
    } else {
        if (e->outstanding) { r->status = NPU_ERROR_BUSY; return; }
        e->active = 0; r->response.accepted = 1; r->response.completed = 1;
    }
    if (r->status != NPU_OK) {
        e->quarantined = 1;
        /* Never advertise completion after a failing consumer call. */
        r->response.completed = 0;
    }
}

npu_status_t npu_endpoint_exchange(void *context, const uint8_t *request,
                                  size_t request_size, uint8_t *reply,
                                  size_t capacity, size_t *reply_size) {
    npu_endpoint_t *e = (npu_endpoint_t *)context;
    npu_message_t m, result;
    npu_status_t status;
    if (!e || !reply || !reply_size) return NPU_ERROR_ARGUMENT;
    /* A reply must fit before any command is allowed to execute. */
    if (capacity < 76) return NPU_ERROR_BOUNDS;
    status = npu_decode(request, request_size, &m);
    if (status != NPU_OK) return status;
    if (m.kind != NPU_MESSAGE_COMMAND && m.kind != NPU_MESSAGE_CONTROL)
        return NPU_ERROR_PROTOCOL;
    memset(&result, 0, sizeof(result)); result.kind = NPU_MESSAGE_REPLY;
    dispatch(e, &m, &result.body.reply);
    status = npu_encode(&result, reply, capacity, reply_size);
    if (status != NPU_OK) e->quarantined = 1;
    return status;
}
npu_transport_t npu_loopback_transport(npu_endpoint_t *endpoint) {
    npu_transport_t t;
    t.context = endpoint; t.exchange = npu_endpoint_exchange;
    return t;
}
npu_status_t npu_device_init(npu_device_t *d, uint32_t device_id,
                             const npu_config_t *config, npu_transport_t transport,
                             npu_registry_t *registry) {
    npu_status_t status;
    if (!d || !transport.exchange) return NPU_ERROR_ARGUMENT;
    status = npu_config_validate(config);
    if (status != NPU_OK) return status;
    if (registry && (registry->busy || registry->quarantined)) return NPU_ERROR_BUSY;
    memset(d, 0, sizeof(*d));
    d->config = *config; d->device_id = device_id;
    d->transport = transport; d->registry = registry;
    return NPU_OK;
}
static void quarantine(npu_device_t *d) {
    d->quarantined = 1;
    if (d->registry) { d->registry->quarantined = 1; d->registry->busy = 1; }
}
static void complete(npu_device_t *d) {
    size_t i;
    d->outstanding = 0;
    if (d->registry) {
        d->registry->busy = 0;
        for (i = 0; i < NPU_BUFFER_MAX; ++i)
            if (d->registry->buffers[i].used) d->registry->buffers[i].visible = 1;
    }
}
static npu_identity_t identity(npu_device_t *d) {
    npu_identity_t id;
    id.session_id = d->session_id; id.command_id = d->next_command_id;
    id.order_id = d->next_order; id.device_id = d->device_id; id.issuer_id = d->issuer_id;
    return id;
}
static npu_status_t exchange(npu_device_t *d, const npu_message_t *m, npu_reply_t *reply) {
    uint8_t request[NPU_FRAME_MAX], response[NPU_FRAME_MAX];
    size_t request_size, response_size = 0;
    npu_message_t decoded;
    const npu_identity_t *id = m->kind == NPU_MESSAGE_COMMAND ?
        &m->body.command.id : &m->body.control.id;
    const uint8_t kind = m->kind == NPU_MESSAGE_COMMAND ?
        m->body.command.response_kind : NPU_RESPONSE_NONE;
    npu_status_t status;
    if (d->next_order == UINT64_MAX || d->next_command_id == UINT64_MAX)
        return NPU_ERROR_CAPACITY;
    status = npu_encode(m, request, sizeof(request), &request_size);
    if (status != NPU_OK) return status; /* Pure rejection: no effects. */
    ++d->next_order; ++d->next_command_id;
    if (m->kind == NPU_MESSAGE_COMMAND) {
        d->outstanding = 1;
        if (d->registry) d->registry->busy = 1;
    }
    status = d->transport.exchange(d->transport.context, request, request_size,
                                   response, sizeof(response), &response_size);
    if (status != NPU_OK) { quarantine(d); return status; }
    status = npu_decode(response, response_size, &decoded);
    if (status == NPU_OK && decoded.kind != NPU_MESSAGE_REPLY) status = NPU_ERROR_PROTOCOL;
    if (status == NPU_OK) status = npu_reply_validate(id, kind, &decoded.body.reply);
    if (status != NPU_OK) { quarantine(d); return status; }
    *reply = decoded.body.reply;
    if (reply->status != NPU_OK) {
        /* A decoded OPEN rejection has no device execution effect. */
        if (m->kind != NPU_MESSAGE_CONTROL || m->body.control.operation != NPU_CONTROL_OPEN)
            quarantine(d);
        return reply->status;
    }
    if (reply->response.completed) complete(d);
    return NPU_OK;
}
static npu_status_t control(npu_device_t *d, uint8_t operation, npu_reply_t *reply) {
    npu_message_t m;
    memset(&m, 0, sizeof(m)); m.kind = NPU_MESSAGE_CONTROL;
    m.body.control.id = identity(d); m.body.control.operation = operation;
    if (operation == NPU_CONTROL_OPEN) m.body.control.config = d->config;
    return exchange(d, &m, reply);
}
npu_status_t npu_session_open(npu_device_t *d, uint64_t session_id,
                              uint32_t issuer_id, uint64_t *mismatch_fields) {
    npu_reply_t reply;
    npu_status_t status;
    if (!d || !session_id) return NPU_ERROR_ARGUMENT;
    if (mismatch_fields) *mismatch_fields = 0;
    if (d->quarantined) return NPU_ERROR_QUARANTINED;
    if (d->active) return NPU_ERROR_BUSY;
    if (session_id <= d->last_session_id) return NPU_ERROR_CORRELATION;
    d->session_id = session_id; d->issuer_id = issuer_id;
    d->next_order = 1; d->next_command_id = 1;
    memset(&reply, 0, sizeof(reply));
    status = control(d, NPU_CONTROL_OPEN, &reply);
    if (mismatch_fields) *mismatch_fields = reply.mismatch_fields;
    if (status == NPU_OK) { d->active = 1; d->last_session_id = session_id; }
    return status;
}
npu_status_t npu_session_issue(npu_device_t *d, npu_command_t *command, npu_reply_t *reply) {
    npu_message_t m;
    npu_status_t status;
    if (!d || !command || !reply) return NPU_ERROR_ARGUMENT;
    memset(reply, 0, sizeof(*reply));
    status = state(d->active, d->quarantined);
    if (status != NPU_OK) return status;
    if (command->architecture != d->config.architecture ||
        command->isa_revision != d->config.isa_revision) return NPU_ERROR_CONFIG;
    command->id = identity(d);
    memset(&m, 0, sizeof(m)); m.kind = NPU_MESSAGE_COMMAND; m.body.command = *command;
    return exchange(d, &m, reply);
}
npu_status_t npu_session_drain(npu_device_t *d) {
    npu_reply_t reply;
    npu_status_t status;
    if (!d) return NPU_ERROR_ARGUMENT;
    status = state(d->active, d->quarantined);
    return status == NPU_OK ? control(d, NPU_CONTROL_DRAIN, &reply) : status;
}
npu_status_t npu_session_close(npu_device_t *d) {
    npu_reply_t reply;
    npu_status_t status;
    size_t i;
    if (!d) return NPU_ERROR_ARGUMENT;
    status = state(d->active, d->quarantined);
    if (status != NPU_OK) return status;
    if (d->outstanding) return NPU_ERROR_BUSY;
    if (d->registry) {
        for (i = 0; i < NPU_BUFFER_MAX; ++i)
            if (d->registry->buffers[i].used && d->registry->buffers[i].pins)
                return NPU_ERROR_BUSY;
    }
    status = control(d, NPU_CONTROL_CLOSE, &reply);
    if (status == NPU_OK) d->active = 0;
    return status;
}
