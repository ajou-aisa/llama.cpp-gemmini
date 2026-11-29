#include "npu_protocol.h"
#include <string.h>

enum { HEADER_SIZE = 16, COMMAND_SIZE = 96, CONTROL_SIZE = 113, REPLY_SIZE = 76 };

static void put(uint8_t **p, uint64_t v, unsigned n) {
    unsigned i;
    for (i = 0; i < n; ++i) { *(*p)++ = (uint8_t)v; v >>= 8; }
}
static uint64_t get(const uint8_t **p, unsigned n) {
    uint64_t v = 0;
    unsigned i;
    for (i = 0; i < n; ++i) v |= (uint64_t)*(*p)++ << (8 * i);
    return v;
}
static uint32_t crc(const uint8_t *p, size_t n) {
    uint32_t value = UINT32_MAX;
    size_t i;
    unsigned j;
    for (i = 0; i < n; ++i) {
        if (i >= 12 && i < 16) continue;
        value ^= p[i];
        for (j = 0; j < 8; ++j)
            value = (value >> 1) ^ (UINT32_C(0xedb88320) & (0u - (value & 1u)));
    }
    return ~value;
}
static size_t frame_size(uint8_t kind) {
    switch (kind) {
        case NPU_MESSAGE_COMMAND: return COMMAND_SIZE;
        case NPU_MESSAGE_CONTROL: return CONTROL_SIZE;
        case NPU_MESSAGE_REPLY: return REPLY_SIZE;
        default: return 0;
    }
}
static void put_id(uint8_t **p, const npu_identity_t *id) {
    put(p, id->session_id, 8); put(p, id->command_id, 8); put(p, id->order_id, 8);
    put(p, id->device_id, 4); put(p, id->issuer_id, 4);
}
static void get_id(const uint8_t **p, npu_identity_t *id) {
    id->session_id = get(p, 8); id->command_id = get(p, 8); id->order_id = get(p, 8);
    id->device_id = (uint32_t)get(p, 4); id->issuer_id = (uint32_t)get(p, 4);
}
#define CONFIG_16(X) X(architecture) X(isa_revision) X(input_bits) X(weight_bits) \
    X(accumulator_bits) X(output_bits)
#define CONFIG_32(X) X(dimension) X(spad_banks) X(spad_rows) X(spad_total_rows) \
    X(acc_banks) X(acc_rows) X(acc_total_rows) X(dma_max_bytes) X(packing_abi) \
    X(index_capacity) X(scale_capacity)
static void put_config(uint8_t **p, const npu_config_t *c) {
#define P16(x) put(p, c->x, 2);
#define P32(x) put(p, c->x, 4);
    CONFIG_16(P16) CONFIG_32(P32)
#undef P16
#undef P32
    put(p, c->capabilities, 8);
}
static void get_config(const uint8_t **p, npu_config_t *c) {
#define G16(x) c->x = (uint16_t)get(p, 2);
#define G32(x) c->x = (uint32_t)get(p, 4);
    CONFIG_16(G16) CONFIG_32(G32)
#undef G16
#undef G32
    c->capabilities = get(p, 8);
}
static int valid_id(const npu_identity_t *id) {
    return id->session_id && id->command_id && id->order_id;
}
static npu_status_t valid_message(const npu_message_t *m) {
    if (m->kind == NPU_MESSAGE_COMMAND) {
        const npu_command_t *c = &m->body.command;
        if (!valid_id(&c->id) || !c->architecture || !c->isa_revision ||
            c->opcode > 127 || c->funct7 > 127 ||
            c->xd > 1 || c->xs1 > 1 || c->xs2 > 1 ||
            c->has_trace > 1 || c->has_cpu_context > 1 ||
            c->response_kind > NPU_RESPONSE_VALUE64 ||
            c->xd != (c->response_kind != NPU_RESPONSE_NONE) ||
            (!c->has_trace && c->trace_id) ||
            (!c->has_cpu_context && (c->cpu_hart_id || c->cpu_instruction)))
            return NPU_ERROR_PROTOCOL;
    } else if (m->kind == NPU_MESSAGE_CONTROL) {
        const npu_control_t *c = &m->body.control;
        if (!valid_id(&c->id) || c->operation < NPU_CONTROL_OPEN ||
            c->operation > NPU_CONTROL_DRAIN) return NPU_ERROR_PROTOCOL;
        /* Invalid OPEN config must reach handshake so the peer can report
         * individual mismatch fields without invoking any consumer effect. */
        if (c->operation != NPU_CONTROL_OPEN) {
            uint8_t bytes[64], *p = bytes;
            size_t i;
            put_config(&p, &c->config);
            for (i = 0; i < sizeof(bytes); ++i)
                if (bytes[i]) return NPU_ERROR_PROTOCOL;
        }
    } else if (m->kind == NPU_MESSAGE_REPLY) {
        const npu_reply_t *r = &m->body.reply;
        if (!valid_id(&r->id) || (unsigned)r->status > NPU_ERROR_NOT_FOUND ||
            r->response.execution_status > 0 ||
            (r->status == NPU_OK && r->response.execution_status) ||
            r->response.kind > NPU_RESPONSE_VALUE64 ||
            r->response.accepted > 1 || r->response.completed > 1 ||
            (r->response.completed && (!r->response.accepted || r->status != NPU_OK)) ||
            (r->response.kind == NPU_RESPONSE_NONE && r->response.value) ||
            (r->mismatch_fields >> NPU_CONFIG_FIELD_COUNT) ||
            (r->mismatch_fields && r->status != NPU_ERROR_CONFIG))
            return NPU_ERROR_PROTOCOL;
    } else return NPU_ERROR_PROTOCOL;
    return NPU_OK;
}

npu_status_t npu_encode(const npu_message_t *m, uint8_t *bytes,
                        size_t capacity, size_t *size) {
    uint8_t *p;
    size_t n;
    npu_status_t status;
    if (!m || !bytes || !size) return NPU_ERROR_ARGUMENT;
    status = valid_message(m);
    if (status != NPU_OK) return status;
    n = frame_size(m->kind);
    if (capacity < n) return NPU_ERROR_BOUNDS;
    p = bytes;
    put(&p, UINT32_C(0x5055504e), 4); /* literal wire bytes "NPUP" */
    put(&p, NPU_PROTOCOL_VERSION, 2);
    put(&p, m->kind, 1); put(&p, 0, 1); put(&p, n, 4); put(&p, 0, 4);
    if (m->kind == NPU_MESSAGE_COMMAND) {
        const npu_command_t *c = &m->body.command;
        put_id(&p, &c->id);
        put(&p, c->architecture, 2); put(&p, c->isa_revision, 2);
        put(&p, c->opcode, 1); put(&p, c->funct7, 1); put(&p, c->xd, 1);
        put(&p, c->xs1, 1); put(&p, c->xs2, 1); put(&p, c->response_kind, 1);
        put(&p, c->has_trace, 1); put(&p, c->has_cpu_context, 1);
        put(&p, c->rs1, 8); put(&p, c->rs2, 8); put(&p, c->trace_id, 8);
        put(&p, c->cpu_hart_id, 8); put(&p, c->cpu_instruction, 4);
    } else if (m->kind == NPU_MESSAGE_CONTROL) {
        put_id(&p, &m->body.control.id);
        put(&p, m->body.control.operation, 1); put_config(&p, &m->body.control.config);
    } else {
        const npu_reply_t *r = &m->body.reply;
        put_id(&p, &r->id); put(&p, r->status, 4);
        put(&p, r->response.kind, 1); put(&p, r->response.accepted, 1);
        put(&p, r->response.completed, 1); put(&p, 0, 1);
        put(&p, (uint32_t)r->response.execution_status, 4);
        put(&p, r->response.value, 8); put(&p, r->mismatch_fields, 8);
    }
    p = bytes + 12; put(&p, crc(bytes, n), 4);
    *size = n;
    return NPU_OK;
}

npu_status_t npu_decode(const uint8_t *bytes, size_t size, npu_message_t *message) {
    const uint8_t *p = bytes;
    npu_message_t m;
    uint64_t version, kind, reserved, declared, checksum;
    npu_status_t status;
    if (!bytes || !message) return NPU_ERROR_ARGUMENT;
    if (size < HEADER_SIZE || size > NPU_FRAME_MAX) return NPU_ERROR_PROTOCOL;
    if (get(&p, 4) != UINT32_C(0x5055504e)) return NPU_ERROR_PROTOCOL;
    version = get(&p, 2); kind = get(&p, 1); reserved = get(&p, 1);
    declared = get(&p, 4); checksum = get(&p, 4);
    if (version != NPU_PROTOCOL_VERSION) return NPU_ERROR_VERSION;
    if (reserved || size != declared || size != frame_size((uint8_t)kind) ||
        checksum != crc(bytes, size)) return NPU_ERROR_PROTOCOL;
    memset(&m, 0, sizeof(m));
    m.kind = (uint8_t)kind;
    if (m.kind == NPU_MESSAGE_COMMAND) {
        npu_command_t *c = &m.body.command;
        get_id(&p, &c->id);
        c->architecture = (uint16_t)get(&p, 2); c->isa_revision = (uint16_t)get(&p, 2);
        c->opcode = (uint8_t)get(&p, 1); c->funct7 = (uint8_t)get(&p, 1);
        c->xd = (uint8_t)get(&p, 1); c->xs1 = (uint8_t)get(&p, 1);
        c->xs2 = (uint8_t)get(&p, 1); c->response_kind = (uint8_t)get(&p, 1);
        c->has_trace = (uint8_t)get(&p, 1); c->has_cpu_context = (uint8_t)get(&p, 1);
        c->rs1 = get(&p, 8); c->rs2 = get(&p, 8); c->trace_id = get(&p, 8);
        c->cpu_hart_id = get(&p, 8); c->cpu_instruction = (uint32_t)get(&p, 4);
    } else if (m.kind == NPU_MESSAGE_CONTROL) {
        get_id(&p, &m.body.control.id);
        m.body.control.operation = (uint8_t)get(&p, 1);
        get_config(&p, &m.body.control.config);
    } else {
        npu_reply_t *r = &m.body.reply;
        get_id(&p, &r->id); r->status = (npu_status_t)get(&p, 4);
        r->response.kind = (uint8_t)get(&p, 1);
        r->response.accepted = (uint8_t)get(&p, 1);
        r->response.completed = (uint8_t)get(&p, 1);
        if (get(&p, 1)) return NPU_ERROR_PROTOCOL;
        {
            uint32_t bits = (uint32_t)get(&p, 4);
            r->response.execution_status = bits <= INT32_MAX ? (int32_t)bits :
                -1 - (int32_t)(UINT32_MAX - bits);
        }
        r->response.value = get(&p, 8); r->mismatch_fields = get(&p, 8);
    }
    status = valid_message(&m);
    if (status == NPU_OK) *message = m;
    return status;
}

npu_status_t npu_reply_validate(const npu_identity_t *id, uint8_t kind,
                                const npu_reply_t *r) {
    npu_message_t m;
    if (!id || !r || kind > NPU_RESPONSE_VALUE64) return NPU_ERROR_ARGUMENT;
    memset(&m, 0, sizeof(m)); m.kind = NPU_MESSAGE_REPLY; m.body.reply = *r;
    if (valid_message(&m) != NPU_OK) return NPU_ERROR_PROTOCOL;
    if (id->session_id != r->id.session_id || id->command_id != r->id.command_id ||
        id->order_id != r->id.order_id || id->device_id != r->id.device_id ||
        id->issuer_id != r->id.issuer_id) return NPU_ERROR_CORRELATION;
    if (r->response.kind != kind || (r->status == NPU_OK && !r->response.accepted))
        return NPU_ERROR_PROTOCOL;
    return NPU_OK;
}
