#include "test.h"

typedef struct model {
    unsigned issues, drains;
    npu_command_t last;
    uint64_t raw;
    npu_status_t issue_error, drain_error;
    int32_t execution_status;
    npu_registry_t *backing;
} model_t;
static npu_status_t issue(void *context, const npu_command_t *c, npu_response_t *r) {
    model_t *m = (model_t *)context;
    ++m->issues; m->last = *c;
    r->kind = c->response_kind;
    r->accepted = 1;
    r->value = c->response_kind == NPU_RESPONSE_NONE ? 0 : m->raw;
    r->execution_status = m->execution_status;
    if (c->funct7 == 1 && m->backing) {
        void *host = NULL;
        npu_status_t status = npu_buffer_resolve(m->backing, c->rs1,
                                                sizeof(uint32_t), NPU_BUFFER_WRITE, &host);
        if (status != NPU_OK) return status;
        *(uint32_t *)host = (uint32_t)c->rs2;
    }
    if (c->funct7 == 25 && m->issue_error == NPU_OK && m->raw == 0) r->completed = 1;
    return m->issue_error;
}
static npu_status_t drain(void *context) {
    model_t *m = (model_t *)context;
    ++m->drains;
    return m->drain_error;
}
typedef struct fixture {
    npu_endpoint_t endpoint;
    npu_device_t device;
    npu_registry_t registry;
    model_t model;
} fixture_t;
static void setup(fixture_t *f) {
    npu_config_t c = config();
    npu_consumer_t consumer;
    memset(f, 0, sizeof(*f));
    consumer.context = &f->model; consumer.issue = issue; consumer.drain = drain;
    f->model.raw = UINT64_C(0xfedcba9876543210);
    npu_registry_init(&f->registry);
    OK(npu_endpoint_init(&f->endpoint, 7, &c, consumer));
    OK(npu_device_init(&f->device, 7, &c, npu_loopback_transport(&f->endpoint), &f->registry));
}
static void sessions(void) {
    fixture_t f;
    npu_device_t competitor, bad_config, other_device;
    npu_command_t c = command(NPU_RESPONSE_VALUE64);
    npu_config_t bad = config();
    npu_reply_t reply;
    uint64_t mismatch;
    setup(&f);
    OK(npu_session_open(&f.device, 40, 9, &mismatch)); CHECK(!mismatch);
    CHECK(f.model.issues == 0 && f.model.drains == 0);
    CHECK(npu_session_open(&f.device, 41, 9, NULL) == NPU_ERROR_BUSY);
    OK(npu_device_init(&competitor, 7, &f.device.config,
                       npu_loopback_transport(&f.endpoint), NULL));
    CHECK(npu_session_open(&competitor, 41, 10, NULL) == NPU_ERROR_BUSY);
    CHECK(!competitor.active && !competitor.quarantined);
    OK(npu_session_issue(&f.device, &c, &reply));
    CHECK(c.id.session_id == 40 && c.id.command_id == 2 && c.id.order_id == 2);
    CHECK(c.id.device_id == 7 && c.id.issuer_id == 9);
    CHECK(f.model.last.rs1 == UINT64_C(0xfedcba9876543210));
    CHECK(reply.response.value == UINT64_C(0xfedcba9876543210));
    CHECK(reply.response.accepted && !reply.response.completed);
    CHECK(f.device.outstanding && f.endpoint.outstanding);
    CHECK(npu_session_close(&f.device) == NPU_ERROR_BUSY);
    CHECK(f.model.drains == 0 && f.device.active);
    c = command(NPU_RESPONSE_STATUS);
    f.model.raw = 7; /* Architecture hardware failure remains a raw status. */
    OK(npu_session_issue(&f.device, &c, &reply));
    CHECK(reply.response.value == 7 && !reply.response.execution_status);
    CHECK(!f.device.quarantined);
    OK(npu_session_drain(&f.device));
    CHECK(f.model.drains == 1 && !f.device.outstanding && !f.endpoint.outstanding);
    OK(npu_session_close(&f.device)); CHECK(!f.device.active && !f.endpoint.active);
    CHECK(f.model.drains == 1); /* CLOSE does not sneak in another fence. */
    CHECK(npu_session_open(&f.device, 40, 9, NULL) == NPU_ERROR_CORRELATION);
    OK(npu_session_open(&competitor, 41, 10, NULL));
    OK(npu_session_close(&competitor));
    bad.dimension = 32; bad.weight_bits = 8;
    OK(npu_device_init(&bad_config, 7, &bad, npu_loopback_transport(&f.endpoint), NULL));
    CHECK(npu_session_open(&bad_config, 42, 9, &mismatch) == NPU_ERROR_CONFIG);
    CHECK(mismatch == ((UINT64_C(1) << NPU_CONFIG_DIMENSION) |
                       (UINT64_C(1) << NPU_CONFIG_WEIGHT_BITS)));
    CHECK(!bad_config.active && !f.endpoint.active && f.model.issues == 2);
    OK(npu_device_init(&other_device, 8, &f.device.config,
                       npu_loopback_transport(&f.endpoint), NULL));
    CHECK(npu_session_open(&other_device, 42, 9, NULL) == NPU_ERROR_CORRELATION);
    CHECK(!f.endpoint.active);
}
static void buffers(void) {
    npu_registry_t r, peer;
    uint8_t backing[64], receiver[64], other[64];
    uint64_t wire;
    void *host = NULL;
    npu_registry_init(&r); npu_registry_init(&peer);
    OK(npu_buffer_register(&r, 1, backing, 64, 0x10000,
                            NPU_BUFFER_READ | NPU_BUFFER_WRITE, NPU_ADDRESS_HOST));
    CHECK(npu_buffer_register(&r, 1, other, 8, 0x20000, 1, 1) == NPU_ERROR_ARGUMENT);
    CHECK(npu_buffer_register(&r, 2, other, 8, 0x10008, 1, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_register(&r, 2, backing + 8, 8, 0x20000, 1, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_register(&r, 2, other, 8, UINT64_MAX - 7, 1, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_register(&r, 2, (void *)(uintptr_t)(UINTPTR_MAX - 3), 8,
                              0x20000, 1, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_register(&r, 2, NULL, 8, 0x20000, 1, 1) == NPU_ERROR_ARGUMENT);
    CHECK(npu_buffer_acquire(&r, 1, NPU_BUFFER_READ) == NPU_ERROR_BUSY);
    OK(npu_buffer_view(&r, 2, 1, 8, 32, NPU_BUFFER_READ));
    OK(npu_buffer_view(&r, 3, 1, 16, 32, NPU_BUFFER_WRITE));
    CHECK(npu_buffer_view(&r, 4, 2, 0, 4, NPU_BUFFER_WRITE) == NPU_ERROR_PERMISSION);
    CHECK(npu_buffer_view(&r, 4, 1, UINT64_MAX, 8, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_view(&r, 4, 1, 63, 2, 1) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_view(&r, 4, 99, 0, 4, 1) == NPU_ERROR_NOT_FOUND);
    OK(npu_buffer_address(&r, 2, 3, 5, NPU_BUFFER_READ, &wire)); CHECK(wire == 0x1000b);
    CHECK(npu_buffer_address(&r, 2, 31, 2, 1, &wire) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_address(&r, 2, 0, 1, 2, &wire) == NPU_ERROR_PERMISSION);
    CHECK(npu_buffer_address(&r, 99, 0, 1, 1, &wire) == NPU_ERROR_NOT_FOUND);
    OK(npu_buffer_resolve(&r, 0x1000b, 5, NPU_BUFFER_READ, &host)); CHECK(host == backing + 11);
    CHECK(npu_buffer_resolve(&r, 0x1003f, 2, 1, &host) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_resolve(&r, UINT64_MAX, 2, 1, &host) == NPU_ERROR_BOUNDS);
    CHECK(npu_buffer_resolve(&r, 0, 1, 1, &host) == NPU_ERROR_NOT_FOUND);
    /* Receiver resolves its own backing, never the source process address. */
    OK(npu_buffer_register(&peer, 1, receiver, 64, 0x10000, 3, NPU_ADDRESS_SIMULATOR));
    OK(npu_buffer_resolve(&peer, 0x1000b, 5, 1, &host)); CHECK(host == receiver + 11);
    OK(npu_buffer_sync_to_device(&r, 1));
    OK(npu_buffer_acquire(&r, 2, NPU_BUFFER_READ));
    CHECK(npu_buffer_unregister(&r, 2) == NPU_ERROR_BUSY);
    CHECK(npu_buffer_unregister(&r, 1) == NPU_ERROR_BUSY);
    OK(npu_buffer_release(&r, 2));
    CHECK(npu_buffer_release(&r, 2) == NPU_ERROR_ARGUMENT);
    CHECK(npu_buffer_sync_to_device(&r, 3) == NPU_ERROR_PERMISSION);
    CHECK(npu_buffer_sync_from_device(&r, 2, &host) == NPU_ERROR_PERMISSION);
    OK(npu_buffer_acquire(&r, 3, NPU_BUFFER_WRITE));
    CHECK(npu_buffer_sync_from_device(&r, 1, &host) == NPU_ERROR_BUSY);
    OK(npu_buffer_release(&r, 3));
    OK(npu_buffer_unregister(&r, 3)); OK(npu_buffer_unregister(&r, 2));
    OK(npu_buffer_unregister(&r, 1));
    CHECK(npu_buffer_unregister(&r, 1) == NPU_ERROR_NOT_FOUND);
    npu_registry_init(&r);
    {
        unsigned i;
        for (i = 0; i < NPU_BUFFER_MAX; ++i)
            OK(npu_buffer_register(&r, i + 1, backing + i, 1, 0x20000 + i * 16, 1, 1));
        CHECK(npu_buffer_register(&r, 100, other, 1, 0x30000, 1, 1) == NPU_ERROR_CAPACITY);
    }
}
static void visibility(void) {
    fixture_t f;
    uint32_t output[4] = {0};
    uint64_t wire;
    void *host = NULL;
    npu_reply_t reply;
    npu_command_t c = command(NPU_RESPONSE_NONE);
    setup(&f); f.model.backing = &f.registry;
    OK(npu_buffer_register(&f.registry, 1, output, sizeof(output), 0x30000, 3, 1));
    OK(npu_buffer_view(&f.registry, 2, 1, 4, 4, NPU_BUFFER_WRITE));
    OK(npu_buffer_sync_to_device(&f.registry, 1));
    OK(npu_buffer_acquire(&f.registry, 2, NPU_BUFFER_WRITE));
    OK(npu_session_open(&f.device, 1, 1, NULL));
    CHECK(npu_session_close(&f.device) == NPU_ERROR_BUSY);
    OK(npu_buffer_address(&f.registry, 2, 0, 4, NPU_BUFFER_WRITE, &wire));
    c.funct7 = 1; c.rs1 = wire; c.rs2 = 0x12345678;
    OK(npu_session_issue(&f.device, &c, &reply));
    CHECK(output[1] == UINT32_C(0x12345678)); /* Model has written, CPU API still gated. */
    CHECK(npu_buffer_sync_from_device(&f.registry, 1, &host) == NPU_ERROR_BUSY);
    CHECK(npu_buffer_sync_from_device(&f.registry, 2, &host) == NPU_ERROR_BUSY);
    CHECK(npu_buffer_release(&f.registry, 2) == NPU_ERROR_BUSY);
    CHECK(npu_buffer_unregister(&f.registry, 2) == NPU_ERROR_BUSY);
    CHECK(npu_buffer_sync_to_device(&f.registry, 1) == NPU_ERROR_BUSY);
    OK(npu_session_drain(&f.device));
    OK(npu_buffer_sync_from_device(&f.registry, 2, &host));
    CHECK(host == output + 1 && *(uint32_t *)host == UINT32_C(0x12345678));
    OK(npu_buffer_sync_from_device(&f.registry, 1, &host)); CHECK(host == output);
    OK(npu_buffer_release(&f.registry, 2));
    /* A real responding ISA FENCE completes without a generic drain. */
    OK(npu_buffer_acquire(&f.registry, 2, NPU_BUFFER_WRITE));
    c = command(NPU_RESPONSE_STATUS); c.funct7 = 25; f.model.raw = 0;
    OK(npu_session_issue(&f.device, &c, &reply));
    CHECK(reply.response.completed && f.model.drains == 1);
    OK(npu_buffer_sync_from_device(&f.registry, 2, &host));
    OK(npu_buffer_release(&f.registry, 2));
    OK(npu_session_close(&f.device));
    OK(npu_buffer_unregister(&f.registry, 2)); OK(npu_buffer_unregister(&f.registry, 1));
}
typedef struct fault_transport {
    npu_endpoint_t *endpoint;
    int mode;
    unsigned calls;
    uint8_t last_request[NPU_FRAME_MAX];
    size_t last_size;
} fault_transport_t;
static npu_status_t faulty(void *context, const uint8_t *request, size_t size,
                           uint8_t *response, size_t capacity, size_t *response_size) {
    fault_transport_t *f = (fault_transport_t *)context;
    npu_status_t status;
    npu_message_t m;
    ++f->calls; memcpy(f->last_request, request, size); f->last_size = size;
    status = npu_endpoint_exchange(f->endpoint, request, size, response, capacity, response_size);
    if (status != NPU_OK) return status;
    if (f->mode == 1) return NPU_ERROR_TRANSPORT; /* Command executed; reply lost. */
    if (f->mode == 2) response[60] ^= 1;
    if (f->mode == 3) {
        OK(npu_decode(response, *response_size, &m));
        ++m.body.reply.id.command_id;
        OK(npu_encode(&m, response, capacity, response_size));
    }
    return NPU_OK;
}
static void failures(void) {
    fixture_t f;
    npu_command_t c;
    npu_reply_t reply;
    uint8_t backing[8], response[NPU_FRAME_MAX];
    size_t size;
    void *host;
    int mode;
    for (mode = 1; mode <= 3; ++mode) {
        fault_transport_t fault;
        npu_message_t decoded;
        npu_transport_t transport;
        setup(&f); memset(&fault, 0, sizeof(fault)); fault.endpoint = &f.endpoint;
        transport.context = &fault; transport.exchange = faulty; f.device.transport = transport;
        OK(npu_buffer_register(&f.registry, 1, backing, sizeof(backing), 0x40000, 2, 1));
        OK(npu_buffer_acquire(&f.registry, 1, NPU_BUFFER_WRITE));
        OK(npu_session_open(&f.device, 1, 9, NULL)); fault.mode = mode;
        c = command(NPU_RESPONSE_VALUE64);
        CHECK(npu_session_issue(&f.device, &c, &reply) ==
              (mode == 1 ? NPU_ERROR_TRANSPORT : mode == 2 ? NPU_ERROR_PROTOCOL :
               NPU_ERROR_CORRELATION));
        CHECK(f.model.issues == 1 && fault.calls == 2);
        CHECK(f.device.quarantined && f.registry.quarantined && f.endpoint.active);
        CHECK(npu_session_issue(&f.device, &c, &reply) == NPU_ERROR_QUARANTINED);
        CHECK(npu_session_drain(&f.device) == NPU_ERROR_QUARANTINED);
        CHECK(npu_session_close(&f.device) == NPU_ERROR_QUARANTINED);
        CHECK(npu_buffer_release(&f.registry, 1) == NPU_ERROR_QUARANTINED);
        CHECK(npu_buffer_unregister(&f.registry, 1) == NPU_ERROR_QUARANTINED);
        CHECK(npu_buffer_sync_from_device(&f.registry, 1, &host) == NPU_ERROR_QUARANTINED);
        CHECK(f.model.issues == 1 && fault.calls == 2);
        /* Even a caller bypassing the quarantined client cannot replay bytes. */
        OK(npu_endpoint_exchange(&f.endpoint, fault.last_request, fault.last_size,
                                 response, sizeof(response), &size));
        OK(npu_decode(response, size, &decoded));
        CHECK(decoded.body.reply.status == NPU_ERROR_CORRELATION);
        CHECK(f.model.issues == 1);
    }
    setup(&f);
    OK(npu_buffer_register(&f.registry, 1, backing, sizeof(backing), 0x40000, 2, 1));
    OK(npu_buffer_acquire(&f.registry, 1, 2));
    OK(npu_session_open(&f.device, 1, 9, NULL));
    c = command(NPU_RESPONSE_NONE); OK(npu_session_issue(&f.device, &c, &reply));
    f.model.drain_error = NPU_ERROR_COMPLETION;
    CHECK(npu_session_drain(&f.device) == NPU_ERROR_COMPLETION);
    CHECK(f.device.active && f.endpoint.active && f.endpoint.quarantined);
    CHECK(f.device.outstanding && f.registry.quarantined);
    CHECK(npu_buffer_release(&f.registry, 1) == NPU_ERROR_QUARANTINED);
    CHECK(npu_session_close(&f.device) == NPU_ERROR_QUARANTINED);
    CHECK(f.model.drains == 1);
    setup(&f); OK(npu_session_open(&f.device, 1, 1, NULL));
    f.model.issue_error = NPU_ERROR_EXECUTION; f.model.execution_status = -3;
    c = command(NPU_RESPONSE_NONE);
    CHECK(npu_session_issue(&f.device, &c, &reply) == NPU_ERROR_EXECUTION);
    CHECK(reply.response.execution_status == -3 && reply.response.kind == NPU_RESPONSE_NONE);
    CHECK(reply.response.value == 0 && f.device.quarantined);
    setup(&f); OK(npu_session_open(&f.device, 1, 1, NULL));
    f.model.issue_error = NPU_ERROR_COMPLETION; f.model.raw = UINT64_C(0x8000000000000007);
    c = command(NPU_RESPONSE_STATUS); c.funct7 = 25;
    CHECK(npu_session_issue(&f.device, &c, &reply) == NPU_ERROR_COMPLETION);
    CHECK(reply.response.value == UINT64_C(0x8000000000000007));
    CHECK(!reply.response.completed && f.model.drains == 0 && f.device.quarantined);
}
static void rejection_before_effects(void) {
    fixture_t f;
    npu_command_t c = command(NPU_RESPONSE_NONE);
    npu_reply_t reply;
    npu_message_t m = {0}, response;
    uint8_t bytes[NPU_FRAME_MAX], output[NPU_FRAME_MAX];
    size_t size, output_size;
    setup(&f); OK(npu_session_open(&f.device, 1, 1, NULL));
    c.xd = 1;
    CHECK(npu_session_issue(&f.device, &c, &reply) == NPU_ERROR_PROTOCOL);
    CHECK(!f.device.quarantined && !f.device.outstanding && f.device.next_order == 2);
    c = command(NPU_RESPONSE_NONE); c.architecture = NPU_PROTOCOL_ARCH_POTAL;
    CHECK(npu_session_issue(&f.device, &c, &reply) == NPU_ERROR_CONFIG);
    CHECK(f.model.issues == 0);
    m.kind = NPU_MESSAGE_COMMAND; m.body.command = command(NPU_RESPONSE_NONE);
    m.body.command.id.device_id = 7; m.body.command.id.issuer_id = 1;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size));
    CHECK(npu_endpoint_exchange(&f.endpoint, bytes, size, output, 75, &output_size)
          == NPU_ERROR_BOUNDS);
    CHECK(f.model.issues == 0);
    bytes[60] ^= 1;
    CHECK(npu_endpoint_exchange(&f.endpoint, bytes, size, output, sizeof(output), &output_size)
          == NPU_ERROR_PROTOCOL);
    CHECK(f.model.issues == 0);
    m.body.command.id.order_id = 3;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size));
    OK(npu_endpoint_exchange(&f.endpoint, bytes, size, output, sizeof(output), &output_size));
    OK(npu_decode(output, output_size, &response));
    CHECK(response.body.reply.status == NPU_ERROR_CORRELATION && f.model.issues == 0);
    m.body.command.id.order_id = 2; m.body.command.id.issuer_id = 99;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size));
    OK(npu_endpoint_exchange(&f.endpoint, bytes, size, output, sizeof(output), &output_size));
    OK(npu_decode(output, output_size, &response));
    CHECK(response.body.reply.status == NPU_ERROR_CORRELATION && f.model.issues == 0);
    c = command(NPU_RESPONSE_NONE);
    OK(npu_session_issue(&f.device, &c, &reply));
    CHECK(f.model.issues == 1);
    OK(npu_session_drain(&f.device)); OK(npu_session_close(&f.device));
}
int main(void) {
    sessions(); buffers(); visibility(); failures(); rejection_before_effects();
    puts("protocol runtime/buffer ownership: PASS"); return 0;
}
