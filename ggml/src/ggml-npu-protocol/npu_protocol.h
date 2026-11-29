/*
 * Standalone NPU protocol, schema 1. C11 interface; no architecture dependency.
 * Objects are caller-owned and externally serialized. No process-global state,
 * allocation, logging, or implicit retry. Do not reinitialize a live/quarantined
 * object: recovery requires external proof that the device cannot access memory.
 */
#ifndef NPU_PROTOCOL_H
#define NPU_PROTOCOL_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define NPU_PROTOCOL_VERSION 1u
#define NPU_FRAME_MAX 256u
#define NPU_BUFFER_MAX 64u
#define NPU_PROTOCOL_ARCH_GEMMINI 1u
#define NPU_PROTOCOL_ARCH_POTAL 2u

typedef enum npu_status {
    NPU_OK = 0, NPU_ERROR_ARGUMENT, NPU_ERROR_PROTOCOL, NPU_ERROR_VERSION,
    NPU_ERROR_CORRELATION, NPU_ERROR_CONFIG, NPU_ERROR_UNSUPPORTED,
    NPU_ERROR_TRANSPORT, NPU_ERROR_EXECUTION, NPU_ERROR_COMPLETION,
    NPU_ERROR_BUSY, NPU_ERROR_QUARANTINED, NPU_ERROR_BOUNDS,
    NPU_ERROR_PERMISSION, NPU_ERROR_CAPACITY, NPU_ERROR_NOT_FOUND
} npu_status_t;
typedef enum npu_response_kind {
    NPU_RESPONSE_NONE = 0, NPU_RESPONSE_STATUS = 1, NPU_RESPONSE_VALUE64 = 2
} npu_response_kind_t;
typedef struct npu_identity {
    uint64_t session_id, command_id, order_id;
    uint32_t device_id, issuer_id;
} npu_identity_t;
typedef struct npu_command {
    npu_identity_t id;
    uint16_t architecture, isa_revision;
    uint8_t opcode, funct7, xd, xs1, xs2, response_kind;
    uint8_t has_trace, has_cpu_context;
    uint64_t rs1, rs2, trace_id;
    /* Present only for a real CPU-issued instruction, never fabricated by a
     * host encoder. Original instruction includes rd/rs register indices. */
    uint64_t cpu_hart_id;
    uint32_t cpu_instruction;
} npu_command_t;
typedef struct npu_config {
    uint16_t architecture, isa_revision;
    uint16_t input_bits, weight_bits, accumulator_bits, output_bits;
    uint32_t dimension, spad_banks, spad_rows, spad_total_rows;
    uint32_t acc_banks, acc_rows, acc_total_rows, dma_max_bytes;
    uint32_t packing_abi, index_capacity, scale_capacity;
    uint64_t capabilities;
} npu_config_t;
typedef enum npu_config_field {
    NPU_CONFIG_ARCHITECTURE, NPU_CONFIG_ISA_REVISION,
    NPU_CONFIG_INPUT_BITS, NPU_CONFIG_WEIGHT_BITS, NPU_CONFIG_ACCUMULATOR_BITS,
    NPU_CONFIG_OUTPUT_BITS, NPU_CONFIG_DIMENSION, NPU_CONFIG_SPAD_BANKS,
    NPU_CONFIG_SPAD_ROWS, NPU_CONFIG_SPAD_TOTAL_ROWS, NPU_CONFIG_ACC_BANKS,
    NPU_CONFIG_ACC_ROWS, NPU_CONFIG_ACC_TOTAL_ROWS, NPU_CONFIG_DMA_MAX_BYTES,
    NPU_CONFIG_PACKING_ABI, NPU_CONFIG_INDEX_CAPACITY,
    NPU_CONFIG_SCALE_CAPACITY, NPU_CONFIG_CAPABILITIES, NPU_CONFIG_FIELD_COUNT
} npu_config_field_t;
/* One bit per field above, reporting ALL mismatches; provenance is not identity. */
npu_status_t npu_config_validate(const npu_config_t *config);
npu_status_t npu_config_compare(const npu_config_t *a, const npu_config_t *b,
                                uint64_t *mismatch_fields);
const char *npu_config_field_name(npu_config_field_t field);

typedef enum npu_control_kind {
    NPU_CONTROL_OPEN = 1, NPU_CONTROL_CLOSE = 2, NPU_CONTROL_DRAIN = 3
} npu_control_kind_t;
typedef struct npu_control {
    npu_identity_t id;
    uint8_t operation;
    npu_config_t config; /* OPEN only; zero for CLOSE/DRAIN. */
} npu_control_t;
typedef struct npu_response {
    uint8_t kind, accepted, completed;
    int32_t execution_status; /* Architecture software result: zero or negative.
                              * Distinct from raw hardware register status. */
    uint64_t value; /* Raw hardware status/value; never a protocol error code. */
} npu_response_t;
typedef struct npu_reply {
    npu_identity_t id;
    npu_status_t status;
    npu_response_t response;
    uint64_t mismatch_fields;
} npu_reply_t;
typedef enum npu_message_kind {
    NPU_MESSAGE_COMMAND = 1, NPU_MESSAGE_CONTROL = 2, NPU_MESSAGE_REPLY = 3
} npu_message_kind_t;
typedef struct npu_message {
    uint8_t kind;
    union {
        npu_command_t command;
        npu_control_t control;
        npu_reply_t reply;
    } body;
} npu_message_t;
/* Fixed, field-wise little endian encoding with CRC32 corruption detection.
 * Frames are bounded and exact length; native objects/pointers never copied.
 * Decode is transactional: output is unchanged on any failure. */
npu_status_t npu_encode(const npu_message_t *message, uint8_t *bytes,
                        size_t capacity, size_t *size);
npu_status_t npu_decode(const uint8_t *bytes, size_t size, npu_message_t *message);
npu_status_t npu_reply_validate(const npu_identity_t *request,
                                uint8_t expected_kind, const npu_reply_t *reply);

/* Existing recorder/functional/hardware consumer extension. issue must set
 * response.kind to the requested kind, accepted=1 on success, and completed=1
 * ONLY after actual accelerator + DMA completion. For a responding ISA FENCE,
 * interpret its raw hardware status here; a failed FENCE must return
 * NPU_ERROR_COMPLETION while preserving response.value. Normal status errors
 * remain raw values and are interpreted by the architecture adapter.
 * Generic drain is separate and must perform the consumer's real drain. */
typedef struct npu_consumer {
    void *context;
    npu_status_t (*issue)(void *, const npu_command_t *, npu_response_t *);
    npu_status_t (*drain)(void *);
} npu_consumer_t;
typedef struct npu_endpoint {
    npu_config_t config;
    npu_consumer_t consumer;
    uint32_t device_id, issuer_id;
    uint64_t session_id, last_session_id, next_order, last_command_id;
    uint8_t active, outstanding, quarantined;
} npu_endpoint_t;
npu_status_t npu_endpoint_init(npu_endpoint_t *, uint32_t device_id,
                               const npu_config_t *, npu_consumer_t);
/* Decodes, validates ownership/order before dispatch, then encodes the reply.
 * Duplicate/out-of-order requests NEVER dispatch twice. */
npu_status_t npu_endpoint_exchange(void *endpoint, const uint8_t *request,
                                  size_t request_size, uint8_t *reply,
                                  size_t reply_capacity, size_t *reply_size);
typedef struct npu_transport {
    void *context;
    npu_status_t (*exchange)(void *, const uint8_t *, size_t,
                            uint8_t *, size_t, size_t *);
} npu_transport_t;
/* A real codec boundary in the same process; no memory copying or RPC claim. */
npu_transport_t npu_loopback_transport(npu_endpoint_t *);

enum { NPU_BUFFER_READ = 1u, NPU_BUFFER_WRITE = 2u };
typedef enum npu_address_space {
    NPU_ADDRESS_HOST = 1, NPU_ADDRESS_GUEST = 2,
    NPU_ADDRESS_PHYSICAL = 3, NPU_ADDRESS_SIMULATOR = 4
} npu_address_space_t;
typedef struct npu_buffer {
    uint64_t id, parent_id, wire_address, size;
    void *host_address; /* LOCAL backing only. Never enters a wire message. */
    uint32_t permissions, address_space, pins;
    uint8_t used, ready, visible;
} npu_buffer_t;
typedef struct npu_registry {
    npu_buffer_t buffers[NPU_BUFFER_MAX];
    uint8_t busy, quarantined;
} npu_registry_t;
void npu_registry_init(npu_registry_t *);
/* Root synthetic spans cannot overlap. Overlapping views must name a parent;
 * view backing/wire addresses are derived, and permissions cannot increase.
 * Register the same synthetic spans on each endpoint using its OWN backing. */
npu_status_t npu_buffer_register(npu_registry_t *, uint64_t id, void *local_backing,
                                 uint64_t size, uint64_t wire_address,
                                 uint32_t permissions, uint32_t address_space);
npu_status_t npu_buffer_view(npu_registry_t *, uint64_t id, uint64_t parent_id,
                             uint64_t offset, uint64_t size, uint32_t permissions);
npu_status_t npu_buffer_unregister(npu_registry_t *, uint64_t id);
npu_status_t npu_buffer_address(npu_registry_t *, uint64_t id, uint64_t offset,
                                uint64_t size, uint32_t access, uint64_t *wire);
npu_status_t npu_buffer_resolve(npu_registry_t *, uint64_t wire, uint64_t size,
                                uint32_t access, void **local_backing);
/* acquire pins a backing lifetime; release/unregister/sync are rejected while
 * any device work is outstanding. Adapters acquire every DMA source/target
 * before issue; registry-wide busy tracking conservatively also protects aliases. */
npu_status_t npu_buffer_acquire(npu_registry_t *, uint64_t id, uint32_t access);
npu_status_t npu_buffer_release(npu_registry_t *, uint64_t id);
/* Shared/local coherent backing only: sync_to publishes CPU writes, sync_from
 * gates CPU visibility after proven completion. Neither performs RPC copying. */
npu_status_t npu_buffer_sync_to_device(npu_registry_t *, uint64_t id);
npu_status_t npu_buffer_sync_from_device(npu_registry_t *, uint64_t id, void **host);

typedef struct npu_device {
    npu_config_t config;
    npu_transport_t transport;
    npu_registry_t *registry; /* Optional, caller-owned, exclusive to this device. */
    uint32_t device_id, issuer_id;
    uint64_t session_id, next_order, next_command_id, last_session_id;
    uint8_t active, outstanding, quarantined;
} npu_device_t;
npu_status_t npu_device_init(npu_device_t *, uint32_t device_id,
                             const npu_config_t *, npu_transport_t, npu_registry_t *);
/* Positive session IDs must strictly increase for the lifetime of an endpoint.
 * OPEN checks every hardware identity field before changing consumer state. */
npu_status_t npu_session_open(npu_device_t *, uint64_t session_id,
                              uint32_t issuer_id, uint64_t *mismatch_fields);
/* Fills command.id with monotonically increasing IDs; other fields unchanged.
 * Returns protocol/transport/execution/completion status separately from raw64.
 * accepted != completed. No automatic retries, including lost replies. */
npu_status_t npu_session_issue(npu_device_t *, npu_command_t *, npu_reply_t *);
npu_status_t npu_session_drain(npu_device_t *);
/* CLOSE never drains and rejects outstanding work or acquired buffers. */
npu_status_t npu_session_close(npu_device_t *);

#ifdef __cplusplus
}
#endif
#endif
