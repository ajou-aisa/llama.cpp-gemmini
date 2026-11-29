#ifndef POTAL_PROTOCOL_H
#define POTAL_PROTOCOL_H
#include "potal.h"
#include "npu_protocol.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Capabilities are an explicit deployment contract and are compared at OPEN.
 * They do not override the checked API's geometry/capability refusals. */
#define POTAL_PROTOCOL_CAP_QUEUE UINT64_C(1)
#define POTAL_PROTOCOL_CAP_RESIDENT UINT64_C(2)
#define POTAL_PROTOCOL_CAP_STREAM UINT64_C(4)
typedef struct potal_protocol_state {
    uint64_t bounds[2], addresses[4], strides[4], load_stride[3], store_stride;
    uint64_t load_config[3], acquired;
    uint8_t pending;
} potal_protocol_state;
/* Optional deployment memory service for dynamically allocated GGML operands.
 * bind registers matching synthetic spans at both endpoints and publishes READ
 * data. ADDRS staging requests one byte; launch requests the complete footprint.
 * The service must preserve pinned spans. complete makes WRITE data available in
 * local backing after proven device completion; it must never fake completion.
 * Both callbacks and their context are borrowed for the client's entire use. */
typedef struct potal_protocol_memory {
    void *context;
    npu_status_t (*bind)(void *, npu_registry_t *, void *host, uint64_t minimum_bytes, uint32_t access);
    npu_status_t (*complete)(void *, npu_registry_t *);
} potal_protocol_memory;
typedef struct potal_protocol_client {
    npu_device_t device;
    potal_protocol_state state;
    potal_protocol_memory memory;
    npu_status_t last_protocol_status;
    uint64_t trace_id;
    uint8_t trace_captured;
    uint8_t paired, identity_checked, direct_pending;
} potal_protocol_client;
typedef struct potal_protocol_receiver {
    npu_endpoint_t endpoint;
    npu_registry_t *registry;
    potal_protocol_state state;
    potal_paired_sink sink;
    potal_observation_counter_fn counter;
} potal_protocol_receiver;
/* Caller-owned, exclusive objects; registries must already bind matching synthetic
 * spans to each side's OWN local backing. No host address goes onto the wire.
 * Software sinks must provide an actual completing FENCE, not an admission echo.
 * NULL sink selects physical RoCC on RISC-V. It returns NO_HARDWARE on a host. */
npu_status_t potal_protocol_receiver_init(potal_protocol_receiver *, uint32_t device_id, npu_registry_t *,
                                          uint64_t capabilities, const potal_paired_sink *,
                                          potal_observation_counter_fn);
npu_status_t potal_protocol_client_init(potal_protocol_client *, uint32_t device_id, npu_registry_t *,
                                        uint64_t capabilities, npu_transport_t);
npu_status_t potal_protocol_open(potal_protocol_client *, uint64_t session_id, uint32_t issuer_id,
                                 uint64_t *mismatch_fields);
npu_status_t potal_protocol_close(potal_protocol_client *);
npu_status_t potal_protocol_drain(potal_protocol_client *);
/* Direct checked operations explicitly select this transport. Legacy APIs retain
 * their physical path and incur no new costs when this target is not linked. */
potal_status potal_protocol_scale_write(potal_protocol_client *, uint32_t slot, uint32_t generation,
                                        uint32_t column, uint32_t carrier);
potal_status potal_protocol_scale_release(potal_protocol_client *, uint32_t slot, uint32_t generation,
                                          uint32_t column);
potal_status potal_protocol_fence(potal_protocol_client *);
potal_status potal_protocol_tlb_flush(potal_protocol_client *);
potal_status potal_protocol_gemm_ws_issue(potal_protocol_client *, const potal_gemm_ws *);
potal_status potal_protocol_loop_ws_issue(potal_protocol_client *, const potal_loop_ws *);
potal_status potal_protocol_paired_open(potal_protocol_client *, potal_paired_session **);
potal_status potal_protocol_paired_close(potal_protocol_client *, potal_paired_session **);
/* Close a checked H2 session while preserving the same protocol borrow rules. */
potal_status potal_protocol_h2_close(potal_protocol_client *, potal_paired_session **);
/* Open, existing prepare (its existing Fence), bind_dma, publish inputs, then
 * normal checked resident issue/receipt/cleanup/close. No implicit extra Fence. */
potal_status potal_protocol_resident_open(potal_protocol_client *, potal_paired_session **);
potal_status potal_protocol_resident_close(potal_protocol_client *, potal_paired_session **);
/* These explicit callbacks also serve resident options, stream/observation and
 * hardware-trace counters; they preserve full64 responses without status casts.
 * Call only from the checked session using this client as its borrowed context. */
potal_paired_sink potal_protocol_sink(potal_protocol_client *);
potal_status potal_protocol_counter(void *, const potal_paired_cmd_record *, uint64_t *);
#ifdef __cplusplus
}
#endif
#endif
