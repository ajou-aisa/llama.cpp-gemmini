#ifndef GEMMINI_PROTOCOL_H
#define GEMMINI_PROTOCOL_H

#include "gemmini_transport.h"
#include "npu_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

/* State needed only to interpret DMA operands. No arithmetic or tiling. */
typedef struct gemmini_protocol_addresses {
    gemmini_hw_config_t config;
    uint64_t load_stride[3], store_stride;
    uint64_t addresses[4], strides[4];
    uint32_t i, j, k, pad_i, pad_j, pad_k;
    uint8_t load_shrink[3];
} gemmini_protocol_addresses_t;

typedef struct gemmini_protocol_receiver {
    const gemmini_transport_t *transport;
    npu_registry_t *registry;
    gemmini_protocol_addresses_t addresses;
} gemmini_protocol_receiver_t;

/*
 * Caller-owned, single-issuer native loopback. Keep this object, the consumer
 * and every registered backing alive through successful drain and close.
 * A quarantined context cannot be reset/reused without external recovery.
 */
typedef struct gemmini_protocol {
    gemmini_transport_t transport;
    npu_endpoint_t endpoint;
    npu_device_t device;
    npu_registry_t source, target;
    gemmini_protocol_receiver_t receiver;
    gemmini_protocol_addresses_t addresses;
    uint64_t trace_id;
    uint8_t trace_captured;
    int pinned, failed;
} gemmini_protocol_t;

gemmini_status_t gemmini_protocol_init(gemmini_protocol_t *, const gemmini_hw_config_t *,
                                       const gemmini_transport_t *consumer);
/* Both pointers are LOCAL bindings. Only the synthetic address enters wire.
 * Equal pointers select coherent shared backing. Distinct pointers use copies
 * once per program at prepare/drain, never once per command. */
gemmini_status_t gemmini_protocol_register(gemmini_protocol_t *, uint64_t id, void *source, void *target,
                                           uint64_t size, uint64_t wire, uint32_t access);
gemmini_status_t gemmini_protocol_view(gemmini_protocol_t *, uint64_t id, uint64_t parent, uint64_t offset,
                                       uint64_t size, uint32_t access);
gemmini_status_t gemmini_protocol_unregister(gemmini_protocol_t *, uint64_t id);
gemmini_status_t gemmini_protocol_close(gemmini_protocol_t *);

#ifdef __cplusplus
}
#endif
#endif
