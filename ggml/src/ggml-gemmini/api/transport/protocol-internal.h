#ifndef GEMMINI_PROTOCOL_INTERNAL_H
#define GEMMINI_PROTOCOL_INTERNAL_H
#include "gemmini_protocol.h"

gemmini_status_t gemmini_protocol_status(npu_status_t);
npu_status_t gemmini_protocol_relocate(gemmini_protocol_addresses_t *, npu_registry_t *, gemmini_command_t *,
                                       int to_wire);
gemmini_status_t gemmini_protocol_prepare(gemmini_protocol_t *);
gemmini_status_t gemmini_protocol_complete(gemmini_protocol_t *);

#endif
