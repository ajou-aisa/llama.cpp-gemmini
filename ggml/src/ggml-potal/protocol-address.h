#ifndef POTAL_PROTOCOL_ADDRESS_H
#define POTAL_PROTOCOL_ADDRESS_H
#include "potal_protocol.h"
potal_status potal_protocol_status_of(npu_status_t);
potal_status potal_protocol_identity(potal_protocol_client *);
int potal_protocol_full64(uint32_t);
npu_status_t potal_protocol_command_check(uint32_t, uint64_t);
void potal_protocol_stage(potal_protocol_state *, const potal_paired_cmd_record *);
npu_status_t potal_protocol_release_buffers(npu_registry_t *, potal_protocol_state *);
npu_status_t potal_protocol_translate(npu_registry_t *, potal_protocol_state *, const npu_config_t *,
                                      potal_paired_cmd_record *, int receive);
npu_status_t potal_protocol_translate_bound(npu_registry_t *, potal_protocol_state *, const npu_config_t *,
                                            potal_paired_cmd_record *, const potal_protocol_memory *);
#endif
