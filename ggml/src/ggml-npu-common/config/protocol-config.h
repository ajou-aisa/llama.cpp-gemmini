#ifndef NPU_PROTOCOL_BUILD_CONFIG_H
#define NPU_PROTOCOL_BUILD_CONFIG_H

#include <string.h>
#include "npu_config.h"
#include "npu_protocol.h"

/*
 * Optional adapter boundary, not a dependency of CPU numerical software.
 * Revision numbers name the same contracts as SoCmulator's IsaRevision:
 * GemminiAisaV1=1 (185293e8), PoTALAisaV1=2 (fab3d262).
 * Compiler/transport/build hash are provenance, not hardware identity.
 */
static inline npu_config_t npu_protocol_build_config(void) {
    npu_config_t config;
    memset(&config, 0, sizeof(config));
#if NPU_ARCH_GEMMINI
    config.architecture = NPU_PROTOCOL_ARCH_GEMMINI;
    config.isa_revision = 1;
#elif NPU_ARCH_POTAL
    config.architecture = NPU_PROTOCOL_ARCH_POTAL;
    config.isa_revision = 2;
#else
#error "Protocol adapters require an enabled physical NPU configuration"
#endif
    config.input_bits = NPU_PRECISION_BITS;
    config.weight_bits = NPU_PRECISION_BITS;
    config.accumulator_bits = NPU_ACC_BITS;
    /* Externally readable full-width result, not the internal SA adder width. */
    config.output_bits = NPU_ACC_BITS;
    config.dimension = NPU_D;
    config.spad_banks = NPU_SPAD_BANKS;
    config.spad_rows = NPU_SPAD_BANK_ROWS;
    config.spad_total_rows = NPU_SPAD_TOTAL_ROWS;
    config.acc_banks = NPU_ACC_BANKS;
    config.acc_rows = NPU_ACC_BANK_ROWS;
    config.acc_total_rows = NPU_ACC_ROWS;
    config.dma_max_bytes = NPU_DMA_MAX_BYTES;
    config.packing_abi = NPU_PACKING_ABI;
    config.index_capacity = NPU_INDEX_ENTRIES;
    config.scale_capacity = NPU_SCALE_ENTRIES;
    /* Optional capabilities must be explicitly advertised by the consumer. */
    return config;
}

#endif
