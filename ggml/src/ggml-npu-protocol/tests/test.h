#ifndef NPU_PROTOCOL_TEST_H
#define NPU_PROTOCOL_TEST_H
#include "npu_protocol.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); \
} } while (0)
#define OK(x) CHECK((x) == NPU_OK)
static npu_config_t config(void) {
    npu_config_t c;
    memset(&c, 0, sizeof(c));
    c.architecture = NPU_PROTOCOL_ARCH_GEMMINI; c.isa_revision = 1;
    c.input_bits = 8; c.weight_bits = 4; c.accumulator_bits = 32; c.output_bits = 32;
    c.dimension = 16; c.spad_banks = 4; c.spad_rows = 256; c.spad_total_rows = 1024;
    c.acc_banks = 2; c.acc_rows = 128; c.acc_total_rows = 256;
    c.dma_max_bytes = 64; c.packing_abi = 2;
    c.index_capacity = 128; c.scale_capacity = 16;
    c.capabilities = UINT64_C(0x8000000000000001);
    return c;
}
static npu_command_t command(uint8_t kind) {
    npu_command_t c;
    memset(&c, 0, sizeof(c));
    c.id.session_id = 1; c.id.command_id = 2; c.id.order_id = 2;
    c.architecture = NPU_PROTOCOL_ARCH_GEMMINI; c.isa_revision = 1;
    c.opcode = 0x7b; c.funct7 = 126; c.xd = kind != NPU_RESPONSE_NONE;
    c.xs1 = 1; c.xs2 = 1; c.response_kind = kind;
    c.rs1 = UINT64_C(0xfedcba9876543210); c.rs2 = UINT64_C(0x8877665544332211);
    return c;
}
#endif
