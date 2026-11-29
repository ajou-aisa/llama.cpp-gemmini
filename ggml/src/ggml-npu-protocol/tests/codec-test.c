#include "test.h"

/* Independent bit-at-a-time polynomial division, only to make deliberately
 * malformed fields pass the checksum and reach semantic validation. */
static void repair_crc(uint8_t *frame, size_t size) {
    uint32_t r = UINT32_MAX;
    size_t i;
    int j;
    for (i = 0; i < size; ++i) {
        if (i >= 12 && i < 16) continue;
        for (j = 0; j < 8; ++j) {
            uint32_t bit = (r ^ (frame[i] >> j)) & 1;
            r >>= 1;
            if (bit) r ^= UINT32_C(0xedb88320);
        }
    }
    r = ~r;
    for (i = 0; i < 4; ++i) frame[12 + i] = (uint8_t)(r >> (8 * i));
}
static void codec(void) {
    npu_message_t m = {0}, out, unchanged;
    uint8_t bytes[NPU_FRAME_MAX], bad[NPU_FRAME_MAX];
    size_t size, i;
    static const uint8_t header[] = {0x4e,0x50,0x55,0x50,1,0,1,0,96,0,0,0};
    static const uint8_t operand[] = {0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,
                                     0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88};
    m.kind = NPU_MESSAGE_COMMAND; m.body.command = command(NPU_RESPONSE_VALUE64);
    m.body.command.id.session_id = UINT64_C(0x0102030405060708);
    m.body.command.id.device_id = UINT32_C(0xaabbccdd);
    m.body.command.id.issuer_id = UINT32_C(0x12345678);
    m.body.command.has_trace = 1; m.body.command.trace_id = UINT64_MAX;
    m.body.command.has_cpu_context = 1;
    m.body.command.cpu_hart_id = UINT64_C(0x8000000000000012);
    m.body.command.cpu_instruction = UINT32_C(0xfc20f2fb);
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); CHECK(size == 96);
    CHECK(!memcmp(bytes, header, sizeof(header)));
    CHECK(bytes[16] == 8 && bytes[23] == 1);
    CHECK(bytes[40] == 0xdd && bytes[43] == 0xaa);
    CHECK(bytes[44] == 0x78 && bytes[47] == 0x12);
    CHECK(bytes[48] == 1 && bytes[49] == 0 && bytes[50] == 1 && bytes[51] == 0);
    CHECK(bytes[52] == 0x7b && bytes[53] == 126 && bytes[54] == 1);
    CHECK(!memcmp(bytes + 60, operand, sizeof(operand)));
    CHECK(bytes[92] == 0xfb && bytes[95] == 0xfc);
    OK(npu_decode(bytes, size, &out));
    CHECK(out.body.command.rs1 == m.body.command.rs1);
    CHECK(out.body.command.rs2 == m.body.command.rs2);
    CHECK(out.body.command.cpu_instruction == m.body.command.cpu_instruction);
    CHECK(out.body.command.cpu_hart_id == m.body.command.cpu_hart_id);
    CHECK(out.body.command.trace_id == UINT64_MAX);
    CHECK(out.body.command.id.issuer_id == UINT32_C(0x12345678));
    CHECK(out.body.command.xs1 == 1 && out.body.command.xs2 == 1);
    memset(&unchanged, 0xa5, sizeof(unchanged));
    for (i = 0; i < size; ++i) {
        memcpy(bad, bytes, size); bad[i] ^= 0x80; out = unchanged;
        CHECK(npu_decode(bad, size, &out) != NPU_OK);
        CHECK(!memcmp(&out, &unchanged, sizeof(out)));
    }
    for (i = 0; i < size; ++i) CHECK(npu_decode(bytes, i, &out) != NPU_OK);
    CHECK(npu_decode(bytes, size + 1, &out) == NPU_ERROR_PROTOCOL);
    CHECK(npu_decode(bytes, NPU_FRAME_MAX + 1, &out) == NPU_ERROR_PROTOCOL);
    memcpy(bad, bytes, size); bad[4] = 2;
    CHECK(npu_decode(bad, size, &out) == NPU_ERROR_VERSION);
    memcpy(bad, bytes, size); bad[6] = 99; repair_crc(bad, size);
    CHECK(npu_decode(bad, size, &out) == NPU_ERROR_PROTOCOL);
    memcpy(bad, bytes, size); bad[7] = 1; repair_crc(bad, size);
    CHECK(npu_decode(bad, size, &out) == NPU_ERROR_PROTOCOL);
    memcpy(bad, bytes, size); bad[54] = 0; repair_crc(bad, size);
    CHECK(npu_decode(bad, size, &out) == NPU_ERROR_PROTOCOL);
    memcpy(bad, bytes, size); bad[58] = 0; repair_crc(bad, size);
    CHECK(npu_decode(bad, size, &out) == NPU_ERROR_PROTOCOL);
    CHECK(npu_encode(&m, bytes, 95, &size) == NPU_ERROR_BOUNDS);
    m.body.command.xs2 = 2;
    CHECK(npu_encode(&m, bytes, sizeof(bytes), &size) == NPU_ERROR_PROTOCOL);
}
static void responses(void) {
    npu_message_t m = {0}, out;
    npu_identity_t id;
    uint8_t bytes[NPU_FRAME_MAX];
    size_t size;
    static const uint8_t raw[] = {0x98,0xba,0xdc,0xfe,0x10,0x32,0x54,0xf6};
    m.kind = NPU_MESSAGE_REPLY; m.body.reply.id = command(2).id; id = m.body.reply.id;
    m.body.reply.response.kind = NPU_RESPONSE_VALUE64;
    m.body.reply.response.accepted = 1;
    m.body.reply.response.value = UINT64_C(0xf6543210fedcba98);
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); CHECK(size == 76);
    CHECK(!memcmp(bytes + 60, raw, 8));
    OK(npu_decode(bytes, size, &out));
    CHECK(out.body.reply.response.value == UINT64_C(0xf6543210fedcba98));
    OK(npu_reply_validate(&id, NPU_RESPONSE_VALUE64, &out.body.reply));
#define WRONG(field) do { ++out.body.reply.id.field; \
    CHECK(npu_reply_validate(&id, 2, &out.body.reply) == NPU_ERROR_CORRELATION); \
    --out.body.reply.id.field; } while (0)
    WRONG(session_id); WRONG(command_id); WRONG(order_id); WRONG(device_id); WRONG(issuer_id);
#undef WRONG
    CHECK(npu_reply_validate(&id, 1, &out.body.reply) == NPU_ERROR_PROTOCOL);
    m.body.reply.response.kind = NPU_RESPONSE_STATUS;
    m.body.reply.status = NPU_ERROR_COMPLETION;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); OK(npu_decode(bytes, size, &out));
    CHECK(out.body.reply.status == NPU_ERROR_COMPLETION);
    CHECK(out.body.reply.response.value == UINT64_C(0xf6543210fedcba98));
    m.body.reply.response.completed = 1;
    CHECK(npu_encode(&m, bytes, sizeof(bytes), &size) == NPU_ERROR_PROTOCOL);
    m.body.reply.response.completed = 0; m.body.reply.response.kind = NPU_RESPONSE_NONE;
    CHECK(npu_encode(&m, bytes, sizeof(bytes), &size) == NPU_ERROR_PROTOCOL);
    m.body.reply.response.value = 0; m.body.reply.status = NPU_OK;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); OK(npu_decode(bytes, size, &out));
    OK(npu_reply_validate(&id, 0, &out.body.reply));
    m.body.reply.status = NPU_ERROR_EXECUTION;
    m.body.reply.response.execution_status = -3;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size));
    CHECK(bytes[56] == 0xfd && bytes[57] == 0xff && bytes[59] == 0xff);
    OK(npu_decode(bytes, size, &out));
    CHECK(out.body.reply.response.execution_status == -3);
    CHECK(out.body.reply.response.kind == NPU_RESPONSE_NONE && !out.body.reply.response.value);
}
static void configurations(void) {
    npu_config_t a = config(), b;
    uint64_t mismatch;
    npu_message_t m = {0}, decoded;
    uint8_t bytes[NPU_FRAME_MAX];
    size_t size;
    int i;
    OK(npu_config_validate(&a)); OK(npu_config_compare(&a, &a, &mismatch));
    CHECK(!mismatch);
#define DIFFER(member, field) do { b = a; ++b.member; \
    CHECK(npu_config_compare(&a, &b, &mismatch) == NPU_ERROR_CONFIG); \
    CHECK(mismatch == (UINT64_C(1) << NPU_CONFIG_##field)); } while (0)
    DIFFER(architecture, ARCHITECTURE); DIFFER(isa_revision, ISA_REVISION);
    DIFFER(input_bits, INPUT_BITS); DIFFER(weight_bits, WEIGHT_BITS);
    DIFFER(accumulator_bits, ACCUMULATOR_BITS); DIFFER(output_bits, OUTPUT_BITS);
    DIFFER(dimension, DIMENSION); DIFFER(spad_banks, SPAD_BANKS);
    DIFFER(spad_rows, SPAD_ROWS); DIFFER(spad_total_rows, SPAD_TOTAL_ROWS);
    DIFFER(acc_banks, ACC_BANKS); DIFFER(acc_rows, ACC_ROWS);
    DIFFER(acc_total_rows, ACC_TOTAL_ROWS); DIFFER(dma_max_bytes, DMA_MAX_BYTES);
    DIFFER(packing_abi, PACKING_ABI); DIFFER(index_capacity, INDEX_CAPACITY);
    DIFFER(scale_capacity, SCALE_CAPACITY); DIFFER(capabilities, CAPABILITIES);
#undef DIFFER
    b = a; b.dimension = 32; b.input_bits = 4;
    CHECK(npu_config_compare(&a, &b, &mismatch) == NPU_ERROR_CONFIG);
    CHECK(mismatch == ((UINT64_C(1) << NPU_CONFIG_DIMENSION) |
                       (UINT64_C(1) << NPU_CONFIG_INPUT_BITS)));
    b = a; b.spad_banks = UINT32_MAX; b.spad_rows = UINT32_MAX;
    CHECK(npu_config_validate(&b) == NPU_ERROR_CONFIG);
    b = a; b.output_bits = 0; CHECK(npu_config_validate(&b) == NPU_ERROR_CONFIG);
    b = a; b.input_bits = 65; CHECK(npu_config_validate(&b) == NPU_ERROR_CONFIG);
    for (i = 0; i < NPU_CONFIG_FIELD_COUNT; ++i)
        CHECK(strcmp(npu_config_field_name((npu_config_field_t)i), "unknown"));
    CHECK(!strcmp(npu_config_field_name(NPU_CONFIG_FIELD_COUNT), "unknown"));
    m.kind = NPU_MESSAGE_CONTROL; m.body.control.id = command(0).id;
    m.body.control.operation = NPU_CONTROL_OPEN; m.body.control.config = a;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); CHECK(size == 113);
    CHECK(bytes[48] == 1 && bytes[49] == 1 && bytes[50] == 0);
    CHECK(bytes[61] == 16 && bytes[62] == 0);
    CHECK(bytes[105] == 1 && bytes[112] == 0x80);
    OK(npu_decode(bytes, size, &decoded));
    OK(npu_config_compare(&a, &decoded.body.control.config, &mismatch));
    m.body.control.operation = NPU_CONTROL_DRAIN;
    CHECK(npu_encode(&m, bytes, sizeof(bytes), &size) == NPU_ERROR_PROTOCOL);
    memset(&m.body.control.config, 0, sizeof(m.body.control.config));
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); OK(npu_decode(bytes, size, &decoded));
    CHECK(decoded.body.control.operation == NPU_CONTROL_DRAIN);
    m.body.control.operation = NPU_CONTROL_CLOSE;
    OK(npu_encode(&m, bytes, sizeof(bytes), &size)); OK(npu_decode(bytes, size, &decoded));
    CHECK(decoded.body.control.operation == NPU_CONTROL_CLOSE);
}
int main(void) {
    codec(); responses(); configurations();
    puts("protocol codec/config: PASS"); return 0;
}
