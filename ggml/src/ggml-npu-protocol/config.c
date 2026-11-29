#include "npu_protocol.h"

#define CONFIG_FIELDS(X) \
    X(architecture, ARCHITECTURE) X(isa_revision, ISA_REVISION) \
    X(input_bits, INPUT_BITS) X(weight_bits, WEIGHT_BITS) \
    X(accumulator_bits, ACCUMULATOR_BITS) X(output_bits, OUTPUT_BITS) \
    X(dimension, DIMENSION) X(spad_banks, SPAD_BANKS) X(spad_rows, SPAD_ROWS) \
    X(spad_total_rows, SPAD_TOTAL_ROWS) X(acc_banks, ACC_BANKS) \
    X(acc_rows, ACC_ROWS) X(acc_total_rows, ACC_TOTAL_ROWS) \
    X(dma_max_bytes, DMA_MAX_BYTES) X(packing_abi, PACKING_ABI) \
    X(index_capacity, INDEX_CAPACITY) X(scale_capacity, SCALE_CAPACITY) \
    X(capabilities, CAPABILITIES)

npu_status_t npu_config_validate(const npu_config_t *c) {
    if (!c) return NPU_ERROR_ARGUMENT;
    if (!c->architecture || !c->isa_revision ||
        !c->input_bits || c->input_bits > 64 ||
        !c->weight_bits || c->weight_bits > 64 ||
        !c->accumulator_bits || c->accumulator_bits > 64 ||
        !c->output_bits || c->output_bits > 64 ||
        !c->dimension || !c->spad_banks || !c->spad_rows ||
        !c->acc_banks || !c->acc_rows || !c->dma_max_bytes ||
        (uint64_t)c->spad_banks * c->spad_rows != c->spad_total_rows ||
        (uint64_t)c->acc_banks * c->acc_rows != c->acc_total_rows)
        return NPU_ERROR_CONFIG;
    return NPU_OK;
}

npu_status_t npu_config_compare(const npu_config_t *a, const npu_config_t *b,
                                uint64_t *mismatch_fields) {
    uint64_t mask = 0;
    if (!a || !b || !mismatch_fields) return NPU_ERROR_ARGUMENT;
#define COMPARE(member, name) \
    if (a->member != b->member) mask |= UINT64_C(1) << NPU_CONFIG_##name;
    CONFIG_FIELDS(COMPARE)
#undef COMPARE
    *mismatch_fields = mask;
    if (mask || npu_config_validate(a) != NPU_OK ||
        npu_config_validate(b) != NPU_OK) return NPU_ERROR_CONFIG;
    return NPU_OK;
}

const char *npu_config_field_name(npu_config_field_t field) {
    switch (field) {
#define NAME(member, name) case NPU_CONFIG_##name: return #member;
        CONFIG_FIELDS(NAME)
#undef NAME
        default: return "unknown";
    }
}
