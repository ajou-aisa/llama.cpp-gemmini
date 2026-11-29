#include "protocol-address.h"

potal_status potal_protocol_status_of(npu_status_t s) {
    if (s == NPU_OK)
        return POTAL_OK;
    if (s == NPU_ERROR_UNSUPPORTED)
        return POTAL_ERR_UNSUPPORTED;
    if (s == NPU_ERROR_BUSY)
        return POTAL_ERR_BUSY;
    if (s == NPU_ERROR_BOUNDS || s == NPU_ERROR_PERMISSION || s == NPU_ERROR_NOT_FOUND ||
        s == NPU_ERROR_ARGUMENT)
        return POTAL_ERR_INVALID_ARGUMENT;
    return POTAL_ERR_BAD_RESPONSE;
}
int potal_protocol_full64(uint32_t f) {
    return f == POTAL_FUNCT_COUNTER || (f >= 32 && f <= 37);
}
npu_status_t potal_protocol_command_check(uint32_t f, uint64_t caps) {
    switch (f) {
    case POTAL_FUNCT_CONFIG:
    case POTAL_FUNCT_MVIN:
    case POTAL_FUNCT_MVOUT:
    case POTAL_FUNCT_FLUSH:
    case POTAL_FUNCT_LOOP_WS:
    case POTAL_FUNCT_LOOP_WS_CONFIG_BOUNDS:
    case POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_AB:
    case POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_DC:
    case POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_AB:
    case POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_DC:
    case POTAL_FUNCT_SCALE_WRITE:
    case POTAL_FUNCT_SCALE_RELEASE:
    case POTAL_FUNCT_FENCE:
    case POTAL_FUNCT_INDEX_WRITE:
    case POTAL_FUNCT_INDEX_CONFIG:
    case POTAL_FUNCT_COUNTER:
        return NPU_OK;
    case POTAL_FUNCT_RESIDENT_VIEW:
        return (caps & POTAL_PROTOCOL_CAP_RESIDENT) ? NPU_OK : NPU_ERROR_UNSUPPORTED;
    case POTAL_FUNCT_LDB_ONLY:
    case POTAL_FUNCT_STREAM:
        return (caps & POTAL_PROTOCOL_CAP_STREAM) ? NPU_OK : NPU_ERROR_UNSUPPORTED;
    case 32:
    case 33:
    case 34:
    case 35:
    case 36:
        return (caps & POTAL_PROTOCOL_CAP_QUEUE) ? NPU_OK : NPU_ERROR_UNSUPPORTED;
    default:
        return NPU_ERROR_UNSUPPORTED;
    }
}
void potal_protocol_stage(potal_protocol_state *s, const potal_paired_cmd_record *r) {
    switch (r->funct) {
    case POTAL_FUNCT_CONFIG:
        if ((r->rs1 & 3) == 1) {
            unsigned id = (unsigned)((r->rs1 >> 3) & 3);
            if (id < 3) {
                s->load_stride[id] = r->rs2;
                s->load_config[id] = r->rs1;
            }
        } else if ((r->rs1 & 3) == 2)
            s->store_stride = r->rs2 & UINT32_MAX;
        break;
    case POTAL_FUNCT_LOOP_WS_CONFIG_BOUNDS:
        s->bounds[0] = r->rs1;
        s->bounds[1] = r->rs2;
        break;
    case POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_AB:
        s->addresses[0] = r->rs1;
        s->addresses[1] = r->rs2;
        break;
    case POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_DC:
        s->addresses[2] = r->rs1;
        s->addresses[3] = r->rs2;
        break;
    case POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_AB:
        s->strides[0] = r->rs1;
        s->strides[1] = r->rs2;
        break;
    case POTAL_FUNCT_LOOP_WS_CONFIG_STRIDES_DC:
        s->strides[2] = r->rs1;
        s->strides[3] = r->rs2;
        break;
    }
}
npu_status_t potal_protocol_release_buffers(npu_registry_t *registry, potal_protocol_state *s) {
    if (!registry)
        return NPU_ERROR_ARGUMENT;
    registry->busy = 0;
    for (unsigned i = 0; i < NPU_BUFFER_MAX; ++i) {
        if (registry->buffers[i].used)
            registry->buffers[i].visible = 1;
        if (s->acquired & (UINT64_C(1) << i)) {
            npu_status_t status = npu_buffer_release(registry, registry->buffers[i].id);
            if (status != NPU_OK)
                return status;
        }
    }
    s->acquired = 0;
    return NPU_OK;
}
/* Translate only a DMA operand. Staging uses one byte; launch validates the
 * complete strided footprint and pins it until a proven GLOBAL completion. */
static npu_status_t address(npu_registry_t *registry, potal_protocol_state *s, uint64_t value, uint64_t bytes,
                            uint32_t access, int receive, int pin, uint64_t *out,
                            const potal_protocol_memory *memory) {
    if (!value) {
        if (access & NPU_BUFFER_WRITE)
            return NPU_ERROR_ARGUMENT;
        *out = 0;
        return NPU_OK; /* zero-fill / resident reuse */
    }
    if (!registry || !bytes)
        return NPU_ERROR_ARGUMENT;
    if (memory && memory->bind) {
        npu_status_t status = memory->bind(memory->context, registry, (void *)(uintptr_t)value, bytes, access);
        if (status != NPU_OK)
            return status;
    }
    for (unsigned i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *b = &registry->buffers[i];
        uint64_t base = receive ? b->wire_address : (uint64_t)(uintptr_t)b->host_address;
        if (!b->used || b->parent_id || value < base || value - base >= b->size)
            continue;
        uint64_t wire;
        npu_status_t status = npu_buffer_address(registry, b->id, value - base, bytes, access, &wire);
        if (status != NPU_OK)
            return status;
        if (pin && !(s->acquired & (UINT64_C(1) << i))) {
            status = npu_buffer_acquire(registry, b->id, access);
            if (status != NPU_OK)
                return status;
            s->acquired |= UINT64_C(1) << i;
        } else if (pin && (access & NPU_BUFFER_WRITE))
            b->visible = 0;
        *out = receive ? (uint64_t)(uintptr_t)b->host_address + (value - base) : wire;
        return NPU_OK;
    }
    return NPU_ERROR_NOT_FOUND;
}
static npu_status_t extent(uint64_t rows, uint64_t columns, uint64_t stride, unsigned bits, int repeat,
                           uint64_t *bytes) {
    if (!rows || !columns || (!repeat && stride < columns))
        return NPU_ERROR_BOUNDS;
    if (rows - 1 && stride > (UINT64_MAX - columns) / (rows - 1))
        return NPU_ERROR_BOUNDS;
    uint64_t elements = (rows - 1) * stride + columns;
    if (elements > (UINT64_MAX - 7) / bits)
        return NPU_ERROR_BOUNDS;
    *bytes = (elements * bits + 7) / 8;
    return *bytes ? NPU_OK : NPU_ERROR_BOUNDS;
}
static npu_status_t translate(npu_registry_t *registry, potal_protocol_state *s,
                              const npu_config_t *config, potal_paired_cmd_record *r, int receive,
                              const potal_protocol_memory *memory) {
    npu_status_t status;
    uint64_t unused, bytes;
    if (r->funct == POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_AB || r->funct == POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_DC) {
        int dc = r->funct == POTAL_FUNCT_LOOP_WS_CONFIG_ADDRS_DC;
        if (dc && r->rs1)
            return NPU_ERROR_UNSUPPORTED; /* D/bias LOOP not in checked contract */
        status = address(registry, s, r->rs1, 1, NPU_BUFFER_READ, receive, 0, &r->rs1, memory);
        if (status != NPU_OK)
            return status;
        if (dc && !r->rs2)
            return NPU_OK; /* optional LOOP C means no store */
        return address(registry, s, r->rs2, 1, dc ? NPU_BUFFER_WRITE : NPU_BUFFER_READ, receive, 0, &r->rs2, memory);
    }
    if (r->funct == POTAL_FUNCT_MVIN || r->funct == POTAL_FUNCT_MVOUT) {
        int write = r->funct == POTAL_FUNCT_MVOUT;
        unsigned bits =
            write || ((r->rs2 & (UINT64_C(1) << 31)) && !(s->load_config[0] & 4)) ? 32 : config->input_bits;
        uint64_t stride = write ? s->store_stride : s->load_stride[0];
        uint64_t cols = (r->rs2 >> 32) & 65535, rows = r->rs2 >> 48;
        uint64_t row_bytes = (cols * bits + 7) / 8;
        status = extent(rows, row_bytes, stride, 8, !write && stride == 0, &bytes);
        if (status != NPU_OK)
            return status;
        return address(registry, s, r->rs1, bytes, write ? NPU_BUFFER_WRITE : NPU_BUFFER_READ, receive, 1,
                       &r->rs1, memory);
    }
    if (r->funct != POTAL_FUNCT_LOOP_WS && r->funct != POTAL_FUNCT_LDB_ONLY)
        return NPU_OK;
    uint64_t rows[3], pads[3];
    for (unsigned i = 0; i < 3; ++i) {
        rows[i] = ((s->bounds[1] >> (16 * i)) & 65535) * config->dimension;
        pads[i] = (s->bounds[0] >> (16 * i)) & 65535;
        if (pads[i] >= config->dimension || rows[i] <= pads[i])
            return NPU_ERROR_BOUNDS;
        rows[i] -= pads[i];
    }
    if (s->addresses[2])
        return NPU_ERROR_UNSUPPORTED;
    for (unsigned i = 0; i < 4; ++i) {
        if (!s->addresses[i] || i == 2 || (r->funct == POTAL_FUNCT_LDB_ONLY && i != 1))
            continue;
        uint64_t rr = i == 1 ? rows[2] : rows[0], cc = i == 0 ? rows[2] : rows[1];
        status = extent(rr, cc, s->strides[i], i == 3 ? 32 : config->input_bits, 0, &bytes);
        if (status != NPU_OK)
            return status;
        status = address(registry, s, s->addresses[i], bytes, i == 3 ? NPU_BUFFER_WRITE : NPU_BUFFER_READ,
                         receive, 1, &unused, memory);
        if (status != NPU_OK)
            return status;
    }
    return NPU_OK;
}
npu_status_t potal_protocol_translate(npu_registry_t *registry, potal_protocol_state *s,
                                      const npu_config_t *config, potal_paired_cmd_record *r, int receive) {
    return translate(registry, s, config, r, receive, NULL);
}
npu_status_t potal_protocol_translate_bound(npu_registry_t *registry, potal_protocol_state *s,
                                            const npu_config_t *config, potal_paired_cmd_record *r,
                                            const potal_protocol_memory *memory) {
    return translate(registry, s, config, r, 0, memory);
}
