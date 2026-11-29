#include "protocol-internal.h"
#include "gemmini_isa.h"

static npu_status_t extent(uint64_t rows, uint64_t columns, uint64_t stride, uint64_t bytes, uint64_t *size) {
    uint64_t width, last;
    if (!rows || !columns || !bytes)
        return NPU_ERROR_ARGUMENT;
    if (columns > UINT64_MAX / bytes)
        return NPU_ERROR_BOUNDS;
    width = columns * bytes;
    if (rows > 1 && stride > (UINT64_MAX - width) / (rows - 1))
        return NPU_ERROR_BOUNDS;
    last = (rows - 1) * stride;
    *size = last + width;
    return NPU_OK;
}

static npu_status_t translate(npu_registry_t *registry, uint64_t *address, uint64_t size, uint32_t access,
                              int to_wire) {
    size_t i;
    void *host;
    npu_status_t status;
    if (!*address)
        return NPU_OK; /* NULL/reuse/zero-fill, never a buffer. */
    if (!to_wire) {
        status = npu_buffer_resolve(registry, *address, size, access, &host);
        if (status == NPU_OK)
            *address = (uintptr_t)host;
        return status;
    }
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        const npu_buffer_t *buffer = &registry->buffers[i];
        const uint64_t base = (uintptr_t)buffer->host_address;
        if (buffer->used && !buffer->parent_id && *address >= base && *address - base < buffer->size)
            return npu_buffer_address(registry, buffer->id, *address - base, size, access, address);
    }
    return NPU_ERROR_NOT_FOUND;
}

static npu_status_t check_loop(gemmini_protocol_addresses_t *state, npu_registry_t *registry, uint64_t flags,
                               uint64_t transposes, int to_wire) {
    uint64_t dims[3], rows[4], cols[4], bytes[4];
    const uint64_t elem = state->config.input_bytes;
    size_t n;
    const uint32_t counts[3] = {state->i, state->j, state->k};
    const uint32_t pads[3] = {state->pad_i, state->pad_j, state->pad_k};
    for (n = 0; n < 3; ++n) {
        if (!counts[n] || pads[n] >= state->config.dim)
            return NPU_ERROR_ARGUMENT;
        dims[n] = (uint64_t)counts[n] * state->config.dim - pads[n];
    }
    rows[0] = transposes & 1 ? dims[2] : dims[0];
    cols[0] = transposes & 1 ? dims[0] : dims[2];
    rows[1] = transposes & 2 ? dims[1] : dims[2];
    cols[1] = transposes & 2 ? dims[2] : dims[1];
    rows[2] = rows[3] = dims[0];
    cols[2] = cols[3] = dims[1];
    bytes[0] = bytes[1] = elem;
    bytes[2] = flags & 4 ? elem : state->config.acc_bytes;
    bytes[3] = flags & 2 ? state->config.acc_bytes : elem;
    for (n = 0; n < 4; ++n) {
        uint64_t size, address = state->addresses[n], stride;
        npu_status_t status;
        if (!address)
            continue;
        if (state->strides[n] > UINT64_MAX / bytes[n])
            return NPU_ERROR_BOUNDS;
        stride = state->strides[n] * bytes[n];
        status = extent(rows[n], cols[n], stride, bytes[n], &size);
        if (status == NPU_OK)
            status =
                translate(registry, &address, size, n == 3 ? NPU_BUFFER_WRITE : NPU_BUFFER_READ, to_wire);
        if (status != NPU_OK)
            return status;
    }
    return NPU_OK;
}

npu_status_t gemmini_protocol_relocate(gemmini_protocol_addresses_t *state, npu_registry_t *registry,
                                       gemmini_command_t *command, int to_wire) {
    const uint64_t rs1 = command->rs1, rs2 = command->rs2;
    uint64_t size, bytes, stride;
    uint32_t access;
    unsigned id;
    npu_status_t status;
    switch (command->funct) {
    case GEMMINI_FUNCT_CONFIG:
        if ((rs1 & 3) == GEMMINI_CONFIG_LD) {
            id = (unsigned)((rs1 >> 3) & 3);
            if (id >= 3)
                return NPU_ERROR_ARGUMENT;
            state->load_stride[id] = rs2;
            state->load_shrink[id] = (uint8_t)((rs1 >> 2) & 1);
        } else if ((rs1 & 3) == GEMMINI_CONFIG_ST) {
            state->store_stride = (uint32_t)rs2;
        }
        return NPU_OK;
    case GEMMINI_FUNCT_LOOP_WS_CONFIG_BOUNDS:
        state->i = rs2 & 0xffff;
        state->j = (rs2 >> 16) & 0xffff;
        state->k = (rs2 >> 32) & 0xffff;
        state->pad_i = rs1 & 0xffff;
        state->pad_j = (rs1 >> 16) & 0xffff;
        state->pad_k = (rs1 >> 32) & 0xffff;
        return NPU_OK;
    case GEMMINI_FUNCT_LOOP_WS_CONFIG_STRIDES_AB:
        state->strides[0] = rs1;
        state->strides[1] = rs2;
        return NPU_OK;
    case GEMMINI_FUNCT_LOOP_WS_CONFIG_STRIDES_DC:
        state->strides[2] = rs1;
        state->strides[3] = rs2;
        return NPU_OK;
    case GEMMINI_FUNCT_LOOP_WS_CONFIG_ADDRS_AB:
    case GEMMINI_FUNCT_LOOP_WS_CONFIG_ADDRS_DC: {
        const unsigned first = command->funct == GEMMINI_FUNCT_LOOP_WS_CONFIG_ADDRS_AB ? 0 : 2;
        state->addresses[first] = rs1;
        state->addresses[first + 1] = rs2;
        /* Binding does not launch DMA. Validate the complete span at LOOP_WS. */
        status = translate(registry, &command->rs1, 1, NPU_BUFFER_READ, to_wire);
        if (status != NPU_OK)
            return status;
        return translate(registry, &command->rs2, 1, first == 2 ? NPU_BUFFER_WRITE : NPU_BUFFER_READ,
                         to_wire);
    }
    case GEMMINI_FUNCT_LOOP_WS:
        return check_loop(state, registry, rs1, rs2, to_wire);
    case GEMMINI_FUNCT_MVIN:
    case GEMMINI_FUNCT_MVIN2:
    case GEMMINI_FUNCT_MVIN3:
        id = command->funct == GEMMINI_FUNCT_MVIN ? 0 : command->funct == GEMMINI_FUNCT_MVIN2 ? 1 : 2;
        bytes = (rs2 & GEMMINI_LOCAL_ACC) && !state->load_shrink[id] ? state->config.acc_bytes
                                                                     : state->config.input_bytes;
        stride = state->load_stride[id];
        access = NPU_BUFFER_READ;
        break;
    case GEMMINI_FUNCT_MVOUT:
        if (!rs1)
            return NPU_ERROR_ARGUMENT;
        bytes = (rs2 & GEMMINI_LOCAL_ACC) && (rs2 & GEMMINI_LOCAL_READ_FULL) ? state->config.acc_bytes
                                                                             : state->config.input_bytes;
        stride = state->store_stride;
        access = NPU_BUFFER_WRITE;
        break;
    default:
        return NPU_OK; /* Local row addresses, keys and immediates unchanged. */
    }
    if (!rs1)
        return NPU_OK; /* Direct MVIN zero-fill. */
    status = extent(rs2 >> 48, (rs2 >> 32) & 0xffff, stride, bytes, &size);
    return status == NPU_OK ? translate(registry, &command->rs1, size, access, to_wire) : status;
}
