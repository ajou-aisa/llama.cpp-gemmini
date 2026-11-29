#include "npu_protocol.h"
#include <stdatomic.h>
#include <string.h>

static npu_buffer_t *find(npu_registry_t *r, uint64_t id) {
    size_t i;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if (r->buffers[i].used && r->buffers[i].id == id) return &r->buffers[i];
    return NULL;
}
static npu_status_t idle(npu_registry_t *r) {
    if (!r) return NPU_ERROR_ARGUMENT;
    if (r->quarantined) return NPU_ERROR_QUARANTINED;
    return r->busy ? NPU_ERROR_BUSY : NPU_OK;
}
static int permissions(uint32_t p) {
    return p && !(p & ~(NPU_BUFFER_READ | NPU_BUFFER_WRITE));
}
static int overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    return a < b + bn && b < a + an;
}
static npu_status_t span(const npu_buffer_t *b, uint64_t offset,
                          uint64_t size, uint32_t access) {
    if (!permissions(access)) return NPU_ERROR_ARGUMENT;
    if ((access & b->permissions) != access) return NPU_ERROR_PERMISSION;
    if (!size || offset > b->size || size > b->size - offset) return NPU_ERROR_BOUNDS;
    return NPU_OK;
}
static npu_buffer_t *slot(npu_registry_t *r) {
    size_t i;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if (!r->buffers[i].used) return &r->buffers[i];
    return NULL;
}
void npu_registry_init(npu_registry_t *r) {
    if (r) memset(r, 0, sizeof(*r));
}
npu_status_t npu_buffer_register(npu_registry_t *r, uint64_t id, void *host,
                                 uint64_t size, uint64_t wire,
                                 uint32_t access, uint32_t space) {
    npu_buffer_t *b;
    size_t i;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    if (!id || !host || !wire || !permissions(access) ||
        space < NPU_ADDRESS_HOST || space > NPU_ADDRESS_SIMULATOR)
        return NPU_ERROR_ARGUMENT;
    if (!size || size > SIZE_MAX || size > UINT64_MAX - wire ||
        size > UINTPTR_MAX - (uintptr_t)host) return NPU_ERROR_BOUNDS;
    if (find(r, id)) return NPU_ERROR_ARGUMENT;
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        const npu_buffer_t *x = &r->buffers[i];
        if (x->used && !x->parent_id &&
            (overlap(wire, size, x->wire_address, x->size) ||
             overlap((uintptr_t)host, size, (uintptr_t)x->host_address, x->size)))
            return NPU_ERROR_BOUNDS;
    }
    b = slot(r);
    if (!b) return NPU_ERROR_CAPACITY;
    memset(b, 0, sizeof(*b));
    b->id = id; b->host_address = host; b->size = size; b->wire_address = wire;
    b->permissions = access; b->address_space = space; b->used = 1; b->visible = 1;
    return NPU_OK;
}
npu_status_t npu_buffer_view(npu_registry_t *r, uint64_t id, uint64_t parent_id,
                             uint64_t offset, uint64_t size, uint32_t access) {
    npu_buffer_t *parent, *b;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    if (!id || find(r, id)) return NPU_ERROR_ARGUMENT;
    parent = find(r, parent_id);
    if (!parent) return NPU_ERROR_NOT_FOUND;
    status = span(parent, offset, size, access);
    if (status != NPU_OK) return status;
    b = slot(r);
    if (!b) return NPU_ERROR_CAPACITY;
    *b = *parent;
    b->id = id; b->parent_id = parent_id; b->pins = 0;
    b->wire_address += offset;
    b->host_address = (uint8_t *)parent->host_address + (size_t)offset;
    b->size = size; b->permissions = access;
    return NPU_OK;
}
npu_status_t npu_buffer_unregister(npu_registry_t *r, uint64_t id) {
    npu_buffer_t *b;
    size_t i;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    if (b->pins) return NPU_ERROR_BUSY;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if (r->buffers[i].used && r->buffers[i].parent_id == id) return NPU_ERROR_BUSY;
    memset(b, 0, sizeof(*b));
    return NPU_OK;
}
npu_status_t npu_buffer_address(npu_registry_t *r, uint64_t id, uint64_t offset,
                                uint64_t size, uint32_t access, uint64_t *wire) {
    npu_buffer_t *b;
    npu_status_t status;
    if (!r || !wire) return NPU_ERROR_ARGUMENT;
    if (r->quarantined) return NPU_ERROR_QUARANTINED;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    status = span(b, offset, size, access);
    if (status == NPU_OK) *wire = b->wire_address + offset;
    return status;
}
npu_status_t npu_buffer_resolve(npu_registry_t *r, uint64_t wire, uint64_t size,
                                uint32_t access, void **host) {
    size_t i;
    if (!r || !host || !permissions(access)) return NPU_ERROR_ARGUMENT;
    if (r->quarantined) return NPU_ERROR_QUARANTINED;
    if (!size || size > UINT64_MAX - wire) return NPU_ERROR_BOUNDS;
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *b = &r->buffers[i];
        if (b->used && !b->parent_id && wire >= b->wire_address &&
            wire - b->wire_address < b->size) {
            npu_status_t status = span(b, wire - b->wire_address, size, access);
            if (status == NPU_OK)
                *host = (uint8_t *)b->host_address + (size_t)(wire - b->wire_address);
            return status;
        }
    }
    return NPU_ERROR_NOT_FOUND;
}
npu_status_t npu_buffer_acquire(npu_registry_t *r, uint64_t id, uint32_t access) {
    npu_buffer_t *b;
    size_t i;
    if (!r) return NPU_ERROR_ARGUMENT;
    if (r->quarantined) return NPU_ERROR_QUARANTINED;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    if (!permissions(access)) return NPU_ERROR_ARGUMENT;
    if ((access & b->permissions) != access) return NPU_ERROR_PERMISSION;
    if ((access & NPU_BUFFER_READ) && !b->ready) return NPU_ERROR_BUSY;
    if (b->pins == UINT32_MAX) return NPU_ERROR_CAPACITY;
    ++b->pins;
    if (access & NPU_BUFFER_WRITE) {
        for (i = 0; i < NPU_BUFFER_MAX; ++i) {
            npu_buffer_t *x = &r->buffers[i];
            if (x->used && overlap(b->wire_address, b->size, x->wire_address, x->size))
                x->visible = 0;
        }
    }
    return NPU_OK;
}
npu_status_t npu_buffer_release(npu_registry_t *r, uint64_t id) {
    npu_buffer_t *b;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    if (!b->pins) return NPU_ERROR_ARGUMENT;
    --b->pins;
    return NPU_OK;
}
npu_status_t npu_buffer_sync_to_device(npu_registry_t *r, uint64_t id) {
    npu_buffer_t *b;
    size_t i;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    if (!(b->permissions & NPU_BUFFER_READ)) return NPU_ERROR_PERMISSION;
    atomic_thread_fence(memory_order_release);
    /* Publishing a whole backing also publishes any contained view. */
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *x = &r->buffers[i];
        if (x->used && x->wire_address >= b->wire_address &&
            x->wire_address - b->wire_address <= b->size &&
            x->size <= b->size - (x->wire_address - b->wire_address)) x->ready = 1;
    }
    return NPU_OK;
}
npu_status_t npu_buffer_sync_from_device(npu_registry_t *r, uint64_t id, void **host) {
    npu_buffer_t *b;
    npu_status_t status = idle(r);
    if (status != NPU_OK) return status;
    if (!host) return NPU_ERROR_ARGUMENT;
    b = find(r, id);
    if (!b) return NPU_ERROR_NOT_FOUND;
    if (!(b->permissions & NPU_BUFFER_WRITE)) return NPU_ERROR_PERMISSION;
    if (!b->visible) return NPU_ERROR_BUSY;
    atomic_thread_fence(memory_order_acquire);
    *host = b->host_address;
    return NPU_OK;
}
