#include "protocol-internal.h"
#include <string.h>

static npu_buffer_t *buffer(npu_registry_t *registry, uint64_t id) {
    size_t i;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if (registry->buffers[i].used && registry->buffers[i].id == id)
            return &registry->buffers[i];
    return NULL;
}

gemmini_status_t gemmini_protocol_register(gemmini_protocol_t *p, uint64_t id, void *source, void *target,
                                           uint64_t size, uint64_t wire, uint32_t access) {
    npu_status_t status;
    if (!p || !p->device.active)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    status = npu_buffer_register(&p->target, id, target, size, wire, access, NPU_ADDRESS_SIMULATOR);
    if (status != NPU_OK)
        return gemmini_protocol_status(status);
    status = npu_buffer_register(&p->source, id, source, size, wire, access, NPU_ADDRESS_HOST);
    if (status != NPU_OK) {
        const npu_status_t rollback = npu_buffer_unregister(&p->target, id);
        if (rollback != NPU_OK)
            p->failed = 1;
    }
    return gemmini_protocol_status(status);
}

gemmini_status_t gemmini_protocol_view(gemmini_protocol_t *p, uint64_t id, uint64_t parent, uint64_t offset,
                                       uint64_t size, uint32_t access) {
    npu_status_t status;
    if (!p || !p->device.active)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    status = npu_buffer_view(&p->target, id, parent, offset, size, access);
    if (status != NPU_OK)
        return gemmini_protocol_status(status);
    status = npu_buffer_view(&p->source, id, parent, offset, size, access);
    if (status != NPU_OK) {
        const npu_status_t rollback = npu_buffer_unregister(&p->target, id);
        if (rollback != NPU_OK)
            p->failed = 1;
    }
    return gemmini_protocol_status(status);
}

gemmini_status_t gemmini_protocol_unregister(gemmini_protocol_t *p, uint64_t id) {
    npu_buffer_t *source, *target;
    size_t i;
    if (!p)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    if (p->source.quarantined || p->target.quarantined)
        return GEMMINI_ERR_TRANSPORT;
    if (p->source.busy || p->target.busy)
        return GEMMINI_ERR_TRANSPORT;
    source = buffer(&p->source, id);
    target = buffer(&p->target, id);
    if (!source || !target)
        return GEMMINI_ERR_INVALID_ARGUMENT;
    if (source->pins || target->pins)
        return GEMMINI_ERR_TRANSPORT;
    for (i = 0; i < NPU_BUFFER_MAX; ++i)
        if ((p->source.buffers[i].used && p->source.buffers[i].parent_id == id) ||
            (p->target.buffers[i].used && p->target.buffers[i].parent_id == id))
            return GEMMINI_ERR_TRANSPORT;
    if (npu_buffer_unregister(&p->source, id) != NPU_OK || npu_buffer_unregister(&p->target, id) != NPU_OK) {
        p->failed = 1;
        return GEMMINI_ERR_TRANSPORT;
    }
    return GEMMINI_OK;
}

static npu_status_t release(npu_registry_t *registry) {
    size_t i;
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *b = &registry->buffers[i];
        if (b->used && !b->parent_id && b->pins) {
            const npu_status_t status = npu_buffer_release(registry, b->id);
            if (status != NPU_OK)
                return status;
        }
    }
    return NPU_OK;
}

gemmini_status_t gemmini_protocol_prepare(gemmini_protocol_t *p) {
    size_t i;
    npu_status_t status = NPU_OK;
    if (p->pinned)
        return GEMMINI_OK;
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *source = &p->source.buffers[i], *target;
        if (!source->used || source->parent_id)
            continue;
        target = buffer(&p->target, source->id);
        if (!target || source->pins || target->pins)
            return GEMMINI_ERR_INVALID_ARGUMENT;
        if (source->permissions & NPU_BUFFER_READ) {
            status = npu_buffer_sync_to_device(&p->source, source->id);
            if (status != NPU_OK)
                return gemmini_protocol_status(status);
            if (source->host_address != target->host_address)
                memcpy(target->host_address, source->host_address, (size_t)source->size);
            status = npu_buffer_sync_to_device(&p->target, target->id);
            if (status != NPU_OK)
                return gemmini_protocol_status(status);
        }
    }
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        const npu_buffer_t *b = &p->source.buffers[i];
        if (!b->used || b->parent_id)
            continue;
        status = npu_buffer_acquire(&p->source, b->id, b->permissions);
        if (status == NPU_OK)
            status = npu_buffer_acquire(&p->target, b->id, b->permissions);
        if (status != NPU_OK)
            break;
    }
    if (status != NPU_OK) {
        if (release(&p->source) != NPU_OK || release(&p->target) != NPU_OK)
            p->failed = 1;
        return gemmini_protocol_status(status);
    }
    p->pinned = 1;
    return GEMMINI_OK;
}

gemmini_status_t gemmini_protocol_complete(gemmini_protocol_t *p) {
    size_t i;
    npu_status_t status;
    if (!p->pinned)
        return GEMMINI_OK;
    status = release(&p->source);
    if (status == NPU_OK)
        status = release(&p->target);
    if (status != NPU_OK)
        return gemmini_protocol_status(status);
    for (i = 0; i < NPU_BUFFER_MAX; ++i) {
        npu_buffer_t *source = &p->source.buffers[i], *target;
        void *output;
        if (!source->used || source->parent_id || !(source->permissions & NPU_BUFFER_WRITE))
            continue;
        target = buffer(&p->target, source->id);
        if (!target)
            return GEMMINI_ERR_INVALID_ARGUMENT;
        status = npu_buffer_sync_from_device(&p->target, target->id, &output);
        if (status != NPU_OK)
            return gemmini_protocol_status(status);
        if (source->host_address != output)
            memcpy(source->host_address, output, (size_t)source->size);
        status = npu_buffer_sync_from_device(&p->source, source->id, &output);
        if (status != NPU_OK)
            return gemmini_protocol_status(status);
    }
    p->pinned = 0;
    return GEMMINI_OK;
}
