#include "ggml-potal.h"
#include "ggml-alloc.h"
#include "potal-protocol-support.hpp"
#include <cmath>
#include <vector>

// A coherent, same-process numerical endpoint. The deployment service registers
// actual GGML staging allocations on both sides using synthetic wire addresses.
struct coherent_service {
    npu_registry_t sender{}, receiver{};
    adapter_model model;
    potal_protocol_receiver endpoint{};
    potal_protocol_client client{};
    unsigned binds = 0, completions = 0;
    coherent_service() {
        npu_registry_init(&sender);
        npu_registry_init(&receiver);
        model.ordinary_mode = true;
        auto sink = model.protocol_consumer();
        REQUIRE(potal_protocol_receiver_init(&endpoint, 7, &receiver, 0, &sink, adapter_model::counter) == NPU_OK);
        REQUIRE(potal_protocol_client_init(&client, 7, &sender, 0,
                                           npu_loopback_transport(&endpoint.endpoint)) == NPU_OK);
        client.memory = {this, bind, complete};
        REQUIRE(potal_protocol_open(&client, 1, 3, nullptr) == NPU_OK);
    }
    static npu_status_t bind(void *context, npu_registry_t *registry, void *host, uint64_t bytes, uint32_t access) {
        auto &s = *static_cast<coherent_service *>(context);
        REQUIRE(registry == &s.sender);
        ++s.binds;
        unsigned slot = NPU_BUFFER_MAX;
        for (unsigned i = 0; i < NPU_BUFFER_MAX; ++i) {
            auto &b = registry->buffers[i];
            const auto base = reinterpret_cast<uintptr_t>(b.host_address);
            const auto address = reinterpret_cast<uintptr_t>(host);
            if (b.used && address >= base && address - base < b.size &&
                bytes <= b.size - (address - base) && (b.permissions & access) == access)
                return NPU_OK;
            if (b.used && b.host_address == host) { slot = i; break; }
            if (!b.used && slot == NPU_BUFFER_MAX) slot = i;
        }
        if (slot == NPU_BUFFER_MAX) return NPU_ERROR_BOUNDS;
        auto &b = registry->buffers[slot];
        const uint64_t id = slot + 1, wire = UINT64_C(0x100000) + slot * UINT64_C(0x100000);
        if (b.used && (b.size < bytes || (b.permissions & access) != access)) {
            access |= b.permissions;
            auto status = npu_buffer_unregister(registry, id);
            if (status != NPU_OK) return status;
            status = npu_buffer_unregister(&s.receiver, id);
            if (status != NPU_OK) return status;
        }
        if (!b.used) {
            auto status = npu_buffer_register(registry, id, host, bytes, wire, access, NPU_ADDRESS_HOST);
            if (status != NPU_OK) return status;
            status = npu_buffer_register(&s.receiver, id, host, bytes, wire, access, NPU_ADDRESS_SIMULATOR);
            if (status != NPU_OK) return status;
        }
        if (access & NPU_BUFFER_READ) {
            if (!b.ready) {
                auto status = npu_buffer_sync_to_device(registry, id);
                if (status != NPU_OK) return status;
            }
            auto &r = s.receiver.buffers[slot];
            if (!r.ready) return npu_buffer_sync_to_device(&s.receiver, id);
        }
        return NPU_OK;
    }
    static npu_status_t complete(void *context, npu_registry_t *) {
        ++static_cast<coherent_service *>(context)->completions;
        return NPU_OK; // Coherent shared backing, no remote copy claim.
    }
};

int main() {
    coherent_service service;
    auto backend = ggml_backend_potal_init();
    REQUIRE(backend);
    REQUIRE(ggml_backend_potal_set_protocol(backend, &service.client));
    auto context = ggml_init({ggml_tensor_overhead() * 3 + ggml_graph_overhead(), nullptr, true});
    REQUIRE(context);
    auto w = ggml_new_tensor_2d(context, GGML_TYPE_I8, D, D);
    auto x = ggml_new_tensor_2d(context, GGML_TYPE_I8, D, D);
    auto y = ggml_mul_mat(context, w, x);
    auto graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    REQUIRE(buffer);
    int8_t weights[AB], activations[AB];
    for (unsigned i = 0; i < D; ++i)
        for (unsigned k = 0; k < D; ++k) {
            weights[i * D + k] = (int8_t)b_value(k, i);
            activations[i * D + k] = (int8_t)a_value(i, k);
        }
    ggml_backend_tensor_set(w, weights, 0, sizeof(weights));
    ggml_backend_tensor_set(x, activations, 0, sizeof(activations));
#ifdef POTAL_W4A4
    // The packed backend accepts MXINT4, not an unpacked GGML I8 graph.
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    REQUIRE(service.binds == 0 && service.completions == 0);
#else
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    REQUIRE(service.binds >= 6 && service.completions);
    REQUIRE(!ggml_backend_potal_set_protocol(backend, &service.client));
    float result[AB];
    ggml_backend_tensor_get(y, result, 0, sizeof(result));
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j) {
            int32_t expected = 0;
            for (unsigned k = 0; k < D; ++k) expected += a_value(i, k) * b_value(k, j);
            REQUIRE(result[i * D + j] == expected);
        }
#endif
    service.model.ordinary_mode = false;
    auto paired_context = ggml_init({2 * 1024 * 1024, nullptr, false});
    REQUIRE(paired_context);
#ifdef POTAL_W4A4
    constexpr auto weight_type = GGML_TYPE_MXINT4;
#else
    constexpr auto weight_type = GGML_TYPE_MXINT8;
#endif
    constexpr unsigned K = 32;
    auto paired_w = ggml_new_tensor_2d(paired_context, weight_type, K, D);
    auto paired_x = ggml_new_tensor_2d(paired_context, GGML_TYPE_F32, K, D);
    auto paired_y = ggml_mul_mat(paired_context, paired_w, paired_x);
    std::vector<float> ones(K * D, 1.0f);
    ggml_quantize_chunk(weight_type, ones.data(), paired_w->data, 0, D, K, nullptr);
    std::memcpy(paired_x->data, ones.data(), ones.size() * sizeof(float));
    auto paired_graph = ggml_new_graph(paired_context);
    ggml_build_forward_expand(paired_graph, paired_y);
    REQUIRE(ggml_backend_graph_compute(backend, paired_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_potal_stats stats{};
    REQUIRE(ggml_backend_potal_get_stats(backend, &stats));
    REQUIRE(stats.paired_stripes > 0 && stats.paired_fallback_stripes == 0);
    for (unsigned i = 0; i < D * D; ++i)
        REQUIRE(std::fabs(static_cast<float *>(paired_y->data)[i] - K) < 0.001f);
    REQUIRE(!service.client.paired && !service.client.device.outstanding && !service.client.state.acquired);
    auto missing = ggml_backend_potal_init();
    REQUIRE(ggml_backend_graph_compute(missing, paired_graph) == GGML_STATUS_FAILED);
    ggml_backend_free(missing);
    ggml_free(paired_context);
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    REQUIRE(potal_protocol_close(&service.client) == NPU_OK);
    std::puts("precision-specific GGML graph contracts, attached paired numerical output and ownership pass");
}
