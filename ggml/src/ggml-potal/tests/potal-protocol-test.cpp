#include "potal-protocol-support.hpp"
#include "../matmul/protocol-session.hpp"

static void production_attachment() {
    using namespace ggml::potal;
    potal_paired_session *session = nullptr;
    REQUIRE(production_session_open(nullptr, &session) == POTAL_ERR_INVALID_ARGUMENT);
    fixture f;
    f.client.direct_pending = 1;
    REQUIRE(potal_protocol_paired_open(&f.client, &session) == POTAL_ERR_BUSY);
    f.client.direct_pending = 0;
    {
        protocol_graph_scope graph(&f.client);
        REQUIRE(graph.ready());
        REQUIRE(production_session_open(nullptr, &session) == POTAL_OK);
        REQUIRE(f.client.paired);
        REQUIRE(potal_protocol_close(&f.client) == NPU_ERROR_BUSY);
        REQUIRE(potal_paired_fence(session) == POTAL_OK);
        REQUIRE(production_session_close(&session, false) == POTAL_OK && !session);
        REQUIRE(!f.client.paired);
    }
    REQUIRE(!production_protocol_client());
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts("production checked attachment requires an open client and releases its exclusive borrow");
}

static void completing_memory_service() {
    struct service {
        fixture *f;
        unsigned binds = 0, completions = 0;
        static npu_status_t bind(void *context, npu_registry_t *registry, void *, uint64_t bytes, uint32_t access) {
            auto &s = *static_cast<service *>(context);
            REQUIRE(registry == &s.f->sender && bytes && access);
            ++s.binds;
            return NPU_OK;
        }
        static npu_status_t complete(void *context, npu_registry_t *) {
            auto &s = *static_cast<service *>(context);
            REQUIRE(!s.f->client.device.outstanding);
            std::memcpy(s.f->host.main_c, s.f->target.main_c, sizeof(s.f->host.main_c));
            ++s.completions;
            return NPU_OK;
        }
    };
    fixture f;
    f.emu.ordinary_mode = true;
    service memory{&f};
    f.client.memory = {&memory, service::bind, service::complete};
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_protocol_scale_write(&f.client, 0, 1, j, 0) == POTAL_OK);
    potal_gemm_ws gemm{f.host.a, f.host.b, f.host.main_c, D, D, D, D, D, D, 0, 1, 1, 0};
    REQUIRE(potal_protocol_gemm_ws_issue(&f.client, &gemm) == POTAL_OK);
    REQUIRE(memory.binds >= 6 && memory.completions == 0);
    REQUIRE(f.host.main_c[0] == 0);
    REQUIRE(potal_protocol_fence(&f.client) == POTAL_OK);
    REQUIRE(memory.completions == 1);
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j) {
            int32_t expected = 0;
            for (unsigned k = 0; k < D; ++k) expected += a_value(i, k) * b_value(k, j);
            REQUIRE(f.host.main_c[i * D + j] == expected);
        }
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_protocol_scale_release(&f.client, 0, 1, j) == POTAL_OK);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts("memory service binds real DMA footprints and publishes numerical output after actual completion");
}

int main() {
    production_attachment();
    completing_memory_service();
    numerical();
    direct_numerical();
    resident_numerical();
    stream_numerical();
    counter_paths();
    rejected_paired_cleanup();
    controls_and_failures();
    return 0;
}
