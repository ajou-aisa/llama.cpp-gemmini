#include "potal-protocol-support.hpp"
#include "support/e4b2-emulator.hpp"

#if POTAL_HW_DIM == 16 && POTAL_HW_BANK_ROWS == 4096 && POTAL_HW_ACC_ROWS == 1024
struct resident_binding {
    npu_registry_t sender{}, receiver{};
    void *pools[6]{};
    static potal_status bind(void *context, uint32_t pool, void *local, size_t bytes, uint32_t output) {
        auto &b = *static_cast<resident_binding *>(context);
        b.pools[pool] = local;
        uint32_t access = output ? NPU_BUFFER_WRITE : NPU_BUFFER_READ;
        uint64_t wire = UINT64_C(0x200000) + pool * 65536;
        if (npu_buffer_register(&b.sender, 101 + pool, local, bytes, wire, access, NPU_ADDRESS_HOST) !=
                NPU_OK ||
            npu_buffer_register(&b.receiver, 101 + pool, local, bytes, wire, access, NPU_ADDRESS_SIMULATOR) !=
                NPU_OK)
            return POTAL_ERR_INVALID_ARGUMENT;
        return POTAL_OK;
    }
    static potal_status issue(void *context, const potal_paired_cmd_record *r) {
        return static_cast<e4b2::machine *>(context)->command(*r);
    }
    static potal_status counter(void *context, const potal_paired_cmd_record *r, uint64_t *value) {
        return static_cast<e4b2::machine *>(context)->counter(r->rs1, r->rs2, value);
    }
};
void resident_numerical() {
    resident_binding bindings;
    npu_registry_init(&bindings.sender);
    npu_registry_init(&bindings.receiver);
    e4b2::machine machine;
    potal_paired_sink sink{resident_binding::issue, &machine, nullptr};
    potal_protocol_receiver receiver{};
    potal_protocol_client client{};
    REQUIRE(potal_protocol_receiver_init(&receiver, 8, &bindings.receiver, POTAL_PROTOCOL_CAP_RESIDENT, &sink,
                                         resident_binding::counter) == NPU_OK);
    REQUIRE(potal_protocol_client_init(&client, 8, &bindings.sender, POTAL_PROTOCOL_CAP_RESIDENT,
                                       npu_loopback_transport(&receiver.endpoint)) == NPU_OK);
    REQUIRE(potal_protocol_open(&client, 1, 4, nullptr) == NPU_OK);
    potal_paired_session *session = nullptr;
    REQUIRE(potal_protocol_resident_open(&client, &session) == POTAL_OK);
    REQUIRE(potal_paired_resident_prepare(session) == POTAL_OK);
    REQUIRE(potal_paired_resident_bind_dma(session, resident_binding::bind, &bindings) == POTAL_OK);
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) {
            static_cast<int8_t *>(bindings.pools[0])[i * 16 + j] = (int8_t)b_value(i, j);
            static_cast<int8_t *>(bindings.pools[2])[i * 16 + j] = (int8_t)a_value(i, j);
        }
    for (unsigned i = 0; i < 4; ++i) {
        REQUIRE(npu_buffer_sync_to_device(&bindings.sender, 101 + i) == NPU_OK);
        REQUIRE(npu_buffer_sync_to_device(&bindings.receiver, 101 + i) == NPU_OK);
    }
    potal_resident_ws_load load{0, 16, 16, 1, 0, 0, 1, 1, 16};
    REQUIRE(potal_paired_resident_load_issue(session, &load) == POTAL_OK);
    REQUIRE(potal_paired_resident_bind_dma(session, resident_binding::bind, &bindings) == POTAL_ERR_BUSY);
    REQUIRE(potal_paired_fence(session) == POTAL_OK);
    potal_resident_ws_ref resident{};
    REQUIRE(potal_paired_resident_get(session, 0, &resident) == POTAL_OK);
    potal_resident_ws_epoch epoch{};
    epoch.rows = epoch.columns = 16;
    epoch.output_id = epoch.weight_id = epoch.weight_generation = 1;
    epoch.logical_k_end = 16;
    potal_resident_ws_ref epoch_ref{};
    REQUIRE(potal_paired_resident_epoch_begin(session, &epoch, &epoch_ref) == POTAL_OK);
    uint64_t block = 0;
    uint32_t carriers[16] = {};
    potal_resident_ws_scales scales{resident, 0, 1, 1, 16, 0, &block, carriers, 16};
    potal_resident_ws_ref scale{};
    REQUIRE(potal_paired_resident_scale_program(session, &scales, &scale) == POTAL_OK);
    potal_resident_ws_run run{};
    run.resident = resident;
    run.scale = scale;
    run.epochs[0] = epoch_ref;
    run.k_rows = run.j_columns = run.i_rows = 16;
    run.a_stride = 16;
    run.output_id = 1;
    run.first = run.last = 1;
    run.scale_generation = 1;
    REQUIRE(potal_paired_resident_issue(session, &run) == POTAL_OK);
    REQUIRE(potal_paired_fence(session) == POTAL_OK);
    potal_resident_ws_readback readback{};
    readback.rows = readback.columns = readback.stride = 16;
    readback.epochs[0] = epoch_ref;
    readback.sequences[0] = 1;
    potal_resident_ws_ref receipt{};
    REQUIRE(potal_paired_resident_readback_issue(session, &readback, &receipt) == POTAL_OK);
    const int32_t *data = nullptr;
    size_t stride = 0;
    REQUIRE(potal_paired_resident_result(session, receipt, &data, &stride) == POTAL_ERR_BUSY);
    REQUIRE(potal_paired_fence(session) == POTAL_OK);
    REQUIRE(potal_paired_resident_result(session, receipt, &data, &stride) == POTAL_OK && stride == 16);
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) {
            int32_t expected = 0;
            for (unsigned k = 0; k < 16; ++k)
                expected += a_value(i, k) * b_value(k, j);
            REQUIRE(data[i * stride + j] == expected);
        }
    for (unsigned column = 0; column < 16; ++column)
        REQUIRE(potal_paired_scale_release(session, 0, 1, column) == POTAL_OK);
    REQUIRE(potal_paired_resident_retire(session, resident) == POTAL_OK);
    for (unsigned i = 0; i < 6; ++i) {
        REQUIRE(npu_buffer_unregister(&bindings.sender, 101 + i) == NPU_OK);
        REQUIRE(npu_buffer_unregister(&bindings.receiver, 101 + i) == NPU_OK);
    }
    REQUIRE(potal_protocol_resident_close(&client, &session) == POTAL_OK && !session);
    REQUIRE(potal_protocol_close(&client) == NPU_OK);
    std::puts("managed resident six-pool binding, MVIN, extended run, INT32 receipt and completion gate "
              "match independent scalar golden");
}
#else
void resident_numerical() {
    fixture f(POTAL_PROTOCOL_CAP_RESIDENT);
    potal_paired_session *session = nullptr;
    REQUIRE(potal_protocol_resident_open(&f.client, &session) == POTAL_ERR_UNSUPPORTED);
    REQUIRE(!session && !f.client.paired);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts("resident geometry unsupported: rejected without creating a checked session");
}
#endif
