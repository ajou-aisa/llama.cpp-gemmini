#include "potal-protocol-support.hpp"

void counter_paths() {
    if (D != 32)
        return;
    fixture f;
    f.emu.hw_trace_mode = true;
    potal_paired_session *s = nullptr;
    REQUIRE(potal_protocol_paired_open(&f.client, &s) == POTAL_OK);
    REQUIRE(potal_paired_hw_trace_enable(s, potal_protocol_counter, 1) == POTAL_OK);
    const uint64_t expected = UINT64_C(0xfedcba9876543210);
    f.emu.hw_trace.file.counters[3] = expected;
    uint64_t value = 0;
    REQUIRE(potal_paired_hw_counter(s, UINT64_C(3) << 4, &value) == POTAL_OK && value == expected);
    REQUIRE(potal_paired_observation_begin(s, potal_protocol_counter) == POTAL_OK);
    for (unsigned i = 0; i < 7; ++i)
        f.emu.hw_trace.file.counters[i] = expected + i;
    uint64_t values[7] = {};
    REQUIRE(potal_paired_observation_end(s, values) == POTAL_OK);
    for (unsigned i = 0; i < 7; ++i)
        REQUIRE(values[i] == expected + i);
    REQUIRE(potal_protocol_paired_close(&f.client, &s) == POTAL_OK);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts("separate observation and hardware-trace callbacks preserve arbitrary full64 model counters");
}
void rejected_paired_cleanup() {
#ifdef POTAL_W4A4
    fixture f;
    potal_paired_session *s = nullptr;
    REQUIRE(potal_protocol_paired_open(&f.client, &s) == POTAL_OK);
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_paired_scale_write(s, 0, 1, j, 0) == POTAL_OK);
    f.emu.fail_funct = POTAL_FUNCT_LOOP_WS;
    f.emu.fail_status = POTAL_HW_INVALID_ENCODING;
    potal_paired_loop_ws main{};
    main.loop = {f.host.a, f.host.b, nullptr, D, D, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0};
    REQUIRE(potal_paired_loop_ws_issue(s, &main) == POTAL_HW_INVALID_ENCODING);
    REQUIRE(f.client.last_protocol_status == NPU_OK && !f.client.device.quarantined);
    REQUIRE(potal_paired_session_query(s).outstanding_loops == 0);
    REQUIRE(potal_protocol_paired_close(&f.client, &s) == POTAL_ERR_BUSY && s);
    REQUIRE(potal_paired_fence(s) == POTAL_OK);
    REQUIRE(potal_paired_session_cleanup(s) == POTAL_OK);
    REQUIRE(potal_protocol_paired_close(&f.client, &s) == POTAL_HW_INVALID_ENCODING && !s);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts(
        "definite W4 admission rejection preserves raw status and retains context until real Fence/cleanup");
#endif
}
void controls_and_failures() {
    fixture f;
    npu_registry_t unused_registry{};
    potal_protocol_client unsupported_client{};
    potal_protocol_receiver unsupported_receiver{};
    const uint64_t unknown_capability = UINT64_C(1) << 63;
    REQUIRE(potal_protocol_client_init(&unsupported_client, 7, &unused_registry, unknown_capability,
                                      npu_loopback_transport(&f.endpoint.endpoint)) == NPU_ERROR_UNSUPPORTED);
    REQUIRE(potal_protocol_receiver_init(&unsupported_receiver, 7, &unused_registry, unknown_capability,
                                        nullptr, nullptr) == NPU_ERROR_UNSUPPORTED);
    f.client.trace_id = UINT64_C(0xfedcba9876543210);
    f.client.trace_captured = 1;
    REQUIRE(potal_protocol_tlb_flush(&f.client) == POTAL_OK);
    REQUIRE(f.observer.has_trace && f.observer.trace_id == f.client.trace_id);
    f.client.trace_id = 0;
    REQUIRE(potal_protocol_scale_write(&f.client, 2, 4, D, 0) == POTAL_ERR_INVALID_ARGUMENT);
    REQUIRE(potal_protocol_scale_write(&f.client, 2, 4, 0, 0) == POTAL_OK);
    REQUIRE(potal_protocol_scale_release(&f.client, 2, 4, 0) == POTAL_OK);
    REQUIRE(f.observer.has_trace && !f.observer.trace_id);
    uint64_t raw = 0;
    potal_paired_cmd_record counter{POTAL_FUNCT_COUNTER, 1, POTAL_STREAM_TAG, 0};
    REQUIRE(potal_protocol_counter(&f.client, &counter, &raw) == POTAL_OK);
    REQUIRE(raw == f.emu.stream_capability);
    potal_paired_sink sink = potal_protocol_sink(&f.client);
    const size_t valid_records = f.emu.records.size();
    potal_paired_cmd_record malformed{POTAL_FUNCT_INDEX_WRITE, 257, 0, 0};
    REQUIRE(sink.cmd(sink.ctx, &malformed) == POTAL_ERR_INVALID_ARGUMENT);
    REQUIRE(f.emu.records.size() == valid_records);
    potal_paired_cmd_record null_output{POTAL_FUNCT_MVOUT, 0, 0,
                                        (UINT64_C(1) << 48) | (UINT64_C(1) << 32) | UINT64_C(0xa0000000)};
    REQUIRE(sink.cmd(sink.ctx, &null_output) == POTAL_ERR_INVALID_ARGUMENT);
    potal_paired_cmd_record queue{32, 1, 0, 0};
    REQUIRE(sink.queue(sink.ctx, &queue, &raw) == POTAL_ERR_UNSUPPORTED);
    potal_paired_cmd_record bounds{9, 0, 0, UINT64_C(1) | (UINT64_C(1) << 16) | (UINT64_C(1) << 32)};
    REQUIRE(sink.cmd(sink.ctx, &bounds) == POTAL_OK);
    potal_paired_cmd_record addrs{10, 0, (uintptr_t)f.host.a, (uintptr_t)f.host.b};
    REQUIRE(sink.cmd(sink.ctx, &addrs) == POTAL_OK);
    potal_paired_cmd_record strides{12, 0, AB * 2, D};
    REQUIRE(sink.cmd(sink.ctx, &strides) == POTAL_OK);
    const size_t before = f.emu.records.size();
    potal_paired_cmd_record loop{8, 1, UINT64_C(1) << 20, 0};
    REQUIRE(sink.cmd(sink.ctx, &loop) == POTAL_ERR_INVALID_ARGUMENT);
    REQUIRE(f.client.last_protocol_status == NPU_ERROR_BOUNDS && f.emu.records.size() == before);
    REQUIRE(potal_protocol_fence(&f.client) == POTAL_OK);
    f.emu.fail_funct = POTAL_FUNCT_INDEX_WRITE;
    f.emu.fail_status = POTAL_HW_INVALID_ENCODING;
    potal_paired_cmd_record index{POTAL_FUNCT_INDEX_WRITE, 1, 0, 0};
    REQUIRE(sink.cmd(sink.ctx, &index) == POTAL_HW_INVALID_ENCODING);
    REQUIRE(f.client.last_protocol_status == NPU_OK && !f.client.device.quarantined);
    fixture negative;
    negative.emu.fail_funct = POTAL_FUNCT_INDEX_WRITE;
    negative.emu.fail_status = POTAL_ERR_CAPACITY;
    potal_paired_sink negative_sink = potal_protocol_sink(&negative.client);
    REQUIRE(negative_sink.cmd(negative_sink.ctx, &index) == POTAL_ERR_CAPACITY);
    REQUIRE(negative.client.last_protocol_status == NPU_ERROR_EXECUTION &&
            negative.client.device.quarantined);
    potal_paired_session *reopen = nullptr;
    REQUIRE(potal_protocol_paired_open(&negative.client, &reopen) == POTAL_ERR_BAD_RESPONSE && !reopen);
    REQUIRE(potal_protocol_fence(&f.client) == POTAL_OK);
    f.emu.fail_funct = POTAL_FUNCT_SCALE_RELEASE;
    f.emu.fail_status = POTAL_HW_RELEASE_MISS;
    REQUIRE(potal_protocol_scale_release(&f.client, 9, 1, 0) == POTAL_HW_RELEASE_MISS);
    REQUIRE(f.client.device.quarantined && f.endpoint.endpoint.quarantined);
    void *visible = nullptr;
    REQUIRE(npu_buffer_sync_from_device(&f.sender, 4, &visible) == NPU_ERROR_QUARANTINED);
    REQUIRE(potal_protocol_close(&f.client) == NPU_ERROR_QUARANTINED);
    fixture failed_fence;
    failed_fence.emu.fail_funct = POTAL_FUNCT_FENCE;
    failed_fence.emu.fail_status = POTAL_HW_BAD_COMMAND;
    REQUIRE(potal_protocol_fence(&failed_fence.client) == POTAL_HW_BAD_COMMAND);
    REQUIRE(failed_fence.client.device.quarantined && failed_fence.receiver.quarantined);
    std::puts("direct Scale/flush, full64 counters, unsupported Queue, bounds, Index/release/fence errors "
              "and quarantine passed");
}
