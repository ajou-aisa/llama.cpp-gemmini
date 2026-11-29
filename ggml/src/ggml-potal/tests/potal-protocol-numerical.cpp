#include "potal-protocol-support.hpp"

void numerical() {
#ifndef POTAL_W4A4
    uint64_t caps = D == 32 ? POTAL_PROTOCOL_CAP_QUEUE : 0;
#else
    uint64_t caps = 0;
#endif
    fixture f(caps);
    potal_paired_session *s = nullptr;
    REQUIRE(potal_protocol_paired_open(&f.client, &s) == POTAL_OK);
    REQUIRE(potal_protocol_scale_write(&f.client, 0, 1, 0, 0) == POTAL_ERR_BUSY);
    REQUIRE(potal_paired_tlb_flush(s) == POTAL_OK);
    REQUIRE(potal_paired_scale_write(s, 0, 1, D, 0) == POTAL_ERR_INVALID_ARGUMENT);
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_paired_scale_write(s, 0, 1, j, 0) == POTAL_OK);
    potal_paired_loop_ws main{};
    main.loop = {f.host.a, f.host.b, nullptr, D, D, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0};
    main.path = POTAL_PAIRED_MAIN;
    REQUIRE(potal_paired_loop_ws_issue(s, &main) == POTAL_OK);
    REQUIRE(npu_buffer_unregister(&f.sender, 10) == NPU_ERROR_BUSY);
    REQUIRE(npu_buffer_release(&f.sender, 1) == NPU_ERROR_BUSY);
    void *visible = nullptr;
    REQUIRE(npu_buffer_sync_from_device(&f.receiver, 4, &visible) == NPU_ERROR_BUSY);
    potal_index_config cfg{};
    cfg.pair = 0;
    cfg.b_sp_base = POTAL_HW_BANK_ROWS - D;
    cfg.j_tiles = 1;
    cfg.source_k_rows = D;
    cfg.active_rows = D;
    // Main B is placed at the rear of the selected bank by LoopMatmul.
    cfg.b_sp_base = 2 * POTAL_HW_BANK_ROWS - D;
    uint32_t indices[D];
    for (unsigned k = 0; k < D; ++k)
        indices[k] = D - 1 - k;
#ifndef POTAL_W4A4
    if (caps) {
        setenv("POTAL_INDEX_QUEUE_FRESH", "1", 1);
        setenv("POTAL_INDEX_QUEUE_BUDGET", "1", 1);
        setenv("POTAL_INDEX_QUEUE_USED", "0", 1);
        potal_index_queue_result result{};
        REQUIRE(potal_index_queue_install(s, &cfg, indices, D, &result) == POTAL_OK);
        REQUIRE(result.raw > UINT32_MAX);
    } else
#endif
    {
        REQUIRE(potal_paired_index_config(s, &cfg) == POTAL_OK);
        for (unsigned k = 0; k < D; ++k) {
            potal_index_write w{k, indices[k]};
            REQUIRE(potal_paired_index_write(s, &w) == POTAL_OK);
        }
    }
    potal_paired_loop_ws residual = main;
    residual.path = POTAL_PAIRED_RESIDUAL;
    residual.resident_b = 1;
    residual.indexed = 1;
    residual.a_offset_tiles = 1;
    residual.loop.a = f.host.residual;
    residual.loop.b = nullptr;
    residual.loop.ldb = 0;
    REQUIRE(potal_paired_loop_ws_issue(s, &residual) == POTAL_OK);
    potal_acc_readback cm{0, 1, 1, 0, 0, f.host.main_c, D}, cr{1, 1, 1, 0, 0, f.host.residual_c, D};
    REQUIRE(potal_paired_acc_readback_issue(s, &cm) == POTAL_OK);
    REQUIRE(potal_paired_acc_readback_issue(s, &cr) == POTAL_OK);
    REQUIRE(npu_buffer_sync_from_device(&f.sender, 4, &visible) == NPU_ERROR_BUSY);
    REQUIRE(potal_paired_fence(s) == POTAL_OK);
    REQUIRE(npu_buffer_sync_from_device(&f.receiver, 4, &visible) == NPU_OK && visible == f.target.main_c);
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j) {
            int32_t gm = 0, gr = 0;
            for (unsigned k = 0; k < D; ++k) {
                gm += a_value(i, k) * b_value(k, j);
                gr += r_value(i, k) * b_value(D - 1 - k, j);
            }
            REQUIRE(f.target.main_c[i * D + j] == gm);
            REQUIRE(f.target.residual_c[i * D + j] == gr);
            REQUIRE(f.host.main_c[i * D + j] == 0 && f.host.residual_c[i * D + j] == 0);
        }
    REQUIRE(f.emu.errors.empty());
    REQUIRE(f.emu.a_dram == (uintptr_t)f.target.residual && f.emu.b_dram == 0);
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_paired_scale_release(s, 0, 1, j) == POTAL_OK);
    REQUIRE(potal_protocol_paired_close(&f.client, &s) == POTAL_OK && !s);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    REQUIRE(npu_buffer_unregister(&f.sender, 10) == NPU_OK);
    std::puts("paired Main/Residual INT32, indexed B reuse, own backing and completion "
              "gating passed");
}
void direct_numerical() {
    fixture f;
    f.emu.ordinary_mode = true;
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_protocol_scale_write(&f.client, 0, 1, j, 0) == POTAL_OK);
    potal_gemm_ws gemm{f.host.a, f.host.b, f.host.main_c, D, D, D, D, D, D, 0, 1, 1, 0};
    REQUIRE(potal_protocol_gemm_ws_issue(&f.client, &gemm) == POTAL_OK);
    REQUIRE(potal_protocol_tlb_flush(&f.client) == POTAL_ERR_BUSY);
    REQUIRE(potal_protocol_gemm_ws_issue(&f.client, &gemm) == POTAL_ERR_BUSY);
    void *visible = nullptr;
    REQUIRE(npu_buffer_sync_from_device(&f.receiver, 4, &visible) == NPU_ERROR_BUSY);
    REQUIRE(potal_protocol_fence(&f.client) == POTAL_OK);
    REQUIRE(npu_buffer_sync_from_device(&f.receiver, 4, &visible) == NPU_OK);
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j) {
            int32_t expected = 0;
            for (unsigned k = 0; k < D; ++k)
                expected += a_value(i, k) * b_value(k, j);
            REQUIRE(f.target.main_c[i * D + j] == expected);
        }
    potal_loop_ws loop{f.host.a, f.host.b, f.host.main_c, D, D, D, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0};
    REQUIRE(potal_protocol_loop_ws_issue(&f.client, &loop) == POTAL_OK);
    REQUIRE(potal_protocol_drain(&f.client) == NPU_OK);
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_protocol_scale_release(&f.client, 0, 1, j) == POTAL_OK);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    std::puts("direct checked GEMM and ordinary LOOP_WS select protocol transport and match scalar golden");
}
void stream_numerical() {
    if (D != 32)
        return;
    fixture f(POTAL_PROTOCOL_CAP_STREAM);
    potal_paired_session *s = nullptr;
    REQUIRE(potal_protocol_paired_open(&f.client, &s) == POTAL_OK);
    potal_stream_config config{};
    config.weight = {f.host.b, D, D, D, AB};
    config.main = {f.host.a, AB, D};
#ifdef POTAL_W4A4
    config.main.stride = D / 2;
#endif
    config.counter = potal_protocol_counter;
    REQUIRE(potal_paired_stream_begin(s, &config) == POTAL_OK);
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_paired_scale_write(s, 0, 1, j, 0) == POTAL_OK);
    potal_h2_panel panel{};
    panel.k_tiles = panel.j_tiles = panel.main_i_tiles = panel.readers = 1;
    potal_h2_ref ref{};
    REQUIRE(potal_paired_stream_panel_begin(s, &panel, &ref) == POTAL_OK);
    potal_paired_loop_ws main{};
    main.loop = {f.host.a, f.host.b, nullptr, D, D, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0};
    REQUIRE(potal_paired_stream_loop_issue(s, ref, 0, &main) == POTAL_OK);
    REQUIRE(potal_paired_stream_wait_pair(s, ref) == POTAL_OK);
    // Pair-local completion never publishes the registry globally.
    void *visible = nullptr;
    REQUIRE(npu_buffer_sync_from_device(&f.receiver, 4, &visible) == NPU_ERROR_BUSY);
    REQUIRE(potal_paired_fence(s) == POTAL_OK);
    potal_acc_readback readback{0, 1, 1, 0, 0, f.host.main_c, D};
    REQUIRE(potal_paired_acc_readback_issue(s, &readback) == POTAL_OK);
    REQUIRE(potal_paired_fence(s) == POTAL_OK);
    for (unsigned i = 0; i < D; ++i)
        for (unsigned j = 0; j < D; ++j) {
            int32_t expected = 0;
            for (unsigned k = 0; k < D; ++k)
                expected += a_value(i, k) * b_value(k, j);
            REQUIRE(f.target.main_c[i * D + j] == expected);
        }
    for (unsigned j = 0; j < D; ++j)
        REQUIRE(potal_paired_scale_release(s, 0, 1, j) == POTAL_OK);
    REQUIRE(potal_paired_stream_panel_retire(s, ref) == POTAL_OK);
    REQUIRE(potal_paired_stream_end(s) == POTAL_OK);
    REQUIRE(potal_protocol_paired_close(&f.client, &s) == POTAL_OK);
    REQUIRE(potal_protocol_close(&f.client) == NPU_OK);
    REQUIRE(f.emu.errors.empty());
    std::puts("stream capability/controls, static LOAD strides, real Main/readback and pair-local versus "
              "global completion passed");
}
