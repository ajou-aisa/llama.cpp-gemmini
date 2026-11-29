#pragma once
#include "potal_protocol.h"
#include "support/paired-h2-emulator.hpp"
#ifdef POTAL_W4A4
#include "potal-int4.h"
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#define REQUIRE(x)                                                                                           \
    do {                                                                                                     \
        if (!(x)) {                                                                                          \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                             \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)
constexpr unsigned D = POTAL_HW_DIM;
constexpr size_t AB = D * D;
struct alignas(256) memory {
    int8_t a[AB], residual[AB], b[AB];
    int32_t main_c[AB], residual_c[AB];
};
inline void digit(int8_t *p, unsigned row, unsigned col, int value) {
#ifdef POTAL_W4A4
    potal_int4_set(reinterpret_cast<uint8_t *>(p) + row * D / 2, col, (int8_t)value);
#else
    p[row * D + col] = (int8_t)value;
#endif
}
inline int a_value(unsigned row, unsigned k) {
    return int((row + 2 * k) % 7) - 3;
}
inline int b_value(unsigned k, unsigned col) {
    return int((3 * k + col) % 5) - 2;
}
inline int r_value(unsigned row, unsigned k) {
    return int((2 * row + k) % 5) - 2;
}
struct adapter_model : potal_test::h2_emulator {
    potal_test::emulator ordinary;
    bool ordinary_mode = false;
    static potal_status issue(void *context, const potal_paired_cmd_record *r) {
        auto &e = *static_cast<adapter_model *>(context);
        if (e.ordinary_mode) {
            if (r->funct == POTAL_FUNCT_SCALE_WRITE)
                return e.ordinary.write(r->rs1 & 255, (r->rs1 >> 8) & 255, (r->rs1 >> 16) & 63,
                                        (uint32_t)r->rs2);
            if (r->funct == POTAL_FUNCT_SCALE_RELEASE)
                return e.ordinary.release(r->rs1 & 255, (r->rs1 >> 8) & 255, (r->rs1 >> 16) & 63);
            if (r->funct == POTAL_FUNCT_FENCE)
                return potal_test::emulator::op_fence(&e.ordinary);
            if (r->funct == POTAL_FUNCT_LOOP_WS && !(r->rs1 & (UINT64_C(1) << 61))) {
                potal_loop_ws l{};
                l.a = reinterpret_cast<const int8_t *>(e.a_dram);
                l.b = reinterpret_cast<const int8_t *>(e.b_dram);
                l.c = reinterpret_cast<int32_t *>(e.c_dram);
                l.lda = e.a_stride;
                l.ldb = e.b_stride;
                l.ldc = e.c_stride_elems;
                l.i_tiles = e.bounds_rs2 & 65535;
                l.j_tiles = (e.bounds_rs2 >> 16) & 65535;
                l.k_tiles = (e.bounds_rs2 >> 32) & 65535;
                l.pad_i = e.bounds_rs1 & 65535;
                l.pad_j = (e.bounds_rs1 >> 16) & 65535;
                l.pad_k = (e.bounds_rs1 >> 32) & 65535;
                l.scale_base = (r->rs1 >> 21) & 65535;
                l.scale_generation = (r->rs1 >> 37) & 255;
                l.passes_per_block = (r->rs1 >> 45) & 65535;
                l.flags = (r->rs1 & 1) ? POTAL_GEMM_ACCUMULATE : 0;
                return potal_test::emulator::op_loop(&e.ordinary, &l);
            }
        }
        return e.command(*r);
    }
    potal_paired_sink protocol_consumer() {
        return {issue, this, on_queue};
    }
    static potal_status counter(void *context, const potal_paired_cmd_record *r, uint64_t *value) {
        if (r->rs1 == POTAL_PREFETCH_OBSERVATION_TAG) {
            *value = POTAL_PREFETCH_OBSERVATION_CAPABILITY;
            return POTAL_OK;
        }
        return on_counter(context, r, value);
    }
};
struct packet_observer {
    npu_endpoint_t *endpoint = nullptr;
    uint64_t trace_id = 0;
    uint8_t has_trace = 0;
    static npu_status_t exchange(void *context, const uint8_t *bytes, size_t size,
                                 uint8_t *reply, size_t capacity, size_t *reply_size) {
        auto &observer = *static_cast<packet_observer *>(context);
        npu_message_t message{};
        const auto status = npu_decode(bytes, size, &message);
        if (status != NPU_OK) return status;
        if (message.kind == NPU_MESSAGE_COMMAND) {
            observer.trace_id = message.body.command.trace_id;
            observer.has_trace = message.body.command.has_trace;
        }
        return npu_endpoint_exchange(observer.endpoint, bytes, size, reply, capacity, reply_size);
    }
};
struct fixture {
    memory host{}, target{};
    npu_registry_t sender{}, receiver{};
    adapter_model emu;
    potal_protocol_client client{};
    potal_protocol_receiver endpoint{};
    packet_observer observer{};
    explicit fixture(uint64_t caps = 0) {
        npu_registry_init(&sender);
        npu_registry_init(&receiver);
        for (unsigned i = 0; i < D; ++i)
            for (unsigned j = 0; j < D; ++j) {
                digit(host.a, i, j, a_value(i, j));
                digit(host.b, i, j, b_value(i, j));
                digit(host.residual, i, j, r_value(i, j));
                digit(target.a, i, j, a_value(i, j));
                digit(target.b, i, j, b_value(i, j));
                digit(target.residual, i, j, r_value(i, j));
            }
        void *h[] = {host.a, host.residual, host.b, host.main_c, host.residual_c};
        void *t[] = {target.a, target.residual, target.b, target.main_c, target.residual_c};
        for (unsigned i = 0; i < 5; ++i) {
            uint32_t access = i < 3 ? NPU_BUFFER_READ : NPU_BUFFER_WRITE;
            size_t size = i < 3 ? AB : AB * sizeof(int32_t);
            REQUIRE(npu_buffer_register(&sender, i + 1, h[i], size, UINT64_C(0x100000) + i * 65536, access,
                                        NPU_ADDRESS_SIMULATOR) == NPU_OK);
            REQUIRE(npu_buffer_register(&receiver, i + 1, t[i], size, UINT64_C(0x100000) + i * 65536, access,
                                        NPU_ADDRESS_SIMULATOR) == NPU_OK);
            if (i < 3) {
                REQUIRE(npu_buffer_sync_to_device(&sender, i + 1) == NPU_OK);
                REQUIRE(npu_buffer_sync_to_device(&receiver, i + 1) == NPU_OK);
            }
        }
        REQUIRE(npu_buffer_view(&sender, 10, 1, 0, AB, NPU_BUFFER_READ) == NPU_OK);
        REQUIRE(npu_buffer_view(&receiver, 10, 1, 0, AB, NPU_BUFFER_READ) == NPU_OK);
        potal_paired_sink sink = emu.protocol_consumer();
        REQUIRE(potal_protocol_receiver_init(&endpoint, 7, &receiver, caps, &sink, adapter_model::counter) ==
                NPU_OK);
        observer.endpoint = &endpoint.endpoint;
        const npu_transport_t transport{&observer, packet_observer::exchange};
        REQUIRE(potal_protocol_client_init(&client, 7, &sender, caps, transport) == NPU_OK);
        REQUIRE(potal_protocol_open(&client, 1, 3, nullptr) == NPU_OK);
    }
};

void numerical();
void direct_numerical();
void resident_numerical();
void stream_numerical();
void counter_paths();
void rejected_paired_cleanup();
void controls_and_failures();
