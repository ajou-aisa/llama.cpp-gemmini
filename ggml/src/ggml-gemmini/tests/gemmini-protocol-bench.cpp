// Native host delivery cost only: neither FPGA timing nor target CPU cycles.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>
#include "gemmini.h"
#include "gemmini_protocol.h"

namespace {
constexpr size_t commands = 20000;

uint64_t digest(const std::vector<gemmini_record_t> &records, size_t count) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < count; ++i) {
        const auto &r = records[i];
        const uint64_t values[] = {
            uint64_t(r.kind), r.command.funct, r.command.xd, r.command.xs1,
            r.command.xs2, r.command.rs1, r.command.rs2,
            uint64_t(r.has_response), uint64_t(r.status)};
        for (uint64_t value : values) {
            for (unsigned byte = 0; byte < 8; ++byte) {
                hash = (hash ^ uint8_t(value)) * UINT64_C(1099511628211);
                value >>= 8;
            }
        }
    }
    return hash;
}

bool trial(bool protocol_enabled, double &ns, uint64_t &hash) {
    std::vector<gemmini_record_t> records(commands + 1);
    gemmini_recorder_t recorder;
    gemmini_recorder_init(&recorder, records.data(), records.size());
    gemmini_protocol_t protocol;
    const gemmini_transport_t *transport = &recorder.transport;
    if (protocol_enabled) {
        if (gemmini_protocol_init(&protocol, gemmini_hw_config_build(), transport) != GEMMINI_OK)
            return false;
        transport = &protocol.transport;
    }
    gemmini_command_t command;
    const gemmini_flush_desc_t flush{false};
    if (gemmini_encode_flush(&flush, &command) != GEMMINI_OK) return false;
    const auto begin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < commands; ++i) {
        command.rs1 = i & 1;
        if (gemmini_issue(transport, &command, nullptr) != GEMMINI_OK) return false;
    }
    if (gemmini_drain(transport) != GEMMINI_OK) return false;
    const auto end = std::chrono::steady_clock::now();
    ns = std::chrono::duration<double, std::nano>(end - begin).count() / commands;
    if (recorder.count != commands + 1) return false;
    hash = digest(records, recorder.count);
    return !protocol_enabled || gemmini_protocol_close(&protocol) == GEMMINI_OK;
}
} // namespace

int main() {
    std::array<double, 7> direct{}, protocol{};
    uint64_t expected = 0;
    for (size_t i = 0; i < direct.size(); ++i) {
        uint64_t a, b;
        if (!trial(false, direct[i], a) || !trial(true, protocol[i], b) ||
            a != b || (i && a != expected)) {
            std::fprintf(stderr, "delivery failure or stream mismatch\n");
            return 1;
        }
        expected = a;
    }
    std::sort(direct.begin(), direct.end());
    std::sort(protocol.begin(), protocol.end());
    std::printf("HOST_DELIVERY commands=%zu digest=%016llx direct_ns=%.3f "
                "protocol_ns=%.3f ratio=%.3f trace=off\n",
                commands, static_cast<unsigned long long>(expected),
                direct[3], protocol[3], protocol[3] / direct[3]);
    return 0;
}
