#include <stdio.h>
#include <string.h>
#include "gemmini.h"
#include "gemmini_protocol.h"

static int failures;
static void expect(int valid, const char *name) {
    if (!valid) {
        fprintf(stderr, "FAIL %s\n", name);
        ++failures;
    }
}

static gemmini_command_t flush_command(void) {
    const gemmini_flush_desc_t descriptor = {false};
    gemmini_command_t command;
    if (gemmini_encode_flush(&descriptor, &command) != GEMMINI_OK)
        ++failures;
    return command;
}

static void responses_and_drain(void) {
    gemmini_record_t records[8];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    uint64_t response = 0;
    const gemmini_command_t flush = flush_command();
    gemmini_recorder_init(&recorder, records, 8);
    recorder.response_value = UINT64_C(0xfedcba9876543210);
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "initialize");
    expect(gemmini_issue(&protocol.transport, &flush, &response) == GEMMINI_ERR_RESPONSE,
           "reject fabricated non-xd response");
    expect(recorder.count == 0, "rejection has no receiver side effect");
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_OK, "flush");
    expect(gemmini_counter_read(&protocol.transport, 2, &response) == GEMMINI_OK,
           "counter crosses protocol");
    expect(response == UINT64_C(0xfedcba9876543210), "counter keeps all 64 bits");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_ERR_TRANSPORT,
           "close refuses outstanding commands");
    expect(gemmini_drain(&protocol.transport) == GEMMINI_OK, "drain crosses protocol");
    expect(recorder.count == 3 && records[0].kind == GEMMINI_RECORD_ISSUE &&
           records[1].has_response && records[2].kind == GEMMINI_RECORD_DRAIN,
           "ordered issue response and exactly one drain");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_OK, "close after drain");
}

static void receiver_local_addresses(void) {
    uint8_t source[16], target[16];
    gemmini_record_t records[4];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    gemmini_command_t command;
    const gemmini_config_ld_desc_t load = {4, UINT32_C(0x3f800000), false, 16, 1, 0};
    gemmini_mvin_desc_t move = {0, (uintptr_t)(source + 4), 7, 4, 2};
    size_t i;
    for (i = 0; i < sizeof(source); ++i) source[i] = (uint8_t)(3 + i);
    memset(target, 0, sizeof(target));
    gemmini_recorder_init(&recorder, records, 4);
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "memory initialize");
    expect(gemmini_protocol_register(&protocol, 1, source, target, sizeof(source),
            UINT64_C(0x100000000), NPU_BUFFER_READ) == GEMMINI_OK, "explicit backing pair");
    expect(gemmini_encode_config_ld(&load, &command) == GEMMINI_OK, "encode load");
    expect(gemmini_issue(&protocol.transport, &command, NULL) == GEMMINI_OK, "load config");
    expect(gemmini_encode_mvin(&move, &command) == GEMMINI_OK, "encode mvin");
    expect(gemmini_issue(&protocol.transport, &command, NULL) == GEMMINI_OK, "mvin");
    expect(recorder.count == 2 && records[1].command.rs1 == (uintptr_t)(target + 4),
           "receiver uses own backing plus offset");
    expect(records[1].command.rs2 == command.rs2, "local row and shape are unchanged");
    expect(command.rs1 == (uintptr_t)(source + 4), "original command remains unchanged");
    expect(memcmp(source, target, sizeof(source)) == 0, "input publication copies backing once");
    expect(gemmini_protocol_unregister(&protocol, 1) == GEMMINI_ERR_TRANSPORT,
           "cannot release in-flight input");
    expect(gemmini_drain(&protocol.transport) == GEMMINI_OK, "memory drain");
    expect(gemmini_protocol_unregister(&protocol, 1) == GEMMINI_OK, "release after drain");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_OK, "memory close");
}

static void invalid_dma_span(void) {
    uint8_t source[16] = {0}, target[16] = {0};
    gemmini_record_t records[4];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    gemmini_command_t command;
    const gemmini_config_ld_desc_t load = {8, UINT32_C(0x3f800000), false, 16, 1, 0};
    const gemmini_mvin_desc_t move = {0, (uintptr_t)(source + 12), 0, 8, 2};
    gemmini_recorder_init(&recorder, records, 4);
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "bounds initialize");
    expect(gemmini_protocol_register(&protocol, 1, source, target, sizeof(source),
            UINT64_C(0x100000000), NPU_BUFFER_READ) == GEMMINI_OK, "bounds backing");
    expect(gemmini_encode_config_ld(&load, &command) == GEMMINI_OK, "bounds config");
    expect(gemmini_issue(&protocol.transport, &command, NULL) == GEMMINI_OK, "bounds issue config");
    expect(gemmini_encode_mvin(&move, &command) == GEMMINI_OK, "bounds encode");
    expect(gemmini_issue(&protocol.transport, &command, NULL) == GEMMINI_ERR_INVALID_ARGUMENT,
           "strided extent beyond backing rejected");
    expect(recorder.count == 1, "invalid DMA never reaches consumer");
    expect(gemmini_drain(&protocol.transport) == GEMMINI_OK, "explicit cleanup drain");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_OK, "bounds close");
}

static npu_status_t lost_reply(void *context, const uint8_t *request, size_t size,
    uint8_t *reply, size_t capacity, size_t *reply_size) {
    const npu_status_t status = npu_endpoint_exchange(context, request, size,
                                                     reply, capacity, reply_size);
    return status == NPU_OK ? NPU_ERROR_TRANSPORT : status;
}

static void uncertain_delivery_is_not_retried(void) {
    gemmini_record_t records[4];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    const gemmini_command_t flush = flush_command();
    gemmini_recorder_init(&recorder, records, 4);
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "loss initialize");
    protocol.device.transport.exchange = lost_reply;
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_ERR_TRANSPORT,
           "lost reply reported");
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_ERR_TRANSPORT,
           "sticky failure blocks another issue");
    expect(recorder.count == 1, "uncertain command executes exactly once");
    expect(gemmini_drain(&protocol.transport) == GEMMINI_ERR_TRANSPORT,
           "unknown ownership cannot be cleared by fake drain");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_ERR_TRANSPORT,
           "unknown ownership cannot close");
}

static void receiver_error_is_preserved(void) {
    gemmini_record_t records[4];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    const gemmini_command_t flush = flush_command();
    gemmini_recorder_init(&recorder, records, 4);
    recorder.fail_seq = 0;
    recorder.fail_status = GEMMINI_ERR_CAPACITY;
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "error initialize");
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_ERR_CAPACITY,
           "consumer software status stays separate from hardware value");
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_ERR_TRANSPORT,
           "failed consumer cannot keep issuing");
    expect(recorder.count == 1, "consumer failure stops the stream");
}

typedef struct trace_capture {
    npu_endpoint_t *endpoint;
    uint64_t id;
    uint8_t present;
} trace_capture_t;

static npu_status_t capture_trace(void *context, const uint8_t *request, size_t size,
    uint8_t *reply, size_t capacity, size_t *reply_size) {
    trace_capture_t *capture = context;
    npu_message_t message;
    const npu_status_t status = npu_decode(request, size, &message);
    if (status != NPU_OK) return status;
    if (message.kind == NPU_MESSAGE_COMMAND) {
        capture->id = message.body.command.trace_id;
        capture->present = message.body.command.has_trace;
    }
    return npu_endpoint_exchange(capture->endpoint, request, size, reply, capacity, reply_size);
}

static void immutable_trace_metadata(void) {
    gemmini_record_t records[4];
    gemmini_recorder_t recorder;
    gemmini_protocol_t protocol;
    const gemmini_command_t flush = flush_command();
    gemmini_recorder_init(&recorder, records, 4);
    expect(gemmini_protocol_init(&protocol, gemmini_hw_config_build(),
                                 &recorder.transport) == GEMMINI_OK, "trace initialize");
    trace_capture_t capture = {&protocol.endpoint, 0, 0};
    protocol.device.transport.context = &capture;
    protocol.device.transport.exchange = capture_trace;
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_OK &&
           !capture.present && !capture.id, "trace-off produces absent metadata");
    protocol.trace_captured = 1;
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_OK &&
           capture.present && !capture.id, "captured-empty differs from absent");
    protocol.trace_id = UINT64_C(0xfedcba9876543210);
    expect(gemmini_issue(&protocol.transport, &flush, NULL) == GEMMINI_OK &&
           capture.present && capture.id == protocol.trace_id, "trace preserves immutable full64 identity");
    expect(recorder.count == 3 && records[2].command.rs1 == flush.rs1 &&
           records[2].command.rs2 == flush.rs2, "trace does not alter ISA operands");
    expect(gemmini_drain(&protocol.transport) == GEMMINI_OK, "trace drain");
    expect(gemmini_protocol_close(&protocol) == GEMMINI_OK, "trace close");
}

int main(void) {
    responses_and_drain();
    receiver_local_addresses();
    invalid_dma_span();
    uncertain_delivery_is_not_retried();
    receiver_error_is_preserved();
    immutable_trace_metadata();
    if (failures) return 1;
    puts("GEMMINI_PROTOCOL_TEST PASS");
    return 0;
}
