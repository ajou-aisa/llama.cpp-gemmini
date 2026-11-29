# Transport, response and completion

The common interface keeps protocol delivery separate from architecture
semantics. `npu_reply_t.status` reports protocol/config/transport/execution/
completion errors. `response.execution_status` carries a negative backend
software result. `response.value` carries the unchanged hardware register
word, including ordinary PoTAL rejection statuses and full64 counters.

`accepted` acknowledges command delivery by the consumer; it is not proof
that the hardware admitted the requested operation. For a responding PoTAL
command, the raw status supplies that architecture-specific admission result.
`completed` may be set only after the consumer proves all earlier accelerator
work and DMA are complete. A status reply alone is not that proof.

## Generic drain versus ISA FENCE

Gemmini DRAIN is a runtime control message that calls the existing drain.
It is not an invented funct7. PoTAL FENCE is an actual responding instruction.
An accepted Scale Release may also be an existing global drain point.
The adapter must inspect the raw completion status before advertising
completion or releasing pins. CLOSE never adds an implicit drain.

## Ordering and ownership

The caller owns device, endpoint and registries and serializes their use.
There is one active session per endpoint, one physical ownership domain per
endpoint, and no global mutable transport selection.

The endpoint validates every identity and consumes its order before invoking
the consumer. Replaying the bytes after a lost reply cannot execute the same
instruction twice. A new live session cannot silently steal the device.

OPEN compares configurations without issuing hardware work. A correlated
OPEN rejection is reusable. A lost OPEN reply is ambiguous and quarantines
the client because ownership may already have changed at the receiver.

## Failure handling

- A pure local encode/config rejection has no instruction side effect.
- Once an exchange may have reached the endpoint, a missing, malformed or
  mismatched reply quarantines the client and its registry.
- A failing consumer or completion callback quarantines the endpoint.
- No automatic retry, credit refund, forced close or invented completion is
  performed after uncertain delivery.
- Ordinary raw hardware rejection remains a raw status so the existing
  checked PoTAL state machine can apply its own failure/fence rules.
- Unsupported capabilities are rejected, never silently ignored.

Successful completion opens the visibility gate, but acquisitions remain
explicit references until released. Quarantined objects/backing cannot be
discarded or reinitialized as a substitute for external recovery proof.

There is no implemented recovery/reset operation in this Phase 4 subset.
Physical hardware execution and target timing are separate verification gates.
