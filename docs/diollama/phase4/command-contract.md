# ISA delivery contract

Common delivery preserves two different architecture contracts:

| Architecture ID | ISA ID | Reference |
|---:|---:|---|
| 1 Gemmini | 1 | gemmini-aisa 185293e8 |
| 2 PoTAL | 2 | chipyard-aisa fab3d262 |

These numeric IDs name simulator contracts. They are not physical firmware
version counters. Existing generated manifests retain the descriptive
revision strings.

## Fields that must survive delivery

Opcode 0x7b, funct7, xd/xs1/xs2 and both complete 64-bit operands are preserved.
Only architecture-defined DMA addresses are relocated; the caller's original
encoded command remains unchanged. Command and order IDs are monotonic within
one session. OPEN uses ID 1, so its first instruction uses ID 2.

A native C encoder does not know CPU register numbers. It leaves CPU context
absent. A future real CPU bridge may preserve the original instruction/hart
or maintain its own command-ID to writeback mapping. Do not fabricate rd
or turn a software status response into an architectural register write.

## Gemmini

The adapter accepts the commands exposed by the existing standalone API:
CONFIG; MVIN/MVIN2/MVIN3; MVOUT; PRELOAD/COMPUTE; FLUSH; LOOP_WS and its five
configuration commands; and COUNTER.

- CONFIG and ordinary compute commands use NONE replies.
- COUNTER uses VALUE64, including values above INT64_MAX.
- Generic DRAIN calls the existing transport drain exactly once.
- Local rows, CONFIG bits, counter selectors and control words are not
  interpreted as host pointers.
- The existing 52 full-stream golden CASEs remain the source of command,
  count, ordering and drain expectations.

The separate FP32 SDK overlay does not use this API. Selecting the new
protocol option for that lane is explicitly unsupported.

## PoTAL

Preserved extension groups include Scale 23/24, responding FENCE 25, Index
26/27, Resident View 28, LDB_ONLY 29, STREAM 30 and optional Queue 32..37.
GuardFence 37 must not be truncated from a generic full-width packet.
The adapter's deployment capabilities and the checked API's geometry checks
both apply; advertising a capability does not override the checked API.

Status, counter and Queue reply classes are distinct:

- STATUS retains the hardware register word. Existing PoTAL code validates
  its ordinary status range.
- VALUE64 retains counter and Queue words without a potal_status cast.
- Negative software errors use `execution_status`, not the raw register word.

W4 LOOP_WS has an admission response. W8 ordinary LOOP_WS does not; its
responding resident/paired forms retain their existing behavior.
Paired commands, observation/resident/hw-trace counters and Queue callbacks
are separate delivery boundaries and must all use the selected context.

## Trace and time

Trace correlation is optional metadata, never an input to ISA execution.
No host wall-clock sample, native CPU cycle count or raw hardware counter
becomes a simulator tick by serialization. Trace-off direct RoCC execution
does not traverse the codec.
