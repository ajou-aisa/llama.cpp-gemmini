# Standalone NPU protocol

`npu_protocol.h` is the C11 public interface. `npu-protocol` links only the C
standard library and can be built directly or added with `add_subdirectory`.
No GGML, generated NPU header, architecture backend, or simulator is required.
The protocol path is opt-in; existing hardware transports are unchanged.

Objects are caller-owned, with no dynamic allocation or process-global state.
Callers serialize access to each device, endpoint, and registry. One endpoint
represents one physical ownership domain, and permits one active session.
Separate endpoint objects must not wrap the same physical device unless an
external owner already serializes them.

The consumer interface invokes an existing recorder or functional/hardware
transport. It does not decode an ISA, tile work, or invent CPU registers.
`npu_session_issue` assigns session/device/issuer and monotonically increasing
command/order identifiers; all other logical command fields survive the codec.
The first identifier is reserved for OPEN, so the first issued command uses 2.
Session identifiers are positive and strictly increasing per endpoint lifetime;
command and order identifiers start again at 1 on each OPEN. Issuer identifiers
are application-defined ownership labels, not operating-system thread IDs.

An issue callback returns a protocol-domain status and a response containing
the raw hardware register value. `execution_status` separately preserves a
negative architecture software API status. A command without a register
response uses NONE and value zero even when execution_status is negative.
Acceptance is not completion: an accepted command retains device ownership
and registered memory until successful completion. The callback may set
`completed=1` only when it knows all previous accelerator and DMA work is
complete. For PoTAL this can be the existing responding ISA FENCE, after
checking its raw hardware status. A failed FENCE returns
`NPU_ERROR_COMPLETION`, retaining the raw value. Generic DRAIN is a separate
control operation invoking the consumer's drain callback, never a synthesized
ISA instruction. CLOSE rejects outstanding work or acquired buffers and
does not drain.

Any ambiguous exchange, malformed reply, mismatched correlation, execution
failure, or completion failure quarantines the client and its registry.
Neither retries nor cleanup drains are attempted. A failed consumer call also
quarantines the endpoint. An endpoint consumes ordering identity before
dispatch; replaying a lost-reply request never dispatches it again. An OPEN
rejection with a valid correlated reply has no consumer effect and leaves the
client reusable. A lost OPEN reply is ambiguous and quarantines it.
There is deliberately no reset/unquarantine API: an architecture-specific
recovery operation must first prove that the device cannot access memory.
Reinitializing or discarding a quarantined object does not supply that proof.

## Configuration

OPEN compares every physical hardware identity field independently and returns
a bit for every mismatch; `npu_config_field_name` names those bits. SPAD and ACC
`rows` are per bank, while `total_rows` must equal `banks * rows` without
overflow. `output_bits` describes the externally readable result width.
Packing, metadata capacities, and capabilities are hardware identity.
Compiler names, source hashes, and transport/build provenance are deliberately
absent. Numeric architecture/ISA IDs belong to the adapter contract, and a
structurally valid configuration does not claim that a particular backend
implements every capability.

## Memory contract

Registrations pair an explicit ID and synthetic address span with a local
backing pointer. Root spans cannot overlap, including their local backing;
overlap is represented by explicit views with reduced/equal permissions.
Zero, overflow, out-of-bounds access, and unknown IDs are rejected.
`npu_buffer_address` translates ID + offset to the synthetic wire address.
`npu_buffer_resolve` maps a synthetic address to that receiver's local backing.
Receivers need matching synthetic spans bound to their own storage. Source
host pointers never enter registration messages: this subset has no wire
registration or payload-copy messages.

For shared/local coherent backing, publish input writes with
`npu_buffer_sync_to_device`, acquire source and destination lifetimes before
issuing their DMA commands, then wait for successful completion. Retrieve
outputs through `npu_buffer_sync_from_device`, release acquisitions, and
unregister views before parents. Acquisitions are explicit references and
remain held after completion until release. Every outstanding command
conservatively blocks release, unregistration, and CPU sync for the whole
device registry, including aliases. Writes invalidate visibility of every
overlapping view. Successful completion makes output sync available; a failed
drain leaves all ownership and visibility gates closed.

These APIs gate access through the registry; they cannot prevent a caller
from dereferencing a pointer it already owns. They do not copy output between
separate process memories. A production RPC/shared-memory service, cache
maintenance on noncoherent hardware, guest translation, and payload transfer
are outside this subset. The adapter classifies DMA operands and validates the
entire strided span before issuing anything. Local rows, NULL/reuse sentinels,
zero-fill operands, and immediate values never go through generic relocation.

## Wire schema 1

All integers use explicit little endian field encoding. There is no native
struct/padding serialization. Frames have an exact type-specific size, bounded
by `NPU_FRAME_MAX` (256). Decode leaves its output unchanged on failure.

The 16-byte header contains ASCII `NPUP` at offsets 0..3, schema version u16 at
4, message kind u8 at 6, zero reserved u8 at 7, total frame length u32 at 8,
and CRC32 u32 at 12. CRC uses reflected IEEE polynomial `0xedb88320`, initial
and final XOR `0xffffffff`, over header bytes 0..11 followed by payload bytes
16..end (the stored CRC bytes are excluded). This detects accidental payload
corruption; it is not authentication.

Every payload begins with session_id, command_id, and order_id as u64,
followed by device_id and issuer_id as u32 (32 bytes).

| Message | Size | Fields after identity, in wire order |
|---|---:|---|
| COMMAND (1) | 96 | architecture/isa_revision u16; opcode/funct7/xd/xs1/xs2/response_kind/has_trace/has_cpu_context u8; rs1/rs2/trace_id/cpu_hart_id u64; cpu_instruction u32 |
| CONTROL (2) | 113 | operation u8; configuration (64 bytes) |
| REPLY (3) | 76 | protocol status u32; response kind/accepted/completed/zero-reserved u8; execution_status signed two's-complement i32; raw value u64; mismatch_fields u64 |

Configuration order: architecture/isa_revision/input_bits/weight_bits/
accumulator_bits/output_bits as u16, followed by dimension/spad_banks/
spad_rows/spad_total_rows/acc_banks/acc_rows/acc_total_rows/dma_max_bytes/
packing_abi/index_capacity/scale_capacity as u32, and capabilities as u64.
CLOSE and DRAIN carry all-zero configuration bytes. Disabled trace and CPU
context fields must be zero. `xd` must match a non-NONE response kind.
Responses are correlated against every identity field and response kind.

## Standalone checks

From WSL, the requested isolated build is:

```sh
taskset -c 7 nice -n19 cmake \
  -S /mnt/c/Users/mojoi/Projects/SoCmulator/llama.cpp/ggml/src/ggml-npu-protocol \
  -B "$HOME/.cache/socmulator-phase4-20261127/protocol-core" \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_FLAGS=-Werror -DCMAKE_CXX_FLAGS=-Werror
taskset -c 7 nice -n19 cmake \
  --build "$HOME/.cache/socmulator-phase4-20261127/protocol-core" --parallel 1
taskset -c 7 nice -n19 ctest \
  --test-dir "$HOME/.cache/socmulator-phase4-20261127/protocol-core" \
  --output-on-failure
```

Tests exercise literal little endian byte examples, every-byte corruption,
truncation and semantic malformation, full-width hardware/software responses,
individual configuration mismatches, endpoint ownership/order, lost replies,
failed completion quarantine, paired backing resolution, aliases/bounds/
overflow, in-flight unregistration, and completion-gated output visibility.
C and C++ callers both link the same C library.
