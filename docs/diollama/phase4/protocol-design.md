# Common protocol design

The canonical implementation is `ggml/src/ggml-npu-protocol`. It is a
standalone C11 library, not a GGML operation dispatcher or a simulator.
Backend adapters consume already encoded instructions. Quantization, tiling,
residual construction, scheduling and reconstruction remain in the backends.

The package has no generated hardware header, architecture SDK, GGML, PyTorch,
TOGSim or gem5 dependency. `npu-protocol` can be built on its own. Gemmini and
PoTAL include the same public header; no cross-repository schema copies exist.

## Logical records

- `npu_command_t`: original ISA operands plus architecture/revision, device,
  issuer, session, command and order identities. An optional trace identity
  and optional genuine CPU instruction context are separate from ISA operands.
- `npu_control_t`: OPEN, CLOSE and DRAIN. These are runtime operations, not
  added hardware funct values.
- `npu_reply_t`: correlated protocol result, raw register response,
  architecture software error and completion information.
- `npu_config_t`: hardware compatibility fields. Build provenance is separate.

One endpoint represents one ownership domain. It admits one active session;
there is no invented hardware queue concurrency. All objects are caller-owned,
externally serialized and allocated outside the command hot path.

## Wire schema 1

Integers are explicitly little endian. Do not copy struct storage or pointers.
The 16-byte header is:

| Offset | Width | Meaning |
|---:|---:|---|
| 0 | 4 | ASCII NPUP |
| 4 | 2 | schema version |
| 6 | 1 | message kind |
| 7 | 1 | zero reserved |
| 8 | 4 | total frame bytes |
| 12 | 4 | IEEE reflected CRC32 |

The CRC covers the complete header/payload except its own four bytes.
It detects corruption; it is not authentication. A future IPC service must
define its own access boundary.

Every payload starts with session, command and order IDs (three u64s), then
device and issuer IDs (two u32s).

| Kind | Exact bytes | Remaining payload |
|---|---:|---|
| COMMAND | 96 | architecture/ISA, opcode/funct/flags/response kind, trace/context flags, rs1/rs2, trace/hart/instruction |
| CONTROL | 113 | operation and 64-byte configuration |
| REPLY | 76 | protocol status, response flags, signed software status, raw64 value, mismatch mask |

`NPU_FRAME_MAX` is 256. Exact lengths, version, reserved fields, CRC,
response/xd pairing and identities are validated before dispatch. Failed
decoding leaves the destination object unchanged. CLOSE/DRAIN configuration
bytes and disabled trace/CPU-context fields must be zero.

The current memory contract uses explicit local registry APIs and synthetic
addresses. It has no wire registration or bulk payload-transfer operation.
That is a declared local/coherent Phase 4 subset, not an RPC implementation.

## Hardware compatibility

OPEN validates and compares architecture, ISA revision, physical input/weight
precision, accumulator/readback width, dimension, SPAD/ACC layout and totals,
DMA limit, packing ABI, metadata capacities and enabled capabilities.
All differing fields are reported as a mask, with names available through
`npu_config_field_name`.

`output_bits` is the externally readable output width, not the internal
systolic array adder width. Compiler identity, transport selection, source
hashes and experiment provenance do not participate in this comparison.
The adapter maps the existing generated configuration; it does not infer
an unsupported physical geometry from a software quantization option.

## Execution modes

The existing direct hardware path remains the default. `NPU_PROTOCOL=ON`
builds adapters and native reference loopback explicitly. RPC and SIM_DEVICE
remain rejected by existing transport configuration. Phase 4 does not provide
cycle timing or a persistent simulator service.
