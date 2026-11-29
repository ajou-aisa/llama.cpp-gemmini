# Repository and build integration

The package is intentionally inside llama.cpp so its standalone APIs can use
it without a SoCmulator parent checkout. It has a single source tree:

```text
ggml/src/ggml-npu-protocol           C11 codec/config/session/registry
             ^
             |
       +-----+-----------------------+
       |                             |
gemmini-protocol                 potal-protocol
       |                             |
gemmini-api                     potal-api
       |                             |
existing tiler/PB                existing checked encoders/sinks
```

Dependencies point from optional adapters to the common package and existing
APIs. The package does not import either backend. Numerical common software
does not import hardware API headers. Other repositories can explicitly add
this source package as a CMake subdirectory and link `npu-protocol`; there is
no implicit parent-directory lookup or duplicated schema.

## Selection

`NPU_PROTOCOL` defaults OFF. Enabling it:

- Builds the common package and the selected architecture adapter.
- Routes Gemmini PB execution through the protocol loopback, for synchronous
  and dedicated-issuer execution. REFERENCE selects the functional consumer;
  ROCC selects the physical consumer behind the same protocol wrapper.
- Provides explicit PoTAL client/receiver, direct issue, paired sink, resident
  lifecycle and counter APIs. Callers select them for a complete sequence.
- Connects PoTAL GGML hardware execution to an already-open client attached with
  `ggml_backend_potal_set_protocol` before the first graph compute. The
  application supplies the endpoint and memory binding/completion callbacks.

It does not create a remote simulator or memory service. Existing standalone
direct APIs remain direct. PoTAL GGML hardware execution in a protocol build
requires an attached client; metadata-only graphs need no attachment.
Mixing raw and protocol issuers on the same physical device without a common
external owner is unsupported.

The option requires an enabled NPU. The Gemmini protocol adapter currently
supports the INT8 command API. INT16 CPU reference and the external FP32 SDK
overlay are separate lanes and are explicitly rejected for this option.
PoTAL keeps its existing INT8/INT4 validation and fixed precision per build.
`NPU_TRANSPORT=RPC` and `SIM_DEVICE` remain unimplemented and rejected.
Full Gemmini GGML builds with this option require PARTIAL_SUM. BASELINE has
no protocol execution route and is rejected instead of silently bypassing
the protocol. Standalone API builds still support an explicit consumer.

## Standalone core

```sh
cmake -S ggml/src/ggml-npu-protocol -B build/protocol \
  -DNPU_PROTOCOL_BUILD_TESTS=ON
cmake --build build/protocol --parallel 1
ctest --test-dir build/protocol --output-on-failure
```

This does not configure llama.cpp or need generated NPU parameters.
The core implementation links only the C standard library; its optional
C++ consumer test checks the same public C ABI.

## Standalone Gemmini

```sh
cmake --preset gemmini-int8-d16-reference -B build/gemmini-protocol \
  -DNPU_API_ONLY=ON -DNPU_PROTOCOL=ON
cmake --build build/gemmini-protocol --parallel 1
ctest --test-dir build/gemmini-protocol --output-on-failure \
  -R '^gemmini-(api|encoding|transport|tiling|protocol)-test$'
```

`gemmini_protocol_init` wraps an explicit consumer transport. Register
matching synthetic spans using `gemmini_protocol_register`; pass
`&context.transport` to the existing encoder/tiler. Drain and close the
context before its consumer and backing expire. Do not move/copy an active
self-referencing context.

## PB reference

```sh
cmake --preset gemmini-int8-d32-pb-reference -B build/pb-protocol \
  -DNPU_PROTOCOL=ON -DGGML_GEMMINI_PB_WEIGHT_FORMAT=Q8_0 -DLLAMA_CURL=OFF
```

MXINT8 uses `GGML_GEMMINI_PB_WEIGHT_FORMAT=MXINT8`. Job-owned backing is
registered before the first existing FLUSH. The dedicated issuer receives
both pipeline buffer slots and closes only after the final existing drain.
No extra ISA commands or fences are inserted by closing the protocol.

When `NPU_PROFILING=ON`, PB can capture the existing trace context once on
the producer thread and carry its span identity to the issuer. Actual trace
availability still follows existing `LOG_CYCLE`/semantic-context settings.
Trace OFF does not add TLS capture. Standalone adapters can carry explicitly
provided immutable trace IDs without linking the profiling library.

## PoTAL reference

Reproducible backend checks are:

```sh
bash ggml/src/ggml-potal/tests/protocol-resident-check.sh
bash ggml/src/ggml-potal/tests/protocol-check.sh
bash ggml/src/ggml-potal/tests/protocol-check.sh INT4
```

They use separate build directories and single-job, low-priority native
checks. A protocol receiver owns its consumer binding, while a client owns
the selected session. The existing paired/resident API still owns Scale,
Index and checked execution lifetimes.

Managed resident pools are registered through the trusted
`potal_paired_resident_bind_dma` callback. It binds local memory and does not
grant permission to read private outputs before the checked receipt.

The Linux API target declares its POSIX clock dependency itself. Scripts
need not inject a global feature macro to make strict C11 compilation work.

## Hardware and isolation

Default RoCC sources do not call the codec. Optional protocol targets are
separate libraries. CPU-only builds do not configure or link the protocol.
Cross-build validation includes the old hardware smoke ELF plus complete
protocol test/smoke ELF linkage; binaries are not executed on the host.

A cross-built ELF is not evidence of physical board
execution, CPU timing accuracy or a completed simulator model.
