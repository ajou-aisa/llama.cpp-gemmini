# NPU build configuration and self-contained Gemmini API

## Structure

```
llama.cpp
├── cmake/npu-config.cmake, cmake/npu-validation.cmake   parameter generator + checks
├── cmake/npu-software-config.cmake                     independent software operand widths
├── cmake/toolchains/riscv64-linux.cmake                 portable RISC-V Linux cross toolchain
├── ggml/src/ggml-npu-common/config/*.in                 npu_config.h/json, gemmini_params.h, PoTAL header templates
├── ggml/src/ggml-npu-common/tests/npu-config-test.cmake configure-time contract test
└── ggml/src/ggml-gemmini/
    ├── api/                 standalone C11 API (no GGML, no SDK)
    │   ├── include/gemmini.h            umbrella
    │   ├── include/gemmini_isa.h        RTL constants (funct7, CONFIG modes, local address, counters)
    │   ├── include/gemmini_types.h      status, gemmini_hw_config_t
    │   ├── include/gemmini_command.h    command, descriptors, encoders, validation
    │   ├── include/gemmini_transport.h  issue/drain, RoCC, recorder
    │   ├── gemmini.c encode.c validate.c counter.c
    │   └── transport/rocc.c transport/recording.c
    ├── matmul/tiling.{hpp,cpp}   WS tiler on the API (gemmini-tiled-api)
    ├── matmul/reference.hpp      CPU reference matmul (verbatim SDK)
    ├── matmul/baseline.{hpp,cpp}, block-quantized.{hpp,cpp}  GGML numerical adapters
    ├── reference/cpu.{hpp,cpp}   FP32 and INT32 CPU kernels
    ├── pb/pb-rocc-model.{hpp,cpp}  owned command-functional transport
    └── tests/                    API, encoding, transport, tiling, functional tests + golden captures
```

Layering (Phase 2A):

```
GGML MUL_MAT → ops.cpp / matmul/dense.cpp / execution.cpp / residual
   → baseline.cpp / block-quantized.cpp → tiled_matmul(explicit transport)
   → matmul/tiling (tile choice, outer loop, LOOP_WS plan)
   → api encode.c (descriptor → rs1/rs2) → transport (RoCC | PB model | test recorder) → drain
```

## Build parameters

| Option | Values | Notes |
|---|---|---|
| `GGML_NPU` | `NONE`, `GEMMINI`, `POTAL` | empty: derived from legacy `GGML_GEMMINI`/`GGML_POTAL` |
| `NPU_PRECISION` | Gemmini `INT8`, `FP32`; PoTAL `INT8`, `INT4` | one physical datapath per build |
| `NPU_ACTIVATION_QUANT_BITS` | 4, 8 | software activation width, independently selected |
| `NPU_WEIGHT_QUANT_BITS` | 4, 8 | software weight width; must match the model's stored weight format |
| `NPU_D` | 16, 32, 64 (FP32 lane: 8) | power of two |
| `NPU_SPAD_BANKS`, `NPU_SPAD_BANK_ROWS` | powers of two | rows per bank; PoTAL: 4 banks only |
| `NPU_ACC_BANKS`, `NPU_ACC_ROWS` | powers of two | ACC_ROWS is the **total**; per-bank = ACC_ROWS/ACC_BANKS; PoTAL: 2 banks only |
| `NPU_DMA_MAX_BYTES` | 64 | the RTL header generators fix MAX_BYTES=64 |
| `NPU_INDEX_ENTRIES` | PoTAL, ≥ D | per-buffer K-row window (isa-contract.md); must be empty/0 for Gemmini |
| `NPU_SCALE_ENTRIES` | PoTAL, 256 | 8-bit scale slot |
| `NPU_TRANSPORT` | `ROCC` (riscv64 only), `REFERENCE` | `RPC`, `SIM_DEVICE`: rejected (not implemented) |
| `NPU_MATMUL_ALGORITHM` | Gemmini `BASELINE`, `PARTIAL_SUM` | Empty derives from `GGML_GEMMINI_PB`; PB REFERENCE keeps WS lowering |
| `NPU_API_ONLY` | ON/OFF | configure only the standalone API (and its tests) |
| `NPU_PROFILING` | ON/OFF | recorded in the manifest |

Every enabled NPU needs all of its parameters (no inference); presets
provide the RTL-confirmed sets. Validation rejects malformed numbers,
non-power-of-two geometry, ACC rows not divisible by banks, local-address
overflow (25 row bits), SPAD/ACC halves too small for one double-buffered
tile, unsupported precision/D/topology, conflicting legacy options and
`GEMMINI_SW_PATH`. See npu-config-test.cmake for the exact cases.

Generated in `<build>/generated/`: `npu_config.h`, `npu_config.json`
(machine-readable, for PyTorchSim/gem5), `npu_build_manifest.json`
(geometry, ISA revision, packing ABI, transport, header sha256, RTL
reference + validation status, software commit, compilers, toolchain,
config hash), and the parameter header (`gemmini_params.h` or
`npu/gemmini_potal*_params.h`, named like the RTL output). For the five RTL configurations the generated
header is byte-identical to the RTL-generated one (configure fails if not);
other geometries are marked `unverified` in the manifest.

## Legacy option mapping

| Legacy | New | Behaviour |
|---|---|---|
| `GGML_GEMMINI`, `GGML_POTAL` | `GGML_NPU` | derived; explicit conflicting value is an error |
| `GGML_POTAL_W4A4` | `NPU_PRECISION=INT4` | derived |
| `GGML_GEMMINI_DIM`, `POTAL_EXPECTED_DIM` | `NPU_D` | derived |
| `GGML_GEMMINI_PB` | `NPU_MATMUL_ALGORITHM` BASELINE/PARTIAL_SUM | derived with conflict checks |
| `GGML_GEMMINI_OPTION` CPU/WS | algorithm + transport | BASELINE/REFERENCE uses CPU; PB uses WS with either transport |
| `GGML_GEMMINI_ACTIVATION_BITS/WEIGHT_BITS` | `NPU_ACTIVATION_QUANT_BITS` / `NPU_WEIGHT_QUANT_BITS` | internal compile settings derived independently; old Gemmini INT8 inputs remain accepted when the corresponding new option is empty; explicit conflicts fail |
| `POTAL_HW_PARAMS` | generated header | still accepted: values imported into `NPU_*`, conflicts rejected |
| `POTAL_API_ONLY` | `NPU_API_ONLY` | derived |
| `GEMMINI_SW_PATH` | internal API | error, except the `GGML_GEMMINI_FP32` overlay |

## Commands

```sh
# Standalone Gemmini API (any host), then its tests
cmake -S . -B build/gemmini-api -G Ninja -DGGML_NPU=GEMMINI -DNPU_API_ONLY=ON \
  -DNPU_PRECISION=INT8 -DNPU_D=16 -DNPU_SPAD_BANKS=4 -DNPU_SPAD_BANK_ROWS=4096 \
  -DNPU_ACC_BANKS=2 -DNPU_ACC_ROWS=1024 -DNPU_DMA_MAX_BYTES=64 -DNPU_TRANSPORT=REFERENCE
cmake --build build/gemmini-api && ctest --test-dir build/gemmini-api

# Presets (CPU reference host build, or RoCC cross build)
cmake --preset gemmini-int8-d16-reference && cmake --build build-gemmini-int8-d16-reference
RISCV_TOOLCHAIN_ROOT=$RISCV cmake --preset potal-int8-d32-rocc -DGGML_RVV=OFF
cmake --preset potal-int4-d32-reference -DGGML_GEMMINI_EXSIA_STRIPE_ANCHOR=3 -DGGML_GEMMINI_ENABLE_RMD=ON \
  -DGGML_GEMMINI_DEFAULT_MATMUL_MODE=STRIPE_PIPELINE -DGGML_GEMMINI_DEFAULT_RMD_BACKEND=WS -DGGML_POTAL_PAIRED_AUTO=ON
```

## Physical and software precision

Gemmini INT8 stores and transfers each operand in an 8-bit element even with
4-bit software quantization. A4/W8 and A8/W4 therefore have the same physical
geometry and packing ABI as A8/W8. The two quantization options never change
the hardware handshake. `cmake/npu-software-config.cmake` resolves these widths
separately from the hardware generator.

```sh
# Independent software widths on the same INT8 datapath
cmake --preset gemmini-int8-d16-reference -B build/a4w8 \
  -DNPU_ACTIVATION_QUANT_BITS=4 -DNPU_WEIGHT_QUANT_BITS=8
cmake --preset gemmini-int8-d16-reference -B build/a8w4 \
  -DNPU_ACTIVATION_QUANT_BITS=8 -DNPU_WEIGHT_QUANT_BITS=4
```

Empty software widths derive independently from an existing Gemmini INT8
legacy bit setting, or from the selected precision. Both values are written
to `npu_build_manifest.json` under `software_quantization`. The hardware header,
JSON and hash exclude these software widths. The hardware JSON and hash also
exclude transport, matmul algorithm and execution policy; those remain in the
build manifest.
Trace profiles and source identities record A and W separately as well.
FP32 does not use either quantization option (manifest value 0 means not
applicable); its arithmetic type is `float`, rather than integer accumulation
with the same bit count. INT16 is not a physical NPU configuration.
The fork's Q16_0, Q16_H1 and Q16_HP1 formats are retired; their GGUF type IDs
46, 47 and 48 and file-type IDs 45, 46 and 47 are not reused. Upstream F16,
I16 and BF16 types remain available. Q16 direct-reader layouts and routes are
also removed; generic numerical tests use the remaining Q4/Q8 formats.
The original upstream snapshot is `ggml-org/llama.cpp` commit
`6a2bc8bfb7cd502e5ebc72e36c97a6f848c21c2c` (named by this fork's initial
commit `072e98e0`): its `ggml/include/ggml.h` has F16=1, I16=25 and BF16=30,
ends at `GGML_TYPE_COUNT=39`, and has no Q16 type. Fork commit
`adbe5dccafd7c2fab671ac65a921e5a4a9a9b5d3` added Q16_0/H1/HP1 at 46/47/48.

Execution restrictions remain explicit:

- Gemmini PB requires A8/W8. Its algorithm is independent of the physical INT8
  selection, but its current quantization implementation is fixed.
- A4NKS attention chooses its own limbs from the activation setting and does
  not use the linear weight width. CPU-exact CUDA retains its route restrictions.
- Configuration accepts independent 4/8-bit software widths on PoTAL INT4 and
  INT8. Weight admission checks the actual tensor format, not equality of
  software and hardware settings. Packing and residual executors validate
  their own input representations. Activation staging reads the logical width
  and byte stride from its buffer; residual decoding and reconstruction read
  the radix from the sealed packet. Neither derives logical radix from the
  physical backend selector.
  INT4 stripe staging requires every input digit to fit signed INT4 and
  rejects out-of-range values without clipping.
- PoTAL attention has a separate split/reconstruct path; INT4 attention already
  decomposes wider codes into signed 4-bit limbs. Its packed DMA uses two
  elements per byte. A missing lowering in one route is not a restriction on
  software quantization or other routes.

Selecting a weight width does not convert a GGUF model. Supply a weight
artifact matching the selected width and a supported route. Reference tests
are not proof of FPGA execution or every weight-format/algorithm combination.

`RISCV_TOOLCHAIN_ROOT` (or `RISCV_TOOLCHAIN_PREFIX`, `RISCV_SYSROOT`) selects
the cross compiler; the toolchain file checks that it targets riscv64 Linux
and rejects bare-metal `*-elf-` toolchains. `gemmini-api-smoke` is built for
riscv64 only and is run by hand on the target.

## Transports

* `gemmini_rocc_transport()`: `.insn r CUSTOM_3` per funct7 (immediate),
  xd only for COUNTER, no memory clobber (as xcustom.h); drain = `fence`.
  Non-RISC-V: every call returns `GEMMINI_ERR_NO_HARDWARE`.
* `gemmini_recorder_t`: ordered issue/drain log with configurable response
  and error injection; computes nothing.
* Execution takes an explicit transport. GGML argument copies retain owned
  test contexts; there is no process-global transport setter.
* `pb::FunctionalTransport` decodes actual WS commands into INT32 partials.
  Each synchronous execution or existing runtime issuer owns its model.
  PB presets and numerical evidence: `phase2/pb-reference.md`.
* SDK-derived implementation provenance and BSD texts remain under
  `matmul/`; removal map and contract review: `phase2/gemmini-legacy-removal.md`.
