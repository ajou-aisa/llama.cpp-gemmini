# SoCmulator software delivery architecture

PoTAL INT8 and packed INT4 share `ggml/src/ggml-potal`. Precision-specific
packing and execution contracts are selected at compile time; the former
W4 source fork has been removed.

The existing backend remains responsible for model execution, quantization,
residuals, tiling and reconstruction. Phase 4 adds an optional ISA delivery
boundary:

```text
GGML backend / standalone API caller
  -> existing numerical code and tiler
  -> existing Gemmini or PoTAL encoder
  -> explicit architecture protocol adapter
  -> common versioned codec + configuration/session contract
  -> selected existing recorder or functional consumer
  -> original response / completion behavior
```

Direct hardware RoCC remains the default and bypasses serialization.
The common package is canonical at `ggml/src/ggml-npu-protocol`; backend
adapters are optional consumers. CPU numerical common software stays
independent of architecture APIs.

Gemmini PB reference execution can select the loopback without changing
INT32 arithmetic or FP32 reconstruction. PoTAL exposes explicit protocol
contexts for its direct, paired, resident and counter boundaries. Its
existing checked ownership and failure state machine remains authoritative.

Source host pointers are mapped to synthetic addresses before serialization;
the receiver resolves them against its own explicit local bindings. Command
acceptance and raw register replies do not certify completion or output
visibility.

Detailed buffer, command, transport and build contracts are under `phase4/`.
The top-level SoCmulator adapter connects the protocol to its existing NPU
decoder and MemoryPort.
