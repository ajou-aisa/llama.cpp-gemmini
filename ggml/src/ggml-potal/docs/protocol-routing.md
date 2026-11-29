# GGML protocol routing

With `NPU_PROTOCOL=ON`, PoTAL hardware execution requires an explicit attachment.
The application creates a `potal_protocol_client`, initializes it with its own
registry and endpoint transport, and opens the protocol session. It then calls
`ggml_backend_potal_set_protocol(backend, &client)` before the first graph
compute. The application owns the client, registry, endpoint and transport;
the backend borrows them exclusively through its final compute. The application
closes the protocol session after compute returns and the backend is no longer
using it. Never use the attached client concurrently from another caller.

Graph compute serializes the borrow and propagates it to a joined protocol
issuer worker for stripe execution. Paired stripes open the real checked
session through `potal_protocol_paired_open`; H2 and ordinary close release
the borrow only when the checked session and device completion state permit.
Planned and tiled GEMMs use protocol operations on the same attached client.
The experimental sequential resident executor uses protocol resident
open, prepare with six DMA pool bindings, and close for its null transport.
An explicitly supplied recorder or numerical sink still selects that sink.
There is no automatic endpoint creation or physical fallback. Metadata-only
graphs do not require an attachment. `NPU_PROTOCOL=OFF` keeps direct execution.

Temporary GGML staging buffers require a deployment memory service, supplied in
`client.memory`. `bind` receives the actual local pointer, minimum byte extent
and DMA permissions. It registers matching synthetic spans against each
endpoint's own backing and publishes input data. ADDRS commands initially
request one byte; launch validates the full strided extent. A service can
register a complete allocation immediately or expand its unpinned staging
registration before launch. It must preserve pinned spans and must not encode
host pointers as wire addresses. The protocol registry still checks ranges,
permissions, publication and lifetime after binding.
Paired execution registers the complete A, B, output and residual staging
spans while the session is idle, before its first command. A later readback
cannot register new output memory while a preceding LOOP is outstanding.
Binding callbacks must recognize interior addresses of an existing span;
they must not try to resize or replace a pinned registration.

`complete` runs only after the endpoint reports actual completion, before
the client releases pins and publishes output visibility. A remote memory
service copies device output to local backing there. A coherent same-process
endpoint requires no copy. Failure to make output available quarantines the
client and preserves its acquired buffers. Neither callback may treat command
admission as completion. Completion callbacks run before registry visibility
is released and therefore should use their own backing mapping rather than
the public `sync_from_device` gate at that point.

The GGML integration test uses the existing independent numerical test model
through the codec and coherent backing service. It does not claim simulator
inference. The SoCmulator `ProtocolDevice` currently supports configured DMA
movement and flush through Decoder and MemoryPort, and explicitly rejects
arithmetic, Scale, Index and resident commands. Full model inference requires
an endpoint implementing those commands and their completion semantics.
