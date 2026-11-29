# Buffer, address and lifetime contract

Registers identify local backing by buffer ID, size, access rights, address
space and an explicit synthetic wire span. The host address is local state;
it is never a registration payload or a remote memory pointer.
Source and receiver bind the same synthetic spans to their own local storage.

Root synthetic spans and root backing spans cannot overlap. Tensor aliases
are explicit views of a parent: offsets/sizes must fit, and permissions may
only decrease. Views must be removed before their parent.

## Translation

The common registry checks overflow, size, permissions, IDs and offsets.
Architecture adapters determine which operand actually denotes DMA.

- LOOP_WS address configuration stages address bindings. At this point only
  the binding itself is resolved; no DMA is launched.
- At LOOP_WS/LDB/DMA launch, the adapter checks the complete strided footprint
  using the staged dimensions, padding, stride, precision and readback width.
- MVIN/MVOUT encode a DRAM address separately from local rows and dimensions.
- Zero-fill MVIN, NULL bias, skipped output and resident/reuse sentinels retain
  their architecture-specific meaning.
- PRELOAD/COMPUTE local rows, Scale keys, Index values and counter selectors
  never go through generic pointer relocation.

The original source command remains available for golden comparison.
The wire command has synthetic DMA addresses; the receiving command has
receiver-local addresses. Other bits are unchanged.

## Access lifecycle

1. Register matching local bindings while the registries are idle.
2. Publish readable backing and acquire lifetimes before issuing DMA.
3. Issue work. Acceptance does not authorize CPU output consumption.
4. Obtain proven successful completion.
5. Synchronize output and release acquisitions.
6. Unregister views, then roots; close only with no outstanding ownership.

Outstanding work conservatively blocks release, unregistration and CPU sync
for the entire device registry. Writes invalidate visibility of overlapping
views. Failed completion or an ambiguous reply quarantines the device and
its registrations. There is no automatic reset or cleanup fence that claims
unknown DMA is complete.

Registry APIs gate access through those APIs. They cannot prevent a caller
from directly dereferencing a pointer it already owns.

## Native loopback backing

Gemmini supports coherent shared backing or distinct explicitly registered
local source/target buffers. Distinct backing is published once per program
and copied back after successful drain, not copied for every command.
PB uses coherent backing because its producer prepares packed inputs after
the existing FLUSH and before their DMA commands; its ordering stays intact.

PoTAL uses explicit registry bindings and the checked API's existing ownership
and fence rules. Caller-provided backing must have the declared synchronization
and lifetime. This contract does not provide a remote copy service.

Guest virtual/physical translation, shared-memory service provisioning,
cross-process payload transfer and noncoherent cache maintenance need a real
Phase 5/6 memory owner. No such service is represented as complete here.
