# VeriCache Frozen Core v1.0

The frozen surface consists of the public APIs of `vericache-foundation`,
`vericache-transfer`, and `vericache-core`. Foundation defines the authority
and knowledge model for transfers. Transfer implements Host DRAM, CUDA, NVMe,
RDMA and the typed control channel. Core manages the catalog, versions, frame
lifecycle, leases and the local and distributed engines. The `vericache`
facade, benchmark and Python bindings, and future NIXL or SGLang adapters use
these APIs to supply policy and integration code.

## Rust boundary

The engines own their mutable state. Their core, backend, peer, queue and
ledger fields have crate visibility. Callers inspect state through shared
references and checked queries such as `engine.core()`, `engine.host()`,
`engine.cuda()`, `engine.nvme()`, `engine.peer_count()`,
`engine.peer_window_free_count(i)`, `core.frame_state(f)` and
`core.tier_ready_count(t)`. Keys, IDs, tickets, lease handles and progress
reports are value types. Verus specs expose read-only views for proofs.

Supply indices and handles to engine operations through the checked API.
Bounds errors return `CoreError::InvalidArgument`, absent lookups return
`None`, and unavailable replicas and busy resources can return
`CoreError::Miss` and `CoreError::WouldConflict`. Backend errors retain their
backend kind and status code. Rust can distinguish a completed operation from
one that still owns resources through the returned ticket, grant, or progress
record. Verification of the engine transitions assumes correctly provisioned
transfer resources and the tracked provenance required by the Verus contracts.
Hardware adapters must observe the ownership and synchronization contracts for
the memory and streams they supply.

Read lease handles are tied to their issuing core. Pending RDMA grants are
tied to their peer session and connection epoch. A caller CUDA timeline is
bound to its stream on first use. Retiring one of its tickets requires
synchronizing that same stream.

`DistributedEngine::begin_host_write(key)` takes a ready Host DRAM frame and
returns a `HostWriteReservation` while the frame is initializing. The
reservation exposes its frame ID, byte length, and address. With CUDA host
registration, this address is the pinned destination for direct D2H DMA.
Fill the entire frame and synchronize the writes before calling
`commit_host_write(instance, reservation)` on the issuing engine. Commit
certifies the bytes in place, publishes the frame, and records its cluster-wide
`VersionBinding`. On cancellation or write failure, drain outstanding writes
before calling `abort_host_write(reservation)` to return the frame to the ready
queue. End all use of the address before consuming the reservation.

Versions identify immutable byte values, including replicas across tiers and
nodes. Readers hold leases and use a `SyncPoint` or ticket for ordered handoff.
Eviction moves a frame to draining. Reclamation waits for its leases and
tracked read and write dependencies to retire. RDMA revocation invalidates the
memory window before the underlying frame can be reused.

## N peers and four tiers

The four data paths are GPU HBM, Host DRAM (pinned for CUDA or GPUDirect when
configured), local NVMe via `io_uring` and `O_DIRECT`, and peer memory via
RDMA READ or GPUDirect RDMA. The engine routes operations over the configured
tiers and uses a `TierId` to select each local slab. A peer can be attached
with `add_peer` and detached with `remove_peer` after draining. Peer methods
take an explicit index, and indices above a removed peer shift down.
`find_peer_index` resolves the index from the peer's node ID.

Use `pump_peer_nonblocking` or `pump_all_peers_nonblocking` to advance
completion queues and the control channel. Take requests with
`take_inbound_fetches`, apply donor placement policy, then call
`grant_fetch_from_frame`, `grant_fetch_batch`, or `reject_fetch_request`.
An outer coordinator can defer a request while warming an NVMe replica.

`FetchBatch` groups keys on the control channel. Requesters correlate replies
by request ID. The RDMA path batches Type-2 memory-window binds and invalidations,
posts batched READs, and can make a batch of completed GPUDirect writes visible
with a single flush before publication. A deployment can assign each peer its
own `ProtectionDomain` for multi-tenant isolation. A peer's QP, memory
registrations, and windows must belong to its assigned domain.

`TimelineId` is `u16` and `MAX_TIMELINES` is 4096. Frames track a small
number of read tickets inline. Sparse `overflow_seqs` storage is allocated for
frames that exceed the inline capacity and grows with the timelines they use.
`CacheCore::new_for_capacity` sizes the catalog using
`Catalog::recommended_buckets` and the expected frame capacity.

## Scope

- RDMA replication is pull-only. The donor grants a read-only window, and the
  recipient posts the READ.
- The outer facade owns multi-shard concurrency and policy. Each engine
  serializes its state transitions through its mutable Rust reference.
- Local NVMe is a volatile cache tier. The contract covers run-time I/O and
  reclamation, with no crash-recovery or durability semantics.
- The trusted computing base is the nine files listed by
  `scripts/audit-tcb.sh`, comprising six Rust FFI files, two C shims, and the
  transfer build script. The core proofs are checked with Verus under Z3
  using `--no-cheating`.
