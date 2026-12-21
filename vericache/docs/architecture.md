# VeriCache Architecture & Layer Model

VeriCache separates formally verified safety mechanisms from unverified eviction, staging, and serving policies across four unidirectional crates:

```text
vericache (api/)          Safe Sans-IO facade, move-only handles, policy & quotas
        │
        ▼
vericache-drivers         Verified DriverGate + 5 pure-Rust dlopen/syscall FFI modules
        │
        ▼
vericache-kernel          Hardware-free SlotMonitor, provenance, timeline, catalog, RO slab, RDMA caps
        │
        ▼
vericache-tokens          Fenced async History, race-freedom/read-last-write theorems, TransferDomain
```

## 1. `vericache-tokens` (`tokens/`)

Defines the hardware-agnostic formal concurrency model (`#![forbid(unsafe_code)]`, verified with `--no-cheating`):

- **`domain`, `space`, `order`**: Abstract locations, read/write access sets, conflict relations, strict partial orders, and predecessor-closed sets.
- **`history` & `value`**: Asynchronous fenced access `History` state machine proving `race_free`, `every_event_isolated`, and `read_returns_last_write` even under unilateral read fencing.
- **`tracked` & `write_once`**: VerusSync tokenized state machines (`HistoryTokens`, `WriteOnceTokens`) turning history obligations into linear ghost tokens.
- **`storage_domain`**: Concrete slot-level storage instantiation (`TransferDomain`, `SlotLoc`, `SlotRef`, byte-sequence values) avoiding per-byte quantifier blowup across multi-megabyte KV blocks.

## 2. `vericache-kernel` (`kernel/`)

Implements the hardware-free verified storage kernel (`#![forbid(unsafe_code)]`, verified with `--no-cheating`):

- **`slot` & `monitor`**: `SlotMonitor` state machine governing physical frame lifecycle across all four tiers, ensuring dirty or actively leased frames cannot be reclaimed or overwritten.
- **`provenance`**: Inductive `ValueCertificate` binding resident slot bytes to immutable `(TenantId, ObjectKey, VersionId)` identities.
- **`timeline`**: Ticket-based asynchronous completion retirement across independent CPU, CUDA stream, NVMe `io_uring`, and RNIC timelines.
- **`catalog`**: Tenant-isolated key-to-slot index with bounded capacity and eviction coordination.
- **`ro_slab`**: Bounds-checked read-only slab descriptors for immutable shared regions.
- **`rdma`**: Quarantine-on-revoke IBTA Type-2B Memory Window capability protocol (`GrantCapFrame`, `ReleaseCapFrame`, `RevokeFenceFrame`), ensuring revoked remote leases cannot observe torn refills.

## 3. `vericache-drivers` (`drivers/`)

Bridges `SlotMonitor` proofs to real OS and device operations without any C shims or `build.rs`:

- **Verified gates (`gate`, `data_gate`, `cuda_gate`, `nvme_gate`, `rdma_gate`)**: Enforce linear token handoff, post-CQE GPUDirect BAR1 write ordering, aligned `O_DIRECT` I/O geometry, and RDMA MW bind/local-invalidate/quarantine sequencing.
- **Trusted FFI boundary (`src/sys/*_ffi.rs`)**: Five pure-Rust modules (`bootstrap_ffi`, `host_ffi`, `cuda_ffi`, `nvme_ffi`, `rdma_ffi`) that load `libcuda`, `libibverbs`, and Linux `io_uring` syscalls strictly at runtime via `dlopen` / direct syscalls so CPU-only hosts can compile and test the entire workspace.

## 4. `vericache` (`api/`)

Public Sans-IO facade consumed by `veriengine-pool` and `veriengine-cuda` (`#![forbid(unsafe_code)]`, zero direct CUDA in `Drop`):

- **`VeriCache` (`cache.rs`)**: Multi-arena 4-tier controller coordinating GPU VRAM, pinned Host DRAM, local NVMe, and remote RDMA peers.
- **Move-only RAII handles (`handles.rs`)**: `BlockRef`, `MutBlock`, `StageHandle`, `PullHandle`, and `EventFence` keep lease lifetimes and cross-stream synchronization explicit and type-checked.
- **Unverified policy & quotas (`policy.rs`, `staging.rs`, `config.rs`)**: Pluggable eviction heuristics, `TenantQuota` enforcement, and staging orchestration remain outside the verified kernel so policies can evolve without re-proving safety invariants.

## 5. Integration Boundary With `veriengine`

- `veriengine/*` crates depend only on public exports of `vericache` (`vericache/api`), never on `vericache-tokens`, `vericache-kernel`, or `vericache-drivers`.
- Direct `VeriCache` construction and GPU stream fence bridging are isolated to `veriengine-pool` and `veriengine/cuda/src/cache.rs`, keeping all pure-CPU `veriengine` crates free of `vericache/cuda` activation.
