# Architecture & Memory Model

VeriCache separates formally verified concurrency, storage-slot ownership, and runtime-loaded hardware I/O across four workspace crates:

```text
  vericache          Sans-IO multi-arena 4-tier facade (`#![forbid(unsafe_code)]`),
                     move-only RAII handles (`MutBlock`, `BlockRef`, `EventFence`),
                     `StageDag`, 2-band LRU & `TenantQuota`, zero-CUDA-in-`Drop` `DropInbox`
         │
         ▼
  vericache-drivers  Verified `DriverGate` + `CudaGate`, `NvmeGate`, `RdmaGate`,
                     lock-free `SlotStateView`, and 5 pure-Rust runtime-`dlopen` FFI
                     modules under `src/sys/{bootstrap,host,cuda,nvme,rdma}_ffi.rs`
                     (0 C files, 0 `build.rs`, 0 build-time driver `DT_NEEDED`)
         │
         ▼
  vericache-kernel   Hardware-free verified `SlotMonitor` state machine (`--no-cheating`),
                     open-addressed tenant-scoped `Catalog`, `EventFenceTable`,
                     `ReadOnlySlab` bounds, `ValueCertificate` provenance,
                     and RDMA Type-2B MW capability wire framing
         │
         ▼
  vericache-tokens   Verified linear/fractional ownership tokens (`--no-cheating`),
                     `SlotLoc`/`SlotRef` frame geometry, shard allocators,
                     and pure-host `DropInbox` contracts
```

---

## 1. Linear Ticket Ownership & Zero-CUDA-in-`Drop`

- **Move-only linear tickets**: `SlotMonitor` issues unforgeable `MutTicket` (exclusive writable access) and `PinTicket` (shared read lease) capabilities tied to `(SlotId, frame_index)` and verified refcounts (`active_local_pins`, `active_fenced_leases`).
- **Zero-CUDA `DropInbox`**: `vericache::api` wraps `MutTicket`, `PinTicket`, and `FenceId` in RAII handles (`MutBlock`, `BlockRef`, `EventFence`) whose `Drop` implementations only enqueue pure-host notices into `DropInbox` — never invoking any CUDA Driver, NVMe, or RDMA API inside `Drop`.
- **Opaque hardware fences**: Raw `CUevent` handles are never exposed; GPU stream ordering flows strictly through `VeriCache::stream_wait_fences` against generation-checked `EventFence` handles.

---

## 2. Four-Tier Data Plane & Pure-Rust `dlopen` Drivers

All `unsafe` and platform/driver FFI is confined strictly to the 5 whitelisted files under `vericache/drivers/src/sys/*_ffi.rs`:

1. **`bootstrap_ffi.rs`**: Process-unique node identity and `DmaKeepAlive` lifetime anchoring.
2. **`host_ffi.rs`**: 4 KiB-aligned owned/external Host DRAM slabs (`posix_memalign`) and coalesced host row gather.
3. **`cuda_ffi.rs`**: Runtime `dlopen("libcuda.so.1")` Driver API bindings for external VMM slabs, owned VRAM slabs, host DMA registration, async `cuMemcpy*Async`, and `CUevent` fences.
4. **`nvme_ffi.rs`**: `O_DIRECT` temporary/persistent files and raw Linux `io_uring` syscalls (`io_uring_setup` / `io_uring_enter`, zero `liburing` linkage), including out-of-order CQE deferred publish tracking.
5. **`rdma_ffi.rs`**: Runtime `dlopen("libibverbs.so.1")` RC QP handshake (`INIT -> RTR -> RTS`), Host & GPUDirect RDMA MRs, Type-2B memory window `BIND_MW` / `RDMA_READ` / fenced `LOCAL_INV`, and CRC32-checked non-blocking `TcpChannel` control frames.

---

## 3. Sans-IO Policy & Multi-Hop Staging (`vericache/api`)

`vericache/api` (`#![forbid(unsafe_code)]`) layers deterministic policy above `DriverGate`:

- **Deterministic 2-band LRU & `TenantQuota`**: Pure `BTreeMap`/`BTreeSet` policy controller enforcing `min_guaranteed <= soft_limit <= hard_limit` and cascading demotions (`GPU -> DRAM -> NVMe`) without ever evicting pinned blocks.
- **Non-blocking `StageDag`**: Drives 0-hop, 1-hop (`Dram -> Gpu`, `Nvme -> Dram`, GPUDirect `Peer -> Gpu`), and 2-hop (`Nvme -> Dram -> Gpu`, `Peer -> Dram -> Gpu`) promotions with automatic transient-frame cleanup and truthful `StageOrigin::{Local, Remote}` attribution.
- **Read-Only Slabs (`ReadOnlySlab`)**: Supports immutable host-DRAM and `O_DIRECT` NVMe row-indexed tables with synchronous host gather and asynchronous `io_uring` gather.
