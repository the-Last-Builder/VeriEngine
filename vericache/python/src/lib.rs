//! C ABI facade over `vericache::DefaultManagedCache` / `vericache::VeriCache`
//! running inside a dedicated owning worker thread.
//!
//! Architecture:
//! - Each `VeriCacheHandle` owns a dual-priority work queue (`high_pri` for
//!   latency-critical LOAD / LOOKUP, `low_pri` for background SAVE / maintenance)
//!   backed by a dedicated Rust worker thread owning a `'static + Send`
//!   `DefaultManagedCache` directly (zero closure-inversion lifetime hacks).
//! - A dedicated `EventCursor` keeps the 64-shard `LocalKeyMirror` and bounded
//!   evicted-key ring synchronized without coupling to `EvictionPolicy` internals,
//!   falling back deterministically to `snapshot_resident` on `EventReadResult::Lagged`.
//! - Urgent `high_pri` commands preempt chunked SAVE batches between chunks using
//!   strictly isolated CUDA events and batch buffers (`load_*` vs `store_*`).
//! - Whenever no Python command is queued, the worker thread automatically calls
//!   `managed.poll()` every ~100 us so inbound remote RDMA/GDR `FetchRequest`s
//!   are served concurrently with Python/PyTorch forward passes without blocking on GIL.

#![allow(clippy::missing_safety_doc, clippy::enum_variant_names)]

#[cfg(feature = "cuda")]
mod cuda_copy;
mod device_copy;

use core::ffi::{CStr, c_char};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use vericache::{
    ArenaConfig, ArenaId, BlockRef, BlockState, CacheConfig, CacheError, CacheEvent,
    CascadeTiering, DefaultInboundPolicy, DefaultManagedCache, DramTierConfig, EventCursor,
    EventReadResult, EvictMode, EvictOutcome, GpuBacking, GpuDeviceConfig, GpuTierConfig,
    HostBacking, HostPinning, LruEviction, NvmeBacking, NvmeHubConfig, NvmeTierConfig, ObjectKey,
    PeerId, PeerLink, PeerState, ProbeAllPeers, PullHandle, PullPoll, RdmaHubConfig, ResidentEntry,
    SealMode, SpillWatermark, TcpTransport, TierKind, TransferOpts, VeriCache, VersionId,
};

use crate::device_copy::{
    BatchCopyBuf, BlockingEvent, BlockingEventHandle, CopyBatch, CopyDirection, DeviceCopyBackend,
    ExternalDeviceCopy, PinnedHostBuf, PinnedHostBuffer,
};

const ARENA: ArenaId = ArenaId::DEFAULT;
const LOC_MISS: i32 = 0;
const LOC_LOCAL_GPU: i32 = 1;
const LOC_LOCAL_DRAM: i32 = 2;
const LOC_LOCAL_NVME: i32 = 3;
const LOC_REMOTE_RDMA_HOST: i32 = 4;
const LOC_REMOTE_GDR_GPU: i32 = 5;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let c = CString::new(s).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = c;
    });
}

/// C-compatible peer TCP link specification.
#[repr(C)]
pub struct VeriCachePeerSpecC {
    pub peer_node_id: u64,
    /// Null-terminated `host:port` TCP address.
    pub tcp_addr: *const c_char,
    /// `1` to bind & accept as TCP server; `0` to connect as TCP client.
    pub is_listener: u8,
    pub psn_hint: u32,
}

/// C-compatible storage configuration passed to `vericache_create`.
#[repr(C)]
pub struct VeriCacheConfigC {
    pub node_id: u64,
    pub frame_size: usize,
    pub dram_frames: u32,
    /// CUDA device ordinal, or `-1` to disable GPU tier.
    pub gpu_device_id: i32,
    pub hbm_frames: u32,
    /// Null-terminated directory path for NVMe `io_uring` slab, or null to disable NVMe.
    pub nvme_dir: *const c_char,
    pub nvme_frames: u32,
    /// Null-terminated verbs device name (e.g. `"mlx5_0"`), or null for auto/disabled.
    pub rdma_device: *const c_char,
    pub rdma_gid_index: u8,
    pub rdma_windows_per_peer: usize,
    pub peers: *const VeriCachePeerSpecC,
    pub num_peers: usize,
}

/// C-compatible hit metadata returned by `vericache_get_*`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VeriCacheHitInfoC {
    pub found: u8,
    /// `1=LocalGpu, 2=LocalDram, 3=LocalNvme, 4=RemoteRdmaHost, 5=RemoteGdrGpu`.
    pub location: i32,
    pub peer_node_id: u64,
    pub version_origin: u16,
    pub version_seq: u64,
}

/// C-compatible counters snapshot returned by `vericache_stats`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct VeriCacheStatsC {
    pub puts: u64,
    pub gpu_hits: u64,
    pub dram_hits: u64,
    pub nvme_hits: u64,
    pub remote_hits: u64,
    pub misses: u64,
    pub policy_victims_rejected: u64,
    pub policy_victims_pinned: u64,
}

#[derive(Default)]
struct WorkerStats {
    puts: u64,
    gpu_hits: u64,
    dram_hits: u64,
    nvme_hits: u64,
    remote_hits: u64,
    misses: u64,
}

impl WorkerStats {
    fn record_hit_loc(&mut self, loc: i32) {
        match loc {
            LOC_LOCAL_GPU => self.gpu_hits = self.gpu_hits.saturating_add(1),
            LOC_LOCAL_DRAM => self.dram_hits = self.dram_hits.saturating_add(1),
            LOC_LOCAL_NVME => self.nvme_hits = self.nvme_hits.saturating_add(1),
            LOC_REMOTE_RDMA_HOST | LOC_REMOTE_GDR_GPU => {
                self.remote_hits = self.remote_hits.saturating_add(1);
            }
            _ => self.misses = self.misses.saturating_add(1),
        }
    }
}

struct OwnedPeerSpec {
    peer_node_id: u64,
    tcp_addr: String,
    is_listener: bool,
    psn_hint: u32,
}

struct OwnedConfig {
    cache_cfg: CacheConfig,
    peers: Vec<OwnedPeerSpec>,
    gpu_device_id: i32,
    frame_size: usize,
    dram_frames: usize,
    has_gpu: bool,
    has_nvme: bool,
    host_pinned: bool,
}

/// Paged multi-layer GPU KV tensor layout descriptor.
/// Each region `r` resides in GPU HBM at `base_ptrs[r] + block_id * block_strides[r]`
/// with length `sizes[r]` bytes, mapping to byte range
/// `[offsets[r], offsets[r] + sizes[r])` within a `frame_size`-byte VeriCache frame.
struct PagedRegions {
    base_ptrs: Vec<usize>,
    block_strides: Vec<usize>,
    offsets: Vec<usize>,
    sizes: Vec<usize>,
}

impl PagedRegions {
    fn len(&self) -> usize {
        self.base_ptrs.len()
    }

    fn validate_bounds(&self, frame_size: usize) -> Result<(), String> {
        let n = self.base_ptrs.len();
        if n == 0
            || self.block_strides.len() != n
            || self.offsets.len() != n
            || self.sizes.len() != n
        {
            return Err("invalid paged region descriptor lengths".into());
        }
        for r in 0..n {
            let sz = self.sizes[r];
            let off = self.offsets[r];
            let end = off
                .checked_add(sz)
                .ok_or_else(|| format!("region {r} offset+size overflow"))?;
            if end > frame_size {
                return Err(format!(
                    "region {r} range [{off}..{end}) exceeds frame_size {frame_size}"
                ));
            }
            if sz > 0 && self.base_ptrs[r] == 0 {
                return Err(format!("region {r} has null base_ptr with size {sz}"));
            }
        }
        Ok(())
    }

    /// Validate region bounds and non-overlap in frame space, returning sorted
    /// uncovered `(start, end)` byte ranges within `0..frame_size` to zero-pad.
    fn validate_and_zero_gaps(&self, frame_size: usize) -> Result<Vec<(usize, usize)>, String> {
        self.validate_bounds(frame_size)?;
        let mut intervals: Vec<(usize, usize)> = (0..self.len())
            .filter(|&r| self.sizes[r] > 0)
            .map(|r| (self.offsets[r], self.offsets[r] + self.sizes[r]))
            .collect();
        intervals.sort_unstable_by_key(|&(start, _)| start);
        let mut gaps = Vec::new();
        let mut cursor = 0usize;
        for (start, end) in intervals {
            if start < cursor {
                return Err(format!(
                    "overlapping region frame intervals: [{start}..{end}) overlaps prior end {cursor}"
                ));
            }
            if start > cursor {
                gaps.push((cursor, start));
            }
            cursor = end;
        }
        if cursor < frame_size {
            gaps.push((cursor, frame_size));
        }
        Ok(gaps)
    }
}

/// High-priority commands that preempt chunked background SAVE batches.
enum HighCommand {
    GetHost {
        key: ObjectKey,
        len: usize,
        reply: Sender<Result<(VeriCacheHitInfoC, Vec<u8>), String>>,
    },
    GetGpuPtr {
        key: ObjectKey,
        dst_dev_ptr: usize,
        len: usize,
        cuda_stream: usize,
        reply: Sender<Result<VeriCacheHitInfoC, String>>,
    },
    GetGpuBatch {
        keys: Vec<ObjectKey>,
        dst_dev_ptrs: Vec<usize>,
        len: usize,
        cuda_stream: usize,
        reply: Sender<Result<Vec<VeriCacheHitInfoC>, String>>,
    },
    GetGpuPagedBatch {
        keys: Vec<ObjectKey>,
        gpu_block_ids: Vec<usize>,
        regions: PagedRegions,
        cuda_stream: usize,
        reply: Sender<Result<Vec<VeriCacheHitInfoC>, String>>,
    },
    #[cfg(test)]
    Noop,
}

/// Low-priority commands (background SAVE and tier maintenance).
enum LowCommand {
    PutHost {
        key: ObjectKey,
        data: Vec<u8>,
        reply: Sender<Result<(u16, u64), String>>,
    },
    PutGpuPtr {
        key: ObjectKey,
        src_dev_ptr: usize,
        len: usize,
        cuda_stream: usize,
        reply: Sender<Result<(u16, u64), String>>,
    },
    PutGpuBatch {
        keys: Vec<ObjectKey>,
        src_dev_ptrs: Vec<usize>,
        len: usize,
        cuda_stream: usize,
        reply: Sender<Result<usize, String>>,
    },
    PutGpuToDramBatch {
        keys: Vec<ObjectKey>,
        src_dev_ptrs: Vec<usize>,
        len: usize,
        cuda_stream: usize,
        reply: Sender<Result<usize, String>>,
    },
    PutGpuPagedDramBatch {
        keys: Vec<ObjectKey>,
        gpu_block_ids: Vec<usize>,
        regions: PagedRegions,
        cuda_stream: usize,
        reply: Sender<Result<usize, String>>,
    },
    SpillToNvme {
        key: ObjectKey,
        reply: Sender<Result<bool, String>>,
    },
    EvictTier {
        key: ObjectKey,
        tier: TierKind,
        reply: Sender<Result<bool, String>>,
    },
    Poll {
        reply: Sender<Result<(), String>>,
    },
    Shutdown {
        reply: Sender<Result<(), String>>,
    },
}

enum NextWork {
    High(HighCommand),
    Low(LowCommand),
    Timeout,
    Disconnected,
}

struct WorkQueueState {
    high_pri: VecDeque<HighCommand>,
    low_pri: VecDeque<LowCommand>,
    closed: bool,
}

/// Dual-priority thread-safe command queue with immediate condvar wakeup and
/// lock-free `has_high_pri()` fast check for mid-SAVE preemption.
struct WorkQueue {
    state: Mutex<WorkQueueState>,
    cv: Condvar,
    high_pri_pending: AtomicUsize,
    worker_alive: AtomicBool,
}

impl WorkQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(WorkQueueState {
                high_pri: VecDeque::new(),
                low_pri: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
            high_pri_pending: AtomicUsize::new(0),
            worker_alive: AtomicBool::new(true),
        }
    }

    #[inline]
    fn is_alive(&self) -> bool {
        self.worker_alive.load(Ordering::Acquire)
    }

    fn send_high(&self, cmd: HighCommand) -> Result<(), ()> {
        let mut guard = self.state.lock().map_err(|_| ())?;
        if guard.closed {
            return Err(());
        }
        guard.high_pri.push_back(cmd);
        self.high_pri_pending
            .store(guard.high_pri.len(), Ordering::Release);
        self.cv.notify_one();
        Ok(())
    }

    fn send_low(&self, cmd: LowCommand) -> Result<(), ()> {
        let mut guard = self.state.lock().map_err(|_| ())?;
        if guard.closed {
            return Err(());
        }
        guard.low_pri.push_back(cmd);
        self.cv.notify_one();
        Ok(())
    }

    #[inline]
    fn has_high_pri(&self) -> bool {
        self.high_pri_pending.load(Ordering::Acquire) > 0
    }

    fn try_pop_high(&self) -> Option<HighCommand> {
        if !self.has_high_pri() {
            return None;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let cmd = guard.high_pri.pop_front();
        if cmd.is_some() {
            self.high_pri_pending
                .store(guard.high_pri.len(), Ordering::Release);
        }
        cmd
    }

    fn recv_timeout(&self, timeout: Duration) -> NextWork {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(cmd) = guard.high_pri.pop_front() {
                self.high_pri_pending
                    .store(guard.high_pri.len(), Ordering::Release);
                return NextWork::High(cmd);
            }
            if let Some(cmd) = guard.low_pri.pop_front() {
                return NextWork::Low(cmd);
            }
            if guard.closed {
                return NextWork::Disconnected;
            }
            let now = Instant::now();
            if now >= deadline {
                return NextWork::Timeout;
            }
            let rem = deadline.saturating_duration_since(now);
            let (g, _) = self
                .cv
                .wait_timeout(guard, rem)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }

    fn close(&self) {
        self.worker_alive.store(false, Ordering::Release);
        let (dropped_high, dropped_low) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            self.high_pri_pending.store(0, Ordering::Release);
            let h = core::mem::take(&mut guard.high_pri);
            let l = core::mem::take(&mut guard.low_pri);
            self.cv.notify_all();
            (h, l)
        };
        drop(dropped_high);
        drop(dropped_low);
    }
}

struct CloseQueueOnDrop(Arc<WorkQueue>);

impl Drop for CloseQueueOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

const KEY_MIRROR_SHARDS: usize = 64;
const MAX_EVICTED_KEYS: usize = 65_536;
const TIER_BIT_GPU: u8 = 1 << 0;
const TIER_BIT_DRAM: u8 = 1 << 1;
const TIER_BIT_NVME: u8 = 1 << 2;

#[inline]
fn tier_to_bit(tier: TierKind) -> u8 {
    match tier {
        TierKind::Gpu => TIER_BIT_GPU,
        TierKind::Dram => TIER_BIT_DRAM,
        TierKind::Nvme => TIER_BIT_NVME,
    }
}

#[inline]
fn mask_to_loc(mask: u8) -> u8 {
    if (mask & TIER_BIT_GPU) != 0 {
        1
    } else if (mask & TIER_BIT_DRAM) != 0 {
        2
    } else if (mask & TIER_BIT_NVME) != 0 {
        3
    } else {
        0
    }
}

#[inline]
fn key_shard(key: ObjectKey) -> usize {
    let h = key.0[0] ^ key.0[1].rotate_left(17) ^ key.0[2].rotate_right(13) ^ key.0[3];
    (h as usize) & (KEY_MIRROR_SHARDS - 1)
}

/// Lock-free (sharded RwLock) local-tier presence mirror + bounded evicted-key ring,
/// fed strictly from a dedicated `EventCursor` (with `snapshot_resident` resync on lag).
struct LocalKeyMirror {
    shards: Box<[RwLock<HashMap<ObjectKey, u8>>]>,
    evicted: Mutex<VecDeque<ObjectKey>>,
}

impl LocalKeyMirror {
    fn new() -> Self {
        let mut v = Vec::with_capacity(KEY_MIRROR_SHARDS);
        for _ in 0..KEY_MIRROR_SHARDS {
            v.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards: v.into_boxed_slice(),
            evicted: Mutex::new(VecDeque::new()),
        }
    }

    fn insert(&self, tier: TierKind, key: ObjectKey) {
        let bit = tier_to_bit(tier);
        let mut guard = self.shards[key_shard(key)]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard.entry(key).or_insert(0) |= bit;
    }

    fn remove(&self, tier: TierKind, key: ObjectKey, record_if_empty: bool) {
        let bit = tier_to_bit(tier);
        let became_empty = {
            let mut guard = self.shards[key_shard(key)]
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(mask) = guard.get_mut(&key) {
                let old = *mask;
                *mask &= !bit;
                if *mask == 0 {
                    guard.remove(&key);
                    old != 0
                } else {
                    false
                }
            } else {
                false
            }
        };
        if became_empty && record_if_empty {
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            if ev.len() >= MAX_EVICTED_KEYS {
                ev.pop_front();
            }
            ev.push_back(key);
        }
    }

    /// Deterministically rebuild all shards from `VeriCache::snapshot_resident` on event-ring lag.
    fn resync_from_snapshot(&self, core: &VeriCache) {
        let mut fresh: Vec<HashMap<ObjectKey, u8>> =
            (0..KEY_MIRROR_SHARDS).map(|_| HashMap::new()).collect();
        let mut snap: Vec<ResidentEntry> = Vec::new();
        for tier in [TierKind::Gpu, TierKind::Dram, TierKind::Nvme] {
            if core.tier_stats(ARENA, tier).is_none() {
                continue;
            }
            snap.clear();
            core.snapshot_resident(ARENA, tier, &mut snap);
            let bit = tier_to_bit(tier);
            for entry in &snap {
                *fresh[key_shard(entry.key)].entry(entry.key).or_insert(0) |= bit;
            }
        }
        let mut newly_absent = Vec::new();
        for (idx, new_map) in fresh.into_iter().enumerate() {
            let mut guard = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
            for (&old_key, &old_mask) in guard.iter() {
                if old_mask != 0 && !new_map.contains_key(&old_key) {
                    newly_absent.push(old_key);
                }
            }
            *guard = new_map;
        }
        if !newly_absent.is_empty() {
            let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
            for key in newly_absent {
                if ev.len() >= MAX_EVICTED_KEYS {
                    ev.pop_front();
                }
                ev.push_back(key);
            }
        }
    }

    #[inline]
    fn lookup_loc(&self, key: ObjectKey) -> u8 {
        let guard = self.shards[key_shard(key)]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(&key).copied().map(mask_to_loc).unwrap_or(0)
    }

    fn contains_batch_i32(&self, keys: &[ObjectKey], out: &mut [i32]) {
        for (i, &k) in keys.iter().enumerate() {
            out[i] = self.lookup_loc(k) as i32;
        }
    }

    fn contains_batch_u8(&self, keys: &[ObjectKey], out: &mut [u8]) {
        for (i, &k) in keys.iter().enumerate() {
            out[i] = self.lookup_loc(k);
        }
    }

    /// Drain up to `max_keys` evicted keys (still absent from all local tiers) as raw
    /// 32-byte little-endian `<4Q` records into `out_buf`.
    fn take_evicted(&self, out_buf: &mut [u8], max_keys: usize) -> usize {
        let cap = max_keys.min(out_buf.len() / 32);
        if cap == 0 {
            return 0;
        }
        let mut written = 0usize;
        let mut seen: HashSet<ObjectKey> = HashSet::new();
        let mut batch: Vec<ObjectKey> = Vec::with_capacity(cap.min(1024));
        while written < cap {
            batch.clear();
            {
                let mut ev = self.evicted.lock().unwrap_or_else(|e| e.into_inner());
                let want = (cap - written).min(1024);
                for _ in 0..want {
                    if let Some(k) = ev.pop_front() {
                        batch.push(k);
                    } else {
                        break;
                    }
                }
            }
            if batch.is_empty() {
                break;
            }
            for &k in &batch {
                if written >= cap {
                    break;
                }
                if !seen.insert(k) {
                    continue;
                }
                if self.lookup_loc(k) == 0 {
                    let base = written * 32;
                    for w in 0..4 {
                        let le = k.0[w].to_le_bytes();
                        out_buf[base + w * 8..base + (w + 1) * 8].copy_from_slice(&le);
                    }
                    written += 1;
                }
            }
        }
        written
    }
}

/// Dedicated consumer feeding `LocalKeyMirror` from `VeriCache`'s `CacheEvent` ring.
struct MirrorSync {
    cursor: EventCursor,
    scratch: Vec<CacheEvent>,
    mirror: Arc<LocalKeyMirror>,
}

impl MirrorSync {
    fn new(core: &VeriCache, mirror: Arc<LocalKeyMirror>) -> Self {
        let cursor = core.event_cursor();
        mirror.resync_from_snapshot(core);
        Self {
            cursor,
            scratch: Vec::with_capacity(256),
            mirror,
        }
    }

    fn sync(&mut self, core: &VeriCache) {
        self.scratch.clear();
        match core.read_events(&mut self.cursor, &mut self.scratch) {
            EventReadResult::Ok { .. } => {
                for ev in self.scratch.drain(..) {
                    match ev {
                        CacheEvent::Published {
                            arena, tier, key, ..
                        } if arena == ARENA => {
                            self.mirror.insert(tier, key);
                        }
                        CacheEvent::Evicted {
                            arena, tier, key, ..
                        } if arena == ARENA => {
                            let live = core.resident_tiers(arena, key);
                            if !live.contains(tier) {
                                self.mirror.remove(tier, key, live.is_empty());
                            }
                        }
                        _ => {}
                    }
                }
            }
            EventReadResult::Lagged { .. } => {
                self.scratch.clear();
                self.mirror.resync_from_snapshot(core);
            }
        }
    }
}

/// Lock-free atomic mirror of `VeriCacheStatsC` so `vericache_stats` never blocks on `worker_loop`.
struct AtomicCacheStats {
    puts: AtomicU64,
    gpu_hits: AtomicU64,
    dram_hits: AtomicU64,
    nvme_hits: AtomicU64,
    remote_hits: AtomicU64,
    misses: AtomicU64,
    policy_victims_rejected: AtomicU64,
    policy_victims_pinned: AtomicU64,
}

impl AtomicCacheStats {
    fn new() -> Self {
        Self {
            puts: AtomicU64::new(0),
            gpu_hits: AtomicU64::new(0),
            dram_hits: AtomicU64::new(0),
            nvme_hits: AtomicU64::new(0),
            remote_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            policy_victims_rejected: AtomicU64::new(0),
            policy_victims_pinned: AtomicU64::new(0),
        }
    }

    fn sync_from(&self, ws: &WorkerStats, core: &VeriCache) {
        let c = core.counters();
        self.puts.store(ws.puts, Ordering::Relaxed);
        self.gpu_hits.store(ws.gpu_hits, Ordering::Relaxed);
        self.dram_hits.store(ws.dram_hits, Ordering::Relaxed);
        self.nvme_hits.store(ws.nvme_hits, Ordering::Relaxed);
        self.remote_hits.store(ws.remote_hits, Ordering::Relaxed);
        self.misses.store(ws.misses, Ordering::Relaxed);
        self.policy_victims_rejected.store(0, Ordering::Relaxed);
        self.policy_victims_pinned
            .store(c.evictions_pinned_rejected, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn store_all(&self, s: VeriCacheStatsC) {
        self.puts.store(s.puts, Ordering::Relaxed);
        self.gpu_hits.store(s.gpu_hits, Ordering::Relaxed);
        self.dram_hits.store(s.dram_hits, Ordering::Relaxed);
        self.nvme_hits.store(s.nvme_hits, Ordering::Relaxed);
        self.remote_hits.store(s.remote_hits, Ordering::Relaxed);
        self.misses.store(s.misses, Ordering::Relaxed);
        self.policy_victims_rejected
            .store(s.policy_victims_rejected, Ordering::Relaxed);
        self.policy_victims_pinned
            .store(s.policy_victims_pinned, Ordering::Relaxed);
    }

    fn snapshot(&self) -> VeriCacheStatsC {
        VeriCacheStatsC {
            puts: self.puts.load(Ordering::Relaxed),
            gpu_hits: self.gpu_hits.load(Ordering::Relaxed),
            dram_hits: self.dram_hits.load(Ordering::Relaxed),
            nvme_hits: self.nvme_hits.load(Ordering::Relaxed),
            remote_hits: self.remote_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            policy_victims_rejected: self.policy_victims_rejected.load(Ordering::Relaxed),
            policy_victims_pinned: self.policy_victims_pinned.load(Ordering::Relaxed),
        }
    }
}

/// Opaque thread-safe handle owning the dual-priority queue to the dedicated `VeriCache` worker thread.
pub struct VeriCacheHandle {
    queue: Arc<WorkQueue>,
    key_mirror: Arc<LocalKeyMirror>,
    stats_mirror: Arc<AtomicCacheStats>,
    worker: Option<JoinHandle<()>>,
    frame_size: usize,
}

impl VeriCacheHandle {
    fn send_high(&self, cmd: HighCommand) -> Result<(), ()> {
        self.queue.send_high(cmd)
    }

    fn send_low(&self, cmd: LowCommand) -> Result<(), ()> {
        self.queue.send_low(cmd)
    }
}

fn connect_peer_tcp(spec: &OwnedPeerSpec) -> Result<PeerLink, CacheError> {
    let deadline = Instant::now() + Duration::from_secs(180);
    let stream = if spec.is_listener {
        let listener = TcpListener::bind(&spec.tcp_addr).map_err(|e| CacheError::Init {
            detail: format!("bind peer listener {} failed: {e}", spec.tcp_addr),
        })?;
        listener
            .set_nonblocking(true)
            .map_err(|e| CacheError::Init {
                detail: format!("set_nonblocking on {} failed: {e}", spec.tcp_addr),
            })?;
        loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(CacheError::Init {
                            detail: format!(
                                "timed out accepting peer {} on {}",
                                spec.peer_node_id, spec.tcp_addr
                            ),
                        });
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    return Err(CacheError::Init {
                        detail: format!(
                            "accept peer {} on {} failed: {e}",
                            spec.peer_node_id, spec.tcp_addr
                        ),
                    });
                }
            }
        }
    } else {
        loop {
            match TcpStream::connect(&spec.tcp_addr) {
                Ok(s) => break s,
                Err(_) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    return Err(CacheError::Init {
                        detail: format!(
                            "connect to peer {} at {} failed: {e}",
                            spec.peer_node_id, spec.tcp_addr
                        ),
                    });
                }
            }
        }
    };
    let transport = TcpTransport::with_timeout(stream, Duration::from_secs(180)).map_err(|e| {
        CacheError::Init {
            detail: format!("TcpTransport::with_timeout failed: {e}"),
        }
    })?;
    Ok(PeerLink {
        peer: PeerId(spec.peer_node_id),
        transport: Box::new(transport),
        psn_hint: spec.psn_hint,
    })
}

type ResolvedBlock = (BlockRef, i32, u64);

/// Worker-local context owning the `'static` `DefaultManagedCache`, mirror cursor, and counters.
struct WorkerCtx {
    managed: DefaultManagedCache,
    mirror_sync: MirrorSync,
    stats: WorkerStats,
    stats_mirror: Arc<AtomicCacheStats>,
    frame_size: usize,
    has_gpu: bool,
    has_nvme: bool,
    host_pinned: bool,
}

impl WorkerCtx {
    fn sync_all(&mut self) {
        self.mirror_sync.sync(self.managed.core());
        self.stats_mirror
            .sync_from(&self.stats, self.managed.core());
    }

    fn poll_and_sync(&mut self) -> Result<(), CacheError> {
        self.managed.poll()?;
        self.sync_all();
        Ok(())
    }

    /// Ensure at least `needed` free blocks on `tier`, driving async spills/drains synchronously
    /// on the worker thread when cascading demotions are in flight.
    fn ensure_capacity_blocking(
        &mut self,
        tier: TierKind,
        needed: usize,
    ) -> Result<(), CacheError> {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut spins = 0usize;
        loop {
            match self.managed.ensure_capacity(ARENA, tier, needed) {
                Ok(()) => {
                    self.mirror_sync.sync(self.managed.core());
                    return Ok(());
                }
                Err(CacheError::TierFull { .. }) => {
                    let core = self.managed.core();
                    let in_flight = [tier, TierKind::Dram, TierKind::Nvme]
                        .into_iter()
                        .any(|t| core.has_reclaimable_in_flight(ARENA, t));
                    if !in_flight || Instant::now() >= deadline {
                        let st = self
                            .managed
                            .core()
                            .tier_stats(ARENA, tier)
                            .unwrap_or_default();
                        return Err(CacheError::TierFull {
                            arena: ARENA,
                            tier,
                            free: st.free_blocks,
                            draining: st.draining_blocks,
                            pinned: st.pinned_blocks,
                            sealing: st.sealing_blocks,
                        });
                    }
                    let _ = self.managed.poll();
                    self.mirror_sync.sync(self.managed.core());
                    spins += 1;
                    if spins < 256 {
                        thread::yield_now();
                    } else {
                        thread::sleep(Duration::from_micros(50));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn alloc_mut_blocking(&mut self, tier: TierKind) -> Result<vericache::MutBlock, CacheError> {
        self.ensure_capacity_blocking(tier, 1)?;
        self.managed.core_mut().alloc_mut(ARENA, tier)
    }

    fn wait_block_published(&mut self, block: &BlockRef) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut spins = 0usize;
        loop {
            match block.state() {
                BlockState::Published => {
                    self.mirror_sync.sync(self.managed.core());
                    return Ok(());
                }
                BlockState::Aborted => {
                    self.mirror_sync.sync(self.managed.core());
                    return Err("asynchronous block transfer aborted".into());
                }
                BlockState::Sealing => {
                    if Instant::now() >= deadline {
                        return Err("timed out waiting for asynchronous transfer to publish".into());
                    }
                    self.managed.poll().map_err(|e| e.to_string())?;
                    self.mirror_sync.sync(self.managed.core());
                    spins += 1;
                    if spins < 256 {
                        thread::yield_now();
                    } else {
                        thread::sleep(Duration::from_micros(50));
                    }
                }
            }
        }
    }

    fn pull_single_from_peers(
        &mut self,
        key: ObjectKey,
        prefer_gpu: bool,
    ) -> Result<Option<ResolvedBlock>, String> {
        let peers = self.managed.core().peers();
        for peer in peers {
            if peer.state != PeerState::Connected {
                continue;
            }
            let (dst_tier, hit_loc) = if prefer_gpu && self.has_gpu && peer.supports_gdr {
                (TierKind::Gpu, LOC_REMOTE_GDR_GPU)
            } else if peer.supports_host_rdma {
                (TierKind::Dram, LOC_REMOTE_RDMA_HOST)
            } else {
                continue;
            };
            if self.ensure_capacity_blocking(dst_tier, 1).is_err() {
                continue;
            }
            let handle = match self.managed.core_mut().pull_from_peer_async(
                peer.peer,
                ARENA,
                key,
                dst_tier,
                &TransferOpts::new(),
            ) {
                Ok(h) => h,
                Err(_) => continue,
            };
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut spins = 0usize;
            loop {
                self.managed.poll().map_err(|e| e.to_string())?;
                match self.managed.core_mut().poll_pull(handle) {
                    PullPoll::Hit(blk) => {
                        self.wait_block_published(&blk)?;
                        return Ok(Some((blk, hit_loc, peer.peer.0)));
                    }
                    PullPoll::Miss => break,
                    PullPoll::Failed(_) => break,
                    PullPoll::Pending => {
                        if Instant::now() >= deadline {
                            return Err("timed out waiting for remote RDMA pull".into());
                        }
                        spins += 1;
                        if spins < 256 {
                            thread::yield_now();
                        } else {
                            thread::sleep(Duration::from_micros(50));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    fn make_hit_info(block: &BlockRef, location: i32, peer_node_id: u64) -> VeriCacheHitInfoC {
        let ver = block.version().unwrap_or(VersionId {
            origin_node: 0,
            seq: 0,
        });
        VeriCacheHitInfoC {
            found: 1,
            location,
            peer_node_id,
            version_origin: ver.origin_node,
            version_seq: ver.seq,
        }
    }

    /// Resolve a single key for GPU consumption (returns pinned `BlockRef` on `Gpu` or `Dram`,
    /// along with exact original `HitLocation` and `peer_node_id`).
    fn resolve_single_for_gpu(&mut self, key: ObjectKey) -> Result<Option<ResolvedBlock>, String> {
        if let Some(blk) = self
            .managed
            .core_mut()
            .pin(ARENA, key, TierKind::Gpu)
            .map_err(|e| e.to_string())?
        {
            self.wait_block_published(&blk)?;
            return Ok(Some((blk, LOC_LOCAL_GPU, 0)));
        }
        if let Some(blk) = self
            .managed
            .core_mut()
            .pin(ARENA, key, TierKind::Dram)
            .map_err(|e| e.to_string())?
        {
            self.wait_block_published(&blk)?;
            return Ok(Some((blk, LOC_LOCAL_DRAM, 0)));
        }
        if let Some(nvme_pin) = self
            .managed
            .core_mut()
            .pin(ARENA, key, TierKind::Nvme)
            .map_err(|e| e.to_string())?
        {
            self.wait_block_published(&nvme_pin)?;
            self.ensure_capacity_blocking(TierKind::Dram, 1)
                .map_err(|e| e.to_string())?;
            let out = self
                .managed
                .core_mut()
                .copy_to_tier_async(
                    ARENA,
                    key,
                    TierKind::Nvme,
                    TierKind::Dram,
                    &TransferOpts::new().cold(),
                )
                .map_err(|e| e.to_string())?;
            drop(nvme_pin);
            self.wait_block_published(&out.block)?;
            return Ok(Some((out.block, LOC_LOCAL_NVME, 0)));
        }
        self.pull_single_from_peers(key, true)
    }

    /// Resolve a chunk of keys for GPU consumption, batching `io_uring` NVMe reads and
    /// concurrent RDMA/GDR peer pulls within the chunk.
    fn resolve_chunk_for_gpu(
        &mut self,
        keys: &[ObjectKey],
    ) -> Result<Vec<Option<ResolvedBlock>>, String> {
        let n = keys.len();
        let mut results: Vec<Option<(BlockRef, i32, u64)>> = (0..n).map(|_| None).collect();
        let mut nvme_hits: Vec<(usize, ObjectKey, BlockRef)> = Vec::new();
        let mut nvme_pending: Vec<(usize, BlockRef)> = Vec::new();
        let mut remote_indices: Vec<usize> = Vec::new();

        for (i, &key) in keys.iter().enumerate() {
            if let Some(blk) = self
                .managed
                .core_mut()
                .pin(ARENA, key, TierKind::Gpu)
                .map_err(|e| e.to_string())?
            {
                results[i] = Some((blk, LOC_LOCAL_GPU, 0));
                continue;
            }
            if let Some(blk) = self
                .managed
                .core_mut()
                .pin(ARENA, key, TierKind::Dram)
                .map_err(|e| e.to_string())?
            {
                results[i] = Some((blk, LOC_LOCAL_DRAM, 0));
                continue;
            }
            if let Some(nvme_pin) = self
                .managed
                .core_mut()
                .pin(ARENA, key, TierKind::Nvme)
                .map_err(|e| e.to_string())?
            {
                nvme_hits.push((i, key, nvme_pin));
            } else {
                remote_indices.push(i);
            }
        }

        for (i, key, nvme_pin) in nvme_hits {
            self.wait_block_published(&nvme_pin)?;
            self.ensure_capacity_blocking(TierKind::Dram, 1)
                .map_err(|e| e.to_string())?;
            let out = self
                .managed
                .core_mut()
                .copy_to_tier_async(
                    ARENA,
                    key,
                    TierKind::Nvme,
                    TierKind::Dram,
                    &TransferOpts::new().staged().cold(),
                )
                .map_err(|e| e.to_string())?;
            drop(nvme_pin);
            nvme_pending.push((i, out.block));
        }

        if !nvme_pending.is_empty() {
            self.managed
                .core_mut()
                .flush_staged()
                .map_err(|e| e.to_string())?;
            for (i, blk) in nvme_pending {
                self.wait_block_published(&blk)?;
                results[i] = Some((blk, LOC_LOCAL_NVME, 0));
            }
        }

        // Wait for any already-pinned GPU/DRAM block that happened to be Sealing.
        for slot in &results {
            if let Some((blk, _, _)) = slot
                && !blk.is_published()
            {
                self.wait_block_published(blk)?;
            }
        }

        // Resolve remaining misses against connected peers in parallel per peer.
        if !remote_indices.is_empty() {
            let peers = self.managed.core().peers();
            let mut remaining = remote_indices;
            for peer in peers {
                if remaining.is_empty() {
                    break;
                }
                if peer.state != PeerState::Connected {
                    continue;
                }
                let (dst_tier, hit_loc) = if self.has_gpu && peer.supports_gdr {
                    (TierKind::Gpu, LOC_REMOTE_GDR_GPU)
                } else if peer.supports_host_rdma {
                    (TierKind::Dram, LOC_REMOTE_RDMA_HOST)
                } else {
                    continue;
                };
                let mut inflight: Vec<(usize, PullHandle)> = Vec::new();
                let mut next_remaining: Vec<usize> = Vec::new();
                for idx in remaining {
                    if self.ensure_capacity_blocking(dst_tier, 1).is_err() {
                        next_remaining.push(idx);
                        continue;
                    }
                    match self.managed.core_mut().pull_from_peer_async(
                        peer.peer,
                        ARENA,
                        keys[idx],
                        dst_tier,
                        &TransferOpts::new(),
                    ) {
                        Ok(h) => inflight.push((idx, h)),
                        Err(_) => next_remaining.push(idx),
                    }
                }
                let deadline = Instant::now() + Duration::from_secs(60);
                let mut spins = 0usize;
                while !inflight.is_empty() {
                    self.managed.poll().map_err(|e| e.to_string())?;
                    let mut still = Vec::with_capacity(inflight.len());
                    for (idx, h) in inflight {
                        match self.managed.core_mut().poll_pull(h) {
                            PullPoll::Hit(blk) => {
                                self.wait_block_published(&blk)?;
                                results[idx] = Some((blk, hit_loc, peer.peer.0));
                            }
                            PullPoll::Miss | PullPoll::Failed(_) => {
                                next_remaining.push(idx);
                            }
                            PullPoll::Pending => still.push((idx, h)),
                        }
                    }
                    inflight = still;
                    if !inflight.is_empty() {
                        if Instant::now() >= deadline {
                            return Err("timed out waiting for remote batch RDMA pull".into());
                        }
                        spins += 1;
                        if spins < 256 {
                            thread::yield_now();
                        } else {
                            thread::sleep(Duration::from_micros(50));
                        }
                    }
                }
                remaining = next_remaining;
            }
        }

        self.mirror_sync.sync(self.managed.core());
        Ok(results)
    }

    fn put_host_blocking(&mut self, key: ObjectKey, data: &[u8]) -> Result<VersionId, CacheError> {
        self.ensure_capacity_blocking(TierKind::Dram, 1)?;
        let out = self
            .managed
            .core_mut()
            .put_host(ARENA, key, data, SealMode::InsertIfAbsent)?;
        self.stats.puts = self.stats.puts.saturating_add(1);
        self.mirror_sync.sync(self.managed.core());
        Ok(out.block.version().unwrap_or(VersionId {
            origin_node: self.managed.core().node_id() as u16,
            seq: 0,
        }))
    }
}

fn flush_store_batch(
    batch: &mut BatchCopyBuf,
    event: Option<&BlockingEventHandle>,
    stream: usize,
) -> Result<(), String> {
    let submitted = DeviceCopyBackend::memcpy_batch_async(batch, stream);
    batch.clear();
    match submitted {
        Ok(false) => Ok(()),
        Ok(true) => {
            let completed = match event {
                Some(event) => event
                    .record_and_sync(stream)
                    .or_else(|_| DeviceCopyBackend::stream_synchronize(stream)),
                None => DeviceCopyBackend::stream_synchronize(stream),
            };
            completed.map_err(|code| format!("D2H sync failed with code {code}"))
        }
        Err((code, dirty)) => {
            if dirty {
                let _ = DeviceCopyBackend::stream_synchronize(stream);
            }
            Err(format!("D2H DMA failed with code {code}"))
        }
    }
}

fn store_into_pinned_host(
    ctx: &mut WorkerCtx,
    keys: &[ObjectKey],
    batch: &RefCell<BatchCopyBuf>,
    event: Option<&BlockingEventHandle>,
    stream: usize,
    mut append: impl FnMut(usize, usize, &mut BatchCopyBuf) -> Result<(), String>,
    mut drain_reads: impl FnMut(&mut WorkerCtx),
) -> Result<usize, String> {
    const CHUNK: usize = 32;
    let mut written = 0usize;
    let _ = ctx.poll_and_sync();
    drain_reads(ctx);

    let mut pos = 0usize;
    while pos < keys.len() {
        let end = (pos + CHUNK).min(keys.len());
        let mut pending: Vec<(ObjectKey, vericache::MutBlock)> = Vec::new();
        let mut chunk_err: Option<String> = None;
        let mut skipped_present = 0usize;

        batch.borrow_mut().clear();
        let mut next_pos = pos;
        for (i, &key) in keys.iter().enumerate().take(end).skip(pos) {
            if !ctx.managed.core().resident_tiers(ARENA, key).is_empty() {
                skipped_present += 1;
                next_pos = i + 1;
                continue;
            }
            match ctx.alloc_mut_blocking(TierKind::Dram) {
                Ok(mut_blk) => {
                    let Some(dst) = mut_blk.host_addr().map(vericache::HostAddr::get) else {
                        chunk_err = Some("DRAM MutBlock missing host_addr".into());
                        break;
                    };
                    let mut b = batch.borrow_mut();
                    if let Err(e) = append(i, dst, &mut b) {
                        b.clear();
                        chunk_err = Some(e);
                        break;
                    }
                    pending.push((key, mut_blk));
                    next_pos = i + 1;
                }
                Err(CacheError::TierFull { .. }) if !pending.is_empty() => {
                    // Flush what we allocated so far, then continue on the next iteration.
                    break;
                }
                Err(e) => {
                    chunk_err = Some(e.to_string());
                    break;
                }
            }
        }

        if let Some(e) = chunk_err {
            batch.borrow_mut().clear();
            drop(pending);
            let _ = ctx.poll_and_sync();
            if written > 0 {
                eprintln!("vericache-python: pinned D2H stopped after {written} keys: {e}");
                break;
            }
            return Err(e);
        }

        if !pending.is_empty() {
            if let Err(e) = flush_store_batch(&mut batch.borrow_mut(), event, stream) {
                drop(pending);
                let _ = ctx.poll_and_sync();
                if written > 0 {
                    eprintln!("vericache-python: pinned D2H stopped after {written} keys: {e}");
                    break;
                }
                return Err(e);
            }
            for (key, mut_blk) in pending {
                match ctx
                    .managed
                    .core_mut()
                    .freeze_sync(mut_blk, key, SealMode::InsertIfAbsent)
                {
                    Ok(_) => {
                        ctx.stats.puts = ctx.stats.puts.saturating_add(1);
                        written += 1;
                    }
                    Err((e, _blk)) => {
                        ctx.sync_all();
                        if written > 0 {
                            eprintln!(
                                "vericache-python: pinned D2H stopped after {written} keys: {e}"
                            );
                            return Ok(written);
                        }
                        return Err(e.to_string());
                    }
                }
            }
        }
        written += skipped_present;
        ctx.sync_all();
        drain_reads(ctx);
        if next_pos == pos {
            break;
        }
        pos = next_pos;
    }

    Ok(written)
}

fn emit_load_slot(
    slot: usize,
    load_batch_bufs: &[RefCell<BatchCopyBuf>; 2],
    load_sync_events: &Option<[BlockingEventHandle; 2]>,
    slot_dirty: &RefCell<[bool; 2]>,
    cuda_stream: usize,
) -> Result<(), String> {
    let s = slot & 1;
    let batch = load_batch_bufs[s].borrow();
    if batch.is_empty() {
        slot_dirty.borrow_mut()[s] = false;
        return Ok(());
    }
    match DeviceCopyBackend::memcpy_batch_async(&batch, cuda_stream) {
        Ok(false) => {
            slot_dirty.borrow_mut()[s] = false;
            Ok(())
        }
        Ok(true) => {
            if let Some(evts) = load_sync_events.as_ref()
                && let Err(code) = evts[s].record(cuda_stream)
            {
                let _ = DeviceCopyBackend::stream_synchronize(cuda_stream);
                slot_dirty.borrow_mut()[s] = false;
                return Err(format!(
                    "cudaEventRecord(load slot {s}) failed with code {code}"
                ));
            }
            slot_dirty.borrow_mut()[s] = true;
            Ok(())
        }
        Err((code, dirty)) => {
            if dirty {
                let _ = DeviceCopyBackend::stream_synchronize(cuda_stream);
            }
            slot_dirty.borrow_mut()[s] = false;
            Err(format!(
                "cudaMemcpyBatchAsync/cudaMemcpyAsync failed with code {code}"
            ))
        }
    }
}

fn sync_load_slot(
    slot: usize,
    load_batch_bufs: &[RefCell<BatchCopyBuf>; 2],
    load_sync_events: &Option<[BlockingEventHandle; 2]>,
    slot_dirty: &RefCell<[bool; 2]>,
    cuda_stream: usize,
) -> Result<(), String> {
    let s = slot & 1;
    let was_dirty = {
        let mut d = slot_dirty.borrow_mut();
        let v = d[s];
        d[s] = false;
        v
    };
    load_batch_bufs[s].borrow_mut().clear();
    if !was_dirty {
        return Ok(());
    }
    let sync_res = match load_sync_events.as_ref() {
        Some(evts) => evts[s]
            .synchronize()
            .or_else(|_| DeviceCopyBackend::stream_synchronize(cuda_stream)),
        None => DeviceCopyBackend::stream_synchronize(cuda_stream),
    };
    sync_res.map_err(|code| format!("DMA blocking sync(load slot {s}) failed with code {code}"))
}

fn ensure_sync_events(events: &mut Option<[BlockingEventHandle; 2]>) {
    if events.is_none()
        && let (Ok(e0), Ok(e1)) = (BlockingEventHandle::new(), BlockingEventHandle::new())
    {
        *events = Some([e0, e1]);
    }
}

fn block_src_addr_and_dir(block: &BlockRef) -> Result<(usize, CopyDirection), String> {
    match block.tier() {
        TierKind::Gpu => {
            let addr = block
                .device_addr()
                .ok_or_else(|| "GPU BlockRef missing device_addr".to_owned())?;
            Ok((addr.get() as usize, CopyDirection::DeviceToDevice))
        }
        TierKind::Dram => {
            let addr = block
                .host_addr()
                .ok_or_else(|| "DRAM BlockRef missing host_addr".to_owned())?;
            Ok((addr.get(), CopyDirection::HostToDevice))
        }
        TierKind::Nvme => Err("cannot DMA directly from NVMe BlockRef".into()),
    }
}

fn exec_high_cmd(
    ctx: &mut WorkerCtx,
    cmd: HighCommand,
    load_sync_events: &mut Option<[BlockingEventHandle; 2]>,
    load_batch_bufs: &[RefCell<BatchCopyBuf>; 2],
) {
    match cmd {
        HighCommand::GetHost { key, len, reply } => {
            let res = if len != ctx.frame_size {
                Err(format!(
                    "length mismatch: got {len}, expected {}",
                    ctx.frame_size
                ))
            } else {
                let resolved: Result<Option<(BlockRef, i32, u64)>, String> = (|| {
                    if let Some(blk) = ctx
                        .managed
                        .core_mut()
                        .pin(ARENA, key, TierKind::Dram)
                        .map_err(|e| e.to_string())?
                    {
                        ctx.wait_block_published(&blk)?;
                        return Ok(Some((blk, LOC_LOCAL_DRAM, 0)));
                    }
                    if let Some(gpu_pin) = ctx
                        .managed
                        .core_mut()
                        .pin(ARENA, key, TierKind::Gpu)
                        .map_err(|e| e.to_string())?
                    {
                        ctx.wait_block_published(&gpu_pin)?;
                        ctx.ensure_capacity_blocking(TierKind::Dram, 1)
                            .map_err(|e| e.to_string())?;
                        let out = ctx
                            .managed
                            .core_mut()
                            .copy_to_tier_async(
                                ARENA,
                                key,
                                TierKind::Gpu,
                                TierKind::Dram,
                                &TransferOpts::new(),
                            )
                            .map_err(|e| e.to_string())?;
                        drop(gpu_pin);
                        ctx.wait_block_published(&out.block)?;
                        return Ok(Some((out.block, LOC_LOCAL_GPU, 0)));
                    }
                    if let Some(nvme_pin) = ctx
                        .managed
                        .core_mut()
                        .pin(ARENA, key, TierKind::Nvme)
                        .map_err(|e| e.to_string())?
                    {
                        ctx.wait_block_published(&nvme_pin)?;
                        ctx.ensure_capacity_blocking(TierKind::Dram, 1)
                            .map_err(|e| e.to_string())?;
                        let out = ctx
                            .managed
                            .core_mut()
                            .copy_to_tier_async(
                                ARENA,
                                key,
                                TierKind::Nvme,
                                TierKind::Dram,
                                &TransferOpts::new(),
                            )
                            .map_err(|e| e.to_string())?;
                        drop(nvme_pin);
                        ctx.wait_block_published(&out.block)?;
                        return Ok(Some((out.block, LOC_LOCAL_NVME, 0)));
                    }
                    ctx.pull_single_from_peers(key, false)
                })();
                match resolved {
                    Ok(Some((blk, loc, peer_id))) => {
                        let mut buf = vec![0u8; len];
                        match ctx.managed.core_mut().read_host(&blk, &mut buf) {
                            Ok(()) => {
                                ctx.stats.record_hit_loc(loc);
                                Ok((WorkerCtx::make_hit_info(&blk, loc, peer_id), buf))
                            }
                            Err(e) => Err(e.to_string()),
                        }
                    }
                    Ok(None) => {
                        ctx.stats.record_hit_loc(LOC_MISS);
                        Ok((VeriCacheHitInfoC::default(), Vec::new()))
                    }
                    Err(e) => Err(e),
                }
            };
            ctx.sync_all();
            let _ = reply.send(res);
        }
        HighCommand::GetGpuPtr {
            key,
            dst_dev_ptr,
            len,
            cuda_stream,
            reply,
        } => {
            let res = if len != ctx.frame_size {
                Err(format!(
                    "length mismatch: got {len}, expected {}",
                    ctx.frame_size
                ))
            } else {
                match ctx.resolve_single_for_gpu(key) {
                    Ok(Some((blk, loc, peer_id))) => match block_src_addr_and_dir(&blk) {
                        Ok((src_addr, dir)) => {
                            let copy_res = DeviceCopyBackend::memcpy_async(
                                dst_dev_ptr,
                                src_addr,
                                len,
                                dir,
                                cuda_stream,
                            )
                            .and_then(|()| DeviceCopyBackend::stream_synchronize(cuda_stream));
                            match copy_res {
                                Ok(()) => {
                                    ctx.stats.record_hit_loc(loc);
                                    Ok(WorkerCtx::make_hit_info(&blk, loc, peer_id))
                                }
                                Err(code) => {
                                    Err(format!("cudaMemcpyAsync failed with code {code}"))
                                }
                            }
                        }
                        Err(e) => Err(e),
                    },
                    Ok(None) => {
                        ctx.stats.record_hit_loc(LOC_MISS);
                        Ok(VeriCacheHitInfoC::default())
                    }
                    Err(e) => Err(e),
                }
            };
            ctx.sync_all();
            let _ = reply.send(res);
        }
        HighCommand::GetGpuBatch {
            keys,
            dst_dev_ptrs,
            len,
            cuda_stream,
            reply,
        } => {
            const LOAD_CHUNK: usize = 16;
            let res = if len != ctx.frame_size {
                Err(format!(
                    "length mismatch: got {len}, expected {}",
                    ctx.frame_size
                ))
            } else {
                ensure_sync_events(load_sync_events);
                load_batch_bufs[0].borrow_mut().clear();
                load_batch_bufs[1].borrow_mut().clear();
                let slot_dirty = RefCell::new([false, false]);
                let mut slot_pins: [Vec<BlockRef>; 2] = [Vec::new(), Vec::new()];
                let mut out_hits = vec![VeriCacheHitInfoC::default(); keys.len()];
                let mut batch_err: Option<String> = None;

                for (chunk_idx, key_chunk) in keys.chunks(LOAD_CHUNK).enumerate() {
                    let base = chunk_idx * LOAD_CHUNK;
                    let s = chunk_idx & 1;
                    if let Err(e) = sync_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) {
                        batch_err = Some(e);
                        break;
                    }
                    slot_pins[s].clear();
                    let _ = ctx.managed.poll();

                    let resolved = match ctx.resolve_chunk_for_gpu(key_chunk) {
                        Ok(r) => r,
                        Err(e) => {
                            batch_err = Some(e);
                            break;
                        }
                    };
                    {
                        let mut batch = load_batch_bufs[s].borrow_mut();
                        batch.clear();
                        for (local_i, item) in resolved.into_iter().enumerate() {
                            let gi = base + local_i;
                            match item {
                                Some((blk, loc, peer_id)) => match block_src_addr_and_dir(&blk) {
                                    Ok((src_addr, dir)) => {
                                        if let Err(code) =
                                            batch.push(dst_dev_ptrs[gi], src_addr, len, dir)
                                        {
                                            batch.clear();
                                            batch_err = Some(format!(
                                                "invalid DMA copy descriptor (code {code})"
                                            ));
                                            break;
                                        }
                                        ctx.stats.record_hit_loc(loc);
                                        out_hits[gi] = WorkerCtx::make_hit_info(&blk, loc, peer_id);
                                        slot_pins[s].push(blk);
                                    }
                                    Err(e) => {
                                        batch.clear();
                                        batch_err = Some(e);
                                        break;
                                    }
                                },
                                None => {
                                    ctx.stats.record_hit_loc(LOC_MISS);
                                }
                            }
                        }
                    }
                    if batch_err.is_some() {
                        break;
                    }
                    if let Err(e) = emit_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) {
                        batch_err = Some(e);
                        break;
                    }
                }

                for (s, pins) in slot_pins.iter_mut().enumerate() {
                    if let Err(e) = sync_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) && batch_err.is_none()
                    {
                        batch_err = Some(e);
                    }
                    pins.clear();
                }
                load_batch_bufs[0].borrow_mut().clear();
                load_batch_bufs[1].borrow_mut().clear();
                match batch_err {
                    Some(e) => Err(e),
                    None => Ok(out_hits),
                }
            };
            ctx.sync_all();
            let _ = reply.send(res);
        }
        HighCommand::GetGpuPagedBatch {
            keys,
            gpu_block_ids,
            regions,
            cuda_stream,
            reply,
        } => {
            const LOAD_CHUNK: usize = 16;
            let frame_size = ctx.frame_size;
            let res = if let Err(msg) = regions.validate_bounds(frame_size) {
                Err(msg)
            } else {
                ensure_sync_events(load_sync_events);
                let num_regions = regions.len();
                load_batch_bufs[0].borrow_mut().clear();
                load_batch_bufs[1].borrow_mut().clear();
                let slot_dirty = RefCell::new([false, false]);
                let mut slot_pins: [Vec<BlockRef>; 2] = [Vec::new(), Vec::new()];
                let mut out_hits = vec![VeriCacheHitInfoC::default(); keys.len()];
                let mut batch_err: Option<String> = None;

                for (chunk_idx, key_chunk) in keys.chunks(LOAD_CHUNK).enumerate() {
                    let base = chunk_idx * LOAD_CHUNK;
                    let s = chunk_idx & 1;
                    if let Err(e) = sync_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) {
                        batch_err = Some(e);
                        break;
                    }
                    slot_pins[s].clear();
                    let _ = ctx.managed.poll();

                    let resolved = match ctx.resolve_chunk_for_gpu(key_chunk) {
                        Ok(r) => r,
                        Err(e) => {
                            batch_err = Some(e);
                            break;
                        }
                    };
                    {
                        let mut batch = load_batch_bufs[s].borrow_mut();
                        batch.clear();
                        'chunk: for (local_i, item) in resolved.into_iter().enumerate() {
                            let gi = base + local_i;
                            match item {
                                Some((blk, loc, peer_id)) => {
                                    let (src_base, dir) = match block_src_addr_and_dir(&blk) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            batch.clear();
                                            batch_err = Some(e);
                                            break 'chunk;
                                        }
                                    };
                                    let block_id = gpu_block_ids[gi];
                                    for r in 0..num_regions {
                                        let sz = regions.sizes[r];
                                        if sz == 0 {
                                            continue;
                                        }
                                        let Some(dst_off) =
                                            block_id.checked_mul(regions.block_strides[r])
                                        else {
                                            batch.clear();
                                            batch_err =
                                                Some("gpu_block_id * block_stride overflow".into());
                                            break 'chunk;
                                        };
                                        let Some(dst_addr) =
                                            regions.base_ptrs[r].checked_add(dst_off)
                                        else {
                                            batch.clear();
                                            batch_err =
                                                Some("paged region dst address overflow".into());
                                            break 'chunk;
                                        };
                                        let Some(src_addr) =
                                            src_base.checked_add(regions.offsets[r])
                                        else {
                                            batch.clear();
                                            batch_err = Some("frame src address overflow".into());
                                            break 'chunk;
                                        };
                                        if let Err(code) = batch.push(dst_addr, src_addr, sz, dir) {
                                            batch.clear();
                                            batch_err = Some(format!(
                                                "invalid paged DMA descriptor (code {code})"
                                            ));
                                            break 'chunk;
                                        }
                                    }
                                    ctx.stats.record_hit_loc(loc);
                                    out_hits[gi] = WorkerCtx::make_hit_info(&blk, loc, peer_id);
                                    slot_pins[s].push(blk);
                                }
                                None => {
                                    ctx.stats.record_hit_loc(LOC_MISS);
                                }
                            }
                        }
                    }
                    if batch_err.is_some() {
                        break;
                    }
                    if let Err(e) = emit_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) {
                        batch_err = Some(e);
                        break;
                    }
                }

                for (s, pins) in slot_pins.iter_mut().enumerate() {
                    if let Err(e) = sync_load_slot(
                        s,
                        load_batch_bufs,
                        load_sync_events,
                        &slot_dirty,
                        cuda_stream,
                    ) && batch_err.is_none()
                    {
                        batch_err = Some(e);
                    }
                    pins.clear();
                }
                load_batch_bufs[0].borrow_mut().clear();
                load_batch_bufs[1].borrow_mut().clear();
                match batch_err {
                    Some(e) => Err(e),
                    None => Ok(out_hits),
                }
            };
            ctx.sync_all();
            let _ = reply.send(res);
        }
        #[cfg(test)]
        HighCommand::Noop => {}
    }
}

fn drain_high_pri(
    ctx: &mut WorkerCtx,
    queue: &WorkQueue,
    load_sync_events: &mut Option<[BlockingEventHandle; 2]>,
    load_batch_bufs: &[RefCell<BatchCopyBuf>; 2],
) {
    let mut ran = false;
    while let Some(cmd) = queue.try_pop_high() {
        exec_high_cmd(ctx, cmd, load_sync_events, load_batch_bufs);
        ran = true;
    }
    if ran {
        ctx.sync_all();
    }
}

fn worker_loop(
    cfg: OwnedConfig,
    queue: Arc<WorkQueue>,
    key_mirror: Arc<LocalKeyMirror>,
    stats_mirror: Arc<AtomicCacheStats>,
    ready_tx: Sender<Result<(), String>>,
) {
    let _close_guard = CloseQueueOnDrop(Arc::clone(&queue));
    if cfg.gpu_device_id >= 0
        && !cfg.has_gpu
        && let Err(code) = DeviceCopyBackend::set_device(cfg.gpu_device_id)
    {
        let _ = ready_tx.send(Err(format!(
            "cudaSetDevice({}) failed with code {code}",
            cfg.gpu_device_id
        )));
        return;
    }

    let mut peer_links = Vec::with_capacity(cfg.peers.len());
    for p in &cfg.peers {
        match connect_peer_tcp(p) {
            Ok(link) => peer_links.push(link),
            Err(e) => {
                let _ = ready_tx.send(Err(e.to_string()));
                return;
            }
        }
    }

    let mut core = match VeriCache::open(cfg.cache_cfg) {
        Ok(c) => c,
        Err(e) => {
            let _ = ready_tx.send(Err(e.to_string()));
            return;
        }
    };
    for link in peer_links {
        if let Err(e) = core.add_peer(link) {
            let _ = ready_tx.send(Err(e.to_string()));
            return;
        }
    }

    let mut tiering = CascadeTiering::new();
    if cfg.has_gpu {
        tiering.demote_gpu_to_dram = true;
    }
    if cfg.has_nvme {
        tiering.demote_dram_to_nvme = true;
        if cfg.dram_frames >= 64 {
            let low_free = (cfg.dram_frames / 16).clamp(16, 4096);
            let max_in_flight = (low_free / 4).clamp(4, 64);
            tiering = tiering.with_watermark(
                ARENA,
                TierKind::Dram,
                SpillWatermark {
                    low_free_blocks: low_free,
                    target_free_blocks: low_free,
                    max_in_flight,
                },
            );
        }
    }

    let managed = DefaultManagedCache::new(
        core,
        LruEviction::new(),
        tiering,
        ProbeAllPeers,
        DefaultInboundPolicy::default(),
    );
    let mirror_sync = MirrorSync::new(managed.core(), Arc::clone(&key_mirror));
    let mut ctx = WorkerCtx {
        managed,
        mirror_sync,
        stats: WorkerStats::default(),
        stats_mirror,
        frame_size: cfg.frame_size,
        has_gpu: cfg.has_gpu,
        has_nvme: cfg.has_nvme,
        host_pinned: cfg.host_pinned,
    };

    // Strictly separated SAVE vs LOAD DMA resources so high-priority LOADs
    // preempting mid-SAVE never alias events, streams, or scratch buffers.
    let mut pinned_d2h = [PinnedHostBuf::new(), PinnedHostBuf::new()];
    let mut store_sync_events: Option<[BlockingEventHandle; 2]> = None;
    let store_batch_buf = RefCell::new(BatchCopyBuf::new());

    let mut load_sync_events: Option<[BlockingEventHandle; 2]> = None;
    let load_batch_bufs = [
        RefCell::new(BatchCopyBuf::new()),
        RefCell::new(BatchCopyBuf::new()),
    ];

    let _ = ready_tx.send(Ok(()));

    let idle_poll = Duration::from_micros(100);
    loop {
        match queue.recv_timeout(idle_poll) {
            NextWork::High(cmd) => {
                exec_high_cmd(&mut ctx, cmd, &mut load_sync_events, &load_batch_bufs);
            }
            NextWork::Low(cmd) => {
                let mut shutdown = false;
                match cmd {
                    LowCommand::PutHost { key, data, reply } => {
                        let res = ctx
                            .put_host_blocking(key, &data)
                            .map(|v| (v.origin_node, v.seq))
                            .map_err(|e| e.to_string());
                        let _ = reply.send(res);
                    }
                    LowCommand::PutGpuPtr {
                        key,
                        src_dev_ptr,
                        len,
                        cuda_stream,
                        reply,
                    } => {
                        let res = if !ctx.has_gpu {
                            Err("GPU tier is not enabled".into())
                        } else if len != ctx.frame_size {
                            Err(format!(
                                "length mismatch: got {len}, expected {}",
                                ctx.frame_size
                            ))
                        } else {
                            (|| -> Result<(u16, u64), String> {
                                if let Some(existing) = ctx
                                    .managed
                                    .core_mut()
                                    .pin(ARENA, key, TierKind::Gpu)
                                    .map_err(|e| e.to_string())?
                                {
                                    ctx.wait_block_published(&existing)?;
                                    ctx.stats.puts = ctx.stats.puts.saturating_add(1);
                                    let v = existing.version().unwrap_or(VersionId {
                                        origin_node: ctx.managed.core().node_id() as u16,
                                        seq: 0,
                                    });
                                    return Ok((v.origin_node, v.seq));
                                }
                                let dst = ctx
                                    .alloc_mut_blocking(TierKind::Gpu)
                                    .map_err(|e| e.to_string())?;
                                let dst_addr = dst
                                    .device_addr()
                                    .ok_or_else(|| "GPU MutBlock missing device_addr".to_owned())?
                                    .get() as usize;
                                DeviceCopyBackend::memcpy_d2d_sync(
                                    dst_addr,
                                    src_dev_ptr,
                                    len,
                                    cuda_stream,
                                )
                                .map_err(|code| {
                                    format!("cudaMemcpyAsync(D2D) failed with code {code}")
                                })?;
                                let out = ctx
                                    .managed
                                    .core_mut()
                                    .freeze_sync(dst, key, SealMode::InsertIfAbsent)
                                    .map_err(|(e, _)| e.to_string())?;
                                ctx.stats.puts = ctx.stats.puts.saturating_add(1);
                                ctx.sync_all();
                                let v = out.block.version().unwrap_or(VersionId {
                                    origin_node: ctx.managed.core().node_id() as u16,
                                    seq: 0,
                                });
                                Ok((v.origin_node, v.seq))
                            })()
                        };
                        let _ = reply.send(res);
                    }
                    LowCommand::PutGpuBatch {
                        keys,
                        src_dev_ptrs,
                        len,
                        cuda_stream,
                        reply,
                    } => {
                        let res = if !ctx.has_gpu {
                            Err("GPU tier is not enabled".into())
                        } else if len != ctx.frame_size {
                            Err(format!(
                                "length mismatch: got {len}, expected {}",
                                ctx.frame_size
                            ))
                        } else {
                            let mut count = 0usize;
                            let mut err = None;
                            let total_keys = keys.len();
                            let _ = ctx.poll_and_sync();
                            for (idx, (key, src_ptr)) in
                                keys.into_iter().zip(src_dev_ptrs).enumerate()
                            {
                                if idx > 0 && idx % 4 == 0 {
                                    let _ = ctx.poll_and_sync();
                                    if queue.has_high_pri() {
                                        drain_high_pri(
                                            &mut ctx,
                                            &queue,
                                            &mut load_sync_events,
                                            &load_batch_bufs,
                                        );
                                    }
                                }
                                if !ctx.managed.core().resident_tiers(ARENA, key).is_empty() {
                                    count += 1;
                                    continue;
                                }
                                let dst = match ctx.alloc_mut_blocking(TierKind::Gpu) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        eprintln!(
                                            "vericache-python: PutGpuBatch partial stop at {idx}/{total_keys}: {e}"
                                        );
                                        err = Some(e.to_string());
                                        break;
                                    }
                                };
                                let Some(dst_addr) = dst.device_addr().map(|a| a.get() as usize)
                                else {
                                    err = Some("GPU MutBlock missing device_addr".into());
                                    break;
                                };
                                if let Err(code) = DeviceCopyBackend::memcpy_d2d_sync(
                                    dst_addr,
                                    src_ptr,
                                    len,
                                    cuda_stream,
                                ) {
                                    err = Some(format!(
                                        "cudaMemcpyAsync(D2D) failed with code {code}"
                                    ));
                                    break;
                                }
                                if let Err((e, _)) = ctx.managed.core_mut().freeze_sync(
                                    dst,
                                    key,
                                    SealMode::InsertIfAbsent,
                                ) {
                                    eprintln!(
                                        "vericache-python: PutGpuBatch partial stop at {idx}/{total_keys}: {e}"
                                    );
                                    err = Some(e.to_string());
                                    break;
                                }
                                ctx.stats.puts = ctx.stats.puts.saturating_add(1);
                                count += 1;
                            }
                            let _ = ctx.poll_and_sync();
                            match err {
                                Some(_) if count > 0 => Ok(count),
                                Some(e) => Err(e),
                                None => Ok(count),
                            }
                        };
                        let _ = reply.send(res);
                    }
                    LowCommand::PutGpuToDramBatch {
                        keys,
                        src_dev_ptrs,
                        len,
                        cuda_stream,
                        reply,
                    } => {
                        const CHUNK: usize = 32;
                        let frame_size = ctx.frame_size;
                        let res = if len != frame_size {
                            Err(format!("length mismatch: got {len}, expected {frame_size}"))
                        } else if ctx.host_pinned {
                            ensure_sync_events(&mut store_sync_events);
                            store_into_pinned_host(
                                &mut ctx,
                                &keys,
                                &store_batch_buf,
                                store_sync_events.as_ref().map(|ev| &ev[0]),
                                cuda_stream,
                                |i, dst, batch| {
                                    batch
                                        .push(
                                            dst,
                                            src_dev_ptrs[i],
                                            len,
                                            CopyDirection::DeviceToHost,
                                        )
                                        .map_err(|code| {
                                            format!("invalid D2H DMA descriptor (code {code})")
                                        })
                                },
                                |ctx| {
                                    drain_high_pri(
                                        ctx,
                                        &queue,
                                        &mut load_sync_events,
                                        &load_batch_bufs,
                                    )
                                },
                            )
                        } else {
                            ensure_sync_events(&mut store_sync_events);
                            let total_keys = keys.len();
                            let mut count = 0usize;
                            let mut err: Option<String> = None;
                            let _ = ctx.poll_and_sync();
                            if queue.has_high_pri() {
                                drain_high_pri(
                                    &mut ctx,
                                    &queue,
                                    &mut load_sync_events,
                                    &load_batch_bufs,
                                );
                            }

                            struct PreparedChunk {
                                start: usize,
                                end: usize,
                                unc: Vec<(usize, ObjectKey)>,
                                buf_idx: usize,
                            }

                            let mut stream_dirty = false;

                            let launch_chunk =
                                |cs: usize,
                                 ce: usize,
                                 buf_idx: usize,
                                 ctx_ref: &WorkerCtx,
                                 pinned: &mut [PinnedHostBuf; 2],
                                 evts: &Option<[BlockingEventHandle; 2]>,
                                 batch_buf: &RefCell<BatchCopyBuf>,
                                 dirty: &mut bool|
                                 -> Result<PreparedChunk, String> {
                                    let mut unc = Vec::with_capacity(ce - cs);
                                    for (i, &key) in keys.iter().enumerate().take(ce).skip(cs) {
                                        if ctx_ref
                                            .managed
                                            .core()
                                            .resident_tiers(ARENA, key)
                                            .is_empty()
                                        {
                                            unc.push((i, key));
                                        }
                                    }
                                    if !unc.is_empty() {
                                        pinned[buf_idx]
                                        .ensure_capacity(unc.len() * len)
                                        .map_err(|code| {
                                            format!(
                                                "cudaHostAlloc({} bytes) failed with code {code}",
                                                unc.len() * len
                                            )
                                        })?;
                                        let host_base = pinned[buf_idx].addr();
                                        let mut batch = batch_buf.borrow_mut();
                                        batch.clear();
                                        for (j, &(orig_i, _key)) in unc.iter().enumerate() {
                                            batch
                                                .push(
                                                    host_base + j * len,
                                                    src_dev_ptrs[orig_i],
                                                    len,
                                                    CopyDirection::DeviceToHost,
                                                )
                                                .map_err(|code| {
                                                    format!(
                                                        "invalid D2H DMA descriptor (code {code})"
                                                    )
                                                })?;
                                        }
                                        let submit_res = DeviceCopyBackend::memcpy_batch_async(
                                            &batch,
                                            cuda_stream,
                                        );
                                        batch.clear();
                                        match submit_res {
                                            Ok(submitted) => {
                                                if submitted {
                                                    *dirty = true;
                                                }
                                            }
                                            Err((code, submitted)) => {
                                                if submitted {
                                                    *dirty = true;
                                                }
                                                return Err(format!(
                                                    "cudaMemcpyBatchAsync/cudaMemcpyAsync(D2H) failed with code {code}"
                                                ));
                                            }
                                        }
                                        if let Some(ev) = evts.as_ref() {
                                            ev[buf_idx].record(cuda_stream).map_err(|code| {
                                                format!("cudaEventRecord failed with code {code}")
                                            })?;
                                        }
                                    }
                                    Ok(PreparedChunk {
                                        start: cs,
                                        end: ce,
                                        unc,
                                        buf_idx,
                                    })
                                };

                            let mut next_start = 0usize;
                            let mut cur_opt = if next_start < total_keys {
                                let ce = (next_start + CHUNK).min(total_keys);
                                next_start = ce;
                                match launch_chunk(
                                    0,
                                    ce,
                                    0,
                                    &ctx,
                                    &mut pinned_d2h,
                                    &store_sync_events,
                                    &store_batch_buf,
                                    &mut stream_dirty,
                                ) {
                                    Ok(pc) => Some(pc),
                                    Err(e) => {
                                        err = Some(e);
                                        None
                                    }
                                }
                            } else {
                                None
                            };

                            while let Some(cur) = cur_opt.take() {
                                if !cur.unc.is_empty() {
                                    let sync_res = match store_sync_events.as_ref() {
                                        Some(ev) => ev[cur.buf_idx].synchronize().or_else(|_| {
                                            DeviceCopyBackend::stream_synchronize(cuda_stream)
                                        }),
                                        None => DeviceCopyBackend::stream_synchronize(cuda_stream),
                                    };
                                    if let Err(code) = sync_res {
                                        err = Some(format!("D2H sync failed with code {code}"));
                                        break;
                                    }
                                }

                                if next_start < total_keys {
                                    let cs = next_start;
                                    let ce = (cs + CHUNK).min(total_keys);
                                    next_start = ce;
                                    let next_buf = 1 - cur.buf_idx;
                                    match launch_chunk(
                                        cs,
                                        ce,
                                        next_buf,
                                        &ctx,
                                        &mut pinned_d2h,
                                        &store_sync_events,
                                        &store_batch_buf,
                                        &mut stream_dirty,
                                    ) {
                                        Ok(pc) => cur_opt = Some(pc),
                                        Err(e) => {
                                            err = Some(e);
                                            break;
                                        }
                                    }
                                }

                                let mut chunk_failed = false;
                                if !cur.unc.is_empty() {
                                    let host_bytes =
                                        pinned_d2h[cur.buf_idx].as_slice(cur.unc.len() * len);
                                    for (j, &(orig_i, key)) in cur.unc.iter().enumerate() {
                                        if j > 0 && j % 8 == 0 {
                                            let _ = ctx.poll_and_sync();
                                        }
                                        if !ctx.managed.core().resident_tiers(ARENA, key).is_empty()
                                        {
                                            continue;
                                        }
                                        let slice = &host_bytes[j * len..(j + 1) * len];
                                        if let Err(e) = ctx.put_host_blocking(key, slice) {
                                            eprintln!(
                                                "vericache-python: PutGpuToDramBatch partial stop at {orig_i}/{total_keys}: {e}"
                                            );
                                            err = Some(e.to_string());
                                            count = orig_i;
                                            chunk_failed = true;
                                            break;
                                        }
                                    }
                                }
                                if !chunk_failed {
                                    let mut verified_end = cur.end;
                                    for (idx, &k) in
                                        keys.iter().enumerate().take(cur.end).skip(cur.start)
                                    {
                                        if ctx.managed.core().resident_tiers(ARENA, k).is_empty() {
                                            verified_end = idx;
                                            err = Some(format!(
                                                "prescanned key at {idx}/{total_keys} evicted before commit"
                                            ));
                                            break;
                                        }
                                    }
                                    count = verified_end;
                                }
                                let _ = ctx.poll_and_sync();
                                if err.is_some() {
                                    break;
                                }
                                if queue.has_high_pri() {
                                    drain_high_pri(
                                        &mut ctx,
                                        &queue,
                                        &mut load_sync_events,
                                        &load_batch_bufs,
                                    );
                                }
                            }
                            if err.is_some() && stream_dirty {
                                let _ = DeviceCopyBackend::stream_synchronize(cuda_stream);
                            }
                            match err {
                                Some(_) if count > 0 => Ok(count),
                                Some(e) => Err(e),
                                None => Ok(count),
                            }
                        };
                        let _ = reply.send(res);
                    }
                    LowCommand::PutGpuPagedDramBatch {
                        keys,
                        gpu_block_ids,
                        regions,
                        cuda_stream,
                        reply,
                    } => {
                        const CHUNK: usize = 32;
                        let frame_size = ctx.frame_size;
                        let res = match regions.validate_and_zero_gaps(frame_size) {
                            Err(msg) => Err(msg),
                            Ok(zero_gaps) if ctx.host_pinned => {
                                ensure_sync_events(&mut store_sync_events);
                                store_into_pinned_host(
                                    &mut ctx,
                                    &keys,
                                    &store_batch_buf,
                                    store_sync_events.as_ref().map(|ev| &ev[0]),
                                    cuda_stream,
                                    |i, dst, batch| {
                                        if !zero_gaps.is_empty() {
                                            let frame = unsafe {
                                                core::slice::from_raw_parts_mut(
                                                    dst as *mut u8,
                                                    frame_size,
                                                )
                                            };
                                            for &(start, end) in &zero_gaps {
                                                frame[start..end].fill(0);
                                            }
                                        }
                                        for r in 0..regions.len() {
                                            let size = regions.sizes[r];
                                            if size == 0 {
                                                continue;
                                            }
                                            let src = gpu_block_ids[i]
                                                .checked_mul(regions.block_strides[r])
                                                .and_then(|off| {
                                                    regions.base_ptrs[r].checked_add(off)
                                                })
                                                .ok_or_else(|| {
                                                    "paged region src address overflow".to_owned()
                                                })?;
                                            batch
                                                .push(
                                                    dst + regions.offsets[r],
                                                    src,
                                                    size,
                                                    CopyDirection::DeviceToHost,
                                                )
                                                .map_err(|code| {
                                                    format!(
                                                        "invalid paged D2H DMA descriptor (code {code})"
                                                    )
                                                })?;
                                        }
                                        Ok(())
                                    },
                                    |ctx| {
                                        drain_high_pri(
                                            ctx,
                                            &queue,
                                            &mut load_sync_events,
                                            &load_batch_bufs,
                                        )
                                    },
                                )
                            }
                            Ok(zero_gaps) => {
                                ensure_sync_events(&mut store_sync_events);
                                let total_keys = keys.len();
                                let num_regions = regions.len();
                                let mut count = 0usize;
                                let mut err: Option<String> = None;
                                let _ = ctx.poll_and_sync();
                                if queue.has_high_pri() {
                                    drain_high_pri(
                                        &mut ctx,
                                        &queue,
                                        &mut load_sync_events,
                                        &load_batch_bufs,
                                    );
                                }

                                struct PreparedChunk {
                                    start: usize,
                                    end: usize,
                                    unc: Vec<(usize, ObjectKey)>,
                                    buf_idx: usize,
                                }

                                let mut stream_dirty = false;

                                let launch_chunk = |cs: usize,
                                                    ce: usize,
                                                    buf_idx: usize,
                                                    ctx_ref: &WorkerCtx,
                                                    pinned: &mut [PinnedHostBuf; 2],
                                                    evts: &Option<[BlockingEventHandle; 2]>,
                                                    batch_buf: &RefCell<BatchCopyBuf>,
                                                    dirty: &mut bool|
                                 -> Result<PreparedChunk, String> {
                                    let mut unc = Vec::with_capacity(ce - cs);
                                    for (i, &key) in keys.iter().enumerate().take(ce).skip(cs) {
                                        if ctx_ref
                                            .managed
                                            .core()
                                            .resident_tiers(ARENA, key)
                                            .is_empty()
                                        {
                                            unc.push((i, key));
                                        }
                                    }
                                    if !unc.is_empty() {
                                        pinned[buf_idx]
                                            .ensure_capacity(unc.len() * frame_size)
                                            .map_err(|code| {
                                                format!(
                                                    "cudaHostAlloc({} bytes) failed with code {code}",
                                                    unc.len() * frame_size
                                                )
                                            })?;
                                        let host_base = pinned[buf_idx].addr();
                                        let mut batch = batch_buf.borrow_mut();
                                        batch.clear();
                                        for (j, &(orig_i, _key)) in unc.iter().enumerate() {
                                            let block_id = gpu_block_ids[orig_i];
                                            let dst_block_base = host_base + j * frame_size;
                                            for r in 0..num_regions {
                                                let sz = regions.sizes[r];
                                                if sz == 0 {
                                                    continue;
                                                }
                                                let src_off = block_id
                                                    .checked_mul(regions.block_strides[r])
                                                    .ok_or_else(|| {
                                                        "gpu_block_id * block_stride overflow"
                                                            .to_string()
                                                    })?;
                                                let src_addr = regions.base_ptrs[r]
                                                    .checked_add(src_off)
                                                    .ok_or_else(|| {
                                                        "paged region src address overflow"
                                                            .to_string()
                                                    })?;
                                                let dst_addr = dst_block_base + regions.offsets[r];
                                                batch
                                                    .push(
                                                        dst_addr,
                                                        src_addr,
                                                        sz,
                                                        CopyDirection::DeviceToHost,
                                                    )
                                                    .map_err(|code| {
                                                        format!(
                                                            "invalid paged D2H DMA descriptor (code {code})"
                                                        )
                                                    })?;
                                            }
                                        }
                                        let submit_res = DeviceCopyBackend::memcpy_batch_async(
                                            &batch,
                                            cuda_stream,
                                        );
                                        batch.clear();
                                        match submit_res {
                                            Ok(submitted) => {
                                                if submitted {
                                                    *dirty = true;
                                                }
                                            }
                                            Err((code, submitted)) => {
                                                if submitted {
                                                    *dirty = true;
                                                }
                                                return Err(format!(
                                                    "paged D2H DMA submit failed with code {code}"
                                                ));
                                            }
                                        }
                                        if let Some(ev) = evts.as_ref() {
                                            ev[buf_idx].record(cuda_stream).map_err(|code| {
                                                format!("cudaEventRecord failed with code {code}")
                                            })?;
                                        }
                                    }
                                    Ok(PreparedChunk {
                                        start: cs,
                                        end: ce,
                                        unc,
                                        buf_idx,
                                    })
                                };

                                let mut next_start = 0usize;
                                let mut cur_opt = if next_start < total_keys {
                                    let ce = (next_start + CHUNK).min(total_keys);
                                    next_start = ce;
                                    match launch_chunk(
                                        0,
                                        ce,
                                        0,
                                        &ctx,
                                        &mut pinned_d2h,
                                        &store_sync_events,
                                        &store_batch_buf,
                                        &mut stream_dirty,
                                    ) {
                                        Ok(pc) => Some(pc),
                                        Err(e) => {
                                            err = Some(e);
                                            None
                                        }
                                    }
                                } else {
                                    None
                                };

                                while let Some(cur) = cur_opt.take() {
                                    if !cur.unc.is_empty() {
                                        let sync_res = match store_sync_events.as_ref() {
                                            Some(ev) => {
                                                ev[cur.buf_idx].synchronize().or_else(|_| {
                                                    DeviceCopyBackend::stream_synchronize(
                                                        cuda_stream,
                                                    )
                                                })
                                            }
                                            None => {
                                                DeviceCopyBackend::stream_synchronize(cuda_stream)
                                            }
                                        };
                                        if let Err(code) = sync_res {
                                            err = Some(format!(
                                                "paged D2H sync failed with code {code}"
                                            ));
                                            break;
                                        }
                                    }

                                    if next_start < total_keys {
                                        let cs = next_start;
                                        let ce = (cs + CHUNK).min(total_keys);
                                        next_start = ce;
                                        let next_buf = 1 - cur.buf_idx;
                                        match launch_chunk(
                                            cs,
                                            ce,
                                            next_buf,
                                            &ctx,
                                            &mut pinned_d2h,
                                            &store_sync_events,
                                            &store_batch_buf,
                                            &mut stream_dirty,
                                        ) {
                                            Ok(pc) => cur_opt = Some(pc),
                                            Err(e) => {
                                                err = Some(e);
                                                break;
                                            }
                                        }
                                    }

                                    if !cur.unc.is_empty() && !zero_gaps.is_empty() {
                                        let buf = pinned_d2h[cur.buf_idx]
                                            .as_mut_slice(cur.unc.len() * frame_size);
                                        for j in 0..cur.unc.len() {
                                            let base = j * frame_size;
                                            for &(gs, ge) in &zero_gaps {
                                                buf[base + gs..base + ge].fill(0);
                                            }
                                        }
                                    }

                                    let mut chunk_failed = false;
                                    if !cur.unc.is_empty() {
                                        let host_bytes = pinned_d2h[cur.buf_idx]
                                            .as_slice(cur.unc.len() * frame_size);
                                        for (j, &(orig_i, key)) in cur.unc.iter().enumerate() {
                                            if j > 0 && j % 8 == 0 {
                                                let _ = ctx.poll_and_sync();
                                            }
                                            if !ctx
                                                .managed
                                                .core()
                                                .resident_tiers(ARENA, key)
                                                .is_empty()
                                            {
                                                continue;
                                            }
                                            let slice =
                                                &host_bytes[j * frame_size..(j + 1) * frame_size];
                                            if let Err(e) = ctx.put_host_blocking(key, slice) {
                                                eprintln!(
                                                    "vericache-python: PutGpuPagedDramBatch partial stop at {orig_i}/{total_keys}: {e}"
                                                );
                                                err = Some(e.to_string());
                                                count = orig_i;
                                                chunk_failed = true;
                                                break;
                                            }
                                        }
                                    }

                                    if !chunk_failed {
                                        let mut verified_end = cur.end;
                                        for (idx, &k) in
                                            keys.iter().enumerate().take(cur.end).skip(cur.start)
                                        {
                                            if ctx
                                                .managed
                                                .core()
                                                .resident_tiers(ARENA, k)
                                                .is_empty()
                                            {
                                                verified_end = idx;
                                                err = Some(format!(
                                                    "prescanned key at {idx}/{total_keys} evicted before commit"
                                                ));
                                                break;
                                            }
                                        }
                                        count = verified_end;
                                    }
                                    let _ = ctx.poll_and_sync();
                                    if err.is_some() {
                                        break;
                                    }
                                    if queue.has_high_pri() {
                                        drain_high_pri(
                                            &mut ctx,
                                            &queue,
                                            &mut load_sync_events,
                                            &load_batch_bufs,
                                        );
                                    }
                                }
                                if err.is_some() && stream_dirty {
                                    let _ = DeviceCopyBackend::stream_synchronize(cuda_stream);
                                }
                                match err {
                                    Some(_) if count > 0 => Ok(count),
                                    Some(e) => Err(e),
                                    None => Ok(count),
                                }
                            }
                        };
                        let _ = reply.send(res);
                    }
                    LowCommand::SpillToNvme { key, reply } => {
                        let res = (|| -> Result<bool, String> {
                            if !ctx.has_nvme {
                                return Ok(false);
                            }
                            let presence = ctx.managed.core().locate(ARENA, key);
                            if !presence.has_published_on(TierKind::Dram) {
                                return Ok(false);
                            }
                            if !presence.has_published_on(TierKind::Nvme) {
                                ctx.ensure_capacity_blocking(TierKind::Nvme, 1)
                                    .map_err(|e| e.to_string())?;
                                let out = ctx
                                    .managed
                                    .core_mut()
                                    .copy_to_tier_async(
                                        ARENA,
                                        key,
                                        TierKind::Dram,
                                        TierKind::Nvme,
                                        &TransferOpts::new(),
                                    )
                                    .map_err(|e| e.to_string())?;
                                ctx.wait_block_published(&out.block)?;
                            }
                            let _ = ctx.managed.core_mut().evict(
                                ARENA,
                                key,
                                TierKind::Dram,
                                EvictMode::IfUnpinned,
                            );
                            let _ = ctx.poll_and_sync();
                            Ok(true)
                        })();
                        let _ = reply.send(res);
                    }
                    LowCommand::EvictTier { key, tier, reply } => {
                        let res = match ctx.managed.core_mut().evict(
                            ARENA,
                            key,
                            tier,
                            EvictMode::IfUnpinned,
                        ) {
                            Ok(EvictOutcome::Reclaimed | EvictOutcome::Draining { .. }) => {
                                let _ = ctx.poll_and_sync();
                                Ok(true)
                            }
                            Ok(EvictOutcome::NotFound | EvictOutcome::Pinned) => Ok(false),
                            Err(e) => Err(e.to_string()),
                        };
                        let _ = reply.send(res);
                    }
                    LowCommand::Poll { reply } => {
                        let _ = reply.send(ctx.poll_and_sync().map_err(|e| e.to_string()));
                    }
                    LowCommand::Shutdown { reply } => {
                        let _ = ctx.poll_and_sync();
                        let _ = reply.send(Ok(()));
                        shutdown = true;
                    }
                }
                ctx.sync_all();
                if shutdown {
                    break;
                }
            }
            NextWork::Timeout => {
                let _ = ctx.poll_and_sync();
            }
            NextWork::Disconnected => {
                let _ = ctx.poll_and_sync();
                break;
            }
        }
    }

    let _ = ctx.managed.shutdown();
}

unsafe fn read_key(key4: *const u64) -> Option<ObjectKey> {
    if key4.is_null() {
        return None;
    }
    let s = unsafe { core::slice::from_raw_parts(key4, 4) };
    Some(ObjectKey([s[0], s[1], s[2], s[3]]))
}

unsafe fn read_keys(keys4: *const u64, count: usize) -> Vec<ObjectKey> {
    let raw_keys = unsafe { core::slice::from_raw_parts(keys4, count * 4) };
    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * 4;
        keys.push(ObjectKey([
            raw_keys[base],
            raw_keys[base + 1],
            raw_keys[base + 2],
            raw_keys[base + 3],
        ]));
    }
    keys
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Result<Option<String>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 string: {e}"))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.to_owned()))
    }
}

/// Return pointer to thread-local null-terminated error string from the last failed call.
#[unsafe(no_mangle)]
pub extern "C" fn vericache_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Create a new `VeriCache` instance backed by a dedicated owning worker thread.
/// Returns null on error (inspect `vericache_last_error()`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_create(cfg: *const VeriCacheConfigC) -> *mut VeriCacheHandle {
    if cfg.is_null() {
        set_last_error("cfg pointer is null");
        return core::ptr::null_mut();
    }
    let c = unsafe { &*cfg };
    #[cfg(not(feature = "cuda"))]
    if c.gpu_device_id >= 0 {
        set_last_error("CUDA device support is disabled");
        return core::ptr::null_mut();
    }

    let has_gpu = c.gpu_device_id >= 0 && c.hbm_frames > 0;
    let has_rdma = c.num_peers > 0;

    let nvme_tier = match unsafe { cstr_to_string(c.nvme_dir) } {
        Ok(Some(dir)) if c.nvme_frames > 0 => Some(NvmeTierConfig {
            num_blocks: c.nvme_frames,
            backing: NvmeBacking::TempDir(PathBuf::from(dir)),
        }),
        Ok(_) => None,
        Err(e) => {
            set_last_error(e);
            return core::ptr::null_mut();
        }
    };
    let has_nvme = nvme_tier.is_some();

    let gpu_tier = if has_gpu {
        Some(GpuTierConfig {
            num_blocks: c.hbm_frames,
            backing: GpuBacking::Owned,
            rdma_capable: has_rdma,
        })
    } else {
        None
    };

    let host_pinned = has_gpu;
    let dram_tier = Some(DramTierConfig {
        num_blocks: c.dram_frames,
        backing: HostBacking::Owned { alignment: 4096 },
        pinning: if host_pinned {
            HostPinning::CudaRegister
        } else {
            HostPinning::None
        },
        rdma_capable: has_rdma,
    });

    let arena = ArenaConfig {
        id: ARENA,
        name: "default".to_owned(),
        block_size: c.frame_size,
        reserved_prefix_blocks: 0,
        gpu: gpu_tier,
        dram: dram_tier,
        nvme: nvme_tier,
    };

    let mut cache_cfg = CacheConfig::multi_arena(c.node_id, vec![arena]);
    if has_gpu {
        cache_cfg = cache_cfg.with_gpu_device(GpuDeviceConfig {
            device_id: c.gpu_device_id as u32,
            internal_event_ring: 64,
        });
    }
    if has_nvme {
        cache_cfg = cache_cfg.with_nvme_hub(NvmeHubConfig { queue_depth: 128 });
    }

    let mut peers = Vec::with_capacity(c.num_peers);
    if has_rdma {
        if c.peers.is_null() {
            set_last_error("num_peers > 0 but peers pointer is null");
            return core::ptr::null_mut();
        }
        let rdma_dev = match unsafe { cstr_to_string(c.rdma_device) } {
            Ok(d) => d,
            Err(e) => {
                set_last_error(e);
                return core::ptr::null_mut();
            }
        };
        let win = if c.rdma_windows_per_peer > 0 {
            c.rdma_windows_per_peer
        } else {
            8
        };
        cache_cfg = cache_cfg.with_rdma_hub(RdmaHubConfig {
            device_name: rdma_dev,
            gid_index: c.rdma_gid_index,
            windows_per_peer: win,
            cq_depth: 128,
            qp_depth: 64,
        });
        let raw_peers = unsafe { core::slice::from_raw_parts(c.peers, c.num_peers) };
        for p in raw_peers {
            let addr = match unsafe { cstr_to_string(p.tcp_addr) } {
                Ok(Some(a)) => a,
                Ok(None) => {
                    set_last_error("peer tcp_addr is empty");
                    return core::ptr::null_mut();
                }
                Err(e) => {
                    set_last_error(e);
                    return core::ptr::null_mut();
                }
            };
            peers.push(OwnedPeerSpec {
                peer_node_id: p.peer_node_id,
                tcp_addr: addr,
                is_listener: p.is_listener != 0,
                psn_hint: if p.psn_hint == 0 { 0x1000 } else { p.psn_hint },
            });
        }
    }

    let frame_size = c.frame_size;
    let owned_cfg = OwnedConfig {
        cache_cfg,
        peers,
        gpu_device_id: c.gpu_device_id,
        frame_size,
        dram_frames: c.dram_frames as usize,
        has_gpu,
        has_nvme,
        host_pinned,
    };
    let queue = Arc::new(WorkQueue::new());
    let key_mirror = Arc::new(LocalKeyMirror::new());
    let stats_mirror = Arc::new(AtomicCacheStats::new());
    let worker_queue = Arc::clone(&queue);
    let worker_key_mirror = Arc::clone(&key_mirror);
    let worker_stats_mirror = Arc::clone(&stats_mirror);
    let (ready_tx, ready_rx) = mpsc::channel();

    let worker = match thread::Builder::new()
        .name(format!("vericache-node-{}", c.node_id))
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            worker_loop(
                owned_cfg,
                worker_queue,
                worker_key_mirror,
                worker_stats_mirror,
                ready_tx,
            )
        }) {
        Ok(h) => h,
        Err(e) => {
            set_last_error(format!("failed to spawn worker thread: {e}"));
            return core::ptr::null_mut();
        }
    };

    match ready_rx.recv() {
        Ok(Ok(())) => Box::into_raw(Box::new(VeriCacheHandle {
            queue,
            key_mirror,
            stats_mirror,
            worker: Some(worker),
            frame_size,
        })),
        Ok(Err(msg)) => {
            queue.close();
            let _ = worker.join();
            set_last_error(msg);
            core::ptr::null_mut()
        }
        Err(_) => {
            queue.close();
            let _ = worker.join();
            set_last_error("worker thread exited unexpectedly during initialization");
            core::ptr::null_mut()
        }
    }
}

/// Gracefully shut down the `VeriCache` worker thread and free its handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_destroy(handle: *mut VeriCacheHandle) {
    if handle.is_null() {
        return;
    }
    let mut boxed = unsafe { Box::from_raw(handle) };
    let (rtx, rrx) = mpsc::channel();
    if boxed.send_low(LowCommand::Shutdown { reply: rtx }).is_ok() {
        let _ = rrx.recv();
    }
    boxed.queue.close();
    if let Some(w) = boxed.worker.take() {
        let _ = w.join();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_put_host(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
    data: *const u8,
    len: usize,
    out_ver_origin: *mut u16,
    out_ver_seq: *mut u64,
) -> i32 {
    if handle.is_null() || data.is_null() {
        set_last_error("null handle or data");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let h = unsafe { &*handle };
    if len != h.frame_size {
        set_last_error(format!(
            "length mismatch: got {len}, expected {}",
            h.frame_size
        ));
        return -2;
    }
    let buf = unsafe { core::slice::from_raw_parts(data, len) }.to_vec();
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::PutHost {
        key,
        data: buf,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok((orig, seq))) => {
            if !out_ver_origin.is_null() {
                unsafe { *out_ver_origin = orig };
            }
            if !out_ver_seq.is_null() {
                unsafe { *out_ver_seq = seq };
            }
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_get_host(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
    dst: *mut u8,
    len: usize,
    out_hit: *mut VeriCacheHitInfoC,
) -> i32 {
    if handle.is_null() || dst.is_null() {
        set_last_error("null handle or dst");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_high(HighCommand::GetHost {
        key,
        len,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok((info, data))) => {
            if info.found != 0 {
                let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, len) };
                dst_slice.copy_from_slice(&data);
            }
            if !out_hit.is_null() {
                unsafe { *out_hit = info };
            }
            info.found as i32
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_put_gpu_ptr(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
    src_dev_ptr: usize,
    len: usize,
    cuda_stream: usize,
    out_ver_origin: *mut u16,
    out_ver_seq: *mut u64,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::PutGpuPtr {
        key,
        src_dev_ptr,
        len,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok((orig, seq))) => {
            if !out_ver_origin.is_null() {
                unsafe { *out_ver_origin = orig };
            }
            if !out_ver_seq.is_null() {
                unsafe { *out_ver_seq = seq };
            }
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_get_gpu_ptr(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
    dst_dev_ptr: usize,
    len: usize,
    cuda_stream: usize,
    out_hit: *mut VeriCacheHitInfoC,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_high(HighCommand::GetGpuPtr {
        key,
        dst_dev_ptr,
        len,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(info)) => {
            if !out_hit.is_null() {
                unsafe { *out_hit = info };
            }
            info.found as i32
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_put_gpu_batch(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    src_dev_ptrs: *const usize,
    count: usize,
    len: usize,
    cuda_stream: usize,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if keys4.is_null() || src_dev_ptrs.is_null() {
        set_last_error("null keys4 or src_dev_ptrs");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let ptrs = unsafe { core::slice::from_raw_parts(src_dev_ptrs, count) }.to_vec();
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::PutGpuBatch {
        keys,
        src_dev_ptrs: ptrs,
        len,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(n)) => n as i32,
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_put_gpu_dram_batch(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    src_dev_ptrs: *const usize,
    count: usize,
    len: usize,
    cuda_stream: usize,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if keys4.is_null() || src_dev_ptrs.is_null() {
        set_last_error("null keys4 or src_dev_ptrs");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let ptrs = unsafe { core::slice::from_raw_parts(src_dev_ptrs, count) }.to_vec();
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::PutGpuToDramBatch {
        keys,
        src_dev_ptrs: ptrs,
        len,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(n)) => n as i32,
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_put_gpu_paged_dram_batch(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    gpu_block_ids: *const usize,
    count: usize,
    region_base_ptrs: *const usize,
    region_block_strides: *const usize,
    region_offsets: *const usize,
    region_sizes: *const usize,
    num_regions: usize,
    cuda_stream: usize,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if num_regions == 0 {
        set_last_error("num_regions must be > 0");
        return -2;
    }
    if keys4.is_null()
        || gpu_block_ids.is_null()
        || region_base_ptrs.is_null()
        || region_block_strides.is_null()
        || region_offsets.is_null()
        || region_sizes.is_null()
    {
        set_last_error("null pointer argument to vericache_put_gpu_paged_dram_batch");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let block_ids = unsafe { core::slice::from_raw_parts(gpu_block_ids, count) }.to_vec();
    let regions = PagedRegions {
        base_ptrs: unsafe { core::slice::from_raw_parts(region_base_ptrs, num_regions) }.to_vec(),
        block_strides: unsafe { core::slice::from_raw_parts(region_block_strides, num_regions) }
            .to_vec(),
        offsets: unsafe { core::slice::from_raw_parts(region_offsets, num_regions) }.to_vec(),
        sizes: unsafe { core::slice::from_raw_parts(region_sizes, num_regions) }.to_vec(),
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::PutGpuPagedDramBatch {
        keys,
        gpu_block_ids: block_ids,
        regions,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(n)) => n as i32,
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_get_gpu_batch(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    dst_dev_ptrs: *const usize,
    count: usize,
    len: usize,
    cuda_stream: usize,
    out_hits: *mut VeriCacheHitInfoC,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if keys4.is_null() || dst_dev_ptrs.is_null() {
        set_last_error("null keys4 or dst_dev_ptrs");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let ptrs = unsafe { core::slice::from_raw_parts(dst_dev_ptrs, count) }.to_vec();
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_high(HighCommand::GetGpuBatch {
        keys,
        dst_dev_ptrs: ptrs,
        len,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(hits)) => {
            let mut found_count = 0i32;
            if !out_hits.is_null() {
                let dst_hits = unsafe { core::slice::from_raw_parts_mut(out_hits, count) };
                for (i, hinfo) in hits.into_iter().enumerate() {
                    if hinfo.found != 0 {
                        found_count += 1;
                    }
                    dst_hits[i] = hinfo;
                }
            } else {
                for hinfo in hits {
                    if hinfo.found != 0 {
                        found_count += 1;
                    }
                }
            }
            found_count
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_get_gpu_paged_batch(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    gpu_block_ids: *const usize,
    count: usize,
    region_base_ptrs: *const usize,
    region_block_strides: *const usize,
    region_offsets: *const usize,
    region_sizes: *const usize,
    num_regions: usize,
    cuda_stream: usize,
    out_hits: *mut VeriCacheHitInfoC,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if num_regions == 0 {
        set_last_error("num_regions must be > 0");
        return -2;
    }
    if keys4.is_null()
        || gpu_block_ids.is_null()
        || region_base_ptrs.is_null()
        || region_block_strides.is_null()
        || region_offsets.is_null()
        || region_sizes.is_null()
    {
        set_last_error("null pointer argument to vericache_get_gpu_paged_batch");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let block_ids = unsafe { core::slice::from_raw_parts(gpu_block_ids, count) }.to_vec();
    let regions = PagedRegions {
        base_ptrs: unsafe { core::slice::from_raw_parts(region_base_ptrs, num_regions) }.to_vec(),
        block_strides: unsafe { core::slice::from_raw_parts(region_block_strides, num_regions) }
            .to_vec(),
        offsets: unsafe { core::slice::from_raw_parts(region_offsets, num_regions) }.to_vec(),
        sizes: unsafe { core::slice::from_raw_parts(region_sizes, num_regions) }.to_vec(),
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_high(HighCommand::GetGpuPagedBatch {
        keys,
        gpu_block_ids: block_ids,
        regions,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(hits)) => {
            let mut found_count = 0i32;
            if !out_hits.is_null() {
                let dst_hits = unsafe { core::slice::from_raw_parts_mut(out_hits, count) };
                for (i, hinfo) in hits.into_iter().enumerate() {
                    if hinfo.found != 0 {
                        found_count += 1;
                    }
                    dst_hits[i] = hinfo;
                }
            } else {
                for hinfo in hits {
                    if hinfo.found != 0 {
                        found_count += 1;
                    }
                }
            }
            found_count
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_get_gpu_paged_batch_flags(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    gpu_block_ids: *const usize,
    count: usize,
    region_base_ptrs: *const usize,
    region_block_strides: *const usize,
    region_offsets: *const usize,
    region_sizes: *const usize,
    num_regions: usize,
    cuda_stream: usize,
    out_flags: *mut u8,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if num_regions == 0 {
        set_last_error("num_regions must be > 0");
        return -2;
    }
    if keys4.is_null()
        || gpu_block_ids.is_null()
        || region_base_ptrs.is_null()
        || region_block_strides.is_null()
        || region_offsets.is_null()
        || region_sizes.is_null()
    {
        set_last_error("null pointer argument to vericache_get_gpu_paged_batch_flags");
        return -1;
    }
    let keys = unsafe { read_keys(keys4, count) };
    let block_ids = unsafe { core::slice::from_raw_parts(gpu_block_ids, count) }.to_vec();
    let regions = PagedRegions {
        base_ptrs: unsafe { core::slice::from_raw_parts(region_base_ptrs, num_regions) }.to_vec(),
        block_strides: unsafe { core::slice::from_raw_parts(region_block_strides, num_regions) }
            .to_vec(),
        offsets: unsafe { core::slice::from_raw_parts(region_offsets, num_regions) }.to_vec(),
        sizes: unsafe { core::slice::from_raw_parts(region_sizes, num_regions) }.to_vec(),
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_high(HighCommand::GetGpuPagedBatch {
        keys,
        gpu_block_ids: block_ids,
        regions,
        cuda_stream,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(hits)) => {
            let mut found_count = 0i32;
            if !out_flags.is_null() {
                let dst = unsafe { core::slice::from_raw_parts_mut(out_flags, count) };
                for (i, hinfo) in hits.into_iter().enumerate() {
                    if hinfo.found != 0 {
                        found_count += 1;
                        dst[i] = hinfo.location as u8;
                    } else {
                        dst[i] = 0;
                    }
                }
            } else {
                for hinfo in hits {
                    if hinfo.found != 0 {
                        found_count += 1;
                    }
                }
            }
            found_count
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_contains_batch_local(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    count: usize,
    out_locs: *mut i32,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if keys4.is_null() || out_locs.is_null() {
        set_last_error("null keys4 or out_locs");
        return -1;
    }
    let h = unsafe { &*handle };
    let out = unsafe { core::slice::from_raw_parts_mut(out_locs, count) };
    if !h.queue.is_alive() {
        out.fill(0);
        return 0;
    }
    let keys = unsafe { read_keys(keys4, count) };
    h.key_mirror.contains_batch_i32(&keys, out);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_contains_batch_local_flags(
    handle: *mut VeriCacheHandle,
    keys4: *const u64,
    count: usize,
    out_flags: *mut u8,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if keys4.is_null() || out_flags.is_null() {
        set_last_error("null keys4 or out_flags");
        return -1;
    }
    let h = unsafe { &*handle };
    let out = unsafe { core::slice::from_raw_parts_mut(out_flags, count) };
    if !h.queue.is_alive() {
        out.fill(0);
        return 0;
    }
    let keys = unsafe { read_keys(keys4, count) };
    h.key_mirror.contains_batch_u8(&keys, out);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_take_evicted_keys(
    handle: *mut VeriCacheHandle,
    out_keys_buf: *mut u8,
    max_keys: usize,
) -> usize {
    if handle.is_null() || out_keys_buf.is_null() || max_keys == 0 {
        return 0;
    }
    let Some(byte_len) = max_keys.checked_mul(32) else {
        return 0;
    };
    let h = unsafe { &*handle };
    let out = unsafe { core::slice::from_raw_parts_mut(out_keys_buf, byte_len) };
    h.key_mirror.take_evicted(out, max_keys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_spill_to_nvme(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::SpillToNvme { key, reply: rtx })
        .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(spilled)) => i32::from(spilled),
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_evict_tier(
    handle: *mut VeriCacheHandle,
    key4: *const u64,
    tier_kind: i32,
) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    let Some(key) = (unsafe { read_key(key4) }) else {
        set_last_error("null key4");
        return -1;
    };
    let tier = match tier_kind {
        1 => TierKind::Gpu,
        2 => TierKind::Dram,
        3 => TierKind::Nvme,
        _ => {
            set_last_error(format!("invalid tier_kind {tier_kind}"));
            return -2;
        }
    };
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::EvictTier {
        key,
        tier,
        reply: rtx,
    })
    .is_err()
    {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(evicted)) => i32::from(evicted),
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_poll(handle: *mut VeriCacheHandle) -> i32 {
    if handle.is_null() {
        set_last_error("null handle");
        return -1;
    }
    let h = unsafe { &*handle };
    let (rtx, rrx) = mpsc::channel();
    if h.send_low(LowCommand::Poll { reply: rtx }).is_err() {
        set_last_error("worker channel closed");
        return -3;
    }
    match rrx.recv() {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(e);
            -4
        }
        Err(_) => {
            set_last_error("worker reply channel closed");
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn vericache_stats(
    handle: *mut VeriCacheHandle,
    out_stats: *mut VeriCacheStatsC,
) -> i32 {
    if handle.is_null() || out_stats.is_null() {
        set_last_error("null handle or out_stats");
        return -1;
    }
    let h = unsafe { &*handle };
    unsafe { *out_stats = h.stats_mirror.snapshot() };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_regions_zero_gaps_exact_and_tail() {
        let exact = PagedRegions {
            base_ptrs: vec![0x1000, 0x2000],
            block_strides: vec![4096, 4096],
            offsets: vec![0, 2048],
            sizes: vec![2048, 2048],
        };
        assert_eq!(exact.validate_and_zero_gaps(4096).unwrap(), vec![]);

        let with_tail = PagedRegions {
            base_ptrs: vec![0x1000, 0x2000],
            block_strides: vec![2048, 2048],
            offsets: vec![0, 1024],
            sizes: vec![1024, 1500],
        };
        assert_eq!(
            with_tail.validate_and_zero_gaps(4096).unwrap(),
            vec![(2524, 4096)]
        );

        let unordered_with_gap = PagedRegions {
            base_ptrs: vec![0x1000, 0x2000],
            block_strides: vec![1024, 1024],
            offsets: vec![2048, 512],
            sizes: vec![1024, 512],
        };
        assert_eq!(
            unordered_with_gap.validate_and_zero_gaps(4096).unwrap(),
            vec![(0, 512), (1024, 2048), (3072, 4096)]
        );
    }

    #[test]
    fn paged_regions_rejects_invalid_and_overlapping() {
        let overlap = PagedRegions {
            base_ptrs: vec![0x1000, 0x2000],
            block_strides: vec![4096, 4096],
            offsets: vec![0, 1024],
            sizes: vec![2048, 1024],
        };
        assert!(overlap.validate_and_zero_gaps(4096).is_err());

        let oob = PagedRegions {
            base_ptrs: vec![0x1000],
            block_strides: vec![4096],
            offsets: vec![3000],
            sizes: vec![2000],
        };
        assert!(oob.validate_bounds(4096).is_err());

        let null_base = PagedRegions {
            base_ptrs: vec![0],
            block_strides: vec![4096],
            offsets: vec![0],
            sizes: vec![128],
        };
        assert!(null_base.validate_bounds(4096).is_err());
    }

    #[test]
    fn work_queue_prioritizes_high_over_low_and_wakes() {
        let q = Arc::new(WorkQueue::new());
        let (ltx, _lrx) = mpsc::channel();
        q.send_low(LowCommand::Poll { reply: ltx }).unwrap();
        assert!(!q.has_high_pri());
        q.send_high(HighCommand::Noop).unwrap();
        assert!(q.has_high_pri());

        assert!(matches!(
            q.recv_timeout(Duration::from_millis(10)),
            NextWork::High(HighCommand::Noop)
        ));
        assert!(!q.has_high_pri());
        assert!(matches!(
            q.recv_timeout(Duration::from_millis(10)),
            NextWork::Low(LowCommand::Poll { .. })
        ));

        let q2 = Arc::clone(&q);
        let t = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            q2.send_high(HighCommand::Noop).unwrap();
        });
        let t0 = Instant::now();
        assert!(matches!(
            q.recv_timeout(Duration::from_secs(2)),
            NextWork::High(HighCommand::Noop)
        ));
        assert!(t0.elapsed() < Duration::from_millis(500));
        t.join().unwrap();

        assert!(q.is_alive());
        q.close();
        assert!(!q.is_alive());
        assert!(q.send_high(HighCommand::Noop).is_err());
        assert!(matches!(
            q.recv_timeout(Duration::from_millis(10)),
            NextWork::Disconnected
        ));
    }

    #[test]
    fn dead_worker_contains_batch_returns_all_miss() {
        let queue = Arc::new(WorkQueue::new());
        let mirror = Arc::new(LocalKeyMirror::new());
        let k = ObjectKey([7, 8, 9, 10]);
        mirror.insert(TierKind::Dram, k);

        let mut handle = VeriCacheHandle {
            queue: Arc::clone(&queue),
            key_mirror: Arc::clone(&mirror),
            stats_mirror: Arc::new(AtomicCacheStats::new()),
            worker: None,
            frame_size: 4096,
        };
        let raw_k = k.0;
        let mut locs = [0i32; 1];
        let mut flags = [0u8; 1];

        unsafe {
            assert_eq!(
                vericache_contains_batch_local(&mut handle, raw_k.as_ptr(), 1, locs.as_mut_ptr()),
                0
            );
            assert_eq!(
                vericache_contains_batch_local_flags(
                    &mut handle,
                    raw_k.as_ptr(),
                    1,
                    flags.as_mut_ptr(),
                ),
                0
            );
        }
        assert_eq!(locs, [2]);
        assert_eq!(flags, [2]);

        let (hrtx, hrrx) = mpsc::channel();
        queue
            .send_high(HighCommand::GetHost {
                key: k,
                len: 4096,
                reply: hrtx,
            })
            .unwrap();
        let (lrtx, lrrx) = mpsc::channel();
        queue.send_low(LowCommand::Poll { reply: lrtx }).unwrap();

        let q_drop = Arc::clone(&queue);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = CloseQueueOnDrop(q_drop);
            panic!("simulated worker panic");
        }));
        assert!(!queue.is_alive());
        assert!(!queue.has_high_pri());
        assert!(hrrx.recv_timeout(Duration::from_millis(100)).is_err());
        assert!(lrrx.recv_timeout(Duration::from_millis(100)).is_err());

        unsafe {
            assert_eq!(
                vericache_contains_batch_local(&mut handle, raw_k.as_ptr(), 1, locs.as_mut_ptr()),
                0
            );
            assert_eq!(
                vericache_contains_batch_local_flags(
                    &mut handle,
                    raw_k.as_ptr(),
                    1,
                    flags.as_mut_ptr(),
                ),
                0
            );
        }
        assert_eq!(locs, [0]);
        assert_eq!(flags, [0]);
    }

    #[test]
    fn event_cursor_mirror_tracks_tiers_evictions_and_lag_resync() {
        let mut cache =
            VeriCache::open(CacheConfig::single_arena(0, 4096, 4).with_event_ring_cap(4)).unwrap();
        let mirror = Arc::new(LocalKeyMirror::new());
        let mut sync = MirrorSync::new(&cache, Arc::clone(&mirror));

        let k1 = ObjectKey([1, 2, 3, 4]);
        let k2 = ObjectKey([10, 20, 30, 40]);
        let k3 = ObjectKey([100, 200, 300, 400]);

        let b1 = cache
            .put_host(ARENA, k1, &[0xAAu8; 4096], SealMode::InsertIfAbsent)
            .unwrap();
        drop(b1);
        sync.sync(&cache);
        assert_eq!(mirror.lookup_loc(k1), 2);

        // Simulate multi-tier presence and verify partial tier removal does not emit eviction.
        mirror.insert(TierKind::Gpu, k1);
        assert_eq!(mirror.lookup_loc(k1), 1);
        mirror.remove(TierKind::Gpu, k1, false);
        assert_eq!(mirror.lookup_loc(k1), 2);
        let mut ev_buf = [0u8; 128];
        assert_eq!(mirror.take_evicted(&mut ev_buf, 4), 0);

        // Evict k1 from DRAM -> mirror removes it and records 32B LE eviction record.
        cache
            .evict(ARENA, k1, TierKind::Dram, EvictMode::IfUnpinned)
            .unwrap();
        sync.sync(&cache);
        assert_eq!(mirror.lookup_loc(k1), 0);
        assert_eq!(mirror.take_evicted(&mut ev_buf, 4), 1);
        let got = ObjectKey([
            u64::from_le_bytes(ev_buf[0..8].try_into().unwrap()),
            u64::from_le_bytes(ev_buf[8..16].try_into().unwrap()),
            u64::from_le_bytes(ev_buf[16..24].try_into().unwrap()),
            u64::from_le_bytes(ev_buf[24..32].try_into().unwrap()),
        ]);
        assert_eq!(got, k1);
        assert_eq!(mirror.take_evicted(&mut ev_buf, 4), 0);

        // Overflow the 4-entry event ring without reading to force `EventReadResult::Lagged`
        // and verify deterministic `snapshot_resident` recovery.
        for (k, fill) in [(k2, 0x11u8), (k3, 0x22u8)] {
            let b = cache
                .put_host(ARENA, k, &[fill; 4096], SealMode::InsertIfAbsent)
                .unwrap();
            drop(b);
        }
        cache
            .evict(ARENA, k2, TierKind::Dram, EvictMode::IfUnpinned)
            .unwrap();
        let b2 = cache
            .put_host(ARENA, k2, &[0x33u8; 4096], SealMode::InsertIfAbsent)
            .unwrap();
        drop(b2);
        cache
            .evict(ARENA, k2, TierKind::Dram, EvictMode::IfUnpinned)
            .unwrap();
        sync.sync(&cache);

        let mut flags = [0u8; 3];
        mirror.contains_batch_u8(&[k1, k2, k3], &mut flags);
        assert_eq!(flags, [0, 0, 2]);
        let _ = cache.shutdown();
    }

    #[test]
    fn c_abi_host_roundtrip_evict_and_stats() {
        let cfg = VeriCacheConfigC {
            node_id: 0,
            frame_size: 4096,
            dram_frames: 4,
            gpu_device_id: -1,
            hbm_frames: 0,
            nvme_dir: core::ptr::null(),
            nvme_frames: 0,
            rdma_device: core::ptr::null(),
            rdma_gid_index: 0,
            rdma_windows_per_peer: 0,
            peers: core::ptr::null(),
            num_peers: 0,
        };
        let handle = unsafe { vericache_create(&cfg) };
        assert!(!handle.is_null());

        let k1 = [11u64, 22, 33, 44];
        let payload = [0x5Au8; 4096];
        let mut orig = 0u16;
        let mut seq = 0u64;
        unsafe {
            assert_eq!(
                vericache_put_host(
                    handle,
                    k1.as_ptr(),
                    payload.as_ptr(),
                    payload.len(),
                    &mut orig,
                    &mut seq
                ),
                0
            );
            let mut flags = [0u8; 1];
            assert_eq!(
                vericache_contains_batch_local_flags(handle, k1.as_ptr(), 1, flags.as_mut_ptr()),
                0
            );
            assert_eq!(flags, [2]);

            let mut out = [0u8; 4096];
            let mut hit = VeriCacheHitInfoC::default();
            assert_eq!(
                vericache_get_host(handle, k1.as_ptr(), out.as_mut_ptr(), out.len(), &mut hit),
                1
            );
            assert_eq!(hit.found, 1);
            assert_eq!(hit.location, 2);
            assert_eq!(hit.version_origin, orig);
            assert_eq!(hit.version_seq, seq);
            assert_eq!(out, payload);

            assert_eq!(vericache_evict_tier(handle, k1.as_ptr(), 2), 1);
            let mut ev_raw = [0u8; 32];
            assert_eq!(
                vericache_take_evicted_keys(handle, ev_raw.as_mut_ptr(), 1),
                1
            );
            let got_k = [
                u64::from_le_bytes(ev_raw[0..8].try_into().unwrap()),
                u64::from_le_bytes(ev_raw[8..16].try_into().unwrap()),
                u64::from_le_bytes(ev_raw[16..24].try_into().unwrap()),
                u64::from_le_bytes(ev_raw[24..32].try_into().unwrap()),
            ];
            assert_eq!(got_k, k1);

            let mut st = VeriCacheStatsC::default();
            assert_eq!(vericache_stats(handle, &mut st), 0);
            assert_eq!(st.puts, 1);
            assert_eq!(st.dram_hits, 1);

            vericache_destroy(handle);
        }
    }

    #[test]
    fn atomic_stats_mirror_round_trip() {
        let m = AtomicCacheStats::new();
        let s = VeriCacheStatsC {
            puts: 7,
            gpu_hits: 1,
            dram_hits: 2,
            nvme_hits: 3,
            remote_hits: 4,
            misses: 5,
            policy_victims_rejected: 6,
            policy_victims_pinned: 8,
        };
        m.store_all(s);
        assert_eq!(m.snapshot(), s);
    }
}
