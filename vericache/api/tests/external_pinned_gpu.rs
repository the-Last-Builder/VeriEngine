//! Live CUDA hardware integration test for `HostBacking::External(ExternalHostSlab)`
//! paired with `HostPinning::ExternalPinned` (`cuPointerGetAttribute` verification and
//! non-owning borrowed drop lifecycle).

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vericache::{
    ArenaConfig, ArenaId, BlockState, CacheConfig, DramTierConfig, EvictMode, ExternalHostSlab,
    GpuBacking, GpuDeviceConfig, GpuTierConfig, HostBacking, HostPinning, ObjectKey, SealMode,
    TierKind, TransferOpts, VeriCache,
};

fn key(tag: u8) -> ObjectKey {
    ObjectKey([tag as u64; 4])
}

fn poll_until(cache: &mut VeriCache, mut pred: impl FnMut(&mut VeriCache) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !pred(cache) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for VeriCache progress"
        );
        cache.poll().expect("poll");
        std::thread::yield_now();
    }
}

#[test]
fn external_host_slab_with_external_pinned_dma_round_trip_preserves_caller_pin() {
    let a0 = ArenaId(0);

    // 1. Allocate and CUDA-pin a host slab via `owner_cache` (`HostPinning::CudaRegister`).
    let owner_cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "pin_owner".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 2,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 4,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::CudaRegister,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 16,
    });

    let owner_cache = VeriCache::open(owner_cfg).expect("open owner CUDA-registered cache");
    let region = owner_cache
        .host_slab_region(a0)
        .expect("owner host_slab_region");
    assert_eq!(region.block_size, 4096);
    assert_eq!(region.num_blocks, 4);
    assert_eq!(region.byte_len, 4 * 4096);

    // Park `owner_cache` untouched inside `keep_alive` while `borrowed_cache` exclusively
    // uses the backing pinned host slab.
    let owner_holder: Arc<Mutex<Option<VeriCache>>> = Arc::new(Mutex::new(Some(owner_cache)));
    let keep_alive: Arc<dyn Any + Send + Sync> = owner_holder.clone();

    // SAFETY: `region` points to `owner_cache`'s live, 4096-byte-aligned, CUDA-registered
    // Host DRAM slab (`4 * 4096` bytes). `owner_cache` is parked inside `owner_holder` and
    // is not accessed until `borrowed_cache` is completely shut down and dropped.
    let ext_slab = unsafe {
        ExternalHostSlab::from_raw_parts(region.base_addr, region.byte_len, 4096, keep_alive)
    }
    .expect("construct ExternalHostSlab");

    // 2. Adopt the externally CUDA-pinned slab via `HostPinning::ExternalPinned`
    //    (`cuPointerGetAttribute` validates both endpoints without calling `cuMemHostRegister`).
    let borrowed_cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "ext_pinned_borrower".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 4,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 4,
                backing: HostBacking::External(ext_slab),
                pinning: HostPinning::ExternalPinned,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 32,
    });

    let mut borrowed_cache =
        VeriCache::open(borrowed_cfg).expect("open VeriCache with HostPinning::ExternalPinned");

    // 3. Run real async H2D + D2H GPU DMA through the adopted externally-pinned host slab.
    let payload: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 23 + 9) & 0xFF) as u8)
        .collect();
    let put = borrowed_cache
        .put_host(a0, key(61), &payload, SealMode::InsertIfAbsent)
        .expect("put_host into ExternalPinned slab");
    drop(put);
    borrowed_cache.poll().expect("poll");

    let h2d = borrowed_cache
        .copy_to_tier_async(
            a0,
            key(61),
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("H2D from ExternalPinned slab");
    poll_until(&mut borrowed_cache, |_| {
        h2d.block.state() == BlockState::Published
    });
    drop(h2d);

    borrowed_cache
        .evict(a0, key(61), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict dram");
    borrowed_cache.poll().expect("poll evict");
    assert!(
        !borrowed_cache
            .locate(a0, key(61))
            .has_live_on(TierKind::Dram)
    );

    let d2h = borrowed_cache
        .copy_to_tier_async(
            a0,
            key(61),
            TierKind::Gpu,
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("D2H into ExternalPinned slab");
    poll_until(&mut borrowed_cache, |_| {
        d2h.block.state() == BlockState::Published
    });
    let dram_pin = borrowed_cache
        .pin(a0, key(61), TierKind::Dram)
        .expect("pin")
        .expect("hit");
    let mut got = vec![0u8; 4096];
    borrowed_cache
        .read_host(&dram_pin, &mut got)
        .expect("read_host");
    assert_eq!(got, payload);
    drop(d2h);
    drop(dram_pin);

    // 4. Shut down and drop `borrowed_cache`; it must NOT call `cuMemHostUnregister`.
    borrowed_cache.shutdown().expect("shutdown borrowed_cache");

    // 5. Reclaim `owner_cache` and verify its original CUDA pin still operates and shuts down cleanly.
    let mut owner_cache = owner_holder
        .lock()
        .expect("lock owner_holder")
        .take()
        .expect("owner_cache still parked");
    let owner_payload: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 41 + 3) & 0xFF) as u8)
        .collect();
    let p2 = owner_cache
        .put_host(a0, key(62), &owner_payload, SealMode::InsertIfAbsent)
        .expect("owner put_host after borrower drop");
    drop(p2);
    owner_cache.poll().expect("owner poll");
    let h2d2 = owner_cache
        .copy_to_tier_async(
            a0,
            key(62),
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("owner H2D after borrower drop");
    poll_until(&mut owner_cache, |_| {
        h2d2.block.state() == BlockState::Published
    });
    drop(h2d2);
    owner_cache
        .evict(a0, key(62), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("owner evict dram");
    owner_cache.poll().expect("owner poll");
    let d2h2 = owner_cache
        .copy_to_tier_async(
            a0,
            key(62),
            TierKind::Gpu,
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("owner D2H after borrower drop");
    poll_until(&mut owner_cache, |_| {
        d2h2.block.state() == BlockState::Published
    });
    let pin2 = owner_cache
        .pin(a0, key(62), TierKind::Dram)
        .expect("owner pin")
        .expect("owner hit");
    let mut got2 = vec![0u8; 4096];
    owner_cache
        .read_host(&pin2, &mut got2)
        .expect("owner read_host");
    assert_eq!(got2, owner_payload);
    drop(d2h2);
    drop(pin2);
    owner_cache.shutdown().expect("owner shutdown");
}

#[test]
fn external_host_slab_from_cu_mem_host_alloc_and_rejects_device_ptr() {
    use transfer::cuda;
    use vericache::HostAddr;
    use vstd::prelude::Tracked;

    let a0 = ArenaId(0);

    // 1. Allocate a genuine `cuMemHostAlloc` pinned host buffer (2 * 4096 = 8192 bytes)
    //    and adopt it at the `vericache` API boundary via `ExternalHostSlab` + `HostPinning::ExternalPinned`.
    let (pinned_buf, _) =
        cuda::alloc_host(Tracked::assume_new(), 8192).expect("cuMemHostAlloc 8192 bytes");
    let raw_host_addr = HostAddr::new(pinned_buf.as_host_slice().addr()).expect("non-null host");
    let pinned_holder: Arc<Mutex<Option<cuda::CudaHostBuffer>>> =
        Arc::new(Mutex::new(Some(pinned_buf)));
    let keep_alive: Arc<dyn Any + Send + Sync> = pinned_holder.clone();

    // SAFETY: `pinned_buf` is a live 8192-byte `cuMemHostAlloc` page-locked host allocation
    // kept alive inside `pinned_holder` until after `cache.shutdown()` completes.
    let ext_slab =
        unsafe { ExternalHostSlab::from_raw_parts(raw_host_addr, 8192, 4096, keep_alive) }
            .expect("construct ExternalHostSlab over cuMemHostAlloc");

    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "cu_mem_host_alloc_ext".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 2,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 2,
                backing: HostBacking::External(ext_slab),
                pinning: HostPinning::ExternalPinned,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 16,
    });

    let mut cache = VeriCache::open(cfg).expect("open VeriCache over cuMemHostAlloc ExternalSlab");
    let payload: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 29 + 13) & 0xFF) as u8)
        .collect();
    let put = cache
        .put_host(a0, key(63), &payload, SealMode::InsertIfAbsent)
        .expect("put_host");
    drop(put);
    cache.poll().expect("poll");
    let h2d = cache
        .copy_to_tier_async(
            a0,
            key(63),
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("H2D from cuMemHostAlloc");
    poll_until(&mut cache, |_| h2d.block.state() == BlockState::Published);
    drop(h2d);
    cache
        .evict(a0, key(63), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict dram");
    cache.poll().expect("poll");
    let d2h = cache
        .copy_to_tier_async(
            a0,
            key(63),
            TierKind::Gpu,
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("D2H into cuMemHostAlloc");
    poll_until(&mut cache, |_| d2h.block.state() == BlockState::Published);
    let pin = cache
        .pin(a0, key(63), TierKind::Dram)
        .expect("pin")
        .expect("hit");
    let mut got = vec![0u8; 4096];
    cache.read_host(&pin, &mut got).expect("read_host");
    assert_eq!(got, payload);
    drop(d2h);
    drop(pin);
    cache.shutdown().expect("shutdown cuMemHostAlloc cache");

    // Borrower dropped without calling `cuMemFreeHost`/`cuMemHostUnregister`; owner still drops cleanly.
    let _owner_buf = pinned_holder
        .lock()
        .expect("lock pinned_holder")
        .take()
        .expect("pinned_buf still alive");

    // 2. Negative check: a GPU device pointer (`CU_MEMORYTYPE_DEVICE`) must be rejected by
    //    `HostPinning::ExternalPinned` (`cuPointerGetAttribute` != `CU_MEMORYTYPE_HOST`).
    let (dev_buf, _) = cuda::alloc_device(Tracked::assume_new(), 0, 4096).expect("cuMemAlloc 4096");
    let dev_as_host =
        HostAddr::new(dev_buf.device_addr().expect("dev addr").get() as usize).expect("non-zero");
    let dev_keep: Arc<dyn Any + Send + Sync> = Arc::new(Mutex::new(dev_buf));
    // SAFETY: only passed to `cuPointerGetAttribute` which fails closed on `CU_MEMORYTYPE_DEVICE`
    // before any host read/write can occur.
    let bad_slab = unsafe { ExternalHostSlab::from_raw_parts(dev_as_host, 4096, 4096, dev_keep) }
        .expect("construct slab wrapper");
    let bad_cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "bad_dev_as_host".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 2,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 1,
                backing: HostBacking::External(bad_slab),
                pinning: HostPinning::ExternalPinned,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 16,
    });
    assert!(
        VeriCache::open(bad_cfg).is_err(),
        "HostPinning::ExternalPinned must reject CU_MEMORYTYPE_DEVICE pointers"
    );
}
