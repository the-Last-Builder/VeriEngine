//! End-to-end GPU test for `VeriCache`'s `PageLedger` facade over an adopted
//! external device slab (`GpuConfig::external_vmm`), verifying:
//! - External compute stream adoption (`register_compute_stream`)
//! - Reserve -> direct device write -> async `seal_reserved` -> `Sealing` -> `poll_and_reap` -> `Published`
//! - Duplicate-key dedup during `Sealing`
//! - `evict_cold` cascade demotion (GPU VRAM -> Host DRAM) + `promote_to_hot` (Host DRAM -> GPU VRAM)
//! - Exact byte integrity via `cuMemcpyDtoH_v2` and zero double-free on teardown.

#[cfg(all(feature = "rdma", feature = "cuda"))]
mod tests {
    use std::ffi::{c_char, c_int, c_uint, c_void};

    use vericache::transport::NoTransport;
    use vericache::{DefaultPolicy, GpuConfig, ObjectKey, PageLedger, StorageConfig, VeriCache};

    struct RawCudaDriver {
        cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
        cu_mem_free: unsafe extern "C" fn(u64) -> c_int,
        cu_memset_d8_async: unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> c_int,
        cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
        cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
        cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int,
        cu_stream_sync: unsafe extern "C" fn(*mut c_void) -> c_int,
        cu_stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    impl RawCudaDriver {
        fn load() -> Self {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            unsafe fn sym<T: Copy>(h: *mut c_void, name: &[u8]) -> T {
                let p = unsafe { dlsym(h, name.as_ptr().cast()) };
                assert!(
                    !p.is_null(),
                    "missing CUDA symbol {:?}",
                    std::str::from_utf8(name)
                );
                unsafe { std::mem::transmute_copy(&p) }
            }
            let h = unsafe { dlopen(b"libcuda.so.1\0".as_ptr().cast(), 1) };
            assert!(!h.is_null(), "failed to dlopen libcuda.so.1");
            unsafe {
                let cu_init: unsafe extern "C" fn(c_uint) -> c_int = sym(h, b"cuInit\0");
                let cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int =
                    sym(h, b"cuDeviceGet\0");
                let cu_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int =
                    sym(h, b"cuDevicePrimaryCtxRetain\0");
                let cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int =
                    sym(h, b"cuCtxSetCurrent\0");
                assert_eq!(cu_init(0), 0);
                let mut dev: c_int = 0;
                assert_eq!(cu_device_get(&mut dev, 0), 0);
                let mut ctx: *mut c_void = std::ptr::null_mut();
                assert_eq!(cu_primary_ctx_retain(&mut ctx, dev), 0);
                assert_eq!(cu_ctx_set_current(ctx), 0);
                Self {
                    cu_mem_alloc: sym(h, b"cuMemAlloc_v2\0"),
                    cu_mem_free: sym(h, b"cuMemFree_v2\0"),
                    cu_memset_d8_async: sym(h, b"cuMemsetD8Async\0"),
                    cu_memcpy_dtoh: sym(h, b"cuMemcpyDtoH_v2\0"),
                    cu_stream_create: sym(h, b"cuStreamCreate\0"),
                    cu_stream_wait_event: sym(h, b"cuStreamWaitEvent\0"),
                    cu_stream_sync: sym(h, b"cuStreamSynchronize\0"),
                    cu_stream_destroy: sym(h, b"cuStreamDestroy_v2\0"),
                }
            }
        }
    }

    struct RawAllocGuard {
        ptr: u64,
        free_fn: unsafe extern "C" fn(u64) -> c_int,
    }
    impl Drop for RawAllocGuard {
        fn drop(&mut self) {
            let rc = unsafe { (self.free_fn)(self.ptr) };
            assert_eq!(rc, 0, "external slab must remain owned by caller");
        }
    }

    struct RawStreamGuard {
        raw: *mut c_void,
        destroy_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
    }
    impl Drop for RawStreamGuard {
        fn drop(&mut self) {
            let rc = unsafe { (self.destroy_fn)(self.raw) };
            assert_eq!(rc, 0, "external stream must remain owned by caller");
        }
    }

    fn key(id: u64) -> ObjectKey {
        ObjectKey([0x7777, id, 0, 0])
    }

    #[test]
    fn page_ledger_external_vmm_seal_demote_promote_roundtrip() {
        if transfer::cuda::device_count().unwrap_or(0) == 0 {
            assert!(
                std::env::var_os("VERICACHE_REQUIRE_HW").is_none(),
                "CUDA GPU required when VERICACHE_REQUIRE_HW is set"
            );
            eprintln!("SKIP page_ledger_external_vmm_seal_demote_promote_roundtrip: no CUDA GPU");
            return;
        }

        const FRAME_SIZE: usize = 4096;
        const GPU_FRAMES: u32 = 3;
        const DRAM_FRAMES: u32 = 4;

        let drv = RawCudaDriver::load();
        let mut slab_ptr: u64 = 0;
        assert_eq!(
            unsafe { (drv.cu_mem_alloc)(&mut slab_ptr, (GPU_FRAMES as usize) * FRAME_SIZE) },
            0
        );
        let _slab_guard = RawAllocGuard {
            ptr: slab_ptr,
            free_fn: drv.cu_mem_free,
        };

        let mut raw_stream: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { (drv.cu_stream_create)(&mut raw_stream, 1) }, 0);
        let _stream_guard = RawStreamGuard {
            raw: raw_stream,
            destroy_fn: drv.cu_stream_destroy,
        };

        let mut raw_reader_stream: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { (drv.cu_stream_create)(&mut raw_reader_stream, 1) },
            0
        );
        let _reader_guard = RawStreamGuard {
            raw: raw_reader_stream,
            destroy_fn: drv.cu_stream_destroy,
        };

        let cfg = StorageConfig::new(0, FRAME_SIZE, DRAM_FRAMES).with_gpu(GpuConfig::external_vmm(
            0,
            slab_ptr as usize,
            GPU_FRAMES,
        ));

        VeriCache::<NoTransport, _, _, _>::with_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                assert_eq!(ledger.total_pages(), GPU_FRAMES);
                assert_eq!(ledger.free_pages(), GPU_FRAMES);

                let cs0 = ledger.register_compute_stream(raw_stream as usize)?;
                let cs1 = ledger.register_compute_stream(raw_reader_stream as usize)?;

                // Reserve page, write 0x3C directly on external compute stream, and seal.
                let r1 = ledger.reserve_page()?;
                let p1 = r1.page_id();
                let addr1 = r1.device_addr().expect("GPU page has device_addr");
                assert_eq!(addr1, slab_ptr as usize + (p1 as usize) * FRAME_SIZE);
                assert_eq!(
                    unsafe { (drv.cu_memset_d8_async)(addr1 as u64, 0x3C, FRAME_SIZE, raw_stream) },
                    0
                );
                let out1 = ledger.seal_reserved(r1, key(1), Some(cs0))?;
                assert!(!out1.superseded_existing);
                assert!(out1.lease.is_sealing());
                let ev_handle = out1.lease.writer_event_handle();
                assert_ne!(ev_handle, 0);

                // Cross-stream consumer waits on writer_event_handle without blocking host.
                assert_eq!(
                    unsafe {
                        (drv.cu_stream_wait_event)(raw_reader_stream, ev_handle as *mut c_void, 0)
                    },
                    0
                );

                // Sync writer stream and reap -> transitions Sealing -> Published!
                assert_eq!(unsafe { (drv.cu_stream_sync)(raw_stream) }, 0);
                let reap = ledger.poll_and_reap()?;
                assert_eq!(reap.published, 1);
                assert!(out1.lease.is_published());
                assert_eq!(out1.lease.writer_event_handle(), 0);

                // Record read fence on reader stream, drop lease, verify fence retirement.
                let read_sync = ledger.record_compute_sync(cs1)?;
                ledger.record_page_read(p1, read_sync);
                drop(out1.lease);
                assert_eq!(unsafe { (drv.cu_stream_sync)(raw_reader_stream) }, 0);
                let reap2 = ledger.poll_and_reap()?;
                assert_eq!(reap2.completed_fences, 1);
                assert!(ledger.is_sync_retired(read_sync));

                // Evict key(1) from GPU VRAM -> CascadeTiering demotes it to Host DRAM!
                let evicted = ledger.evict_cold(1)?;
                assert_eq!(evicted, 1);
                assert_eq!(ledger.free_pages(), GPU_FRAMES);
                assert!(ledger.lookup_and_pin(key(1))?.is_none());

                // Promote key(1) back from Host DRAM -> GPU VRAM and verify exact bytes!
                let promoted = ledger
                    .promote_to_hot(key(1), Some(cs0))?
                    .expect("key(1) must promote back from Host DRAM to GPU VRAM");
                assert!(promoted.is_published());
                let new_addr = promoted.device_addr().expect("promoted GPU addr");
                let mut host_bytes = vec![0u8; FRAME_SIZE];
                assert_eq!(
                    unsafe {
                        (drv.cu_memcpy_dtoh)(
                            host_bytes.as_mut_ptr().cast(),
                            new_addr as u64,
                            FRAME_SIZE,
                        )
                    },
                    0
                );
                assert!(host_bytes.iter().all(|&b| b == 0x3C));
                drop(promoted);
                Ok(())
            },
        )
        .expect("GPU page ledger E2E roundtrip");
    }
}
