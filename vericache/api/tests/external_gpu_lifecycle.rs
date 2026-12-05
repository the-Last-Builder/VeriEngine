//! End-to-end integration tests for external GPU slab adoption, parked asynchronous
//! external GPU writes (`begin_gpu_write` / `rebind_gpu_write_key` / `park_external_gpu_write`
//! / `poll_external_gpu_write`), caller stream fence tickets (`record_caller_stream_fence` /
//! `advance_caller_timeline_event`), and direct-by-frame local leases.
#[cfg(all(feature = "rdma", feature = "cuda"))]
mod gpu_tests {
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::sync::{Mutex, OnceLock};

    use transfer::context::*;
    use transfer::cuda::{self, CudaEvent, CudaStream};
    use transfer::host::HostContext;
    use transfer::transport::ByteTransport;
    use vericache_core::backends::cuda::CudaBackend;
    use vericache_core::backends::host::HostBackend;
    use vericache_core::backends::{DeviceAttachment, DeviceBackend};
    use vericache_core::engine::{DistributedEngine, ExternalWritePoll};
    use vericache_core::frame::{STATE_DRAINING, STATE_EMPTY, STATE_INITIALIZING, STATE_PUBLISHED};
    use vericache_core::kernel::CacheCore;
    use vericache_core::spec::ObjectKey;
    use vericache_core::timeline::TimelineKind;
    use vstd::prelude::*;

    const FRAME_SIZE: usize = 4096;

    struct DummyTransport;
    impl ByteTransport for DummyTransport {
        type Error = std::io::Error;
        fn send_frame(&mut self, _bytes: &[u8]) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "unused",
            ))
        }
        fn try_recv_frame(&mut self) -> std::io::Result<Option<Vec<u8>>> {
            Ok(None)
        }
        fn recv_frame(&mut self) -> std::io::Result<Vec<u8>> {
            Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "unused",
            ))
        }
    }

    struct RawCudaDriver {
        cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
        cu_mem_free: unsafe extern "C" fn(u64) -> c_int,
        cu_memset_d8_async: unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> c_int,
        cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
        cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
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
            assert_eq!(
                rc, 0,
                "external slab cuMemFree_v2 must succeed (proving VeriCache did not double-free it)"
            );
        }
    }

    struct RawStreamGuard {
        raw: *mut c_void,
        destroy_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
    }
    impl Drop for RawStreamGuard {
        fn drop(&mut self) {
            let rc = unsafe { (self.destroy_fn)(self.raw) };
            assert_eq!(
                rc, 0,
                "external stream cuStreamDestroy_v2 must succeed (proving VeriCache did not double-destroy it)"
            );
        }
    }

    fn take_shard() -> ShardSources {
        static ALLOC: OnceLock<Mutex<ShardAllocator>> = OnceLock::new();
        let lock = ALLOC.get_or_init(|| {
            let ctx = NodeContext::try_bootstrap(0).expect("bootstrap node 0");
            Mutex::new(ShardAllocator::from_node_context(ctx))
        });
        lock.lock()
            .unwrap()
            .split_shard(1 << 20)
            .expect("split shard")
    }

    verus! {

    fn run_external_slab_and_async_write_lifecycle() {
        if cuda::device_count().unwrap_or(0) == 0 {
            assert!(
                    std::env::var_os("VERICACHE_REQUIRE_HW").is_none(),
                    "CUDA GPU required when VERICACHE_REQUIRE_HW is set"
                );
            eprintln!("SKIP external_slab_and_async_write_lifecycle: no CUDA GPU");
            return;
        }
        let drv = RawCudaDriver::load();
        let shard = take_shard();
        let num_gpu_frames = 4u32;
        let slab_bytes = (num_gpu_frames as usize) * FRAME_SIZE;

        // Allocate an external device slab that VeriCache adopts without owning.
        // Calling `cuda::device_count` above initialized the primary context for device 0.
        let mut slab_ptr: u64 = 0;
        assert_eq!(unsafe { (drv.cu_mem_alloc)(&mut slab_ptr, slab_bytes) }, 0);
        let _slab_guard = RawAllocGuard { ptr: slab_ptr, free_fn: drv.cu_mem_free };

        // Create two external caller compute streams that VeriCache adopts without owning.
        let mut raw_s0: *mut c_void = std::ptr::null_mut();
        let mut raw_s1: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { (drv.cu_stream_create)(&mut raw_s0, 1) }, 0);
        assert_eq!(unsafe { (drv.cu_stream_create)(&mut raw_s1, 1) }, 0);
        let _s0_guard = RawStreamGuard { raw: raw_s0, destroy_fn: drv.cu_stream_destroy };
        let _s1_guard = RawStreamGuard { raw: raw_s1, destroy_fn: drv.cu_stream_destroy };

        let mut core = CacheCore::from_shard_versions_with_buckets(
            0,
            FRAME_SIZE,
            Vec::new(),
            16,
            shard.version_start,
            shard.version_limit,
            64,
            Tracked(shard.instance.borrow()),
            Tracked(shard.version_instance.borrow()),
            shard.versions,
        );
        let tracked host_src = shard.events.borrow_mut().mint(EventSourceKind::host());
        let host = HostBackend::new(
            &mut core,
            Tracked(shard.instance.borrow()),
            Tracked(shard.alloc.borrow_mut()),
            Tracked(host_src),
            4,
            4096,
        ).unwrap();
        let tracked cuda_src = shard.events.borrow_mut().mint(EventSourceKind::cuda_stream());
        let mut cuda_backend = CudaBackend::with_external_slab(
            &mut core,
            Tracked(shard.instance.borrow()),
            Tracked(shard.alloc.borrow_mut()),
            Tracked(cuda_src),
            0,
            slab_ptr as usize,
            num_gpu_frames,
            16,
            true,
            FRAME_SIZE,
        ).unwrap();
        cuda_backend.attach_pinned_host(&core, &host).unwrap();
        assert!(!cuda_backend.device_buffer().is_owned_val());

        let tracked eng_src = shard.events.borrow_mut().mint(EventSourceKind::host());
        let eng_ctx = HostContext::new(Tracked(eng_src));
        let mut engine = DistributedEngine::<DummyTransport, CudaBackend<'_>>::new_multi_peer(
            core,
            &host,
            eng_ctx,
            DeviceAttachment::Borrowed(&cuda_backend),
            None,
            Vec::new(),
        ).unwrap();

        let tl0 = engine.register_timeline(TimelineKind::CudaStream { device: 0 }).unwrap();
        let tl1 = engine.register_timeline(TimelineKind::CudaStream { device: 0 }).unwrap();
        let tracked s0_src = shard.events.borrow_mut().mint(EventSourceKind::cuda_stream());
        let tracked s1_src = shard.events.borrow_mut().mint(EventSourceKind::cuda_stream());
        let mut s0 = CudaStream::adopt_raw(0, raw_s0 as usize, Tracked(s0_src)).unwrap();
        let mut s1 = CudaStream::adopt_raw(0, raw_s1 as usize, Tracked(s1_src)).unwrap();

        // 1. Reserve -> write directly on external compute stream -> rebind key -> park -> poll -> Published.
        let placeholder = ObjectKey([0xDEAD, 1, 0, 0]);
        let final_key = ObjectKey([42, 0, 0, 0]);
        let mut res = engine.begin_gpu_write(placeholder).unwrap();
        let frame1 = res.frame();
        let addr1 = res.device_addr();
        assert!(addr1 >= slab_ptr as usize && addr1 + FRAME_SIZE <= slab_ptr as usize + slab_bytes);
        assert_eq!(engine.core().frame_state(frame1), Some(STATE_INITIALIZING));

        assert_eq!(unsafe { (drv.cu_memset_d8_async)(addr1 as u64, 0x5A, FRAME_SIZE, raw_s0) }, 0);
        engine.rebind_gpu_write_key(&mut res, final_key).unwrap();
        assert_eq!(res.key(), final_key);

        let ev0 = CudaEvent::new(0, Ghost(0), Tracked(shard.instance.borrow())).unwrap();
        let pending = match engine.park_external_gpu_write(
            res,
            &mut s0,
            tl0,
            ev0,
            true,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(p) => p,
            Err((e, _, _)) => panic!("park_external_gpu_write failed: {e:?}"),
        };
        assert_ne!(pending.event_raw_handle(), 0);
        assert_eq!(unsafe { (drv.cu_stream_sync)(raw_s0) }, 0);

        let (published_frame, ev0) = match engine.poll_external_gpu_write(
            pending,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(ExternalWritePoll::Published { frame, event, .. }) => (frame, event),
            Ok(_) => panic!("expected Published, got non-published outcome"),
            Err((e, _)) => panic!("poll_external_gpu_write failed: {e:?}"),
        };
        assert_eq!(published_frame, frame1);
        assert_eq!(engine.core().frame_state(frame1), Some(STATE_PUBLISHED));

        // Verify device bytes landed directly in the adopted external slab.
        let mut host_check = vec![0u8; FRAME_SIZE];
        assert_eq!(
                unsafe { (drv.cu_memcpy_dtoh)(host_check.as_mut_ptr().cast(), addr1 as u64, FRAME_SIZE) },
                0
            );
        assert!(host_check.iter().all(|&b| b == 0x5A));

        // 2. Acquire direct-by-frame leases, fence reads on TWO streams, supersede with duplicate key,
        //    and confirm reclamation stays blocked until fences retire.
        let lease_a = engine.acquire_lease_gpu_by_frame(
            Tracked(shard.instance.borrow()),
            Tracked(shard.shares.borrow_mut()),
            frame1,
        ).unwrap().expect("published frame must lease");
        let lease_b = engine.acquire_lease_gpu_by_frame(
            Tracked(shard.instance.borrow()),
            Tracked(shard.shares.borrow_mut()),
            frame1,
        ).unwrap().expect("second concurrent lease");

        let mut fence_ev0 = ev0;
        let mut fence_ev1 = CudaEvent::new(0, Ghost(0), Tracked(shard.instance.borrow())).unwrap();
        let t_read0 = engine.record_caller_stream_fence(
            &mut s0,
            tl0,
            &mut fence_ev0,
            Tracked(shard.instance.borrow()),
        ).unwrap();
        let t_read1 = engine.record_caller_stream_fence(
            &mut s1,
            tl1,
            &mut fence_ev1,
            Tracked(shard.instance.borrow()),
        ).unwrap();
        engine.release_lease(
            Tracked(shard.instance.borrow()),
            lease_a.handle,
            lease_a.cap,
            t_read0,
        ).unwrap();
        engine.release_lease(
            Tracked(shard.instance.borrow()),
            lease_b.handle,
            lease_b.cap,
            t_read1,
        ).unwrap();

        // Publish a second frame with the SAME `final_key`: frame1 transitions to STATE_DRAINING.
        let mut res_dup = engine.begin_gpu_write(ObjectKey([0xDEAD, 2, 0, 0])).unwrap();
        let frame2 = res_dup.frame();
        assert_ne!(frame2, frame1);
        assert_eq!(
                unsafe { (drv.cu_memset_d8_async)(res_dup.device_addr() as u64, 0xA5, FRAME_SIZE, raw_s0) },
                0
            );
        engine.rebind_gpu_write_key(&mut res_dup, final_key).unwrap();
        let ev_dup = CudaEvent::new(0, Ghost(0), Tracked(shard.instance.borrow())).unwrap();
        let pending_dup = match engine.park_external_gpu_write(
            res_dup,
            &mut s0,
            tl0,
            ev_dup,
            true,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(p) => p,
            Err((e, _, _)) => panic!("park_external_gpu_write dup failed: {e:?}"),
        };
        assert_eq!(unsafe { (drv.cu_stream_sync)(raw_s0) }, 0);
        assert_eq!(unsafe { (drv.cu_stream_sync)(raw_s1) }, 0);

        let ev_dup = match engine.poll_external_gpu_write(
            pending_dup,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(ExternalWritePoll::Published { frame, event, .. }) => {
                assert_eq!(frame, frame2);
                event
            },
            Ok(_) => panic!("expected duplicate publish to succeed"),
            Err((e, _)) => panic!("poll duplicate failed: {e:?}"),
        };
        assert_eq!(engine.core().frame_state(frame1), Some(STATE_DRAINING));
        assert_eq!(engine.core().frame_state(frame2), Some(STATE_PUBLISHED));

        // Advance fence_ev1 (fence_ev0 was already retired by pending_dup on tl0) and reclaim frame1!
        let retired1 = engine.advance_caller_timeline_event(
            &fence_ev1,
            tl1,
            t_read1,
            Tracked(shard.instance.borrow()),
        ).unwrap();
        assert!(retired1);
        let reclaimed = engine.reclaim_all_draining();
        assert!(reclaimed >= 1);
        assert_eq!(engine.core().frame_state(frame1), Some(STATE_EMPTY));

        // 3. Cancel-to-abort in flight: parked write returns to STATE_EMPTY after event retires.
        let res_abort = engine.begin_gpu_write(ObjectKey([0xDEAD, 3, 0, 0])).unwrap();
        let frame_abort = res_abort.frame();
        assert_eq!(
                unsafe { (drv.cu_memset_d8_async)(res_abort.device_addr() as u64, 0x33, FRAME_SIZE, raw_s1) },
                0
            );
        let mut pending_abort = match engine.park_external_gpu_write(
            res_abort,
            &mut s1,
            tl1,
            ev_dup,
            true,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(p) => p,
            Err((e, _, _)) => panic!("park abort write failed: {e:?}"),
        };
        pending_abort.cancel_to_abort();
        assert!(!pending_abort.will_publish());
        assert_eq!(unsafe { (drv.cu_stream_sync)(raw_s1) }, 0);
        let ev_aborted = match engine.poll_external_gpu_write(
            pending_abort,
            Tracked(shard.instance.borrow()),
        ) {
            Ok(ExternalWritePoll::Aborted { frame, event }) => {
                assert_eq!(frame, frame_abort);
                event
            },
            Ok(_) => panic!("expected Aborted after cancel_to_abort"),
            Err((e, _)) => panic!("poll abort failed: {e:?}"),
        };
        assert_eq!(engine.core().frame_state(frame_abort), Some(STATE_EMPTY));

        // Cleanly destroy adopted streams/events before external guards run their destructors.
        let _ = fence_ev0.destroy();
        let _ = fence_ev1.destroy();
        let _ = ev_aborted.destroy();
        let _ = s0.destroy();
        let _ = s1.destroy();
        drop(engine);
        drop(cuda_backend);
    }

    } // verus!
    #[test]
    fn external_slab_and_async_write_lifecycle() {
        run_external_slab_and_async_write_lifecycle();
    }
}
