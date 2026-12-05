use vericache::transport::NoTransport;
use vericache::{CacheError, DefaultPolicy, GpuConfig, StorageConfig, VeriCache};
use vericache_core::spec::ObjectKey;

fn key(id: u64) -> ObjectKey {
    ObjectKey([id, 0, 0, 0])
}

#[test]
fn host_write_batch_dmas_into_published_pinned_frames() {
    use std::cell::Cell;
    use std::ffi::{c_char, c_int, c_uint, c_void};

    if transfer::cuda::device_count().unwrap_or(0) == 0 {
        assert!(
            std::env::var_os("VERICACHE_REQUIRE_HW").is_none(),
            "CUDA GPU required"
        );
        eprintln!("SKIP host_write_batch_dmas_into_published_pinned_frames: no CUDA GPU");
        return;
    }

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    let handle = unsafe { dlopen(b"libcuda.so.1\0".as_ptr().cast(), 1) };
    assert!(!handle.is_null(), "failed to dlopen libcuda.so.1");

    unsafe fn sym<T: Copy>(h: *mut c_void, name: &[u8]) -> T {
        let p = unsafe { dlsym(h, name.as_ptr().cast()) };
        assert!(
            !p.is_null(),
            "missing symbol {:?}",
            std::str::from_utf8(name)
        );
        unsafe { std::mem::transmute_copy(&p) }
    }

    let cu_stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int =
        unsafe { sym(handle, b"cuStreamCreate\0") };
    let cu_stream_sync: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { sym(handle, b"cuStreamSynchronize\0") };
    let cu_stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int =
        unsafe { sym(handle, b"cuStreamDestroy_v2\0") };
    let cu_memcpy_async: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int =
        unsafe { sym(handle, b"cuMemcpyAsync\0") };

    struct ExternalStream {
        raw: *mut c_void,
        destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    }
    impl Drop for ExternalStream {
        fn drop(&mut self) {
            let _ = unsafe { (self.destroy)(self.raw) };
        }
    }

    const SIZE: usize = 4096;
    let cfg = StorageConfig::new(0, SIZE, 4).with_gpu(GpuConfig::new(0, 2));
    VeriCache::<NoTransport, _, _, _>::with_session(
        cfg,
        Vec::new(),
        DefaultPolicy::default(),
        |cache| {
            assert!(cache.is_host_pinned());
            let mut upload_stream = cache.create_gpu_stream()?;
            let mut slots = [cache.alloc_gpu_slot()?, cache.alloc_gpu_slot()?];
            let payloads = [[0x51; SIZE], [0xA2; SIZE]];
            for (slot, bytes) in slots.iter_mut().zip(&payloads) {
                cache.write_gpu_slot(slot, &mut upload_stream, bytes)?;
            }
            let srcs = slots.each_ref().map(|slot| slot.device_addr() as u64);
            let mut stream = std::ptr::null_mut();
            assert_eq!(unsafe { cu_stream_create(&mut stream, 1) }, 0);
            let stream = ExternalStream {
                raw: stream,
                destroy: cu_stream_destroy,
            };
            let destinations = [Cell::new(0), Cell::new(0)];
            let keys = [key(1), key(2)];
            let written = cache.with_host_write_batch(
                &keys,
                |i, addr| {
                    destinations[i].set(addr);
                    Ok(())
                },
                || {
                    for (dst_cell, &src_addr) in destinations.iter().zip(&srcs) {
                        let rc = unsafe {
                            cu_memcpy_async(dst_cell.get() as u64, src_addr, SIZE, stream.raw)
                        };
                        if rc != 0 {
                            return Err(CacheError::Init(format!(
                                "D2H cuMemcpyAsync returned {rc}"
                            )));
                        }
                    }
                    let synced = unsafe { cu_stream_sync(stream.raw) };
                    if synced != 0 {
                        return Err(CacheError::Init(format!("stream sync returned {synced}")));
                    }
                    Ok(())
                },
            )?;
            assert_eq!(written, keys.len());
            for (i, key) in keys.into_iter().enumerate() {
                let mut lease = cache.lease_host(key)?.unwrap();
                assert_eq!(lease.slice().addr(), destinations[i].get());
                let mut actual = [0; SIZE];
                lease.copy_into(&mut actual)?;
                assert_eq!(actual, payloads[i]);
            }
            Ok(())
        },
    )
    .expect("DMA directly into published pinned frames");
}
