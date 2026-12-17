//! Primary NVIDIA CUDA context RAII owner and per-device capture/lifecycle lock.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_char, c_int};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Discovered PCIe NUMA affinity and preferred active RDMA HCA for a local CUDA device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceNumaAffinity {
    /// PCIe bus/device/function address (`dddd:bb:dd.0`).
    pub pci_bdf: String,
    /// Local Linux NUMA node ID (`None` on single-socket/virtualized hosts reporting `-1`).
    pub numa_node: Option<u32>,
    /// Number of logical CPUs applied to this process via `sched_setaffinity` (`0` when unpinned).
    pub cpu_count: usize,
    /// Deterministically selected active `mlx5`/InfiniBand HCA local to `numa_node` (or first active HCA).
    pub preferred_rdma_device: Option<String>,
}

use super::dlopen::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
    CU_STREAM_NON_BLOCKING, CUcontext, CUdevice, CUstream, CudaDriver,
};
use crate::error::CudaError;

/// Returns the process-wide per-device lifecycle `RwLock` protecting CUDA Graph capture windows
/// (`write` lock) from concurrent context-mutating or implicit-sync CUDA Driver APIs on other
/// threads sharing the same GPU's primary `CUcontext` (`read` lock).
fn device_capture_rwlock(device_ordinal: c_int) -> Arc<RwLock<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<c_int, Arc<RwLock<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    Arc::clone(
        guard
            .entry(device_ordinal)
            .or_insert_with(|| Arc::new(RwLock::new(()))),
    )
}

/// Retained primary CUDA context for one NVIDIA GPU device.
pub struct CudaContext {
    driver: &'static CudaDriver,
    device_ordinal: c_int,
    device: CUdevice,
    ctx: CUcontext,
    capture_lock: Arc<RwLock<()>>,
    util_stream: Mutex<CUstream>,
    device_name: String,
    sm_major: u32,
    sm_minor: u32,
    vmm_supported: bool,
    gdr_vmm_supported: bool,
    multicast_supported: bool,
    max_optin_shared_mem: u32,
    l2_cache_size_bytes: usize,
    numa_node: Option<i32>,
}

// SAFETY: A retained CUDA primary context handle may be transferred and referenced across
// threads as long as each CUDA Driver call binds it with `cuCtxSetCurrent`.
unsafe impl Send for CudaContext {}
// SAFETY: Driver API calls on a primary context are thread-safe when callers synchronize streams
// and avoid concurrent mutation of non-thread-safe handles.
unsafe impl Sync for CudaContext {}

impl CudaContext {
    /// Retains the primary CUDA context for `device_ordinal` and queries hardware capabilities.
    pub fn new(device_ordinal: i32) -> Result<Arc<Self>, CudaError> {
        let driver = CudaDriver::load()?;
        let device = lookup_cuda_device(driver, device_ordinal, "CudaContext::new")?;

        const DEVICE_NAME_CAP: usize = 256;
        const DEVICE_NAME_CAP_C: c_int = 256;
        let mut name_buf = [0 as c_char; DEVICE_NAME_CAP];
        // SAFETY: `name_buf` is a 256-byte writable buffer valid for `cuDeviceGetName`.
        let rc =
            unsafe { (driver.cuDeviceGetName)(name_buf.as_mut_ptr(), DEVICE_NAME_CAP_C, device) };
        driver.check(rc, "cuDeviceGetName")?;
        // SAFETY: `cuDeviceGetName` writes a NUL-terminated ASCII device name into `name_buf`.
        let device_name = unsafe {
            CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let sm_major = u32::try_from(query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )?)
        .map_err(|_| {
            CudaError::cuda_driver(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
                "non-negative SM major version",
                "negative",
                "CUDA driver reported negative compute capability major version",
            )
        })?;
        let sm_minor = u32::try_from(query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )?)
        .map_err(|_| {
            CudaError::cuda_driver(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
                "non-negative SM minor version",
                "negative",
                "CUDA driver reported negative compute capability minor version",
            )
        })?;
        let vmm_supported = query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        )? != 0;
        let gdr_vmm_supported = query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
        )
        .unwrap_or(0)
            != 0;
        let multicast_supported =
            query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED).unwrap_or(0)
                != 0;
        let max_optin_shared_mem = query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(49_152);
        let l2_raw = query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(64 * 1024 * 1024);
        let l2_cache_size_bytes = usize::try_from(l2_raw)
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or(64 * 1024 * 1024);

        let numa_node = detect_gpu_numa_node(driver, device);
        let capture_lock = device_capture_rwlock(device_ordinal);

        struct PrimaryCtxGuard {
            driver: &'static CudaDriver,
            device: CUdevice,
            armed: bool,
        }
        impl Drop for PrimaryCtxGuard {
            fn drop(&mut self) {
                if self.armed {
                    // SAFETY: Release the primary context reference acquired in `CudaContext::new`.
                    let _ = unsafe { (self.driver.cuDevicePrimaryCtxRelease)(self.device) };
                }
            }
        }

        let (ctx, util_stream) = {
            let _lifecycle = capture_lock
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut ctx: CUcontext = std::ptr::null_mut();
            // SAFETY: `ctx` is a valid stack `CUcontext` out-pointer and `device` is a valid `CUdevice`.
            let rc = unsafe { (driver.cuDevicePrimaryCtxRetain)(&mut ctx, device) };
            driver.check(rc, "cuDevicePrimaryCtxRetain")?;
            let mut ctx_guard = PrimaryCtxGuard {
                driver,
                device,
                armed: true,
            };

            // SAFETY: `ctx` was just retained by `cuDevicePrimaryCtxRetain`.
            let rc = unsafe { (driver.cuCtxSetCurrent)(ctx) };
            driver.check(rc, "cuCtxSetCurrent")?;

            let mut util_stream: CUstream = std::ptr::null_mut();
            // SAFETY: `util_stream` is a valid aligned out-pointer and `ctx` is current on this thread.
            let rc = unsafe { (driver.cuStreamCreate)(&mut util_stream, CU_STREAM_NON_BLOCKING) };
            driver.check(rc, "cuStreamCreate(util_stream)")?;

            ctx_guard.armed = false;
            (ctx, util_stream)
        };

        Ok(Arc::new(Self {
            driver,
            device_ordinal,
            device,
            ctx,
            capture_lock,
            util_stream: Mutex::new(util_stream),
            device_name,
            sm_major,
            sm_minor,
            vmm_supported,
            gdr_vmm_supported,
            multicast_supported,
            max_optin_shared_mem,
            l2_cache_size_bytes,
            numa_node,
        }))
    }

    /// Binds this device's primary context as current on the calling OS thread.
    pub fn bind_current(&self) -> Result<(), CudaError> {
        // SAFETY: `self.ctx` remains retained for the entire lifetime of `self`.
        let rc = unsafe { (self.driver.cuCtxSetCurrent)(self.ctx) };
        self.driver.check(rc, "cuCtxSetCurrent")
    }

    pub(super) fn ensure_same_device(&self, other: &Self, subject: &str) -> Result<(), CudaError> {
        if self.device_ordinal != other.device_ordinal {
            return Err(CudaError::caller_api(
                subject,
                format!("CUDA device {}", self.device_ordinal),
                format!("CUDA device {}", other.device_ordinal),
                "cross-device CUDA handle passed to single-device operation",
            ));
        }
        Ok(())
    }

    /// Acquires the exclusive per-device guard across `cuStreamBeginCapture` .. `cuStreamEndCapture`.
    pub(super) fn lock_graph_capture(&self) -> RwLockWriteGuard<'_, ()> {
        self.capture_lock
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Acquires the shared per-device lifecycle guard around cold-path context-mutating driver APIs.
    pub(super) fn lock_context_lifecycle(&self) -> RwLockReadGuard<'_, ()> {
        self.capture_lock
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Executes `f` against this context's dedicated non-blocking utility stream and synchronizes
    /// only that stream before returning.
    pub(super) fn with_util_stream<F>(&self, subject: &str, f: F) -> Result<(), CudaError>
    where
        F: FnOnce(CUstream) -> Result<(), CudaError>,
    {
        self.bind_current()?;
        let guard = self
            .util_stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stream = *guard;
        let res = f(stream);
        // SAFETY: `stream` is this context's live non-blocking utility stream and `self.ctx` is bound.
        let sync_rc = unsafe { (self.driver.cuStreamSynchronize)(stream) };
        res?;
        self.driver
            .check(sync_rc, &format!("cuStreamSynchronize({subject})"))
    }

    pub(super) fn driver(&self) -> &'static CudaDriver {
        self.driver
    }

    /// Whether the loaded CUDA Driver exports `cuLaunchKernelEx` (for cluster / PDL launches).
    pub(crate) fn supports_launch_ex(&self) -> bool {
        self.driver.cuLaunchKernelEx.is_some()
    }

    /// CUDA device ordinal (`0..device_count`).
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    /// Human-readable GPU product name.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Compute capability `(major, minor)`.
    pub fn compute_capability(&self) -> (u32, u32) {
        (self.sm_major, self.sm_minor)
    }

    /// Exact SM architecture tag for this device (for example, `"sm_120"` or `"sm_90"`).
    pub fn sm_tag(&self) -> String {
        format!("sm_{}{}", self.sm_major, self.sm_minor)
    }

    /// Whether CUDA Virtual Memory Management (`cuMemAddressReserve`/`cuMemCreate`) is supported.
    pub fn vmm_supported(&self) -> bool {
        self.vmm_supported
    }

    /// Whether GPUDirect RDMA is supported for CUDA VMM allocations (`gpuDirectRDMACapable`).
    pub fn gdr_vmm_supported(&self) -> bool {
        self.gdr_vmm_supported
    }

    /// Whether hardware NVLS / switch multicast (`cuMulticast*`) is supported on this device.
    pub fn multicast_supported(&self) -> bool {
        self.multicast_supported
    }

    /// Maximum opt-in dynamic shared memory per block in bytes.
    pub fn max_optin_shared_mem(&self) -> u32 {
        self.max_optin_shared_mem
    }

    /// Device L2 cache capacity in bytes (`CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`).
    pub fn l2_cache_size_bytes(&self) -> usize {
        self.l2_cache_size_bytes
    }

    /// Linux NUMA node local to this GPU's PCIe root complex, if discoverable.
    pub fn numa_node(&self) -> Option<i32> {
        self.numa_node
    }

    /// Queries `(free_bytes, total_bytes)` of device VRAM via `cuMemGetInfo_v2`.
    ///
    /// Callers MUST invoke this strictly from the CUDA-owning scheduler/worker thread (never from
    /// monitoring or HTTP threads while ahead-of-time launch is active).
    pub fn memory_info(&self) -> Result<(u64, u64), CudaError> {
        self.bind_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: `self.ctx` is bound as current and `free`/`total` are valid stack out-pointers.
        let rc = unsafe { (self.driver.cuMemGetInfo)(&mut free, &mut total) };
        self.driver.check(rc, "cuMemGetInfo_v2")?;
        Ok((free as u64, total as u64))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        let stream = *self
            .util_stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _lifecycle = self.lock_context_lifecycle();
        if self.bind_current().is_ok() && !stream.is_null() {
            // SAFETY: `stream` was created by `cuStreamCreate` in `CudaContext::new` and is
            // destroyed exactly once before releasing the primary context.
            unsafe {
                let _ = (self.driver.cuStreamDestroy)(stream);
            }
        }
        // SAFETY: `self.device` had its primary context retained once in `CudaContext::new`.
        unsafe {
            let _ = (self.driver.cuDevicePrimaryCtxRelease)(self.device);
        }
    }
}

fn lookup_cuda_device(
    driver: &CudaDriver,
    device_ordinal: i32,
    subject: &str,
) -> Result<CUdevice, CudaError> {
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid aligned stack `c_int`.
    let rc = unsafe { (driver.cuDeviceGetCount)(&mut count) };
    driver.check(rc, "cuDeviceGetCount")?;
    if device_ordinal < 0 || device_ordinal >= count {
        return Err(CudaError::caller_api(
            subject,
            format!("device ordinal in 0..{count}"),
            device_ordinal.to_string(),
            "requested CUDA device ordinal is out of range",
        ));
    }
    let mut device: CUdevice = 0;
    // SAFETY: `device` is a valid stack `CUdevice` and `device_ordinal` is in bounds.
    let rc = unsafe { (driver.cuDeviceGet)(&mut device, device_ordinal) };
    driver.check(rc, "cuDeviceGet")?;
    Ok(device)
}

fn query_device_attr(
    driver: &CudaDriver,
    device: CUdevice,
    attr: c_int,
) -> Result<c_int, CudaError> {
    let mut val: c_int = 0;
    // SAFETY: `val` is a valid stack `c_int` out-pointer and `device` is a valid `CUdevice`.
    let rc = unsafe { (driver.cuDeviceGetAttribute)(&mut val, attr, device) };
    driver.check(rc, &format!("cuDeviceGetAttribute({attr})"))?;
    Ok(val)
}

fn query_device_pci_bdf(driver: &CudaDriver, device: CUdevice) -> Option<String> {
    let domain =
        u32::try_from(query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID).ok()?)
            .ok()?;
    let bus =
        u32::try_from(query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID).ok()?)
            .ok()?;
    let dev =
        u32::try_from(query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID).ok()?)
            .ok()?;
    Some(format!("{domain:04x}:{bus:02x}:{dev:02x}.0"))
}

fn detect_gpu_numa_node(driver: &CudaDriver, device: CUdevice) -> Option<i32> {
    let bdf = query_device_pci_bdf(driver, device)?;
    let sysfs_path = format!("/sys/bus/pci/devices/{bdf}/numa_node");
    let raw = std::fs::read_to_string(Path::new(&sysfs_path)).ok()?;
    let node = raw.trim().parse::<i32>().ok()?;
    if node >= 0 { Some(node) } else { None }
}

fn parse_linux_cpulist(raw: &str) -> Vec<usize> {
    let mut cpus = BTreeSet::new();
    for segment in raw.trim().split(',') {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = seg.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<usize>(), hi_s.trim().parse::<usize>())
                && lo <= hi
            {
                for cpu in lo..=hi {
                    cpus.insert(cpu);
                }
            }
        } else if let Ok(cpu) = seg.parse::<usize>() {
            cpus.insert(cpu);
        }
    }
    cpus.into_iter().collect()
}

fn hca_has_active_port(hca_dir: &Path) -> bool {
    let ports_dir = hca_dir.join("ports");
    let Ok(entries) = std::fs::read_dir(&ports_dir) else {
        return false;
    };
    let mut port_dirs = BTreeSet::new();
    for entry in entries.flatten() {
        port_dirs.insert(entry.path());
    }
    for pdir in port_dirs {
        if let Ok(state) = std::fs::read_to_string(pdir.join("state"))
            && state.contains("ACTIVE")
        {
            return true;
        }
    }
    false
}

fn discover_preferred_rdma_device_in(ib_root: &Path, numa_node: Option<u32>) -> Option<String> {
    let Ok(entries) = std::fs::read_dir(ib_root) else {
        return None;
    };
    let mut names = BTreeSet::new();
    for entry in entries.flatten() {
        if let Some(name) = entry.file_name().to_str() {
            names.insert(name.to_owned());
        }
    }
    let mut fallback: Option<String> = None;
    for name in names {
        let hca_dir = ib_root.join(&name);
        if !hca_has_active_port(&hca_dir) {
            continue;
        }
        if fallback.is_none() {
            fallback = Some(name.clone());
        }
        if let Some(target_numa) = numa_node
            && let Ok(raw_numa) = std::fs::read_to_string(hca_dir.join("device/numa_node"))
            && let Ok(parsed) = raw_numa.trim().parse::<i32>()
            && parsed >= 0
            && u32::try_from(parsed).ok() == Some(target_numa)
        {
            return Some(name);
        }
    }
    fallback
}

/// Pins the calling worker process to the Linux NUMA CPU set local to `device_ordinal` **before**
/// retaining any CUDA primary context or allocating host-pinned DRAM slabs, and discovers the
/// preferred local active InfiniBand/RoCE HCA.
///
/// Uses `cuDeviceGet` + `cuDeviceGetAttribute` only (never calls `cuDevicePrimaryCtxRetain`).
/// When sysfs reports `numa_node < 0` or is unavailable, leaves CPU affinity unchanged (`cpu_count = 0`).
pub fn pin_current_process_to_device_numa(
    device_ordinal: i32,
) -> Result<DeviceNumaAffinity, CudaError> {
    let driver = CudaDriver::load()?;
    let device = lookup_cuda_device(driver, device_ordinal, "pin_current_process_to_device_numa")?;
    let pci_bdf = query_device_pci_bdf(driver, device).unwrap_or_default();
    let numa_node = detect_gpu_numa_node(driver, device).and_then(|n| u32::try_from(n).ok());

    let mut cpu_count = 0usize;
    if let Some(node) = numa_node {
        let cpulist_path = format!("/sys/devices/system/node/node{node}/cpulist");
        if let Ok(raw) = std::fs::read_to_string(Path::new(&cpulist_path)) {
            let cpus = parse_linux_cpulist(&raw);
            if let Some(&max_cpu) = cpus.last() {
                let words = (max_cpu / 64).saturating_add(1);
                let mut mask = vec![0u64; words];
                for &cpu in &cpus {
                    mask[cpu / 64] |= 1u64 << (cpu % 64);
                }
                let mask_bytes = mask.len().saturating_mul(std::mem::size_of::<u64>());
                // SAFETY: `mask` is a valid aligned Linux `cpu_set_t` bitmask of `mask_bytes`
                // bytes; `pid == 0` targets the calling thread/process.
                let rc = unsafe {
                    libc::sched_setaffinity(0, mask_bytes, mask.as_ptr().cast::<libc::cpu_set_t>())
                };
                if rc == 0 {
                    cpu_count = cpus.len();
                }
            }
        }
    }

    let preferred_rdma_device =
        discover_preferred_rdma_device_in(Path::new("/sys/class/infiniband"), numa_node);
    Ok(DeviceNumaAffinity {
        pci_bdf,
        numa_node,
        cpu_count,
        preferred_rdma_device,
    })
}

/// Immediately terminates the calling worker OS process without running cross-thread destructors
/// or touching CUDA Driver APIs, allowing the OS kernel to reclaim all GPU/RDMA/socket handles
/// atomically when the parent supervisor dies.
pub fn exit_process_immediate(code: i32) -> ! {
    // SAFETY: `libc::_exit` immediately terminates the current OS process with exit status `code`
    // without invoking `atexit` handlers or racing against other threads' destructors.
    unsafe { libc::_exit(code) }
}

#[cfg(test)]
mod numa_tests {
    use super::*;

    #[test]
    fn parse_linux_cpulist_handles_ranges_singletons_and_deduplicates() {
        assert_eq!(
            parse_linux_cpulist("0-3,8,10-12,2\n"),
            vec![0, 1, 2, 3, 8, 10, 11, 12]
        );
        assert!(parse_linux_cpulist("  \n").is_empty());
    }

    #[test]
    fn discover_preferred_rdma_device_prefers_matching_numa_and_active_ports() {
        let dir = std::env::temp_dir().join(format!(
            "veriengine-cuda-ib-discover-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mk_hca = |name: &str, numa: &str, state: &str| {
            let p = dir.join(name);
            std::fs::create_dir_all(p.join("device")).unwrap();
            std::fs::create_dir_all(p.join("ports/1")).unwrap();
            std::fs::write(p.join("device/numa_node"), numa).unwrap();
            std::fs::write(p.join("ports/1/state"), state).unwrap();
        };
        mk_hca("mlx5_0", "0\n", "1: DOWN\n");
        mk_hca("mlx5_1", "0\n", "4: ACTIVE\n");
        mk_hca("mlx5_3", "1\n", "4: ACTIVE\n");

        assert_eq!(
            discover_preferred_rdma_device_in(&dir, Some(0)).as_deref(),
            Some("mlx5_1")
        );
        assert_eq!(
            discover_preferred_rdma_device_in(&dir, Some(1)).as_deref(),
            Some("mlx5_3")
        );
        assert_eq!(
            discover_preferred_rdma_device_in(&dir, None).as_deref(),
            Some("mlx5_1")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
