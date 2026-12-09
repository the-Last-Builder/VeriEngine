//! Runtime `dlopen` bindings for the NVIDIA CUDA Driver API and `libcublasLt`.
//!
//! No CUDA shared library is linked at build time: every symbol is resolved dynamically
//! via `dlopen` / `dlsym` so CPU-only hosts compile and test the entire workspace cleanly.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use makos_step::{DType, SwizzleMode};

use crate::error::CudaError;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUmemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;

pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: c_int = 110;

pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
pub const CU_MEM_HANDLE_TYPE_NONE: c_uint = 0;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;

pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_uint = 4;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;

pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_uint = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_uint = 1;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT32: c_uint = 2;
pub const CU_TENSOR_MAP_DATA_TYPE_INT32: c_uint = 3;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT64: c_uint = 4;
pub const CU_TENSOR_MAP_DATA_TYPE_INT64: c_uint = 5;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_uint = 6;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_uint = 7;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_uint = 9;
pub const CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B: c_uint = 13;

pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_uint = 0;
pub const CU_TENSOR_MAP_SWIZZLE_NONE: c_uint = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: c_uint = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_uint = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: c_uint = 3;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_uint = 0;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_uint = 0;

/// Exact C ABI layout of `CUmemLocation_v1` (8 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CUmemLocation {
    pub r#type: c_uint,
    pub id: c_int,
}

/// Exact C ABI layout of `CUmemAllocationProp_v1::allocFlags` (8 bytes, align 2).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CUmemAllocationAllocFlags {
    pub compressionType: u8,
    pub gpuDirectRDMACapable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

/// Exact C ABI layout of `CUmemAllocationProp_v1` (32 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAllocationProp {
    pub r#type: c_uint,
    pub requestedHandleTypes: c_uint,
    pub location: CUmemLocation,
    pub win32HandleMetaData: *mut c_void,
    pub allocFlags: CUmemAllocationAllocFlags,
}

impl CUmemAllocationProp {
    pub fn pinned_device(device_ordinal: c_int) -> Self {
        Self::pinned_device_vmm(device_ordinal, false)
    }

    pub fn pinned_device_vmm(device_ordinal: c_int, gdr_capable: bool) -> Self {
        Self {
            r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
            location: CUmemLocation {
                r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: device_ordinal,
            },
            win32HandleMetaData: std::ptr::null_mut(),
            allocFlags: CUmemAllocationAllocFlags {
                compressionType: 0,
                gpuDirectRDMACapable: u8::from(gdr_capable),
                usage: 0,
                reserved: [0u8; 4],
            },
        }
    }
}

/// Exact C ABI layout of `CUmemAccessDesc_v1` (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_uint,
}

/// Exact C ABI layout of `CUlaunchAttribute` (72 bytes, align 8, value at offset 8).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUlaunchAttribute {
    pub id: c_uint,
    pub _pad: c_uint,
    pub value: [u64; 8],
}

impl CUlaunchAttribute {
    pub fn cluster_dim(dims: [u32; 3]) -> Self {
        let mut attr = Self {
            id: CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            _pad: 0,
            value: [0u64; 8],
        };
        let d0 = dims[0].to_ne_bytes();
        let d1 = dims[1].to_ne_bytes();
        let d2 = dims[2].to_ne_bytes();
        attr.value[0] =
            u64::from_ne_bytes([d0[0], d0[1], d0[2], d0[3], d1[0], d1[1], d1[2], d1[3]]);
        attr.value[1] = u64::from_ne_bytes([d2[0], d2[1], d2[2], d2[3], 0, 0, 0, 0]);
        attr
    }

    pub fn programmatic_stream_serialization(enable: bool) -> Self {
        let mut attr = Self {
            id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            _pad: 0,
            value: [0u64; 8],
        };
        attr.value[0] = u64::from(u32::from(enable));
        attr
    }
}

/// Exact C ABI layout of `CUlaunchConfig` (56 bytes, align 8).
#[repr(C)]
pub struct CUlaunchConfig {
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub hStream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub numAttrs: c_uint,
}

/// Exact C ABI layout of `CUtensorMap` (128 bytes, 128-byte aligned).
#[repr(C, align(128))]
#[derive(Clone, Copy, Default)]
pub struct CUtensorMap {
    pub opaque: [u64; 16],
}

// ============================================================================
// cuBLASLt C ABI types & constants
// ============================================================================

pub type cublasStatus_t = c_int;
pub type cublasLtHandle_t = *mut c_void;
pub type cublasLtMatmulDesc_t = *mut c_void;
pub type cublasLtMatrixLayout_t = *mut c_void;
pub type cublasLtMatmulPreference_t = *mut c_void;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Exact C ABI layout of `cublasLtMatmulAlgo_t` (64 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct cublasLtMatmulAlgo_t {
    pub data: [u64; 8],
}

/// Exact C ABI layout of `cublasLtMatmulHeuristicResult_t` (96 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct cublasLtMatmulHeuristicResult_t {
    pub algo: cublasLtMatmulAlgo_t,
    pub workspaceSize: usize,
    pub state: cublasStatus_t,
    pub wavesCount: f32,
    pub reserved: [c_int; 4],
}

impl Default for cublasLtMatmulHeuristicResult_t {
    fn default() -> Self {
        Self {
            algo: cublasLtMatmulAlgo_t::default(),
            workspaceSize: 0,
            state: CUBLAS_STATUS_SUCCESS,
            wavesCount: 0.0,
            reserved: [0; 4],
        }
    }
}

/// Maps `DType` to `cudaDataType_t` supported by `cublasLtMatmul`.
pub fn dtype_to_cuda_data_type(dtype: DType) -> Result<c_int, CudaError> {
    match dtype {
        DType::F32 => Ok(CUDA_R_32F),
        DType::F16 => Ok(CUDA_R_16F),
        DType::BF16 => Ok(CUDA_R_16BF),
        other => Err(CudaError::verify(
            "cublasLt.dtype",
            "F32, F16, or BF16",
            format!("{other:?}"),
            "unsupported matrix dtype for cuBLASLt GEMM",
        )),
    }
}

/// Maps `DType` to `CUtensorMapDataType` for `cuTensorMapEncodeTiled`.
pub fn dtype_to_tma_data_type(dtype: DType) -> Result<c_uint, CudaError> {
    match dtype {
        DType::U8 | DType::I8 | DType::FP8E4M3 | DType::FP8E5M2 | DType::FP8E8M0 => {
            Ok(CU_TENSOR_MAP_DATA_TYPE_UINT8)
        }
        DType::U16 => Ok(CU_TENSOR_MAP_DATA_TYPE_UINT16),
        DType::U32 => Ok(CU_TENSOR_MAP_DATA_TYPE_UINT32),
        DType::I32 => Ok(CU_TENSOR_MAP_DATA_TYPE_INT32),
        DType::U64 => Ok(CU_TENSOR_MAP_DATA_TYPE_UINT64),
        DType::I64 => Ok(CU_TENSOR_MAP_DATA_TYPE_INT64),
        DType::F16 => Ok(CU_TENSOR_MAP_DATA_TYPE_FLOAT16),
        DType::F32 => Ok(CU_TENSOR_MAP_DATA_TYPE_FLOAT32),
        DType::BF16 => Ok(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16),
        DType::FP4E2M1 => Ok(CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B),
    }
}

/// Maps `SwizzleMode` to `CUtensorMapSwizzle`.
pub const fn swizzle_to_tma(swizzle: SwizzleMode) -> c_uint {
    match swizzle {
        SwizzleMode::None => CU_TENSOR_MAP_SWIZZLE_NONE,
        SwizzleMode::B32 => CU_TENSOR_MAP_SWIZZLE_32B,
        SwizzleMode::B64 => CU_TENSOR_MAP_SWIZZLE_64B,
        SwizzleMode::B128 => CU_TENSOR_MAP_SWIZZLE_128B,
    }
}

// ============================================================================
// Dynamic library loader (POSIX dlopen / dlsym)
// ============================================================================

pub(crate) struct DynLib {
    handle: *mut c_void,
    name: String,
}

// SAFETY: A shared library handle opened via `dlopen` is process-global and thread-safe for
// concurrent `dlsym` lookups; our global driver/cuBLASLt/CUPTI singletons never unload it while in use.
unsafe impl Send for DynLib {}
// SAFETY: Shared library symbol tables are immutable after `dlopen(RTLD_NOW)` completes.
unsafe impl Sync for DynLib {}

impl DynLib {
    pub(crate) fn open_any(candidates: &[&str], subject: &str) -> Result<Self, CudaError> {
        let mut errors = Vec::new();
        for &cand in candidates {
            let Ok(c_name) = CString::new(cand) else {
                continue;
            };
            // SAFETY: `c_name` is a valid NUL-terminated C string. `RTLD_NOW | RTLD_LOCAL`
            // resolves all library symbols eagerly without polluting global symbol lookup.
            let handle =
                unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Self {
                    handle,
                    name: cand.to_owned(),
                });
            }
            // SAFETY: `libc::dlerror` is safe to invoke on the thread that just called `dlopen`.
            let err_ptr = unsafe { libc::dlerror() };
            let err_str = if err_ptr.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                // SAFETY: Non-null `err_ptr` from `libc::dlerror` is a valid NUL-terminated C string
                // owned by the dynamic linker until the next dl* call on this thread.
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            errors.push(format!("{cand}: {err_str}"));
        }
        Err(CudaError::cuda_driver(
            subject,
            format!("loadable shared library from {candidates:?}"),
            errors.join("; "),
            "failed to dynamically load required CUDA shared library via dlopen",
        ))
    }

    pub(crate) fn symbol<T: Copy>(&self, sym_name: &str) -> Result<T, CudaError> {
        let c_sym = CString::new(sym_name).map_err(|_| {
            CudaError::cuda_driver(
                format!("{}:{sym_name}", self.name),
                "valid C symbol name",
                sym_name,
                "symbol name contains interior NUL byte",
            )
        })?;
        // SAFETY: `self.handle` is a valid non-null handle returned by `dlopen`, and `c_sym` is
        // a valid NUL-terminated C string.
        let ptr = unsafe { libc::dlsym(self.handle, c_sym.as_ptr()) };
        if ptr.is_null() {
            return Err(CudaError::cuda_driver(
                format!("{}:{sym_name}", self.name),
                format!("exported symbol `{sym_name}`"),
                "NULL",
                "required symbol not found in dynamically loaded library",
            ));
        }
        // SAFETY: `T` is a C function pointer type (`size_of::<T>() == size_of::<*mut c_void>()`)
        // matching the exact CUDA Driver or cuBLASLt header signature for `sym_name`.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }

    pub(crate) fn optional_symbol<T: Copy>(&self, sym_name: &str) -> Option<T> {
        self.symbol(sym_name).ok()
    }
}

// ============================================================================
// Dynamically loaded CUDA Driver API table
// ============================================================================

pub type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
    *mut CUtensorMap,
    c_uint,
    c_uint,
    *mut c_void,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
) -> CUresult;

pub struct CudaDriver {
    _lib: DynLib,
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuGetErrorName: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
    pub cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,

    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuFuncGetParamInfo:
        unsafe extern "C" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,

    pub cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemHostRegister: Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult>,
    pub cuMemHostUnregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    pub cuMemcpyHtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,

    pub cuMemGetAllocationGranularity:
        unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_uint) -> CUresult,
    pub cuMemAddressReserve:
        unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult,
    pub cuMemAddressFree: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    pub cuMemCreate: unsafe extern "C" fn(
        *mut CUmemGenericAllocationHandle,
        usize,
        *const CUmemAllocationProp,
        u64,
    ) -> CUresult,
    pub cuMemRelease: unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult,
    pub cuMemMap: unsafe extern "C" fn(
        CUdeviceptr,
        usize,
        usize,
        CUmemGenericAllocationHandle,
        u64,
    ) -> CUresult,
    pub cuMemUnmap: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    pub cuMemSetAccess:
        unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult,

    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,

    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuLaunchKernelEx: Option<
        unsafe extern "C" fn(
            *const CUlaunchConfig,
            CUfunction,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
    >,
    pub cuTensorMapEncodeTiled: Option<CuTensorMapEncodeTiledFn>,

    pub cuStreamBeginCapture: unsafe extern "C" fn(CUstream, c_uint) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
}

static CUDA_DRIVER: OnceLock<Result<CudaDriver, CudaError>> = OnceLock::new();

impl CudaDriver {
    /// Returns the process-global dynamically loaded CUDA Driver API table.
    pub fn load() -> Result<&'static Self, CudaError> {
        CUDA_DRIVER
            .get_or_init(Self::init_once)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn init_once() -> Result<Self, CudaError> {
        let lib = DynLib::open_any(&["libcuda.so.1", "libcuda.so"], "dlopen(libcuda.so.1)")?;
        let driver = Self {
            cuInit: lib.symbol("cuInit")?,
            cuDeviceGetCount: lib.symbol("cuDeviceGetCount")?,
            cuDeviceGet: lib.symbol("cuDeviceGet")?,
            cuDeviceGetName: lib.symbol("cuDeviceGetName")?,
            cuDeviceGetAttribute: lib.symbol("cuDeviceGetAttribute")?,
            cuDevicePrimaryCtxRetain: lib.symbol("cuDevicePrimaryCtxRetain")?,
            cuDevicePrimaryCtxRelease: lib.symbol("cuDevicePrimaryCtxRelease_v2")?,
            cuCtxSetCurrent: lib.symbol("cuCtxSetCurrent")?,
            cuGetErrorName: lib.symbol("cuGetErrorName")?,
            cuGetErrorString: lib.symbol("cuGetErrorString")?,

            cuModuleLoadData: lib.symbol("cuModuleLoadData")?,
            cuModuleUnload: lib.symbol("cuModuleUnload")?,
            cuModuleGetFunction: lib.symbol("cuModuleGetFunction")?,
            cuFuncGetParamInfo: lib.symbol("cuFuncGetParamInfo")?,
            cuFuncSetAttribute: lib.symbol("cuFuncSetAttribute")?,

            cuMemAlloc: lib.symbol("cuMemAlloc_v2")?,
            cuMemFree: lib.symbol("cuMemFree_v2")?,
            cuMemHostAlloc: lib.symbol("cuMemHostAlloc")?,
            cuMemFreeHost: lib.symbol("cuMemFreeHost")?,
            cuMemHostRegister: lib.optional_symbol("cuMemHostRegister_v2"),
            cuMemHostUnregister: lib.optional_symbol("cuMemHostUnregister"),
            cuMemcpyHtoDAsync: lib.symbol("cuMemcpyHtoDAsync_v2")?,
            cuMemcpyDtoHAsync: lib.symbol("cuMemcpyDtoHAsync_v2")?,
            cuMemcpyDtoDAsync: lib.symbol("cuMemcpyDtoDAsync_v2")?,
            cuMemsetD8Async: lib.symbol("cuMemsetD8Async")?,

            cuMemGetAllocationGranularity: lib.symbol("cuMemGetAllocationGranularity")?,
            cuMemAddressReserve: lib.symbol("cuMemAddressReserve")?,
            cuMemAddressFree: lib.symbol("cuMemAddressFree")?,
            cuMemCreate: lib.symbol("cuMemCreate")?,
            cuMemRelease: lib.symbol("cuMemRelease")?,
            cuMemMap: lib.symbol("cuMemMap")?,
            cuMemUnmap: lib.symbol("cuMemUnmap")?,
            cuMemSetAccess: lib.symbol("cuMemSetAccess")?,

            cuStreamCreate: lib.symbol("cuStreamCreate")?,
            cuStreamDestroy: lib.symbol("cuStreamDestroy_v2")?,
            cuStreamSynchronize: lib.symbol("cuStreamSynchronize")?,
            cuStreamWaitEvent: lib.symbol("cuStreamWaitEvent")?,
            cuEventCreate: lib.symbol("cuEventCreate")?,
            cuEventDestroy: lib.symbol("cuEventDestroy_v2")?,
            cuEventRecord: lib.symbol("cuEventRecord")?,
            cuEventSynchronize: lib.symbol("cuEventSynchronize")?,

            cuLaunchKernel: lib.symbol("cuLaunchKernel")?,
            cuLaunchKernelEx: lib.optional_symbol("cuLaunchKernelEx"),
            cuTensorMapEncodeTiled: lib.optional_symbol("cuTensorMapEncodeTiled"),

            cuStreamBeginCapture: lib.symbol("cuStreamBeginCapture_v2")?,
            cuStreamEndCapture: lib.symbol("cuStreamEndCapture")?,
            cuGraphInstantiateWithFlags: lib.symbol("cuGraphInstantiateWithFlags")?,
            cuGraphLaunch: lib.symbol("cuGraphLaunch")?,
            cuGraphExecDestroy: lib.symbol("cuGraphExecDestroy")?,
            cuGraphDestroy: lib.symbol("cuGraphDestroy")?,
            _lib: lib,
        };

        // SAFETY: `cuInit(0)` is safe to call once before any other CUDA Driver API call.
        let rc = unsafe { (driver.cuInit)(0) };
        driver.check(rc, "cuInit(0)")?;
        Ok(driver)
    }

    /// Converts a non-zero `CUresult` into a structured `CudaDriver` error with driver name/message.
    pub fn check(&self, rc: CUresult, subject: &str) -> Result<(), CudaError> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        let mut name_ptr: *const c_char = std::ptr::null();
        let mut desc_ptr: *const c_char = std::ptr::null();
        // SAFETY: `cuGetErrorName` writes a static C string pointer into a valid stack out-parameter.
        let _ = unsafe { (self.cuGetErrorName)(rc, &mut name_ptr) };
        // SAFETY: `cuGetErrorString` writes a static C string pointer into a valid stack out-parameter.
        let _ = unsafe { (self.cuGetErrorString)(rc, &mut desc_ptr) };
        // SAFETY: Pointers returned by `cuGetErrorName` / `cuGetErrorString` are static
        // NUL-terminated strings when non-null.
        let name = unsafe {
            if name_ptr.is_null() {
                format!("CUresult({rc})")
            } else {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            }
        };
        // SAFETY: Same static NUL-terminated string guarantee as above.
        let desc = unsafe {
            if desc_ptr.is_null() {
                "unknown CUDA driver error".to_owned()
            } else {
                CStr::from_ptr(desc_ptr).to_string_lossy().into_owned()
            }
        };
        Err(CudaError::cuda_driver(
            subject,
            "CUDA_SUCCESS (0)",
            format!("{name} ({rc})"),
            desc,
        ))
    }
}

// ============================================================================
// Lazily loaded cuBLASLt library table
// ============================================================================

pub struct CublasLtLib {
    _lib: DynLib,
    pub cublasLtCreate: unsafe extern "C" fn(*mut cublasLtHandle_t) -> cublasStatus_t,
    pub cublasLtDestroy: unsafe extern "C" fn(cublasLtHandle_t) -> cublasStatus_t,
    pub cublasLtGetStatusName: Option<unsafe extern "C" fn(cublasStatus_t) -> *const c_char>,
    pub cublasLtGetStatusString: Option<unsafe extern "C" fn(cublasStatus_t) -> *const c_char>,
    pub cublasLtMatmulDescCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulDesc_t, c_int, c_int) -> cublasStatus_t,
    pub cublasLtMatmulDescDestroy: unsafe extern "C" fn(cublasLtMatmulDesc_t) -> cublasStatus_t,
    pub cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(cublasLtMatmulDesc_t, c_int, *const c_void, usize) -> cublasStatus_t,
    pub cublasLtMatrixLayoutCreate:
        unsafe extern "C" fn(*mut cublasLtMatrixLayout_t, c_int, u64, u64, i64) -> cublasStatus_t,
    pub cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(cublasLtMatrixLayout_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceDestroy:
        unsafe extern "C" fn(cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub cublasLtMatmulPreferenceSetAttribute: unsafe extern "C" fn(
        cublasLtMatmulPreference_t,
        c_int,
        *const c_void,
        usize,
    ) -> cublasStatus_t,
    pub cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t,
        c_int,
        *mut cublasLtMatmulHeuristicResult_t,
        *mut c_int,
    ) -> cublasStatus_t,
    pub cublasLtMatmul: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        cublasLtMatrixLayout_t,
        *const c_void,
        *const c_void,
        cublasLtMatrixLayout_t,
        *mut c_void,
        cublasLtMatrixLayout_t,
        *const cublasLtMatmulAlgo_t,
        *mut c_void,
        usize,
        CUstream,
    ) -> cublasStatus_t,
}

static CUBLASLT_LIB: OnceLock<Result<CublasLtLib, CudaError>> = OnceLock::new();

impl CublasLtLib {
    /// Lazily loads `libcublasLt` on demand when a `StepGraph` uses `ExternOp::CublasLtGemm`.
    pub fn load() -> Result<&'static Self, CudaError> {
        CUBLASLT_LIB
            .get_or_init(Self::init_once)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn init_once() -> Result<Self, CudaError> {
        let lib = DynLib::open_any(
            &[
                "libcublasLt.so.13",
                "libcublasLt.so",
                "libcublasLt.so.12",
                "/usr/local/cuda/lib64/libcublasLt.so.13",
                "/usr/local/cuda/lib64/libcublasLt.so",
            ],
            "dlopen(libcublasLt)",
        )?;
        Ok(Self {
            cublasLtCreate: lib.symbol("cublasLtCreate")?,
            cublasLtDestroy: lib.symbol("cublasLtDestroy")?,
            cublasLtGetStatusName: lib.optional_symbol("cublasLtGetStatusName"),
            cublasLtGetStatusString: lib.optional_symbol("cublasLtGetStatusString"),
            cublasLtMatmulDescCreate: lib.symbol("cublasLtMatmulDescCreate")?,
            cublasLtMatmulDescDestroy: lib.symbol("cublasLtMatmulDescDestroy")?,
            cublasLtMatmulDescSetAttribute: lib.symbol("cublasLtMatmulDescSetAttribute")?,
            cublasLtMatrixLayoutCreate: lib.symbol("cublasLtMatrixLayoutCreate")?,
            cublasLtMatrixLayoutDestroy: lib.symbol("cublasLtMatrixLayoutDestroy")?,
            cublasLtMatmulPreferenceCreate: lib.symbol("cublasLtMatmulPreferenceCreate")?,
            cublasLtMatmulPreferenceDestroy: lib.symbol("cublasLtMatmulPreferenceDestroy")?,
            cublasLtMatmulPreferenceSetAttribute: lib
                .symbol("cublasLtMatmulPreferenceSetAttribute")?,
            cublasLtMatmulAlgoGetHeuristic: lib.symbol("cublasLtMatmulAlgoGetHeuristic")?,
            cublasLtMatmul: lib.symbol("cublasLtMatmul")?,
            _lib: lib,
        })
    }

    /// Converts a non-zero `cublasStatus_t` into a structured `CudaDriver` error.
    pub fn check(&self, rc: cublasStatus_t, subject: &str) -> Result<(), CudaError> {
        if rc == CUBLAS_STATUS_SUCCESS {
            return Ok(());
        }
        let name = self
            .cublasLtGetStatusName
            .map(|f| {
                // SAFETY: `cublasLtGetStatusName` accepts any `cublasStatus_t` and returns a static string or null.
                let p = unsafe { f(rc) };
                if p.is_null() {
                    format!("cublasStatus({rc})")
                } else {
                    // SAFETY: Non-null pointer returned by `cublasLtGetStatusName` is a static NUL-terminated C string.
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                }
            })
            .unwrap_or_else(|| format!("cublasStatus({rc})"));
        let desc = self
            .cublasLtGetStatusString
            .map(|f| {
                // SAFETY: `cublasLtGetStatusString` accepts any `cublasStatus_t` and returns a static string or null.
                let p = unsafe { f(rc) };
                if p.is_null() {
                    "cuBLASLt call failed".to_owned()
                } else {
                    // SAFETY: Non-null pointer returned by `cublasLtGetStatusString` is a static NUL-terminated C string.
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                }
            })
            .unwrap_or_else(|| "cuBLASLt call failed".to_owned());
        Err(CudaError::cuda_driver(
            subject,
            "CUBLAS_STATUS_SUCCESS (0)",
            format!("{name} ({rc})"),
            desc,
        ))
    }
}

// ============================================================================
// Primary CUDA Context RAII Owner
// ============================================================================

/// Returns the process-wide per-device lifecycle `RwLock` protecting CUDA Graph capture windows
/// (`write` lock) from concurrent context-mutating or implicit-sync CUDA Driver APIs on other
/// threads sharing the same GPU's primary `CUcontext` (`read` lock).
///
/// Steady-state hot-path execution (`cuGraphLaunch`, eager `cuLaunchKernel`, `cublasLtMatmul`,
/// async DMA, `cuStreamSynchronize`, `cuEventSynchronize`) never acquires this lock.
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
    /// Process-wide per-device lock preventing cold-path context mutations (`cuModuleUnload`,
    /// `cuMemFree`, VMM teardown, `cublasLtDestroy`, etc.) from invalidating an active CUDA Graph
    /// capture on another thread sharing this device's primary `CUcontext`.
    capture_lock: Arc<RwLock<()>>,
    /// Non-blocking utility stream for synchronous zero-fills and helper copies,
    /// avoiding legacy default stream 0 and global `cuCtxSynchronize()` barriers that
    /// would invalidate concurrent CUDA Graph captures on other threads.
    util_stream: Mutex<CUstream>,
    device_name: String,
    sm_major: u32,
    sm_minor: u32,
    vmm_supported: bool,
    gdr_vmm_supported: bool,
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
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid aligned stack `c_int`.
        let rc = unsafe { (driver.cuDeviceGetCount)(&mut count) };
        driver.check(rc, "cuDeviceGetCount")?;
        if device_ordinal < 0 || device_ordinal >= count {
            return Err(CudaError::caller_api(
                "CudaContext::new",
                format!("device ordinal in 0..{count}"),
                device_ordinal.to_string(),
                "requested CUDA device ordinal is out of range",
            ));
        }

        let mut device: CUdevice = 0;
        // SAFETY: `device` is a valid stack `CUdevice` and `device_ordinal` is in bounds.
        let rc = unsafe { (driver.cuDeviceGet)(&mut device, device_ordinal) };
        driver.check(rc, "cuDeviceGet")?;

        let mut name_buf = [0i8; 256];
        // SAFETY: `name_buf` is a 256-byte writable buffer valid for `cuDeviceGetName`.
        let rc = unsafe {
            (driver.cuDeviceGetName)(name_buf.as_mut_ptr(), name_buf.len() as c_int, device)
        };
        driver.check(rc, "cuDeviceGetName")?;
        // SAFETY: `cuDeviceGetName` writes a NUL-terminated ASCII device name into `name_buf`.
        let device_name = unsafe {
            CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let sm_major =
            query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? as u32;
        let sm_minor =
            query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? as u32;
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
        let max_optin_shared_mem = query_device_attr(
            driver,
            device,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
        .unwrap_or(49_152)
        .max(0) as u32;
        let l2_raw = query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(64 * 1024 * 1024);
        let l2_cache_size_bytes = if l2_raw > 0 {
            l2_raw as usize
        } else {
            64 * 1024 * 1024
        };

        let numa_node = detect_gpu_numa_node(driver, device);
        let capture_lock = device_capture_rwlock(device_ordinal);

        let (ctx, util_stream) = {
            let _lifecycle = capture_lock
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut ctx: CUcontext = std::ptr::null_mut();
            // SAFETY: `ctx` is a valid stack `CUcontext` out-pointer and `device` is a valid `CUdevice`.
            let rc = unsafe { (driver.cuDevicePrimaryCtxRetain)(&mut ctx, device) };
            driver.check(rc, "cuDevicePrimaryCtxRetain")?;

            // SAFETY: `ctx` was just retained by `cuDevicePrimaryCtxRetain`.
            let rc = unsafe { (driver.cuCtxSetCurrent)(ctx) };
            if let Err(err) = driver.check(rc, "cuCtxSetCurrent") {
                // SAFETY: Release the primary context reference we just acquired on failure.
                unsafe {
                    let _ = (driver.cuDevicePrimaryCtxRelease)(device);
                }
                return Err(err);
            }

            let mut util_stream: CUstream = std::ptr::null_mut();
            // SAFETY: `util_stream` is a valid aligned out-pointer and `ctx` is current on this thread.
            let rc = unsafe { (driver.cuStreamCreate)(&mut util_stream, CU_STREAM_NON_BLOCKING) };
            if let Err(err) = driver.check(rc, "cuStreamCreate(util_stream)") {
                // SAFETY: Release primary context reference on stream creation failure.
                unsafe {
                    let _ = (driver.cuDevicePrimaryCtxRelease)(device);
                }
                return Err(err);
            }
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

    /// Acquires the exclusive per-device guard across `cuStreamBeginCapture` .. `cuStreamEndCapture`
    /// so no concurrent thread sharing this GPU's primary context runs context-mutating or
    /// implicit-sync driver APIs during stream capture.
    pub(crate) fn lock_graph_capture(&self) -> RwLockWriteGuard<'_, ()> {
        self.capture_lock
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Acquires the shared per-device lifecycle guard around cold-path context-mutating or
    /// implicit-sync driver APIs (module load/unload, memory alloc/free, VMM map/unmap, host
    /// registration, stream/event lifecycle, cuBLASLt lifecycle, graph instantiation/destruction).
    ///
    /// Callers MUST release this guard before invoking helpers or dropping handles that also
    /// acquire `lock_context_lifecycle`.
    pub(crate) fn lock_context_lifecycle(&self) -> RwLockReadGuard<'_, ()> {
        self.capture_lock
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Executes `f` against this context's dedicated `CU_STREAM_NON_BLOCKING` utility stream and
    /// synchronizes only that stream before returning (never touching legacy stream 0 or global
    /// `cuCtxSynchronize`, so concurrent thread-local CUDA Graph captures remain undisturbed).
    pub(crate) fn with_util_stream<F>(&self, subject: &str, f: F) -> Result<(), CudaError>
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
        // Always synchronize before returning (even if `f` failed partway) so any already-enqueued
        // async operation completes before caller buffers are dropped.
        let sync_rc = unsafe { (self.driver.cuStreamSynchronize)(stream) };
        res?;
        self.driver
            .check(sync_rc, &format!("cuStreamSynchronize({subject})"))
    }

    /// Returns the loaded CUDA Driver function table.
    pub(crate) fn driver(&self) -> &'static CudaDriver {
        self.driver
    }

    /// CUDA device ordinal (`0..device_count`).
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    /// Raw CUDA `CUdevice` handle.
    pub(crate) fn device(&self) -> CUdevice {
        self.device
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

fn detect_gpu_numa_node(driver: &CudaDriver, device: CUdevice) -> Option<i32> {
    let domain = query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID).ok()?;
    let bus = query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID).ok()?;
    let dev = query_device_attr(driver, device, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID).ok()?;
    let sysfs_path = format!(
        "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0/numa_node",
        domain as u32, bus as u32, dev as u32
    );
    let raw = std::fs::read_to_string(Path::new(&sysfs_path)).ok()?;
    let node = raw.trim().parse::<i32>().ok()?;
    if node >= 0 { Some(node) } else { None }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn vmm_allocation_prop_abi_matches_cuda_header() {
        assert_eq!(size_of::<CUmemAllocationAllocFlags>(), 8);
        assert_eq!(
            offset_of!(CUmemAllocationAllocFlags, gpuDirectRDMACapable),
            1
        );
        assert_eq!(size_of::<CUmemAllocationProp>(), 32);
        assert_eq!(align_of::<CUmemAllocationProp>(), 8);
        assert_eq!(offset_of!(CUmemAllocationProp, allocFlags), 24);

        let prop = CUmemAllocationProp::pinned_device_vmm(0, true);
        assert_eq!(prop.allocFlags.gpuDirectRDMACapable, 1);
        assert_eq!(prop.allocFlags.compressionType, 0);
    }

    #[test]
    fn fp8_e8m0_maps_to_uint8_tma_and_rejects_cublaslt_gemm() {
        assert_eq!(
            dtype_to_tma_data_type(DType::FP8E8M0).unwrap(),
            CU_TENSOR_MAP_DATA_TYPE_UINT8
        );
        assert_eq!(
            dtype_to_cuda_data_type(DType::FP8E8M0)
                .unwrap_err()
                .category,
            makos_step::ErrorCategory::Verify
        );
    }
}
