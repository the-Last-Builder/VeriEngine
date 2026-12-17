//! Runtime `dlopen` bindings for NVIDIA CUDA Driver API (`libcuda.so.1`) and `libcublasLt`.
//!
//! No CUDA shared library is linked at build time: every symbol is resolved dynamically
//! via `dlopen` / `dlsym` so CPU-only hosts compile and test the entire workspace cleanly.
//! This file is the sole location in `veriengine-cuda` permitted to use `transmute_copy` for
//! `dlsym` function-pointer casting.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use veriengine_step::{DType, SwizzleMode};

use crate::error::CudaError;

#[repr(C)]
pub(super) struct CUcontextOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUmoduleOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUfunctionOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUstreamOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUeventOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUgraphOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct CUgraphExecOpaque {
    _private: [u8; 0],
}

pub(super) type CUresult = c_int;
pub(super) type CUdevice = c_int;
pub(super) type CUdeviceptr = u64;
pub(super) type CUcontext = *mut CUcontextOpaque;
pub(super) type CUmodule = *mut CUmoduleOpaque;
pub(super) type CUfunction = *mut CUfunctionOpaque;
pub(super) type CUstream = *mut CUstreamOpaque;
pub(super) type CUevent = *mut CUeventOpaque;
pub(super) type CUgraph = *mut CUgraphOpaque;
pub(super) type CUgraphExec = *mut CUgraphExecOpaque;
pub(super) type CUmemGenericAllocationHandle = u64;

pub(super) const CUDA_SUCCESS: CUresult = 0;
pub(super) const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub(super) const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub(super) const CUDA_ERROR_NOT_FOUND: CUresult = 500;
pub(super) const CUDA_ERROR_NOT_READY: CUresult = 600;

pub(super) const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub(super) const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub(super) const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub(super) const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(super) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub(super) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub(super) const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub(super) const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: c_int = 110;
pub(super) const CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: c_int = 132;

pub(super) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub(super) const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 14;

pub(super) const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
pub(super) const CU_MEM_HANDLE_TYPE_NONE: c_uint = 0;
pub(super) const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_uint = 1;
pub(super) const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
pub(super) const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
pub(super) const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
pub(super) const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_uint = 1;
pub(super) const CU_MULTICAST_GRANULARITY_MINIMUM: c_uint = 0;
pub(super) const CU_MULTICAST_GRANULARITY_RECOMMENDED: c_uint = 1;
pub(super) const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub(super) const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;
pub(super) const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub(super) const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;

pub(super) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(super) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub(super) const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

pub(super) const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_uint = 4;
pub(super) const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;

pub(super) const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_uint = 0;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_uint = 1;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_UINT32: c_uint = 2;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_INT32: c_uint = 3;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_UINT64: c_uint = 4;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_INT64: c_uint = 5;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_uint = 6;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_uint = 7;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_uint = 9;
pub(super) const CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B: c_uint = 13;

pub(super) const CU_TENSOR_MAP_INTERLEAVE_NONE: c_uint = 0;
pub(super) const CU_TENSOR_MAP_SWIZZLE_NONE: c_uint = 0;
pub(super) const CU_TENSOR_MAP_SWIZZLE_32B: c_uint = 1;
pub(super) const CU_TENSOR_MAP_SWIZZLE_64B: c_uint = 2;
pub(super) const CU_TENSOR_MAP_SWIZZLE_128B: c_uint = 3;
pub(super) const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_uint = 0;
pub(super) const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_uint = 0;

/// Exact C ABI layout of `CUmemLocation_v1` (8 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CUmemLocation {
    pub(super) r#type: c_uint,
    pub(super) id: c_int,
}

/// Exact C ABI layout of `CUmemAllocationProp_v1::allocFlags` (8 bytes, align 2).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CUmemAllocationAllocFlags {
    pub(super) compressionType: u8,
    pub(super) gpuDirectRDMACapable: u8,
    pub(super) usage: u16,
    pub(super) reserved: [u8; 4],
}

/// Exact C ABI layout of `CUmemAllocationProp_v1` (32 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct CUmemAllocationProp {
    pub(super) r#type: c_uint,
    pub(super) requestedHandleTypes: c_uint,
    pub(super) location: CUmemLocation,
    pub(super) win32HandleMetaData: *mut c_void,
    pub(super) allocFlags: CUmemAllocationAllocFlags,
}

impl CUmemAllocationProp {
    pub(super) fn pinned_device_vmm(device_ordinal: c_int, gdr_capable: bool) -> Self {
        Self::pinned_device_vmm_with_handle_types(
            device_ordinal,
            gdr_capable,
            CU_MEM_HANDLE_TYPE_NONE,
        )
    }

    pub(super) fn pinned_device_vmm_with_handle_types(
        device_ordinal: c_int,
        gdr_capable: bool,
        handle_types: c_uint,
    ) -> Self {
        Self {
            r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: handle_types,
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

/// Exact C ABI layout of `CUmulticastObjectProp_v1` (32 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct CUmulticastObjectProp {
    pub(super) numDevices: c_uint,
    pub(super) size: usize,
    pub(super) handleTypes: u64,
    pub(super) flags: u64,
}

/// Exact C ABI layout of `CUmemAccessDesc_v1` (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct CUmemAccessDesc {
    pub(super) location: CUmemLocation,
    pub(super) flags: c_uint,
}

/// Exact C ABI layout of `CUlaunchAttribute` (72 bytes, align 8, value at offset 8).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CUlaunchAttribute {
    pub(super) id: c_uint,
    pub(super) _pad: c_uint,
    pub(super) value: [u64; 8],
}

impl CUlaunchAttribute {
    pub(super) fn cluster_dim(dims: [u32; 3]) -> Self {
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

    pub(super) fn programmatic_stream_serialization(enable: bool) -> Self {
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
pub(super) struct CUlaunchConfig {
    pub(super) gridDimX: c_uint,
    pub(super) gridDimY: c_uint,
    pub(super) gridDimZ: c_uint,
    pub(super) blockDimX: c_uint,
    pub(super) blockDimY: c_uint,
    pub(super) blockDimZ: c_uint,
    pub(super) sharedMemBytes: c_uint,
    pub(super) hStream: CUstream,
    pub(super) attrs: *mut CUlaunchAttribute,
    pub(super) numAttrs: c_uint,
}

/// Exact C ABI layout of `CUtensorMap` (128 bytes, 128-byte aligned).
#[repr(C, align(128))]
#[derive(Clone, Copy, Default)]
pub(crate) struct CUtensorMap {
    pub(crate) opaque: [u64; 16],
}

// ============================================================================
// cuBLASLt C ABI types & constants
// ============================================================================

#[repr(C)]
pub(super) struct cublasLtHandleOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct cublasLtMatmulDescOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct cublasLtMatrixLayoutOpaque {
    _private: [u8; 0],
}
#[repr(C)]
pub(super) struct cublasLtMatmulPreferenceOpaque {
    _private: [u8; 0],
}

pub(super) type cublasStatus_t = c_int;
pub(super) type cublasLtHandle_t = *mut cublasLtHandleOpaque;
pub(super) type cublasLtMatmulDesc_t = *mut cublasLtMatmulDescOpaque;
pub(super) type cublasLtMatrixLayout_t = *mut cublasLtMatrixLayoutOpaque;
pub(super) type cublasLtMatmulPreference_t = *mut cublasLtMatmulPreferenceOpaque;

pub(super) const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub(super) const CUBLAS_OP_N: c_int = 0;
pub(super) const CUBLAS_OP_T: c_int = 1;
pub(super) const CUBLAS_COMPUTE_32F: c_int = 68;
pub(super) const CUDA_R_32F: c_int = 0;
pub(super) const CUDA_R_16F: c_int = 2;
pub(super) const CUDA_R_16BF: c_int = 14;
pub(super) const CUDA_R_8F_E4M3: c_int = 28;
pub(super) const CUDA_R_8F_E5M2: c_int = 29;

pub(super) const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub(super) const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub(super) const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub(super) const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub(super) const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
pub(super) const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub(super) const CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: c_int = 3;
pub(super) const CUBLASLT_REDUCTION_SCHEME_NONE: u32 = 0;

/// Exact C ABI layout of `cublasLtMatmulAlgo_t` (64 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct cublasLtMatmulAlgo_t {
    pub(super) data: [u64; 8],
}

/// Exact C ABI layout of `cublasLtMatmulHeuristicResult_t` (96 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct cublasLtMatmulHeuristicResult_t {
    pub(super) algo: cublasLtMatmulAlgo_t,
    pub(super) workspaceSize: usize,
    pub(super) state: cublasStatus_t,
    pub(super) wavesCount: f32,
    pub(super) reserved: [c_int; 4],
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
pub(super) fn dtype_to_cuda_data_type(dtype: DType) -> Result<c_int, CudaError> {
    match dtype {
        DType::F32 => Ok(CUDA_R_32F),
        DType::F16 => Ok(CUDA_R_16F),
        DType::BF16 => Ok(CUDA_R_16BF),
        DType::FP8E4M3 => Ok(CUDA_R_8F_E4M3),
        DType::FP8E5M2 => Ok(CUDA_R_8F_E5M2),
        other => Err(CudaError::verify(
            "cublasLt.dtype",
            "F32, F16, BF16, FP8E4M3, or FP8E5M2",
            format!("{other:?}"),
            "unsupported matrix dtype for cuBLASLt GEMM",
        )),
    }
}

/// Maps `DType` to `CUtensorMapDataType` for `cuTensorMapEncodeTiled`.
pub(super) fn dtype_to_tma_data_type(dtype: DType) -> Result<c_uint, CudaError> {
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
pub(super) const fn swizzle_to_tma(swizzle: SwizzleMode) -> c_uint {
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

pub(super) struct DynLib {
    handle: *mut c_void,
    name: String,
}

// SAFETY: A shared library handle opened via `dlopen` is process-global and thread-safe for
// concurrent `dlsym` lookups; our global driver/cuBLASLt/CUPTI singletons never unload it while in use.
unsafe impl Send for DynLib {}
// SAFETY: Shared library symbol tables are immutable after `dlopen(RTLD_NOW)` completes.
unsafe impl Sync for DynLib {}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `libc::dlopen` in `DynLib::open_any` and is
            // closed at most once here (static singletons never drop; failed `init_once` closes).
            let _ = unsafe { libc::dlclose(self.handle) };
        }
    }
}

impl DynLib {
    pub(super) fn open_any(candidates: &[&str], subject: &str) -> Result<Self, CudaError> {
        let mut errors = Vec::new();
        for &cand in candidates {
            let Ok(c_name) = CString::new(cand) else {
                continue;
            };
            // SAFETY: `c_name` is a valid NUL-terminated C string. `RTLD_NOW | RTLD_LOCAL |
            // RTLD_NODELETE` resolves symbols eagerly without global namespace pollution and keeps
            // CUDA/NCCL shared libraries resident across process teardown.
            let handle = unsafe {
                libc::dlopen(
                    c_name.as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
                )
            };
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

    // SAFETY: Caller must ensure `T` is a C function pointer type whose ABI signature matches
    // the exact exported C symbol `sym_name` in this shared library.
    pub(super) unsafe fn symbol<T: Copy>(&self, sym_name: &str) -> Result<T, CudaError> {
        const {
            assert!(
                std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>()
                    && std::mem::align_of::<T>() <= std::mem::align_of::<*mut c_void>(),
                "DynLib::symbol requires a pointer-sized function pointer type"
            );
        }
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
        // SAFETY: The compile-time `const` assertion above guarantees `T` has identical size and
        // compatible alignment with `*mut c_void`, and the caller guarantees `T` matches `sym_name`.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }

    // SAFETY: Caller must ensure `T` is a C function pointer type whose ABI signature matches
    // the exact exported C symbol `sym_name` in this shared library when present.
    pub(super) unsafe fn optional_symbol<T: Copy>(&self, sym_name: &str) -> Option<T> {
        // SAFETY: Caller upholds the `DynLib::symbol` C ABI signature contract for `sym_name`.
        unsafe { self.symbol(sym_name) }.ok()
    }
}

/// Resolves a required symbol from `DynLib` with an explicit ABI safety contract.
macro_rules! load_sym {
    ($lib:expr, $sym:literal) => {{
        // SAFETY: Field type matches the documented NVIDIA C header ABI for `$sym`.
        unsafe { $lib.symbol($sym) }?
    }};
}

/// Resolves an optional symbol from `DynLib` with an explicit ABI safety contract.
macro_rules! load_opt_sym {
    ($lib:expr, $sym:literal) => {{
        // SAFETY: Field type matches the documented NVIDIA C header ABI for `$sym` when exported.
        unsafe { $lib.optional_symbol($sym) }
    }};
}

pub(super) use {load_opt_sym, load_sym};

// ============================================================================
// Dynamically loaded CUDA Driver API table
// ============================================================================

pub(super) type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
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

pub(super) struct CudaDriver {
    _lib: DynLib,
    pub(super) cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub(super) cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub(super) cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub(super) cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub(super) cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub(super) cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    pub(super) cuDevicePrimaryCtxRelease: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub(super) cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub(super) cuGetErrorName: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,
    pub(super) cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,

    pub(super) cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub(super) cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub(super) cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub(super) cuFuncGetParamInfo:
        unsafe extern "C" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult,
    pub(super) cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,

    pub(super) cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub(super) cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub(super) cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub(super) cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub(super) cuMemHostRegister:
        Option<unsafe extern "C" fn(*mut c_void, usize, c_uint) -> CUresult>,
    pub(super) cuMemHostUnregister: Option<unsafe extern "C" fn(*mut c_void) -> CUresult>,
    pub(super) cuMemHostGetDevicePointer:
        unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub(super) cuMemcpyHtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub(super) cuMemcpyDtoHAsync:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub(super) cuMemcpyDtoDAsync:
        unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub(super) cuMemsetD8Async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,

    pub(super) cuMemGetAllocationGranularity:
        unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, c_uint) -> CUresult,
    pub(super) cuMemAddressReserve:
        unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult,
    pub(super) cuMemAddressFree: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemCreate: unsafe extern "C" fn(
        *mut CUmemGenericAllocationHandle,
        usize,
        *const CUmemAllocationProp,
        u64,
    ) -> CUresult,
    pub(super) cuMemRelease: unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult,
    pub(super) cuMemMap: unsafe extern "C" fn(
        CUdeviceptr,
        usize,
        usize,
        CUmemGenericAllocationHandle,
        u64,
    ) -> CUresult,
    pub(super) cuMemUnmap: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    pub(super) cuMemSetAccess:
        unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult,
    pub(super) cuMemExportToShareableHandle: Option<
        unsafe extern "C" fn(*mut c_void, CUmemGenericAllocationHandle, c_uint, u64) -> CUresult,
    >,
    pub(super) cuMemImportFromShareableHandle: Option<
        unsafe extern "C" fn(*mut CUmemGenericAllocationHandle, *mut c_void, c_uint) -> CUresult,
    >,
    pub(super) cuMulticastCreate: Option<
        unsafe extern "C" fn(
            *mut CUmemGenericAllocationHandle,
            *const CUmulticastObjectProp,
        ) -> CUresult,
    >,
    pub(super) cuMulticastAddDevice:
        Option<unsafe extern "C" fn(CUmemGenericAllocationHandle, CUdevice) -> CUresult>,
    pub(super) cuMulticastBindMem: Option<
        unsafe extern "C" fn(
            CUmemGenericAllocationHandle,
            usize,
            CUmemGenericAllocationHandle,
            usize,
            usize,
            u64,
        ) -> CUresult,
    >,
    pub(super) cuMulticastUnbind: Option<
        unsafe extern "C" fn(CUmemGenericAllocationHandle, CUdevice, usize, usize) -> CUresult,
    >,
    pub(super) cuMulticastGetGranularity:
        Option<unsafe extern "C" fn(*mut usize, *const CUmulticastObjectProp, c_uint) -> CUresult>,

    pub(super) cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub(super) cuStreamDestroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub(super) cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub(super) cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub(super) cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub(super) cuEventDestroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub(super) cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub(super) cuEventQuery: unsafe extern "C" fn(CUevent) -> CUresult,
    pub(super) cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,

    pub(super) cuLaunchKernel: unsafe extern "C" fn(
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
    pub(super) cuLaunchKernelEx: Option<
        unsafe extern "C" fn(
            *const CUlaunchConfig,
            CUfunction,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
    >,
    pub(super) cuTensorMapEncodeTiled: Option<CuTensorMapEncodeTiledFn>,

    pub(super) cuStreamBeginCapture: unsafe extern "C" fn(CUstream, c_uint) -> CUresult,
    pub(super) cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub(super) cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub(super) cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub(super) cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
    pub(super) cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
}

static CUDA_DRIVER: OnceLock<Result<CudaDriver, CudaError>> = OnceLock::new();

impl CudaDriver {
    /// Returns the process-global dynamically loaded CUDA Driver API table.
    pub(super) fn load() -> Result<&'static Self, CudaError> {
        CUDA_DRIVER
            .get_or_init(Self::init_once)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn init_once() -> Result<Self, CudaError> {
        let lib = DynLib::open_any(&["libcuda.so.1", "libcuda.so"], "dlopen(libcuda.so.1)")?;
        let driver = Self {
            cuInit: load_sym!(lib, "cuInit"),
            cuDeviceGetCount: load_sym!(lib, "cuDeviceGetCount"),
            cuDeviceGet: load_sym!(lib, "cuDeviceGet"),
            cuDeviceGetName: load_sym!(lib, "cuDeviceGetName"),
            cuDeviceGetAttribute: load_sym!(lib, "cuDeviceGetAttribute"),
            cuDevicePrimaryCtxRetain: load_sym!(lib, "cuDevicePrimaryCtxRetain"),
            cuDevicePrimaryCtxRelease: load_sym!(lib, "cuDevicePrimaryCtxRelease_v2"),
            cuCtxSetCurrent: load_sym!(lib, "cuCtxSetCurrent"),
            cuGetErrorName: load_sym!(lib, "cuGetErrorName"),
            cuGetErrorString: load_sym!(lib, "cuGetErrorString"),

            cuModuleLoadData: load_sym!(lib, "cuModuleLoadData"),
            cuModuleUnload: load_sym!(lib, "cuModuleUnload"),
            cuModuleGetFunction: load_sym!(lib, "cuModuleGetFunction"),
            cuFuncGetParamInfo: load_sym!(lib, "cuFuncGetParamInfo"),
            cuFuncSetAttribute: load_sym!(lib, "cuFuncSetAttribute"),

            cuMemAlloc: load_sym!(lib, "cuMemAlloc_v2"),
            cuMemFree: load_sym!(lib, "cuMemFree_v2"),
            cuMemGetInfo: load_sym!(lib, "cuMemGetInfo_v2"),
            cuMemHostAlloc: load_sym!(lib, "cuMemHostAlloc"),
            cuMemFreeHost: load_sym!(lib, "cuMemFreeHost"),
            cuMemHostRegister: load_opt_sym!(lib, "cuMemHostRegister_v2"),
            cuMemHostUnregister: load_opt_sym!(lib, "cuMemHostUnregister"),
            cuMemHostGetDevicePointer: load_sym!(lib, "cuMemHostGetDevicePointer_v2"),
            cuMemcpyHtoDAsync: load_sym!(lib, "cuMemcpyHtoDAsync_v2"),
            cuMemcpyDtoHAsync: load_sym!(lib, "cuMemcpyDtoHAsync_v2"),
            cuMemcpyDtoDAsync: load_sym!(lib, "cuMemcpyDtoDAsync_v2"),
            cuMemsetD8Async: load_sym!(lib, "cuMemsetD8Async"),

            cuMemGetAllocationGranularity: load_sym!(lib, "cuMemGetAllocationGranularity"),
            cuMemAddressReserve: load_sym!(lib, "cuMemAddressReserve"),
            cuMemAddressFree: load_sym!(lib, "cuMemAddressFree"),
            cuMemCreate: load_sym!(lib, "cuMemCreate"),
            cuMemRelease: load_sym!(lib, "cuMemRelease"),
            cuMemMap: load_sym!(lib, "cuMemMap"),
            cuMemUnmap: load_sym!(lib, "cuMemUnmap"),
            cuMemSetAccess: load_sym!(lib, "cuMemSetAccess"),
            cuMemExportToShareableHandle: load_opt_sym!(lib, "cuMemExportToShareableHandle"),
            cuMemImportFromShareableHandle: load_opt_sym!(lib, "cuMemImportFromShareableHandle"),
            cuMulticastCreate: load_opt_sym!(lib, "cuMulticastCreate"),
            cuMulticastAddDevice: load_opt_sym!(lib, "cuMulticastAddDevice"),
            cuMulticastBindMem: load_opt_sym!(lib, "cuMulticastBindMem"),
            cuMulticastUnbind: load_opt_sym!(lib, "cuMulticastUnbind"),
            cuMulticastGetGranularity: load_opt_sym!(lib, "cuMulticastGetGranularity"),

            cuStreamCreate: load_sym!(lib, "cuStreamCreate"),
            cuStreamDestroy: load_sym!(lib, "cuStreamDestroy_v2"),
            cuStreamSynchronize: load_sym!(lib, "cuStreamSynchronize"),
            cuStreamWaitEvent: load_sym!(lib, "cuStreamWaitEvent"),
            cuEventCreate: load_sym!(lib, "cuEventCreate"),
            cuEventDestroy: load_sym!(lib, "cuEventDestroy_v2"),
            cuEventRecord: load_sym!(lib, "cuEventRecord"),
            cuEventQuery: load_sym!(lib, "cuEventQuery"),
            cuEventSynchronize: load_sym!(lib, "cuEventSynchronize"),

            cuLaunchKernel: load_sym!(lib, "cuLaunchKernel"),
            cuLaunchKernelEx: load_opt_sym!(lib, "cuLaunchKernelEx"),
            cuTensorMapEncodeTiled: load_opt_sym!(lib, "cuTensorMapEncodeTiled"),

            cuStreamBeginCapture: load_sym!(lib, "cuStreamBeginCapture_v2"),
            cuStreamEndCapture: load_sym!(lib, "cuStreamEndCapture"),
            cuGraphInstantiateWithFlags: load_sym!(lib, "cuGraphInstantiateWithFlags"),
            cuGraphLaunch: load_sym!(lib, "cuGraphLaunch"),
            cuGraphExecDestroy: load_sym!(lib, "cuGraphExecDestroy"),
            cuGraphDestroy: load_sym!(lib, "cuGraphDestroy"),
            _lib: lib,
        };

        // SAFETY: `cuInit(0)` is safe to call once before any other CUDA Driver API call.
        let rc = unsafe { (driver.cuInit)(0) };
        driver.check(rc, "cuInit(0)")?;
        Ok(driver)
    }

    /// Converts a non-zero `CUresult` into a structured `CudaDriver` error with driver name/message.
    pub(super) fn check(&self, rc: CUresult, subject: &str) -> Result<(), CudaError> {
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

pub(super) struct CublasLtLib {
    _lib: DynLib,
    pub(super) cublasLtCreate: unsafe extern "C" fn(*mut cublasLtHandle_t) -> cublasStatus_t,
    pub(super) cublasLtDestroy: unsafe extern "C" fn(cublasLtHandle_t) -> cublasStatus_t,
    pub(super) cublasLtGetStatusName: Option<unsafe extern "C" fn(cublasStatus_t) -> *const c_char>,
    pub(super) cublasLtGetStatusString:
        Option<unsafe extern "C" fn(cublasStatus_t) -> *const c_char>,
    pub(super) cublasLtMatmulDescCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulDesc_t, c_int, c_int) -> cublasStatus_t,
    pub(super) cublasLtMatmulDescDestroy:
        unsafe extern "C" fn(cublasLtMatmulDesc_t) -> cublasStatus_t,
    pub(super) cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(cublasLtMatmulDesc_t, c_int, *const c_void, usize) -> cublasStatus_t,
    pub(super) cublasLtMatrixLayoutCreate:
        unsafe extern "C" fn(*mut cublasLtMatrixLayout_t, c_int, u64, u64, i64) -> cublasStatus_t,
    pub(super) cublasLtMatrixLayoutDestroy:
        unsafe extern "C" fn(cublasLtMatrixLayout_t) -> cublasStatus_t,
    pub(super) cublasLtMatmulPreferenceCreate:
        unsafe extern "C" fn(*mut cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub(super) cublasLtMatmulPreferenceDestroy:
        unsafe extern "C" fn(cublasLtMatmulPreference_t) -> cublasStatus_t,
    pub(super) cublasLtMatmulPreferenceSetAttribute: unsafe extern "C" fn(
        cublasLtMatmulPreference_t,
        c_int,
        *const c_void,
        usize,
    ) -> cublasStatus_t,
    pub(super) cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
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
    pub(super) cublasLtMatmulAlgoCheck: unsafe extern "C" fn(
        cublasLtHandle_t,
        cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        cublasLtMatrixLayout_t,
        *const cublasLtMatmulAlgo_t,
        *mut cublasLtMatmulHeuristicResult_t,
    ) -> cublasStatus_t,
    pub(super) cublasLtMatmul: unsafe extern "C" fn(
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
    pub(super) fn load() -> Result<&'static Self, CudaError> {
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
            cublasLtCreate: load_sym!(lib, "cublasLtCreate"),
            cublasLtDestroy: load_sym!(lib, "cublasLtDestroy"),
            cublasLtGetStatusName: load_opt_sym!(lib, "cublasLtGetStatusName"),
            cublasLtGetStatusString: load_opt_sym!(lib, "cublasLtGetStatusString"),
            cublasLtMatmulDescCreate: load_sym!(lib, "cublasLtMatmulDescCreate"),
            cublasLtMatmulDescDestroy: load_sym!(lib, "cublasLtMatmulDescDestroy"),
            cublasLtMatmulDescSetAttribute: load_sym!(lib, "cublasLtMatmulDescSetAttribute"),
            cublasLtMatrixLayoutCreate: load_sym!(lib, "cublasLtMatrixLayoutCreate"),
            cublasLtMatrixLayoutDestroy: load_sym!(lib, "cublasLtMatrixLayoutDestroy"),
            cublasLtMatmulPreferenceCreate: load_sym!(lib, "cublasLtMatmulPreferenceCreate"),
            cublasLtMatmulPreferenceDestroy: load_sym!(lib, "cublasLtMatmulPreferenceDestroy"),
            cublasLtMatmulPreferenceSetAttribute: load_sym!(
                lib,
                "cublasLtMatmulPreferenceSetAttribute"
            ),
            cublasLtMatmulAlgoGetHeuristic: load_sym!(lib, "cublasLtMatmulAlgoGetHeuristic"),
            cublasLtMatmulAlgoCheck: load_sym!(lib, "cublasLtMatmulAlgoCheck"),
            cublasLtMatmul: load_sym!(lib, "cublasLtMatmul"),
            _lib: lib,
        })
    }

    /// Converts a non-zero `cublasStatus_t` into a structured `CudaDriver` error.
    pub(super) fn check(&self, rc: cublasStatus_t, subject: &str) -> Result<(), CudaError> {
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
// Lazily loaded NCCL 2.x library table (`libnccl.so.2`)
// ============================================================================

#[repr(C)]
pub(super) struct ncclCommOpaque {
    _private: [u8; 0],
}

pub(super) type ncclResult_t = c_int;
pub(super) type ncclRedOp_t = c_int;
pub(super) type ncclDataType_t = c_int;
pub(super) type ncclComm_t = *mut ncclCommOpaque;

pub(super) const NCCL_SUCCESS: ncclResult_t = 0;

pub(super) const NCCL_SUM: ncclRedOp_t = 0;

pub(super) const NCCL_INT8: ncclDataType_t = 0;
pub(super) const NCCL_UINT8: ncclDataType_t = 1;
pub(super) const NCCL_INT32: ncclDataType_t = 2;
pub(super) const NCCL_UINT32: ncclDataType_t = 3;
pub(super) const NCCL_INT64: ncclDataType_t = 4;
pub(super) const NCCL_UINT64: ncclDataType_t = 5;
pub(super) const NCCL_FLOAT16: ncclDataType_t = 6;
pub(super) const NCCL_FLOAT32: ncclDataType_t = 7;
pub(super) const NCCL_BFLOAT16: ncclDataType_t = 9;
pub(super) const NCCL_FLOAT8E4M3: ncclDataType_t = 10;
pub(super) const NCCL_FLOAT8E5M2: ncclDataType_t = 11;

pub(super) const NCCL_UNIQUE_ID_BYTES: usize = 128;

/// Exact C ABI layout of `ncclUniqueId` (128 opaque bytes, stored as `u8`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ncclUniqueId {
    pub(super) internal: [u8; NCCL_UNIQUE_ID_BYTES],
}

impl Default for ncclUniqueId {
    fn default() -> Self {
        Self {
            internal: [0u8; NCCL_UNIQUE_ID_BYTES],
        }
    }
}

/// Maps `DType` to `ncclDataType_t` supported by NCCL collectives and P2P transfers.
pub(super) fn dtype_to_nccl_data_type(dtype: DType) -> Result<ncclDataType_t, CudaError> {
    match dtype {
        DType::I8 => Ok(NCCL_INT8),
        DType::U8 | DType::FP8E8M0 => Ok(NCCL_UINT8),
        DType::I32 => Ok(NCCL_INT32),
        DType::U32 => Ok(NCCL_UINT32),
        DType::I64 => Ok(NCCL_INT64),
        DType::U64 => Ok(NCCL_UINT64),
        DType::F16 => Ok(NCCL_FLOAT16),
        DType::F32 => Ok(NCCL_FLOAT32),
        DType::BF16 => Ok(NCCL_BFLOAT16),
        DType::FP8E4M3 => Ok(NCCL_FLOAT8E4M3),
        DType::FP8E5M2 => Ok(NCCL_FLOAT8E5M2),
        other => Err(CudaError::verify(
            "nccl.dtype",
            "NCCL-supported element dtype",
            format!("{other:?}"),
            "unsupported tensor dtype for NCCL collective or P2P transfer",
        )),
    }
}

pub(super) struct NcclLib {
    _lib: DynLib,
    pub(super) ncclGetUniqueId: unsafe extern "C" fn(*mut ncclUniqueId) -> ncclResult_t,
    pub(super) ncclCommInitRank:
        unsafe extern "C" fn(*mut ncclComm_t, c_int, ncclUniqueId, c_int) -> ncclResult_t,
    pub(super) ncclCommDestroy: unsafe extern "C" fn(ncclComm_t) -> ncclResult_t,
    pub(super) ncclCommAbort: unsafe extern "C" fn(ncclComm_t) -> ncclResult_t,
    pub(super) ncclGetErrorString: unsafe extern "C" fn(ncclResult_t) -> *const c_char,
    pub(super) ncclGroupStart: unsafe extern "C" fn() -> ncclResult_t,
    pub(super) ncclGroupEnd: unsafe extern "C" fn() -> ncclResult_t,
    pub(super) ncclAllReduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclRedOp_t,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
    pub(super) ncclBroadcast: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        c_int,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
    pub(super) ncclAllGather: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
    pub(super) ncclReduceScatter: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        ncclDataType_t,
        ncclRedOp_t,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
    pub(super) ncclSend: unsafe extern "C" fn(
        *const c_void,
        usize,
        ncclDataType_t,
        c_int,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
    pub(super) ncclRecv: unsafe extern "C" fn(
        *mut c_void,
        usize,
        ncclDataType_t,
        c_int,
        ncclComm_t,
        CUstream,
    ) -> ncclResult_t,
}

static NCCL_LIB: OnceLock<Result<NcclLib, CudaError>> = OnceLock::new();

impl NcclLib {
    /// Lazily loads `libnccl.so.2` via runtime `dlopen` when a graph uses NCCL actions.
    pub(super) fn load() -> Result<&'static Self, CudaError> {
        NCCL_LIB
            .get_or_init(Self::init_once)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn init_once() -> Result<Self, CudaError> {
        let lib = DynLib::open_any(
            &[
                "libnccl.so.2",
                "libnccl.so",
                "/lib/x86_64-linux-gnu/libnccl.so.2",
                "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
            ],
            "dlopen(libnccl.so.2)",
        )?;
        Ok(Self {
            ncclGetUniqueId: load_sym!(lib, "ncclGetUniqueId"),
            ncclCommInitRank: load_sym!(lib, "ncclCommInitRank"),
            ncclCommDestroy: load_sym!(lib, "ncclCommDestroy"),
            ncclCommAbort: load_sym!(lib, "ncclCommAbort"),
            ncclGetErrorString: load_sym!(lib, "ncclGetErrorString"),
            ncclGroupStart: load_sym!(lib, "ncclGroupStart"),
            ncclGroupEnd: load_sym!(lib, "ncclGroupEnd"),
            ncclAllReduce: load_sym!(lib, "ncclAllReduce"),
            ncclBroadcast: load_sym!(lib, "ncclBroadcast"),
            ncclAllGather: load_sym!(lib, "ncclAllGather"),
            ncclReduceScatter: load_sym!(lib, "ncclReduceScatter"),
            ncclSend: load_sym!(lib, "ncclSend"),
            ncclRecv: load_sym!(lib, "ncclRecv"),
            _lib: lib,
        })
    }

    pub(super) fn error_string(&self, rc: ncclResult_t) -> String {
        // SAFETY: `ncclGetErrorString` accepts any `ncclResult_t` and returns a static C string.
        let p = unsafe { (self.ncclGetErrorString)(rc) };
        if p.is_null() {
            format!("ncclResult({rc})")
        } else {
            // SAFETY: Non-null pointer returned by `ncclGetErrorString` is a static NUL-terminated string.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    pub(super) fn check(&self, rc: ncclResult_t, subject: &str) -> Result<(), CudaError> {
        if rc == NCCL_SUCCESS {
            return Ok(());
        }
        Err(CudaError::cuda_driver(
            subject,
            "ncclSuccess (0)",
            format!("ncclResult({rc})"),
            self.error_string(rc),
        ))
    }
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
            dtype_to_cuda_data_type(DType::FP8E4M3).unwrap(),
            CUDA_R_8F_E4M3
        );
        assert_eq!(
            dtype_to_cuda_data_type(DType::FP8E5M2).unwrap(),
            CUDA_R_8F_E5M2
        );
        assert_eq!(
            dtype_to_cuda_data_type(DType::FP8E8M0)
                .unwrap_err()
                .category,
            veriengine_step::ErrorCategory::Verify
        );
    }

    #[test]
    fn multicast_prop_and_nccl_abi_match_headers() {
        assert_eq!(size_of::<CUmulticastObjectProp>(), 32);
        assert_eq!(align_of::<CUmulticastObjectProp>(), 8);
        assert_eq!(offset_of!(CUmulticastObjectProp, size), 8);
        assert_eq!(offset_of!(CUmulticastObjectProp, handleTypes), 16);
        assert_eq!(offset_of!(CUmulticastObjectProp, flags), 24);
        assert_eq!(size_of::<ncclUniqueId>(), 128);
    }
}
