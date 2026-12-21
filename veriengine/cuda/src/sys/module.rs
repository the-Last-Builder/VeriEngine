//! CUDA module loading (`CUmodule`), kernel function handles (`CUfunction`), parameter ABI
//! inspection (`cuFuncGetParamInfo`), kernel launching, and TMA `CUtensorMap` encoding.

use std::cmp::Ordering;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::Arc;

use veriengine_step::{DType, SwizzleMode};

use super::context::CudaContext;
use super::dlopen::{
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_FOUND, CUfunction, CUlaunchAttribute, CUlaunchConfig, CUmodule, CUtensorMap,
    dtype_to_tma_data_type, swizzle_to_tma,
};
use super::stream::CudaStream;
use crate::error::CudaError;

/// Opaque resolved CUDA kernel function handle belonging to a loaded [`CudaModule`].
#[derive(Clone, Copy)]
pub(crate) struct CudaFunction(CUfunction);

// SAFETY: Resolved `CUfunction` handles are immutable device code entry points valid for the
// lifetime of their parent `CudaModule` and `CudaContext`.
unsafe impl Send for CudaFunction {}
// SAFETY: `CUfunction` is read-only and safe to inspect/launch across threads bound to the same context.
unsafe impl Sync for CudaFunction {}

impl PartialEq for CudaFunction {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for CudaFunction {}

impl PartialOrd for CudaFunction {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CudaFunction {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.0 as usize).cmp(&(other.0 as usize))
    }
}

/// Parameters for launching a [`CudaFunction`] on a [`CudaStream`].
pub(crate) struct KernelLaunch<'a> {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) smem: u32,
    pub(crate) cluster: Option<[u32; 3]>,
    pub(crate) pdl: bool,
    pub(crate) label: &'a str,
}

impl CudaFunction {
    /// Queries `(offset, size)` for every kernel parameter via `cuFuncGetParamInfo`.
    pub(crate) fn param_info(
        self,
        ctx: &CudaContext,
        subject: &str,
    ) -> Result<Vec<(usize, usize)>, CudaError> {
        let driver = ctx.driver();
        let mut params = Vec::new();
        let mut idx = 0usize;
        loop {
            let mut offset: usize = 0;
            let mut size: usize = 0;
            // SAFETY: `self.0` is a valid resolved `CUfunction` and `offset`/`size` are valid stack out-ptrs.
            let rc = unsafe { (driver.cuFuncGetParamInfo)(self.0, idx, &mut offset, &mut size) };
            if rc == CUDA_ERROR_INVALID_VALUE {
                break;
            }
            driver.check(rc, &format!("cuFuncGetParamInfo({subject}, param[{idx}])"))?;
            params.push((offset, size));
            idx += 1;
            if idx > 1024 {
                return Err(CudaError::kernel_artifact(
                    subject,
                    "<= 1024 kernel parameters",
                    "> 1024",
                    "cuFuncGetParamInfo exceeded sanity limit",
                ));
            }
        }
        Ok(params)
    }

    /// Sets `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` for this function.
    pub(crate) fn set_max_dynamic_shared_mem(
        self,
        ctx: &CudaContext,
        max_smem_bytes: u32,
        label: &str,
    ) -> Result<(), CudaError> {
        let max_smem_c_int = c_int::try_from(max_smem_bytes).map_err(|_| {
            CudaError::verify(
                format!("cuFuncSetAttribute({label}, MAX_DYNAMIC_SHARED_SIZE)"),
                "dynamic shared memory fitting in c_int",
                max_smem_bytes.to_string(),
                "dynamic shared memory exceeds c_int::MAX",
            )
        })?;
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        // SAFETY: `self.0` is a valid resolved `CUfunction` on the current context.
        let rc = unsafe {
            (ctx.driver().cuFuncSetAttribute)(
                self.0,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                max_smem_c_int,
            )
        };
        ctx.driver().check(
            rc,
            &format!("cuFuncSetAttribute({label}, MAX_DYNAMIC_SHARED_SIZE)"),
        )
    }

    /// Opts this function into non-portable cluster sizes (`> 8` CTAs per cluster).
    pub(crate) fn enable_non_portable_cluster_size(
        self,
        ctx: &CudaContext,
        label: &str,
    ) -> Result<(), CudaError> {
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        // SAFETY: `self.0` is a valid resolved `CUfunction` on the current context.
        let rc = unsafe {
            (ctx.driver().cuFuncSetAttribute)(
                self.0,
                CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                1,
            )
        };
        ctx.driver().check(
            rc,
            &format!("cuFuncSetAttribute({label}, NON_PORTABLE_CLUSTER_SIZE_ALLOWED)"),
        )
    }

    /// Launches this kernel on `stream` (automatically selecting `cuLaunchKernelEx` when
    /// thread-block cluster or PDL attributes are requested).
    ///
    /// Caller must ensure `param_ptrs` matches the exact parameter layout verified by
    /// [`Self::param_info`] and all pointed-to parameter buffers remain live for this call.
    pub(crate) fn launch(
        self,
        ctx: &CudaContext,
        stream: &CudaStream,
        spec: &KernelLaunch<'_>,
        param_ptrs: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let driver = ctx.driver();
        let grid = spec.grid;
        let block = spec.block;
        let smem = spec.smem;
        let cluster = spec.cluster;
        let pdl = spec.pdl;
        let label = spec.label;
        if cluster.is_some() || pdl {
            let Some(launch_ex) = driver.cuLaunchKernelEx else {
                return Err(CudaError::cuda_driver(
                    "cuLaunchKernelEx",
                    "driver exporting cuLaunchKernelEx",
                    "unavailable",
                    "cuLaunchKernelEx missing",
                ));
            };
            let mut attrs = [CUlaunchAttribute {
                id: 0,
                _pad: 0,
                value: [0u64; 8],
            }; 2];
            let mut num_attrs: c_uint = 0;
            if let Some(cdims) = cluster {
                attrs[num_attrs as usize] = CUlaunchAttribute::cluster_dim(cdims);
                num_attrs += 1;
            }
            if pdl {
                attrs[num_attrs as usize] =
                    CUlaunchAttribute::programmatic_stream_serialization(true);
                num_attrs += 1;
            }
            let cfg = CUlaunchConfig {
                gridDimX: grid[0],
                gridDimY: grid[1],
                gridDimZ: grid[2],
                blockDimX: block[0],
                blockDimY: block[1],
                blockDimZ: block[2],
                sharedMemBytes: smem,
                hStream: stream.raw(),
                attrs: attrs.as_mut_ptr(),
                numAttrs: num_attrs,
            };
            // SAFETY: `self.0` was ABI-verified via `cuFuncGetParamInfo`, `param_ptrs` points
            // to live argument storage for this launch call, and `cfg.attrs` points to `attrs`.
            let rc =
                unsafe { launch_ex(&cfg, self.0, param_ptrs.as_mut_ptr(), std::ptr::null_mut()) };
            driver.check(rc, &format!("cuLaunchKernelEx({label})"))
        } else {
            // SAFETY: `self.0` was ABI-verified via `cuFuncGetParamInfo`, `param_ptrs` points
            // to live argument storage for this launch call, and `stream` is live on `ctx`.
            let rc = unsafe {
                (driver.cuLaunchKernel)(
                    self.0,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    smem,
                    stream.raw(),
                    param_ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            driver.check(rc, &format!("cuLaunchKernel({label})"))
        }
    }
}

/// RAII owner of one or more loaded CUDA device modules (1 for `.cubin`, N for multi-TU `.nv_fatbin`).
pub(crate) struct CudaModule {
    ctx: Arc<CudaContext>,
    handles: Vec<CUmodule>,
}

// SAFETY: `CUmodule` handles owned by `CudaModule` belong to `self.ctx` (`Send + Sync`) and
// every driver call on them binds `self.ctx`.
unsafe impl Send for CudaModule {}

impl CudaModule {
    /// Loads one or more verified `.cubin` / fatbin device images into `ctx`.
    /// Unloads any partially loaded sub-modules cleanly on failure.
    pub(crate) fn load_images(
        ctx: Arc<CudaContext>,
        mod_name: &str,
        images: &[Vec<u8>],
    ) -> Result<Self, CudaError> {
        let mut loaded = Self {
            ctx: Arc::clone(&ctx),
            handles: Vec::with_capacity(images.len()),
        };
        let _lifecycle = ctx.lock_context_lifecycle();
        ctx.bind_current()?;
        for (img_idx, img) in images.iter().enumerate() {
            let mut cu_mod: CUmodule = std::ptr::null_mut();
            // SAFETY: `img` is a verified `.cubin` ELF or `0xba55ed50` fatbin image slice.
            let rc = unsafe {
                (ctx.driver().cuModuleLoadData)(&mut cu_mod, img.as_ptr() as *const c_void)
            };
            if let Err(err) = ctx.driver().check(
                rc,
                &format!("cuModuleLoadData(modules.{mod_name}[{img_idx}])"),
            ) {
                drop(_lifecycle);
                drop(loaded);
                return Err(CudaError::kernel_artifact(
                    format!("modules.{mod_name}"),
                    "loadable CUDA device binary for active GPU",
                    err.actual,
                    err.message,
                ));
            }
            loaded.handles.push(cu_mod);
        }
        Ok(loaded)
    }

    /// Number of loaded sub-modules (`1` for raw `.cubin`, `>= 1` for multi-TU `.nv_fatbin`).
    pub(crate) fn sub_module_count(&self) -> usize {
        self.handles.len()
    }

    /// Looks up `entry` inside sub-module `img_idx`, returning `Ok(None)` if not exported there.
    pub(crate) fn get_function_in(
        &self,
        img_idx: usize,
        entry: &str,
        subject: &str,
    ) -> Result<Option<CudaFunction>, CudaError> {
        let c_entry = CString::new(entry).map_err(|_| {
            CudaError::kernel_artifact(
                subject,
                "valid NUL-free C kernel symbol",
                entry,
                "kernel entry symbol contains interior NUL byte",
            )
        })?;
        let cu_mod = self.handles[img_idx];
        let mut func: CUfunction = std::ptr::null_mut();
        let rc = {
            let _lifecycle = self.ctx.lock_context_lifecycle();
            self.ctx.bind_current()?;
            // SAFETY: `cu_mod` is a valid loaded `CUmodule` and `c_entry` is a valid C string.
            unsafe { (self.ctx.driver().cuModuleGetFunction)(&mut func, cu_mod, c_entry.as_ptr()) }
        };
        if rc == CUDA_ERROR_NOT_FOUND {
            return Ok(None);
        }
        self.ctx
            .driver()
            .check(rc, &format!("cuModuleGetFunction({subject})"))?;
        Ok(Some(CudaFunction(func)))
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            for &m in &self.handles {
                // SAFETY: Each `CUmodule` handle was created by `cuModuleLoadData` and is unloaded once.
                unsafe {
                    let _ = (self.ctx.driver().cuModuleUnload)(m);
                }
            }
        }
    }
}

/// Parameters for encoding a tiled 128-byte-aligned TMA `CUtensorMap`.
pub(crate) struct TiledTensorMapSpec<'a> {
    pub(crate) dtype: DType,
    pub(crate) swizzle: SwizzleMode,
    pub(crate) global_addr: u64,
    pub(crate) dims: &'a [u64],
    pub(crate) strides: &'a [u64],
    pub(crate) box_dims: &'a [u32],
    pub(crate) op_name: &'a str,
}

/// Encodes a static 128-byte-aligned TMA `CUtensorMap` via `cuTensorMapEncodeTiled`.
pub(crate) fn encode_tiled_tensor_map(
    ctx: &CudaContext,
    spec: &TiledTensorMapSpec<'_>,
) -> Result<CUtensorMap, CudaError> {
    let TiledTensorMapSpec {
        dtype,
        swizzle,
        global_addr,
        dims,
        strides,
        box_dims,
        op_name,
    } = *spec;
    let Some(encode_fn) = ctx.driver().cuTensorMapEncodeTiled else {
        return Err(CudaError::cuda_driver(
            "cuTensorMapEncodeTiled",
            "CUDA 12+ driver exporting cuTensorMapEncodeTiled",
            "unavailable",
            "TMA TensorMap encoding requires CUDA 12+ driver",
        ));
    };
    let tma_dt = dtype_to_tma_data_type(dtype)?;
    let tma_swizzle = swizzle_to_tma(swizzle);
    let rank = c_uint::try_from(dims.len()).map_err(|_| {
        CudaError::verify(
            format!("ops.{op_name}.tensormap.dims"),
            "rank fitting in c_uint",
            dims.len().to_string(),
            "TMA TensorMap rank exceeds c_uint",
        )
    })?;
    let element_strides = vec![1u32; dims.len()];
    let mut out = CUtensorMap::default();
    let strides_ptr = if strides.is_empty() {
        std::ptr::null()
    } else {
        strides.as_ptr()
    };

    // SAFETY: `out` is 128-byte aligned (`#[repr(C, align(128))]`), `dims`/`box_dims`/`element_strides`
    // have length `rank`, `strides` has length `rank - 1`, and `global_addr` is a verified fixed GPU pointer.
    let rc = unsafe {
        encode_fn(
            &mut out,
            tma_dt,
            rank,
            global_addr as *mut c_void,
            dims.as_ptr(),
            strides_ptr,
            box_dims.as_ptr(),
            element_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            tma_swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ctx.driver()
        .check(rc, &format!("cuTensorMapEncodeTiled(ops.{op_name})"))?;
    Ok(out)
}
