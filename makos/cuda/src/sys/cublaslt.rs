//! Safe RAII wrappers for `libcublasLt` handles, descriptors, heuristics, and `cublasLtMatmul`.

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use makos_step::DType;

use super::context::CudaContext;
use super::dlopen::{
    CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_DESC_TRANSA,
    CUBLASLT_MATMUL_DESC_TRANSB, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUDA_R_32F, CublasLtLib,
    cublasLtHandle_t, cublasLtMatmulAlgo_t, cublasLtMatmulDesc_t, cublasLtMatmulHeuristicResult_t,
    cublasLtMatmulPreference_t, cublasLtMatrixLayout_t, dtype_to_cuda_data_type,
};
use super::memory::DeviceBuffer;
use super::stream::CudaStream;
use crate::error::CudaError;

/// Transpose operation for a `cuBLASLt` matrix operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CublasLtOp {
    None,
    Transpose,
}

impl CublasLtOp {
    const fn to_raw(self) -> c_int {
        match self {
            Self::None => CUBLAS_OP_N,
            Self::Transpose => CUBLAS_OP_T,
        }
    }
}

/// Opaque selected `cuBLASLt` heuristic algorithm.
#[derive(Clone, Copy)]
pub(crate) struct CublasLtAlgo(cublasLtMatmulAlgo_t);

/// Result of a `cublasLtMatmulAlgoGetHeuristic` query.
pub(crate) struct CublasLtHeuristic {
    pub(crate) algo: CublasLtAlgo,
    pub(crate) workspace_bytes: usize,
}

/// RAII owner of a `cublasLtMatmulDesc_t` descriptor.
pub(crate) struct CublasLtMatmulDesc {
    lib: &'static CublasLtLib,
    raw: cublasLtMatmulDesc_t,
}

// SAFETY: Exclusively owned cuBLASLt host-side descriptor.
unsafe impl Send for CublasLtMatmulDesc {}

impl CublasLtMatmulDesc {
    pub(crate) fn new(op_a: CublasLtOp, op_b: CublasLtOp) -> Result<Self, CudaError> {
        let lib = CublasLtLib::load()?;
        let mut raw: cublasLtMatmulDesc_t = std::ptr::null_mut();
        // SAFETY: Creating a cuBLASLt matmul descriptor with `CUBLAS_COMPUTE_32F` / `CUDA_R_32F`.
        let rc =
            unsafe { (lib.cublasLtMatmulDescCreate)(&mut raw, CUBLAS_COMPUTE_32F, CUDA_R_32F) };
        lib.check(rc, "cublasLtMatmulDescCreate")?;
        let desc = Self { lib, raw };
        desc.set_op_attr(
            CUBLASLT_MATMUL_DESC_TRANSA,
            op_a.to_raw(),
            "cublasLtMatmulDescSetAttribute(TRANSA)",
        )?;
        desc.set_op_attr(
            CUBLASLT_MATMUL_DESC_TRANSB,
            op_b.to_raw(),
            "cublasLtMatmulDescSetAttribute(TRANSB)",
        )?;
        Ok(desc)
    }

    fn set_op_attr(&self, attr: c_int, op: c_int, label: &str) -> Result<(), CudaError> {
        // SAFETY: Setting `c_int` transpose attribute on valid `self.raw`.
        let rc = unsafe {
            (self.lib.cublasLtMatmulDescSetAttribute)(
                self.raw,
                attr,
                (&op as *const c_int) as *const c_void,
                std::mem::size_of::<c_int>(),
            )
        };
        self.lib.check(rc, label)
    }
}

impl Drop for CublasLtMatmulDesc {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatmulDescCreate` and is destroyed once.
            let _ = unsafe { (self.lib.cublasLtMatmulDescDestroy)(self.raw) };
        }
    }
}

/// RAII owner of a `cublasLtMatrixLayout_t` descriptor.
pub(crate) struct CublasLtMatrixLayout {
    lib: &'static CublasLtLib,
    raw: cublasLtMatrixLayout_t,
}

// SAFETY: Exclusively owned cuBLASLt matrix layout descriptor.
unsafe impl Send for CublasLtMatrixLayout {}

impl CublasLtMatrixLayout {
    pub(crate) fn new(
        dtype: DType,
        rows: u64,
        cols: u64,
        ld: u64,
        label: &str,
    ) -> Result<Self, CudaError> {
        let lib = CublasLtLib::load()?;
        let cuda_dt = dtype_to_cuda_data_type(dtype)?;
        let ld_i64 = i64::try_from(ld).map_err(|_| {
            CudaError::caller_api(
                label,
                "leading dimension fitting in i64",
                ld.to_string(),
                "cuBLASLt matrix leading dimension exceeds i64::MAX",
            )
        })?;
        let mut raw: cublasLtMatrixLayout_t = std::ptr::null_mut();
        // SAFETY: Valid stack out-pointer and positive matrix dimensions.
        let rc = unsafe { (lib.cublasLtMatrixLayoutCreate)(&mut raw, cuda_dt, rows, cols, ld_i64) };
        lib.check(rc, label)?;
        Ok(Self { lib, raw })
    }
}

impl Drop for CublasLtMatrixLayout {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatrixLayoutCreate` and is destroyed once.
            let _ = unsafe { (self.lib.cublasLtMatrixLayoutDestroy)(self.raw) };
        }
    }
}

struct CublasLtPreference {
    lib: &'static CublasLtLib,
    raw: cublasLtMatmulPreference_t,
}

impl CublasLtPreference {
    fn new(lib: &'static CublasLtLib, max_workspace_bytes: usize) -> Result<Self, CudaError> {
        let mut raw: cublasLtMatmulPreference_t = std::ptr::null_mut();
        // SAFETY: Valid stack out-pointer.
        let rc = unsafe { (lib.cublasLtMatmulPreferenceCreate)(&mut raw) };
        lib.check(rc, "cublasLtMatmulPreferenceCreate")?;
        let pref = Self { lib, raw };
        // SAFETY: Setting `MAX_WORKSPACE_BYTES` (`usize`) on valid `pref.raw`.
        let rc = unsafe {
            (lib.cublasLtMatmulPreferenceSetAttribute)(
                pref.raw,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&max_workspace_bytes as *const usize) as *const c_void,
                std::mem::size_of::<usize>(),
            )
        };
        lib.check(rc, "cublasLtMatmulPreferenceSetAttribute")?;
        Ok(pref)
    }
}

impl Drop for CublasLtPreference {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cublasLtMatmulPreferenceCreate` and destroyed once.
            let _ = unsafe { (self.lib.cublasLtMatmulPreferenceDestroy)(self.raw) };
        }
    }
}

/// RAII owner of a `cublasLtHandle_t` bound to a [`CudaContext`].
pub(crate) struct CublasLtHandle {
    ctx: Arc<CudaContext>,
    lib: &'static CublasLtLib,
    raw: cublasLtHandle_t,
}

// SAFETY: `CublasLtHandle` exclusively owns `self.raw` and binds `self.ctx` on lifecycle ops.
unsafe impl Send for CublasLtHandle {}

/// Parameters for enqueuing a `cublasLtMatmul` onto a [`CudaStream`].
pub(crate) struct CublasLtMatmulArgs<'a> {
    pub(crate) matmul_desc: &'a CublasLtMatmulDesc,
    pub(crate) alpha: f32,
    pub(crate) beta: f32,
    pub(crate) op_a_ptr: u64,
    pub(crate) layout_a: &'a CublasLtMatrixLayout,
    pub(crate) op_b_ptr: u64,
    pub(crate) layout_b: &'a CublasLtMatrixLayout,
    pub(crate) op_d_ptr: u64,
    pub(crate) layout_d: &'a CublasLtMatrixLayout,
    pub(crate) algo: &'a CublasLtAlgo,
    pub(crate) workspace: Option<&'a DeviceBuffer>,
}

impl CublasLtHandle {
    pub(crate) fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError> {
        let lib = CublasLtLib::load()?;
        let raw = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut raw: cublasLtHandle_t = std::ptr::null_mut();
            // SAFETY: `raw` is a valid stack out-pointer and `ctx` is current.
            let rc = unsafe { (lib.cublasLtCreate)(&mut raw) };
            lib.check(rc, "cublasLtCreate")?;
            raw
        };
        Ok(Self { ctx, lib, raw })
    }

    /// Queries the best cuBLASLt heuristic algorithm fitting within `max_workspace_bytes`.
    pub(crate) fn find_heuristic(
        &self,
        matmul_desc: &CublasLtMatmulDesc,
        layout_a: &CublasLtMatrixLayout,
        layout_b: &CublasLtMatrixLayout,
        layout_d: &CublasLtMatrixLayout,
        max_workspace_bytes: usize,
        key_debug: &str,
    ) -> Result<CublasLtHeuristic, CudaError> {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        self.ctx.bind_current()?;
        let pref = CublasLtPreference::new(self.lib, max_workspace_bytes)?;

        let mut heuristic = cublasLtMatmulHeuristicResult_t::default();
        let mut returned_count: c_int = 0;
        // SAFETY: Querying 1 heuristic algorithm using valid handle, descriptors, and out-buffers.
        let rc = unsafe {
            (self.lib.cublasLtMatmulAlgoGetHeuristic)(
                self.raw,
                matmul_desc.raw,
                layout_a.raw,
                layout_b.raw,
                layout_d.raw,
                layout_d.raw,
                pref.raw,
                1,
                &mut heuristic,
                &mut returned_count,
            )
        };
        self.lib.check(rc, "cublasLtMatmulAlgoGetHeuristic")?;
        if returned_count == 0 {
            return Err(CudaError::cuda_driver(
                "cublasLtMatmulAlgoGetHeuristic",
                "at least 1 viable GEMM algorithm",
                format!("0 algorithms for {key_debug}"),
                "cuBLASLt found no heuristic algorithm for requested GEMM shape/dtypes",
            ));
        }
        self.lib
            .check(heuristic.state, "cublasLtMatmulAlgoGetHeuristic.state")?;
        if heuristic.workspaceSize > max_workspace_bytes {
            return Err(CudaError::cuda_driver(
                "cublasLtMatmulAlgoGetHeuristic.workspaceSize",
                format!("<= {max_workspace_bytes} bytes"),
                format!("{} bytes", heuristic.workspaceSize),
                "cuBLASLt heuristic returned an algorithm exceeding lane workspace capacity",
            ));
        }
        Ok(CublasLtHeuristic {
            algo: CublasLtAlgo(heuristic.algo),
            workspace_bytes: heuristic.workspaceSize,
        })
    }

    /// Enqueues `cublasLtMatmul` onto `stream` using pre-validated device operand pointers and
    /// an optional lane-exclusive scratch workspace.
    pub(crate) fn matmul(
        &self,
        args: &CublasLtMatmulArgs<'_>,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let CublasLtMatmulArgs {
            matmul_desc,
            alpha,
            beta,
            op_a_ptr,
            layout_a,
            op_b_ptr,
            layout_b,
            op_d_ptr,
            layout_d,
            algo,
            workspace,
        } = *args;
        let (ws_ptr, ws_size) = match workspace {
            Some(ws) => (ws.device_ptr() as *mut c_void, ws.size_bytes()),
            None => (std::ptr::null_mut(), 0),
        };
        // SAFETY: All device pointers are validated resident/profile buffers, `workspace` is
        // exclusive to this lane, and all descriptors remain live for the duration of the call.
        let rc = unsafe {
            (self.lib.cublasLtMatmul)(
                self.raw,
                matmul_desc.raw,
                (&alpha as *const f32) as *const c_void,
                op_a_ptr as *const c_void,
                layout_a.raw,
                op_b_ptr as *const c_void,
                layout_b.raw,
                (&beta as *const f32) as *const c_void,
                op_d_ptr as *const c_void,
                layout_d.raw,
                op_d_ptr as *mut c_void,
                layout_d.raw,
                &algo.0,
                ws_ptr,
                ws_size,
                stream.raw(),
            )
        };
        self.lib.check(rc, "cublasLtMatmul")
    }
}

impl Drop for CublasLtHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _lifecycle = self.ctx.lock_context_lifecycle();
            if self.ctx.bind_current().is_ok() {
                // SAFETY: `self.raw` was created by `cublasLtCreate` and is destroyed once here.
                let _ = unsafe { (self.lib.cublasLtDestroy)(self.raw) };
            }
        }
    }
}
