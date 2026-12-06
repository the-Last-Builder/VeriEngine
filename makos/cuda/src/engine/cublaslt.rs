//! Lazy `cuBLASLt` handle, per-lane scratch workspaces, and heuristic algorithm plan cache.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

use makos_step::DType;

use crate::error::CudaError;
use crate::memory::{CudaStream, DeviceBuffer};
use crate::sys::{
    CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T, CUBLASLT_MATMUL_DESC_TRANSA,
    CUBLASLT_MATMUL_DESC_TRANSB, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUDA_R_32F, CublasLtLib,
    CudaContext, cublasLtHandle_t, cublasLtMatmulAlgo_t, cublasLtMatmulDesc_t,
    cublasLtMatmulHeuristicResult_t, cublasLtMatmulPreference_t, cublasLtMatrixLayout_t,
    dtype_to_cuda_data_type,
};

/// Per-lane cuBLASLt workspace size (4 MiB per lane prevents cross-lane workspace races).
const CUBLASLT_WORKSPACE_BYTES_PER_LANE: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GemmCacheKey {
    pub(super) a_dtype: DType,
    pub(super) b_dtype: DType,
    pub(super) d_dtype: DType,
    pub(super) trans_a: bool,
    pub(super) trans_b: bool,
    pub(super) accumulate: bool,
    pub(super) m: u64,
    pub(super) n: u64,
    pub(super) k: u64,
}

pub(super) struct CachedGemmPlan {
    lib: &'static CublasLtLib,
    matmul_desc: cublasLtMatmulDesc_t,
    layout_a: cublasLtMatrixLayout_t,
    layout_b: cublasLtMatrixLayout_t,
    layout_d: cublasLtMatrixLayout_t,
    algo: cublasLtMatmulAlgo_t,
    workspace_bytes: usize,
    beta: f32,
}

// SAFETY: cuBLASLt matmul/layout descriptors are exclusively owned host-side descriptors that
// may be transferred across threads together with their owning `CublasLtState`.
unsafe impl Send for CachedGemmPlan {}

impl Drop for CachedGemmPlan {
    fn drop(&mut self) {
        // SAFETY: All four descriptors were created by `cublasLt*Create` and are destroyed once.
        unsafe {
            let _ = (self.lib.cublasLtMatrixLayoutDestroy)(self.layout_d);
            let _ = (self.lib.cublasLtMatrixLayoutDestroy)(self.layout_b);
            let _ = (self.lib.cublasLtMatrixLayoutDestroy)(self.layout_a);
            let _ = (self.lib.cublasLtMatmulDescDestroy)(self.matmul_desc);
        }
    }
}

pub(super) struct CublasLtState {
    ctx: Arc<CudaContext>,
    lib: &'static CublasLtLib,
    handle: cublasLtHandle_t,
    /// Per-lane workspaces (`workspaces[lane]`) guarantee concurrent lanes never race.
    lane_workspaces: Vec<DeviceBuffer>,
    plan_cache: BTreeMap<GemmCacheKey, CachedGemmPlan>,
}

// SAFETY: `CublasLtState` exclusively owns `self.handle`, its `plan_cache`, and per-lane
// `DeviceBuffer` workspaces; every operation and `Drop` binds `self.ctx` on the calling thread.
unsafe impl Send for CublasLtState {}

impl CublasLtState {
    pub(super) fn new(ctx: Arc<CudaContext>, num_lanes: usize) -> Result<Self, CudaError> {
        let lib = CublasLtLib::load()?;
        let handle = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut handle: cublasLtHandle_t = std::ptr::null_mut();
            // SAFETY: `handle` is a valid stack out-pointer and `ctx` is current.
            let rc = unsafe { (lib.cublasLtCreate)(&mut handle) };
            lib.check(rc, "cublasLtCreate")?;
            handle
        };

        let mut lane_workspaces = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            match DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), CUBLASLT_WORKSPACE_BYTES_PER_LANE) {
                Ok(ws) => lane_workspaces.push(ws),
                Err(err) => {
                    let _lifecycle = ctx.lock_context_lifecycle();
                    let _ = ctx.bind_current();
                    // SAFETY: Destroy `handle` before propagating workspace allocation failure.
                    unsafe {
                        let _ = (lib.cublasLtDestroy)(handle);
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            ctx,
            lib,
            handle,
            lane_workspaces,
            plan_cache: BTreeMap::new(),
        })
    }

    /// Pre-creates and caches the cuBLASLt descriptors and heuristic algorithm for `key`.
    /// Must be invoked BEFORE `cuStreamBeginCapture` so graph capture calls only `cublasLtMatmul`.
    pub(super) fn ensure_plan(&mut self, key: GemmCacheKey) -> Result<(), CudaError> {
        if self.plan_cache.contains_key(&key) {
            return Ok(());
        }
        let dt_1 = dtype_to_cuda_data_type(key.b_dtype)?;
        let dt_2 = dtype_to_cuda_data_type(key.a_dtype)?;
        let dt_d = dtype_to_cuda_data_type(key.d_dtype)?;

        // Hold the shared context lifecycle guard in case `cublasLtMatmulAlgoGetHeuristic`
        // lazily loads internal cuBLASLt device modules into the shared primary context.
        let _lifecycle = self.ctx.lock_context_lifecycle();
        self.ctx.bind_current()?;
        let lib = self.lib;

        // Row-major `D[m, n] = op(A) @ op(B)` equals Column-major `D^T[n, m] = op(B)^T @ op(A)^T`:
        //   - Matrix 1 (cuBLASLt A operand) = B_col
        //   - Matrix 2 (cuBLASLt B operand) = A_col
        //   - Output   (cuBLASLt C/D operand) = D_col [n, m], ld = n
        let (op_1, rows_1, cols_1, ld_1) = if key.trans_b {
            (CUBLAS_OP_T, key.k, key.n, key.k as i64)
        } else {
            (CUBLAS_OP_N, key.n, key.k, key.n as i64)
        };
        let (op_2, rows_2, cols_2, ld_2) = if key.trans_a {
            (CUBLAS_OP_T, key.m, key.k, key.m as i64)
        } else {
            (CUBLAS_OP_N, key.k, key.m, key.k as i64)
        };

        let mut matmul_desc: cublasLtMatmulDesc_t = std::ptr::null_mut();
        // SAFETY: Creating a cuBLASLt matmul descriptor with `CUBLAS_COMPUTE_32F` / `CUDA_R_32F`.
        let rc = unsafe {
            (lib.cublasLtMatmulDescCreate)(&mut matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        };
        lib.check(rc, "cublasLtMatmulDescCreate")?;

        let set_ops = (|| -> Result<(), CudaError> {
            // SAFETY: Setting `TRANSA` (`c_int`) on valid `matmul_desc`.
            let rc = unsafe {
                (lib.cublasLtMatmulDescSetAttribute)(
                    matmul_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    (&op_1 as *const c_int) as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            };
            lib.check(rc, "cublasLtMatmulDescSetAttribute(TRANSA)")?;
            // SAFETY: Setting `TRANSB` (`c_int`) on valid `matmul_desc`.
            let rc = unsafe {
                (lib.cublasLtMatmulDescSetAttribute)(
                    matmul_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&op_2 as *const c_int) as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            };
            lib.check(rc, "cublasLtMatmulDescSetAttribute(TRANSB)")?;
            Ok(())
        })();
        if let Err(err) = set_ops {
            // SAFETY: Destroy `matmul_desc` on setup failure.
            unsafe {
                let _ = (lib.cublasLtMatmulDescDestroy)(matmul_desc);
            }
            return Err(err);
        }

        let mut layout_a: cublasLtMatrixLayout_t = std::ptr::null_mut();
        let mut layout_b: cublasLtMatrixLayout_t = std::ptr::null_mut();
        let mut layout_d: cublasLtMatrixLayout_t = std::ptr::null_mut();

        let layouts_res = (|| -> Result<(), CudaError> {
            // SAFETY: Valid stack out-pointers and positive matrix dimensions.
            let rc = unsafe {
                (lib.cublasLtMatrixLayoutCreate)(&mut layout_a, dt_1, rows_1, cols_1, ld_1)
            };
            lib.check(rc, "cublasLtMatrixLayoutCreate(B_col)")?;
            // SAFETY: Valid stack out-pointers and positive matrix dimensions.
            let rc = unsafe {
                (lib.cublasLtMatrixLayoutCreate)(&mut layout_b, dt_2, rows_2, cols_2, ld_2)
            };
            lib.check(rc, "cublasLtMatrixLayoutCreate(A_col)")?;
            // SAFETY: Valid stack out-pointers and positive matrix dimensions.
            let rc = unsafe {
                (lib.cublasLtMatrixLayoutCreate)(&mut layout_d, dt_d, key.n, key.m, key.n as i64)
            };
            lib.check(rc, "cublasLtMatrixLayoutCreate(D_col)")?;
            Ok(())
        })();
        if let Err(err) = layouts_res {
            // SAFETY: Destroy any allocated descriptors before propagating error.
            unsafe {
                if !layout_d.is_null() {
                    let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_d);
                }
                if !layout_b.is_null() {
                    let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_b);
                }
                if !layout_a.is_null() {
                    let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_a);
                }
                let _ = (lib.cublasLtMatmulDescDestroy)(matmul_desc);
            }
            return Err(err);
        }

        let mut pref: cublasLtMatmulPreference_t = std::ptr::null_mut();
        // SAFETY: Valid stack out-pointer.
        let rc = unsafe { (lib.cublasLtMatmulPreferenceCreate)(&mut pref) };
        if let Err(err) = lib.check(rc, "cublasLtMatmulPreferenceCreate") {
            // SAFETY: Clean up created descriptors on error.
            unsafe {
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_d);
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_b);
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_a);
                let _ = (lib.cublasLtMatmulDescDestroy)(matmul_desc);
            }
            return Err(err);
        }

        let ws_limit: usize = CUBLASLT_WORKSPACE_BYTES_PER_LANE;
        let mut heuristic = cublasLtMatmulHeuristicResult_t::default();
        let mut returned_count: c_int = 0;

        let heur_res = (|| -> Result<(), CudaError> {
            // SAFETY: Setting `MAX_WORKSPACE_BYTES` (`usize`) on valid `pref`.
            let rc = unsafe {
                (lib.cublasLtMatmulPreferenceSetAttribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&ws_limit as *const usize) as *const c_void,
                    std::mem::size_of::<usize>(),
                )
            };
            lib.check(rc, "cublasLtMatmulPreferenceSetAttribute")?;
            // SAFETY: Querying 1 heuristic algorithm using valid handle, descriptors, and out-buffers.
            let rc = unsafe {
                (lib.cublasLtMatmulAlgoGetHeuristic)(
                    self.handle,
                    matmul_desc,
                    layout_a,
                    layout_b,
                    layout_d,
                    layout_d,
                    pref,
                    1,
                    &mut heuristic,
                    &mut returned_count,
                )
            };
            lib.check(rc, "cublasLtMatmulAlgoGetHeuristic")?;
            if returned_count == 0 {
                return Err(CudaError::cuda_driver(
                    "cublasLtMatmulAlgoGetHeuristic",
                    "at least 1 viable GEMM algorithm",
                    format!("0 algorithms for {key:?}"),
                    "cuBLASLt found no heuristic algorithm for requested GEMM shape/dtypes",
                ));
            }
            lib.check(heuristic.state, "cublasLtMatmulAlgoGetHeuristic.state")?;
            if heuristic.workspaceSize > ws_limit {
                return Err(CudaError::cuda_driver(
                    "cublasLtMatmulAlgoGetHeuristic.workspaceSize",
                    format!("<= {ws_limit} bytes"),
                    format!("{} bytes", heuristic.workspaceSize),
                    "cuBLASLt heuristic returned an algorithm exceeding lane workspace capacity",
                ));
            }
            Ok(())
        })();

        // SAFETY: `pref` is always destroyed after heuristic lookup.
        unsafe {
            let _ = (lib.cublasLtMatmulPreferenceDestroy)(pref);
        }

        if let Err(err) = heur_res {
            // SAFETY: Clean up created descriptors on heuristic error.
            unsafe {
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_d);
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_b);
                let _ = (lib.cublasLtMatrixLayoutDestroy)(layout_a);
                let _ = (lib.cublasLtMatmulDescDestroy)(matmul_desc);
            }
            return Err(err);
        }

        self.plan_cache.insert(
            key,
            CachedGemmPlan {
                lib,
                matmul_desc,
                layout_a,
                layout_b,
                layout_d,
                algo: heuristic.algo,
                workspace_bytes: heuristic.workspaceSize,
                beta: if key.accumulate { 1.0f32 } else { 0.0f32 },
            },
        );
        Ok(())
    }

    pub(super) fn enqueue_matmul(
        &self,
        key: GemmCacheKey,
        a_ptr: u64,
        b_ptr: u64,
        d_ptr: u64,
        lane: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let plan = self.plan_cache.get(&key).ok_or_else(|| {
            CudaError::cuda_driver(
                "CublasLtState::enqueue_matmul",
                "pre-resolved cuBLASLt heuristic plan",
                format!("missing cache entry for {key:?}"),
                "internal error: cuBLASLt plan was not pre-resolved prior to launch",
            )
        })?;
        let alpha: f32 = 1.0;
        let beta: f32 = plan.beta;
        let ws = &self.lane_workspaces[lane];
        let ws_ptr = if plan.workspace_bytes > 0 {
            ws.device_ptr() as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let ws_size = if plan.workspace_bytes > 0 {
            ws.size_bytes()
        } else {
            0
        };
        // Recall operand order for row-major `D = op(A) @ op(B)` -> col-major `D^T = op(B)^T @ op(A)^T`:
        // cuBLASLt operand A = `b_ptr`, operand B = `a_ptr`, operands C/D = `d_ptr`.
        // SAFETY: All device pointers are validated resident/profile buffers sized for `[m, n, k]`,
        // `ws` is exclusive to `lane`, and all descriptors in `plan` remain valid.
        let rc = unsafe {
            (self.lib.cublasLtMatmul)(
                self.handle,
                plan.matmul_desc,
                (&alpha as *const f32) as *const c_void,
                b_ptr as *const c_void,
                plan.layout_a,
                a_ptr as *const c_void,
                plan.layout_b,
                (&beta as *const f32) as *const c_void,
                d_ptr as *const c_void,
                plan.layout_d,
                d_ptr as *mut c_void,
                plan.layout_d,
                &plan.algo,
                ws_ptr,
                ws_size,
                stream.raw(),
            )
        };
        self.lib.check(rc, "cublasLtMatmul")
    }
}

impl Drop for CublasLtState {
    fn drop(&mut self) {
        self.plan_cache.clear();
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.handle` was created by `cublasLtCreate` and is destroyed once here.
            unsafe {
                let _ = (self.lib.cublasLtDestroy)(self.handle);
            }
        }
    }
}
