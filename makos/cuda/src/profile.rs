//! Lightweight execution profile (`LoadedProfile`), load-time `cuFuncGetParamInfo` ABI
//! verification, lazy `cuBLASLt` executor, multi-lane bucketed CUDA Graph capture, strict
//! `enqueue` / `synchronize` split, and zero-weight-copy `load_over` hot reload.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_int, c_uint, c_void};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use makos_step::{
    BufferKind, CallArg, DType, ExternOp, LaunchArg, LaunchDecl, LaunchTarget, OpDecl, OpParam,
    PackStruct, ParamKind, ProgramKind, ScalarExpr, StepGraph, TensorMapBase, TensorMapDecl,
    VerifiedStepGraph, WeightBind, WhenRange,
};

use crate::artifact::{
    check_device_sm_compatibility, decode_sha256_hex, extract_device_images,
    load_verified_artifact_bytes, scan_peer_sass_forbidden,
};
use crate::error::CudaError;
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use crate::resident::{ResidentResources, StatePoolCapacity, program_reads_weight};
use crate::sys::{
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_NONE, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T,
    CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_FOUND,
    CUDA_R_32F, CUfunction, CUgraph, CUgraphExec, CUlaunchAttribute, CUlaunchConfig, CUmodule,
    CUtensorMap, CublasLtLib, CudaContext, cublasLtHandle_t, cublasLtMatmulAlgo_t,
    cublasLtMatmulDesc_t, cublasLtMatmulHeuristicResult_t, cublasLtMatmulPreference_t,
    cublasLtMatrixLayout_t, dtype_to_cuda_data_type, dtype_to_tma_data_type, swizzle_to_tma,
};
use crate::tensors::{
    RankAssignment, Tensors, WeightStagingPool, load_weight_bind_to_device_with_staging,
};

/// Per-lane cuBLASLt workspace size (4 MiB per lane prevents cross-lane workspace races).
const CUBLASLT_WORKSPACE_BYTES_PER_LANE: usize = 4 * 1024 * 1024;
/// Default static shared-memory threshold requiring opt-in `cuFuncSetAttribute`.
const DEFAULT_SHARED_MEM_LIMIT: u32 = 48 * 1024;
/// Initial pre-allocated step-completion event slots (grows dynamically up to `MAX_STEP_EVENTS`).
const INITIAL_STEP_EVENTS: usize = 8;
/// Upper bound on simultaneously live `PendingStep` handles to catch leaked handles cleanly.
const MAX_STEP_EVENTS: usize = 256;
/// Initial pinned host staging slot size for zero-stall `Engine::stage_input*` uploads (64 KiB).
const INITIAL_INPUT_STAGING_BYTES: usize = 64 * 1024;

// ============================================================================
// Public Opaque Handles (Zero String Lookup on Hot Path)
// ============================================================================

/// Resolved flat program handle valid for the active [`LoadedProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramHandle {
    profile_gen: u64,
    index: usize,
}

/// Resolved flat buffer handle valid for the active [`LoadedProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferHandle {
    profile_gen: u64,
    index: usize,
}

/// Resolved flat dynamic-variable handle valid for the active [`LoadedProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct VarHandle {
    profile_gen: u64,
    index: usize,
}

/// In-flight GPU step handle returned by [`Engine::enqueue`] / [`Engine::enqueue_handles`]
/// and consumed by [`Engine::synchronize`].
///
/// Strictly enforces separation of GPU launch submission from host synchronization. Dropping a
/// `PendingStep` releases its event-slot reservation using pure host atomics (zero CUDA Driver
/// API calls, keeping monitoring/drop threads safe during ahead-of-time launch).
#[must_use = "PendingStep must be passed to Engine::synchronize"]
pub struct PendingStep {
    profile_gen: u64,
    event_slot: usize,
    in_use: Arc<AtomicBool>,
}

impl Drop for PendingStep {
    fn drop(&mut self) {
        self.in_use.store(false, Ordering::Release);
    }
}

/// Runtime options for [`Engine`].
#[derive(Clone, Debug, Default)]
pub struct EngineConfig {
    /// Directories searched for `.cubin` / `.nv_fatbin` artifacts (plus `blobs/<sha256>`).
    pub artifact_roots: Vec<PathBuf>,
    /// Multi-rank topology group assignments (defaults to single-GPU rank 0 of 1).
    pub ranks: RankAssignment,
    /// When `true`, disables CUDA Graph capture and executes every step eagerly.
    pub eager_mode: bool,
}

// ============================================================================
// Owned CUDA Module, GraphExec, and cuBLASLt State
// ============================================================================

struct LoadedModule {
    ctx: Arc<CudaContext>,
    /// One or more `CUmodule`s (raw `.cubin` yields 1; multi-TU `.nv_fatbin` may yield N).
    handles: Vec<CUmodule>,
    /// Raw device images retained only during compilation for optional peer SASS scan.
    raw_images: Vec<Vec<u8>>,
}

// SAFETY: `CUmodule` handles owned by `LoadedModule` belong to `self.ctx` (which is `Send + Sync`)
// and every CUDA Driver call on them (including `cuModuleUnload` in `Drop`) binds `self.ctx`.
unsafe impl Send for LoadedModule {}

impl Drop for LoadedModule {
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

struct CapturedGraph {
    ctx: Arc<CudaContext>,
    exec: CUgraphExec,
}

// SAFETY: `CUgraphExec` belongs to `self.ctx` (`Send + Sync`) and is exclusively owned by
// `CapturedGraph`; every launch and `cuGraphExecDestroy` binds `self.ctx`.
unsafe impl Send for CapturedGraph {}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        let _lifecycle = self.ctx.lock_context_lifecycle();
        if self.ctx.bind_current().is_ok() {
            // SAFETY: `self.exec` was created by `cuGraphInstantiateWithFlags` and destroyed once.
            unsafe {
                let _ = (self.ctx.driver().cuGraphExecDestroy)(self.exec);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GemmCacheKey {
    a_dtype: DType,
    b_dtype: DType,
    d_dtype: DType,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    m: u64,
    n: u64,
    k: u64,
}

struct CachedGemmPlan {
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

struct CublasLtState {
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
    fn new(ctx: Arc<CudaContext>, num_lanes: usize) -> Result<Self, CudaError> {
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
    fn ensure_plan(&mut self, key: GemmCacheKey) -> Result<(), CudaError> {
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

    fn enqueue_matmul(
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

// ============================================================================
// Flattened Compiled Execution IR (Zero String Lookups on Hot Path)
// ============================================================================

#[derive(Clone)]
enum CompiledScalarExpr {
    Const(u64),
    Var(usize),
    CeilDiv(Box<CompiledScalarExpr>, u64),
    Mul(Box<CompiledScalarExpr>, u64),
    Add(Box<CompiledScalarExpr>, u64),
    Clamp {
        expr: Box<CompiledScalarExpr>,
        start: u64,
        len: u64,
    },
}

impl CompiledScalarExpr {
    fn compile(
        expr: &ScalarExpr,
        var_indices: &BTreeMap<String, usize>,
    ) -> Result<Self, CudaError> {
        Ok(match expr {
            ScalarExpr::Const(v) => Self::Const(*v),
            ScalarExpr::Var(name) => {
                let &idx = var_indices.get(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("vars.{name}"),
                        "declared var",
                        name,
                        "unbound var during profile compilation",
                    )
                })?;
                Self::Var(idx)
            }
            ScalarExpr::CeilDiv(inner, d) => {
                Self::CeilDiv(Box::new(Self::compile(inner, var_indices)?), *d)
            }
            ScalarExpr::Mul(inner, f) => {
                Self::Mul(Box::new(Self::compile(inner, var_indices)?), *f)
            }
            ScalarExpr::Add(inner, o) => {
                Self::Add(Box::new(Self::compile(inner, var_indices)?), *o)
            }
            ScalarExpr::Clamp { expr, start, len } => Self::Clamp {
                expr: Box::new(Self::compile(expr, var_indices)?),
                start: *start,
                len: *len,
            },
        })
    }

    fn eval(&self, var_vals: &[u64]) -> u64 {
        match self {
            Self::Const(v) => *v,
            Self::Var(idx) => var_vals[*idx],
            Self::CeilDiv(inner, d) => inner.eval(var_vals).div_ceil(*d),
            Self::Mul(inner, f) => inner.eval(var_vals).saturating_mul(*f),
            Self::Add(inner, o) => inner.eval(var_vals).saturating_add(*o),
            Self::Clamp { expr, start, len } => {
                expr.eval(var_vals).saturating_sub(*start).min(*len)
            }
        }
    }
}

#[derive(Clone)]
struct CompiledWhen {
    var_idx: usize,
    min: u64,
    max: u64,
}

#[derive(Clone)]
enum BasePtrSource {
    /// Permanent fixed device address baked at compile time (Weight, State, Carry, Input, Output, Workspace, Scratch).
    Fixed(u64),
    /// Load-time temporary `Source` buffer resolved only during `ProgramKind::Derive`.
    DeriveSource(String),
}

#[derive(Clone)]
struct CompiledPackField {
    byte_offset: usize,
    width_bytes: usize,
    value: Box<CompiledArg>,
}

#[derive(Clone)]
enum CompiledArg {
    Pointer {
        base: BasePtrSource,
        call_offset: CompiledScalarExpr,
        launch_offset: CompiledScalarExpr,
    },
    Scalar {
        expr: CompiledScalarExpr,
        width_bytes: usize,
    },
    Pack {
        total_bytes: usize,
        fields: Vec<CompiledPackField>,
    },
    TensorMap(Box<CUtensorMap>),
}

#[derive(Clone)]
struct CompiledGemmArg {
    base: BasePtrSource,
    call_offset: CompiledScalarExpr,
    launch_offset: CompiledScalarExpr,
    dtype: DType,
}

#[derive(Clone, Copy)]
struct SendCuFunction(CUfunction);

// SAFETY: `CUfunction` handles remain valid on the owning `CudaContext` across OS threads for
// the lifetime of `LoadedProfile::_modules` (dropped strictly after graphs and streams).
unsafe impl Send for SendCuFunction {}

#[derive(Clone)]
enum CompiledLaunchKind {
    Kernel {
        func: SendCuFunction,
        grid: [CompiledScalarExpr; 3],
        block: [u32; 3],
        shared_mem: CompiledScalarExpr,
        cluster: Option<[u32; 3]>,
        pdl: bool,
        args: Vec<CompiledArg>,
    },
    CublasLtGemm {
        trans_a: bool,
        trans_b: bool,
        accumulate: bool,
        a: CompiledGemmArg,
        b: CompiledGemmArg,
        d: CompiledGemmArg,
        m: CompiledScalarExpr,
        n: CompiledScalarExpr,
        k: CompiledScalarExpr,
    },
}

#[derive(Clone)]
struct CompiledLaunch {
    when: Option<CompiledWhen>,
    kind: CompiledLaunchKind,
}

#[derive(Clone)]
struct CompiledCall {
    lane: usize,
    after: Vec<usize>,
    launches: Vec<CompiledLaunch>,
}

struct CompiledProgram {
    name: String,
    kind: ProgramKind,
    graph_capture: bool,
    /// For `ProgramKind::Once`, whether this program reads any resident `Weight` buffer.
    weight_dependent_once: bool,
    /// Indices of `StepGraph::vars` actually referenced by this program (for minimal Graph bucket keys).
    used_var_indices: Vec<usize>,
    /// Precomputed per-call flag indicating whether another lane depends on `calls[idx]` via `after`.
    cross_lane_dep_targets: Vec<bool>,
    calls: Vec<CompiledCall>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GraphKey {
    program_idx: usize,
    var_values: Vec<u64>,
}

struct ProfileBufferEntry {
    name: String,
    kind: BufferKind,
    buffer: DeviceBuffer,
}

struct InputStagingSlot {
    h2d_done: CudaEvent,
    buf: PinnedHostBuffer,
    cursor: usize,
    in_flight: bool,
}

struct InputStagingRing {
    slots: [InputStagingSlot; 2],
    active: usize,
}

impl InputStagingRing {
    fn new(ctx: Arc<CudaContext>, initial_bytes: usize) -> Result<Self, CudaError> {
        let cap = initial_bytes.max(INITIAL_INPUT_STAGING_BYTES);
        let s0 = InputStagingSlot {
            h2d_done: CudaEvent::new(Arc::clone(&ctx))?,
            buf: PinnedHostBuffer::alloc(Arc::clone(&ctx), cap)?,
            cursor: 0,
            in_flight: false,
        };
        let s1 = InputStagingSlot {
            h2d_done: CudaEvent::new(Arc::clone(&ctx))?,
            buf: PinnedHostBuffer::alloc(ctx, cap)?,
            cursor: 0,
            in_flight: false,
        };
        Ok(Self {
            slots: [s0, s1],
            active: 0,
        })
    }

    fn stage_copy(
        &mut self,
        ctx: &Arc<CudaContext>,
        dst_dev_ptr: u64,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src.is_empty() {
            return Ok(());
        }
        let len = src.len();
        let active = self.active;
        if self.slots[active].in_flight {
            self.slots[active].h2d_done.synchronize()?;
            self.slots[active].in_flight = false;
            self.slots[active].cursor = 0;
        }
        if self.slots[active].cursor.saturating_add(len) > self.slots[active].buf.size_bytes() {
            if self.slots[active].cursor > 0 {
                // Flush current slot asynchronously on `stream` and advance to the alternate slot.
                self.slots[active].h2d_done.record(stream)?;
                self.slots[active].in_flight = true;
                self.active ^= 1;
                let next = self.active;
                if self.slots[next].in_flight {
                    self.slots[next].h2d_done.synchronize()?;
                    self.slots[next].in_flight = false;
                }
                self.slots[next].cursor = 0;
            }
            let cur = self.active;
            if len > self.slots[cur].buf.size_bytes() {
                let new_cap = len.max(self.slots[cur].buf.size_bytes().saturating_mul(2));
                self.slots[cur].buf = PinnedHostBuffer::alloc(Arc::clone(ctx), new_cap)?;
            }
        }

        let cur = self.active;
        let offset = self.slots[cur].cursor;
        self.slots[cur].buf.as_mut_slice()[offset..offset + len].copy_from_slice(src);
        let pinned_ptr = self.slots[cur].buf.as_ptr();
        ctx.bind_current()?;
        // SAFETY: `pinned_ptr + offset` lies inside `self.slots[cur].buf` (pinned host memory
        // whose `h2d_done` event will be synchronized before reuse, and `LoadedProfile::drop`
        // synchronizes `stream` before `input_staging` drops); `dst_dev_ptr` is caller-validated
        // within a live `DeviceBuffer` of at least `len` bytes.
        let rc = unsafe {
            (ctx.driver().cuMemcpyHtoDAsync)(
                dst_dev_ptr,
                pinned_ptr.add(offset) as *const c_void,
                len,
                stream.raw(),
            )
        };
        ctx.driver()
            .check(rc, "cuMemcpyHtoDAsync(Engine::stage_input)")?;
        self.slots[cur].cursor = offset + len;
        Ok(())
    }

    fn seal_step_uploads(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        let cur = self.active;
        if self.slots[cur].cursor > 0 {
            self.slots[cur].h2d_done.record(stream)?;
            self.slots[cur].in_flight = true;
            self.active ^= 1;
        }
        Ok(())
    }
}

struct LoadedProfile {
    // Field drop order is critical for CUDA Driver API soundness:
    //   1. `Drop::drop` synchronizes every compute lane first;
    //   2. `graphs` (`cuGraphExecDestroy`) drops BEFORE `cublaslt`, `lanes`, buffers, and `_modules`;
    //   3. `cublaslt` and events drop before `lanes`;
    //   4. `input_staging`, `profile_buffers`, `_op_scratches` drop after streams are idle/destroyed;
    //   5. `_modules` (`cuModuleUnload`) drops strictly AFTER all graphs and streams are destroyed;
    //   6. `ctx` releases the retained primary context very last.
    graphs: BTreeMap<GraphKey, CapturedGraph>,
    cublaslt: Option<CublasLtState>,
    /// Dynamically growable pool of `(CudaEvent, in_use)` step completion events so >8 in-flight
    /// `PendingStep` handles never overwrite or alias one another.
    step_events: Vec<(CudaEvent, Arc<AtomicBool>)>,
    /// Fork/join events for CUDA Graph multi-lane capture and eager sync.
    join_events: Vec<CudaEvent>,
    fork_event: CudaEvent,
    /// Pre-allocated per-call completion events for cross-lane `after` dependencies.
    call_events: Vec<CudaEvent>,
    /// Lazily initialized double-buffered pinned host staging ring for zero-stall async input upload.
    input_staging: Option<InputStagingRing>,
    lanes: Vec<CudaStream>,
    /// Step-local Input / Output / InOut / Workspace buffers owned by this profile.
    profile_buffers: Vec<ProfileBufferEntry>,
    /// Op-private scratch allocations (keyed by `(op_name, scratch_name)`).
    _op_scratches: BTreeMap<(String, String), DeviceBuffer>,
    _modules: BTreeMap<[u8; 32], LoadedModule>,
    generation: u64,
    graph: StepGraph,
    var_names: Vec<String>,
    var_maxes: Vec<u64>,
    var_index_map: BTreeMap<String, usize>,
    buffer_index_map: BTreeMap<String, usize>,
    programs: Vec<CompiledProgram>,
    program_index_map: BTreeMap<String, usize>,
    ctx: Arc<CudaContext>,
}

impl Drop for LoadedProfile {
    fn drop(&mut self) {
        // Drain every compute lane BEFORE any `CUgraphExec`, `DeviceBuffer`, `PinnedHostBuffer`,
        // or `CUmodule` is destroyed so no running GPU kernel can observe freed memory or code.
        for lane in &self.lanes {
            let _ = lane.synchronize();
        }
    }
}

impl LoadedProfile {
    fn compile(
        generation: u64,
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        resident: &ResidentResources,
        artifact_roots: &[PathBuf],
    ) -> Result<Self, CudaError> {
        let graph = verified.graph();
        ctx.bind_current()?;

        // 1. Index vars deterministically.
        let mut var_names = Vec::with_capacity(graph.vars.len());
        let mut var_maxes = Vec::with_capacity(graph.vars.len());
        let mut var_index_map = BTreeMap::new();
        for (idx, (name, decl)) in graph.vars.iter().enumerate() {
            var_names.push(name.clone());
            var_maxes.push(decl.max);
            var_index_map.insert(name.clone(), idx);
        }

        // 2. Allocate profile-owned buffers (Input, Output, InOut, Workspace, Peer) at fixed addresses.
        let mut profile_buffers = Vec::new();
        let mut buffer_index_map = BTreeMap::new();
        let mut buffer_base_ptrs: BTreeMap<String, BasePtrSource> = BTreeMap::new();

        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            let size_usize = usize::try_from(max_bytes).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "size fitting in usize",
                    max_bytes.to_string(),
                    "buffer byte size exceeds usize",
                )
            })?;

            match &decl.kind {
                BufferKind::Weight { .. } => {
                    let w = resident.weight(name).ok_or_else(|| {
                        CudaError::verify(
                            format!("buffers.{name}"),
                            "present resident Weight buffer",
                            "missing",
                            "weight buffer missing from ResidentResources",
                        )
                    })?;
                    buffer_base_ptrs
                        .insert(name.clone(), BasePtrSource::Fixed(w.buffer.device_ptr()));
                }
                BufferKind::Carry => {
                    let c = resident.carry_buffer(name).ok_or_else(|| {
                        CudaError::verify(
                            format!("buffers.{name}"),
                            "present resident Carry buffer",
                            "missing",
                            "carry buffer missing from ResidentResources",
                        )
                    })?;
                    buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(c.device_ptr()));
                }
                BufferKind::Source { .. } => {
                    // Temporary Source buffers are allocated on demand during `Derive` and freed immediately.
                    buffer_base_ptrs
                        .insert(name.clone(), BasePtrSource::DeriveSource(name.clone()));
                }
                BufferKind::Input { .. }
                | BufferKind::Output { .. }
                | BufferKind::InOut
                | BufferKind::Workspace
                | BufferKind::Peer { .. } => {
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    let ptr = buf.device_ptr();
                    let idx = profile_buffers.len();
                    profile_buffers.push(ProfileBufferEntry {
                        name: name.clone(),
                        kind: decl.kind.clone(),
                        buffer: buf,
                    });
                    buffer_index_map.insert(name.clone(), idx);
                    buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(ptr));
                }
            }
        }

        // 3. Allocate op-private scratch buffers at fixed addresses.
        let mut op_scratches: BTreeMap<(String, String), DeviceBuffer> = BTreeMap::new();
        let mut scratch_ptrs: BTreeMap<(String, String), u64> = BTreeMap::new();
        for (op_name, op_decl) in &graph.ops {
            for (s_name, s_decl) in &op_decl.implementation.scratch {
                let max_bytes = s_decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.scratch.{s_name}"),
                        "evaluatable upper bound",
                        err.clone(),
                        err,
                    )
                })?;
                let size_usize = usize::try_from(max_bytes).map_err(|_| {
                    CudaError::verify(
                        format!("ops.{op_name}.scratch.{s_name}"),
                        "size fitting in usize",
                        max_bytes.to_string(),
                        "scratch byte size exceeds usize",
                    )
                })?;
                let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                let ptr = buf.device_ptr();
                op_scratches.insert((op_name.clone(), s_name.clone()), buf);
                scratch_ptrs.insert((op_name.clone(), s_name.clone()), ptr);
            }
        }

        // 4. Load & SHA-256-verify all declared kernel modules, checking SM compatibility.
        let (dev_major, dev_minor) = ctx.compute_capability();
        let mut modules_by_sha: BTreeMap<[u8; 32], LoadedModule> = BTreeMap::new();
        let mut module_name_to_sha: BTreeMap<String, [u8; 32]> = BTreeMap::new();

        for (mod_name, mod_decl) in &graph.modules {
            check_device_sm_compatibility(mod_name, &mod_decl.target_sm, dev_major, dev_minor)?;
            let digest =
                decode_sha256_hex(&mod_decl.sha256, &format!("modules.{mod_name}.sha256"))?;
            module_name_to_sha.insert(mod_name.clone(), digest);
            if modules_by_sha.contains_key(&digest) {
                continue;
            }
            let (_path, raw_bytes) =
                load_verified_artifact_bytes(mod_name, mod_decl, artifact_roots)?;
            let images = extract_device_images(mod_name, mod_decl, &raw_bytes)?;
            let handles = {
                let _lifecycle = ctx.lock_context_lifecycle();
                ctx.bind_current()?;
                let mut handles = Vec::with_capacity(images.len());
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
                        // Clean up already-loaded sub-modules on failure.
                        for &prev in &handles {
                            // SAFETY: Unload previously loaded sub-module handles on error.
                            unsafe {
                                let _ = (ctx.driver().cuModuleUnload)(prev);
                            }
                        }
                        return Err(CudaError::kernel_artifact(
                            format!("modules.{mod_name}"),
                            "loadable CUDA device binary for active GPU",
                            err.actual,
                            err.message,
                        ));
                    }
                    handles.push(cu_mod);
                }
                handles
            };
            modules_by_sha.insert(
                digest,
                LoadedModule {
                    ctx: Arc::clone(&ctx),
                    handles,
                    raw_images: images,
                },
            );
        }

        // Track which ops receive any `Peer` buffer (for mandatory SASS multicast scan).
        let mut peer_ops: BTreeSet<String> = BTreeSet::new();
        for prog in graph.programs.values() {
            for call in &prog.calls {
                for arg in call.args.values() {
                    if let CallArg::Buffer { name, .. } = arg
                        && matches!(
                            graph.buffers.get(name).map(|b| &b.kind),
                            Some(BufferKind::Peer { .. })
                        )
                    {
                        peer_ops.insert(call.op.clone());
                    }
                }
            }
        }

        // 5. Resolve functions & perform exhaustive `cuFuncGetParamInfo` ABI verification for every op launch.
        let mut resolved_funcs: BTreeMap<(String, usize), SendCuFunction> = BTreeMap::new();
        let mut needs_cublaslt = false;
        let mut scanned_peer_kernels: BTreeSet<([u8; 32], usize, String)> = BTreeSet::new();
        let mut func_max_smem: BTreeMap<usize, (CUfunction, u32, String)> = BTreeMap::new();

        for (op_name, op_decl) in &graph.ops {
            let param_map: BTreeMap<&str, &OpParam> = op_decl
                .params
                .iter()
                .map(|p| (p.name.as_str(), p))
                .collect();
            let op_touches_peer = peer_ops.contains(op_name);

            for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                match &launch.target {
                    LaunchTarget::Kernel { module, entry } => {
                        if (launch.cluster.is_some() || launch.pdl)
                            && ctx.driver().cuLaunchKernelEx.is_none()
                        {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}]"),
                                "CUDA Driver exporting cuLaunchKernelEx",
                                "unavailable",
                                "cluster/PDL launches require cuLaunchKernelEx",
                            ));
                        }
                        if launch.cluster.is_some() && dev_major < 9 {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}].cluster"),
                                "GPU compute capability >= sm_90",
                                ctx.sm_tag(),
                                "thread-block clusters require sm_90 or newer",
                            ));
                        }
                        if launch.pdl && dev_major < 9 {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}].pdl"),
                                "GPU compute capability >= sm_90",
                                ctx.sm_tag(),
                                "programmatic dependent launch (PDL) requires sm_90 or newer",
                            ));
                        }

                        let sha = module_name_to_sha[module];
                        let loaded_mod = &modules_by_sha[&sha];
                        let expected_layout =
                            expected_kernel_param_layout(op_name, l_idx, launch, &param_map)?;
                        let (func, matched_img_idx) = resolve_and_verify_kernel_abi(
                            &ctx,
                            module,
                            entry,
                            loaded_mod,
                            &expected_layout,
                        )?;

                        if op_touches_peer
                            && scanned_peer_kernels.insert((sha, matched_img_idx, entry.clone()))
                        {
                            scan_peer_sass_forbidden(
                                module,
                                entry,
                                &loaded_mod.raw_images[matched_img_idx],
                            )?;
                        }

                        // Record the maximum required dynamic shared memory per distinct `CUfunction`
                        // so multiple launches targeting the same kernel never lower its opt-in cap.
                        let max_smem = launch.shared_mem.max_bound(&graph.vars).map_err(|err| {
                            CudaError::verify(
                                format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                "evaluatable dynamic shared memory upper bound",
                                err.clone(),
                                err,
                            )
                        })?;
                        if max_smem > u64::from(DEFAULT_SHARED_MEM_LIMIT) {
                            let max_smem_u32 = u32::try_from(max_smem).map_err(|_| {
                                CudaError::verify(
                                    format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                    "shared_mem fitting in u32",
                                    max_smem.to_string(),
                                    "dynamic shared memory exceeds u32",
                                )
                            })?;
                            if max_smem_u32 > ctx.max_optin_shared_mem() {
                                return Err(CudaError::cuda_driver(
                                    format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                    format!(
                                        "<= {} bytes on {}",
                                        ctx.max_optin_shared_mem(),
                                        ctx.sm_tag()
                                    ),
                                    format!("{max_smem_u32} bytes"),
                                    "requested dynamic shared memory exceeds device opt-in limit",
                                ));
                            }
                            let func_key = func as usize;
                            func_max_smem
                                .entry(func_key)
                                .and_modify(|(_, existing_max, _)| {
                                    *existing_max = (*existing_max).max(max_smem_u32);
                                })
                                .or_insert((func, max_smem_u32, format!("{module}::{entry}")));
                        }

                        resolved_funcs.insert((op_name.clone(), l_idx), SendCuFunction(func));
                    }
                    LaunchTarget::Extern(ExternOp::CublasLtGemm { .. }) => {
                        needs_cublaslt = true;
                    }
                    LaunchTarget::Extern(other) => {
                        return Err(CudaError::caller_api(
                            format!("ops.{op_name}.launches[{l_idx}].target"),
                            "single-GPU LaunchTarget::Kernel or ExternOp::CublasLtGemm",
                            format!("{other:?}"),
                            "multi-GPU collective extern ops require peer/NCCL initialization",
                        ));
                    }
                }
            }
        }

        // Apply the aggregated global maximum dynamic shared memory opt-in once per `CUfunction`.
        if !func_max_smem.is_empty() {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            for (func, max_smem_u32, label) in func_max_smem.into_values() {
                // SAFETY: `func` is a valid resolved `CUfunction` on the current context.
                let rc = unsafe {
                    (ctx.driver().cuFuncSetAttribute)(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        max_smem_u32 as c_int,
                    )
                };
                ctx.driver().check(
                    rc,
                    &format!("cuFuncSetAttribute({label}, MAX_DYNAMIC_SHARED_SIZE)"),
                )?;
            }
        }

        // 6. Compile all programs into flat zero-lookup call tables and encode TMA TensorMaps.
        let mut programs = Vec::with_capacity(graph.programs.len());
        let mut program_index_map = BTreeMap::new();
        let mut max_lane_seen = 0usize;
        let mut max_calls_in_any_prog = 0usize;

        for (prog_idx, (prog_name, prog_decl)) in graph.programs.iter().enumerate() {
            program_index_map.insert(prog_name.clone(), prog_idx);
            let mut compiled_calls = Vec::with_capacity(prog_decl.calls.len());
            let mut used_var_set: BTreeSet<usize> = BTreeSet::new();
            max_calls_in_any_prog = max_calls_in_any_prog.max(prog_decl.calls.len());

            for call in &prog_decl.calls {
                let lane = call.lane as usize;
                max_lane_seen = max_lane_seen.max(lane);

                let op_decl = &graph.ops[&call.op];
                let param_map: BTreeMap<&str, &OpParam> = op_decl
                    .params
                    .iter()
                    .map(|p| (p.name.as_str(), p))
                    .collect();
                let mut compiled_launches =
                    Vec::with_capacity(op_decl.implementation.launches.len());

                for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                    let compiled_when = match &launch.when {
                        Some(WhenRange { var, min, max }) => {
                            let &v_idx = var_index_map.get(var).ok_or_else(|| {
                                CudaError::verify(
                                    format!("when.{var}"),
                                    "declared var",
                                    var,
                                    "missing var in when predicate",
                                )
                            })?;
                            used_var_set.insert(v_idx);
                            Some(CompiledWhen {
                                var_idx: v_idx,
                                min: *min,
                                max: *max,
                            })
                        }
                        None => None,
                    };

                    let kind = match &launch.target {
                        LaunchTarget::Kernel { .. } => {
                            let func = resolved_funcs[&(call.op.clone(), l_idx)];
                            let grid = [
                                compile_expr_track(
                                    &launch.grid[0],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                                compile_expr_track(
                                    &launch.grid[1],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                                compile_expr_track(
                                    &launch.grid[2],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                            ];
                            let shared_mem = compile_expr_track(
                                &launch.shared_mem,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let mut compiled_args = Vec::with_capacity(launch.args.len());
                            for arg in &launch.args {
                                compiled_args.push(compile_launch_arg(
                                    &ctx,
                                    &call.op,
                                    &param_map,
                                    &call.args,
                                    arg,
                                    &buffer_base_ptrs,
                                    resident,
                                    &scratch_ptrs,
                                    &var_index_map,
                                    &mut used_var_set,
                                )?);
                            }
                            CompiledLaunchKind::Kernel {
                                func,
                                grid,
                                block: launch.block,
                                shared_mem,
                                cluster: launch.cluster,
                                pdl: launch.pdl,
                                args: compiled_args,
                            }
                        }
                        LaunchTarget::Extern(ExternOp::CublasLtGemm {
                            trans_a,
                            trans_b,
                            accumulate,
                        }) => {
                            let a = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[0],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let b = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[1],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let d = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[2],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let m = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[3],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let n = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[4],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let k = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[5],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            CompiledLaunchKind::CublasLtGemm {
                                trans_a: *trans_a,
                                trans_b: *trans_b,
                                accumulate: *accumulate,
                                a,
                                b,
                                d,
                                m,
                                n,
                                k,
                            }
                        }
                        LaunchTarget::Extern(_) => unreachable!(),
                    };

                    compiled_launches.push(CompiledLaunch {
                        when: compiled_when,
                        kind,
                    });
                }

                compiled_calls.push(CompiledCall {
                    lane,
                    after: call.after.clone(),
                    launches: compiled_launches,
                });
            }

            let graph_capture = matches!(
                prog_decl.kind,
                ProgramKind::Step {
                    graph_capture: true,
                    ..
                }
            );
            let mut cross_lane_dep_targets = vec![false; compiled_calls.len()];
            for call in &compiled_calls {
                for &dep_idx in &call.after {
                    if compiled_calls[dep_idx].lane != call.lane {
                        cross_lane_dep_targets[dep_idx] = true;
                    }
                }
            }
            let weight_dependent_once = matches!(prog_decl.kind, ProgramKind::Once)
                && program_reads_weight(graph, prog_name);
            programs.push(CompiledProgram {
                name: prog_name.clone(),
                kind: prog_decl.kind.clone(),
                graph_capture,
                weight_dependent_once,
                used_var_indices: used_var_set.into_iter().collect(),
                cross_lane_dep_targets,
                calls: compiled_calls,
            });
        }

        // 7. Create per-lane streams, synchronization events, and optional cuBLASLt state.
        let num_lanes = max_lane_seen + 1;
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut join_events = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            lanes.push(CudaStream::new(Arc::clone(&ctx))?);
            join_events.push(CudaEvent::new(Arc::clone(&ctx))?);
        }
        let mut call_events = Vec::with_capacity(max_calls_in_any_prog);
        for _ in 0..max_calls_in_any_prog {
            call_events.push(CudaEvent::new(Arc::clone(&ctx))?);
        }
        let fork_event = CudaEvent::new(Arc::clone(&ctx))?;
        let mut step_events = Vec::with_capacity(INITIAL_STEP_EVENTS);
        for _ in 0..INITIAL_STEP_EVENTS {
            step_events.push((
                CudaEvent::new(Arc::clone(&ctx))?,
                Arc::new(AtomicBool::new(false)),
            ));
        }

        let cublaslt = if needs_cublaslt {
            Some(CublasLtState::new(Arc::clone(&ctx), num_lanes)?)
        } else {
            None
        };

        Ok(Self {
            graphs: BTreeMap::new(),
            cublaslt,
            step_events,
            join_events,
            fork_event,
            call_events,
            input_staging: None,
            lanes,
            profile_buffers,
            _op_scratches: op_scratches,
            _modules: modules_by_sha,
            generation,
            graph: graph.clone(),
            var_names,
            var_maxes,
            var_index_map,
            buffer_index_map,
            programs,
            program_index_map,
            ctx,
        })
    }

    fn pre_resolve_gemms_for_program(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
    ) -> Result<(), CudaError> {
        let len = self.programs[prog_idx].calls.len();
        self.pre_resolve_gemms_for_range(prog_idx, var_vals, 0..len)
    }

    fn pre_resolve_gemms_for_range(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        let Some(ref mut blas) = self.cublaslt else {
            return Ok(());
        };
        let prog = &self.programs[prog_idx];
        for call in &prog.calls[call_range] {
            for launch in &call.launches {
                if let Some(ref w) = launch.when {
                    let v = var_vals[w.var_idx];
                    if v < w.min || v > w.max {
                        continue;
                    }
                }
                if let CompiledLaunchKind::CublasLtGemm {
                    trans_a,
                    trans_b,
                    accumulate,
                    a,
                    b,
                    d,
                    m,
                    n,
                    k,
                } = &launch.kind
                {
                    let key = GemmCacheKey {
                        a_dtype: a.dtype,
                        b_dtype: b.dtype,
                        d_dtype: d.dtype,
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                        accumulate: *accumulate,
                        m: m.eval(var_vals),
                        n: n.eval(var_vals),
                        k: k.eval(var_vals),
                    };
                    blas.ensure_plan(key)?;
                }
            }
        }
        Ok(())
    }

    /// Emits all calls of `prog_idx` onto `self.lanes`, respecting multi-lane fork/after/join.
    fn emit_program_calls(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        let len = self.programs[prog_idx].calls.len();
        self.emit_program_call_range(prog_idx, var_vals, derive_sources, 0..len)
    }

    /// Emits calls in `call_range` of `prog_idx` onto `self.lanes`, respecting multi-lane
    /// fork/after/join semantics within the emitted sub-range.
    fn emit_program_call_range(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        if call_range.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        let prog = &self.programs[prog_idx];
        let range_start = call_range.start;
        let range_end = call_range.end;

        let mut secondary_lanes: BTreeSet<usize> = BTreeSet::new();
        for call in &prog.calls[range_start..range_end] {
            if call.lane != 0 {
                secondary_lanes.insert(call.lane);
            }
        }

        // Multi-lane fork: pull secondary lanes into lane 0's execution (and Graph capture!).
        let mut forked_lanes: Vec<usize> = Vec::with_capacity(secondary_lanes.len());
        if !secondary_lanes.is_empty() {
            self.fork_event.record(&self.lanes[0])?;
            for lane in secondary_lanes {
                if let Err(err) = self.lanes[lane].wait_event(&self.fork_event) {
                    // Rejoin any secondary lanes already pulled into stream capture before returning.
                    for &fl in &forked_lanes {
                        let _ = self.join_events[fl].record(&self.lanes[fl]);
                        let _ = self.lanes[0].wait_event(&self.join_events[fl]);
                    }
                    return Err(err);
                }
                forked_lanes.push(lane);
            }
        }

        let calls_res: Result<(), CudaError> = (|| {
            for call_idx in range_start..range_end {
                let call = &prog.calls[call_idx];
                let stream = &self.lanes[call.lane];
                for &dep_idx in &call.after {
                    if dep_idx >= range_start && prog.calls[dep_idx].lane != call.lane {
                        stream.wait_event(&self.call_events[dep_idx])?;
                    }
                }

                self.emit_call_launches(
                    &prog.name,
                    call_idx,
                    call,
                    call.lane,
                    stream,
                    var_vals,
                    derive_sources,
                )?;

                if prog.cross_lane_dep_targets[call_idx] {
                    self.call_events[call_idx].record(stream)?;
                }
            }
            Ok(())
        })();

        // Multi-lane join: unconditionally bring every forked secondary lane back onto lane 0
        // (even if a call failed mid-capture!) so `cuStreamEndCapture(lanes[0])` cleanly ends
        // capture on every participating stream without leaving secondary streams invalidated.
        let mut join_res = Ok(());
        for &lane in &forked_lanes {
            if let Err(err) = self.join_events[lane].record(&self.lanes[lane]) {
                if join_res.is_ok() {
                    join_res = Err(err);
                }
            } else if let Err(err) = self.lanes[0].wait_event(&self.join_events[lane])
                && join_res.is_ok()
            {
                join_res = Err(err);
            }
        }

        calls_res?;
        join_res
    }

    /// Emits all active launches of a single compiled call onto `stream`.
    #[allow(clippy::too_many_arguments)]
    fn emit_call_launches(
        &self,
        prog_name: &str,
        call_idx: usize,
        call: &CompiledCall,
        lane_idx: usize,
        stream: &CudaStream,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        let driver = self.ctx.driver();
        for launch in &call.launches {
            if let Some(ref w) = launch.when {
                let v = var_vals[w.var_idx];
                if v < w.min || v > w.max {
                    continue;
                }
            }

            match &launch.kind {
                CompiledLaunchKind::Kernel {
                    func,
                    grid,
                    block,
                    shared_mem,
                    cluster,
                    pdl,
                    args,
                } => {
                    let gx_u64 = grid[0].eval(var_vals);
                    let gy_u64 = grid[1].eval(var_vals);
                    let gz_u64 = grid[2].eval(var_vals);
                    let smem_u64 = shared_mem.eval(var_vals);
                    let gx = c_uint::try_from(gx_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[0]"),
                            "u32 grid dim",
                            gx_u64.to_string(),
                            "runtime grid X dimension exceeds u32",
                        )
                    })?;
                    let gy = c_uint::try_from(gy_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[1]"),
                            "u32 grid dim",
                            gy_u64.to_string(),
                            "runtime grid Y dimension exceeds u32",
                        )
                    })?;
                    let gz = c_uint::try_from(gz_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[2]"),
                            "u32 grid dim",
                            gz_u64.to_string(),
                            "runtime grid Z dimension exceeds u32",
                        )
                    })?;
                    let smem = c_uint::try_from(smem_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].shared_mem"),
                            "u32 shared memory bytes",
                            smem_u64.to_string(),
                            "runtime dynamic shared memory exceeds u32",
                        )
                    })?;
                    if smem > DEFAULT_SHARED_MEM_LIMIT && smem > self.ctx.max_optin_shared_mem() {
                        return Err(CudaError::cuda_driver(
                            format!("programs.{prog_name}.calls[{call_idx}].shared_mem"),
                            format!(
                                "<= {} bytes on {}",
                                self.ctx.max_optin_shared_mem(),
                                self.ctx.sm_tag()
                            ),
                            format!("{smem} bytes"),
                            "runtime dynamic shared memory exceeds device opt-in limit",
                        ));
                    }
                    if gx == 0 || gy == 0 || gz == 0 {
                        return Err(CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid"),
                            "all grid dims >= 1",
                            format!("[{gx}, {gy}, {gz}]"),
                            "runtime launch grid evaluated to 0",
                        ));
                    }

                    let mut arg_storage = ArgStorage::build(args, var_vals, derive_sources)?;
                    let mut ptrs = arg_storage.kernel_param_ptrs();

                    if cluster.is_some() || *pdl {
                        let Some(launch_ex) = driver.cuLaunchKernelEx else {
                            return Err(CudaError::cuda_driver(
                                "cuLaunchKernelEx",
                                "driver exporting cuLaunchKernelEx",
                                "unavailable",
                                "cuLaunchKernelEx missing",
                            ));
                        };
                        let mut attrs: Vec<CUlaunchAttribute> = Vec::with_capacity(2);
                        if let Some(cdims) = *cluster {
                            attrs.push(CUlaunchAttribute::cluster_dim(cdims));
                        }
                        if *pdl {
                            attrs.push(CUlaunchAttribute::programmatic_stream_serialization(true));
                        }
                        let cfg = CUlaunchConfig {
                            gridDimX: gx,
                            gridDimY: gy,
                            gridDimZ: gz,
                            blockDimX: block[0],
                            blockDimY: block[1],
                            blockDimZ: block[2],
                            sharedMemBytes: smem,
                            hStream: stream.raw(),
                            attrs: attrs.as_mut_ptr(),
                            numAttrs: attrs.len() as c_uint,
                        };
                        // SAFETY: `func` was verified against `args` via `cuFuncGetParamInfo`,
                        // `ptrs` points into `arg_storage` which outlives `cuLaunchKernelEx`,
                        // and `cfg.attrs` points to valid `attrs` on the stack.
                        let rc = unsafe {
                            launch_ex(&cfg, func.0, ptrs.as_mut_ptr(), std::ptr::null_mut())
                        };
                        driver.check(
                            rc,
                            &format!("cuLaunchKernelEx(programs.{prog_name}.calls[{call_idx}])"),
                        )?;
                    } else {
                        // SAFETY: `func` was verified against `args` via `cuFuncGetParamInfo`,
                        // `ptrs` points into `arg_storage` which outlives `cuLaunchKernel`,
                        // and `stream` is live on `self.ctx`.
                        let rc = unsafe {
                            (driver.cuLaunchKernel)(
                                func.0,
                                gx,
                                gy,
                                gz,
                                block[0],
                                block[1],
                                block[2],
                                smem,
                                stream.raw(),
                                ptrs.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        };
                        driver.check(
                            rc,
                            &format!("cuLaunchKernel(programs.{prog_name}.calls[{call_idx}])"),
                        )?;
                    }
                }
                CompiledLaunchKind::CublasLtGemm {
                    trans_a,
                    trans_b,
                    accumulate,
                    a,
                    b,
                    d,
                    m,
                    n,
                    k,
                } => {
                    let blas = self.cublaslt.as_ref().ok_or_else(|| {
                        CudaError::cuda_driver(
                            "CublasLtState",
                            "initialized cuBLASLt state",
                            "None",
                            "cuBLASLt state missing for CublasLtGemm launch",
                        )
                    })?;
                    let a_ptr = resolve_base_ptr(&a.base, derive_sources)?
                        + a.call_offset.eval(var_vals)
                        + a.launch_offset.eval(var_vals);
                    let b_ptr = resolve_base_ptr(&b.base, derive_sources)?
                        + b.call_offset.eval(var_vals)
                        + b.launch_offset.eval(var_vals);
                    let d_ptr = resolve_base_ptr(&d.base, derive_sources)?
                        + d.call_offset.eval(var_vals)
                        + d.launch_offset.eval(var_vals);
                    let key = GemmCacheKey {
                        a_dtype: a.dtype,
                        b_dtype: b.dtype,
                        d_dtype: d.dtype,
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                        accumulate: *accumulate,
                        m: m.eval(var_vals),
                        n: n.eval(var_vals),
                        k: k.eval(var_vals),
                    };
                    blas.enqueue_matmul(key, a_ptr, b_ptr, d_ptr, lane_idx, stream)?;
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Runtime Kernel Argument Materialization Buffer
// ============================================================================

#[repr(C, align(128))]
struct AlignedSlot([u8; 128]);

/// 128-byte-aligned byte storage for `LaunchArg::Pack` structs so embedded 8-byte pointers and
/// 64/128-byte-aligned `CUtensorMap` fields always satisfy CUDA kernel parameter alignment.
struct AlignedPackBuf {
    slots: Vec<AlignedSlot>,
    total_bytes: usize,
}

impl AlignedPackBuf {
    fn new(total_bytes: usize) -> Self {
        let num_slots = total_bytes.max(1).div_ceil(128);
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(AlignedSlot([0u8; 128]));
        }
        Self { slots, total_bytes }
    }

    fn write_at(&mut self, byte_offset: usize, src: &[u8]) -> Result<(), CudaError> {
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::verify(
                "pack.field",
                "in-bounds offset",
                "overflow",
                "pack offset overflow",
            )
        })?;
        if end > self.total_bytes {
            return Err(CudaError::verify(
                "pack.field",
                format!("<= {} bytes", self.total_bytes),
                format!("{byte_offset}..{end}"),
                "packed field write exceeds PackStruct total_bytes",
            ));
        }
        let mut dst_pos = byte_offset;
        let mut src_pos = 0usize;
        while src_pos < src.len() {
            let slot_idx = dst_pos / 128;
            let in_slot = dst_pos % 128;
            let take = (src.len() - src_pos).min(128 - in_slot);
            self.slots[slot_idx].0[in_slot..in_slot + take]
                .copy_from_slice(&src[src_pos..src_pos + take]);
            dst_pos += take;
            src_pos += take;
        }
        Ok(())
    }

    fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.slots.as_mut_ptr() as *mut c_void
    }
}

enum ArgValue {
    U64(u64),
    U32(u32),
    U16(u16),
    U8(u8),
    Packed(AlignedPackBuf),
    TensorMap(Box<AlignedSlot>),
}

struct ArgStorage {
    values: Vec<ArgValue>,
}

impl ArgStorage {
    fn build(
        args: &[CompiledArg],
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<Self, CudaError> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                CompiledArg::Pointer {
                    base,
                    call_offset,
                    launch_offset,
                } => {
                    let ptr = resolve_base_ptr(base, derive_sources)?
                        .wrapping_add(call_offset.eval(var_vals))
                        .wrapping_add(launch_offset.eval(var_vals));
                    values.push(ArgValue::U64(ptr));
                }
                CompiledArg::Scalar { expr, width_bytes } => {
                    let val = expr.eval(var_vals);
                    match *width_bytes {
                        1 => values.push(ArgValue::U8(val as u8)),
                        2 => values.push(ArgValue::U16(val as u16)),
                        4 => values.push(ArgValue::U32(val as u32)),
                        8 => values.push(ArgValue::U64(val)),
                        other => {
                            return Err(CudaError::verify(
                                "kernel_arg.scalar",
                                "width in {1, 2, 4, 8}",
                                other.to_string(),
                                "unsupported scalar argument width",
                            ));
                        }
                    }
                }
                CompiledArg::Pack {
                    total_bytes,
                    fields,
                } => {
                    let mut buf = AlignedPackBuf::new(*total_bytes);
                    for field in fields {
                        write_packed_field(
                            &mut buf,
                            field.byte_offset,
                            field.width_bytes,
                            &field.value,
                            var_vals,
                            derive_sources,
                        )?;
                    }
                    values.push(ArgValue::Packed(buf));
                }
                CompiledArg::TensorMap(tm) => {
                    let mut raw = [0u8; 128];
                    for (i, &word) in tm.opaque.iter().enumerate() {
                        raw[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
                    }
                    values.push(ArgValue::TensorMap(Box::new(AlignedSlot(raw))));
                }
            }
        }
        Ok(Self { values })
    }

    fn kernel_param_ptrs(&mut self) -> Vec<*mut c_void> {
        self.values
            .iter_mut()
            .map(|v| match v {
                ArgValue::U64(x) => (x as *mut u64) as *mut c_void,
                ArgValue::U32(x) => (x as *mut u32) as *mut c_void,
                ArgValue::U16(x) => (x as *mut u16) as *mut c_void,
                ArgValue::U8(x) => (x as *mut u8) as *mut c_void,
                ArgValue::Packed(buf) => buf.as_mut_void_ptr(),
                ArgValue::TensorMap(slot) => slot.0.as_mut_ptr() as *mut c_void,
            })
            .collect()
    }
}

fn write_packed_field(
    dst: &mut AlignedPackBuf,
    byte_offset: usize,
    width_bytes: usize,
    arg: &CompiledArg,
    var_vals: &[u64],
    derive_sources: &BTreeMap<String, u64>,
) -> Result<(), CudaError> {
    match arg {
        CompiledArg::Pointer {
            base,
            call_offset,
            launch_offset,
        } => {
            if width_bytes != 8 {
                return Err(CudaError::verify(
                    "pack.pointer",
                    "8 bytes",
                    width_bytes.to_string(),
                    "packed pointer field width mismatch",
                ));
            }
            let ptr = resolve_base_ptr(base, derive_sources)?
                .wrapping_add(call_offset.eval(var_vals))
                .wrapping_add(launch_offset.eval(var_vals));
            dst.write_at(byte_offset, &ptr.to_le_bytes())?;
        }
        CompiledArg::Scalar {
            expr,
            width_bytes: scalar_width,
        } => {
            if width_bytes != *scalar_width {
                return Err(CudaError::verify(
                    "pack.scalar",
                    format!("{scalar_width} bytes"),
                    width_bytes.to_string(),
                    "packed scalar field width mismatch",
                ));
            }
            let val = expr.eval(var_vals);
            match *scalar_width {
                1 => dst.write_at(byte_offset, &[val as u8])?,
                2 => dst.write_at(byte_offset, &(val as u16).to_le_bytes())?,
                4 => dst.write_at(byte_offset, &(val as u32).to_le_bytes())?,
                8 => dst.write_at(byte_offset, &val.to_le_bytes())?,
                other => {
                    return Err(CudaError::verify(
                        "pack.scalar",
                        "width in {1, 2, 4, 8}",
                        other.to_string(),
                        "unsupported packed scalar width",
                    ));
                }
            }
        }
        CompiledArg::TensorMap(tm) => {
            if width_bytes != 128 {
                return Err(CudaError::verify(
                    "pack.tensormap",
                    "128 bytes",
                    width_bytes.to_string(),
                    "packed TensorMap field width mismatch",
                ));
            }
            let mut raw = [0u8; 128];
            for (i, &word) in tm.opaque.iter().enumerate() {
                raw[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            dst.write_at(byte_offset, &raw)?;
        }
        CompiledArg::Pack { .. } => {
            return Err(CudaError::verify(
                "pack.nested",
                "flat packed field",
                "nested Pack",
                "nested PackStruct is unsupported",
            ));
        }
    }
    Ok(())
}

fn resolve_base_ptr(
    src: &BasePtrSource,
    derive_sources: &BTreeMap<String, u64>,
) -> Result<u64, CudaError> {
    match src {
        BasePtrSource::Fixed(ptr) => Ok(*ptr),
        BasePtrSource::DeriveSource(name) => derive_sources.get(name).copied().ok_or_else(|| {
            CudaError::caller_api(
                format!("buffers.{name}"),
                "active Source buffer during Derive",
                "unmounted",
                "load-time Source buffer is only live during Derive execution",
            )
        }),
    }
}

// ============================================================================
// Public `Engine`: Owns `ResidentResources` + Hot-Swappable `LoadedProfile`
// ============================================================================

type DeriveSourceMap = BTreeMap<String, DeriveSourceSpec>;
type DeriveLivenessMap = BTreeMap<String, BTreeMap<String, (usize, usize)>>;

struct DeriveSourceSpec {
    bind: WeightBind,
    dtype: DType,
    size_bytes: usize,
}

/// Single-GPU CUDA execution engine separating long-lived [`ResidentResources`] (weights +
/// permanent fixed-address VMM state pools) from hot-swappable [`LoadedProfile`] (modules +
/// compiled launch tables + bucketed CUDA Graphs).
pub struct Engine {
    // Field drop order is critical: `profile` (syncing compute lanes, destroying graphs, streams,
    // and unloading modules) MUST drop strictly BEFORE `resident` (which unmaps VMM state pools
    // and frees resident weights).
    profile: LoadedProfile,
    resident: Arc<ResidentResources>,
    derive_sources: DeriveSourceMap,
    derive_liveness: DeriveLivenessMap,
    eager_mode: bool,
    next_generation: u64,
    /// Cumulative number of temporary `Source` buffers freed after `Derive` calls.
    freed_derive_sources: usize,
    /// Peak simultaneously live temporary `Source` buffer bytes during `Derive`.
    peak_live_derive_source_bytes: usize,
}

impl Engine {
    /// Loads a [`VerifiedStepGraph`] onto `ctx`:
    /// 1. Allocates permanent VMM state pools and streams bound weights via `Tensors`;
    /// 2. Verifies `.cubin`/`.nv_fatbin` SHA-256 digests, SM compatibility, and `cuFuncGetParamInfo` ABIs;
    /// 3. Executes all `ProgramKind::Derive` programs with per-call `Source` liveness (allocating
    ///    each `Source` on first use and freeing it immediately after its last consuming call);
    /// 4. Executes all `ProgramKind::Once` initialization programs.
    pub fn load(
        ctx: Arc<CudaContext>,
        verified: VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        config: EngineConfig,
    ) -> Result<Self, CudaError> {
        let effective_ranks = config.ranks.for_topology(&verified.graph().topology)?;
        let resident = Arc::new(ResidentResources::allocate_and_load_bound_weights(
            Arc::clone(&ctx),
            &verified,
            state_caps,
            tensors,
            &effective_ranks,
        )?);
        let mut profile = LoadedProfile::compile(
            1,
            Arc::clone(&ctx),
            &verified,
            &resident,
            &config.artifact_roots,
        )?;

        let graph = verified.graph();
        let (derive_sources, derive_liveness) = extract_derive_metadata(graph)?;
        let zero_vars = vec![0u64; profile.var_names.len()];

        let (freed_derive_sources, peak_live_derive_source_bytes) = run_derive_programs(
            &ctx,
            &resident,
            &mut profile,
            &derive_sources,
            &derive_liveness,
            tensors,
            &effective_ranks,
            &zero_vars,
        )?;

        // Execute load-time `Once` initialization programs.
        let empty_sources = BTreeMap::new();
        for prog_idx in 0..profile.programs.len() {
            if !matches!(profile.programs[prog_idx].kind, ProgramKind::Once) {
                continue;
            }
            profile.pre_resolve_gemms_for_program(prog_idx, &zero_vars)?;
            profile.emit_program_calls(prog_idx, &zero_vars, &empty_sources)?;
            profile.lanes[0].synchronize()?;
        }

        Ok(Self {
            profile,
            resident,
            derive_sources,
            derive_liveness,
            eager_mode: config.eager_mode,
            next_generation: 2,
            freed_derive_sources,
            peak_live_derive_source_bytes,
        })
    }

    /// Hot-reloads a new [`VerifiedStepGraph`] at a step boundary while reusing 100% of
    /// [`ResidentResources`] (identical weight device addresses, zero disk reads, preserved VMM
    /// state pool contents).
    ///
    /// Atomic on failure: if `new_verified` fails compatibility, SHA-256, SM, or ABI checks,
    /// the previously active profile remains completely intact.
    pub fn load_over(
        &mut self,
        new_verified: VerifiedStepGraph,
        artifact_roots: &[PathBuf],
    ) -> Result<(), CudaError> {
        self.resident.verify_load_over_compatible(&new_verified)?;
        let new_gen = self.next_generation;
        let new_profile = LoadedProfile::compile(
            new_gen,
            Arc::clone(self.resident.context()),
            &new_verified,
            &self.resident,
            artifact_roots,
        )?;
        // Synchronize EVERY active compute lane before dropping the previous profile so no
        // secondary lane can still reference unloaded modules or freed scratch buffers.
        for lane in &self.profile.lanes {
            lane.synchronize()?;
        }
        self.profile = new_profile;
        self.next_generation = new_gen.saturating_add(1);
        Ok(())
    }

    /// Overwrites all bound resident weights in place from `tensors` AND re-executes all
    /// load-time `ProgramKind::Derive` programs plus any weight-dependent `ProgramKind::Once`
    /// programs (recomputing derived weights/tables in place at identical permanent device
    /// addresses without invalidating captured CUDA Graphs).
    pub fn refresh_weights_in_place(
        &mut self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let effective_ranks = ranks.for_topology(self.resident.topology())?;
        for lane in &self.profile.lanes {
            lane.synchronize()?;
        }
        self.resident
            .refresh_bound_weights_internal(tensors, &effective_ranks)?;
        let zero_vars = vec![0u64; self.profile.var_names.len()];
        if self.resident.has_derive_programs() {
            let ctx = Arc::clone(self.resident.context());
            let (freed, peak) = run_derive_programs(
                &ctx,
                &self.resident,
                &mut self.profile,
                &self.derive_sources,
                &self.derive_liveness,
                tensors,
                &effective_ranks,
                &zero_vars,
            )?;
            self.freed_derive_sources = self.freed_derive_sources.saturating_add(freed);
            self.peak_live_derive_source_bytes = self.peak_live_derive_source_bytes.max(peak);
        }
        if self.resident.has_weight_dependent_once() {
            let empty_sources = BTreeMap::new();
            for prog_idx in 0..self.profile.programs.len() {
                if !self.profile.programs[prog_idx].weight_dependent_once {
                    continue;
                }
                self.profile
                    .pre_resolve_gemms_for_program(prog_idx, &zero_vars)?;
                self.profile
                    .emit_program_calls(prog_idx, &zero_vars, &empty_sources)?;
                self.profile.lanes[0].synchronize()?;
            }
        }
        Ok(())
    }

    /// Borrows the long-lived [`ResidentResources`] (weights, VMM state pools, VeriCache transfers).
    pub fn resident(&self) -> &ResidentResources {
        &self.resident
    }

    /// Borrows the verified [`StepGraph`] metadata for the currently loaded profile.
    pub fn active_graph(&self) -> &StepGraph {
        &self.profile.graph
    }

    /// Clones a shared `Arc<ResidentResources>` handle so callers can overlap dedicated
    /// transfer-stream operations (`CopyPlan`, `VeriCache` sessions) with concurrent
    /// compute steps on `Engine`.
    pub fn resident_arc(&self) -> Arc<ResidentResources> {
        Arc::clone(&self.resident)
    }

    /// Synchronizes the primary compute stream (`lane 0`) at coarse-grained turn, archive,
    /// or verification boundaries. Hot-path step execution must continue using the split
    /// [`Engine::enqueue`] / [`Engine::synchronize`] contract.
    pub fn synchronize_compute(&self) -> Result<(), CudaError> {
        self.profile.lanes[0].synchronize()
    }

    /// Returns the raw `CUstream` handle (cast to `usize`) of the primary compute stream (`lane 0`)
    /// for registration via [`crate::ResidentCacheSession::register_engine_compute_stream`].
    pub(crate) fn primary_compute_stream_raw(&self) -> usize {
        self.profile.lanes[0].raw() as usize
    }

    /// Executes a [`makos_pool::CopyPlan`] asynchronously on the dedicated transfer stream with a
    /// non-blocking bidirectional CUDA event fence against `lane 0` (zero host stream sync).
    pub fn apply_copy_plan_async(&self, plan: &makos_pool::CopyPlan) -> Result<(), CudaError> {
        self.resident
            .apply_copy_plan_async(plan, &self.profile.lanes[0])
    }

    /// Number of temporary `Source` buffers freed immediately after `Derive` at load time.
    pub fn freed_derive_source_count(&self) -> usize {
        self.freed_derive_sources
    }

    /// Peak simultaneously live temporary `Source` buffer bytes during load-time `Derive`.
    pub fn peak_live_derive_source_bytes(&self) -> usize {
        self.peak_live_derive_source_bytes
    }

    /// Toggles eager execution mode (`true` bypasses CUDA Graph capture/replay).
    pub fn set_eager_mode(&mut self, eager: bool) {
        self.eager_mode = eager;
    }

    /// Returns whether eager mode is currently enabled.
    pub fn is_eager_mode(&self) -> bool {
        self.eager_mode
    }

    /// Number of captured CUDA Graph shape buckets currently cached in the active profile.
    pub fn captured_graph_count(&self) -> usize {
        self.profile.graphs.len()
    }

    /// Resolves a `Step` program name to a flat [`ProgramHandle`] (call once after load / `load_over`).
    pub fn program_handle(&self, name: &str) -> Result<ProgramHandle, CudaError> {
        let &index = self.profile.program_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("program_handle({name})"),
                "declared Step program name",
                name,
                "program not found in active profile",
            )
        })?;
        if !matches!(self.profile.programs[index].kind, ProgramKind::Step { .. }) {
            return Err(CudaError::caller_api(
                format!("program_handle({name})"),
                "ProgramKind::Step",
                format!("{:?}", self.profile.programs[index].kind),
                "only Step programs can be enqueued at runtime",
            ));
        }
        Ok(ProgramHandle {
            profile_gen: self.profile.generation,
            index,
        })
    }

    /// Resolves a profile-owned Input/Output/InOut buffer name to a flat [`BufferHandle`].
    pub fn buffer_handle(&self, name: &str) -> Result<BufferHandle, CudaError> {
        let &index = self.profile.buffer_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("buffer_handle({name})"),
                "declared Input/Output/InOut buffer name",
                name,
                "buffer not found in active profile",
            )
        })?;
        Ok(BufferHandle {
            profile_gen: self.profile.generation,
            index,
        })
    }

    /// Resolves a declared dynamic variable name to a flat [`VarHandle`] for zero-string-lookup
    /// hot-path submission via [`Engine::enqueue_handles`].
    pub fn var_handle(&self, name: &str) -> Result<VarHandle, CudaError> {
        let &index = self.profile.var_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("var_handle({name})"),
                "declared StepGraph var name",
                name,
                "variable not found in active profile",
            )
        })?;
        Ok(VarHandle {
            profile_gen: self.profile.generation,
            index,
        })
    }

    /// Asynchronously uploads host input bytes into an `Input` or `InOut` buffer by flat
    /// [`BufferHandle`] via the profile's double-buffered pinned host staging ring, strictly
    /// stream-ordered ahead of the next [`Engine::enqueue`] with **zero host-GPU stream sync**.
    pub fn stage_input_handle(
        &mut self,
        handle: BufferHandle,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "stage_input_handle")?;
        if !matches!(entry.kind, BufferKind::Input { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Input or InOut",
                format!("{:?}", entry.kind),
                "cannot stage host input to non-input buffer",
            ));
        }
        let dst_cap = entry.buffer.size_bytes();
        let dst_ptr = entry.buffer.device_ptr();
        if bytes.len() > dst_cap {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                format!("<= {dst_cap} bytes"),
                format!("{} bytes", bytes.len()),
                "staged host-to-device input exceeds device buffer capacity",
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let ctx = Arc::clone(&self.profile.ctx);
        if self.profile.input_staging.is_none() {
            self.profile.input_staging =
                Some(InputStagingRing::new(Arc::clone(&ctx), bytes.len())?);
        }
        let stream = &self.profile.lanes[0];
        if let Some(ref mut ring) = self.profile.input_staging {
            ring.stage_copy(&ctx, dst_ptr, bytes, stream)?;
        }
        Ok(())
    }

    /// Asynchronously uploads host input bytes into an `Input` or `InOut` buffer by name with
    /// zero host-GPU stream synchronization.
    pub fn stage_input(&mut self, name: &str, bytes: &[u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.stage_input_handle(handle, bytes)
    }

    /// Synchronously uploads host input bytes into an `Input` or `InOut` buffer by flat
    /// [`BufferHandle`], ordered on `lanes[0]`. Prefer [`Engine::stage_input_handle`] on the
    /// hot path to avoid per-buffer host synchronization stalls.
    pub fn write_input_handle(&self, handle: BufferHandle, bytes: &[u8]) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "write_input_handle")?;
        if !matches!(entry.kind, BufferKind::Input { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Input or InOut",
                format!("{:?}", entry.kind),
                "cannot write host input to non-input buffer",
            ));
        }
        entry
            .buffer
            .copy_from_host_on_stream(0, bytes, &self.profile.lanes[0])
    }

    /// Copies host input bytes into an `Input` or `InOut` buffer by name.
    pub fn write_input(&self, name: &str, bytes: &[u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.write_input_handle(handle, bytes)
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by flat [`BufferHandle`],
    /// strictly ordered on the compute stream (`lanes[0]`).
    pub fn read_output_handle(
        &self,
        handle: BufferHandle,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "read_output_handle")?;
        if !matches!(entry.kind, BufferKind::Output { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Output or InOut",
                format!("{:?}", entry.kind),
                "cannot read host output from non-output buffer",
            ));
        }
        entry
            .buffer
            .copy_to_host_on_stream(0, dst, &self.profile.lanes[0])
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by name.
    pub fn read_output(&self, name: &str, dst: &mut [u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.read_output_handle(handle, dst)
    }

    /// Enqueues a single GPU step asynchronously using pre-resolved flat [`VarHandle`]s with
    /// zero string lookups on the hot path.
    pub fn enqueue_handles(
        &mut self,
        program: ProgramHandle,
        vars: &[(VarHandle, u64)],
    ) -> Result<PendingStep, CudaError> {
        if program.profile_gen != self.profile.generation {
            return Err(CudaError::caller_api(
                "Engine::enqueue_handles",
                format!(
                    "ProgramHandle from active profile gen {}",
                    self.profile.generation
                ),
                format!("stale handle from gen {}", program.profile_gen),
                "stale ProgramHandle used after load_over",
            ));
        }
        let var_vals = self.validate_and_pack_var_handles(program.index, vars)?;
        self.enqueue_packed_vars(program.index, &var_vals)
    }

    /// Enqueues a single GPU step asynchronously without blocking the host thread.
    ///
    /// Returns a [`PendingStep`] that must be waited via [`Engine::synchronize`] before reading
    /// step outputs. This strict split guarantees multi-GPU callers can enqueue every rank
    /// before synchronizing any rank.
    pub fn enqueue(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
    ) -> Result<PendingStep, CudaError> {
        if program.profile_gen != self.profile.generation {
            return Err(CudaError::caller_api(
                "Engine::enqueue",
                format!(
                    "ProgramHandle from active profile gen {}",
                    self.profile.generation
                ),
                format!("stale handle from gen {}", program.profile_gen),
                "stale ProgramHandle used after load_over",
            ));
        }
        let var_vals = self.validate_and_pack_vars(program.index, vars)?;
        self.enqueue_packed_vars(program.index, &var_vals)
    }

    fn enqueue_packed_vars(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
    ) -> Result<PendingStep, CudaError> {
        // Reserve a step-completion event slot BEFORE sealing staged inputs or launching any GPU
        // work so hitting `MAX_STEP_EVENTS` rejects cleanly without mutating GPU state.
        let (event_slot, in_use) = self.acquire_step_event_slot()?;

        let launch_res: Result<(), CudaError> = (|| {
            let prog_graph_capture = self.profile.programs[prog_idx].graph_capture;
            let use_graph = !self.eager_mode && prog_graph_capture;

            self.profile
                .pre_resolve_gemms_for_program(prog_idx, var_vals)?;

            // Seal any asynchronously staged inputs on `lanes[0]` BEFORE kernel/graph launch so the
            // staging slot's completion event fires as soon as H2D DMA finishes (never waiting on compute).
            if let Some(ref mut ring) = self.profile.input_staging {
                ring.seal_step_uploads(&self.profile.lanes[0])?;
            }

            let empty_sources = BTreeMap::new();
            if use_graph {
                let bucket_vars: Vec<u64> = self.profile.programs[prog_idx]
                    .used_var_indices
                    .iter()
                    .map(|&idx| var_vals[idx])
                    .collect();
                let key = GraphKey {
                    program_idx: prog_idx,
                    var_values: bucket_vars,
                };

                if !self.profile.graphs.contains_key(&key) {
                    let captured = self.capture_graph_bucket(prog_idx, var_vals, &empty_sources)?;
                    self.profile.graphs.insert(key.clone(), captured);
                }

                let exec = self.profile.graphs[&key].exec;
                self.profile.ctx.bind_current()?;
                // SAFETY: `exec` is a valid instantiated `CUgraphExec` owned by `self.profile.graphs`
                // and `self.profile.lanes[0]` is a live stream on `self.profile.ctx`.
                let rc = unsafe {
                    (self.profile.ctx.driver().cuGraphLaunch)(exec, self.profile.lanes[0].raw())
                };
                self.profile.ctx.driver().check(rc, "cuGraphLaunch")?;
            } else {
                self.profile
                    .emit_program_calls(prog_idx, var_vals, &empty_sources)?;
            }

            self.profile.step_events[event_slot]
                .0
                .record(&self.profile.lanes[0])
        })();

        if let Err(err) = launch_res {
            in_use.store(false, Ordering::Release);
            return Err(err);
        }

        Ok(PendingStep {
            profile_gen: self.profile.generation,
            event_slot,
            in_use,
        })
    }

    fn acquire_step_event_slot(&mut self) -> Result<(usize, Arc<AtomicBool>), CudaError> {
        for (idx, (_, flag)) in self.profile.step_events.iter().enumerate() {
            if flag
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((idx, Arc::clone(flag)));
            }
        }
        if self.profile.step_events.len() >= MAX_STEP_EVENTS {
            return Err(CudaError::caller_api(
                "Engine::enqueue",
                format!("< {MAX_STEP_EVENTS} simultaneously live PendingStep handles"),
                self.profile.step_events.len().to_string(),
                "too many unsynchronized PendingStep handles in flight",
            ));
        }
        let ev = CudaEvent::new(Arc::clone(&self.profile.ctx))?;
        let flag = Arc::new(AtomicBool::new(true));
        let idx = self.profile.step_events.len();
        self.profile.step_events.push((ev, Arc::clone(&flag)));
        Ok((idx, flag))
    }

    /// Waits for a previously enqueued [`PendingStep`] to complete on the GPU.
    pub fn synchronize(&self, pending: PendingStep) -> Result<(), CudaError> {
        if pending.profile_gen != self.profile.generation {
            return Err(CudaError::caller_api(
                "Engine::synchronize",
                format!(
                    "PendingStep from active profile gen {}",
                    self.profile.generation
                ),
                format!("stale handle from gen {}", pending.profile_gen),
                "stale PendingStep used after load_over",
            ));
        }
        self.profile.step_events[pending.event_slot].0.synchronize()
    }

    /// Executes a contiguous call sub-range `call_range` (`start..end`) of `program` eagerly
    /// and synchronizes all compute lanes before returning (used by Span differential replay
    /// and intermediate layer tensor inspection).
    pub fn run_call_range_eager(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        if program.profile_gen != self.profile.generation {
            return Err(CudaError::caller_api(
                "Engine::run_call_range_eager",
                format!(
                    "ProgramHandle from active profile gen {}",
                    self.profile.generation
                ),
                format!("stale handle from gen {}", program.profile_gen),
                "stale ProgramHandle used after load_over",
            ));
        }
        let total_calls = self.profile.programs[program.index].calls.len();
        if call_range.start > call_range.end || call_range.end > total_calls {
            return Err(CudaError::caller_api(
                "Engine::run_call_range_eager.call_range",
                format!("0 <= start <= end <= {total_calls}"),
                format!("{}..{}", call_range.start, call_range.end),
                "call range out of bounds for Step program",
            ));
        }
        let var_vals = self.validate_and_pack_vars(program.index, vars)?;
        if call_range.is_empty() {
            return Ok(());
        }
        self.profile
            .pre_resolve_gemms_for_range(program.index, &var_vals, call_range.clone())?;
        if let Some(ref mut ring) = self.profile.input_staging {
            ring.seal_step_uploads(&self.profile.lanes[0])?;
        }
        let empty_sources = BTreeMap::new();
        self.profile.emit_program_call_range(
            program.index,
            &var_vals,
            &empty_sources,
            call_range,
        )?;
        self.profile.lanes[0].synchronize()
    }

    /// Returns allocated device capacity in bytes for a mutable profile buffer (`Input`, `Output`,
    /// `InOut`, `Workspace`) or resident `Carry` buffer.
    pub fn buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError> {
        if let Some(&idx) = self.profile.buffer_index_map.get(name) {
            return Ok(self.profile.profile_buffers[idx].buffer.size_bytes());
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return Ok(carry.size_bytes());
        }
        Err(CudaError::caller_api(
            format!("buffer_size_bytes({name})"),
            "declared mutable buffer (Input/Output/InOut/Workspace/Carry)",
            name,
            "buffer not found in active profile or resident carry set",
        ))
    }

    /// Debug readback of any profile buffer (`Input`/`Output`/`InOut`/`Workspace`) or resident
    /// `Carry`/`Weight` buffer at `[byte_offset..byte_offset + dst.len())`, ordered on `lanes[0]`.
    pub fn read_buffer_debug(
        &self,
        name: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        if let Some(&idx) = self.profile.buffer_index_map.get(name) {
            let entry = &self.profile.profile_buffers[idx];
            if matches!(entry.kind, BufferKind::Peer { .. }) {
                return Err(CudaError::caller_api(
                    format!("buffers.{name}"),
                    "non-Peer readable buffer",
                    format!("{:?}", entry.kind),
                    "cannot debug-read Peer table buffer",
                ));
            }
            return entry
                .buffer
                .copy_to_host_on_stream(byte_offset, dst, &self.profile.lanes[0]);
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return carry.copy_to_host_on_stream(byte_offset, dst, &self.profile.lanes[0]);
        }
        if let Some(weight) = self.resident.weight(name) {
            return weight
                .buffer
                .copy_to_host_on_stream(byte_offset, dst, &self.profile.lanes[0]);
        }
        Err(CudaError::caller_api(
            format!("read_buffer_debug({name})"),
            "declared Input/Output/InOut/Workspace/Carry/Weight buffer",
            name,
            "buffer not found in active profile or resident set",
        ))
    }

    /// Debug write to any mutable profile buffer (`Input`/`Output`/`InOut`/`Workspace`) or
    /// resident `Carry` buffer at `[byte_offset..byte_offset + src.len())`, ordered on `lanes[0]`.
    /// Rejects writes to read-only `Weight` or `Peer` buffers.
    pub fn write_buffer_debug(
        &self,
        name: &str,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        if let Some(&idx) = self.profile.buffer_index_map.get(name) {
            let entry = &self.profile.profile_buffers[idx];
            if matches!(entry.kind, BufferKind::Peer { .. }) {
                return Err(CudaError::caller_api(
                    format!("buffers.{name}"),
                    "mutable Input/Output/InOut/Workspace/Carry buffer",
                    format!("{:?}", entry.kind),
                    "cannot debug-write read-only Peer buffer",
                ));
            }
            return entry
                .buffer
                .copy_from_host_on_stream(byte_offset, src, &self.profile.lanes[0]);
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return carry.copy_from_host_on_stream(byte_offset, src, &self.profile.lanes[0]);
        }
        if self.resident.weight(name).is_some() {
            return Err(CudaError::caller_api(
                format!("buffers.{name}"),
                "mutable Input/Output/InOut/Workspace/Carry buffer",
                "BufferKind::Weight",
                "cannot debug-write immutable resident Weight buffer",
            ));
        }
        Err(CudaError::caller_api(
            format!("write_buffer_debug({name})"),
            "declared Input/Output/InOut/Workspace/Carry buffer",
            name,
            "buffer not found in active profile or resident carry set",
        ))
    }

    /// Zero-fills all `Workspace` and `Output` buffers in the active profile on `lanes[0]` and
    /// synchronizes so differential replay trials start from clean device memory.
    pub fn zero_workspaces(&self) -> Result<(), CudaError> {
        for entry in &self.profile.profile_buffers {
            if matches!(
                entry.kind,
                BufferKind::Workspace | BufferKind::Output { .. }
            ) {
                entry.buffer.zero_on_stream(&self.profile.lanes[0])?;
            }
        }
        self.profile.lanes[0].synchronize()
    }

    fn capture_graph_bucket(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<CapturedGraph, CudaError> {
        let ctx = &self.profile.ctx;
        let driver = ctx.driver();
        let stream0 = &self.profile.lanes[0];
        let (emit_res, end_rc, graph) = {
            // Hold the exclusive per-device capture guard across `cuStreamBeginCapture` ..
            // `cuStreamEndCapture` so concurrent threads sharing this GPU's primary context
            // cannot run `cuModuleUnload` / `cuMemFree` / VMM teardown / `cublasLtDestroy`
            // and invalidate the stream capture (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`).
            let _capture_guard = ctx.lock_graph_capture();
            ctx.bind_current()?;

            // SAFETY: Beginning thread-local stream capture on `stream0` (non-blocking stream).
            let rc = unsafe {
                (driver.cuStreamBeginCapture)(stream0.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            };
            driver.check(rc, "cuStreamBeginCapture")?;

            let emit_res = self
                .profile
                .emit_program_calls(prog_idx, var_vals, derive_sources);
            let mut graph: CUgraph = std::ptr::null_mut();
            // SAFETY: Always end stream capture even if `emit_program_calls` failed so the stream
            // never remains stuck in capturing state.
            let end_rc = unsafe { (driver.cuStreamEndCapture)(stream0.raw(), &mut graph) };
            (emit_res, end_rc, graph)
        };

        let _lifecycle = ctx.lock_context_lifecycle();
        if let Err(err) = emit_res {
            if !graph.is_null() {
                // SAFETY: Release any partial `CUgraph` returned by `cuStreamEndCapture` on error.
                unsafe {
                    let _ = (driver.cuGraphDestroy)(graph);
                }
            }
            return Err(err);
        }
        if let Err(err) = driver.check(end_rc, "cuStreamEndCapture") {
            if !graph.is_null() {
                // SAFETY: Release `CUgraph` handle if driver populated it alongside error status.
                unsafe {
                    let _ = (driver.cuGraphDestroy)(graph);
                }
            }
            return Err(err);
        }

        let mut exec: CUgraphExec = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured `CUgraph` returned by `cuStreamEndCapture`.
        let inst_rc = unsafe { (driver.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        // SAFETY: Destroy temporary `CUgraph` template regardless of instantiation result.
        unsafe {
            let _ = (driver.cuGraphDestroy)(graph);
        }
        driver.check(inst_rc, "cuGraphInstantiateWithFlags")?;

        Ok(CapturedGraph {
            ctx: Arc::clone(ctx),
            exec,
        })
    }

    fn validate_and_pack_var_handles(
        &self,
        prog_idx: usize,
        vars: &[(VarHandle, u64)],
    ) -> Result<Vec<u64>, CudaError> {
        let n = self.profile.var_names.len();
        let mut out = vec![0u64; n];
        let mut provided = vec![false; n];
        for &(handle, val) in vars {
            if handle.profile_gen != self.profile.generation {
                return Err(CudaError::caller_api(
                    "Engine::enqueue_handles",
                    format!(
                        "VarHandle from active profile gen {}",
                        self.profile.generation
                    ),
                    format!("stale handle from gen {}", handle.profile_gen),
                    "stale VarHandle used after load_over",
                ));
            }
            if handle.index >= n {
                return Err(CudaError::caller_api(
                    "Engine::enqueue_handles",
                    format!("var index < {n}"),
                    handle.index.to_string(),
                    "invalid VarHandle index",
                ));
            }
            let max = self.profile.var_maxes[handle.index];
            if val == 0 || val > max {
                let name = &self.profile.var_names[handle.index];
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[handle.index] = val;
            provided[handle.index] = true;
        }
        for &idx in &self.profile.programs[prog_idx].used_var_indices {
            if !provided[idx] {
                let name = &self.profile.var_names[idx];
                let max = self.profile.var_maxes[idx];
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("value in 1..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue_handles",
                ));
            }
        }
        Ok(out)
    }

    fn validate_and_pack_vars(
        &self,
        prog_idx: usize,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<u64>, CudaError> {
        let mut out = vec![0u64; self.profile.var_names.len()];
        let required = &self.profile.programs[prog_idx].used_var_indices;
        for &idx in required {
            let name = &self.profile.var_names[idx];
            let max = self.profile.var_maxes[idx];
            let &val = vars.get(name).ok_or_else(|| {
                CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("value in 1..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue",
                )
            })?;
            if val == 0 || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        // Validate every supplied var name and bound (reject typos instead of silently ignoring).
        for (name, &val) in vars {
            let Some(&idx) = self.profile.var_index_map.get(name) else {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    "declared StepGraph var name",
                    name,
                    "undeclared runtime var supplied to Engine::enqueue",
                ));
            };
            let max = self.profile.var_maxes[idx];
            if val == 0 || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        Ok(out)
    }

    fn resolve_buffer_entry(
        &self,
        handle: BufferHandle,
        op: &str,
    ) -> Result<&ProfileBufferEntry, CudaError> {
        if handle.profile_gen != self.profile.generation {
            return Err(CudaError::caller_api(
                op,
                format!(
                    "BufferHandle from active profile gen {}",
                    self.profile.generation
                ),
                format!("stale handle from gen {}", handle.profile_gen),
                "stale BufferHandle used after load_over",
            ));
        }
        self.profile
            .profile_buffers
            .get(handle.index)
            .ok_or_else(|| {
                CudaError::caller_api(
                    op,
                    format!("buffer index < {}", self.profile.profile_buffers.len()),
                    handle.index.to_string(),
                    "invalid BufferHandle index",
                )
            })
    }
}

// ============================================================================
// Load-Time ABI Inspection (`cuFuncGetParamInfo`) & Compilation Helpers
// ============================================================================

struct ExpectedParamSpec {
    size_bytes: usize,
    require_align: usize,
}

fn expected_kernel_param_layout(
    op_name: &str,
    launch_idx: usize,
    launch: &LaunchDecl,
    param_map: &BTreeMap<&str, &OpParam>,
) -> Result<Vec<ExpectedParamSpec>, CudaError> {
    let mut specs = Vec::with_capacity(launch.args.len());
    for (arg_idx, arg) in launch.args.iter().enumerate() {
        let spec = match arg {
            LaunchArg::Param { name, .. } => {
                let param = param_map.get(name.as_str()).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "declared op param",
                        name,
                        "unknown op param",
                    )
                })?;
                match param.kind {
                    ParamKind::Buffer { .. } | ParamKind::State => ExpectedParamSpec {
                        size_bytes: 8,
                        require_align: 8,
                    },
                    ParamKind::Scalar { dtype } => {
                        let w = dtype.scalar_bytes().ok_or_else(|| {
                            CudaError::verify(
                                format!("ops.{op_name}.params.{name}"),
                                "byte-addressable scalar dtype",
                                format!("{dtype:?}"),
                                "invalid scalar width",
                            )
                        })? as usize;
                        ExpectedParamSpec {
                            size_bytes: w,
                            require_align: w,
                        }
                    }
                }
            }
            LaunchArg::Scratch { .. } => ExpectedParamSpec {
                size_bytes: 8,
                require_align: 8,
            },
            LaunchArg::Scalar { dtype, .. } => {
                let w = dtype.scalar_bytes().ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "byte-addressable scalar dtype",
                        format!("{dtype:?}"),
                        "invalid scalar width",
                    )
                })? as usize;
                ExpectedParamSpec {
                    size_bytes: w,
                    require_align: w,
                }
            }
            LaunchArg::Pack(pack) => ExpectedParamSpec {
                size_bytes: pack.total_bytes as usize,
                require_align: required_pack_align(op_name, launch_idx, arg_idx, pack, param_map)?,
            },
            LaunchArg::TensorMap(_) => ExpectedParamSpec {
                size_bytes: 128,
                require_align: 64,
            },
        };
        specs.push(spec);
    }
    Ok(specs)
}

fn query_func_param_info(
    ctx: &CudaContext,
    func: CUfunction,
    subject: &str,
) -> Result<Vec<(usize, usize)>, CudaError> {
    let driver = ctx.driver();
    let mut params = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut offset: usize = 0;
        let mut size: usize = 0;
        // SAFETY: `func` is a valid resolved `CUfunction` and `offset`/`size` are valid stack out-ptrs.
        let rc = unsafe { (driver.cuFuncGetParamInfo)(func, idx, &mut offset, &mut size) };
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

/// Known constant-bank-0 base offset (`EIATTR_PARAM_CBANK`) for kernel parameters on NVIDIA SMs.
///
/// `cuFuncGetParamInfo` reports each parameter's offset relative to this cbank base, while
/// `ptxas` aligns over-aligned parameters (such as 128-byte-aligned `CUtensorMap`) against the
/// absolute cbank address `cbank_base + param_offset`. For example, on Hopper (`sm_90`),
/// `cbank_base == 0x210`, so a leading `CUtensorMap` resides at `param_offset == 0x70`
/// (`0x210 + 0x70 == 0x280`, 128-byte aligned).
fn known_param_cbank_base(dev_major: u32) -> Option<usize> {
    match dev_major {
        7 | 8 => Some(0x160),
        9 => Some(0x210),
        10 | 12 => Some(0x380),
        _ => None,
    }
}

fn check_param_abi_match(
    subject: &str,
    expected: &[ExpectedParamSpec],
    actual: &[(usize, usize)],
    dev_major: u32,
) -> Result<(), CudaError> {
    if actual.len() != expected.len() {
        return Err(CudaError::kernel_artifact(
            format!("{subject}.params"),
            format!("{} parameters", expected.len()),
            format!("{} parameters", actual.len()),
            "kernel parameter count mismatch detected by cuFuncGetParamInfo",
        ));
    }
    let cbank_base = known_param_cbank_base(dev_major);
    for (idx, (exp, &(act_off, act_size))) in expected.iter().zip(actual.iter()).enumerate() {
        if act_size != exp.size_bytes {
            return Err(CudaError::kernel_artifact(
                format!("{subject}.param[{idx}]"),
                format!("{} bytes", exp.size_bytes),
                format!("{act_size} bytes (offset {act_off})"),
                "kernel parameter byte width mismatch detected by cuFuncGetParamInfo",
            ));
        }
        if exp.require_align > 1 {
            match cbank_base {
                Some(base) => {
                    let cbank_off = base.saturating_add(act_off);
                    if !cbank_off.is_multiple_of(exp.require_align) {
                        return Err(CudaError::kernel_artifact(
                            format!("{subject}.param[{idx}].offset"),
                            format!(
                                "cbank address (0x{base:x} + offset) aligned to {} bytes",
                                exp.require_align
                            ),
                            format!("offset 0x{act_off:x} (cbank 0x{cbank_off:x})"),
                            "kernel parameter alignment mismatch detected by cuFuncGetParamInfo",
                        ));
                    }
                }
                None => {
                    // Parameter cbank bases on every NVIDIA SM are at least 16-byte aligned;
                    // for unknown future SM generations, verify alignment up to 16 bytes so
                    // over-aligned descriptors never trigger false-positive rejections.
                    let guaranteed_align = exp.require_align.min(16);
                    if !act_off.is_multiple_of(guaranteed_align) {
                        return Err(CudaError::kernel_artifact(
                            format!("{subject}.param[{idx}].offset"),
                            format!("aligned to {guaranteed_align} bytes"),
                            format!("offset 0x{act_off:x}"),
                            "kernel parameter alignment mismatch detected by cuFuncGetParamInfo",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolves `entry` across all loaded sub-modules of `loaded_mod` (supporting multi-TU `.nv_fatbin`
/// libraries and disambiguating identically named specialized kernels by exact parameter layout).
fn resolve_and_verify_kernel_abi(
    ctx: &CudaContext,
    module_name: &str,
    entry: &str,
    loaded_mod: &LoadedModule,
    expected: &[ExpectedParamSpec],
) -> Result<(CUfunction, usize), CudaError> {
    let subject = format!("modules.{module_name}::{entry}");
    let c_entry = CString::new(entry).map_err(|_| {
        CudaError::kernel_artifact(
            &subject,
            "valid NUL-free C kernel symbol",
            entry,
            "kernel entry symbol contains interior NUL byte",
        )
    })?;

    let mut last_abi_err: Option<CudaError> = None;
    let mut found_any = false;

    for (img_idx, &cu_mod) in loaded_mod.handles.iter().enumerate() {
        let mut func: CUfunction = std::ptr::null_mut();
        let rc = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            // SAFETY: `cu_mod` is a valid loaded `CUmodule` and `c_entry` is a valid C string.
            unsafe { (ctx.driver().cuModuleGetFunction)(&mut func, cu_mod, c_entry.as_ptr()) }
        };
        if rc == CUDA_ERROR_NOT_FOUND {
            continue;
        }
        ctx.driver()
            .check(rc, &format!("cuModuleGetFunction({subject})"))?;
        found_any = true;

        let actual = query_func_param_info(ctx, func, &subject)?;
        let (dev_major, _) = ctx.compute_capability();
        match check_param_abi_match(&subject, expected, &actual, dev_major) {
            Ok(()) => return Ok((func, img_idx)),
            Err(err) => {
                last_abi_err = Some(err);
            }
        }
    }

    if let Some(err) = last_abi_err {
        return Err(err);
    }
    if !found_any {
        return Err(CudaError::kernel_artifact(
            subject,
            format!("exported kernel symbol `{entry}` in module `{module_name}`"),
            "CUDA_ERROR_NOT_FOUND",
            "kernel entry symbol not found in loaded module",
        ));
    }
    unreachable!()
}

fn compile_expr_track(
    expr: &ScalarExpr,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    let compiled = CompiledScalarExpr::compile(expr, var_index_map)?;
    collect_compiled_expr_vars(&compiled, used_vars);
    Ok(compiled)
}

fn collect_compiled_expr_vars(expr: &CompiledScalarExpr, out: &mut BTreeSet<usize>) {
    match expr {
        CompiledScalarExpr::Const(_) => {}
        CompiledScalarExpr::Var(idx) => {
            out.insert(*idx);
        }
        CompiledScalarExpr::CeilDiv(inner, _)
        | CompiledScalarExpr::Mul(inner, _)
        | CompiledScalarExpr::Add(inner, _)
        | CompiledScalarExpr::Clamp { expr: inner, .. } => collect_compiled_expr_vars(inner, out),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_launch_arg(
    ctx: &CudaContext,
    op_name: &str,
    param_map: &BTreeMap<&str, &OpParam>,
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    resident: &ResidentResources,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledArg, CudaError> {
    match arg {
        LaunchArg::Param { name, byte_offset } => {
            let param = param_map[name.as_str()];
            let call_arg = &call_args[name];
            match (&param.kind, call_arg) {
                (
                    ParamKind::Buffer { .. },
                    CallArg::Buffer {
                        name: buf_name,
                        byte_offset: call_off,
                    },
                ) => Ok(CompiledArg::Pointer {
                    base: buffer_base_ptrs[buf_name].clone(),
                    call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                    launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                }),
                (
                    ParamKind::State,
                    CallArg::State {
                        name: state_name,
                        byte_offset: call_off,
                    },
                ) => {
                    let base_ptr = resident.state_base_ptr(state_name)?;
                    Ok(CompiledArg::Pointer {
                        base: BasePtrSource::Fixed(base_ptr),
                        call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                        launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                    })
                }
                (ParamKind::Scalar { dtype }, CallArg::Scalar(expr)) => {
                    let width_bytes = dtype.scalar_bytes().unwrap_or(8) as usize;
                    Ok(CompiledArg::Scalar {
                        expr: compile_expr_track(expr, var_index_map, used_vars)?,
                        width_bytes,
                    })
                }
                _ => Err(CudaError::verify(
                    format!("ops.{op_name}.param.{name}"),
                    "matching call argument kind",
                    format!("{call_arg:?}"),
                    "unexpected call argument kind during profile compilation",
                )),
            }
        }
        LaunchArg::Scratch { name, byte_offset } => {
            let ptr = scratch_ptrs[&(op_name.to_owned(), name.clone())];
            Ok(CompiledArg::Pointer {
                base: BasePtrSource::Fixed(ptr),
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
            })
        }
        LaunchArg::Scalar { expr, dtype } => {
            let width_bytes = dtype.scalar_bytes().unwrap_or(8) as usize;
            Ok(CompiledArg::Scalar {
                expr: compile_expr_track(expr, var_index_map, used_vars)?,
                width_bytes,
            })
        }
        LaunchArg::Pack(pack) => {
            let mut fields = Vec::with_capacity(pack.fields.len());
            for f in &pack.fields {
                let compiled_val = compile_launch_arg(
                    ctx,
                    op_name,
                    param_map,
                    call_args,
                    &f.value,
                    buffer_base_ptrs,
                    resident,
                    scratch_ptrs,
                    var_index_map,
                    used_vars,
                )?;
                fields.push(CompiledPackField {
                    byte_offset: f.byte_offset as usize,
                    width_bytes: f.width_bytes as usize,
                    value: Box::new(compiled_val),
                });
            }
            Ok(CompiledArg::Pack {
                total_bytes: pack.total_bytes as usize,
                fields,
            })
        }
        LaunchArg::TensorMap(tm) => {
            let encoded = encode_tensormap_at_load(
                ctx,
                op_name,
                tm,
                call_args,
                buffer_base_ptrs,
                resident,
                scratch_ptrs,
            )?;
            Ok(CompiledArg::TensorMap(Box::new(encoded)))
        }
    }
}

fn encode_tensormap_at_load(
    ctx: &CudaContext,
    op_name: &str,
    tm: &TensorMapDecl,
    call_args: &BTreeMap<String, CallArg>,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    resident: &ResidentResources,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
) -> Result<CUtensorMap, CudaError> {
    let (dev_major, _) = ctx.compute_capability();
    if dev_major < 9 {
        return Err(CudaError::cuda_driver(
            format!("ops.{op_name}.tensormap"),
            "GPU compute capability >= sm_90",
            ctx.sm_tag(),
            "TMA tensor map descriptors require sm_90 or newer",
        ));
    }
    let Some(encode_fn) = ctx.driver().cuTensorMapEncodeTiled else {
        return Err(CudaError::cuda_driver(
            format!("ops.{op_name}.tensormap"),
            "CUDA driver exporting cuTensorMapEncodeTiled",
            "unavailable",
            "driver does not export cuTensorMapEncodeTiled",
        ));
    };

    let global_addr = match &tm.base {
        TensorMapBase::Param(pname) => match &call_args[pname] {
            CallArg::Buffer { name, byte_offset } => {
                let BasePtrSource::Fixed(base) = buffer_base_ptrs[name] else {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "fixed-address buffer for load-time TMA encoding",
                        format!("temporary Derive Source `{name}`"),
                        "TMA TensorMap cannot target temporary Derive Source buffers",
                    ));
                };
                if !byte_offset.is_const() {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "constant byte_offset for load-time TMA encoding",
                        format!("{byte_offset:?}"),
                        "load-time TMA TensorMap encoding requires a constant buffer byte_offset",
                    ));
                }
                let off = byte_offset.eval(&BTreeMap::new()).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "evaluatable constant byte_offset",
                        err.clone(),
                        err,
                    )
                })?;
                base.checked_add(off).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "valid device pointer",
                        "overflow",
                        "TMA base address + offset overflow",
                    )
                })?
            }
            CallArg::State { name, byte_offset } => {
                let base = resident.state_base_ptr(name)?;
                if !byte_offset.is_const() {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "constant byte_offset for load-time TMA encoding",
                        format!("{byte_offset:?}"),
                        "load-time TMA TensorMap encoding requires a constant state byte_offset",
                    ));
                }
                let off = byte_offset.eval(&BTreeMap::new()).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "evaluatable constant byte_offset",
                        err.clone(),
                        err,
                    )
                })?;
                base.checked_add(off).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "valid device pointer",
                        "overflow",
                        "TMA state base address + offset overflow",
                    )
                })?
            }
            other => {
                return Err(CudaError::verify(
                    format!("ops.{op_name}.tensormap({pname})"),
                    "Buffer or State call argument",
                    format!("{other:?}"),
                    "TMA TensorMap base must be a Buffer or State",
                ));
            }
        },
        TensorMapBase::Scratch(sname) => scratch_ptrs[&(op_name.to_owned(), sname.clone())],
    };

    let tma_dt = dtype_to_tma_data_type(tm.dtype)?;
    let swizzle = swizzle_to_tma(tm.swizzle);
    let rank = tm.dims.len() as c_uint;
    let element_strides = vec![1u32; tm.dims.len()];
    let mut out = CUtensorMap::default();
    let strides_ptr = if tm.strides.is_empty() {
        std::ptr::null()
    } else {
        tm.strides.as_ptr()
    };

    // SAFETY: `out` is 128-byte aligned (`#[repr(C, align(128))]`), `dims`/`box_dims`/`element_strides`
    // have length `rank`, `strides` has length `rank - 1`, and `global_addr` is a verified fixed GPU pointer.
    let rc = unsafe {
        encode_fn(
            &mut out,
            tma_dt,
            rank,
            global_addr as *mut c_void,
            tm.dims.as_ptr(),
            strides_ptr,
            tm.box_dims.as_ptr(),
            element_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ctx.driver()
        .check(rc, &format!("cuTensorMapEncodeTiled(ops.{op_name})"))?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn compile_gemm_matrix_arg(
    graph: &StepGraph,
    op_name: &str,
    op_decl: &OpDecl,
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledGemmArg, CudaError> {
    match arg {
        LaunchArg::Param { name, byte_offset } => match &call_args[name] {
            CallArg::Buffer {
                name: buf_name,
                byte_offset: call_off,
            } => Ok(CompiledGemmArg {
                base: buffer_base_ptrs[buf_name].clone(),
                call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                dtype: graph.buffers[buf_name].dtype,
            }),
            other => Err(CudaError::verify(
                format!("ops.{op_name}.gemm.{name}"),
                "Buffer call argument",
                format!("{other:?}"),
                "CublasLtGemm matrix argument must be a Buffer",
            )),
        },
        LaunchArg::Scratch { name, byte_offset } => {
            let ptr = scratch_ptrs[&(op_name.to_owned(), name.clone())];
            let dt = op_decl.implementation.scratch[name].dtype;
            Ok(CompiledGemmArg {
                base: BasePtrSource::Fixed(ptr),
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                dtype: dt,
            })
        }
        other => Err(CudaError::verify(
            format!("ops.{op_name}.gemm"),
            "Buffer Param or Scratch",
            format!("{other:?}"),
            "CublasLtGemm matrix argument must be a Buffer Param or Scratch",
        )),
    }
}

fn compile_gemm_dim_arg(
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    match arg {
        LaunchArg::Scalar { expr, .. } => compile_expr_track(expr, var_index_map, used_vars),
        LaunchArg::Param { name, .. } => match &call_args[name] {
            CallArg::Scalar(expr) => compile_expr_track(expr, var_index_map, used_vars),
            other => Err(CudaError::verify(
                format!("gemm.dim.{name}"),
                "CallArg::Scalar",
                format!("{other:?}"),
                "CublasLtGemm dimension param must be Scalar",
            )),
        },
        other => Err(CudaError::verify(
            "gemm.dim",
            "Scalar launch argument",
            format!("{other:?}"),
            "CublasLtGemm dimension must be Scalar",
        )),
    }
}

/// Computes the natural CUDA parameter alignment required for a `PackStruct` from its fields
/// (`64` when containing a `TensorMap`, `8` for pointers/64-bit scalars, etc.).
fn required_pack_align(
    op_name: &str,
    launch_idx: usize,
    arg_idx: usize,
    pack: &PackStruct,
    param_map: &BTreeMap<&str, &OpParam>,
) -> Result<usize, CudaError> {
    let mut max_align = 1usize;
    for field in &pack.fields {
        let field_align = match field.value.as_ref() {
            LaunchArg::Param { name, .. } => {
                let param = param_map.get(name.as_str()).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "declared op param",
                        name,
                        "unknown op param inside PackStruct",
                    )
                })?;
                match param.kind {
                    ParamKind::Buffer { .. } | ParamKind::State => 8,
                    ParamKind::Scalar { dtype } => dtype.scalar_bytes().unwrap_or(1) as usize,
                }
            }
            LaunchArg::Scratch { .. } => 8,
            LaunchArg::Scalar { dtype, .. } => dtype.scalar_bytes().unwrap_or(1) as usize,
            LaunchArg::TensorMap(_) => 64,
            LaunchArg::Pack(_) => {
                return Err(CudaError::verify(
                    format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                    "flat packed field",
                    "nested Pack",
                    "nested PackStruct is unsupported",
                ));
            }
        };
        max_align = max_align.max(field_align);
    }
    Ok(max_align)
}

fn extract_derive_metadata(
    graph: &StepGraph,
) -> Result<(DeriveSourceMap, DeriveLivenessMap), CudaError> {
    let mut derive_sources = BTreeMap::new();
    for (s_name, decl) in &graph.buffers {
        if let BufferKind::Source { ref bind } = decl.kind {
            let size_u64 = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{s_name}.size_bytes"),
                    "constant Source size",
                    err.clone(),
                    err,
                )
            })?;
            let size_bytes = usize::try_from(size_u64).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{s_name}.size_bytes"),
                    "size in usize",
                    size_u64.to_string(),
                    "Source buffer size overflow",
                )
            })?;
            derive_sources.insert(
                s_name.clone(),
                DeriveSourceSpec {
                    bind: bind.clone(),
                    dtype: decl.dtype,
                    size_bytes,
                },
            );
        }
    }

    let mut derive_liveness = BTreeMap::new();
    for (prog_name, prog) in &graph.programs {
        if matches!(prog.kind, ProgramKind::Derive) {
            derive_liveness.insert(
                prog_name.clone(),
                compute_derive_source_liveness(graph, prog_name),
            );
        }
    }
    Ok((derive_sources, derive_liveness))
}

/// Executes all load-time `ProgramKind::Derive` programs call-by-call in serial order with strict
/// per-call `Source` liveness, reusing a single pinned staging pool and guaranteeing `lanes[0]`
/// synchronization BEFORE dropping any live `Source` buffers even on error paths.
#[allow(clippy::too_many_arguments)]
fn run_derive_programs(
    ctx: &Arc<CudaContext>,
    resident: &ResidentResources,
    profile: &mut LoadedProfile,
    derive_sources: &DeriveSourceMap,
    derive_liveness: &DeriveLivenessMap,
    tensors: &dyn Tensors,
    ranks: &RankAssignment,
    zero_vars: &[u64],
) -> Result<(usize, usize), CudaError> {
    let mut staging_pool = WeightStagingPool::new(Arc::clone(ctx))?;
    let mut freed_derive_sources = 0usize;
    let mut peak_live_derive_source_bytes = 0usize;

    for prog_idx in 0..profile.programs.len() {
        if !matches!(profile.programs[prog_idx].kind, ProgramKind::Derive) {
            continue;
        }
        let prog_name = profile.programs[prog_idx].name.clone();
        let empty_liveness = BTreeMap::new();
        let liveness = derive_liveness.get(&prog_name).unwrap_or(&empty_liveness);
        profile.pre_resolve_gemms_for_program(prog_idx, zero_vars)?;

        let mut live_bufs: BTreeMap<String, DeviceBuffer> = BTreeMap::new();
        let mut derive_ptrs: BTreeMap<String, u64> = BTreeMap::new();
        let mut live_bytes = 0usize;
        let num_calls = profile.programs[prog_idx].calls.len();

        let prog_res: Result<(), CudaError> = (|| {
            for call_idx in 0..num_calls {
                // Allocate & stream any Source buffers entering liveness at `call_idx`.
                for (s_name, &(first_use, _last_use)) in liveness {
                    if first_use != call_idx {
                        continue;
                    }
                    let Some(spec) = derive_sources.get(s_name) else {
                        return Err(CudaError::verify(
                            format!("buffers.{s_name}"),
                            "declared Source buffer metadata",
                            "missing",
                            "Source buffer metadata missing during Derive execution",
                        ));
                    };
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), spec.size_bytes)?;
                    resident.with_transfer_stream(|tstream| {
                        load_weight_bind_to_device_with_staging(
                            ctx,
                            tstream,
                            &mut staging_pool,
                            s_name,
                            &spec.bind,
                            spec.dtype,
                            &buf,
                            tensors,
                            ranks,
                        )
                    })?;
                    derive_ptrs.insert(s_name.clone(), buf.device_ptr());
                    live_bytes = live_bytes.saturating_add(buf.size_bytes());
                    peak_live_derive_source_bytes = peak_live_derive_source_bytes.max(live_bytes);
                    live_bufs.insert(s_name.clone(), buf);
                }

                // Emit this Derive call on lane 0 (serial program order is always a legal order).
                profile.ctx.bind_current()?;
                let call = &profile.programs[prog_idx].calls[call_idx];
                profile.emit_call_launches(
                    &prog_name,
                    call_idx,
                    call,
                    0,
                    &profile.lanes[0],
                    zero_vars,
                    &derive_ptrs,
                )?;

                // Release any Source buffers whose last consumer was `call_idx` immediately.
                let expiring: Vec<String> = liveness
                    .iter()
                    .filter_map(|(name, &(_first, last))| {
                        if last == call_idx {
                            Some(name.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                if !expiring.is_empty() {
                    profile.lanes[0].synchronize()?;
                    for s_name in expiring {
                        derive_ptrs.remove(&s_name);
                        if let Some(buf) = live_bufs.remove(&s_name) {
                            live_bytes = live_bytes.saturating_sub(buf.size_bytes());
                            freed_derive_sources += 1;
                            drop(buf);
                        }
                    }
                }
            }
            Ok(())
        })();

        // ALWAYS drain `lanes[0]` BEFORE `live_bufs` can drop on error or normal completion,
        // preventing GPU use-after-free when a later Source load or Derive call fails mid-program.
        let sync_res = profile.lanes[0].synchronize();
        drop(live_bufs);
        prog_res?;
        sync_res?;
    }

    Ok((freed_derive_sources, peak_live_derive_source_bytes))
}

/// Computes `[first_use_call_idx, last_use_call_idx]` for every `BufferKind::Source` buffer
/// referenced by a `ProgramKind::Derive` program so temporary source allocations are scoped to
/// their exact liveness interval instead of doubling peak VRAM across all layers.
fn compute_derive_source_liveness(
    graph: &StepGraph,
    prog_name: &str,
) -> BTreeMap<String, (usize, usize)> {
    let mut intervals: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    if let Some(prog) = graph.programs.get(prog_name) {
        for (call_idx, call) in prog.calls.iter().enumerate() {
            for arg in call.args.values() {
                if let CallArg::Buffer { name, .. } = arg
                    && matches!(
                        graph.buffers.get(name).map(|b| &b.kind),
                        Some(BufferKind::Source { .. })
                    )
                {
                    intervals
                        .entry(name.clone())
                        .and_modify(|(_, last)| *last = call_idx)
                        .or_insert((call_idx, call_idx));
                }
            }
        }
    }
    intervals
}

#[cfg(test)]
mod tests {
    use makos_step::ErrorCategory;

    use super::*;

    #[test]
    fn abi_layout_checker_reports_exact_param_count_width_and_alignment_mismatches() {
        let expected = vec![
            ExpectedParamSpec {
                size_bytes: 8,
                require_align: 8,
            },
            ExpectedParamSpec {
                size_bytes: 4,
                require_align: 4,
            },
            ExpectedParamSpec {
                size_bytes: 128,
                require_align: 64,
            },
        ];

        // Exact match succeeds on sm_120 (cbank base 0x380, 128-byte aligned).
        assert!(check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (64, 128)], 12).is_ok());
        // Hopper sm_90 (cbank base 0x210): TensorMap lives at offset 0x70 (0x210 + 0x70 = 0x280).
        assert!(
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 9).is_ok()
        );
        // Hopper sm_90 rejects unaligned 128B struct at offset 0x0 or 0x10 (cbank 0x210 / 0x220).
        let err_hopper_align =
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x10, 128)], 9)
                .unwrap_err();
        assert_eq!(err_hopper_align.category, ErrorCategory::KernelArtifact);
        assert!(err_hopper_align.subject.contains("param[2]"));
        // Ampere sm_80 (cbank base 0x160): over-aligned param lives at offset 0x20 (0x180).
        assert!(
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x20, 128)], 8).is_ok()
        );
        // Future unknown SM falls back to 16-byte cbank alignment without false positives.
        assert!(
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x70, 128)], 99).is_ok()
        );
        assert_eq!(
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (0x18, 128)], 99)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        // Wrong count fails with KernelArtifact.
        let err_cnt = check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4)], 12).unwrap_err();
        assert_eq!(err_cnt.category, ErrorCategory::KernelArtifact);
        assert!(err_cnt.to_string().contains("3 parameters"));

        // Wrong scalar width (8 bytes instead of 4 bytes) fails naming param[1].
        let err_width =
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 8), (64, 128)], 12).unwrap_err();
        assert_eq!(err_width.category, ErrorCategory::KernelArtifact);
        assert!(err_width.subject.contains("param[1]"));
        assert!(err_width.expected.contains("4 bytes"));
        assert!(err_width.actual.contains("8 bytes"));

        // Misaligned 4-byte scalar offset (offset 9) fails naming param[1].
        let err_scalar_align =
            check_param_abi_match("m::k", &expected, &[(0, 8), (9, 4), (64, 128)], 12).unwrap_err();
        assert_eq!(err_scalar_align.category, ErrorCategory::KernelArtifact);
        assert!(err_scalar_align.subject.contains("param[1]"));

        // Misaligned TensorMap offset (16 instead of 64-byte aligned on sm_120) fails naming param[2].
        let err_align =
            check_param_abi_match("m::k", &expected, &[(0, 8), (8, 4), (16, 128)], 12).unwrap_err();
        assert_eq!(err_align.category, ErrorCategory::KernelArtifact);
        assert!(err_align.subject.contains("param[2]"));
    }

    #[test]
    fn packed_struct_with_tensormap_enforces_64b_abi_align_and_128b_host_storage() {
        use makos_step::{PackField, ParamAccess, SwizzleMode};

        let p_buf = OpParam {
            name: "x".to_owned(),
            kind: ParamKind::Buffer { dtype: DType::F32 },
            access: ParamAccess::In,
        };
        let param_map = BTreeMap::from([("x", &p_buf)]);

        let pack_with_tm = PackStruct {
            total_bytes: 192,
            fields: vec![
                PackField {
                    byte_offset: 0,
                    width_bytes: 8,
                    value: Box::new(LaunchArg::Param {
                        name: "x".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    }),
                },
                PackField {
                    byte_offset: 64,
                    width_bytes: 128,
                    value: Box::new(LaunchArg::TensorMap(TensorMapDecl {
                        base: TensorMapBase::Param("x".to_owned()),
                        dtype: DType::F32,
                        dims: vec![16, 16],
                        strides: vec![64],
                        box_dims: vec![16, 16],
                        swizzle: SwizzleMode::None,
                    })),
                },
            ],
        };
        let launch = LaunchDecl {
            target: LaunchTarget::Kernel {
                module: "m0".to_owned(),
                entry: "k_tm".to_owned(),
            },
            grid: [
                ScalarExpr::constant(1),
                ScalarExpr::constant(1),
                ScalarExpr::constant(1),
            ],
            block: [32, 1, 1],
            shared_mem: ScalarExpr::constant(0),
            cluster: None,
            pdl: false,
            when: None,
            args: vec![LaunchArg::Pack(pack_with_tm)],
        };

        let expected = expected_kernel_param_layout("op_tm", 0, &launch, &param_map).unwrap();
        assert_eq!(expected.len(), 1);
        assert_eq!(expected[0].size_bytes, 192);
        assert_eq!(expected[0].require_align, 64);

        // 16-byte offset must be rejected on sm_120 while 64-byte aligned (sm_120) and 0x70
        // (Hopper sm_90, cbank 0x210 + 0x70 = 0x280) offsets succeed.
        assert_eq!(
            check_param_abi_match("m0::k_tm", &expected, &[(16, 192)], 12)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );
        assert!(check_param_abi_match("m0::k_tm", &expected, &[(64, 192)], 12).is_ok());
        assert!(check_param_abi_match("m0::k_tm", &expected, &[(0x70, 192)], 9).is_ok());
        assert_eq!(
            check_param_abi_match("m0::k_tm", &expected, &[(0, 192)], 9)
                .unwrap_err()
                .category,
            ErrorCategory::KernelArtifact
        );

        // Host packed storage is guaranteed 128-byte aligned and preserves bytes across slot boundaries.
        let mut pack_buf = AlignedPackBuf::new(192);
        let addr = pack_buf.as_mut_void_ptr() as usize;
        assert_eq!(addr % 128, 0);
        pack_buf
            .write_at(0, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();
        let tm_bytes: Vec<u8> = (0..128u8).collect();
        pack_buf.write_at(64, &tm_bytes).unwrap();
        assert_eq!(
            pack_buf.slots[0].0[0..8],
            0x1122_3344_5566_7788u64.to_le_bytes()
        );
        assert_eq!(pack_buf.slots[0].0[64..128], tm_bytes[0..64]);
        assert_eq!(pack_buf.slots[1].0[0..64], tm_bytes[64..128]);
    }

    #[test]
    fn engine_and_resident_resources_satisfy_thread_transfer_bounds() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send::<Engine>();
        assert_send_sync::<ResidentResources>();
        assert_send_sync::<PendingStep>();
    }
}
