//! Lazy `cuBLASLt` handle, per-lane scratch workspaces, and heuristic algorithm plan cache
//! built over safe [`crate::sys`] cuBLASLt RAII wrappers (zero `unsafe`).

use std::collections::BTreeMap;
use std::sync::Arc;

use makos_step::DType;

use crate::error::CudaError;
use crate::sys::{
    CublasLtAlgo, CublasLtHandle, CublasLtMatmulArgs, CublasLtMatmulDesc, CublasLtMatrixLayout,
    CublasLtOp, CudaContext, CudaStream, DeviceBuffer,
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
    matmul_desc: CublasLtMatmulDesc,
    layout_a: CublasLtMatrixLayout,
    layout_b: CublasLtMatrixLayout,
    layout_d: CublasLtMatrixLayout,
    algo: CublasLtAlgo,
    workspace_bytes: usize,
    beta: f32,
}

pub(super) struct CublasLtState {
    // Field drop order: drop `plan_cache` and `lane_workspaces` BEFORE `handle`.
    plan_cache: BTreeMap<GemmCacheKey, CachedGemmPlan>,
    /// Per-lane workspaces (`workspaces[lane]`) guarantee concurrent lanes never race.
    lane_workspaces: Vec<DeviceBuffer>,
    handle: CublasLtHandle,
}

impl CublasLtState {
    pub(super) fn new(ctx: Arc<CudaContext>, num_lanes: usize) -> Result<Self, CudaError> {
        let handle = CublasLtHandle::new(Arc::clone(&ctx))?;

        let mut lane_workspaces = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            let ws =
                DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), CUBLASLT_WORKSPACE_BYTES_PER_LANE)?;
            lane_workspaces.push(ws);
        }

        Ok(Self {
            plan_cache: BTreeMap::new(),
            lane_workspaces,
            handle,
        })
    }

    pub(super) fn ensure_lanes(
        &mut self,
        ctx: &Arc<CudaContext>,
        num_lanes: usize,
    ) -> Result<(), CudaError> {
        while self.lane_workspaces.len() < num_lanes {
            let ws =
                DeviceBuffer::alloc_zeroed(Arc::clone(ctx), CUBLASLT_WORKSPACE_BYTES_PER_LANE)?;
            self.lane_workspaces.push(ws);
        }
        Ok(())
    }

    /// Pre-creates and caches the cuBLASLt descriptors and heuristic algorithm for `key`.
    /// Must be invoked BEFORE `cuStreamBeginCapture` so graph capture calls only `cublasLtMatmul`.
    pub(super) fn ensure_plan(&mut self, key: GemmCacheKey) -> Result<(), CudaError> {
        if self.plan_cache.contains_key(&key) {
            return Ok(());
        }

        // Row-major `D[m, n] = op(A) @ op(B)` equals Column-major `D^T[n, m] = op(B)^T @ op(A)^T`:
        //   - Matrix 1 (cuBLASLt A operand) = B_col
        //   - Matrix 2 (cuBLASLt B operand) = A_col
        //   - Output   (cuBLASLt C/D operand) = D_col [n, m], ld = n
        let (op_1, rows_1, cols_1, ld_1) = if key.trans_b {
            (CublasLtOp::Transpose, key.k, key.n, key.k)
        } else {
            (CublasLtOp::None, key.n, key.k, key.n)
        };
        let (op_2, rows_2, cols_2, ld_2) = if key.trans_a {
            (CublasLtOp::Transpose, key.m, key.k, key.m)
        } else {
            (CublasLtOp::None, key.k, key.m, key.k)
        };

        let matmul_desc = CublasLtMatmulDesc::new(op_1, op_2)?;
        let layout_a = CublasLtMatrixLayout::new(
            key.b_dtype,
            rows_1,
            cols_1,
            ld_1,
            "cublasLtMatrixLayoutCreate(B_col)",
        )?;
        let layout_b = CublasLtMatrixLayout::new(
            key.a_dtype,
            rows_2,
            cols_2,
            ld_2,
            "cublasLtMatrixLayoutCreate(A_col)",
        )?;
        let layout_d = CublasLtMatrixLayout::new(
            key.d_dtype,
            key.n,
            key.m,
            key.n,
            "cublasLtMatrixLayoutCreate(D_col)",
        )?;

        let heuristic = self.handle.find_heuristic(
            &matmul_desc,
            &layout_a,
            &layout_b,
            &layout_d,
            CUBLASLT_WORKSPACE_BYTES_PER_LANE,
            &format!("{key:?}"),
        )?;

        self.plan_cache.insert(
            key,
            CachedGemmPlan {
                matmul_desc,
                layout_a,
                layout_b,
                layout_d,
                algo: heuristic.algo,
                workspace_bytes: heuristic.workspace_bytes,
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
        let ws = if plan.workspace_bytes > 0 {
            Some(&self.lane_workspaces[lane])
        } else {
            None
        };
        // Recall operand order for row-major `D = op(A) @ op(B)` -> col-major `D^T = op(B)^T @ op(A)^T`:
        // cuBLASLt operand A = `b_ptr`, operand B = `a_ptr`, operands C/D = `d_ptr`.
        self.handle.matmul(
            &CublasLtMatmulArgs {
                matmul_desc: &plan.matmul_desc,
                alpha: 1.0f32,
                beta: plan.beta,
                op_a_ptr: b_ptr,
                layout_a: &plan.layout_a,
                op_b_ptr: a_ptr,
                layout_b: &plan.layout_b,
                op_d_ptr: d_ptr,
                layout_d: &plan.layout_d,
                algo: &plan.algo,
                workspace: ws,
            },
            stream,
        )
    }
}
