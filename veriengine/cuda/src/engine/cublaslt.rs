//! Lazy `cuBLASLt` handle, per-lane scratch workspaces, FP8 scale / fast-accum support,
//! batch-invariant canonical algorithm selection, and heuristic algorithm plan cache built over
//! safe [`crate::sys`] cuBLASLt RAII wrappers (zero `unsafe`).

use std::collections::BTreeMap;
use std::sync::Arc;

use veriengine_step::DType;

use crate::error::CudaError;
use crate::sys::{
    CublasLtAlgo, CublasLtHandle, CublasLtLayouts, CublasLtMatmulArgs, CublasLtMatmulDesc,
    CublasLtMatrixLayout, CublasLtOp, CudaContext, CudaStream, DeviceBuffer,
};

/// Per-lane cuBLASLt workspace size (32 MiB per lane for Hopper FP8 / large-tile kernels).
const CUBLASLT_WORKSPACE_BYTES_PER_LANE: usize = 32 * 1024 * 1024;
/// Fixed canonical `M` used when `batch_invariant == true` to pick a single `M`-independent algo.
const BATCH_INVARIANT_CANONICAL_M: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GemmCacheKey {
    pub(super) a_dtype: DType,
    pub(super) b_dtype: DType,
    pub(super) d_dtype: DType,
    pub(super) trans_a: bool,
    pub(super) trans_b: bool,
    pub(super) accumulate: bool,
    pub(super) fast_accum: bool,
    pub(super) m: u64,
    pub(super) n: u64,
    pub(super) k: u64,
}

impl GemmCacheKey {
    pub(super) const fn is_fp8(self) -> bool {
        matches!(self.a_dtype, DType::FP8E4M3 | DType::FP8E5M2)
            || matches!(self.b_dtype, DType::FP8E4M3 | DType::FP8E5M2)
    }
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
    // Field drop order: drop `plan_cache`, `unit_scale_buf`, and `lane_workspaces` BEFORE `handle`.
    plan_cache: BTreeMap<GemmCacheKey, CachedGemmPlan>,
    /// Permanent 4-byte device buffer containing `1.0f32` fallback scale for Hopper FP8 GEMMs.
    unit_scale_buf: DeviceBuffer,
    /// Per-lane workspaces (`workspaces[lane]`) guarantee concurrent lanes never race.
    lane_workspaces: Vec<DeviceBuffer>,
    handle: CublasLtHandle,
    batch_invariant: bool,
}

pub(super) struct EnqueueMatmulParams<'a> {
    pub(super) key: GemmCacheKey,
    pub(super) a_ptr: u64,
    pub(super) b_ptr: u64,
    pub(super) d_ptr: u64,
    pub(super) scale_a_ptr: Option<u64>,
    pub(super) scale_b_ptr: Option<u64>,
    pub(super) lane: usize,
    pub(super) stream: &'a CudaStream,
}

impl CublasLtState {
    pub(super) fn new(
        ctx: Arc<CudaContext>,
        num_lanes: usize,
        batch_invariant: bool,
    ) -> Result<Self, CudaError> {
        let handle = CublasLtHandle::new(Arc::clone(&ctx))?;
        let unit_scale_buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), 4)?;
        unit_scale_buf.copy_from_host(0, &1.0f32.to_le_bytes())?;

        let mut lane_workspaces = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            let ws =
                DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), CUBLASLT_WORKSPACE_BYTES_PER_LANE)?;
            lane_workspaces.push(ws);
        }

        Ok(Self {
            plan_cache: BTreeMap::new(),
            unit_scale_buf,
            lane_workspaces,
            handle,
            batch_invariant,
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

    fn effective_key(&self, mut key: GemmCacheKey) -> GemmCacheKey {
        if self.batch_invariant {
            key.fast_accum = false;
        }
        key
    }

    /// Pre-creates and caches the cuBLASLt descriptors and heuristic algorithm for `key`.
    /// Must be invoked BEFORE `cuStreamBeginCapture` so graph capture calls only `cublasLtMatmul`.
    pub(super) fn ensure_plan(&mut self, raw_key: GemmCacheKey) -> Result<(), CudaError> {
        let key = self.effective_key(raw_key);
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
        if key.is_fp8() {
            matmul_desc.set_fast_accum(key.fast_accum)?;
            let unit_ptr = self.unit_scale_buf.device_ptr();
            matmul_desc.set_scale_pointers(unit_ptr, unit_ptr)?;
        }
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

        let actual_layouts = CublasLtLayouts {
            a: &layout_a,
            b: &layout_b,
            d: &layout_d,
        };
        let heuristic = if self.batch_invariant {
            let make_b_d =
                |m_val: u64| -> Result<(CublasLtMatrixLayout, CublasLtMatrixLayout), CudaError> {
                    let (r2, c2, l2) = if key.trans_a {
                        (m_val, key.k, m_val)
                    } else {
                        (key.k, m_val, key.k)
                    };
                    let lb = CublasLtMatrixLayout::new(
                        key.a_dtype,
                        r2,
                        c2,
                        l2,
                        "cublasLtMatrixLayoutCreate(A_col_canon)",
                    )?;
                    let ld = CublasLtMatrixLayout::new(
                        key.d_dtype,
                        key.n,
                        m_val,
                        key.n,
                        "cublasLtMatrixLayoutCreate(D_col_canon)",
                    )?;
                    Ok((lb, ld))
                };
            let (canon_b, canon_d) = make_b_d(BATCH_INVARIANT_CANONICAL_M)?;
            let (m1_b, m1_d) = make_b_d(1)?;
            let canon_layouts = CublasLtLayouts {
                a: &layout_a,
                b: &canon_b,
                d: &canon_d,
            };
            let m1_layouts = CublasLtLayouts {
                a: &layout_a,
                b: &m1_b,
                d: &m1_d,
            };
            self.handle.find_batch_invariant_heuristic(
                &matmul_desc,
                &canon_layouts,
                &m1_layouts,
                &actual_layouts,
                CUBLASLT_WORKSPACE_BYTES_PER_LANE,
                &format!("{key:?}"),
            )?
        } else {
            self.handle.find_heuristic(
                &matmul_desc,
                &actual_layouts,
                CUBLASLT_WORKSPACE_BYTES_PER_LANE,
                false,
                &format!("{key:?}"),
            )?
        };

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

    pub(super) fn enqueue_matmul(&self, params: EnqueueMatmulParams<'_>) -> Result<(), CudaError> {
        let key = self.effective_key(params.key);
        let plan = self.plan_cache.get(&key).ok_or_else(|| {
            CudaError::cuda_driver(
                "CublasLtState::enqueue_matmul",
                "pre-resolved cuBLASLt heuristic plan",
                format!("missing cache entry for {key:?}"),
                "internal error: cuBLASLt plan was not pre-resolved prior to launch",
            )
        })?;
        if key.is_fp8() {
            // Recall row-major -> col-major operand swap:
            //   cuBLASLt operand A = IR operand B (`scale_b`),
            //   cuBLASLt operand B = IR operand A (`scale_a`).
            let unit_ptr = self.unit_scale_buf.device_ptr();
            let cublas_a_scale = params.scale_b_ptr.unwrap_or(unit_ptr);
            let cublas_b_scale = params.scale_a_ptr.unwrap_or(unit_ptr);
            plan.matmul_desc
                .set_scale_pointers(cublas_a_scale, cublas_b_scale)?;
        }
        let ws = if plan.workspace_bytes > 0 {
            Some(&self.lane_workspaces[params.lane])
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
                op_a_ptr: params.b_ptr,
                layout_a: &plan.layout_a,
                op_b_ptr: params.a_ptr,
                layout_b: &plan.layout_b,
                op_d_ptr: params.d_ptr,
                layout_d: &plan.layout_d,
                algo: &plan.algo,
                workspace: ws,
            },
            params.stream,
        )
    }
}
