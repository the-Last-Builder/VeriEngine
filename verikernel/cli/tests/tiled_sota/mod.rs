//! End-to-end production `verikernel` Typed PTX DSL integration suite for Wave-2 Track C:
//! - Hopper `sm_90a` WGMMA multi-stage (`TMA + MbarrierRing + Swizzle + WgmmaSs`) GEMM
//! - Blackwell `sm_120a` & Hopper `sm_90a` warp MMA (`TMA + MbarrierRing + Swizzle + ldmatrix.x4 + mma.sync`) GEMM
//! - `sm_90a` / `sm_120a` Tiled Online-Softmax Causal GQA (multi-dim & 1D `verimath` `#[function]`)
//! - Blind generalization (3D batched rank, reordered buffer IDs, `Reduce(Sum)`, scaled epilogue, sliding window)
//! - All 5 negative-twin rejection classes (`0` false `Pass`)
//! - `verikernel-cli` certified packager (`ptxas` zero-spill `.cubin` + schema-exact `OpCandidateJson`)

use std::time::{Duration, Instant};

use verikernel::SwizzleKind;
use verikernel_check::{CheckedKernel, Verdict, verify};
use verikernel_format::freeze_spec;
use verimath::{
    Contract, CoreDy, CoreValueRange, Int, Real, Storage, Tensor, TolerancePolicy, ToleranceScale,
    Value, function,
};
use verimath_model::opspec::{
    Access, BinaryOp, BufferDecl, DimBound, Domain, Effects, Expr, Extent, Math, Mode, Numerics,
    OpSpec, OutputDef, ReduceKind, ScalarDecl, UnaryOp, ValueId,
};

pub mod blind_gen;
pub mod gemm_mma;
pub mod gemm_wgmma;
pub mod negative_twins;
pub mod online_gqa;
pub mod packaging;

fn format_verdict(v: &Verdict<'_>) -> String {
    match v {
        Verdict::Pass(k) => format!("Pass({} bytes)", k.emit().len()),
        Verdict::Fail(w) => format!("Fail({w:?})"),
        Verdict::Invalid(e) => format!("Invalid({e:?})"),
        Verdict::Inconclusive(p) => format!("Inconclusive({p:?})"),
    }
}

/// Measure warm verification wall-clock time and require `Verdict::Pass(CheckedKernel)`.
/// Enforces strict `< 50 ms` in `--release` builds (and `< 500 ms` in debug builds).
pub fn verify_pass_timed<'a>(
    label: &str,
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
) -> (CheckedKernel<'a>, Duration) {
    // Warm up caches/allocator once, then time the authoritative verification call.
    let warm = verify(s, p, l, None);
    assert!(
        matches!(warm.verdict, Verdict::Pass(_)),
        "{label}: expected Verdict::Pass on warmup, got {}",
        format_verdict(&warm.verdict)
    );

    let start = Instant::now();
    let res = verify(s, p, l, None);
    let elapsed = start.elapsed();

    let checked = match res.verdict {
        Verdict::Pass(k) => k,
        ref other => panic!(
            "{label}: expected Verdict::Pass, got {}",
            format_verdict(other)
        ),
    };

    #[cfg(not(debug_assertions))]
    let limit = Duration::from_millis(50);
    #[cfg(debug_assertions)]
    let limit = Duration::from_millis(500);

    assert!(
        elapsed < limit,
        "{label}: verification took {:.2} ms (limit {} ms)",
        elapsed.as_secs_f64() * 1000.0,
        limit.as_millis()
    );
    eprintln!(
        "[tiled_sota] PASS {label}: {:.3} ms ({} PTX bytes)",
        elapsed.as_secs_f64() * 1000.0,
        checked.emit().len()
    );
    (checked, elapsed)
}

/// Assert that a negative-twin kernel is strictly rejected (`0` false `Pass`).
pub fn assert_rejected(label: &str, s: &[u8], p: &[u8], l: &[u8]) {
    let res = verify(s, p, l, None);
    assert!(
        !matches!(res.verdict, Verdict::Pass(_)),
        "{label}: NEGATIVE TWIN FALSELY PASSED!"
    );
    eprintln!(
        "[tiled_sota] REJECTED {label}: {}",
        format_verdict(&res.verdict)
    );
}

// ============================================================================
// Port-binding stubs for `verikernel::build` (same rank & buffer/scalar counts)
// ============================================================================

#[function(outputs(b2))]
pub fn ports_2d_3buf(b0: Value<Real, 2>, b1: Value<Real, 2>) -> Value<Real, 2> {
    b0 + b1
}

#[function(outputs(b2))]
pub fn ports_2d_3buf_1sym(
    b0: Value<Real, 2>,
    b1: Value<Real, 2>,
    d0: Value<Int, 0>,
) -> Value<Real, 2> {
    let _ = d0;
    b0 + b1
}

#[function(outputs(b2))]
pub fn ports_3d_3buf(b0: Value<Real, 3>, b1: Value<Real, 3>) -> Value<Real, 3> {
    b0 + b1
}

#[function(outputs(b2))]
pub fn ports_3d_3buf_1sym(
    b0: Value<Real, 3>,
    b1: Value<Real, 3>,
    d0: Value<Int, 0>,
) -> Value<Real, 3> {
    let _ = d0;
    b0 + b1
}

#[function(outputs(b3))]
pub fn ports_4d_4buf(b0: Value<Real, 4>, b1: Value<Real, 4>, b2: Value<Real, 4>) -> Value<Real, 4> {
    b0 + b1 + b2
}

#[function(outputs(b3))]
pub fn ports_4d_4buf_1sym(
    b0: Value<Real, 4>,
    b1: Value<Real, 4>,
    b2: Value<Real, 4>,
    s_dim: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = s_dim;
    b0 + b1 + b2
}

pub fn dummy_op_2d() -> verimath::Frozen<ports_2d_3buf::Definition> {
    let t = Tensor::bf16([16, 16]);
    ports_2d_3buf::freeze(
        ports_2d_3buf::Tensors {
            b0: t,
            b1: t,
            b2: Tensor::f32([16, 16]),
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 2d port op")
}

pub fn dummy_op_2d_1sym() -> verimath::Frozen<ports_2d_3buf_1sym::Definition> {
    let t = Tensor::bf16([16, 16]);
    ports_2d_3buf_1sym::freeze(
        ports_2d_3buf_1sym::Tensors {
            b0: t,
            b1: t,
            d0: Tensor::<Int, 0>::new(Storage::U32, []),
            b2: Tensor::f32([16, 16]),
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 2d 1sym port op")
}

pub fn dummy_op_3d() -> verimath::Frozen<ports_3d_3buf::Definition> {
    let t = Tensor::bf16([2, 16, 16]);
    ports_3d_3buf::freeze(
        ports_3d_3buf::Tensors {
            b0: t,
            b1: t,
            b2: Tensor::f32([2, 16, 16]),
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 3d port op")
}

pub fn dummy_op_3d_1sym() -> verimath::Frozen<ports_3d_3buf_1sym::Definition> {
    let t = Tensor::bf16([2, 16, 16]);
    ports_3d_3buf_1sym::freeze(
        ports_3d_3buf_1sym::Tensors {
            b0: t,
            b1: t,
            d0: Tensor::<Int, 0>::new(Storage::U32, []),
            b2: Tensor::f32([2, 16, 16]),
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 3d 1sym port op")
}

pub fn dummy_op_4d() -> verimath::Frozen<ports_4d_4buf::Definition> {
    let t = Tensor::bf16([1, 4, 16, 128]);
    ports_4d_4buf::freeze(
        ports_4d_4buf::Tensors {
            b0: t,
            b1: t,
            b2: t,
            b3: t,
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 4d port op")
}

pub fn dummy_op_4d_1sym() -> verimath::Frozen<ports_4d_4buf_1sym::Definition> {
    let t = Tensor::bf16([1, 4, 16, 128]);
    ports_4d_4buf_1sym::freeze(
        ports_4d_4buf_1sym::Tensors {
            b0: t,
            b1: t,
            b2: t,
            s_dim: Tensor::<Int, 0>::new(Storage::U32, []),
            b3: t,
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .expect("freeze dummy 4d 1sym port op")
}

// ============================================================================
// Canonical OpSpec builders (contraction & multi-dim online reduction)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub enum DimCfg {
    Const(u64),
    Sym {
        dim_id: u32,
        min: u64,
        max: u64,
        multiple_of: u64,
    },
}

impl DimCfg {
    pub fn to_extent(self) -> Extent {
        match self {
            DimCfg::Const(val) => Extent::Const { val },
            DimCfg::Sym { dim_id, .. } => Extent::Dim { dim_id },
        }
    }

    pub fn push_expr(self, nodes: &mut Vec<Expr>) -> ValueId {
        match self {
            DimCfg::Const(val) => push_nd(
                nodes,
                Expr::IntLit {
                    int_val: val as i64,
                },
            ),
            DimCfg::Sym { dim_id, .. } => push_nd(nodes, Expr::Dim { id: dim_id }),
        }
    }
}

pub fn push_nd(nodes: &mut Vec<Expr>, e: Expr) -> ValueId {
    let node = nodes.len() as u32;
    nodes.push(e);
    ValueId { node, output: 0 }
}

pub fn push_bin(nodes: &mut Vec<Expr>, binary_op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
    push_nd(
        nodes,
        Expr::Binary {
            binary_op,
            lhs,
            rhs,
        },
    )
}

#[derive(Clone, Copy, Debug)]
pub struct ContractionSpecCfg {
    pub batch: Option<DimCfg>,
    pub m: DimCfg,
    pub n: DimCfg,
    pub k: DimCfg,
    /// Optional scalar dim bound to `k` (or another dim) passed as PTX u32 parameter.
    pub scalar_dim_id: Option<u32>,
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
    pub out_dtype: Storage,
    pub use_reduce_sum: bool,
    pub epilogue_scale: Option<CoreDy>,
    pub input_bound: CoreDy,
    pub abs_tol: CoreDy,
}

impl ContractionSpecCfg {
    pub fn standard_2d(m: u64, n: u64, k: u64, out_dtype: Storage) -> Self {
        Self {
            batch: None,
            m: DimCfg::Const(m),
            n: DimCfg::Const(n),
            k: DimCfg::Const(k),
            scalar_dim_id: None,
            lhs_buf: 0,
            rhs_buf: 1,
            out_buf: 2,
            out_dtype,
            use_reduce_sum: false,
            epilogue_scale: None,
            input_bound: CoreDy { m: 1, e: 0 },
            abs_tol: CoreDy { m: 1, e: -1 },
        }
    }
}

pub fn build_contraction_spec_bytes(cfg: ContractionSpecCfg) -> Vec<u8> {
    let mut dims = Vec::new();
    for d in [cfg.batch, Some(cfg.m), Some(cfg.n), Some(cfg.k)]
        .into_iter()
        .flatten()
    {
        if let DimCfg::Sym {
            dim_id,
            min,
            max,
            multiple_of,
        } = d
        {
            let idx = dim_id as usize;
            if dims.len() <= idx {
                dims.resize(
                    idx + 1,
                    DimBound {
                        min: 1,
                        max: 1,
                        multiple_of: 1,
                    },
                );
            }
            dims[idx] = DimBound {
                min,
                max,
                multiple_of,
            };
        }
    }

    let mut nodes = Vec::new();
    let k_expr = cfg.k.push_expr(&mut nodes);
    let local_k = push_nd(&mut nodes, Expr::Local { depth: 0 });

    let (lhs_pref, rhs_pref) = match cfg.batch {
        None => (
            push_nd(&mut nodes, Expr::Coord { axis: 0 }),
            push_nd(&mut nodes, Expr::Coord { axis: 1 }),
        ),
        Some(_) => {
            let b_coord = push_nd(&mut nodes, Expr::Coord { axis: 0 });
            let m_coord = push_nd(&mut nodes, Expr::Coord { axis: 1 });
            let n_coord = push_nd(&mut nodes, Expr::Coord { axis: 2 });
            let m_expr = cfg.m.push_expr(&mut nodes);
            let n_expr = cfg.n.push_expr(&mut nodes);
            let bm = push_bin(&mut nodes, BinaryOp::Mul, b_coord, m_expr);
            let bn = push_bin(&mut nodes, BinaryOp::Mul, b_coord, n_expr);
            (
                push_bin(&mut nodes, BinaryOp::Add, bm, m_coord),
                push_bin(&mut nodes, BinaryOp::Add, bn, n_coord),
            )
        }
    };

    let lhs_mul = push_bin(&mut nodes, BinaryOp::Mul, lhs_pref, k_expr);
    let lhs_idx = push_bin(&mut nodes, BinaryOp::Add, lhs_mul, local_k);
    let a_read = push_nd(
        &mut nodes,
        Expr::Read {
            buf: cfg.lhs_buf,
            index: lhs_idx,
        },
    );

    let rhs_mul = push_bin(&mut nodes, BinaryOp::Mul, rhs_pref, k_expr);
    let rhs_idx = push_bin(&mut nodes, BinaryOp::Add, rhs_mul, local_k);
    let b_read = push_nd(
        &mut nodes,
        Expr::Read {
            buf: cfg.rhs_buf,
            index: rhs_idx,
        },
    );

    let prod = push_bin(&mut nodes, BinaryOp::Mul, a_read, b_read);
    let zero_i = push_nd(&mut nodes, Expr::IntLit { int_val: 0 });

    let red_id = if cfg.use_reduce_sum {
        push_nd(
            &mut nodes,
            Expr::Reduce {
                kind: ReduceKind::Sum,
                lo: zero_i,
                hi: k_expr,
                body: prod,
            },
        )
    } else {
        let zero_r = push_nd(
            &mut nodes,
            Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            },
        );
        let acc = push_nd(&mut nodes, Expr::Local { depth: 1 });
        let step = push_bin(&mut nodes, BinaryOp::Add, acc, prod);
        push_nd(
            &mut nodes,
            Expr::Fold {
                init: zero_r,
                lo: zero_i,
                hi: k_expr,
                step,
            },
        )
    };

    let body = match cfg.epilogue_scale {
        None => red_id,
        Some(factor) => {
            let lit = push_nd(&mut nodes, Expr::RealLit { real_val: factor });
            push_bin(&mut nodes, BinaryOp::Mul, red_id, lit)
        }
    };

    let rng = Some(CoreValueRange {
        lo: CoreDy {
            m: -cfg.input_bound.m,
            e: cfg.input_bound.e,
        },
        hi: cfg.input_bound,
    });
    let mk_shape = |d0: Extent, d1: Extent| -> Vec<Extent> {
        match cfg.batch {
            None => vec![d0, d1],
            Some(b) => vec![b.to_extent(), d0, d1],
        }
    };
    let lhs_decl = BufferDecl {
        dtype: Storage::Bf16,
        shape: mk_shape(cfg.m.to_extent(), cfg.k.to_extent()),
        value_range: rng,
        elem_invariant: None,
    };
    let rhs_decl = BufferDecl {
        dtype: Storage::Bf16,
        shape: mk_shape(cfg.n.to_extent(), cfg.k.to_extent()),
        value_range: rng,
        elem_invariant: None,
    };
    let out_decl = BufferDecl {
        dtype: cfg.out_dtype,
        shape: mk_shape(cfg.m.to_extent(), cfg.n.to_extent()),
        value_range: None,
        elem_invariant: None,
    };

    let mut buffers: Vec<BufferDecl> = (0..3)
        .map(|_| BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![],
            value_range: None,
            elem_invariant: None,
        })
        .collect();
    let mut access = vec![Access::In; 3];
    buffers[cfg.lhs_buf as usize] = lhs_decl;
    buffers[cfg.rhs_buf as usize] = rhs_decl;
    buffers[cfg.out_buf as usize] = out_decl;
    access[cfg.lhs_buf as usize] = Access::In;
    access[cfg.rhs_buf as usize] = Access::In;
    access[cfg.out_buf as usize] = Access::Out;

    let scalars = match cfg.scalar_dim_id {
        None => Vec::new(),
        Some(dim_id) => vec![ScalarDecl {
            dtype: Storage::U32,
            binds_dim: Some(dim_id),
            positive: false,
            value_range: None,
        }],
    };

    let spec = OpSpec {
        domain: Domain {
            dims,
            scalars,
            buffers,
            constraints: Vec::new(),
        },
        math: Math {
            nodes,
            outputs: vec![OutputDef {
                target: cfg.out_buf,
                body,
            }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::Bounded {
                abs_tol: cfg.abs_tol,
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            }),
            output_tolerance: vec![None; 3],
        },
        effects: Effects {
            access,
            null_slot_protected: vec![false; 3],
        },
    };
    freeze_spec(&spec).expect("freeze contraction spec")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineMask {
    Full,
    Causal,
    SlidingWindow(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineGqaSpecCfg {
    pub batch: DimCfg,
    pub heads: u32,
    pub kv_heads: u32,
    pub seq: DimCfg,
    pub seq_scalar_dim: Option<u32>,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub o_buf: u32,
    pub out_dtype: Storage,
    pub mask: OnlineMask,
    pub abs_tol: CoreDy,
}

pub fn build_md_online_gqa_spec_bytes(cfg: OnlineGqaSpecCfg) -> Vec<u8> {
    let mut dims = Vec::new();
    for d in [cfg.batch, cfg.seq] {
        if let DimCfg::Sym {
            dim_id,
            min,
            max,
            multiple_of,
        } = d
        {
            let idx = dim_id as usize;
            if dims.len() <= idx {
                dims.resize(
                    idx + 1,
                    DimBound {
                        min: 1,
                        max: 1,
                        multiple_of: 1,
                    },
                );
            }
            dims[idx] = DimBound {
                min,
                max,
                multiple_of,
            };
        }
    }

    if dims.is_empty() {
        dims.push(DimBound {
            min: 1,
            max: 1,
            multiple_of: 1,
        });
    }

    let md_idx = |n: &mut Vec<Expr>, h_val: u32, h: ValueId, s_idx: ValueId, d: ValueId| {
        let bc = push_nd(n, Expr::Coord { axis: 0 });
        let hv = push_nd(
            n,
            Expr::IntLit {
                int_val: h_val as i64,
            },
        );
        let sv = cfg.seq.push_expr(n);
        let dv = push_nd(n, Expr::IntLit { int_val: 128 });
        let t0 = push_bin(n, BinaryOp::Mul, bc, hv);
        let t1 = push_bin(n, BinaryOp::Add, t0, h);
        let t2 = push_bin(n, BinaryOp::Mul, t1, sv);
        let t3 = push_bin(n, BinaryOp::Add, t2, s_idx);
        let t4 = push_bin(n, BinaryOp::Mul, t3, dv);
        push_bin(n, BinaryOp::Add, t4, d)
    };

    let mut n = Vec::new();
    let pg = cfg.heads / cfg.kv_heads;
    let hc = push_nd(&mut n, Expr::Coord { axis: 1 });
    let ic = push_nd(&mut n, Expr::Coord { axis: 2 });
    let cc = push_nd(&mut n, Expr::Coord { axis: 3 });
    let g = if pg == 1 {
        hc
    } else {
        let l = push_nd(&mut n, Expr::IntLit { int_val: pg as i64 });
        push_bin(&mut n, BinaryOp::FloorDiv, hc, l)
    };
    let dl = push_nd(&mut n, Expr::Local { depth: 0 });
    let ji = push_nd(&mut n, Expr::Local { depth: 2 });
    let qi = md_idx(&mut n, cfg.heads, hc, ic, dl);
    let ki = md_idx(&mut n, cfg.kv_heads, g, ji, dl);
    let qr = push_nd(
        &mut n,
        Expr::Read {
            buf: cfg.q_buf,
            index: qi,
        },
    );
    let kr = push_nd(
        &mut n,
        Expr::Read {
            buf: cfg.k_buf,
            index: ki,
        },
    );
    let da = push_nd(&mut n, Expr::Local { depth: 1 });
    let dt = push_bin(&mut n, BinaryOp::Mul, qr, kr);
    let ds = push_bin(&mut n, BinaryOp::Add, da, dt);
    let dz = push_nd(
        &mut n,
        Expr::RealLit {
            real_val: CoreDy { m: 0, e: 0 },
        },
    );
    let d0 = push_nd(&mut n, Expr::IntLit { int_val: 0 });
    let d128 = push_nd(&mut n, Expr::IntLit { int_val: 128 });
    let dot = push_nd(
        &mut n,
        Expr::Fold {
            init: dz,
            lo: d0,
            hi: d128,
            step: ds,
        },
    );
    let tr = push_nd(
        &mut n,
        Expr::Unary {
            unary_op: UnaryOp::ToReal,
            arg: d128,
        },
    );
    let sq = push_nd(
        &mut n,
        Expr::Unary {
            unary_op: UnaryOp::Sqrt,
            arg: tr,
        },
    );
    let sc = push_bin(&mut n, BinaryOp::Div, dot, sq);
    let ex = push_nd(
        &mut n,
        Expr::Unary {
            unary_op: UnaryOp::Exp,
            arg: sc,
        },
    );
    let jo = push_nd(&mut n, Expr::Local { depth: 0 });
    let w = match cfg.mask {
        OnlineMask::Full => ex,
        OnlineMask::Causal => {
            let cond = push_bin(&mut n, BinaryOp::Gt, jo, ic);
            push_nd(
                &mut n,
                Expr::If {
                    cond,
                    then_expr: dz,
                    else_expr: ex,
                },
            )
        }
        OnlineMask::SlidingWindow(win) => {
            let gt = push_bin(&mut n, BinaryOp::Gt, jo, ic);
            let diff = push_bin(&mut n, BinaryOp::Sub, ic, jo);
            let wl = push_nd(
                &mut n,
                Expr::IntLit {
                    int_val: win as i64,
                },
            );
            let far = push_bin(&mut n, BinaryOp::Ge, diff, wl);
            let cond = push_bin(&mut n, BinaryOp::Or, gt, far);
            push_nd(
                &mut n,
                Expr::If {
                    cond,
                    then_expr: dz,
                    else_expr: ex,
                },
            )
        }
    };
    let vi = md_idx(&mut n, cfg.kv_heads, g, jo, cc);
    let vr = push_nd(
        &mut n,
        Expr::Read {
            buf: cfg.v_buf,
            index: vi,
        },
    );
    let na = push_nd(&mut n, Expr::Local { depth: 1 });
    let nt = push_bin(&mut n, BinaryOp::Mul, w, vr);
    let ns = push_bin(&mut n, BinaryOp::Add, na, nt);
    let shi = cfg.seq.push_expr(&mut n);
    let nf = push_nd(
        &mut n,
        Expr::Fold {
            init: dz,
            lo: d0,
            hi: shi,
            step: ns,
        },
    );
    let ma = push_nd(&mut n, Expr::Local { depth: 1 });
    let ms = push_bin(&mut n, BinaryOp::Add, ma, w);
    let mf = push_nd(
        &mut n,
        Expr::Fold {
            init: dz,
            lo: d0,
            hi: shi,
            step: ms,
        },
    );
    let root = push_nd(
        &mut n,
        Expr::Binary {
            binary_op: BinaryOp::Div,
            lhs: nf,
            rhs: mf,
        },
    );

    let rng = Some(CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    });
    let mk_buf = |dtype, h, vr| BufferDecl {
        dtype,
        shape: vec![
            cfg.batch.to_extent(),
            Extent::Const { val: h as u64 },
            cfg.seq.to_extent(),
            Extent::Const { val: 128 },
        ],
        value_range: vr,
        elem_invariant: None,
    };

    let mut buffers: Vec<BufferDecl> = (0..4)
        .map(|_| BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![],
            value_range: None,
            elem_invariant: None,
        })
        .collect();
    let mut access = vec![Access::In; 4];
    buffers[cfg.q_buf as usize] = mk_buf(Storage::Bf16, cfg.heads, rng);
    buffers[cfg.k_buf as usize] = mk_buf(Storage::Bf16, cfg.kv_heads, rng);
    buffers[cfg.v_buf as usize] = mk_buf(Storage::Bf16, cfg.kv_heads, rng);
    buffers[cfg.o_buf as usize] = mk_buf(cfg.out_dtype, cfg.heads, None);
    access[cfg.o_buf as usize] = Access::Out;

    let scalars = match cfg.seq_scalar_dim {
        None => Vec::new(),
        Some(dim_id) => vec![ScalarDecl {
            dtype: Storage::U32,
            binds_dim: Some(dim_id),
            positive: false,
            value_range: None,
        }],
    };

    let spec = OpSpec {
        domain: Domain {
            dims,
            scalars,
            buffers,
            constraints: Vec::new(),
        },
        math: Math {
            nodes: n,
            outputs: vec![OutputDef {
                target: cfg.o_buf,
                body: root,
            }],
        },
        numerics: Numerics {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance: Some(TolerancePolicy::Bounded {
                abs_tol: cfg.abs_tol,
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            }),
            output_tolerance: vec![None; 4],
        },
        effects: Effects {
            access,
            null_slot_protected: vec![false; 4],
        },
    };
    freeze_spec(&spec).expect("freeze multi-dim online gqa spec")
}

/// Align `v` up to a multiple of `align` (must be power of 2).
pub const fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

/// Minimum TMA base alignment for a swizzle kind.
pub const fn swizzle_align(sw: SwizzleKind) -> u32 {
    match sw {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 128,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}
