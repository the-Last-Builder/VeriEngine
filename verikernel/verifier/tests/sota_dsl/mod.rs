#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

pub mod sm120a;
pub mod sm90a;

use std::collections::BTreeMap;
use verikernel::spec::{
    BufferAccess, BufferElemInvariant, DimBound, ErrorTolerance, LaunchBinding, NumericsMode,
    NumericsPolicy, OpSpec, ParamSpec, PointwiseOp, ReduceKind, ScatterMode, SpecDType,
    TensorMapBinding, TensorMapInterleave, TensorMapOobFill, TensorMapSwizzle, TensorNode,
    ToleranceScale, ValueRange,
};
use verikernel_dsl::{KernelBuilder, Mbarrier, Reg32, RegF32, SmemAlign, SmemRegion};

/// Emitted untrusted canonical PTX kernel paired with its declarative `OpSpec` and `LaunchBinding`.
#[derive(Clone, Debug)]
pub struct SotaKernelArtifact {
    pub name: &'static str,
    pub target_sm: &'static str,
    pub ptx: String,
    pub spec: OpSpec,
    pub launch: LaunchBinding,
}

pub fn dim_eq(v: u64) -> DimBound {
    DimBound {
        min: Some(v),
        max: Some(v),
        eq: Some(v),
        multiple_of: None,
    }
}

pub fn dim_range(min: u64, max: u64, multiple_of: Option<u64>) -> DimBound {
    DimBound {
        min: Some(min),
        max: Some(max),
        eq: None,
        multiple_of,
    }
}

pub fn buf_param(
    name: &str,
    dtype: SpecDType,
    shape: &[&str],
    access: BufferAccess,
    value_range: Option<(f64, f64)>,
    tolerance: Option<f64>,
) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_string(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_string()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: value_range.map(|(min, max)| ValueRange { min, max }),
        tolerance: tolerance.map(|abs_tol| ErrorTolerance {
            abs_tol,
            rel_tol: 0.0,
            scale: Default::default(),
        }),
    }
}

pub fn buf_param_mag_tol(
    name: &str,
    dtype: SpecDType,
    shape: &[&str],
    access: BufferAccess,
    abs_tol: f64,
    rel_tol: f64,
) -> ParamSpec {
    ParamSpec::Buffer {
        name: name.to_string(),
        dtype,
        shape: shape.iter().map(|s| (*s).to_string()).collect(),
        access,
        null_slot_protected: false,
        elem_invariant: None,
        value_range: None,
        tolerance: Some(ErrorTolerance {
            abs_tol,
            rel_tol,
            scale: ToleranceScale::Magnitude,
        }),
    }
}

pub fn scalar_dim(name: &str, dim: &str) -> ParamSpec {
    ParamSpec::Scalar {
        name: name.to_string(),
        dtype: SpecDType::U32,
        binds_dim: Some(dim.to_string()),
        positive: true,
        value_range: None,
    }
}

pub fn tmap_binding(
    buffer: &str,
    box_dims: Vec<u32>,
    swizzle: TensorMapSwizzle,
) -> TensorMapBinding {
    let rank = box_dims.len();
    TensorMapBinding {
        buffer: buffer.to_string(),
        box_dims,
        elem_strides: vec![1; rank],
        swizzle,
        interleave: TensorMapInterleave::None,
        oob_fill: TensorMapOobFill::Zero,
    }
}

/// Initializes an `n_stages`-deep ring of `(full, empty)` CTA mbarriers without trailing fence
/// (`full` expects 1 producer arrival; `empty` expects `consumer_arrivals` thread arrivals).
pub fn init_ring_mbarriers(
    kb: &mut KernelBuilder,
    fmb_base: Reg32,
    emb_base: Reg32,
    n_stages: u32,
    consumer_arrivals: u32,
) {
    for s in 0..n_stages {
        let f_addr = if s == 0 {
            fmb_base
        } else {
            kb.add_u32_imm(fmb_base, s * 8)
        };
        let e_addr = if s == 0 {
            emb_base
        } else {
            kb.add_u32_imm(emb_base, s * 8)
        };
        Mbarrier::from_addr(f_addr).init_cta_nofence(kb, 1);
        Mbarrier::from_addr(e_addr).init_cta_nofence(kb, consumer_arrivals);
    }
}

/// Advances a `(stage, parity)` ring counter modulo `n_stages`, flipping `par` on wraparound.
pub fn advance_ring_stage(kb: &mut KernelBuilder, st: Reg32, par: Reg32, n_stages: u32) {
    let snext = kb.add_u32_imm(st, 1);
    let p_wrap = kb.setp_eq_u32_imm(snext, n_stages);
    let pflip = kb.const_u32(0);
    kb.xor_b32_imm_into(pflip, par, 1);
    kb.selp_u32_into(par, pflip, par, p_wrap);
    kb.selp_u32_imm_into(st, 0, snext, p_wrap);
}

/// Shared declarative `OpSpec` for 4D causal GQA BF16 FlashAttention (`H_q / H_kv = 4, D = 128`).
pub fn flash_attention_gqa_spec(op_name: &str) -> OpSpec {
    let mut dims = BTreeMap::new();
    dims.insert("B".to_string(), dim_range(1, 32, None));
    dims.insert("H_q".to_string(), dim_range(4, 64, Some(4)));
    dims.insert("S".to_string(), dim_range(128, 16_384, Some(128)));
    dims.insert("D".to_string(), dim_eq(128));

    OpSpec {
        op_name: op_name.to_string(),
        dims,
        params: vec![
            buf_param(
                "q",
                SpecDType::Bf16,
                &["B", "H_q", "S", "D"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "k",
                SpecDType::Bf16,
                &["B", "H_q / 4", "S", "D"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "v",
                SpecDType::Bf16,
                &["B", "H_q / 4", "S", "D"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "out",
                SpecDType::Bf16,
                &["B", "H_q", "S", "D"],
                BufferAccess::Out,
                None,
                Some(5e-2),
            ),
            scalar_dim("seq_len", "S"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![TensorNode::Attention {
            out: "out".to_string(),
            q: "q".to_string(),
            k: "k".to_string(),
            v: "v".to_string(),
            scale: 1.0 / (128.0_f64).sqrt(),
            causal: true,
            swa_window: None,
            varlen_cu_seqlens: None,
            out_lse: None,
            page_table: None,
            kv_lens: None,
            score_softcap: None,
            score_bias: None,
            sinks: None,
        }],
    }
}

/// Emits a 4-warp (`64x64` BF16 `Xor128B`) `cvt.rn.bf16x2.f32` + `stmatrix.sync.aligned.m8n8.x4`
/// epilogue storing 32 `f32` accumulator registers into `dst_region` (8192 B, aligned 128 B).
pub fn emit_stmatrix_epilogue_64x64(
    kb: &mut KernelBuilder,
    d_regs: &[RegF32],
    dst_region: &SmemRegion,
    wg_warp: Reg32,
    lane: Reg32,
) {
    assert_eq!(d_regs.len(), 32, "64x64 epilogue expects 32 f32 acc regs");
    let dst_base = kb.smem_base(dst_region);
    let lr8 = kb.and_b32_imm(lane, 7);
    let lm = kb.shr_u32_imm(lane, 3);
    let lmr = kb.and_b32_imm(lm, 1);
    let lmc = kb.shr_u32_imm(lm, 1);
    let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
    let wrow = kb.mad_lo_u32_imm(wg_warp, 16, riw);
    let rbyte = kb.mul_lo_u32_imm(wrow, 128);
    let cbyte = kb.mul_lo_u32_imm(lmc, 16);
    let off = kb.add_u32(rbyte, cbyte);
    let stbase = kb.add_u32(dst_base, off);
    let swzb = kb.and_b32_imm(wrow, 7);
    let swz = kb.shl_b32_imm(swzb, 4);

    for strip in 0..4usize {
        let mut pk = [lr8; 4];
        for (p, dst_pk) in pk.iter_mut().enumerate() {
            let lo = strip * 8 + p * 2;
            let hi = lo + 1;
            *dst_pk = kb.cvt_rn_bf16x2_f32(d_regs[hi], d_regs[lo]);
        }
        let unswz = if strip == 0 {
            stbase
        } else {
            kb.add_u32_imm(stbase, (strip * 32) as u32)
        };
        let addr = kb.xor_b32(unswz, swz);
        kb.stmatrix_x4_b16(addr, pk, false);
    }
}

/// Emits the slot-indexed recurrent Gated Delta Rule state-update kernel (`D_k = 64, D_v = 128`)
/// for either Hopper (`sm_90a`) or Blackwell (`sm_120a`).
///
/// Computes in two 8-way unrolled coalesced passes over `S[slot, h, 0..64, dv]` (with `k` and `q`
/// staged in shared memory for low-register full-occupancy streaming):
/// - `sk = sum_{dk} S[slot, h, dk, dv] * k[b, h, dk]`
/// - `delta = beta[b, h] * (v[b, h, dv] - sk)`
/// - `S_new[dk] = exp(g[b, h]) * S[slot, h, dk, dv] + k[b, h, dk] * delta`
/// - `if slot != 0 { state[slot, h, dk, dv] = S_new[dk]; }` (null-slot-0 immutability!)
/// - `out[b, h, dv] = sum_{dk} S_new[dk] * q[b, h, dk]`
pub fn emit_gated_delta_rule_step(target_sm: &'static str) -> SotaKernelArtifact {
    const NUM_HEADS: u32 = 32;
    const DK: u32 = 64;
    const DV: u32 = 128;
    const LOG2_E: f32 = std::f32::consts::LOG2_E;

    let mut kb = if target_sm == "sm_90a" {
        KernelBuilder::new_sm90a("k_gated_delta_rule_step")
    } else {
        KernelBuilder::new("k_gated_delta_rule_step")
    };

    let state_ptr = kb.param_ptr("state");
    let slot_ids_ptr = kb.param_ptr("slot_ids");
    let q_ptr = kb.param_ptr("q");
    let k_ptr = kb.param_ptr("k");
    let v_ptr = kb.param_ptr("v");
    let g_ptr = kb.param_ptr("g");
    let beta_ptr = kb.param_ptr("beta");
    let out_ptr = kb.param_ptr("out");
    let num_slots = kb.param_u32("num_slots");

    let s_k = kb.declare_shared("s_k", SmemAlign::B16, "f32", 4, DV);
    let s_q = kb.declare_shared("s_q", SmemAlign::B16, "f32", 4, DV);

    let dv = kb.tid_x();
    let h = kb.ctaid_x();
    let b = kb.ctaid_y();

    // Load slot = slot_ids[b]; guard `slot < num_slots` for memory safety.
    let slot_addr = kb.global_addr_1d(slot_ids_ptr, b, 4);
    let slot = kb.ld_global_u32(slot_addr);
    let p_oob = kb.setp_ge_u32(slot, num_slots);
    kb.return_if(p_oob);

    // Compute flat (b, h) index: bh = b * H + h.
    let bh = kb.mad_lo_u32_imm(b, NUM_HEADS, h);

    // Unconditionally stage k[b, h, dv & 63] and q[b, h, dv & 63] across all 128 threads
    // into s_k[0..128] / s_q[0..128] (eliminating branch divergence and partial SMEM writes).
    let dk_idx = kb.and_b32_imm(dv, DK - 1);
    let sk_base = kb.smem_base(&s_k);
    let sq_base = kb.smem_base(&s_q);
    let k_addr = kb.global_addr_2d(k_ptr, bh, DK * 4, dk_idx, 4);
    let k_val = kb.ld_global_f32(k_addr);
    let q_addr = kb.global_addr_2d(q_ptr, bh, DK * 4, dk_idx, 4);
    let q_val = kb.ld_global_f32(q_addr);
    let sm_off = kb.shl_b32_imm(dv, 2);
    let sk_dst = kb.add_u32(sk_base, sm_off);
    let sq_dst = kb.add_u32(sq_base, sm_off);
    kb.st_shared_f32(sk_dst, k_val);
    kb.st_shared_f32(sq_dst, q_val);
    kb.bar_sync();

    // Load scalar g[b, h], beta[b, h], and thread-local v[b, h, dv].
    let g_addr = kb.global_addr_1d(g_ptr, bh, 4);
    let g_val = kb.ld_global_f32(g_addr);
    let g_log2 = kb.mul_f32_imm(g_val, LOG2_E);
    let decay = kb.ex2_approx_f32(g_log2);

    let beta_addr = kb.global_addr_1d(beta_ptr, bh, 4);
    let beta_val = kb.ld_global_f32(beta_addr);

    let v_addr = kb.global_addr_2d(v_ptr, bh, DV * 4, dv, 4);
    let v_val = kb.ld_global_f32(v_addr);

    let sh = kb.mad_lo_u32_imm(slot, NUM_HEADS, h);
    let c_dk = kb.const_u32(DK);
    const UNROLL: u32 = 8;

    // Pass 1: 8-way unrolled coalesced dot-product sk = sum_{dk=0..64} state[slot, h, dk, dv] * s_k[dk],
    // issuing 8 independent global + shared loads before FMAs for full memory-level parallelism.
    let sk_acc = kb.const_f32(0.0);
    let dk1 = kb.const_u32(0);
    kb.while_lt_u32_step(dk1, c_dk, UNROLL, |kb, dk_cur| {
        let dk_s = kb.shr_u32_imm(dk_cur, 3);
        let dk_g = kb.and_b32_imm(dk_s, (DK / UNROLL) - 1);
        let dk_m = kb.shl_b32_imm(dk_g, 3);
        let shd0 = kb.mad_lo_u32_imm(sh, DK, dk_m);
        let addr0 = kb.global_addr_2d(state_ptr, shd0, DV * 4, dv, 4);
        let sk_off0 = kb.shl_b32_imm(dk_m, 2);
        let sk_addr0 = kb.add_u32(sk_base, sk_off0);
        let mut svs = [sk_acc; UNROLL as usize];
        let mut kvs = [sk_acc; UNROLL as usize];
        for u in 0..UNROLL {
            let st_addr = if u == 0 {
                addr0
            } else {
                kb.add_u64_imm(addr0, u64::from(u * DV * 4))
            };
            svs[u as usize] = kb.ld_global_f32(st_addr);
            let sk_addr = if u == 0 {
                sk_addr0
            } else {
                kb.add_u32_imm(sk_addr0, u * 4)
            };
            kvs[u as usize] = kb.ld_shared_f32(sk_addr);
        }
        for u in 0..UNROLL as usize {
            kb.fma_f32_into(sk_acc, svs[u], kvs[u], sk_acc);
        }
    });

    // Compute delta = beta * (v - sk).
    let err = kb.sub_f32(v_val, sk_acc);
    let delta = kb.mul_f32(beta_val, err);

    // Pass 2: 8-way unrolled S_new = decay * S + k * delta (writing non-null slots) and o = sum S_new * q.
    let o_acc = kb.const_f32(0.0);
    let dk2 = kb.const_u32(0);
    let p_nonnull = kb.setp_ne_u32_imm(slot, 0);
    kb.while_lt_u32_step(dk2, c_dk, UNROLL, |kb, dk_cur| {
        let dk_s = kb.shr_u32_imm(dk_cur, 3);
        let dk_g = kb.and_b32_imm(dk_s, (DK / UNROLL) - 1);
        let dk_m = kb.shl_b32_imm(dk_g, 3);
        let shd0 = kb.mad_lo_u32_imm(sh, DK, dk_m);
        let addr0 = kb.global_addr_2d(state_ptr, shd0, DV * 4, dv, 4);
        let sk_off0 = kb.shl_b32_imm(dk_m, 2);
        let sk_addr0 = kb.add_u32(sk_base, sk_off0);
        let sq_addr0 = kb.add_u32(sq_base, sk_off0);
        let mut addrs = [addr0; UNROLL as usize];
        let mut svs = [o_acc; UNROLL as usize];
        let mut kvs = [o_acc; UNROLL as usize];
        let mut qvs = [o_acc; UNROLL as usize];
        for u in 0..UNROLL {
            let st_addr = if u == 0 {
                addr0
            } else {
                kb.add_u64_imm(addr0, u64::from(u * DV * 4))
            };
            addrs[u as usize] = st_addr;
            svs[u as usize] = kb.ld_global_f32(st_addr);
            let sk_addr = if u == 0 {
                sk_addr0
            } else {
                kb.add_u32_imm(sk_addr0, u * 4)
            };
            let sq_addr = if u == 0 {
                sq_addr0
            } else {
                kb.add_u32_imm(sq_addr0, u * 4)
            };
            kvs[u as usize] = kb.ld_shared_f32(sk_addr);
            qvs[u as usize] = kb.ld_shared_f32(sq_addr);
        }
        let mut s_news = [o_acc; UNROLL as usize];
        for u in 0..UNROLL as usize {
            let decayed = kb.mul_f32(decay, svs[u]);
            s_news[u] = kb.fma_f32(kvs[u], delta, decayed);
        }
        kb.if_then(p_nonnull, |kb| {
            for u in 0..UNROLL as usize {
                kb.st_global_f32(addrs[u], s_news[u]);
            }
        });
        for u in 0..UNROLL as usize {
            kb.fma_f32_into(o_acc, s_news[u], qvs[u], o_acc);
        }
    });

    // Store output o[b, h, dv].
    let out_addr = kb.global_addr_2d(out_ptr, bh, DV * 4, dv, 4);
    kb.st_global_f32(out_addr, o_acc);

    let (ptx, static_smem_bytes) = kb.finish();

    let mut dims = BTreeMap::new();
    dims.insert("slots".to_string(), dim_range(257, 2048, None));
    dims.insert("B".to_string(), dim_range(1, 256, None));
    dims.insert("H".to_string(), dim_eq(u64::from(NUM_HEADS)));
    dims.insert("D_k".to_string(), dim_eq(u64::from(DK)));
    dims.insert("D_v".to_string(), dim_eq(u64::from(DV)));

    let spec = OpSpec {
        op_name: "gated_delta_rule_step".to_string(),
        dims,
        params: vec![
            ParamSpec::Buffer {
                name: "state".to_string(),
                dtype: SpecDType::F32,
                shape: vec![
                    "slots".to_string(),
                    "H".to_string(),
                    "D_k".to_string(),
                    "D_v".to_string(),
                ],
                access: BufferAccess::InOut,
                null_slot_protected: true,
                elem_invariant: None,
                value_range: Some(ValueRange {
                    min: -0.5,
                    max: 0.5,
                }),
                tolerance: Some(ErrorTolerance {
                    abs_tol: 1e-2,
                    rel_tol: 0.0,
                    scale: Default::default(),
                }),
            },
            ParamSpec::Buffer {
                name: "slot_ids".to_string(),
                dtype: SpecDType::U32,
                shape: vec!["B".to_string()],
                access: BufferAccess::In,
                null_slot_protected: false,
                elem_invariant: Some(BufferElemInvariant::UniqueExcept { value: 0 }),
                value_range: Some(ValueRange {
                    min: 0.0,
                    max: 256.0,
                }),
                tolerance: None,
            },
            buf_param(
                "q",
                SpecDType::F32,
                &["B", "H", "D_k"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "k",
                SpecDType::F32,
                &["B", "H", "D_k"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "v",
                SpecDType::F32,
                &["B", "H", "D_v"],
                BufferAccess::In,
                Some((-0.5, 0.5)),
                None,
            ),
            buf_param(
                "g",
                SpecDType::F32,
                &["B", "H"],
                BufferAccess::In,
                Some((-4.0, 0.0)),
                None,
            ),
            buf_param(
                "beta",
                SpecDType::F32,
                &["B", "H"],
                BufferAccess::In,
                Some((0.0, 1.0)),
                None,
            ),
            buf_param(
                "out",
                SpecDType::F32,
                &["B", "H", "D_v"],
                BufferAccess::Out,
                None,
                Some(5e-2),
            ),
            scalar_dim("num_slots", "slots"),
        ],
        numerics: NumericsPolicy {
            mode: NumericsMode::ExactAlgebraic,
            min_acc_dtype: SpecDType::F32,
            require_finite: true,
            tolerance: None,
        },
        math: vec![
            TensorNode::Gather {
                out: "s_cur".to_string(),
                table: "state".to_string(),
                indices: "slot_ids".to_string(),
                axis: Some(0),
                batch_dims: 0,
            },
            TensorNode::Reshape {
                out: "k_4d".to_string(),
                input: "k".to_string(),
                shape: vec![
                    "B".to_string(),
                    "H".to_string(),
                    "D_k".to_string(),
                    "1".to_string(),
                ],
            },
            TensorNode::Reshape {
                out: "q_4d".to_string(),
                input: "q".to_string(),
                shape: vec![
                    "B".to_string(),
                    "H".to_string(),
                    "D_k".to_string(),
                    "1".to_string(),
                ],
            },
            TensorNode::Reshape {
                out: "g_4d".to_string(),
                input: "g".to_string(),
                shape: vec![
                    "B".to_string(),
                    "H".to_string(),
                    "1".to_string(),
                    "1".to_string(),
                ],
            },
            TensorNode::Reshape {
                out: "beta_3d".to_string(),
                input: "beta".to_string(),
                shape: vec!["B".to_string(), "H".to_string(), "1".to_string()],
            },
            TensorNode::Pointwise {
                out: "sk_prod".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["s_cur".to_string(), "k_4d".to_string()],
                const_f64: None,
            },
            TensorNode::Reduce {
                out: "sk".to_string(),
                input: "sk_prod".to_string(),
                kind: ReduceKind::Sum,
                eps: None,
                axis: Some(2),
                keepdims: false,
            },
            TensorNode::Pointwise {
                out: "err".to_string(),
                func: PointwiseOp::Sub,
                inputs: vec!["v".to_string(), "sk".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "delta".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["beta_3d".to_string(), "err".to_string()],
                const_f64: None,
            },
            TensorNode::Reshape {
                out: "delta_4d".to_string(),
                input: "delta".to_string(),
                shape: vec![
                    "B".to_string(),
                    "H".to_string(),
                    "1".to_string(),
                    "D_v".to_string(),
                ],
            },
            TensorNode::Pointwise {
                out: "decay".to_string(),
                func: PointwiseOp::Exp,
                inputs: vec!["g_4d".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "s_decayed".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["decay".to_string(), "s_cur".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "upd".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["k_4d".to_string(), "delta_4d".to_string()],
                const_f64: None,
            },
            TensorNode::Pointwise {
                out: "s_new".to_string(),
                func: PointwiseOp::Add,
                inputs: vec!["s_decayed".to_string(), "upd".to_string()],
                const_f64: None,
            },
            TensorNode::Scatter {
                out: "state".to_string(),
                base: "state".to_string(),
                indices: "slot_ids".to_string(),
                values: "s_new".to_string(),
                axis: 0,
                batch_dims: 0,
                mode: ScatterMode::Write,
                null_index: Some(0),
            },
            TensorNode::Pointwise {
                out: "oq_prod".to_string(),
                func: PointwiseOp::Mul,
                inputs: vec!["s_new".to_string(), "q_4d".to_string()],
                const_f64: None,
            },
            TensorNode::Reduce {
                out: "out".to_string(),
                input: "oq_prod".to_string(),
                kind: ReduceKind::Sum,
                eps: None,
                axis: Some(2),
                keepdims: false,
            },
        ],
    };

    let launch = LaunchBinding {
        entry: "k_gated_delta_rule_step".to_string(),
        target_sm: target_sm.to_string(),
        cuda_minor_version: 0,
        block: [DV, 1, 1],
        grid: ["H".to_string(), "B".to_string(), "1".to_string()],
        static_smem_bytes,
        dynamic_smem_bytes: 0,
        max_smem_limit: if target_sm == "sm_90a" {
            232_448
        } else {
            101_376
        },
        cluster_ctas: 1,
        non_portable_cluster_optin: false,
        pdl: false,
        pdl_dependent: Vec::new(),
        arg_map: vec![
            "state".to_string(),
            "slot_ids".to_string(),
            "q".to_string(),
            "k".to_string(),
            "v".to_string(),
            "g".to_string(),
            "beta".to_string(),
            "out".to_string(),
            "num_slots".to_string(),
        ],
        tensor_maps: BTreeMap::new(),
        multi_gpu: None,
    };

    SotaKernelArtifact {
        name: "gated_delta_rule_step",
        target_sm,
        ptx,
        spec,
        launch,
    }
}
