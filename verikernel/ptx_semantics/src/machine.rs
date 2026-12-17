//! Constructive GPU hardware model, structured-to-flat control-flow lowering, and proved
//! control-flow refinement for `verikernel-ptx-semantics`.
//!
//! Every definition in this module is 100% constructive (`open spec fn` + `proof fn`, zero
//! `axiom fn`, zero `uninterp spec fn`, zero `assume`, zero `external_body`) and verified under
//! `cargo verus verify --no-cheating`.
use crate::ir::*;
use verikernel_hardware_numerics::*;
use verikernel_spec_model::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Hardware Geometry, Arch Legality & Per-Instruction Register Checking
// ============================================================================
/// Hardware launch resource bounds checked against `HwNumericProfile.caps`.
pub open spec fn spec_launch_hw_bounds_ok(l: CoreLaunch, hw: HwNumericProfile) -> bool {
    let threads = (l.block[0] as nat) * (l.block[1] as nat) * (l.block[2] as nat);
    &&& 1 <= threads <= hw.caps.max_threads_per_cta
    &&& (l.static_smem_bytes as nat) + (l.dynamic_smem_bytes as nat) <= (
    hw.caps.max_smem_bytes as nat)
    &&& match l.maxnreg {
        Some(n) => 24 <= n <= hw.caps.max_regs_per_thread && n % 8 == 0,
        None => true,
    }
}

pub open spec fn spec_u32_op_regs_ok(op: U32Operand, p: &KernelProgram) -> bool {
    match op {
        U32Operand::Reg { reg } => reg.id < p.reg_r_count,
        U32Operand::Imm { .. } => true,
    }
}

pub open spec fn spec_f32_op_regs_ok(op: F32Operand, p: &KernelProgram) -> bool {
    match op {
        F32Operand::Reg { reg } => reg.id < p.reg_f_count,
        F32Operand::Bits { .. } => true,
    }
}

pub open spec fn spec_mbar_regs_ok(target: MbarTarget, p: &KernelProgram) -> bool {
    match target {
        MbarTarget::StaticRegion { .. } => true,
        MbarTarget::AddrReg { addr } => addr.id < p.reg_r_count,
    }
}

pub open spec fn spec_parity_regs_ok(parity: ParityOperand, p: &KernelProgram) -> bool {
    match parity {
        ParityOperand::Imm { .. } => true,
        ParityOperand::Reg { reg } => reg.id < p.reg_r_count,
    }
}

pub open spec fn spec_r_slice_ok(rs: Seq<Reg32>, p: &KernelProgram) -> bool {
    forall|i: int| 0 <= i < rs.len() ==> (#[trigger] rs[i]).id < p.reg_r_count
}

pub open spec fn spec_f_slice_ok(fs: Seq<RegF32>, p: &KernelProgram) -> bool {
    forall|i: int| 0 <= i < fs.len() ==> (#[trigger] fs[i]).id < p.reg_f_count
}

/// Checks that every register operand in `inst` is within `p`'s declared register counts and that
/// architecture-specific instructions (`wgmma`, `setmaxnreg`) are allowed by `hw.caps`.
pub open spec fn spec_inst_regs_and_arch_ok(
    inst: KernelInst,
    p: &KernelProgram,
    hw: HwNumericProfile,
) -> bool {
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. } => dst_r.id < p.reg_r_count,
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. } => dst_rd.id < p.reg_rd_count,
        KernelInst::MovU32 { dst_r, src_u32 } => {
            dst_r.id < p.reg_r_count && spec_u32_op_regs_ok(src_u32, p)
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            dst_f.id < p.reg_f_count && spec_f32_op_regs_ok(src_f32, p)
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            dst_r.id < p.reg_r_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(rhs_u32, p)
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            dst_r.id < p.reg_r_count && a_r.id < p.reg_r_count && spec_u32_op_regs_ok(b_u32, p)
                && c_r.id < p.reg_r_count
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
            dst_r.id < p.reg_r_count && lhs_r.id < p.reg_r_count && rhs_r.id < p.reg_r_count
        },
        KernelInst::ShlB32 { dst_r, src_r, .. }
        | KernelInst::ShrU32 { dst_r, src_r, .. }
        | KernelInst::AndB32 { dst_r, src_r, .. } => {
            dst_r.id < p.reg_r_count && src_r.id < p.reg_r_count
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            dst_r.id < p.reg_r_count && spec_u32_op_regs_ok(a_u32, p) && spec_u32_op_regs_ok(
                b_u32,
                p,
            ) && pred.id < p.reg_p_count
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            dst_rd.id < p.reg_rd_count && src_r.id < p.reg_r_count
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, .. } => {
            dst_rd.id < p.reg_rd_count && src_rd.id < p.reg_rd_count
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            dst_rd.id < p.reg_rd_count && lhs_rd.id < p.reg_rd_count && rhs_rd.id < p.reg_rd_count
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, .. } => {
            dst_rd.id < p.reg_rd_count && lhs_rd.id < p.reg_rd_count
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            dst_rd.id < p.reg_rd_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(
                rhs_u32,
                p,
            )
        },
        KernelInst::SetpU32 { dst_p, lhs_r, rhs_u32, .. } => {
            dst_p.id < p.reg_p_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(rhs_u32, p)
        },
        KernelInst::AddF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulF32 { dst_f, lhs_f, rhs_f32 } => {
            dst_f.id < p.reg_f_count && lhs_f.id < p.reg_f_count && spec_f32_op_regs_ok(rhs_f32, p)
        },
        KernelInst::SubF32 { dst_f, lhs_f, rhs_f } | KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            dst_f.id < p.reg_f_count && lhs_f.id < p.reg_f_count && rhs_f.id < p.reg_f_count
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            dst_f.id < p.reg_f_count && a_f.id < p.reg_f_count && b_f.id < p.reg_f_count && c_f.id
                < p.reg_f_count
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            dst_f.id < p.reg_f_count && spec_f32_op_regs_ok(a_f32, p) && b_f.id < p.reg_f_count
                && pred.id < p.reg_p_count
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f }
        | KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } => {
            dst_f.id < p.reg_f_count && src_f.id < p.reg_f_count
        },
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            dst_r.id < p.reg_r_count && hi_f.id < p.reg_f_count && lo_f.id < p.reg_f_count
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            dst_f.id < p.reg_f_count && addr_rd.id < p.reg_rd_count
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            addr_rd.id < p.reg_rd_count && val_f.id < p.reg_f_count
        },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => {
            dst_f.id < p.reg_f_count && tmp_h.id < p.reg_h_count && addr_rd.id < p.reg_rd_count
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
            addr_rd.id < p.reg_rd_count && tmp_h.id < p.reg_h_count && val_f.id < p.reg_f_count
        },
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, .. } => {
            addr_r.id < p.reg_r_count && dst_r4[0].id < p.reg_r_count && dst_r4[1].id
                < p.reg_r_count && dst_r4[2].id < p.reg_r_count && dst_r4[3].id < p.reg_r_count
        },
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, .. } => {
            addr_r.id < p.reg_r_count && vals_r4[0].id < p.reg_r_count && vals_r4[1].id
                < p.reg_r_count && vals_r4[2].id < p.reg_r_count && vals_r4[3].id < p.reg_r_count
        },
        KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => {
            desc_rd.id < p.reg_rd_count && dst_smem.id < p.reg_r_count && spec_r_slice_ok(
                coords@,
                p,
            ) && spec_mbar_regs_ok(mbar, p)
        },
        KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => {
            desc_rd.id < p.reg_rd_count && src_smem.id < p.reg_r_count && spec_r_slice_ok(
                coords@,
                p,
            )
        },
        KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::FenceMbarrierInitReleaseCluster => true,
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target } => spec_mbar_regs_ok(target, p),
        KernelInst::MbarrierWaitParity { target, parity, pred } => {
            spec_mbar_regs_ok(target, p) && spec_parity_regs_ok(parity, p) && pred.id
                < p.reg_p_count
        },
        KernelInst::SetMaxNReg { .. } => hw.caps.supports_setmaxnreg,
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
            d_f4[0].id < p.reg_f_count && d_f4[1].id < p.reg_f_count && d_f4[2].id < p.reg_f_count
                && d_f4[3].id < p.reg_f_count && a_r4[0].id < p.reg_r_count && a_r4[1].id
                < p.reg_r_count && a_r4[2].id < p.reg_r_count && a_r4[3].id < p.reg_r_count
                && b_r2[0].id < p.reg_r_count && b_r2[1].id < p.reg_r_count && c_f4[0].id
                < p.reg_f_count && c_f4[1].id < p.reg_f_count && c_f4[2].id < p.reg_f_count
                && c_f4[3].id < p.reg_f_count
        },
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => { hw.caps.supports_wgmma },
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, desc_a, desc_b, .. } => {
            hw.caps.supports_wgmma && spec_f_slice_ok(d_regs@, p) && desc_a.id < p.reg_rd_count
                && desc_b.id < p.reg_rd_count
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, .. } => {
            hw.caps.supports_wgmma && spec_f_slice_ok(d_regs@, p) && a_r4[0].id < p.reg_r_count
                && a_r4[1].id < p.reg_r_count && a_r4[2].id < p.reg_r_count && a_r4[3].id
                < p.reg_r_count && desc_b.id < p.reg_rd_count
        },
    }
}

/// Structural check that every statement and instruction in `body` uses in-bounds registers and
/// legal instructions for `hw`.
pub open spec fn spec_body_regs_and_arch_ok(
    body: Seq<KernelStmt>,
    p: &KernelProgram,
    hw: HwNumericProfile,
) -> bool
    decreases body,
{
    if body.len() == 0 {
        true
    } else {
        let head_ok = match body[0] {
            KernelStmt::Inst { inst, .. } => spec_inst_regs_and_arch_ok(inst, p, hw),
            KernelStmt::If { cond, then_body, else_body, .. } => {
                cond.id < p.reg_p_count && spec_body_regs_and_arch_ok(then_body@, p, hw)
                    && spec_body_regs_and_arch_ok(else_body@, p, hw)
            },
            KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
                iv.id < p.reg_r_count && limit.id < p.reg_r_count && cond_pred.id < p.reg_p_count
                    && step > 0 && spec_body_regs_and_arch_ok(loop_body@, p, hw)
            },
        };
        head_ok && spec_body_regs_and_arch_ok(body.skip(1), p, hw)
    }
}

/// Full hardware resource, register-count, and instruction-legality check for `(p, l, hw)`.
pub open spec fn spec_program_regs_and_arch_valid(
    p: &KernelProgram,
    l: &CoreLaunch,
    hw: HwNumericProfile,
) -> bool {
    &&& spec_reg_counts_valid(p)
    &&& spec_launch_hw_bounds_ok(*l, hw)
    &&& spec_body_regs_and_arch_ok(p.body@, p, hw)
}

// ============================================================================
// 2. Mathematical Output Specification & Quantitative Envelope Predicates
// ============================================================================
/// Abstract hardware floating-point element (finite exact rational or non-finite NaN/Inf).
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost enum HwFloat {
    Finite(SpecRat),
    NonFinite,
}

/// Global memory snapshot: element values and write counts per `(buf_id, coords)`.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct GpuGlobalState {
    pub val: spec_fn(u32, Seq<int>) -> HwFloat,
    pub write_count: spec_fn(u32, Seq<int>) -> nat,
}

/// In-bounds coordinate predicate for buffer `b` under dimension valuation `dim_env`.
pub open spec fn spec_coords_in_bounds(
    b: CoreBufferSpec,
    dim_env: spec_fn(u32) -> int,
    coords: Seq<int>,
) -> bool {
    coords.len() == b.dims@.len() && forall|a: int|
        0 <= a < b.dims@.len() ==> 0 <= #[trigger] coords[a] < spec_eval_dim_expr(
            b.dims@[a],
            dim_env,
        )
}

/// Legal caller input state: all dimensions satisfy `s.dims`, all readable buffers contain finite
/// values within their declared `value_range`, and initial write counts are zero.
pub open spec fn spec_valid_inputs(
    s: CoreOpSpec,
    dim_env: spec_fn(u32) -> int,
    init: GpuGlobalState,
) -> bool {
    &&& spec_dim_env_valid(s, dim_env)
    &&& (forall|bi: int, coords: Seq<int>|
        #![trigger s.buffers@[bi], (init.write_count)(s.buffers@[bi].buf_id, coords)]
        0 <= bi < s.buffers@.len() ==> {
            let b = s.buffers@[bi];
            &&& (init.write_count)(b.buf_id, coords) == 0nat
            &&& (!b.writable && spec_coords_in_bounds(b, dim_env, coords) ==> {
                match (init.val)(b.buf_id, coords) {
                    HwFloat::Finite(r) => rat_wf(r) && match b.value_range {
                        Some(vr) => rat_le(dy_to_rat(vr.lo), r) && rat_le(r, dy_to_rat(vr.hi)),
                        None => true,
                    },
                    HwFloat::NonFinite => false,
                }
            })
        })
}

pub open spec fn spec_unwrap_finite(v: HwFloat) -> SpecRat {
    match v {
        HwFloat::Finite(r) => r,
        HwFloat::NonFinite => rat_zero(),
    }
}

/// Positive, monotonic, homomorphic real exponential oracle used for causal attention semantics.
pub open spec fn spec_exp_oracle_wf(exp_fn: spec_fn(SpecRat) -> SpecRat) -> bool {
    &&& (forall|x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] exp_fn(x)) && rat_lt(rat_zero(), exp_fn(x)))
    &&& rat_eq(exp_fn(rat_zero()), rat_one())
    &&& (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_le(x, y) ==> rat_le(
            #[trigger] exp_fn(x),
            #[trigger] exp_fn(y),
        ))
    &&& (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) ==> rat_eq(
            exp_fn(rat_add(x, y)),
            rat_mul(#[trigger] exp_fn(x), #[trigger] exp_fn(y)),
        ))
}

/// Ideal mathematical `(exact, magnitude)` value for `CoreOpSpec` at output coordinate `coords`.
pub open spec fn spec_ideal_output_at(
    s: CoreOpSpec,
    dim_env: spec_fn(u32) -> int,
    init: GpuGlobalState,
    exp_fn: spec_fn(SpecRat) -> SpecRat,
    coords: Seq<int>,
) -> (SpecRat, SpecRat) {
    match s.op {
        CoreOpKind::Contract { lhs_buf, rhs_buf, k_dim, transpose_rhs, .. } => {
            let lhs = |r: int, c: int| spec_unwrap_finite((init.val)(lhs_buf, seq![r, c]));
            let rhs = |r: int, c: int| spec_unwrap_finite((init.val)(rhs_buf, seq![r, c]));
            let k_len = if dim_env(k_dim) >= 0 {
                dim_env(k_dim) as nat
            } else {
                0nat
            };
            (
                spec_ideal_contract_sum(lhs, rhs, transpose_rhs, coords[0], coords[1], k_len),
                spec_ideal_contract_mag(lhs, rhs, transpose_rhs, coords[0], coords[1], k_len),
            )
        },
        CoreOpKind::CausalGqaAttention { q_buf, k_buf, v_buf, gqa_group, head_dim, scale, .. } => {
            let b = coords[0];
            let h_q = coords[1];
            let i = coords[2];
            let d = coords[3];
            let h_kv = if gqa_group == 0 {
                0
            } else {
                h_q / (gqa_group as int)
            };
            let hd = if dim_env(head_dim) >= 0 {
                dim_env(head_dim) as nat
            } else {
                0nat
            };
            let q_row = |_r: int, c: int| spec_unwrap_finite((init.val)(q_buf, seq![b, h_q, i, c]));
            let k_mat = |j: int, c: int| spec_unwrap_finite((init.val)(k_buf, seq![b, h_kv, j, c]));
            let weights = |j: int|
                exp_fn(
                    rat_mul(
                        dy_to_rat(scale),
                        spec_ideal_contract_sum(q_row, k_mat, true, 0, j, hd),
                    ),
                );
            let vals = |j: int| spec_unwrap_finite((init.val)(v_buf, seq![b, h_kv, j, d]));
            let qi = if i >= 0 {
                i as nat
            } else {
                0nat
            };
            let exact = spec_ideal_causal_attn_ratio(weights, vals, qi);
            (exact, rat_abs(exact))
        },
        CoreOpKind::ElementwiseScaleAdd { in_a_buf, in_b_buf, scale, .. } => {
            let a = spec_unwrap_finite((init.val)(in_a_buf, seq![coords[0]]));
            let b = match in_b_buf {
                Some(bid) => Some(spec_unwrap_finite((init.val)(bid, seq![coords[0]]))),
                None => None,
            };
            let exact = spec_ideal_elementwise(a, b, scale);
            (exact, rat_abs(exact))
        },
    }
}

/// Concrete pointwise tolerance satisfaction for every value enclosed by `env`.
pub open spec fn spec_envelope_satisfies_tolerance(
    env: CoreErrorEnvelope,
    tol: CoreTolerance,
) -> bool {
    env_wf(env) && forall|h: SpecRat, x: SpecRat, m: SpecRat| #[trigger]
        env_sound(env, h, x, m) ==> spec_tolerance_satisfied(tol, h, x, m)
}

/// Concrete finiteness enclosure: every hardware value in `env` lies within `hw.f32_max_finite`.
pub open spec fn spec_envelope_finite(env: CoreErrorEnvelope, hw: HwNumericProfile) -> bool {
    let ideal_max = rat_max(rat_abs(dy_to_rat(env.ideal_lo)), rat_abs(dy_to_rat(env.ideal_hi)));
    env_wf(env) && rat_le(
        rat_add(ideal_max, dy_to_rat(env.max_abs_err)),
        dy_to_rat(hw.f32_max_finite),
    )
}

/// Concrete buffer-tolerance satisfaction for `s`'s output buffer under `env` and `hw`.
pub open spec fn spec_output_envelope_ok(
    s: CoreOpSpec,
    hw: HwNumericProfile,
    env: CoreErrorEnvelope,
) -> bool {
    &&& env_wf(env)
    &&& (!s.require_finite || spec_envelope_finite(env, hw))
    &&& (forall|bi: int|
        0 <= bi < s.buffers@.len() ==> {
            let b = #[trigger] s.buffers@[bi];
            b.writable && b.buf_id == spec_output_buf_id(s.op) ==> match b.tolerance {
                Some(tol) => spec_envelope_satisfies_tolerance(env, tol),
                None => true,
            }
        })
}

/// Hardware-grounded causal attention denominator lower bound (blocks FP32 softmax underflow):
/// `0 < l_min <= 1 - (ex2_approx_rel + ex2_approx_abs)`.
pub open spec fn spec_attn_denom_lb_valid(hw: HwNumericProfile, l_min: CoreDy) -> bool {
    &&& l_min.m > 0
    &&& rat_lt(rat_zero(), dy_to_rat(l_min))
    &&& rat_le(
        dy_to_rat(l_min),
        rat_sub(rat_one(), rat_add(dy_to_rat(hw.ex2_approx_rel), dy_to_rat(hw.ex2_approx_abs))),
    )
}

/// Non-empty output tensor and launch grid domain for every valid dimension valuation.
pub open spec fn spec_output_domain_valid(s: CoreOpSpec, l: CoreLaunch) -> bool {
    forall|dim_env: spec_fn(u32) -> int|
        spec_dim_env_valid(s, dim_env) ==> {
            &&& spec_eval_dim_expr(l.grid[0], dim_env) > 0
            &&& spec_eval_dim_expr(l.grid[1], dim_env) > 0
            &&& spec_eval_dim_expr(l.grid[2], dim_env) > 0
            &&& forall|bi: int|
                0 <= bi < s.buffers@.len() ==> {
                    let b = #[trigger] s.buffers@[bi];
                    b.writable && b.buf_id == spec_output_buf_id(s.op) ==> forall|a: int|
                        0 <= a < b.dims@.len() ==> spec_eval_dim_expr(
                            #[trigger] b.dims@[a],
                            dim_env,
                        ) > 0
                }
        }
}

/// Desired post-execution mathematical contract on a concrete final global memory state.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost enum ExecOutcome {
    SafeTerminated(GpuGlobalState),
    FaultOrDiverge,
}

pub open spec fn spec_outcome_satisfies_op_spec(
    s: CoreOpSpec,
    dim_env: spec_fn(u32) -> int,
    init: GpuGlobalState,
    exp_fn: spec_fn(SpecRat) -> SpecRat,
    outcome: ExecOutcome,
) -> bool {
    match outcome {
        ExecOutcome::FaultOrDiverge => false,
        ExecOutcome::SafeTerminated(final_gmem) => {
            forall|bi: int, coords: Seq<int>|
                #![trigger s.buffers@[bi], (final_gmem.write_count)(s.buffers@[bi].buf_id, coords)]
                0 <= bi < s.buffers@.len() ==> {
                    let b = s.buffers@[bi];
                    let wc = (final_gmem.write_count)(b.buf_id, coords);
                    if !b.writable {
                        wc == 0nat
                    } else if b.buf_id == spec_output_buf_id(s.op) {
                        if spec_coords_in_bounds(b, dim_env, coords) {
                            &&& wc == 1nat
                            &&& match (final_gmem.val)(b.buf_id, coords) {
                                HwFloat::Finite(hw_val) => {
                                    rat_wf(hw_val) && match b.tolerance {
                                        Some(tol) => {
                                            let (exact, mag) = spec_ideal_output_at(
                                                s,
                                                dim_env,
                                                init,
                                                exp_fn,
                                                coords,
                                            );
                                            spec_tolerance_satisfied(tol, hw_val, exact, mag)
                                        },
                                        None => true,
                                    }
                                },
                                HwFloat::NonFinite => !s.require_finite,
                            }
                        } else {
                            wc == 0nat
                        }
                    } else {
                        wc == 0nat
                    }
                }
        },
    }
}

// ============================================================================
// 3. Structured-to-Flat Control-Flow Lowering Spec (Theorem 2)
// ============================================================================
/// Exact fresh-label count required to lower a statement sequence.
pub open spec fn spec_label_need(body: Seq<KernelStmt>) -> nat
    decreases body,
{
    if body.len() == 0 {
        0nat
    } else {
        let head = match body[0] {
            KernelStmt::Inst { inst, .. } => match inst {
                KernelInst::MbarrierWaitParity { .. } => 1nat,
                _ => 0nat,
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let extra = if else_body@.len() == 0 {
                    1nat
                } else {
                    2nat
                };
                extra + spec_label_need(then_body@) + spec_label_need(else_body@)
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => 2nat + spec_label_need(loop_body@),
        };
        head + spec_label_need(body.skip(1))
    }
}

/// Canonical flat lowering of `body` starting from label counter `start` (`>= 1`).
pub open spec fn spec_lower_body(body: Seq<KernelStmt>, start: nat) -> Seq<FlatPtxLine>
    decreases body,
{
    if body.len() == 0 {
        Seq::empty()
    } else {
        let (first, need) = match body[0] {
            KernelStmt::Inst { inst, .. } => match inst {
                KernelInst::MbarrierWaitParity { target, parity, pred } => (
                    seq![
                        FlatPtxLine::Label { id: start as u32 },
                        FlatPtxLine::Inst {
                            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                        },
                        FlatPtxLine::BranchIf { pred, negated: true, target_label: start as u32 },
                    ],
                    1nat,
                ),
                other => (seq![FlatPtxLine::Inst { inst: other }], 0nat),
            },
            KernelStmt::If { cond, then_body, else_body, .. } => {
                if else_body@.len() == 0 {
                    let end_lbl = start as u32;
                    let t_need = spec_label_need(then_body@);
                    (
                        seq![
                            FlatPtxLine::BranchIf {
                                pred: cond,
                                negated: true,
                                target_label: end_lbl,
                            },
                        ] + spec_lower_body(then_body@, start + 1) + seq![
                            FlatPtxLine::Label { id: end_lbl },
                        ],
                        1nat + t_need,
                    )
                } else {
                    let else_lbl = start as u32;
                    let end_lbl = (start + 1) as u32;
                    let t_need = spec_label_need(then_body@);
                    let e_need = spec_label_need(else_body@);
                    (
                        seq![
                            FlatPtxLine::BranchIf {
                                pred: cond,
                                negated: true,
                                target_label: else_lbl,
                            },
                        ] + spec_lower_body(then_body@, start + 2) + seq![
                            FlatPtxLine::Branch { target_label: end_lbl },
                            FlatPtxLine::Label { id: else_lbl },
                        ] + spec_lower_body(else_body@, start + 2 + t_need) + seq![
                            FlatPtxLine::Label { id: end_lbl },
                        ],
                        2nat + t_need + e_need,
                    )
                }
            },
            KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
                let hdr_lbl = start as u32;
                let exit_lbl = (start + 1) as u32;
                let b_need = spec_label_need(loop_body@);
                (
                    seq![
                        FlatPtxLine::Label { id: hdr_lbl },
                        FlatPtxLine::Inst {
                            inst: KernelInst::SetpU32 {
                                dst_p: cond_pred,
                                op: CmpOp::Lt,
                                lhs_r: iv,
                                rhs_u32: U32Operand::Reg { reg: limit },
                            },
                        },
                        FlatPtxLine::BranchIf {
                            pred: cond_pred,
                            negated: true,
                            target_label: exit_lbl,
                        },
                    ] + spec_lower_body(loop_body@, start + 2) + seq![
                        FlatPtxLine::Inst {
                            inst: KernelInst::AddU32 {
                                dst_r: iv,
                                lhs_r: iv,
                                rhs_u32: U32Operand::Imm { val: step },
                            },
                        },
                        FlatPtxLine::Branch { target_label: hdr_lbl },
                        FlatPtxLine::Label { id: exit_lbl },
                    ],
                    2nat + b_need,
                )
            },
        };
        first + spec_lower_body(body.skip(1), start + need)
    }
}

// Vec equality in Verus includes allocation identity. Compare every operand by value instead.
pub open spec fn spec_vec_value<T>(s: Seq<T>) -> Vec<T> {
    choose|v: Vec<T>| v@ == s
}

pub open spec fn spec_inst_value(inst: KernelInst) -> KernelInst {
    match inst {
        KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords,
            mbar,
        } => KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords: spec_vec_value(coords@),
            mbar,
        },
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => KernelInst::TmaStoreS2G {
            map_id,
            desc_rd,
            coords: spec_vec_value(coords@),
            src_smem,
        },
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: spec_vec_value(d_regs@),
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        },
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs,
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: spec_vec_value(d_regs@),
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        },
        _ => inst,
    }
}

pub open spec fn spec_line_value(line: FlatPtxLine) -> FlatPtxLine {
    match line {
        FlatPtxLine::Inst { inst } => FlatPtxLine::Inst { inst: spec_inst_value(inst) },
        _ => line,
    }
}

pub open spec fn spec_line_values(lines: Seq<FlatPtxLine>) -> Seq<FlatPtxLine> {
    lines.map_values(|line| spec_line_value(line))
}

/// Exact structural refinement between structured `KernelProgram` and lowered `VerifiedPtxModule`.
pub open spec fn spec_ast_refines_program(
    launch: CoreLaunch,
    prog: KernelProgram,
    flat: VerifiedPtxModule,
) -> bool {
    &&& flat.target_arch == launch.target_arch
    &&& flat.entry_name@ =~= launch.entry_name@
    &&& flat.maxnreg == launch.maxnreg
    &&& flat.reg_p == prog.reg_p_count
    &&& flat.reg_h == prog.reg_h_count
    &&& flat.reg_r == prog.reg_r_count
    &&& flat.reg_rd == prog.reg_rd_count
    &&& flat.reg_f == prog.reg_f_count
    &&& 1 + spec_label_need(prog.body@) <= u32::MAX as nat
    &&& flat.next_label as nat == 1 + spec_label_need(prog.body@)
    &&& spec_line_values(flat.lines@) =~= spec_line_values(
        spec_lower_body(prog.body@, 1nat) + seq![FlatPtxLine::Ret],
    )
}

// ============================================================================
// 4. Constructive Label Disjointness & Control-Flow Operational Semantics
// ============================================================================
/// Every `FlatPtxLine::Label { id }` in `lines` lies strictly within `[lo, hi)`.
pub open spec fn spec_labels_in_range(lines: Seq<FlatPtxLine>, lo: nat, hi: nat) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Label { id } => lo <= (id as nat) < hi,
            _ => true,
        }
}

/// Every `FlatPtxLine::Label { id }` in `lines` is pairwise unique.
pub open spec fn spec_labels_unique(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < lines.len() ==> match (#[trigger] lines[i], #[trigger] lines[j]) {
            (FlatPtxLine::Label { id: a }, FlatPtxLine::Label { id: b }) => a != b,
            _ => true,
        }
}

/// Every `Branch` / `BranchIf` target label in `lines` resolves to a unique `Label` in `lines`.
pub open spec fn spec_branches_well_scoped(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => {
                exists|j: int|
                    0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                        id: target_label,
                    })
            },
            _ => true,
        }
}

/// Concatenation preserves label disjointness and branch scoping across disjoint label ranges.
proof fn lemma_concat_labels(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, lo: nat, mid: nat, hi: nat)
    requires
        lo <= mid <= hi,
        spec_labels_in_range(a, lo, mid),
        spec_labels_unique(a),
        spec_branches_well_scoped(a),
        spec_labels_in_range(b, mid, hi),
        spec_labels_unique(b),
        spec_branches_well_scoped(b),
    ensures
        spec_labels_in_range(a + b, lo, hi),
        spec_labels_unique(a + b),
        spec_branches_well_scoped(a + b),
{
    let c = a + b;
    assert forall|i: int| 0 <= i < c.len() implies match #[trigger] c[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < c.len() && #[trigger] c[j] == (FlatPtxLine::Label { id: target_label }),
        _ => true,
    } by {
        if i < a.len() {
            match a[i] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < a.len() && #[trigger] a[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(c[j0] == a[j0]);
                },
                _ => {},
            }
        } else {
            let k = i - a.len();
            match b[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < b.len() && #[trigger] b[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(c[a.len() + j0] == b[j0]);
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_if_no_else_labels(cond: Pred, tb: Seq<FlatPtxLine>, start: nat, t_need: nat)
    requires
        start + 1 + t_need <= u32::MAX as nat,
        spec_labels_in_range(tb, start + 1, start + 1 + t_need),
        spec_labels_unique(tb),
        spec_branches_well_scoped(tb),
    ensures
        ({
            let end_lbl = start as u32;
            let block = seq![
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl },
            ] + tb + seq![FlatPtxLine::Label { id: end_lbl }];
            &&& spec_labels_in_range(block, start, start + 1 + t_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let end_lbl = start as u32;
    let block = seq![FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl }]
        + tb + seq![FlatPtxLine::Label { id: end_lbl }];
    let end_idx: int = 1 + tb.len() as int;
    assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 0 {
            assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
        } else if i < end_idx {
            let k = i - 1;
            match tb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < tb.len() && #[trigger] tb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[1 + j0] == tb[j0]);
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_if_with_else_labels(
    cond: Pred,
    tb: Seq<FlatPtxLine>,
    eb: Seq<FlatPtxLine>,
    start: nat,
    t_need: nat,
    e_need: nat,
)
    requires
        start + 2 + t_need + e_need <= u32::MAX as nat,
        spec_labels_in_range(tb, start + 2, start + 2 + t_need),
        spec_labels_unique(tb),
        spec_branches_well_scoped(tb),
        spec_labels_in_range(eb, start + 2 + t_need, start + 2 + t_need + e_need),
        spec_labels_unique(eb),
        spec_branches_well_scoped(eb),
    ensures
        ({
            let else_lbl = start as u32;
            let end_lbl = (start + 1) as u32;
            let block = seq![
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl },
            ] + tb + seq![
                FlatPtxLine::Branch { target_label: end_lbl },
                FlatPtxLine::Label { id: else_lbl },
            ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
            &&& spec_labels_in_range(block, start, start + 2 + t_need + e_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let else_lbl = start as u32;
    let end_lbl = (start + 1) as u32;
    let block = seq![FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl }]
        + tb + seq![
        FlatPtxLine::Branch { target_label: end_lbl },
        FlatPtxLine::Label { id: else_lbl },
    ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
    let bra_idx: int = 1 + tb.len() as int;
    let else_idx: int = bra_idx + 1;
    let eb_start: int = else_idx + 1;
    let end_idx: int = eb_start + eb.len() as int;
    assert(block[else_idx] == (FlatPtxLine::Label { id: else_lbl }));
    assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 0 {
            assert(block[else_idx] == (FlatPtxLine::Label { id: else_lbl }));
        } else if i < bra_idx {
            let k = i - 1;
            match tb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < tb.len() && #[trigger] tb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[1 + j0] == tb[j0]);
                },
                _ => {},
            }
        } else if i == bra_idx {
            assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
        } else if i >= eb_start && i < end_idx {
            let k = i - eb_start;
            match eb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < eb.len() && #[trigger] eb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[eb_start + j0] == eb[j0]);
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_while_labels(
    iv: Reg32,
    limit: Reg32,
    step: u32,
    cond_pred: Pred,
    lb: Seq<FlatPtxLine>,
    start: nat,
    b_need: nat,
)
    requires
        start + 2 + b_need <= u32::MAX as nat,
        spec_labels_in_range(lb, start + 2, start + 2 + b_need),
        spec_labels_unique(lb),
        spec_branches_well_scoped(lb),
    ensures
        ({
            let hdr_lbl = start as u32;
            let exit_lbl = (start + 1) as u32;
            let block = seq![
                FlatPtxLine::Label { id: hdr_lbl },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: cond_pred,
                        op: CmpOp::Lt,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Reg { reg: limit },
                    },
                },
                FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
            ] + lb + seq![
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: iv,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Imm { val: step },
                    },
                },
                FlatPtxLine::Branch { target_label: hdr_lbl },
                FlatPtxLine::Label { id: exit_lbl },
            ];
            &&& spec_labels_in_range(block, start, start + 2 + b_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let hdr_lbl = start as u32;
    let exit_lbl = (start + 1) as u32;
    let block = seq![
        FlatPtxLine::Label { id: hdr_lbl },
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: cond_pred,
                op: CmpOp::Lt,
                lhs_r: iv,
                rhs_u32: U32Operand::Reg { reg: limit },
            },
        },
        FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
    ] + lb + seq![
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: iv,
                lhs_r: iv,
                rhs_u32: U32Operand::Imm { val: step },
            },
        },
        FlatPtxLine::Branch { target_label: hdr_lbl },
        FlatPtxLine::Label { id: exit_lbl },
    ];
    let lb_end: int = 3 + lb.len() as int;
    let exit_idx: int = lb_end + 2;
    assert(block[0] == (FlatPtxLine::Label { id: hdr_lbl }));
    assert(block[exit_idx] == (FlatPtxLine::Label { id: exit_lbl }));
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 2 {
            assert(block[exit_idx] == (FlatPtxLine::Label { id: exit_lbl }));
        } else if i >= 3 && i < lb_end {
            let k = i - 3;
            match lb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < lb.len() && #[trigger] lb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[3 + j0] == lb[j0]);
                },
                _ => {},
            }
        } else if i == lb_end + 1 {
            assert(block[0] == (FlatPtxLine::Label { id: hdr_lbl }));
        }
    }
}

/// Proved structural theorem: `spec_lower_body(body, start)` allocates strictly unique labels in
/// `[start, start + spec_label_need(body))` and resolves every branch target inside `lines`.
pub proof fn lemma_lower_body_labels_unique_and_scoped(body: Seq<KernelStmt>, start: nat)
    requires
        start + spec_label_need(body) <= u32::MAX as nat,
    ensures
        spec_labels_in_range(spec_lower_body(body, start), start, start + spec_label_need(body)),
        spec_labels_unique(spec_lower_body(body, start)),
        spec_branches_well_scoped(spec_lower_body(body, start)),
    decreases body,
{
    if body.len() == 0 {
        return;
    }
    let tail = body.skip(1);
    let end = start + spec_label_need(body);
    match body[0] {
        KernelStmt::Inst { inst, .. } => match inst {
            KernelInst::MbarrierWaitParity { target, parity, pred } => {
                let first = seq![
                    FlatPtxLine::Label { id: start as u32 },
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                    },
                    FlatPtxLine::BranchIf { pred, negated: true, target_label: start as u32 },
                ];
                assert(first[0] == (FlatPtxLine::Label { id: start as u32 }));
                let rest = spec_lower_body(tail, start + 1);
                lemma_lower_body_labels_unique_and_scoped(tail, start + 1);
                lemma_concat_labels(first, rest, start, start + 1, end);
            },
            other => {
                let first = seq![FlatPtxLine::Inst { inst: other }];
                let rest = spec_lower_body(tail, start);
                lemma_lower_body_labels_unique_and_scoped(tail, start);
                lemma_concat_labels(first, rest, start, start, end);
            },
        },
        KernelStmt::If { cond, then_body, else_body, .. } => {
            if else_body@.len() == 0 {
                let end_lbl = start as u32;
                let t_need = spec_label_need(then_body@);
                let tb = spec_lower_body(then_body@, start + 1);
                let mid = start + 1 + t_need;
                lemma_lower_body_labels_unique_and_scoped(then_body@, start + 1);
                lemma_if_no_else_labels(cond, tb, start, t_need);
                let first = seq![
                    FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl },
                ] + tb + seq![FlatPtxLine::Label { id: end_lbl }];
                let rest = spec_lower_body(tail, mid);
                lemma_lower_body_labels_unique_and_scoped(tail, mid);
                lemma_concat_labels(first, rest, start, mid, end);
            } else {
                let else_lbl = start as u32;
                let end_lbl = (start + 1) as u32;
                let t_need = spec_label_need(then_body@);
                let e_need = spec_label_need(else_body@);
                let tb = spec_lower_body(then_body@, start + 2);
                let eb = spec_lower_body(else_body@, start + 2 + t_need);
                let mid = start + 2 + t_need + e_need;
                lemma_lower_body_labels_unique_and_scoped(then_body@, start + 2);
                lemma_lower_body_labels_unique_and_scoped(else_body@, start + 2 + t_need);
                lemma_if_with_else_labels(cond, tb, eb, start, t_need, e_need);
                let first = seq![
                    FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl },
                ] + tb + seq![
                    FlatPtxLine::Branch { target_label: end_lbl },
                    FlatPtxLine::Label { id: else_lbl },
                ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
                let rest = spec_lower_body(tail, mid);
                lemma_lower_body_labels_unique_and_scoped(tail, mid);
                lemma_concat_labels(first, rest, start, mid, end);
            }
        },
        KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
            let hdr_lbl = start as u32;
            let exit_lbl = (start + 1) as u32;
            let b_need = spec_label_need(loop_body@);
            let lb = spec_lower_body(loop_body@, start + 2);
            let mid = start + 2 + b_need;
            lemma_lower_body_labels_unique_and_scoped(loop_body@, start + 2);
            lemma_while_labels(iv, limit, step, cond_pred, lb, start, b_need);
            let first = seq![
                FlatPtxLine::Label { id: hdr_lbl },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: cond_pred,
                        op: CmpOp::Lt,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Reg { reg: limit },
                    },
                },
                FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
            ] + lb + seq![
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: iv,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Imm { val: step },
                    },
                },
                FlatPtxLine::Branch { target_label: hdr_lbl },
                FlatPtxLine::Label { id: exit_lbl },
            ];
            let rest = spec_lower_body(tail, mid);
            lemma_lower_body_labels_unique_and_scoped(tail, mid);
            lemma_concat_labels(first, rest, start, mid, end);
        },
    }
}

/// Corollary for full `VerifiedPtxModule`: every label is unique and every branch resolves.
pub proof fn lemma_ast_refines_labels_unique_and_scoped(
    launch: CoreLaunch,
    prog: KernelProgram,
    flat: VerifiedPtxModule,
)
    requires
        spec_ast_refines_program(launch, prog, flat),
    ensures
        spec_labels_unique(flat.lines@),
        spec_branches_well_scoped(flat.lines@),
        flat.lines@.len() > 0 && flat.lines@.last() == FlatPtxLine::Ret,
{
    let body_lines = spec_lower_body(prog.body@, 1nat);
    lemma_lower_body_labels_unique_and_scoped(prog.body@, 1nat);
    let ret = seq![FlatPtxLine::Ret];
    let expected = body_lines + ret;
    assert(flat.lines@.len() == expected.len());
    assert forall|i: int|
        0 <= i < flat.lines@.len() && (!(#[trigger] flat.lines@[i] is Inst) || !(
        expected[i] is Inst)) implies flat.lines@[i] == expected[i] by {
        assert(spec_line_values(flat.lines@)[i] == spec_line_values(expected)[i]);
        assert(spec_line_value(flat.lines@[i]) == spec_line_value(expected[i]));
    }
    assert forall|i: int, j: int| 0 <= i < j < flat.lines@.len() implies match (#[trigger]
        flat.lines@[i],
        #[trigger] flat.lines@[j],
    ) {
        (FlatPtxLine::Label { id: a }, FlatPtxLine::Label { id: b }) => a != b,
        _ => true,
    } by {
        if j < body_lines.len() {
            assert(expected[i] == body_lines[i] && expected[j] == body_lines[j]);
        }
    }
    assert(expected[body_lines.len() as int] == FlatPtxLine::Ret);
    assert(flat.lines@.last() == FlatPtxLine::Ret);
    assert forall|i: int| 0 <= i < flat.lines@.len() implies match #[trigger] flat.lines@[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < flat.lines@.len() && #[trigger] flat.lines@[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i < body_lines.len() {
            assert(expected[i] == body_lines[i]);
            match body_lines[i] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < body_lines.len() && #[trigger] body_lines[j] == (
                        FlatPtxLine::Label { id: target_label });
                    assert(expected[j0] == body_lines[j0]);
                    assert(flat.lines@[j0] == body_lines[j0]);
                },
                _ => {},
            }
        }
    }
}

} // verus!
