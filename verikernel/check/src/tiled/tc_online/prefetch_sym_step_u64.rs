//! Symbolic pure steppers for 64-bit parameter, WGMMA descriptor, and global
//! output address instructions, plus top-level `pf_step_pure_line`.
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_add::*;
use super::prefetch_sym_step_basic::*;
use super::prefetch_sym_step_bit::*;
use super::prefetch_sym_step_pred::*;
pub use super::prefetch_sym_step_u64_param::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

fn pf_step_or_b64(
    st: &PfSymFile,
    dst_rd: Reg64,
    src_rd: Reg64,
    imm64: u64,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } },
            *st,
            out->Some_0,
        ),
{
    let upper: u64 = (1u64 << 16) | (64u64 << 32) | (1u64 << 62);
    if (dst_rd.id as usize) >= st.rd.len() || (src_rd.id as usize) >= st.rd.len() || imm64
        != upper {
        return None;
    }
    let (region, slot_kind, stride, off) = match st.rd[src_rd.id as usize] {
        PfSymU64::GmmaWide { region, slot_kind, stride, off } if region == env.arena_region
            && stride == env.slot_stride && off % 128 == 0 && off < env.slot_stride => (
            region,
            slot_kind,
            stride,
            off,
        ),
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(
        dst_rd.id as usize,
        PfSymU64::GmmaDesc { region, slot_kind, stride, off, sub_off: 0 },
    );
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::OrB64Imm { dst_rd, src_rd, imm64 };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_rd(st, ac, th, iv, src_rd);
            let rg = placement::general_binding(l, place, region)->Some_0;
            let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
            let addr = (rg.base as int) + slot * (stride as int) + (off as int);
            assert(slot * (stride as int) + (off as int) < (ec.stages as int) * (stride as int))
                by (nonlinear_arith)
                requires
                    0 <= slot < ec.stages as int,
                    0 <= off < stride,
            ;
            let q = (stride as int) / 128;
            lemma_fundamental_div_mod(stride as int, 1024);
            assert(stride as int == 128 * q);
            assert(slot * (stride as int) == (slot * q) * 128) by (nonlinear_arith)
                requires
                    stride as int == 128 * q,
            ;
            lemma_fundamental_div_mod_converse(slot * (stride as int), 128, slot * q, 0);
            lemma_pf_gmma_desc_encode(addr);
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

fn pf_step_add_u64_imm(
    st: &PfSymFile,
    dst_rd: Reg64,
    lhs_rd: Reg64,
    imm64: u64,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (lhs_rd.id as usize) >= st.rd.len() {
        return None;
    }
    let (region, slot_kind, stride, off, sub_off) = match st.rd[lhs_rd.id as usize] {
        PfSymU64::GmmaDesc { region, slot_kind, stride, off, sub_off } if region == env.arena_region
            && stride == env.slot_stride && off % 128 == 0 && off < env.slot_stride && sub_off % 16
            == 0 && imm64 <= 8 && (sub_off as u64) + 16 * imm64 < 128 => (
            region,
            slot_kind,
            stride,
            off,
            sub_off,
        ),
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(
        dst_rd.id as usize,
        PfSymU64::GmmaDesc {
            region,
            slot_kind,
            stride,
            off,
            sub_off: sub_off + (16 * imm64) as u32,
        },
    );
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_rd(st, ac, th, iv, lhs_rd);
            let rg = placement::general_binding(l, place, region)->Some_0;
            let slot = pf_eval_slot(slot_kind, ec.stages, ec.iter);
            let addr = (rg.base as int) + slot * (stride as int) + (off as int);
            assert(slot * (stride as int) + (off as int) < (ec.stages as int) * (stride as int))
                by (nonlinear_arith)
                requires
                    0 <= slot < ec.stages as int,
                    0 <= off < stride,
            ;
            let q = (stride as int) / 128;
            lemma_fundamental_div_mod(stride as int, 1024);
            assert(stride as int == 128 * q);
            assert(slot * (stride as int) == (slot * q) * 128) by (nonlinear_arith)
                requires
                    stride as int == 128 * q,
            ;
            lemma_fundamental_div_mod_converse(slot * (stride as int), 128, slot * q, 0);
            lemma_pf_gmma_desc_shift(addr, sub_off as int, imm64);
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

fn pf_step_mul_wide(
    st: &PfSymFile,
    dst_rd: Reg64,
    lhs_r: Reg32,
    rhs_u32: U32Operand,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (lhs_r.id as usize) >= st.r.len() {
        return None;
    }
    let val = match (st.r[lhs_r.id as usize], rhs_u32) {
        (
            PfSymU32::FlatOut { tile_m, tile_n, r_extra, c_extra, stride_n },
            U32Operand::Imm { val: 2u32 },
        ) => PfSymU64::WideOut { tile_m, tile_n, r_extra, c_extra, stride_n },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(dst_rd.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_r(st, ac, th, iv, lhs_r);
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

fn pf_step_add_u64(
    st: &PfSymFile,
    dst_rd: Reg64,
    lhs_rd: Reg64,
    rhs_rd: Reg64,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(
            l,
            *env,
            FlatPtxLine::Inst { inst: KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } },
            *st,
            out->Some_0,
        ),
{
    if (dst_rd.id as usize) >= st.rd.len() || (lhs_rd.id as usize) >= st.rd.len() || (
    rhs_rd.id as usize) >= st.rd.len() {
        return None;
    }
    let val = match (st.rd[lhs_rd.id as usize], st.rd[rhs_rd.id as usize]) {
        (
            PfSymU64::PtrBuf(bid),
            PfSymU64::WideOut { tile_m, tile_n, r_extra, c_extra, stride_n },
        ) if env.num_threads == 32 && bid == env.out_buf && tile_m == env.tile_m && tile_n
            == env.tile_n && stride_n == env.n_val && r_extra <= 32 && c_extra <= 32 && r_extra + 8
            <= tile_m && c_extra + 7 <= tile_n => PfSymU64::GlobalOut {
            buf_id: bid,
            tile_m,
            tile_n,
            r_extra,
            c_extra,
            stride_n,
        },
        _ => return None,
    };
    let mut next = st.clone_file();
    next.rd.set(dst_rd.id as usize, val);
    proof {
        reveal(pf_pure_line_ok);
        let inst = KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd };
        assert forall|
            s: OpSpec,
            inp: InputState,
            place: Placement,
            ctx: ThreadContext,
            ec: PfEvalCtx,
            th: ThreadState,
            iv: IdealValues,
        |
            env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                PfAgreeCtx { l: *l, place, ctx, ec },
                th,
                iv,
            ) implies pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv) by {
            let ac = PfAgreeCtx { l: *l, place, ctx, ec };
            lemma_pf_agrees_dims(st, ac, th, iv);
            lemma_pf_agrees_rd(st, ac, th, iv, lhs_rd);
            lemma_pf_agrees_rd(st, ac, th, iv, rhs_rd);
            let r = (ctx.coords.cta_y as int) * (env.tile_m as int) + (ctx.coords.lane_id as int)
                / 4 + (val->GlobalOut_r_extra as int);
            let c = (ctx.coords.cta_x as int) * (env.tile_n as int) + 2 * ((
            ctx.coords.lane_id as int) % 4) + (val->GlobalOut_c_extra as int);
            assert(0 <= r < env.m_val as int && 0 <= c < env.n_val as int);
            assert(0 <= r * (env.n_val as int) + c && 2 * (r * (env.n_val as int) + c) < 2 * (
            env.m_val as int) * (env.n_val as int)) by (nonlinear_arith)
                requires
                    0 <= r < env.m_val as int,
                    0 <= c < env.n_val as int,
            ;
            assert(0 <= (ctx.params_u64[env.out_buf] as int) + 2 * (r * (env.n_val as int) + c)
                < 18446744073709551616);
            lemma_pf_agrees_set_rd(*st, next, ac, th, iv, dst_rd);
        }
    }
    Some(next)
}

/// Top-level symbolic pure line stepper combining all pure instruction families.
pub fn pf_step_pure_line(
    st: &PfSymFile,
    line: &FlatPtxLine,
    l: &CoreLaunch,
    env: &PfSymEnv,
) -> (out: Option<PfSymFile>)
    ensures
        out is Some ==> pf_pure_line_ok(l, *env, *line, *st, out->Some_0),
{
    match line {
        FlatPtxLine::Label { .. } => {
            let next = st.clone_file();
            proof {
                reveal(pf_pure_line_ok);
            }
            Some(next)
        },
        FlatPtxLine::Inst { inst } => {
            if let Some(n) = pf_step_basic(st, inst, l, env) {
                Some(n)
            } else if let Some(n) = pf_step_bit(st, inst, l, env) {
                Some(n)
            } else if let Some(n) = pf_step_add_mad(st, inst, l, env) {
                Some(n)
            } else if let Some(n) = pf_step_pred_selp(st, inst, l, env) {
                Some(n)
            } else {
                match *inst {
                    KernelInst::LoadParamU64 { dst_rd, param_id } => pf_step_ld_param_u64(
                        st,
                        dst_rd,
                        param_id,
                        l,
                        env,
                    ),
                    KernelInst::LoadParamTensorMap { dst_rd, param_id } => pf_step_ld_param_tma(
                        st,
                        dst_rd,
                        param_id,
                        l,
                        env,
                    ),
                    KernelInst::CvtU64U32 { dst_rd, src_r } => pf_step_cvt_u64(
                        st,
                        dst_rd,
                        src_r,
                        l,
                        env,
                    ),
                    KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => pf_step_or_b64(
                        st,
                        dst_rd,
                        src_rd,
                        imm64,
                        l,
                        env,
                    ),
                    KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => pf_step_add_u64_imm(
                        st,
                        dst_rd,
                        lhs_rd,
                        imm64,
                        l,
                        env,
                    ),
                    KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => pf_step_mul_wide(
                        st,
                        dst_rd,
                        lhs_r,
                        rhs_u32,
                        l,
                        env,
                    ),
                    KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => pf_step_add_u64(
                        st,
                        dst_rd,
                        lhs_rd,
                        rhs_rd,
                        l,
                        env,
                    ),
                    _ => None,
                }
            }
        },
        _ => None,
    }
}

} // verus!
