//! Single-thread `ex2`, causal-zero `mask2`, local+pair+quad sum, `l0/l1`
//! update, canonical `TcBf16TileStep` assembly, and `CvtRnBf16x2F32` weight
//! packing (`ex2_pc .. stage2_pc`) across Hopper (`Wgmma`) and Blackwell (`MmaSync`).
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_lane::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::error_p_bf16::*;
use super::error_p_ex2::*;
use super::error_p_hw::*;
use super::error_p_weight::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::hardware_packed as hw_pk_proofs;
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Canonical unique BF16 code for a finite castable F32 weight `pf`.
pub open spec fn tc_canon_bf16(arch: TargetArch, pf: int) -> u16 {
    (choose|pb: int| #[trigger] cvt_rn_bf16_f32(arch, pf).allows(pb)) as u16
}

/// Prove `tc_bf16_weight_pair_ok` for an `ex2`-derived F32 weight `pf` and its unique BF16 code.
pub proof fn lemma_canon_bf16_weight_pair(
    ctx: TcCtaCtx,
    rv: TcStage1RowVecs,
    row: int,
    j: int,
    m_new: int,
    pf: int,
)
    requires
        ctx.wf(),
        rv.valid(),
        0 <= j < rv.base.seq_len && rv.base.active[j] == (j <= row),
        rv.d_head == ctx.geo().feat_dim && rv.base.arch == ctx.l.target_arch,
        rv.base.dots[j] == ctx.row_dot(row, j),
        Storage::F32.finite(m_new) && -16real <= Storage::F32.decode(m_new) <= 16real,
        j <= row ==> Storage::F32.decode(rv.base.scores[j]) <= Storage::F32.decode(m_new) && (
        exists|d: int, a: int| #[trigger]
            sub_rn_f32(ctx.l.target_arch, rv.base.scores[j], m_new).allows(d)
                && #[trigger] mul_rn_f32(ctx.l.target_arch, d, TC_INV_LOG2 as int).allows(a)
                && ex2_approx_ftz_f32(ctx.l.target_arch, a).allows(pf)),
        j > row ==> pf == 0,
    ensures
        verikernel_model::hardware::scalar::packed::castable(pf),
        tc_bf16_weight_pair_ok(rv, j, m_new, tc_canon_bf16(ctx.l.target_arch, pf), pf),
        cvt_rn_bf16_f32(ctx.l.target_arch, pf).allows(tc_canon_bf16(ctx.l.target_arch, pf) as int),
        forall|pb: int| #[trigger]
            cvt_rn_bf16_f32(ctx.l.target_arch, pf).allows(pb) ==> pb == tc_canon_bf16(
                ctx.l.target_arch,
                pf,
            ) as int,
{
    reveal(TcStage1RowVecs::valid);
    let arch = ctx.l.target_arch;
    let inp = TcEx2WeightIn {
        d_head: rv.d_head,
        m_word: m_new,
        dot: rv.base.dots[j],
        score_word: rv.base.scores[j],
        active: j <= row,
        p_f32: pf,
    };
    lemma_tc_hw_bounds(arch);
    lemma_bf16_weight_from_ex2(arch, inp);
    let pb0 = tc_canon_bf16(arch, pf) as int;
    assert(cvt_rn_bf16_f32(arch, pf).allows(pb0));
    assert forall|pb: int| #[trigger] cvt_rn_bf16_f32(arch, pf).allows(pb) implies pb == pb0 by {
        lemma_cvt_bf16_unique(arch, pf, pb, pb0);
    }
    if j <= row {
        let (d, a) = lemma_tc_weight_f32_from_ex2(
            arch,
            rv.d_head,
            m_new,
            rv.base.dots[j],
            rv.base.scores[j],
        );
        assert(ex2_approx_ftz_f32(arch, a).allows(pf));
        let d_me = (3real / 1024real) * Storage::F32.decode(pf) + 1real / 4194304real;
        assert(Cut::point(Storage::F32.decode(pf)).sub(
            scaled_score_ideal(rv.d_head, rv.base.dots[j]).sub(
                Cut::point(Storage::F32.decode(m_new)),
            ).exp(),
        ).abs().le(Cut::point(d_me)));
        let v = Storage::F32.decode(pf);
        let pv = Storage::Bf16.decode(pb0);
        assert(abs(pv - v) + 2real * d_me <= (15real / 1024real) * v + 12real / 16777216real);
        assert(exists|e: real|
            e >= 0real && Cut::point(v).sub(
                scaled_score_ideal(rv.d_head, rv.base.dots[j]).sub(
                    Cut::point(Storage::F32.decode(m_new)),
                ).exp(),
            ).abs().le(#[trigger] Cut::point(e)) && abs(pv - v) + 2real * e <= (15real / 1024real)
                * v + 12real / 16777216real);
    }
}

pub open spec fn rescaling_weight_registers(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    let lp = &ctx.plan.lp;
    let gt = x.gt;
    let arch = ctx.l.target_arch;
    forall|i: int|
        #![trigger lp.s_regs@[i]]
        0 <= i < ctx.geo().s_reg_count() ==> {
            let row = tc_o_row(ctx, t, i);
            let j = (gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            let mi = gt.o_tile[2 * tc_s_row_bit(i)].m_new_ideal;
            &&& spec_current_f(x.th, lp.s_regs@[i]) == Ok(gt.p_f32[i])
            &&& ideal_reg(x.th, x.iv, lp.s_regs@[i]) == Some(tc_weight_ideal(ctx, row, j, mi))
            &&& castable(gt.p_f32[i])
            &&& cvt_rn_bf16_f32(arch, gt.p_f32[i]).allows(gt.p_bf16[i] as int)
        }
}

proof fn lemma_packed_word(arch: TargetArch, hi: (int, u16), lo: (int, u16), word: int)
    requires
        cvt_rn_bf16x2_f32(arch, hi.0, lo.0).allows(word),
        cvt_rn_bf16_f32(arch, hi.0).allows(hi.1 as int),
        cvt_rn_bf16_f32(arch, lo.0).allows(lo.1 as int),
    ensures
        word == lo.1 as int + 65536 * hi.1 as int,
{
    hw_pk_proofs::lemma_packed_halves(arch, hi.0, lo.0, word);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    assert(cvt_rn_bf16_f32(arch, hi.0).allows(word / 65536));
    assert(cvt_rn_bf16_f32(arch, lo.0).allows(word % 65536));
    lemma_cvt_bf16_unique(arch, hi.0, word / 65536, hi.1 as int);
    lemma_cvt_bf16_unique(arch, lo.0, word % 65536, lo.1 as int);
}

pub open spec fn pack_result(ctx: TcCtaCtx, x: RescalingLane, t: int, r: int) -> RescalingLane {
    let gt = x.gt;
    let lp = &ctx.plan.lp;
    let dst = lp.lsc@[r];
    let i = 2 * r;
    let word = gt.p_bf16[i] as int + 65536 * gt.p_bf16[i + 1] as int;
    let row = tc_o_row(ctx, t, i);
    let mi = gt.o_tile[2 * tc_s_row_bit(i)].m_new_ideal;
    let lo = (gt.iter * (ctx.geo().bc as nat)) as int;
    let a = tc_weight_ideal(ctx, row, lo + tc_s_col(ctx, t, i), mi);
    let b = tc_weight_ideal(ctx, row, lo + tc_s_col(ctx, t, i + 1), mi);
    RescalingLane {
        th: ThreadState {
            scalar_ordinal: x.th.scalar_ordinal + 1,
            ..spec_with_pc(spec_set_r(x.th, dst.id, word), x.th.pc + 1)
        },
        packed: x.packed.insert((dst.id, 0int), a).insert((dst.id, 1int), b),
        ..x
    }
}

pub proof fn lemma_pack_prefix(ctx: TcCtaCtx, x: RescalingLane, t: int, r: int)
    requires
        ctx.wf(),
        0 <= r < ctx.geo().s_reg_count() as int / 2,
        x.th.r.len() == ctx.p.reg_r_count,
        rescaling_packed_prefix(ctx, x, t, r),
        rescaling_weight_registers(ctx, x, t),
        rescaling_outputs(ctx, x, t),
    ensures
        rescaling_packed_prefix(ctx, pack_result(ctx, x, t, r), t, r + 1),
        rescaling_weight_registers(ctx, pack_result(ctx, x, t, r), t),
        rescaling_outputs(ctx, pack_result(ctx, x, t, r), t),
{
    lemma_rescaling_ex2_plan(ctx);
    let lp = &ctx.plan.lp;
    let dst = lp.lsc@[r];
    let y = pack_result(ctx, x, t, r);
    assert(dst.id < ctx.p.reg_r_count);
    assert forall|k: int| 0 <= k < r implies {
        let pr = #[trigger] lp.lsc@[k];
        &&& spec_current_r(y.th, pr) == spec_current_r(x.th, pr)
        &&& y.packed.get((pr.id, 0int)) == x.packed.get((pr.id, 0int))
        &&& y.packed.get((pr.id, 1int)) == x.packed.get((pr.id, 1int))
    } by {
        assert(lp.lsc@[k].id != dst.id);
    }
    assert(spec_current_r(y.th, dst) == Ok(
        x.gt.p_bf16[2 * r] as int + 65536 * x.gt.p_bf16[2 * r + 1] as int,
    ));
}

proof fn lemma_pack_fetch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < ctx.plan.pcs.stage2_pc,
    ensures
        cta_state_shapes(pre, ctx.members().len()),
        t < ctx.members().len(),
        pre.threads[t].pc < ctx.lines().len(),
        ctx.members()[t].target_arch == ctx.l.target_arch,
        ({
            let pc = pre.threads[t].pc as int;
            let r = pc - ctx.plan.pcs.pack_pc as int;
            let lp = &ctx.plan.lp;
            &&& 0 <= 2 * r < 2 * r + 1 < ctx.geo().s_reg_count()
            &&& lp.lsc@[r].id < pre.threads[t].r.len()
            &&& ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::CvtRnBf16x2F32 {
                    dst_r: lp.lsc@[r],
                    hi_f: lp.s_regs@[2 * r + 1],
                    lo_f: lp.s_regs@[2 * r],
                },
            })
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_member(ctx, t);
    lemma_rescaling_ex2_plan(ctx);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc as int;
    let pk = ctx.plan.pcs.pack_pc as int;
    let r = pc - pk;
    touch((ctx.lines()[pk + r], ctx.plan.lp.lsc@[r]));
    assert(0 <= r < ctx.geo().s_reg_count() as int / 2);
}

pub proof fn lemma_rescaling_pack_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < ctx.plan.pcs.stage2_pc,
        rescaling_weight_registers(ctx, rescaling_lane(pre, g, t), t),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                != (t / 128) as nat,
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == post,
        cta_nonbranch_frame(pre, post, t),
        rescaling_lane(post, g, t) == pack_result(
            ctx,
            rescaling_lane(pre, g, t),
            t,
            pre.threads[t].pc as int - ctx.plan.pcs.pack_pc as int,
        ),
{
    hide(cvt_rn_bf16_f32);
    hide(cvt_rn_bf16x2_f32);
    hide(castable);
    lemma_pack_fetch(ctx, pre, g, t);
    let pc = pre.threads[t].pc as int;
    let pk = ctx.plan.pcs.pack_pc as int;
    let r = pc - pk;
    let i = 2 * r;
    let lp = &ctx.plan.lp;
    let arch = ctx.l.target_arch;
    let a = g.th[t].p_f32[i];
    let b = g.th[t].p_f32[i + 1];
    let dst = lp.lsc@[r];
    let env = tc_step_env(ctx);
    assert(0 <= i < i + 1 < ctx.geo().s_reg_count());
    touch((lp.s_regs@[i], lp.s_regs@[i + 1]));
    assert(castable(a) && castable(b));
    assert(spec_current_f(pre.threads[t], lp.s_regs@[i]) == Ok(a));
    assert(spec_current_f(pre.threads[t], lp.s_regs@[i + 1]) == Ok(b));
    assert(ctx.lines()[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::CvtRnBf16x2F32 {
            dst_r: dst,
            hi_f: lp.s_regs@[i + 1],
            lo_f: lp.s_regs@[i],
        },
    }));
    assert(tc_o_row(ctx, t, i) == tc_o_row(ctx, t, i + 1) && tc_s_row_bit(i) == tc_s_row_bit(
        i + 1,
    ));
    let word = hw_pk_proofs::lemma_packed_exists(arch, b, a);
    let (post, out) = lemma_exec_cvt_bf16x2(env, pre, t, dst, word);
    lemma_packed_word(arch, (b, g.th[t].p_bf16[i + 1]), (a, g.th[t].p_bf16[i]), out);
    post
}

} // verus!
