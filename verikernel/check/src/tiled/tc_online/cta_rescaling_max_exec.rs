//! Execute local maxima, pair and quad combines, and the two running maxima.
use super::cta_ctx::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_max::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_scope::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::shfl_aux::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn maximum_reg(x: RescalingLane, r: RegF32) -> Maximum {
    Maximum { word: spec_current_f(x.th, r)->Ok_0, ideal: ideal_reg(x.th, x.iv, r)->Some_0 }
}

pub open spec fn maximum_live(x: RescalingLane, r: RegF32) -> bool {
    &&& spec_current_f(x.th, r) is Ok && ideal_reg(x.th, x.iv, r) is Some
    &&& maximum_reg(x, r).bounded()
}

proof fn lemma_max_write(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    r: (RegF32, RegF32, RegF32),
) -> (out: (CtaState, Maximum))
    requires
        scalar_ready(ctx, pre, g, t),
        ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MaxF32 { dst_f: r.0, lhs_f: r.1, rhs_f: r.2 },
        }),
        maximum_live(rescaling_lane(pre, g, t), r.1),
        maximum_live(rescaling_lane(pre, g, t), r.2),
        r.0.id < ctx.p.reg_f_count,
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let a = maximum_reg(x, r.1);
            let b = maximum_reg(x, r.2);
            let (post, v) = out;
            &&& scalar_next(ctx, pre, post, t)
            &&& f32_write(pre, post, t, r.0, v.word, v.ideal)
            &&& v.bounded() && v.covers(a) && v.covers(b)
            &&& max_f32(ctx.l.target_arch, a.word, b.word) == ScalarResult::Finite(set![v.word])
            &&& v.ideal == cut_max(a.ideal, b.ideal)
            &&& Storage::F32.decode(v.word) == max(
                Storage::F32.decode(a.word),
                Storage::F32.decode(b.word),
            )
        }),
{
    hide(max_f32);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_member(ctx, t);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let a = maximum_reg(x, r.1);
    let b = maximum_reg(x, r.2);
    let w = lemma_max_f32_comm(ctx.l.target_arch, a.word, b.word);
    lemma_cut_max_props(a.ideal, b.ideal);
    let mi = cut_max(a.ideal, b.ideal);
    let (post, z) = lemma_exec_f32_bin(tc_step_env(ctx), pre, t, r.0, w, mi);
    assert(z == w);
    (post, Maximum { word: w, ideal: mi })
}

proof fn lemma_score_max_input(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        s1_ready(ctx, pre, g, t),
        local_max_start(ctx) <= pre.threads[t].pc,
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let r = ctx.plan.lp.s_regs@[i];
            &&& maximum_live(x, r)
            &&& maximum_reg(x, r) == score_at(ctx, x, (t, i))
        }),
{
    lemma_s1_live(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_score_bounds(ctx, t, i, g.th[t].iter);
    let x = rescaling_lane(pre, g, t);
    let r = ctx.plan.lp.s_regs@[i];
    let row = tc_o_row(ctx, t, i);
    let j = weight_position(ctx, g, t, i);
    reveal(lane_s1_ok);
    touch(ctx.plan.lp.s_regs@[i]);
    if ctx.geo().backend == TcBackend::MmaSync {
    } else {
    }
    assert(spec_current_f(x.th, r) == Ok(tc_masked_score_word(ctx, x, t, i)));
    assert(ideal_reg(x.th, x.iv, r) == Some(tc_masked_score_ideal(ctx, x, t, i)));
    if j <= row {
        lemma_cta_ctx_coords(ctx);
        reveal(tc_inv_shapes);
        let k = row - ctx.q_cta_row0();
        assert(tc_scaled_score(
            ctx.geo().feat_dim,
            ctx.row_dot(ctx.q_cta_row0() + k, j),
            g.row_scores[k][j],
        ));
        reveal(tc_scaled_score);
    } else {
        lemma_point(-16real);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0xc1800000) && Storage::F32.decode(0xc1800000) == -16real)
            by (compute);
    }
}

proof fn lemma_local_combine_input(ctx: TcCtaCtx, x: RescalingLane, t: int)
    requires
        ctx.wf(),
        lane_s1_ok(ctx, x, t),
        local_max_start(ctx) + 2 <= x.th.pc < ctx.plan.pcs.max_shfl0_pc,
    ensures
        ({
            let k = x.th.pc as int - local_max_start(ctx);
            let i = if k == 2 {
                1int
            } else {
                k
            };
            let rb = tc_s_row_bit(i);
            let f = ctx.plan.lp.f_sc[rb];
            let m = maximum_reg(x, f);
            &&& maximum_live(x, f)
            &&& tc_lane_max_ok(ctx, x, t, rb, k, m.word, m.ideal)
        }),
{
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    let k = x.th.pc as int - local_max_start(ctx);
    if k == 2 || k % 4 < 2 {
    } else {
    }
}

#[verifier::rlimit(25)]
pub proof fn lemma_local_max_line(ctx: TcCtaCtx, k: int)
    requires
        ctx.wf(),
        0 <= k < ctx.geo().s_reg_count(),
    ensures
        ({
            let i = if k == 1 {
                2int
            } else if k == 2 {
                1int
            } else {
                k
            };
            let f = ctx.plan.lp.f_sc[tc_s_row_bit(i)];
            let r = ctx.plan.lp.s_regs@[i];
            let inst = if k < 2 {
                KernelInst::MovF32 { dst_f: f, src_f32: F32Operand::Reg { reg: r } }
            } else {
                KernelInst::MaxF32 { dst_f: f, lhs_f: f, rhs_f: r }
            };
            &&& ctx.lines()[local_max_start(ctx) + k] == (FlatPtxLine::Inst { inst })
            &&& f.id < ctx.p.reg_f_count
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_shared(ctx);
    reveal(tc_regs_disjoint);
    if k == 0 {
    } else if k == 1 {
    } else if k == 2 {
    } else if k % 4 < 2 {
    } else {
    }
}

#[verifier::rlimit(20)]
proof fn lemma_local_first(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        local_max_start(ctx) <= pre.threads[t].pc < local_max_start(ctx) + 2,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let k = pre.threads[t].pc as int - local_max_start(ctx);
            let f = ctx.plan.lp.f_sc[k];
            let y = rescaling_lane(post, g, t);
            let m = maximum_reg(y, f);
            &&& spec_current_f(y.th, f) is Ok && ideal_reg(y.th, y.iv, f) is Some
            &&& tc_lane_max_ok(ctx, rescaling_lane(pre, g, t), t, k, k + 1, m.word, m.ideal)
        }),
{
    hide(maximum_over);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let k = x.th.pc as int - local_max_start(ctx);
    lemma_local_max_line(ctx, k);
    let i = 2 * k;
    let f = ctx.plan.lp.f_sc[k];
    let r = ctx.plan.lp.s_regs@[i];
    lemma_score_max_input(ctx, pre, g, t, i);
    let v = score_at(ctx, x, (t, i));
    if k == 0 {
    } else {
    }
    let post = lemma_exec_mov_f32(tc_step_env(ctx), pre, t, f, v.word);
    lemma_max_singleton(ctx, x, (t, i));
    assert(max_domain(t, 1, k, k + 1) =~= ISet::empty().insert((t, i)));
    let y = rescaling_lane(post, g, t);
    assert(spec_current_f(y.th, f) == Ok(v.word));
    assert(ideal_reg(y.th, y.iv, f) == Some(v.ideal));
    post
}

#[verifier::rlimit(20)]
pub proof fn lemma_local_max_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        local_max_start(ctx) <= pre.threads[t].pc,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        ({
            let k = pre.threads[t].pc as int - local_max_start(ctx);
            let i = if k == 1 {
                2int
            } else if k == 2 {
                1int
            } else {
                k
            };
            let rb = tc_s_row_bit(i);
            let r = ctx.plan.lp.f_sc[rb];
            let m = maximum_reg(rescaling_lane(post, g, t), r);
            &&& spec_current_f(post.threads[t], r) is Ok
            &&& ideal_reg(post.threads[t], rescaling_lane(post, g, t).iv, r) is Some
            &&& tc_lane_max_ok(ctx, rescaling_lane(pre, g, t), t, rb, k + 1, m.word, m.ideal)
        }),
{
    hide(max_f32);
    hide(maximum_over);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let x = rescaling_lane(pre, g, t);
    let k = x.th.pc as int - local_max_start(ctx);
    lemma_local_max_line(ctx, k);
    let i = if k == 1 {
        2int
    } else if k == 2 {
        1int
    } else {
        k
    };
    let rb = tc_s_row_bit(i);
    let f = ctx.plan.lp.f_sc[rb];
    let r = ctx.plan.lp.s_regs@[i];
    lemma_score_max_input(ctx, pre, g, t, i);
    let v = score_at(ctx, x, (t, i));
    if rb == 0 {
    } else {
    }
    assert(f.id < ctx.p.reg_f_count);
    if k <= 1 {
        let post = lemma_local_first(ctx, pre, g, t);
        assert(rb == k);
        post
    } else {
        lemma_local_combine_input(ctx, x, t);
        let m = maximum_reg(x, f);
        let v2 = lemma_local_max_next(ctx, x, ctx.l.target_arch, t, k, m);
        if k == 2 {
        } else {
            touch(ctx.lines()[local_max_start(ctx) + k]);
        }
        let (post, w) = lemma_max_write(ctx, pre, g, t, (f, f, r));
        assert(set![w.word] == set![v2.word]);
        assert(set![v2.word].contains(w.word));
        assert(w == v2);
        post
    }
}

pub open spec fn max_step_regs(ctx: TcCtaCtx, pc: int) -> (RegF32, RegF32, RegF32) {
    let p = ctx.plan.pcs;
    let f = ctx.plan.lp.f_sc;
    let rb = if pc < p.rescale_pc {
        if pc < p.max_shfl1_pc {
            0int
        } else {
            1int
        }
    } else {
        pc - p.rescale_pc
    };
    let m = if rb == 0 {
        ctx.plan.regs.m0
    } else {
        ctx.plan.regs.m1
    };
    if pc < p.rescale_pc {
        (f[rb], f[rb], f[2])
    } else {
        (f[rb], m, f[rb])
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_max_combine_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    Maximum,
))
    requires
        scalar_ready(ctx, pre, g, t),
        tc_inv_threads(ctx, pre, g),
        tc_rescaling_max_ok(ctx, pre, g, t),
        ctx.plan.pcs.max_shfl0_pc <= pre.threads[t].pc <= ctx.plan.pcs.rescale_pc + 1,
        !rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        ({
            let (post, v) = out;
            let x = rescaling_lane(pre, g, t);
            let r = max_step_regs(ctx, x.th.pc as int);
            let a = maximum_reg(x, r.1);
            let b = maximum_reg(x, r.2);
            &&& scalar_next(ctx, pre, post, t)
            &&& f32_write(pre, post, t, r.0, v.word, v.ideal)
            &&& v.bounded() && v.covers(a) && v.covers(b)
            &&& max_f32(ctx.l.target_arch, a.word, b.word) == ScalarResult::Finite(set![v.word])
            &&& Storage::F32.decode(v.word) == max(
                Storage::F32.decode(a.word),
                Storage::F32.decode(b.word),
            )
            &&& v.ideal == cut_max(a.ideal, b.ideal)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_shared(ctx);
    reveal(tc_regs_disjoint);
    let p = ctx.plan.pcs;
    let x = rescaling_lane(pre, g, t);
    let pc = x.th.pc;
    let r = max_step_regs(ctx, pc as int);
    reveal(lane_max_ok);
    if pc >= p.rescale_pc {
        reveal(tc_inv_threads);
        assert(tc_th_persist_ok(ctx, pre, g, t));
        let oi = 2 * (pc as int - p.rescale_pc);
        touch(g.th[t].o_acc[oi]);
        reveal(tc_online_acc_inv);
        if oi == 0 {
        } else {
        }
    } else if pc < p.max_shfl1_pc {
    } else {
    }
    assert(maximum_live(x, r.1) && maximum_live(x, r.2));
    lemma_max_write(ctx, pre, g, t, r)
}

} // verus!
