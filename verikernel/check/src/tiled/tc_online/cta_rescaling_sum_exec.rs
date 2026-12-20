//! Derive the two local reductions and both butterfly additions from live lane registers.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mass_step::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_mma::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::exponential::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn sum_zero(ctx: TcCtaCtx, rb: int) -> int {
    ctx.plan.pcs.ex2_pc as int + rb + if ctx.geo().backend == TcBackend::Wgmma {
        194int
    } else {
        0int
    }
}

pub open spec fn scalar_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& ctx.wf() && tc_inv_shapes(ctx, pre, g) && 0 <= t < ctx.n_threads()
    &&& rescaling_no_pending(pre, t)
}

pub proof fn lemma_sum_zero_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    rb: int,
) -> (post: CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        pre.threads[t].pc == sum_zero(ctx, rb),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        mass_reg(rescaling_lane(post, g, t), ctx.plan.lp.f_sc[rb], Mass::zero(), 0, 0),
        post.threads[t] == spec_with_pc(
            spec_set_f(pre.threads[t], ctx.plan.lp.f_sc[rb].id, 0),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t].remove(ctx.plan.lp.f_sc[rb].id),
        post.packed_regs[t] == pre.packed_regs[t],
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_ex2_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let f = ctx.plan.lp.f_sc[rb];
    let pc = pre.threads[t].pc as int;
    touch(pre.threads[t]);
    if rb == 0 {
    } else {
    }
    assert(ctx.lines()[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: f, src_f32: F32Operand::Bits { bits: 0 } },
    }));
    let post = lemma_exec_mov_f32(tc_step_env(ctx), pre, t, f, 0);
    lemma_mass_zero();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0) == 0real) by (compute);
    assert(ideal_reg(post.threads[t], rescaling_lane(post, g, t).iv, f) == Some(Cut::point(0real)));
    post
}

pub open spec fn local_index(i: int) -> int {
    2 * (i / 4) + i % 2
}

pub open spec fn local_prefix(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int) -> Mass {
    stripe_mass(local_terms(ctx, x, t, tc_s_row_bit(i)), t % 4, (local_index(i) + 1) as nat)
}

proof fn lemma_weight_term(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        weight_element(ctx, x, t, i),
        x.th.pc == weight_sum(ctx, i),
    ensures
        ({
            let k = local_index(i);
            let rb = tc_s_row_bit(i);
            let b = local_terms(ctx, x, t, rb)[stripe_col(t % 4, k)];
            let w = x.gt.p_f32[i];
            let sr = ctx.plan.lp.s_regs@[i];
            &&& spec_current_f(x.th, sr) == Ok(w) && ideal_reg(x.th, x.iv, sr) == Some(b.ideal)
            &&& b.ideal.wf() && Storage::F32.finite(w)
            &&& b.exact == Storage::F32.decode(w) && 0real <= b.exact <= 2real
            &&& (b.hit ==> b.exact == 1real)
        }),
{
    lemma_rescaling_plan(ctx);
    let rb = tc_s_row_bit(i);
    let c = stripe_col(t % 4, local_index(i));
    let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + c;
    assert(0 <= c < ctx.geo().bc && c == tc_s_col(ctx, t, i) && 4 * (c / 8) + 2 * rb + c % 2 == i);
    let e = weight_exp_input(ctx, x, t, i);
    if ctx.geo().backend == TcBackend::MmaSync {
    } else {
    }
    assert(x.th.pc > weight_select(ctx, i) && x.th.pc >= weight_start(ctx, i) + 3);
    if j <= tc_o_row(ctx, t, i) {
        lemma_sub(e.ia, e.ib);
        lemma_exp(e.ia.sub(e.ib));
    } else {
        lemma_point(0real);
    }
}

proof fn lemma_local_add_line(ctx: TcCtaCtx, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        ({
            let f = ctx.plan.lp.f_sc[tc_s_row_bit(i)];
            let sr = ctx.plan.lp.s_regs@[i];
            &&& sum_zero(ctx, tc_s_row_bit(i)) < weight_sum(ctx, i) < ctx.plan.pcs.sum_shfl0_pc
            &&& ctx.lines()[weight_sum(ctx, i)] == (FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: f,
                    lhs_f: f,
                    rhs_f32: F32Operand::Reg { reg: sr },
                },
            })
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_ex2_plan(ctx);
    if ctx.geo().backend == TcBackend::Wgmma {
        touch(ctx.lines()[ctx.plan.pcs.ex2_pc as int + 196 + i]);
    } else {
        touch(ctx.lines()[ctx.plan.pcs.ex2_pc as int + 2 + mma_ex2_off(i)]);
        assert(0 <= 8 * (i / 4) + i % 2 < 32);
        let c = (8 * (i / 4) + i % 2) as u32;
        assert((c == 0) == (i == 0 || i == 2));
    }
}

proof fn lemma_local_add_input(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        x.th.pc == weight_sum(ctx, i),
        lane_sums(ctx, x, t, tc_s_row_bit(i)),
    ensures
        ({
            let k = local_index(i) as nat;
            let rb = tc_s_row_bit(i);
            let a = stripe_mass(local_terms(ctx, x, t, rb), t % 4, k);
            &&& 0 <= local_index(i) < 16
            &&& mass_reg(x, ctx.plan.lp.f_sc[rb], a, k, k)
        }),
{
    hide(Mass::accum);
    lemma_rescaling_plan(ctx);
    lemma_local_add_line(ctx, i);
    let k = local_index(i);
    let rb = tc_s_row_bit(i);
    let n = ctx.geo().bc as int / 4;
    assert(0 <= k < n && n <= 16);
    assert(i == 4 * (k / 2) + 2 * rb + k % 2);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
    assert(k == 0 || weight_sum(ctx, 4 * ((k - 1) / 2) + 2 * rb + (k - 1) % 2) < x.th.pc);
    touch(stripe_mass(local_terms(ctx, x, t, rb), t % 4, k as nat));
}

#[verifier::rlimit(20)]
pub proof fn lemma_sum_local_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
) -> (out: (CtaState, int))
    requires
        scalar_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == weight_sum(ctx, i),
        weight_band(ctx, rescaling_lane(pre, g, t), t),
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let rb = tc_s_row_bit(i);
            let f = ctx.plan.lp.f_sc[rb];
            let a = local_prefix(ctx, x, t, i);
            let n = (local_index(i) + 1) as nat;
            &&& mass_result(tc_step_env(ctx), pre, t, f, out, a.ideal)
            &&& mass_reg(rescaling_lane(out.0, g, t), f, a, n, n)
        }),
{
    hide(Mass::accum);
    hide(weight_element);
    hide(lane_sums);
    hide(butterfly_sums);
    hide(rescaling_weight_registers);
    lemma_local_add_line(ctx, i);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let x = rescaling_lane(pre, g, t);
    let rb = tc_s_row_bit(i);
    let k = local_index(i);
    let n = ctx.geo().bc as int / 4;
    let f = ctx.plan.lp.f_sc[rb];
    let sr = ctx.plan.lp.s_regs@[i];
    let v = local_terms(ctx, x, t, rb);
    let a = stripe_mass(v, t % 4, k as nat);
    let b = v[stripe_col(t % 4, k)];
    if rb == 0 {
    } else {
    }
    lemma_local_add_input(ctx, x, t, i);
    lemma_weight_term(ctx, x, t, i);
    reveal(tc_inv_shapes);
    let u = spec_current_f(x.th, f)->Ok_0;
    let w = x.gt.p_f32[i];
    let env = tc_step_env(ctx);
    assert(mass_operands(env, pre, t, (f, sr), (u, a.ideal), (w, b.ideal)));
    let out = lemma_local_mass_step(env, pre, t, (f, sr), ((a, u), (b, w)), k as nat);
    assert(local_prefix(ctx, x, t, i) == a.plus(b));
    out
}

pub open spec fn mass_start(ctx: TcCtaCtx, rb: int) -> int {
    ctx.plan.pcs.sum_shfl0_pc as int + 5 * rb
}

} // verus!
