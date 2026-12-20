//! The partial sum for each row only depends on weights already added.
use super::cta_ctx::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn local_element(rb: int, k: int) -> int {
    4 * (k / 2) + 2 * rb + k % 2
}

pub open spec fn current_count(ctx: TcCtaCtx, pc: int, rb: int, k: int) -> bool {
    let n = ctx.geo().bc as int / 4;
    &&& sum_zero(ctx, rb) < pc <= ctx.plan.pcs.sum_shfl0_pc
    &&& 0 <= k <= n
    &&& (k == 0 || weight_sum(ctx, local_element(rb, k - 1)) < pc)
    &&& (k == n || pc <= weight_sum(ctx, local_element(rb, k)))
}

proof fn lemma_stripe_order(ctx: TcCtaCtx, rb: int, j: int, k: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        0 <= j <= k < ctx.geo().bc as int / 4,
    ensures
        ({
            let i = local_element(rb, j);
            let last = local_element(rb, k);
            &&& 0 <= i <= last < ctx.geo().s_reg_count()
            &&& tc_s_row_bit(i) == rb && local_index(i) == j
            &&& sum_zero(ctx, 1) < weight_sum(ctx, i) <= weight_sum(ctx, last)
            &&& weight_start(ctx, i) + 2 < weight_sum(ctx, i)
            &&& (j < k ==> weight_sum(ctx, i) < weight_sum(ctx, last))
        }),
{
    lemma_rescaling_plan(ctx);
    let i = local_element(rb, j);
    let last = local_element(rb, k);
    assert(i <= last);
    assert(j < k ==> i < last);
    lemma_weight_slot(ctx, weight_sum(ctx, i), i);
    if ctx.geo().backend == TcBackend::MmaSync {
        if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        } else {
        }
    }
}

#[verifier::rlimit(20)]
proof fn lemma_stripe_stable(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    rb: int,
    k: int,
)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        weight_changes(ctx, x, y, t),
        current_count(ctx, y.th.pc as int, rb, k),
    ensures
        stripe_mass(local_terms(ctx, x, t, rb), t % 4, k as nat) == stripe_mass(
            local_terms(ctx, y, t, rb),
            t % 4,
            k as nat,
        ),
{
    hide(weight_element);
    hide(mass_reg);
    hide(stripe_mass);
    lemma_rescaling_plan(ctx);
    let a = local_terms(ctx, x, t, rb);
    let b = local_terms(ctx, y, t, rb);
    assert(y.th.pc == x.th.pc + 1);
    assert forall|j: int| 0 <= j < k implies #[trigger] a[stripe_col(t % 4, j)] == b[stripe_col(
        t % 4,
        j,
    )] by {
        lemma_stripe_order(ctx, rb, j, k - 1);
        let i = local_element(rb, j);
        let c = stripe_col(t % 4, j);
        assert(0 <= c < ctx.geo().bc && 4 * (c / 8) + 2 * rb + c % 2 == i);
        assert(weight_start(ctx, i) + 2 < x.th.pc);
        assert(y.gt.p_f32[i] == x.gt.p_f32[i]);
    }
    lemma_stripe_equal(a, b, t % 4, k as nat);
}

proof fn lemma_same_count(ctx: TcCtaCtx, i: int, rb: int, k: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        tc_s_row_bit(i) == rb,
        current_count(ctx, weight_sum(ctx, i), rb, k),
        current_count(ctx, weight_sum(ctx, i) + 1, rb, k),
    ensures
        false,
{
    lemma_rescaling_plan(ctx);
    let n = ctx.geo().bc as int / 4;
    let j = local_index(i);
    assert(0 <= j < n && i == local_element(rb, j));
    if j < k {
        lemma_stripe_order(ctx, rb, j, k - 1);
    } else {
        lemma_stripe_order(ctx, rb, k, j);
    }
}

#[verifier::rlimit(20)]
proof fn lemma_other_sum(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int, k: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        weight_changes(ctx, x, y, t),
        current_count(ctx, y.th.pc as int, rb, k),
        current_count(ctx, x.th.pc as int, rb, k),
    ensures
        same_float(x, y, ctx.plan.lp.f_sc[rb]),
{
    hide(mass_reg);
    hide(weight_element);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let n = ctx.geo().bc as int / 4;
    let pc = x.th.pc as int;
    let i = weight_slot(ctx, pc);
    assert(y.th.pc == pc + 1);
    assert(!weight_header(ctx, pc));
    reveal(tc_regs_disjoint);
    if pc == sum_zero(ctx, 1 - rb) {
        assert(rb == 0);
    } else if pc == weight_sum(ctx, i) && tc_s_row_bit(i) == rb {
        assert(0 <= i < ctx.geo().s_reg_count());
        lemma_same_count(ctx, i, rb, k);
    } else {
        touch(ctx.plan.lp.s_regs@[i]);

    }
    if rb == 0 {
    } else {
    }
}

#[verifier::rlimit(20)]
proof fn lemma_stripe_next(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    rb: int,
    k: int,
)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        weight_changes(ctx, x, y, t),
        lane_sums(ctx, x, t, rb),
        current_count(ctx, y.th.pc as int, rb, k),
    ensures
        mass_reg(
            y,
            ctx.plan.lp.f_sc[rb],
            stripe_mass(local_terms(ctx, y, t, rb), t % 4, k as nat),
            k as nat,
            k as nat,
        ),
{
    hide(Mass::accum);
    hide(weight_element);
    hide(local_terms);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_stripe_stable(ctx, x, y, t, rb, k);
    let f = ctx.plan.lp.f_sc[rb];
    let pc = x.th.pc as int;
    let n = ctx.geo().bc as int / 4;
    let m = stripe_mass(local_terms(ctx, x, t, rb), t % 4, k as nat);
    let i = weight_slot(ctx, pc);
    assert(y.th.pc == pc + 1);
    if k > 0 {
        lemma_stripe_order(ctx, rb, k - 1, k - 1);
    }
    if pc == sum_zero(ctx, rb) {
        assert(k == 0);
        assert(m == Mass::zero());
        if rb == 0 {
        } else {
        }
    } else if k > 0 && pc == weight_sum(ctx, local_element(rb, k - 1)) {
        lemma_weight_slot(ctx, pc, local_element(rb, k - 1));
        assert(i == local_element(rb, k - 1));
        assert(m == local_prefix(ctx, x, t, i));
    } else {
        assert(current_count(ctx, pc, rb, k));
        assert(mass_reg(x, f, m, k as nat, k as nat));
        lemma_other_sum(ctx, x, y, t, rb, k);
        assert(same_float(x, y, f));
    }
}

pub proof fn lemma_lane_sums(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        weight_changes(ctx, x, y, t),
        lane_sums(ctx, x, t, rb),
    ensures
        lane_sums(ctx, y, t, rb),
{
    hide(weight_changes);
    let v = local_terms(ctx, y, t, rb);
    assert forall|k: int|
        #![trigger stripe_mass(v,t%4,k as nat)]
        current_count(ctx, y.th.pc as int, rb, k) implies mass_reg(
        y,
        ctx.plan.lp.f_sc[rb],
        stripe_mass(v, t % 4, k as nat),
        k as nat,
        k as nat,
    ) by {
        lemma_stripe_next(ctx, x, y, t, rb, k);
    }
}

} // verus!
