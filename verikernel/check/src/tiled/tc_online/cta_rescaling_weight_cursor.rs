//! Register effects and index ranges for the interleaved and separate weight loops.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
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

pub open spec fn same_float(x: RescalingLane, y: RescalingLane, r: RegF32) -> bool {
    &&& spec_current_f(y.th, r) == spec_current_f(x.th, r)
    &&& ideal_reg(y.th, y.iv, r) == ideal_reg(x.th, x.iv, r)
}

pub open spec fn weight_event(ctx: TcCtaCtx, pc: int, i: int) -> bool {
    let sel = weight_select(ctx, i);
    ||| weight_start(ctx, i) <= pc < weight_start(ctx, i) + 3
    ||| (i != 0 && i != 2 && pc == sel - 2)
    ||| sel - 1 <= pc <= sel
    ||| pc == weight_sum(ctx, i)
}

pub open spec fn weight_header(ctx: TcCtaCtx, pc: int) -> bool {
    let d = pc - ctx.plan.pcs.ex2_pc;
    ctx.geo().backend == TcBackend::Wgmma && (96 <= d <= 98 || d == 193)
}

pub open spec fn weight_slot(ctx: TcCtaCtx, pc: int) -> int {
    let d = pc - ctx.plan.pcs.ex2_pc;
    if weight_header(ctx, pc) || pc == sum_zero(ctx, 0) || pc == sum_zero(ctx, 1) {
        -1
    } else if ctx.geo().backend == TcBackend::MmaSync {
        ex2_index(d - 2)
    } else if d < 96 {
        d / 3
    } else if d < 193 {
        mask_index(d - 99)
    } else {
        d - 196
    }
}

pub proof fn lemma_weight_slot(ctx: TcCtaCtx, pc: int, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        weight_event(ctx, pc, i) ==> weight_slot(ctx, pc) == i,
        weight_start(ctx, i) + 3 < weight_select(ctx, i) < weight_sum(ctx, i)
            < ctx.plan.pcs.sum_shfl0_pc,
        sum_zero(ctx, 1) < weight_sum(ctx, i),
        ctx.geo().backend == TcBackend::Wgmma ==> weight_start(ctx, i) + 3 <= ctx.plan.pcs.ex2_pc
            + 96 && ctx.plan.pcs.ex2_pc + 100 <= weight_select(ctx, i) <= ctx.plan.pcs.ex2_pc + 192,
{
    lemma_rescaling_plan(ctx);
    if ctx.geo().backend == TcBackend::MmaSync {
        if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        } else {
        }
    } else {
        if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        } else {
        }
    }
}

pub open spec fn weight_changes(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int) -> bool {
    let lp = &ctx.plan.lp;
    let pc = x.th.pc as int;
    let ep = ctx.plan.pcs.ex2_pc as int;
    let i = weight_slot(ctx, pc);
    let diag = lp.is_diag_p->Some_0;
    let h = ctx.geo().backend == TcBackend::Wgmma;
    let dst = if pc == sum_zero(ctx, 0) {
        lp.f_sc[0]
    } else if pc == sum_zero(ctx, 1) {
        lp.f_sc[1]
    } else if pc == weight_sum(ctx, i) {
        lp.f_sc[tc_s_row_bit(i)]
    } else {
        lp.s_regs@[i]
    };
    &&& x.gt.o_acc == y.gt.o_acc && x.gt.iter == y.gt.iter && x.gt.o_tile == y.gt.o_tile
    &&& x.row_scores == y.row_scores
    &&& (forall|j: int|
        0 <= j < ctx.geo().s_reg_count() && pc != weight_start(ctx, j) + 2
            ==> #[trigger] y.gt.p_f32[j] == x.gt.p_f32[j] && y.gt.p_bf16[j] == x.gt.p_bf16[j])
    &&& (forall|f: RegF32|
        weight_header(ctx, pc) || f.id != dst.id ==> #[trigger] same_float(x, y, f))
    &&& (h ==> spec_current_p(y.th, diag) == spec_current_p(x.th, diag))
    &&& (pc != ep + 97 || !h ==> spec_current_r(y.th, lp.lsc@[0]) == spec_current_r(
        x.th,
        lp.lsc@[0],
    ))
    &&& (h && pc != ep + 98 ==> spec_current_r(y.th, lp.lsc@[1]) == spec_current_r(
        x.th,
        lp.lsc@[1],
    ))
    &&& if weight_header(ctx, pc) {
        &&& if pc == ep + 96 {
            y.th.pc == (if x.gt.iter * 64 >= ctx.q_cta_row0() + 64 * ctx.t_wg(t) {
                ep + 97
            } else {
                ep + 193
            })
        } else {
            y.th.pc == pc + 1
        }
        &&& (pc == ep + 97 ==> spec_current_r(y.th, lp.lsc@[0]) == Ok(x.gt.iter * 64 + 2 * (t % 4)))
        &&& (pc == ep + 98 ==> spec_current_r(y.th, lp.lsc@[1]) == Ok(ctx.t_row1(t)))
    } else {
        &&& y.th.pc == pc + 1
        &&& if pc == sum_zero(ctx, 0) || pc == sum_zero(ctx, 1) {
            mass_reg(y, dst, Mass::zero(), 0, 0)
        } else {
            &&& 0 <= i < ctx.geo().s_reg_count() && weight_event(ctx, pc, i)
            &&& if pc == weight_sum(ctx, i) {
                let n = (local_index(i) + 1) as nat;
                mass_reg(y, dst, local_prefix(ctx, x, t, i), n, n)
            } else {
                weight_element(ctx, y, t, i)
            }
        }
    }
}

proof fn lemma_weight_unchanged(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        weight_element(ctx, x, t, i),
        !weight_event(ctx, x.th.pc as int, i) || x.th.pc == weight_sum(ctx, i),
        same_float(x, y, ctx.plan.lp.s_regs@[i]),
        y.gt.p_f32[i] == x.gt.p_f32[i],
        y.gt.p_bf16[i] == x.gt.p_bf16[i],
        weight_exp_input(ctx, x, t, i) == weight_exp_input(ctx, y, t, i),
        x.gt.iter == y.gt.iter,
        y.th.pc == x.th.pc + 1 || (ctx.geo().backend == TcBackend::Wgmma && x.th.pc
            == ctx.plan.pcs.ex2_pc + 96 && y.th.pc == ctx.plan.pcs.ex2_pc + 193 && x.gt.iter * 64
            < ctx.q_cta_row0() + 64 * ctx.t_wg(t)),
    ensures
        weight_element(ctx, y, t, i),
{
    hide(ExpInput::accepts);
    let pc = x.th.pc as int;
    let ep = ctx.plan.pcs.ex2_pc as int;
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_slot(ctx, pc, i);
    let q = weight_select(ctx, i);
    if y.th.pc != pc + 1 {
        assert(pc == ep + 96 && y.th.pc == ep + 193);
        let row = tc_o_row(ctx, t, i);
        let j = (x.gt.iter * 64) as int + tc_s_col(ctx, t, i);
        lemma_cta_ctx_coords(ctx);
        if ctx.geo().br == 64 {
        } else {
            assert(ctx.geo().br == 128);
        }
        assert(ctx.q_cta_row0() % 64 == 0);
        assert(ctx.q_cta_row0() + 64 * ctx.t_wg(t) <= row);
        assert(j <= row);
        let e = weight_exp_input(ctx, x, t, i);
        assert(e.ideal(3) == tc_weight_ideal(ctx, row, j, e.ib));
    } else if pc < weight_start(ctx, i) {
    } else if pc < q {
    } else {
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_weight_cursor(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        weight_changes(ctx, x, y, t),
        weight_element(ctx, x, t, i),
        ctx.plan.pcs.ex2_pc <= x.th.pc < ctx.plan.pcs.sum_shfl0_pc,
    ensures
        weight_element(ctx, y, t, i),
{
    hide(weight_element);
    hide(mass_reg);
    hide(Mass::accum);
    hide(ExpInput::accepts);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_slot(ctx, x.th.pc as int, i);
    reveal(tc_regs_disjoint);
    let pc = x.th.pc as int;
    let ep = ctx.plan.pcs.ex2_pc as int;
    let f = ctx.plan.lp.s_regs@[i];
    let k = weight_slot(ctx, pc);
    if weight_event(ctx, pc, i) && pc != weight_sum(ctx, i) {
        assert(k == i);
        return;
    }
    assert(same_float(x, y, f)) by {
        if i < k {
        } else if k < i {
        } else {
        }
    }
    assert(pc != weight_start(ctx, i) + 2);
    touch(y.gt.p_f32[i]);
    assert(y.gt.p_f32[i] == x.gt.p_f32[i]);
    assert(y.gt.p_bf16[i] == x.gt.p_bf16[i]);
    assert(weight_exp_input(ctx, x, t, i) == weight_exp_input(ctx, y, t, i));
    lemma_weight_unchanged(ctx, x, y, t, i);
}

} // verus!
