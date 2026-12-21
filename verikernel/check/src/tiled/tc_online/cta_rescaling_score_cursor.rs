//! Progress of the score register associated with each key coordinate.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_s1_plan::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn score_slot(ctx: TcCtaCtx, pc: int) -> int {
    let d = pc - ctx.plan.pcs.scale_pc;
    if ctx.geo().backend == TcBackend::Wgmma {
        if d < 32 {
            d
        } else if 36 <= d < 130 {
            mask_index(d - 36)
        } else {
            -1
        }
    } else if d == 0 {
        -1
    } else {
        scale_index(d - 1)
    }
}

pub open spec fn score_event(ctx: TcCtaCtx, pc: int, i: int) -> bool {
    let q = score_select(ctx, i);
    ||| pc == scale_instruction(ctx, i)
    ||| pc == q - 2 && i != 0 && i != 2
    ||| q - 1 <= pc <= q
}

pub proof fn lemma_score_slot(ctx: TcCtaCtx, pc: int, i: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        score_event(ctx, pc, i) ==> score_slot(ctx, pc) == i,
        ctx.plan.pcs.scale_pc <= scale_instruction(ctx, i) < score_select(ctx, i) - 1
            < local_max_start(ctx) - 1,
        i != 0 && i != 2 ==> scale_instruction(ctx, i) < score_select(ctx, i) - 2,
        ctx.geo().backend == TcBackend::Wgmma ==> scale_instruction(ctx, i) < ctx.plan.pcs.scale_pc
            + 32 && ctx.plan.pcs.scale_pc + 37 <= score_select(ctx, i) <= ctx.plan.pcs.scale_pc
            + 129,
{
    lemma_rescaling_plan(ctx);
    if ctx.geo().backend == TcBackend::Wgmma {
        if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        } else {
        }
    } else if i == 0 {
    } else if i == 1 {
    } else if i == 2 {
    } else {
    }
}

pub open spec fn score_changes(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int) -> bool {
    let pc = x.th.pc as int;
    let k = score_slot(ctx, pc);
    let skip = ctx.geo().backend == TcBackend::Wgmma && pc == ctx.plan.pcs.scale_pc + 33
        && x.gt.iter * 64 < ctx.q_cta_row0() + 64 * ctx.t_wg(t);
    &&& y.th.pc == (if skip {
        ctx.plan.pcs.scale_pc + 130
    } else {
        pc + 1
    })
    &&& y.gt.iter == x.gt.iter && y.gt.s1_dots == x.gt.s1_dots
    &&& score_header(ctx, y, t)
    &&& (k >= 0 ==> 0 <= k < ctx.geo().s_reg_count() && score_event(ctx, pc, k) && score_element(
        ctx,
        y,
        t,
        k,
    ))
    &&& (forall|r: RegF32|
        k < 0 || r.id != ctx.plan.lp.s_regs@[k].id ==> #[trigger] same_float(x, y, r))
    &&& (forall|i: int|
        #![trigger tc_s_col(ctx,t,i)]
        0 <= i < ctx.geo().s_reg_count() && i != k ==> {
            let r = tc_o_row(ctx, t, i) - ctx.q_cta_row0();
            let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            &&& y.gt.s_scaled[i] == x.gt.s_scaled[i]
            &&& x.row_scores[r][j] == y.row_scores[r][j]
        })
}

pub proof fn lemma_score_scaled(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
    out: (CtaState, TcCtaGhost),
)
    requires
        s1_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        pre.threads[t].pc == scale_instruction(ctx, i),
        score_update(ctx, g, out.1, t, i),
        ({
            let w = out.1.th[t].s_scaled[i];
            let row = tc_o_row(ctx, t, i);
            let j = weight_position(ctx, g, t, i);
            &&& out.1 == scaled_ghost(ctx, g, t, i, w)
            &&& f32_write(
                pre,
                out.0,
                t,
                ctx.plan.lp.s_regs@[i],
                w,
                scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row, j)),
            )
        }),
    ensures
        score_changes(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_score_slot(ctx, pre.threads[t].pc as int, i);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(out.0, out.1, t);
    assert(score_header(ctx, x, t)) by {
        reveal(lane_s1_ok);
    }
    let lp = &ctx.plan.lp;
    touch(lp.s_regs@[i]);
    assert(score_element(ctx, y, t, i));
    assert forall|k: int|
        #![trigger tc_s_col(ctx,t,k)]
        0 <= k < ctx.geo().s_reg_count() && i != k implies {
        let r = tc_o_row(ctx, t, k) - ctx.q_cta_row0();
        let j = weight_position(ctx, g, t, k);
        &&& y.gt.s_scaled[k] == x.gt.s_scaled[k]
        &&& x.row_scores[r][j] == y.row_scores[r][j]
    } by {
        if tc_o_row(ctx, t, k) == tc_o_row(ctx, t, i) && tc_s_col(ctx, t, k) == tc_s_col(
            ctx,
            t,
            i,
        ) {
            lemma_s_coord_injective(ctx, t, i, t, k);
        }
    }
}

proof fn lemma_score_next(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.scale_pc <= x.th.pc < local_max_start(ctx),
        0 <= i < ctx.geo().s_reg_count(),
        score_changes(ctx, x, y, t),
        score_element(ctx, x, t, i),
    ensures
        score_element(ctx, y, t, i),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_score_slot(ctx, x.th.pc as int, i);
    let pc = x.th.pc as int;
    let k = score_slot(ctx, pc);
    if k == i {
        return;
    }
    reveal(tc_regs_disjoint);
    touch(tc_s_col(ctx, t, i));
    assert(same_float(x, y, ctx.plan.lp.s_regs@[i])) by {
        if k < i {
        } else {
        }
    }
    if y.th.pc != pc + 1 {
        let j = (x.gt.iter * 64) as int + tc_s_col(ctx, t, i);
        let b = ctx.geo().br as int;
        let q = ctx.cta_q_tile();
        let w = ctx.geo().n_wgs as int;
        assert(q * b == 64 * (q * w)) by (nonlinear_arith)
            requires
                b == 64 * w,
        ;
        assert(ctx.q_cta_row0() == 64 * (q * w));
        assert(ctx.q_cta_row0() % 64 == 0);
        assert(j <= tc_o_row(ctx, t, i));
    } else if pc < scale_instruction(ctx, i) {
    } else if pc < score_select(ctx, i) {
    } else {
    }
}

pub proof fn lemma_score_lane(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.scale_pc <= x.th.pc < y.th.pc <= local_max_start(ctx),
        lane_s1_ok(ctx, x, t),
        score_changes(ctx, x, y, t),
    ensures
        lane_s1_ok(ctx, y, t),
{
    hide(score_element);
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    assert forall|i: int|
        #![trigger ctx.plan.lp.s_regs@[i]]
        #![trigger score_element(ctx,y,t,i)]
        0 <= i < ctx.geo().s_reg_count() implies score_element(ctx, y, t, i) by {
        lemma_score_next(ctx, x, y, t, i);
    }
    assert(score_header(ctx, y, t));
    assert(lane_s1_ok(ctx, y, t));
}

} // verus!
