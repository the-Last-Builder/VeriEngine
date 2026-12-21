//! Transfer the CTA thread invariant through score, maximum, and factor updates.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_effects::*;
use super::cta_rescaling_float_frame::*;
use super::cta_rescaling_other::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_wgmma_seq::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_scaled_boundary(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        lane_s1_ok(ctx, x, t),
        0 <= i < ctx.geo().s_reg_count(),
        x.th.pc + 1 == ctx.plan.pcs.max_shfl0_pc,
    ensures
        ({
            let r = tc_o_row(ctx, t, i);
            let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            &&& x.gt.s_scaled[i] == x.row_scores[r - ctx.q_cta_row0()][j]
            &&& spec_current_f(x.th, ctx.plan.lp.s_regs@[i]) == Ok(
                tc_masked_score_word(ctx, x, t, i),
            )
        }),
{
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    touch(ctx.plan.lp.s_regs@[i]);
    if ctx.geo().backend == TcBackend::Wgmma {
    } else {
    }
}

proof fn lemma_scaled_scores(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, g2, t),
        ctx.plan.pcs.max_shfl0_pc <= post.threads[t].pc < ctx.plan.pcs.ex2_pc,
    ensures
        tc_th_loop_scaled_ok(ctx, post, g2, t),
{
    lemma_rescaling_plan(ctx);
    lemma_float_effects(ctx, pre, post, g, g2, t);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g2, t);
    let p = ctx.plan.pcs;
    assert(x.th.pc >= local_max_start(ctx));
    assert(tc_rescaling_s1_ok(ctx, pre, g, t)) by {
        reveal(tc_rescaling_local_inv);
    }
    assert(tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    assert forall|i: int|
        #![trigger g2.th[t].s_scaled[i]]
        0 <= i < ctx.geo().s_reg_count() implies {
        let row = tc_o_row(ctx, t, i);
        let j = (g2.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
        let r = ctx.plan.lp.s_regs@[i];
        &&& g2.th[t].s_scaled[i] == g2.row_scores[row - ctx.q_cta_row0()][j]
        &&& (post.threads[t].pc < (p.rescale_pc + 8) as nat ==> spec_current_f(post.threads[t], r)
            == Ok(
            if j <= row {
                g2.th[t].s_scaled[i]
            } else {
                TC_NEG_16 as int
            },
        ))
    } by {
        if x.th.pc < p.max_shfl0_pc {
            lemma_scaled_boundary(ctx, x, t, i);
        } else {
            touch(g.th[t].s_scaled[i]);
        }
        if y.th.pc < p.rescale_pc + 8 {
            assert(same_float(x, y, ctx.plan.lp.s_regs@[i]));
        }
    }
    assert(tc_th_loop_scaled_ok(ctx, post, g2, t));
}

proof fn lemma_early_persistent(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, g2, t),
        pre.threads[t].pc < ctx.plan.pcs.ex2_pc,
        scalar_control(ctx, pre.threads[t], post.threads[t]),
    ensures
        tc_th_persist_ok(ctx, post, g2, t),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_float_effects(ctx, pre, post, g, g2, t);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_threads);
    let a = pre.threads[t];
    let b = post.threads[t];
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g2, t);
    let lp = &ctx.plan.lp;
    let regs = &ctx.plan.regs;
    assert(tc_th_persist_ok(ctx, pre, g, t));
    touch((lp.lsc@[0], lp.lsc@[1], lp.lsc@[2]));
    assert forall|r: Reg32|
        persist_r_ids(regs).contains(r.id) || loop_state_r_ids(regs).contains(
            r.id,
        ) implies #[trigger] spec_current_r(b, r) == spec_current_r(a, r) by {}
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
        let acc = #[trigger] g2.th[t].o_acc[i];
        let rv = output_row(ctx, y, t, i);
        &&& tc_online_acc_inv(rv, acc)
        &&& rv.samples() == output_row(ctx, x, t, i).samples()
        &&& (b.pc < ctx.plan.pcs.rescale_pc + 8 ==> same_float(x, y, regs.o_regs@[i]))
    } by {
        touch(g.th[t].o_acc[i]);
        lemma_acc_scores(ctx, x, y, t, i);
    }
    if b.pc < ctx.plan.pcs.rescale_pc + 8 {
        assert(persistent_floats(ctx, x, y));
    }
}

proof fn lemma_early_loop(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, g2, t),
        pre.threads[t].pc < ctx.plan.pcs.ex2_pc,
        scalar_control(ctx, pre.threads[t], post.threads[t]),
    ensures
        tc_th_loop_ok(ctx, post, g2, t),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_threads);
    let p = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let a = pre.threads[t];
    let b = post.threads[t];
    assert(tc_th_loop_ok(ctx, pre, g, t));
    touch((lp.lsc@[0], lp.lsc@[1], lp.lsc@[2], lp.lsc@[14], lp.lsc@[15]));
    assert(b.pc <= p.ex2_pc);
    if b.pc < p.max_shfl0_pc {
        assert(tc_th_loop_s1_ok(ctx, post, g2, t));
    } else if b.pc < p.ex2_pc {
        lemma_scaled_scores(ctx, pre, post, g, g2, t);
    }
}

pub proof fn lemma_early_cta(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        scalar_progress(ctx, pre, post, g, g2, t),
        pre.threads[t].pc < ctx.plan.pcs.ex2_pc,
    ensures
        tc_cta_inv(ctx, post, g2),
{
    lemma_rescaling_plan(ctx);
    lemma_scalar_effects(ctx, pre, post, g, g2, t);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_early_persistent(ctx, pre, post, g, g2, t);
    lemma_early_loop(ctx, pre, post, g, g2, t);
    let p = ctx.plan.pcs;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[u]).pc;
        if pc < p.loop_hdr_pc {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if pc < p.loop_exit_pc {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            touch((g2.th[u], pre.threads[u]));
            if g2.row_scores != g.row_scores {
                let i = choose|i: int| #[trigger] score_update(ctx, g, g2, t, i);
                lemma_other_lane_scores(ctx, g, g2, t, i, u);
            }
            lemma_other_thread(ctx, pre, post, g, g2, u);
        }
    }
}

} // verus!
