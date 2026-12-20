//! Preserve the CTA and local invariants through all BF16x2 conversions.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_frame_th::*;
use super::cta_inv_th::*;
use super::cta_mma_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1_frame::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_spec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

proof fn lemma_pack_history(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        cta_nonbranch_frame(pre, post, t),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < post.threads[t].pc <= ctx.plan.pcs.stage2_pc,
        rescaling_outputs(ctx, rescaling_lane(post, g, t), t),
    ensures
        rescaling_history(ctx, post, g),
        group_weights_match(ctx, post, g, t),
{
    lemma_rescaling_plan(ctx);
    let p = ctx.plan.pcs;
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    assert forall|u: int, oi: int|
        0 <= u < ctx.n_threads() && 0 <= oi
            < ctx.geo().o_reg_count() implies #[trigger] mass_witness(ctx, post, g, u, oi) by {
        assert(mass_witness(ctx, pre, g, u, oi));
        touch(post.threads[u]);
        if t == u {
            reveal(tile_score_hit);
            let y = rescaling_lane(post, g, t);
            touch((y.gt.o_tile[oi], g.th[t].o_tile[oi]));
            assert(tile_score_hit(ctx, g, t, oi));
        }
    }
    assert forall|a: int, b: int, r: int|
        0 <= a < ctx.n_threads() && 0 <= b < ctx.n_threads() && a / 4 == b / 4 && (r == 0 || r
            == 2) implies #[trigger] row_max_matches(ctx, post, g, a, b, r) by {
        assert(row_max_matches(ctx, pre, g, a, b, r));
        touch((post.threads[a], post.threads[b]));
        assert forall|k: nat|
            #![trigger row_max_at(p,post.threads[a].pc,g.th[a],r,k)]
            #![trigger row_max_at(p,post.threads[b].pc,g.th[b],r,k)]
            true implies row_max_at(p, post.threads[a].pc, g.th[a], r, k) == row_max_at(
            p,
            pre.threads[a].pc,
            g.th[a],
            r,
            k,
        ) && row_max_at(p, post.threads[b].pc, g.th[b], r, k) == row_max_at(
            p,
            pre.threads[b].pc,
            g.th[b],
            r,
            k,
        ) by {}
    }
    assert forall|a: int, b: int|
        0 <= a < ctx.n_threads() && 0 <= b < ctx.n_threads() && a / 4 == b
            / 4 implies #[trigger] packed_peers(ctx, post, g, a, b) by {
        assert(packed_peers(ctx, pre, g, a, b));
        touch((post.threads[a], post.threads[b]));
    }
    assert(rescaling_history(ctx, post, g));
    assert forall|u: int|
        0 <= u < ctx.n_threads() && u / 4 == t / 4 && p.stage2_pc <= (#[trigger] post.threads[u]).pc
            < p.advance_pc && g.th[t].iter == g.th[u].iter implies {
        &&& g.th[t].o_tile[0].m_new_ideal == g.th[u].o_tile[0].m_new_ideal
        &&& g.th[t].o_tile[2].m_new_ideal == g.th[u].o_tile[2].m_new_ideal
        &&& packed_peers(ctx, post, g, t, u)
    } by {
        lemma_new_max_agreement(ctx, post, g, t, u);
    }
}

proof fn lemma_pack_lane(ctx: TcCtaCtx, x: RescalingLane, t: int)
    requires
        ctx.wf(),
        x.th.pc >= ctx.plan.pcs.pack_pc,
        x.th.pc <= ctx.plan.pcs.stage2_pc,
        rescaling_outputs(ctx, x, t),
        rescaling_weight_registers(ctx, x, t),
        lane_weights_match(ctx, x.gt, t),
        rescaling_packed_prefix(ctx, x, t, x.th.pc as int - ctx.plan.pcs.pack_pc),
    ensures
        lane_s1_ok(ctx, x, t),
        lane_max_ok(ctx, x, t),
        lane_ex2_ok(ctx, x, t),
{
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    reveal(lane_max_ok);
    reveal(lane_ex2_ok);
}

proof fn lemma_pack_peers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        cta_nonbranch_frame(pre, post, t),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < post.threads[t].pc <= ctx.plan.pcs.stage2_pc,
        tc_rescaling_s1_ok(ctx, post, g, t),
        tc_rescaling_max_ok(ctx, post, g, t),
        tc_rescaling_ex2_ok(ctx, post, g, t),
        rescaling_history(ctx, post, g),
    ensures
        tc_rescaling_local_inv(ctx, post, g),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let p = ctx.plan.pcs;
    reveal(tc_rescaling_local_inv);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_rescaling_s1_ok(
        ctx,
        post,
        g,
        u,
    ) && tc_rescaling_max_ok(ctx, post, g, u) && tc_rescaling_ex2_ok(ctx, post, g, u) by {
        assert(tc_rescaling_s1_ok(ctx, pre, g, u));
        if u != t {
            touch(post.threads[u]);
            assert(rescaling_lane(post, g, u) == rescaling_lane(pre, g, u));

        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies tc_warp_phase(
        p,
        g.th[u].iter,
        (#[trigger] post.threads[u]).pc,
    ) == tc_warp_phase(p, g.th[u].iter, pre.threads[u].pc) by {}
    assert forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_warp_phase(
        p,
        g.th[32 * w + l].iter,
        (#[trigger] post.threads[32 * w + l]).pc,
    ) == tc_warp_phase(p, g.th[32 * w].iter, post.threads[32 * w].pc) by {
        touch((pre.threads[32 * w + l], post.threads[32 * w], post.threads[32 * w + l]));
    }
}

proof fn lemma_pack_local(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        pre.threads[t].r.len() == ctx.p.reg_r_count,
        cta_nonbranch_frame(pre, post, t),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < ctx.plan.pcs.stage2_pc,
        rescaling_lane(post, g, t) == pack_result(
            ctx,
            rescaling_lane(pre, g, t),
            t,
            pre.threads[t].pc as int - ctx.plan.pcs.pack_pc,
        ),
    ensures
        tc_rescaling_local_inv(ctx, post, g),
        group_weights_match(ctx, post, g, t),
        rescaling_outputs(ctx, rescaling_lane(post, g, t), t),
        rescaling_packed_prefix(
            ctx,
            rescaling_lane(post, g, t),
            t,
            post.threads[t].pc as int - ctx.plan.pcs.pack_pc,
        ),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let p = ctx.plan.pcs;
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g, t);
    let r = pre.threads[t].pc as int - p.pack_pc;
    reveal(tc_rescaling_local_inv);
    assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    reveal(lane_ex2_ok);
    lemma_pack_prefix(ctx, x, t, r);
    lemma_pack_history(ctx, pre, post, g, t);
    lemma_pack_lane(ctx, y, t);
    lemma_pack_peers(ctx, pre, post, g, t);
}

#[verifier::rlimit(30)]
proof fn lemma_pack_thread(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < ctx.plan.pcs.stage2_pc,
        rescaling_lane(post, g, t) == pack_result(
            ctx,
            rescaling_lane(pre, g, t),
            t,
            pre.threads[t].pc as int - ctx.plan.pcs.pack_pc,
        ),
        post.threads[t].pc == ctx.plan.pcs.stage2_pc ==> tc_th_loop_s2_ok(ctx, post, g, t),
    ensures
        tc_th_loop_ok(ctx, post, g, t),
        tc_th_persist_ok(ctx, post, g, t),
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_ex2_plan(ctx);
    let p = ctx.plan.pcs;
    let a = pre.threads[t];
    let b = post.threads[t];
    let r = a.pc as int - p.pack_pc;
    let dst = ctx.plan.lp.lsc@[r];
    let regs = &ctx.plan.regs;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert(spec_state_well_formed(a));
    assert(tc_th_loop_ok(ctx, pre, g, t) && tc_th_persist_ok(ctx, pre, g, t));
    assert(!persist_r_ids(regs).contains(dst.id) && !loop_state_r_ids(regs).contains(dst.id));
    assert forall|i: int| 0 <= i < b.r.len() && i != dst.id implies #[trigger] b.r[i]
        == a.r[i] by {}
    assert(spec_state_well_formed(b));
    assert(tc_th_loop_ok(ctx, post, g, t));
    assert(tc_th_persist_ok(ctx, post, g, t));
}

#[verifier::rlimit(30)]
pub proof fn lemma_rescaling_pack_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.pack_pc <= pre.threads[t].pc < ctx.plan.pcs.stage2_pc,
        rescaling_no_pending(pre, t),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        cta_nonbranch_frame(pre, post, t),
        forall|s: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, s, t) ==> s == post,
        tc_cta_inv(ctx, post, g),
        tc_rescaling_local_inv(ctx, post, g),
        post.threads[t].pc == pre.threads[t].pc + 1,
        post.threads[t].pc == ctx.plan.pcs.stage2_pc ==> {
            &&& tc_th_loop_s2_ok(ctx, post, g, t)
            &&& (ctx.geo().backend == TcBackend::Wgmma ==> tc_hopper_s2_entry_ok(ctx, post, g, t))
            &&& (ctx.geo().backend == TcBackend::MmaSync ==> mma_s2_entry_ok(ctx, post, g, t))
        },
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let p = ctx.plan.pcs;
    assert(rescaling_weight_registers(ctx, rescaling_lane(pre, g, t), t)) by {
        reveal(tc_rescaling_local_inv);
        reveal(lane_ex2_ok);
        assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    }
    let post = lemma_rescaling_pack_step(ctx, pre, g, t);
    reveal(tc_inv_shapes);
    assert(pre.threads[t].r.len() == ctx.p.reg_r_count);
    lemma_pack_local(ctx, pre, post, g, t);
    reveal(tc_inv_threads);
    assert(tc_th_loop_ok(ctx, pre, g, t));
    if post.threads[t].pc == p.stage2_pc {
        lemma_rescaling_stage2_entry(ctx, post, g, t);
    }
    lemma_pack_thread(ctx, pre, post, g, t);
    assert(rescaling_scalar_frame(ctx, pre, post, g, g, t));
    lemma_rescaling_shared_frame(ctx, pre, post, g, g, t);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[u]).pc;
        if pc < p.loop_hdr_pc {
            tc_th_prologue_ok(ctx, post, g, u)
        } else if pc < p.loop_exit_pc {
            tc_th_persist_ok(ctx, post, g, u) && tc_th_loop_ok(ctx, post, g, u)
        } else {
            tc_th_persist_ok(ctx, post, g, u) && tc_th_epi_ok(ctx, post, g, u)
        }
    } by {
        if u != t {
            touch(pre.threads[u]);
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g, u);
        }
    }
    post
}

} // verus!
