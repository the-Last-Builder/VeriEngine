//! CTA shape, control, and persistent register preservation at the eight shuffles.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_frame_th::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_rescaling_warp::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::model_proofs::warp::shuffle::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::shuffle::*;
use vstd::prelude::*;

verus! {

pub open spec fn shuffle_write(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let a = pre.threads[t];
    let b = post.threads[t];
    let dst = ctx.plan.lp.f_sc[2].id;
    &&& b.pc == a.pc + 1 && a.r == b.r && a.p == b.p && a.h == b.h && a.rd == b.rd && a.mem == b.mem
    &&& spec_state_well_formed(b) && spec_same_register_shape(a, b)
    &&& (forall|id: int| 0 <= id < a.f.len() && id != dst ==> #[trigger] b.f[id] == a.f[id])
    &&& (forall|id: u32|
        id != dst ==> #[trigger] post.ideal_regs[t].get(id) == pre.ideal_regs[t].get(id))
}

pub proof fn lemma_shuffle_writes(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
    ensures
        forall|l: int| 0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_shuffle_ready(ctx, pre, g, w);
    let b = 32 * w;
    let pc = pre.threads[b].pc;
    lemma_rescaling_line_scope(ctx, pc);
    let lanes = pre.threads.subrange(b, b + 32);
    let next = post.threads.subrange(b, b + 32);
    let out = shuffle_result(shuffle_context(ctx, w), pre, pc);
    lemma_shuffle_execute(shuffle_context(ctx, w), pre, pc);
    assert(shuffle_step(ctx.lines(), lanes) == Some(next)) by {
        reveal(cta_step_warp);
    }
    assert(lanes[0].pc == pc);
    let inst = rescaling_shuffle_inst(ctx, pc);
    let dst = ctx.plan.lp.f_sc[2];
    assert(inst->ShflSyncBflyF32_dst_f == dst);
    assert forall|l: int| 0 <= l < 32 implies #[trigger] shuffle_write(ctx, pre, post, b + l) by {
        lemma_shuffle_lane(ctx.lines(), lanes, next, l);
        assert(lanes[l] == pre.threads[b + l] && next[l] == post.threads[b + l]);
        let v = shuffle_ideals(pre, w);
        let u = shuffle_peer(l, inst->ShflSyncBflyF32_offset);
        let src = inst->ShflSyncBflyF32_src_f;
        assert(post.ideal_regs[b + l] == write_ideal_reg(v[l], dst, v[u].regs.get(src.id)).regs);
    }
}

proof fn lemma_shuffle_shapes(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        forall|l: int| 0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l),
    ensures
        tc_inv_shapes(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    let b = 32 * w;
    reveal(tc_inv_shapes);
    assert forall|t: int| #![trigger post.threads[t]] 0 <= t < n implies {
        let th = post.threads[t];
        let gt = g.th[t];
        &&& th.pc < ctx.lines().len()
        &&& spec_state_well_formed(th)
        &&& spec_state_reg_counts_match(th, &ctx.p)
        &&& gt.iter <= ctx.num_iters()
        &&& gt.slot_laps.len() == geo.stages as nat && gt.empty_laps.len() == geo.stages as nat
        &&& gt.s1_dots.len() == geo.s_reg_count() && gt.s_scaled.len() == geo.s_reg_count()
        &&& gt.p_f32.len() == geo.s_reg_count() && gt.p_bf16.len() == geo.s_reg_count()
        &&& gt.o_acc.len() == geo.o_reg_count() && gt.o_tile.len() == geo.o_reg_count()
        &&& gt.o_norm_f32.len() == geo.o_reg_count() && gt.o_out_bf16.len() == geo.o_reg_count()
        &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
        &&& post.block_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
        &&& post.warp_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
        &&& post.wg_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
        &&& (t > 0 ==> th.mem == ctx.mem)
        &&& (t == 0 && (forall|ti: int| 0 <= ti < n_tiles ==> !#[trigger] g.epi.store_retired[ti])
            ==> th.mem == ctx.mem)
    } by {
        touch(pre.threads[t]);
        if b <= t < b + 32 {
            let l = t - b;
            assert(shuffle_write(ctx, pre, post, b + l));
            assert(pre.threads[b + l].pc == pre.threads[b].pc);
            let a = pre.threads[t].pc;
            let c = post.threads[t].pc;
            let i = g.th[t].iter;
            assert(tc_bar_epoch_of(ctx, i, a) == tc_bar_epoch_of(ctx, i, c));
            assert(tc_hist_of(ctx, i, c, CollectiveScope::Warp) == tc_hist_of(
                ctx,
                i,
                a,
                CollectiveScope::Warp,
            ));
        }
    }
}

#[verifier::rlimit(20)]
proof fn lemma_shuffle_thread(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc),
        shuffle_write(ctx, pre, post, t),
    ensures
        tc_th_persist_ok(ctx, post, g, t),
        tc_th_loop_ok(ctx, post, g, t),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_threads);
    let a = pre.threads[t];
    let b = post.threads[t];
    let p = ctx.plan.pcs;
    let regs = &ctx.plan.regs;
    let lp = &ctx.plan.lp;
    let s = lp.f_sc[2];
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
    assert forall|r: RegF32| r.id != s.id implies spec_current_f(b, r) == spec_current_f(a, r)
        && #[trigger] ideal_reg(
        b,
        IdealValues { regs: post.ideal_regs[t], words: post.global_ideal },
        r,
    ) == ideal_reg(a, IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal }, r) by {
        touch((b.f[r.id as int], post.ideal_regs[t].get(r.id)));
    }
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies (#[trigger] regs.o_regs@[i]).id
        != s.id by {}
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies (#[trigger] lp.s_regs@[i]).id
        != s.id by {}
    if a.pc < p.ex2_pc {
        assert(tc_th_loop_scaled_ok(ctx, pre, g, t));
        assert forall|i: int|
            #![trigger g.th[t].s_scaled[i]]
            0 <= i < ctx.geo().s_reg_count() implies spec_current_f(b, lp.s_regs@[i])
            == spec_current_f(a, lp.s_regs@[i]) by {
            let r = lp.s_regs@[i];
            touch((b.f[r.id as int], post.ideal_regs[t].get(r.id)));
        }
        assert(tc_th_loop_scaled_ok(ctx, post, g, t));
    }
    assert(tc_th_loop_ok(ctx, post, g, t));
    assert(tc_th_persist_ok(ctx, post, g, t));
}

pub proof fn lemma_shuffle_cta(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_rescaling_local_inv(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
        ctx.geo().backend == TcBackend::MmaSync ==> tc_mma_local_inv(ctx, pre, g),
    ensures
        tc_cta_inv(ctx, post, g),
        forall|l: int| 0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_shuffle_writes(ctx, pre, post, g, w);
    lemma_shuffle_shapes(ctx, pre, post, g, w);
    lemma_shuffle_barriers(ctx, pre, post, g, w);
    lemma_shuffle_smem(ctx, pre, post, g, w);
    lemma_tc_events_cong(ctx, pre, post, g, g);
    lemma_tc_pending_cong(ctx, pre, post, g, g);
    let p = ctx.plan.pcs;
    let b = 32 * w;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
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
        touch(pre.threads[u]);
        if b <= u < b + 32 {
            assert(pre.threads[b + (u - b)].pc == pre.threads[b].pc);
            assert(shuffle_write(ctx, pre, post, b + (u - b)));
            lemma_shuffle_thread(ctx, pre, post, g, u);
        } else {
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g, u);
        }
    }
}

} // verus!
