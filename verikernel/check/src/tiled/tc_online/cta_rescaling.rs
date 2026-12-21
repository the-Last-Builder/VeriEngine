//! Shared CTA rescaling operations from score scaling to Stage-2 entry.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_dispatch::*;
pub use super::cta_rescaling_frame::*;
use super::cta_rescaling_history::*;
pub use super::cta_rescaling_inv::*;
pub use super::cta_rescaling_plan::*;
use super::cta_rescaling_publish::*;
pub use super::cta_rescaling_scope::*;
pub use super::cta_rescaling_single::*;
use super::cta_rescaling_sum_shuffle::*;
use super::cta_rescaling_warp::*;
use super::cta_rescaling_warp_frame::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// The CTA and rescaling invariants, plus the active backend's synchronization facts.
pub open spec fn rescaling_context(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& ctx.wf()
    &&& tc_cta_inv(ctx, st, g)
    &&& tc_rescaling_local_inv(ctx, st, g)
    &&& match ctx.geo().backend {
        TcBackend::Wgmma => tc_wgmma_local_inv(ctx, st, g),
        TcBackend::MmaSync => tc_mma_local_inv(ctx, st, g),
    }
}

pub open spec fn warp_phases_agree(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let p = ctx.plan.pcs;
    forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 ==> tc_warp_phase(
            p,
            g.th[32 * w + l].iter,
            (#[trigger] st.threads[32 * w + l]).pc,
        ) == tc_warp_phase(p, g.th[32 * w].iter, st.threads[32 * w].pc)
}

proof fn lemma_shuffle_history(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, w: int)
    requires
        rescaling_context(ctx, pre, g),
        shuffle_frame(ctx, pre, post, w),
    ensures
        warp_phases_agree(ctx, post, g),
        pre.threads[32 * w].pc != ctx.plan.pcs.sum_shfl0_pc ==> rescaling_history(ctx, post, g),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_shuffle_ready(ctx, pre, g, w);
    let p = ctx.plan.pcs;
    let b = 32 * w;
    reveal(tc_rescaling_local_inv);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let a = (#[trigger] pre.threads[u]).pc;
        let c = post.threads[u].pc;
        &&& (a == c || (a == pre.threads[b].pc && c == a + 1))
        &&& (p.rescale_pc + 1 < c < p.advance_pc ==> p.rescale_pc + 1 < a < p.advance_pc && (
        p.stage2_pc <= c ==> p.stage2_pc <= a) && (p.pack_pc <= c ==> p.pack_pc <= a))
        &&& completed_tiles(p, a, g.th[u].iter) == completed_tiles(p, c, g.th[u].iter)
    } by {
        touch(post.threads[u]);
        if b <= u < b + 32 {
            touch((pre.threads[b + (u - b)], post.threads[b + (u - b)]));
        }
    }
    if pre.threads[b].pc != p.sum_shfl0_pc {
        lemma_history_frame(ctx, pre, post, g, g);
    }
    assert forall|v: int, l: int|
        0 <= v < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_warp_phase(
        p,
        g.th[32 * v + l].iter,
        (#[trigger] post.threads[32 * v + l]).pc,
    ) == tc_warp_phase(p, g.th[32 * v].iter, post.threads[32 * v].pc) by {
        touch((pre.threads[32 * v + l], post.threads[32 * v]));
        if w == v {
            assert(g.th[32 * w + l].iter == g.th[32 * w].iter);
            assert(post.threads[b + 0].pc == pre.threads[b].pc + 1);
            assert(post.threads[b + l].pc == pre.threads[b].pc + 1);
        } else {
            assert(post.threads[32 * v + l] == pre.threads[32 * v + l]);
            assert(post.threads[32 * v] == pre.threads[32 * v]);
            assert(tc_warp_phase(p, g.th[32 * v + l].iter, pre.threads[32 * v + l].pc)
                == tc_warp_phase(p, g.th[32 * v].iter, pre.threads[32 * v].pc));
        }
    }
}

/// Execute a converged butterfly instruction and gather row weights at the first sum shuffle.
pub proof fn lemma_rescaling_canonical_step_warp(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    w: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        rescaling_context(ctx, pre, g),
        0 <= w < ctx.n_threads() / 32,
        rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[32 * w].pc),
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] pre.threads[32 * w + l]).pc == pre.threads[32 * w].pc,
    ensures
        ({
            let (post, g2) = out;
            let pc = pre.threads[32 * w].pc;
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
            )
            &&& cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
                w,
                pc,
            )
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_rescaling_local_inv(ctx, post, g2)
            &&& rescaling_history(ctx, post, g2)
            &&& warp_phases_agree(ctx, post, g2)
            &&& g2 == shuffle_ghost(ctx, pre, g, w) && shuffle_frame(ctx, pre, post, w)
            &&& (forall|l: int|
                0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l))
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_pending(ctx, pre, g, 32 * w);
    let post = lemma_rescaling_shuffle_step(ctx, pre, g, w);
    lemma_shuffle_cta(ctx, pre, post, g, w);
    lemma_shuffle_history(ctx, pre, post, g, w);
    if pre.threads[32 * w].pc == ctx.plan.pcs.sum_shfl0_pc {
        lemma_gather_cta(ctx, post, g, w);
        lemma_gather_history(ctx, pre, post, g, w);
    }
    lemma_shuffle_local(ctx, pre, post, g, w);
    (post, shuffle_ghost(ctx, pre, g, w))
}

/// Recover the ghost update for a given shuffle step.
pub proof fn lemma_rescaling_warp_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        rescaling_context(ctx, pre, g),
        rescaling_in_range(ctx.plan.pcs, pc),
        cta_state_shapes(post, ctx.n_threads()),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            w,
            pc,
        ),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_rescaling_local_inv(ctx, post, g2),
        rescaling_history(ctx, post, g2),
        warp_phases_agree(ctx, post, g2),
        shuffle_frame(ctx, pre, post, w),
        g2 == shuffle_ghost(ctx, pre, g, w),
        forall|l: int| 0 <= l < 32 ==> #[trigger] shuffle_write(ctx, pre, post, 32 * w + l),
{
    lemma_rescaling_line_scope(ctx, pc);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    assert(0 <= w < ctx.n_threads() / 32 && rescaling_pc_is_warp(ctx.plan.pcs, pc)) by {
        reveal(cta_step_warp);
    }
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] pre.threads[32 * w + l]).pc == pc by {
        reveal(cta_step_warp);
        touch(pre.threads.subrange(32 * w, 32 * w + 32)[l]);
    }
    assert(pre.threads[32 * w + 0].pc == pc);
    let (next, g2) = lemma_rescaling_canonical_step_warp(ctx, pre, g, w);
    lemma_shuffle_unique(shuffle_context(ctx, w), pre, post, pc);
    g2
}

/// Every scalar instruction can advance. Each shuffle can advance once the warp rendezvous is complete.
pub proof fn lemma_rescaling_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        rescaling_context(ctx, st, g),
    ensures
        forall|t: int|
            0 <= t < ctx.n_threads() && rescaling_in_range(
                ctx.plan.pcs,
                (#[trigger] st.threads[t]).pc,
            ) ==> {
                let pc = st.threads[t].pc;
                let line = ctx.lines()[pc as int];
                &&& pc < ctx.lines().len() && spec_state_well_formed(st.threads[t])
                &&& (line_in_scope(line, CollectiveScope::Warp) || exists|next: CtaState|
                 #[trigger]
                    tc_step_env(ctx).step_single(st, next, t))
            },
        forall|gw: int|
            0 <= gw < ctx.n_threads() / 32 ==> {
                let pc = (#[trigger] st.threads[32 * gw]).pc;
                (rescaling_in_range(ctx.plan.pcs, pc) && line_in_scope(
                    ctx.lines()[pc as int],
                    CollectiveScope::Warp,
                ) && (forall|lane: int|
                    0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc))
                    ==> exists|next: CtaState| #[trigger]
                    cta_step_warp(
                        &ctx.l,
                        ctx.svc,
                        ctx.c,
                        ctx.place(),
                        ctx.lines(),
                        ctx.members(),
                        st,
                        next,
                        gw,
                        pc,
                    )
            },
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    assert forall|t: int|
        0 <= t < ctx.n_threads() && rescaling_in_range(
            ctx.plan.pcs,
            (#[trigger] st.threads[t]).pc,
        ) implies {
        let pc = st.threads[t].pc;
        &&& pc < ctx.lines().len() && spec_state_well_formed(st.threads[t])
        &&& (line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) || exists|next: CtaState|
         #[trigger]
            tc_step_env(ctx).step_single(st, next, t))
    } by {
        let pc = st.threads[t].pc;
        lemma_rescaling_line_scope(ctx, pc);
        if !rescaling_pc_is_warp(ctx.plan.pcs, pc) {
            let (post, g2) = lemma_rescaling_canonical_step_single(ctx, st, g, t);
            assert(tc_step_env(ctx).step_single(st, post, t));
        }
    }
    assert forall|w: int| 0 <= w < ctx.n_threads() / 32 implies {
        let pc = (#[trigger] st.threads[32 * w]).pc;
        (rescaling_in_range(ctx.plan.pcs, pc) && line_in_scope(
            ctx.lines()[pc as int],
            CollectiveScope::Warp,
        ) && (forall|l: int| 0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc))
            ==> exists|next: CtaState| #[trigger]
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                st,
                next,
                w,
                pc,
            )
    } by {
        let pc = st.threads[32 * w].pc;
        if rescaling_in_range(ctx.plan.pcs, pc) && line_in_scope(
            ctx.lines()[pc as int],
            CollectiveScope::Warp,
        ) && (forall|l: int| 0 <= l < 32 ==> (#[trigger] st.threads[32 * w + l]).pc == pc) {
            lemma_rescaling_line_scope(ctx, pc);
            let (post, g2) = lemma_rescaling_canonical_step_warp(ctx, st, g, w);
            assert(cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                st,
                post,
                w,
                pc,
            ));
        }
    }
}

} // verus!
