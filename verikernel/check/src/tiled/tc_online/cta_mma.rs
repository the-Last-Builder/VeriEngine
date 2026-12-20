//! Top-level Blackwell (`TcBackend::MmaSync`) Stage-1 and Stage-2 CTA
//! soundness dispatchers: step preservation, safety, and canonical progress.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_mma_inv::*;
pub use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_ld::*;
use super::cta_mma_s1_pure::*;
use super::cta_mma_s1_step::*;
use super::cta_mma_s2_arr::*;
use super::cta_mma_s2_ld::*;
use super::cta_mma_s2_pure::*;
use super::cta_mma_s2_step::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether a Blackwell PC in `mma_in_range` is a warp-collective instruction.
pub open spec fn mma_pc_is_warp(ctx: TcCtaCtx, pc: nat) -> bool {
    let pcs = ctx.plan.pcs;
    let dh_n = ctx.geo().d_halves as int;
    if mma_in_s1(pcs, pc) {
        mma_s1_is_warp(mma_classify_s1(pcs.stage1_pc as int, dh_n, pc as int))
    } else {
        mma_s2_is_warp(mma_classify_s2(pcs.stage2_pc as int, dh_n, pc as int))
    }
}

/// Exact `line_in_scope` classification for every Blackwell Stage-1 and Stage-2 PC.
pub proof fn lemma_mma_line_scope(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        mma_in_range(ctx.plan.pcs, pc),
    ensures
        pc < ctx.lines().len(),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp) <==> mma_pc_is_warp(ctx, pc),
        !(ctx.lines()[pc as int] is Ret),
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
{
    lemma_mma_ctx_facts(ctx);
    let pcs = ctx.plan.pcs;
    if mma_in_s1(pcs, pc) {
        lemma_mma_s1_line_scope(ctx, pc);
    } else {
        lemma_mma_s2_line_scope(ctx, pc);
    }
}

/// Step preservation for any single-thread CTA step inside Blackwell Stage 1 or Stage 2.
pub proof fn lemma_mma_single_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        mma_in_range(ctx.plan.pcs, pre.threads[t].pc),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_matrix_effect(ctx, g, g2, (t, 1), pre.threads[t].pc),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_cta_inv(ctx, post, g2),
        tc_mma_local_inv(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    let pc = pre.threads[t].pc;
    lemma_mma_line_scope(ctx, pc);
    assert(!mma_pc_is_warp(ctx, pc)) by {
        reveal(cta_step_single_thread);
        if mma_in_s1(ctx.plan.pcs, pc) {
            lemma_mma_s1_inst(ctx, pc as int);
        } else {
            lemma_mma_s2_inst(ctx, pc as int);
        }
    }
    if mma_in_s1(ctx.plan.pcs, pc) {
        let (p_can, g2) = lemma_mma_s1_pure_step(ctx, pre, g, t);
        assert(post == p_can);
        g2
    } else if pc == ctx.plan.pcs.arrive_ce_pc as nat {
        let (p_can, g2) = lemma_mma_s2_arrive_step(ctx, pre, g, t);
        assert(post == p_can);
        g2
    } else {
        let p_can = lemma_mma_s2_pure_step(ctx, pre, g, t);
        assert(post == p_can);
        g
    }
}

/// Step preservation for any warp-collective CTA step inside Blackwell Stage 1 or Stage 2.
pub proof fn lemma_mma_warp_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    gw: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        cta_state_shapes(post, 128),
        mma_in_range(ctx.plan.pcs, pc),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            gw,
            pc,
        ),
    ensures
        tc_matrix_effect(ctx, g, g2, (32 * gw, 32), pc),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] post.threads[32 * gw + l]).pc == pc + 1,
        tc_cta_inv(ctx, post, g2),
        tc_mma_local_inv(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_line_scope(ctx, pc);
    assert(0 <= gw < 4 && mma_pc_is_warp(ctx, pc) && pre.threads[32 * gw].pc == pc && forall|
        lane: int,
    |
        0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pc) by {
        reveal(tc_inv_shapes);
        reveal(cta_step_warp);
        if mma_in_s1(ctx.plan.pcs, pc) {
            lemma_mma_s1_inst(ctx, pc as int);
        } else {
            lemma_mma_s2_inst(ctx, pc as int);
        }
        let w_pre = pre.threads.subrange(32 * gw, 32 * gw + 32);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[32 * gw + lane]).pc
            == pc by {
            assert(w_pre[lane] == pre.threads[32 * gw + lane]);
        }
        let _ = pre.threads[32 * gw + 0];
    }
    let dh_n = ctx.geo().d_halves as int;
    if mma_in_s1(ctx.plan.pcs, pc) {
        if mma_classify_s1(ctx.plan.pcs.stage1_pc as int, dh_n, pc as int) is MmaS1 {
            let (p_can, g2) = lemma_mma_s1_mma_step(ctx, pre, g, gw);
            assert(post == p_can);
            g2
        } else {
            lemma_mma_s1_ld_preserves(ctx, pre, post, g, gw);
            g
        }
    } else if mma_classify_s2(ctx.plan.pcs.stage2_pc as int, dh_n, pc as int) is MmaS2 {
        let (p_can, g2) = lemma_mma_s2_mma_step(ctx, pre, g, gw);
        assert(post == p_can);
        g2
    } else {
        lemma_mma_s2_ld_preserves(ctx, pre, post, g, gw);
        g
    }
}

/// Safety obligation for every poised thread and converged warp in Blackwell Stage 1 / Stage 2.
pub proof fn lemma_mma_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
    ensures
        forall|t: int|
            0 <= t < 128 && mma_in_range(ctx.plan.pcs, (#[trigger] st.threads[t]).pc) ==> {
                let pc = st.threads[t].pc;
                let line = ctx.lines()[pc as int];
                &&& pc < ctx.lines().len() && spec_state_well_formed(st.threads[t])
                &&& (line_in_scope(line, CollectiveScope::Warp) || exists|next: CtaState|
                 #[trigger]
                    tc_step_env(ctx).step_single(st, next, t))
            },
        forall|gw: int|
            0 <= gw < 4 ==> {
                let pc = (#[trigger] st.threads[32 * gw]).pc;
                (mma_in_range(ctx.plan.pcs, pc) && line_in_scope(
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
    lemma_mma_ctx_facts(ctx);
    assert(cta_state_shapes(st, 128)) by {
        reveal(tc_inv_shapes);
    }
    assert forall|t: int|
        0 <= t < 128 && mma_in_range(ctx.plan.pcs, (#[trigger] st.threads[t]).pc) implies {
        let pc = st.threads[t].pc;
        let line = ctx.lines()[pc as int];
        &&& pc < ctx.lines().len() && spec_state_well_formed(st.threads[t])
        &&& (line_in_scope(line, CollectiveScope::Warp) || exists|next: CtaState| #[trigger]
            tc_step_env(ctx).step_single(st, next, t))
    } by {
        reveal(tc_inv_shapes);
        let pc = st.threads[t].pc;
        lemma_mma_line_scope(ctx, pc);
        if !mma_pc_is_warp(ctx, pc) {
            if mma_in_s1(ctx.plan.pcs, pc) {
                let (next, _) = lemma_mma_s1_pure_step(ctx, st, g, t);
                assert(tc_step_env(ctx).step_single(st, next, t));
            } else if pc == ctx.plan.pcs.arrive_ce_pc as nat {
                let (next, _) = lemma_mma_s2_arrive_step(ctx, st, g, t);
                assert(tc_step_env(ctx).step_single(st, next, t));
            } else {
                let next = lemma_mma_s2_pure_step(ctx, st, g, t);
                assert(tc_step_env(ctx).step_single(st, next, t));
            }
        }
    }
    assert forall|gw: int| 0 <= gw < 4 implies {
        let pc = (#[trigger] st.threads[32 * gw]).pc;
        (mma_in_range(ctx.plan.pcs, pc) && line_in_scope(
            ctx.lines()[pc as int],
            CollectiveScope::Warp,
        ) && (forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc)) ==> exists|
            next: CtaState,
        | #[trigger]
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
    } by {
        let pc = st.threads[32 * gw].pc;
        if mma_in_range(ctx.plan.pcs, pc) && line_in_scope(
            ctx.lines()[pc as int],
            CollectiveScope::Warp,
        ) && (forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == pc) {
            lemma_mma_line_scope(ctx, pc);
            let dh_n = ctx.geo().d_halves as int;
            if mma_in_s1(ctx.plan.pcs, pc) {
                if mma_classify_s1(ctx.plan.pcs.stage1_pc as int, dh_n, pc as int) is MmaS1 {
                    let (next, _) = lemma_mma_s1_mma_step(ctx, st, g, gw);
                    assert(cta_step_warp(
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
                    ));
                } else {
                    let next = lemma_mma_s1_ld_step(ctx, st, g, gw);
                    assert(cta_step_warp(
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
                    ));
                }
            } else if mma_classify_s2(ctx.plan.pcs.stage2_pc as int, dh_n, pc as int) is MmaS2 {
                let (next, _) = lemma_mma_s2_mma_step(ctx, st, g, gw);
                assert(cta_step_warp(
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
                ));
            } else {
                let next = lemma_mma_s2_ld_step(ctx, st, g, gw);
                assert(cta_step_warp(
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
                ));
            }
        }
    }
}

/// Canonical deterministic progress step for a single-thread Blackwell PC.
pub proof fn lemma_mma_canonical_step_single(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
        0 <= t < 128,
        mma_in_range(ctx.plan.pcs, st.threads[t].pc),
        !mma_pc_is_warp(ctx, st.threads[t].pc),
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                st,
                post,
            )
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_mma_local_inv(ctx, post, g2)
            &&& post.threads[t].pc == st.threads[t].pc + 1
            &&& (forall|u: int|
                0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == st.threads[u].pc)
        }),
{
    lemma_mma_ctx_facts(ctx);
    let pc = st.threads[t].pc;
    let (post, g2) = if mma_in_s1(ctx.plan.pcs, pc) {
        lemma_mma_s1_pure_step(ctx, st, g, t)
    } else if pc == ctx.plan.pcs.arrive_ce_pc as nat {
        lemma_mma_s2_arrive_step(ctx, st, g, t)
    } else {
        (lemma_mma_s2_pure_step(ctx, st, g, t), g)
    };
    assert(cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members(),
        st,
        post,
    )) by {
        reveal(tc_inv_shapes);
        reveal(cta_step);
    }
    (post, g2)
}

/// Canonical deterministic progress step for a converged Blackwell warp-collective PC.
pub proof fn lemma_mma_canonical_step_warp(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    gw: int,
) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
        0 <= gw < 4,
        mma_in_range(ctx.plan.pcs, st.threads[32 * gw].pc),
        mma_pc_is_warp(ctx, st.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] st.threads[32 * gw + lane]).pc == st.threads[32 * gw].pc,
    ensures
        ({
            let (post, g2) = res;
            let pc = st.threads[32 * gw].pc;
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                st,
                post,
            )
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_mma_local_inv(ctx, post, g2)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[32 * gw + lane]).pc == pc + 1)
            &&& (forall|u: int|
                0 <= u < 128 && !(32 * gw <= u < 32 * gw + 32) ==> (#[trigger] post.threads[u]).pc
                    == st.threads[u].pc)
        }),
{
    lemma_mma_ctx_facts(ctx);
    let pc = st.threads[32 * gw].pc;
    let dh_n = ctx.geo().d_halves as int;
    let (post, g2) = if mma_in_s1(ctx.plan.pcs, pc) {
        if mma_classify_s1(ctx.plan.pcs.stage1_pc as int, dh_n, pc as int) is MmaS1 {
            lemma_mma_s1_mma_step(ctx, st, g, gw)
        } else {
            (lemma_mma_s1_ld_step(ctx, st, g, gw), g)
        }
    } else if mma_classify_s2(ctx.plan.pcs.stage2_pc as int, dh_n, pc as int) is MmaS2 {
        lemma_mma_s2_mma_step(ctx, st, g, gw)
    } else {
        (lemma_mma_s2_ld_step(ctx, st, g, gw), g)
    };
    assert(cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members(),
        st,
        post,
    )) by {
        reveal(tc_inv_shapes);
        reveal(cta_step);
    }
    (post, g2)
}

} // verus!
