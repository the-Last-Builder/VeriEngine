//! Single-thread safety and canonical progress across the loop control bands.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_adv::*;
use super::cta_ring_cons::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_pref::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_epochs::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Each ring instruction lies between completed warpgroup operations.
pub proof fn lemma_ring_lane(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_ring_local_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        tc_ring_pc(ctx.plan.pcs, st.threads[t].pc),
    ensures
        tc_ring_lane(ctx, st, g, t),
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_pcs_order(ctx);
        reveal(tc_wgmma_local_inv);
        let wg = t / 128;
        let lead = 128 * wg;
        let pc = st.threads[t].pc;
        let it = g.th[t].iter;
        let wgc = tc_wgmma_ops_per_iter(ctx.geo());
        assert(tc_hopper_wg_ok(ctx, st, g, wg));
        assert(tc_wg_epoch_of(ctx, it, pc) == tc_wg_epoch_of(
            ctx,
            g.th[lead].iter,
            st.threads[lead].pc,
        )) by {
            assert(st.threads[lead + (t - lead)].pc == pc);
        }
        let sub = tc_wg_sub_epoch(ctx, pc);
        assert(sub == 0 || sub == wgc);
        assert(it * wgc == wgc * it) by (nonlinear_arith);
        lemma_mod_multiples_vanish(it as int, sub as int, wgc as int);
        lemma_mod_self_0(wgc as int);
        assert(tc_wg_epoch_of(ctx, it, pc) % wgc == 0);
        assert(wg_pending(st.pending_wgmmas, wg as nat).len() == 0);
        assert forall|i: int| 0 <= i < st.pending_wgmmas.len() implies (
        #[trigger] st.pending_wgmmas[i]).warpgroup != wg as nat by {
            if st.pending_wgmmas[i].warpgroup == wg as nat {
                lemma_filter_elem_in(st.pending_wgmmas, wg as nat, i);
            }
        }
    } else {
        reveal(tc_inv_pending);
    }
}

/// Poll the ready path when possible. A miss executes the false-predicate retry.
pub proof fn lemma_ring_canonical_step(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (res:
    (CtaState, TcCtaGhost))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_ring_local_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        tc_ring_pc(ctx.plan.pcs, st.threads[t].pc),
    ensures
        tc_step_env(ctx).step_single(st, res.0, t),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            st,
            res.0,
        ),
        tc_cta_inv(ctx, res.0, res.1),
        tc_ring_local_inv(ctx, res.0, res.1),
{
    lemma_ring_layout(ctx);
    lemma_ring_lane(ctx, st, g, t);
    let p = ctx.plan.pcs;
    let pc = st.threads[t].pc;
    let res = if pc < p.loop_body_pc as nat {
        (lemma_header_canonical(ctx, st, g, t), g)
    } else if pc < p.wait_full_pc as nat {
        lemma_pref_canonical(ctx, st, g, t, None)
    } else if pc < p.stage1_pc as nat {
        lemma_cons_canonical(ctx, st, g, t, None)
    } else {
        lemma_adv_canonical(ctx, st, g, t)
    };
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(cta_step);
    assert(tc_step_env(ctx).step_single(st, res.0, t));
    res
}

/// Single-thread part of CTA safety at all header, prefetch, wait and latch PCs.
pub proof fn lemma_ring_state_safe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_ring_local_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, st, g),
    ensures
        cta_state_shapes(st, ctx.members().len()),
        forall|t: int|
            0 <= t < ctx.n_threads() && tc_ring_pc(ctx.plan.pcs, (#[trigger] st.threads[t]).pc)
                ==> {
                &&& st.threads[t].pc < ctx.lines().len() && spec_state_well_formed(st.threads[t])
                &&& match ctx.lines()[st.threads[t].pc as int] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::BulkWaitGroup { max_pending, .. },
                    } => max_pending <= 7,
                    _ => true,
                }
                &&& exists|next: CtaState| #[trigger] tc_step_env(ctx).step_single(st, next, t)
            },
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    assert forall|t: int|
        0 <= t < ctx.n_threads() && tc_ring_pc(
            ctx.plan.pcs,
            (#[trigger] st.threads[t]).pc,
        ) implies exists|next: CtaState| #[trigger] tc_step_env(ctx).step_single(st, next, t) by {
        let res = lemma_ring_canonical_step(ctx, st, g, t);
        assert(tc_step_env(ctx).step_single(st, res.0, t));
    }
    assert forall|t: int|
        0 <= t < ctx.n_threads() && tc_ring_pc(
            ctx.plan.pcs,
            (#[trigger] st.threads[t]).pc,
        ) implies match ctx.lines()[st.threads[t].pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending, .. } } => max_pending
            <= 7,
        _ => true,
    } by {
        let next = choose|next: CtaState| #[trigger] tc_step_env(ctx).step_single(st, next, t);
        reveal(cta_step_single_thread);
    }
}

} // verus!
