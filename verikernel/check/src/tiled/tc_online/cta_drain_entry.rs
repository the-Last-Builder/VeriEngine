//! Quiescence of the input pipeline at the first output barrier.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_epi::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_ring_inv::*;
use super::cta_wgmma::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// A warpgroup can still have instructions in flight after another exits.
pub proof fn lemma_tc_idle_group(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        st.threads[t].pc < ctx.plan.pcs.loop_hdr_pc || st.threads[t].pc
            >= ctx.plan.pcs.loop_exit_pc,
    ensures
        forall|i: int|
            0 <= i < st.pending_wgmmas.len() ==> (#[trigger] st.pending_wgmmas[i]).warpgroup != (t
                / 128) as nat,
{
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_prologue_geo_facts(ctx);
        lemma_hopper_pcs_order(ctx);
        reveal(tc_wgmma_local_inv);
        let wg = t / 128;
        let b = 128 * wg;
        let ops = tc_wgmma_ops_per_iter(ctx.geo());
        assert(tc_hopper_wg_ok(ctx, st, g, wg));
        assert(st.threads[b + (t - b)].pc == st.threads[t].pc);
        assert(tc_wg_epoch_of(ctx, g.th[t].iter, st.threads[t].pc) == tc_wg_epoch_of(
            ctx,
            g.th[b].iter,
            st.threads[b].pc,
        ));
        lemma_mod_multiples_vanish(ctx.num_iters() as int, 0, ops as int);
        assert(tc_wg_epoch_of(ctx, g.th[b].iter, st.threads[b].pc) % ops == 0);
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

pub proof fn lemma_tc_epi_active(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc >= ctx.plan.pcs.loop_exit_pc,
    ensures
        epi_active(ctx, st),
{
    lemma_prologue_geo_facts(ctx);
    if st.pending_wgmmas.len() > 0 {
        reveal(tc_inv_pending);
        let pw = st.pending_wgmmas[0];
        assert(tc_pending_wgmma_ok(ctx, g, pw));
        lemma_tc_idle_group(ctx, st, g, 128 * (pw.warpgroup as int));
    }
}

pub proof fn lemma_tc_all_arrived(a: Seq<bool>)
    requires
        forall|t: int| 0 <= t < a.len() ==> #[trigger] a[t],
    ensures
        tc_unarrived_count(a) == 0,
    decreases a.len(),
{
    reveal(Seq::filter);
    if a.len() > 0 {
        assert(a.last());
        assert forall|t: int| 0 <= t < a.drop_last().len() implies #[trigger] a.drop_last()[t] by {
            assert(a.drop_last()[t] == a[t]);
        }
        lemma_tc_all_arrived(a.drop_last());
    }
}

/// Once the producer and every consumer count the same number of visits,
/// a readable slot would have a completed but unadvanced empty barrier.
proof fn lemma_tc_empty_slot(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: nat)
    requires
        tc_full_cta_inv(ctx, st, g),
        epi_active(ctx, st),
        s < ctx.geo().stages,
    ensures
        g.slots[s as int] is Empty,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_threads);
    reveal(tc_ring_local_inv);
    reveal(tc_inv_barriers);
    assert(tc_th_epi_ok(ctx, st, g, 0));
    assert(tc_leader_issued_count(ctx, st, g) == ctx.num_iters());
    assert(tc_producer_slot(ctx, st, g, s));
    assert(tc_consumer_slot(ctx, st, g, 0, s));
    assert(tc_bar_slot_ok(ctx, st, g, s));
    if g.slots[s as int] is Readable {
        let a = g.slots[s as int]->Readable_arrived;
        assert forall|t: int| 0 <= t < a.len() implies #[trigger] a[t] by {
            assert(tc_th_epi_ok(ctx, st, g, t));
            assert(tc_consumed(ctx, st, g, t) == ctx.num_iters());
            assert(tc_consumer_slot(ctx, st, g, t, s));
        }
        lemma_tc_all_arrived(a);
        assert(st.barriers.dom().contains(ctx.empty_bar_addr(s)));
    }
}

pub proof fn lemma_tc_input_drained(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
        epi_active(ctx, st),
        !(g.q_phase is ReusedForO),
    ensures
        epi_entry(ctx, st, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        reveal(tc_inv_barriers);
        reveal(tc_epi_local_inv);
        assert(tc_th_persist_ok(ctx, st, g, 0));
        assert(tc_bar_thread_ok(ctx, st, g, 0));
        assert(st.consumer_cursor[0].dom().contains(ctx.q_bar_addr()));
        assert(st.barriers[ctx.q_bar_addr()].generation >= 1);
    }
    assert forall|s: nat| s < ctx.geo().stages implies (#[trigger] g.slots[s as int]) is Empty by {
        lemma_tc_empty_slot(ctx, st, g, s);
    }
    assert(st.pending_loads.len() == 0) by {
        reveal(tc_inv_pending);
        if st.pending_loads.len() > 0 {
            assert(tc_pending_load_ok(ctx, g, st.pending_loads[0]));
        }
    }
    assert forall|a: int| !#[trigger] st.smem_unpublished_generic.dom().contains(a) by {
        if st.smem_unpublished_generic.dom().contains(a) {
            let o = st.smem_unpublished_generic[a] as int;
            assert(st.threads[o].pc >= ctx.plan.pcs.loop_exit_pc);
        }
    }
    reveal(tc_ring_local_inv);
}

} // verus!
