//! Barrier counts, phases, and visibility for ring slots and CTA threads.
use super::cta_ctx::*;
use super::cta_inv_base::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Per-slot KV ring barrier clause of `tc_inv_barriers`.
pub open spec fn tc_bar_slot_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, si: nat) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let released = st.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat;
    let fm = ctx.full_bar_addr(si);
    let em = ctx.empty_bar_addr(si);
    match g.slots[si as int] {
        TcSlotPhase::Uninit => !st.barriers.dom().contains(fm) && !st.barriers.dom().contains(em),
        TcSlotPhase::HalfInit => st.barriers.get(fm) == Some(phase::start(fm, 1nat))
            && st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_released.get(fm) == Some(
            false,
        ) && !st.barriers.dom().contains(em),
        TcSlotPhase::Empty { ep } => {
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(released) && st.barrier_released.get(em)
                == Some(released)
            &&& st.barriers[fm].generation == ep && st.barriers[fm].expected == 1
            &&& st.barriers[fm].pending == 1 && st.barriers[fm].debt == 0
                && st.barriers[fm].observed
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
            &&& st.barriers[em].pending == n && st.barriers[em].debt == 0
            &&& (ep == 0 ==> st.barriers[em].observed)
            &&& (ep > 0 ==> st.barrier_phase_vclock.dom().contains((em, (ep - 1) as nat))
                && st.barrier_phase_vclock[(em, (ep - 1) as nat)].len() == n
                && st.barrier_phase_tma.dom().contains((em, (ep - 1) as nat)) && tma_has_acquired(
                st.barrier_phase_tma[(em, (ep - 1) as nat)],
                fm,
                (ep - 1) as nat,
            ))
        },
        TcSlotPhase::Filling { ep, iter, issued, expect_done } => {
            &&& iter < ctx.num_iters() && tc_c_slot(geo.stages as nat, iter) == si
            &&& iter / (geo.stages as nat) == ep && issued <= (2 * geo.d_halves) as nat
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(true) && st.barrier_released.get(em) == Some(
                true,
            )
            &&& st.barriers[fm].generation == ep && st.barriers[fm].expected == 1
                && st.barriers[fm].observed
            &&& st.barriers[fm].pending == (if expect_done {
                0nat
            } else {
                1nat
            })
            &&& st.barriers[fm].debt == (if expect_done {
                tc_pending_rem(st.pending_loads, fm) as int
            } else {
                (tc_pending_rem(st.pending_loads, fm) as int) - (issued * (
                geo.kv_half_bytes as nat)) as int
            })
            &&& tc_pending_rem(st.pending_loads, fm) <= issued * (geo.kv_half_bytes as nat)
            &&& (expect_done ==> issued == (2 * geo.d_halves) as nat && st.barriers[fm].debt > 0
                && st.barrier_phase_vclock.dom().contains((fm, ep))
                && st.barrier_phase_tma.dom().contains((fm, ep)))
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
            &&& st.barriers[em].pending == n && st.barriers[em].debt == 0
                && st.barriers[em].observed
            &&& (ep > 0 ==> st.barrier_phase_vclock.dom().contains((em, (ep - 1) as nat))
                && st.barrier_phase_tma.dom().contains((em, (ep - 1) as nat)) && (forall|u: int|
                0 <= u < n ==> st.vclock[0][u] >= st.barrier_phase_vclock[(em, (ep - 1) as nat)][u])
                && tma_has_acquired(st.tma_acquired[0], fm, (ep - 1) as nat))
        },
        TcSlotPhase::Readable { ep, iter, arrived } => {
            &&& iter < ctx.num_iters() && tc_c_slot(geo.stages as nat, iter) == si
            &&& iter / (geo.stages as nat) == ep && arrived.len() == n
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(true) && st.barrier_released.get(em) == Some(
                true,
            )
            &&& st.barriers[fm].generation == ep + 1 && st.barriers[fm].expected == 1
            &&& st.barriers[fm].pending == 1 && st.barriers[fm].debt == 0
            &&& st.barrier_phase_vclock.dom().contains((fm, ep))
            &&& st.barrier_phase_tma.dom().contains((fm, ep))
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
                && st.barriers[em].observed
            &&& st.barriers[em].debt == 0 && st.barriers[em].pending == tc_unarrived_count(arrived)
            &&& (forall|t: int|
                0 <= t < n && #[trigger] arrived[t] ==> {
                    let key = (em, ep);
                    st.barrier_phase_vclock.dom().contains(key)
                        && st.barrier_phase_tma.dom().contains(key)
                        && st.barrier_phase_vclock[key].len() == n && tma_has_acquired(
                        st.barrier_phase_tma[key],
                        fm,
                        ep,
                    )
                })
        },
    }
}

/// Per-thread barrier visibility & cursor clause of `tc_inv_barriers`.
pub open spec fn tc_bar_thread_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    let gt = g.th[t];
    &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(st, t, qb) && (
    forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < geo.stages ==> barrier_visible_to(st, t, ctx.full_bar_addr(si)) && barrier_visible_to(
            st,
            t,
            ctx.empty_bar_addr(si),
        )))
    &&& (gt.q_waited ==> st.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
        st.tma_acquired[t],
        qb,
        0nat,
    ))
    &&& (!gt.q_waited ==> !st.consumer_cursor[t].dom().contains(qb))
    &&& (forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < geo.stages ==> {
            let fm = ctx.full_bar_addr(si);
            let lap = gt.slot_laps[si as int];
            &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                st.tma_acquired[t],
                fm,
                (lap - 1) as nat,
            ) && (st.barriers.dom().contains(fm) && st.barriers[fm].generation == lap
                ==> st.barriers[fm].observed))
        })
    &&& (t == 0 ==> forall|si: nat|
        #![trigger ctx.empty_bar_addr(si)]
        si < geo.stages ==> {
            let em = ctx.empty_bar_addr(si);
            let lap = gt.empty_laps[si as int];
            &&& (lap == 0 ==> !st.consumer_cursor[0].dom().contains(em))
            &&& (lap > 0 ==> st.consumer_cursor[0].get(em) == Some(lap))
        })
}

/// Clause 2: Barrier domain, `Phase` counts/gens/debts, release visibility, cursors, and vclocks.
#[verifier::opaque]
pub open spec fn tc_inv_barriers(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    let released = st.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat;
    &&& (forall|mb: int| #[trigger]
        st.barriers.dom().contains(mb) ==> {
            mb == qb || exists|si: nat|
                si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si))
        })
    &&& match g.q_phase {
        TcQPhase::Uninit => !st.barriers.dom().contains(qb),
        TcQPhase::Init => st.barriers.get(qb) == Some(phase::start(qb, 1nat))
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            released,
        ),
        TcQPhase::Filling { issued, expect_done } => st.barriers.dom().contains(qb)
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            true,
        ) && st.barriers[qb].generation == 0 && st.barriers[qb].expected == 1
            && st.barriers[qb].observed && st.barriers[qb].pending == (if expect_done {
            0nat
        } else {
            1nat
        }) && st.barriers[qb].debt == (if expect_done {
            tc_pending_rem(st.pending_loads, qb) as int
        } else {
            (tc_pending_rem(st.pending_loads, qb) as int) - (issued * 8192nat) as int
        }) && tc_pending_rem(st.pending_loads, qb) <= issued * 8192nat && (expect_done ==> issued
            == (geo.n_wgs * geo.d_halves) as nat && st.barriers[qb].debt > 0
            && st.barrier_phase_vclock.dom().contains((qb, 0nat))
            && st.barrier_phase_tma.dom().contains((qb, 0nat))),
        TcQPhase::Ready | TcQPhase::ReusedForO => st.barriers.dom().contains(qb)
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            true,
        ) && st.barriers[qb].generation == 1 && st.barriers[qb].expected == 1
            && st.barriers[qb].pending == 1 && st.barriers[qb].debt == 0
            && st.barrier_phase_vclock.dom().contains((qb, 0nat))
            && st.barrier_phase_tma.dom().contains((qb, 0nat)),
    }
    &&& (forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, st, g, si)]
        si < geo.stages ==> tc_bar_slot_ok(ctx, st, g, si))
    &&& (forall|t: int|
        #![trigger g.th[t]]
        #![trigger st.threads[t]]
        #![trigger tc_bar_thread_ok(ctx, st, g, t)]
        0 <= t < n ==> tc_bar_thread_ok(ctx, st, g, t))
}

} // verus!
