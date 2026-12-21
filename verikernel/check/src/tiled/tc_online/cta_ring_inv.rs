//! Opaque ring-pipeline local invariant (`tc_ring_local_inv`) covering
//! producer prefetch, consumer slot wait, slot/parity advance, and global
//! producer/consumer epoch separation across Hopper and Blackwell rings.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_plan::*;
use super::cta_tma_kv::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Closed-form count of KV `TmaLoadG2S` tiles issued inside `tc_loop_prefetch_valid` at `pc0`.
pub open spec fn tc_loop_pref_issued_at(geo: TcGeo, body_pc: int, pc0: int) -> nat {
    let p_v0 = body_pc + 14;
    if pc0 <= body_pc + 12 {
        0nat
    } else if pc0 == body_pc + 13 {
        1nat
    } else if geo.d_halves == 1 || pc0 <= p_v0 + 1 {
        2nat
    } else if pc0 <= p_v0 + 3 {
        3nat
    } else {
        4nat
    }
}

/// Number of visits to slot s among the first k iterations.
pub open spec fn tc_laps(n: nat, k: nat, s: nat) -> nat {
    if k > s {
        ((k - 1 - s) as nat) / n + 1
    } else {
        0nat
    }
}

/// An iteration counts as consumed as soon as the thread returns its slot.
pub open spec fn tc_consumed(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> nat {
    let pc = st.threads[t].pc;
    let p = ctx.plan.pcs;
    if pc < p.loop_hdr_pc as nat {
        0nat
    } else if (p.arrive_ce_pc as nat) < pc < p.loop_exit_pc as nat {
        g.th[t].iter + 1
    } else {
        g.th[t].iter
    }
}

/// A successful poll holds the slot up to and including the arrival instruction.
pub open spec fn tc_holds(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, s: nat) -> bool {
    let th = st.threads[t];
    let p = ctx.plan.pcs;
    &&& tc_c_slot(ctx.geo().stages as nat, g.th[t].iter) == s
    &&& (p.wait_full_pc + 5) as nat <= th.pc <= p.arrive_ce_pc as nat
    &&& (th.pc > (p.wait_full_pc + 5) as nat || spec_current_p(th, ctx.plan.lp.loop_p) == Ok(true))
}

/// Relate the consumer cursor and returned epochs to each physical slot.
pub open spec fn tc_consumer_slot(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    s: nat,
) -> bool {
    let n = ctx.geo().stages as nat;
    let lap = tc_laps(n, tc_consumed(ctx, st, g, t), s);
    let held = tc_holds(ctx, st, g, t, s);
    let slot = g.slots[s as int];
    &&& g.th[t].slot_laps[s as int] == lap + (if held {
        1nat
    } else {
        0nat
    })
    &&& match slot {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => lap == 0 && !held,
        TcSlotPhase::Empty { ep } | TcSlotPhase::Filling { ep, .. } => lap == ep && !held,
        TcSlotPhase::Readable { ep, arrived, .. } => {
            &&& lap == ep + (if arrived[t] {
                1nat
            } else {
                0nat
            })
            &&& (held ==> !arrived[t])
        },
    }
}

/// Count a producer visit on the first load, even if the transaction is still open.
pub open spec fn tc_leader_issued_count(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> nat {
    let p = ctx.plan.pcs;
    let pc = st.threads[0].pc;
    let next = g.th[0].iter + ctx.geo().stages as nat;
    let count = if pc > (p.loop_body_pc + 12) as nat {
        next
    } else {
        (next - 1) as nat
    };
    if count < ctx.num_iters() {
        count
    } else {
        ctx.num_iters()
    }
}

pub open spec fn tc_producer_slot(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: nat) -> bool {
    let n = ctx.geo().stages as nat;
    let count = tc_laps(n, tc_leader_issued_count(ctx, st, g), s);
    let th = st.threads[0];
    let b = ctx.plan.pcs.loop_body_pc as nat;
    let claimed = tc_p_slot(n, g.th[0].iter) == s && b + 8 <= th.pc <= b + 12 && (th.pc > b + 8
        || spec_current_p(th, ctx.plan.lp.loop_p) == Ok(true));
    &&& match g.slots[s as int] {
        TcSlotPhase::Empty { ep } => count == ep,
        TcSlotPhase::Filling { ep, .. } | TcSlotPhase::Readable { ep, .. } => count == ep + 1,
        _ => false,
    }
    &&& g.th[0].empty_laps[s as int] == (if claimed || count == 0 {
        count
    } else {
        (count - 1) as nat
    })
}

pub open spec fn tc_ring_epochs_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> g.vt.iter < ctx.num_iters())
    &&& (g.q_phase is Filling ==> g.q_phase->Filling_issued <= 4)
    &&& (g.q_phase is ReusedForO ==> st.threads[0].pc > ctx.plan.pcs.epi_bar0_pc as nat)
    &&& (forall|t: int, s: nat|
        0 <= t < ctx.n_threads() && s < ctx.geo().stages ==> #[trigger] tc_consumer_slot(
            ctx,
            st,
            g,
            t,
            s,
        ))
    &&& (st.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat ==> forall|s: nat|
        s < ctx.geo().stages ==> #[trigger] tc_producer_slot(ctx, st, g, s))
}

/// Per-thread scratch-register invariant across prefetch, consumer wait, and slot advance.
pub open spec fn tc_ring_scratch_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let pc = th.pc as int;
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let stages = geo.stages as nat;
    let it = g.th[t].iter;
    let bpc = pcs.loop_body_pc as int;
    let wpc = pcs.wait_full_pc as int;
    let apc = pcs.advance_pc as int;
    let p_v0 = bpc + 14;
    let p_tx = if geo.d_halves == 1 {
        p_v0
    } else {
        p_v0 + 4
    };
    &&& (t == 0 && bpc < pc < lp.pref_if_end as int ==> {
        let p_iter = (it + stages - 1) as nat;
        let ps = tc_c_slot(stages, p_iter);
        let pe = p_iter / stages;
        let p_ok = p_iter < ctx.num_iters();
        &&& (pc <= bpc + 2 ==> spec_current_p(th, lp.loop_p) == Ok(p_ok))
        &&& (bpc + 2 < pc < lp.pref_inner_end as int ==> p_ok)
        &&& (pc == bpc + 4 ==> spec_current_r(th, lsc[0]) == Ok((ps as int) * 8))
        &&& (pc == bpc + 5 ==> spec_current_r(th, lsc[0]) == Ok((ps as int) * 8) && spec_current_r(
            th,
            lsc[1],
        ) == Ok(ctx.empty_bar_addr(ps)))
        &&& (bpc + 6 <= pc <= p_tx ==> spec_current_r(th, lsc[0]) == Ok(ctx.full_bar_addr(ps))
            && spec_current_r(th, lsc[1]) == Ok(ctx.empty_bar_addr(ps)))
        &&& (pc == bpc + 8 ==> spec_current_p(th, lp.loop_p) is Ok && (spec_current_p(th, lp.loop_p)
            == Ok(true) ==> g.slots[ps as int] == (TcSlotPhase::Empty { ep: pe })
            && tc_kv_reuse_ready(
            ctx,
            st,
            TcKvIssue { si: ps, ep: pe, iter: p_iter, dh: 0, is_v: false },
        )))
        &&& (bpc + 9 <= pc <= bpc + 12 ==> g.slots[ps as int] == (TcSlotPhase::Empty { ep: pe })
            && tc_kv_reuse_ready(
            ctx,
            st,
            TcKvIssue { si: ps, ep: pe, iter: p_iter, dh: 0, is_v: false },
        ))
        &&& (pc == bpc + 10 ==> spec_current_r(th, lsc[2]) == Ok(
            ctx.arena_base() + (geo.kv_ring_off as int),
        ))
        &&& (bpc + 11 <= pc <= p_tx ==> spec_current_r(th, lsc[3]) == Ok(ctx.k_slot_addr(ps, 0)))
        &&& (bpc + 12 <= pc <= p_tx ==> spec_current_r(th, lsc[4]) == Ok(ctx.v_slot_addr(ps, 0)))
        &&& (bpc + 12 < pc <= p_tx ==> g.slots[ps as int] == (TcSlotPhase::Filling {
            ep: pe,
            iter: p_iter,
            issued: tc_loop_pref_issued_at(geo, bpc, pc),
            expect_done: false,
        }))
        &&& (geo.d_halves == 2 && pc == p_v0 + 1 ==> spec_current_r(th, lsc[5]) == Ok(
            ctx.k_slot_addr(ps, 1),
        ))
        &&& (geo.d_halves == 2 && pc == p_v0 + 3 ==> spec_current_r(th, lsc[5]) == Ok(
            ctx.v_slot_addr(ps, 1),
        ))
    })
    &&& (wpc < pc < pcs.stage1_pc as int ==> {
        let cs = tc_c_slot(stages, it);
        let ce = it / stages;
        let ck_r = match geo.backend {
            TcBackend::Wgmma => lsc[2],
            TcBackend::MmaSync => lsc[13],
        };
        &&& (pc == wpc + 1 ==> spec_current_r(th, lsc[0]) == Ok((cs as int) * 8))
        &&& (pc == wpc + 2 ==> spec_current_r(th, lsc[0]) == Ok((cs as int) * 8) && spec_current_r(
            th,
            lsc[15],
        ) == Ok(ctx.empty_bar_addr(cs)))
        &&& (wpc + 3 <= pc < wpc + 6 ==> spec_current_r(th, lsc[0]) == Ok(ctx.full_bar_addr(cs))
            && spec_current_r(th, lsc[15]) == Ok(ctx.empty_bar_addr(cs)))
        &&& (pc == wpc + 5 ==> spec_current_p(th, lp.loop_p) == Ok(
            g.th[t].slot_laps[cs as int] == ce + 1,
        ))
        &&& (pc == wpc + 7 ==> spec_current_r(th, lsc[1]) == Ok(
            ctx.arena_base() + (geo.kv_ring_off as int),
        ))
        &&& (pc == wpc + 8 ==> spec_current_r(th, ck_r) == Ok(ctx.k_slot_addr(cs, 0)))
    })
    &&& (apc < pc < pcs.loop_latch_pc as int ==> {
        let cs0 = tc_c_slot(stages, it);
        let cp0 = tc_c_par(stages, it);
        let ps0 = tc_p_slot(stages, it);
        let pp0 = tc_p_par(stages, it);
        &&& (pc == apc + 1 ==> spec_current_r(th, lsc[0]) == Ok((cs0 as int) + 1))
        &&& (pc == apc + 2 ==> spec_current_r(th, lsc[0]) == Ok((cs0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(cs0 + 1 == stages))
        &&& (pc == apc + 3 ==> spec_current_r(th, lsc[0]) == Ok((cs0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(cs0 + 1 == stages) && spec_current_r(th, lsc[1]) == Ok(
            if cp0 == 0 {
                1
            } else {
                0
            },
        ) && spec_current_r(th, ctx.plan.regs.c_slot) == Ok(cs0 as int) && spec_current_r(
            th,
            ctx.plan.regs.c_par,
        ) == Ok(cp0 as int))
        &&& (pc == apc + 4 ==> spec_current_r(th, lsc[0]) == Ok((cs0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(cs0 + 1 == stages) && spec_current_r(th, ctx.plan.regs.c_slot) == Ok(cs0 as int)
            && spec_current_r(th, ctx.plan.regs.c_par) == Ok(tc_c_par(stages, it + 1) as int))
        &&& (pc == apc + 6 ==> spec_current_r(th, lsc[0]) == Ok((ps0 as int) + 1))
        &&& (pc == apc + 7 ==> spec_current_r(th, lsc[0]) == Ok((ps0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(ps0 + 1 == stages))
        &&& (pc == apc + 8 ==> spec_current_r(th, lsc[0]) == Ok((ps0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(ps0 + 1 == stages) && spec_current_r(th, lsc[1]) == Ok(
            if pp0 == 0 {
                1
            } else {
                0
            },
        ) && spec_current_r(th, ctx.plan.regs.p_slot) == Ok(ps0 as int) && spec_current_r(
            th,
            ctx.plan.regs.p_par,
        ) == Ok(pp0 as int))
        &&& (pc == apc + 9 ==> spec_current_r(th, lsc[0]) == Ok((ps0 as int) + 1) && spec_current_p(
            th,
            lp.loop_p,
        ) == Ok(ps0 + 1 == stages) && spec_current_r(th, ctx.plan.regs.p_slot) == Ok(ps0 as int)
            && spec_current_r(th, ctx.plan.regs.p_par) == Ok(tc_p_par(stages, it + 1) as int))
    })
}

/// Top-level opaque ring-pipeline local invariant.
#[verifier::opaque]
pub open spec fn tc_ring_local_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    &&& tc_ring_epochs_ok(ctx, st, g)
    &&& (forall|t: int| 0 <= t < ctx.n_threads() ==> #[trigger] tc_ring_scratch_ok(ctx, st, g, t))
}

/// Initial state satisfies `tc_ring_local_inv`.
pub proof fn lemma_ring_local_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        g0.th.len() == ctx.n_threads() && g0.slots.len() == ctx.geo().stages as nat,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] g0.th[t]).slot_laps.len()
                == ctx.geo().stages as nat && (forall|si: nat|
                si < ctx.geo().stages ==> g0.th[t].slot_laps[si as int] == 0),
        forall|si: nat| si < ctx.geo().stages ==> g0.slots[si as int] is Uninit,
        g0.q_phase is Uninit,
        g0.vt.iter == 0,
    ensures
        tc_ring_local_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_cta_ctx_coords(ctx);
    let st = cta_initial(&ctx.p, ctx.mem, ctx.n_threads());
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] st.threads[t]).pc == 0 by {}
    assert forall|t: int, s: nat|
        0 <= t < ctx.n_threads() && s < ctx.geo().stages implies #[trigger] tc_consumer_slot(
        ctx,
        st,
        g0,
        t,
        s,
    ) by {
        assert(g0.th[t].slot_laps[s as int] == 0);
    }
    reveal(tc_ring_local_inv);
}

} // verus!
