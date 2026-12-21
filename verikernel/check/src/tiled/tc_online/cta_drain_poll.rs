//! A minimum thread can complete either parity wait after outstanding loads drain.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_ring_arrive::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_laps_monotone(n: nat, i: nat, j: nat, s: nat)
    requires
        2 <= n,
        i <= j,
        s < n,
    ensures
        tc_laps(n, i, s) <= tc_laps(n, j, s),
{
    if i > s {
        lemma_div_is_ordered(i - 1 - s, j - 1 - s, n as int);
    }
}

proof fn lemma_visit(n: nat, i: nat, k: nat)
    requires
        2 <= n,
        k == i + n - 1,
    ensures
        tc_laps(n, i, tc_c_slot(n, k)) == k / n,
{
    let m = n as int;
    let s = tc_c_slot(n, k);
    let ep = k / n;
    lemma_fundamental_div_mod(k as int, m);
    if ep == 0 {
        assert(m * (ep as int) == 0) by (nonlinear_arith)
            requires
                ep == 0,
        ;
    } else {
        assert(i - 1 - s == ((ep as int) - 1) * m + 0) by (nonlinear_arith)
            requires
                k == i + n - 1,
                k == m * (ep as int) + s,
                m == n,
        ;
        lemma_fundamental_div_mod_converse(i - 1 - s, m, (ep as int) - 1, 0);
        assert(i - 1 - s >= 0) by (nonlinear_arith)
            requires
                i - 1 - s == ((ep as int) - 1) * m,
                ep > 0,
                m >= 2,
        ;
    }
}

pub open spec fn tc_wait_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let n = ctx.geo().stages as nat;
    let it = g.th[t].iter;
    let k = (it + n - 1) as nat;
    let pc = st.threads[t].pc;
    &&& (pc == ctx.plan.pcs.wait_full_pc + 4 ==> phase::parity_passes(
        st.barriers[ctx.full_bar_addr(tc_c_slot(n, it))],
        ((it / n) % 2) as int,
    ))
    &&& (pc == ctx.plan.pcs.loop_body_pc + 7 ==> phase::parity_passes(
        st.barriers[ctx.empty_bar_addr(tc_c_slot(n, k))],
        ((k / n + 1) % 2) as int,
    ))
}

#[verifier::rlimit(35)]
proof fn lemma_full_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        st.pending_loads.len() == 0,
        st.threads[t].pc == ctx.plan.pcs.wait_full_pc + 4,
    ensures
        tc_wait_ready(ctx, st, g, t),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_threads);
    reveal(tc_inv_barriers);
    reveal(tc_ring_local_inv);
    let n = ctx.geo().stages as nat;
    let i = g.th[t].iter;
    let s = tc_c_slot(n, i);
    let a = ctx.full_bar_addr(s);
    let slot = g.slots[s as int];
    assert(tc_th_loop_ok(ctx, st, g, t));
    if st.threads[0].pc < ctx.plan.pcs.loop_hdr_pc {
        assert(tc_th_prologue_ok(ctx, st, g, 0));
        assert(false);
    }
    assert(i <= g.th[0].iter);
    assert(i + 1 <= tc_leader_issued_count(ctx, st, g));
    lemma_laps_next(n, i, s);
    lemma_laps_monotone(n, i + 1, tc_leader_issued_count(ctx, st, g), s);
    assert(tc_consumer_slot(ctx, st, g, t, s));
    assert(tc_producer_slot(ctx, st, g, s));
    assert(tc_bar_slot_ok(ctx, st, g, s));
    if slot is Filling {
        let k = slot->Filling_iter;
        assert(tc_pending_rem(st.pending_loads, a) == 0);
        reveal(tc_open_issue);
        assert(k == g.th[0].iter + n - 1);
        lemma_fundamental_div_mod(k as int, n as int);
        lemma_fundamental_div_mod(i as int, n as int);
        assert(k == i);
    }
    assert(st.barriers[a].generation == i / n + 1);
}

#[verifier::rlimit(35)]
proof fn lemma_empty_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, 0),
        st.threads[0].pc == ctx.plan.pcs.loop_body_pc + 7,
    ensures
        tc_wait_ready(ctx, st, g, 0),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_threads);
    reveal(tc_inv_barriers);
    reveal(tc_ring_local_inv);
    let n = ctx.geo().stages as nat;
    let i = g.th[0].iter;
    let k = (i + n - 1) as nat;
    let s = tc_c_slot(n, k);
    let em = ctx.empty_bar_addr(s);
    let slot = g.slots[s as int];
    assert(tc_ring_scratch_ok(ctx, st, g, 0));
    assert(k < ctx.num_iters());
    assert(tc_leader_issued_count(ctx, st, g) == k);
    lemma_laps_next(n, k, s);
    lemma_visit(n, i, k);
    assert(tc_producer_slot(ctx, st, g, s));
    assert(tc_consumer_slot(ctx, st, g, 0, s));
    assert(tc_bar_slot_ok(ctx, st, g, s));
    if slot is Readable {
        let arrived = slot->Readable_arrived;
        assert forall|u: int| 0 <= u < arrived.len() implies #[trigger] arrived[u] by {
            if st.threads[u].pc < ctx.plan.pcs.loop_hdr_pc {
                assert(tc_th_prologue_ok(ctx, st, g, u));
                assert(false);
            }
            assert(i <= g.th[u].iter);
            lemma_laps_monotone(n, i, tc_consumed(ctx, st, g, u), s);
            assert(tc_consumer_slot(ctx, st, g, u, s));
        }
        lemma_tc_all_arrived(arrived);
        assert(st.barriers.dom().contains(em));
    }
    assert(slot == (TcSlotPhase::Empty { ep: k / n }));
}

pub proof fn lemma_tc_wait_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        st.pending_loads.len() == 0,
    ensures
        tc_wait_ready(ctx, st, g, t),
{
    if st.threads[t].pc == ctx.plan.pcs.wait_full_pc + 4 {
        lemma_full_ready(ctx, st, g, t);
    } else if st.threads[t].pc == ctx.plan.pcs.loop_body_pc + 7 {
        lemma_ring_layout(ctx);
        reveal(tc_inv_threads);
        assert(tc_th_loop_ok(ctx, st, g, t));
        assert(t == 0);
        lemma_empty_ready(ctx, st, g);
    }
}

} // verus!
