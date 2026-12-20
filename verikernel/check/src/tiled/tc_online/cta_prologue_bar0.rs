//! Single-reveal barrier-init updates (`q_bar`, `full[s]`, `empty[s]`, init
//! release fence) and `bar0_pc` (`BarSync`) preservation proofs.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::plan_extract::*;
use super::plan_sym::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Bundled visibility of `q_bar`, `full[0..stages]`, and `empty[0..stages]` to thread `t`.
pub open spec fn tc_ring_bars_visible(ctx: TcCtaCtx, st: CtaState, t: int) -> bool {
    &&& barrier_visible_to(st, t, ctx.q_bar_addr())
    &&& (forall|si: nat| si < ctx.geo().stages ==> barrier_visible_to(st, t, #[trigger] ctx.full_bar_addr(si))
        && barrier_visible_to(st, t, ctx.empty_bar_addr(si)))
}

/// Helper: preserve `tc_inv_barriers` thread visibility clause when only thread 0 steps before `bar0_pc - 1`.
proof fn lemma_init_bar_threads_ok(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost,
)
    requires
        tc_inv_barriers(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads() && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th,
        post.threads[0].pc <= ctx.plan.pcs.bar0_pc as nat,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        post.vclock.len() == ctx.n_threads() && pre.vclock.len() == ctx.n_threads(),
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.vclock[u] == pre.vclock[u],
        forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) ==> post.barriers.dom().contains(mb)
            && post.barriers[mb] == pre.barriers[mb]
            && post.barrier_init_owner.get(mb) == pre.barrier_init_owner.get(mb)
            && (pre.barrier_released.get(mb) == Some(true) ==>
                post.barrier_released.get(mb) == Some(true)
                && post.barrier_release_clock.get(mb) == pre.barrier_release_clock.get(mb)),
        forall|mb: int| #[trigger] post.barriers.dom().contains(mb) && !pre.barriers.dom().contains(mb) ==>
            post.barriers[mb].generation == 0,
    ensures
        forall|u: int| #![trigger g2.th[u]] #![trigger post.threads[u]] #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
            0 <= u < ctx.n_threads() ==> tc_bar_thread_ok(ctx, post, g2, u),
{
    hide(tc_bar_slot_ok);
    hide(tc_bar_thread_ok);
    reveal(tc_inv_barriers);
    assert forall|u: int| #![trigger g2.th[u]] #![trigger post.threads[u]] #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
        lemma_bar_thread_ok_cong(ctx, pre, post, g, g2, u);
    }
}

/// Single-reveal `tc_inv_barriers` update for `MbarrierInit(q_bar)` at `init_if_pc + 1`.
pub proof fn lemma_init_qbar_barriers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.slots.len() == ctx.geo().stages as nat,
        pre.threads[0].pc < (ctx.pm.bar0_pc - 2) as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.q_phase is Uninit && g2.q_phase is Init && g2.slots == g.slots,
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit,
        post.barriers == pre.barriers.insert(ctx.q_bar_addr(), phase::start(ctx.q_bar_addr(), 1nat)),
        post.barrier_init_owner == pre.barrier_init_owner.insert(ctx.q_bar_addr(), 0nat),
        post.barrier_released == pre.barrier_released.insert(ctx.q_bar_addr(), false),
        post.barrier_release_clock == pre.barrier_release_clock && post.vclock == pre.vclock
            && post.pending_loads == pre.pending_loads && post.tma_acquired == pre.tma_acquired
            && post.consumer_cursor == pre.consumer_cursor
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    reveal(tc_inv_barriers);
    lemma_init_bar_threads_ok(ctx, pre, post, g, g2);
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger g2.slots[si as int]] si < ctx.geo().stages implies
        !post.barriers.dom().contains(ctx.full_bar_addr(si)) && !post.barriers.dom().contains(ctx.empty_bar_addr(si)) by {
        assert(ctx.full_bar_addr(si) != ctx.q_bar_addr() && ctx.empty_bar_addr(si) != ctx.q_bar_addr());
    }
}

/// Unreleased init-phase slot barrier predicate (shared by `full[s]` and `empty[s]` init updates).
pub open spec fn tc_init_slot_bar_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, si: nat) -> bool {
    let fm = ctx.full_bar_addr(si);
    let em = ctx.empty_bar_addr(si);
    let n = ctx.n_threads();
    match g.slots[si as int] {
        TcSlotPhase::Uninit => !st.barriers.dom().contains(fm) && !st.barriers.dom().contains(em),
        TcSlotPhase::HalfInit => st.barriers.get(fm) == Some(phase::start(fm, 1nat))
            && st.barrier_init_owner.get(fm) == Some(0nat)
            && st.barrier_released.get(fm) == Some(false) && !st.barriers.dom().contains(em),
        TcSlotPhase::Empty { ep } => st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            && st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em) == Some(0nat)
            && st.barrier_released.get(fm) == Some(false) && st.barrier_released.get(em) == Some(false)
            && st.barriers[fm].generation == ep && st.barriers[fm].expected == 1
            && st.barriers[fm].pending == 1 && st.barriers[fm].debt == 0 && st.barriers[fm].observed
            && st.barriers[em].generation == ep && st.barriers[em].expected == n
            && st.barriers[em].pending == n && st.barriers[em].debt == 0 && st.barriers[em].observed && ep == 0,
        _ => false,
    }
}

/// Single-reveal `tc_inv_barriers` update for `MbarrierInit(full[s])`.
pub proof fn lemma_init_fbar_barriers(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, s: nat,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.slots.len() == ctx.geo().stages as nat && s < ctx.geo().stages,
        pre.threads[0].pc < (ctx.pm.bar0_pc - 2) as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.q_phase is Init && g2.q_phase == g.q_phase && g.slots[s as int] is Uninit
            && g2.slots == g.slots.update(s as int, TcSlotPhase::HalfInit),
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit || g.slots[si as int] is HalfInit
            || g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }),
        post.barriers == pre.barriers.insert(ctx.full_bar_addr(s), phase::start(ctx.full_bar_addr(s), 1nat)),
        post.barrier_init_owner == pre.barrier_init_owner.insert(ctx.full_bar_addr(s), 0nat),
        post.barrier_released == pre.barrier_released.insert(ctx.full_bar_addr(s), false),
        post.barrier_release_clock == pre.barrier_release_clock && post.vclock == pre.vclock
            && post.pending_loads == pre.pending_loads && post.tma_acquired == pre.tma_acquired
            && post.consumer_cursor == pre.consumer_cursor
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    reveal(tc_inv_barriers);
    let fs = ctx.full_bar_addr(s);
    assert(fs != ctx.q_bar_addr() && !pre.barriers.dom().contains(fs));
    lemma_init_bar_threads_ok(ctx, pre, post, g, g2);
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger g2.slots[si as int]] si < ctx.geo().stages implies
        tc_init_slot_bar_ok(ctx, post, g2, si) by {
        assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(si) && ctx.empty_bar_addr(si) != fs);
        if si != s { assert(ctx.full_bar_addr(si) != fs); }
    }
}

/// Single-reveal `tc_inv_barriers` update for `MbarrierInit(empty[s])`.
pub proof fn lemma_init_ebar_barriers(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, s: nat,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.slots.len() == ctx.geo().stages as nat && s < ctx.geo().stages,
        pre.threads[0].pc < (ctx.pm.bar0_pc - 2) as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.q_phase is Init && g2.q_phase == g.q_phase && g.slots[s as int] is HalfInit
            && g2.slots == g.slots.update(s as int, TcSlotPhase::Empty { ep: 0 }),
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] is Uninit || g.slots[si as int] is HalfInit
            || g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }),
        post.barriers == pre.barriers.insert(ctx.empty_bar_addr(s), phase::start(ctx.empty_bar_addr(s), ctx.n_threads())),
        post.barrier_init_owner == pre.barrier_init_owner.insert(ctx.empty_bar_addr(s), 0nat),
        post.barrier_released == pre.barrier_released.insert(ctx.empty_bar_addr(s), false),
        post.barrier_release_clock == pre.barrier_release_clock && post.vclock == pre.vclock
            && post.pending_loads == pre.pending_loads && post.tma_acquired == pre.tma_acquired
            && post.consumer_cursor == pre.consumer_cursor
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    reveal(tc_inv_barriers);
    let es = ctx.empty_bar_addr(s);
    assert(es != ctx.q_bar_addr() && !pre.barriers.dom().contains(es));
    lemma_init_bar_threads_ok(ctx, pre, post, g, g2);
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger g2.slots[si as int]] si < ctx.geo().stages implies
        tc_init_slot_bar_ok(ctx, post, g2, si) by {
        assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(si) && ctx.full_bar_addr(si) != es);
        if si != s { assert(ctx.empty_bar_addr(si) != es); }
    }
}

/// Single-reveal `tc_inv_barriers` update for `FenceMbarrierInitReleaseCluster` at `bar0_pc - 2`.
pub proof fn lemma_init_fence_barriers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()) && ctx.n_threads() > 0,
        g.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat,
        pre.threads[0].pc == (ctx.pm.bar0_pc - 2) as nat && post.threads[0].pc == (ctx.pm.bar0_pc - 1) as nat,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.q_phase is Init && (forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.pending_loads == pre.pending_loads && post.tma_acquired == pre.tma_acquired
            && post.consumer_cursor == pre.consumer_cursor
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
        post.barrier_released == next_barrier_released(pre, 0),
        post.barrier_release_clock == next_barrier_release_clock(pre, 0, pre.vclock[0][0] + 1),
        post.vclock == pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
    ensures
        tc_inv_barriers(ctx, post, g),
        tc_ring_bars_visible(ctx, post, 0),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_barriers);
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies pre.barrier_released.get(mb) == Some(false) by {
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat| si < ctx.geo().stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si));
            assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(si));
        }
    }
    lemma_init_bar_threads_ok(ctx, pre, post, g, g);
    let qb = ctx.q_bar_addr();
    let n = ctx.n_threads();
    assert(post.barrier_released.get(qb) == Some(true) && barrier_visible_to(post, 0, qb));
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger g.slots[si as int]] si < ctx.geo().stages implies {
        let fm = ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        &&& barrier_visible_to(post, 0, fm) && barrier_visible_to(post, 0, em)
        &&& post.barrier_released.get(fm) == Some(true) && post.barrier_released.get(em) == Some(true)
        &&& post.barriers.dom().contains(fm) && post.barriers.dom().contains(em)
        &&& post.barriers[fm].generation == 0 && post.barriers[fm].expected == 1
        &&& post.barriers[fm].pending == 1 && post.barriers[fm].debt == 0 && post.barriers[fm].observed
        &&& post.barriers[em].generation == 0 && post.barriers[em].expected == n
        &&& post.barriers[em].pending == n && post.barriers[em].debt == 0 && post.barriers[em].observed
    } by {
        assert(pre.barrier_init_owner.get(ctx.full_bar_addr(si)) == Some(0nat));
        assert(pre.barrier_init_owner.get(ctx.empty_bar_addr(si)) == Some(0nat));
    }
}

proof fn lemma_bar0_barriers(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, merged_vc: Seq<nat>)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat,
        g.q_phase is Init,
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }),
        tc_ring_bars_visible(ctx, pre, 0),
        merged_vc.len() == ctx.n_threads() && (forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] merged_vc[u]) >= pre.vclock[0][u]),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.pm.bar0_pc as nat
            && post.threads[t].pc == (ctx.pm.bar0_pc + 1) as nat && post.vclock[t] == vclock_tick(merged_vc, t),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
            && post.pending_loads == pre.pending_loads && post.consumer_cursor == pre.consumer_cursor,
        forall|t: int| #![trigger g.th[t]] 0 <= t < ctx.n_threads() ==> !g.th[t].q_waited
            && g.th[t].slot_laps.len() == ctx.geo().stages as nat && g.th[t].empty_laps.len() == ctx.geo().stages as nat
            && (forall|si: nat| si < ctx.geo().stages ==> g.th[t].slot_laps[si as int] == 0 && g.th[t].empty_laps[si as int] == 0),
    ensures
        tc_inv_barriers(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_barriers);
    let qb = ctx.q_bar_addr();
    let n = ctx.n_threads();
    assert(pre.threads[0].pc == ctx.pm.bar0_pc as nat && post.threads[0].pc == (ctx.pm.bar0_pc + 1) as nat);
    assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] #![trigger g.slots[si as int]] si < ctx.geo().stages implies {
        let fm = ctx.full_bar_addr(si);
        let em = ctx.empty_bar_addr(si);
        &&& post.barriers.dom().contains(fm) && post.barriers.dom().contains(em)
        &&& post.barrier_init_owner.get(fm) == Some(0nat) && post.barrier_init_owner.get(em) == Some(0nat)
        &&& post.barrier_released.get(fm) == Some(true) && post.barrier_released.get(em) == Some(true)
        &&& post.barriers[fm].generation == 0 && post.barriers[fm].expected == 1
        &&& post.barriers[fm].pending == 1 && post.barriers[fm].debt == 0 && post.barriers[fm].observed
        &&& post.barriers[em].generation == 0 && post.barriers[em].expected == n
        &&& post.barriers[em].pending == n && post.barriers[em].debt == 0 && post.barriers[em].observed
    } by { assert(ctx.full_bar_addr(si) == ctx.full_bar_addr(si)); }
    assert forall|t: int| #![trigger g.th[t]] #![trigger post.threads[t]] 0 <= t < n implies {
        let gt = g.th[t];
        &&& barrier_visible_to(post, t, qb)
        &&& (forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < ctx.geo().stages ==> barrier_visible_to(post, t, ctx.full_bar_addr(si))
            && barrier_visible_to(post, t, ctx.empty_bar_addr(si)))
        &&& !post.consumer_cursor[t].dom().contains(qb)
        &&& (forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < ctx.geo().stages ==> !post.consumer_cursor[t].dom().contains(ctx.full_bar_addr(si)))
        &&& (t == 0 ==> forall|si: nat| #![trigger ctx.empty_bar_addr(si)] si < ctx.geo().stages ==> !post.consumer_cursor[0].dom().contains(ctx.empty_bar_addr(si)))
    } by {
        assert(pre.threads[t].pc == ctx.pm.bar0_pc as nat);
        assert(post.vclock[t][0] >= merged_vc[0] && merged_vc[0] >= pre.vclock[0][0]);
        assert(barrier_visible_to(pre, 0, qb));
        assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < ctx.geo().stages implies
            barrier_visible_to(post, t, ctx.full_bar_addr(si))
            && barrier_visible_to(post, t, ctx.empty_bar_addr(si)) by {
            assert(barrier_visible_to(pre, 0, ctx.full_bar_addr(si)) && barrier_visible_to(pre, 0, ctx.empty_bar_addr(si)));
            assert(pre.barrier_init_owner.get(ctx.full_bar_addr(si)) == Some(0nat));
            assert(pre.barrier_init_owner.get(ctx.empty_bar_addr(si)) == Some(0nat));
        }
        assert forall|si: nat| #![trigger ctx.full_bar_addr(si)] si < ctx.geo().stages implies
            !post.consumer_cursor[t].dom().contains(ctx.full_bar_addr(si)) by {
            assert(g.th[t].slot_laps[si as int] == 0 && ctx.full_bar_addr(si) == ctx.full_bar_addr(si));
        }
        if t == 0 {
            assert forall|si: nat| #![trigger ctx.empty_bar_addr(si)] si < ctx.geo().stages implies
                !post.consumer_cursor[0].dom().contains(ctx.empty_bar_addr(si)) by {
                assert(g.th[0].empty_laps[si as int] == 0 && ctx.empty_bar_addr(si) == ctx.empty_bar_addr(si));
            }
        }
    }
}

proof fn lemma_bar0_smem(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.q_phase is Init && g.slots.len() == ctx.geo().stages as nat && g.th.len() == ctx.n_threads(),
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == (ctx.pm.bar0_pc + 1) as nat && g.th[t].iter == 0,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.barriers == pre.barriers
            && post.pending_loads == pre.pending_loads && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u]).len() == ctx.n_threads()
            && (forall|k: int| 0 <= k < ctx.n_threads() ==> post.vclock[u][k] >= pre.vclock[u][k]),
    ensures
        tc_inv_smem(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    let geo = ctx.geo();
    let ab = ctx.arena_base();
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
    } by {
        let o = pre.smem_unpublished_generic[a] as int;
        assert(pre.smem_unpublished_generic.dom().contains(a) && post.vclock[o][o] >= pre.vclock[o][o]);
    }
    assert forall|a: int| ab <= a < ab + (geo.q_bytes as int) implies #[trigger] tc_smem_fresh(post, a) by { assert(tc_smem_fresh(pre, a)); }
    assert forall|si: nat| #![trigger g.slots[si as int]] si < geo.stages implies match g.slots[si as int] {
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int| k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a)
        },
        _ => false,
    } by {
        match g.slots[si as int] {
            TcSlotPhase::Empty { ep } => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int| k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int implies
                    #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                }
            },
            _ => {},
        }
    }
    if geo.backend == TcBackend::Wgmma {
        let spw = tc_vt_spw(geo);
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies 0 <= (d / 16) / spw < (ctx.n_threads() / 32) as int by {}
    }
}

proof fn lemma_bar0_threads(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        post.ideal_regs == pre.ideal_regs && g.th.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.pm.bar0_pc as nat
            && post.threads[t] == spec_with_pc(pre.threads[t], (ctx.pm.bar0_pc + 1) as nat),
    ensures
        tc_inv_threads(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_sf_at_init(ctx);
    reveal(tc_inv_threads);
    reveal(tc_sym_agrees);
    assert(tc_th_prologue_ok(ctx, pre, g, 0) && tc_prologue_sf_at(ctx, ctx.pm.bar0_pc as nat) is Some);
    assert(tc_prologue_sf_at(ctx, ctx.pm.init_if_pc as nat) is Some);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[t]).pc;
        upc < ctx.plan.pcs.loop_hdr_pc as nat && tc_th_prologue_ok(ctx, post, g, t)
    } by {
        assert(pre.threads[t].pc == ctx.pm.bar0_pc as nat);
        assert(tc_prologue_sf_at(ctx, (ctx.pm.bar0_pc + 1) as nat) == tc_prologue_sf_at(ctx, ctx.pm.bar0_pc as nat));
    }
}

/// Preservation of `BarSync` at `bar0_pc`: publishes all initialized barriers to all `n` threads.
pub proof fn lemma_prologue_bar0_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        g.q_phase is Init && g.slots.len() == ctx.geo().stages as nat,
        forall|si: nat| si < ctx.geo().stages ==> g.slots[si as int] == (TcSlotPhase::Empty { ep: 0 }),
        tc_ring_bars_visible(ctx, pre, 0),
        pre.threads.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.pm.bar0_pc as nat,
        ({
            let n = ctx.n_threads();
            let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
            let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
            post == (CtaState {
                threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], (ctx.pm.bar0_pc + 1) as nat)),
                vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
                tma_acquired: Seq::new(n, |_: int| merged_acq),
                bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
                ..pre
            })
        }),
    ensures
        tc_cta_inv(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    let n = ctx.n_threads();
    let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
    assert(cta_state_shapes(pre, n) && g.th.len() == n && pre.vclock[0].len() == n
        && merged_vc.len() == n && (forall|u: int| 0 <= u < n ==> (#[trigger] merged_vc[u]) >= pre.vclock[0][u])
        && (forall|t: int| 0 <= t < n ==> (#[trigger] g.th[t]).slot_laps.len() == ctx.geo().stages as nat
            && g.th[t].empty_laps.len() == ctx.geo().stages as nat)
        && (forall|u: int| 0 <= u < n ==> (#[trigger] post.vclock[u]).len() == n
            && (forall|k: int| 0 <= k < n ==> post.vclock[u][k] >= pre.vclock[u][k]))) by {
        reveal(tc_inv_shapes);
        super::cta_prologue_aux::lemma_vclock_join_ge(pre.vclock, 0, n as int, n, 0);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).slot_laps.len() == ctx.geo().stages as nat
            && g.th[t].empty_laps.len() == ctx.geo().stages as nat by {
            assert(pre.threads[t].pc < ctx.lines().len());
        }
        assert forall|u: int| 0 <= u < n implies (#[trigger] post.vclock[u]).len() == n
            && (forall|k: int| 0 <= k < n ==> post.vclock[u][k] >= pre.vclock[u][k]) by {
            super::cta_prologue_aux::lemma_vclock_join_ge(pre.vclock, 0, n as int, n, u);
        }
    }
    assert(forall|t: int| 0 <= t < n ==> (#[trigger] g.th[t]).iter == 0 && !g.th[t].q_waited
        && (forall|si: nat| si < ctx.geo().stages ==> g.th[t].slot_laps[si as int] == 0 && g.th[t].empty_laps[si as int] == 0)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).iter == 0 && !g.th[t].q_waited
            && (forall|si: nat| si < ctx.geo().stages ==> g.th[t].slot_laps[si as int] == 0 && g.th[t].empty_laps[si as int] == 0) by {
            assert(pre.threads[t].pc == ctx.pm.bar0_pc as nat);
        }
    }
    assert(tc_inv_shapes(ctx, post, g)) by { reveal(tc_inv_shapes); }
    lemma_bar0_barriers(ctx, pre, post, g, merged_vc);
    lemma_bar0_smem(ctx, pre, post, g);
    lemma_tc_pending_cong(ctx, pre, post, g, g);
    lemma_tc_events_cong(ctx, pre, post, g, g);
    lemma_bar0_threads(ctx, pre, post, g);
}

} // verus!
