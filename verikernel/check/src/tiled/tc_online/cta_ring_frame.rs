//! Frames for instructions outside the ring and asynchronous load service.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_prefetch::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_tma_kv::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Prologue initialization and issue have no previous consumer. A completed
/// load publishes its epoch with no arrivals, including during the prologue.
pub open spec fn tc_slot_frame(a: TcSlotPhase, b: TcSlotPhase, early: bool) -> bool {
    a == b || match a {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => early && (b is HalfInit || b == (
        TcSlotPhase::Empty { ep: 0 })),
        TcSlotPhase::Empty { ep } => early && b is Filling && b->Filling_ep == ep,
        TcSlotPhase::Filling { ep, expect_done, .. } => (early && b is Filling && b->Filling_ep
            == ep) || ((early || expect_done) && b is Readable && b->Readable_ep == ep && (forall|
            u: int,
        |
            0 <= u < b->Readable_arrived.len() ==> !(#[trigger] b->Readable_arrived[u]))),
        _ => false,
    }
}

/// Only the leader can hold a successful empty poll. Its synchronization
/// record survives unrelated barrier updates, reads and shared stores.
pub open spec fn tc_empty_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    s: nat,
) -> bool {
    let em = ctx.empty_bar_addr(s);
    let fm = ctx.full_bar_addr(s);
    match g.slots[s as int] {
        TcSlotPhase::Empty { ep } if ep > 0 => {
            let key = (em, (ep - 1) as nat);
            &&& (pre.barriers[em].observed ==> post.barriers[em].observed)
            &&& post.barrier_phase_vclock.get(key) == pre.barrier_phase_vclock.get(key)
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() ==> #[trigger] post.vclock[0][u] >= pre.vclock[0][u])
            &&& (tma_has_acquired(pre.tma_acquired[0], fm, (ep - 1) as nat) ==> tma_has_acquired(
                post.tma_acquired[0],
                fm,
                (ep - 1) as nat,
            ))
        },
        _ => true,
    }
}

/// An unchanged thread may be between either poll and its retry branch.
pub(super) proof fn lemma_scratch_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_ring_scratch_ok(ctx, pre, g, t),
        pre.threads[t].pc == post.threads[t].pc,
        pre.threads[t].r == post.threads[t].r,
        pre.threads[t].p == post.threads[t].p,
        g2.th[t].iter == g.th[t].iter,
        g2.th[t].slot_laps == g.th[t].slot_laps,
        t == 0 && (ctx.plan.pcs.loop_body_pc as nat) < pre.threads[0].pc
            < ctx.plan.lp.pref_if_end as nat ==> forall|s: nat|
            s < ctx.geo().stages ==> {
                let a = #[trigger] g.slots[s as int];
                &&& (a is Empty ==> g2.slots[s as int] == a && tc_empty_frame(ctx, pre, post, g, s))
                &&& (a is Filling && !a->Filling_expect_done ==> g2.slots[s as int] == a)
            },
    ensures
        tc_ring_scratch_ok(ctx, post, g2, t),
{
    lemma_prologue_geo_facts(ctx);
    if t == 0 {
        let n = ctx.geo().stages as nat;
        let s = tc_p_slot(n, g.th[0].iter);
        let ep = ((g.th[0].iter + n - 1) as nat) / n;
        let info = TcKvIssue { si: s, ep, iter: (g.th[0].iter + n - 1) as nat, dh: 0, is_v: false };
        if g.slots[s as int] == (TcSlotPhase::Empty { ep }) && tc_empty_frame(ctx, pre, post, g, s)
            && tc_kv_reuse_ready(ctx, pre, info) {
            assert(tc_kv_reuse_ready(ctx, post, info));
        }
    }
}

proof fn lemma_producer_entry(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_prologue_scratch_inv(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        pre.threads[0].pc + 1 == ctx.plan.pcs.loop_hdr_pc as nat,
        post.threads[0].pc == ctx.plan.pcs.loop_hdr_pc as nat,
        g2.slots == g.slots,
        g2.th[0].iter == g.th[0].iter,
        g2.th[0].empty_laps == g.th[0].empty_laps,
    ensures
        forall|s: nat| s < ctx.geo().stages ==> #[trigger] tc_producer_slot(ctx, post, g2, s),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_prefetch_layout(ctx);
    reveal(tc_inv_threads);
    reveal(tc_prologue_scratch_inv);
    assert(tc_th_prologue_ok(ctx, pre, g, 0));
    let n = ctx.geo().stages as nat;
    let k = tc_leader_issued_count(ctx, post, g2);
    assert(k < n);
    assert forall|s: nat| s < n implies #[trigger] tc_producer_slot(ctx, post, g2, s) by {
        assert(g.th[0].empty_laps[s as int] == 0);
        if s < n - 1 {
            assert(ctx.pm.kv_pref_pcs@[s as int] < ctx.pm.kv_pref_ends@[s as int]);
            assert(ctx.pm.kv_pref_ends@[s as int] < pre.threads[0].pc);
            assert(if s < ctx.num_iters() {
                (g.slots[s as int] is Filling && g.slots[s as int]->Filling_ep == 0) || (
                g.slots[s as int] is Readable && g.slots[s as int]->Readable_ep == 0)
            } else {
                g.slots[s as int] == (TcSlotPhase::Empty { ep: 0 })
            });
        }
        if s < k {
            assert(g.slots[s as int] is Filling || g.slots[s as int] is Readable);
            vstd::arithmetic::div_mod::lemma_basic_div(k - 1 - s, n as int);
            assert(tc_laps(n, k, s) == 1);
        } else {
            assert(g.slots[s as int] == (TcSlotPhase::Empty { ep: 0 }));
        }
    }
}

/// A thread outside the ring stays on the same side of each ring event.
/// This includes the prologue-to-header and final stage-to-advance boundaries.
pub open spec fn tc_ring_thread_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    t: int,
) -> bool {
    let a = pre.threads[t];
    let b = post.threads[t];
    let p = ctx.plan.pcs;
    ||| (a.pc == b.pc && a.r == b.r && a.p == b.p)
    ||| (a.pc < p.loop_hdr_pc as nat && b.pc <= p.loop_hdr_pc as nat && (b.pc
        == p.loop_hdr_pc as nat ==> a.pc + 1 == b.pc))
    ||| (p.stage1_pc as nat <= a.pc < p.arrive_ce_pc as nat && p.stage1_pc as nat <= b.pc
        <= p.arrive_ce_pc as nat)
    ||| ((p.arrive_ce_pc as nat) < a.pc < p.advance_pc as nat && (p.arrive_ce_pc as nat) < b.pc
        <= p.advance_pc as nat)
    ||| (a.pc >= p.loop_exit_pc as nat && b.pc >= p.loop_exit_pc as nat)
}

/// Frame for prologue, either computation stage, epilogue and load/store service.
/// Only ring counters are fixed. The numerical ghosts and Q phase may change.
#[verifier::rlimit(20)]
pub proof fn lemma_ring_local_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_ring_local_inv(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_inv_barriers(ctx, post, g2),
        pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc as nat ==> tc_prologue_scratch_inv(
            ctx,
            pre,
            g,
        ),
        (ctx.geo().backend == TcBackend::Wgmma && g2.vt.iter != g.vt.iter) ==> g2.vt.iter
            < ctx.num_iters(),
        (g2.q_phase != g.q_phase && g2.q_phase is Filling) ==> g2.q_phase->Filling_issued <= 4,
        g2.q_phase is ReusedForO ==> post.threads[0].pc > ctx.plan.pcs.epi_bar0_pc as nat,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                &&& #[trigger] tc_ring_thread_frame(ctx, pre, post, t)
                &&& g2.th[t].iter == g.th[t].iter && g2.th[t].slot_laps == g.th[t].slot_laps
            },
        g2.th[0].empty_laps == g.th[0].empty_laps,
        (pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc as nat && post.threads[0].pc
            == ctx.plan.pcs.loop_hdr_pc as nat) ==> g2.slots == g.slots,
        forall|s: nat|
            s < ctx.geo().stages ==> tc_slot_frame(
                #[trigger] g.slots[s as int],
                g2.slots[s as int],
                pre.threads[0].pc < ctx.plan.pcs.loop_hdr_pc as nat,
            ),
        (ctx.plan.pcs.loop_body_pc as nat) < pre.threads[0].pc < ctx.plan.lp.pref_if_end as nat
            ==> forall|s: nat|
            s < ctx.geo().stages ==> #[trigger] tc_empty_frame(ctx, pre, post, g, s),
    ensures
        tc_ring_local_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    let p = ctx.plan.pcs;
    reveal(tc_ring_local_inv);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g2,
        t,
    ) by {
        assert(tc_ring_thread_frame(ctx, pre, post, t));
        if pre.threads[t].pc == post.threads[t].pc && pre.threads[t].r == post.threads[t].r
            && pre.threads[t].p == post.threads[t].p {
            assert(tc_ring_scratch_ok(ctx, pre, g, t));
            lemma_scratch_frame(ctx, pre, post, g, g2, t);
        }
    }
    assert forall|t: int, s: nat|
        0 <= t < ctx.n_threads() && s < ctx.geo().stages implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g2,
        t,
        s,
    ) by {
        assert(tc_ring_thread_frame(ctx, pre, post, t));
        assert(tc_consumer_slot(ctx, pre, g, t, s));
        assert(tc_consumed(ctx, post, g2, t) == tc_consumed(ctx, pre, g, t)) by {
            if pre.threads[t].pc < p.loop_hdr_pc as nat {
                reveal(tc_inv_threads);
                assert(tc_th_prologue_ok(ctx, pre, g, t));
            }
        }
        assert(tc_holds(ctx, post, g2, t, s) == tc_holds(ctx, pre, g, t, s));
        if g2.slots[s as int] is Readable {
            reveal(tc_inv_barriers);
            assert(tc_bar_slot_ok(ctx, post, g2, s));
            let _ = g2.slots[s as int]->Readable_arrived[t];
        }
    }
    assert(tc_ring_thread_frame(ctx, pre, post, 0));
    if post.threads[0].pc >= p.loop_hdr_pc as nat {
        if pre.threads[0].pc < p.loop_hdr_pc as nat {
            lemma_producer_entry(ctx, pre, post, g, g2);
        } else {
            assert(tc_leader_issued_count(ctx, post, g2) == tc_leader_issued_count(ctx, pre, g));
            assert forall|s: nat| s < ctx.geo().stages implies #[trigger] tc_producer_slot(
                ctx,
                post,
                g2,
                s,
            ) by {
                assert(tc_producer_slot(ctx, pre, g, s));
            }
        }
    }
}

pub proof fn lemma_ring_filling_laps(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        tc_ring_local_inv(ctx, st, g),
    ensures
        forall|t: int, s: nat|
            0 <= t < ctx.n_threads() && s < ctx.geo().stages && g.slots[s as int] is Filling ==> (
            #[trigger] g.th[t].slot_laps[s as int]) <= g.slots[s as int]->Filling_ep,
{
    reveal(tc_ring_local_inv);
    assert forall|t: int, s: nat|
        0 <= t < ctx.n_threads() && s < ctx.geo().stages && g.slots[s as int] is Filling implies (
    #[trigger] g.th[t].slot_laps[s as int]) <= g.slots[s as int]->Filling_ep by {
        assert(tc_consumer_slot(ctx, st, g, t, s));
    }
}

} // verus!
