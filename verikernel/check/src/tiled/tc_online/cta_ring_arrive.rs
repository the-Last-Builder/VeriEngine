//! Slot visit arithmetic and the consumer arrival shared by both backends.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_s2_arr_aux::*;
use super::cta_prologue_aux::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_sync_model::*;
use super::plan_extract::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_laps_next(n: nat, k: nat, s: nat)
    requires
        2 <= n,
        s < n,
    ensures
        tc_laps(n, k + 1, s) == tc_laps(n, k, s) + (if tc_c_slot(n, k) == s {
            1nat
        } else {
            0nat
        }),
        tc_c_slot(n, k) == s ==> tc_laps(n, k, s) == k / n,
{
    let x = k as int;
    let m = n as int;
    let q = x / m;
    let r = x % m;
    lemma_fundamental_div_mod(x, m);
    if k <= s {
        lemma_basic_div(x, m);
        lemma_fundamental_div_mod_converse(x, m, 0, x);
    } else {
        let d = x - 1 - s;
        if r == s {
            assert(d == (q - 1) * m + (m - 1)) by (nonlinear_arith)
                requires
                    d == x - 1 - s,
                    x == m * q + s,
            ;
            assert(d + 1 == q * m + 0) by (nonlinear_arith)
                requires
                    d == x - 1 - s,
                    x == m * q + s,
            ;
            lemma_fundamental_div_mod_converse(d, m, q - 1, m - 1);
            lemma_fundamental_div_mod_converse(d + 1, m, q, 0);
        } else {
            let a = d / m;
            let b = d % m;
            lemma_fundamental_div_mod(d, m);
            if b + 1 == m {
                assert(x == (a + 1) * m + s) by (nonlinear_arith)
                    requires
                        d == x - 1 - s,
                        d == m * a + b,
                        b + 1 == m,
                ;
                lemma_fundamental_div_mod_converse(x, m, a + 1, s as int);
            } else {
                assert(d + 1 == a * m + (b + 1)) by (nonlinear_arith)
                    requires
                        d == m * a + b,
                ;
                lemma_fundamental_div_mod_converse(d + 1, m, a, b + 1);
            }
        }
    }
}

/// Shared `tc_ring_local_inv` update when thread `t` executes `MbarrierArrive(empty[cs])` at `arrive_ce_pc`.
pub proof fn lemma_ring_arrive_ce_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads() && post.threads.len()
            == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g.slots.len()
            == ctx.geo().stages as nat,
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat && post.threads[t].pc == (
        ctx.plan.pcs.arrive_ce_pc + 1) as nat,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u],
        g2.vt == g.vt,
        g2.q_phase == g.q_phase,
        g2.th[0].empty_laps == g.th[0].empty_laps,
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter
                && g2.th[u].slot_laps == g.th[u].slot_laps,
        forall|s: nat| s < ctx.geo().stages ==> #[trigger] tc_empty_frame(ctx, pre, post, g, s),
        ({
            let stages = ctx.geo().stages as nat;
            let cs = tc_c_slot(stages, g.th[t].iter);
            match g.slots[cs as int] {
                TcSlotPhase::Readable { ep, iter, arrived } => {
                    let arr2 = arrived.update(t, true);
                    let next_slot = if tc_unarrived_count(arr2) == 0 {
                        TcSlotPhase::Empty { ep: ep + 1 }
                    } else {
                        TcSlotPhase::Readable { ep, iter, arrived: arr2 }
                    };
                    &&& arrived.len() == ctx.n_threads() && !arrived[t] && iter == g.th[t].iter
                    &&& g2.slots == g.slots.update(cs as int, next_slot)
                },
                _ => false,
            }
        }),
    ensures
        tc_ring_local_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_ring_local_inv);
    let it = g.th[t].iter;
    let n = ctx.geo().stages as nat;
    let cs = tc_c_slot(n, it);
    let arr = g.slots[cs as int]->Readable_arrived;
    lemma_arrived_filter_flip(arr, t);
    assert(tc_leader_issued_count(ctx, post, g2) == tc_leader_issued_count(ctx, pre, g));
    assert forall|u: int, s: nat|
        0 <= u < ctx.n_threads() && s < n implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g2,
        u,
        s,
    ) by {
        assert(tc_consumer_slot(ctx, pre, g, u, s));
        if u == t {
            lemma_laps_next(n, it, s);
            assert(tc_holds(ctx, pre, g, t, s) == (s == cs));
            assert(tc_consumed(ctx, post, g2, t) == it + 1);
        } else {
            assert(tc_consumed(ctx, post, g2, u) == tc_consumed(ctx, pre, g, u));
            assert(tc_holds(ctx, post, g2, u, s) == tc_holds(ctx, pre, g, u, s));
            assert(arr.update(t, true)[u] == arr[u]);
        }
    }
    if post.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat {
        assert forall|s: nat| s < n implies #[trigger] tc_producer_slot(ctx, post, g2, s) by {
            assert(tc_producer_slot(ctx, pre, g, s));
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g2,
        u,
    ) by {
        if u != t {
            assert(tc_ring_scratch_ok(ctx, pre, g, u));
            lemma_scratch_frame(ctx, pre, post, g, g2, u);
        }
    }
}

proof fn lemma_arrive_inst(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let pc = ctx.plan.pcs.arrive_ce_pc as int;
            &&& pc < ctx.lines().len()
            &&& ctx.plan.lp.lsc@.len() == 16
            &&& ctx.lines()[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive {
                    target: MbarTarget::AddrReg { addr: ctx.plan.lp.lsc@[15] },
                },
            })
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    if ctx.geo().backend == TcBackend::Wgmma {
        reveal(tc_wgmma_loop_valid);
    } else {
        reveal(tc_mma_loop_valid);
    }
}

proof fn lemma_unarrived_bound(a: Seq<bool>)
    ensures
        tc_unarrived_count(a) <= a.len(),
    decreases a.len(),
{
    reveal(Seq::filter);
    if a.len() > 0 {
        lemma_unarrived_bound(a.drop_last());
    }
}

#[verifier::rlimit(30)]
proof fn lemma_arrive_slot(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc,
    ensures
        ({
            let n = ctx.geo().stages as nat;
            let it = g.th[t].iter;
            let s = tc_c_slot(n, it);
            let em = ctx.empty_bar_addr(s);
            let b = pre.barriers[em];
            let slot = g.slots[s as int];
            let a = slot->Readable_arrived;
            &&& s < n && g.slots.len() == n && g.th.len() == ctx.n_threads()
            &&& slot is Readable && slot->Readable_iter == it && !a[t] && a.len() == ctx.n_threads()
            &&& tc_unarrived_count(a.update(t, true)) + 1 == b.pending
            &&& phase::valid(b) && b.observed && b.pending > 0 && b.debt == 0
            &&& barrier_visible_to(pre, t, em) && em % 8 == 0 && smem_span_bound(
                &ctx.l,
                ctx.place(),
                em,
                8,
            )
            &&& spec_current_r(pre.threads[t], ctx.plan.lp.lsc@[15]) == Ok(em)
        }),
{
    hide(tc_th_persist_ok);
    hide(tma_has_acquired);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.geo().stages as nat;
    let it = g.th[t].iter;
    let s = tc_c_slot(n, it);
    let slot = g.slots[s as int];
    lemma_laps_next(n, it, s);
    assert(tc_consumer_slot(ctx, pre, g, t, s)) by {
        reveal(tc_ring_local_inv);
    }
    assert(tc_holds(ctx, pre, g, t, s));
    assert(slot is Readable && !slot->Readable_arrived[t] && slot->Readable_ep == it / n);
    assert(tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    reveal(tc_inv_barriers);
    assert(tc_bar_slot_ok(ctx, pre, g, s) && tc_bar_thread_ok(ctx, pre, g, t));
    assert(barrier_visible_to(pre, t, ctx.full_bar_addr(s)));
    let sit = slot->Readable_iter;
    lemma_fundamental_div_mod(sit as int, n as int);
    lemma_fundamental_div_mod(it as int, n as int);
    assert(sit == it);
    lemma_unarrived_bound(slot->Readable_arrived);
    lemma_arrived_filter_flip(slot->Readable_arrived, t);
}

/// Execute the shared empty-barrier arrival. The final consumer releases the slot.
/// The local witness leaves the backend's numerical accumulator update independent.
#[verifier::rlimit(20)]
pub proof fn lemma_ring_arrive_ce_canonical(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma ==> tc_wgmma_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc,
    ensures
        tc_ring_unique(ctx, pre, post, t),
        cta_step(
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
        ),
        post.threads.len() == ctx.n_threads() && post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.threads[u] == pre.threads[u],
        forall|s: nat| s < ctx.geo().stages ==> #[trigger] tc_empty_frame(ctx, pre, post, g, s),
        ({
            let iter = g.th[t].iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let slot = g.slots[cs as int];
            let ep = slot->Readable_ep;
            let arrived = slot->Readable_arrived.update(t, true);
            let last = pre.barriers[ctx.empty_bar_addr(cs)].pending == 1;
            let next = if last {
                TcSlotPhase::Empty { ep: ep + 1 }
            } else {
                TcSlotPhase::Readable { ep, iter, arrived }
            };
            &&& slot is Readable && slot->Readable_iter == iter && !slot->Readable_arrived[t]
            &&& slot->Readable_arrived.len() == ctx.n_threads()
            &&& last == (tc_unarrived_count(arrived) == 0)
            &&& tc_ring_local_inv(
                ctx,
                post,
                TcCtaGhost { slots: g.slots.update(cs as int, next), ..g },
            )
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_arrive_inst(ctx);
    lemma_arrive_slot(ctx, pre, g, t);
    assert(cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    let inst = ctx.lines()[pre.threads[t].pc as int]->Inst_inst;
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
    } else {
        assert(pre.pending_wgmmas.len() == 0) by {
            reveal(tc_inv_pending);
        }
    }
    let iter = g.th[t].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let post = lemma_model_mbar_arrive(tc_step_env(ctx), pre, t, ctx.plan.lp.lsc@[15], em);
    let slot = g.slots[cs as int];
    let ep = slot->Readable_ep;
    let arrived = slot->Readable_arrived.update(t, true);
    let next = if pre.barriers[em].pending == 1 {
        TcSlotPhase::Empty { ep: ep + 1 }
    } else {
        TcSlotPhase::Readable { ep, iter, arrived }
    };
    let g2 = TcCtaGhost { slots: g.slots.update(cs as int, next), ..g };
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] post.vclock[0][u]
        >= pre.vclock[0][u] by {
        assert(pre.vclock[0].len() == ctx.n_threads());
    }
    assert forall|s: nat| s < ctx.geo().stages implies #[trigger] tc_empty_frame(
        ctx,
        pre,
        post,
        g,
        s,
    ) by {
        if g.slots[s as int] is Empty {
            assert(ctx.empty_bar_addr(s) != em);
        }
    }
    lemma_ring_arrive_ce_local(ctx, pre, post, g, g2, t);
    reveal(cta_step);
    post
}

} // verus!
