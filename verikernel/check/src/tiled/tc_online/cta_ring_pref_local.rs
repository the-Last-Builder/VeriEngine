//! Producer visits, empty-barrier cursors and publication of the prefetched slot.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_arrive::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(35)]
pub(super) proof fn lemma_pref_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        tc_ring_lane(ctx, pre, g, t),
        ctx.plan.pcs.loop_body_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.wait_full_pc as nat,
        ctx.plan.pcs.loop_body_pc as nat <= post.threads[t].pc <= ctx.plan.pcs.wait_full_pc as nat,
        tc_inv_barriers(ctx, post, g2),
        tc_ring_scratch_ok(ctx, post, g2, t),
        g2.q_phase == g.q_phase && g2.vt == g.vt,
        g2.th[t].iter == g.th[t].iter && g2.th[t].slot_laps == g.th[t].slot_laps,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.threads[u] == pre.threads[u]
                && g2.th[u] == g.th[u],
        t != 0 ==> g2.slots == g.slots && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired && post.barriers == pre.barriers && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        t == 0 ==> ({
            let n = ctx.geo().stages as nat;
            let k = (g.th[0].iter + n - 1) as nat;
            let ps = tc_c_slot(n, k);
            let ep = k / n;
            let b = ctx.plan.pcs.loop_body_pc as nat;
            let pc = pre.threads[0].pc;
            let npc = post.threads[0].pc;
            let first = pc == b + 12;
            let waited = pc == b + 7 && spec_current_p(post.threads[0], ctx.plan.lp.loop_p) == Ok(
                true,
            );
            &&& (first ==> k < ctx.num_iters() && npc == pc + 1 && g2.slots[ps as int] is Filling)
            &&& (!first ==> tc_leader_issued_count(ctx, post, g2) == tc_leader_issued_count(
                ctx,
                pre,
                g,
            ))
            &&& (waited ==> k < ctx.num_iters() && npc == b + 8)
            &&& (pc == b + 7 ==> npc == b + 8)
            &&& (pc == b + 8 ==> npc == (if spec_current_p(pre.threads[0], ctx.plan.lp.loop_p)
                == Ok(true) {
                b + 9
            } else {
                b + 6
            }))
            &&& (b + 9 <= pc <= b + 11 ==> npc == pc + 1)
            &&& (!(b + 7 <= pc <= b + 12) ==> !(b + 8 <= npc <= b + 12))
            &&& g2.th[0].empty_laps == if waited {
                g.th[0].empty_laps.update(ps as int, ep)
            } else {
                g.th[0].empty_laps
            }
            &&& (forall|s: nat|
                s < n ==> {
                    let a = #[trigger] g.slots[s as int];
                    &&& tc_slot_frame(a, g2.slots[s as int], true)
                    &&& (a is Empty && (!first || s != ps) ==> g2.slots[s as int] == a)
                })
        }),
    ensures
        tc_ring_local_inv(ctx, post, g2),
{
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_inputs(ctx, pre, g, t);
    reveal(tc_ring_local_inv);
    let n = ctx.geo().stages as nat;
    let k = (g.th[0].iter + n - 1) as nat;
    assert forall|u: int, s: nat|
        0 <= u < ctx.n_threads() && s < n implies #[trigger] tc_consumer_slot(
        ctx,
        post,
        g2,
        u,
        s,
    ) by {
        assert(tc_consumer_slot(ctx, pre, g, u, s));
        assert(tc_consumed(ctx, post, g2, u) == tc_consumed(ctx, pre, g, u));
        assert(tc_holds(ctx, post, g2, u, s) == tc_holds(ctx, pre, g, u, s));
        if g2.slots[s as int] is Readable {
            reveal(tc_inv_barriers);
            assert(tc_bar_slot_ok(ctx, post, g2, s));
            let _ = g2.slots[s as int]->Readable_arrived[u];
        }
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_ring_scratch_ok(
        ctx,
        post,
        g2,
        u,
    ) by {
        if u != t {
            assert(post.threads[u] == pre.threads[u]);
            assert(g2.th[u] == g.th[u]);
            assert(tc_ring_scratch_ok(ctx, pre, g, u));
            lemma_scratch_frame(ctx, pre, post, g, g2, u);
        }
    }
    if post.threads[0].pc >= ctx.plan.pcs.loop_hdr_pc as nat {
        assert(g.th[0].empty_laps.len() == n) by {
            reveal(tc_inv_shapes);
        }
        assert forall|s: nat| s < n implies #[trigger] tc_producer_slot(ctx, post, g2, s) by {
            assert(tc_producer_slot(ctx, pre, g, s));
            if t == 0 {
                lemma_laps_next(n, k, s);
                if pre.threads[0].pc == ctx.plan.pcs.loop_body_pc + 12 {
                    assert(tc_leader_issued_count(ctx, pre, g) == k);
                    assert(tc_leader_issued_count(ctx, post, g2) == k + 1);
                }
            }
        }
    }
}

} // verus!
