//! Ring slot and epilogue separation during WGMMA retirement.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_frame_epi::*;
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::wgmma_queue::*;
use super::wgmma_sync_model::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

pub(super) proof fn lemma_epi_no_reads(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, a: int)
    requires
        wg_epi_inv(ctx, plan, st, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, .. } && {
            let eaddr = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                + epi_off as int;
            eaddr <= a < eaddr + epi_bytes
        },
    ensures
        !st.smem_last_reads.dom().contains(a),
{
    reveal(wg_epi_inv);
    assert(!st.smem_tma_sync.dom().contains(a));
}

/// Bundled `WgmmaWaitGroup(0)` parameters to keep every proof function `<= 6` args.
pub ghost struct WgWaitRetireArgs {
    pub wg: int,
    pub si: nat,
    pub clk_wg: nat,
    pub rows: Set<int>,
}

/// Isolated `wg_slots_inv` preservation across `WgmmaWaitGroup(0)` `record_smem_reads_rows`.
pub(super) proof fn lemma_cons_wgmma_wait_slots(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    w: WgWaitRetireArgs,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_slots_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= w.wg < plan.layout.n_wgs(),
        w.si < plan.layout.stages as nat,
        ({
            let lay = plan.layout;
            let leader = 128 * w.wg;
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), w.si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), w.si);
            &&& pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads()
            &&& post.threads[0] == pre.threads[0]
            &&& post.pending_loads == pre.pending_loads
            &&& post.barriers == pre.barriers
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
            &&& post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write
            &&& post.smem_tma_sync == pre.smem_tma_sync
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.smem_last_reads == record_smem_reads_rows(
                pre.smem_last_reads,
                w.rows,
                leader as nat,
                w.clk_wg,
            )
            &&& (forall|r: int| #[trigger]
                w.rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb <= r
                    && r + 16 <= sb + (lay.b_bytes as int)))
            &&& post.vclock[leader][leader] == w.clk_wg
            &&& (forall|u: int|
                128 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u])[u] >= pre.vclock[u][u])
            &&& (forall|ct: int|
                0 <= ct < lay.cons_threads() ==> #[trigger] wg_cons_done_k(plan.pcs, g, post, ct)
                    == wg_cons_done_k(plan.pcs, g, pre, ct))
            &&& match g.slots[w.si as int] {
                SlotPhase::Readable { arrived, .. } => arrived.len() == lay.cons_threads()
                    && !arrived[leader - 128],
                _ => false,
            }
        }),
    ensures
        wg_slots_inv(
            ctx,
            plan,
            post,
            WgGhost {
                wgmma_k: g.wgmma_k.update(w.wg - 1, 0nat),
                wgmma_committed: g.wgmma_committed.update(w.wg - 1, false),
                ..g
            },
        ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let leader = 128 * w.wg;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), w.si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), w.si);
    let g2 = WgGhost {
        wgmma_k: g.wgmma_k.update(w.wg - 1, 0nat),
        wgmma_committed: g.wgmma_committed.update(w.wg - 1, false),
        ..g
    };
    assert(g.slots.len() == stgs && wg_prod_issued_k(plan.pcs, g2, post, 0) == wg_prod_issued_k(
        plan.pcs,
        g,
        pre,
        0,
    ) && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> #[trigger] wg_cons_done_k(plan.pcs, g2, post, ct)
            == wg_cons_done_k(plan.pcs, g, pre, ct))) by {
        reveal(wg_slots_inv);
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] wg_cons_done_k(
            plan.pcs,
            g2,
            post,
            ct,
        ) == wg_cons_done_k(plan.pcs, g, pre, ct) by {
            assert(wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(plan.pcs, g, post, ct));
        }
    }
    assert forall|s2: nat|
        #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), s2)]
        s2 < stgs implies wg_slot_one_ok(ctx, plan, post, g2, s2) by {
        let sa2 = lay.slot_a_addr(&ctx.l, ctx.place(), s2);
        let sb2 = lay.slot_b_addr(&ctx.l, ctx.place(), s2);
        if s2 != w.si {
            assert forall|a: int|
                (sa2 <= a < sa2 + (lay.a_bytes as int) || sb2 <= a < sb2 + (
                lay.b_bytes as int)) implies post.smem_last_reads.get(a) == pre.smem_last_reads.get(
                a,
            ) by {
                assert(!spans_overlap(sa, lay.a_bytes as nat, sa2, lay.a_bytes as nat));
                assert(!spans_overlap(sa, lay.a_bytes as nat, sb2, lay.b_bytes as nat));
                assert(!spans_overlap(sb, lay.b_bytes as nat, sa2, lay.a_bytes as nat));
                assert(!spans_overlap(sb, lay.b_bytes as nat, sb2, lay.b_bytes as nat));
                assert(!byte_in_rows16(w.rows, a));
            }
            lemma_cons_slot_one_preserved(ctx, plan, pre, post, g, g2, s2);
        } else {
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), w.si);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), w.si);
            let ep = match g.slots[w.si as int] {
                SlotPhase::Readable { epoch, .. } => epoch,
                _ => 0nat,
            };
            lemma_fundamental_div_mod_converse(
                (ep * stgs + w.si) as int,
                stgs as int,
                ep as int,
                w.si as int,
            );
            lemma_wg_tiles_preserved(ctx, plan, ep * stgs + w.si, pre, post);
            reveal(wg_slots_inv);
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), w.si);
            let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), w.si);
            assert(pre.barriers[fm].address == fm && pre.barriers[em].address == em);
            assert forall|ct: int| 0 <= ct < lay.cons_threads() implies slot_laps_done(
                wg_cons_done_k(plan.pcs, g2, post, ct),
                stgs,
                w.si,
            ) == slot_laps_done(wg_cons_done_k(plan.pcs, g, pre, ct), stgs, w.si) by {
                assert(wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(
                    plan.pcs,
                    g,
                    pre,
                    ct,
                ));
            }
            assert forall|ep2: nat|
                #![trigger post.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2))]
                #![trigger post.barrier_phase_tma.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2))]
                #![trigger post.barrier_phase_vclock[(lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2)]]
                #![trigger post.barrier_phase_tma[(lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2)]]
                ep2 < post.barriers[em].generation implies {
                let key = (em, ep2);
                &&& post.barrier_phase_vclock.dom().contains(key)
                    && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                &&& post.barrier_phase_tma.dom().contains(key) && tma_has_acquired(
                    post.barrier_phase_tma[key],
                    fm,
                    ep2,
                )
            } by {
                assert(pre.barrier_phase_vclock.dom().contains((em, ep2)));
            }
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                lay.b_bytes as int)) implies !#[trigger] post.smem_last_write.dom().contains(a) by {
                assert(!pre.smem_last_write.dom().contains(a));
            }
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                lay.b_bytes as int)) implies !#[trigger] post.smem_unpublished_generic.dom().contains(
            a) by {
                assert(!pre.smem_last_write.dom().contains(a));
            }
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] post.smem_last_reads.dom().contains(a) implies forall|r: nat|
             #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < ctx.n_threads()
                    && match g2.slots[w.si as int] {
                    SlotPhase::Readable { epoch, arrived } => if arrived[(r as int) - 128] {
                        post.barrier_phase_vclock.dom().contains((em, epoch))
                            && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                            em,
                            epoch,
                        )][r as int]
                    } else {
                        post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                    },
                    _ => false,
                } by {
                assert forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) implies 128 <= (r as int)
                    < ctx.n_threads() && match g2.slots[w.si as int] {
                    SlotPhase::Readable { epoch, arrived } => if arrived[(r as int) - 128] {
                        post.barrier_phase_vclock.dom().contains((em, epoch))
                            && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                            em,
                            epoch,
                        )][r as int]
                    } else {
                        post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                    },
                    _ => false,
                } by {
                    if byte_in_rows16(w.rows, a) && r == leader as nat {
                        assert(post.smem_last_reads[a][r] == w.clk_wg);
                    } else {
                        assert(pre.smem_last_reads.dom().contains(a)
                            && pre.smem_last_reads[a].dom().contains(r)
                            && post.smem_last_reads[a][r] == pre.smem_last_reads[a][r]);
                        assert(post.vclock[r as int][r as int] >= pre.vclock[r as int][r as int]);
                    }
                }
            }
        }
    }
    lemma_cons_pending_loads_preserved(ctx, plan, pre, post, g, g2);
    lemma_wg_slots_inv_intro(ctx, plan, post, g2);
}

} // verus!
