//! Top-level async TMA G2S load service preservation (`lemma_slot_tma_service_impl`)
//! and constructive step-existence (`lemma_pending_load_can_service_impl`) (`<= 6` args/fn).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::frame_helpers::*;
use super::tma_g2s_facts::*;
use super::tma_g2s_pack::*;
use super::tma_g2s_rem0::*;
use super::tma_g2s_slot_self::*;
use super::tma_g2s_slots::*;
use super::tma_g2s_witness::*;
use super::tma_helpers::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::MemoryEvent;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated epilogue-vs-ring-slot disjointness for a single ring slot `si`.
proof fn lemma_g2s_epi_disjoint(ctx: WgCtx, plan: WgPlan, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat,
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let lay = plan.layout;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            let eb = region_base_addr(
                &ctx.l,
                ctx.place(),
                plan.epilogue->TmaStoreS2g_epi_bar_region,
            )->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            plan.epilogue->TmaStoreS2g_epi_off as int);
            let ebytes = plan.epilogue->TmaStoreS2g_epi_bytes as int;
            &&& eb != fm
            &&& (eaddr + ebytes <= sa || sa + (lay.a_bytes as int) <= eaddr)
            &&& (eaddr + ebytes <= sb || sb + (lay.b_bytes as int) <= eaddr)
        }),
{
    assert(placement::general_admissible(&ctx.l, ctx.place())) by {
        reveal(WgCtx::wf);
    };
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    let _ = (
        lay.full_bar_addr(&ctx.l, ctx.place(), si),
        lay.slot_a_addr(&ctx.l, ctx.place(), si),
        lay.slot_b_addr(&ctx.l, ctx.place(), si),
    );
}

/// Isolated `wg_prod_inv` preservation across one TMA G2S service step.
proof fn lemma_g2s_prod_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        g.bar_done && g2.bar_done && g2.wg_reg_done == g.wg_reg_done && g2.prod_iter == g.prod_iter,
        wg_prod_inv(ctx, plan, pre, g),
        post.threads == pre.threads && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.wgmma_seen_fence == pre.wgmma_seen_fence
            && post.pending_wgmmas == pre.pending_wgmmas && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        ({
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            let si0 = g.prod_iter[0] % stgs;
            let em0 = lay.empty_bar_addr(&ctx.l, ctx.place(), si0);
            &&& g2.slots.len() == stgs && g.slots.len() == stgs
            &&& post.barriers[em0] == pre.barriers[em0]
            &&& (g.slots[si0 as int] is Empty ==> g2.slots[si0 as int] == g.slots[si0 as int])
            &&& (g.slots[si0 as int] is Filling && !g.slots[si0 as int]->Filling_tx_funded
                ==> g2.slots[si0 as int] is Filling && g2.slots[si0 as int]->Filling_epoch
                == g.slots[si0 as int]->Filling_epoch && g2.slots[si0 as int]->Filling_a_issued
                == g.slots[si0 as int]->Filling_a_issued && g2.slots[si0 as int]->Filling_b_issued
                == g.slots[si0 as int]->Filling_b_issued
                && !g2.slots[si0 as int]->Filling_tx_funded)
        }),
    ensures
        wg_prod_inv(ctx, plan, post, g2),
{
    hide(slot_laps_done);
    hide(wg_branch_hist_for);
    hide(wg_passed_wait);
    hide(wg_cursor_val);
    hide(tma_has_acquired);
    reveal(wg_prod_inv);
    assert forall|t: int| 0 <= t < 128 implies {
        let _ = #[trigger] post.threads[t];
        let _ = pre.threads[t];
        true
    } by {};
}

/// Top-level implementation of `slot_ownership::lemma_slot_tma_service`.
pub proof fn lemma_slot_tma_service_impl(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        exists|chunk: u32, reads: Seq<MemoryEvent>|
            cta_step_tma_service(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.members,
                pre,
                post,
                idx,
                chunk,
                reads,
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    hide(slot_laps_done);
    hide(wg_count_false);
    hide(wg_passed_wait);
    hide(wg_branch_hist_for);
    hide(tma_swizzle_addr);
    hide(wg_out_bytes_ok);
    hide(crate::tiled::contraction_eval::contraction_exact_cut);
    let (chunk, reads) = choose|chunk: u32, reads: Seq<MemoryEvent>|
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, chunk, reads);
    lemma_unpack_tma_service_raw(ctx, pre, post, idx, chunk, reads);
    let (si_f, is_a_f, _ep_f) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
    if rem_zero {
        assert(chunk == ld.remaining_bytes as u32);
        assert(cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            ld.remaining_bytes as u32,
            reads,
        ));
        lemma_unpack_tma_service_smem_meta(ctx, pre, post, idx, reads);
        let _ = lemma_tma_service_rem0_tile(ctx, plan, pre, post, g, idx);
    } else {
        lemma_wg_tiles_frame_smem_eq(ctx, plan, pre, post);
    }
    assert forall|s: nat| s < stgs implies #[trigger] g2s_self_disjoint(ctx, plan, s) by {
        lemma_g2s_self_slot_disjoint(ctx, plan, s);
    };
    assert forall|s1: nat, s2: nat|
        s1 < stgs && s2 < stgs && s2 != s1 implies #[trigger] g2s_other_disjoint(
        ctx,
        plan,
        s1,
        s2,
    ) by {
        lemma_g2s_other_slot_disjoint(ctx, plan, s1, s2);
    };
    assert(g2s_slots_step(pre, post, idx)) by {
        assert(post.barriers.dom() =~= pre.barriers.dom());
        if rem_zero {
            reveal(g2s_rem0_smem_meta);
        } else {
            assert((ld.remaining_bytes - post.pending_loads[idx].remaining_bytes) as u32 == chunk);
        }
    };
    assert(g2s_tiles_preserved(ctx, plan, pre, post, idx)) by {
        if rem_zero {
            lemma_g2s_self_slot_disjoint(ctx, plan, si_f);
            let _ = is_a_f;
            assert forall|s0: nat|
                s0 < stgs && ld.mbar_addr == #[trigger] lay.full_bar_addr(
                    &ctx.l,
                    ctx.place(),
                    s0,
                ) implies s0 == si_f by {
                if s0 != si_f {
                    assert(g2s_other_disjoint(ctx, plan, si_f, s0));
                }
            };
        }
    };
    reveal(wg_cta_inv);
    assert forall|s: nat| s < stgs implies pre.barriers.dom().contains(
        #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s),
    ) && pre.barriers.dom().contains(lay.empty_bar_addr(&ctx.l, ctx.place(), s)) by {
        reveal(wg_prologue_inv);
    };
    let (g2, si) = lemma_tma_service_slots(ctx, plan, pre, post, g, idx);
    assert(si == si_f) by {
        if si != si_f {
            assert(g2s_other_disjoint(ctx, plan, si_f, si));
        }
    };
    assert(wg_prologue_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        assert(post.barriers.dom() =~= pre.barriers.dom());
        lemma_wg_barrier_vis_frame(pre, post, ctx.n_threads());
    };
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_prod_inv(ctx, plan, post, g2)) by {
        let si0 = g.prod_iter[0] % stgs;
        vstd::arithmetic::div_mod::lemma_mod_bound(g.prod_iter[0] as int, stgs as int);
        if si0 == si {
            assert(g2s_self_disjoint(ctx, plan, si));
        } else {
            assert(g2s_other_disjoint(ctx, plan, si, si0));
        }
        assert(g.slots.len() == stgs) by {
            reveal(wg_slots_inv);
        };
        lemma_g2s_prod_frame(ctx, plan, pre, post, g, g2);
    };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert(g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == stgs) by {
            reveal(wg_reg_inv);
            reveal(wg_slots_inv);
        };
        assert forall|s0: nat| s0 < stgs && g.slots[s0 as int] is Readable implies {
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), s0);
            g2.slots[s0 as int] == g.slots[s0 as int] && post.barriers[fm].observed
                == pre.barriers[fm].observed
        } by {
            if s0 != si {
                assert(g2s_other_disjoint(ctx, plan, si, s0));
            }
        };
        lemma_wg_cons_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_epi_inv);
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => {
                assert(post.smem_last_write =~= Map::<int, (nat, nat)>::empty()) by {
                    reveal(g2s_rem0_smem_meta);
                };
                assert(post.smem_unpublished_generic =~= Map::<int, nat>::empty()) by {
                    reveal(g2s_rem0_smem_meta);
                };
            },
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, .. } => {
                lemma_g2s_epi_disjoint(ctx, plan, si);
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
                epi_off as int);
                assert(post.barriers[eb] == pre.barriers[eb]);
                assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies {
                    &&& post.smem.get(a) == pre.smem.get(a)
                    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                } by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = post.smem.dom().contains(a);
                    let _ = post.smem_ideal.dom().contains(a);
                    let _ = post.smem_last_write.dom().contains(a);
                    let _ = post.smem_last_reads.dom().contains(a);
                    let _ = post.smem_tma_sync.dom().contains(a);
                    let _ = post.smem_unpublished_generic.dom().contains(a);
                };
            },
        }
        lemma_wg_epi_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    g2
}

/// Top-level implementation of `slot_ownership::lemma_pending_load_can_service`.
pub proof fn lemma_pending_load_can_service_impl(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            res.0,
        ),
        wg_cta_inv(ctx, plan, res.0, res.1),
        res.0.pending_loads.len() < pre.pending_loads.len(),
{
    let (post, reads) = lemma_tma_service_build_witness(ctx, plan, pre, g, idx);
    let g2 = lemma_slot_tma_service_impl(ctx, plan, pre, post, g, idx);
    assert(cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        pre,
        post,
    )) by {
        reveal(cta_step);
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        assert(cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ));
    };
    (post, g2)
}

} // verus!
