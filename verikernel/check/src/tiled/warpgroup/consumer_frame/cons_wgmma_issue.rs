//! Existence and preservation of a WGMMA issue step.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_epi::*;
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_cell::*;
use super::cons_wgmma_sync::*;
use super::wgmma_issue_inv::*;
use super::wgmma_issue_pack::*;
use super::wgmma_issue_unpack::*;
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use super::wgmma_tile_addr::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Existence of `WgmmaMmaAsyncSsBf16` for Consumer WG `wg = 1 + cwg` at `spc == cons_wgmma_pcs[ks]`.
pub proof fn lemma_cons_wgmma_issue_exists(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc
                == plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int],
    ensures
        exists|post: CtaState| #[trigger]
            cta_step_warpgroup(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                pre,
                post,
                wg,
                plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int] as nat,
            ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let cwg = wg - 1;
    let ks = g.wgmma_k[cwg] as int;
    let leader = 128 * wg;
    let d = wg_issue_desc(ctx, plan, wg, ks);
    lemma_cons_wgmma_issue_pack_pre(ctx, plan, pre, g, wg);
    let qa = lemma_wg_wgmma_tile_ok(ctx, plan, pre, g, cwg, false);
    let qb = lemma_wg_wgmma_tile_ok(ctx, plan, pre, g, cwg, true);
    assert(128 * (1 + cwg) == leader && spec_current_rd(pre.threads[leader], d.desc_a) == Ok(
        qa.word,
    ) && spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qb.word));
    lemma_cons_wgmma_cell_ok(ctx, plan, pre, g, qa, qb);
    let _ = lemma_wg_issue_pack(d, pre);
}

/// Isolated unpack + tile/cell projection for `WgmmaMmaAsyncSsBf16` (keeps `general_wgmma_tile_readable`
/// out of `lemma_cons_wgmma_issue_step`!).
proof fn lemma_cons_wgmma_issue_unpack_all(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int] as nat,
        ),
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let cwg0 = wg - 1;
            let ks = g.wgmma_k[cwg0] as int;
            let spc = pcs.cons_wgmma_pcs@[ks];
            let leader = 128 * wg;
            let iter0 = g.cons_iter[128 * cwg0];
            let si = iter0 % (lay.stages as nat);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
            &&& cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
            &&& pending_wgmmas_words_bounded(post.pending_wgmmas)
            &&& post.pending_wgmmas.len() > 0 && post.pending_wgmmas == pre.pending_wgmmas.push(pw)
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads
                == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.next_bulk_group == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch
            &&& post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f
            &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == spc)
            &&& (forall|t: int|
                0 <= t < ctx.n_threads() ==> post.threads[t] == (if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], spc as nat + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && !(leader <= u < leader + 128) ==> post.vclock[u]
                    == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& (forall|u: int, r: int|
                0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                    >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& pw.warpgroup == wg as nat && pw.n_dim == lay.tile_n && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set
                    && pw.result_ideals[lt].dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb
                    <= r && r + 16 <= sb + (lay.b_bytes as int)))
            &&& (forall|lt: int, a: int|
                #![trigger wg_acc_word_ok(ctx, plan, 128 * cwg0 + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], iter0 * (lay.k_steps as nat) + ((ks + 1) as nat))]
                0 <= lt < 128 && 0 <= a < lay.num_acc() ==> wg_acc_word_ok(
                    ctx,
                    plan,
                    128 * cwg0 + lt,
                    a,
                    pw.result_words[lt][pcs.cons_acc_regs@[a].id],
                    pw.result_ideals[lt][pcs.cons_acc_regs@[a].id],
                    iter0 * (lay.k_steps as nat) + ((ks + 1) as nat),
                ))
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let cwg0 = wg - 1;
    let ks = g.wgmma_k[cwg0] as int;
    let spc = plan.pcs.cons_wgmma_pcs@[ks];
    let leader = 128 * wg;
    let d = wg_issue_desc(ctx, plan, wg, ks);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre) && (forall|
        lt: int,
    |
        0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == spc)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(cta_step_warpgroup);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads[leader + lt]).pc
            == spc by {
            assert(pre.threads.subrange(leader, leader + 128)[lt] == pre.threads[leader + lt]);
        }
    }
    assert(wg_issue_inst_matches(d)) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = plan.pcs.cons_wgmma_pcs@[ks];
    }
    let qa = lemma_wg_wgmma_tile_ok(ctx, plan, pre, g, cwg0, false);
    let qb = lemma_wg_wgmma_tile_ok(ctx, plan, pre, g, cwg0, true);
    assert(128 * (1 + cwg0) == leader && spec_current_rd(pre.threads[leader], d.desc_a) == Ok(
        qa.word,
    ) && spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qb.word));
    lemma_cons_wgmma_cell_ok(ctx, plan, pre, g, qa, qb);
    lemma_wg_issue_unpack(d, pre, post);
    lemma_cons_wgmma_issue_pw_props(ctx, plan, pre, post, qa);
    lemma_cons_wgmma_issue_smem_rows(ctx, plan, pre, post.pending_wgmmas.last(), qa, qb);
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaMmaAsyncSsBf16` at step `ks`.
pub proof fn lemma_cons_wgmma_issue_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int] as nat,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2.wgmma_k == g.wgmma_k.update(wg - 1, g.wgmma_k[wg - 1] + 1),
        g2.bar_done == g.bar_done && g2.wg_reg_done == g.wg_reg_done && g2.slots == g.slots
            && g2.prod_iter == g.prod_iter && g2.cons_iter == g.cons_iter && g2.wgmma_committed
            == g.wgmma_committed && g2.epi == g.epi,
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let ks = g.wgmma_k[cwg0] as int;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(cta_threads_well_formed(pre) && g.wg_reg_done.len() == lay.n_wgs() && g.slots.len()
        == lay.stages as nat) by {
        reveal(wg_prologue_inv);
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    lemma_cons_wgmma_issue_unpack_all(ctx, plan, pre, post, g, wg);
    let pw = post.pending_wgmmas.last();
    let new_acc = Seq::new(
        lay.cons_threads(),
        |ct: int|
            if ct / 128 == cwg0 {
                Seq::new(
                    lay.num_acc(),
                    |ai: int| pw.result_words[ct % 128][pcs.cons_acc_regs@[ai].id],
                )
            } else {
                g.acc_words[ct]
            },
    );
    let leader = 128 * wg;
    let g2 = WgGhost { wgmma_k: g.wgmma_k.update(cwg0, (ks + 1) as nat), acc_words: new_acc, ..g };
    assert forall|t: int| 0 <= t < ctx.n_threads() implies post.threads[t] == pre.threads[t]
        || post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1) by {
        if leader <= t < leader + 128 {
            assert(pre.threads[leader + (t - leader)].pc == pcs.cons_wgmma_pcs@[ks]);
        }
    }
    lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] wg_cons_done_k(
        pcs,
        g2,
        post,
        ct,
    ) == wg_cons_done_k(pcs, g, pre, ct) by {
        let t = 128 + ct;
        if leader <= t < leader + 128 {
            assert(pre.threads[leader + (t - leader)].pc == pcs.cons_wgmma_pcs@[ks]);
        }
    }
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    assert(forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs()) by {
        reveal(wg_cons_inv);
    }
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    lemma_cons_wgmma_issue_cons(ctx, plan, pre, post, g, wg);
    reveal(wg_cta_inv);
    g2
}

} // verus!
