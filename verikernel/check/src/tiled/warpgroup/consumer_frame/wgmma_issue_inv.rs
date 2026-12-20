//! Consumer invariant after enqueueing a WGMMA operation.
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

/// Isolated `wg_cons_inv` preservation across `WgmmaMmaAsyncSsBf16` (zero unpack/tile_ok noise).
pub(super) proof fn lemma_cons_wgmma_issue_cons(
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
        wg_cons_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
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
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.barriers == pre.barriers && post.consumer_cursor == pre.consumer_cursor
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f
            &&& post.next_wgmma_group == pre.next_wgmma_group
            &&& post.pending_wgmmas == pre.pending_wgmmas.push(pw)
            &&& pw.warpgroup == wg as nat && pw.n_dim == lay.tile_n && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set
                    && pw.result_ideals[lt].dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb
                    <= r && r + 16 <= sb + (lay.b_bytes as int)))
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == spc)
            &&& (forall|t: int|
                0 <= t < ctx.n_threads() ==> post.threads[t] == (if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], spc as nat + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|u: int, mb: int|
                0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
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
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let cwg0 = wg - 1;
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
            wg_cons_inv(
                ctx,
                plan,
                post,
                WgGhost {
                    wgmma_k: g.wgmma_k.update(cwg0, g.wgmma_k[cwg0] + 1),
                    acc_words: new_acc,
                    ..g
                },
            )
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let ks = g.wgmma_k[cwg0] as int;
    let spc = pcs.cons_wgmma_pcs@[ks];
    let leader = 128 * wg;
    let pw = post.pending_wgmmas.last();
    assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())) by {
        reveal(wg_cons_inv);
    }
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
    let g2 = WgGhost { wgmma_k: g.wgmma_k.update(cwg0, (ks + 1) as nat), acc_words: new_acc, ..g };
    assert(plan.sym_at@[spc as int + 1] == plan.sym_at@[spc as int] && (ks + 1 < lay.k_steps as int
        ==> spc < pcs.cons_wgmma_pcs@[ks + 1])) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[ks];
        if ks + 1 < lay.k_steps as int {
            let _ = pcs.cons_wgmma_pcs@[ks + 1];
        }
    }
    assert forall|cwg: int|
        #![trigger g2.wgmma_k[cwg]]
        0 <= cwg < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
        let wg2 = (1 + cwg) as nat;
        lemma_wg_pending_push(pre.pending_wgmmas, pw, wg2);
        reveal(wg_pending_of);
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
            post.pending_wgmmas,
            wg2,
        ));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert(post.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg2)
                =~= pre.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg2));
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
        } else {
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
            let pre_pws = pre.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg2);
            let post_pws = post.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg2);
            assert(post_pws =~= pre_pws.push(pw) && post_pws.len() == g2.wgmma_k[cwg0]
                && g2.wgmma_k[cwg0] as int - 1 == ks);
            assert(post.threads[leader + 0].pc == spc as nat + 1 && post.threads[128 * (1 + cwg0)
                + 0].pc == spc as nat + 1);
            assert(exists|lt: int|
                0 <= lt < 128 && pcs.cons_wgmma_fence_pc < (#[trigger] post.threads[128 * (1 + cwg0)
                    + lt]).pc <= pcs.cons_wgmma_wait_pc);
            assert(!g.wgmma_committed[cwg0] && pre.threads[leader].pc == spc);
            assert forall|lt: int|
                #![trigger post.threads[128 * (1 + cwg0) + lt]]
                #![trigger g2.cons_iter[128*cwg0+lt]]
                0 <= lt < 128 implies {
                let th = post.threads[128 * (1 + cwg0) + lt];
                &&& g2.cons_iter[128 * cwg0 + lt] == g2.cons_iter[128 * cwg0]
                &&& wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg0 + lt) == wg_cons_wgmma_iter(
                    pcs,
                    g2,
                    post,
                    128 * cwg0,
                )
                &&& pcs.cons_wgmma_fence_pc < th.pc <= pcs.cons_wgmma_wait_pc
                &&& spc < th.pc <= (if (ks + 1) < (lay.k_steps as int) {
                    pcs.cons_wgmma_pcs@[ks + 1]
                } else {
                    pcs.cons_commit_pc
                })
                &&& th.pc < pcs.cons_wgmma_wait_pc
            } by {
                assert(128 * (1 + cwg0) + lt == leader + lt && pre.threads[leader + lt].pc == spc);
            }
            assert forall|lt: int| 0 <= lt < 128 implies #[trigger] wg_cons_wgmma_iter(
                pcs,
                g2,
                post,
                128 * cwg0 + lt,
            ) == wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg0) by {
                assert(post.threads[128 * (1 + cwg0) + lt].pc == spc + 1);
            }
            let iter0 = g.cons_iter[128 * cwg0];
            let si = iter0 % (lay.stages as nat);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            assert forall|pi: int| 0 <= pi < post_pws.len() implies ({
                let p = #[trigger] post_pws[pi];
                &&& p.n_dim == lay.tile_n && p.a_reg_ids == Set::<u32>::empty()
                &&& p.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@) && p.group_id is None
                &&& p.result_words.len() == 128 && p.result_ideals.len() == 128
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] p.result_words[lt]).dom() == regf32_seq_set(
                        pcs.cons_acc_regs@,
                    ))
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] p.result_ideals[lt]).dom() == regf32_seq_set(
                        pcs.cons_acc_regs@,
                    ))
                &&& (forall|r: int| #[trigger]
                    p.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int))
                        || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)))
            }) by {
                assert forall|lt: int| 0 <= lt < 128 implies (
                #[trigger] post_pws[pi].result_ideals[lt]).dom() == regf32_seq_set(
                    pcs.cons_acc_regs@,
                ) by {
                    assert(post_pws[pi].result_words[lt].dom() == regf32_seq_set(
                        pcs.cons_acc_regs@,
                    ));
                }
                if pi < pre_pws.len() {
                    assert(post_pws[pi] == pre_pws[pi]);
                } else {
                    assert(post_pws[pi] == pw);
                }
            }
        }
    }
    assert forall|ct: int|
        #![trigger post.threads[128 + ct]]
        0 <= ct < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
        let cwg = ct / 128;
        let wg2 = (1 + cwg) as nat;
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
        lemma_wg_pending_push(pre.pending_wgmmas, pw, wg2);
        reveal(wg_cons_inv);
        reveal(wg_pending_of);
        let _ = pre.threads[128 + ct];
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(
            post.pending_wgmmas,
            wg2,
        ));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                wgmma_latest_pending(post.pending_wgmmas, wg2 as int, reg.id)
                    == wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id)
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert forall|pi: int|
                    0 <= pi < pre.pending_wgmmas.len() && (
                    #[trigger] pre.pending_wgmmas[pi]).warpgroup
                        == wg2 implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                assert forall|pi: int|
                    0 <= pi < post.pending_wgmmas.len() && (
                    #[trigger] post.pending_wgmmas[pi]).warpgroup
                        == wg2 implies post.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(post.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg2 as int, reg.id);
            }
        } else {
            let lt = ct % 128;
            assert(pre.threads[leader + 0].pc == spc && pre.threads[128 * (1 + cwg0) + lt].pc
                == spc);
            assert(128 * cwg0 + lt == ct && g.cons_iter[128 * cwg0 + lt] == g.cons_iter[128
                * cwg0]);
            assert(128 + ct == leader + lt && g2.cons_iter[ct] == g.cons_iter[128 * cwg0]);
            reveal(WgSymFile::matches_thread);
            reveal(expected_branch_hist);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), g.cons_iter[ct] % (lay.stages as nat));
            assert(tma_has_acquired(
                post.tma_acquired[leader + lt],
                fm,
                g.cons_iter[ct] / (lay.stages as nat),
            ));
            assert(wg_cons_steps(plan, post, g2, ct) == g.cons_iter[128 * cwg0] * (
            lay.k_steps as nat) + ((ks + 1) as nat));
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                &&& wgmma_latest_pending(post.pending_wgmmas, wg, reg.id) == Some(pw)
                &&& pw.result_words[lt].dom().contains(reg.id)
                    && pw.result_ideals[lt].dom().contains(reg.id)
                &&& g2.acc_words[ct][a] == pw.result_words[lt][reg.id]
                &&& wg_acc_word_ok(
                    ctx,
                    plan,
                    128 * cwg0 + lt,
                    a,
                    pw.result_words[lt][reg.id],
                    pw.result_ideals[lt][reg.id],
                    g.cons_iter[128 * cwg0] * (lay.k_steps as nat) + ((ks + 1) as nat),
                )
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert(post.pending_wgmmas.len() > 0 && post.pending_wgmmas.last() == pw
                    && pw.warpgroup == wg as nat && pw.d_reg_ids.contains(reg.id));
                let _ = pw.result_words[lt];
                assert(wgmma_latest_pending(post.pending_wgmmas, wg, reg.id) == Some(pw));
            }
        }
    }
    assert(forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs()) by {
        reveal(wg_cons_inv);
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

} // verus!
