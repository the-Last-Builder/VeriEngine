//! Wait for all committed WGMMA groups.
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
use super::wgmma_wait_inv::*;
use super::wgmma_wait_slots::*;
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

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaWaitGroup { max_pending: 0 }`.
#[verifier::rlimit(80)]
pub proof fn lemma_cons_wgmma_wait_step(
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
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            wg,
            plan.pcs.cons_wgmma_wait_pc as nat,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2 == (WgGhost {
            wgmma_k: g.wgmma_k.update(wg - 1, 0nat),
            wgmma_committed: g.wgmma_committed.update(wg - 1, false),
            ..g
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_wgmma_wait_pc as nat;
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
    assert(cta_state_shapes(pre, ctx.n_threads()) && (forall|t: int|
        leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv);
        reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc
            == spc && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
    }) && plan.sym_at@[pcs.cons_arr_empty_pc as int] == plan.sym_at@[spc as int]
        && pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    let (p_det, clk_wg) = lemma_wg_model_wait_zero(wg_sync_desc(ctx, wg, spc), pre);
    assert(post == p_det);
    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
    let iter0 = g.cons_iter[128 * cwg0];
    let si = iter0 % stgs;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(iter0 as int, stgs as int);
    let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
    let row_bound = set_int_range(0, 4294967296).filter(
        |r: int|
            (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (
            lay.b_bytes as int)),
    );
    let cutoff = pre.next_wgmma_group[wg];
    let rc = WgRetireCtx { g: wg, cutoff, d_id_set, row_bound };
    assert forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
            == wg as nat implies {
        let pw = pre.pending_wgmmas[pi];
        &&& wgmma_is_retired(pw, wg, cutoff) && pw.d_reg_ids == d_id_set
        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
        &&& pw.smem_rows.subset_of(row_bound)
    } by {
        lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg as nat), pi);
        let k = choose|k: int|
            0 <= k < pre.pending_wgmmas.filter(wg_is_wg(wg as nat)).len() && (
            #[trigger] pre.pending_wgmmas.filter(wg_is_wg(wg as nat))[k]) == pre.pending_wgmmas[pi];
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg as nat))[k] == pre.pending_wgmmas[pi]);
    }
    lemma_wg_retire_multi(rc, pre.pending_wgmmas, pre.threads, pre.ideal_regs);
    let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
    assert(mine == pre.pending_wgmmas.filter(wg_is_wg(wg as nat)) && mine.len()
        == lay.k_steps as nat && mine.len() >= 1) by {
        reveal(wg_pending_of);
        assert((|p: PendingWgmma| p.warpgroup == wg as nat) =~= wg_is_wg(wg as nat));
    }
    let g2 = WgGhost {
        wgmma_k: g.wgmma_k.update(cwg0, 0nat),
        wgmma_committed: g.wgmma_committed.update(cwg0, false),
        ..g
    };
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        reveal(wg_cons_inv);
        assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
            let pred = |p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff);
            lemma_filter_words_bounded(pre.pending_wgmmas, pred);
        }
        assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] spec_state_well_formed(
            post.threads[t],
        ) by {
            assert(spec_state_well_formed(pre.threads[t]));
            if leader <= t < leader + 128 {
                let lt = t - leader;
                let ct = 128 * cwg0 + lt;
                assert(pre.threads[128 + ct] == pre.threads[t]);
                assert forall|id: int|
                    0 <= id
                        < post.threads[t].f.len() implies match #[trigger] post.threads[t].f[id] {
                    Some(v) => 0 <= v < 4294967296,
                    None => true,
                } by {
                    if d_id_set.contains(id as u32) {
                        lemma_regf32_seq_set_index(pcs.cons_acc_regs@, id as u32);
                        let a = choose|a: int|
                            0 <= a < pcs.cons_acc_regs@.len() && (
                            #[trigger] pcs.cons_acc_regs@[a]).id == id as u32;
                        let reg = pcs.cons_acc_regs@[a];
                        lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                        assert forall|pi: int|
                            0 <= pi < pre.pending_wgmmas.len() && (
                            #[trigger] pre.pending_wgmmas[pi]).warpgroup
                                == wg as nat implies pre.pending_wgmmas[pi].d_reg_ids.contains(
                            reg.id,
                        ) by {}
                        lemma_wg_latest_pending(pre.pending_wgmmas, wg, reg.id);
                        assert(wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) == Some(
                            mine.last(),
                        ));
                        reveal(wg_acc_word_ok);
                        lemma_filter_words_bounded(pre.pending_wgmmas, wg_is_wg(wg as nat));
                        let pi = mine.len() as int - 1;
                        assert(mine[pi].result_words[lt].dom().contains(reg.id));
                        assert(0 <= mine.last().result_words[lt][reg.id] < 4294967296);
                    }
                }
            }
        }
    }
    assert(forall|pi: int|
        0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup
            < lay.n_wgs()) by {
        reveal(wg_cons_inv);
        lemma_filter_subset_prop(
            pre.pending_wgmmas,
            |p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff),
            lay.n_wgs(),
        );
    }
    let rows = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
    assert(g.slots.len() == stgs && g.wg_reg_done.len() == lay.n_wgs() && g.cons_iter.len()
        == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat && g.wgmma_committed.len()
        == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads() && (forall|ct: int|
        0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
        && match g.slots[si as int] {
        SlotPhase::Readable { arrived, .. } => arrived.len() == lay.cons_threads()
            && !arrived[leader - 128],
        _ => false,
    }) by {
        reveal(wg_reg_inv);
        reveal(wg_cons_inv);
        reveal(wg_slots_inv);
        assert(128 + 128 * cwg0 == leader);
        let _ = pre.threads[128 + 128 * cwg0];
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    }
    let rt0 = wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let th = #[trigger] post.threads[t];
        let pth = pre.threads[t];
        (th == pth || (pcs.bar_sync_pc < th.pc < ctx.lines().len() && th.r.len() == pth.r.len()
            && th.rd.len() == pth.rd.len() && th.f.len() == pth.f.len() && th.h.len() == pth.h.len()
            && th.p.len() == pth.p.len() && (t < 128 ==> th.mem == ctx.mem)))
    } by {
        if leader <= t < leader + 128 {
            let lt = t - leader;
            assert(leader + lt == t && rt0[leader + lt].f.len() == pre.threads[leader
                + lt].f.len());
        } else {
            assert(rt0[t] == pre.threads[t]);
        }
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_wgmma_wait_slots(ctx, plan, pre, post, g, WgWaitRetireArgs { wg, si, clk_wg, rows });
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, .. } => {
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            assert forall|a: int|
                eaddr <= a < eaddr + (
                epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                lemma_epi_no_reads(ctx, plan, pre, g, a);
                assert(!spans_overlap(eaddr, epi_bytes as nat, sa, lay.a_bytes as nat));
                assert(!spans_overlap(eaddr, epi_bytes as nat, sb, lay.b_bytes as nat));
                if byte_in_rows16(rows, a) {
                    let r = choose|r: int| #[trigger] rows.contains(r) && r <= a < r + 16;
                    assert(row_bound.contains(r));
                }
            }
        },
    }
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert forall|lt: int| 0 <= lt < 128 implies {
        let th = #[trigger] post.threads[leader + lt];
        let pth = pre.threads[leader + lt];
        &&& pth.pc == pcs.cons_wgmma_wait_pc && th.pc == pcs.cons_arr_empty_pc
        &&& th.r == pth.r && th.rd == pth.rd && th.p == pth.p && th.h == pth.h && th.f.len()
            == pth.f.len()
    } by {
        assert(rt0[leader + lt].f.len() == pre.threads[leader + lt].f.len());
    }
    assert forall|lt: int, id: int|
        0 <= lt < 128 && 0 <= id < pre.threads[leader + lt].f.len() implies (
    #[trigger] post.threads[leader + lt].f[id]) == (if d_id_set.contains(id as u32) {
        Some(mine.last().result_words[lt][id as u32])
    } else {
        pre.threads[leader + lt].f[id]
    }) by {
        assert(post.threads[leader + lt].f == rt0[leader + lt].f);
    }
    lemma_cons_wgmma_wait_cons(ctx, plan, pre, post, g, wg);
    reveal(wg_cta_inv);
    g2
}

} // verus!
