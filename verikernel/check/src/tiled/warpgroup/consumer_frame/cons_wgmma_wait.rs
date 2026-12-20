//! Consumer `WgmmaWaitGroup { max_pending: 0 }` step preservation (`wg_slots_inv`
//! `record_smem_reads_rows` framing + `wg_cons_inv` accumulator retirement).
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
use crate::tiled::pipeline::cta_inv::expected_branch_hist;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Bundled `WgmmaWaitGroup(0)` parameters to keep every proof function `<= 6` args.
pub ghost struct WgWaitRetireArgs {
    pub wg: int,
    pub si: nat,
    pub clk_wg: nat,
    pub rows: Set<int>,
}

/// Isolated `wg_slots_inv` preservation across `WgmmaWaitGroup(0)` `record_smem_reads_rows`.
proof fn lemma_cons_wgmma_wait_slots(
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
            &&& post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, w.rows, leader as nat, w.clk_wg)
            &&& (forall|r: int| #[trigger] w.rows.contains(r)
                ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int))
                    || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)))
            &&& post.vclock[leader][leader] == w.clk_wg
            &&& (forall|u: int| 128 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u])[u] >= pre.vclock[u][u])
            &&& (forall|ct: int| 0 <= ct < lay.cons_threads() ==> #[trigger] wg_cons_done_k(plan.pcs, g, post, ct) == wg_cons_done_k(plan.pcs, g, pre, ct))
            &&& match g.slots[w.si as int] {
                SlotPhase::Readable { arrived, .. } => arrived.len() == lay.cons_threads() && !arrived[leader - 128],
                _ => false,
            }
        }),
    ensures
        wg_slots_inv(ctx, plan, post, WgGhost {
            wgmma_k: g.wgmma_k.update(w.wg - 1, 0nat),
            wgmma_committed: g.wgmma_committed.update(w.wg - 1, false),
            ..g
        }),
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
    assert(g.slots.len() == stgs && wg_prod_issued_k(plan.pcs, g2, post, 0) == wg_prod_issued_k(plan.pcs, g, pre, 0)
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> #[trigger] wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(plan.pcs, g, pre, ct))) by {
        reveal(wg_slots_inv);
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies #[trigger] wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(plan.pcs, g, pre, ct) by {
            assert(wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(plan.pcs, g, post, ct));
        }
    }
    assert forall|s2: nat| #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), s2)] s2 < stgs implies
        wg_slot_one_ok(ctx, plan, post, g2, s2) by {
        let sa2 = lay.slot_a_addr(&ctx.l, ctx.place(), s2);
        let sb2 = lay.slot_b_addr(&ctx.l, ctx.place(), s2);
        if s2 != w.si {
            assert forall|a: int| (sa2 <= a < sa2 + (lay.a_bytes as int) || sb2 <= a < sb2 + (lay.b_bytes as int)) implies
                post.smem_last_reads.get(a) == pre.smem_last_reads.get(a) by {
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
            let ep = match g.slots[w.si as int] { SlotPhase::Readable { epoch, .. } => epoch, _ => 0nat };
            lemma_fundamental_div_mod_converse((ep * stgs + w.si) as int, stgs as int, ep as int, w.si as int);
            lemma_wg_tiles_preserved(ctx, plan, ep * stgs + w.si, pre, post);
            reveal(wg_slots_inv);
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), w.si);
            let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), w.si);
            assert(pre.barriers[fm].address == fm && pre.barriers[em].address == em);
            assert forall|ct: int| 0 <= ct < lay.cons_threads() implies slot_laps_done(wg_cons_done_k(plan.pcs, g2, post, ct), stgs, w.si)
                == slot_laps_done(wg_cons_done_k(plan.pcs, g, pre, ct), stgs, w.si) by {
                assert(wg_cons_done_k(plan.pcs, g2, post, ct) == wg_cons_done_k(plan.pcs, g, pre, ct));
            }
            assert forall|ep2: nat|
                #![trigger post.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2))]
                #![trigger post.barrier_phase_tma.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2))]
                #![trigger post.barrier_phase_vclock[(lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2)]]
                #![trigger post.barrier_phase_tma[(lay.empty_bar_addr(&ctx.l, ctx.place(), w.si), ep2)]]
                ep2 < post.barriers[em].generation implies {
                let key = (em, ep2);
                &&& post.barrier_phase_vclock.dom().contains(key) && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                &&& post.barrier_phase_tma.dom().contains(key) && tma_has_acquired(post.barrier_phase_tma[key], fm, ep2)
            } by {
                assert(pre.barrier_phase_vclock.dom().contains((em, ep2)));
            }
            assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies
                !#[trigger] post.smem_last_write.dom().contains(a) by {
                assert(!pre.smem_last_write.dom().contains(a));
            }
            assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies
                !#[trigger] post.smem_unpublished_generic.dom().contains(a) by {
                assert(!pre.smem_last_write.dom().contains(a));
            }
            assert forall|a: int| (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                && #[trigger] post.smem_last_reads.dom().contains(a) implies forall|r: nat|
                #[trigger] post.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < ctx.n_threads()
                    && match g2.slots[w.si as int] {
                        SlotPhase::Readable { epoch, arrived } => if arrived[(r as int) - 128] {
                            post.barrier_phase_vclock.dom().contains((em, epoch))
                                && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(em, epoch)][r as int]
                        } else {
                            post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                        },
                        _ => false,
                    } by {
                assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies 128 <= (r as int) < ctx.n_threads()
                    && match g2.slots[w.si as int] {
                        SlotPhase::Readable { epoch, arrived } => if arrived[(r as int) - 128] {
                            post.barrier_phase_vclock.dom().contains((em, epoch))
                                && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(em, epoch)][r as int]
                        } else {
                            post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                        },
                        _ => false,
                    } by {
                    if byte_in_rows16(w.rows, a) && r == leader as nat {
                        assert(post.smem_last_reads[a][r] == w.clk_wg);
                    } else {
                        assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(r)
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

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaWaitGroup { max_pending: 0 }`.
#[verifier::rlimit(40)]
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
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, plan.pcs.cons_wgmma_wait_pc as nat),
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
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g)
        && wg_slots_inv(ctx, plan, pre, g) && wg_prod_inv(ctx, plan, pre, g)
        && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads())
        && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv);
        reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } })
        && plan.sym_at@[pcs.cons_arr_empty_pc as int] == plan.sym_at@[spc as int]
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
    let row_bound = set_int_range(0, 4294967296).filter(|r: int|
        (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)));
    let cutoff = pre.next_wgmma_group[wg];
    let rc = WgRetireCtx { g: wg, cutoff, d_id_set, row_bound };
    assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg as nat implies {
        let pw = pre.pending_wgmmas[pi];
        &&& wgmma_is_retired(pw, wg, cutoff) && pw.d_reg_ids == d_id_set
        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
        &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
        &&& pw.smem_rows.subset_of(row_bound)
    } by {
        lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg as nat), pi);
        let k = choose|k: int| 0 <= k < pre.pending_wgmmas.filter(wg_is_wg(wg as nat)).len()
            && (#[trigger] pre.pending_wgmmas.filter(wg_is_wg(wg as nat))[k]) == pre.pending_wgmmas[pi];
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg as nat))[k] == pre.pending_wgmmas[pi]);
    }
    lemma_wg_retire_multi(rc, pre.pending_wgmmas, pre.threads, pre.ideal_regs);
    let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
    assert(mine == pre.pending_wgmmas.filter(wg_is_wg(wg as nat)) && mine.len() == lay.k_steps as nat && mine.len() >= 1) by {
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
        assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] spec_state_well_formed(post.threads[t]) by {
            assert(spec_state_well_formed(pre.threads[t]));
            if leader <= t < leader + 128 {
                let lt = t - leader;
                let ct = 128 * cwg0 + lt;
                assert(pre.threads[128 + ct] == pre.threads[t]);
                assert forall|id: int| 0 <= id < post.threads[t].f.len() implies match #[trigger] post.threads[t].f[id] {
                    Some(v) => 0 <= v < 4294967296,
                    None => true,
                } by {
                    if d_id_set.contains(id as u32) {
                        let a = choose|a: int| 0 <= a < pcs.cons_acc_regs@.len() && (#[trigger] pcs.cons_acc_regs@[a]).id == id as u32;
                        let reg = pcs.cons_acc_regs@[a];
                        lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                        assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg as nat
                            implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {}
                        lemma_wg_latest_pending(pre.pending_wgmmas, wg, reg.id);
                        assert(wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) == Some(mine.last()));
                        reveal(wg_acc_word_ok);
                        assert(0 <= mine.last().result_words[lt][reg.id] < 4294967296);
                    }
                }
            }
        }
    }
    assert(forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs()) by {
        reveal(wg_cons_inv);
        lemma_filter_subset_prop(pre.pending_wgmmas, |p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff), lay.n_wgs());
    }
    let rows = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
    assert(g.slots.len() == stgs && g.wg_reg_done.len() == lay.n_wgs()
        && g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
        && match g.slots[si as int] {
        SlotPhase::Readable { arrived, .. } => arrived.len() == lay.cons_threads() && !arrived[leader - 128],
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
        (th == pth || (pcs.bar_sync_pc < th.pc < ctx.lines().len()
            && th.r.len() == pth.r.len() && th.rd.len() == pth.rd.len()
            && th.f.len() == pth.f.len() && th.h.len() == pth.h.len() && th.p.len() == pth.p.len()
            && (t < 128 ==> th.mem == ctx.mem)))
    } by {
        if leader <= t < leader + 128 {
            let lt = t - leader;
            assert(leader + lt == t && rt0[leader + lt].f.len() == pre.threads[leader + lt].f.len());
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
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                reveal(wg_epi_inv);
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
    lemma_cons_wgmma_wait_cons(ctx, plan, pre, post, g, wg);
    reveal(wg_cta_inv);
    g2
}

/// Isolated `wg_cons_inv` preservation across `WgmmaWaitGroup { max_pending: 0 }`.
proof fn lemma_cons_wgmma_wait_cons(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_prologue_inv(ctx, plan, pre, g), wg_cons_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        cta_state_shapes(pre, ctx.n_threads()), cta_state_shapes(post, ctx.n_threads()),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let cwg0 = wg - 1;
            let leader = 128 * wg;
            let spc = pcs.cons_wgmma_wait_pc as nat;
            let cutoff = pre.next_wgmma_group[wg];
            let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
            let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
            &&& post.barriers == pre.barriers && post.consumer_cursor == pre.consumer_cursor
            &&& post.global_ideal == pre.global_ideal && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& mine.len() == lay.k_steps as nat && mine.len() >= 1
            &&& wg_pending_of(post.pending_wgmmas, wg as nat).len() == 0
            &&& (forall|g2n: nat| g2n != wg as nat ==> #[trigger] wg_pending_of(post.pending_wgmmas, g2n) == wg_pending_of(pre.pending_wgmmas, g2n))
            &&& (forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs())
            &&& (forall|t: int| 0 <= t < ctx.n_threads() && !(leader <= t < leader + 128)
                ==> post.threads[t] == pre.threads[t] && post.ideal_regs[t] == pre.ideal_regs[t])
            &&& (forall|lt: int| 0 <= lt < 128 ==> {
                let th = #[trigger] post.threads[leader + lt];
                let pth = pre.threads[leader + lt];
                &&& pth.pc == spc && th.pc == pcs.cons_arr_empty_pc
                &&& th.r == pth.r && th.rd == pth.rd && th.p == pth.p && th.h == pth.h && th.f.len() == pth.f.len()
            })
            &&& (forall|lt: int, id: int| 0 <= lt < 128 && 0 <= id < pre.threads[leader + lt].f.len()
                ==> (#[trigger] post.threads[leader + lt].f[id]) == (if d_id_set.contains(id as u32) { Some(mine.last().result_words[lt][id as u32]) } else { pre.threads[leader + lt].f[id] }))
            &&& (forall|lt: int, id: u32| 0 <= lt < 128
                ==> #[trigger] post.ideal_regs[leader + lt].get(id) == (if d_id_set.contains(id) { Some(mine.last().result_ideals[lt][id]) } else { pre.ideal_regs[leader + lt].get(id) }))
            &&& (forall|u: int, mb: int| 0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb] >= pre.tma_acquired[u][mb])
            &&& (forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg as nat
                ==> pre.pending_wgmmas[pi].d_reg_ids == d_id_set)
            &&& cutoff == pre.next_wgmma_group[wg]
        }),
    ensures
        wg_cons_inv(ctx, plan, post, WgGhost {
            wgmma_k: g.wgmma_k.update(wg - 1, 0nat),
            wgmma_committed: g.wgmma_committed.update(wg - 1, false),
            ..g
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_wgmma_wait_pc as nat;
    let mine = wg_pending_of(pre.pending_wgmmas, wg as nat);
    let d_id_set = regf32_seq_set(pcs.cons_acc_regs@);
    assert(plan.sym_at@[pcs.cons_arr_empty_pc as int] == plan.sym_at@[spc as int]
        && (forall|a: int| 0 <= a < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[a]).id < ctx.p.reg_f_count)) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())) by {
        reveal(wg_cons_inv);
    }
    let g2 = WgGhost {
        wgmma_k: g.wgmma_k.update(cwg0, 0nat),
        wgmma_committed: g.wgmma_committed.update(cwg0, false),
        ..g
    };
    let iter0 = g.cons_iter[128 * cwg0];
    assert forall|cwg: int| #![trigger g2.wgmma_k[cwg]] 0 <= cwg < lay.cons_wgs as int implies
        wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
        let wg2 = (1 + cwg) as nat;
        reveal(wg_pending_of);
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(post.pending_wgmmas, wg2));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2) =~= pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2));
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
        } else {
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
            assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2).len() == 0);
            assert(post.threads[leader + 0].pc == pcs.cons_arr_empty_pc && post.threads[128 * (1 + cwg0)].pc == pcs.cons_arr_empty_pc);
            assert forall|lt: int| 0 <= lt < 128 implies
                #[trigger] wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg0 + lt) == wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg0)
                && post.threads[128 * (1 + cwg0) + lt].pc == pcs.cons_arr_empty_pc by {
                assert(128 * (1 + cwg0) + lt == leader + lt);
                assert(post.threads[leader + lt].pc == pcs.cons_arr_empty_pc && post.threads[leader + 0].pc == pcs.cons_arr_empty_pc);
                assert(g2.cons_iter[128 * cwg0 + lt] == iter0 && g2.cons_iter[128 * cwg0] == iter0);
            }
        }
    }
    assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
        wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
        let cwg = ct / 128;
        let wg2 = (1 + cwg) as nat;
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
        reveal(wg_cons_inv);
        reveal(wg_pending_of);
        let _ = pre.threads[128 + ct];
        assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(post.pending_wgmmas, wg2));
        assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
        if cwg != cwg0 {
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                wgmma_latest_pending(post.pending_wgmmas, wg2 as int, reg.id) == wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id)
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg2
                    implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() && (#[trigger] post.pending_wgmmas[pi]).warpgroup == wg2
                    implies post.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(post.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg2 as int, reg.id);
            }
        } else {
            let lt = ct % 128;
            assert(128 + ct == leader + lt);
            reveal(WgSymFile::matches_thread);
            reveal(expected_branch_hist);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), g.cons_iter[ct] % (lay.stages as nat));
            assert(tma_has_acquired(post.tma_acquired[leader + lt], fm, g.cons_iter[ct] / (lay.stages as nat)));
            assert(wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct)) by {
                assert(iter0 * (lay.k_steps as nat) + (lay.k_steps as nat) == (iter0 + 1) * (lay.k_steps as nat)) by (nonlinear_arith);
            }
            lemma_wg_filter_empty_implies_none(post.pending_wgmmas, wg as nat);
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv = IdealValues { regs: post.ideal_regs[128 + ct], words: post.global_ideal };
                &&& wgmma_latest_pending(post.pending_wgmmas, wg, reg.id) is None
                &&& post.threads[128 + ct].f[reg.id as int] == Some(g2.acc_words[ct][a])
                &&& post.ideal_regs[128 + ct].dom().contains(reg.id)
                &&& ideal_reg(post.threads[128 + ct], iv, reg) == Some(mine.last().result_ideals[lt][reg.id])
                &&& mine.last().result_words[lt][reg.id] == g2.acc_words[ct][a]
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert((reg.id as int) < pre.threads[128 + ct].f.len()) by {
                    reveal(wg_prologue_inv);
                    let _ = pre.threads[128 + ct];
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg, reg.id);
                assert(wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) == Some(mine.last()));
                assert(post.threads[leader + lt].f[reg.id as int] == Some(mine.last().result_words[lt][reg.id]));
                assert(post.ideal_regs[leader + lt].get(reg.id) == Some(mine.last().result_ideals[lt][reg.id]));
            }
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

/// Filtering `pending_wgmmas` preserves `1 <= pw.warpgroup < n_wgs`.
proof fn lemma_filter_subset_prop(
    s: Seq<PendingWgmma>,
    pred: spec_fn(PendingWgmma) -> bool,
    n_wgs: nat,
)
    requires
        forall|i: int| 0 <= i < s.len() ==> 1 <= (#[trigger] s[i]).warpgroup < n_wgs,
    ensures
        forall|i: int| 0 <= i < s.filter(pred).len() ==> 1 <= (#[trigger] s.filter(pred)[i]).warpgroup < n_wgs,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let prev = s.drop_last();
        assert forall|i: int| 0 <= i < prev.len() implies 1 <= (#[trigger] prev[i]).warpgroup < n_wgs by {
            assert(prev[i] == s[i]);
        }
        lemma_filter_subset_prop(prev, pred, n_wgs);
        assert(s.last() == s[s.len() - 1]);
    }
}

/// Filtering `pending_wgmmas` preserves `pending_wgmmas_words_bounded`.
proof fn lemma_filter_words_bounded(s: Seq<PendingWgmma>, pred: spec_fn(PendingWgmma) -> bool)
    requires pending_wgmmas_words_bounded(s),
    ensures pending_wgmmas_words_bounded(s.filter(pred)),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let prev = s.drop_last();
        assert(pending_wgmmas_words_bounded(prev)) by {
            assert forall|i: int, lt: int, id: u32|
                #![trigger prev[i].result_words[lt][id]]
                #![trigger prev[i].result_words[lt].dom().contains(id)]
                0 <= i < prev.len() && 0 <= lt < prev[i].result_words.len()
                && prev[i].result_words[lt].dom().contains(id)
                implies 0 <= prev[i].result_words[lt][id] < 4294967296 by {
                assert(prev[i] == s[i] && s[i].result_words[lt].dom().contains(id));
            }
        }
        lemma_filter_words_bounded(prev, pred);
        assert(s.last() == s[s.len() - 1]);
    }
}

} // verus!
