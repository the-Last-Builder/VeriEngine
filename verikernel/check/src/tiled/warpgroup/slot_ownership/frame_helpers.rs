//! Shared clause-preservation frame lemmas (`wg_slots_inv`, `wg_cons_inv`, `wg_epi_inv`)
//! reused across `slot_ownership` and `producer_frame` (`<= 6` args/fn).
pub use super::frame_cons::lemma_wg_cons_frame_unchanged;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::tma_helpers::*;
use crate::tiled::pipeline::ring_layout::slot_laps_done;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::global_effects::valid_event_data;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::readable_buffer;
use verimath_model::opspec::tensor::Shape;
use vstd::prelude::*;

verus! {

/// Frame `wg_slots_inv` when slot phases, `pending_loads`, barriers, and SMEM are unchanged.
pub proof fn lemma_wg_slots_frame_unchanged(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_slots_inv(ctx, plan, pre, g),
        g2.bar_done == g.bar_done,
        g2.slots == g.slots,
        post.pending_loads == pre.pending_loads,
        post.barriers == pre.barriers,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync
            && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        g2.bar_done ==> {
            let lay = plan.layout;
            let pcs = plan.pcs;
            &&& wg_prod_issued_k(pcs, g2, post, 0) == wg_prod_issued_k(pcs, g, pre, 0)
            &&& (forall|ct: int|
                #![trigger wg_cons_done_k(pcs, g2, post, ct)]
                0 <= ct < lay.cons_threads() ==> wg_cons_done_k(pcs, g2, post, ct)
                    == wg_cons_done_k(pcs, g, pre, ct))
            &&& (forall|r: int|
                128 <= r < ctx.n_threads() ==> (#[trigger] post.vclock[r])[r] >= pre.vclock[r][r])
            &&& (forall|si: int|
                0 <= si < lay.stages as int ==> match #[trigger] g2.slots[si] {
                    SlotPhase::Filling { tx_funded: false, .. } => g2.prod_iter[0] == g.prod_iter[0]
                        && post.threads[0].pc == pre.threads[0].pc,
                    _ => true,
                })
        },
    ensures
        wg_slots_inv(ctx, plan, post, g2),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_slots_inv);
    lemma_wg_tiles_frame_smem_eq(ctx, plan, pre, post);
    if g2.bar_done {
        let lay = plan.layout;
        let pcs = plan.pcs;
        let stgs = lay.stages as nat;
        let cth = lay.cons_threads();
        assert forall|si: nat| si < stgs implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            match g2.slots[si as int] {
                SlotPhase::Empty { epoch } => forall|ct: int|
                    0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g2, post, ct), stgs, si)
                        == epoch,
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                    let fb = post.barriers[fm];
                    &&& (!tx_funded ==> g2.prod_iter[0] == g.prod_iter[0] && post.threads[0].pc
                        == pre.threads[0].pc && fb.observed && fb.pending == 1)
                    &&& (!tx_funded && (!a_issued || a_done) && (!b_issued || b_done) ==> {
                        let ra: int = if !a_issued { lay.a_bytes as int } else { 0 };
                        let rb: int = if !b_issued { lay.b_bytes as int } else { 0 };
                        fb.debt == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
                    })
                    &&& (!tx_funded && a_issued && !a_done && (!b_issued || b_done) ==> forall|
                        ia: int,
                    |
                        0 <= ia < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ia]).smem_addr == sa ==> {
                            let ra = post.pending_loads[ia].remaining_bytes as int;
                            let rb: int = if !b_issued { lay.b_bytes as int } else { 0 };
                            fb.debt == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
                        })
                    &&& (!tx_funded && (!a_issued || a_done) && b_issued && !b_done ==> forall|
                        ib: int,
                    |
                        0 <= ib < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ib]).smem_addr == sb ==> {
                            let ra: int = if !a_issued { lay.a_bytes as int } else { 0 };
                            let rb = post.pending_loads[ib].remaining_bytes as int;
                            fb.debt == -(((lay.a_bytes as int) - ra) + ((lay.b_bytes as int) - rb))
                        })
                    &&& (forall|ct: int|
                        0 <= ct < cth ==> slot_laps_done(
                            wg_cons_done_k(pcs, g2, post, ct),
                            stgs,
                            si,
                        ) == epoch)
                    &&& (forall|a: int|
                        sa <= a < sa + (lay.a_bytes as int)
                            && #[trigger] post.smem_tma_sync.dom().contains(a) && !a_done ==> (
                        epoch > 0 && post.smem_tma_sync[a].0 == fm
                            && post.smem_tma_sync[a].1 < epoch))
                    &&& (forall|a: int|
                        sb <= a < sb + (lay.b_bytes as int)
                            && #[trigger] post.smem_tma_sync.dom().contains(a) && !b_done ==> (
                        epoch > 0 && post.smem_tma_sync[a].0 == fm
                            && post.smem_tma_sync[a].1 < epoch))
                },
                SlotPhase::Readable { epoch, arrived } => forall|ct: int|
                    0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g2, post, ct), stgs, si)
                        == if (#[trigger] arrived[ct]) {
                        epoch + 1
                    } else {
                        epoch
                    },
            }
        } by {
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            assert(g2.slots[si as int] == g.slots[si as int]);
            match g2.slots[si as int] {
                SlotPhase::Empty { .. } => {
                    assert forall|ct: int| 0 <= ct < cth implies wg_cons_done_k(pcs, g, pre, ct)
                        == wg_cons_done_k(pcs, g2, post, ct) by {};
                },
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                    assert forall|ct: int| 0 <= ct < cth implies wg_cons_done_k(pcs, g, pre, ct)
                        == wg_cons_done_k(pcs, g2, post, ct) by {};
                    if !tx_funded {
                        let ia0 = if a_issued && !a_done {
                            choose|ia: int|
                                0 <= ia < pre.pending_loads.len() && (
                                #[trigger] pre.pending_loads[ia]).smem_addr == sa
                        } else {
                            0int
                        };
                        let ib0 = if b_issued && !b_done {
                            choose|ib: int|
                                0 <= ib < pre.pending_loads.len() && (
                                #[trigger] pre.pending_loads[ib]).smem_addr == sb
                        } else {
                            0int
                        };
                        let _ = (pre.pending_loads[ia0], pre.pending_loads[ib0]);
                        assert forall|ia: int|
                            0 <= ia < post.pending_loads.len() && (
                            #[trigger] post.pending_loads[ia]).smem_addr == sa && a_issued
                                && !a_done && (!b_issued || b_done) implies post.barriers[fm].debt
                            == -(((lay.a_bytes as int) - (
                            post.pending_loads[ia].remaining_bytes as int)) + ((lay.b_bytes as int)
                            - (if !b_issued { lay.b_bytes as int } else { 0 }))) by {
                            let _ = (pre.pending_loads[ia], pre.pending_loads[ib0]);
                        };
                        assert forall|ib: int|
                            0 <= ib < post.pending_loads.len() && (
                            #[trigger] post.pending_loads[ib]).smem_addr == sb && (!a_issued
                                || a_done) && b_issued && !b_done implies post.barriers[fm].debt
                            == -(((lay.a_bytes as int) - (if !a_issued {
                                lay.a_bytes as int
                            } else {
                                0
                            })) + ((lay.b_bytes as int) - (
                            post.pending_loads[ib].remaining_bytes as int))) by {
                            let _ = (pre.pending_loads[ia0], pre.pending_loads[ib]);
                        };
                    }
                    assert forall|a: int|
                        sa <= a < sa + (lay.a_bytes as int)
                            && #[trigger] post.smem_tma_sync.dom().contains(a) && !a_done implies (
                        epoch > 0 && post.smem_tma_sync[a].0 == fm
                            && post.smem_tma_sync[a].1 < epoch) by {
                        let _ = pre.smem_last_reads.dom().contains(a);
                    };
                    assert forall|a: int|
                        sb <= a < sb + (lay.b_bytes as int)
                            && #[trigger] post.smem_tma_sync.dom().contains(a) && !b_done implies (
                        epoch > 0 && post.smem_tma_sync[a].0 == fm
                            && post.smem_tma_sync[a].1 < epoch) by {
                        let _ = pre.smem_last_reads.dom().contains(a);
                    };
                },
                SlotPhase::Readable { arrived, .. } => {
                    assert forall|ct: int| 0 <= ct < cth implies {
                        let _ = #[trigger] arrived[ct];
                        wg_cons_done_k(pcs, g, pre, ct) == wg_cons_done_k(pcs, g2, post, ct)
                    } by {};
                },
            }
        };
    }
}

/// Isolated `GlobalStore` case of `lemma_wg_epi_frame_unchanged`.
proof fn lemma_wg_epi_frame_global(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is GlobalStore,
        wg_epi_inv(ctx, plan, pre, g),
        g2.bar_done == g.bar_done && g2.epi == g.epi,
        post.pending_stores == pre.pending_stores && post.global_ideal == pre.global_ideal,
        post.smem_last_write == pre.smem_last_write
            && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        forall|t: int| 1 <= t < ctx.n_threads() ==> (#[trigger] post.events[t]) == pre.events[t],
        forall|i: int|
            0 <= i < post.events[0].len() ==> {
                let e = #[trigger] post.events[0][i];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != plan.layout.out_buf && readable_buffer(&ctx.s, rb as int)
                        && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
            },
        g2.bar_done ==> forall|ct: int|
            0 <= ct < plan.layout.cons_threads() ==> (#[trigger] post.threads[128 + ct]).pc
                == pre.threads[128 + ct].pc,
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    hide(crate::tiled::contraction_eval::contraction_exact_cut);
    hide(wg_out_bytes_ok);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_epi_inv);
    assert forall|ct: int| 0 <= ct < plan.layout.cons_threads() implies {
        let _ = #[trigger] g2.epi.stores_done[ct];
        post.events[128 + ct] == pre.events[128 + ct] && (g2.bar_done ==> post.threads[128 + ct].pc
            == pre.threads[128 + ct].pc)
    } by {
        let _ = g.epi.stores_done[ct];
    };
}

/// Isolated `TmaStoreS2g` case of `lemma_wg_epi_frame_unchanged`.
proof fn lemma_wg_epi_frame_s2g(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
        wg_epi_inv(ctx, plan, pre, g),
        g2.bar_done == g.bar_done && g2.epi == g.epi,
        post.pending_stores == pre.pending_stores && post.global_ideal == pre.global_ideal,
        post.next_bulk_group == pre.next_bulk_group,
        forall|t: int| 1 <= t < ctx.n_threads() ==> (#[trigger] post.events[t]) == pre.events[t],
        forall|i: int|
            0 <= i < post.events[0].len() ==> {
                let e = #[trigger] post.events[0][i];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != plan.layout.out_buf && readable_buffer(&ctx.s, rb as int)
                        && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
            },
        ({
            let eb = region_base_addr(&ctx.l, ctx.place(), plan.epilogue->TmaStoreS2g_epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                + (plan.epilogue->TmaStoreS2g_epi_off as int);
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            g2.bar_done ==> {
                &&& post.barriers[eb] == pre.barriers[eb]
                &&& post.barrier_phase_vclock.get((eb, 0nat)) == pre.barrier_phase_vclock.get(
                    (eb, 0nat),
                )
                &&& (forall|u: int|
                    0 <= u < ctx.n_threads() ==> post.vclock[128][u] == pre.vclock[128][u])
                &&& (forall|t: int|
                    128 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == pre.threads[t]
                        && post.packed_regs[t] == pre.packed_regs[t]
                        && post.consumer_cursor[t] == pre.consumer_cursor[t]
                        && post.vclock[t] == pre.vclock[t])
                &&& (forall|a: int|
                    #[trigger] post.smem_last_write.dom().contains(a)
                        ==> pre.smem_last_write.dom().contains(a))
                &&& (forall|a: int|
                    eaddr <= a < eaddr + (epi_bytes as int) ==> {
                        &&& post.smem.get(a) == pre.smem.get(a)
                        &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                        &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                        &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                        &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                        &&& post.smem_unpublished_generic.get(a)
                            == pre.smem_unpublished_generic.get(a)
                    })
            }
        }),
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    hide(tma_swizzle_addr);
    hide(crate::tiled::contraction_eval::contraction_exact_cut);
    hide(wg_out_bytes_ok);
    hide(wg_passed_wait);
    hide(wg_count_false);
    hide(wg_cell_coord);
    hide(wg_cursor_val);
    hide(wg_wait_pred);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_epi_inv);
    reveal(spec_smem_write_observed);
    let lay = plan.layout;
    if g2.bar_done {
        let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
        let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
        let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
        let eb = region_base_addr(&ctx.l, ctx.place(), plan.epilogue->TmaStoreS2g_epi_bar_region)->Some_0;
        let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0
            + (epi_off as int);
        assert(post.barriers[eb] == pre.barriers[eb]);
        assert(post.barrier_phase_vclock.dom().contains((eb, 0nat))
            == pre.barrier_phase_vclock.dom().contains((eb, 0nat)));
        if post.barrier_phase_vclock.dom().contains((eb, 0nat)) {
            assert(post.barrier_phase_vclock[(eb, 0nat)] == pre.barrier_phase_vclock[(eb, 0nat)]);
        }
        assert forall|w: int| 128 <= w < ctx.n_threads() implies (#[trigger] post.vclock[w])
            == pre.vclock[w] by {
            let _ = post.threads[w];
        };
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies {
            &&& !#[trigger] post.smem_tma_sync.dom().contains(a)
            &&& !post.smem_last_reads.dom().contains(a)
            &&& (post.smem_last_write.dom().contains(a) ==> {
                let (w, clk) = post.smem_last_write[a];
                128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int]
                    && (g2.epi.epi_arrived[(w as int) - 128]
                    ==> post.barrier_phase_vclock.dom().contains((
                        region_base_addr(
                            &ctx.l,
                            ctx.place(),
                            plan.epilogue->TmaStoreS2g_epi_bar_region,
                        )->Some_0,
                        0nat,
                    )) && clk <= post.barrier_phase_vclock[(
                        region_base_addr(
                            &ctx.l,
                            ctx.place(),
                            plan.epilogue->TmaStoreS2g_epi_bar_region,
                        )->Some_0,
                        0nat,
                    )][w as int])
            })
            &&& (post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a];
                128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                    && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                    post,
                    o as int,
                    a,
                )
            })
        } by {
            let _ = post.smem.get(a);
            assert(post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a));
            let _ = pre.smem_tma_sync.dom().contains(a);
            if post.smem_unpublished_generic.dom().contains(a) {
                let o = post.smem_unpublished_generic[a];
                assert(pre.smem_unpublished_generic.dom().contains(a)
                    && pre.smem_unpublished_generic[a] == o);
                assert(post.smem_last_write.dom().contains(a)
                    && post.smem_last_write[a] == pre.smem_last_write[a]);
                assert(post.vclock[o as int] == pre.vclock[o as int]);
                assert(spec_smem_write_observed(pre, o as int, a));
                assert(spec_smem_write_observed(post, o as int, a));
            }
        };
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a];
            128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                post,
                o as int,
                a,
            )
        } by {
            let _ = post.smem_tma_sync.dom().contains(a);
        };
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_last_reads.dom().contains(a) implies false by {
            let _ = post.smem_tma_sync.dom().contains(a);
        };
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, clk) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int]
                && (g2.epi.epi_arrived[(w as int) - 128]
                ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
                    <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            let _ = post.smem_tma_sync.dom().contains(a);
        };
        assert(post.threads[128] == pre.threads[128]);
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies (
        #[trigger] post.threads[128 + ct]) == pre.threads[128 + ct]
            && post.packed_regs[128 + ct] == pre.packed_regs[128 + ct]
            && post.consumer_cursor[128 + ct] == pre.consumer_cursor[128 + ct] by {
            let _ = post.threads[128 + ct];
        };
        assert forall|cw: int, lane: int|
            0 <= cw < 4 * (lay.cons_wgs as int) && 0 <= lane < 32 implies (
        #[trigger] post.threads[128 + 32 * cw + lane]) == pre.threads[128 + 32 * cw + lane] by {
            assert(128 <= 128 + 32 * cw + lane < ctx.n_threads()) by (nonlinear_arith)
                requires
                    0 <= cw < 4 * (lay.cons_wgs as int),
                    0 <= lane < 32,
                    ctx.n_threads() == (1 + lay.cons_wgs as nat) * 128,
            ;
            let _ = post.threads[128 + 32 * cw + lane];
        };
        assert forall|r_loc: int, c_loc: int|
            0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
            let phys = #[trigger] tma_swizzle_addr(
                eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                epi_swizzle,
            );
            if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                &&& post.smem[phys] == pre.smem[phys]
                &&& post.smem[phys + 1] == pre.smem[phys + 1]
                &&& smem_ideal_typed(verimath_model::opspec::Storage::Bf16, post.smem_ideal, phys)
                    == smem_ideal_typed(verimath_model::opspec::Storage::Bf16, pre.smem_ideal, phys)
            } else {
                !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(
                    phys + 1,
                )
            }
        } by {
            let phys = tma_swizzle_addr(
                eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                epi_swizzle,
            );
            if (c_loc / 16) < g.epi.warps_done[r_loc / 16] {
                assert(eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int));
                assert(post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1)
                    == pre.smem.get(phys + 1) && post.smem_ideal.get(phys)
                    == pre.smem_ideal.get(phys));
            } else {
                assert(!pre.smem_last_write.dom().contains(phys)
                    && !pre.smem_last_write.dom().contains(phys + 1));
            }
        };
    }
}

/// Frame `wg_epi_inv` when epilogue state, consumer threads, and epilogue SMEM/barriers are preserved.
pub proof fn lemma_wg_epi_frame_unchanged(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_epi_inv(ctx, plan, pre, g),
        g2.bar_done == g.bar_done && g2.epi == g.epi,
        post.pending_stores == pre.pending_stores && post.global_ideal == pre.global_ideal,
        post.next_bulk_group == pre.next_bulk_group,
        forall|t: int| 1 <= t < ctx.n_threads() ==> (#[trigger] post.events[t]) == pre.events[t],
        forall|i: int|
            0 <= i < post.events[0].len() ==> {
                let e = #[trigger] post.events[0][i];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != plan.layout.out_buf && readable_buffer(&ctx.s, rb as int)
                        && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
            },
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => {
                &&& post.smem_last_write == pre.smem_last_write
                &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
                &&& (g2.bar_done ==> forall|ct: int|
                    0 <= ct < plan.layout.cons_threads() ==> (#[trigger] post.threads[128 + ct]).pc
                        == pre.threads[128 + ct].pc)
            },
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, .. } => {
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                let eaddr = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                    + (epi_off as int);
                g2.bar_done ==> {
                    &&& post.barriers[eb] == pre.barriers[eb]
                    &&& post.barrier_phase_vclock.get((eb, 0nat)) == pre.barrier_phase_vclock.get(
                        (eb, 0nat),
                    )
                    &&& (forall|u: int|
                        0 <= u < ctx.n_threads() ==> post.vclock[128][u] == pre.vclock[128][u])
                    &&& (forall|t: int|
                        128 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t])
                            == pre.threads[t] && post.packed_regs[t] == pre.packed_regs[t]
                            && post.consumer_cursor[t] == pre.consumer_cursor[t]
                            && post.vclock[t] == pre.vclock[t])
                    &&& (forall|a: int|
                        #[trigger] post.smem_last_write.dom().contains(a)
                            ==> pre.smem_last_write.dom().contains(a))
                    &&& (forall|a: int|
                        eaddr <= a < eaddr + (epi_bytes as int) ==> {
                            &&& post.smem.get(a) == pre.smem.get(a)
                            &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                            &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                            &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                            &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                            &&& post.smem_unpublished_generic.get(a)
                                == pre.smem_unpublished_generic.get(a)
                        })
                }
            },
        },
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => lemma_wg_epi_frame_global(ctx, plan, pre, post, g, g2),
        WgEpiloguePlan::TmaStoreS2g { .. } => lemma_wg_epi_frame_s2g(ctx, plan, pre, post, g, g2),
    }
}

} // verus!
