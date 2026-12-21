//! Isolated `wg_epi_inv` framing lemmas for post-`BarSync` consumer loop steps
//! and epilogue entry/exit `Label` boundaries (`cons_exit_label_pc` / `done_label_pc`).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
pub use super::cons_epi_intro::*;
use super::cons_helpers::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::global_effects::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Shared `wg_epi_inv` preservation for `TmaStoreS2g` when events/SMEM/epi_bar are untouched.
proof fn lemma_cons_frame_epi_tma_only(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_epi_inv(ctx, plan, pre, g),
        plan.epilogue is TmaStoreS2g,
        plan.layout.cons_wgs >= 1 && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        g.bar_done && g2.bar_done && g2.epi == g.epi,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.smem_tma_sync == pre.smem_tma_sync,
        match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g {
                epi_off,
                epi_bytes,
                epi_bar_region,
                stmatrix_sites,
                fence_pc,
                arr_pc,
                wait_pc,
                wait_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                ..
            } => {
                let eaddr = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                    + (epi_off as int);
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                &&& (post.smem_last_reads == pre.smem_last_reads || forall|a: int|
                    eaddr <= a < eaddr + (epi_bytes as int)
                        ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                &&& post.barriers[eb] == pre.barriers[eb]
                &&& post.barrier_phase_vclock.get((eb, 0nat)) == pre.barrier_phase_vclock.get(
                    (eb, 0nat),
                )
                &&& (forall|u: int, r: int|
                    0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                        >= pre.vclock[u][r])
                &&& (forall|ct: int|
                    0 <= ct < plan.layout.cons_threads() ==> {
                        let pre_th = pre.threads[128 + ct];
                        let post_th = #[trigger] post.threads[128 + ct];
                        &&& post.consumer_cursor[128 + ct].get(eb) == pre.consumer_cursor[128
                            + ct].get(eb)
                        &&& (post_th == pre_th && post.packed_regs[128 + ct] == pre.packed_regs[128
                            + ct] || ({
                            &&& (post_th.pc > fence_pc <==> pre_th.pc > fence_pc)
                            &&& (post_th.pc > arr_pc <==> pre_th.pc > arr_pc)
                            &&& (ct > 0 ==> !(s2g_pc <= post_th.pc <= bulk_wait_pc))
                            &&& (ct == 0 ==> (post_th.pc > s2g_pc <==> pre_th.pc > s2g_pc) && (
                            post_th.pc > commit_pc <==> pre_th.pc > commit_pc) && (post_th.pc
                                > bulk_wait_pc <==> pre_th.pc > bulk_wait_pc))
                            &&& post_th.pc != wait_bra_pc
                            &&& wg_passed_wait(
                                ctx.lines(),
                                wait_pc,
                                wait_bra_pc,
                                plan.pcs.ret_pc,
                                post_th,
                            ) == wg_passed_wait(
                                ctx.lines(),
                                wait_pc,
                                wait_bra_pc,
                                plan.pcs.ret_pc,
                                pre_th,
                            )
                            &&& (forall|ch: int|
                                0 <= ch < stmatrix_sites@.len() ==> (post_th.pc > (
                                #[trigger] stmatrix_sites@[ch]).pc <==> pre_th.pc
                                    > stmatrix_sites@[ch].pc))
                            &&& (plan.pcs.cons_exit_label_pc < post_th.pc && post_th.pc
                                < plan.pcs.done_label_pc ==> ((post_th.pc as int)
                                < plan.sym_at@.len() && forall|rid: int|
                                0 <= rid < plan.sym_at@[post_th.pc as int].r.len() ==> !(
                                #[trigger] plan.sym_at@[post_th.pc as int].r[rid] is PackedBf16)))
                        }))
                    })
            },
            _ => false,
        },
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let cth = lay.cons_threads();
    let n = ctx.n_threads();
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => {
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            reveal(wg_epi_inv);
            assert(0int < cth && 128 + 0int == 128 && post.threads[128 + 0int]
                == post.threads[128]);
            assert(post.threads[128].pc > s2g_pc <==> pre.threads[128].pc > s2g_pc);
            assert(post.threads[128].pc > commit_pc <==> pre.threads[128].pc > commit_pc);
            assert(post.threads[128].pc > bulk_wait_pc <==> pre.threads[128].pc > bulk_wait_pc);
            assert(wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                post.threads[128],
            ) == wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                pre.threads[128],
            ));
            if pre.barrier_phase_vclock.dom().contains((eb, 0nat)) {
                assert(post.barrier_phase_vclock.dom().contains((eb, 0nat))
                    && post.barrier_phase_vclock[(eb, 0nat)] == pre.barrier_phase_vclock[(
                    eb,
                    0nat,
                )]);
            }
            if wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                post.threads[128],
            ) {
                assert forall|u: int| 0 <= u < n implies post.vclock[128][u]
                    >= post.barrier_phase_vclock[(eb, 0nat)][u] by {
                    assert(post.vclock[128][u] >= pre.vclock[128][u]);
                }
            }
            assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies {
                let wd = #[trigger] g2.epi.warps_done[cw];
                &&& wd <= stmatrix_sites@.len()
                &&& (forall|lane: int, ch: int|
                    0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() ==> (ch < wd <==> (
                    #[trigger] post.threads[128 + 32 * cw + lane]).pc > (
                    #[trigger] stmatrix_sites@[ch]).pc))
            } by {
                assert forall|lane: int, ch: int|
                    0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() implies (ch
                    < g2.epi.warps_done[cw] <==> (#[trigger] post.threads[128 + 32 * cw + lane]).pc
                    > (#[trigger] stmatrix_sites@[ch]).pc) by {
                    let ct = 32 * cw + lane;
                    assert(0 <= ct < cth && 128 + ct == 128 + 32 * cw + lane);
                    assert(post.threads[128 + ct].pc > stmatrix_sites@[ch].pc <==> pre.threads[128
                        + ct].pc > stmatrix_sites@[ch].pc);
                }
            }
            assert forall|ct: int|
                #![trigger post.threads[128 + ct]]
                0 <= ct < cth implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by {
                assert(post.threads[128 + ct].pc > fence_pc <==> pre.threads[128 + ct].pc
                    > fence_pc);
                assert(post.consumer_cursor[128 + ct].get(eb) == pre.consumer_cursor[128 + ct].get(
                    eb,
                ));
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (
                epi_bytes as int) implies !#[trigger] post.smem_tma_sync.dom().contains(a) by {}
            assert forall|a: int|
                eaddr <= a < eaddr + (
                epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                assert(!pre.smem_tma_sync.dom().contains(a));
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (epi_bytes as int)
                    && #[trigger] post.smem_last_write.dom().contains(a) implies {
                let (w, clk) = post.smem_last_write[a];
                128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (
                g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
                    (eb, 0nat),
                ) && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
            } by {
                assert(!pre.smem_tma_sync.dom().contains(a));
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (epi_bytes as int)
                    && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
                let o = post.smem_unpublished_generic[a];
                128 <= (o as int) < n && !g2.epi.fenced[(o as int) - 128]
                    && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                    post,
                    o as int,
                    a,
                )
            } by {
                reveal(spec_smem_write_observed);
                assert(!pre.smem_tma_sync.dom().contains(a));
                let o = pre.smem_unpublished_generic[a];
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
            }
            if g2.epi.s2g_issued && !g2.epi.s2g_retired && g2.epi.s2g_read_done {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.pending_stores[0].snapshot_bytes[k]]
                    #![trigger post.pending_stores[0].snapshot_ideals[k]]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = (
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                    );
                    &&& wg_out_bytes_ok(
                        ctx,
                        plan,
                        row,
                        col,
                        post.pending_stores[0].snapshot_bytes[k],
                    )
                    &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    )
                } by {
                    assert(wg_keep_bytes(pre.pending_stores[0].snapshot_bytes[k])) by {
                        reveal(wg_keep_bytes);
                    }
                }
            }
            if g2.epi.s2g_retired {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.events[128][k]]
                    #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = (
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                    );
                    let addr = cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.ctx0(),
                        lay.out_buf,
                        seq![row, col],
                    );
                    let ev = post.events[128][k];
                    &&& ev.is_write && ev.addr == addr && ev.width == 2
                    &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                    &&& post.global_ideal.get(addr) == Some(
                        contraction_exact_cut(
                            &ctx.inp,
                            lay.lhs_buf as int,
                            lay.rhs_buf as int,
                            Seq::empty(),
                            row,
                            col,
                            lay.k_val as nat,
                        ),
                    )
                } by {
                    assert(wg_keep_bytes(pre.events[128][k].bytes)) by {
                        reveal(wg_keep_bytes);
                    }
                }
            }
            lemma_wg_epi_tma_intro(ctx, plan, post, g2);
        },
        _ => {},
    }
}

/// Any post-BarSync consumer loop step (`pc <= cons_exit_label_pc` before & after,
/// untouched events/global_ideal/pending_stores/epi_bar/epilogue SMEM/`g.epi`) preserves `wg_epi_inv`.
pub proof fn lemma_cons_frame_epi_loop(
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
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        g.bar_done && g2.bar_done && g2.epi == g.epi,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.smem_tma_sync == pre.smem_tma_sync,
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => true,
            WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, epi_bar_region, .. } => {
                let eaddr = region_base_addr(&ctx.l, ctx.place(), plan.layout.arena_region)->Some_0
                    + (epi_off as int);
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                &&& (post.smem_last_reads == pre.smem_last_reads || forall|a: int|
                    eaddr <= a < eaddr + (epi_bytes as int)
                        ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                &&& post.barriers[eb] == pre.barriers[eb]
                &&& post.barrier_phase_vclock.get((eb, 0nat)) == pre.barrier_phase_vclock.get(
                    (eb, 0nat),
                )
                &&& (forall|ct: int|
                    0 <= ct < plan.layout.cons_threads() ==> (#[trigger] post.consumer_cursor[128
                        + ct]).get(eb) == pre.consumer_cursor[128 + ct].get(eb))
            },
        },
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
        forall|ct: int|
            0 <= ct < plan.layout.cons_threads() ==> {
                let pre_th = pre.threads[128 + ct];
                let post_th = #[trigger] post.threads[128 + ct];
                post_th == pre_th || (pre_th.pc <= plan.pcs.cons_exit_label_pc && post_th.pc
                    <= plan.pcs.cons_exit_label_pc)
            },
        forall|ct: int|
            0 <= ct < plan.layout.cons_threads() && (#[trigger] pre.threads[128 + ct]).pc
                > plan.pcs.cons_exit_label_pc ==> post.packed_regs[128 + ct] == pre.packed_regs[128
                + ct],
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => {
            reveal(wg_epi_inv);
            assert forall|ct: int| 0 <= ct < plan.layout.cons_threads() implies {
                let sd = #[trigger] g.epi.stores_done[ct];
                forall|k: int|
                    0 <= k < stores@.len() ==> ((post.threads[128 + ct].pc > (
                    #[trigger] stores@[k]).pc) <==> (pre.threads[128 + ct].pc > stores@[k].pc))
            } by {
                assert(post.threads[128 + ct] == pre.threads[128 + ct] || (pre.threads[128 + ct].pc
                    <= plan.pcs.cons_exit_label_pc && post.threads[128 + ct].pc
                    <= plan.pcs.cons_exit_label_pc));
            }
        },
        WgEpiloguePlan::TmaStoreS2g { .. } => {
            lemma_cons_frame_epi_tma_only(ctx, plan, pre, post, g, g2);
        },
    }
}

/// Isolated `wg_epi_inv` preservation for `cons_exit_label_pc` and `done_label_pc` `Label` steps.
pub proof fn lemma_cons_ctrl_epi_boundary(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
)
    requires
        wg_epi_inv(ctx, plan, pre, g),
        plan.pcs.cons_exit_label_pc < plan.pcs.done_label_pc && plan.pcs.done_label_pc + 1
            == plan.pcs.ret_pc,
        plan.layout.cons_wgs >= 1,
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { stores } => forall|k: int|
                0 <= k < stores@.len() ==> plan.pcs.cons_exit_label_pc + 1 <= (
                #[trigger] stores@[k]).pc < plan.pcs.done_label_pc,
            WgEpiloguePlan::TmaStoreS2g {
                stmatrix_sites,
                fence_pc,
                arr_pc,
                wait_pc,
                wait_bra_pc,
                s2g_pc,
                commit_pc,
                bulk_wait_pc,
                ..
            } => {
                &&& (forall|ch: int|
                    0 <= ch < stmatrix_sites@.len() ==> plan.pcs.cons_exit_label_pc + 1 <= (
                    #[trigger] stmatrix_sites@[ch]).pc < fence_pc)
                &&& plan.pcs.cons_exit_label_pc + 1 <= fence_pc < arr_pc < wait_pc < wait_bra_pc
                    < s2g_pc < commit_pc < bulk_wait_pc < plan.pcs.done_label_pc
            },
        },
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        ctx.n_threads() == 128 + plan.layout.cons_threads(),
        g.bar_done && g2.bar_done && g2.epi == g.epi,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_exit_label_pc as nat || pre.threads[t].pc
            == plan.pcs.done_label_pc as nat,
        post.threads.len() == pre.threads.len(),
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.threads[u] == pre.threads[u],
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.vclock == pre.vclock && post.consumer_cursor == pre.consumer_cursor && post.packed_regs
            == pre.packed_regs,
        (plan.pcs.cons_exit_label_pc as int) + 1 < plan.sym_at@.len(),
        pre.threads[t].pc == plan.pcs.cons_exit_label_pc as nat ==> forall|rid: int|
            0 <= rid < plan.sym_at@[plan.pcs.cons_exit_label_pc as int + 1].r.len() ==> !(
            #[trigger] plan.sym_at@[plan.pcs.cons_exit_label_pc as int + 1].r[rid] is PackedBf16),
    ensures
        wg_epi_inv(ctx, plan, post, g2),
{
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => {
            reveal(wg_epi_inv);
            let ct = t - 128;
            assert(pre.threads[128 + ct] == pre.threads[t]);
            assert forall|ct2: int| 0 <= ct2 < plan.layout.cons_threads() implies {
                let sd = #[trigger] g.epi.stores_done[ct2];
                forall|k: int|
                    0 <= k < stores@.len() ==> ((post.threads[128 + ct2].pc > (
                    #[trigger] stores@[k]).pc) <==> k < sd)
            } by {
                assert(0 <= 128 + ct2 < pre.threads.len());
                if ct2 != ct {
                    assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
                } else {
                    assert(128 + ct == t);
                    assert forall|k: int| 0 <= k < stores@.len() implies ((post.threads[t].pc > (
                    #[trigger] stores@[k]).pc) <==> (pre.threads[t].pc > stores@[k].pc)) by {
                        assert(plan.pcs.cons_exit_label_pc + 1 <= stores@[k].pc
                            < plan.pcs.done_label_pc);
                    }
                }
            }
        },
        WgEpiloguePlan::TmaStoreS2g { .. } => {
            lemma_cons_frame_epi_tma_only(ctx, plan, pre, post, g, g2);
        },
    }
}

} // verus!
