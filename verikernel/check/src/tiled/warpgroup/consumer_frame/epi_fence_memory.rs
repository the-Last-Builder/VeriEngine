//! Shared-memory and vector-clock effects of the epilogue fence.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::matrix_inputs::*;
use super::mbar_model::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(80)]
proof fn lemma_fence_cells(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { fence_pc, .. } && pre.threads[t].pc
            == fence_pc as nat,
        cta_state_shapes(post, ctx.n_threads()),
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u],
        plan.sym_at@[post.threads[t].pc as int] == plan.sym_at@[pre.threads[t].pc as int],
        post.packed_regs == pre.packed_regs,
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == spec_fence_next_last_write(pre, t, post.vclock[t][t]),
        post.smem_unpublished_generic == spec_fence_next_unpub(pre, t),
        post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.barriers == pre.barriers,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.consumer_cursor == pre.consumer_cursor,
        post.events == pre.events,
        post.global_ideal == pre.global_ideal,
        post.pending_stores == pre.pending_stores,
        post.next_bulk_group == pre.next_bulk_group,
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        ({
            let g2 = WgGhost {
                epi: EpiGhost { fenced: g.epi.fenced.update(t - 128, true), ..g.epi },
                ..g
            };
            let lay = plan.layout;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            &&& (forall|r_loc: int, c_loc: int|
                #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
                0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                    let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
                    let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
                    let phys = tma_swizzle_addr(
                        eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2,
                        epi_swizzle,
                    );
                    let exact_c = contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    );
                    if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                        &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                        &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                        &&& wg_out_bytes_ok(
                            ctx,
                            plan,
                            row,
                            col,
                            seq![post.smem[phys], post.smem[phys + 1]],
                        )
                        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
                    } else {
                        !post.smem_last_write.dom().contains(phys)
                            && !post.smem_last_write.dom().contains(phys + 1)
                    }
                })
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        epi_swizzle,
        stmatrix_sites,
        fence_pc,
        arr_pc,
        wait_pc,
        wait_bra_pc,
        s2g_pc,
        commit_pc,
        bulk_wait_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites@,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
        ),
        _ => (
            0u32,
            0u32,
            0u32,
            verikernel_model::launch::SwizzleKind::Linear,
            Seq::empty(),
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
        ),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    super::dispatch::lemma_consumer_pc(ctx, plan, pre, g, 128);
    let clk = post.vclock[t][t];
    let g2 = WgGhost { epi: EpiGhost { fenced: g.epi.fenced.update(t - 128, true), ..g.epi }, ..g };
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    reveal(spec_fence_next_last_write);
    assert forall|r_loc: int, c_loc: int|
        #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
        0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
        let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
        let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
        let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
        let exact_c = contraction_exact_cut(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            row,
            col,
            lay.k_val as nat,
        );
        if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
            &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
            &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
            &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
        } else {
            !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(
                phys + 1,
            )
        }
    } by {
        let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
        if (c_loc / 16) >= g2.epi.warps_done[r_loc / 16] {
            assert(!pre.smem_last_write.dom().contains(phys) && !pre.smem_last_write.dom().contains(
                phys + 1,
            ));
            super::epi_geom::lemma_epi_cell_owner(gm, r_loc, c_loc);
            assert(!pre.smem_tma_sync.dom().contains(phys) && !pre.smem_tma_sync.dom().contains(
                phys + 1,
            ));
            assert(!pre.smem_unpublished_generic.dom().contains(phys)
                && !pre.smem_unpublished_generic.dom().contains(phys + 1));
        }
    }
}

#[verifier::rlimit(80)]
pub(super) proof fn lemma_fence_memory(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { fence_pc, .. } && pre.threads[t].pc
            == fence_pc as nat,
        cta_state_shapes(post, ctx.n_threads()),
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u],
        plan.sym_at@[post.threads[t].pc as int] == plan.sym_at@[pre.threads[t].pc as int],
        post.packed_regs == pre.packed_regs,
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == spec_fence_next_last_write(pre, t, post.vclock[t][t]),
        post.smem_unpublished_generic == spec_fence_next_unpub(pre, t),
        post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.barriers == pre.barriers,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.consumer_cursor == pre.consumer_cursor,
        post.events == pre.events,
        post.global_ideal == pre.global_ideal,
        post.pending_stores == pre.pending_stores,
        post.next_bulk_group == pre.next_bulk_group,
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        wg_epi_inv(
            ctx,
            plan,
            post,
            WgGhost { epi: EpiGhost { fenced: g.epi.fenced.update(t - 128, true), ..g.epi }, ..g },
        ),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        epi_swizzle,
        stmatrix_sites,
        fence_pc,
        arr_pc,
        wait_pc,
        wait_bra_pc,
        s2g_pc,
        commit_pc,
        bulk_wait_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            stmatrix_sites@,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
        ),
        _ => (
            0u32,
            0u32,
            0u32,
            verikernel_model::launch::SwizzleKind::Linear,
            Seq::empty(),
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
            0usize,
        ),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    super::dispatch::lemma_consumer_pc(ctx, plan, pre, g, 128);
    let clk = post.vclock[t][t];
    let g2 = WgGhost { epi: EpiGhost { fenced: g.epi.fenced.update(t - 128, true), ..g.epi }, ..g };
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        reveal(spec_fence_next_unpub);
        reveal(spec_fence_next_last_write);
        assert(pre.threads[128 + ct0] == pre.threads[t]);
        assert(!g2.epi.epi_arrived[ct0] && post.threads[t].pc == arr_pc as nat);
        if wg_count_false(g.epi.epi_arrived) == 0 {
            lemma_wg_count_false_zero(g.epi.epi_arrived);
            assert(g.epi.epi_arrived[ct0]);
        }
        assert(!g.epi.s2g_issued && !g.epi.s2g_committed && !g.epi.s2g_retired);
        assert(post.threads[128].pc <= s2g_pc);
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by {
            let _ = pre.threads[128 + ct];
        }
        assert forall|a: int|
            eaddr <= a < eaddr + (epi_bytes as int)
                && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, c) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && c <= post.vclock[w as int][w as int] && (
            g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
                (eb, 0nat),
            ) && c <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            assert(!pre.smem_tma_sync.dom().contains(a));
            if post.smem_last_write[a] == (t as nat, clk) {
                assert(post.vclock[t][t] == clk && !g2.epi.epi_arrived[t - 128]);
            } else {
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            }
        }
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
            reveal(spec_smem_write_observed);
            assert(!pre.smem_tma_sync.dom().contains(a));
            let o = pre.smem_unpublished_generic[a];
            assert(o as int != t && post.smem_last_write.get(a) == pre.smem_last_write.get(a));
            let (w, _) = pre.smem_last_write[a];
            assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        lemma_fence_cells(ctx, plan, pre, post, g, t);
        assert forall|a: int|
            eaddr <= a < eaddr + epi_bytes implies !#[trigger] post.smem_last_reads.dom().contains(
            a,
        ) by {
            assert(!pre.smem_tma_sync.dom().contains(a));
        }
        lemma_epi_matrix_frame(ctx, plan, pre, post, g, t);
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
}

} // verus!
