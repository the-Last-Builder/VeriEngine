//! Preservation of memory and matrix state at unchanged cells.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::global_effects::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::Shape;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub proof fn lemma_epi_memory_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        cta_state_shapes(post, ctx.n_threads()),
        wg_epi_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        g2.epi.fenced == g.epi.fenced,
        g2.epi.epi_arrived == g.epi.epi_arrived,
        pre.smem_tma_sync == post.smem_tma_sync,
        pre.smem_last_reads == post.smem_last_reads,
        pre.smem_last_write == post.smem_last_write,
        pre.smem_unpublished_generic == post.smem_unpublished_generic,
        pre.barrier_phase_vclock == post.barrier_phase_vclock,
        forall|u: int, r: int|
            0 <= u < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        ({
            let lay = plan.layout;
            let epi_bar_region = plan.epilogue->TmaStoreS2g_epi_bar_region;
            let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
            let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);

            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes ==> !#[trigger] post.smem_last_reads.dom().contains(
                    a,
                ))
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes && #[trigger] post.smem_last_write.dom().contains(a)
                    ==> {
                    let (w, clk) = post.smem_last_write[a];
                    128 <= (w as int) < n && clk <= post.vclock[w as int][w as int] && (
                    g2.epi.epi_arrived[(w as int) - 128]
                        ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && clk
                        <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
                })
            &&& (forall|a: int|
                eaddr <= a < eaddr + epi_bytes
                    && #[trigger] post.smem_unpublished_generic.dom().contains(a) ==> {
                    let o = post.smem_unpublished_generic[a];
                    128 <= (o as int) < n && !g2.epi.fenced[(o as int) - 128]
                        && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                        post,
                        o as int,
                        a,
                    )
                })
        }),
{
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let eb = region_base_addr(
        &ctx.l,
        ctx.place(),
        plan.epilogue->TmaStoreS2g_epi_bar_region,
    )->Some_0;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    assert forall|a: int|
        eaddr <= a < eaddr + (
        epi_bytes as int) implies !#[trigger] post.smem_tma_sync.dom().contains(a) by {}
    assert forall|a: int|
        eaddr <= a < eaddr + (
        epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
        assert(!pre.smem_tma_sync.dom().contains(a));
    }
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(
            a,
        ) implies {
        let (w, clk) = post.smem_last_write[a];
        128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int] && (
        g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
            (eb, 0nat),
        ) && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
    } by {
        assert(!pre.smem_tma_sync.dom().contains(a));
    }
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int)
            && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a];
        128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
            && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
    } by {
        reveal(spec_smem_write_observed);
        assert(!pre.smem_tma_sync.dom().contains(a));
    }
}

pub proof fn lemma_epi_matrix_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        wg_epi_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        ctx.n_threads() == 128 + 128 * plan.layout.cons_wgs,
        forall|u: int| 128 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u],
        forall|ch: int|
            0 <= ch < plan.epilogue->TmaStoreS2g_stmatrix_sites@.len() ==> {
                let sm = #[trigger] plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
                pre.threads[t].pc > sm.pc <==> post.threads[t].pc > sm.pc
            },
    ensures
        ({
            let lay = plan.layout;
            let stmatrix_sites = plan.epilogue->TmaStoreS2g_stmatrix_sites;
            &&& (forall|cw: int|
                0 <= cw < 4 * (lay.cons_wgs as int) ==> {
                    let wd = #[trigger] g.epi.warps_done[cw];
                    &&& wd <= stmatrix_sites@.len()
                    &&& (forall|lane: int, ch: int|
                        0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() ==> (ch < wd <==> (
                        #[trigger] post.threads[128 + 32 * cw + lane]).pc > (
                        #[trigger] stmatrix_sites@[ch]).pc))
                })
        }),
{
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
    assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies {
        let wd = #[trigger] g.epi.warps_done[cw];
        &&& wd <= sites.len()
        &&& forall|lane: int, ch: int|
            0 <= lane < 32 && 0 <= ch < sites.len() ==> (ch < wd <==> (#[trigger] post.threads[128
                + 32 * cw + lane]).pc > (#[trigger] sites[ch]).pc)
    } by {
        assert forall|lane: int, ch: int| 0 <= lane < 32 && 0 <= ch < sites.len() implies (ch
            < g.epi.warps_done[cw] <==> (#[trigger] post.threads[128 + 32 * cw + lane]).pc > (
        #[trigger] sites[ch]).pc) by {
            assert(ch < g.epi.warps_done[cw] <==> pre.threads[128 + 32 * cw + lane].pc
                > sites[ch].pc);
        }
    }
}

/// Queue, group and snapshot for the consumer that issues the tile store.
pub open spec fn wg_epi_queue_ok(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let c_map_id = plan.epilogue->TmaStoreS2g_c_map_id;
    let wait_pc = plan.epilogue->TmaStoreS2g_wait_pc;
    let s2g_pc = plan.epilogue->TmaStoreS2g_s2g_pc;
    let commit_pc = plan.epilogue->TmaStoreS2g_commit_pc;
    let bulk_wait_pc = plan.epilogue->TmaStoreS2g_bulk_wait_pc;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    &&& (g.epi.s2g_issued <==> st.threads[128].pc > s2g_pc)
    &&& (g.epi.s2g_committed <==> st.threads[128].pc > commit_pc)
    &&& (g.epi.s2g_retired ==> g.epi.s2g_read_done && g.epi.s2g_committed)
    &&& (st.threads[128].pc > bulk_wait_pc ==> g.epi.s2g_retired)
    &&& spec_thread_bulk_group(st.next_bulk_group, 128nat) == if g.epi.s2g_committed {
        1nat
    } else {
        0nat
    }
    &&& ((!g.epi.s2g_issued || g.epi.s2g_retired) ==> st.pending_stores.len() == 0)
    &&& (g.epi.s2g_issued && !g.epi.s2g_retired ==> {
        let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
        &&& st.pending_stores.len() == 1
        &&& ({
            let ps = st.pending_stores[0];
            &&& ps.issuer == 128 && ps.map_id == c_map_id && ps.smem_addr == eaddr && ps.total_bytes
                == epi_bytes as nat
            &&& ps.coords == seq![
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
            ]
            &&& ps.group_id == if g.epi.s2g_committed {
                Some(0nat)
            } else {
                None
            }
            &&& ps.smem_read_done == g.epi.s2g_read_done
            &&& (g.epi.s2g_read_done ==> ps.snapshot_bytes.len() == elems
                && ps.snapshot_ideals.len() == elems && (forall|k: int|
                #![trigger st.pending_stores[0].snapshot_bytes[k]]
                0 <= k < elems ==> {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = (
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                    );
                    &&& wg_out_bytes_ok(ctx, plan, row, col, ps.snapshot_bytes[k])
                    &&& ps.snapshot_ideals[k] == contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    )
                }))
        })
    })
}

/// Preserve the elected thread's store queue while it remains in the same issue phase.
pub proof fn lemma_epi_queue_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    st: CtaState,
    g: WgGhost,
)
    requires
        wg_epi_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        st.pending_stores == pre.pending_stores,
        st.next_bulk_group == pre.next_bulk_group,
        (st.threads[128].pc > plan.epilogue->TmaStoreS2g_s2g_pc <==> pre.threads[128].pc
            > plan.epilogue->TmaStoreS2g_s2g_pc),
        (st.threads[128].pc > plan.epilogue->TmaStoreS2g_commit_pc <==> pre.threads[128].pc
            > plan.epilogue->TmaStoreS2g_commit_pc),
        (st.threads[128].pc > plan.epilogue->TmaStoreS2g_bulk_wait_pc <==> pre.threads[128].pc
            > plan.epilogue->TmaStoreS2g_bulk_wait_pc),
    ensures
        wg_epi_queue_ok(ctx, plan, st, g),
{
    hide(wg_out_bytes_ok);
    reveal(wg_epi_inv);
}

} // verus!
