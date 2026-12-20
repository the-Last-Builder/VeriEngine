//! Modular introduction helper for `wg_epi_inv` (`TmaStoreS2g`, `ZERO` `pre` state in scope).
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::global_effects::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::readable_buffer;
use verimath_model::opspec::tensor::Shape;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Opaque anchor keeping `Seq<int>` terms in the SMT E-graph across state equality.
#[verifier::opaque]
pub open spec fn wg_keep_bytes(b: Seq<int>) -> bool {
    true
}

/// Per-thread epilogue body of `wg_epi_inv` (`TmaStoreS2g`, `g.bar_done == true`).
pub open spec fn wg_epi_tma_thread_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    ct: int,
) -> bool {
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, bulk_wait_pc, ..
        } => {
            let lay = plan.layout;
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let t = 128 + ct;
            let th = st.threads[t];
            &&& (g.epi.fenced[ct] <==> th.pc > fence_pc)
            &&& (g.epi.epi_arrived[ct] <==> th.pc > arr_pc)
            &&& (ct > 0 ==> !(s2g_pc <= th.pc <= bulk_wait_pc))
            &&& (th.pc == wait_bra_pc ==> (wg_wait_pred(ctx.lines(), wait_pc).id as int) < th.p.len()
                && th.p[wg_wait_pred(ctx.lines(), wait_pc).id as int] is Some)
            &&& wg_cursor_val(st.consumer_cursor[t], eb) == if wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, th) { 1nat } else { 0nat }
            &&& (plan.pcs.cons_exit_label_pc < th.pc && th.pc < plan.pcs.done_label_pc ==> forall|rid: int|
                #![trigger plan.sym_at@[st.threads[128 + ct].pc as int].r[rid]]
                0 <= rid < plan.sym_at@[th.pc as int].r.len()
                ==> match plan.sym_at@[th.pc as int].r[rid] {
                    WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                        let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                        let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
                        let lc_cut = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat);
                        let hc_cut = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat);
                        &&& th.r[rid] is Some
                        &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![th.r[rid]->Some_0 % 256, (th.r[rid]->Some_0 / 256) % 256])
                        &&& wg_out_bytes_ok(ctx, plan, hr, hc, seq![(th.r[rid]->Some_0 / 65536) % 256, (th.r[rid]->Some_0 / 16777216) % 256])
                        &&& st.packed_regs[t].get((rid as u32, 0)) == Some(lc_cut)
                        &&& st.packed_regs[t].get((rid as u32, 1)) == Some(hc_cut)
                    },
                    _ => true,
                })
        },
        _ => false,
    }
}

/// Pure introduction of `wg_epi_inv` (`TmaStoreS2g`, `g.bar_done == true`, ZERO `pre` in scope).
pub proof fn lemma_wg_epi_tma_intro(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        plan.layout.cons_wgs >= 1 && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        cta_state_shapes(st, ctx.n_threads()),
        g.epi.warps_done.len() == 4 * (plan.layout.cons_wgs as nat),
        g.epi.fenced.len() == plan.layout.cons_threads(),
        g.epi.epi_arrived.len() == plan.layout.cons_threads(),
        g.epi.stores_done.len() == plan.layout.cons_threads(),
        g.epi.store_ev_idx.len() == plan.layout.cons_threads(),
        forall|t: int| 1 <= t < 128 ==> (#[trigger] st.events[t]).len() == 0,
        forall|i: int| 0 <= i < st.events[0].len() ==> {
            let e = #[trigger] st.events[0][i];
            &&& valid_event_data(e) && !e.is_write
            &&& exists|rb: u32, rp: Shape| rb != plan.layout.out_buf && readable_buffer(&ctx.s, rb as int)
                && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
        },
        forall|t: int| 128 < t < ctx.n_threads() ==> (#[trigger] st.events[t]).len() == 0,
        !g.epi.s2g_retired ==> st.global_ideal == Map::<int, Cut>::empty(),
        g.epi.s2g_retired ==> forall|a: int| #[trigger] st.global_ideal.dom().contains(a) ==> exists|r_loc: int, c_loc: int|
            0 <= r_loc < (plan.layout.tile_m as int) && 0 <= c_loc < (plan.layout.tile_n as int)
                && a == #[trigger] wg_out_cell_addr(ctx, plan, r_loc, c_loc),
        match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g {
                epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, stmatrix_sites,
                wait_pc, wait_bra_pc, s2g_pc, commit_pc, bulk_wait_pc, ..
            } => {
                let lay = plan.layout;
                let cth = lay.cons_threads();
                let n = ctx.n_threads();
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
                let rem = wg_count_false(g.epi.epi_arrived);
                &&& (forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) ==> {
                    let wd = #[trigger] g.epi.warps_done[cw];
                    &&& wd <= stmatrix_sites@.len()
                    &&& (forall|lane: int, ch: int| 0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len()
                        ==> (ch < wd <==> (#[trigger] st.threads[128 + 32 * cw + lane]).pc > (#[trigger] stmatrix_sites@[ch]).pc))
                })
                &&& (forall|ct: int| #![trigger st.threads[128 + ct]] 0 <= ct < cth ==> wg_epi_tma_thread_ok(ctx, plan, st, g, ct))
                &&& st.barriers[eb].address == eb && st.barriers[eb].expected == cth && st.barriers[eb].debt == 0
                &&& (rem > 0 ==> st.barriers[eb].generation == 0 && st.barriers[eb].pending == rem && st.barriers[eb].observed)
                &&& (rem == 0 ==> st.barriers[eb].generation == 1 && st.barriers[eb].pending == cth
                    && st.barrier_phase_vclock.dom().contains((eb, 0nat)))
                &&& (wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, st.threads[128])
                    ==> st.barriers[eb].generation == 1 && st.barrier_phase_vclock.dom().contains((eb, 0nat))
                        && forall|u: int| 0 <= u < n ==> st.vclock[128][u] >= st.barrier_phase_vclock[(eb, 0nat)][u])
                &&& (forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) ==> !#[trigger] st.smem_tma_sync.dom().contains(a))
                &&& (forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) ==> !#[trigger] st.smem_last_reads.dom().contains(a))
                &&& (forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] st.smem_last_write.dom().contains(a) ==> {
                    let (w, clk) = st.smem_last_write[a];
                    128 <= (w as int) < n && clk <= st.vclock[w as int][w as int]
                        && (g.epi.epi_arrived[(w as int) - 128] ==> st.barrier_phase_vclock.dom().contains((eb, 0nat))
                            && clk <= st.barrier_phase_vclock[(eb, 0nat)][w as int])
                })
                &&& (forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] st.smem_unpublished_generic.dom().contains(a) ==> {
                    let o = st.smem_unpublished_generic[a];
                    128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                        && st.smem_last_write.dom().contains(a)
                        && spec_smem_write_observed(st, o as int, a)
                })
                &&& (forall|r_loc: int, c_loc: int|
                    #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
                    0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                    let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
                    let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
                    let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
                    let exact_c = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
                    if (c_loc / 16) < g.epi.warps_done[r_loc / 16] {
                        &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                        &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
                        &&& wg_out_bytes_ok(ctx, plan, row, col, seq![st.smem[phys], st.smem[phys + 1]])
                        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(exact_c)
                    } else {
                        !st.smem_last_write.dom().contains(phys) && !st.smem_last_write.dom().contains(phys + 1)
                    }
                })
                &&& (g.epi.s2g_issued <==> st.threads[128].pc > s2g_pc)
                &&& (g.epi.s2g_committed <==> st.threads[128].pc > commit_pc)
                &&& (g.epi.s2g_retired ==> g.epi.s2g_read_done && g.epi.s2g_committed)
                &&& (st.threads[128].pc > bulk_wait_pc ==> g.epi.s2g_retired)
                &&& spec_thread_bulk_group(st.next_bulk_group, 128nat) == if g.epi.s2g_committed { 1nat } else { 0nat }
                &&& ((!g.epi.s2g_issued || g.epi.s2g_retired) ==> st.pending_stores.len() == 0)
                &&& (g.epi.s2g_issued && !g.epi.s2g_retired ==> {
                    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                    &&& st.pending_stores.len() == 1
                    &&& ({
                        let ps = st.pending_stores[0];
                        &&& ps.issuer == 128 && ps.map_id == c_map_id && ps.smem_addr == eaddr && ps.total_bytes == epi_bytes as nat
                        &&& ps.coords == seq![(ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int)]
                        &&& ps.group_id == if g.epi.s2g_committed { Some(0nat) } else { None }
                        &&& ps.smem_read_done == g.epi.s2g_read_done
                        &&& (g.epi.s2g_read_done ==> ps.snapshot_bytes.len() == elems && ps.snapshot_ideals.len() == elems
                            && (forall|k: int|
                                #![trigger st.pending_stores[0].snapshot_bytes[k]]
                                #![trigger st.pending_stores[0].snapshot_ideals[k]]
                                0 <= k < elems ==> {
                                let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                                let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                                &&& wg_out_bytes_ok(ctx, plan, row, col, ps.snapshot_bytes[k])
                                &&& ps.snapshot_ideals[k] == contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat)
                            }))
                    })
                })
                &&& (!g.epi.s2g_retired ==> st.events[128].len() == 0)
                &&& (g.epi.s2g_retired ==> {
                    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                    &&& st.events[128].len() == elems
                    &&& (forall|k: int|
                        #![trigger st.events[128][k]]
                        #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                        0 <= k < elems ==> {
                        let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                        let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                        let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
                        let ev = st.events[128][k];
                        &&& ev.is_write && ev.addr == addr && ev.width == 2
                        &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                        &&& st.global_ideal.get(addr) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat))
                    })
                })
            },
            _ => false,
        },
    ensures
        wg_epi_inv(ctx, plan, st, g),
{
    reveal(wg_epi_inv);
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, .. } => {
            let lay = plan.layout;
            let n = ctx.n_threads();
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies {
                &&& !#[trigger] st.smem_tma_sync.dom().contains(a) && !st.smem_last_reads.dom().contains(a)
                &&& (st.smem_last_write.dom().contains(a) ==> {
                    let (w, clk) = st.smem_last_write[a];
                    128 <= (w as int) < n && clk <= st.vclock[w as int][w as int]
                        && (g.epi.epi_arrived[(w as int) - 128] ==> st.barrier_phase_vclock.dom().contains((eb, 0nat))
                            && clk <= st.barrier_phase_vclock[(eb, 0nat)][w as int])
                })
                &&& (st.smem_unpublished_generic.dom().contains(a) ==> {
                    let o = st.smem_unpublished_generic[a];
                    128 <= (o as int) < n && !g.epi.fenced[(o as int) - 128]
                        && st.smem_last_write.dom().contains(a)
                        && spec_smem_write_observed(st, o as int, a)
                })
            } by {}
        },
        _ => {},
    }
}

} // verus!
