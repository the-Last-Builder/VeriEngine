//! Consumer `TmaStoreS2g` epilogue elected TMA store steps (`s2g_pc`, `commit_pc`,
//! `bulk_wait_pc`) plus async TMA store read & retire service preservation (`<= 6` args/fn).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_epi_tma_stmatrix::lemma_wg_epi_geom_valid;
use super::cons_epi_tma_sync::lemma_epi_no_pending_wgmma;
use super::cons_frame_inv::lemma_wg_count_false_one;
use super::cons_helpers::*;
use super::cons_wgmma_sync::{lemma_cons_wg_pc_order, lemma_wg_pc_advance_wf};
use super::epi_cvt_fence::lemma_epi_bulk_commit_or_wait;
use super::epi_geom::*;
use super::epi_tma_issue::*;
use super::epi_tma_service::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::{access_at, buffer_dtype_at, buffer_shape};
use verimath_model::opspec::tensor::{offset, size};
use verimath_model::opspec::{Access, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: when `wg_count_false(g.epi.epi_arrived) == 0`, every consumer warp finished all
/// `stmatrix` chunks, every consumer fenced, and `epi_smem_ready` holds for the full tile.
pub proof fn lemma_epi_all_arrived_smem_ready(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> (sc: WgS2gCtx)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, st, g),
        g.bar_done, plan.epilogue is TmaStoreS2g,
        wg_count_false(g.epi.epi_arrived) == 0,
    ensures ({
        let lay = plan.layout;
        match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, .. } => {
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
                let gm = WgEpiGeom { epi_base: eaddr, cons_wgs: lay.cons_wgs as int, tile_n: lay.tile_n as int, sw: epi_swizzle };
                &&& sc == WgS2gCtx {
                    s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members,
                    region_id: lay.arena_region, map_id: c_map_id, param_id: c_param_id, geom: gm,
                }
                &&& gm.valid() && epi_smem_ready(gm, st)
                &&& (forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) ==> {
                    &&& #[trigger] st.smem.dom().contains(a)
                    &&& !st.smem_unpublished_generic.dom().contains(a)
                    &&& !st.smem_tma_sync.dom().contains(a)
                    &&& (st.smem_last_write.dom().contains(a) ==> {
                        let (w, clk) = st.smem_last_write[a];
                        128 <= (w as int) < ctx.n_threads() && st.barrier_phase_vclock.dom().contains((eb, 0nat))
                            && clk <= st.barrier_phase_vclock[(eb, 0nat)][w as int]
                    })
                })
                &&& (forall|r_loc: int, c_loc: int| 0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) ==> {
                    let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
                    let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
                    let phys = #[trigger] gm.elem_phys(r_loc, c_loc);
                    &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                    &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
                    &&& wg_out_bytes_ok(ctx, plan, row, col, seq![st.smem[phys], st.smem[phys + 1]])
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                        contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat))
                })
            },
            _ => false,
        }
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, stmatrix_sites) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, stmatrix_sites, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, stmatrix_sites@),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, 0u32, 0u32, Seq::empty()),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(stmatrix_sites.len() == lay.num_acc() / 8 && lay.num_acc() / 8 == (lay.tile_n as int) / 16) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    reveal(wg_cta_inv); reveal(wg_epi_inv);
    assert forall|ct: int| 0 <= ct < lay.cons_threads() implies g.epi.epi_arrived[ct] && g.epi.fenced[ct] by {
        if !g.epi.epi_arrived[ct] { lemma_wg_count_false_one(g.epi.epi_arrived, ct); }
        let _ = st.threads[128 + ct];
    }
    assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies (#[trigger] g.epi.warps_done[cw]) == stmatrix_sites.len() by {
        let wd = g.epi.warps_done[cw];
        if wd < stmatrix_sites.len() {
            let _ = st.threads[128 + 32 * cw];
            assert(st.threads[128 + 32 * cw + 0].pc > stmatrix_sites[wd as int].pc);
        }
    }
    assert forall|r_loc: int, c_loc: int| 0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
        let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
        let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
        let phys = #[trigger] gm.elem_phys(r_loc, c_loc);
        &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
        &&& st.smem.dom().contains(phys) && st.smem.dom().contains(phys + 1)
        &&& wg_out_bytes_ok(ctx, plan, row, col, seq![st.smem[phys], st.smem[phys + 1]])
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
            contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat))
    } by {
        assert((c_loc / 16) < g.epi.warps_done[r_loc / 16]);
        let _ = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
    }
    assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies #[trigger] st.smem.dom().contains(a) by {
        let p2 = a - (a % 2);
        let lin2 = tma_swizzle_addr(p2, epi_swizzle);
        lemma_tma_swizzle_in_tile_involution(epi_swizzle, eaddr, gm.tile_m(), gm.row_bytes(), p2);
        assert(eaddr <= lin2 && lin2 + 2 <= eaddr + (epi_bytes as int) && (lin2 - eaddr) % 2 == 0);
        let k = (lin2 - eaddr) / 2;
        let (r_loc, c_loc) = lemma_epi_linear_elem(gm, k);
        assert(gm.elem_phys(r_loc, c_loc) == p2 && (a == p2 || a == p2 + 1));
    }
    WgS2gCtx {
        s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members,
        region_id: lay.arena_region, map_id: c_map_id, param_id: c_param_id, geom: gm,
    }
}

/// Existence, determinism, and `wg_cta_inv` preservation for elected `TmaStoreS2G` at `s2g_pc` (`t == 128`).
#[verifier::rlimit(50)]
pub proof fn lemma_cons_epi_s2g_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { s2g_pc, .. } && pre.threads[128].pc == s2g_pc as nat,
    ensures ({
        let (post, g2) = res;
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, 128)
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, 128) ==> p2 == post)
        &&& wg_cta_inv(ctx, plan, post, g2)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, wait_pc, wait_bra_pc, s2g_pc, commit_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, wait_pc, wait_bra_pc, s2g_pc, commit_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, c_param_id, wait_pc, wait_bra_pc, s2g_pc, commit_pc),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, 0u32, 0u32, 0usize, 0usize, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(wg_count_false(g.epi.epi_arrived) == 0 && !g.epi.s2g_issued && !g.epi.s2g_committed
        && !g.epi.s2g_read_done && !g.epi.s2g_retired && pre.pending_stores.len() == 0
        && pre.barrier_phase_vclock.dom().contains((eb, 0nat))
        && (forall|u: int| 0 <= u < ctx.n_threads() ==> pre.vclock[128][u] >= pre.barrier_phase_vclock[(eb, 0nat)][u])) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert(wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, pre.threads[128]));
    }
    let sc = lemma_epi_all_arrived_smem_ready(ctx, plan, pre, g);
    let (desc_rd, coords, src_smem) = match ctx.lines()[s2g_pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } } => (desc_rd, coords@, src_smem),
        _ => (Reg64 { id: 0 }, Seq::empty(), Reg32 { id: 0 }),
    };
    lemma_wg_plan_env_valid(ctx, plan, 128, lay.trips());
    lemma_wg_c_param_in_dom(ctx, plan, 128);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by { reveal(wg_cta_inv); reveal(wg_prologue_inv); }
    assert(ctx.lines()[s2g_pc as int] matches FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { map_id, .. } } && map_id == c_map_id
        && coords.len() == 2 && s2g_pc + 1 == commit_pc && plan.sym_at@[commit_pc as int] == plan.sym_at@[s2g_pc as int]
        && spec_current_rd(pre.threads[128], desc_rd) == Ok(ctx.members[128].params_u64[c_param_id] as int)
        && spec_current_r(pre.threads[128], src_smem) == Ok(eaddr)
        && spec_current_r(pre.threads[128], coords[0]) == Ok((ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int))
        && spec_current_r(pre.threads[128], coords[1]) == Ok((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int))) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid); reveal(WgSymFile::matches_thread);
        assert(128 + 0int == 128); let _ = pre.threads[128 + 0int];
    }
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, 128, ctx.lines()[s2g_pc as int]->Inst_inst);
    assert((c_map_id as int) < ctx.l.tensor_maps@.len() && (c_param_id as int) < ctx.l.params@.len()
        && ctx.l.params@[c_param_id as int].kind == (CoreParamKind::TensorMap { map_id: c_map_id })
        && ({
            let m = ctx.l.tensor_maps@[c_map_id as int];
            let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
            let c0 = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int);
            let c1 = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int);
            &&& m.buf_id == lay.out_buf && buffer_dtype_at(&ctx.s, m.buf_id as int) == Storage::Bf16
            &&& (m.buf_id as int) < ctx.s.domain.buffers@.len()
            &&& (match access_at(&ctx.s, m.buf_id as int) { Some(Access::Out) | Some(Access::InOut) => true, _ => false })
            &&& !null_slot_protected_at(&ctx.s, m.buf_id as int)
            &&& m.swizzle == epi_swizzle && m.box_dims@ =~= seq![lay.tile_n as u32, lay.tile_m as u32]
            &&& m.elem_strides@ =~= seq![1u32, 1u32] && sh =~= seq![lay.m_val as int, lay.n_val as int]
            &&& 0 <= c0 && c0 + (lay.tile_n as int) <= sh[1] && c0 < 2147483648
            &&& 0 <= c1 && c1 + (lay.tile_m as int) <= sh[0] && c1 < 2147483648
        })) by {
        reveal(WgCtx::wf); reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_layout_valid);
        reveal(ContractionSpec::valid); reveal(WgEvalEnv::valid);
        assert(eval_dims(plan.cs.batch_dims@, &ctx.inp) =~= Seq::<int>::empty());
        let cy = ctx.ctx0().coords.cta_y as int; let cx = ctx.ctx0().coords.cta_x as int;
        assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int)
            && (cx + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int)) by (nonlinear_arith);
    }
    assert(smem_free_of_pending_loads(pre.pending_loads, eaddr, epi_bytes as nat)) by {
        reveal(wg_cta_inv); reveal(wg_slots_inv);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap((#[trigger] pre.pending_loads[i]).smem_addr, pre.pending_loads[i].total_bytes, eaddr, epi_bytes as nat) by {
            let ld = pre.pending_loads[i];
            let si = choose|si: nat| #![trigger g.slots[si as int]] si < lay.stages as nat && match g.slots[si as int] {
                SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } =>
                    (a_issued && !a_done && ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.a_bytes as nat)
                    || (b_issued && !b_done && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.b_bytes as nat),
                _ => false,
            };
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    let post = lemma_epi_tma_store_step(sc, pre, desc_rd, coords, src_smem);
    let g2 = WgGhost { epi: EpiGhost { s2g_issued: true, ..g.epi }, ..g };
    assert(cta_threads_well_formed(post)) by { lemma_wg_pc_advance_wf(pre, post, ctx.n_threads()); }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert(128 + 0int == 128); let _ = pre.threads[128 + 0int];
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by { let _ = pre.threads[128 + ct]; }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    (post, g2)
}

/// Existence, determinism, and `wg_cta_inv` preservation for `BulkCommitGroup` (`commit_pc`)
/// and `BulkWaitGroup(0)` (`bulk_wait_pc`, enabled iff `g.epi.s2g_retired`).
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_commit_or_wait_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, is_commit: bool) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { commit_pc, bulk_wait_pc, .. }
            && (if is_commit { pre.threads[128].pc == commit_pc as nat } else { pre.threads[128].pc == bulk_wait_pc as nat && g.epi.s2g_retired }),
    ensures ({
        let (post, g2) = res;
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, 128)
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, 128) ==> p2 == post)
        &&& wg_cta_inv(ctx, plan, post, g2)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let (epi_off, epi_bytes, commit_pc, bulk_wait_pc, skip_label_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, commit_pc, bulk_wait_pc, skip_label_pc, .. } =>
            (epi_off, epi_bytes, commit_pc, bulk_wait_pc, skip_label_pc),
        _ => (0u32, 0u32, 0usize, 0usize, 0usize),
    };
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by { reveal(wg_cta_inv); reveal(wg_prologue_inv); }
    assert(ctx.lines()[commit_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
        && ctx.lines()[bulk_wait_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false } })
        && commit_pc + 1 == bulk_wait_pc && bulk_wait_pc + 1 == skip_label_pc
        && plan.sym_at@[bulk_wait_pc as int] == plan.sym_at@[commit_pc as int]
        && plan.sym_at@[skip_label_pc as int] == plan.sym_at@[bulk_wait_pc as int]) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    assert(!is_commit ==> pre.pending_stores.len() == 0) by { reveal(wg_cta_inv); reveal(wg_epi_inv); }
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let post = lemma_epi_bulk_commit_or_wait(cc, pre, is_commit);
    let g2 = if is_commit { WgGhost { epi: EpiGhost { s2g_committed: true, ..g.epi }, ..g } } else { g };
    assert(cta_threads_well_formed(post)) by { lemma_wg_pc_advance_wf(pre, post, ctx.n_threads()); }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert(128 + 0int == 128); let _ = pre.threads[128 + 0int];
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by { let _ = pre.threads[128 + ct]; }
        if !is_commit {
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies spec_smem_write_observed(post, post.smem_unpublished_generic[a] as int, a) by {
                reveal(spec_smem_write_observed); let o = pre.smem_unpublished_generic[a]; let (w, _) = pre.smem_last_write[a]; assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
            }
            let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
            assert forall|k: int|
                #![trigger post.events[128][k]]
                #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                0 <= k < elems implies wg_out_bytes_ok(ctx, plan, (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), post.events[128][k].bytes) by {
                assert(wg_keep_bytes(pre.events[128][k].bytes)) by { reveal(wg_keep_bytes); }
            }
        } else {
            assert(g.epi.s2g_issued && !g.epi.s2g_committed && !g.epi.s2g_retired && pre.pending_stores.len() == 1);
            assert(post.pending_stores[0] == PendingTmaStore { group_id: Some(0nat), ..pre.pending_stores[0] });
            if g.epi.s2g_read_done {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int| #![trigger post.pending_stores[0].snapshot_bytes[k]] 0 <= k < elems implies
                    wg_out_bytes_ok(ctx, plan, (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), post.pending_stores[0].snapshot_bytes[k]) by {
                    assert(wg_keep_bytes(pre.pending_stores[0].snapshot_bytes[k])) by { reveal(wg_keep_bytes); }
                }
            }
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    (post, g2)
}

/// Async TMA store service preservation (`cta_step_tma_store_read` and `cta_step_tma_retire`)
/// + existence witnesses for `canonical_drain`.
#[verifier::rlimit(50)]
pub proof fn lemma_cons_epi_tma_service_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    is_retire: bool,
) -> (g2: WgGhost)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        if !is_retire {
            exists|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
                cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si)
        } else {
            exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
                cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written)
        },
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        if !is_retire { g2 == WgGhost { epi: EpiGhost { s2g_read_done: true, ..g.epi }, ..g } }
        else { g2 == WgGhost { epi: EpiGhost { s2g_retired: true, ..g.epi }, ..g } },
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    assert(g.bar_done && plan.epilogue is TmaStoreS2g && g.epi.s2g_issued && !g.epi.s2g_retired && pre.pending_stores.len() == 1
        && (is_retire ==> g.epi.s2g_read_done && g.epi.s2g_committed)) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(wg_epi_inv);
        if !is_retire { reveal(cta_step_tma_store_read); } else { reveal(cta_step_tma_retire); }
    }
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, wait_pc, wait_bra_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, wait_pc, wait_bra_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, c_map_id, wait_pc, wait_bra_pc),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, 0u32, 0usize, 0usize),
    };
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    assert(wg_count_false(g.epi.epi_arrived) == 0) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert(wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, pre.threads[128]));
    }
    let sc = lemma_epi_all_arrived_smem_ready(ctx, plan, pre, g);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by { reveal(wg_cta_inv); reveal(wg_prologue_inv); }
    lemma_tma_store_steps_preserve_wf(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post);
    let g2 = if !is_retire { WgGhost { epi: EpiGhost { s2g_read_done: true, ..g.epi }, ..g } }
        else { WgGhost { epi: EpiGhost { s2g_retired: true, ..g.epi }, ..g } };
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        if !is_retire { reveal(cta_step_tma_store_read); } else { reveal(cta_step_tma_retire); }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
        crate::tiled::pipeline::cta_tma_box::lemma_tma_box_2d_3d(false, lay.tile_m, lay.tile_n, 0, 0, 0, 0, 0);
        assert((c_map_id as int) < ctx.l.tensor_maps@.len() && ctx.l.tensor_maps@[c_map_id as int].buf_id == lay.out_buf
            && ctx.l.tensor_maps@[c_map_id as int].swizzle == epi_swizzle
            && ctx.l.tensor_maps@[c_map_id as int].box_dims@ =~= seq![lay.tile_n as u32, lay.tile_m as u32]
            && ctx.l.tensor_maps@[c_map_id as int].elem_strides@ =~= seq![1u32, 1u32]) by {
            reveal(wg_plan_valid); reveal(wg_layout_valid);
        }
        if !is_retire {
            reveal(cta_step_tma_store_read);
            let (idx, sb, si) = choose|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger] cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
            assert(idx == 0 && post.pending_stores.len() == 1 && post.pending_stores[0].snapshot_bytes == sb && post.pending_stores[0].snapshot_ideals == si);
            assert forall|k: int| #![trigger post.pending_stores[0].snapshot_bytes[k]] 0 <= k < elems implies {
                let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                &&& wg_out_bytes_ok(ctx, plan, row, col, post.pending_stores[0].snapshot_bytes[k])
                &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat)
            } by {
                let (r_loc, c_loc) = lemma_epi_linear_elem(gm, k);
                let phys = gm.elem_phys(r_loc, c_loc);
                assert(sb[k] == seq![pre.smem[phys], pre.smem[phys + 1]] && si[k] == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys)->Some_0);
            }
        } else {
            reveal(cta_step_tma_retire);
            let (idx, written) = choose|idx: int, written: Seq<MemoryEvent>| #[trigger] cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written);
            let m = ctx.l.tensor_maps@[c_map_id as int];
            let ps = pre.pending_stores[0];
            assert(idx == 0 && post.pending_stores.len() == 0 && post.events[128] =~= written && written.len() == elems);
            lemma_wg_plan_env_valid(ctx, plan, 128, lay.trips());
            assert forall|k: int| 0 <= k < elems implies {
                let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
                let ev = #[trigger] post.events[128][k];
                &&& ev.is_write && ev.addr == addr && ev.width == 2
                &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                &&& post.global_ideal.get(addr) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat))
            } by {
                let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                crate::tiled::pipeline::cta_tma_box::lemma_tma_box_2d_3d(false, lay.tile_m, lay.tile_n, ps.coords[0], ps.coords[1], k, 0, 0);
                assert(tma_global_pos(m.box_dims@, m.elem_strides@, ps.coords, k) =~= seq![row, col]);
                assert(post.events[128][k] == written[k] && written[k].bytes == ps.snapshot_bytes[k]);
                assert(wg_keep_bytes(ps.snapshot_bytes[k])) by { reveal(wg_keep_bytes); }
                lemma_epi_tma_retire_global_ideal_at(ctx, plan, m, ps, pre.global_ideal, k);
            }
            assert forall|a: int| #[trigger] post.global_ideal.dom().contains(a) implies exists|r_loc: int, c_loc: int|
                0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) && a == #[trigger] wg_out_cell_addr(ctx, plan, r_loc, c_loc) by {
                lemma_epi_tma_retire_global_ideal_dom(ctx, plan, m, ps, pre.global_ideal, a);
            }
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

/// Helper: `tma_store_apply_ideal` maps cell `k`'s global address to `ps.snapshot_ideals[k]`.
proof fn lemma_epi_tma_retire_global_ideal_at(
    ctx: WgCtx,
    plan: WgPlan,
    m: verikernel_model::launch::TensorMapDesc,
    ps: PendingTmaStore,
    base: Map<int, Cut>,
    k: int,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        m.buf_id == plan.layout.out_buf && m.box_dims@ =~= seq![plan.layout.tile_n as u32, plan.layout.tile_m as u32]
            && m.elem_strides@ =~= seq![1u32, 1u32],
        ps.coords == seq![(ctx.ctx0().coords.cta_x as int) * (plan.layout.tile_n as int), (ctx.ctx0().coords.cta_y as int) * (plan.layout.tile_m as int)],
        ps.snapshot_ideals.len() == (plan.layout.tile_m as nat) * (plan.layout.tile_n as nat),
        0 <= k < ps.snapshot_ideals.len(),
        ctx.members[128].params_u64 == ctx.ctx0().params_u64,
    ensures ({
        let lay = plan.layout;
        let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
        let addr = wg_out_cell_addr(ctx, plan, r_loc, c_loc);
        tma_store_apply_ideal(&ctx.s, &ctx.inp, ctx.members[128], m, ps.coords, ps.snapshot_ideals, base).get(addr) == Some(ps.snapshot_ideals[k])
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= seq![lay.m_val as int, lay.n_val as int]
        && buffer_dtype_at(&ctx.s, lay.out_buf as int) == Storage::Bf16) by {
        reveal(WgCtx::wf); reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_layout_valid); reveal(ContractionSpec::valid);
        assert(eval_dims(plan.cs.batch_dims@, &ctx.inp) =~= Seq::<int>::empty());
    }
    lemma_epi_tma_apply_ideal_prefix(ctx, plan, m, ps, base, elems as int, k);
}

/// Induction over `n` for `tma_store_apply_ideal_rec`.
proof fn lemma_epi_tma_apply_ideal_prefix(
    ctx: WgCtx,
    plan: WgPlan,
    m: verikernel_model::launch::TensorMapDesc,
    ps: PendingTmaStore,
    base: Map<int, Cut>,
    n: int,
    k: int,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        m.buf_id == plan.layout.out_buf && m.box_dims@ =~= seq![plan.layout.tile_n as u32, plan.layout.tile_m as u32]
            && m.elem_strides@ =~= seq![1u32, 1u32],
        ps.coords == seq![(ctx.ctx0().coords.cta_x as int) * (plan.layout.tile_n as int), (ctx.ctx0().coords.cta_y as int) * (plan.layout.tile_m as int)],
        ps.snapshot_ideals.len() == (plan.layout.tile_m as nat) * (plan.layout.tile_n as nat),
        0 <= k < n <= ps.snapshot_ideals.len(),
        ctx.members[128].params_u64 == ctx.ctx0().params_u64,
        buffer_shape(&ctx.s, &ctx.inp, plan.layout.out_buf as int) =~= seq![plan.layout.m_val as int, plan.layout.n_val as int],
        buffer_dtype_at(&ctx.s, plan.layout.out_buf as int) == Storage::Bf16,
    ensures ({
        let lay = plan.layout;
        let addr = wg_out_cell_addr(ctx, plan, k / (lay.tile_n as int), k % (lay.tile_n as int));
        tma_store_apply_ideal_rec(&ctx.s, &ctx.inp, ctx.members[128], m, ps.coords, ps.snapshot_ideals, base, n).get(addr) == Some(ps.snapshot_ideals[k])
    }),
    decreases n,
{
    let lay = plan.layout;
    let i = n - 1;
    crate::tiled::pipeline::cta_tma_box::lemma_tma_box_2d_3d(false, lay.tile_m, lay.tile_n, ps.coords[0], ps.coords[1], i, 0, 0);
    if i != k {
        lemma_epi_tma_apply_ideal_prefix(ctx, plan, m, ps, base, i, k);
        let sh = seq![lay.m_val as int, lay.n_val as int];
        let (r1, c1) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
        let (r2, c2) = (i / (lay.tile_n as int), i % (lay.tile_n as int));
        let p1 = seq![(ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r1, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c1];
        let p2 = seq![(ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r2, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c2];
        assert(offset(sh, p1) != offset(sh, p2)) by {
            reveal_with_fuel(offset, 3);
            assert(sh.skip(1) =~= seq![lay.n_val as int] && sh.skip(1).skip(1) =~= Seq::<int>::empty());
            assert(p1.skip(1) =~= seq![p1[1]] && p1.skip(1).skip(1) =~= Seq::<int>::empty());
            assert(p2.skip(1) =~= seq![p2[1]] && p2.skip(1).skip(1) =~= Seq::<int>::empty());
            lemma_wg_plan_env_valid(ctx, plan, 0, 0); reveal(WgEvalEnv::valid); reveal(wg_plan_valid); reveal(wg_layout_valid);
            assert((lay.tile_n as int) <= (lay.n_val as int));
            assert((p1[0] * (lay.n_val as int) + p1[1]) != (p2[0] * (lay.n_val as int) + p2[1])) by (nonlinear_arith)
                requires r1 != r2 || c1 != c2, 0 <= c1 < (lay.tile_n as int), 0 <= c2 < (lay.tile_n as int), (lay.tile_n as int) <= (lay.n_val as int),
                    p1[0] - p2[0] == r1 - r2, p1[1] - p2[1] == c1 - c2;
        }
    }
}

/// Domain characterization of `tma_store_apply_ideal` starting from empty `global_ideal`.
proof fn lemma_epi_tma_retire_global_ideal_dom(
    ctx: WgCtx,
    plan: WgPlan,
    m: verikernel_model::launch::TensorMapDesc,
    ps: PendingTmaStore,
    base: Map<int, Cut>,
    a: int,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        base == Map::<int, Cut>::empty(),
        m.buf_id == plan.layout.out_buf && m.box_dims@ =~= seq![plan.layout.tile_n as u32, plan.layout.tile_m as u32]
            && m.elem_strides@ =~= seq![1u32, 1u32],
        ps.coords == seq![(ctx.ctx0().coords.cta_x as int) * (plan.layout.tile_n as int), (ctx.ctx0().coords.cta_y as int) * (plan.layout.tile_m as int)],
        ps.snapshot_ideals.len() == (plan.layout.tile_m as nat) * (plan.layout.tile_n as nat),
        ctx.members[128].params_u64 == ctx.ctx0().params_u64,
        tma_store_apply_ideal(&ctx.s, &ctx.inp, ctx.members[128], m, ps.coords, ps.snapshot_ideals, base).dom().contains(a),
    ensures
        exists|r_loc: int, c_loc: int|
            0 <= r_loc < (plan.layout.tile_m as int) && 0 <= c_loc < (plan.layout.tile_n as int)
                && a == #[trigger] wg_out_cell_addr(ctx, plan, r_loc, c_loc),
{
    lemma_epi_tma_apply_ideal_dom_rec(ctx, plan, m, ps, base, ps.snapshot_ideals.len() as int, a);
}

proof fn lemma_epi_tma_apply_ideal_dom_rec(
    ctx: WgCtx,
    plan: WgPlan,
    m: verikernel_model::launch::TensorMapDesc,
    ps: PendingTmaStore,
    base: Map<int, Cut>,
    n: int,
    a: int,
)
    requires
        base == Map::<int, Cut>::empty(),
        m.buf_id == plan.layout.out_buf && m.box_dims@ =~= seq![plan.layout.tile_n as u32, plan.layout.tile_m as u32]
            && m.elem_strides@ =~= seq![1u32, 1u32],
        ps.coords == seq![(ctx.ctx0().coords.cta_x as int) * (plan.layout.tile_n as int), (ctx.ctx0().coords.cta_y as int) * (plan.layout.tile_m as int)],
        ps.snapshot_ideals.len() == (plan.layout.tile_m as nat) * (plan.layout.tile_n as nat),
        0 <= n <= ps.snapshot_ideals.len(),
        plan.layout.tile_n > 0 && plan.layout.tile_m > 0,
        ctx.members[128].params_u64 == ctx.ctx0().params_u64,
        tma_store_apply_ideal_rec(&ctx.s, &ctx.inp, ctx.members[128], m, ps.coords, ps.snapshot_ideals, base, n).dom().contains(a),
    ensures
        exists|r_loc: int, c_loc: int|
            0 <= r_loc < (plan.layout.tile_m as int) && 0 <= c_loc < (plan.layout.tile_n as int)
                && a == #[trigger] wg_out_cell_addr(ctx, plan, r_loc, c_loc),
    decreases n,
{
    if n > 0 {
        let lay = plan.layout;
        let i = n - 1;
        let r_loc = i / (lay.tile_n as int);
        let c_loc = i % (lay.tile_n as int);
        crate::tiled::pipeline::cta_tma_box::lemma_tma_box_2d_3d(false, lay.tile_m, lay.tile_n, ps.coords[0], ps.coords[1], i, 0, 0);
        let addr_i = wg_out_cell_addr(ctx, plan, r_loc, c_loc);
        if a == addr_i {
            assert(0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int)) by (nonlinear_arith)
                requires 0 <= i < (lay.tile_m as int) * (lay.tile_n as int), lay.tile_n > 0, r_loc == i / (lay.tile_n as int), c_loc == i % (lay.tile_n as int);
        } else {
            lemma_epi_tma_apply_ideal_dom_rec(ctx, plan, m, ps, base, i, a);
        }
    }
}

} // verus!
