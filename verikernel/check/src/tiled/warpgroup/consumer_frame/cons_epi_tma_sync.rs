//! Consumer `TmaStoreS2g` epilogue synchronization & control-flow steps:
//! `FenceProxyAsyncSharedCta` (`fence_pc`), `MbarrierArrive(epi_bar)` (`arr_pc`),
//! `MbarrierWaitParity(epi_bar, 0)` (`wait_pc`), `wait_label`/`wait_bra`/`leader_bra`/`skip_label`.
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
use super::cons_epi_tma_stmatrix::lemma_wg_epi_geom_valid;
use super::cons_frame_inv::lemma_wg_count_false_one;
use super::cons_helpers::*;
use super::cons_wgmma_sync::{lemma_cons_wg_pc_order, lemma_wg_pc_advance_wf};
use super::epi_cvt_fence::lemma_epi_fence_step;
use super::epi_geom::WgCvtCtx;
use super::mbar_model::*;
use super::pure_step_uniq::lemma_wg_ctrl_step_model;
use crate::swizzle::tma_swizzle_addr;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Helper: no consumer thread at `pc > cons_exit_label_pc` has pending WGMMAs in its warpgroup.
pub proof fn lemma_epi_no_pending_wgmma(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, t: int, inst: KernelInst)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, st, g),
        g.bar_done, 128 <= t < ctx.n_threads(), st.threads[t].pc > plan.pcs.cons_exit_label_pc,
    ensures
        wgmma_reg_hazard_free(st.pending_wgmmas, t, inst),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let ct = t - 128;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    assert(st.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv);
        assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
        let _ = st.threads[128 + ct]; let _ = g.wgmma_k[cwg];
        if plan.pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg)].pc
            && st.threads[128 * (1 + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
            assert(st.threads[128 * (1 + cwg) + (ct % 128)].pc <= plan.pcs.cons_wgmma_wait_pc);
        }
    }
    lemma_wg_filter_empty_implies_none(st.pending_wgmmas, wg);
    assert((t / 128) as nat == wg);
}

/// Existence, determinism, and `wg_cta_inv` preservation for `FenceProxyAsyncSharedCta` at `fence_pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_fence_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { fence_pc, .. } && pre.threads[t].pc == fence_pc as nat,
    ensures ({
        let (post, g2) = res;
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t)
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t) ==> p2 == post)
        &&& wg_cta_inv(ctx, plan, post, g2)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, commit_pc, bulk_wait_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, commit_pc, bulk_wait_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, epi_swizzle, stmatrix_sites@, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, commit_pc, bulk_wait_pc),
        _ => (0u32, 0u32, 0u32, verikernel_model::launch::SwizzleKind::Linear, Seq::empty(), 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(ctx.lines()[fence_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
        && plan.sym_at@[arr_pc as int] == plan.sym_at@[fence_pc as int] && fence_pc + 1 == arr_pc) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv);
    }
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let (post, clk) = lemma_epi_fence_step(cc, pre, t);
    assert(post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv);
        assert(post.barrier_released =~= pre.barrier_released && post.barrier_release_clock =~= pre.barrier_release_clock);
    }
    let g2 = WgGhost { epi: EpiGhost { fenced: g.epi.fenced.update(ct0, true), ..g.epi }, ..g };
    assert(cta_threads_well_formed(post)) by { lemma_wg_pc_advance_wf(pre, post, ctx.n_threads()); }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(wg_slots_inv); reveal(WgSymFile::matches_thread);
        reveal(spec_fence_next_unpub); reveal(spec_fence_next_last_write);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        assert forall|si: nat, a: int| si < lay.stages as nat && (lay.slot_a_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_a_addr(&ctx.l, ctx.place(), si) + (lay.a_bytes as int)
            || lay.slot_b_addr(&ctx.l, ctx.place(), si) <= a < lay.slot_b_addr(&ctx.l, ctx.place(), si) + (lay.b_bytes as int)) implies
            post.smem_last_write.get(a) == pre.smem_last_write.get(a) && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a) by {
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            assert(!pre.smem_unpublished_generic.dom().contains(a) && !pre.smem_last_write.dom().contains(a));
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        reveal(spec_fence_next_unpub); reveal(spec_fence_next_last_write);
        assert(!g2.epi.epi_arrived[ct0] && post.threads[t].pc == arr_pc as nat);
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by { let _ = pre.threads[128 + ct]; }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, c) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && c <= post.vclock[w as int][w as int]
                && (g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && c <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            if post.smem_last_write[a] == (t as nat, clk) {
                assert(post.vclock[t][t] == clk && !g2.epi.epi_arrived[t - 128]);
            } else {
                let (w, _) = pre.smem_last_write[a];
                assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            }
        }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a];
            128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
        } by {
            reveal(spec_smem_write_observed);
            let o = pre.smem_unpublished_generic[a];
            assert(o as int != t && post.smem_last_write.get(a) == pre.smem_last_write.get(a));
            let (w, _) = pre.smem_last_write[a];
            assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        assert forall|r_loc: int, c_loc: int|
            #![trigger tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle)]
            0 <= r_loc < (lay.tile_m as int) && 0 <= c_loc < (lay.tile_n as int) implies {
            let row = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc;
            let col = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc;
            let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
            let exact_c = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
            if (c_loc / 16) < g2.epi.warps_done[r_loc / 16] {
                &&& eaddr <= phys && phys + 2 <= eaddr + (epi_bytes as int)
                &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                &&& wg_out_bytes_ok(ctx, plan, row, col, seq![post.smem[phys], post.smem[phys + 1]])
                &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(exact_c)
            } else {
                !post.smem_last_write.dom().contains(phys) && !post.smem_last_write.dom().contains(phys + 1)
            }
        } by {
            let phys = tma_swizzle_addr(eaddr + (r_loc * (lay.tile_n as int) + c_loc) * 2, epi_swizzle);
            if (c_loc / 16) >= g2.epi.warps_done[r_loc / 16] {
                assert(!pre.smem_last_write.dom().contains(phys) && !pre.smem_last_write.dom().contains(phys + 1));
                assert(!pre.smem_unpublished_generic.dom().contains(phys) && !pre.smem_unpublished_generic.dom().contains(phys + 1));
            }
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    (post, g2)
}

/// Existence, determinism, and `wg_cta_inv` preservation for `MbarrierArrive(epi_bar)` at `arr_pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_arr_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { arr_pc, .. } && pre.threads[t].pc == arr_pc as nat,
    ensures ({
        let (post, g2) = res;
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t)
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t) ==> p2 == post)
        &&& wg_cta_inv(ctx, plan, post, g2)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (epi_bar_region, epi_off, epi_bytes, arr_pc, wait_label_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, arr_pc, wait_label_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, arr_pc, wait_label_pc),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    let target = MbarTarget::StaticRegion { region_id: epi_bar_region };
    let inst = KernelInst::MbarrierArrive { target };
    assert(ctx.lines()[arr_pc as int] == (FlatPtxLine::Inst { inst })
        && arr_pc + 1 == wait_label_pc && plan.sym_at@[wait_label_pc as int] == plan.sym_at@[arr_pc as int]) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, t, inst);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, eb) && pre.barriers.dom().contains(eb)
        && (pre.barrier_phase_vclock.dom().contains((eb, pre.barriers[eb].generation))
            ==> pre.barrier_phase_vclock[(eb, pre.barriers[eb].generation)].len() == ctx.n_threads())) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv);
    }
    assert(!g.epi.epi_arrived[ct0] && g.epi.epi_arrived.len() == lay.cons_threads()
        && phase::change(pre.barriers[eb], phase::Change::Arrive(0)) is Some) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        lemma_wg_count_false_one(g.epi.epi_arrived, ct0);
        lemma_wg_count_false_le(g.epi.epi_arrived);
        assert(phase::valid(pre.barriers[eb]));
    }
    let next_b = phase::change(pre.barriers[eb], phase::Change::Arrive(0))->Some_0;
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let post = lemma_wg_mbar_arrive_model(cc, pre, WgMbarArriveArgs { t, target, addr: eb, next_b });
    let g2 = WgGhost { epi: EpiGhost { epi_arrived: g.epi.epi_arrived.update(ct0, true), ..g.epi }, ..g };
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        assert forall|si: nat| si < lay.stages as nat implies {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            post.barriers[fm] == pre.barriers[fm] && post.barriers[em] == pre.barriers[em]
                && (forall|ep: nat| #[trigger] post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep))
                    && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)))
        } by { let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si); }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        lemma_wg_count_false_one(g.epi.epi_arrived, ct0);
        assert(post.barrier_phase_vclock.dom().contains((eb, 0nat)) && post.barrier_phase_vclock[(eb, 0nat)].len() == ctx.n_threads());
        assert(post.barrier_phase_vclock[(eb, 0nat)][t] >= pre.vclock[t][t]);
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_epi_tma_thread_ok(ctx, plan, post, g2, ct) by { let _ = pre.threads[128 + ct]; }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(a) implies {
            let (w, c) = post.smem_last_write[a];
            128 <= (w as int) < ctx.n_threads() && c <= post.vclock[w as int][w as int]
                && (g2.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat)) && c <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
        } by {
            let (w, c) = pre.smem_last_write[a];
            assert(post.vclock[w as int][w as int] >= pre.vclock[w as int][w as int]);
            if (w as int) == t {
                assert(c <= pre.vclock[t][t] && pre.vclock[t][t] <= post.barrier_phase_vclock[(eb, 0nat)][t]);
            } else if g2.epi.epi_arrived[(w as int) - 128] {
                assert(pre.barrier_phase_vclock.dom().contains((eb, 0nat)) && post.barrier_phase_vclock[(eb, 0nat)][w as int] >= pre.barrier_phase_vclock[(eb, 0nat)][w as int]);
            }
        }
        assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a];
            128 <= (o as int) < ctx.n_threads() && !g2.epi.fenced[(o as int) - 128]
                && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
        } by {
            reveal(spec_smem_write_observed);
            let o = pre.smem_unpublished_generic[a];
            let (w, _) = pre.smem_last_write[a];
            assert(post.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    (post, g2)
}

/// Existence (spin always, ready when `epi_arrived` all true) and `wg_cta_inv` preservation
/// for `MbarrierWaitParity(epi_bar, 0, pred)` at `wait_pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_wait_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (res: (CtaState, CtaState, bool))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_pc, .. } && pre.threads[t].pc == wait_pc as nat,
    ensures ({
        let (ps, pr, ready) = res;
        &&& (ready <==> wg_count_false(g.epi.epi_arrived) == 0)
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, ps, t)
        &&& (ready ==> cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, pr, t))
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t)
            ==> p2 == ps || (ready && p2 == pr))
        &&& wg_cta_inv(ctx, plan, ps, g)
        &&& (ready ==> wg_cta_inv(ctx, plan, pr, g))
        &&& ps.threads[t].pc == pre.threads[t].pc + 1 && pr.threads[t].pc == pre.threads[t].pc + 1
        &&& pr.threads[t].p[wg_wait_pred(ctx.lines(), pre.threads[t].pc as usize).id as int] == Some(true)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, _) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let (epi_bar_region, epi_off, epi_bytes, wait_pc, wait_bra_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, wait_pc, wait_bra_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, wait_pc, wait_bra_pc),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    let pred = wg_wait_pred(ctx.lines(), wait_pc);
    let target = MbarTarget::StaticRegion { region_id: epi_bar_region };
    let parity = ParityOperand::Imm { val: 0 };
    let inst = KernelInst::MbarrierWaitParity { target, parity, pred };
    assert(ctx.lines()[wait_pc as int] == (FlatPtxLine::Inst { inst }) && wait_pc + 1 == wait_bra_pc
        && (pred.id as int) < plan.sym_at@[wait_pc as int].p.len()
        && plan.sym_at@[wait_bra_pc as int] == WgSymFile { p: plan.sym_at@[wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady), ..plan.sym_at@[wait_pc as int] }) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, t, inst);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, eb) && pre.barriers.dom().contains(eb)
        && (pred.id as int) < pre.threads[t].p.len()
        && (pre.barrier_phase_vclock.dom().contains((eb, 0nat)) ==> pre.barrier_phase_vclock[(eb, 0nat)].len() == ctx.n_threads())) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
    }
    let ready = wg_count_false(g.epi.epi_arrived) == 0;
    assert(wg_cursor_val(pre.consumer_cursor[t], eb) == 0nat && phase::waiting_for(pre.barriers[eb], 0nat, 0)
        && phase::parity_passes(pre.barriers[eb], 0) == ready) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
    }
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let a = WgMbarWaitArgs { t, target, parity, pred, addr: eb, bit: 0, cur: 0nat, init_empty_poll: false, ready_allowed: ready };
    let (ps, pr) = lemma_wg_mbar_wait_model(cc, pre, a);
    assert(wg_cta_inv(ctx, plan, ps, g) && (ready ==> wg_cta_inv(ctx, plan, pr, g))) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(wg_epi_inv); reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        assert(cons_epi_frame_ok(ctx, plan, pre, ps, g, g)) by {
            assert forall|si: nat| si < lay.stages as nat implies {
                let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                ps.barriers[fm] == pre.barriers[fm] && ps.barriers[em] == pre.barriers[em]
                    && ps.consumer_cursor[t].get(fm) == pre.consumer_cursor[t].get(fm)
            } by { let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si); }
        }
        lemma_cons_epi_frame_base(ctx, plan, pre, ps, g, g);
        assert forall|ct: int| #![trigger ps.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, ps, g, ct) by { let _ = pre.threads[128 + ct]; }
        assert forall|a2: int| eaddr <= a2 < eaddr + (epi_bytes as int) && #[trigger] ps.smem_unpublished_generic.dom().contains(a2) implies spec_smem_write_observed(ps, ps.smem_unpublished_generic[a2] as int, a2) by {
            reveal(spec_smem_write_observed); let o = pre.smem_unpublished_generic[a2]; let (w, _) = pre.smem_last_write[a2]; assert(ps.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
        }
        lemma_wg_epi_tma_intro(ctx, plan, ps, g);
        if ready {
            assert(cons_epi_frame_ok(ctx, plan, pre, pr, g, g)) by {
                assert forall|si: nat| si < lay.stages as nat implies {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                    pr.barriers[fm] == pre.barriers[fm] && pr.barriers[em] == pre.barriers[em]
                        && pr.consumer_cursor[t].get(fm) == pre.consumer_cursor[t].get(fm)
                } by { let _ = lay.empty_bar_addr(&ctx.l, ctx.place(), si); }
            }
            lemma_cons_epi_frame_base(ctx, plan, pre, pr, g, g);
            assert forall|ct: int| #![trigger pr.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(ctx, plan, pr, g, ct) by { let _ = pre.threads[128 + ct]; }
            assert forall|a2: int| eaddr <= a2 < eaddr + (epi_bytes as int) && #[trigger] pr.smem_unpublished_generic.dom().contains(a2) implies spec_smem_write_observed(pr, pr.smem_unpublished_generic[a2] as int, a2) by {
                reveal(spec_smem_write_observed); let o = pre.smem_unpublished_generic[a2]; let (w, _) = pre.smem_last_write[a2]; assert(pr.vclock[o as int][w as int] >= pre.vclock[o as int][w as int]);
            }
            lemma_wg_epi_tma_intro(ctx, plan, pr, g);
        }
    }
    (ps, pr, ready)
}

/// Existence, determinism, and `wg_cta_inv` preservation for `TmaStoreS2g` control-flow PCs:
/// `wait_label_pc`, `wait_bra_pc`, `leader_bra_pc`, and `skip_label_pc`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_tma_ctrl_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (post: CtaState)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { wait_label_pc, wait_bra_pc, leader_bra_pc, skip_label_pc, .. }
            && (pre.threads[t].pc == wait_label_pc as nat || pre.threads[t].pc == wait_bra_pc as nat
                || pre.threads[t].pc == leader_bra_pc as nat || pre.threads[t].pc == skip_label_pc as nat),
    ensures
        cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t),
        forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t) ==> p2 == post,
        wg_cta_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    let pc = pre.threads[t].pc as int;
    let (epi_bar_region, epi_off, epi_bytes, wait_label_pc, wait_pc, wait_bra_pc, leader_bra_pc, s2g_pc, skip_label_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, wait_label_pc, wait_pc, wait_bra_pc, leader_bra_pc, s2g_pc, skip_label_pc, .. } =>
            (epi_bar_region, epi_off, epi_bytes, wait_label_pc, wait_pc, wait_bra_pc, leader_bra_pc, s2g_pc, skip_label_pc),
        _ => (0u32, 0u32, 0u32, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize),
    };
    lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
    lemma_wg_c_param_in_dom(ctx, plan, t);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t])) by {
        reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(wg_cons_inv);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
    }
    assert(match ctx.lines()[pc] {
        FlatPtxLine::Label { .. } => (pc == wait_label_pc as int && plan.sym_at@[pc + 1] == plan.sym_at@[pc])
            || (pc == skip_label_pc as int && pc + 1 == plan.pcs.done_label_pc as int),
        FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
            (pred.id as int) < pre.threads[t].p.len() && pre.threads[t].p[pred.id as int] is Some
            && ((pc == wait_bra_pc as int && pred == wg_wait_pred(ctx.lines(), wait_pc)
                    && spec_find_label(ctx.lines(), target_label) == Some(wait_label_pc as nat)
                    && wg_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[wait_label_pc as int])
                    && plan.sym_at@[pc + 1] == plan.sym_at@[pc]
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Block)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup))
                || (pc == leader_bra_pc as int && plan.sym_at@[pc].p[pred.id as int] == WgSymPred::IsConsLeader
                    && pre.threads[t].p[pred.id as int] == Some(t == 128)
                    && spec_find_label(ctx.lines(), target_label) == Some(skip_label_pc as nat)
                    && plan.sym_at@[s2g_pc as int] == plan.sym_at@[pc]
                    && plan.sym_at@[skip_label_pc as int] == plan.sym_at@[pc]
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Block)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warp)
                    && !branch_controls_scope(ctx.lines(), pc, CollectiveScope::Warpgroup))),
        _ => false,
    }) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid); reveal(WgSymFile::matches_thread);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        if pc == wait_bra_pc as int {
            assert(verikernel_model::satisfaction::guards::join(ctx.lines(), pc) == pc + 1);
        }
    }
    let sc = WgSymStepCtx {
        s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(),
        contexts: ctx.members, env: wg_eval_env(ctx, plan, t, lay.trips()), c_param_id: wg_plan_c_param_id(plan), t,
    };
    let post = lemma_wg_ctrl_step_model(sc, pre, plan.sym_at@[pc]);
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv);
        assert(128 + ct0 == t); let _ = pre.threads[128 + ct0];
        if post.threads[t].pc < plan.pcs.done_label_pc {
            if pc == wait_bra_pc as int && post.threads[t].pc == wait_label_pc as nat {
                lemma_matches_subsumes(plan.sym_at@[pc], plan.sym_at@[wait_label_pc as int], sc.env, pre.threads[t]);
            }
            reveal(WgSymFile::matches_thread);
        }
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
    assert(wg_epi_inv(ctx, plan, post, g)) by {
        reveal(wg_cta_inv); reveal(wg_epi_inv);
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_epi_tma_thread_ok(ctx, plan, post, g, ct) by {
            let _ = pre.threads[128 + ct];
            if ct == ct0 && post.threads[t].pc < plan.pcs.done_label_pc {
                assert forall|rid: int| 0 <= rid < plan.sym_at@[post.threads[t].pc as int].r.len() implies
                    match #[trigger] plan.sym_at@[post.threads[t].pc as int].r[rid] {
                        WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                            let (lr, lc) = wg_cell_coord(ctx, plan, ct0, lo_acc as int);
                            let (hr, hc) = wg_cell_coord(ctx, plan, ct0, hi_acc as int);
                            &&& post.threads[t].r[rid] is Some
                            &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![post.threads[t].r[rid]->Some_0 % 256, (post.threads[t].r[rid]->Some_0 / 256) % 256])
                            &&& wg_out_bytes_ok(ctx, plan, hr, hc, seq![(post.threads[t].r[rid]->Some_0 / 65536) % 256, (post.threads[t].r[rid]->Some_0 / 16777216) % 256])
                            &&& post.packed_regs[t].get((rid as u32, 0)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat))
                            &&& post.packed_regs[t].get((rid as u32, 1)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat))
                        },
                        _ => true,
                    } by {
                    if plan.sym_at@[post.threads[t].pc as int].r[rid] is PackedBf16 {
                        assert(plan.sym_at@[pc].r[rid] == plan.sym_at@[post.threads[t].pc as int].r[rid]);
                        let _ = plan.sym_at@[pre.threads[128 + ct0].pc as int].r[rid];
                    }
                }
            }
        }
        lemma_wg_epi_tma_intro(ctx, plan, post, g);
    }
    reveal(wg_cta_inv);
    post
}

} // verus!
