//! Issue, commit and wait for the elected store.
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
use super::cons_epi_tma_sync::*;
use super::cons_frame_inv::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::*;
use super::epi_leader::*;
pub use super::epi_snapshot::*;
use super::epi_tma_issue::*;
use super::epi_tma_service::*;
use super::matrix_inputs::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_s2g_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost) -> (res: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { s2g_pc, .. } && pre.threads[128].pc
            == s2g_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                128,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members,
                    pre,
                    p2,
                    128,
                ) ==> p2 == post)
            &&& wg_cta_inv(ctx, plan, post, g2)
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let (gm, range) = lemma_wg_epi_geom_valid(ctx, plan);
    let lay = plan.layout;
    let (
        epi_bar_region,
        epi_off,
        epi_bytes,
        epi_swizzle,
        c_map_id,
        c_param_id,
        wait_pc,
        wait_bra_pc,
        s2g_pc,
        commit_pc,
    ) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
            ..
        } => (
            epi_bar_region,
            epi_off,
            epi_bytes,
            epi_swizzle,
            c_map_id,
            c_param_id,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            commit_pc,
        ),
        _ => (
            0u32,
            0u32,
            0u32,
            verikernel_model::launch::SwizzleKind::Linear,
            0u32,
            0u32,
            0usize,
            0usize,
            0usize,
            0usize,
        ),
    };
    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
    let eaddr = gm.epi_base;
    assert(wg_count_false(g.epi.epi_arrived) == 0 && !g.epi.s2g_issued && !g.epi.s2g_committed
        && !g.epi.s2g_retired && pre.pending_stores.len() == 0
        && pre.barrier_phase_vclock.dom().contains((eb, 0nat)) && (forall|u: int|
        0 <= u < ctx.n_threads() ==> pre.vclock[128][u] >= pre.barrier_phase_vclock[(eb, 0nat)][u]))
        by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert(wg_passed_wait(
            ctx.lines(),
            wait_pc,
            wait_bra_pc,
            plan.pcs.ret_pc,
            pre.threads[128],
        ));
    }
    let sc = lemma_epi_all_arrived_smem_ready(ctx, plan, pre, g);
    let (desc_rd, coords, src_smem) = match ctx.lines()[s2g_pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } } => (
            desc_rd,
            coords@,
            src_smem,
        ),
        _ => (Reg64 { id: 0 }, Seq::empty(), Reg32 { id: 0 }),
    };
    lemma_wg_plan_env_valid(ctx, plan, 128, lay.trips());
    lemma_wg_c_param_in_dom(ctx, plan, 128);
    lemma_epi_symbol(ctx, plan, pre, g, 0);
    assert(pre.threads[128].pc == s2g_pc && plan.sym_at@[s2g_pc as int].matches_thread(
        wg_eval_env(ctx, plan, 128, lay.trips()),
        pre.threads[128],
    )) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        assert(g.cons_iter[0] == lay.trips());
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    let env = wg_eval_env(ctx, plan, 128, lay.trips());
    let sym = plan.sym_at@[s2g_pc as int];
    assert(ctx.lines()[s2g_pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaStoreS2G { map_id, .. },
    } && map_id == c_map_id && coords.len() == 2 && s2g_pc + 1 == commit_pc
        && plan.sym_at@[commit_pc as int] == sym && desc_rd.id < sym.rd.len() && src_smem.id
        < sym.r.len() && coords[0].id < sym.r.len() && coords[1].id < sym.r.len()
        && sym.rd[desc_rd.id as int] == WgSymU64::TensorMap(c_param_id) && sym.r[src_smem.id as int]
        == WgSymU32::SmemAddr {
        region: lay.arena_region,
        slot_stride: 0,
        wg_a_off: false,
        const_off: epi_off,
    } && sym.r[coords[0].id as int] == WgSymU32::NBase && sym.r[coords[1].id as int]
        == WgSymU32::MBase) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(sym.rd[desc_rd.id as int].eval(env) == Some(
        ctx.members[128].params_u64[c_param_id] as int,
    ));
    assert(sym.r[src_smem.id as int].eval(env) == Some(eaddr));
    assert(sym.r[coords[0].id as int].eval(env) == Some(
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
    ));
    assert(sym.r[coords[1].id as int].eval(env) == Some(
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
    ));
    reveal(WgSymFile::matches_thread);
    assert(spec_current_rd(pre.threads[128], desc_rd) == Ok(
        ctx.members[128].params_u64[c_param_id] as int,
    ));
    assert(spec_current_r(pre.threads[128], src_smem) == Ok(eaddr));
    lemma_epi_no_pending_wgmma(ctx, plan, pre, g, 128, ctx.lines()[s2g_pc as int]->Inst_inst);
    lemma_store_binding(ctx, plan);
    assert(smem_free_of_pending_loads(pre.pending_loads, eaddr, epi_bytes as nat)) by {
        reveal(wg_cta_inv);
        reveal(wg_slots_inv);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            (#[trigger] pre.pending_loads[i]).smem_addr,
            pre.pending_loads[i].total_bytes,
            eaddr,
            epi_bytes as nat,
        ) by {
            let ld = pre.pending_loads[i];
            let si = choose|si: nat|
                #![trigger g.slots[si as int]]
                si < lay.stages as nat && match g.slots[si as int] {
                    SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } => (a_issued
                        && !a_done && ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si)
                        && ld.total_bytes == lay.a_bytes as nat) || (b_issued && !b_done
                        && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si)
                        && ld.total_bytes == lay.b_bytes as nat),
                    _ => false,
                };
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        }
    }
    assert forall|a: int|
        gm.epi_base <= a < gm.epi_base + gm.epi_bytes() implies #[trigger] smem_byte_readable(
        pre.vclock[128],
        pre.tma_acquired[128],
        pre,
        a,
        true,
    ) by {
        assert(pre.smem.dom().contains(a));
        if pre.smem_last_write.dom().contains(a) {
            let (w, clk) = pre.smem_last_write[a];
            assert(pre.vclock[128].len() == ctx.n_threads());
            assert(pre.vclock[128][w as int] >= pre.barrier_phase_vclock[(eb, 0nat)][w as int]
                >= clk);
        }
    }
    let post = lemma_epi_tma_store_step(sc, pre, desc_rd, coords, src_smem);
    let g2 = WgGhost { epi: EpiGhost { s2g_issued: true, s2g_read_done: false, ..g.epi }, ..g };
    assert(cta_threads_well_formed(post)) by {
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(128 + 0int == 128);
        let _ = pre.threads[128 + 0int];
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(post.pending_stores[0].coords =~= seq![
        ctx.ctx0().coords.cta_x as int * lay.tile_n as int,
        ctx.ctx0().coords.cta_y as int * lay.tile_m as int,
    ]);
    lemma_leader_event(ctx, plan, pre, post, g, g2);
    reveal(wg_cta_inv);
    (post, g2)
}

/// Existence, determinism, and `wg_cta_inv` preservation for `BulkCommitGroup` (`commit_pc`)
/// and `BulkWaitGroup(0)` (`bulk_wait_pc`, enabled iff `g.epi.s2g_retired`).
#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_commit_or_wait_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    is_commit: bool,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { commit_pc, bulk_wait_pc, .. } && (
        if is_commit {
            pre.threads[128].pc == commit_pc as nat
        } else {
            pre.threads[128].pc == bulk_wait_pc as nat && g.epi.s2g_retired
        }),
    ensures
        ({
            let (post, g2) = res;
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                128,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members,
                    pre,
                    p2,
                    128,
                ) ==> p2 == post)
            &&& wg_cta_inv(ctx, plan, post, g2)
        }),
{
    hide(wg_out_bytes_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let (epi_off, epi_bytes, commit_pc, bulk_wait_pc, skip_label_pc) = match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_off,
            epi_bytes,
            commit_pc,
            bulk_wait_pc,
            skip_label_pc,
            ..
        } => (epi_off, epi_bytes, commit_pc, bulk_wait_pc, skip_label_pc),
        _ => (0u32, 0u32, 0usize, 0usize, 0usize),
    };
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert(ctx.lines()[commit_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BulkCommitGroup,
    }) && ctx.lines()[bulk_wait_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
    }) && commit_pc + 1 == bulk_wait_pc && bulk_wait_pc + 1 == skip_label_pc
        && plan.sym_at@[bulk_wait_pc as int] == plan.sym_at@[commit_pc as int]
        && plan.sym_at@[skip_label_pc as int] == plan.sym_at@[bulk_wait_pc as int]) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(!is_commit ==> pre.pending_stores.len() == 0) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
    }
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let post = lemma_epi_bulk_commit_or_wait(cc, pre, is_commit);
    let g2 = if is_commit {
        WgGhost { epi: EpiGhost { s2g_committed: true, ..g.epi }, ..g }
    } else {
        g
    };
    assert(cta_threads_well_formed(post)) by {
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(128 + 0int == 128);
        let _ = pre.threads[128 + 0int];
    }
    lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
    assert(is_commit ==> post.pending_stores.len() == 1 && post.pending_stores[0]
        == PendingTmaStore { group_id: Some(0nat), ..pre.pending_stores[0] }
        && spec_thread_bulk_group(post.next_bulk_group, 128nat) == 1nat) by {
        if is_commit {
            reveal(wg_cta_inv);
            reveal(wg_epi_inv);
            reveal(spec_bulk_commit_stores);
            reveal(spec_thread_bulk_group);
            assert(g.epi.s2g_issued && !g.epi.s2g_committed && !g.epi.s2g_retired
                && pre.pending_stores.len() == 1);
            assert(pre.pending_stores[0].group_id is None && pre.pending_stores[0].issuer == 128);
            assert(spec_thread_bulk_group(pre.next_bulk_group, 128nat) == 0);
            assert(post.next_bulk_group == pre.next_bulk_group.insert(128nat, 1nat));
            assert(spec_thread_bulk_group(post.next_bulk_group, 128nat) == 1nat);
            assert(post.pending_stores.len() == 1);
            assert(post.pending_stores[0] == PendingTmaStore {
                group_id: Some(0nat),
                ..pre.pending_stores[0]
            });
        }
    }
    assert(post.threads[128] == spec_with_pc(pre.threads[128], pre.threads[128].pc + 1));
    assert(plan.sym_at@[post.threads[128].pc as int] == plan.sym_at@[pre.threads[128].pc as int]);
    lemma_leader_event(ctx, plan, pre, post, g, g2);
    reveal(wg_cta_inv);
    (post, g2)
}

} // verus!
