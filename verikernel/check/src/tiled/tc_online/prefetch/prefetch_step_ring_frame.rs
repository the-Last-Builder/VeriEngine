//! Accumulator, epilogue, and event preservation across ring instructions.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_step_ring::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_ring_control::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::tma_epi_fence::*;
use super::tma_epi_types::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Only the wait predicate, clocks, barriers, and load queue can affect a ring step.
pub open spec fn pf_ring_data_frame(
    se: PfStepEnv,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
) -> bool {
    &&& 0 <= t < se.contexts.len()
    &&& sp.post.threads[t].r == sp.pre.threads[t].r
    &&& (cta_state_shapes(sp.pre, se.contexts.len()))
    &&& (cta_state_shapes(sp.post, se.contexts.len()))
    &&& (gp.g2 == (PrefetchGhost { ring: gp.g2.ring, th_wf_passed: gp.g2.th_wf_passed, ..gp.g }))
    &&& (gp.g2.ring.epi_arrived == gp.g.ring.epi_arrived && gp.g2.ring.cons_k == gp.g.ring.cons_k)
    &&& (sp.post.threads[t].pc == sp.pre.threads[t].pc + 1)
    &&& (sp.post.threads[t].f == sp.pre.threads[t].f && sp.post.threads[t].mem
        == sp.pre.threads[t].mem)
    &&& (forall|u: int|
        0 <= u < se.contexts.len() && u != t ==> sp.post.threads[u] == sp.pre.threads[u])
    &&& (sp.post.ideal_regs == sp.pre.ideal_regs && sp.post.packed_regs == sp.pre.packed_regs
        && sp.post.global_ideal == sp.pre.global_ideal && sp.post.events == sp.pre.events
        && sp.post.smem == sp.pre.smem && sp.post.smem_ideal == sp.pre.smem_ideal
        && sp.post.smem_last_write == sp.pre.smem_last_write && sp.post.smem_last_reads
        == sp.pre.smem_last_reads && sp.post.smem_tma_sync == sp.pre.smem_tma_sync
        && sp.post.smem_unpublished_generic == sp.pre.smem_unpublished_generic
        && sp.post.pending_stores == sp.pre.pending_stores && sp.post.pending_wgmmas
        == sp.pre.pending_wgmmas && sp.post.wgmma_seen_fence == sp.pre.wgmma_seen_fence
        && sp.post.wgmma_unfenced_f == sp.pre.wgmma_unfenced_f && sp.post.next_wgmma_group
        == sp.pre.next_wgmma_group && sp.post.next_bulk_group == sp.pre.next_bulk_group)
    &&& (forall|u: int, r: int|
        0 <= u < se.contexts.len() && 0 <= r < se.contexts.len() ==> sp.post.vclock[u][r]
            >= sp.pre.vclock[u][r])
    &&& (forall|u: int, mb: int, ep: nat|
        #![trigger tma_has_acquired(sp.pre.tma_acquired[u], mb, ep)]
        #![trigger tma_has_acquired(sp.post.tma_acquired[u], mb, ep)]
        0 <= u < se.contexts.len() && tma_has_acquired(sp.pre.tma_acquired[u], mb, ep)
            ==> tma_has_acquired(sp.post.tma_acquired[u], mb, ep))
    &&& (se.rc.lay.is_tma_epi() ==> {
        let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
        sp.post.barrier_phase_vclock.get((eb, 0nat)) == sp.pre.barrier_phase_vclock.get((eb, 0nat))
            && (forall|u: int|
            0 <= u < se.contexts.len() ==> sp.post.consumer_cursor[u].get(eb)
                == sp.pre.consumer_cursor[u].get(eb))
    })
}

proof fn lemma_pf_ring_chunk(
    rc: PfRingCtx,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
    pcs: (usize, usize),
    pos: (int, int),
)
    requires
        cta_state_shapes(sp.pre, 128),
        cta_state_shapes(sp.post, 128),
        0 <= t < 128,
        sp.pre.threads[t].pc < sp.post.threads[t].pc < pcs.0 < pcs.1,
        forall|u: int| 0 <= u < 128 && u != t ==> sp.post.threads[u] == sp.pre.threads[u],
        gp.g2.epi_fenced == gp.g.epi_fenced && gp.g2.th_ew_passed == gp.g.th_ew_passed,
        sp.post.smem == sp.pre.smem && sp.post.smem_ideal == sp.pre.smem_ideal,
        sp.post.smem_last_write == sp.pre.smem_last_write,
        sp.post.smem_tma_sync == sp.pre.smem_tma_sync,
        sp.post.smem_unpublished_generic == sp.pre.smem_unpublished_generic,
        forall|u: int, r: int|
            0 <= u < 128 && 0 <= r < 128 ==> sp.post.vclock[u][r] >= sp.pre.vclock[u][r],
        sp.post.barrier_phase_vclock.get((pf_epi_bar(&rc.l, rc.place, rc.lay), 0nat))
            == sp.pre.barrier_phase_vclock.get((pf_epi_bar(&rc.l, rc.place, rc.lay), 0nat)),
        pf_epi_st_chunk_ok(rc, gp.g, sp.pre, pcs.0, pcs.1, pos.0, pos.1),
    ensures
        pf_epi_st_chunk_ok(rc, gp.g2, sp.post, pcs.0, pcs.1, pos.0, pos.1),
{
    let (arrive, wait) = pcs;
    let (g_w, sc) = pos;
    reveal(pf_epi_st_chunk_ok);
    reveal(tma_epi_byte_causal_ok);
    let b = pf_epi_box(&rc.l, rc.place, rc.lay, rc.ctx0, (sc / 4) as nat);
    let fset = pf_fenced_set(gp.g.epi_fenced);
    assert forall|r: int, c: int|
        16 * g_w <= r < 16 * g_w + 16 && 16 * (sc % 4) <= c < 16 * (sc % 4) + 16 implies {
        let a = #[trigger] b.cell_addr(r, c);
        tma_epi_byte_causal_ok(sp.post, 0, 128, fset, g_w, a) && tma_epi_byte_causal_ok(
            sp.post,
            0,
            128,
            fset,
            g_w,
            a + 1,
        )
    } by {
        let a = b.cell_addr(r, c);
        assert(tma_epi_byte_causal_ok(sp.pre, 0, 128, fset, g_w, a));
        assert(tma_epi_byte_causal_ok(sp.pre, 0, 128, fset, g_w, a + 1));
    }
}

proof fn lemma_pf_ring_smem(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_ring_data_frame(se, gp, sp, t),
        pf_epi_tma_smem_inv(se, plan, gp.g, sp.pre),
        se.rc.lay == plan.lay,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        sp.post.threads[t].pc < plan.loop_exit_pc,
        plan.flavor is WgmmaTmaEpi ==> se.rc.lay.is_tma_epi() && se.contexts.len() == 128,
    ensures
        pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post),
{
    assert(pf_epi_tma_smem_inv(se, plan, gp.g2, sp.post)) by {
        if let PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_st_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_wait_pc,
            epi_br_pc,
            ..
        } = plan.flavor {
            let nb = se.rc.lay.n_blks as int;
            assert(plan.loop_exit_pc < epi_fence_pc < epi_arrive_pc < epi_wait_pc && epi_wait_pc + 1
                < epi_br_pc && epi_st_sites@.len() == 4 * nb && epi_cvt_sites@.len() == 16 * nb && (
            forall|sc: int|
                0 <= sc < 4 * nb ==> plan.loop_exit_pc < (#[trigger] epi_st_sites@[sc]).pc
                    < epi_fence_pc && (forall|ri: int|
                    0 <= ri < 4 ==> plan.loop_exit_pc < (#[trigger] epi_cvt_sites@[4 * sc + ri]).pc
                        < epi_st_sites@[sc].pc))) by {
                reveal(pf_epi_valid);
            }
            reveal(pf_epi_tma_smem_inv);
            assert(Seq::new(128, |u: int| sp.post.threads[u].pc > epi_arrive_pc) =~= Seq::new(
                128,
                |u: int| sp.pre.threads[u].pc > epi_arrive_pc,
            ));
            let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
            assert forall|g_w: int, sc: int|
                0 <= g_w < 4 && 0 <= sc
                    < gp.g2.epi_st_done[g_w] implies #[trigger] pf_epi_st_chunk_ok(
                se.rc,
                gp.g2,
                sp.post,
                epi_arrive_pc,
                epi_wait_pc,
                g_w,
                sc,
            ) by {
                lemma_pf_ring_chunk(se.rc, gp, sp, t, (epi_arrive_pc, epi_wait_pc), (g_w, sc));
            }
        } else {
            reveal(pf_epi_tma_smem_inv);
        }
    }

}

proof fn lemma_pf_ring_stores(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_ring_data_frame(se, gp, sp, t),
        pf_epi_inv(se, plan, gp.g, sp.pre),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        sp.post.threads[t].pc < plan.loop_exit_pc,
        plan.flavor is MmaScalarEpi ==> se.contexts.len() == 32,
    ensures
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
        pf_epi_scalar_inv(se, plan, gp.g2, sp.post),
{
    let pc = sp.pre.threads[t].pc;
    if let PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, epi_commit_pc, epi_bulk_wait_pc, .. } =
        plan.flavor {
        if t == 0 {
            let exit = plan.loop_exit_pc as nat;
            assert(exit < epi_commit_pc < epi_bulk_wait_pc && forall|k: int|
                0 <= k < epi_store_sites@.len() ==> (#[trigger] epi_store_sites@[k]).pc > exit) by {
                reveal(pf_epi_valid);
            }
            lemma_pf_tma_before_zero_le(epi_store_sites@, pc, exit);
            lemma_pf_tma_before_zero_le(epi_store_sites@, pc + 1, exit);
        }
    }
    lemma_pf_stores_frame(se, plan, gp, sp);
    assert(pf_epi_scalar_inv(se, plan, gp.g2, sp.post)) by {
        if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
            assert(forall|k: int|
                0 <= k < store_sites@.len() ==> (#[trigger] store_sites@[k]).pc > plan.loop_exit_pc)
                by {
                reveal(pf_epi_valid);
            }
            lemma_pf_scalar_before_zero_le(store_sites@, pc, plan.loop_exit_pc as nat);
            lemma_pf_scalar_before_zero_le(store_sites@, pc + 1, plan.loop_exit_pc as nat);
        }
        reveal(pf_epi_scalar_inv);
    }
}

/// Preserve accumulators, epilogue state and events for a ring instruction.
pub proof fn lemma_pf_ring_frame_acc_epi_ev(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_acc_inv(se, plan, gp.g, sp.pre),
        pf_epi_inv(se, plan, gp.g, sp.pre),
        pf_events_inv(se, plan, gp.g, sp.pre),
        gp.g.phase == 1 && pf_is_phase1_ring_pc(plan, sp.pre.threads[t].pc),
        pf_ring_data_frame(se, gp, sp, t),
        sp.post.pending_loads.len() > 0 ==> (forall|blk: int|
            0 <= blk < se.rc.lay.n_blks ==> !gp.g.epi_store_retired[blk]) && (forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> gp.g.scalar_stored[u] == 0),
    ensures
        pf_acc_inv(se, plan, gp.g2, sp.post),
        pf_epi_inv(se, plan, gp.g2, sp.post),
        pf_events_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let pc = sp.pre.threads[t].pc;
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    assert((se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 128 && 1 <= se.rc.lay.n_blks <= 4)
        && (!se.rc.lay.is_tma_epi() ==> se.rc.lay.num_threads == 32) && (plan.flavor is WgmmaTmaEpi)
        == se.rc.lay.is_tma_epi()) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    super::prefetch_step_pure::lemma_pf_compute_bounds(se, plan);
    assert((pc <= plan.wait_full_pc || pc == plan.arrive_empty_pc) && pc < plan.loop_exit_pc && pc
        + 1 < plan.loop_exit_pc && (pc < plan.loop_hdr_pc ==> pc + 1 < plan.loop_hdr_pc)) by {
        reveal(pf_pro_valid);
        if pc != plan.prod.wait_empty_pc && pc != plan.prod.a_pc && pc != plan.prod.b_pc && pc
            != plan.prod.expect_pc && pc != plan.wait_full_pc && pc != plan.arrive_empty_pc {
            let i = choose|i: int|
                0 <= i < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[i]).a_pc == pc
                    || plan.pro_slots@[i].b_pc == pc || plan.pro_slots@[i].expect_pc == pc);
            assert(plan.pro_slots@[i].expect_pc < plan.pro_join_pc);
        }
    }
    assert(pc < comp_lo || comp_hi < pc);
    assert(pf_acc_regs_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_regs_inv);
        assert forall|u: int|
            0 <= u < se.rc.lay.num_threads && (#[trigger] sp.post.threads[u]).pc
                >= plan.loop_hdr_pc implies sp.pre.threads[u].pc >= plan.loop_hdr_pc
            && sp.post.threads[u].f == sp.pre.threads[u].f by {}

    }
    assert(pf_acc_wgmma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
    }
    assert(pf_acc_mma_inv(se, plan, gp.g2, sp.post)) by {
        reveal(pf_acc_mma_inv);
    }

    lemma_pf_ring_smem(se, plan, gp, sp, t);
    lemma_pf_ring_stores(se, plan, gp, sp, t);
    lemma_pf_events_frame(se, plan, gp, sp);
}

/// Symbolic agreement update for `MbarrierWaitParity` writing `pred` (whose post-slot is `Unknown`).
pub(super) proof fn lemma_pf_sym_wait_pred(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
    pred: Pred,
)
    requires
        pf_sym_inv(se, plan, gp.g, sp.pre),
        gp.g.th_iter.len() == se.rc.lay.num_threads,
        0 <= t < se.rc.lay.num_threads as nat,
        gp.g2.th_iter == gp.g.th_iter && gp.g2.acc_steps == gp.g.acc_steps && gp.g2.acc_words
            == gp.g.acc_words && gp.g2.acc_ideals == gp.g.acc_ideals,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads && u != t ==> sp.post.threads[u] == sp.pre.threads[u]
                && sp.post.ideal_regs[u] == sp.pre.ideal_regs[u],
        sp.post.ideal_regs[t] == sp.pre.ideal_regs[t] && sp.post.global_ideal
            == sp.pre.global_ideal,
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        sp.post.threads[t].r == sp.pre.threads[t].r && sp.post.threads[t].rd == sp.pre.threads[t].rd
            && sp.post.threads[t].f == sp.pre.threads[t].f,
        sp.post.threads[t].p.len() == sp.pre.threads[t].p.len(),
        forall|i: int|
            0 <= i < sp.pre.threads[t].p.len() && i != pred.id as int ==> sp.post.threads[t].p[i]
                == sp.pre.threads[t].p[i],
        ({
            let pc = sp.pre.threads[t].pc as int;
            let s1 = plan.sym_at@[pc];
            let s2 = plan.sym_at@[pc + 1];
            &&& s2.r@ == s1.r@ && s2.rd@ == s1.rd@ && s2.f@ == s1.f@ && s2.p@.len() == s1.p@.len()
            &&& (forall|i: int|
                0 <= i < s1.p@.len() ==> s2.p@[i] == if i == pred.id as int {
                    PfSymPred::Unknown
                } else {
                    s1.p@[i]
                })
        }),
    ensures
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    lemma_pf_sym_extract(se, plan, gp.g, sp.pre, t);
    let pc = sp.pre.threads[t].pc as int;
    let ac = PfAgreeCtx {
        l: se.rc.l,
        place: se.rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(se.rc, gp.g2, t),
    };
    let iv = IdealValues { regs: sp.post.ideal_regs[t], words: sp.post.global_ideal };
    assert(plan.sym_at@[pc + 1].agrees(ac, sp.post.threads[t], iv)) by {
        reveal(PfSymFile::agrees);
        assert forall|i: int| 0 <= i < plan.sym_at@[pc + 1].f@.len() implies match pf_eval_f32(
            ac.ec,
            #[trigger] plan.sym_at@[pc + 1].f@[i],
        ) {
            Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits)
                && sp.post.threads[t].f[i] == Some(bits) && ideal_reg(
                sp.post.threads[t],
                iv,
                RegF32 { id: i as u32 },
            ) == Some(cut) && (plan.sym_at@[pc + 1].f@[i] matches PfSymF32::Acc(k) && (k as int)
                < ac.ec.acc_has_override.len() && ac.ec.acc_has_override[k as int] ==> iv.regs.get(
                i as u32,
            ) == Some(cut)),
            None => true,
        } by {
            assert(plan.sym_at@[pc].f@[i] == plan.sym_at@[pc + 1].f@[i]);
        }
    }
    lemma_pf_sym_frame_single(se, plan, gp, sp, t);
}

/// Consumer `arrive_empty_pc` step (any thread `t`).
pub proof fn lemma_pf_step_arrive_empty_cta(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len() && pre.threads[t].pc == plan.arrive_empty_pc,
    ensures
        pf_single_step(se, pre, res.0, t),
        pf_cta_inv(se, plan, res.1, res.0),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let pc = plan.arrive_empty_pc as int;
    assert(stgs >= 2 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_ring_entry(se, p, plan, g, pre, t);
    super::prefetch_step_pure::lemma_pf_compute_bounds(se, plan);
    assert(se.lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: plan.arrive_empty_target },
    }) && pf_mbar_matches(plan.sym_at@[pc], plan.arrive_empty_target, rc.lay.empty_region, 1, 8, 0)
        && pf_sym_subsumes(plan.sym_at@[pc], plan.sym_at@[pc + 1])) by {
        reveal(pf_loop_ctrl_valid);
    }
    let arr1 = Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g, pre, u));
    assert(!arr1[t] && g.ring.rem_arrive == count_unarrived(arr1, n)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_count_unarrived_flip(arr1, n, t);
    let s_prev = ((g.ring.cons_k - 1) as nat) % stgs;
    let lap_prev = ((g.ring.cons_k - 1) as nat) / stgs;
    let mb_e = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let mb_f = pf_full_bar(&rc.l, rc.place, rc.lay, s_prev);
    lemma_pf_sym_extract(se, plan, g, pre, t);
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    lemma_pf_resolve_mbar(se, plan.sym_at@[pc], g, pre.threads[t], iv, t);
    assert(resolve_mbar_target(&rc.l, rc.place, pre.threads[t], plan.arrive_empty_target) == Some(
        mb_e,
    ));
    lemma_pf_ring_previous(se, plan, g, pre, t);
    assert(tma_has_acquired(pre.tma_acquired[t], mb_f, lap_prev) && pre.vclock[t][t]
        >= g.ring.prev_end_vc[t] && (g.ring.rem_arrive == 1
        ==> pre.barrier_phase_vclock.dom().contains((mb_e, lap_prev)) && (forall|u: int|
        0 <= u < n && u != t ==> pre.barrier_phase_vclock[(mb_e, lap_prev)][u]
            >= #[trigger] g.ring.prev_end_vc[u]))) by {
        reveal(pf_ctrl_inv);
        if g.ring.rem_arrive == 1 {
            let u0: int = if t == 0 {
                1
            } else {
                0
            };
            assert(arr1[u0]);
            assert(!pf_th_needs_arrive(plan, g, pre, u0));
            assert forall|u: int| 0 <= u < n && u != t implies pre.barrier_phase_vclock[(
                mb_e,
                lap_prev,
            )][u] >= #[trigger] g.ring.prev_end_vc[u] by {
                assert(arr1[u]);
                assert(!pf_th_needs_arrive(plan, g, pre, u));
            }
        }
    }
    let (post, rs2) = lemma_pf_step_arrive_empty(se, g.ring, pre, t, plan.arrive_empty_target);
    let g2 = PrefetchGhost { ring: rs2, ..g };
    let sp = PfStepPair { pre, post };
    let gp = PfGhostPair { g, g2 };
    lemma_pf_done_c_prev(g.ring.cons_k, stgs);
    assert(pre.barriers[mb_e].generation == lap_prev) by {
        reveal(pf_ring_empty_bars);
    }
    lemma_pf_issue_frame(se, gp, sp, t, mb_e);
    assert(pf_slots_match_pc0(plan, g2, post)) by {
        if t == 0 {
            assert(pf_prod_k_next(plan, g2, post) == pf_prod_k_next(plan, g, pre));
        }
    }
    assert(pf_ring_progress(se, plan, gp, sp, t)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_ring_control(se, p, plan, gp, sp, t);
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    assert(post.pending_loads.len() > 0 ==> (forall|blk: int|
        0 <= blk < rc.lay.n_blks ==> !g.epi_store_retired[blk]) && (forall|u: int|
        0 <= u < n ==> g.scalar_stored[u] == 0)) by {
        reveal(pf_events_inv);
    }
    lemma_pf_ring_frame_acc_epi_ev(se, p, plan, gp, sp, t);
    (post, g2)
}

} // verus!
