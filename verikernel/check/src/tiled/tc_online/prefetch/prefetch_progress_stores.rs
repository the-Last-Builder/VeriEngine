//! Publication and register bounds for epilogue instructions and store snapshots.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_progress_regs::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_bulk::*;
use super::prefetch_step_epi_operands::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_scalar::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use super::prefetch_step_epi_tma::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_at_bulk(plan: &PrefetchPlan, pc: nat) -> bool {
    plan.flavor is WgmmaTmaEpi && pc == plan.flavor->WgmmaTmaEpi_epi_bulk_wait_pc
}

pub(super) proof fn lemma_published(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_reached(se, p, plan, g, a),
        plan.flavor is WgmmaTmaEpi,
        g.phase == 1,
        pf_leader_ready(plan.flavor->WgmmaTmaEpi_epi_wait_pc, g, a),
    ensures
        g.ring.epi_arrived == 128,
        forall|t: int|
            0 <= t < 128 ==> (#[trigger] a.threads[t]).pc > plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
        forall|w: int| 0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) == 4 * plan.lay.n_blks,
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_stage_order(se, plan);
    let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    assert(a.consumer_cursor[0].dom().contains(eb) && a.consumer_cursor[0][eb] == 1) by {
        reveal(pf_epi_tma_smem_inv);
    }
    assert(g.ring.epi_arrived == 128) by {
        reveal(pf_ring_bar_vis);
    }
    reveal(pf_epi_tma_smem_inv);
    let ar = Seq::new(128, |t: int| a.threads[t].pc > ap);
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] a.threads[t]).pc > ap by {
        lemma_count_unarrived_bound(ar, 128, t);
    }
    assert forall|w: int| 0 <= w < 4 implies (#[trigger] g.epi_st_done[w]) == 4
        * plan.lay.n_blks by {
        let sc = g.epi_st_done[w] as int;
        if sc < 4 * plan.lay.n_blks {
            assert(pf_st_sites(plan)[sc].pc < ap);
            assert(a.threads[32 * w + 0].pc <= pf_st_sites(plan)[sc].pc);
        }
    }
}

pub(super) proof fn lemma_pending_store(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    i: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= i < a.pending_stores.len(),
    ensures
        g.phase == 1,
        plan.flavor is WgmmaTmaEpi,
        forall|w: int| 0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) == 4 * plan.lay.n_blks,
        a.pending_stores[i].issuer == 0,
        pf_at_bulk(plan, a.threads[0].pc) ==> a.pending_stores[i].group_id == Some(0nat)
            && spec_thread_bulk_group(a.next_bulk_group, 0) == 1,
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_queue_entry(se, plan, g, a, i);
    lemma_pf_stores(se, plan, g, a);
    lemma_pf_stage_order(se, plan);
    let f = plan.flavor;
    if a.threads[0].pc <= f->WgmmaTmaEpi_epi_br_pc {
        lemma_pf_tma_before_zero_le(
            f->WgmmaTmaEpi_epi_store_sites@,
            a.threads[0].pc,
            f->WgmmaTmaEpi_epi_br_pc as nat,
        );
    }
    lemma_published(se, p, plan, g, a);
}

pub(super) proof fn lemma_bulk_site(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        0 <= t < se.contexts.len(),
        pf_at_bulk(plan, a.threads[t].pc),
    ensures
        t == 0,
        g.phase == 1,
        se.lines[a.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
        }),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_stage_order(se, plan);
    lemma_pf_leader(plan, se, g, a, t);
    reveal(pf_epi_valid);
}

pub(super) proof fn lemma_bulk_empty(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        0 <= t < se.contexts.len(),
        pf_at_bulk(plan, sp.pre.threads[t].pc),
        pf_thread(se, sp.pre, sp.post, t),
    ensures
        sp.pre.pending_stores.len() == 0,
{
    let a = sp.pre;
    lemma_bulk_site(se, p, plan, g, a, t);
    if a.pending_stores.len() > 0 {
        lemma_pending_store(se, p, plan, g, a, 0);
        assert(bulk_wait_ready(a.pending_stores, 0, 1, 0, false)) by {
            reveal(cta_step_single_thread);
        }
        assert(bulk_group_retired(a.pending_stores, 0, 0));
    }
}

proof fn lemma_store_regs(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, i: int)
    requires
        pf_program(se, p, plan),
        plan.flavor is WgmmaTmaEpi,
        0 <= i < plan.lay.n_blks,
    ensures
        ({
            let ts = pf_store_site(plan, i);
            &&& ts.desc_rd.id < p.reg_rd_count && ts.src_smem.id < p.reg_r_count
            &&& ts.n_coord.id < p.reg_r_count && ts.m_coord.id < p.reg_r_count
        }),
{
    lemma_pf_stage_order(se, plan);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let ts = pf_store_site(plan, i);
    lemma_memory_regs(se, p, ts.pc as nat);
    assert(se.lines[ts.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::TmaStoreS2G { desc_rd, src_smem, coords, .. },
    } && desc_rd == ts.desc_rd && src_smem == ts.src_smem && coords@ == seq![
        ts.n_coord,
        ts.m_coord,
    ]) by {
        reveal(pf_epi_valid);
        assert(plan.flavor->WgmmaTmaEpi_epi_store_sites@[i] == ts);
    }
    if let FlatPtxLine::Inst { inst: KernelInst::TmaStoreS2G { coords, .. } } =
        se.lines[ts.pc as int] {
        assert(coords@[0] == ts.n_coord && coords@[1] == ts.m_coord);
    }
}

pub(super) proof fn lemma_store_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_reached(se, p, plan, g, a),
        g.phase == 1,
        0 <= t < se.contexts.len(),
        pf_is_epi_tma_single_pc(plan, a.threads[t].pc) || pf_is_epi_scalar_pc(
            plan,
            a.threads[t].pc,
        ),
        pf_at_bulk(plan, a.threads[t].pc) ==> a.pending_stores.len() == 0,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    lemma_pc_bounds(se, p, plan, g, a);
    let pc = a.threads[t].pc;
    if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
        lemma_memory_regs(se, p, pc);
        let k = choose|k: int| 0 <= k < store_sites@.len() && (#[trigger] store_sites@[k]).pc == pc;
        assert(se.lines[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { .. },
        }) by {
            reveal(pf_epi_valid);
        }
    } else {
        lemma_pf_stage_order(se, plan);
        let sites = plan.flavor->WgmmaTmaEpi_epi_store_sites@;
        assert forall|k: int| 0 <= k < sites.len() && (#[trigger] sites[k]).pc == pc implies {
            let ts = sites[k];
            &&& ts.desc_rd.id < p.reg_rd_count && ts.src_smem.id < p.reg_r_count
            &&& ts.n_coord.id < p.reg_r_count && ts.m_coord.id < p.reg_r_count
            &&& forall|w: int| 0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) >= 4 * k + 4
        } by {
            lemma_store_regs(se, p, plan, k);
            lemma_pf_leader(plan, se, g, a, t);
            lemma_published(se, p, plan, g, a);
        }
    }
    lemma_pf_epi_single_step(se, p, plan, g, a, t)
}

} // verus!
