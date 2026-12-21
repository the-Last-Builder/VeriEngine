//! Epilogue barrier polling, including both the retry and acquire outcomes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_sync::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_ring::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_sync::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_ring::*;
use super::prefetch_step_ring_frame::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use vstd::prelude::*;

verus! {

spec fn pf_poll(se: PfStepEnv, plan: &PrefetchPlan, t: int) -> PfWaitSite {
    PfWaitSite {
        t,
        target: plan.flavor->WgmmaTmaEpi_epi_wait_target,
        parity: ParityOperand::Imm { val: 0 },
        pred: plan.flavor->WgmmaTmaEpi_epi_wait_pred,
        addr: pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
        bit: 0,
    }
}

spec fn pf_poll_state(a: CtaState, w: PfWaitSite, passed: bool) -> CtaState {
    let inst = KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred };
    mbar_wait_post(
        a,
        w.t,
        a.threads[w.t],
        w.pred,
        w.addr,
        a.barriers[w.addr],
        0,
        false,
        inst,
        passed,
    )
}

spec fn pf_poll_ghost(g: PrefetchGhost, t: int, passed: bool) -> PrefetchGhost {
    PrefetchGhost { th_ew_passed: g.th_ew_passed.update(t, passed), ..g }
}

proof fn lemma_pf_poll_site(se: PfStepEnv, plan: &PrefetchPlan, t: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
    ensures
        ({
            let pc = plan.flavor->WgmmaTmaEpi_epi_wait_pc as int;
            let w = pf_poll(se, plan, t);
            &&& pf_wait_triple_ok(plan, se.lines, pc - 1, w.target, w.parity, w.pred)
            &&& pf_mbar_matches(
                plan.sym_at@[pc],
                w.target,
                plan.lay.epi_bar_region->Some_0,
                0,
                0,
                0,
            )
        }),
{
    reveal(pf_epi_valid);
}

proof fn lemma_pf_poll_input(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
    ensures
        ({
            let w = pf_poll(se, plan, t);
            let eb = w.addr;
            let pc = a.threads[t].pc as int;
            let s = plan.sym_at@[pc];
            let next = plan.sym_at@[pc + 1];
            &&& w.pred.id < a.threads[t].p.len()
            &&& a.barriers.dom().contains(eb)
            &&& (a.barrier_phase_vclock.dom().contains((eb, 0nat)) ==> a.barrier_phase_vclock[(
                eb,
                0nat,
            )].len() == 128)
            &&& next.r@ == s.r@ && next.rd@ == s.rd@ && next.f@ == s.f@ && next.p@.len()
                == s.p@.len()
            &&& (forall|j: int|
                0 <= j < s.p@.len() ==> next.p@[j] == if j == w.pred.id as int {
                    PfSymPred::Unknown
                } else {
                    s.p@[j]
                })
            &&& se.lines[pc] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: w.target,
                    parity: w.parity,
                    pred: w.pred,
                },
            })
            &&& resolve_mbar_target(&se.rc.l, se.rc.place, a.threads[t], w.target) == Some(eb)
        }),
{
    let w = pf_poll(se, plan, t);
    let eb = w.addr;
    let pc = a.threads[t].pc as int;
    let s = plan.sym_at@[pc];
    let next = plan.sym_at@[pc + 1];
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    lemma_pf_poll_site(se, plan, t);
    lemma_pf_epi_target(se, plan, g, a, t, w.target);
    lemma_pf_sym_extract(se, plan, g, a, t);
    assert(w.pred.id < a.threads[t].p.len()) by {
        reveal(PfSymFile::agrees);
    }
    assert(pf_sym_dims_ok(s, p) && pf_sym_dims_ok(next, p)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(next.r@ =~= s.r@);
    assert(next.rd@ =~= s.rd@);
    assert(next.f@ =~= s.f@);
    reveal(pf_ring_bar_vis);
    assert(barrier_visible_to(a, t, eb));
}

proof fn lemma_pf_poll_outcomes(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
    ensures
        ({
            let w = pf_poll(se, plan, t);
            let eb = w.addr;
            let pc = a.threads[t].pc as int;
            let s = plan.sym_at@[pc];
            let next = plan.sym_at@[pc + 1];
            &&& w.pred.id < a.threads[t].p.len()
            &&& a.barriers.dom().contains(eb)
            &&& (a.barrier_phase_vclock.dom().contains((eb, 0nat)) ==> a.barrier_phase_vclock[(
                eb,
                0nat,
            )].len() == 128)
            &&& next.r@ == s.r@ && next.rd@ == s.rd@ && next.f@ == s.f@ && next.p@.len()
                == s.p@.len()
            &&& (forall|j: int|
                0 <= j < s.p@.len() ==> next.p@[j] == if j == w.pred.id as int {
                    PfSymPred::Unknown
                } else {
                    s.p@[j]
                })
            &&& cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                a,
                pf_poll_state(a, w, false),
                t,
            )
            &&& cta_step(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.rc.place,
                se.lines,
                se.contexts,
                a,
                pf_poll_state(a, w, false),
            )
            &&& forall|b: CtaState| #[trigger]
                cta_step_single_thread(
                    &se.rc.s,
                    &se.rc.l,
                    &se.rc.inp,
                    se.rc.place,
                    se.lines,
                    se.contexts,
                    a,
                    b,
                    t,
                ) ==> b == pf_poll_state(a, w, false) || (g.ring.epi_arrived == 128 && b
                    == pf_poll_state(a, w, true))
        }),
{
    let w = pf_poll(se, plan, t);
    let eb = w.addr;
    lemma_pf_poll_input(se, p, plan, g, a, t);
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    assert((if a.consumer_cursor[t].dom().contains(eb) {
        a.consumer_cursor[t][eb]
    } else {
        0nat
    }) == 0) by {
        reveal(pf_epi_tma_smem_inv);
    }
    reveal(pf_ring_bar_vis);
    assert(barrier_visible_to(a, t, eb));
    lemma_pf_mbar_wait_core(se, a, w, 0, false, g.ring.epi_arrived == 128);
}

proof fn lemma_pf_poll_preserve(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    at: (int, bool),
)
    requires
        pf_epi_entry(se, p, plan, g, a, at.0),
        plan.flavor is WgmmaTmaEpi,
        a.threads[at.0].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
        at.1 ==> g.ring.epi_arrived == 128,
    ensures
        pf_cta_inv(
            se,
            plan,
            pf_poll_ghost(g, at.0, at.1),
            pf_poll_state(a, pf_poll(se, plan, at.0), at.1),
        ),
{
    let (t, passed) = at;
    let w = pf_poll(se, plan, t);
    let b = pf_poll_state(a, w, passed);
    let h = pf_poll_ghost(g, t, passed);
    let gp = PfGhostPair { g, g2: h };
    let sp = PfStepPair { pre: a, post: b };
    lemma_pf_poll_input(se, p, plan, g, a, t);
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_pf_stage_order(se, plan);
    assert(g.th_ew_passed.len() == 128) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_mbar_wait_mono(a, b, w, 0, false, passed);
    assert(cta_state_shapes(b, 128));
    lemma_pf_ring_change(se.rc, g.ring, sp);
    lemma_pf_sym_wait_pred(se, plan, gp, sp, t, w.pred);
    if passed {
        lemma_pf_all_fenced(se, plan, g, a);
    }
    assert(pf_publish_clocks(se.rc, plan, gp, sp));
    lemma_pf_kept_causal(plan, gp, sp);
    assert(pf_sync_changes(se, plan, gp, sp, t));
    lemma_pf_sync_finish(se, p, plan, gp, sp, t);
}

pub(super) proof fn lemma_pf_poll_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_epi_entry(se, p, plan, g, a, t),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
    ensures
        pf_ring_successor(se, plan, a, t, res.0, res.1),
{
    let w = pf_poll(se, plan, t);
    lemma_pf_poll_input(se, p, plan, g, a, t);
    lemma_pf_poll_outcomes(se, p, plan, g, a, t);
    lemma_pf_poll_preserve(se, p, plan, g, a, (t, false));
    if g.ring.epi_arrived == 128 {
        lemma_pf_poll_preserve(se, p, plan, g, a, (t, true));
    }
    assert forall|b: CtaState| #[trigger]
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            t,
        ) implies exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b) by {
        let passed = b != pf_poll_state(a, w, false);
        assert(pf_cta_inv(se, plan, pf_poll_ghost(g, t, passed), b));
    }
    (pf_poll_state(a, w, false), pf_poll_ghost(g, t, false))
}

} // verus!
