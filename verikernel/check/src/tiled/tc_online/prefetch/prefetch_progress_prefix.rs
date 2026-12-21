//! Induction on finite CTA runs, including every service and collective transition.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_async::*;
use super::prefetch_progress_group::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_thread::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_barsync::*;
use super::prefetch_step_frame::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

spec fn pf_bar_post(a: CtaState, n: nat, pc: nat) -> CtaState {
    CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(a.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(vclock_join_range(a.vclock, 0, n as int, n), t)),
        tma_acquired: Seq::new(n, |_: int| tma_acq_join_range(a.tma_acquired, 0, n as int)),
        bar_epoch: Seq::new(n, |t: int| a.bar_epoch[t] + 1),
        ..a
    }
}

spec fn preserved(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, b: CtaState) -> bool {
    &&& pf_side(se, p, plan, b)
    &&& exists|h: PrefetchGhost| pf_cta_inv(se, plan, h, b)
}

proof fn lemma_bar_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    pc: nat,
)
    requires
        pf_reached(se, p, plan, g, a),
        se.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int| 0 <= t < se.contexts.len() ==> (#[trigger] a.threads[t]).pc == pc,
    ensures
        preserved(se, p, plan, pf_bar_post(a, se.contexts.len(), pc)),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_scope(se, p, plan, g, a, 0);
    let (h, b) = lemma_pf_phase0_barsync(se, p, plan, g, a);
    assert(b == pf_bar_post(a, se.contexts.len(), pc));
    assert(pf_cta_inv(se, plan, h, b));
    if plan.flavor is WgmmaTmaEpi {
        assert forall|w: int, sc: int, x: int| #[trigger]
            pf_future(se.rc, plan, b, w, sc, x) implies pf_fresh(b, x) by {
            assert(a.threads[32 * w].pc == pc);
            assert(b.threads[32 * w].pc == pc + 1);
            assert(pf_future(se.rc, plan, a, w, sc, x));
        }
    } else {
        assert forall|t: int| 0 <= t < se.contexts.len() implies (#[trigger] b.threads[t]).h.len()
            == p.reg_h_count by {
            assert(a.threads[t].h.len() == p.reg_h_count);
        }
    }
}

proof fn lemma_advance(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    run: Seq<CtaState>,
    b: CtaState,
)
    requires
        run.len() > 0,
        pf_reached(se, p, plan, g, run.last()),
        pf_prefix(se, p, run),
        pf_step(se, run.last(), b),
    ensures
        preserved(se, p, plan, b),
{
    let a = run.last();
    let sp = PfStepPair { pre: a, post: b };
    let rc = se.rc;
    let n = se.contexts.len();
    assert(cta_state_shapes(b, n)) by {
        reveal(cta_step);
    }
    assert forall|t: int| #[trigger]
        cta_step_single_thread(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            t,
        ) implies preserved(se, p, plan, b) by {
        lemma_thread_inv(se, p, plan, g, sp, t);
        lemma_thread_side(se, p, plan, g, sp, t);
    }
    assert forall|pc: nat|
        pc < se.lines.len() && (#[trigger] se.lines[pc as int]) == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) && (forall|t: int| 0 <= t < n ==> (#[trigger] a.threads[t]).pc == pc) && b
            == pf_bar_post(a, n, pc) implies preserved(se, p, plan, b) by {
        lemma_bar_inv(se, p, plan, g, a, pc);
    }
    assert forall|i: int, ch: u32, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&rc.s, &rc.l, &rc.inp, se.contexts, a, b, i, ch, ev) implies preserved(
        se,
        p,
        plan,
        b,
    ) by {
        lemma_service_witness(se, sp, i, ch, ev);
        lemma_service_inv(se, p, plan, g, sp, (i, ch));
    }
    assert forall|i: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&rc.s, &rc.l, a, b, i, sb, si) implies preserved(
        se,
        p,
        plan,
        b,
    ) by {
        lemma_snapshot_witness(se, sp, i, sb, si);
        lemma_snapshot_inv(se, p, plan, g, sp, i);
        assert(pf_cta_inv(se, plan, g, b));
    }
    assert forall|i: int, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&rc.s, &rc.l, &rc.inp, se.contexts, a, b, i, ev) implies preserved(
        se,
        p,
        plan,
        b,
    ) by {
        lemma_retire_witness(se, sp, i, ev);
        lemma_retire_inv(se, p, plan, g, sp, i);
    }
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warp(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            a,
            b,
            w,
            pc,
        ) implies preserved(se, p, plan, b) by {
        assert(pf_warp(se, a, b, w, pc));
        lemma_warp_inv(se, p, plan, g, run, b);
    }
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warpgroup(&rc.l, se.svc, se.c, rc.place, se.lines, a, b, w, pc) implies preserved(
        se,
        p,
        plan,
        b,
    ) by {
        assert(pf_group(se, a, b, w, pc));
        lemma_group_inv(se, p, plan, g, run, b);
    }
    reveal(cta_step);
}

pub(super) proof fn lemma_prefix_inv(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    run: Seq<CtaState>,
) -> (g: PrefetchGhost)
    requires
        pf_program(se, p, plan),
        pf_prefix(se, p, run),
    ensures
        run.len() >= 1,
        pf_reached(se, p, plan, g, run.last()),
    decreases run.len(),
{
    reveal(cta_prefix);
    if run.len() == 1 {
        assert(spec_mem_well_formed(se.rc.mem)) by {
            reveal(binding);
        }
        lemma_pf_init_inv(se, p, plan);
        let a = run.last();
        assert(a == cta_initial(p, se.rc.mem, se.contexts.len()));
        lemma_pc_bounds(se, p, plan, pf_init_ghost(se.rc.lay), a);
        assert(a.consumer_cursor[0] == Map::<int, nat>::empty());
        assert(pf_side(se, p, plan, a));
        pf_init_ghost(se.rc.lay)
    } else {
        let prev = run.drop_last();
        assert forall|k: int| 0 <= k && k + 1 < prev.len() implies pf_step(
            se,
            #[trigger] prev[k],
            prev[k + 1],
        ) by {
            assert(prev[k] == run[k] && prev[k + 1] == run[k + 1]);
        }
        assert(prev[0] == run[0]);
        let g = lemma_prefix_inv(se, p, plan, prev);
        assert(prev.last() == run[run.len() - 2]);
        lemma_advance(se, p, plan, g, prev, run.last());
        choose|h: PrefetchGhost| pf_cta_inv(se, plan, h, run.last())
    }
}

} // verus!
