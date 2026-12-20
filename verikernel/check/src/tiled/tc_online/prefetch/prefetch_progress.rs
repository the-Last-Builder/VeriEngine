//! Induction over arbitrary CTA prefixes and construction of a finite terminal extension.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_progress_prefix::*;
use super::prefetch_progress_queues::*;
use super::prefetch_progress_rank::*;
use super::prefetch_progress_safe::*;
use super::prefetch_progress_schedule::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring_init::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

proof fn lemma_append_step(se: PfStepEnv, p: &KernelProgram, run: Seq<CtaState>, b: CtaState)
    requires
        se.lines == kernel_lines(p),
        se.rc.place == (se.svc.placements)(se.c),
        pf_prefix(se, p, run),
        run.len() > 0,
        pf_step(se, run.last(), b),
    ensures
        pf_prefix(se, p, run.push(b)),
        run.push(b).last() == b,
{
    reveal(cta_prefix);
    let next = run.push(b);
    assert(next[0] == run[0]);
    assert forall|k: int| 0 <= k && k + 1 < next.len() implies pf_step(
        se,
        #[trigger] next[k],
        next[k + 1],
    ) by {
        assert(next[k] == run[k]);
        if k + 1 < run.len() {
            assert(next[k + 1] == run[k + 1]);
        } else {
            assert(next[k] == run.last() && next[k + 1] == b);
        }
    }
}

proof fn lemma_prepend_step(se: PfStepEnv, a: CtaState, b: CtaState, tail: Seq<CtaState>)
    requires
        pf_step(se, a, b),
        cta_extension(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            b,
            tail,
        ),
    ensures
        cta_extension(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            a,
            seq![a] + tail,
        ),
{
    let ext = seq![a] + tail;
    assert(ext.last() == tail.last());
    assert forall|k: int| 0 <= k && k + 1 < ext.len() implies pf_step(
        se,
        #[trigger] ext[k],
        ext[k + 1],
    ) by {
        if k > 0 {
            assert(ext[k] == tail[k - 1] && ext[k + 1] == tail[k]);
        } else {
            assert(ext[0] == a && ext[1] == b);
        }
    }
}

/// Keep the growing prefix as evidence of reachability for collective steps.
/// The cost of the remaining thread instructions takes priority over queue work.
proof fn lemma_drain(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    run: Seq<CtaState>,
) -> (ext: Seq<CtaState>)
    requires
        pf_program(se, p, plan),
        pf_prefix(se, p, run),
        run.len() > 0,
    ensures
        cta_extension(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            run.last(),
            ext,
        ),
    decreases
            pf_sum(plan, run.last(), se.contexts.len()).0,
            pf_sum(plan, run.last(), se.contexts.len()).1,
            run.last().pending_loads.len(),
            pf_store_work(run.last()),
{
    let a = run.last();
    if cta_terminal(se.lines, a) {
        seq![a]
    } else {
        let g = lemma_prefix_inv(se, p, plan, run);
        let b = lemma_schedule(se, p, plan, g, a);
        lemma_append_step(se, p, run, b);
        let tail = lemma_drain(se, p, plan, run.push(b));
        lemma_prepend_step(se, a, b, tail);
        seq![a] + tail
    }
}

/// The checked instruction stream and placement must be those used by the prefix.
pub proof fn lemma_pf_cta_prefix_ok(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    run: Seq<CtaState>,
) -> (g: PrefetchGhost)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        program_valid(p, &se.rc.l),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        se.lines == kernel_lines(p),
        se.rc.place == (se.svc.placements)(se.c),
        cta_prefix(&se.rc.s, p, &se.rc.l, &se.rc.inp, se.svc, se.c, se.contexts, se.rc.mem, run),
    ensures
        run.len() >= 1,
        pf_cta_inv(se, plan, g, run.last()),
        cta_state_safe(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            run.last(),
        ),
        exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.rc.place,
                se.lines,
                se.contexts,
                run.last(),
                ext,
            ),
{
    let g = lemma_prefix_inv(se, p, plan, run);
    lemma_safe(se, p, plan, g, run.last());
    let ext = lemma_drain(se, p, plan, run);
    assert(cta_extension(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        run.last(),
        ext,
    ));
    g
}

} // verus!
