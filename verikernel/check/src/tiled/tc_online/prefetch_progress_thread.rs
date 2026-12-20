//! Per-thread preservation of the half register bank, barrier cursor and untouched bytes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_edges::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_h_bank(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    th: ThreadState,
    after: ThreadState,
)
    requires
        spec_step(lines, ctx, th) == StepOutcome::Next(after),
    ensures
        after.h.len() == th.h.len(),
{
}

proof fn lemma_thread_bank(se: PfStepEnv, sp: PfStepPair, t: int)
    requires
        pf_thread(se, sp.pre, sp.post, t),
        0 <= t < sp.pre.threads.len(),
    ensures
        sp.post.threads[t].h.len() == sp.pre.threads[t].h.len(),
{
    let th = sp.pre.threads[t];
    if let StepOutcome::Next(next) = spec_step(se.lines, se.contexts[t], th) {
        lemma_h_bank(se.lines, se.contexts[t], th, next);
    }
    reveal(cta_step_single_thread);
}

proof fn lemma_thread_cursor(se: PfStepEnv, sp: PfStepPair, t: int, eb: int)
    requires
        pf_thread(se, sp.pre, sp.post, t),
        cta_state_shapes(sp.pre, se.contexts.len()),
        se.contexts.len() == 128,
        pf_cursor_bound(sp.pre, eb),
    ensures
        pf_cursor_bound(sp.post, eb),
{
    let a = sp.pre;
    let b = sp.post;
    assert(0 <= t < 128) by {
        reveal(cta_step_single_thread);
    }
    reveal(cta_step_single_thread);
    if a.consumer_cursor[0].dom().contains(eb) {
        assert(a.barriers.dom().contains(eb));
        assert(spans_overlap(eb, 8, eb, 8));
    }
    if b.consumer_cursor[0] != a.consumer_cursor[0] {
        assert(t == 0);
        assert(b.consumer_cursor[0].dom().contains(eb) ==> b.consumer_cursor[0][eb]
            <= b.barriers[eb].generation);
    }
}

proof fn lemma_thread_byte(se: PfStepEnv, sp: PfStepPair, t: int, x: int)
    requires
        pf_thread(se, sp.pre, sp.post, t),
        pf_fresh(sp.pre, x),
    ensures
        pf_fresh(sp.post, x),
{
    reveal(spec_fence_next_unpub);
    reveal(spec_fence_next_last_write);
    reveal(cta_step_single_thread);
}

pub(super) proof fn lemma_thread_side(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_thread(se, sp.pre, sp.post, t),
    ensures
        pf_side(se, p, plan, sp.post),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_single_scope(se, sp, t);
    lemma_scope(se, p, plan, g, a, t);
    lemma_thread_edge(se, p, plan, sp, t);
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
        lemma_pf_stage_order(se, plan);
        lemma_thread_cursor(se, sp, t, pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay));
        assert forall|w: int, sc: int, x: int| #[trigger]
            pf_future(se.rc, plan, b, w, sc, x) implies pf_fresh(b, x) by {
            let site = pf_st_sites(plan)[sc].pc;
            assert(plan.loop_exit_pc < site < plan.flavor->WgmmaTmaEpi_epi_fence_pc);
            assert(a.threads[32 * w].pc <= site);
            assert(pf_future(se.rc, plan, a, w, sc, x));
            lemma_thread_byte(se, sp, t, x);
        }
    } else {
        lemma_thread_bank(se, sp, t);
        assert forall|u: int| 0 <= u < se.contexts.len() implies (#[trigger] b.threads[u]).h.len()
            == p.reg_h_count by {
            assert(a.threads[u].h.len() == p.reg_h_count);
        }
    }
}

} // verus!
