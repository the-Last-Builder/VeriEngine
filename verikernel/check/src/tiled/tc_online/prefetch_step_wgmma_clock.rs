//! The read timestamp for the warpgroup leader is bounded in every CTA execution prefix.
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn leader_reads_bounded(st: CtaState) -> bool {
    forall|a: int| #[trigger]
        st.smem_last_reads.dom().contains(a) && st.smem_last_reads[a].dom().contains(0nat)
            ==> st.smem_last_reads[a][0nat] <= st.vclock[0][0]
}

proof fn lemma_single_clock(se: PfStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(pre, 128),
        0 <= t < 128,
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            t,
        ),
    ensures
        post.smem_last_reads == pre.smem_last_reads,
        post.vclock[0][0] >= pre.vclock[0][0],
{
    reveal(cta_step_single_thread);
    assert(pre.vclock[0].len() == 128);
    if t == 0 {
        assert(post.vclock[0][0] >= pre.vclock[0][0]);
    } else {
        assert(post.vclock[0] == pre.vclock[0]);
    }
}

proof fn lemma_warp_clock(se: PfStepEnv, pre: CtaState, post: CtaState, g: int, pc: nat, a: int)
    requires
        se.contexts.len() == 128,
        cta_state_shapes(pre, 128),
        leader_reads_bounded(pre),
        cta_step_warp(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, se.contexts, pre, post, g, pc),
        post.smem_last_reads.dom().contains(a),
        post.smem_last_reads[a].dom().contains(0nat),
    ensures
        post.smem_last_reads[a][0nat] <= post.vclock[0][0],
{
    reveal(cta_step_warp);
    if g == 0 {
        lemma_vclock_join_ge_wf(pre.vclock, 0, 32, 128, 0, 0);
    }
    assert(post.vclock[0][0] >= pre.vclock[0][0]);
    if post.smem_last_reads[a][0nat] != post.vclock[0][0] {
        assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(
            0nat,
        ));
        assert(pre.smem_last_reads[a][0nat] == post.smem_last_reads[a][0nat]);
    }
}

proof fn lemma_group_clock(se: PfStepEnv, pre: CtaState, post: CtaState, g: int, pc: nat, a: int)
    requires
        cta_state_shapes(pre, 128),
        leader_reads_bounded(pre),
        cta_step_warpgroup(&se.rc.l, se.svc, se.c, se.rc.place, se.lines, pre, post, g, pc),
        post.smem_last_reads.dom().contains(a),
        post.smem_last_reads[a].dom().contains(0nat),
    ensures
        post.smem_last_reads[a][0nat] <= post.vclock[0][0],
{
    reveal(cta_step_warpgroup);
    assert(g == 0);
    lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    assert(post.vclock[0][0] >= pre.vclock[0][0]);
    if post.smem_last_reads[a][0nat] != post.vclock[0][0] {
        assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(
            0nat,
        ));
        assert(pre.smem_last_reads[a][0nat] == post.smem_last_reads[a][0nat]);
    }
}

proof fn lemma_clock_step(se: PfStepEnv, pre: CtaState, post: CtaState)
    requires
        se.contexts.len() == 128,
        leader_reads_bounded(pre),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
        ),
    ensures
        leader_reads_bounded(post),
{
    reveal(cta_step);
    let rc = se.rc;
    assert(cta_state_shapes(pre, 128));
    assert forall|t: int|
        0 <= t < 128 && #[trigger] cta_step_single_thread(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            t,
        ) implies post.smem_last_reads == pre.smem_last_reads && post.vclock[0][0]
        >= pre.vclock[0][0] by {
        lemma_single_clock(se, pre, post, t);
    }
    assert forall|idx: int, b: Seq<Seq<int>>, i: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&rc.s, &rc.l, pre, post, idx, b, i) implies post.smem_last_reads
        == pre.smem_last_reads && post.vclock == pre.vclock by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|idx: int, w: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &rc.s,
            &rc.l,
            &rc.inp,
            se.contexts,
            pre,
            post,
            idx,
            w,
        ) implies post.smem_last_reads == pre.smem_last_reads && post.vclock == pre.vclock by {
        reveal(cta_step_tma_retire);
    }
    lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    assert forall|a: int| #[trigger]
        post.smem_last_reads.dom().contains(a) && post.smem_last_reads[a].dom().contains(
            0nat,
        ) implies post.smem_last_reads[a][0nat] <= post.vclock[0][0] by {
        assert forall|idx: int, ch: u32, reads: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_service(
                &rc.s,
                &rc.l,
                &rc.inp,
                se.contexts,
                pre,
                post,
                idx,
                ch,
                reads,
            ) implies post.vclock == pre.vclock && pre.smem_last_reads.dom().contains(a)
            && post.smem_last_reads[a] == pre.smem_last_reads[a] by {
            reveal(cta_step_tma_service);
        }
        assert forall|g: int, pc: nat| #[trigger]
            cta_step_warp(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
                g,
                pc,
            ) implies post.smem_last_reads[a][0nat] <= post.vclock[0][0] by {
            lemma_warp_clock(se, pre, post, g, pc, a);
        }
        assert forall|g: int, pc: nat| #[trigger]
            cta_step_warpgroup(
                &rc.l,
                se.svc,
                se.c,
                rc.place,
                se.lines,
                pre,
                post,
                g,
                pc,
            ) implies post.smem_last_reads[a][0nat] <= post.vclock[0][0] by {
            lemma_group_clock(se, pre, post, g, pc, a);
        }
    }
}

/// Induct on the index so the same argument applies to every state of the trace.
pub(super) proof fn lemma_prefix_clock(
    se: PfStepEnv,
    p: &KernelProgram,
    states: Seq<CtaState>,
    i: int,
)
    requires
        se.contexts.len() == 128,
        0 <= i < states.len(),
        cta_prefix(&se.rc.s, p, &se.rc.l, &se.rc.inp, se.svc, se.c, se.contexts, se.rc.mem, states),
    ensures
        leader_reads_bounded(states[i]),
    decreases i,
{
    reveal(cta_prefix);
    if i > 0 {
        lemma_prefix_clock(se, p, states, i - 1);
        let env = PfStepEnv {
            rc: PfRingCtx { place: (se.svc.placements)(se.c), ..se.rc },
            lines: kernel_lines(p),
            ..se
        };
        lemma_clock_step(env, states[i - 1], states[i]);
    }
}

} // verus!
