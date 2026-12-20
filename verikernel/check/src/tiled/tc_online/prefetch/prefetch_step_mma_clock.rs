//! The warp leader's read timestamps are bounded on every reachable CTA prefix.
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn leader_reads_ok(st: CtaState) -> bool {
    let reads = st.smem_last_reads;
    forall|a: int|
        reads.dom().contains(a) && #[trigger] reads[a].dom().contains(0nat) ==> reads[a][0nat]
            <= st.vclock[0][0]
}

proof fn lemma_thread_clock(se: PfStepEnv, sp: PfStepPair, t: int)
    requires
        se.contexts.len() == 32,
        cta_state_shapes(sp.pre, 32),
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
            t,
        ),
    ensures
        sp.post.smem_last_reads == sp.pre.smem_last_reads,
        sp.post.vclock[0][0] >= sp.pre.vclock[0][0],
{
    reveal(cta_step_single_thread);
    if t == 0 {
        let pc = sp.pre.threads[t].pc;
        if let FlatPtxLine::Inst { inst } = se.lines[pc as int] {
            if let KernelInst::MbarrierWaitParity { .. } = inst {
                // A successful wait joins the phase clock before ticking the lane.
                assert(sp.post.vclock[0][0] >= sp.pre.vclock[0][0]);
            }
        }
    }
}

proof fn lemma_warp_clock(se: PfStepEnv, sp: PfStepPair, gi: int, pc: nat)
    requires
        se.contexts.len() == 32,
        cta_state_shapes(sp.pre, 32),
        leader_reads_ok(sp.pre),
        cta_step_warp(
            &se.rc.l,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
            gi,
            pc,
        ),
    ensures
        leader_reads_ok(sp.post),
{
    let pre = sp.pre;
    let post = sp.post;
    lemma_vclock_join_ge_wf(pre.vclock, 0, 32, 32, 0, 0);
    reveal(cta_step_warp);
    assert(gi == 0);
    assert(post.vclock[0][0] == vclock_join_range(pre.vclock, 0, 32, 32)[0] + 1);
    let reads = post.smem_last_reads;
    assert forall|a: int|
        reads.dom().contains(a) && #[trigger] reads[a].dom().contains(0nat) implies reads[a][0nat]
        <= post.vclock[0][0] by {
        if reads[a][0nat] != post.vclock[0][0] {
            assert(pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(
                0nat,
            ));
            assert(reads[a][0nat] == pre.smem_last_reads[a][0nat]);
        }
    }
}

proof fn lemma_service_clock(
    se: PfStepEnv,
    sp: PfStepPair,
    idx: int,
    chunk: u32,
    events: Seq<MemoryEvent>,
)
    requires
        leader_reads_ok(sp.pre),
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            idx,
            chunk,
            events,
        ),
    ensures
        leader_reads_ok(sp.post),
{
    reveal(cta_step_tma_service);
    let reads = sp.post.smem_last_reads;
    assert forall|a: int|
        reads.dom().contains(a) && #[trigger] reads[a].dom().contains(0nat) implies reads[a][0nat]
        <= sp.post.vclock[0][0] by {
        assert(sp.pre.smem_last_reads.dom().contains(a) && reads[a] == sp.pre.smem_last_reads[a]);
    }
}

proof fn lemma_step_clock(se: PfStepEnv, sp: PfStepPair)
    requires
        se.contexts.len() == 32,
        leader_reads_ok(sp.pre),
        cta_step(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.svc,
            se.c,
            se.rc.place,
            se.lines,
            se.contexts,
            sp.pre,
            sp.post,
        ),
    ensures
        leader_reads_ok(sp.post),
{
    let rc = se.rc;
    let pre = sp.pre;
    let post = sp.post;
    reveal(cta_step);
    assert(cta_state_shapes(pre, 32));
    lemma_vclock_join_ge_wf(pre.vclock, 0, 32, 32, 0, 0);
    assert forall|t: int|
        0 <= t < 32 && #[trigger] cta_step_single_thread(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            t,
        ) implies leader_reads_ok(post) by {
        lemma_thread_clock(se, sp, t);
    }
    assert forall|gi: int, pc: nat| #[trigger]
        cta_step_warp(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            gi,
            pc,
        ) implies leader_reads_ok(post) by {
        lemma_warp_clock(se, sp, gi, pc);
    }
    assert forall|gi: int, pc: nat|
        !#[trigger] cta_step_warpgroup(
            &rc.l,
            se.svc,
            se.c,
            rc.place,
            se.lines,
            pre,
            post,
            gi,
            pc,
        ) by {
        reveal(cta_step_warpgroup);
    }
    assert forall|idx: int, chunk: u32, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &rc.s,
            &rc.l,
            &rc.inp,
            se.contexts,
            pre,
            post,
            idx,
            chunk,
            ev,
        ) implies leader_reads_ok(post) by {
        lemma_service_clock(se, sp, idx, chunk, ev);
    }
    assert forall|idx: int, b: Seq<Seq<int>>, v: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&rc.s, &rc.l, pre, post, idx, b, v) implies leader_reads_ok(
        post,
    ) by {
        reveal(cta_step_tma_store_read);
    }
    assert forall|idx: int, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &rc.s,
            &rc.l,
            &rc.inp,
            se.contexts,
            pre,
            post,
            idx,
            ev,
        ) implies leader_reads_ok(post) by {
        reveal(cta_step_tma_retire);
    }
}

pub(super) proof fn lemma_prefix_clock(
    se: PfStepEnv,
    p: &KernelProgram,
    states: Seq<CtaState>,
    k: int,
)
    requires
        se.contexts.len() == 32,
        0 <= k < states.len(),
        cta_prefix(&se.rc.s, p, &se.rc.l, &se.rc.inp, se.svc, se.c, se.contexts, se.rc.mem, states),
    ensures
        leader_reads_ok(states[k]),
    decreases k,
{
    reveal(cta_prefix);
    if k > 0 {
        lemma_prefix_clock(se, p, states, k - 1);
        let rc = PfRingCtx { place: (se.svc.placements)(se.c), ..se.rc };
        lemma_step_clock(
            PfStepEnv { rc, lines: kernel_lines(p), ..se },
            PfStepPair { pre: states[k - 1], post: states[k] },
        );
    }
}

/// Tighten the ghost upper bound to the physical clock before advancing.
/// No other ring field or byte of shared memory changes.
pub(super) proof fn lemma_bound_ring(rc: PfRingCtx, rs: PfRingState, pre: CtaState) -> (out:
    PfRingState)
    requires
        pf_ring_inv(rc, rs, pre),
        rs.cur_reading ==> rs.cur_read_vc <= pre.vclock[0][0] || leader_reads_ok(pre),
    ensures
        pf_ring_inv(rc, out, pre),
        out == (PfRingState { cur_read_vc: out.cur_read_vc, ..rs }),
        out.cur_reading ==> out.cur_read_vc <= pre.vclock[0][0],
{
    if rs.cur_reading && rs.cur_read_vc > pre.vclock[0][0] {
        let out = PfRingState { cur_read_vc: pre.vclock[0][0], ..rs };
        assert(pf_ring_bar_vis(rc, out, pre)) by {
            reveal(pf_ring_bar_vis);
        }
        assert(pf_ring_full_bars(rc, out, pre)) by {
            reveal(pf_ring_full_bars);
        }
        assert(pf_ring_empty_bars(rc, out, pre)) by {
            reveal(pf_ring_empty_bars);
        }
        assert(pf_ring_slots_tiles(rc, out, pre)) by {
            reveal(pf_ring_slots_tiles);
        }
        assert(pf_ring_slot_tracking(rc, out, pre)) by {
            reveal(pf_ring_slot_tracking);
            let reads = pre.smem_last_reads;
            assert forall|a: int, r: nat|
                reads.dom().contains(a) && #[trigger] reads[a].dom().contains(r) && r
                    == 0 implies reads[a][r] <= out.cur_read_vc by {
                assert(reads[a].dom().contains(0nat));
            }
        }
        out
    } else {
        rs
    }
}

} // verus!
