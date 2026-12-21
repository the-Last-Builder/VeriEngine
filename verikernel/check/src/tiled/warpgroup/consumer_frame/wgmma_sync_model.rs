//! Model-level warpgroup collective step lemmas (`WgmmaFence`, `WgmmaCommitGroup`,
//! `WgmmaWaitGroup(0)`, `SetMaxNReg(inc)`), isolated from `WgPlan` for fast SMT.
use super::wgmma_queue::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Untouched CTA state fields shared by all warpgroup collective WGMMA instructions.
pub open spec fn wg_collective_frame_unchanged(pre: CtaState, post: CtaState) -> bool {
    &&& post.packed_regs == pre.packed_regs && post.events == pre.events
    &&& post.global_ideal == pre.global_ideal && post.smem == pre.smem
    &&& post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
    &&& post.smem_tma_sync == pre.smem_tma_sync
    &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
    &&& post.barrier_phase_tma == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor && post.wg_reg_cap == pre.wg_reg_cap
    &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
    &&& post.next_bulk_group == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch
    &&& post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history
    &&& post.wg_branch_history == pre.wg_branch_history
}

proof fn lemma_wg_step_seq_ext(
    threads: Seq<ThreadState>,
    vclock: Seq<Seq<nat>>,
    acq: Seq<Map<int, nat>>,
)
    ensures
        forall|f: spec_fn(int) -> ThreadState|
            (forall|k: int| 0 <= k < threads.len() ==> #[trigger] f(k) == threads[k]) ==> (
            #[trigger] Seq::new(threads.len(), f)) == threads,
        forall|f: spec_fn(int) -> Seq<nat>|
            (forall|k: int| 0 <= k < vclock.len() ==> #[trigger] f(k) == vclock[k]) ==> (
            #[trigger] Seq::new(vclock.len(), f)) == vclock,
        forall|f: spec_fn(int) -> Map<int, nat>|
            (forall|k: int| 0 <= k < acq.len() ==> #[trigger] f(k) == acq[k]) ==> (
            #[trigger] Seq::new(acq.len(), f)) == acq,
{
    assert forall|f: spec_fn(int) -> ThreadState|
        (forall|k: int| 0 <= k < threads.len() ==> #[trigger] f(k) == threads[k]) implies (
    #[trigger] Seq::new(threads.len(), f)) == threads by {
        assert(Seq::new(threads.len(), f) =~= threads);
    }
    assert forall|f: spec_fn(int) -> Seq<nat>|
        (forall|k: int| 0 <= k < vclock.len() ==> #[trigger] f(k) == vclock[k]) implies (
    #[trigger] Seq::new(vclock.len(), f)) == vclock by {
        assert(Seq::new(vclock.len(), f) =~= vclock);
    }
    assert forall|f: spec_fn(int) -> Map<int, nat>|
        (forall|k: int| 0 <= k < acq.len() ==> #[trigger] f(k) == acq[k]) implies (
    #[trigger] Seq::new(acq.len(), f)) == acq by {
        assert(Seq::new(acq.len(), f) =~= acq);
    }
}

/// Existence and determinism of `WgmmaFence` on warpgroup `d.g`.
pub proof fn lemma_wg_model_fence(d: WgWgmmaDesc, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        d.spc < d.lines.len(),
        d.lines[d.spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }),
        forall|t: int|
            128 * d.g <= t < 128 * d.g + 128 ==> (#[trigger] pre.threads[t]).pc == d.spc
                && pre.wg_branch_history[t] == pre.wg_branch_history[128 * d.g],
    ensures
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
        forall|p2: CtaState| #[trigger]
            cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) ==> p2
                == post,
        cta_state_shapes(post, pre.threads.len()),
        wg_collective_frame_unchanged(pre, post),
        post.ideal_regs == pre.ideal_regs && post.smem_last_reads == pre.smem_last_reads,
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        post.wgmma_seen_fence == pre.wgmma_seen_fence.update(d.g, true),
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f.update(d.g, Set::empty()),
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r.update(d.g, Set::empty()),
        forall|u: int|
            0 <= u < pre.threads.len() && !(128 * d.g <= u < 128 * d.g + 128) ==> post.vclock[u]
                == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u],
        forall|t: int|
            0 <= t < pre.threads.len() ==> post.threads[t] == (if 128 * d.g <= t < 128 * d.g + 128 {
                spec_with_pc(pre.threads[t], d.spc + 1)
            } else {
                pre.threads[t]
            }),
        forall|u: int, r: int|
            0 <= u < pre.threads.len() && 0 <= r < pre.threads.len() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
        forall|u: int, mb: int|
            0 <= u < pre.threads.len() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                >= pre.tma_acquired[u][mb],
{
    let n = pre.threads.len();
    let leader = 128 * d.g;
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        wgmma_seen_fence: pre.wgmma_seen_fence.update(d.g, true),
        wgmma_unfenced_f: pre.wgmma_unfenced_f.update(d.g, Set::empty()),
        wgmma_unfenced_r: pre.wgmma_unfenced_r.update(d.g, Set::empty()),
        ..pre
    };
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_pre[lt]).pc == d.spc
            && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
            let _ = pre.threads[leader + lt];
        }
        lemma_wg_step_seq_ext(post.threads, post.vclock, post.tma_acquired);
    }
    assert forall|p2: CtaState| #[trigger]
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) implies p2
        == post by {
        reveal(cta_step_warpgroup);
        assert(p2.threads =~= post.threads && p2.vclock =~= post.vclock && p2.tma_acquired
            =~= post.tma_acquired);
    }
    assert forall|u: int, r: int| 0 <= u < n && 0 <= r < n implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        if leader <= u < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, u, r);
        }
    }
    assert forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        if leader <= u < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, u, mb);
        }
    }
    post
}

/// Existence and determinism of `WgmmaCommitGroup` on warpgroup `d.g`.
pub proof fn lemma_wg_model_commit(d: WgWgmmaDesc, pre: CtaState) -> (post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        d.spc < d.lines.len(),
        d.lines[d.spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }),
        forall|t: int|
            128 * d.g <= t < 128 * d.g + 128 ==> (#[trigger] pre.threads[t]).pc == d.spc
                && pre.wg_branch_history[t] == pre.wg_branch_history[128 * d.g],
    ensures
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
        forall|p2: CtaState| #[trigger]
            cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) ==> p2
                == post,
        cta_state_shapes(post, pre.threads.len()),
        wg_collective_frame_unchanged(pre, post),
        post.ideal_regs == pre.ideal_regs && post.smem_last_reads == pre.smem_last_reads,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
        post.next_wgmma_group == pre.next_wgmma_group.update(d.g, pre.next_wgmma_group[d.g] + 1),
        forall|u: int|
            0 <= u < pre.threads.len() && !(128 * d.g <= u < 128 * d.g + 128) ==> post.vclock[u]
                == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u],
        post.pending_wgmmas == Seq::new(
            pre.pending_wgmmas.len(),
            |i: int|
                if pre.pending_wgmmas[i].warpgroup == d.g as nat
                    && pre.pending_wgmmas[i].group_id is None {
                    PendingWgmma {
                        group_id: Some(pre.next_wgmma_group[d.g]),
                        ..pre.pending_wgmmas[i]
                    }
                } else {
                    pre.pending_wgmmas[i]
                },
        ),
        forall|t: int|
            0 <= t < pre.threads.len() ==> post.threads[t] == (if 128 * d.g <= t < 128 * d.g + 128 {
                spec_with_pc(pre.threads[t], d.spc + 1)
            } else {
                pre.threads[t]
            }),
        forall|u: int, r: int|
            0 <= u < pre.threads.len() && 0 <= r < pre.threads.len() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
        forall|u: int, mb: int|
            0 <= u < pre.threads.len() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                >= pre.tma_acquired[u][mb],
{
    let n = pre.threads.len();
    let leader = 128 * d.g;
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let gid = pre.next_wgmma_group[d.g];
    let committed = Seq::new(
        pre.pending_wgmmas.len(),
        |i: int|
            if pre.pending_wgmmas[i].warpgroup == d.g as nat
                && pre.pending_wgmmas[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
            } else {
                pre.pending_wgmmas[i]
            },
    );
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: committed,
        next_wgmma_group: pre.next_wgmma_group.update(d.g, gid + 1),
        ..pre
    };
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_pre[lt]).pc == d.spc
            && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
            let _ = pre.threads[leader + lt];
        }
        lemma_wg_step_seq_ext(post.threads, post.vclock, post.tma_acquired);
        assert forall|f: spec_fn(int) -> PendingWgmma|
            (forall|k: int| 0 <= k < committed.len() ==> #[trigger] f(k) == committed[k]) implies (
        #[trigger] Seq::new(committed.len(), f)) == committed by {
            assert(Seq::new(committed.len(), f) =~= committed);
        }
    }
    assert forall|p2: CtaState| #[trigger]
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) implies p2
        == post by {
        reveal(cta_step_warpgroup);
        assert(p2.threads =~= post.threads && p2.vclock =~= post.vclock && p2.tma_acquired
            =~= post.tma_acquired && p2.pending_wgmmas =~= post.pending_wgmmas);
    }
    assert forall|u: int, r: int| 0 <= u < n && 0 <= r < n implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        if leader <= u < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, u, r);
        }
    }
    assert forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        if leader <= u < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, u, mb);
        }
    }
    post
}

/// Existence, determinism, and clock/retirement witness for `WgmmaWaitGroup { max_pending: 0 }`.
pub proof fn lemma_wg_model_wait_zero(d: WgWgmmaDesc, pre: CtaState) -> (res: (CtaState, nat))
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        d.spc < d.lines.len(),
        d.lines[d.spc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
        }),
        forall|t: int|
            128 * d.g <= t < 128 * d.g + 128 ==> (#[trigger] pre.threads[t]).pc == d.spc
                && pre.wg_branch_history[t] == pre.wg_branch_history[128 * d.g],
    ensures
        ({
            let (post, clk_wg) = res;
            let n = pre.threads.len();
            let leader = 128 * d.g;
            let cutoff = pre.next_wgmma_group[d.g];
            let rt0 = wgmma_retire_threads(pre.pending_wgmmas, d.g, cutoff, pre.threads);
            let ri = wgmma_retire_ideals(pre.pending_wgmmas, d.g, cutoff, pre.ideal_regs);
            let rows = retired_wgmma_rows(pre.pending_wgmmas, d.g, cutoff);
            &&& cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) ==> p2
                    == post)
            &&& cta_state_shapes(post, n)
            &&& wg_collective_frame_unchanged(pre, post)
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
                && post.next_wgmma_group == pre.next_wgmma_group
            &&& (forall|u: int|
                0 <= u < n && !(leader <= u < leader + 128) ==> post.vclock[u] == pre.vclock[u]
                    && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& post.ideal_regs == ri
            &&& post.pending_wgmmas == pre.pending_wgmmas.filter(
                |p: PendingWgmma| !wgmma_is_retired(p, d.g, cutoff),
            )
            &&& post.smem_last_reads == record_smem_reads_rows(
                pre.smem_last_reads,
                rows,
                leader as nat,
                clk_wg,
            )
            &&& (forall|t: int|
                leader <= t < leader + 128 ==> (#[trigger] post.vclock[t])[leader] == clk_wg)
            &&& (forall|t: int|
                0 <= t < n ==> post.threads[t] == (if leader <= t < leader + 128 {
                    spec_with_pc(rt0[t], d.spc + 1)
                } else {
                    rt0[t]
                }))
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
        }),
{
    let n = pre.threads.len();
    let leader = 128 * d.g;
    let cutoff = pre.next_wgmma_group[d.g];
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, leader, leader);
    let clk_wg = vc_wg[leader] + 1;
    let vc_after = vc_wg.update(leader, clk_wg);
    let rt0 = wgmma_retire_threads(pre.pending_wgmmas, d.g, cutoff, pre.threads);
    let ri = wgmma_retire_ideals(pre.pending_wgmmas, d.g, cutoff, pre.ideal_regs);
    let rows = retired_wgmma_rows(pre.pending_wgmmas, d.g, cutoff);
    lemma_retire_lens(pre.pending_wgmmas, d.g, cutoff, pre.threads, pre.ideal_regs);
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(rt0[t], d.spc + 1)
                } else {
                    rt0[t]
                },
        ),
        ideal_regs: ri,
        smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, rows, leader as nat, clk_wg),
        vclock: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: pre.pending_wgmmas.filter(
            |p: PendingWgmma| !wgmma_is_retired(p, d.g, cutoff),
        ),
        ..pre
    };
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_pre[lt]).pc == d.spc
            && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
            let _ = pre.threads[leader + lt];
        }
        lemma_wg_step_seq_ext(post.threads, post.vclock, post.tma_acquired);
    }
    assert forall|p2: CtaState| #[trigger]
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) implies p2
        == post by {
        reveal(cta_step_warpgroup);
        assert(p2.threads =~= post.threads && p2.vclock =~= post.vclock && p2.tma_acquired
            =~= post.tma_acquired);
    }
    assert forall|u: int, r: int| 0 <= u < n && 0 <= r < n implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        if leader <= u < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, u, r);
        }
    }
    assert forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        if leader <= u < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, u, mb);
        }
    }
    (post, clk_wg)
}

} // verus!
