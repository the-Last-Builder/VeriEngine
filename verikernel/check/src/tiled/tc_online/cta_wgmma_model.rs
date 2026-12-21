//! Pure model-level warpgroup (`cta_step_warpgroup`) lemmas for `WgmmaFence`,
//! `WgmmaCommitGroup`, `WgmmaWaitGroup(0)`, and retirement (parameterized by `wg`,
//! isolated from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving).
use super::cta_wgmma_frame::*;
pub use super::cta_wgmma_model_retire::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bundled immutable environment for pure warpgroup model lemmas (`<= 6` args).
pub ghost struct WgModelEnv {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub n: nat,
}

impl WgModelEnv {
    pub open spec fn step_wg(self, pre: CtaState, post: CtaState, wg: int, pc: nat) -> bool {
        cta_step_warpgroup(&self.l, self.svc, self.c, self.place, self.lines, pre, post, wg, pc)
    }
}

/// Shared CTA-field frame preserved by any `WgmmaMmaAsync{Ss,Rs}Bf16` issue on warpgroup `wg`.
pub open spec fn wg_issue_frame(pre: CtaState, post: CtaState, n: nat, wg: int, spc: nat) -> bool {
    &&& cta_state_shapes(post, n)
    &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events
        == pre.events
    &&& post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal
        == pre.smem_ideal
    &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
        == pre.smem_unpublished_generic
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
        == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
        == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
    &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
    &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
        == pre.wg_branch_history
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
        == pre.wgmma_unfenced_f
    &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group
        == pre.next_wgmma_group
    &&& post.wg_reg_cap == pre.wg_reg_cap
    &&& (forall|t: int|
        0 <= t < n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
            spec_with_pc(pre.threads[t], spc + 1)
        } else {
            pre.threads[t]
        }))
    &&& (forall|t: int, u: int| 0 <= t < n && 0 <= u < n ==> post.vclock[t][u] >= pre.vclock[t][u])
    &&& (forall|t: int, mb: int|
        0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(mb)
            ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
            >= pre.tma_acquired[t][mb])
    &&& post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1
    &&& post.pending_wgmmas.drop_last() =~= pre.pending_wgmmas
}

/// Extract PC advance and unchanged non-`wg` threads for any `cta_step_warpgroup`.
pub proof fn lemma_wg_step_pc_frame(
    env: WgModelEnv,
    pre: CtaState,
    post: CtaState,
    wg: int,
    pc: nat,
)
    requires
        cta_state_shapes(pre, env.n),
        env.step_wg(pre, post, wg, pc),
    ensures
        line_in_scope(env.lines[pc as int], CollectiveScope::Warpgroup),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        post.threads.len() == env.n,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc && post.threads[128
                * wg + lt].pc == pc + 1,
        forall|u: int|
            0 <= u < env.n && !(128 * wg <= u < 128 * wg + 128) ==> (#[trigger] post.threads[u])
                == pre.threads[u],
{
    reveal(cta_step_warpgroup);
    let leader = 128 * wg;
    match env.lines[pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending } } => {
            let cutoff = if pre.next_wgmma_group[wg] > max_pending as nat {
                (pre.next_wgmma_group[wg] - max_pending as nat) as nat
            } else {
                0nat
            };
            lemma_wg_retire_threads_len(pre.pending_wgmmas, wg, cutoff, pre.threads);
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads[128 * wg + lt]).pc
                == pc && post.threads[128 * wg + lt].pc == pc + 1 by {
                let wg_pre = pre.threads.subrange(leader, leader + 128);
                assert(wg_pre[lt] == pre.threads[leader + lt]);
            }
        },
        _ => {
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads[128 * wg + lt]).pc
                == pc && post.threads[128 * wg + lt].pc == pc + 1 by {
                let wg_pre = pre.threads.subrange(leader, leader + 128);
                assert(wg_pre[lt] == pre.threads[leader + lt]);
            }
        },
    }
}

pub(super) proof fn lemma_wg_retire_threads_len(
    pending: Seq<PendingWgmma>,
    wg: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
)
    ensures
        wgmma_retire_threads(pending, wg, cutoff, threads).len() == threads.len(),
        forall|u: int|
            0 <= u < threads.len() && !(128 * wg <= u < 128 * wg + 128) ==> wgmma_retire_threads(
                pending,
                wg,
                cutoff,
                threads,
            )[u] == #[trigger] threads[u],
    decreases pending.len(),
{
    if pending.len() > 0 {
        lemma_wg_retire_threads_len(pending.drop_last(), wg, cutoff, threads);
    }
}

/// Constructive existence and determinism of `WgmmaFence` on warpgroup `wg`.
pub proof fn lemma_wg_step_fence(env: WgModelEnv, pre: CtaState, wg: int, pc: nat) -> (post:
    CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
                && pre.wg_branch_history[128 * wg + lt] == pre.wg_branch_history[128 * wg],
    ensures
        env.step_wg(pre, post, wg, pc),
        forall|p2: CtaState| #[trigger] env.step_wg(pre, p2, wg, pc) ==> p2 == post,
        cta_state_shapes(post, env.n),
        post.wgmma_seen_fence == pre.wgmma_seen_fence.update(wg, true),
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f.update(wg, Set::empty()),
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r.update(wg, Set::empty()),
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        forall|t: int|
            0 <= t < env.n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
                spec_with_pc(pre.threads[t], pc + 1)
            } else {
                pre.threads[t]
            }),
        forall|t: int, u: int|
            0 <= t < env.n && 0 <= u < env.n ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events
            == pre.events,
        post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal
            == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history,
        post.wg_reg_cap == pre.wg_reg_cap,
{
    reveal(cta_step_warpgroup);
    let leader = 128 * wg;
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let post = CtaState {
        threads: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], pc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        wgmma_seen_fence: pre.wgmma_seen_fence.update(wg, true),
        wgmma_unfenced_f: pre.wgmma_unfenced_f.update(wg, Set::empty()),
        wgmma_unfenced_r: pre.wgmma_unfenced_r.update(wg, Set::empty()),
        ..pre
    };
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u]
        >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|t: int, mb: int|
        0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads.subrange(
        leader,
        leader + 128,
    )[lt]).pc == pc && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
        touch(pre.threads[128 * wg + lt]);
    }
    assert forall|f: spec_fn(int) -> ThreadState|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.threads by {
        assert(Seq::new(env.n, f) =~= post.threads);
    }
    assert forall|f: spec_fn(int) -> Seq<nat>|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.vclock by {
        assert(Seq::new(env.n, f) =~= post.vclock);
    }
    assert forall|f: spec_fn(int) -> Map<int, nat>|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.tma_acquired by {
        assert(Seq::new(env.n, f) =~= post.tma_acquired);
    }
    post
}

/// Constructive existence and determinism of `WgmmaCommitGroup` on warpgroup `wg`.
pub proof fn lemma_wg_step_commit(env: WgModelEnv, pre: CtaState, wg: int, pc: nat) -> (post:
    CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
                && pre.wg_branch_history[128 * wg + lt] == pre.wg_branch_history[128 * wg],
    ensures
        env.step_wg(pre, post, wg, pc),
        forall|p2: CtaState| #[trigger] env.step_wg(pre, p2, wg, pc) ==> p2 == post,
        cta_state_shapes(post, env.n),
        post.next_wgmma_group == pre.next_wgmma_group.update(wg, pre.next_wgmma_group[wg] + 1),
        post.pending_wgmmas == Seq::new(
            pre.pending_wgmmas.len(),
            |i: int|
                if pre.pending_wgmmas[i].warpgroup == wg as nat
                    && pre.pending_wgmmas[i].group_id is None {
                    PendingWgmma {
                        group_id: Some(pre.next_wgmma_group[wg]),
                        ..pre.pending_wgmmas[i]
                    }
                } else {
                    pre.pending_wgmmas[i]
                },
        ),
        forall|t: int|
            0 <= t < env.n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
                spec_with_pc(pre.threads[t], pc + 1)
            } else {
                pre.threads[t]
            }),
        forall|t: int, u: int|
            0 <= t < env.n && 0 <= u < env.n ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events
            == pre.events,
        post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal
            == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history,
        post.wg_reg_cap == pre.wg_reg_cap,
{
    reveal(cta_step_warpgroup);
    let leader = 128 * wg;
    let gid = pre.next_wgmma_group[wg];
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let committed = Seq::new(
        pre.pending_wgmmas.len(),
        |i: int|
            if pre.pending_wgmmas[i].warpgroup == wg as nat
                && pre.pending_wgmmas[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
            } else {
                pre.pending_wgmmas[i]
            },
    );
    let post = CtaState {
        threads: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], pc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            env.n,
            |t: int|
                if leader <= t < leader + 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: committed,
        next_wgmma_group: pre.next_wgmma_group.update(wg, gid + 1),
        ..pre
    };
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u]
        >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|t: int, mb: int|
        0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads.subrange(
        leader,
        leader + 128,
    )[lt]).pc == pc && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
        touch(pre.threads[128 * wg + lt]);
    }
    assert forall|f: spec_fn(int) -> ThreadState|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.threads by {
        assert(Seq::new(env.n, f) =~= post.threads);
    }
    assert forall|f: spec_fn(int) -> Seq<nat>|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.vclock by {
        assert(Seq::new(env.n, f) =~= post.vclock);
    }
    assert forall|f: spec_fn(int) -> Map<int, nat>|
        (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
    #[trigger] Seq::new(env.n, f)) == post.tma_acquired by {
        assert(Seq::new(env.n, f) =~= post.tma_acquired);
    }
    assert forall|f: spec_fn(int) -> PendingWgmma|
        (forall|k: int|
            0 <= k < pre.pending_wgmmas.len() ==> #[trigger] f(k) == committed[k]) implies (
    #[trigger] Seq::new(pre.pending_wgmmas.len(), f)) == committed by {
        assert(Seq::new(pre.pending_wgmmas.len(), f) =~= committed);
    }
    post
}

} // verus!
