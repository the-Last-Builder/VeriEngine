//! Pure model-level warpgroup (`cta_step_warpgroup`) lemmas for `WgmmaFence`,
//! `WgmmaCommitGroup`, `WgmmaWaitGroup(0)`, and retirement (parameterized by `wg`,
//! isolated from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving).
use super::cta_wgmma_frame::*;
use super::cta_wgmma_spec::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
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
    &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events == pre.events
    &&& post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
    &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
    &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
    &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group == pre.next_wgmma_group
    &&& post.wg_reg_cap == pre.wg_reg_cap
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
        spec_with_pc(pre.threads[t], spc + 1)
    } else {
        pre.threads[t]
    }))
    &&& (forall|t: int, u: int| 0 <= t < n && 0 <= u < n ==> post.vclock[t][u] >= pre.vclock[t][u])
    &&& (forall|t: int, mb: int| 0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb])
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
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        post.threads.len() == env.n,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
            && post.threads[128 * wg + lt].pc == pc + 1,
        forall|u: int| 0 <= u < env.n && !(128 * wg <= u < 128 * wg + 128) ==>
            (#[trigger] post.threads[u]) == pre.threads[u],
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
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads[128 * wg + lt]).pc == pc
                && post.threads[128 * wg + lt].pc == pc + 1 by {
                let wg_pre = pre.threads.subrange(leader, leader + 128);
                assert(wg_pre[lt] == pre.threads[leader + lt]);
            }
        },
        _ => {
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads[128 * wg + lt]).pc == pc
                && post.threads[128 * wg + lt].pc == pc + 1 by {
                let wg_pre = pre.threads.subrange(leader, leader + 128);
                assert(wg_pre[lt] == pre.threads[leader + lt]);
            }
        },
    }
}

proof fn lemma_wg_retire_threads_len(
    pending: Seq<PendingWgmma>,
    wg: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
)
    ensures
        wgmma_retire_threads(pending, wg, cutoff, threads).len() == threads.len(),
        forall|u: int| 0 <= u < threads.len() && !(128 * wg <= u < 128 * wg + 128) ==>
            wgmma_retire_threads(pending, wg, cutoff, threads)[u] == threads[u],
    decreases pending.len(),
{
    if pending.len() > 0 {
        lemma_wg_retire_threads_len(pending.drop_last(), wg, cutoff, threads);
    }
}

/// Constructive existence and determinism of `WgmmaFence` on warpgroup `wg`.
pub proof fn lemma_wg_step_fence(env: WgModelEnv, pre: CtaState, wg: int, pc: nat) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
            && pre.wg_branch_history[128 * wg + lt] == pre.wg_branch_history[128 * wg],
    ensures
        env.step_wg(pre, post, wg, pc),
        forall|p2: CtaState| #[trigger] env.step_wg(pre, p2, wg, pc) ==> p2 == post,
        cta_state_shapes(post, env.n),
        post.wgmma_seen_fence == pre.wgmma_seen_fence.update(wg, true),
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f.update(wg, Set::empty()),
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r.update(wg, Set::empty()),
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        forall|t: int| 0 <= t < env.n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
            spec_with_pc(pre.threads[t], pc + 1)
        } else {
            pre.threads[t]
        }),
        forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events == pre.events,
        post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.wg_reg_cap == pre.wg_reg_cap,
{
    reveal(cta_step_warpgroup);
    let leader = 128 * wg;
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    let post = CtaState {
        threads: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { spec_with_pc(pre.threads[t], pc + 1) } else { pre.threads[t] }),
        vclock: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { acq_wg } else { pre.tma_acquired[t] }),
        wgmma_seen_fence: pre.wgmma_seen_fence.update(wg, true),
        wgmma_unfenced_f: pre.wgmma_unfenced_f.update(wg, Set::empty()),
        wgmma_unfenced_r: pre.wgmma_unfenced_r.update(wg, Set::empty()),
        ..pre
    };
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads.subrange(leader, leader + 128)[lt]).pc == pc
        && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
        let _ = pre.threads[128 * wg + lt];
    }
    assert forall|f: spec_fn(int) -> ThreadState| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.threads by { assert(Seq::new(env.n, f) =~= post.threads); }
    assert forall|f: spec_fn(int) -> Seq<nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.vclock by { assert(Seq::new(env.n, f) =~= post.vclock); }
    assert forall|f: spec_fn(int) -> Map<int, nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.tma_acquired by { assert(Seq::new(env.n, f) =~= post.tma_acquired); }
    post
}

/// Constructive existence and determinism of `WgmmaCommitGroup` on warpgroup `wg`.
pub proof fn lemma_wg_step_commit(env: WgModelEnv, pre: CtaState, wg: int, pc: nat) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup }),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
            && pre.wg_branch_history[128 * wg + lt] == pre.wg_branch_history[128 * wg],
    ensures
        env.step_wg(pre, post, wg, pc),
        forall|p2: CtaState| #[trigger] env.step_wg(pre, p2, wg, pc) ==> p2 == post,
        cta_state_shapes(post, env.n),
        post.next_wgmma_group == pre.next_wgmma_group.update(wg, pre.next_wgmma_group[wg] + 1),
        post.pending_wgmmas == Seq::new(
            pre.pending_wgmmas.len(),
            |i: int| if pre.pending_wgmmas[i].warpgroup == wg as nat && pre.pending_wgmmas[i].group_id is None {
                PendingWgmma { group_id: Some(pre.next_wgmma_group[wg]), ..pre.pending_wgmmas[i] }
            } else {
                pre.pending_wgmmas[i]
            },
        ),
        forall|t: int| 0 <= t < env.n ==> (#[trigger] post.threads[t]) == (if 128 * wg <= t < 128 * wg + 128 {
            spec_with_pc(pre.threads[t], pc + 1)
        } else {
            pre.threads[t]
        }),
        forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
            && post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events == pre.events,
        post.global_ideal == pre.global_ideal && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group,
        post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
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
        |i: int| if pre.pending_wgmmas[i].warpgroup == wg as nat && pre.pending_wgmmas[i].group_id is None {
            PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
        } else {
            pre.pending_wgmmas[i]
        },
    );
    let post = CtaState {
        threads: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { spec_with_pc(pre.threads[t], pc + 1) } else { pre.threads[t] }),
        vclock: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { acq_wg } else { pre.tma_acquired[t] }),
        pending_wgmmas: committed,
        next_wgmma_group: pre.next_wgmma_group.update(wg, gid + 1),
        ..pre
    };
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads.subrange(leader, leader + 128)[lt]).pc == pc
        && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
        let _ = pre.threads[128 * wg + lt];
    }
    assert forall|f: spec_fn(int) -> ThreadState| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.threads by { assert(Seq::new(env.n, f) =~= post.threads); }
    assert forall|f: spec_fn(int) -> Seq<nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.vclock by { assert(Seq::new(env.n, f) =~= post.vclock); }
    assert forall|f: spec_fn(int) -> Map<int, nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.tma_acquired by { assert(Seq::new(env.n, f) =~= post.tma_acquired); }
    assert forall|f: spec_fn(int) -> PendingWgmma| (forall|k: int| 0 <= k < pre.pending_wgmmas.len() ==> #[trigger] f(k) == committed[k])
        implies (#[trigger] Seq::new(pre.pending_wgmmas.len(), f)) == committed by { assert(Seq::new(pre.pending_wgmmas.len(), f) =~= committed); }
    post
}

/// Exact effect of `wgmma_retire_threads`, `wgmma_retire_ideals`, and `retired_wgmma_rows`
/// when every entry of `wg` in `pending` shares `d_ids` and satisfies `wgmma_is_retired`.
pub proof fn lemma_wg_retire_effect(
    pending: Seq<PendingWgmma>,
    wg: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
    ideals: Seq<Map<u32, Cut>>,
    d_ids: Set<u32>,
)
    requires
        0 <= wg && 128 * wg + 128 <= threads.len() && ideals.len() == threads.len(),
        forall|i: int| 0 <= i < pending.len() && (#[trigger] pending[i]).warpgroup == wg as nat ==> {
            let pw = pending[i];
            &&& wgmma_is_retired(pw, wg, cutoff)
            &&& pw.d_reg_ids == d_ids && pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_ids
                && pw.result_ideals[lt].dom() == d_ids)
        },
    ensures
        ({
            let rt = wgmma_retire_threads(pending, wg, cutoff, threads);
            let ri = wgmma_retire_ideals(pending, wg, cutoff, ideals);
            let rr = retired_wgmma_rows(pending, wg, cutoff);
            let wgp = wg_pending(pending, wg as nat);
            &&& rt.len() == threads.len() && ri.len() == ideals.len()
            &&& (forall|u: int| 0 <= u < threads.len() && !(128 * wg <= u < 128 * wg + 128) ==>
                rt[u] == threads[u] && ri[u] == ideals[u])
            &&& (forall|lt: int|
                #![trigger rt[128 * wg + lt]]
                #![trigger ri[128 * wg + lt]]
                0 <= lt < 128 ==> {
                    let t = 128 * wg + lt;
                    if wgp.len() == 0 {
                        rt[t] == threads[t] && ri[t] == ideals[t]
                    } else {
                        rt[t] == apply_one_wgmma_thread(threads[t], wgp.last().result_words[lt], d_ids)
                            && ri[t] == apply_one_wgmma_ideals(ideals[t], wgp.last().result_ideals[lt], d_ids)
                    }
                })
            &&& (forall|r: int| #[trigger] rr.contains(r) ==>
                exists|k: int| 0 <= k < wgp.len() && wgp[k].smem_rows.contains(r))
        }),
    decreases pending.len(),
{
    reveal(Seq::filter);
    if pending.len() > 0 {
        let prev = pending.drop_last();
        let last = pending.last();
        assert forall|i: int| 0 <= i < prev.len() && (#[trigger] prev[i]).warpgroup == wg as nat implies {
            let pw = prev[i];
            &&& wgmma_is_retired(pw, wg, cutoff)
            &&& pw.d_reg_ids == d_ids && pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_ids
                && pw.result_ideals[lt].dom() == d_ids)
        } by {
            assert(prev[i] == pending[i]);
        }
        lemma_wg_retire_effect(prev, wg, cutoff, threads, ideals, d_ids);
        let rt0 = wgmma_retire_threads(prev, wg, cutoff, threads);
        let ri0 = wgmma_retire_ideals(prev, wg, cutoff, ideals);
        let wgp0 = wg_pending(prev, wg as nat);
        if last.warpgroup == wg as nat {
            let _ = pending[pending.len() - 1];
            assert(wgmma_is_retired(last, wg, cutoff));
            assert(wg_pending(pending, wg as nat) =~= wgp0.push(last));
            assert(wg_pending(pending, wg as nat).last() == last);
            assert forall|lt: int| #![trigger rt0[128 * wg + lt]] #![trigger ri0[128 * wg + lt]] 0 <= lt < 128 implies {
                let t = 128 * wg + lt;
                apply_one_wgmma_thread(rt0[t], last.result_words[lt], d_ids)
                    == apply_one_wgmma_thread(threads[t], last.result_words[lt], d_ids)
                && apply_one_wgmma_ideals(ri0[t], last.result_ideals[lt], d_ids)
                    == apply_one_wgmma_ideals(ideals[t], last.result_ideals[lt], d_ids)
            } by {
                let t = 128 * wg + lt;
                let _ = last.result_words[lt];
                assert(apply_one_wgmma_thread(rt0[t], last.result_words[lt], d_ids).f
                    =~= apply_one_wgmma_thread(threads[t], last.result_words[lt], d_ids).f);
                assert(apply_one_wgmma_ideals(ri0[t], last.result_ideals[lt], d_ids)
                    =~= apply_one_wgmma_ideals(ideals[t], last.result_ideals[lt], d_ids));
            }
            assert forall|r: int| #[trigger] retired_wgmma_rows(pending, wg, cutoff).contains(r) implies
                exists|k: int| 0 <= k < wg_pending(pending, wg as nat).len()
                    && (#[trigger] wg_pending(pending, wg as nat)[k]).smem_rows.contains(r) by {
                if last.smem_rows.contains(r) {
                    assert(wg_pending(pending, wg as nat)[wgp0.len() as int] == last);
                } else {
                    assert(retired_wgmma_rows(prev, wg, cutoff).contains(r));
                    let k = choose|k: int| 0 <= k < wgp0.len() && wgp0[k].smem_rows.contains(r);
                    assert(wg_pending(pending, wg as nat)[k] == wgp0[k]);
                }
            }
        } else {
            assert(!wgmma_is_retired(last, wg, cutoff));
            assert(wg_pending(pending, wg as nat) =~= wgp0);
        }
    }
}

/// Constructive existence and determinism of `WgmmaWaitGroup { max_pending: 0 }` on warpgroup `wg`.
pub proof fn lemma_wg_step_wait0(env: WgModelEnv, pre: CtaState, wg: int, pc: nat) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= wg && 128 * wg + 128 <= env.n && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } }),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == pc
            && pre.wg_branch_history[128 * wg + lt] == pre.wg_branch_history[128 * wg],
    ensures
        env.step_wg(pre, post, wg, pc),
        forall|p2: CtaState| #[trigger] env.step_wg(pre, p2, wg, pc) ==> p2 == post,
        cta_state_shapes(post, env.n),
        ({
            let leader = 128 * wg;
            let cutoff = pre.next_wgmma_group[wg];
            let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
            let clk_wg = vc_wg[leader] + 1;
            let retired_rows = retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff);
            let rt0 = wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads);
            &&& (forall|t: int| 0 <= t < env.n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 128 {
                spec_with_pc(rt0[t], pc + 1)
            } else {
                rt0[t]
            }))
            &&& post.ideal_regs == wgmma_retire_ideals(pre.pending_wgmmas, wg, cutoff, pre.ideal_regs)
            &&& post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, retired_rows, leader as nat, clk_wg)
            &&& post.pending_wgmmas == pre.pending_wgmmas.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff))
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] post.vclock[leader + lt])[leader] == clk_wg)
            &&& (forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n ==> post.vclock[t][u] >= pre.vclock[t][u])
            &&& (forall|lt: int, u: int, v: int|
                #![trigger post.vclock[128 * wg + lt][v], pre.vclock[u][v]]
                0 <= lt < 128 && 128 * wg <= u < 128 * wg + 128 && 0 <= v < env.n ==>
                post.vclock[128 * wg + lt][v] >= pre.vclock[u][v])
            &&& (forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
                post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb])
            &&& post.next_wgmma_group == pre.next_wgmma_group && post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
            &&& post.packed_regs == pre.packed_regs && post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.wg_reg_cap == pre.wg_reg_cap
        }),
{
    reveal(cta_step_warpgroup);
    let leader = 128 * wg;
    let cutoff = pre.next_wgmma_group[wg];
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, env.n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, leader, leader);
    let clk_wg = vc_wg[leader] + 1;
    let vc_after = vc_wg.update(leader, clk_wg);
    let rt0 = wgmma_retire_threads(pre.pending_wgmmas, wg, cutoff, pre.threads);
    lemma_wg_retire_threads_len(pre.pending_wgmmas, wg, cutoff, pre.threads);
    lemma_wg_retire_ideals_len(pre.pending_wgmmas, wg, cutoff, pre.ideal_regs);
    let post = CtaState {
        threads: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { spec_with_pc(rt0[t], pc + 1) } else { rt0[t] }),
        ideal_regs: wgmma_retire_ideals(pre.pending_wgmmas, wg, cutoff, pre.ideal_regs),
        smem_last_reads: record_smem_reads_rows(
            pre.smem_last_reads,
            retired_wgmma_rows(pre.pending_wgmmas, wg, cutoff),
            leader as nat,
            clk_wg,
        ),
        vclock: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n, |t: int| if leader <= t < leader + 128 { acq_wg } else { pre.tma_acquired[t] }),
        pending_wgmmas: pre.pending_wgmmas.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff)),
        ..pre
    };
    assert forall|t: int, u: int| 0 <= t < env.n && 0 <= u < env.n implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, t, u);
        }
    }
    assert forall|lt: int, u: int, v: int|
        #![trigger post.vclock[128 * wg + lt][v], pre.vclock[u][v]]
        0 <= lt < 128 && 128 * wg <= u < 128 * wg + 128 && 0 <= v < env.n implies
        post.vclock[128 * wg + lt][v] >= pre.vclock[u][v] by {
        lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, env.n, u, v);
    }
    assert forall|t: int, mb: int| 0 <= t < env.n && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, t, mb);
        }
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.threads.subrange(leader, leader + 128)[lt]).pc == pc
        && pre.wg_branch_history[leader + lt] == pre.wg_branch_history[leader] by {
        let _ = pre.threads[128 * wg + lt];
    }
    assert(vc_after[leader] == clk_wg);
    assert forall|f: spec_fn(int) -> ThreadState| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.threads[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.threads by { assert(Seq::new(env.n, f) =~= post.threads); }
    assert forall|f: spec_fn(int) -> Seq<nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.vclock[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.vclock by { assert(Seq::new(env.n, f) =~= post.vclock); }
    assert forall|f: spec_fn(int) -> Map<int, nat>| (forall|k: int| 0 <= k < env.n ==> #[trigger] f(k) == post.tma_acquired[k])
        implies (#[trigger] Seq::new(env.n, f)) == post.tma_acquired by { assert(Seq::new(env.n, f) =~= post.tma_acquired); }
    assert forall|f: spec_fn(PendingWgmma) -> bool|
        (forall|p: PendingWgmma| #[trigger] f(p) == !wgmma_is_retired(p, wg, cutoff)) implies
        (#[trigger] pre.pending_wgmmas.filter(f)) == post.pending_wgmmas by {
        lemma_seq_filter_ext(pre.pending_wgmmas, f, |p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff));
    }
    post
}

proof fn lemma_seq_filter_ext<T>(s: Seq<T>, f1: spec_fn(T) -> bool, f2: spec_fn(T) -> bool)
    requires forall|x: T| #[trigger] f1(x) == f2(x),
    ensures s.filter(f1) == s.filter(f2),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        lemma_seq_filter_ext(s.drop_last(), f1, f2);
        assert(f1(s.last()) == f2(s.last()));
    }
}

proof fn lemma_wg_retire_ideals_len(
    pending: Seq<PendingWgmma>,
    wg: int,
    cutoff: nat,
    ideals: Seq<Map<u32, Cut>>,
)
    ensures
        wgmma_retire_ideals(pending, wg, cutoff, ideals).len() == ideals.len(),
    decreases pending.len(),
{
    if pending.len() > 0 {
        lemma_wg_retire_ideals_len(pending.drop_last(), wg, cutoff, ideals);
    }
}

} // verus!
