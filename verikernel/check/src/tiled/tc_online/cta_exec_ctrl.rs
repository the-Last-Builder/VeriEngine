//! Isolated single-thread control-flow, `Reg32`, `Pred`, and `Reg64` CTA step
//! helpers (ZERO `TcSym*` and ZERO `tc_inv_*` in scope so Z3 stays under 200k).
pub use super::cta_exec_int::*;
use crate::model_proofs::counted_loop::core::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Bundled immutable environment for single-thread CTA step helpers (`<= 6` args).
pub ghost struct CtaStepEnv {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
}

impl CtaStepEnv {
    pub open spec fn step_single(self, pre: CtaState, post: CtaState, t: int) -> bool {
        cta_step_single_thread(
            &self.s,
            &self.l,
            &self.inp,
            self.place,
            self.lines,
            self.contexts,
            pre,
            post,
            t,
        )
    }
}

/// All non-thread, non-branch-history, non-register CTA fields preserved by a
/// pure single-thread instruction on thread `t`.
pub open spec fn cta_pure_frame(pre: CtaState, post: CtaState, t: int) -> bool {
    let n = pre.threads.len();
    &&& cta_state_shapes(post, n)
    &&& (forall|u: int|
        0 <= u < n && u != t ==> (#[trigger] post.threads[u]) == pre.threads[u]
            && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u] == pre.packed_regs[u])
    &&& post.events == pre.events && post.global_ideal == pre.global_ideal
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_tma_sync == pre.smem_tma_sync
    &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
    &&& post.barrier_phase_tma == pre.barrier_phase_tma
    &&& post.consumer_cursor == pre.consumer_cursor && post.vclock == pre.vclock
    &&& post.tma_acquired == pre.tma_acquired
    &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
    &&& post.next_bulk_group == pre.next_bulk_group
    &&& post.pending_wgmmas == pre.pending_wgmmas
    &&& post.next_wgmma_group == pre.next_wgmma_group
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
    &&& post.mma_ordinal == pre.mma_ordinal && post.wgmma_ordinal == pre.wgmma_ordinal
    &&& post.bar_epoch == pre.bar_epoch && post.wg_reg_cap == pre.wg_reg_cap
}

/// `cta_pure_frame` plus unchanged branch histories (for all non-`BranchIf` steps).
pub open spec fn cta_nonbranch_frame(pre: CtaState, post: CtaState, t: int) -> bool {
    &&& cta_pure_frame(pre, post, t)
    &&& post.block_branch_history == pre.block_branch_history
    &&& post.warp_branch_history == pre.warp_branch_history
    &&& post.wg_branch_history == pre.wg_branch_history
}

/// Helper: if `inst` touches no `RegF32`, `mark_unfenced_f` is the identity.
pub proof fn lemma_mark_unfenced_f_noop(unf: Seq<Set<u32>>, t: int, inst: KernelInst)
    requires
        forall|id: u32| !#[trigger] inst_touches_f(inst, id),
    ensures
        mark_unfenced_f(unf, t, inst) == unf,
{
    let wg = t / 128;
    if 0 <= wg < unf.len() {
        assert(unf[wg].union(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))) =~= unf[wg]);
        assert(mark_unfenced_f(unf, t, inst) =~= unf);
    }
}

/// Helper: if `inst` touches no `Reg32`, `mark_unfenced_r` is the identity.
pub proof fn lemma_mark_unfenced_r_noop(unf: Seq<Set<u32>>, t: int, inst: KernelInst)
    requires
        forall|id: u32| !#[trigger] inst_touches_r(inst, id),
    ensures
        mark_unfenced_r(unf, t, inst) == unf,
{
    let wg = t / 128;
    if 0 <= wg < unf.len() {
        assert(unf[wg].union(all_u32_set().filter(|id: u32| inst_touches_r(inst, id))) =~= unf[wg]);
        assert(mark_unfenced_r(unf, t, inst) =~= unf);
    }
}

/// Step a `FlatPtxLine::Label` on thread `t`.
pub proof fn lemma_exec_label(env: CtaStepEnv, pre: CtaState, t: int) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] is Label,
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let next_th = spec_with_pc(th, th.pc + 1);
    let post = CtaState { threads: pre.threads.update(t, next_th), ..pre };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    post
}

/// Step an unconditional `FlatPtxLine::Branch { target_label }` to `target_pc`.
pub proof fn lemma_exec_branch(env: CtaStepEnv, pre: CtaState, t: int, target_pc: nat) -> (post:
    CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        spec_labels_unique(env.lines),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        target_pc < env.lines.len(),
        match (env.lines[pre.threads[t].pc as int], env.lines[target_pc as int]) {
            (FlatPtxLine::Branch { target_label: l1 }, FlatPtxLine::Label { id: l2 }) => l1 == l2,
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(pre.threads[t], target_pc),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let lbl = env.lines[th.pc as int]->Branch_target_label;
    lemma_label_pc(env.lines, lbl, target_pc);
    let post = CtaState { threads: pre.threads.update(t, spec_with_pc(th, target_pc)), ..pre };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    post
}

/// Step a conditional `FlatPtxLine::BranchIf { pred, negated, target_label }`.
pub proof fn lemma_exec_branch_if(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    target_pc: nat,
    bit: bool,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        spec_labels_unique(env.lines),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        target_pc < env.lines.len(),
        match (env.lines[pre.threads[t].pc as int], env.lines[target_pc as int]) {
            (
                FlatPtxLine::BranchIf { pred, target_label: l1, .. },
                FlatPtxLine::Label { id: l2 },
            ) => l1 == l2 && spec_current_p(pre.threads[t], pred) == Ok(bit),
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_pure_frame(pre, post, t),
        ({
            let ln = env.lines[pre.threads[t].pc as int];
            let taken = if ln->BranchIf_negated {
                !bit
            } else {
                bit
            };
            let npc = if taken {
                target_pc
            } else {
                pre.threads[t].pc + 1
            };
            &&& post.threads[t] == spec_with_pc(pre.threads[t], npc)
            &&& post.block_branch_history == record_branch_history(
                env.lines,
                pre.block_branch_history,
                t,
                pre.threads[t].pc,
                taken,
                CollectiveScope::Block,
            )
            &&& post.warp_branch_history == record_branch_history(
                env.lines,
                pre.warp_branch_history,
                t,
                pre.threads[t].pc,
                taken,
                CollectiveScope::Warp,
            )
            &&& post.wg_branch_history == record_branch_history(
                env.lines,
                pre.wg_branch_history,
                t,
                pre.threads[t].pc,
                taken,
                CollectiveScope::Warpgroup,
            )
        }),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let ln = env.lines[th.pc as int];
    let lbl = ln->BranchIf_target_label;
    let taken = if ln->BranchIf_negated {
        !bit
    } else {
        bit
    };
    lemma_label_pc(env.lines, lbl, target_pc);
    let npc = if taken {
        target_pc
    } else {
        th.pc + 1
    };
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, npc)),
        block_branch_history: record_branch_history(
            env.lines,
            pre.block_branch_history,
            t,
            th.pc,
            taken,
            CollectiveScope::Block,
        ),
        warp_branch_history: record_branch_history(
            env.lines,
            pre.warp_branch_history,
            t,
            th.pc,
            taken,
            CollectiveScope::Warp,
        ),
        wg_branch_history: record_branch_history(
            env.lines,
            pre.wg_branch_history,
            t,
            th.pc,
            taken,
            CollectiveScope::Warpgroup,
        ),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    post
}

} // verus!
