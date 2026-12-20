//! Operational model of a branch or label.
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::WgLayout;
use crate::model_proofs::operational_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Deterministic existence + uniqueness of `cta_step_single_thread` for `Label`, `Branch`,
/// and `BranchIf` (including runtime `WaitReady` predicates where `sym.p[pred]` is `WaitReady`).
pub proof fn lemma_wg_ctrl_step_model(c: WgSymStepCtx, pre: CtaState, sym: WgSymFile) -> (post:
    CtaState)
    requires
        c.wf(pre),
        sym.matches_thread(c.env, pre.threads[c.t]),
        pre.threads[c.t].pc < c.lines.len(),
        match c.lines[pre.threads[c.t].pc as int] {
            FlatPtxLine::Label { .. } => true,
            FlatPtxLine::Branch { target_label } => spec_find_label(c.lines, target_label) is Some,
            FlatPtxLine::BranchIf { pred, target_label, .. } => {
                (pred.id as int) < pre.threads[c.t].p.len()
                    && pre.threads[c.t].p[pred.id as int] is Some && spec_find_label(
                    c.lines,
                    target_label,
                ) is Some
            },
            _ => false,
        },
    ensures
        ({
            let n = c.contexts.len();
            let th = pre.threads[c.t];
            let line = c.lines[th.pc as int];
            &&& cta_step_single_thread(
                &c.s,
                &c.l,
                &c.inp,
                c.place,
                c.lines,
                c.contexts,
                pre,
                post,
                c.t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &c.s,
                    &c.l,
                    &c.inp,
                    c.place,
                    c.lines,
                    c.contexts,
                    pre,
                    p2,
                    c.t,
                ) ==> p2 == post)
            &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
            &&& sym.matches_thread(c.env, post.threads[c.t])
            &&& post.threads[c.t].r == th.r && post.threads[c.t].rd == th.rd
            &&& post.threads[c.t].p == th.p && post.threads[c.t].f == th.f
            &&& post.threads[c.t].h == th.h && post.threads[c.t].mem == th.mem
            &&& (forall|u: int| 0 <= u < n && u != c.t ==> post.threads[u] == pre.threads[u])
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.events == pre.events && post.smem == pre.smem && post.smem_ideal
                == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads
                == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.next_bulk_group
                == pre.next_bulk_group
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.wgmma_unfenced_r
                == pre.wgmma_unfenced_r
            &&& post.bar_epoch == pre.bar_epoch && post.global_ideal == pre.global_ideal
            &&& match line {
                FlatPtxLine::Label { .. } => {
                    &&& post.threads[c.t].pc == th.pc + 1
                    &&& post.block_branch_history == pre.block_branch_history
                    &&& post.warp_branch_history == pre.warp_branch_history
                    &&& post.wg_branch_history == pre.wg_branch_history
                },
                FlatPtxLine::Branch { target_label } => {
                    &&& post.threads[c.t].pc == spec_find_label(c.lines, target_label)->Some_0
                    &&& post.block_branch_history == pre.block_branch_history
                    &&& post.warp_branch_history == pre.warp_branch_history
                    &&& post.wg_branch_history == pre.wg_branch_history
                },
                FlatPtxLine::BranchIf { pred, negated, target_label } => {
                    let pval = th.p[pred.id as int]->Some_0;
                    let taken = if negated {
                        !pval
                    } else {
                        pval
                    };
                    &&& post.threads[c.t].pc == (if taken {
                        spec_find_label(c.lines, target_label)->Some_0
                    } else {
                        th.pc + 1
                    })
                    &&& post.block_branch_history == record_branch_history(
                        c.lines,
                        pre.block_branch_history,
                        c.t,
                        th.pc,
                        taken,
                        CollectiveScope::Block,
                    )
                    &&& post.warp_branch_history == record_branch_history(
                        c.lines,
                        pre.warp_branch_history,
                        c.t,
                        th.pc,
                        taken,
                        CollectiveScope::Warp,
                    )
                    &&& post.wg_branch_history == record_branch_history(
                        c.lines,
                        pre.wg_branch_history,
                        c.t,
                        th.pc,
                        taken,
                        CollectiveScope::Warpgroup,
                    )
                },
                _ => false,
            }
        }),
{
    reveal(cta_step_single_thread);
    reveal(WgSymFile::matches_thread);
    let th = pre.threads[c.t];
    let line = c.lines[th.pc as int];
    let (next_th, nb, nw, nwg) = match line {
        FlatPtxLine::Label { .. } => (
            spec_with_pc(th, th.pc + 1),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::Branch { target_label } => (
            spec_with_pc(th, spec_find_label(c.lines, target_label)->Some_0),
            pre.block_branch_history,
            pre.warp_branch_history,
            pre.wg_branch_history,
        ),
        FlatPtxLine::BranchIf { pred, negated, target_label } => {
            let pval = th.p[pred.id as int]->Some_0;
            let taken = if negated {
                !pval
            } else {
                pval
            };
            (
                spec_with_pc(
                    th,
                    if taken {
                        spec_find_label(c.lines, target_label)->Some_0
                    } else {
                        th.pc + 1
                    },
                ),
                record_branch_history(
                    c.lines,
                    pre.block_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Block,
                ),
                record_branch_history(
                    c.lines,
                    pre.warp_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Warp,
                ),
                record_branch_history(
                    c.lines,
                    pre.wg_branch_history,
                    c.t,
                    th.pc,
                    taken,
                    CollectiveScope::Warpgroup,
                ),
            )
        },
        _ => (th, pre.block_branch_history, pre.warp_branch_history, pre.wg_branch_history),
    };
    assert(pre.events.update(c.t, pre.events[c.t]) =~= pre.events);
    assert(pre.ideal_regs.update(c.t, pre.ideal_regs[c.t]) =~= pre.ideal_regs);
    let post = CtaState {
        threads: pre.threads.update(c.t, next_th),
        block_branch_history: nb,
        warp_branch_history: nw,
        wg_branch_history: nwg,
        ..pre
    };
    assert(spec_state_well_formed(th));
    assert forall|u: int| 0 <= u < c.contexts.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
    post
}

} // verus!
