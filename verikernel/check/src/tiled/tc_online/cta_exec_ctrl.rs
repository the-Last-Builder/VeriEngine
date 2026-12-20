//! Isolated single-thread control-flow, `Reg32`, `Pred`, and `Reg64` CTA step
//! helpers (ZERO `TcSym*` and ZERO `tc_inv_*` in scope so Z3 stays under 200k).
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

/// Step a `Reg32` value-producing instruction (`ReadSpecial`, `MovU32`, `SmemBase`).
pub proof fn lemma_exec_u32_src(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: Reg32,
    val: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].r.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::ReadSpecial { dst_r, reg } => dst_r == dst && val == spec_read_special(
                env.contexts[t].coords,
                reg,
            ),
            KernelInst::MovU32 { dst_r, src_u32 } => dst_r == dst && spec_read_u32_operand(
                src_u32,
                pre.threads[t].r,
            ) == Ok(val),
            KernelInst::SmemBase { dst_r, region_id } => dst_r == dst
                && match placement::general_binding(&env.l, env.place, region_id) {
                Some(r) => val == r.base as int,
                None => false,
            },
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], dst.id, val),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == clear_packed_reg(pre.packed_regs[t], dst.id),
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let next_th = spec_with_pc(spec_set_r(th, dst.id, val), th.pc + 1);
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        packed_regs: pre.packed_regs.update(t, clear_packed_reg(pre.packed_regs[t], dst.id)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, t, inst);
    post
}

/// Step a `Reg32` ALU instruction (`Add/Sub/MulLo/MadLo/Shl/Shr/And/Xor/Selp`).
pub proof fn lemma_exec_u32_alu(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: Reg32,
    val: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].r.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => dst_r == dst && spec_eval_add_u32(
                pre.threads[t],
                lhs_r,
                rhs_u32,
            ) == Ok(val),
            KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => dst_r == dst && spec_eval_sub_u32(
                pre.threads[t],
                lhs_r,
                rhs_u32,
            ) == Ok(val),
            KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => dst_r == dst && spec_eval_mul_lo_u32(
                pre.threads[t],
                lhs_r,
                rhs_u32,
            ) == Ok(val),
            KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r == dst && spec_eval_mad_lo_u32(
                pre.threads[t],
                a_r,
                b_u32,
                c_r,
            ) == Ok(val),
            KernelInst::ShlB32 { dst_r, src_r, shift } => dst_r == dst && spec_eval_shl_b32(
                pre.threads[t],
                src_r,
                shift,
            ) == Ok(val),
            KernelInst::ShrU32 { dst_r, src_r, shift } => dst_r == dst && spec_eval_shr_u32(
                pre.threads[t],
                src_r,
                shift,
            ) == Ok(val),
            KernelInst::AndB32 { dst_r, src_r, mask } => dst_r == dst && spec_eval_and_b32(
                pre.threads[t],
                src_r,
                mask,
            ) == Ok(val),
            KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => dst_r == dst && spec_eval_xor_b32(
                pre.threads[t],
                lhs_r,
                rhs_u32,
            ) == Ok(val),
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => dst_r == dst && spec_eval_selp_u32(
                pre.threads[t],
                a_u32,
                b_u32,
                pred,
            ) == Ok(val),
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], dst.id, val),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == clear_packed_reg(pre.packed_regs[t], dst.id),
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let next_th = spec_with_pc(spec_set_r(th, dst.id, val), th.pc + 1);
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        packed_regs: pre.packed_regs.update(t, clear_packed_reg(pre.packed_regs[t], dst.id)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, t, inst);
    post
}

/// Step a `KernelInst::SetpU32` on thread `t`.
pub proof fn lemma_exec_setp_u32(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: Pred,
    bit: bool,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].p.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::SetpU32 { dst_p, op, lhs_r, rhs_u32 } => dst_p == dst && spec_eval_setp_u32(
                pre.threads[t],
                op,
                lhs_r,
                rhs_u32,
            ) == Ok(bit),
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_p(pre.threads[t], dst.id, bit),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let next_th = spec_with_pc(spec_set_p(th, dst.id, bit), th.pc + 1);
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, t, inst);
    post
}

/// Step a `Reg64` instruction (`LoadParamTensorMap`, `CvtU64U32`, `OrB64Imm`, `AddU64Imm`).
pub proof fn lemma_exec_u64(env: CtaStepEnv, pre: CtaState, t: int, dst: Reg64, val: int) -> (post:
    CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].rd.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::LoadParamTensorMap { dst_rd, param_id } => dst_rd == dst
                && env.contexts[t].params_u64.dom().contains(param_id) && val
                == env.contexts[t].params_u64[param_id] as int,
            KernelInst::CvtU64U32 { dst_rd, src_r } => dst_rd == dst && spec_current_r(
                pre.threads[t],
                src_r,
            ) == Ok(val),
            KernelInst::OrB64Imm { dst_rd, src_rd, imm64 } => dst_rd == dst && spec_eval_or_b64_imm(
                pre.threads[t],
                src_rd,
                imm64,
            ) == Ok(val),
            KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } => dst_rd == dst
                && spec_eval_add_u64_imm(pre.threads[t], lhs_rd, imm64) == Ok(val),
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_rd(pre.threads[t], dst.id, val),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == pre.wgmma_unfenced_f,
        post.wgmma_unfenced_r == mark_unfenced_r(
            pre.wgmma_unfenced_r,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    let next_th = spec_with_pc(spec_set_rd(th, dst.id, val), th.pc + 1);
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, t, inst);
    if !(inst is CvtU64U32) {
        lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    }
    post
}

} // verus!
