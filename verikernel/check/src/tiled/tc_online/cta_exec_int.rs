//! Single-thread integer register and predicate steps.
use super::cta_exec_ctrl::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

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
