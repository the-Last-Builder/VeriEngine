//! Single-thread F32 move and predicate-select steps.
use super::cta_exec_ctrl::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Step a `KernelInst::MovF32` on thread `t`.
pub proof fn lemma_exec_mov_f32(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: RegF32,
    val: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].f.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::MovF32 { dst_f, src_f32 } => dst_f == dst && spec_read_f32_operand(
                src_f32,
                pre.threads[t].f,
            ) == Ok(val),
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_f(pre.threads[t], dst.id, val),
            pre.threads[t].pc + 1,
        ),
        ({
            let src = env.lines[pre.threads[t].pc as int]->Inst_inst->MovF32_src_f32;
            let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            post.ideal_regs[t] == replace_override(
                pre.ideal_regs[t],
                dst.id,
                operand_override(pre_iv, src),
            )
        }),
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == mark_unfenced_f(
            pre.wgmma_unfenced_f,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    assert(inst is MovF32);
    let src = inst->MovF32_src_f32;
    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let next_th = spec_with_pc(spec_set_f(th, dst.id, val), th.pc + 1);
    let next_iregs = replace_override(pre.ideal_regs[t], dst.id, operand_override(pre_iv, src));
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        ideal_regs: pre.ideal_regs.update(t, next_iregs),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        ..pre
    };
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    post
}

/// Step a `KernelInst::SelpF32` on thread `t`.
pub proof fn lemma_exec_selp_f32(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: RegF32,
    bit: bool,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        (dst.id as int) < pre.threads[t].f.len(),
        env.lines[pre.threads[t].pc as int] is Inst,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        match env.lines[pre.threads[t].pc as int]->Inst_inst {
            KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => dst_f == dst && spec_current_p(
                pre.threads[t],
                pred,
            ) == Ok(bit) && spec_read_f32_operand(a_f32, pre.threads[t].f) is Ok && spec_current_f(
                pre.threads[t],
                b_f,
            ) is Ok,
            _ => false,
        },
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        cta_nonbranch_frame(pre, post, t),
        ({
            let inst = env.lines[pre.threads[t].pc as int]->Inst_inst;
            let a_op = inst->SelpF32_a_f32;
            let b_r = inst->SelpF32_b_f;
            let val = if bit {
                spec_read_f32_operand(a_op, pre.threads[t].f)->Ok_0
            } else {
                spec_current_f(pre.threads[t], b_r)->Ok_0
            };
            let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            let ov = if bit {
                operand_override(pre_iv, a_op)
            } else {
                pre.ideal_regs[t].get(b_r.id)
            };
            &&& post.threads[t] == spec_with_pc(
                spec_set_f(pre.threads[t], dst.id, val),
                pre.threads[t].pc + 1,
            )
            &&& post.ideal_regs[t] == replace_override(pre.ideal_regs[t], dst.id, ov)
        }),
        post.packed_regs[t] == pre.packed_regs[t],
        post.wgmma_unfenced_f == mark_unfenced_f(
            pre.wgmma_unfenced_f,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        post.wgmma_unfenced_r == pre.wgmma_unfenced_r,
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    assert(inst is SelpF32);
    let a_op = inst->SelpF32_a_f32;
    let b_r = inst->SelpF32_b_f;
    let val = if bit {
        spec_read_f32_operand(a_op, th.f)->Ok_0
    } else {
        spec_current_f(th, b_r)->Ok_0
    };
    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let ov = if bit {
        operand_override(pre_iv, a_op)
    } else {
        pre.ideal_regs[t].get(b_r.id)
    };
    let next_th = spec_with_pc(spec_set_f(th, dst.id, val), th.pc + 1);
    let next_iregs = replace_override(pre.ideal_regs[t], dst.id, ov);
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        ideal_regs: pre.ideal_regs.update(t, next_iregs),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        ..pre
    };
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    post
}

} // verus!
