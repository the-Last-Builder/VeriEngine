//! Isolated single-thread F32 and `CvtRnBf16x2F32` CTA step helpers (ZERO
//! `TcSym*` and ZERO `tc_inv_*` in scope so Z3 stays under 200k).
use super::cta_exec_ctrl::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Helper: if `profile.allows(w0)` for some `w0`, then `spec_resolve_scalar(profile, req)`
/// succeeds with some `out` satisfying `profile.allows(out)`.
proof fn lemma_resolve_scalar_allows(profile: ScalarResult, req: int, w0: int) -> (out: int)
    requires
        profile.allows(w0),
    ensures
        spec_resolve_scalar(profile, req) == Ok(out),
        profile.allows(out),
{
    match profile {
        ScalarResult::Finite(codes) => {
            assert(codes.contains(w0));
            if codes.contains(req) {
                req
            } else {
                choose|y: int| codes.contains(y)
            }
        },
        _ => {
            assert(false);
            0
        },
    }
}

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

/// Step a binary F32 arithmetic instruction (`MaxF32`, `SubRnF32`, `MulRnF32`, `AddRnF32`)
/// given a witness `w0` allowed by its hardware `ScalarResult` profile and valid ideal inputs.
pub proof fn lemma_exec_f32_bin(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: RegF32,
    w0: int,
    res_ideal: Cut,
) -> (res: (CtaState, int))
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
        ({
            let th = pre.threads[t];
            let arch = env.contexts[t].target_arch;
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            match env.lines[th.pc as int]->Inst_inst {
                KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => match (
                    spec_current_f(th, lhs_f),
                    spec_current_f(th, rhs_f),
                    ideal_reg(th, iv, lhs_f),
                    ideal_reg(th, iv, rhs_f),
                ) {
                    (Ok(a), Ok(b), Some(ia), Some(ib)) => dst_f == dst && max_f32(
                        arch,
                        a,
                        b,
                    ).allows(w0) && res_ideal == (if ia.le(ib) {
                        ib
                    } else {
                        ia
                    }),
                    _ => false,
                },
                KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => match (
                    spec_current_f(th, lhs_f),
                    spec_current_f(th, rhs_f),
                    ideal_reg(th, iv, lhs_f),
                    ideal_reg(th, iv, rhs_f),
                ) {
                    (Ok(a), Ok(b), Some(ia), Some(ib)) => dst_f == dst && sub_rn_f32(
                        arch,
                        a,
                        b,
                    ).allows(w0) && res_ideal == ia.sub(ib),
                    _ => false,
                },
                KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 } => {
                    let ib = match rhs_f32 {
                        F32Operand::Reg { reg } => ideal_reg(th, iv, reg),
                        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => ideal_f32(
                            bits as int,
                            operand_override(iv, rhs_f32),
                        ),
                    };
                    match (
                        spec_current_f(th, lhs_f),
                        spec_read_f32_operand(rhs_f32, th.f),
                        ideal_reg(th, iv, lhs_f),
                        ib,
                    ) {
                        (Ok(a), Ok(b), Some(ia), Some(b_c)) => dst_f == dst && add_rn_f32(
                            arch,
                            a,
                            b,
                        ).allows(w0) && res_ideal == ia.add(b_c),
                        _ => false,
                    }
                },
                KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
                    let ib = match rhs_f32 {
                        F32Operand::Reg { reg } => ideal_reg(th, iv, reg),
                        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => ideal_f32(
                            bits as int,
                            operand_override(iv, rhs_f32),
                        ),
                    };
                    match (
                        spec_current_f(th, lhs_f),
                        spec_read_f32_operand(rhs_f32, th.f),
                        ideal_reg(th, iv, lhs_f),
                        ib,
                    ) {
                        (Ok(a), Ok(b), Some(ia), Some(b_c)) => dst_f == dst && mul_rn_f32(
                            arch,
                            a,
                            b,
                        ).allows(w0) && res_ideal == ia.mul(b_c),
                        _ => false,
                    }
                },
                _ => false,
            }
        }),
    ensures
        ({
            let (post, out) = res;
            let th = pre.threads[t];
            let inst = env.lines[th.pc as int]->Inst_inst;
            let next_th = ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_f(th, dst.id, out), th.pc + 1)
            };
            &&& env.step_single(pre, post, t)
            &&& (forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post)
            &&& cta_nonbranch_frame(pre, post, t)
            &&& post.threads[t] == next_th
            &&& post.ideal_regs[t] == pre.ideal_regs[t].insert(dst.id, res_ideal)
            &&& post.packed_regs[t] == pre.packed_regs[t]
            &&& post.wgmma_unfenced_f == mark_unfenced_f(pre.wgmma_unfenced_f, t, inst)
            &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r
            &&& (match inst {
                KernelInst::MaxF32 { lhs_f, rhs_f, .. } => max_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, lhs_f)->Ok_0,
                    spec_current_f(th, rhs_f)->Ok_0,
                ).allows(out),
                KernelInst::SubRnF32 { lhs_f, rhs_f, .. } => sub_rn_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, lhs_f)->Ok_0,
                    spec_current_f(th, rhs_f)->Ok_0,
                ).allows(out),
                KernelInst::AddRnF32 { lhs_f, rhs_f32, .. } => add_rn_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, lhs_f)->Ok_0,
                    spec_read_f32_operand(rhs_f32, th.f)->Ok_0,
                ).allows(out),
                KernelInst::MulRnF32 { lhs_f, rhs_f32, .. } => mul_rn_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, lhs_f)->Ok_0,
                    spec_read_f32_operand(rhs_f32, th.f)->Ok_0,
                ).allows(out),
                _ => false,
            })
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    reveal(spec_scalar_result);
    let prof = spec_scalar_result(inst, env.contexts[t].target_arch, th)->Ok_0;
    let out = lemma_resolve_scalar_allows(
        prof,
        (env.contexts[t].scalar_choices)(th.scalar_ordinal),
        w0,
    );
    let next_th = ThreadState {
        scalar_ordinal: th.scalar_ordinal + 1,
        ..spec_with_pc(spec_set_f(th, dst.id, out), th.pc + 1)
    };
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        ideal_regs: pre.ideal_regs.update(t, pre.ideal_regs[t].insert(dst.id, res_ideal)),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        ..pre
    };
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    (post, out)
}

/// Step a unary F32 approximation (`Ex2ApproxF32 { ftz: true }` or `RcpApproxFtzF32`).
pub proof fn lemma_exec_f32_unary(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: RegF32,
    w0: int,
    res_ideal: Cut,
) -> (res: (CtaState, int))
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
        ({
            let th = pre.threads[t];
            let arch = env.contexts[t].target_arch;
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            match env.lines[th.pc as int]->Inst_inst {
                KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } => match (
                    spec_current_f(th, src_f),
                    ideal_reg(th, iv, src_f),
                ) {
                    (Ok(x), Some(ix)) => dst_f == dst && ex2_approx_ftz_f32(arch, x).allows(w0)
                        && ix.wf() && res_ideal == ex2::exp2(ix),
                    _ => false,
                },
                KernelInst::RcpApproxFtzF32 { dst_f, src_f } => match (
                    spec_current_f(th, src_f),
                    ideal_reg(th, iv, src_f),
                ) {
                    (Ok(x), Some(ix)) => dst_f == dst && rcp_approx_ftz_f32(arch, x).allows(w0)
                        && ix.wf() && ix != Cut::point(0real) && res_ideal == Cut::point(1real).div(
                        ix,
                    ),
                    _ => false,
                },
                _ => false,
            }
        }),
    ensures
        ({
            let (post, out) = res;
            let th = pre.threads[t];
            let inst = env.lines[th.pc as int]->Inst_inst;
            let next_th = ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_f(th, dst.id, out), th.pc + 1)
            };
            &&& env.step_single(pre, post, t)
            &&& (forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post)
            &&& cta_nonbranch_frame(pre, post, t)
            &&& post.threads[t] == next_th
            &&& post.ideal_regs[t] == pre.ideal_regs[t].insert(dst.id, res_ideal)
            &&& post.packed_regs[t] == pre.packed_regs[t]
            &&& post.wgmma_unfenced_f == mark_unfenced_f(pre.wgmma_unfenced_f, t, inst)
            &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r
            &&& (match inst {
                KernelInst::Ex2ApproxF32 { src_f, ftz: true, .. } => ex2_approx_ftz_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, src_f)->Ok_0,
                ).allows(out),
                KernelInst::RcpApproxFtzF32 { src_f, .. } => rcp_approx_ftz_f32(
                    env.contexts[t].target_arch,
                    spec_current_f(th, src_f)->Ok_0,
                ).allows(out),
                _ => false,
            })
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    reveal(spec_scalar_result);
    let prof = spec_scalar_result(inst, env.contexts[t].target_arch, th)->Ok_0;
    let out = lemma_resolve_scalar_allows(
        prof,
        (env.contexts[t].scalar_choices)(th.scalar_ordinal),
        w0,
    );
    let next_th = ThreadState {
        scalar_ordinal: th.scalar_ordinal + 1,
        ..spec_with_pc(spec_set_f(th, dst.id, out), th.pc + 1)
    };
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        ideal_regs: pre.ideal_regs.update(t, pre.ideal_regs[t].insert(dst.id, res_ideal)),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        ..pre
    };
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    lemma_mark_unfenced_r_noop(pre.wgmma_unfenced_r, t, inst);
    (post, out)
}

/// Step a `KernelInst::CvtRnBf16x2F32` on thread `t`.
pub proof fn lemma_exec_cvt_bf16x2(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    dst: Reg32,
    w0: int,
) -> (res: (CtaState, int))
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
        ({
            let th = pre.threads[t];
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            match env.lines[th.pc as int]->Inst_inst {
                KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => match (
                    spec_current_f(th, hi_f),
                    spec_current_f(th, lo_f),
                    ideal_reg(th, iv, hi_f),
                    ideal_reg(th, iv, lo_f),
                ) {
                    (Ok(hi_b), Ok(lo_b), Some(_), Some(_)) => dst_r == dst && cvt_rn_bf16x2_f32(
                        env.contexts[t].target_arch,
                        hi_b,
                        lo_b,
                    ).allows(w0),
                    _ => false,
                },
                _ => false,
            }
        }),
    ensures
        ({
            let (post, out) = res;
            let th = pre.threads[t];
            let inst = env.lines[th.pc as int]->Inst_inst;
            let hi_f = inst->CvtRnBf16x2F32_hi_f;
            let lo_f = inst->CvtRnBf16x2F32_lo_f;
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            let hi_c = ideal_reg(th, iv, hi_f)->Some_0;
            let lo_c = ideal_reg(th, iv, lo_f)->Some_0;
            let next_th = ThreadState {
                scalar_ordinal: th.scalar_ordinal + 1,
                ..spec_with_pc(spec_set_r(th, dst.id, out), th.pc + 1)
            };
            &&& env.step_single(pre, post, t)
            &&& (forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post)
            &&& cta_nonbranch_frame(pre, post, t)
            &&& post.threads[t] == next_th
            &&& post.ideal_regs[t] == pre.ideal_regs[t]
            &&& post.packed_regs[t] == pre.packed_regs[t].insert((dst.id, 0int), lo_c).insert(
                (dst.id, 1int),
                hi_c,
            )
            &&& post.wgmma_unfenced_f == mark_unfenced_f(pre.wgmma_unfenced_f, t, inst)
            &&& post.wgmma_unfenced_r == mark_unfenced_r(pre.wgmma_unfenced_r, t, inst)
            &&& cvt_rn_bf16x2_f32(
                env.contexts[t].target_arch,
                spec_current_f(th, hi_f)->Ok_0,
                spec_current_f(th, lo_f)->Ok_0,
            ).allows(out)
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    assert(inst is CvtRnBf16x2F32);
    let hi_f = inst->CvtRnBf16x2F32_hi_f;
    let lo_f = inst->CvtRnBf16x2F32_lo_f;
    let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let hi_c = ideal_reg(th, iv, hi_f)->Some_0;
    let lo_c = ideal_reg(th, iv, lo_f)->Some_0;
    let prof = cvt_rn_bf16x2_f32(
        env.contexts[t].target_arch,
        spec_current_f(th, hi_f)->Ok_0,
        spec_current_f(th, lo_f)->Ok_0,
    );
    let out = lemma_resolve_scalar_allows(
        prof,
        (env.contexts[t].scalar_choices)(th.scalar_ordinal),
        w0,
    );
    let next_th = ThreadState {
        scalar_ordinal: th.scalar_ordinal + 1,
        ..spec_with_pc(spec_set_r(th, dst.id, out), th.pc + 1)
    };
    let post = CtaState {
        threads: pre.threads.update(t, next_th),
        packed_regs: pre.packed_regs.update(
            t,
            pre.packed_regs[t].insert((dst.id, 0int), lo_c).insert((dst.id, 1int), hi_c),
        ),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, t, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    (post, out)
}

} // verus!
