//! Total ideal execution before the first store or reciprocal. A raw move
//! may carry a nonfinite word. Only an arithmetic use needs finite operands,
//! which follows from the physical scalar step, not an initial register bound.
use super::*;
use crate::hardware::scalar::*;
use crate::machine;
use crate::operational::scalar as op;
use verimath_model::analysis::{self, addition, ring};

verus! {

/// The raw bits and provenance are both retained. An absent override is the
/// exact decoded word when finite. No store has introduced a memory override.
pub open spec fn valid(v: IdealValues) -> bool {
    &&& v.words == Map::<int, Cut>::empty()
    &&& forall|id: u32| #[trigger] v.regs.dom().contains(id) ==> v.regs[id].wf()
}

/// Successful division needs a separate proof that the exact divisor is
/// nonzero. A physical nonzero check alone is not such a proof.
pub open spec fn read_only(line: FlatPtxLine) -> bool {
    match line {
        FlatPtxLine::Inst { inst } => {
            &&& machine::constant_valid(inst)
            &&& !(inst is StGlobalF32 || inst is StGlobalF32AsBf16 || inst is RcpApproxFtzF32)
        },
        _ => true,
    }
}

proof fn assign(v: IdealValues, dst: RegF32, val: Option<Cut>)
    requires
        valid(v),
        val is Some ==> val->Some_0.wf(),
    ensures
        valid(write_ideal_reg(v, dst, val)),
{
    let w = write_ideal_reg(v, dst, val);
    assert forall|id: u32| #[trigger] w.regs.dom().contains(id) implies w.regs[id].wf() by {
        if id != dst.id {
            assert(v.regs.dom().contains(id));
        }
    }
}

proof fn source(v: IdealValues, arg: F32Operand)
    requires
        valid(v),
        arg matches F32Operand::Rounded { value, bits } ==> value.rounds_to(bits),
    ensures
        operand_override(v, arg) is Some ==> operand_override(v, arg)->Some_0.wf(),
{
    match arg {
        F32Operand::Reg { reg } => {
            if v.regs.get(reg.id) is Some {
                assert(v.regs.dom().contains(reg.id));
            }
        },
        _ => {},
    }
}

proof fn value(v: IdealValues, arg: F32Operand, pre: ThreadState) -> (x: Cut)
    requires
        valid(v),
        arg matches F32Operand::Rounded { value, bits } ==> value.rounds_to(bits),
        spec_read_f32_operand(arg, pre.f) matches Ok(b) && Storage::F32.finite(b),
    ensures
        x.wf(),
        ideal_f32(spec_read_f32_operand(arg, pre.f)->Ok_0, operand_override(v, arg)) == Some(x),
        arg matches F32Operand::Reg { reg } ==> ideal_reg(pre, v, reg) == Some(x),
{
    hide(Storage::finite);
    hide(Storage::decode);
    let b = spec_read_f32_operand(arg, pre.f)->Ok_0;
    source(v, arg);
    analysis::lemma_point(Storage::F32.decode(b));
    ideal_f32(b, operand_override(v, arg))->Some_0
}

proof fn register(v: IdealValues, f: RegF32, pre: ThreadState) -> (x: Cut)
    requires
        valid(v),
        spec_current_f(pre, f) matches Ok(b) && Storage::F32.finite(b),
    ensures
        x.wf(),
        ideal_reg(pre, v, f) == Some(x),
{
    value(v, F32Operand::Reg { reg: f }, pre)
}

spec fn finite(b: Result<int, StepFault>) -> bool {
    b matches Ok(x) && Storage::F32.finite(x)
}

spec fn finite_inputs(inst: KernelInst, s: ThreadState) -> bool {
    match inst {
        KernelInst::AddRnF32 { lhs_f, rhs_f32, .. }
        | KernelInst::MulRnF32 { lhs_f, rhs_f32, .. } => finite(spec_current_f(s, lhs_f)) && finite(
            spec_read_f32_operand(rhs_f32, s.f),
        ),
        KernelInst::SubRnF32 { lhs_f, rhs_f, .. }
        | KernelInst::MaxF32 { lhs_f, rhs_f, .. } => finite(spec_current_f(s, lhs_f)) && finite(
            spec_current_f(s, rhs_f),
        ),
        KernelInst::FmaRnF32 { a_f, b_f, c_f, .. } => finite(spec_current_f(s, a_f)) && finite(
            spec_current_f(s, b_f),
        ) && finite(spec_current_f(s, c_f)),
        KernelInst::Ex2ApproxF32 { src_f, ftz: true, .. } => finite(spec_current_f(s, src_f)),
        _ => false,
    }
}

// Successful scalar resolution witnesses membership of an allowed set, not
// merely a successful read. Nonfinite inputs have no such member.
proof fn successful(inst: KernelInst, arch: crate::launch::TargetArch, s: ThreadState, y: int)
    requires
        !(inst is RcpApproxFtzF32),
        op::spec_scalar_result(inst, arch, s) matches Ok(result) && result.allows(y),
    ensures
        finite_inputs(inst, s),
{
    hide(Storage::finite);
    hide(Storage::castable);
    hide(ScalarResult::from_codes);
    hide(spec_current_f);
    hide(spec_read_f32_operand);
    reveal(op::spec_scalar_result);
    match inst {
        KernelInst::AddRnF32 { .. } | KernelInst::MulRnF32 { .. } => {},
        KernelInst::SubRnF32 { .. } | KernelInst::MaxF32 { .. } => {},
        KernelInst::FmaRnF32 { .. } => {},
        KernelInst::Ex2ApproxF32 { .. } => {},
        _ => {},
    }
}

proof fn arithmetic(inst: KernelInst, pre: ThreadState, v: IdealValues)
    requires
        valid(v),
        machine::constant_valid(inst),
        finite_inputs(inst, pre),
    ensures
        ideal_transfer(inst, pre, v) matches Some(w) && valid(w),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(valid);
    hide(Cut::wf);
    hide(write_ideal_reg);
    match inst {
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            let a = register(v, lhs_f, pre);
            let b = value(v, rhs_f32, pre);
            if inst is AddRnF32 {
                addition::lemma_add(a, b);
                assign(v, dst_f, Some(a.add(b)));
            } else {
                ring::lemma_mul(a, b);
                assign(v, dst_f, Some(a.mul(b)));
            }
        },
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } => {
            let a = register(v, lhs_f, pre);
            let b = register(v, rhs_f, pre);
            addition::lemma_sub(a, b);
            assign(v, dst_f, Some(a.sub(b)));
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            let a = register(v, a_f, pre);
            let b = register(v, b_f, pre);
            let c = register(v, c_f, pre);
            ring::lemma_mul(a, b);
            addition::lemma_add(a.mul(b), c);
            assign(v, dst_f, Some(a.mul(b).add(c)));
        },
        KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            let a = register(v, lhs_f, pre);
            let b = register(v, rhs_f, pre);
            assign(
                v,
                dst_f,
                Some(
                    if a.le(b) {
                        b
                    } else {
                        a
                    },
                ),
            );
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } => {
            let x = register(v, src_f, pre);
            ex2::base::lemma_exp2(x);
            assign(v, dst_f, Some(ex2::exp2(x)));
        },
        _ => {},
    }
}

// Keep the operational case split separate from the exact arithmetic. No
// observation about pre-step ideal state is needed to derive these reads.
proof fn reads(inst: KernelInst, ctx: ThreadContext, s: ThreadState)
    requires
        spec_exec_inst(inst, ctx, s) is Ok,
        op::spec_scalar_dst(inst) is None,
    ensures
        spec_supported_inst(inst),
        inst matches KernelInst::SelpF32 { pred, .. } ==> spec_current_p(s, pred) is Ok,
        inst matches KernelInst::LdGlobalF32 { addr_rd, .. } ==> spec_current_rd(s, addr_rd) is Ok,
        inst matches KernelInst::LdGlobalBf16ToF32 { addr_rd, .. } ==> spec_current_rd(
            s,
            addr_rd,
        ) is Ok,
{
    hide(spec_current_p);
    hide(spec_current_rd);
    hide(spec_current_f);
    hide(spec_current_r);
    hide(spec_read_f32_operand);
    match inst {
        KernelInst::SelpF32 { .. } => {},
        KernelInst::LdGlobalF32 { .. } | KernelInst::LdGlobalBf16ToF32 { .. } => {},
        _ => {},
    }
}

proof fn transport(inst: KernelInst, ctx: ThreadContext, s: ThreadState, v: IdealValues)
    requires
        valid(v),
        read_only(FlatPtxLine::Inst { inst }),
        op::spec_scalar_dst(inst) is None,
        spec_exec_inst(inst, ctx, s) is Ok,
    ensures
        ideal_transfer(inst, s, v) matches Some(w) && valid(w),
{
    hide(spec_exec_inst);
    hide(spec_current_p);
    hide(spec_current_rd);
    hide(write_ideal_reg);
    reads(inst, ctx, s);
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => {
            source(v, src_f32);
            assign(v, dst_f, operand_override(v, src_f32));
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            if spec_current_p(s, pred) == Ok(true) {
                source(v, a_f32);
                assign(v, dst_f, operand_override(v, a_f32));
            } else {
                source(v, F32Operand::Reg { reg: b_f });
                assign(v, dst_f, v.regs.get(b_f.id));
            }
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd }
        | KernelInst::LdGlobalBf16ToF32 { dst_f, addr_rd, .. } => {
            assert(v.words.get(spec_current_rd(s, addr_rd)->Ok_0) == None::<Cut>);
            assign(v, dst_f, None);
        },
        _ => {
            assert(spec_transport_inst(inst));
        },
    }
}

proof fn step(lines: Seq<FlatPtxLine>, ctx: ThreadContext, s: ThreadState, v: IdealValues)
    requires
        valid(v),
        spec_is_next(lines, ctx, s),
        read_only(lines[s.pc as int]),
    ensures
        ideal_step(lines, ctx, s, v) matches Some(w) && valid(w),
{
    hide(spec_exec_inst);
    hide(ideal_transfer);
    hide(valid);
    hide(finite_inputs);
    assert(s.pc < lines.len());
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        if let Some(dst) = op::spec_scalar_dst(inst) {
            op::lemma_scalar_step(lines, ctx, s, inst, dst, 0);
            let y = spec_next_state(lines, ctx, s).f[dst.id as int]->Some_0;
            successful(inst, ctx.target_arch, s, y);
            arithmetic(inst, s, v);
        } else {
            transport(inst, ctx, s, v);
        }
    }
}

/// A dynamic prefix, not an instruction count. Branches, labels, repeated
/// PCs and overwritten registers use exactly the same physical execution.
pub open spec fn prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
) -> bool {
    forall|k: nat|
        k < n ==> {
            let s = #[trigger] spec_trace_state_after(lines, ctx, init, k);
            &&& spec_is_next(lines, ctx, s)
            &&& read_only(lines[s.pc as int])
        }
}

pub proof fn lemma_prefix(lines: Seq<FlatPtxLine>, ctx: ThreadContext, init: ThreadState, n: nat)
    requires
        prefix(lines, ctx, init, n),
    ensures
        ideal_after(lines, ctx, init, n) matches Some(v) && valid(v),
    decreases n,
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(read_only);
    hide(ideal_step);
    if n > 0 {
        let k = (n - 1) as nat;
        lemma_prefix(lines, ctx, init, k);
        let s = spec_trace_state_after(lines, ctx, init, k);
        step(lines, ctx, s, ideal_after(lines, ctx, init, k)->Some_0);
    }
}

} // verus!
