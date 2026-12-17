//! Scalar F32 outcomes of the fetched instruction. A stream requests codes; it cannot
//! change the target, operands, allowed set, or whether an instruction can commit.
use super::*;
use verikernel_hardware_numerics::scalar::*;
use verikernel_spec_model::opspec::Storage;
use vstd::arithmetic::power2::*;

verus! {

/// A request outside the allowed set must not introduce a spurious fault. Conversely,
/// even a directly constructed empty Finite set is not permission to invent a value.
pub open spec fn spec_resolve_scalar(result: ScalarResult, request: int) -> Result<int, StepFault> {
    match result {
        ScalarResult::Exceptional => Err(StepFault::ExceptionalScalar),
        ScalarResult::Unsupported => Err(StepFault::UnsupportedScalar),
        ScalarResult::Finite(codes) => if codes.contains(request) {
            Ok(request)
        } else if exists|y: int| codes.contains(y) {
            Ok(choose|y: int| codes.contains(y))
        } else {
            Err(StepFault::UnsupportedScalar)
        },
    }
}

pub proof fn lemma_resolve_scalar(result: ScalarResult, request: int)
    ensures
        result.allows(request) ==> spec_resolve_scalar(result, request) == Ok(request),
        spec_resolve_scalar(result, request) matches Ok(y) ==> result.allows(y),
        spec_resolve_scalar(result, request) is Ok <==> exists|y: int| result.allows(y),
        spec_resolve_scalar(result, request) == Err(StepFault::ExceptionalScalar)
            <==> result is Exceptional,
        spec_resolve_scalar(result, request) == Err(StepFault::UnsupportedScalar) <==> !(
        result is Exceptional) && !(exists|y: int| result.allows(y)),
{
    if let ScalarResult::Finite(codes) = result {
        if exists|y: int| codes.contains(y) {
            let y = choose|y: int| codes.contains(y);
            assert(result.allows(y));
        }
    }
}

/// Left-to-right faults take precedence over numerical evaluation. All reads are from
/// the same pre-state, including when the destination is also a source.
#[verifier::opaque]
pub open spec fn spec_scalar_result(inst: KernelInst, arch: TargetArch, s: ThreadState) -> Result<
    ScalarResult,
    StepFault,
> {
    match inst {
        KernelInst::FmaRnF32 { a_f, b_f, c_f, .. } => match (
            spec_current_f(s, a_f),
            spec_current_f(s, b_f),
            spec_current_f(s, c_f),
        ) {
            (Err(f), _, _) | (_, Err(f), _) | (_, _, Err(f)) => Err(f),
            (Ok(a), Ok(b), Ok(c)) => Ok(fma_rn_f32(arch, a, b, c)),
        },
        KernelInst::MaxF32 { lhs_f, rhs_f, .. } => match (
            spec_current_f(s, lhs_f),
            spec_current_f(s, rhs_f),
        ) {
            (Err(f), _) | (_, Err(f)) => Err(f),
            (Ok(a), Ok(b)) => Ok(max_f32(arch, a, b)),
        },
        _ => Err(StepFault::UnsupportedInstruction),
    }
}

pub open spec fn spec_scalar_word(inst: KernelInst, ctx: ThreadContext, s: ThreadState) -> Result<
    int,
    StepFault,
> {
    match spec_scalar_result(inst, ctx.target_arch, s) {
        Err(f) => Err(f),
        Ok(result) => spec_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal)),
    }
}

pub proof fn lemma_scalar_word(inst: KernelInst, ctx: ThreadContext, s: ThreadState)
    ensures
        spec_result_int_in_range(spec_scalar_word(inst, ctx, s), 4294967296),
        match spec_scalar_word(inst, ctx, s) {
            Ok(y) => Storage::F32.finite(y) && (spec_scalar_result(
                inst,
                ctx.target_arch,
                s,
            ) matches Ok(result) && result.allows(y)),
            Err(_) => true,
        },
{
    if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
        lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
        if let Ok(y) = spec_scalar_word(inst, ctx, s) {
            reveal(spec_scalar_result);
            lemma2_to64();
            match inst {
                KernelInst::FmaRnF32 { a_f, b_f, c_f, .. } => {
                    lemma_fma_target_bound(
                        ctx.target_arch,
                        spec_current_f(s, a_f)->Ok_0,
                        spec_current_f(s, b_f)->Ok_0,
                        spec_current_f(s, c_f)->Ok_0,
                        y,
                    );
                },
                KernelInst::MaxF32 { .. } => {},
                _ => {},
            }
        }
    }
}

/// A committed scalar step updates only the destination, PC and dynamic ordinal.
/// Invalid destinations precede source and numerical faults, none of which commit.
pub proof fn lemma_scalar_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    inst: KernelInst,
    dst: RegF32,
    index: nat,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst { inst }),
        match inst {
            KernelInst::FmaRnF32 { dst_f, .. } | KernelInst::MaxF32 { dst_f, .. } => dst == dst_f,
            _ => false,
        },
    ensures
        spec_step_mem_event(lines, ctx, s, index) == None,
        spec_step(lines, ctx, s) == if dst.id >= s.f.len() {
            StepOutcome::Faulted(
                s,
                StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst.id },
            )
        } else {
            match spec_scalar_word(inst, ctx, s) {
                Err(f) => StepOutcome::Faulted(s, f),
                Ok(y) => StepOutcome::Next(
                    ThreadState {
                        pc: s.pc + 1,
                        scalar_ordinal: s.scalar_ordinal + 1,
                        f: s.f.update(dst.id as int, Some(y)),
                        ..s
                    },
                ),
            }
        },
        spec_scalar_result(inst, ctx.target_arch, s) matches Ok(result) && result.allows(
            (ctx.scalar_choices)(s.scalar_ordinal),
        ) ==> spec_scalar_word(inst, ctx, s) == Ok((ctx.scalar_choices)(s.scalar_ordinal)),
{
    if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
        lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
    }
}

} // verus!
