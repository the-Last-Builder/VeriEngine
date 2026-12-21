//! Scalar F32 outcomes of the fetched instruction. A stream requests codes; it cannot
//! change the target, operands, allowed set, or whether an instruction can commit
//! from a fixed pre-state. Follow `spec_scalar_result` into the hardware numerical
//! relations, then `spec_scalar_word` back to `spec_exec_inst` for the commit.
//! `lemma_dynamic_replay` explains why one fixed stream per run suffices when
//! `satisfaction::lemma_kernel_execution_choices` ranges over every stream.
use super::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use verimath_model::number::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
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
            // Logical choice gives a member because existence was established.
            // No particular fallback (smallest code, nearest value, etc.) is
            // promised. To obtain a specific allowed code, request it directly.
            Ok(choose|y: int| codes.contains(y))
        } else {
            Err(StepFault::UnsupportedScalar)
        },
    }
}

/// Register-destination arithmetic. Global narrowing consumes a choice
/// separately because its result is a memory access and a scratch update.
pub open spec fn spec_scalar_dst(inst: KernelInst) -> Option<RegF32> {
    match inst {
        KernelInst::AddRnF32 { dst_f, .. }
        | KernelInst::SubRnF32 { dst_f, .. }
        | KernelInst::MulRnF32 { dst_f, .. }
        | KernelInst::FmaRnF32 { dst_f, .. }
        | KernelInst::MaxF32 { dst_f, .. }
        | KernelInst::Ex2ApproxF32 { dst_f, ftz: true, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, .. }
        | KernelInst::RsqrtApproxFtzF32 { dst_f, .. } => Some(dst_f),
        _ => None,
    }
}

// There are two layers of failure. Err reports an operand or opcode fault;
// Ok means evaluation reached the target relation, which can itself return
// Exceptional or Unsupported. An initialized infinity is a readable encoding,
// so a later missing source can still prevent numerical evaluation entirely.
/// Left-to-right faults take precedence over numerical evaluation. All reads are from
/// the same pre-state, including when the destination is also a source.
#[verifier::opaque]
pub open spec fn spec_scalar_result(inst: KernelInst, arch: TargetArch, s: ThreadState) -> Result<
    ScalarResult,
    StepFault,
> {
    match inst {
        KernelInst::AddRnF32 { lhs_f, rhs_f32, .. }
        | KernelInst::MulRnF32 { lhs_f, rhs_f32, .. } => match (
            spec_current_f(s, lhs_f),
            spec_read_f32_operand(rhs_f32, s.f),
        ) {
            (Err(f), _) | (_, Err(f)) => Err(f),
            (Ok(a), Ok(b)) => Ok(
                if inst is AddRnF32 {
                    add_rn_f32(arch, a, b)
                } else {
                    mul_rn_f32(arch, a, b)
                },
            ),
        },
        KernelInst::SubRnF32 { lhs_f, rhs_f, .. } => match (
            spec_current_f(s, lhs_f),
            spec_current_f(s, rhs_f),
        ) {
            (Err(f), _) | (_, Err(f)) => Err(f),
            (Ok(a), Ok(b)) => Ok(sub_rn_f32(arch, a, b)),
        },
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
        KernelInst::Ex2ApproxF32 { src_f, ftz: true, .. }
        | KernelInst::RcpApproxFtzF32 { src_f, .. } => match spec_current_f(s, src_f) {
            Err(f) => Err(f),
            Ok(x) => Ok(
                if inst is Ex2ApproxF32 {
                    ex2_approx_ftz_f32(arch, x)
                } else {
                    rcp_approx_ftz_f32(arch, x)
                },
            ),
        },
        KernelInst::RsqrtApproxFtzF32 { src_f, .. } => match spec_current_f(s, src_f) {
            Err(f) => Err(f),
            Ok(x) => Ok(crate::hardware::rsqrt::rsqrt_approx_ftz_f32(arch, x)),
        },
        _ => Err(StepFault::UnsupportedInstruction),
    }
}

// Only this lookup connects the numerical relation to the request stream.
// The target comes from ctx and the operands from the instruction and s.
// The request proposes raw bits, not an ideal value or a result list index.
pub open spec fn spec_scalar_word(inst: KernelInst, ctx: ThreadContext, s: ThreadState) -> Result<
    int,
    StepFault,
> {
    match spec_scalar_result(inst, ctx.target_arch, s) {
        Err(f) => Err(f),
        Ok(result) => spec_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal)),
    }
}

// At step i, the constant function supplies requests(i) regardless of the
// current ordinal. Compare the full outcome as well as the state: repeating
// a terminal state alone would not distinguish a fault from a normal return.
// spec_trace_outcome here can be Next; this is not an endpoint assertion.
pub open spec fn spec_replays(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    path: spec_fn(nat) -> ThreadState,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
) -> bool {
    let replay = spec_with_choices(ctx, choices);
    forall|i: nat|
        {
            &&& #[trigger] spec_trace_state_after(lines, replay, path(0), i) == path(i)
            &&& spec_trace_outcome(lines, replay, path(0), i) == spec_step(
                lines,
                spec_with_choices(ctx, |_: nat| requests(i)),
                path(i),
            )
        }
}

pub open spec fn spec_replays_attempt(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    i: nat,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
) -> bool {
    let local = spec_with_choices(ctx, |_: nat| requests(i));
    let replay = spec_with_choices(ctx, choices);
    &&& spec_step(lines, replay, s) == spec_step(lines, local, s)
    &&& spec_step_mem_event(lines, replay, s, i) == spec_step_mem_event(lines, local, s, i)
    &&& spec_next_state(lines, local, s).scalar_ordinal > s.scalar_ordinal ==> choices(
        s.scalar_ordinal,
    ) == requests(i)
}

} // verus!
