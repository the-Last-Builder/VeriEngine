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

/// Only a successful arithmetic step consumes a choice. All other steps, including
/// numerical faults, are identical under arbitrary stream changes.
pub proof fn lemma_step_choices(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    other: spec_fn(nat) -> int,
)
    ensures
        ({
            let t = spec_next_state(lines, ctx, s);
            let scalar = s.pc < lines.len() && match lines[s.pc as int] {
                FlatPtxLine::Inst { inst } => inst is FmaRnF32 || inst is MaxF32,
                _ => false,
            };
            &&& t.scalar_ordinal == s.scalar_ordinal + (if scalar && spec_is_next(lines, ctx, s) {
                1nat
            } else {
                0nat
            })
            &&& (t.scalar_ordinal == s.scalar_ordinal || (ctx.scalar_choices)(s.scalar_ordinal)
                == other(s.scalar_ordinal)) ==> spec_step(lines, ctx, s) == spec_step(
                lines,
                spec_with_choices(ctx, other),
                s,
            )
        }),
{
    if s.pc < lines.len() {
        if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
            if inst is FmaRnF32 || inst is MaxF32 {
                if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
                    lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
                    lemma_resolve_scalar(result, other(s.scalar_ordinal));
                }
            }
        }
    }
}

proof fn lemma_ordinal_monotone(path: spec_fn(nat) -> ThreadState, i: nat, j: nat)
    requires
        i <= j,
        forall|k: nat| (#[trigger] path(k + 1)).scalar_ordinal >= path(k).scalar_ordinal,
    ensures
        path(i).scalar_ordinal <= path(j).scalar_ordinal,
    decreases j - i,
{
    if i < j {
        lemma_ordinal_monotone(path, i + 1, j);
    }
}

/// The total state projection stays put after a fault or return. This does not make
/// such an endpoint a successful step of `spec_trace_ends`.
proof fn lemma_trace_successor(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    i: nat,
)
    ensures
        spec_trace_state_after(lines, ctx, init, i + 1) == spec_next_state(
            lines,
            ctx,
            spec_trace_state_after(lines, ctx, init, i),
        ),
    decreases i,
{
    hide(spec_step);
    if let StepOutcome::Next(t) = spec_step(lines, ctx, init) {
        if i == 0 {
            assert(spec_trace_state_after(lines, ctx, t, 0) == t);
        } else {
            lemma_trace_successor(lines, ctx, t, (i - 1) as nat);
        }
    }
}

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

/// Compress arbitrary per-step requests, possibly chosen adaptively, into one stream
/// indexed only by successful arithmetic commits. The same stream replays *every*
/// prefix, including infinite runs and repeated visits to the same PC. A finite run
/// extends by the terminal state, as in `spec_next_state`; outcomes still distinguish
/// faults and returns from successful transitions.
pub proof fn lemma_dynamic_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    path: spec_fn(nat) -> ThreadState,
    requests: spec_fn(nat) -> int,
)
    requires
        forall|i: nat| #[trigger]
            path(i + 1) == spec_next_state(
                lines,
                spec_with_choices(ctx, |_: nat| requests(i)),
                path(i),
            ),
    ensures
        exists|choices: spec_fn(nat) -> int| spec_replays(lines, ctx, path, requests, choices),
{
    hide(spec_step);
    assert forall|i: nat| (#[trigger] path(i + 1)).scalar_ordinal >= path(i).scalar_ordinal by {
        lemma_step_choices(
            lines,
            spec_with_choices(ctx, |_: nat| requests(i)),
            path(i),
            ctx.scalar_choices,
        );
    }
    let consumes = |i: nat, k: nat| path(i).scalar_ordinal == k && path(i + 1).scalar_ordinal > k;
    let choices = |k: nat|
        if exists|i: nat| #[trigger] consumes(i, k) {
            requests(choose|i: nat| #[trigger] consumes(i, k))
        } else {
            (ctx.scalar_choices)(k)
        };
    let replay = spec_with_choices(ctx, choices);
    assert forall|i: nat| #[trigger]
        spec_step(lines, replay, path(i)) == spec_step(
            lines,
            spec_with_choices(ctx, |_: nat| requests(i)),
            path(i),
        ) by {
        let k = path(i).scalar_ordinal;
        if path(i + 1).scalar_ordinal > k {
            assert(consumes(i, k));
            let j = choose|j: nat| #[trigger] consumes(j, k);
            if i < j {
                lemma_ordinal_monotone(path, i + 1, j);
            } else if j < i {
                lemma_ordinal_monotone(path, j + 1, i);
            }
            assert(j == i);
            assert(choices(k) == requests(i));
        }
        lemma_step_choices(lines, spec_with_choices(ctx, |_: nat| requests(i)), path(i), choices);
    }
    assert forall|i: nat| #[trigger] spec_next_state(lines, replay, path(i)) == path(i + 1) by {
        assert(path(i + 1) == spec_next_state(
            lines,
            spec_with_choices(ctx, |_: nat| requests(i)),
            path(i),
        ));
    }
    assert forall|i: nat| #[trigger]
        spec_trace_state_after(lines, replay, path(0), i) == path(i) by {
        lemma_replay_prefix(lines, replay, path, i);
    }
    assert(spec_replays(lines, ctx, path, requests, choices));
}

proof fn lemma_replay_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    path: spec_fn(nat) -> ThreadState,
    i: nat,
)
    requires
        forall|k: nat| #[trigger] spec_next_state(lines, ctx, path(k)) == path(k + 1),
    ensures
        spec_trace_state_after(lines, ctx, path(0), i) == path(i),
    decreases i,
{
    hide(spec_step);
    if i > 0 {
        lemma_replay_prefix(lines, ctx, path, (i - 1) as nat);
        lemma_trace_successor(lines, ctx, path(0), (i - 1) as nat);
    }
}

} // verus!
