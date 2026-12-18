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

// For any result, varying the request reaches exactly the allowed codes:
// every allowed request succeeds unchanged, and every success is allowed.
// This is a membership guarantee, not a width or finiteness theorem about
// arbitrary sets of integers. lemma_scalar_word uses the actual instruction.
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

/// Register-destination arithmetic. Global narrowing consumes a choice
/// separately because its result is a memory access and a scratch update.
pub open spec fn spec_scalar_dst(inst: KernelInst) -> Option<RegF32> {
    match inst {
        KernelInst::AddRnF32 { dst_f, .. }
        | KernelInst::SubRnF32 { dst_f, .. }
        | KernelInst::MulRnF32 { dst_f, .. }
        | KernelInst::FmaRnF32 { dst_f, .. }
        | KernelInst::MaxF32 { dst_f, .. } => Some(dst_f),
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
            // Expose the otherwise opaque dispatch only after success. Now
            // membership refers to a concrete hardware outcome relation, so
            // its finite-code constraints apply even without a state invariant.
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
                KernelInst::AddRnF32 { .. }
                | KernelInst::SubRnF32 { .. }
                | KernelInst::MulRnF32 { .. }
                | KernelInst::MaxF32 { .. } => {},
                _ => {},
            }
        }
    }
}

// The last equivalence says that for a valid destination, a request is
// allowed iff the step succeeds and writes that very code. A disallowed
// request can still produce Next with a different value (see example_max_f32).
// The index argument is an event timestamp, not the request ordinal.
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
        spec_scalar_dst(inst) == Some(dst),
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
        dst.id < s.f.len() ==> {
            let y = (ctx.scalar_choices)(s.scalar_ordinal);
            let allowed = spec_scalar_result(inst, ctx.target_arch, s) matches Ok(result)
                && result.allows(y);
            allowed <==> spec_is_next(lines, ctx, s) && spec_next_state(
                lines,
                ctx,
                s,
            ).f[dst.id as int] == Some(y)
        },
{
    if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
        lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
    }
}

// Compare streams at the same state. If the ordinal stays put, even the
// current entry may differ: success of resolution depends on nonemptiness,
// not on the request. For a consuming step, agreement at just that entry
// suffices. This local argument does not require equality of entire streams.
/// Only successful arithmetic and narrowing consume a choice. Other steps,
/// including faults, preserve both state and event under arbitrary requests.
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
                FlatPtxLine::Inst { inst } => spec_scalar_dst(inst) is Some
                    || inst is StGlobalF32AsBf16,
                _ => false,
            };
            &&& t.scalar_ordinal == s.scalar_ordinal + (if scalar && spec_is_next(lines, ctx, s) {
                1nat
            } else {
                0nat
            })
            &&& (t.scalar_ordinal == s.scalar_ordinal || (ctx.scalar_choices)(s.scalar_ordinal)
                == other(s.scalar_ordinal)) ==> {
                let replay = spec_with_choices(ctx, other);
                &&& spec_step(lines, ctx, s) == spec_step(lines, replay, s)
                &&& forall|i: nat| #[trigger]
                    spec_step_mem_event(lines, ctx, s, i) == spec_step_mem_event(
                        lines,
                        replay,
                        s,
                        i,
                    )
            }
        }),
{
    hide(cvt_rn_bf16_f32);
    hide(cvt_f32_bf16);
    if s.pc < lines.len() {
        if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
            if spec_scalar_dst(inst) is Some {
                if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
                    lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
                    lemma_resolve_scalar(result, other(s.scalar_ordinal));
                }
            } else if let KernelInst::StGlobalF32AsBf16 { val_f, .. } = inst {
                if let Ok(x) = spec_current_f(s, val_f) {
                    let result = cvt_rn_bf16_f32(ctx.target_arch, x);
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

/// Select one stream for all attempts, even on unbounded paths with refreshed memory.
/// Only the dynamic ordinal must carry over. Preserve the request itself on consumption,
/// not just the resolved code, which may be the same for many different requests.
pub proof fn lemma_ordinal_choices(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    path: spec_fn(nat) -> ThreadState,
    requests: spec_fn(nat) -> int,
) -> (choices: spec_fn(nat) -> int)
    requires
        forall|i: nat|
            (#[trigger] path(i + 1)).scalar_ordinal == spec_next_state(
                lines,
                spec_with_choices(ctx, |_: nat| requests(i)),
                path(i),
            ).scalar_ordinal,
    ensures
        forall|i: nat| spec_replays_attempt(lines, ctx, #[trigger] path(i), i, requests, choices),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    assert forall|i: nat| (#[trigger] path(i + 1)).scalar_ordinal >= path(i).scalar_ordinal by {
        lemma_step_choices(
            lines,
            spec_with_choices(ctx, |_: nat| requests(i)),
            path(i),
            ctx.scalar_choices,
        );
    }
    // Several steps can start at ordinal k, but only one can leave it.
    // For example, four successful steps (move, F32 add, store, F32 max)
    // from ordinal zero use requests(1) and requests(3) at entries 0 and 1.
    // Unconsumed entries may keep the original stream's values.
    let consumes = |i: nat, k: nat| path(i).scalar_ordinal == k && path(i + 1).scalar_ordinal > k;
    let choices = |k: nat|
        if exists|i: nat| #[trigger] consumes(i, k) {
            requests(choose|i: nat| #[trigger] consumes(i, k))
        } else {
            (ctx.scalar_choices)(k)
        };
    assert forall|i: nat|
        spec_replays_attempt(lines, ctx, #[trigger] path(i), i, requests, choices) by {
        let k = path(i).scalar_ordinal;
        if path(i + 1).scalar_ordinal > k {
            assert(consumes(i, k));
            // The chosen consumer j must be i: after the earlier of two
            // distinct consumers, monotonicity would force the later one to
            // start above k. No analogous argument would work for a loop PC.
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
    choices
}

// Quantifier order: for each path and request history satisfying the local
// recurrence, there exists a single stream that agrees at every index i.
// It may depend on the whole history, but cannot be reselected for each prefix.
// The recurrence is a premise, not permission to prescribe arbitrary states.
/// Compress arbitrary per-step requests, possibly chosen adaptively, into one stream
/// indexed by successful arithmetic and narrowing commits. The same stream replays *every*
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
    let choices = lemma_ordinal_choices(lines, ctx, path, requests);
    let replay = spec_with_choices(ctx, choices);
    // So far replay agrees when started at each supplied path(i). Convert
    // that pointwise step equality into a recurrence, then induct from path(0)
    // to show replay actually reaches each of those states.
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
        // spec_trace_state_after recurses by removing the first step. The
        // successor lemma instead exposes the last step, exactly where the
        // induction hypothesis and the path recurrence meet.
        lemma_trace_successor(lines, ctx, path(0), (i - 1) as nat);
    }
}

// Two adjacent encodings around 1/3 both meet this profile's approximation
// predicate. Requesting each checks that resolution does not collapse a set
// to one preferred answer. RcpApproxFtzF32 is still absent from spec_scalar_dst.
/// Reciprocal is a multi-result control for resolution, not an executable instruction.
proof fn example_scalar_choices() {
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let three = binary_value(t, 0x40400000);
        let p = spec_hw_profile(TargetArch::Sm120);
        &&& t.sign_bit() == 0x80000000 && t.finite(0x40400000)
        &&& spec_hw_rcp_ftz_axiom(p, three, binary_value(t, 0x3eaaaaaa))
        &&& spec_hw_rcp_ftz_axiom(p, three, binary_value(t, 0x3eaaaaab))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

    let r = rcp_approx_ftz_f32(TargetArch::Sm120, 0x40400000);
    assert(r.allows(0x3eaaaaaa) && r.allows(0x3eaaaaab));
    assert(spec_resolve_scalar(r, 0x3eaaaaaa) == Ok(0x3eaaaaaa));
    assert(spec_resolve_scalar(r, 0x3eaaaaab) == Ok(0x3eaaaaab));
    assert(spec_resolve_scalar(ScalarResult::Finite(Set::empty()), 0) == Err(
        StepFault::UnsupportedScalar,
    ));
}

// Separate the numerical facts from register execution. rn_cell tests the
// rounding cell of each proposed encoding; the profile bounds are additional
// conditions. The calculations use exact rationals, not host F32 arithmetic.
// These checks are consequences of the model, not measurements of a device.
proof fn lemma_fma_example_results()
    ensures
        ({
            let arch = TargetArch::Sm120a;
            let fused = fma_rn_f32(arch, 0x3f800001, 0x3f7ffffe, 0xbf800000);
            &&& fused.allows(0xa8800000) && !fused.allows(0)
            &&& mul_rn_f32(arch, 0x3f800001, 0x3f7ffffe).allows(0x3f800000)
            &&& add_rn_f32(arch, 0x3f800000, 0xbf800000).allows(0)
            &&& fma_rn_f32(arch, 0x7f7fffff, 0x40000000, 0) is Exceptional
            &&& fma_rn_f32(arch, 0x7f800000, 0x40000000, 0) is Unsupported
        }),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm120a);
        let prod = rat_mul(binary_value(t, 0x3f800001), binary_value(t, 0x3f7ffffe));
        let one = binary_value(t, 0x3f800000);
        let separate = rat_add(one, binary_value(t, 0xbf800000));
        let fused = rat_add(prod, binary_value(t, 0xbf800000));
        let large = rat_add(
            rat_mul(binary_value(t, 0x7f7fffff), binary_value(t, 0x40000000)),
            binary_value(t, 0),
        );
        &&& t.sign_bit() == 0x80000000 && t.finite(0x3f800001) && t.finite(0x3f7ffffe) && t.finite(
            0xbf800000,
        )
        &&& t.finite(0x3f800000) && t.castable(prod.num as real / prod.den as real)
        &&& rn_cell(t, 0x3f800000, prod, false)
        &&& spec_hw_f32_round_axiom(one, prod, p.f32_mul_rel, p.f32_subnormal_abs)
        &&& t.castable(separate.num as real / separate.den as real) && rn_cell(
            t,
            0,
            separate,
            false,
        )
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0),
            separate,
            p.f32_add_rel,
            p.f32_subnormal_abs,
        )
        &&& t.castable(fused.num as real / fused.den as real)
        &&& rn_cell(t, 0xa8800000, fused, false) && !rn_cell(t, 0, fused, false)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0xa8800000),
            fused,
            p.f32_fma_rel,
            p.f32_subnormal_abs,
        )
        &&& t.finite(0x7f7fffff) && t.finite(0x40000000) && t.finite(0)
        &&& !t.castable(large.num as real / large.den as real) && !t.finite(0x7f800000)
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

/// (1+2^-23)(1-2^-23)-1 is -2^-46, not the +0 of separate rounding. The
/// destination aliases the addend. Overflow is a different fault from infinity input.
proof fn example_fma_rn_f32() {
    // The scalar step theorem already proves the entire register frame and
    // fault precedence. Do not re-expand unrelated memory instructions.
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(mul_rn_f32);
    reveal(spec_scalar_result);
    lemma_fma_example_results();
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120a,
        scalar_choices: |_: nat| 0xa8800000int,
        ..ex_zero_context()
    };
    let inst = KernelInst::FmaRnF32 { dst_f: ex_f(2), a_f: ex_f(0), b_f: ex_f(1), c_f: ex_f(2) };
    let lines = seq![ex_inst(inst), FlatPtxLine::Ret];
    let init = spec_initial_state_for_counts(0, 0, 0, 0, 3, Map::empty());
    let s = ThreadState {
        f: seq![Some(0x3f800001int), Some(0x3f7ffffeint), Some(0xbf800000int)],
        ..init
    };
    let r = fma_rn_f32(ctx.target_arch, 0x3f800001, 0x3f7ffffe, 0xbf800000);
    assert(r.allows(0xa8800000) && !r.allows(0));
    assert(spec_scalar_result(inst, ctx.target_arch, s) == Ok(r));
    lemma_scalar_step(lines, ctx, s, inst, ex_f(2), 0);
    let t = spec_next_state(lines, ctx, s);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(t));
    assert(t.pc == 1 && t.scalar_ordinal == 1 && t.f[2] == Some(0xa8800000int));
    assert(spec_step(lines, ctx, t) == StepOutcome::Terminated(t));

    let mul = KernelInst::MulRnF32 {
        dst_f: ex_f(0),
        lhs_f: ex_f(0),
        rhs_f32: F32Operand::Reg { reg: ex_f(1) },
    };
    let add = KernelInst::AddRnF32 {
        dst_f: ex_f(2),
        lhs_f: ex_f(0),
        rhs_f32: F32Operand::Reg { reg: ex_f(2) },
    };
    // The exact product 1 - 2^-46 is much closer to 1 than to the preceding
    // F32 value 1 - 2^-24. The split add reads that rounded 1, losing the
    // residual that the fused operation retains. The two commits also use
    // distinct stream entries even though the same initial registers are used.
    let split = seq![ex_inst(mul), ex_inst(add), FlatPtxLine::Ret];
    let requests = spec_with_choices(
        ctx,
        |k: nat|
            if k == 0 {
                0x3f800000int
            } else {
                0int
            },
    );
    lemma_scalar_step(split, requests, s, mul, ex_f(0), 0);
    let product = spec_next_state(split, requests, s);
    assert(spec_is_next(split, requests, s) && product.f[0] == Some(0x3f800000int));
    lemma_scalar_step(split, requests, product, add, ex_f(2), 1);
    let sum = spec_next_state(split, requests, product);
    assert(spec_is_next(split, requests, product) && sum.scalar_ordinal == 2);
    assert(sum.f[2] == Some(0int) && sum.f[2] != t.f[2] && !r.allows(sum.f[2]->Some_0));
    assert(spec_step(split, requests, sum) == StepOutcome::Terminated(sum));

    let overflow = ThreadState {
        f: seq![Some(0x7f7fffffint), Some(0x40000000int), Some(0int)],
        ..init
    };
    lemma_scalar_step(lines, ctx, overflow, inst, ex_f(2), 0);
    assert(spec_step(lines, ctx, overflow) == StepOutcome::Faulted(
        overflow,
        StepFault::ExceptionalScalar,
    ));
    let infinity = spec_set_f(overflow, 0, 0x7f800000);
    lemma_scalar_step(lines, ctx, infinity, inst, ex_f(2), 0);
    assert(spec_step(lines, ctx, infinity) == StepOutcome::Faulted(
        infinity,
        StepFault::UnsupportedScalar,
    ));
}

/// A request for the wrong signed zero cannot force an illegal maximum.
proof fn example_max_f32() {
    reveal(spec_scalar_result);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        &&& t.sign_bit() == 0x80000000 && t.finite(0x80000000) && t.finite(0)
        &&& spec_hw_f32_finite(spec_hw_profile(TargetArch::Sm90a), binary_value(t, 0))
    }) by (compute);
    let ctx = spec_with_choices(ex_zero_context(), |_: nat| 0x80000000int);
    let inst = KernelInst::MaxF32 { dst_f: ex_f(0), lhs_f: ex_f(0), rhs_f: ex_f(1) };
    let lines = seq![ex_inst(inst)];
    let s = ex_state(
        0,
        Seq::empty(),
        Seq::empty(),
        Seq::empty(),
        seq![Some(0x80000000int), Some(0int)],
        Map::empty(),
    );
    let r = max_f32(ctx.target_arch, 0x80000000, 0);
    assert(r.allows(0) && !r.allows(0x80000000));
    assert(spec_scalar_result(inst, ctx.target_arch, s) == Ok(r));
    lemma_resolve_scalar(r, 0x80000000);
    lemma_scalar_word(inst, ctx, s);
    lemma_scalar_step(lines, ctx, s, inst, ex_f(0), 0);
    assert(spec_is_next(lines, ctx, s));
    assert(spec_next_state(lines, ctx, s).f[0] == Some(0int));
}

// With just f[0] and f[1] declared, a destination of f[2] fails first.
// The FMA instead has a valid destination. Initializing its first operand
// with infinity exposes the missing second operand, then the invalid third;
// none of the three FMA attempts reaches the numerical relation.
proof fn example_scalar_operand_precedence(ctx: ThreadContext) {
    reveal(spec_scalar_result);
    let s = spec_initial_state_for_counts(0, 0, 0, 0, 2, Map::empty());
    let bad_dst = KernelInst::MaxF32 { dst_f: ex_f(2), lhs_f: ex_f(0), rhs_f: ex_f(1) };
    assert(spec_step(seq![ex_inst(bad_dst)], ctx, s) == StepOutcome::Faulted(
        s,
        StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: 2 },
    ));
    let inst = KernelInst::FmaRnF32 { dst_f: ex_f(0), a_f: ex_f(1), b_f: ex_f(0), c_f: ex_f(2) };
    let lines = seq![ex_inst(inst)];
    assert(spec_step(lines, ctx, s) == StepOutcome::Faulted(
        s,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 1 },
    ));
    let t = spec_set_f(s, 1, 0x7f800000);
    assert(spec_step(lines, ctx, t) == StepOutcome::Faulted(
        t,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    ));
    let u = spec_set_f(t, 0, 0);
    assert(spec_step(lines, ctx, u) == StepOutcome::Faulted(
        u,
        StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: 2 },
    ));
}

} // verus!
