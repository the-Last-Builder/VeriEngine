//! Verified proof lemmas for `operational` declarative specifications.
pub mod core {
    pub use super::super::operational_bounds::*;
    pub use super::super::operational_events::*;
    pub use super::super::operational_state::*;
    pub use super::super::operational_step::*;
}

pub mod bf16 {
    use crate::model_proofs::operational::core::*;
    use crate::model_proofs::operational::scalar::*;
    use crate::model_proofs::operational_step::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::machine::*;
    use verikernel_model::operational::bf16::*;
    use verikernel_model::operational::scalar::*;
    use verikernel_model::operational::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::number::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

/// All faults precede commit. For initialized bytes, success is equivalent
/// to permission for the exact widening; no other F32 code can be permitted.
pub proof fn lemma_load(
    ctx: ThreadContext,
    s: ThreadState,
    dst_f: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    index: nat,
)
    ensures
        ({
            let r = spec_load(ctx, s, dst_f, tmp_h, addr_rd, index);
            if dst_f.id >= s.f.len() {
                r == Err(StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst_f.id })
            } else {
                match spec_address(s, tmp_h, addr_rd) {
                    Err(f) => r == Err(f),
                    Ok(a) => if !s.mem.dom().contains(a) {
                        r == Err(StepFault::UninitializedRead { addr: a })
                    } else if !s.mem.dom().contains(a + 1) {
                        r == Err(StepFault::UninitializedRead { addr: a + 1 })
                    } else {
                        let h = spec_load_u16_le(s.mem, a);
                        let profile = cvt_f32_bf16(ctx.target_arch, h);
                        &&& r is Ok <==> profile.allows(h * 65536)
                        &&& r is Err ==> profile is Unsupported && r == Err(
                            StepFault::UnsupportedScalar,
                        )
                        &&& forall|y: int| #[trigger]
                            profile.allows(y) ==> y == h * 65536 && r is Ok
                    },
                }
            }
        }),
        spec_load(ctx, s, dst_f, tmp_h, addr_rd, index) matches Ok((t, e)) ==> {
            let a = e.addr;
            let h = e.bytes[0] + 256 * e.bytes[1];
            &&& dst_f.id < s.f.len() && tmp_h.id < s.h.len()
            &&& spec_current_rd(s, addr_rd) == Ok(a)
            &&& 0 <= a && a + 2 <= 18446744073709551616 && a % 2 == 0
            &&& spec_bytes_initialized(s.mem, a, 2)
            &&& s.mem.dom().contains(a) && s.mem.dom().contains(a + 1)
            &&& e.pc == s.pc && e.step_index == index && !e.is_write && e.width == 2
                && e.bytes.len() == 2
            &&& e.bytes[0] == s.mem[a] % 256 && e.bytes[1] == s.mem[a + 1] % 256
            &&& spec_mem_well_formed(s.mem) ==> e.bytes[0] == s.mem[a] && e.bytes[1] == s.mem[a + 1]
            &&& t.h[tmp_h.id as int] == Some(h) && spec_current_f(t, dst_f) == Ok(h * 65536)
            &&& cvt_f32_bf16(ctx.target_arch, h).allows(h * 65536)
            &&& t == (ThreadState {
                h: s.h.update(tmp_h.id as int, Some(h)),
                f: s.f.update(dst_f.id as int, Some(h * 65536)),
                ..s
            })
            &&& t.mem == s.mem && t.pc == s.pc && t.scalar_ordinal == s.scalar_ordinal
            &&& spec_same_register_shape(s, t)
            &&& spec_state_well_formed(s) ==> spec_state_well_formed(t)
        },
{
    reveal_with_fuel(spec_first_uninit_byte, 3);
    if let Ok((t, e)) = spec_load(ctx, s, dst_f, tmp_h, addr_rd, index) {
        let a = e.addr;
        lemma_first_uninit_byte_none_iff_initialized(s.mem, a, 2);
        let h = spec_load_u16_le(s.mem, a);
        assert(0 <= h < 65536);
        if spec_state_well_formed(s) {
            lemma_opt_seq_bounded_update(s.h, tmp_h.id as int, h, 65536);
            lemma_opt_seq_bounded_update(s.f, dst_f.id as int, h * 65536, 4294967296);
        }
    }
}

// Use the existing half-conversion theorem through the low half of a packed
// pair to establish nonemptiness for *every* castable source, not just examples.
pub(crate) proof fn lemma_narrowing(arch: TargetArch, x: int, request: int)
    ensures
        ({
            let r = spec_resolve_scalar(cvt_rn_bf16_f32(arch, x), request);
            &&& r is Ok <==> packed::castable(x)
            &&& r == Err(StepFault::UnsupportedScalar) <==> !Storage::F32.finite(x)
            &&& r == Err(StepFault::ExceptionalScalar) <==> Storage::F32.finite(x)
                && !packed::castable(x)
            &&& r matches Ok(h) ==> 0 <= h < 65536 && packed::rounded(arch, x, h)
        }),
{
    let profile = cvt_rn_bf16_f32(arch, x);
    lemma_resolve_scalar(profile, request);
    if Storage::F32.finite(x) {
        lemma_binary_value(Storage::F32, x);
        if packed::castable(x) {
            let word = crate::model_proofs::hardware_packed::lemma_packed_exists(arch, x, x);
            assert(profile.allows(word % 65536));
        }
    }
    vstd::set_lib::lemma_int_range(0, 65536);
}

/// The event is tied to both the pre-state source and the two initialized
/// post-state bytes. Every other byte, including holes, keeps its old status.
pub proof fn lemma_store_effects(
    ctx: ThreadContext,
    s: ThreadState,
    addr_rd: Reg64,
    tmp_h: Reg16,
    val_f: RegF32,
    index: nat,
)
    ensures
        spec_store(ctx, s, addr_rd, tmp_h, val_f, index) matches Ok((t, e)) ==> {
            let a = e.addr;
            let h = e.bytes[0] + 256 * e.bytes[1];
            &&& tmp_h.id < s.h.len() && spec_current_rd(s, addr_rd) == Ok(a)
            &&& 0 <= a && a + 2 <= 18446744073709551616 && a % 2 == 0
            &&& e.pc == s.pc && e.step_index == index && e.is_write && e.width == 2 && e.bytes.len()
                == 2
            &&& 0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256
            &&& spec_current_f(s, val_f) matches Ok(x) && {
                let profile = cvt_rn_bf16_f32(ctx.target_arch, x);
                &&& spec_resolve_scalar(profile, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(h)
                &&& profile.allows(h) && packed::rounded(ctx.target_arch, x, h)
            }
            &&& t.h[tmp_h.id as int] == Some(h)
            &&& t.mem.dom().contains(a) && t.mem.dom().contains(a + 1)
            &&& t.mem[a] == e.bytes[0] && t.mem[a + 1] == e.bytes[1]
            &&& spec_bytes_initialized(t.mem, a, 2) && spec_load_u16_le(t.mem, a) == h
            &&& forall|k: int|
                k < a || a + 2 <= k ==> {
                    &&& #[trigger] t.mem.dom().contains(k) == s.mem.dom().contains(k)
                    &&& s.mem.dom().contains(k) ==> t.mem[k] == s.mem[k]
                }
            &&& t == (ThreadState {
                h: s.h.update(tmp_h.id as int, Some(h)),
                scalar_ordinal: s.scalar_ordinal + 1,
                mem: s.mem.insert(a, h % 256).insert(a + 1, h / 256),
                ..s
            })
            &&& t.pc == s.pc && t.scalar_ordinal == s.scalar_ordinal + 1
            &&& spec_same_register_shape(s, t)
            &&& spec_state_well_formed(s) ==> spec_state_well_formed(t)
        },
{
    hide(cvt_rn_bf16_f32);
    if let Ok((t, e)) = spec_store(ctx, s, addr_rd, tmp_h, val_f, index) {
        let x = spec_current_f(s, val_f)->Ok_0;
        let request = (ctx.scalar_choices)(s.scalar_ordinal);
        let profile = cvt_rn_bf16_f32(ctx.target_arch, x);
        lemma_narrowing(ctx.target_arch, x, request);
        lemma_resolve_scalar(profile, request);
        let h = spec_resolve_scalar(profile, request)->Ok_0;
        assert(h == h % 256 + 256 * (h / 256));
        reveal_with_fuel(spec_bytes_initialized, 3);
        if spec_state_well_formed(s) {
            lemma_opt_seq_bounded_update(s.h, tmp_h.id as int, h, 65536);
            assert forall|k: int| #[trigger] t.mem.dom().contains(k) implies 0 <= k
                < 18446744073709551616 && 0 <= t.mem[k] < 256 by {
                if k != e.addr && k != e.addr + 1 {
                    assert(s.mem.dom().contains(k));
                }
            }
        }
    }
}

} // verus!
}

pub mod prefix {
    use crate::model_proofs::counted_loop::core::*;
    use crate::model_proofs::operational::core::*;
    use verikernel_model::counted_loop::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use vstd::prelude::*;

    verus! {

/// Replay reaches the witnessed endpoint, even for an empty prefix.
pub proof fn lemma_prefix_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
    ensures
        spec_trace_state_after(lines, ctx, init, n) == end,
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        lemma_prefix_state(lines, ctx, spec_next_state(lines, ctx, init), (n - 1) as nat, end);
    }
}

// Peeling a step advances the collector's base even if the head emits no event.
pub(crate) proof fn lemma_extend_from(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    base: nat,
    n: nat,
    end: ThreadState,
    t: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Next(t),
    ensures
        next_prefix(lines, ctx, init, n + 1, t),
        ({
            let before = spec_collect_trace_events_from(lines, ctx, init, base, n);
            let after = spec_collect_trace_events_from(lines, ctx, init, base, n + 1);
            match spec_step_mem_event(lines, ctx, end, base + n) {
                Some(e) => after == before.push(e),
                None => after == before,
            }
        }),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    if n == 0 {
        reveal_with_fuel(next_prefix, 2);
        reveal_with_fuel(spec_collect_trace_events_from, 2);
        if let Some(e) = spec_step_mem_event(lines, ctx, end, base) {
            assert(seq![e] + Seq::empty() =~= Seq::empty().push(e));
        }
    } else {
        let s = spec_next_state(lines, ctx, init);
        lemma_extend_from(lines, ctx, s, base + 1, (n - 1) as nat, end, t);
        if let Some(head) = spec_step_mem_event(lines, ctx, init, base) {
            if let Some(e) = spec_step_mem_event(lines, ctx, end, base + n) {
                let rest = spec_collect_trace_events_from(lines, ctx, s, base + 1, (n - 1) as nat);
                assert(seq![head] + rest.push(e) =~= (seq![head] + rest).push(e));
            }
        }
    }
}

/// Append a successful step. The event index counts steps, not earlier events.
pub proof fn lemma_extend_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
    t: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Next(t),
    ensures
        next_prefix(lines, ctx, init, n + 1, t),
        spec_trace_state_after(lines, ctx, init, n + 1) == t,
        ({
            let before = spec_collect_trace_events(lines, ctx, init, n);
            let after = spec_collect_trace_events(lines, ctx, init, n + 1);
            match spec_step_mem_event(lines, ctx, end, n) {
                Some(e) => e.step_index == n && after == before.push(e),
                None => after == before,
            }
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_extend_from(lines, ctx, init, 0, n, end, t);
    lemma_prefix_state(lines, ctx, init, n + 1, t);
    if let Some(e) = spec_step_mem_event(lines, ctx, end, n) {
        lemma_step_mem_event_fields(lines, ctx, end, n, e);
    }
}

/// A terminating fetch closes the trace without adding a step or an event.
pub proof fn lemma_terminate_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, n, end),
        spec_step(lines, ctx, end) == StepOutcome::Terminated(end),
    ensures
        spec_trace_state_after(lines, ctx, init, n) == end,
        spec_trace_outcome(lines, ctx, init, n) == StepOutcome::Terminated(end),
        spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end)),
        spec_trace_events(lines, ctx, init, n, spec_collect_trace_events(lines, ctx, init, n)),
{
    hide(spec_step);
    lemma_prefix_state(lines, ctx, init, n, end);
    lemma_prefix_trace(lines, ctx, init, n, end, n, StepOutcome::Terminated(end));
}

} // verus!
}

pub mod scalar {
    use crate::model_proofs::hardware::scalar::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CmpOp;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::machine::*;
    use verikernel_model::operational::scalar::*;
    use verikernel_model::operational::*;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::number::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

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
                KernelInst::Ex2ApproxF32 { ftz: true, .. } | KernelInst::RcpApproxFtzF32 { .. } => {
                    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

                    assert(ftz_outputs().contains(y));
                    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
                    lemma_layout(y);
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
        spec_is_next(lines, ctx, s) <==> dst.id < s.f.len() && (spec_scalar_result(
            inst,
            ctx.target_arch,
            s,
        ) matches Ok(result) && exists|y: int| result.allows(y)),
        spec_is_next(lines, ctx, s) ==> (spec_next_state(
            lines,
            ctx,
            s,
        ).f[dst.id as int] matches Some(y) && Storage::F32.finite(y) && (spec_scalar_result(
            inst,
            ctx.target_arch,
            s,
        ) matches Ok(result) && result.allows(y))),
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
    lemma_scalar_word(inst, ctx, s);
    if let Ok(result) = spec_scalar_result(inst, ctx.target_arch, s) {
        lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
    }
}

} // verus!
}
