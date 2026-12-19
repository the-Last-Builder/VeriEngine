//! Two adjacent fetches from a supplied thread state. A true mask selects
//! literal +0, not a skipped exponential. The predicate's meaning for the
//! input domain and the reachability of this state are separate obligations.
use super::*;
use crate::ir::*;
use crate::operational::{scalar as op, *};

mod controls;
pub mod precision;

verus! {

pub ghost struct Registers {
    pub src: RegF32,
    pub exponential: RegF32,
    pub weight: RegF32,
    pub mask: Pred,
}

impl Registers {
    pub open spec fn exp(self) -> KernelInst {
        KernelInst::Ex2ApproxF32 { dst_f: self.exponential, src_f: self.src, ftz: true }
    }

    pub open spec fn select(self) -> KernelInst {
        KernelInst::SelpF32 {
            dst_f: self.weight,
            a_f32: F32Operand::Bits { bits: 0 },
            b_f: self.exponential,
            pred: self.mask,
        }
    }

    pub open spec fn fetched(self, lines: Seq<FlatPtxLine>, s: ThreadState, a: int) -> bool {
        &&& s.pc + 1 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: self.exp() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: self.select() })
        &&& spec_current_f(s, self.src) == Ok(a)
        &&& self.exponential.id < s.f.len()
    }

    pub open spec fn ready(
        self,
        lines: Seq<FlatPtxLine>,
        s: ThreadState,
        a: int,
        masked: bool,
    ) -> bool {
        &&& self.fetched(lines, s, a)
        &&& self.weight.id < s.f.len()
        &&& spec_current_p(s, self.mask) == Ok(masked)
    }

    pub open spec fn computed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let result = ex2_approx_ftz_f32(ctx.target_arch, a);
        &&& spec_step(lines, ctx, s) == StepOutcome::Next(mid)
        &&& mid == (ThreadState {
            pc: s.pc + 1,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: s.f.update(self.exponential.id as int, Some(raw)),
            ..s
        })
        &&& spec_current_f(mid, self.exponential) == Ok(raw)
        &&& op::spec_scalar_result(self.exp(), ctx.target_arch, s) == Ok(result)
        &&& op::spec_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(raw)
        &&& result.allows(raw)
    }

    /// All three F32 handles may alias. Read the raw word before the select
    /// overwrites it, and the selected word only from the second commit.
    pub open spec fn committed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
        masked: bool,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let word = out.f[self.weight.id as int]->Some_0;
        &&& self.computed(lines, ctx, s, a)
        &&& spec_current_p(mid, self.mask) == Ok(masked)
        &&& word == (if masked {
            0int
        } else {
            raw
        })
        &&& spec_step(lines, ctx, mid) == StepOutcome::Next(out)
        &&& out == (ThreadState {
            pc: s.pc + 2,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: mid.f.update(self.weight.id as int, Some(word)),
            ..mid
        })
        &&& spec_current_f(out, self.weight) == Ok(word)
    }

    pub open spec fn bounded(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        a: int,
        masked: bool,
        b: RationalRange,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let raw = mid.f[self.exponential.id as int]->Some_0;
        let word = out.f[self.weight.id as int]->Some_0;
        &&& ex2_bounds(ctx.target_arch, a, b).contains(raw)
        &&& flushed(a).num == 0 ==> raw == 0x3f800000
        &&& selected_bounds(ctx.target_arch, a, masked, b).contains(word)
    }
}

pub open spec fn selected_bounds(
    arch: TargetArch,
    a: int,
    masked: bool,
    b: RationalRange,
) -> RationalRange {
    if masked {
        RationalRange { lo: rat_zero(), hi: rat_zero() }
    } else {
        ex2_bounds(arch, a, b)
    }
}

/// There is no selector or non-emptiness premise for this decision. Ex2
/// classifies nonfinite inputs, high exponents and empty filters as unsupported,
/// not as RN overflow. None can advance to a masking instruction.
pub proof fn lemma_exponent(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: Registers,
    a: int,
)
    requires
        regs.fetched(lines, s, a),
    ensures
        spec_is_next(lines, ctx, s) <==> exists|y: int|
            ex2_approx_ftz_f32(ctx.target_arch, a).allows(y),
        spec_is_next(lines, ctx, s) ==> regs.computed(lines, ctx, s, a),
        !spec_is_next(lines, ctx, s) ==> spec_step(lines, ctx, s) == StepOutcome::Faulted(
            s,
            StepFault::UnsupportedScalar,
        ),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    reveal(op::spec_scalar_result);
    let result = ex2_approx_ftz_f32(ctx.target_arch, a);
    assert(!(result is Exceptional));
    op::lemma_resolve_scalar(result, (ctx.scalar_choices)(s.scalar_ordinal));
    op::lemma_scalar_step(lines, ctx, s, regs.exp(), regs.exponential, 0);
}

proof fn lemma_select(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    mid: ThreadState,
    regs: Registers,
    raw: int,
)
    requires
        mid.pc < lines.len(),
        lines[mid.pc as int] == (FlatPtxLine::Inst { inst: regs.select() }),
        spec_current_f(mid, regs.exponential) == Ok(raw),
        regs.weight.id < mid.f.len(),
    ensures
        spec_step(lines, ctx, mid) == match spec_current_p(mid, regs.mask) {
            Err(f) => StepOutcome::Faulted(mid, f),
            Ok(masked) => StepOutcome::Next(
                ThreadState {
                    pc: mid.pc + 1,
                    f: mid.f.update(
                        regs.weight.id as int,
                        Some(
                            if masked {
                                0int
                            } else {
                                raw
                            },
                        ),
                    ),
                    ..mid
                },
            ),
        },
{
}

proof fn zero_range()
    ensures
        (RationalRange { lo: rat_zero(), hi: rat_zero() }).contains(0),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == rat_real(rat_zero())) by (compute);
    lemma_binary_value(Storage::F32, 0);
    lemma_rat_compare(rat_zero(), binary_value(Storage::F32, 0));
    lemma_rat_compare(binary_value(Storage::F32, 0), rat_zero());
}

/// Existence suffices for every stream, including a rejected request. The
/// fallback bracket is derived from the actual source even on the masked path.
pub proof fn lemma_execute(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: Registers,
    a: int,
    masked: bool,
)
    requires
        regs.ready(lines, s, a, masked),
        exists|y: int| ex2_approx_ftz_f32(ctx.target_arch, a).allows(y),
    ensures
        regs.committed(lines, ctx, s, a, masked),
        regs.bounded(lines, ctx, s, a, masked, RationalRange::dyadic(bin::ideal_bin(flushed(a)))),
{
    hide(spec_exec_inst);
    hide(ex2_approx_ftz_f32);
    lemma_exponent(lines, ctx, s, regs, a);
    let mid = spec_next_state(lines, ctx, s);
    let raw = mid.f[regs.exponential.id as int]->Some_0;
    lemma_select(lines, ctx, mid, regs, raw);
    lemma_ex2_bin(ctx.target_arch, a, raw);
    if masked {
        zero_range();
    }
}

/// Retain the automatic bin as well as any independent, possibly tighter,
/// rational enclosure of the completed exponential of the flushed input.
pub proof fn lemma_bracket(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: Registers,
    a: int,
    masked: bool,
    b: RationalRange,
)
    requires
        regs.ready(lines, s, a, masked),
        exists|y: int| ex2_approx_ftz_f32(ctx.target_arch, a).allows(y),
        b.covers(ex2::ideal(flushed(a))),
    ensures
        regs.committed(lines, ctx, s, a, masked),
        regs.bounded(lines, ctx, s, a, masked, RationalRange::dyadic(bin::ideal_bin(flushed(a)))),
        regs.bounded(lines, ctx, s, a, masked, b),
{
    hide(spec_step);
    hide(ex2_approx_ftz_f32);
    lemma_execute(lines, ctx, s, regs, a, masked);
    let mid = spec_next_state(lines, ctx, s);
    lemma_ex2(ctx.target_arch, a, mid.f[regs.exponential.id as int]->Some_0, b);
}

} // verus!
