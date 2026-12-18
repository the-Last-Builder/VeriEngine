//! Two adjacent scalar commits in one thread. The incoming register pair
//! must already be justified; this does not establish prefix reachability.
use super::*;
use crate::ir::*;
use crate::operational::{scalar as op, *};

mod controls;

verus! {

pub ghost struct Registers {
    pub numerator: RegF32,
    pub mass: RegF32,
    pub reciprocal: RegF32,
    pub quotient: RegF32,
}

impl Registers {
    pub open spec fn rcp(self) -> KernelInst {
        KernelInst::RcpApproxFtzF32 { dst_f: self.reciprocal, src_f: self.mass }
    }

    pub open spec fn mul(self) -> KernelInst {
        KernelInst::MulRnF32 {
            dst_f: self.quotient,
            lhs_f: self.numerator,
            rhs_f32: F32Operand::Reg { reg: self.reciprocal },
        }
    }

    /// The mass may be overwritten in place. Only the numerator is live
    /// across the first write; both multiply sources die before its write.
    pub open spec fn ready(
        self,
        lines: Seq<FlatPtxLine>,
        s: ThreadState,
        p: accumulation::Pair,
    ) -> bool {
        &&& s.pc + 1 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: self.rcp() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: self.mul() })
        &&& spec_current_f(s, self.mass) == Ok(p.mass)
        &&& spec_current_f(s, self.numerator) == Ok(p.numerator)
        &&& self.reciprocal.id != self.numerator.id
        &&& self.reciprocal.id < s.f.len()
        &&& self.quotient.id < s.f.len()
    }

    /// Project the intermediate before any reuse, and the quotient only
    /// after the second commit. Requests outside the allowed sets may differ
    /// from the actual words; neither set is restricted to the request.
    pub open spec fn committed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        p: accumulation::Pair,
    ) -> bool {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let r = mid.f[self.reciprocal.id as int]->Some_0;
        let q = out.f[self.quotient.id as int]->Some_0;
        let first = rcp_approx_ftz_f32(ctx.target_arch, p.mass);
        let second = mul_rn_f32(ctx.target_arch, p.numerator, r);
        &&& spec_step(lines, ctx, s) == StepOutcome::Next(mid)
        &&& spec_step(lines, ctx, mid) == StepOutcome::Next(out)
        &&& mid == (ThreadState {
            pc: s.pc + 1,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: s.f.update(self.reciprocal.id as int, Some(r)),
            ..s
        })
        &&& out == (ThreadState {
            pc: s.pc + 2,
            scalar_ordinal: s.scalar_ordinal + 2,
            f: mid.f.update(self.quotient.id as int, Some(q)),
            ..mid
        })
        &&& spec_current_f(mid, self.numerator) == Ok(p.numerator)
        &&& spec_current_f(mid, self.reciprocal) == Ok(r)
        &&& spec_current_f(out, self.quotient) == Ok(q)
        &&& op::spec_scalar_result(self.rcp(), ctx.target_arch, s) == Ok(first)
        &&& op::spec_scalar_result(self.mul(), ctx.target_arch, mid) == Ok(second)
        &&& op::spec_resolve_scalar(first, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(r)
        &&& op::spec_resolve_scalar(second, (ctx.scalar_choices)(s.scalar_ordinal + 1)) == Ok(q)
        &&& first.allows(r) && second.allows(q)
    }
}

pub open spec fn in_range(arch: TargetArch, p: accumulation::Pair) -> bool {
    let t = Storage::F32;
    &&& 0x00800000 <= p.mass <= 0x7f7fffff
    &&& abs(t.decode(p.numerator)) + reciprocal_charge(arch, p.numerator, p.mass) < t.decode(p.mass)
        * (two(128) - two(103))
}

/// The multiply has a result for every reciprocal, not just for the
/// existence witness. No restriction on the incoming choice stream.
pub proof fn lemma_execute(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: Registers,
    p: accumulation::Pair,
)
    requires
        regs.ready(lines, s, p),
        Storage::F32.finite(p.numerator),
        in_range(ctx.target_arch, p),
    ensures
        regs.committed(lines, ctx, s, p),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    reveal(op::spec_scalar_result);
    let arch = ctx.target_arch;
    let witness = lemma_nonempty(arch, p.numerator, p.mass);
    let first = rcp_approx_ftz_f32(arch, p.mass);
    assert(first.allows(witness));
    assert(exists|r: int| first.allows(r));
    op::lemma_scalar_step(lines, ctx, s, regs.rcp(), regs.reciprocal, 0);
    let mid = spec_next_state(lines, ctx, s);
    let r = mid.f[regs.reciprocal.id as int]->Some_0;
    assert(first.allows(r));
    assert(spec_current_f(mid, regs.numerator) == Ok(p.numerator));
    assert(exists|q: int| mul_rn_f32(arch, p.numerator, r).allows(q));
    op::lemma_scalar_step(lines, ctx, mid, regs.mul(), regs.quotient, 1);
}

/// Charge the actual final word against the signed prefix at the same
/// target. Narrowing or storing this word requires a separate argument.
pub proof fn lemma_charged(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    regs: Registers,
    steps: Seq<accumulation::Step>,
    end: int,
    y: Cut,
    tolerance: Cut,
)
    requires
        accumulation::admissible(ctx.target_arch, steps),
        0 <= end <= steps.len(),
        y.wf(),
        tolerance.wf(),
        ({
            let p = accumulation::at(steps, end);
            &&& regs.ready(lines, s, p)
            &&& in_range(ctx.target_arch, p)
            &&& accumulation::signed(steps, end, y).abs().add(
                Cut::point(radius(ctx.target_arch, p.numerator, p.mass)),
            ).le(tolerance.mul(Cut::point(Storage::F32.decode(p.mass))))
        }),
    ensures
        regs.committed(lines, ctx, s, accumulation::at(steps, end)),
        accumulation::has_positive(steps, end),
        ({
            let mid = spec_next_state(lines, ctx, s);
            let out = spec_next_state(lines, ctx, mid);
            let q = out.f[regs.quotient.id as int]->Some_0;
            &&& Storage::F32.finite(q)
            &&& accumulation::within_budget(steps, end, y, q, tolerance)
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(tolerance)
        }),
{
    hide(spec_step);
    let arch = ctx.target_arch;
    accumulation::lemma_prefix(arch, steps, end, y);
    lemma_execute(lines, ctx, s, regs, accumulation::at(steps, end));
    let mid = spec_next_state(lines, ctx, s);
    let out = spec_next_state(lines, ctx, mid);
    let r = mid.f[regs.reciprocal.id as int]->Some_0;
    let q = out.f[regs.quotient.id as int]->Some_0;
    lemma_within_budget(arch, steps, end, y, r, q, tolerance);
}

} // verus!
