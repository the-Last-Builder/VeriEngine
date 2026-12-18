//! Adjacent FMA and add on one scalar stream. The producer must justify
//! the conversion and the incoming words. Neither input provenance nor
//! reachability of the starting thread state follows from this fragment.
use super::*;
use crate::ir::*;
use crate::operational::{scalar as op, *};

mod controls;

verus! {

pub ghost struct Registers {
    pub wide: RegF32,
    pub value: RegF32,
    pub numerator: RegF32,
    pub weight: RegF32,
    pub mass: RegF32,
    pub dst_numerator: RegF32,
    pub dst_mass: RegF32,
}

impl Registers {
    pub open spec fn fma(self) -> KernelInst {
        KernelInst::FmaRnF32 {
            dst_f: self.dst_numerator,
            a_f: self.wide,
            b_f: self.value,
            c_f: self.numerator,
        }
    }

    pub open spec fn add(self) -> KernelInst {
        KernelInst::AddRnF32 {
            dst_f: self.dst_mass,
            lhs_f: self.mass,
            rhs_f32: F32Operand::Reg { reg: self.weight },
        }
    }
}

/// The dynamic step index counts all successful instructions from the
/// common starting state. It is neither the PC nor the scalar ordinal.
pub ghost struct Row {
    pub step_index: nat,
    pub regs: Registers,
    pub weight: int,
    pub half: int,
    pub wide: int,
    pub value: int,
}

impl Row {
    /// Only the add's two inputs are live across the FMA write. Both
    /// outputs must survive the add. Either total may be updated in place.
    pub open spec fn ready(self, lines: Seq<FlatPtxLine>, s: ThreadState, prior: Pair) -> bool {
        let r = self.regs;
        &&& s.pc + 1 < lines.len()
        &&& lines[s.pc as int] == (FlatPtxLine::Inst { inst: r.fma() })
        &&& lines[s.pc as int + 1] == (FlatPtxLine::Inst { inst: r.add() })
        &&& spec_current_f(s, r.wide) == Ok(self.wide)
        &&& spec_current_f(s, r.value) == Ok(self.value)
        &&& spec_current_f(s, r.numerator) == Ok(prior.numerator)
        &&& spec_current_f(s, r.weight) == Ok(self.weight)
        &&& spec_current_f(s, r.mass) == Ok(prior.mass)
        &&& r.dst_numerator.id < s.f.len()
        &&& r.dst_mass.id < s.f.len()
        &&& r.dst_numerator.id != r.weight.id
        &&& r.dst_numerator.id != r.mass.id
        &&& r.dst_numerator.id != r.dst_mass.id
    }

    pub open spec fn converted(self, arch: TargetArch) -> bool {
        &&& Storage::F32.decode(self.weight) >= 0real
        &&& cvt_rn_bf16_f32(arch, self.weight).allows(self.half)
        &&& cvt_f32_bf16(arch, self.half).allows(self.wide)
    }

    pub open spec fn in_range(self, prior: Pair) -> bool {
        let t = Storage::F32;
        &&& t.finite(self.value)
        &&& t.finite(prior.numerator) && t.finite(prior.mass)
        &&& t.castable(t.decode(self.wide) * t.decode(self.value) + t.decode(prior.numerator))
        &&& t.castable(t.decode(prior.mass) + t.decode(self.weight))
    }

    /// Read both totals after the second commit, not from request words.
    pub open spec fn selected(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
    ) -> Step {
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        Step {
            weight: self.weight,
            half: self.half,
            wide: self.wide,
            value: self.value,
            out: Pair {
                numerator: out.f[self.regs.dst_numerator.id as int]->Some_0,
                mass: out.f[self.regs.dst_mass.id as int]->Some_0,
            },
        }
    }

    pub open spec fn committed(
        self,
        lines: Seq<FlatPtxLine>,
        ctx: ThreadContext,
        s: ThreadState,
        prior: Pair,
    ) -> bool {
        let r = self.regs;
        let mid = spec_next_state(lines, ctx, s);
        let out = spec_next_state(lines, ctx, mid);
        let step = self.selected(lines, ctx, s);
        let p = step.out;
        let fma = fma_rn_f32(ctx.target_arch, self.wide, self.value, prior.numerator);
        let add = add_rn_f32(ctx.target_arch, prior.mass, self.weight);
        &&& spec_step(lines, ctx, s) == StepOutcome::Next(mid)
        &&& spec_step(lines, ctx, mid) == StepOutcome::Next(out)
        &&& mid == (ThreadState {
            pc: s.pc + 1,
            scalar_ordinal: s.scalar_ordinal + 1,
            f: s.f.update(r.dst_numerator.id as int, Some(p.numerator)),
            ..s
        })
        &&& out == (ThreadState {
            pc: s.pc + 2,
            scalar_ordinal: s.scalar_ordinal + 2,
            f: mid.f.update(r.dst_mass.id as int, Some(p.mass)),
            ..mid
        })
        &&& spec_current_f(mid, r.mass) == Ok(prior.mass)
        &&& spec_current_f(mid, r.weight) == Ok(self.weight)
        &&& spec_current_f(out, r.dst_numerator) == Ok(p.numerator)
        &&& spec_current_f(out, r.dst_mass) == Ok(p.mass)
        &&& op::spec_scalar_result(r.fma(), ctx.target_arch, s) == Ok(fma)
        &&& op::spec_scalar_result(r.add(), ctx.target_arch, mid) == Ok(add)
        &&& op::spec_resolve_scalar(fma, (ctx.scalar_choices)(s.scalar_ordinal)) == Ok(p.numerator)
        &&& op::spec_resolve_scalar(add, (ctx.scalar_choices)(s.scalar_ordinal + 1)) == Ok(p.mass)
        &&& step.allowed(ctx.target_arch, prior)
    }
}

proof fn nonempty(arch: TargetArch, row: Row, prior: Pair)
    requires
        row.converted(arch),
        row.in_range(prior),
    ensures
        exists|n: int| fma_rn_f32(arch, row.wide, row.value, prior.numerator).allows(n),
        exists|d: int| add_rn_f32(arch, prior.mass, row.weight).allows(d),
{
    hide(fma_rn_f32);
    hide(add_rn_f32);
    cast(arch, row.weight, row.half, row.wide);
    let n = rounding::lemma_fma_singleton(arch, row.wide, row.value, prior.numerator);
    let d = rounding::binary::lemma_add_singleton(arch, prior.mass, row.weight);
    assert(fma_rn_f32(arch, row.wide, row.value, prior.numerator).allows(n));
    assert(add_rn_f32(arch, prior.mass, row.weight).allows(d));
}

/// Local execution from the given pre-state for arbitrary requests.
pub proof fn lemma_execute(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    row: Row,
    prior: Pair,
)
    requires
        row.ready(lines, s, prior),
        row.converted(ctx.target_arch),
        row.in_range(prior),
    ensures
        row.committed(lines, ctx, s, prior),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    reveal(op::spec_scalar_result);
    nonempty(ctx.target_arch, row, prior);
    let r = row.regs;
    op::lemma_scalar_step(lines, ctx, s, r.fma(), r.dst_numerator, row.step_index);
    let mid = spec_next_state(lines, ctx, s);
    assert(spec_current_f(mid, r.mass) == Ok(prior.mass));
    assert(spec_current_f(mid, r.weight) == Ok(row.weight));
    op::lemma_scalar_step(lines, ctx, mid, r.add(), r.dst_mass, row.step_index + 1);
}

pub open spec fn steps(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
) -> Seq<Step> {
    Seq::new(
        rows.len(),
        |i: int|
            rows[i].selected(
                lines,
                ctx,
                spec_trace_state_after(lines, ctx, start, rows[i].step_index),
            ),
    )
}

/// The gaps may contain other instructions. Check the actual prior totals
/// again at each fetch, including both zero words at the first row.
pub open spec fn ready(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
) -> bool {
    let xs = steps(lines, ctx, start, rows);
    forall|i: int|
        0 <= i < rows.len() ==> {
            let row = #[trigger] rows[i];
            let s = spec_trace_state_after(lines, ctx, start, row.step_index);
            let prior = at(xs, i);
            &&& i > 0 ==> rows[i - 1].step_index + 2 <= row.step_index
            &&& row.ready(lines, s, prior)
            &&& row.converted(ctx.target_arch)
            &&& row.in_range(prior)
        }
}

/// This projection alone can stutter on a fault. Each selected row must
/// independently establish both Next tags through lemma_execute.
proof fn advance(lines: Seq<FlatPtxLine>, ctx: ThreadContext, start: ThreadState, index: nat)
    ensures
        spec_trace_state_after(lines, ctx, start, index + 1) == spec_next_state(
            lines,
            ctx,
            spec_trace_state_after(lines, ctx, start, index),
        ),
    decreases index,
{
    hide(spec_step);
    if let StepOutcome::Next(next) = spec_step(lines, ctx, start) {
        if index == 0 {
            assert(spec_trace_state_after(lines, ctx, next, 0) == next);
        } else {
            advance(lines, ctx, next, (index - 1) as nat);
        }
    }
}

/// Fold the selected words on the same trace. This says nothing about
/// which keys the rows cover, normalization, or the rest of the run.
pub proof fn lemma_fold(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
    end: int,
    y: Cut,
)
    requires
        ready(lines, ctx, start, rows),
        0 <= end <= rows.len(),
        y.wf(),
    ensures
        ({
            let xs = steps(lines, ctx, start, rows);
            let p = at(xs, end);
            let t = Storage::F32;
            &&& admissible(ctx.target_arch, xs)
            &&& t.finite(p.numerator) && t.finite(p.mass)
            &&& t.decode(p.mass) >= 0real
            &&& (t.decode(p.mass) > 0real) == has_positive(xs, end)
            &&& signed(xs, end, y).wf()
            &&& p.totals().residual(y) == signed(xs, end, y)
            &&& forall|i: int|
                0 <= i < rows.len() ==> {
                    let row = #[trigger] rows[i];
                    let s = spec_trace_state_after(lines, ctx, start, row.step_index);
                    let out = spec_trace_state_after(lines, ctx, start, row.step_index + 2);
                    &&& row.committed(lines, ctx, s, at(xs, i))
                    &&& spec_current_f(out, row.regs.dst_numerator) == Ok(xs[i].out.numerator)
                    &&& spec_current_f(out, row.regs.dst_mass) == Ok(xs[i].out.mass)
                }
        }),
{
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let xs = steps(lines, ctx, start, rows);
    assert forall|i: int| 0 <= i < rows.len() implies {
        let row = #[trigger] rows[i];
        let s = spec_trace_state_after(lines, ctx, start, row.step_index);
        let out = spec_trace_state_after(lines, ctx, start, row.step_index + 2);
        &&& row.committed(lines, ctx, s, at(xs, i))
        &&& spec_current_f(out, row.regs.dst_numerator) == Ok(xs[i].out.numerator)
        &&& spec_current_f(out, row.regs.dst_mass) == Ok(xs[i].out.mass)
    } by {
        let row = rows[i];
        let s = spec_trace_state_after(lines, ctx, start, row.step_index);
        lemma_execute(lines, ctx, s, row, at(xs, i));
        advance(lines, ctx, start, row.step_index);
        advance(lines, ctx, start, row.step_index + 1);
    }
    assert forall|i: int| 0 <= i < xs.len() implies #[trigger] xs[i].allowed(
        ctx.target_arch,
        at(xs, i),
    ) by {
        let row = rows[i];
        let s = spec_trace_state_after(lines, ctx, start, row.step_index);
        assert(row.committed(lines, ctx, s, at(xs, i)));
    }
    lemma_prefix(ctx.target_arch, xs, end, y);
}

} // verus!
