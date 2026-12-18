//! The last add is immediately followed by reciprocal, multiply and store.
//! One thread prefix and one unprotected output coordinate only. Row inputs,
//! conversion, index alignment, range and a policy-appropriate budget remain
//! obligations, as do coverage, interference and persistence after this store.
use super::*;
use crate::effects::{
    self,
    element::{self, ownership},
};
use crate::hardware::scalar::envelope::normalization::{self, execution as norm};
use crate::ir::*;
use crate::operational::*;
use operand::{
    live::{self, trace},
    Cell, Run,
};
use verimath_model::opspec::{expr::weighted::application, semantics};

mod controls;
pub mod suffix;

verus! {

/// The target is selected from the frozen output table, not identified by
/// the address reached by the store. Evaluate its body in the outer frame.
pub ghost struct Output {
    pub slot: int,
    pub cell: Cell,
    pub mass: ValueId,
    pub numerator: ValueId,
    pub root: ValueId,
}

impl Output {
    pub open spec fn declared(self, e: weighted::Environment) -> bool {
        let c = self.cell;
        let outputs = e.op.math.outputs@;
        &&& 0 <= self.slot < outputs.len()
        &&& outputs[self.slot].target == c.buf && outputs[self.slot].body == self.root
        &&& e.coords == seq![c.index] && e.locals == Seq::empty()
        &&& effects::f32_cell(&e.op, &e.input, c.buf, e.coords)
        &&& expr::buffer_dtype_at(&e.op, c.buf as int) == Storage::F32
        &&& !semantics::protected_location(&e.op, c.buf as int, e.coords)
    }

    pub open spec fn seeded(
        self,
        e: weighted::Environment,
        sums: weighted::Sums,
        lo: int,
        hi: int,
    ) -> bool {
        &&& e.seeded(self.mass, sums.mass.step, lo, hi)
        &&& e.seeded(self.numerator, sums.numerator.step, lo, hi)
        &&& expr::node_at(e.nodes, self.root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: self.numerator, rhs: self.mass },
        )
    }

    pub open spec fn address(self, r: Run) -> int {
        effects::f32_address(r.ctx, self.cell.buf, seq![self.cell.index])
    }
}

proof fn lemma_address(r: Run, e: weighted::Environment, out: Output)
    requires
        r.bound(e),
        out.declared(e),
    ensures
        0 <= out.address(r),
        out.address(r) + 4 <= 18446744073709551616,
        out.address(r) % 4 == 0,
        out.address(r) == element::at(&e.op, r.ctx, out.cell.buf, e.coords),
{
    hide(ownership::binding);
    hide(effects::f32_cell);
    ownership::lemma_cell_bounds(
        &e.op,
        &e.input,
        r.params,
        r.ctx,
        r.init.mem,
        out.cell.buf,
        e.coords,
    );
}

/// The actual signed error is charged before normalization. Nothing about
/// the choice of reciprocal, quotient or the success of the suffix is input.
pub proof fn lemma_normalized_store(
    r: Run,
    loads: Seq<nat>,
    masks: Seq<nat>,
    rows: Seq<execution::Row>,
    e: weighted::Environment,
    a: application::Applications,
    src: application::Sources,
    xs: Samples,
    lo: int,
    hi: int,
    out: Output,
    tail: suffix::Tail,
    tolerance: Cut,
)
    requires
        r.bound(e),
        a.indexed(e, src, xs, lo, hi),
        xs.has_active(lo, hi),
        out.declared(e),
        out.seeded(e, a.sums, lo, hi),
        loads.len() == masks.len() == rows.len() == hi - lo,
        execution::ready(r.lines, r.ctx, r.init, rows),
        forall|i: int|
            0 <= i < rows.len() ==> {
                let row = #[trigger] rows[i];
                &&& live::load(r, loads[i], row)
                &&& live::original(r, e, loads[i], live::cell(src, lo + i))
                &&& live::mask(r, masks[i], row, xs.active[lo + i])
            },
        ({
            let last = rows.last();
            let steps = execution::steps(r.lines, r.ctx, r.init, rows);
            let exact = xs.fold(lo, hi, Cut::point(0real));
            &&& tail.follows(last)
            &&& tail.fetch(r.lines, r.before(last.step_index + 2), out.address(r))
            &&& norm::in_range(r.ctx.target_arch, at(steps, rows.len() as int))
            &&& tolerance.wf()
            &&& suffix::budget(r.ctx.target_arch, steps, exact.numerator.div(exact.mass), tolerance)
        }),
    ensures
        rows.len() > 0,
        a.sums.paired(e, xs, lo, hi),
        ({
            let last = rows.last();
            let k = last.step_index + 2;
            let steps = execution::steps(r.lines, r.ctx, r.init, rows);
            let n = rows.len() as int;
            let p = at(steps, n);
            let q = tail.word(r, k);
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let c = out.cell;
            let bits = spec_load_u32_le(r.before(k + 3).mem, out.address(r));
            &&& ordered(r.ctx.target_arch, steps, xs, lo, hi)
            &&& last.committed(r.lines, r.ctx, r.before(last.step_index), at(steps, n - 1))
            &&& tail.regs.ready(r.lines, r.before(k), p)
            &&& tail.committed(r, k, p, out.address(r))
            &&& r.event(k + 2) matches Some(ev) && ownership::permitted_at(
                &e.op,
                &e.input,
                r.ctx,
                ev,
                c.buf,
                seq![c.index],
            )
            &&& bits == q && Storage::F32.finite(bits)
            &&& p.totals().residual(y) == signed(steps, n, y)
            &&& Storage::F32.decode(p.mass) > 0real && has_positive(steps, n)
            &&& within_budget(steps, n, y, q, tolerance)
            &&& exact.mass.above(0real) && y.wf()
            &&& weighted::denotes(e.at(e.locals, out.mass), exact.mass)
            &&& weighted::denotes(e.at(e.locals, out.numerator), exact.numerator)
            &&& weighted::denotes(
                expr::eval_expr(
                    &e.op,
                    &e.input,
                    seq![c.index],
                    Seq::empty(),
                    &e.op.math.outputs@[out.slot].body,
                ),
                y,
            )
            &&& Cut::point(Storage::F32.decode(bits)).sub(y).abs().le(tolerance)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(spec_load_u32_le);
    hide(expr::eval_node);
    hide(weighted::denotes);
    hide(weighted::Sums::paired);
    hide(application::Applications::operands);
    hide(application::Sources::slot);
    hide(ownership::binding);
    hide(execution::ready);
    hide(execution::Row::committed);
    hide(live::load);
    hide(live::original);
    hide(live::mask);
    hide(trace::path);
    hide(norm::in_range);
    hide(norm::Registers::committed);
    hide(suffix::budget);
    hide(signed);
    hide(within_budget);
    hide(Cut::wf);
    let steps = execution::steps(r.lines, r.ctx, r.init, rows);
    let n = rows.len() as int;
    let exact = xs.fold(lo, hi, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    lemma_point(0real);
    sums::lemma_normalized(xs, lo, hi, Cut::point(0real));
    live::lemma_ordered_fold(r, loads, masks, rows, e, a, src, xs, lo, hi, y);
    assert(n > 0);
    let last = rows[n - 1];
    let k = last.step_index + 2;
    assert(trace::path(r, k));
    lemma_address(r, e, out);
    suffix::lemma_finish(r, k, tail, out.address(r), steps, y, tolerance);
    lemma_quotient_bound(
        r.ctx.target_arch,
        steps,
        e,
        a.sums,
        xs,
        lo,
        hi,
        out.mass,
        out.numerator,
        out.root,
        tail.word(r, k),
        tolerance,
    );
}

} // verus!
