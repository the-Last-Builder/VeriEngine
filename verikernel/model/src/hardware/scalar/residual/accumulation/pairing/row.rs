//! Compose the two score passes, selected uncast row and normalization
//! store. Only the original buffers supply magnitude bounds.
use super::super::precision as history;
use super::*;
use crate::effects::element::{self, ownership};
use crate::hardware::scalar::envelope::shift::Shift;
use crate::operational::*;
use operand::{
    live,
    product::{
        input,
        weights::{contribution::*, Schedule},
    },
    Run,
};
use output::{store::Tail, Output};
use verimath_model::opspec::expr::{
    inner_product::indexed,
    weighted::application::{
        self,
        grouped::{self, score::Inputs},
    },
};

pub mod cell;
mod charge;
pub mod grid;
pub mod image;
pub mod update;

verus! {

pub open spec fn values(row: grouped::Row, b: Inputs) -> indexed::Row {
    indexed::Row { buffer: b.v, length: (row.groups * row.time * row.width) as u64, base: 0 }
}

// Discharge the numerical preconditions without opening the destination
// address or store. Preserve the live per-row witnesses for that consumer.
proof fn totals(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    a: application::Applications,
    s: Schedule,
    f: Fold,
    tail: Tail,
    tolerance: Cut,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        row.time <= 384,
        input::declared(e, values(row, b)),
        a.indexed(e, row.sources(b.v), b.samples(e, row), 0, row.time as int),
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        tolerance.wf(),
        Cut::point(49real / 1000real).le(tolerance),
    ensures
        ({
            let steps = f.steps(r);
            let n = row.time as int;
            let p = at(steps, n);
            let exact = b.samples(e, row).fold(0, n, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let rows = f.rows(r);
            let masks = s.masks();
            let xs = b.samples(e, row);
            let arch = r.ctx.target_arch;
            &&& f.loads.len() == masks.len() == rows.len() == steps.len() == n
            &&& xs.has_active(0, n) && history::bounded(steps)
            &&& ordered(arch, steps, xs, 0, n)
            &&& 63real / 64real <= Storage::F32.decode(p.mass) <= 512real
            &&& signed(steps, n, y).abs().le(Cut::point(Storage::F32.decode(p.mass) / 25real))
            &&& tail.in_range(arch, p)
            &&& output::store::budget(arch, steps, y, tail.inherited(arch, p, tolerance))
            &&& exact.normalized() == Some(y) && y.abs().le(Cut::point(1real))
            &&& forall|j: int|
                0 <= j < n ==> {
                    let u = #[trigger] rows[j];
                    &&& live::load(r, f.loads[j], u)
                    &&& live::original(r, e, f.loads[j], live::cell(row.sources(b.v), j))
                    &&& live::mask(r, masks[j], u, xs.active[j])
                }
        }),
{
    hide(Run::bound);
    hide(input::declared);
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(Fold::wired);
    hide(execution::ready);
    hide(execution::steps);
    hide(application::Applications::indexed);
    hide(Inputs::samples);
    hide(weighted::Sums::paired);
    hide(issued);
    hide(live::load);
    hide(ordered);
    hide(charges);
    hide(Cut::abs);
    hide(Samples::fold);
    hide(output::store::budget);
    let (x, winner) = lemma_contribution(r, e, row, b, a, s, f);
    let n = row.time as int;
    let steps = f.steps(r);
    let xs = b.samples(e, row);
    let exact = xs.fold(0, n, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    assert(steps.len() == n) by {
        reveal(execution::steps);
    }
    assert forall|j: int| 0 <= j < n implies #[trigger] issued(r, e, row, b, s, f, x, j, y) by {
        assert(live::load(r, f.loads[j], f.rows(r)[j]));
    }
    charge::allowance(r, e, row, b, s, f, x, winner, tail, tolerance);
}

/// A store consumes the last two definitions after an arbitrary clear gap.
/// Neither a physical error allowance nor a castability witness is an input.
pub proof fn lemma_store(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    a: application::Applications,
    s: Schedule,
    f: Fold,
    out: Output,
    k: nat,
    tail: Tail,
    tolerance: Cut,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        row.time <= 384,
        input::declared(e, values(row, b)),
        a.indexed(e, row.sources(b.v), b.samples(e, row), 0, row.time as int),
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        out.declared(e),
        out.cell.index == row.output,
        out.seeded(e, a.sums, 0, row.time as int),
        tail.reaches(r, f.rows(r).last(), k),
        tail.dtype() == out.dtype(e),
        tail.fetch(r.lines, r.before(k), out.address(r, e)),
        tolerance.wf(),
        Cut::point(49real / 1000real).le(tolerance),
    ensures
        ({
            let steps = f.steps(r);
            let n = row.time as int;
            let p = at(steps, n);
            let exact = b.samples(e, row).fold(0, n, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let d = out.dtype(e);
            let bits = element::load(d, r.before(k + 3).mem, out.address(r, e));
            &&& steps.len() == n && history::bounded(steps)
            &&& ordered(r.ctx.target_arch, steps, b.samples(e, row), 0, n)
            &&& 63real / 64real <= Storage::F32.decode(p.mass) <= 512real
            &&& signed(steps, n, y).abs().le(Cut::point(Storage::F32.decode(p.mass) / 25real))
            &&& tail.committed(r, k, p, out.address(r, e))
            &&& r.event(k + 2) matches Some(event) && ownership::permitted_at(
                &e.op,
                &e.input,
                r.ctx,
                event,
                out.cell.buf,
                seq![out.cell.index],
            )
            &&& d.finite(bits)
            &&& exact.mass.above(0real) && y.wf() && y.abs().le(Cut::point(1real))
            &&& exact.normalized() == Some(y)
            &&& weighted::denotes(
                expr::eval_expr(
                    &e.op,
                    &e.input,
                    seq![out.cell.index],
                    Seq::empty(),
                    &e.op.math.outputs@[out.slot].body,
                ),
                y,
            )
            &&& Cut::point(d.decode(bits)).sub(y).abs().le(tolerance)
        }),
{
    hide(Run::bound);
    hide(Run::before);
    hide(input::declared);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(execution::ready);
    hide(execution::steps);
    hide(execution::Row::committed);
    hide(application::Applications::indexed);
    hide(Inputs::samples);
    hide(weighted::denotes);
    hide(expr::eval_node);
    hide(ordered);
    hide(within_budget);
    hide(Cut::abs);
    hide(Samples::fold);
    hide(output::store::budget);
    hide(Tail::reaches);
    hide(Tail::fetch);
    hide(output::Output::seeded);
    let n = row.time as int;
    let xs = b.samples(e, row);
    totals(r, e, row, b, a, s, f, tail, tolerance);
    output::lemma_normalized_store(
        r,
        f.loads,
        s.masks(),
        f.rows(r),
        e,
        a,
        row.sources(b.v),
        xs,
        0,
        n,
        out,
        k,
        tail,
        tolerance,
    );
}

} // verus!
