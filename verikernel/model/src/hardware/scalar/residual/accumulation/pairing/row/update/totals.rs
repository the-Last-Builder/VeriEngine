//! Recover the exact accumulator history from the registers after each add.
use super::*;
use crate::ideal as model;
use live::trace;
use operand::product::{ideal as source, Definition};

verus! {

pub open spec fn sample(r: Run, f: Fold, xs: Samples, h: Cut, j: int) -> bool {
    let site = f.sites[j];
    let w = if xs.active[j] {
        xs.scores[j].sub(h).exp()
    } else {
        Cut::point(0real)
    };
    &&& xs.values[j].wf()
    &&& source::read(r, site.at, site.regs.value) == Some(xs.values[j])
    &&& source::read(r, site.at, site.regs.weight) == Some(w)
    &&& source::read(r, site.at, site.regs.wide) == Some(w)
}

spec fn weights(r: Run, f: Fold) -> Seq<Cut> {
    Seq::new(
        f.sites.len(),
        |i: int|
            {
                let u = f.sites[i];
                source::read(r, u.at, u.regs.weight)->Some_0
            },
    )
}

proof fn physical(r: Run, f: Fold, i: int, h: Cut)
    requires
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        0 <= i < f.sites.len(),
        h.wf(),
    ensures
        ({
            let row = f.sites[i].row(r);
            let s = r.before(row.step_index);
            let prior = at(f.steps(r), i);
            let p = row.selected(r.lines, r.ctx, s).out;
            &&& row.ready(r.lines, s, prior)
            &&& row.committed(r.lines, r.ctx, s, prior)
            &&& Storage::F32.finite(p.numerator) && Storage::F32.finite(p.mass)
        }),
{
    hide(execution::Row::ready);
    hide(execution::Row::committed);
    hide(execution::Row::selected);
    hide(execution::Row::converted);
    hide(execution::Row::in_range);
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(Step::allowed);
    let rows = f.rows(r);
    execution::lemma_fold(r.lines, r.ctx, r.init, rows, i + 1, h);
    assert(rows[i] == f.sites[i].row(r));
    assert(f.steps(r)[i] == rows[i].selected(r.lines, r.ctx, r.before(rows[i].step_index)));
}

proof fn history_at(r: Run, f: Fold, xs: Samples, h: Cut, i: int) -> (pair: (Seq<Cut>, Seq<Cut>))
    requires
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        xs.wf(),
        h.wf(),
        f.sites.len() == xs.active.len(),
        0 <= i < f.sites.len(),
        f.mass.zero(r),
        f.numerator.zero(r),
        forall|j: int| 0 <= j < f.sites.len() ==> #[trigger] f.carries(r, j),
        forall|j: int| 0 <= j < f.sites.len() ==> #[trigger] sample(r, f, xs, h, j),
        model::inputs::prefix(r.lines, r.ctx, r.init, f.sites[i].at + 2),
    ensures
        ({
            let (m, z) = pair;
            let u = f.sites[i];
            &&& m.len() == z.len() == i + 2
            &&& m[0] == Cut::point(0real) && z[0] == Cut::point(0real)
            &&& source::read(r, u.at + 2, u.regs.dst_mass) == Some(m.last())
            &&& source::read(r, u.at + 2, u.regs.dst_numerator) == Some(z.last())
            &&& forall|j: int|
                0 <= j <= i ==> #[trigger] updates::exact_update(xs, 0, j, h, weights(r, f), m, z)
        }),
    decreases i,
{
    hide(execution::ready);
    hide(execution::Row::ready);
    hide(execution::Row::committed);
    hide(execution::Row::selected);
    hide(execution::steps);
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(model::inputs::read_only);
    hide(model::ideal_after);
    hide(model::ideal_reg);
    hide(Definition::zero);
    let u = f.sites[i];
    assert(f.carries(r, i));
    let (m, z) = if i == 0 {
        source::lemma_zero(r, f.mass);
        source::lemma_zero(r, f.numerator);
        source::carry(r, f.mass, u.at);
        source::carry(r, f.numerator, u.at);
        (seq![Cut::point(0real)], seq![Cut::point(0real)])
    } else {
        let prev = f.sites[i - 1];
        assert(prev.at + 2 <= u.at);
        let pair = history_at(r, f, xs, h, i - 1);
        // The FMA definition is live from one step earlier. Restrict its
        // clear interval to the common observation point after the add.
        assert(trace::clear(r, prev.at + 1, u.at, prev.regs.dst_numerator));
        source::carry(r, Definition { at: prev.at + 1, reg: prev.regs.dst_mass }, u.at);
        source::carry(r, Definition { at: prev.at + 1, reg: prev.regs.dst_numerator }, u.at);
        pair
    };
    assert(source::read(r, u.at, u.regs.mass) == Some(m.last()));
    assert(source::read(r, u.at, u.regs.numerator) == Some(z.last()));
    assert(sample(r, f, xs, h, i));
    physical(r, f, i, h);
    let pre = model::ideal_after(r.lines, r.ctx, r.init, u.at)->Some_0;
    let w = weights(r, f);
    let post = lemma_exact_update(r, u.row(r), at(f.steps(r), i), pre, xs, 0, i, h, w, m, z);
    let mass = m.push(source::read(r, u.at + 2, u.regs.dst_mass)->Some_0);
    let numerator = z.push(source::read(r, u.at + 2, u.regs.dst_numerator)->Some_0);
    assert forall|j: int| 0 <= j <= i implies #[trigger] updates::exact_update(
        xs,
        0,
        j,
        h,
        w,
        mass,
        numerator,
    ) by {
        if j < i {
            assert(updates::exact_update(xs, 0, j, h, w, m, z));
        }
    }
    (mass, numerator)
}

pub proof fn lemma_totals(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    k: nat,
    tail: Tail,
    h: Cut,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        tail.reaches(r, f.rows(r).last(), k),
        model::inputs::prefix(r.lines, r.ctx, r.init, k),
        b.samples(e, row).wf(),
        b.samples(e, row).has_active(0, row.time as int),
        h.wf(),
        forall|j: int| 0 <= j < row.time ==> #[trigger] sample(r, f, b.samples(e, row), h, j),
    ensures
        ({
            let mass = source::read(r, k, tail.regs.mass);
            let numerator = source::read(r, k, tail.regs.numerator);
            let m = mass->Some_0;
            let z = numerator->Some_0;
            let unshifted = b.samples(e, row).fold(0, row.time as int, Cut::point(0real));
            &&& mass is Some && numerator is Some
            &&& m.wf() && m.above(0real) && z.wf()
            &&& z.mul(m.reciprocal()) == unshifted.numerator.div(unshifted.mass)
        }),
{
    hide(Run::bound);
    hide(Schedule::wired);
    hide(Site::consumes);
    hide(Fold::carries);
    hide(Definition::zero);
    hide(execution::ready);
    hide(sample);
    hide(source::read);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(model::inputs::read_only);
    hide(updates::exact_update);
    hide(Samples::fold);
    let n = row.time as int;
    let xs = b.samples(e, row);
    let last = f.sites[n - 1];
    assert(f.rows(r).last() == last.row(r));
    assert forall|j: int| 0 <= j < f.sites.len() implies #[trigger] f.carries(r, j) by {
        assert(f.rows(r)[j] == f.sites[j].row(r));
    }
    let (mass, numerator) = history_at(r, f, xs, h, n - 1);
    updates::lemma_updates(xs, 0, n, h, weights(r, f), mass, numerator);
    source::carry(r, Definition { at: last.at + 1, reg: tail.regs.mass }, k);
    source::carry(r, Definition { at: last.at + 1, reg: tail.regs.numerator }, k);
}

} // verus!
