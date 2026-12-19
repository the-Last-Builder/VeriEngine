//! The uncast FMA and add consume one ideal weight on the physical row's trace.
use super::*;
use crate::ideal::{self, IdealValues};
use verimath_model::analysis::exponential::weighted::updates;

pub mod totals;

verus! {

/// Both results are read after the add. Only the add's sources have to
/// survive the FMA; either instruction can overwrite its own inputs.
pub proof fn lemma_update(
    r: Run,
    row: execution::Row,
    prior: Pair,
    pre: IdealValues,
    w: Cut,
    v: Cut,
    m: Cut,
    z: Cut,
) -> (post: IdealValues)
    requires
        row.ready(r.lines, r.before(row.step_index), prior),
        row.committed(r.lines, r.ctx, r.before(row.step_index), prior),
        row.half == None,
        ({
            let p = row.selected(r.lines, r.ctx, r.before(row.step_index)).out;
            Storage::F32.finite(p.numerator) && Storage::F32.finite(p.mass)
        }),
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index) == Some(pre),
        ({
            let s = r.before(row.step_index);
            let a = row.regs;
            &&& ideal::ideal_reg(s, pre, a.wide) == Some(w)
            &&& ideal::ideal_reg(s, pre, a.weight) == Some(w)
            &&& ideal::ideal_reg(s, pre, a.value) == Some(v)
            &&& ideal::ideal_reg(s, pre, a.mass) == Some(m)
            &&& ideal::ideal_reg(s, pre, a.numerator) == Some(z)
        }),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index + 2) == Some(post),
        ({
            let out = r.before(row.step_index + 2);
            &&& ideal::ideal_reg(out, post, row.regs.dst_numerator) == Some(w.mul(v).add(z))
            &&& ideal::ideal_reg(out, post, row.regs.dst_mass) == Some(m.add(w))
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_current_f);
    hide(Step::allowed);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(ideal::ideal_transfer);
    let j = row.step_index;
    let a = row.regs;
    let s = r.before(j);
    let mid = r.before(j + 1);
    live::trace::lemma_path(r, j);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(mid));
    live::trace::lemma_path(r, j + 1);
    assert(spec_step(r.lines, r.ctx, mid) == StepOutcome::Next(r.before(j + 2)));
    let first = ideal::write_ideal_reg(pre, a.dst_numerator, Some(w.mul(v).add(z)));
    assert(ideal::ideal_transfer(a.fma(), s, pre) == Some(first)) by {
        reveal(ideal::ideal_transfer);
    }
    assert(ideal::ideal_step(r.lines, r.ctx, s, pre) == Some(first));
    assert(ideal::ideal_after(r.lines, r.ctx, r.init, j + 1) == Some(first));
    assert(ideal::ideal_reg(mid, first, a.mass) == Some(m));
    assert(ideal::ideal_reg(mid, first, a.weight) == Some(w));
    let last = ideal::write_ideal_reg(first, a.dst_mass, Some(m.add(w)));
    assert(ideal::ideal_transfer(a.add(), mid, first) == Some(last)) by {
        reveal(ideal::ideal_transfer);
    }
    assert(ideal::ideal_step(r.lines, r.ctx, mid, first) == Some(last));
    last
}

/// Append the two observed values, not a proposed recurrence, to the
/// accumulator prefixes used by the exact weighted fold.
pub proof fn lemma_exact_update(
    r: Run,
    row: execution::Row,
    prior: Pair,
    pre: IdealValues,
    xs: Samples,
    lo: int,
    i: int,
    h: Cut,
    weights: Seq<Cut>,
    mass: Seq<Cut>,
    numerator: Seq<Cut>,
) -> (post: IdealValues)
    requires
        0 <= lo <= i < xs.active.len(),
        i < xs.scores.len(),
        i < xs.values.len(),
        // Samples::wf only checks active values; the FMA reads masked values too.
        xs.values[i].wf(),
        i < weights.len(),
        mass.len() == numerator.len() == i - lo + 1,
        weights[i] == (if xs.active[i] {
            xs.scores[i].sub(h).exp()
        } else {
            Cut::point(0real)
        }),
        row.ready(r.lines, r.before(row.step_index), prior),
        row.committed(r.lines, r.ctx, r.before(row.step_index), prior),
        row.half == None,
        ({
            let p = row.selected(r.lines, r.ctx, r.before(row.step_index)).out;
            Storage::F32.finite(p.numerator) && Storage::F32.finite(p.mass)
        }),
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index) == Some(pre),
        ({
            let s = r.before(row.step_index);
            let a = row.regs;
            &&& ideal::ideal_reg(s, pre, a.wide) == Some(weights[i])
            &&& ideal::ideal_reg(s, pre, a.weight) == Some(weights[i])
            &&& ideal::ideal_reg(s, pre, a.value) == Some(xs.values[i])
            &&& ideal::ideal_reg(s, pre, a.mass) == Some(mass.last())
            &&& ideal::ideal_reg(s, pre, a.numerator) == Some(numerator.last())
        }),
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index + 2) == Some(post),
        ({
            let out = r.before(row.step_index + 2);
            let m = ideal::ideal_reg(out, post, row.regs.dst_mass);
            let z = ideal::ideal_reg(out, post, row.regs.dst_numerator);
            &&& m is Some && z is Some
            &&& updates::exact_update(
                xs,
                lo,
                i,
                h,
                weights,
                mass.push(m->Some_0),
                numerator.push(z->Some_0),
            )
        }),
{
    hide(execution::Row::ready);
    hide(execution::Row::committed);
    hide(execution::Row::selected);
    hide(Run::before);
    hide(ideal::ideal_reg);
    hide(ideal::ideal_after);
    lemma_update(r, row, prior, pre, weights[i], xs.values[i], mass.last(), numerator.last())
}

/// Even a masked row cannot skip an undefined value read at the FMA.
proof fn masked_missing_value(r: Run, row: execution::Row, prior: Pair, pre: IdealValues)
    requires
        row.ready(r.lines, r.before(row.step_index), prior),
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index) == Some(pre),
        ideal::ideal_reg(r.before(row.step_index), pre, row.regs.wide) == Some(Cut::point(0real)),
        ideal::ideal_reg(r.before(row.step_index), pre, row.regs.value) == None,
    ensures
        ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index + 2) == None,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ideal::ideal_reg);
    assert(ideal::ideal_transfer(row.regs.fma(), r.before(row.step_index), pre) == None);
    assert(ideal::ideal_after(r.lines, r.ctx, r.init, row.step_index + 1) == None);
}

} // verus!
