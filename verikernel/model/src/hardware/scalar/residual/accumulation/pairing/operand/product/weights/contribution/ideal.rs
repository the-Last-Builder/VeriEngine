//! Exact second-pass operands at the joint fold site. The shift is shared
//! because every visit reads the same definition, not because its ideal
//! value must maximize the mathematical scores.
use super::super::super::ideal as source;
use super::*;
use crate::ideal as model;
use verimath_model::analysis;

verus! {

pub open spec fn annotated(r: Run, s: Schedule, j: int) -> bool {
    let v = s.visits[j];
    &&& source::annotated(r, s.second.results[j])
    &&& argument::ideal::annotated(r.lines[r.before(v.at).pc as int + 2])
}

pub open spec fn center(r: Run, s: Schedule) -> Cut {
    source::read(r, s.last().at + 1, s.last().reg)->Some_0
}

// A finite physical read may use an override or the decoded word. Neither
// case requires reconstructing the arithmetic that produced the register.
proof fn finite_read(pre: ThreadState, vals: model::IdealValues, reg: RegF32, word: int)
    requires
        model::inputs::valid(vals),
        spec_current_f(pre, reg) == Ok(word),
        Storage::F32.finite(word),
    ensures
        model::ideal_reg(pre, vals, reg) matches Some(x) && x.wf(),
{
    hide(Storage::finite);
    hide(Storage::decode);
    if vals.regs.get(reg.id) is Some {
        assert(vals.regs.dom().contains(reg.id));
    } else {
        analysis::lemma_point(Storage::F32.decode(word));
    }
}

proof fn select(r: Run, v: Visit, last: Definition, x: Shift, j: int, a: Cut)
    requires
        x.ready(32real),
        0 <= j < x.scores.len(),
        v.wiring.fetched(r, v.at, x, j),
        argument::ideal::annotated(r.lines[r.before(v.at).pc as int + 2]),
        v.wiring.maximum == last.reg,
        trace::clear(r, last.at, v.at, last.reg),
        model::inputs::prefix(r.lines, r.ctx, r.init, v.at),
        source::read(r, v.at, v.wiring.score) == Some(a),
    ensures
        ({
            let h = source::read(r, last.at + 1, last.reg)->Some_0;
            let w = if x.active[j] {
                a.sub(h).exp()
            } else {
                Cut::point(0real)
            };
            &&& h.wf() && w.wf() && w.above(0real) == x.active[j]
            &&& source::read(r, v.result().at + 1, v.result().reg) == Some(w)
        }),
{
    hide(spec_trace_state_after);
    hide(model::ideal_after);
    hide(model::ideal_reg);
    hide(model::inputs::valid);
    hide(argument::Wiring::block);
    hide(predicate::aligned);
    hide(trace::clear);
    hide(Storage::finite);
    hide(Cut::wf);
    let n = v.at;
    let pre = r.before(n);
    let regs = v.wiring;
    model::inputs::lemma_prefix(r.lines, r.ctx, r.init, n);
    let vals = model::ideal_after(r.lines, r.ctx, r.init, n)->Some_0;
    x.lemma_maximum();
    finite_read(pre, vals, regs.maximum, x.maximum());
    source::carry(r, last, n);
    let h = source::read(r, last.at + 1, last.reg)->Some_0;
    if x.active[j] {
        finite_read(pre, vals, regs.score, x.scores[j]);
    }
    argument::ideal::lemma_weight(r, n, regs, x, 32real, j, vals, a, h);
}

/// The V load is unconditional, including the suffix with zero weight.
/// Both accumulators receive the very same selected definition.
pub proof fn lemma_sample(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    j: int,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        0 <= j < row.time,
        annotated(r, s, j),
        model::inputs::prefix(r.lines, r.ctx, r.init, f.sites[j].at),
    ensures
        ({
            let site = f.sites[j];
            let xs = b.samples(e, row);
            let h = center(r, s);
            let w = if xs.active[j] {
                xs.scores[j].sub(h).exp()
            } else {
                Cut::point(0real)
            };
            &&& h.wf() && xs.values[j].wf() && w.wf()
            &&& w.above(0real) == xs.active[j]
            &&& source::read(r, site.at, site.regs.value) == Some(xs.values[j])
            &&& source::read(r, site.at, site.regs.weight) == Some(w)
            &&& source::read(r, site.at, site.regs.wide) == Some(w)
        }),
{
    hide(Run::bound);
    hide(Run::event);
    hide(spec_trace_state_after);
    hide(model::inputs::read_only);
    hide(source::read);
    hide(source::annotated);
    hide(argument::ideal::annotated);
    hide(Sweep::wired);
    hide(scale::linked);
    hide(maximum::Pass::initialized);
    hide(maximum::Pass::wired);
    hide(maximum::Pass::observed);
    hide(maximum::Update::linked);
    hide(rows::correlated);
    hide(Shift::ready);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(argument::Wiring::block);
    hide(argument::Wiring::fetched);
    hide(argument::Wiring::executed);
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(trace::path);
    hide(trace::destination);
    hide(Fold::carries);
    hide(Storage::decode);
    hide(Cut::wf);
    let (x, _) = super::super::lemma_row(r, e, row, b, s);
    let site = f.sites[j];
    let v = s.visits[j];
    let score = s.second.results[j];
    let sweep = s.second.sweeps[j];
    let xs = b.samples(e, row);
    assert(s.observed(r, x, j));
    assert(v.result().at < site.at);
    assert(score.at < v.at);
    source::lemma_score(r, e, b.query(row), b.key(row, j), sweep, score);
    source::carry(r, score, v.at);
    select(r, v, s.last(), x, j, xs.scores[j]);
    source::carry(r, v.result(), site.at);
    let src = Definition { at: f.loads[j], reg: site.regs.value };
    let c = Cell { buf: b.v, index: row.position(j) };
    source::lemma_element(r, e, src, c, site.at);
    analysis::lemma_point(Storage::Bf16.decode(old_bits(&e.input, c.buf as int, seq![c.index])));
}

} // verus!
