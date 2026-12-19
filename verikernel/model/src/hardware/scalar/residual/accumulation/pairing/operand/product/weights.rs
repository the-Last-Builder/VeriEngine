//! Dynamic definitions for both passes. The only data values in the schedule
//! checks are integer comparison coordinates and instruction immediates.
use super::*;
use envelope::shift::Shift;
use live::weight::{self, argument, predicate};
use scale::rows;
use verimath_model::opspec::expr::weighted::application::grouped::{self, score::Inputs};
use verimath_model::rounding::interval::completed;

pub mod contribution;
mod controls;
pub mod selection;

verus! {

pub open spec fn comparison(r: Run, at: nat, mask: Pred, j: int, last: int) -> bool {
    let s = r.before(at);
    &&& s.pc < r.lines.len()
    &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p,
            op: crate::launch::CmpOp::Gt,
            lhs_r,
            rhs_u32: U32Operand::Reg { reg },
        },
    } && {
        &&& dst_p == mask
        &&& spec_current_r(s, lhs_r) == Ok(j)
        &&& spec_current_r(s, reg) == Ok(last)
    }
}

pub ghost struct Visit {
    pub at: nat,
    pub wiring: argument::Wiring,
}

impl Visit {
    pub open spec fn result(self) -> Definition {
        Definition { at: self.at + 4, reg: self.wiring.regs.weight }
    }

    pub open spec fn linked(
        self,
        r: Run,
        score: Definition,
        last: Definition,
        row: grouped::Row,
        j: int,
        scale: int,
    ) -> bool {
        let w = self.wiring;
        &&& w.score == score.reg && w.maximum == last.reg
        &&& trace::clear(r, score.at, self.at, score.reg)
        &&& trace::clear(r, last.at, self.at, last.reg)
        &&& trace::path(r, self.at + 1)
        &&& comparison(r, w.compare, w.regs.mask, j, row.i())
        &&& w.compare < self.at
        &&& forall|k: nat|
            w.compare < k < self.at ==> !predicate::writes(
                r.lines[#[trigger] r.before(k).pc as int],
                w.regs.mask,
            )
        &&& w.block(r, self.at, scale)
    }

    pub open spec fn selected(self, r: Run, x: Shift, j: int) -> bool {
        let w = self.wiring;
        let input = w.input(x, j);
        let m = self.result();
        let word = m.word(r);
        let active = x.active[j];
        &&& w.fetched(r, self.at, x, j)
        &&& w.executed(r, self.at, x, j)
        &&& x.shifted(j)
        &&& input.prepared(r, m.at, active)
        &&& input.issued(r, m.at, active)
        &&& m.written(r) && word == input.word(r, m.at)
        &&& input.range(x.arch, active).contains(word)
        &&& !active ==> word == 0
        &&& active ==> ex2_approx_ftz_f32(x.arch, input.argument).allows(word)
        &&& active && Storage::F32.decode(x.scores[j]) == Storage::F32.decode(x.maximum()) ==> word
            == 0x3f800000
    }
}

pub ghost struct Schedule {
    pub first: rows::Pass,
    pub second: rows::Pass,
    pub pass: maximum::Pass,
    pub visits: Seq<Visit>,
}

impl Schedule {
    pub open spec fn last(self) -> Definition {
        self.pass.acc(self.pass.updates.len() as int)
    }

    pub open spec fn wired(
        self,
        r: Run,
        e: weighted::Environment,
        row: grouped::Row,
        b: Inputs,
    ) -> bool {
        let x = self.first.shift(r, row);
        &&& self.first.wired(r, e, row, b) && self.second.wired(r, e, row, b)
        &&& self.first.before(self.second)
        &&& self.pass.initialized(r, x)
        &&& self.pass.updates.len() == row.time && self.visits.len() == row.time
        &&& forall|j: int|
            0 <= j < row.time ==> {
                let u = #[trigger] self.pass.updates[j];
                &&& comparison(r, u.compare, u.mask, j, row.i())
                &&& u.linked(r, self.pass.acc(j), self.first.results[j], j <= row.i())
            }
        &&& forall|j: int|
            0 <= j < row.time ==> {
                let v = #[trigger] self.visits[j];
                &&& self.last().at < self.second.sweeps[j].seed.at
                &&& v.linked(r, self.second.results[j], self.last(), row, j, x.scale)
            }
        &&& forall|i: int, j: int|
            0 <= i < j < row.time ==> (#[trigger] self.visits[i]).result().at < (
            #[trigger] self.visits[j]).at
    }

    pub open spec fn ready(
        self,
        r: Run,
        e: weighted::Environment,
        row: grouped::Row,
        b: Inputs,
        x: Shift,
    ) -> bool {
        &&& x == self.first.shift(r, row) && x == self.second.shift(r, row)
        &&& x.scores.len() == row.time && x.active == b.samples(e, row).active
        &&& x.ready(32real)
        &&& x.scale == completed::nearest(Cut::point(2real).log().reciprocal())
        &&& self.pass.wired(r, x, self.first.results)
        &&& forall|j: int| 0 <= j < row.time ==> (#[trigger] x.active[j] == (j <= row.i()))
        &&& forall|j: int|
            0 <= j < row.time ==> rows::correlated(
                r,
                self.first,
                self.second,
                j,
                b.scores(e, row)[j],
                #[trigger] x.scores[j],
            )
    }

    pub open spec fn observed(self, r: Run, x: Shift, j: int) -> bool {
        let v = self.visits[j];
        let w = v.wiring;
        let score = self.second.results[j];
        &&& self.last().reaches(r, v.at) && self.last().word(r) == x.maximum()
        &&& score.reaches(r, v.at) && score.word(r) == x.scores[j]
        &&& spec_current_f(r.before(v.at), w.maximum) == Ok(x.maximum())
        &&& spec_current_f(r.before(v.at), w.score) == Ok(x.scores[j])
        &&& predicate::aligned(r, w.compare, v.at, w.regs.mask, x.active[j])
        &&& v.selected(r, x, j)
    }
}

pub proof fn lemma_ready(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
) -> (x: Shift)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        s.wired(r, e, row, b),
    ensures
        s.ready(r, e, row, b, x),
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(scale::linked);
    hide(rows::Pass::before);
    hide(maximum::Pass::initialized);
    hide(maximum::Update::linked);
    hide(Visit::linked);
    hide(comparison);
    hide(Definition::word);
    hide(Definition::written);
    hide(rows::bracket);
    hide(Shift::ready);
    let x = rows::lemma_rows(r, e, row, b, s.first, s.second);
    assert(s.first.results.len() == row.time);
    assert(x.arch == r.ctx.target_arch);
    assert(s.pass.initialized(r, x));
    assert(s.pass.updates.len() == s.first.results.len() == x.scores.len());
    assert forall|j: int| #![trigger s.first.results[j]] 0 <= j < s.first.results.len() implies {
        let u = s.pass.updates[j];
        &&& s.first.results[j].written(r) && s.first.results[j].word(r) == x.scores[j]
        &&& u.linked(r, s.pass.acc(j), s.first.results[j], x.active[j])
    } by {
        assert(x.active[j] == (j <= row.i()));
        assert(rows::correlated(r, s.first, s.second, j, b.scores(e, row)[j], x.scores[j]));
    }
    assert(s.pass.wired(r, x, s.first.results));
    x
}

proof fn align(
    r: Run,
    score: Definition,
    last: Definition,
    row: grouped::Row,
    j: int,
    scale: int,
    v: Visit,
)
    requires
        v.linked(r, score, last, row, j, scale),
    ensures
        predicate::aligned(r, v.wiring.compare, v.at, v.wiring.regs.mask, j <= row.i()),
{
    hide(spec_trace_state_after);
    hide(trace::path);
    hide(trace::clear);
    hide(argument::Wiring::block);
}

proof fn issue(r: Run, x: Shift, j: int, v: Visit)
    requires
        x.arch == r.ctx.target_arch,
        x.ready(32real),
        0 <= j < x.scores.len(),
        v.wiring.fetched(r, v.at, x, j),
    ensures
        v.selected(r, x, j),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(trace::path);
    hide(argument::Wiring::fetched);
    hide(argument::Wiring::executed);
    hide(Shift::shifted);
    hide(Shift::ready);
    hide(weight::Input::prepared);
    hide(envelope::weight::Registers::committed);
    hide(envelope::RationalRange::contains);
    hide(ex2_approx_ftz_f32);
    argument::lemma_execute(r, v.at, v.wiring, x, 32real, j);
}

/// The same interval works for every allowed raw outcome, not only the
/// choice at this dynamic instruction. No second execution is required.
pub proof fn lemma_uniform(r: Run, x: Shift, j: int, v: Visit, raw: int)
    requires
        v.selected(r, x, j),
        ex2_approx_ftz_f32(x.arch, x.argument(j)).allows(raw),
    ensures
        ({
            let active = x.active[j];
            let word = if active {
                raw
            } else {
                0int
            };
            &&& v.wiring.input(x, j).range(x.arch, active).contains(word)
            &&& active && Storage::F32.decode(x.scores[j]) == Storage::F32.decode(x.maximum())
                ==> word == 0x3f800000
        }),
{
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(argument::Wiring::executed);
    hide(argument::Wiring::fetched);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    if x.active[j] {
        envelope::lemma_ex2_bin(x.arch, x.argument(j), raw);
    }
}

/// Use the proven row context at any ordinal, including masked slots.
pub proof fn lemma_visit(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    x: Shift,
    j: int,
) -> (k: int)
    requires
        s.wired(r, e, row, b),
        s.ready(r, e, row, b, x),
        0 <= j < row.time,
    ensures
        s.pass.observed(r, x, s.first.results, x.scores.len()),
        s.observed(r, x, j),
        0 <= k < row.time && x.active[k],
        Storage::F32.decode(x.scores[k]) == Storage::F32.decode(x.maximum()),
{
    hide(rows::Pass::wired);
    hide(rows::Pass::before);
    hide(maximum::Pass::wired);
    hide(maximum::Pass::observed);
    hide(maximum::Pass::initialized);
    hide(maximum::Update::linked);
    hide(spec_trace_state_after);
    hide(trace::path);
    hide(trace::clear);
    hide(comparison);
    hide(predicate::aligned);
    hide(argument::Wiring::block);
    hide(Shift::ready);
    hide(Visit::selected);
    hide(rows::bracket);
    let v = s.visits[j];
    let score = s.second.results[j];
    let k = maximum::lemma_maximum(r, x, 32real, s.first.results, s.pass, v.at);
    assert(x.active[j] == (j <= row.i()));
    assert(rows::correlated(r, s.first, s.second, j, b.scores(e, row)[j], x.scores[j]));
    assert(score.written(r) && score.word(r) == x.scores[j]);
    lemma_carry(r, score, v.at);
    align(r, score, s.last(), row, j, x.scale, v);
    issue(r, x, j, v);
    k
}

pub proof fn lemma_row(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
) -> (out: (Shift, int))
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        s.wired(r, e, row, b),
    ensures
        ({
            let (x, k) = out;
            &&& s.ready(r, e, row, b, x)
            &&& s.pass.observed(r, x, s.first.results, x.scores.len())
            &&& forall|j: int| 0 <= j < row.time ==> #[trigger] s.observed(r, x, j)
            &&& 0 <= k < row.time && x.active[k]
            &&& Storage::F32.decode(x.scores[k]) == Storage::F32.decode(x.maximum())
            &&& s.visits[k].result().word(r) == 0x3f800000
        }),
{
    hide(Run::bound);
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(maximum::Pass::observed);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(predicate::aligned);
    hide(argument::Wiring::executed);
    hide(argument::Wiring::fetched);
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(Shift::shifted);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let x = lemma_ready(r, e, row, b, s);
    grouped::lemma_domains(row, 0, 0);
    let k = lemma_visit(r, e, row, b, s, x, row.i());
    assert forall|j: int| 0 <= j < row.time implies #[trigger] s.observed(r, x, j) by {
        lemma_visit(r, e, row, b, s, x, j);
    }
    assert(s.observed(r, x, k));
    (x, k)
}

} // verus!
