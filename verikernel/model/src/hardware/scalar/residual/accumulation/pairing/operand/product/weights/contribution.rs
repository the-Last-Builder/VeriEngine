//! The second sweep feeds one F32 fold. The schedule names instructions
//! and registers only; even the row operands are read from the trace.
use super::*;
use verimath_model::opspec::expr::weighted::application;

mod controls;
pub mod fetch;
pub mod ideal;
pub mod precision;

verus! {

impl Schedule {
    pub open spec fn masks(self) -> Seq<nat> {
        Seq::new(self.visits.len(), |j: int| self.visits[j].result().at)
    }

    pub open spec fn inputs(self, x: Shift) -> Seq<weight::Input> {
        Seq::new(self.visits.len(), |j: int| self.visits[j].wiring.input(x, j))
    }
}

pub ghost struct Site {
    pub at: nat,
    pub regs: execution::Registers,
}

impl Site {
    pub open spec fn row(self, r: Run) -> execution::Row {
        let state = r.before(self.at);
        execution::Row {
            step_index: self.at,
            regs: self.regs,
            value: spec_current_f(state, self.regs.value)->Ok_0,
            weight: spec_current_f(state, self.regs.weight)->Ok_0,
            wide: spec_current_f(state, self.regs.wide)->Ok_0,
            half: None,
        }
    }

    /// V survives the entire selection block, even on the masked suffix.
    /// The FMA and the add must name the selected register, not a copy.
    pub open spec fn consumes(
        self,
        r: Run,
        e: weighted::Environment,
        load: nat,
        c: Cell,
        v: Visit,
    ) -> bool {
        &&& load < v.at
        &&& live::load(r, load, self.row(r))
        &&& live::original(r, e, load, c)
        &&& self.regs.wide == self.regs.weight && self.regs.weight == v.result().reg
        &&& trace::clear(r, v.result().at, self.at, self.regs.weight)
    }
}

pub ghost struct Fold {
    pub numerator: Definition,
    pub mass: Definition,
    pub loads: Seq<nat>,
    pub sites: Seq<Site>,
}

impl Fold {
    pub open spec fn rows(self, r: Run) -> Seq<execution::Row> {
        Seq::new(self.sites.len(), |j: int| self.sites[j].row(r))
    }

    pub open spec fn steps(self, r: Run) -> Seq<Step> {
        execution::steps(r.lines, r.ctx, r.init, self.rows(r))
    }

    /// Keep both loop-carried definitions live across the gaps, including
    /// the gap from the zero initializers to the first update.
    pub open spec fn carries(self, r: Run, j: int) -> bool {
        let site = self.sites[j];
        let (n, d) = if j == 0 {
            (self.numerator, self.mass)
        } else {
            let prev = self.sites[j - 1];
            (
                Definition { at: prev.at, reg: prev.regs.dst_numerator },
                Definition { at: prev.at + 1, reg: prev.regs.dst_mass },
            )
        };
        &&& n.reg == site.regs.numerator && d.reg == site.regs.mass
        &&& trace::clear(r, n.at, site.at, n.reg)
        &&& trace::clear(r, d.at, site.at, d.reg)
    }

    pub open spec fn wired(
        self,
        r: Run,
        e: weighted::Environment,
        row: grouped::Row,
        b: Inputs,
        s: Schedule,
    ) -> bool {
        &&& self.loads.len() == self.sites.len() == row.time
        &&& self.numerator.zero(r) && self.mass.zero(r)
        &&& forall|j: int|
            0 <= j < row.time ==> {
                let site = #[trigger] self.sites[j];
                &&& self.carries(r, j)
                &&& site.consumes(
                    r,
                    e,
                    self.loads[j],
                    Cell { buf: b.v, index: row.position(j) },
                    s.visits[j],
                )
            }
    }
}

pub open spec fn center(x: Shift) -> Cut {
    Cut::point(Storage::F32.decode(x.maximum()))
}

/// Project the inputs to the generic selected fold. In particular an
/// attained decoded maximum suffices even when the zero signs differ.
proof fn link(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    k: int,
)
    requires
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        s.ready(r, e, row, b, x),
        forall|j: int| 0 <= j < row.time ==> #[trigger] s.observed(r, x, j),
        0 <= k < row.time && x.active[k],
        Storage::F32.decode(x.scores[k]) == Storage::F32.decode(x.maximum()),
    ensures
        ({
            let rows = f.rows(r);
            let masks = s.masks();
            let inputs = s.inputs(x);
            let xs = b.samples(e, row);
            &&& f.loads.len() == masks.len() == inputs.len() == rows.len() == row.time
            &&& forall|j: int|
                0 <= j < rows.len() ==> {
                    let u = #[trigger] rows[j];
                    &&& live::load(r, f.loads[j], u)
                    &&& live::original(r, e, f.loads[j], live::cell(row.sources(b.v), j))
                    &&& inputs[j].linked(r, masks[j], u, xs.active[j])
                }
            &&& forall|i: int, j: int|
                0 <= i < j < masks.len() ==> (#[trigger] masks[i]) + 1 < (#[trigger] masks[j])
            &&& xs.active[k] && envelope::flushed(inputs[k].argument).num == 0
        }),
{
    hide(rows::Pass::wired);
    hide(maximum::Pass::initialized);
    hide(maximum::Update::linked);
    hide(maximum::Pass::wired);
    hide(Visit::linked);
    hide(rows::correlated);
    hide(Shift::ready);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(predicate::aligned);
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(argument::Wiring::fetched);
    hide(argument::Wiring::executed);
    hide(envelope::RationalRange::contains);
    hide(ex2_approx_ftz_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(live::original);
    hide(live::load);
    hide(trace::clear);
    hide(Fold::carries);
    let rows = f.rows(r);
    let masks = s.masks();
    let inputs = s.inputs(x);
    let xs = b.samples(e, row);
    assert forall|j: int| 0 <= j < rows.len() implies {
        let u = #[trigger] rows[j];
        &&& live::load(r, f.loads[j], u)
        &&& live::original(r, e, f.loads[j], live::cell(row.sources(b.v), j))
        &&& inputs[j].linked(r, masks[j], u, xs.active[j])
    } by {
        assert(s.observed(r, x, j));
        assert(rows[j] == f.sites[j].row(r));
        assert(live::cell(row.sources(b.v), j) == (Cell { buf: b.v, index: row.position(j) }));
    }
    assert forall|i: int, j: int| 0 <= i < j < masks.len() implies (#[trigger] masks[i]) + 1 < (
    #[trigger] masks[j]) by {
        assert(s.visits[i].result().at < s.visits[j].at);
    }
    assert(s.observed(r, x, k));
    assert(x.source(k) == x.scores[k]);
    assert(x.shifted(k));
}

/// Both instruction effects, including the load on a masked key. The
/// selected definition survives the numerator write until the mass read.
pub open spec fn issued(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
    y: Cut,
) -> bool {
    let xs = b.samples(e, row);
    let u = f.rows(r)[j];
    let steps = f.steps(r);
    let step = steps[j];
    let v = s.visits[j];
    let w = v.result();
    let input = s.inputs(x)[j];
    let load = f.loads[j];
    let c = Cell { buf: b.v, index: row.position(j) };
    &&& s.observed(r, x, j)
    &&& input.linked(r, w.at, u, xs.active[j])
    &&& weight::update(r, input, w.at, u, step, at(steps, j), xs.active[j])
    &&& weight::error::accounts(r.ctx.target_arch, input, step, xs, j, center(x), y)
    &&& w.reaches(r, u.step_index + 1)
    &&& step.half == None && step.wide == step.weight == w.word(r)
    &&& j > row.i() ==> step.weight == 0
    &&& spec_current_f(r.before(u.step_index), u.regs.wide) == Ok(step.weight)
    &&& spec_current_f(r.before(u.step_index), u.regs.value) == Ok(step.value)
    &&& r.fetched(e, load, step.value, c)
    &&& step.value == old_bits(&e.input, b.v as int, seq![row.position(j)]) * 65536
    &&& r.event(load) matches Some(ev) && {
        &&& !ev.is_write && ev.step_index == load && ev.width == 2
        &&& ev.addr == element::at(&e.op, r.ctx, b.v, seq![row.position(j)])
    }
}

proof fn delivery(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
    y: Cut,
)
    requires
        r.bound(e),
        f.wired(r, e, row, b, s),
        s.visits.len() == row.time,
        x.active == b.samples(e, row).active,
        0 <= j < row.time,
        s.observed(r, x, j),
        ({
            let u = f.rows(r)[j];
            let steps = f.steps(r);
            let xs = b.samples(e, row);
            let input = s.inputs(x)[j];
            &&& u.ready(r.lines, r.before(u.step_index), at(steps, j))
            &&& input.linked(r, s.masks()[j], u, xs.active[j])
            &&& weight::update(r, input, s.masks()[j], u, steps[j], at(steps, j), xs.active[j])
            &&& weight::error::accounts(r.ctx.target_arch, input, steps[j], xs, j, center(x), y)
            &&& r.fetched(e, f.loads[j], steps[j].value, live::cell(row.sources(b.v), j))
        }),
    ensures
        issued(r, e, row, b, s, f, x, j, y),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    hide(Run::bound);
    hide(Fold::carries);
    hide(trace::clear);
    hide(trace::path);
    hide(live::load);
    hide(live::original);
    hide(live::mask);
    hide(execution::Row::committed);
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(weight::error::accounts);
    hide(argument::Wiring::fetched);
    hide(argument::Wiring::executed);
    hide(Shift::shifted);
    hide(envelope::RationalRange::contains);
    hide(ex2_approx_ftz_f32);
    hide(add_rn_f32);
    hide(Definition::reaches);
    let w = s.visits[j].result();
    let u = f.rows(r)[j];
    let load = f.loads[j];
    let c = Cell { buf: b.v, index: row.position(j) };
    let step = f.steps(r)[j];
    assert(u == f.sites[j].row(r));
    assert(w.reg == u.regs.weight && w.reg == u.regs.wide);
    assert(trace::clear(r, w.at, u.step_index + 1, w.reg));
    lemma_carry(r, w, u.step_index + 1);
    assert(live::cell(row.sources(b.v), j) == c);
    lemma_fetched(r, e, load, step.value, c);
    lemma_step_mem_event_fields(r.lines, r.ctx, r.before(load), load, r.event(load)->Some_0);
}

/// The application frame runs over [0,time); only its producer coordinate
/// includes the query base. Neither an exponent choice nor an anchor is input.
pub proof fn lemma_contribution(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    a: application::Applications,
    s: Schedule,
    f: Fold,
) -> (out: (Shift, int))
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        a.indexed(e, row.sources(b.v), b.samples(e, row), 0, row.time as int),
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
    ensures
        ({
            let (x, k) = out;
            let n = row.time as int;
            let xs = b.samples(e, row);
            let rows = f.rows(r);
            let steps = f.steps(r);
            let masks = s.masks();
            let exact = xs.fold(0, n, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            let p = at(steps, n);
            &&& s.ready(r, e, row, b, x)
            &&& s.pass.observed(r, x, s.first.results, x.scores.len())
            &&& f.loads.len() == masks.len() == s.inputs(x).len() == rows.len() == n
            &&& 0 <= k < n && x.active[k] && xs.active[k]
            &&& Storage::F32.decode(x.scores[k]) == Storage::F32.decode(x.maximum())
            &&& envelope::flushed(s.inputs(x)[k].argument).num == 0
            &&& steps[k].weight == 0x3f800000
            &&& a.sums.paired(e, xs, 0, n) && xs.has_active(0, n)
            &&& ordered(r.ctx.target_arch, steps, xs, 0, n)
            &&& exact.mass.above(0real) && y.wf() && center(x).wf()
            &&& has_positive(steps, n)
            &&& Storage::F32.finite(p.mass) && Storage::F32.decode(p.mass) > 0real
            &&& Storage::F32.finite(p.numerator)
            &&& p.totals().residual(y) == signed(steps, n, y)
            &&& signed(steps, n, y) == deviation(steps, xs, 0, n, center(x), y)
            &&& signed(steps, n, y).abs().le(charges(steps, xs, 0, n, center(x), y))
            &&& forall|j: int|
                0 <= j < n ==> {
                    let u = #[trigger] rows[j];
                    &&& issued(r, e, row, b, s, f, x, j, y)
                    &&& live::load(r, f.loads[j], u)
                    &&& live::original(r, e, f.loads[j], live::cell(row.sources(b.v), j))
                    &&& live::mask(r, masks[j], u, xs.active[j])
                }
            &&& forall|i: int, j: int|
                0 <= i < j < n ==> {
                    &&& (#[trigger] masks[i]) + 1 < (#[trigger] masks[j])
                    &&& r.before((masks[i] - 1) as nat).scalar_ordinal != r.before(
                        (masks[j] - 1) as nat,
                    ).scalar_ordinal
                }
        }),
{
    hide(Run::bound);
    hide(Run::fetched);
    hide(spec_trace_state_after);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(maximum::Pass::observed);
    hide(maximum::Pass::wired);
    hide(Shift::ready);
    hide(rows::correlated);
    hide(Visit::selected);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(issued);
    hide(execution::ready);
    hide(execution::Row::committed);
    hide(execution::steps);
    hide(application::Applications::indexed);
    hide(weighted::Sums::paired);
    hide(ordered);
    hide(live::load);
    hide(live::original);
    hide(live::mask);
    hide(trace::clear);
    hide(trace::path);
    hide(weight::Input::linked);
    hide(weight::Input::issued);
    hide(weight::error::accounts);
    hide(add_rn_f32);
    hide(signed);
    hide(charges);
    hide(deviation);
    hide(Cut::wf);
    let (x, k) = super::lemma_row(r, e, row, b, s);
    let n = row.time as int;
    let xs = b.samples(e, row);
    let rows = f.rows(r);
    let masks = s.masks();
    let inputs = s.inputs(x);
    let exact = xs.fold(0, n, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    link(r, e, row, b, s, f, x, k);
    lemma_point(Storage::F32.decode(x.maximum()));
    weight::lemma_selected_fold(
        r,
        f.loads,
        masks,
        inputs,
        rows,
        e,
        a,
        row.sources(b.v),
        xs,
        0,
        n,
        center(x),
        k,
    );
    assert forall|j: int| 0 <= j < n implies {
        let u = #[trigger] rows[j];
        &&& issued(r, e, row, b, s, f, x, j, y)
        &&& live::mask(r, masks[j], u, xs.active[j])
    } by {
        assert(s.observed(r, x, j));
        assert(x.active[j] == (j <= row.i()));
        assert(rows[j].ready(r.lines, r.before(rows[j].step_index), at(f.steps(r), j))) by {
            reveal(execution::ready);
        }
        delivery(r, e, row, b, s, f, x, j, y);
    }
    (x, k)
}

} // verus!
