//! Establish both updates' inputs at FMA entry, without executing either update.
use super::*;

pub mod prefix;

verus! {

/// Instruction and destination checks only. The registers may be uninitialized
/// until the reaching definitions are established from the trace.
pub open spec fn adjacent(r: Run, site: Site) -> bool {
    let state = r.before(site.at);
    let g = site.regs;
    &&& state.pc + 1 < r.lines.len()
    &&& r.lines[state.pc as int] == (FlatPtxLine::Inst { inst: g.fma() })
    &&& r.lines[state.pc as int + 1] == (FlatPtxLine::Inst { inst: g.add() })
    &&& g.dst_numerator.id < state.f.len()
    &&& g.dst_mass.id < state.f.len()
    &&& g.dst_numerator.id != g.weight.id
    &&& g.dst_numerator.id != g.mass.id
    &&& g.dst_numerator.id != g.dst_mass.id
}

// Establish the destination word at the load itself, before identifying it
// with the original image or projecting a word from the consumer's state.
proof fn value(r: Run, e: weighted::Environment, k: nat, c: Cell, site: Site)
    requires
        r.bound(e),
        live::load(r, k, site.row(r)),
        live::original(r, e, k, c),
        trace::path(r, site.at),
    ensures
        ({
            let v = site.row(r).value;
            &&& spec_current_f(r.before(k + 1), site.regs.value) == Ok(v)
            &&& spec_current_f(r.before(site.at), site.regs.value) == Ok(v)
            &&& r.fetched(e, k, v, c)
            &&& v == old_bits(&e.input, c.buf as int, seq![c.index]) * 65536
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    hide(Run::bound);
    hide(cvt_f32_bf16);
    let state = r.before(k);
    let ev = r.event(k)->Some_0;
    lemma_step_mem_event_fields(r.lines, r.ctx, state, k, ev);
    let word = spec_load_u16_le(state.mem, ev.addr) * 65536;
    assert(spec_step(r.lines, r.ctx, state) == StepOutcome::Next(r.before(k + 1)));
    assert(spec_next_state(r.lines, r.ctx, state) == r.before(k + 1));
    assert(spec_current_f(r.before(k + 1), site.regs.value) == Ok(word));
    lemma_fetched(r, e, k, word, c);
    trace::lemma_carry(r, k, site.at, site.regs.value, k + 1);
}

proof fn totals(r: Run, f: Fold, j: int)
    requires
        0 <= j < f.sites.len(),
        f.numerator.zero(r) && f.mass.zero(r),
        f.carries(r, j),
        trace::path(r, f.sites[j].at),
        j > 0 ==> {
            let prev = f.rows(r)[j - 1];
            prev.committed(r.lines, r.ctx, r.before(prev.step_index), at(f.steps(r), j - 1))
        },
    ensures
        ({
            let site = f.sites[j];
            let prior = at(f.steps(r), j);
            &&& j > 0 ==> f.rows(r)[j - 1].step_index + 2 <= site.at
            &&& spec_current_f(r.before(site.at), site.regs.numerator) == Ok(prior.numerator)
            &&& spec_current_f(r.before(site.at), site.regs.mass) == Ok(prior.mass)
        }),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(Step::allowed);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(Definition::zero);
    let site = f.sites[j];
    if j == 0 {
        let n = f.numerator;
        let d = f.mass;
        trace::lemma_path(r, n.at);
        trace::lemma_path(r, d.at);
        lemma_zero(r, n);
        lemma_zero(r, d);
        trace::lemma_carry(r, n.at, site.at, n.reg, n.at + 1);
        trace::lemma_carry(r, d.at, site.at, d.reg, d.at + 1);
    } else {
        let prev = f.rows(r)[j - 1];
        let k = prev.step_index;
        assert(prev == f.sites[j - 1].row(r));
        assert(k + 2 <= site.at);
        assert(spec_step(r.lines, r.ctx, r.before(k)) == StepOutcome::Next(r.before(k + 1)));
        assert(spec_step(r.lines, r.ctx, r.before(k + 1)) == StepOutcome::Next(r.before(k + 2)));
        assert(f.steps(r)[j - 1] == prev.selected(r.lines, r.ctx, r.before(k)));
        // Both committed destinations are observed after the add. The open
        // numerator interval starts at the FMA, one step earlier than mass.
        trace::lemma_carry(r, k, site.at, prev.regs.dst_numerator, k + 2);
        trace::lemma_carry(r, k + 1, site.at, prev.regs.dst_mass, k + 2);
    }
}

/// The uncast prefix input for one visit, except for the independent range
/// check on the original V cell. No success tag is needed at the current PC.
pub proof fn lemma_fetch(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
)
    requires
        r.bound(e),
        s.wired(r, e, row, b),
        s.ready(r, e, row, b, x),
        f.wired(r, e, row, b, s),
        0 <= j < row.time,
        adjacent(r, f.sites[j]),
        trace::path(r, f.sites[j].at),
        j > 0 ==> {
            let prev = f.rows(r)[j - 1];
            prev.committed(r.lines, r.ctx, r.before(prev.step_index), at(f.steps(r), j - 1))
        },
    ensures
        ({
            let rows = f.rows(r);
            let u = rows[j];
            let state = r.before(u.step_index);
            let prior = at(f.steps(r), j);
            let w = s.visits[j].result();
            let c = Cell { buf: b.v, index: row.position(j) };
            let t = Storage::F32;
            &&& rows.len() == row.time && u == f.sites[j].row(r)
            &&& j > 0 ==> rows[j - 1].step_index + 2 <= u.step_index
            &&& u.ready(r.lines, state, prior)
            &&& spec_current_f(state, u.regs.numerator) == Ok(prior.numerator)
            &&& spec_current_f(state, u.regs.mass) == Ok(prior.mass)
            &&& spec_current_f(state, u.regs.wide) == Ok(u.wide)
            &&& spec_current_f(state, u.regs.weight) == Ok(u.weight)
            &&& spec_current_f(state, u.regs.value) == Ok(u.value)
            &&& u.half == None && u.wide == u.weight == w.word(r)
            &&& t.finite(u.weight) && 0real <= t.decode(u.weight) <= 129real / 128real
            &&& spec_current_f(r.before(f.loads[j] + 1), u.regs.value) == Ok(u.value)
            &&& r.fetched(e, f.loads[j], u.value, c)
            &&& u.value == old_bits(&e.input, b.v as int, seq![row.position(j)]) * 65536
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(Run::bound);
    hide(Run::fetched);
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(Schedule::observed);
    hide(Fold::carries);
    hide(Definition::zero);
    hide(Definition::word);
    hide(live::load);
    hide(live::original);
    hide(execution::Row::committed);
    hide(execution::steps);
    hide(at);
    hide(ex2_approx_ftz_f32);
    let site = f.sites[j];
    let w = s.visits[j].result();
    let c = Cell { buf: b.v, index: row.position(j) };
    assert(site.consumes(r, e, f.loads[j], c, s.visits[j]));
    totals(r, f, j);
    value(r, e, f.loads[j], c, site);
    selection::lemma_selection(r, e, row, b, s, x, j);
    trace::lemma_carry(r, w.at, site.at, w.reg, w.at + 1);
}

} // verus!
