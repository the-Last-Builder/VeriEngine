//! Fetched Ex2/select pairs feeding the uncast mass additions of a single
//! ordered fold. Masks index the select instructions, not PCs or choices.
use super::*;
use envelope::weight as select;

pub mod argument;
mod controls;
pub mod error;
pub mod predicate;

verus! {

pub ghost struct Input {
    pub compare: nat,
    pub regs: select::Registers,
    pub argument: int,
}

impl Input {
    pub open spec fn prepared(self, r: Run, m: nat, active: bool) -> bool {
        let k = (m - 1) as nat;
        let s = r.before(k);
        let a = self.argument;
        &&& m > 0
        &&& predicate::aligned(r, self.compare, k, self.regs.mask, active)
        &&& self.regs.fetched(r.lines, s, a)
        &&& self.regs.weight.id < s.f.len()
        &&& Storage::F32.finite(a)
        &&& Storage::F32.decode(a) <= 0real || a % Storage::F32.sign_bit() < 0x00800000
    }

    pub open spec fn linked(self, r: Run, m: nat, row: execution::Row, active: bool) -> bool {
        &&& self.prepared(r, m, active)
        &&& self.regs.weight == row.regs.weight
        &&& trace::clear(r, m, row.step_index, row.regs.weight)
    }

    pub open spec fn range(self, arch: TargetArch, active: bool) -> envelope::RationalRange {
        let b = envelope::bin::ideal_bin(envelope::flushed(self.argument));
        select::selected_bounds(arch, self.argument, !active, envelope::RationalRange::dyadic(b))
    }

    pub open spec fn word(self, r: Run, m: nat) -> int {
        r.before(m + 1).f[self.regs.weight.id as int]->Some_0
    }

    pub open spec fn issued(self, r: Run, m: nat, active: bool) -> bool {
        let s = r.before((m - 1) as nat);
        let mid = r.before(m);
        let raw = mid.f[self.regs.exponential.id as int]->Some_0;
        let word = self.word(r, m);
        let a = self.argument;
        let result = ex2_approx_ftz_f32(r.ctx.target_arch, a);
        &&& trace::path(r, m + 1)
        &&& self.regs.committed(r.lines, r.ctx, s, a, !active)
        &&& mid == spec_next_state(r.lines, r.ctx, s)
        &&& r.before(m + 1) == spec_next_state(r.lines, r.ctx, mid)
        &&& exists|z: int| result.allows(z)
        &&& result.allows(raw)
        &&& word == (if active {
            raw
        } else {
            0int
        })
        &&& spec_current_f(r.before(m + 1), self.regs.weight) == Ok(word)
        &&& self.range(r.ctx.target_arch, active).contains(word)
        &&& envelope::flushed(a).num == 0 ==> raw == 0x3f800000
    }
}

/// No successor, predicate-register value, raw outcome, or row is required.
pub proof fn lemma_issue(input: Input, r: Run, m: nat, active: bool)
    requires
        input.prepared(r, m, active),
    ensures
        input.issued(r, m, active),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let k = (m - 1) as nat;
    let s = r.before(k);
    let regs = input.regs;
    let a = input.argument;
    ex2::existence::lemma_nonpositive(r.ctx.target_arch, a);
    select::lemma_exponent(r.lines, r.ctx, s, regs, a);
    trace::lemma_path(r, k);
    predicate::lemma_aligned(r, input.compare, k, regs.mask, active, k);
    ex2::existence::lemma_weight(r.lines, r.ctx, s, regs, a, !active);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(m)));
    assert(r.before(m) == spec_next_state(r.lines, r.ctx, s));
    trace::lemma_path(r, m);
    assert(spec_step(r.lines, r.ctx, r.before(m)) == StepOutcome::Next(r.before(m + 1)));
}

pub proof fn lemma_mask_at(input: Input, r: Run, m: nat, row: execution::Row, active: bool)
    requires
        input.linked(r, m, row, active),
    ensures
        input.issued(r, m, active),
        mask(r, m, row, active),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    lemma_issue(input, r, m, active);
    let s = r.before((m - 1) as nat);
    assert(r.before(m).pc == s.pc + 1);
    assert(r.lines[r.before(m).pc as int] == (FlatPtxLine::Inst { inst: input.regs.select() }));
}

proof fn monotone(r: Run, i: nat, j: nat, end: nat)
    requires
        trace::path(r, end),
        i <= j <= end,
    ensures
        r.before(i).scalar_ordinal <= r.before(j).scalar_ordinal,
    decreases j - i,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    if i < j {
        assert(spec_step(r.lines, r.ctx, r.before(i)) == StepOutcome::Next(r.before(i + 1)));
        crate::operational::scalar::lemma_step_choices(
            r.lines,
            r.ctx,
            r.before(i),
            r.ctx.scalar_choices,
        );
        monotone(r, i + 1, j, end);
    }
}

/// Extend the frame through the FMA to the actual add. No conversion is
/// inserted on this edge; the cast remains a separate numerator premise.
pub open spec fn update(
    r: Run,
    input: Input,
    m: nat,
    row: execution::Row,
    step: Step,
    prior: Pair,
    active: bool,
) -> bool {
    let j = row.step_index;
    &&& input.issued(r, m, active)
    &&& mask(r, m, row, active)
    &&& trace::path(r, j + 2)
    &&& row.committed(r.lines, r.ctx, r.before(j), prior)
    &&& trace::clear(r, m, j + 1, row.regs.weight)
    &&& r.before((m - 1) as nat).scalar_ordinal < r.before(j).scalar_ordinal
    &&& r.before(j + 1).scalar_ordinal == r.before(j).scalar_ordinal + 1
    &&& step.weight == input.word(r, m)
    &&& spec_current_f(r.before(j + 1), row.regs.weight) == Ok(step.weight)
    &&& spec_current_f(r.before(j + 2), row.regs.dst_mass) == Ok(step.out.mass)
    &&& spec_current_f(r.before(j + 2), row.regs.dst_numerator) == Ok(step.out.numerator)
    &&& add_rn_f32(r.ctx.target_arch, prior.mass, step.weight).allows(step.out.mass)
}

proof fn lemma_update(
    r: Run,
    input: Input,
    m: nat,
    row: execution::Row,
    step: Step,
    prior: Pair,
    active: bool,
)
    requires
        input.linked(r, m, row, active),
        input.issued(r, m, active),
        mask(r, m, row, active),
        trace::path(r, row.step_index + 2),
        row.ready(r.lines, r.before(row.step_index), prior),
        row.committed(r.lines, r.ctx, r.before(row.step_index), prior),
        step == row.selected(r.lines, r.ctx, r.before(row.step_index)),
        spec_current_f(r.before(m + 1), row.regs.weight) == Ok(step.weight),
    ensures
        update(r, input, m, row, step, prior, active),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(Input::prepared);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let j = row.step_index;
    assert(spec_step(r.lines, r.ctx, r.before(j)) == StepOutcome::Next(r.before(j + 1)));
    assert(spec_step(r.lines, r.ctx, r.before(j + 1)) == StepOutcome::Next(r.before(j + 2)));
    assert(trace::destination(r.lines[r.before(j).pc as int]) == Some(row.regs.dst_numerator));
    assert forall|k: nat| m < k < j + 1 implies trace::destination(
        r.lines[#[trigger] r.before(k).pc as int],
    ) != Some(row.regs.weight) by {
        if k < j {
            assert(trace::destination(r.lines[r.before(k).pc as int]) != Some(row.regs.weight));
        }
    }
    monotone(r, m, j, j + 2);
}

/// Distinct dynamic pairs cannot use the same choice even when they fetch
/// at identical PCs in a loop. They need not be issued in key order.
proof fn distinct(r: Run, a: Input, m: nat, b: Input, n: nat, x: bool, y: bool)
    requires
        a.issued(r, m, x),
        b.issued(r, n, y),
        0 < m,
        m + 1 < n,
    ensures
        r.before((m - 1) as nat).scalar_ordinal < r.before((n - 1) as nat).scalar_ordinal,
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    monotone(r, m, (n - 1) as nat, n + 1);
}

/// The anchor is a local row index. Only the *input* of its Ex2 and the
/// independently evaluated activity are constrained, not the selected word.
pub proof fn lemma_selected_fold(
    r: Run,
    loads: Seq<nat>,
    masks: Seq<nat>,
    inputs: Seq<Input>,
    rows: Seq<execution::Row>,
    e: weighted::Environment,
    a: application::Applications,
    src: application::Sources,
    xs: Samples,
    lo: int,
    hi: int,
    shift: Cut,
    anchor: int,
)
    requires
        r.bound(e),
        a.indexed(e, src, xs, lo, hi),
        shift.wf(),
        loads.len() == masks.len() == inputs.len() == rows.len() == hi - lo,
        execution::ready(r.lines, r.ctx, r.init, rows),
        forall|i: int|
            0 <= i < rows.len() ==> {
                let row = #[trigger] rows[i];
                &&& load(r, loads[i], row)
                &&& original(r, e, loads[i], cell(src, lo + i))
                &&& inputs[i].linked(r, masks[i], row, xs.active[lo + i])
            },
        forall|i: int, j: int|
            0 <= i < j < masks.len() ==> (#[trigger] masks[i]) + 1 < (#[trigger] masks[j])
                || masks[j] + 1 < masks[i],
        0 <= anchor < rows.len(),
        xs.active[lo + anchor],
        envelope::flushed(inputs[anchor].argument).num == 0,
    ensures
        a.sums.paired(e, xs, lo, hi),
        xs.has_active(lo, hi),
        ({
            let steps = execution::steps(r.lines, r.ctx, r.init, rows);
            let n = rows.len() as int;
            let exact = xs.fold(lo, hi, Cut::point(0real));
            let y = exact.numerator.div(exact.mass);
            &&& ordered(r.ctx.target_arch, steps, xs, lo, hi)
            &&& exact.mass.above(0real) && y.wf()
            &&& steps[anchor].weight == 0x3f800000
            &&& has_positive(steps, n)
            &&& Storage::F32.finite(at(steps, n).mass) && Storage::F32.decode(at(steps, n).mass)
                > 0real
            &&& Storage::F32.finite(at(steps, n).numerator)
            &&& at(steps, n).totals().residual(y) == signed(steps, n, y)
            &&& signed(steps, n, y) == deviation(steps, xs, lo, n, shift, y)
            &&& signed(steps, n, y).abs().le(charges(steps, xs, lo, n, shift, y))
            &&& forall|i: int|
                0 <= i < n ==> {
                    let row = #[trigger] rows[i];
                    &&& update(
                        r,
                        inputs[i],
                        masks[i],
                        row,
                        steps[i],
                        at(steps, i),
                        xs.active[lo + i],
                    )
                    &&& error::accounts(
                        r.ctx.target_arch,
                        inputs[i],
                        steps[i],
                        xs,
                        lo + i,
                        shift,
                        y,
                    )
                    &&& r.fetched(e, loads[i], steps[i].value, cell(src, lo + i))
                }
            &&& forall|i: int, j: int|
                0 <= i < j < n ==> r.before(((#[trigger] masks[i]) - 1) as nat).scalar_ordinal
                    != r.before(((#[trigger] masks[j]) - 1) as nat).scalar_ordinal
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(Run::bound);
    hide(Run::fetched);
    hide(load);
    hide(original);
    hide(mask);
    hide(Input::prepared);
    hide(Input::issued);
    hide(update);
    hide(error::accounts);
    hide(execution::Row::ready);
    hide(execution::Row::converted);
    hide(execution::Row::in_range);
    hide(execution::Row::committed);
    hide(trace::path);
    hide(Step::allowed);
    hide(Cut::wf);
    hide(Samples::wf);
    hide(application::Applications::operands);
    hide(application::Sources::slot);
    let steps = execution::steps(r.lines, r.ctx, r.init, rows);
    let n = rows.len() as int;
    assert(xs.has_active(lo, hi)) by {
        assert(lo <= lo + anchor < hi);
    }
    sums::lemma_normalized(xs, lo, hi, shift);
    let exact = xs.fold(lo, hi, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    assert forall|i: int| 0 <= i < n implies {
        let row = #[trigger] rows[i];
        &&& mask(r, masks[i], row, xs.active[lo + i])
        &&& inputs[i].issued(r, masks[i], xs.active[lo + i])
        &&& masks[i] > 0
        &&& Storage::F32.finite(inputs[i].argument)
    } by {
        reveal(Input::prepared);
        lemma_mask_at(inputs[i], r, masks[i], rows[i], xs.active[lo + i]);
    }
    lemma_ordered_fold(r, loads, masks, rows, e, a, src, xs, lo, hi, y);
    assert forall|i: int| 0 <= i < n implies {
        let row = #[trigger] rows[i];
        &&& update(r, inputs[i], masks[i], row, steps[i], at(steps, i), xs.active[lo + i])
        &&& error::accounts(r.ctx.target_arch, inputs[i], steps[i], xs, lo + i, shift, y)
    } by {
        lemma_update(r, inputs[i], masks[i], rows[i], steps[i], at(steps, i), xs.active[lo + i]);
        reveal(update);
        reveal(Input::issued);
        error::lemma_accounts(r.ctx.target_arch, inputs[i], steps[i], xs, lo + i, shift, y);
    }
    assert forall|i: int, j: int| 0 <= i < j < n implies r.before(
        ((#[trigger] masks[i]) - 1) as nat,
    ).scalar_ordinal != r.before(((#[trigger] masks[j]) - 1) as nat).scalar_ordinal by {
        assert(0 <= i < rows.len() && 0 <= j < rows.len());
        assert(inputs[i].linked(r, masks[i], rows[i], xs.active[lo + i]));
        assert(inputs[j].linked(r, masks[j], rows[j], xs.active[lo + j]));
        if masks[i] + 1 < masks[j] {
            distinct(
                r,
                inputs[i],
                masks[i],
                inputs[j],
                masks[j],
                xs.active[lo + i],
                xs.active[lo + j],
            );
        } else {
            distinct(
                r,
                inputs[j],
                masks[j],
                inputs[i],
                masks[i],
                xs.active[lo + j],
                xs.active[lo + i],
            );
        }
    }
    assert(steps[anchor].weight == 0x3f800000) by {
        reveal(update);
        reveal(Input::issued);
        assert(update(
            r,
            inputs[anchor],
            masks[anchor],
            rows[anchor],
            steps[anchor],
            at(steps, anchor),
            true,
        ));
    }
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
    assert(has_positive(steps, n));
    lemma_prefix(r.ctx.target_arch, steps, n, y);
    lemma_signed(r.ctx.target_arch, steps, xs, lo, hi, shift);
}

} // verus!
