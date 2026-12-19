//! Direct BF16 value and masked weight definitions reaching one fetched
//! row. Conversion, arithmetic range, index and predicate alignment are
//! external evidence; row commits and their scalar choices are derived.
use super::*;
use verimath_model::opspec::expr::weighted::application;

mod controls;
pub mod trace;
pub mod weight;

verus! {

/// This is evidence about addresses and the original image, not a proposed
/// load result. The instruction must target the FMA's actual second input.
pub open spec fn load(r: Run, k: nat, row: execution::Row) -> bool {
    let s = r.before(k);
    &&& s.pc < r.lines.len()
    &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 { dst_f, .. },
    } && dst_f == row.regs.value
    &&& trace::clear(r, k, row.step_index, row.regs.value)
}

pub open spec fn original(r: Run, e: weighted::Environment, k: nat, c: Cell) -> bool {
    &&& expr::buffer_dtype_at(&e.op, c.buf as int) == Storage::Bf16
    &&& expr::readable_buffer(&e.op, c.buf as int)
    &&& r.event(k) matches Some(ev) && {
        &&& ownership::event_at(&e.op, &e.input, r.ctx, ev, c.buf, seq![c.index])
        &&& effects::byte_unchanged(r.init.mem, r.before(k).mem, ev.addr)
        &&& effects::byte_unchanged(r.init.mem, r.before(k).mem, ev.addr + 1)
    }
}

/// The predicate belongs to the fetched selection, not to a later snapshot
/// of that predicate register. The mass input must still be this definition.
pub open spec fn mask(r: Run, k: nat, row: execution::Row, active: bool) -> bool {
    let s = r.before(k);
    &&& s.pc < r.lines.len()
    &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
        inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Bits { bits: 0 }, pred, .. },
    } && dst_f == row.regs.weight && spec_current_p(s, pred) == Ok(!active)
    &&& trace::clear(r, k, row.step_index, row.regs.weight)
}

proof fn lemma_mask(r: Run, k: nat, row: execution::Row, active: bool)
    requires
        mask(r, k, row, active),
        trace::path(r, row.step_index + 1),
        spec_current_f(r.before(row.step_index), row.regs.weight) == Ok(row.weight),
    ensures
        spec_current_f(r.before(k + 1), row.regs.weight) == Ok(row.weight),
        !active ==> row.weight == 0 && Storage::F32.decode(row.weight) == 0real,
{
    hide(spec_trace_state_after);
    trace::lemma_carry(r, k, row.step_index, row.regs.weight, k + 1);
    assert(spec_step(r.lines, r.ctx, r.before(k)) == StepOutcome::Next(r.before(k + 1)));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0) == 0real) by (compute);
}

pub proof fn lemma_load(r: Run, e: weighted::Environment, k: nat, row: execution::Row, c: Cell)
    requires
        r.bound(e),
        load(r, k, row),
        original(r, e, k, c),
        trace::path(r, row.step_index + 1),
        spec_current_f(r.before(row.step_index), row.regs.value) == Ok(row.value),
    ensures
        r.fetched(e, k, row.value, c),
        row.value == old_bits(&e.input, c.buf as int, seq![c.index]) * 65536,
        forall|j: nat|
            k < j <= row.step_index ==> spec_current_f(#[trigger] r.before(j), row.regs.value)
                == Ok(row.value),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(input_valid);
    assert forall|j: nat| k < j <= row.step_index implies spec_current_f(
        #[trigger] r.before(j),
        row.regs.value,
    ) == Ok(row.value) by {
        trace::lemma_carry(r, k, row.step_index, row.regs.value, j);
    }
    assert(spec_next_state(r.lines, r.ctx, r.before(k)) == r.before(k + 1));
    lemma_fetched(r, e, k, row.value, c);
}

pub open spec fn cell(src: application::Sources, key: int) -> Cell {
    Cell { buf: src.buffer, index: (src.position)(src.base + key) }
}

/// Resolve the very same application in every valid lexical frame. Equality
/// of sampled values cannot justify replacing its cell by another position.
proof fn lemma_source(
    e: weighted::Environment,
    a: application::Applications,
    src: application::Sources,
    xs: Samples,
    key: int,
    acc: Value,
)
    requires
        a.shape(e.nodes, src),
        src.slot(e, (src.position)(src.base + key), xs.values[key]),
        a.operands(e, src, xs, key, acc),
    ensures
        source(e, frame(e, key, acc), a.sums.value) == Some(cell(src, key)),
{
    let p = cell(src, key).index;
    let reader = weighted::Environment { coords: seq![p], ..e };
    assert(reader.at(frame(e, key, acc), a.coord) == Value::Int(p));
}

proof fn lemma_row(
    r: Run,
    e: weighted::Environment,
    row: execution::Row,
    prior: Pair,
    k: nat,
    m: nat,
    c: Cell,
    active: bool,
)
    requires
        r.bound(e),
        row.ready(r.lines, r.before(row.step_index), prior),
        row.committed(r.lines, r.ctx, r.before(row.step_index), prior),
        load(r, k, row),
        original(r, e, k, c),
        mask(r, m, row, active),
    ensures
        trace::path(r, row.step_index + 2),
        !active ==> Storage::F32.decode(row.weight) == 0real,
        spec_current_f(r.before(m + 1), row.regs.weight) == Ok(row.weight),
        r.fetched(e, k, row.value, c),
        row.value == old_bits(&e.input, c.buf as int, seq![c.index]) * 65536,
        forall|j: nat|
            k < j <= row.step_index ==> #[trigger] spec_current_f(r.before(j), row.regs.value)
                == Ok(row.value),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(Run::bound);
    hide(Run::fetched);
    hide(original);
    hide(load);
    hide(mask);
    hide(Step::allowed);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let j = row.step_index;
    trace::lemma_path(r, j);
    assert(spec_step(r.lines, r.ctx, r.before(j)) == StepOutcome::Next(r.before(j + 1)));
    trace::lemma_path(r, j + 1);
    lemma_mask(r, m, row, active);
    lemma_load(r, e, k, row, c);
}

/// The selector and V load can be in either order. The conversion itself
/// is a numerical premise of `execution::ready`, not a fetched conversion.
pub proof fn lemma_ordered_fold(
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
    y: Cut,
)
    requires
        r.bound(e),
        a.indexed(e, src, xs, lo, hi),
        y.wf(),
        loads.len() == masks.len() == rows.len() == hi - lo,
        execution::ready(r.lines, r.ctx, r.init, rows),
        forall|i: int|
            0 <= i < rows.len() ==> {
                let row = #[trigger] rows[i];
                &&& load(r, loads[i], row)
                &&& original(r, e, loads[i], cell(src, lo + i))
                &&& mask(r, masks[i], row, xs.active[lo + i])
            },
    ensures
        a.sums.paired(e, xs, lo, hi),
        ({
            let steps = execution::steps(r.lines, r.ctx, r.init, rows);
            &&& ordered(r.ctx.target_arch, steps, xs, lo, hi)
            &&& at(steps, rows.len() as int).totals().residual(y) == signed(
                steps,
                rows.len() as int,
                y,
            )
            &&& forall|i: int, acc: Value|
                0 <= i < steps.len() && value_valid(acc) ==> #[trigger] r.supplies(
                    e,
                    a.sums.value,
                    frame(e, lo + i, acc),
                    loads[i],
                    steps[i].value,
                )
            &&& forall|i: int|
                0 <= i < rows.len() ==> {
                    let row = #[trigger] rows[i];
                    let j = row.step_index;
                    let out = r.before(j + 2);
                    &&& trace::path(r, j + 2)
                    &&& row.committed(r.lines, r.ctx, r.before(j), at(steps, i))
                    &&& spec_current_f(out, row.regs.dst_numerator) == Ok(steps[i].out.numerator)
                    &&& spec_current_f(out, row.regs.dst_mass) == Ok(steps[i].out.mass)
                    &&& spec_current_f(r.before(masks[i] + 1), row.regs.weight) == Ok(
                        steps[i].weight,
                    )
                    &&& r.fetched(e, loads[i], steps[i].value, cell(src, lo + i))
                    &&& steps[i].value == old_bits(
                        &e.input,
                        src.buffer as int,
                        seq![cell(src, lo + i).index],
                    ) * 65536
                    &&& forall|k: nat|
                        loads[i] < k <= j ==> #[trigger] spec_current_f(r.before(k), row.regs.value)
                            == Ok(steps[i].value)
                }
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(expr::eval_node);
    hide(input_valid);
    hide(Step::allowed);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(Run::fetched);
    hide(original);
    hide(load);
    hide(mask);
    hide(trace::path);
    // Keep predecessor indices inside the execution proof. Unfolding
    // `at` and `ready` together feeds rows[i - 1] back into every row fact.
    hide(at);
    hide(execution::ready);
    hide(execution::Row::committed);
    hide(execution::Row::ready);
    hide(execution::Row::converted);
    hide(execution::Row::in_range);
    hide(Run::bound);
    hide(Cut::wf);
    hide(Samples::wf);
    hide(weighted::denotes);
    hide(application::Applications::operands);
    hide(application::Sources::slot);
    let steps = execution::steps(r.lines, r.ctx, r.init, rows);
    execution::lemma_fold(r.lines, r.ctx, r.init, rows, rows.len() as int, y);
    assert forall|i: int| 0 <= i < rows.len() implies {
        let row = #[trigger] rows[i];
        let j = row.step_index;
        &&& trace::path(r, j + 2)
        &&& !xs.active[lo + i] ==> Storage::F32.decode(steps[i].weight) == 0real
        &&& spec_current_f(r.before(masks[i] + 1), row.regs.weight) == Ok(steps[i].weight)
        &&& r.fetched(e, loads[i], steps[i].value, cell(src, lo + i))
        &&& steps[i].value == old_bits(&e.input, src.buffer as int, seq![cell(src, lo + i).index])
            * 65536
        &&& forall|k: nat|
            loads[i] < k <= j ==> #[trigger] spec_current_f(r.before(k), row.regs.value) == Ok(
                steps[i].value,
            )
    } by {
        let row = rows[i];
        assert(row.ready(r.lines, r.before(row.step_index), at(steps, i))) by {
            reveal(execution::ready);
        }
        lemma_row(
            r,
            e,
            row,
            at(steps, i),
            loads[i],
            masks[i],
            cell(src, lo + i),
            xs.active[lo + i],
        );
    }
    assert forall|i: int, acc: Value|
        0 <= i < steps.len() && value_valid(acc) implies #[trigger] r.supplies(
        e,
        a.sums.value,
        frame(e, lo + i, acc),
        loads[i],
        steps[i].value,
    ) by {
        assert(src.slot(e, (src.position)(src.base + lo + i), xs.values[lo + i]));
        lemma_source(e, a, src, xs, lo + i, acc);
        assert(rows[i].value == steps[i].value);
    }
    assert forall|i: int| 0 <= i < steps.len() && !xs.active[lo + i] implies Storage::F32.decode(
        #[trigger] steps[i].weight,
    ) == 0real by {
        assert(rows[i].weight == steps[i].weight);
    }
    application::lemma_paired(e, a, src, xs, lo, hi);
    assert forall|key: int| lo <= key < hi implies weighted::denotes(
        #[trigger] e.at(frame(e, key, Value::Real(exact(0real))), a.sums.value),
        xs.values[key],
    ) by {
        assert(a.sums.leaves(e, xs, key, Value::Real(exact(0real))));
    }
    assert forall|key: int, acc: Value| lo <= key < hi && value_valid(acc) implies {
        let w = Quantity::exact(xs.term(key, Cut::point(0real)).mass);
        &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), a.sums.mass.term)) == Some(w)
        &&& Quantity::read(#[trigger] e.at(frame(e, key, acc), a.sums.weight)) == Some(w)
    } by {
        assert(a.sums.leaves(e, xs, key, acc));
    }
    lemma_ordered(r, loads, steps, e, a.sums, xs, lo, hi);
}

} // verus!
