//! Bind the exact ratio to the very store used for the numerical check.
//! The prefix condition excludes division and stores before normalization;
//! it specifies instruction forms, not an ideal run or its result.
use super::*;
use crate::ideal::{self as model, inputs};
use operand::product::ideal as source;
use verimath_model::opspec::value::{quantity, Value};

verus! {

pub open spec fn read_only(r: Run, k: nat) -> bool {
    forall|i: nat| i < k ==> inputs::read_only(r.lines[#[trigger] r.before(i).pc as int])
}

pub proof fn lemma_prefix(r: Run, k: nat)
    requires
        trace::path(r, k + 3),
        read_only(r, k),
    ensures
        inputs::prefix(r.lines, r.ctx, r.init, k),
{
    hide(inputs::read_only);
    hide(spec_step);
    assert forall|i: nat| i < k implies {
        let s = #[trigger] spec_trace_state_after(r.lines, r.ctx, r.init, i);
        &&& spec_is_next(r.lines, r.ctx, s)
        &&& inputs::read_only(r.lines[s.pc as int])
    } by {
        assert(spec_step(r.lines, r.ctx, r.before(i)) == StepOutcome::Next(r.before(i + 1)));
    }
}

pub open spec fn agrees(r: Run, e: weighted::Environment, out: Output, k: nat) -> bool {
    let reference = expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root);
    model::ideal_after(r.lines, r.ctx, r.init, k + 3) matches Some(v) && quantity::agrees(
        reference,
        v.words.get(out.address(r, e)),
    )
}

proof fn agreement(reference: Value, y: Cut)
    requires
        weighted::denotes(reference, y),
    ensures
        quantity::agrees(reference, Some(y)),
{
    match reference {
        Value::Real(_) => {},
        Value::Completed(_) => {},
        _ => {},
    }
}

pub proof fn lemma_store(
    r: Run,
    e: weighted::Environment,
    out: Output,
    k: nat,
    tail: Tail,
    p: Pair,
    y: Cut,
)
    requires
        r.bound(e),
        out.declared(e),
        tail.dtype() == out.dtype(e),
        tail.fetch(r.lines, r.before(k), out.address(r, e)),
        tail.committed(r, k, p, out.address(r, e)),
        out.dtype(e).finite(element::load(out.dtype(e), r.before(k + 3).mem, out.address(r, e))),
        weighted::denotes(expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root), y),
        source::read(r, k, tail.regs.mass) matches Some(m) && m.wf() && m.above(0real),
        source::read(r, k, tail.regs.numerator) matches Some(z) && z.wf() && z.mul(
            source::read(r, k, tail.regs.mass)->Some_0.reciprocal(),
        ) == y,
    ensures
        agrees(r, e, out, k),
{
    hide(Run::bound);
    hide(Tail::fetch);
    hide(Tail::committed);
    hide(model::ideal_after);
    hide(model::ideal_reg);
    hide(weighted::denotes);
    hide(expr::eval_expr);
    hide(quantity::agrees);
    hide(element::load);
    let v = model::ideal_after(r.lines, r.ctx, r.init, k)->Some_0;
    let m = source::read(r, k, tail.regs.mass)->Some_0;
    let z = source::read(r, k, tail.regs.numerator)->Some_0;
    output::lemma_address(r, e, out);
    output::store::ideal::lemma_quotient(r, k, tail, p, out.address(r, e), v, m, z);
    agreement(expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root), y);
}

} // verus!
