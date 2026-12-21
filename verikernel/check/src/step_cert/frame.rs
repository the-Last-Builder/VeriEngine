//! Frame rule over actual kernel observations. Count physical writes rather
//! than comparing decoded floating-point values, which could lose sign bits.
use super::composition::*;
use super::*;
use crate::scalar::verdict::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use vstd::prelude::*;

verus! {

pub type Memory = spec_fn(Page, Seq<int>) -> int;

pub ghost struct Trace<'a> {
    pub step: &'a Step<'a>,
    pub env: shape::Env,
    pub kernels: Seq<Vec<CheckedKernel<'a>>>,
    pub selected: Seq<Selected>,
    pub inputs: Seq<InputState>,
    pub runs: Seq<Execution>,
}

pub open spec fn valid(t: &Trace) -> bool {
    &&& certify::composed(t.step, t.kernels)
    &&& shape::legal(t.step.maxima@, t.env)
    &&& plan(t.step, t.env, t.kernels, t.selected)
    &&& t.inputs.len() == t.runs.len() == t.selected.len()
    &&& forall|i: int|
        #![trigger t.runs[i]]
        0 <= i < t.runs.len() ==> {
            let s = &t.selected[i].spec;
            let run = &t.runs[i];
            &&& t.inputs[i].dims == t.env
            &&& input_valid(s, &t.inputs[i])
            &&& run_obligations(s, &t.inputs[i], run)
        }
}

pub open spec fn write(
    args: Seq<Binding>,
    run: Execution,
    p: Page,
    coords: Seq<int>,
    arg: u32,
) -> bool {
    &&& arg < args.len()
    &&& args[arg as int].slot == p.slot
    &&& args[arg as int].page == Some(p.index)
    &&& (run.writes)(arg, coords) > 0
}

pub open spec fn touches(t: &Trace, i: int, p: Page, coords: Seq<int>, arg: u32) -> bool {
    write(t.step.stages@[i].bindings@, t.runs[i], p, coords, arg)
}

pub open spec fn apply(args: Seq<Binding>, run: Execution, prev: Memory) -> Memory {
    |p: Page, c: Seq<int>|
        if exists|a: u32| #[trigger] write(args, run, p, c, a) {
            let a = choose|a: u32| #[trigger] write(args, run, p, c, a);
            (run.bits)(a, c)
        } else {
            prev(p, c)
        }
}

pub open spec fn after(t: &Trace, before: Memory, n: int) -> Memory
    decreases
            if n > 0 {
                n
            } else {
                0int
            },
{
    if n <= 0 {
        before
    } else {
        let prev = after(t, before, n - 1);
        apply(t.step.stages@[n - 1].bindings@, t.runs[n - 1], prev)
    }
}

/// Only an explicit state InOut argument can modify a physical page.
/// Even a page supplied for reading is protected by the kernel effect law.
pub proof fn writes_authorized(t: &Trace, i: int, p: Page, c: Seq<int>, a: u32)
    requires
        valid(t),
        0 <= i < t.runs.len(),
        touches(t, i, p, c, a),
    ensures
        t.step.writes@.contains(p),
        t.step.stages@[i].bindings@[a as int].access == Access::InOut,
        forall|b: u32| #[trigger] touches(t, i, p, c, b) ==> a == b,
{
    let st = &t.step.stages@[i];
    let arg = st.bindings@[a as int];
    let s = &t.selected[i].spec;
    let run = &t.runs[i];
    assert(effects_satisfied(s, &t.inputs[i], run));
    assert(access_at(s, a as int) == Some(arg.access));
    assert(arg.access != Access::In);
    assert(wiring::allowed(t.step, i, arg));
    assert(p == (Page { slot: arg.slot, index: p.index }));
    assert forall|b: u32| #[trigger] touches(t, i, p, c, b) implies a == b by {
        if b < a {
            assert(st.bindings@[b as int].slot != arg.slot);
        } else if a < b {
            assert(st.bindings@[b as int].slot != arg.slot);
        }
    };
}

/// Induction over the sequence of launches, including repeated writes to
/// the same active page by different layers of the step.
pub proof fn untouched(t: &Trace, before: Memory, n: int, p: Page, c: Seq<int>)
    requires
        valid(t),
        0 <= n <= t.runs.len(),
        !t.step.writes@.contains(p),
    ensures
        after(t, before, n)(p, c) == before(p, c),
    decreases n,
{
    if n > 0 {
        untouched(t, before, n - 1, p, c);
        let args = t.step.stages@[n - 1].bindings@;
        let run = t.runs[n - 1];
        assert forall|a: u32| !#[trigger] write(args, run, p, c, a) by {
            if write(args, run, p, c, a) {
                writes_authorized(t, n - 1, p, c, a);
            }
        }
    }
}

pub open spec fn next(t: &Trace, before: Memory) -> Memory {
    after(t, before, t.runs.len() as int)
}

/// Consecutive steps may have different active sets and different shapes.
/// An inactive page retains the previous step's bits, including any changes
/// made by that previous step. Inactivity in both preserves the initial bits.
pub proof fn consecutive(first: &Trace, second: &Trace, initial: Memory, p: Page, c: Seq<int>)
    requires
        valid(first),
        valid(second),
        !second.step.writes@.contains(p),
    ensures
        next(second, next(first, initial))(p, c) == next(first, initial)(p, c),
        !first.step.writes@.contains(p) ==> next(second, next(first, initial))(p, c) == initial(
            p,
            c,
        ),
{
    untouched(second, next(first, initial), second.runs.len() as int, p, c);
    if !first.step.writes@.contains(p) {
        untouched(first, initial, first.runs.len() as int, p, c);
    }
}

/// A page can be active even when a conditional store leaves this
/// particular element untouched. Track the last actual writer per word.
pub open spec fn retained(t: &Trace, lo: int, hi: int, p: Page, c: Seq<int>) -> bool {
    forall|i: int, a: u32| lo <= i < hi ==> !#[trigger] touches(t, i, p, c, a)
}

pub open spec fn source(
    t: &Trace,
    before: Memory,
    n: int,
    p: Page,
    c: Seq<int>,
    value: int,
) -> bool {
    ||| retained(t, 0, n, p, c) && value == before(p, c)
    ||| exists|i: int, a: u32|
        {
            &&& 0 <= i < n
            &&& #[trigger] touches(t, i, p, c, a)
            &&& t.step.stages@[i].bindings@[a as int].access == Access::InOut
            &&& retained(t, i + 1, n, p, c)
            &&& value == (t.runs[i].bits)(a, c)
        }
}

pub proof fn last_write(t: &Trace, before: Memory, n: int, p: Page, c: Seq<int>)
    requires
        valid(t),
        0 <= n <= t.runs.len(),
    ensures
        source(t, before, n, p, c, after(t, before, n)(p, c)),
    decreases n,
{
    if n == 0 {
        return;
    }
    let k = n - 1;
    let args = t.step.stages@[k].bindings@;
    let run = t.runs[k];
    let old = after(t, before, k);
    let value = after(t, before, n)(p, c);
    if exists|a: u32| #[trigger] write(args, run, p, c, a) {
        let a = choose|a: u32| #[trigger] write(args, run, p, c, a);
        assert(touches(t, k, p, c, a));
        writes_authorized(t, k, p, c, a);
        assert(value == (run.bits)(a, c));
        assert(retained(t, k + 1, n, p, c));
    } else {
        last_write(t, before, k, p, c);
        assert(value == old(p, c));
        assert forall|a: u32| !#[trigger] touches(t, k, p, c, a) by {};
        extend(t, before, k, p, c, value);
    }
}

proof fn keep(t: &Trace, k: int, p: Page, c: Seq<int>, j: int)
    requires
        retained(t, j, k, p, c),
        forall|a: u32| !#[trigger] touches(t, k, p, c, a),
    ensures
        retained(t, j, k + 1, p, c),
{
    assert forall|i: int, a: u32| j <= i < k + 1 implies !#[trigger] touches(t, i, p, c, a) by {
        if i == k {
            assert(!touches(t, k, p, c, a));
        }
    }
}

proof fn extend(t: &Trace, before: Memory, k: int, p: Page, c: Seq<int>, value: int)
    requires
        source(t, before, k, p, c, value),
        forall|a: u32| !#[trigger] touches(t, k, p, c, a),
    ensures
        source(t, before, k + 1, p, c, value),
{
    if retained(t, 0, k, p, c) && value == before(p, c) {
        keep(t, k, p, c, 0);
    } else {
        let (i, a) = choose|i: int, a: u32|
            {
                &&& 0 <= i < k
                &&& #[trigger] touches(t, i, p, c, a)
                &&& t.step.stages@[i].bindings@[a as int].access == Access::InOut
                &&& retained(t, i + 1, k, p, c)
                &&& value == (t.runs[i].bits)(a, c)
            };
        keep(t, k, p, c, i + 1);
    }
}

} // verus!
