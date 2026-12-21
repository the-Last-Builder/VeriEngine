//! Identify the most recent producer of any initialized scratch or output
//! element, even when different layers reuse the same activation slot.
use super::flow::*;
use super::sequence::*;
use super::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::prelude::*;

verus! {

pub open spec fn dims(p: &Plan, slot: usize) -> Shape {
    let v = p.step.slots@[slot as int].shape@;
    Seq::new(v.len(), |d: int| shape::value(v[d], p.env))
}

pub open spec fn output(p: &Plan, i: int, j: int, slot: usize) -> bool {
    let args = p.step.stages@[i].bindings@;
    &&& 0 <= j < args.len()
    &&& args[j].slot == slot
    &&& args[j].access == Access::Out
    &&& args[j].page is None
}

proof fn stores(p: &Plan, i: int, slot: usize) -> (j: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        wiring::produces(&p.step.stages@[i], slot, None),
    ensures
        output(p, i, j, slot),
        dimensions(p, i, j) == dims(p, slot),
        0 <= j <= u32::MAX,
        forall|m: Image, c: Shape| #[trigger]
            (stage::advance(p, i, m).buffers)(slot, c) == stage::result(p, i, m, j as u32, c),
{
    let st = &p.step.stages@[i];
    let args = st.bindings@;
    let j = choose|j: int| 0 <= j < args.len() && wiring::writes(#[trigger] args[j], slot, None);
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(well_formed(&p.ops[i].spec));
    assert(wiring::allowed(p.step, i, args[j]));
    assert(output(p, i, j, slot));
    assert(partition::valid(p.step, st));
    assert(st.reduction is Some ==> j != 0);
    let x = dimensions(p, i, j);
    let y = dims(p, slot);
    assert(x =~= y);
    j
}

proof fn written(p: &Plan, i: int, m: Image, j: int, c: Shape)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        stage::allowed(p, i, m),
        0 <= j < p.step.stages@[i].bindings@.len(),
        p.step.stages@[i].bindings@[j].access == Access::Out,
        inside(dimensions(p, i, j), c),
    ensures
        (stage::runs(p, i, m)[0].writes)(j as u32, c) == 1,
{
    let s = &p.ops[i].spec;
    let u = &input(p, i, m, 0);
    let run = &stage::runs(p, i, m)[0];
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    stage::run(p, i, m);
    assert(stage::observed(p, i, m, 0));
    assert(effects_satisfied(s, u, run));
    geometry(p, i, j);
    assert(access_at(s, j) == Some(Access::Out));
    assert(j <= u32::MAX);
    assert(!null_slot_protected_at(s, j));
    assert(inside(buffer_shape(s, u, j), c));
}

pub open spec fn latest(p: &Plan, n: int, slot: usize, i: int, j: int) -> bool {
    &&& 0 <= i < n
    &&& output(p, i, j, slot)
    &&& forall|k: int| i < k < n ==> !#[trigger] wiring::produces(&p.step.stages@[k], slot, None)
}

pub open spec fn unchanged(step: &Step, i: int, n: int, slot: usize) -> bool {
    forall|j: int| i < j < n ==> !#[trigger] wiring::produces(&step.stages@[j], slot, None)
}

proof fn last(step: &Step, n: int, slot: usize) -> (i: int)
    requires
        0 <= n <= step.stages@.len(),
        wiring::produced(step, n, slot, None),
    ensures
        0 <= i < n,
        wiring::produces(&step.stages@[i], slot, None),
        unchanged(step, i, n, slot),
    decreases n,
{
    if wiring::produces(&step.stages@[n - 1], slot, None) {
        n - 1
    } else {
        let j = choose|j: int|
            0 <= j < n && #[trigger] wiring::produces(&step.stages@[j], slot, None);
        assert(j < n - 1);
        assert(wiring::produced(step, n - 1, slot, None));
        last(step, n - 1, slot)
    }
}

proof fn retained(p: &Plan, start: Image, n: int, slot: usize, i: int, c: Shape)
    requires
        0 <= i < n <= p.ops.len(),
        unchanged(p.step, i, n, slot),
    ensures
        (prefix(p, start, n).buffers)(slot, c) == (stage::advance(
            p,
            i,
            prefix(p, start, i),
        ).buffers)(slot, c),
    decreases n - i,
{
    if i < n - 1 {
        retained(p, start, n - 1, slot, i, c);
        assert(!wiring::produces(&p.step.stages@[n - 1], slot, None));
    }
}

/// The value in the current store is precisely the last certified result.
/// A reduction stores the collective word in place of the local contribution.
pub proof fn producer(p: &Plan, start: Image, n: int, slot: usize, c: Shape) -> (src: (int, int))
    requires
        scheduled(p),
        legal(p, start),
        0 <= n <= p.ops.len(),
        wiring::produced(p.step, n, slot, None),
        inside(dims(p, slot), c),
    ensures
        latest(p, n, slot, src.0, src.1),
        (prefix(p, start, n).buffers)(slot, c) == stage::result(
            p,
            src.0,
            prefix(p, start, src.0),
            src.1 as u32,
            c,
        ),
        (stage::runs(p, src.0, prefix(p, start, src.0))[0].writes)(src.1 as u32, c) == 1,
{
    let i = last(p.step, n, slot);
    let m = prefix(p, start, i);
    let j = stores(p, i, slot);
    written(p, i, m, j, c);
    assert((stage::advance(p, i, m).buffers)(slot, c) == stage::result(p, i, m, j as u32, c));
    retained(p, start, n, slot, i, c);
    (i, j)
}

pub proof fn read_scratch(p: &Plan, start: Image, i: int, j: int, c: Shape) -> (src: (int, int))
    requires
        scheduled(p),
        legal(p, start),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction is None,
        0 <= j < p.step.stages@[i].bindings@.len(),
        p.step.stages@[i].bindings@[j].access == Access::In,
        p.step.slots@[p.step.stages@[i].bindings@[j].slot as int].role == Role::Scratch,
        inside(dimensions(p, i, j), c),
    ensures
        latest(p, i, p.step.stages@[i].bindings@[j].slot, src.0, src.1),
        old_bits(&trace(p, start).inputs[i], j, c) == stage::result(
            p,
            src.0,
            prefix(p, start, src.0),
            src.1 as u32,
            c,
        ),
{
    let a = p.step.stages@[i].bindings@[j];
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(wiring::allowed(p.step, i, a));
    assert(well_formed(&p.ops[i].spec));
    assert(0 <= j <= u32::MAX);
    geometry(p, i, j);
    assert(dimensions(p, i, j) =~= dims(p, a.slot));
    let m = prefix(p, start, i);
    assert(old_bits(&input(p, i, m, 0), j, c) == read(p, i, m, 0, j, c));
    producer(p, start, i, a.slot, c)
}

/// Project an element of a joined input back to the physical half
/// and the last producer that initialized that half.
pub proof fn read_concat(p: &Plan, start: Image, i: int, j: int, k: int) -> (src: (
    usize,
    int,
    int,
    int,
))
    requires
        scheduled(p),
        legal(p, start),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction is None,
        0 <= j < p.step.stages@[i].bindings@.len(),
        p.step.slots@[p.step.stages@[i].bindings@[j].slot as int].role is Concat,
        inside(dimensions(p, i, j), seq![k]),
    ensures
        views::contains(p.step.slots@[p.step.stages@[i].bindings@[j].slot as int].role, src.0),
        inside(dims(p, src.0), seq![src.1]),
        latest(p, i, src.0, src.2, src.3),
        old_bits(&trace(p, start).inputs[i], j, seq![k]) == stage::result(
            p,
            src.2,
            prefix(p, start, src.2),
            src.3 as u32,
            seq![src.1],
        ),
{
    let a = p.step.stages@[i].bindings@[j];
    let slots = p.step.slots@;
    let t = a.slot as int;
    let role = slots[t].role;
    let left = role->Concat_left;
    let right = role->Concat_right;
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(wiring::allowed(p.step, i, a));
    assert(views::valid(slots, t));
    assert(well_formed(&p.ops[i].spec));
    assert(0 <= j <= u32::MAX);
    geometry(p, i, j);
    views::split(slots, t, p.env, left, right);
    let width = shape::value(slots[left as int].shape@[0], p.env);
    assert(dimensions(p, i, j) =~= seq![width + width]);
    let m = prefix(p, start, i);
    assert(old_bits(&input(p, i, m, 0), j, seq![k]) == read(p, i, m, 0, j, seq![k]));
    let (slot, index) = if k < width {
        (left, k)
    } else {
        (right, k - width)
    };
    assert(dims(p, slot) =~= seq![width]);
    assert(inside(dims(p, slot), seq![index]));
    let (u, v) = producer(p, start, i, slot, seq![index]);
    (slot, index, u, v)
}

} // verus!
