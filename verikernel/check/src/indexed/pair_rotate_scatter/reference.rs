//! Evaluate the two coordinates, shared angle and orientation of a split
//! pair at the selected physical slot. The upper channels copy their input.
use super::super::formula as expr;
use super::super::rounding::*;
use super::mapping::*;
use super::tensors::*;
use super::*;
use verimath_model::opspec::BinaryOp::*;

verus! {

pub open spec fn source(p: Shape) -> Location {
    entry(0, p[2], p[3])
}

pub open spec fn partner(p: Shape) -> Location {
    entry(0, p[2], (p[3] + 64) % 128)
}

pub open spec fn angle(h: Grid, p: Shape, b: u32) -> Location {
    entry(b, pos(h), p[3] % 64)
}

pub open spec fn first(h: Grid, p: Shape) -> real {
    value(h.old(source(p)))
}

pub open spec fn other(h: Grid, p: Shape) -> real {
    value(h.old(partner(p)))
}

pub open spec fn cosine(h: Grid, p: Shape) -> real {
    value(h.old(angle(h, p, 1)))
}

pub open spec fn sine(h: Grid, p: Shape) -> real {
    value(h.old(angle(h, p, 2)))
}

pub open spec fn sign(p: Shape) -> real {
    if p[3] < 64 {
        -1real
    } else {
        1real
    }
}

pub open spec fn direct(h: Grid, p: Shape) -> real {
    first(h, p) * cosine(h, p)
}

pub open spec fn factor(h: Grid, p: Shape) -> real {
    sign(p) * sine(h, p)
}

pub open spec fn rotated(h: Grid, p: Shape) -> real {
    other(h, p) * factor(h, p) + direct(h, p)
}

pub proof fn inputs(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        h.output(p),
    ensures
        h.valid(source(p)),
        h.valid(partner(p)),
        h.valid(angle(h, p, 1)),
        h.valid(angle(h, p, 2)),
        flat(h, source(p)) == p[2] * 256 + p[3],
        flat(h, partner(p)) == p[2] * 256 + (p[3] + 64) % 128,
        flat(h, angle(h, p, 1)) == pos(h) * 64 + p[3] % 64,
        flat(h, angle(h, p, 2)) == pos(h) * 64 + p[3] % 64,
        -1real <= first(h, p) <= 1real,
        -1real <= other(h, p) <= 1real,
        -1real <= cosine(h, p) <= 1real,
        -1real <= sine(h, p) <= 1real,
{
    hide(Storage::decode);
    tensors::shape(h, p);
    lookup(h);
    rows(h, 0, 0, 256);
    rows(h, 1, 128, 64);
    rows(h, 2, 128, 64);
    cell(h, 0, p[2], p[3]);
    cell(h, 0, p[2], (p[3] + 64) % 128);
    cell(h, 1, pos(h), p[3] % 64);
    cell(h, 2, pos(h), p[3] % 64);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    assert(access_at(&h.s, 2) == Some(Access::In));
    domain::read(h, source(p), -1, 1);
    domain::read(h, partner(p), -1, 1);
    domain::read(h, angle(h, p, 1), -1, 1);
    domain::read(h, angle(h, p, 2), -1, 1);
}

proof fn destination(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.output(p),
        slot(p) == target(h),
    ensures
        ({
            let e = expr::evaluation(h, p);
            &&& e.node(44) == Value::Int(pos(h))
            &&& e.node(63) == Value::Int(p[2]) && e.node(64) == Value::Int(p[3])
            &&& e.node(68) == Value::Real(exact(first(h, p)))
            &&& Storage::F32.finite(h.old(source(p)))
            &&& e.node(100) == if p[3] < 128 {
                e.node(95)
            } else {
                e.node(68)
            }
        }),
{
    hide(eval_node);
    tensors::shape(h, p);
    inputs(h, p);
    condition(h, p);
    let e = expr::evaluation(h, p);
    assert(access_at(&h.s, 0) == Some(Access::In));
    expr::axis(e, 63, 2);
    expr::axis(e, 64, 3);
    expr::integer(e, 65, 256);
    expr::binary(e, 66, Mul, 63, 65);
    expr::binary(e, 67, Add, 66, 64);
    expr::read(e, 68, 67, source(p));
    expr::integer(e, 96, 128);
    expr::binary(e, 97, Lt, 64, 96);
    expr::select(e, 98, 97, 95, 68);
    expr::select(e, 100, 99, 98, 41);
}

pub proof fn copy(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.output(p),
        slot(p) == target(h),
        p[3] >= 128,
    ensures
        correct(&h.s, &h.inp, p, h.old(source(p)), None),
{
    hide(eval_node);
    destination(h, p);
    frame::tolerance();
    budget::finite(Storage::F32, h.old(source(p)));
    budget::point(h, p, h.old(source(p)), None, exact(first(h, p)));
}

proof fn coefficients(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.output(p),
        slot(p) == target(h),
    ensures
        ({
            let e = expr::evaluation(h, p);
            &&& e.node(64) == Value::Int(p[3])
            &&& e.node(68) == Value::Real(exact(first(h, p)))
            &&& e.node(76) == Value::Real(exact(other(h, p)))
            &&& e.node(82) == Value::Real(exact(cosine(h, p)))
            &&& e.node(86) == Value::Real(exact(sine(h, p)))
            &&& p[3] < 128 ==> e.node(100) == e.node(95)
        }),
{
    hide(eval_node);
    inputs(h, p);
    destination(h, p);
    let e = expr::evaluation(h, p);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    assert(access_at(&h.s, 2) == Some(Access::In));
    expr::integer(e, 69, 64);
    expr::binary(e, 70, Add, 64, 69);
    expr::integer(e, 71, 128);
    expr::binary(e, 72, Mod, 70, 71);
    verimath_check::verigraph::lemmas::lemma_int_floor_div(p[3] + 64, 128);
    assert(e.node(72) == Value::Int((p[3] + 64) % 128));
    expr::integer(e, 73, 256);
    expr::binary(e, 74, Mul, 63, 73);
    expr::binary(e, 75, Add, 74, 72);
    expr::read(e, 76, 75, partner(p));
    expr::integer(e, 77, 64);
    expr::binary(e, 78, Mod, 64, 77);
    verimath_check::verigraph::lemmas::lemma_int_floor_div(p[3], 64);
    assert(e.node(78) == Value::Int(p[3] % 64));
    expr::integer(e, 79, 64);
    expr::binary(e, 80, Mul, 44, 79);
    expr::binary(e, 81, Add, 80, 78);
    expr::read(e, 82, 81, angle(h, p, 1));
    expr::integer(e, 83, 64);
    expr::binary(e, 84, Mul, 44, 83);
    expr::binary(e, 85, Add, 84, 78);
    expr::read(e, 86, 85, angle(h, p, 2));
}

pub proof fn result(h: Grid, p: Shape, w: int)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.output(p),
        slot(p) == target(h),
        p[3] < 128,
        Storage::F32.finite(w),
        abs(value(w) - rotated(h, p)) <= 1real / 1048576real,
        -2real <= rotated(h, p) <= 2real,
    ensures
        correct(&h.s, &h.inp, p, w, Some(Cut::point(rotated(h, p)))),
{
    hide(eval_node);
    hide(Storage::decode);
    coefficients(h, p);
    let e = expr::evaluation(h, p);
    expr::literal(e, 87, 1, 0);
    expr::literal(e, 88, (-1) as i128, 0);
    domain::integer_range(
        CoreValueRange { lo: CoreDy { m: (-1) as i128, e: 0 }, hi: CoreDy { m: 1, e: 0 } },
    );
    expr::integer(e, 89, 64);
    expr::binary(e, 90, Lt, 64, 89);
    expr::select(e, 91, 90, 88, 87);
    assert(e.node(91) == Value::Real(exact(sign(p))));
    expr::binary(e, 92, Mul, 68, 82);
    expr::binary(e, 93, Mul, 91, 86);
    expr::binary(e, 94, Mul, 76, 93);
    expr::binary(e, 95, Add, 92, 94);
    budget::product(first(h, p), cosine(h, p));
    budget::product(sign(p), sine(h, p));
    budget::product(other(h, p), factor(h, p));
    let n = exact(direct(h, p)).plus(exact(other(h, p) * factor(h, p)));
    assert(e.node(100) == Value::Real(n));
    frame::tolerance();
    budget::small(rotated(h, p));
    budget::point(h, p, w, Some(Cut::point(rotated(h, p))), n);
}

} // verus!
