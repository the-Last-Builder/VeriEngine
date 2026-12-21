//! Compare the BF16 observation with the full completed reference. The
//! exact-scale allowance is independent of the propagated magnitude.
use super::interval::*;
use super::root::*;
use super::*;
use quantity::Quantity;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, limits::*, positive::*, quotient::*, ring::*, root::*,
};
use verimath_check::model_proofs::opspec::quantity::*;
use verimath_model::rounding::interval::completed::codes;

verus! {

pub open spec fn policy() -> TolerancePolicy {
    TolerancePolicy::Bounded { abs_tol: EPS, rel_tol: REL, scale: ToleranceScale::Exact }
}

pub open spec fn close(x: real, c: real) -> bool {
    abs(x - c) <= abs(c) / 255real + 1real / 1048576real
}

proof fn allowance(c: real, y: real)
    requires
        close(y, c),
        real_dy(EPS) == 1real / 65536real,
        real_dy(REL) == 65real / 16384real,
    ensures
        abs(y - c) + abs(c) / 65536real <= real_dy(EPS) + (abs(c) - abs(c) / 65536real) * real_dy(
            REL,
        ),
{
    assert(abs(y - c) + abs(c) / 65536real <= real_dy(EPS) + (abs(c) - abs(c) / 65536real)
        * real_dy(REL)) by (nonlinear_arith)
        requires
            0real <= abs(c),
            abs(y - c) <= abs(c) / 255real + 1real / 1048576real,
            real_dy(EPS) == 1real / 65536real,
            real_dy(REL) == 65real / 16384real,
    ;
}

proof fn within(q: Quantity, y: real, c: real)
    requires
        q.valid(),
        close(y, c),
        real_dy(EPS) == 1real / 65536real,
        real_dy(REL) == 65real / 16384real,
        between(q.x, c - abs(c) / 65536real, c + abs(c) / 65536real),
    ensures
        q.within(&policy(), y),
{
    hide(Cut::wf);
    hide(Cut::le);
    let x = q.x;
    let a = real_dy(EPS);
    let r = real_dy(REL);
    let d = abs(c) / 65536real;
    absolute(x, c, d);
    difference(x, c, d, y);
    allowance(c, y);
    let b = abs(c) - d;
    let t = x.abs().mul(Cut::point(r));
    interval::positive(x.abs(), b, abs(c) + d, r);
    shift(t, b * r, (abs(c) + d) * r, a);
    lemma_point_order(abs(y - c) + d, b * r + a);
    trans(Cut::point(y).sub(x).abs(), Cut::point(abs(y - c) + d), Cut::point(b * r + a));
    trans(Cut::point(y).sub(x).abs(), Cut::point(b * r + a), t.add(Cut::point(a)));
    lemma_point(a);
    lemma_point(r);
    lemma_mul(x.abs(), Cut::point(r));
    lemma_add(t, Cut::point(a));
}

pub proof fn result(r: Row, j: int, z: real, w: int)
    requires
        r.described(),
        0 <= j < r.width(),
        mean::accurate(r, z),
        Storage::Bf16.finite(w),
        close(Storage::Bf16.decode(w), z * r.factor(j).x),
    ensures
        correct(&r.h.s, &r.h.inp, r.coords(j), w, Some(r.ideal(j))),
{
    hide(Cut::wf);
    hide(Cut::le);
    hide(eval_expr);
    hide(Storage::decode);
    hide(inverse);
    hide(Quantity::within);
    row::total(r);
    row::addressable(r, j);
    root::identity(r.mean());
    reference::constants(r.c);
    reference::output(r, j);
    projection::valid(r, j);
    let q = r.projection(j);
    let y = Storage::Bf16.decode(w);
    let t = r.factor(j).x;
    let c = z * t;
    let d = abs(c) / 65536real;
    symmetric(inverse(r.mean()), z, t);
    assert(-1028real <= z * t <= 1028real) by (nonlinear_arith)
        requires
            0real <= z <= 514real,
            -2real <= t <= 2real,
    ;
    completed::cast(q.x, c - d, c + d);
    within(q, y, c);
    let p = resolved_policy(&r.h.s, r.h.out() as int)->Some_0;
    completed::apply(q, y, EPS, REL, p);
    lemma_value(q);
}

} // verus!
