//! A common envelope for exact branches and non-expansive extrema.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::quotient::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(crate) open spec fn flat(e: CoreErrorEnvelope) -> bool {
    let z = CoreDy { m: 0, e: 0 };
    &&& e.mag_lo == z
    &&& e.exact_rel == z && e.mag_rel == z
    &&& e.exact_abs == e.max_abs_err && e.mag_abs == e.max_abs_err
}

proof fn widen(a: AbsReal, r: AbsReal, vc: Value, vi: Value)
    requires
        abs_real_sound(a, vc, vi),
        flat(r.env),
        real_dy(r.env.ideal_lo) <= real_dy(a.env.ideal_lo),
        real_dy(a.env.ideal_hi) <= real_dy(r.env.ideal_hi),
        real_dy(a.env.mag_hi) <= real_dy(r.env.mag_hi),
        real_dy(a.conc_mag_hi) <= real_dy(r.conc_mag_hi),
        real_dy(a.env.max_abs_err) <= real_dy(r.env.max_abs_err),
        r.exact_zero_err ==> a.exact_zero_err,
    ensures
        abs_real_sound(r, vc, vi),
{
    let c = Quantity::read(vc)->Some_0;
    let i = Quantity::read(vi)->Some_0;
    limits::lemma_point_order(real_dy(a.conc_mag_hi), real_dy(r.conc_mag_hi));
    limits::lemma_point_order(real_dy(a.env.max_abs_err), real_dy(r.env.max_abs_err));
    lemma_cut_in_range_iff(i.x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
    lemma_cut_in_range_iff(i.x, real_dy(r.env.ideal_lo), real_dy(r.env.ideal_hi));
    limits::lemma_endpoints(i.mag, real_dy(a.env.mag_hi));
    limits::lemma_endpoints(i.mag, real_dy(r.env.mag_hi));
    limits::lemma_point_order(real_dy(r.env.ideal_lo), real_dy(a.env.ideal_lo));
    limits::lemma_point_order(real_dy(a.env.ideal_hi), real_dy(r.env.ideal_hi));
    limits::lemma_point_order(real_dy(a.env.mag_hi), real_dy(r.env.mag_hi));
    lemma_flat_env_sound(r.env, c.x, i.x, i.mag);
}

pub(crate) fn join_real(a: AbsReal, b: AbsReal) -> (r: AbsReal)
    ensures
        flat(r.env),
        r.env.max_abs_err == a.env.max_abs_err || r.env.max_abs_err == b.env.max_abs_err,
        forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) || abs_real_sound(b, vc, vi) ==> abs_real_sound(r, vc, vi),
{
    let env = make_flat_env(
        minimum(a.env.ideal_lo, b.env.ideal_lo),
        maximum(a.env.ideal_hi, b.env.ideal_hi),
        maximum(a.env.mag_hi, b.env.mag_hi),
        maximum(a.env.max_abs_err, b.env.max_abs_err),
    );
    let r = AbsReal {
        env,
        conc_mag_hi: maximum(a.conc_mag_hi, b.conc_mag_hi),
        exact_zero_err: a.exact_zero_err && b.exact_zero_err,
    };
    proof {
        assert forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) || abs_real_sound(b, vc, vi) implies abs_real_sound(
            r,
            vc,
            vi,
        ) by {
            if abs_real_sound(a, vc, vi) {
                widen(a, r, vc, vi);
            } else {
                widen(b, r, vc, vi);
            }
        }
    }
    r
}

pub(super) proof fn distance(x: Cut, y: Cut, e: Cut)
    requires
        x.wf(),
        y.wf(),
        e.wf(),
    ensures
        x.sub(y).abs().le(e) == (x.le(y.add(e)) && y.le(x.add(e))),
        x.sub(y).abs() == y.sub(x).abs(),
{
    lemma_sub(x, y);
    lemma_sub(y, x);
    lemma_neg(y);
    lemma_neg(x);
    lemma_neg_add(x, y.neg());
    lemma_add(x.neg(), y);
    lemma_abs(x.sub(y));
    lemma_sub_order(x, y);
    lemma_sub_order(y, x);
    cuts::lemma_order(x, y);
    lemma_add_order(x.sub(y), e, y);
    lemma_add_order(y.sub(x), e, x);
    lemma_add(x, e);
    lemma_add(y, e);
    lemma_add_order(x, y, x.neg());
    lemma_add_order(y, x, y.neg());
    lemma_add(x, x.neg());
    lemma_add(y, y.neg());
    assert(x.sub(y).le(x.sub(y).abs()) && y.sub(x).le(x.sub(y).abs()));
}

spec fn pick(op: BinaryOp, a: Cut, b: Cut) -> bool {
    if op is Max {
        b.le(a)
    } else {
        a.le(b)
    }
}

proof fn selected(op: BinaryOp, x: Value, y: Value)
    requires
        op is Min || op is Max,
        Quantity::read(x) is Some,
        Quantity::read(y) is Some,
    ensures
        eval_binary(op, x, y) == if pick(
            op,
            Quantity::read(x)->Some_0.x,
            Quantity::read(y)->Some_0.x,
        ) {
            x
        } else {
            y
        },
{
    if let (Value::Real(a), Value::Real(b)) = (x, y) {
        limits::lemma_point_order(a.x, b.x);
        limits::lemma_point_order(b.x, a.x);
    }
}

proof fn nonexpansive(op: BinaryOp, a: Cut, b: Cut, x: Cut, y: Cut, e: Cut)
    requires
        a.wf(),
        b.wf(),
        x.wf(),
        y.wf(),
        e.wf(),
        a.sub(x).abs().le(e),
        b.sub(y).abs().le(e),
    ensures
        (if pick(op, a, b) {
            a
        } else {
            b
        }).sub(
            if pick(op, x, y) {
                x
            } else {
                y
            },
        ).abs().le(e),
{
    cuts::lemma_order(a, b);
    cuts::lemma_order(x, y);
    distance(a, x, e);
    distance(b, y, e);
    distance(a, y, e);
    distance(b, x, e);
    lemma_add_order(a, b, e);
    lemma_add_order(b, a, e);
    lemma_add_order(x, y, e);
    lemma_add_order(y, x, e);
}

/// The concrete and ideal extrema may have different winning indices.
pub(crate) proof fn select_flat(r: AbsReal, op: BinaryOp, a: Value, b: Value, x: Value, y: Value)
    requires
        op is Max || op is Min,
        flat(r.env),
        abs_real_sound(r, a, x),
        abs_real_sound(r, b, y),
    ensures
        abs_real_sound(r, eval_binary(op, a, b), eval_binary(op, x, y)),
{
    selected(op, a, b);
    selected(op, x, y);
    let e = Cut::point(real_dy(r.env.max_abs_err));
    cuts::lemma_point(real_dy(r.env.max_abs_err));
    nonexpansive(
        op,
        Quantity::read(a)->Some_0.x,
        Quantity::read(b)->Some_0.x,
        Quantity::read(x)->Some_0.x,
        Quantity::read(y)->Some_0.x,
        e,
    );
    let c = Quantity::read(eval_binary(op, a, b))->Some_0;
    let i = Quantity::read(eval_binary(op, x, y))->Some_0;
    lemma_flat_env_sound(r.env, c.x, i.x, i.mag);
}

pub(crate) fn abs_real_minmax(op: BinaryOp, a: AbsReal, b: AbsReal) -> (r: AbsReal)
    requires
        op is Max || op is Min,
    ensures
        forall|vc: Value, vi: Value, wc: Value, wi: Value|
            abs_real_sound(a, vc, vi) && abs_real_sound(b, wc, wi) ==> abs_real_sound(
                r,
                eval_binary(op, vc, wc),
                eval_binary(op, vi, wi),
            ),
{
    let hull = join_real(a, b);
    let (ideal_lo, ideal_hi) = if matches!(op, BinaryOp::Max) {
        (maximum(a.env.ideal_lo, b.env.ideal_lo), hull.env.ideal_hi)
    } else {
        (hull.env.ideal_lo, minimum(a.env.ideal_hi, b.env.ideal_hi))
    };
    let r = AbsReal { env: CoreErrorEnvelope { ideal_lo, ideal_hi, ..hull.env }, ..hull };
    proof {
        assert forall|vc: Value, vi: Value, wc: Value, wi: Value|
            abs_real_sound(a, vc, vi) && abs_real_sound(b, wc, wi) implies abs_real_sound(
            r,
            eval_binary(op, vc, wc),
            eval_binary(op, vi, wi),
        ) by {
            select_flat(hull, op, vc, wc, vi, wi);
            selected(op, vi, wi);
            let x = Quantity::read(vi)->Some_0.x;
            let y = Quantity::read(wi)->Some_0.x;
            let z = Quantity::read(eval_binary(op, vi, wi))->Some_0.x;
            cuts::lemma_order(x, y);
            lemma_cut_in_range_iff(x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
            lemma_cut_in_range_iff(y, real_dy(b.env.ideal_lo), real_dy(b.env.ideal_hi));
            lemma_cut_in_range_iff(z, real_dy(ideal_lo), real_dy(ideal_hi));
        }
    }
    r
}

} // verus!
