//! Positive logarithms. The lower exponential secant bounds the inverse slope.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::log_bounds::*;
use super::ops::*;
use super::order::*;
use super::secant::*;
use super::unary::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::logarithm::*;
use crate::model_proofs::analysis::ring::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn ordered_log(x: Cut, y: Cut, m: real, e: real)
    requires
        x.wf(),
        y.wf(),
        y.le(x),
        0real < m,
        Cut::point(m).le(y),
        x.sub(y).abs().le(Cut::point(e)),
    ensures
        x.log().sub(y.log()).abs().le(Cut::point(e / m)),
{
    assert(Cut::point(m).above(0real));
    assert(y.above(0real));
    positive(y);
    lemma_exp_log(x);
    lemma_exp_log(y);
    lemma_exp_order(y.log(), x.log());
    difference(x, y);
    difference(x.log(), y.log());
    secant(x.log(), y.log());
    let d = x.log().sub(y.log());
    lemma_mul(d, y);
    divide_bound(d, y, m, e);
}

proof fn log_error(x: Cut, y: Cut, m: real, e: real)
    requires
        x.wf(),
        y.wf(),
        0real < m,
        Cut::point(m).le(x),
        Cut::point(m).le(y),
        x.sub(y).abs().le(Cut::point(e)),
    ensures
        x.above(0real),
        y.above(0real),
        x.log().wf(),
        y.log().wf(),
        x.log().sub(y.log()).abs().le(Cut::point(e / m)),
{
    assert(Cut::point(m).above(0real));
    lemma_exp_log(x);
    lemma_exp_log(y);
    cuts::lemma_order(x, y);
    if y.le(x) {
        ordered_log(x, y, m, e);
    } else {
        difference(x, y);
        difference(x.log(), y.log());
        ordered_log(y, x, m, e);
    }
}

pub(crate) fn abs_real_log(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Log, vc),
                eval_unary(UnaryOp::Log, vi),
            ),
{
    let e = a.env.max_abs_err;
    let l = a.env.ideal_lo;
    let h = a.env.ideal_hi;
    let min = sub_down(l, e)?;
    let err = div_up(e, min)?;
    let lo = logarithm_at(l)?.lo;
    let hi = logarithm_at(h)?.hi;
    let mag = dy_range_abs_max(lo, hi)?;
    let cm = add_up(mag, err)?;
    let r = AbsReal {
        env: make_flat_env(lo, hi, mag, err),
        conc_mag_hi: cm,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        let m = real_dy(min);
        let t = real_dy(e);
        let b = real_dy(mag);
        let u = real_dy(cm);
        let p = Cut::point(real_dy(l));
        let q = Cut::point(real_dy(h));
        cuts::lemma_point(real_dy(l));
        cuts::lemma_point(real_dy(h));
        lemma_exp_log(p);
        lemma_exp_log(q);
        lemma_abs_max_ge_bounds(lo, hi, mag);
        limits::lemma_point_order(t / m, real_dy(err));
        assert(t / m >= 0real) by (nonlinear_arith)
            requires
                t >= 0real,
                m > 0real,
        ;
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Log, vc),
            eval_unary(UnaryOp::Log, vi),
        ) by {
            let c = Quantity::read(vc)->Some_0;
            let i = Quantity::read(vi)->Some_0;
            arguments(a, c, i, m, real_dy(h) + t);
            log_error(c.x, i.x, m, t);
            let x = c.x.log();
            let y = i.x.log();
            lemma_exp_log(i.x);
            lemma_exp_order(p.log(), y);
            lemma_exp_order(y, q.log());
            lemma_cut_in_range_iff(y, real_dy(lo), real_dy(hi));
            lemma_cut_abs_le_from_bounds(y, real_dy(lo), real_dy(hi), b);
            lemma_cut_range_from_abs_err(x, y, real_dy(lo), real_dy(hi), real_dy(err), -u, u);
            lemma_cut_abs_le_from_bounds(x, -u, u, u);
            exact_result(r, x, y);
        }
    }
    Some(r)
}

} // verus!
