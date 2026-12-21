//! Monotone exponential enclosures and an endpoint Lipschitz bound.
use super::directed::*;
use super::exp_bounds::*;
use super::lemmas::*;
use super::order::*;
use super::secant::*;
use super::unary::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::limits;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn exp_error(x: Cut, y: Cut, m: real, e: real)
    requires
        x.wf(),
        y.wf(),
        x.exp().le(Cut::point(m)),
        y.exp().le(Cut::point(m)),
        x.sub(y).abs().le(Cut::point(e)),
    ensures
        x.exp().sub(y.exp()).abs().le(Cut::point(e * m)),
{
    lemma_exp(x);
    lemma_exp(y);
    cuts::lemma_order(x, y);
    difference(x, y);
    difference(x.exp(), y.exp());
    if y.le(x) {
        lemma_exp_order(y, x);
        secant(x, y);
        bound_product(x.sub(y), x.exp(), e, m);
    } else {
        lemma_exp_order(x, y);
        difference(y, x);
        difference(y.exp(), x.exp());
        secant(y, x);
        bound_product(y.sub(x), y.exp(), e, m);
    }
}

pub(crate) fn abs_real_exp(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Exp, vc),
                eval_unary(UnaryOp::Exp, vi),
            ),
{
    let e = a.env.max_abs_err;
    if e.m < 0 {
        return None;
    }
    let l = a.env.ideal_lo;
    let h = a.env.ideal_hi;
    let top = add_up(h, e)?;
    let lo = exponential_at(l)?.lo;
    let hi = exponential_at(h)?.hi;
    let peak = exponential_at(top)?.hi;
    let err = mul_up(e, peak)?;
    let r = AbsReal {
        env: make_flat_env(lo, hi, hi, err),
        conc_mag_hi: peak,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        lemma_dy_nonneg_real(e);
        limits::lemma_point_order(real_dy(e) * real_dy(peak), real_dy(err));
        cuts::lemma_point(real_dy(l));
        cuts::lemma_point(real_dy(h));
        cuts::lemma_point(real_dy(top));
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Exp, vc),
            eval_unary(UnaryOp::Exp, vi),
        ) by {
            let c = Quantity::read(vc)->Some_0;
            let i = Quantity::read(vi)->Some_0;
            arguments(a, c, i, real_dy(l) - real_dy(e), real_dy(top));
            lemma_exp(c.x);
            lemma_exp(i.x);
            lemma_exp_order(c.x, Cut::point(real_dy(top)));
            lemma_exp_order(i.x, Cut::point(real_dy(top)));
            lemma_exp_order(Cut::point(real_dy(l)), i.x);
            lemma_exp_order(i.x, Cut::point(real_dy(h)));
            exp_error(c.x, i.x, real_dy(peak), real_dy(e));
            exact_result(r, c.x.exp(), i.x.exp());
        }
    }
    Some(r)
}

} // verus!
