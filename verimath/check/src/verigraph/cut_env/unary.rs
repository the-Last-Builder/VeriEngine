//! Common proof step for unary operations which reset the magnitude to |result|.
use super::super::witness::*;
use super::lemmas::*;
use super::selection::*;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::opspec::quantity as quantities;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Bound both arguments using the ideal interval and absolute error.
pub(super) proof fn arguments(a: AbsReal, c: Quantity, i: Quantity, lo: real, hi: real)
    requires
        cut_env_sound(a.env, c.x, i.x, i.mag),
        0real <= real_dy(a.env.max_abs_err),
        lo <= real_dy(a.env.ideal_lo) - real_dy(a.env.max_abs_err),
        hi >= real_dy(a.env.ideal_hi) + real_dy(a.env.max_abs_err),
    ensures
        Cut::point(lo).le(c.x),
        c.x.le(Cut::point(hi)),
        Cut::point(lo).le(i.x),
        i.x.le(Cut::point(hi)),
        Cut::point(real_dy(a.env.ideal_lo)).le(i.x),
        i.x.le(Cut::point(real_dy(a.env.ideal_hi))),
{
    let l = real_dy(a.env.ideal_lo);
    let h = real_dy(a.env.ideal_hi);
    lemma_cut_range_from_abs_err(c.x, i.x, l, h, real_dy(a.env.max_abs_err), lo, hi);
    lemma_cut_in_range_iff(c.x, lo, hi);
    lemma_cut_in_range_iff(i.x, l, h);
    limits::lemma_point_order(lo, l);
    limits::lemma_point_order(h, hi);
}

pub(super) proof fn exact_result(r: AbsReal, c: Cut, i: Cut)
    requires
        c.wf(),
        i.wf(),
        flat(r.env),
        Cut::point(real_dy(r.env.ideal_lo)).le(i),
        i.le(Cut::point(real_dy(r.env.ideal_hi))),
        c.abs().le(Cut::point(real_dy(r.conc_mag_hi))),
        i.abs().le(Cut::point(real_dy(r.env.mag_hi))),
        c.sub(i).abs().le(Cut::point(real_dy(r.env.max_abs_err))),
        r.exact_zero_err ==> c == i,
    ensures
        abs_real_sound(r, Quantity::exact(c).value(), Quantity::exact(i).value()),
{
    lemma_abs(c);
    lemma_abs(i);
    limits::lemma_endpoints(i.abs(), real_dy(r.env.mag_hi));
    lemma_cut_in_range_iff(i, real_dy(r.env.ideal_lo), real_dy(r.env.ideal_hi));
    quantities::lemma_value(Quantity::exact(c));
    quantities::lemma_value(Quantity::exact(i));
    lemma_flat_env_sound(r.env, c, i, i.abs());
}

} // verus!
