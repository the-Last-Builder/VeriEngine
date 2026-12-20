//! Completed-real (`Cut`) dual-scale error-envelope lemmas and base definitions.
use super::super::rounding_err::*;
use super::super::witness::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::root::*;
use crate::model_proofs::number as number_proofs;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::interval::completed::codes;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};

/// Sound abstract real value tracking both ideal and concrete (perturbed) quantities.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AbsReal {
    pub env: CoreErrorEnvelope,
    pub conc_mag_hi: CoreDy,
    pub exact_zero_err: bool,
}

pub(crate) open spec fn abs_real_sound(a: AbsReal, v_conc: Value, v_ideal: Value) -> bool {
    match (Quantity::read(v_conc), Quantity::read(v_ideal)) {
        (Some(qc), Some(qi)) => {
            &&& qc.valid()
            &&& qi.valid()
            &&& cut_env_sound(a.env, qc.x, qi.x, qi.mag)
            &&& qc.mag.le(Cut::point(real_dy(a.conc_mag_hi)))
            &&& (a.exact_zero_err ==> qc.x == qi.x && qc.mag == qi.mag)
        },
        _ => false,
    }
}

/// Build an envelope from `(ideal_lo, ideal_hi, mag_hi, max_abs_err)` with flat error slopes.
pub(crate) fn make_flat_env(
    ideal_lo: CoreDy,
    ideal_hi: CoreDy,
    mag_hi: CoreDy,
    max_abs_err: CoreDy,
) -> (e: CoreErrorEnvelope)
    ensures
        e.ideal_lo == ideal_lo,
        e.ideal_hi == ideal_hi,
        e.mag_lo == (CoreDy { m: 0, e: 0 }),
        e.mag_hi == mag_hi,
        e.exact_rel == (CoreDy { m: 0, e: 0 }),
        e.exact_abs == max_abs_err,
        e.mag_rel == (CoreDy { m: 0, e: 0 }),
        e.mag_abs == max_abs_err,
        e.max_abs_err == max_abs_err,
{
    let z = core_dy_zero();
    CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: z,
        mag_hi,
        exact_rel: z,
        exact_abs: max_abs_err,
        mag_rel: z,
        mag_abs: max_abs_err,
        max_abs_err,
    }
}

// ============================================================================
// Core Cut Algebraic Lemmas
// ============================================================================
pub(crate) proof fn lemma_dy_zero_real()
    ensures
        real_dy(CoreDy { m: 0, e: 0 }) == 0real,
{
    lemma_dy_zero_one_rat();
    let r = dy_to_rat(CoreDy { m: 0, e: 0 });
    assert(r == rat_zero());
    assert(0real / 1real == 0real) by (nonlinear_arith);
}

pub(crate) proof fn lemma_dy_one_real()
    ensures
        real_dy(CoreDy { m: 1, e: 0 }) == 1real,
{
    lemma_dy_zero_one_rat();
    let r = dy_to_rat(CoreDy { m: 1, e: 0 });
    assert(r == rat_one());
    assert(1real / 1real == 1real) by (nonlinear_arith);
}

pub(crate) proof fn lemma_dy_nonneg_real(d: CoreDy)
    requires
        d.m >= 0,
    ensures
        0real <= real_dy(d),
{
    lemma_dy_zero_one_rat();
    lemma_dy_nonneg_iff(d);
    lemma_dy_zero_real();
    lemma_dy_le_real(CoreDy { m: 0, e: 0 }, d);
}

pub(crate) proof fn lemma_flat_env_sound(e: CoreErrorEnvelope, h: Cut, x_star: Cut, m_star: Cut)
    requires
        h.wf(),
        x_star.wf(),
        m_star.wf(),
        x_star.abs().le(m_star),
        e.mag_lo == (CoreDy { m: 0, e: 0 }),
        e.exact_rel == (CoreDy { m: 0, e: 0 }),
        e.exact_abs == e.max_abs_err,
        e.mag_rel == (CoreDy { m: 0, e: 0 }),
        e.mag_abs == e.max_abs_err,
        !x_star.below(real_dy(e.ideal_lo)),
        !x_star.above(real_dy(e.ideal_hi)),
        !m_star.above(real_dy(e.mag_hi)),
        h.sub(x_star).abs().le(Cut::point(real_dy(e.max_abs_err))),
    ensures
        cut_env_sound(e, h, x_star, m_star),
{
    lemma_dy_zero_real();
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(real_dy(e.max_abs_err));
    lemma_abs(x_star);
    lemma_cut_in_range_iff(m_star, 0real, real_dy(e.mag_hi));
    assert(Cut::point(0real).le(m_star)) by {
        assert(x_star.abs().nonnegative());
        assert(Cut::point(0real).le(x_star.abs()));
    };
    lemma_mul(Cut::point(0real), x_star.abs());
    lemma_mul(Cut::point(0real), m_star);
    lemma_mul_zero(x_star.abs());
    lemma_mul_zero(m_star);
    lemma_add(Cut::point(0real), Cut::point(real_dy(e.max_abs_err)));
    lemma_add_zero(Cut::point(real_dy(e.max_abs_err)));
}

pub(crate) proof fn lemma_cut_abs_triangle(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.add(b).abs().le(a.abs().add(b.abs())),
{
    lemma_add(a, b);
    lemma_abs(a);
    lemma_abs(b);
    lemma_abs(a.add(b));
    lemma_neg(a);
    lemma_neg(b);
    lemma_neg_add(a, b);
    lemma_add(a.abs(), b.abs());
    // `a <= |a|`, `-a <= |a|`, `b <= |b|`, `-b <= |b|`
    assert(a.le(a.abs()) && a.neg().le(a.abs())) by {
        if a.nonnegative() {
            cut_proofs::lemma_point(0real);
            lemma_cut_neg_le(Cut::point(0real), a);
            lemma_add_points(0real, 0real);
            assert(Cut::point(0real).neg() == Cut::point(0real));
        } else {
            cut_proofs::lemma_point(0real);
            cut_proofs::lemma_order(Cut::point(0real), a);
            lemma_sub_order(Cut::point(0real), a);
            lemma_add(Cut::point(0real), a.neg());
            lemma_add_zero(a.neg());
        }
    };
    assert(b.le(b.abs()) && b.neg().le(b.abs())) by {
        if b.nonnegative() {
            cut_proofs::lemma_point(0real);
            lemma_cut_neg_le(Cut::point(0real), b);
            lemma_add_points(0real, 0real);
            assert(Cut::point(0real).neg() == Cut::point(0real));
        } else {
            cut_proofs::lemma_point(0real);
            cut_proofs::lemma_order(Cut::point(0real), b);
            lemma_sub_order(Cut::point(0real), b);
            lemma_add(Cut::point(0real), b.neg());
            lemma_add_zero(b.neg());
        }
    };
    lemma_add_order(a, a.abs(), b);
    lemma_add_order(b, b.abs(), a.abs());
    lemma_add(b, a.abs());
    lemma_add(b.abs(), a.abs());
    assert(a.add(b).le(a.abs().add(b.abs())));
    lemma_add_order(a.neg(), a.abs(), b.neg());
    lemma_add_order(b.neg(), b.abs(), a.abs());
    lemma_add(b.neg(), a.abs());
    lemma_add(a.neg(), b.neg());
    assert(a.add(b).neg().le(a.abs().add(b.abs())));
}

pub(crate) proof fn lemma_cut_dist_triangle(a: Cut, b: Cut, c: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
    ensures
        a.sub(c).abs().le(a.sub(b).abs().add(b.sub(c).abs())),
{
    lemma_neg(b);
    lemma_neg(c);
    lemma_sub(a, b);
    lemma_sub(b, c);
    lemma_sub(a, c);
    lemma_add_assoc(a, b.neg(), b.add(c.neg()));
    lemma_add_assoc(b.neg(), b, c.neg());
    lemma_add(b.neg(), b);
    lemma_add(Cut::point(0real), c.neg());
    lemma_add_zero(c.neg());
    assert(a.sub(b).add(b.sub(c)) == a.sub(c));
    lemma_cut_abs_triangle(a.sub(b), b.sub(c));
}

pub(crate) proof fn lemma_cut_abs_mul(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.mul(b).abs() == a.abs().mul(b.abs()),
{
    lemma_mul(a, b);
    lemma_abs(a);
    lemma_abs(b);
    lemma_abs(a.mul(b));
    lemma_neg(a);
    lemma_neg(b);
    lemma_mul_neg(a, b);
    lemma_mul(a.abs(), b.abs());
    reveal(Cut::mul);
    if a.nonnegative() {
        if b.nonnegative() {
            lemma_product_nonnegative(a, b);
        } else {
            lemma_product_nonnegative(a, b.neg());
            lemma_neg(a.product(b.neg()));
            cut_proofs::lemma_point(0real);
            lemma_cut_neg_le(Cut::point(0real), a.product(b.neg()));
            lemma_add_points(0real, 0real);
            if a.mul(b).nonnegative() {
                cut_proofs::lemma_ext(a.mul(b), Cut::point(0real));
                cut_proofs::lemma_ext(a.mul(b).neg(), Cut::point(0real));
            }
        }
    } else {
        if b.nonnegative() {
            lemma_product_nonnegative(a.neg(), b);
            lemma_neg(a.neg().product(b));
            cut_proofs::lemma_point(0real);
            lemma_cut_neg_le(Cut::point(0real), a.neg().product(b));
            lemma_add_points(0real, 0real);
            if a.mul(b).nonnegative() {
                cut_proofs::lemma_ext(a.mul(b), Cut::point(0real));
                cut_proofs::lemma_ext(a.mul(b).neg(), Cut::point(0real));
            }
        } else {
            lemma_product_nonnegative(a.neg(), b.neg());
        }
    }
}

pub(crate) proof fn lemma_cut_abs_le_from_bounds(x: Cut, lo: real, hi: real, m: real)
    requires
        x.wf(),
        !x.below(lo),
        !x.above(hi),
        m >= 0real,
        -m <= lo,
        hi <= m,
    ensures
        x.abs().le(Cut::point(m)),
{
    lemma_cut_in_range_iff(x, lo, hi);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    cut_proofs::lemma_point(m);
    cut_proofs::lemma_point(-m);
    limits_proofs::lemma_point_order(-m, lo);
    limits_proofs::lemma_point_order(hi, m);
    lemma_neg(x);
    lemma_add_points(m, 0real);
    assert(Cut::point(-m) == Cut::point(m).neg());
    lemma_cut_neg_le(Cut::point(-m), x);
    lemma_neg(Cut::point(m));
    lemma_abs(x);
}

pub(crate) proof fn lemma_cut_range_from_abs_err(
    h: Cut,
    x: Cut,
    x_lo: real,
    x_hi: real,
    err: real,
    c_lo: real,
    c_hi: real,
)
    requires
        h.wf(),
        x.wf(),
        !x.below(x_lo),
        !x.above(x_hi),
        h.sub(x).abs().le(Cut::point(err)),
        c_lo <= x_lo - err,
        x_hi + err <= c_hi,
    ensures
        !h.below(c_lo),
        !h.above(c_hi),
{
    cut_proofs::lemma_point(x_lo);
    cut_proofs::lemma_point(x_hi);
    cut_proofs::lemma_point(err);
    cut_proofs::lemma_point(-err);
    cut_proofs::lemma_point(c_lo);
    cut_proofs::lemma_point(c_hi);
    lemma_cut_in_range_iff(x, x_lo, x_hi);
    lemma_sub(h, x);
    lemma_abs(h.sub(x));
    let d = h.sub(x);
    // `-err <= d <= err`
    lemma_neg(d);
    lemma_add_points(err, 0real);
    assert(d.le(Cut::point(err))) by {
        if !d.nonnegative() {
            cut_proofs::lemma_point(0real);
            cut_proofs::lemma_order(Cut::point(0real), d);
            lemma_sub_order(Cut::point(0real), d);
            lemma_add(Cut::point(0real), d.neg());
            lemma_add_zero(d.neg());
        }
    };
    assert(Cut::point(-err).le(d)) by {
        if d.nonnegative() {
            cut_proofs::lemma_point(0real);
            lemma_cut_neg_le(Cut::point(0real), Cut::point(err));
            lemma_add_points(0real, 0real);
        } else {
            lemma_cut_neg_le(d.neg(), Cut::point(err));
        }
    };
    // `h == x + d`
    lemma_neg(x);
    lemma_add_assoc(h, x.neg(), x);
    lemma_add(x.neg(), x);
    lemma_add_zero(h);
    lemma_add(h.sub(x), x);
    assert(x.add(d) == h);
    // `x_lo - err <= x + d <= x_hi + err`
    lemma_add_order(Cut::point(x_lo), x, Cut::point(-err));
    lemma_add_order(Cut::point(-err), d, x);
    lemma_add(Cut::point(-err), x);
    lemma_add(d, x);
    lemma_add_points(x_lo, -err);
    limits_proofs::lemma_point_order(c_lo, x_lo - err);
    lemma_add_order(x, Cut::point(x_hi), d);
    lemma_add_order(d, Cut::point(err), Cut::point(x_hi));
    lemma_add(d, Cut::point(x_hi));
    lemma_add(Cut::point(err), Cut::point(x_hi));
    lemma_add_points(x_hi, err);
    limits_proofs::lemma_point_order(x_hi + err, c_hi);
    lemma_cut_in_range_iff(h, c_lo, c_hi);
}

pub(crate) proof fn lemma_cut_self_sub_zero(x: Cut)
    requires
        x.wf(),
    ensures
        x.sub(x) == Cut::point(0real),
        x.sub(x).abs() == Cut::point(0real),
{
    lemma_neg(x);
    cut_proofs::lemma_point(0real);
    lemma_abs_point(0real);
}

pub(super) proof fn lemma_cut_add_err(
    hc: Cut,
    hi: Cut,
    bc: Cut,
    bi: Cut,
    ea: real,
    eb: real,
    etot: real,
)
    requires
        hc.wf(),
        hi.wf(),
        bc.wf(),
        bi.wf(),
        hc.sub(hi).abs().le(Cut::point(ea)),
        bc.sub(bi).abs().le(Cut::point(eb)),
        ea + eb <= etot,
    ensures
        hc.add(bc).sub(hi.add(bi)).abs().le(Cut::point(etot)),
{
    lemma_neg(hi);
    lemma_neg(bi);
    lemma_add(hc, bc);
    lemma_add(hi, bi);
    lemma_add(hi.neg(), bi.neg());
    lemma_neg_add(hi, bi);
    lemma_sub(hc, hi);
    lemma_sub(bc, bi);
    // `(hc + bc) - (hi + bi) == (hc - hi) + (bc - bi)`
    lemma_add_assoc(hc, bc, hi.neg().add(bi.neg()));
    lemma_add_assoc(bc, hi.neg(), bi.neg());
    lemma_add(bc, hi.neg());
    lemma_add_assoc(hi.neg(), bc, bi.neg());
    lemma_add_assoc(hc, hi.neg(), bc.add(bi.neg()));
    assert(hc.add(bc).sub(hi.add(bi)) == hc.sub(hi).add(bc.sub(bi)));
    lemma_cut_abs_triangle(hc.sub(hi), bc.sub(bi));
    cut_proofs::lemma_point(ea);
    cut_proofs::lemma_point(eb);
    cut_proofs::lemma_point(etot);
    lemma_abs(hc.sub(hi));
    lemma_abs(bc.sub(bi));
    lemma_add_order(hc.sub(hi).abs(), Cut::point(ea), bc.sub(bi).abs());
    lemma_add_order(bc.sub(bi).abs(), Cut::point(eb), Cut::point(ea));
    lemma_add(bc.sub(bi).abs(), Cut::point(ea));
    lemma_add(Cut::point(eb), Cut::point(ea));
    lemma_add_points(ea, eb);
    limits_proofs::lemma_point_order(ea + eb, etot);
}

pub(super) proof fn lemma_cut_sub_err(
    hc: Cut,
    hi: Cut,
    bc: Cut,
    bi: Cut,
    ea: real,
    eb: real,
    etot: real,
)
    requires
        hc.wf(),
        hi.wf(),
        bc.wf(),
        bi.wf(),
        hc.sub(hi).abs().le(Cut::point(ea)),
        bc.sub(bi).abs().le(Cut::point(eb)),
        ea + eb <= etot,
    ensures
        hc.sub(bc).sub(hi.sub(bi)).abs().le(Cut::point(etot)),
{
    lemma_neg(bc);
    lemma_neg(bi);
    lemma_sub(bc, bi);
    lemma_neg_add(bc, bi.neg());
    lemma_add(bc.neg(), bi);
    assert(bc.neg().sub(bi.neg()) == bc.sub(bi).neg());
    lemma_abs(bc.sub(bi));
    assert(bc.neg().sub(bi.neg()).abs() == bc.sub(bi).abs());
    lemma_cut_add_err(hc, hi, bc.neg(), bi.neg(), ea, eb, etot);
}

pub(super) proof fn lemma_mul_distrib(a: Cut, b: Cut, c: Cut)
    requires
        a.wf(),
        b.wf(),
        c.wf(),
    ensures
        a.add(b).mul(c) == a.mul(c).add(b.mul(c)),
{
    lemma_add(a, b);
    lemma_mul(a.add(b), c);
    lemma_mul(c, a);
    lemma_mul(c, b);
    lemma_distributive(c, a, b);
}

pub(super) proof fn lemma_cut_mul_err(
    ac: Cut,
    ai: Cut,
    bc: Cut,
    bi: Cut,
    ea: real,
    eb: real,
    b_conc_max: real,
    a_ideal_max: real,
    etot: real,
)
    requires
        ac.wf(),
        ai.wf(),
        bc.wf(),
        bi.wf(),
        ea >= 0real,
        eb >= 0real,
        b_conc_max >= 0real,
        a_ideal_max >= 0real,
        ac.sub(ai).abs().le(Cut::point(ea)),
        bc.sub(bi).abs().le(Cut::point(eb)),
        bc.abs().le(Cut::point(b_conc_max)),
        ai.abs().le(Cut::point(a_ideal_max)),
        ea * b_conc_max + a_ideal_max * eb <= etot,
    ensures
        ac.mul(bc).sub(ai.mul(bi)).abs().le(Cut::point(etot)),
{
    lemma_sub(ac, ai);
    lemma_sub(bc, bi);
    lemma_mul(ac, bc);
    lemma_mul(ai, bi);
    lemma_mul(ai, bc);
    lemma_mul(ac.sub(ai), bc);
    lemma_mul(ai, bc.sub(bi));
    lemma_neg(ai);
    lemma_neg(bi);
    lemma_neg(ai.mul(bc));
    lemma_neg(ai.mul(bi));
    // `(ac - ai) * bc == ac * bc - ai * bc`
    lemma_mul_distrib(ac, ai.neg(), bc);
    lemma_mul_neg(ai, bc);
    assert(ac.sub(ai).mul(bc) == ac.mul(bc).sub(ai.mul(bc)));
    // `ai * (bc - bi) == ai * bc - ai * bi`
    lemma_mul(ai, bc.sub(bi));
    lemma_mul_distrib(bc, bi.neg(), ai);
    lemma_mul(bc, ai);
    lemma_mul(bi.neg(), ai);
    lemma_mul_neg(ai, bi);
    assert(ai.mul(bc.sub(bi)) == ai.mul(bc).sub(ai.mul(bi)));
    // Triangle on `ac * bc - ai * bi` via `ai * bc`.
    lemma_cut_dist_triangle(ac.mul(bc), ai.mul(bc), ai.mul(bi));
    lemma_cut_abs_mul(ac.sub(ai), bc);
    lemma_cut_abs_mul(ai, bc.sub(bi));
    lemma_abs(ac.sub(ai));
    lemma_abs(bc);
    lemma_abs(ai);
    lemma_abs(bc.sub(bi));
    cut_proofs::lemma_point(ea);
    cut_proofs::lemma_point(eb);
    cut_proofs::lemma_point(b_conc_max);
    cut_proofs::lemma_point(a_ideal_max);
    cut_proofs::lemma_point(etot);
    // `|ac - ai| * |bc| <= ea * b_conc_max`
    lemma_mul_order(ac.sub(ai).abs(), Cut::point(ea), bc.abs());
    lemma_mul_order(bc.abs(), Cut::point(b_conc_max), Cut::point(ea));
    lemma_mul(bc.abs(), Cut::point(ea));
    lemma_mul(Cut::point(b_conc_max), Cut::point(ea));
    lemma_mul_points(ea, b_conc_max);
    assert(ac.sub(ai).abs().mul(bc.abs()).le(Cut::point(ea * b_conc_max)));
    // `|ai| * |bc - bi| <= a_ideal_max * eb`
    lemma_mul_order(ai.abs(), Cut::point(a_ideal_max), bc.sub(bi).abs());
    lemma_mul_order(bc.sub(bi).abs(), Cut::point(eb), Cut::point(a_ideal_max));
    lemma_mul(bc.sub(bi).abs(), Cut::point(a_ideal_max));
    lemma_mul(Cut::point(eb), Cut::point(a_ideal_max));
    lemma_mul_points(a_ideal_max, eb);
    assert(ai.abs().mul(bc.sub(bi).abs()).le(Cut::point(a_ideal_max * eb)));
    // Sum
    lemma_sub(ac.mul(bc), ai.mul(bc));
    lemma_abs(ac.mul(bc).sub(ai.mul(bc)));
    lemma_sub(ai.mul(bc), ai.mul(bi));
    lemma_abs(ai.mul(bc).sub(ai.mul(bi)));
    cut_proofs::lemma_point(ea * b_conc_max);
    cut_proofs::lemma_point(a_ideal_max * eb);
    lemma_add_order(
        ac.mul(bc).sub(ai.mul(bc)).abs(),
        Cut::point(ea * b_conc_max),
        ai.mul(bc).sub(ai.mul(bi)).abs(),
    );
    lemma_add_order(
        ai.mul(bc).sub(ai.mul(bi)).abs(),
        Cut::point(a_ideal_max * eb),
        Cut::point(ea * b_conc_max),
    );
    lemma_add(ai.mul(bc).sub(ai.mul(bi)).abs(), Cut::point(ea * b_conc_max));
    lemma_add(Cut::point(a_ideal_max * eb), Cut::point(ea * b_conc_max));
    lemma_add_points(ea * b_conc_max, a_ideal_max * eb);
    limits_proofs::lemma_point_order(ea * b_conc_max + a_ideal_max * eb, etot);
}

pub(super) proof fn lemma_cut_recip_le(x: Cut, lo: real)
    requires
        x.wf(),
        lo > 0real,
        !x.below(lo),
    ensures
        x.above(0real),
        x.nonnegative(),
        x != Cut::point(0real),
        x.reciprocal().wf(),
        x.reciprocal().nonnegative(),
        x.mul(x.reciprocal()) == Cut::point(1real),
        x.reciprocal().mul(x) == Cut::point(1real),
        x.reciprocal().le(Cut::point(1real / lo)),
{
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(1real / lo);
    lemma_cut_in_range_iff(x, lo, lo);
    assert(Cut::point(lo).above(0real));
    assert(x.above(0real));
    assert(x != Cut::point(0real));
    assert(x.nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies x.above(q) by {};
    };
    lemma_reciprocal(x);
    lemma_inverse_order(x, lo);
    assert(!x.reciprocal().above(1real / lo));
    lemma_cut_in_range_iff(x.reciprocal(), 0real, 1real / lo);
    assert(x.reciprocal().nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies x.reciprocal().above(
            q,
        ) by {};
    };
    lemma_mul(x, x.reciprocal());
    reveal(Cut::mul);
    assert(x.mul(x.reciprocal()) == x.product(x.reciprocal()));
}

} // verus!
