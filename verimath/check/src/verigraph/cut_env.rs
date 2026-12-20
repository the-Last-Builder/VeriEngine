//! Completed-real (`Cut`) dual-scale error-envelope algebra for `VeriGraph`.
//!
//! Tracks sound ideal intervals, ideal magnitude bounds, concrete magnitude bounds,
//! and concrete-vs-ideal distance bounds across `+`, `-`, `*`, `/`, `neg`, `abs`,
//! `rsqrt`, repeated `Reduce(Sum)`, and per-kernel `Bounded` / `ExactBits` policies.
use super::rounding_err::*;
use super::witness::*;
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

proof fn lemma_cut_add_err(hc: Cut, hi: Cut, bc: Cut, bi: Cut, ea: real, eb: real, etot: real)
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

proof fn lemma_cut_sub_err(hc: Cut, hi: Cut, bc: Cut, bi: Cut, ea: real, eb: real, etot: real)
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

proof fn lemma_mul_distrib(a: Cut, b: Cut, c: Cut)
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

proof fn lemma_cut_mul_err(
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

proof fn lemma_cut_recip_le(x: Cut, lo: real)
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

proof fn lemma_pos_cube2(s: real) -> (d_lo: real)
    requires
        s > 0real,
    ensures
        d_lo == (s * s) * (2real * s),
        d_lo == 2real * s * s * s,
        d_lo > 0real,
{
    let d_lo = 2real * s * s * s;
    assert((s * s) * (2real * s) == 2real * s * s * s && 2real * s * s * s > 0real)
        by (nonlinear_arith)
        requires
            s > 0real,
    ;
    d_lo
}

proof fn lemma_cut_div_err(
    ac: Cut,
    ai: Cut,
    bc: Cut,
    bi: Cut,
    ea: real,
    eb: real,
    bc_lo: real,
    bi_lo: real,
    ai_max: real,
    etot: real,
)
    requires
        ac.wf(),
        ai.wf(),
        bc.wf(),
        bi.wf(),
        ea >= 0real,
        eb >= 0real,
        bc_lo > 0real,
        bi_lo > 0real,
        ai_max >= 0real,
        ac.sub(ai).abs().le(Cut::point(ea)),
        bc.sub(bi).abs().le(Cut::point(eb)),
        !bc.below(bc_lo),
        !bi.below(bi_lo),
        ai.abs().le(Cut::point(ai_max)),
        ea * (1real / bc_lo) + ai_max * (eb * (1real / bc_lo) * (1real / bi_lo)) <= etot,
    ensures
        bc != Cut::point(0real),
        bi != Cut::point(0real),
        ac.div(bc).wf(),
        ai.div(bi).wf(),
        ac.div(bc).sub(ai.div(bi)).abs().le(Cut::point(etot)),
{
    lemma_cut_recip_le(bc, bc_lo);
    lemma_cut_recip_le(bi, bi_lo);
    let rbc = bc.reciprocal();
    let rbi = bi.reciprocal();
    // `rbc - rbi == (bi - bc) * (rbc * rbi)`
    lemma_sub(bi, bc);
    lemma_sub(bc, bi);
    lemma_sub(rbc, rbi);
    lemma_neg(bc);
    lemma_neg(bi);
    lemma_neg(rbi);
    lemma_mul(rbc, rbi);
    lemma_mul(bi.sub(bc), rbc.mul(rbi));
    lemma_mul_distrib(bi, bc.neg(), rbc.mul(rbi));
    // `bi * (rbc * rbi) == rbc`
    cut_proofs::lemma_point(0real);
    assert(bc.nonnegative() && bi.nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies bc.above(q)
            && bi.above(q) by {};
    };
    reveal(Cut::mul);
    lemma_mul(rbc, rbi);
    lemma_mul(bi, rbi);
    lemma_mul_assoc(bi, rbi, rbc);
    lemma_mul_one(rbc);
    assert(bi.mul(rbi) == bi.product(rbi));
    assert(bi.mul(rbi) == Cut::point(1real));
    assert(bi.mul(rbc.mul(rbi)) == bi.mul(rbi.mul(rbc)));
    assert(bi.mul(rbi.mul(rbc)) == (bi.mul(rbi)).mul(rbc));
    assert(bi.mul(rbc.mul(rbi)) == rbc);
    // `(-bc) * (rbc * rbi) == -rbi`
    lemma_mul(bc, rbc);
    lemma_mul(bc, rbc.mul(rbi));
    lemma_mul_neg(bc, rbc.mul(rbi));
    lemma_mul_assoc(bc, rbc, rbi);
    lemma_mul_one(rbi);
    assert(bc.mul(rbc) == bc.product(rbc));
    assert(bc.mul(rbc) == Cut::point(1real));
    assert(bc.mul(rbc.mul(rbi)) == (bc.mul(rbc)).mul(rbi));
    assert(bc.neg().mul(rbc.mul(rbi)) == rbi.neg());
    assert(rbc.sub(rbi) == bi.sub(bc).mul(rbc.mul(rbi)));
    // Bound `|rbc - rbi| <= eb * (1 / bc_lo) * (1 / bi_lo)`.
    lemma_neg_add(bc, bi.neg());
    lemma_add(bc.neg(), bi);
    assert(bi.sub(bc) == bc.sub(bi).neg());
    lemma_abs(bc.sub(bi));
    assert(bi.sub(bc).abs() == bc.sub(bi).abs());
    lemma_cut_abs_mul(bi.sub(bc), rbc.mul(rbi));
    lemma_cut_abs_mul(rbc, rbi);
    assert(rbc.abs() == rbc && rbi.abs() == rbi);
    let inv_bc = 1real / bc_lo;
    let inv_bi = 1real / bi_lo;
    assert(inv_bc > 0real && inv_bi > 0real) by (nonlinear_arith)
        requires
            bc_lo > 0real,
            bi_lo > 0real,
            inv_bc == 1real / bc_lo,
            inv_bi == 1real / bi_lo,
    ;
    cut_proofs::lemma_point(eb);
    cut_proofs::lemma_point(inv_bc);
    cut_proofs::lemma_point(inv_bi);
    cut_proofs::lemma_point(inv_bc * inv_bi);
    lemma_mul_order(rbc, Cut::point(inv_bc), rbi);
    lemma_mul_order(rbi, Cut::point(inv_bi), Cut::point(inv_bc));
    lemma_mul(rbi, Cut::point(inv_bc));
    lemma_mul(Cut::point(inv_bi), Cut::point(inv_bc));
    lemma_mul_points(inv_bc, inv_bi);
    assert(rbc.mul(rbi).le(Cut::point(inv_bc * inv_bi)));
    lemma_mul_order(bi.sub(bc).abs(), Cut::point(eb), rbc.mul(rbi));
    lemma_mul_order(rbc.mul(rbi), Cut::point(inv_bc * inv_bi), Cut::point(eb));
    lemma_mul(rbc.mul(rbi), Cut::point(eb));
    lemma_mul(Cut::point(inv_bc * inv_bi), Cut::point(eb));
    lemma_mul_points(eb, inv_bc * inv_bi);
    assert(rbc.sub(rbi).abs().le(Cut::point(eb * (inv_bc * inv_bi))));
    assert(eb * (inv_bc * inv_bi) == eb * inv_bc * inv_bi) by (nonlinear_arith);
    // `ac / bc == ac * rbc` and `ai / bi == ai * rbi`
    reveal(Cut::div);
    assert(bc.nonnegative() && bi.nonnegative()) by {
        cut_proofs::lemma_point(0real);
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies bc.above(q)
            && bi.above(q) by {};
    };
    assert(bc.abs() == bc && bi.abs() == bi);
    assert(ac.div(bc) == ac.mul(rbc));
    assert(ai.div(bi) == ai.mul(rbi));
    lemma_div(ac, bc);
    lemma_div(ai, bi);
    assert(eb * inv_bc * inv_bi >= 0real) by (nonlinear_arith)
        requires
            eb >= 0real,
            inv_bc > 0real,
            inv_bi > 0real,
    ;
    lemma_cut_mul_err(ac, ai, rbc, rbi, ea, eb * inv_bc * inv_bi, inv_bc, ai_max, etot);
}

proof fn lemma_cut_rsqrt_denom(a: Cut, b: Cut, s_lo: real)
    requires
        a.wf(),
        b.wf(),
        a.nonnegative(),
        b.nonnegative(),
        s_lo > 0real,
        Cut::point(s_lo).le(a),
        Cut::point(s_lo).le(b),
    ensures
        ({
            let d = a.mul(b).mul(a.add(b));
            let d_lo = 2real * s_lo * s_lo * s_lo;
            &&& d.wf()
            &&& d.above(0real)
            &&& d.nonnegative()
            &&& d != Cut::point(0real)
            &&& d_lo > 0real
            &&& d.reciprocal().wf()
            &&& d.reciprocal().nonnegative()
            &&& d.mul(d.reciprocal()) == Cut::point(1real)
            &&& d.reciprocal().le(Cut::point(1real / d_lo))
        }),
{
    let sq = s_lo * s_lo;
    cut_proofs::lemma_point(s_lo);
    cut_proofs::lemma_point(sq);
    cut_proofs::lemma_point(2real * s_lo);
    lemma_add(a, b);
    lemma_mul(a, b);
    let ab = a.mul(b);
    let apb = a.add(b);
    lemma_mul(ab, apb);
    let d = ab.mul(apb);
    lemma_add_order(Cut::point(s_lo), a, Cut::point(s_lo));
    lemma_add_order(Cut::point(s_lo), b, a);
    lemma_add(Cut::point(s_lo), a);
    lemma_add(b, a);
    lemma_add_points(s_lo, s_lo);
    assert(Cut::point(2real * s_lo).le(apb));
    lemma_mul_order(Cut::point(s_lo), a, Cut::point(s_lo));
    lemma_mul_order(Cut::point(s_lo), b, a);
    lemma_mul(Cut::point(s_lo), a);
    lemma_mul(b, a);
    lemma_mul_points(s_lo, s_lo);
    assert(Cut::point(sq).le(ab));
    assert(Cut::point(2real * s_lo).nonnegative() && ab.nonnegative());
    lemma_mul_order(Cut::point(sq), ab, Cut::point(2real * s_lo));
    lemma_mul_order(Cut::point(2real * s_lo), apb, ab);
    lemma_mul(Cut::point(2real * s_lo), ab);
    lemma_mul(apb, ab);
    lemma_mul_points(sq, 2real * s_lo);
    let d_lo = lemma_pos_cube2(s_lo);
    assert(Cut::point(d_lo).le(d));
    lemma_cut_in_range_iff(d, d_lo, d_lo);
    lemma_cut_recip_le(d, d_lo);
}

proof fn lemma_cut_rsqrt_identity(a: Cut, b: Cut, uc: Cut, ui: Cut)
    requires
        a.wf(),
        b.wf(),
        uc.wf(),
        ui.wf(),
        a.above(0real),
        b.above(0real),
        a.nonnegative(),
        b.nonnegative(),
        a.product(a) == uc,
        b.product(b) == ui,
        a.mul(b).mul(a.add(b)).wf(),
        a.mul(b).mul(a.add(b)).above(0real),
        a.mul(b).mul(a.add(b)).mul(a.mul(b).mul(a.add(b)).reciprocal()) == Cut::point(1real),
        a.mul(b).mul(a.add(b)).reciprocal().wf(),
    ensures
        a.reciprocal().sub(b.reciprocal()) == ui.sub(uc).mul(a.mul(b).mul(a.add(b)).reciprocal()),
{
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(1real);
    lemma_reciprocal(a);
    lemma_reciprocal(b);
    let ra = a.reciprocal();
    let rb = b.reciprocal();
    lemma_add(a, b);
    lemma_mul(a, b);
    let ab = a.mul(b);
    let apb = a.add(b);
    let d = ab.mul(apb);
    let rd = d.reciprocal();
    lemma_sub(ra, rb);
    lemma_sub(b, a);
    lemma_sub(ui, uc);
    lemma_neg(a);
    lemma_neg(rb);
    lemma_neg(uc);
    reveal(Cut::mul);
    assert(ra.nonnegative() && rb.nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies ra.above(q)
            && rb.above(q) by {};
    };
    lemma_mul_distrib(ra, rb.neg(), ab);
    lemma_mul_assoc(ra, a, b);
    lemma_mul(ra, a);
    lemma_mul_one(b);
    assert(ra.mul(a) == a.product(ra));
    assert(ra.mul(a) == Cut::point(1real));
    assert(ra.mul(ab) == b);
    lemma_mul_neg(rb, ab);
    lemma_mul(rb, b);
    lemma_mul(a, b);
    lemma_mul_assoc(rb, b, a);
    lemma_mul_one(a);
    assert(rb.mul(ab) == rb.mul(b.mul(a)));
    assert(rb.mul(b.mul(a)) == (rb.mul(b)).mul(a));
    assert(rb.mul(b) == b.product(rb));
    assert(rb.mul(b) == Cut::point(1real));
    assert(rb.neg().mul(ab) == a.neg());
    assert(ra.sub(rb).mul(ab) == b.sub(a));
    lemma_mul(a, a);
    lemma_mul(b, b);
    assert(a.mul(a) == uc && b.mul(b) == ui);
    lemma_mul_distrib(b, a.neg(), apb);
    lemma_mul_distrib(a, b, b);
    lemma_mul(b, apb);
    lemma_mul(a.neg(), apb);
    lemma_mul_distrib(a, b, a.neg());
    lemma_mul(a, b);
    lemma_mul(b, a);
    lemma_mul(a.neg(), b);
    lemma_mul(a.neg(), a);
    lemma_mul_neg(a, a);
    lemma_mul_neg(a, b);
    lemma_neg(a.mul(a));
    lemma_neg(a.mul(b));
    assert(b.mul(apb) == b.mul(a).add(b.mul(b)));
    assert(a.neg().mul(apb) == a.mul(a).neg().add(a.mul(b).neg()));
    lemma_add(b.mul(a), b.mul(b));
    lemma_add(a.mul(a).neg(), a.mul(b).neg());
    assert(b.mul(apb) == b.mul(b).add(b.mul(a)));
    assert(a.neg().mul(apb) == a.mul(b).neg().add(a.mul(a).neg()));
    lemma_add_assoc(b.mul(b), b.mul(a), a.mul(b).neg().add(a.mul(a).neg()));
    lemma_add_assoc(b.mul(a), a.mul(b).neg(), a.mul(a).neg());
    lemma_add(b.mul(a), a.mul(b).neg());
    lemma_add(Cut::point(0real), a.mul(a).neg());
    lemma_add_zero(a.mul(a).neg());
    assert(b.mul(a).add(a.mul(b).neg()) == Cut::point(0real));
    assert(b.sub(a).mul(apb) == ui.sub(uc));
    lemma_mul_assoc(ra.sub(rb), ab, apb);
    assert(ra.sub(rb).mul(d) == ui.sub(uc));
    lemma_mul_assoc(ra.sub(rb), d, rd);
    lemma_mul_one(ra.sub(rb));
}

/// Elementary algebraic Lipschitz proof for `1 / sqrt(u)`:
/// `1/a - 1/b = (b^2 - a^2) / (a * b * (a + b))`, so for `a, b >= s_lo > 0`,
/// `|1/sqrt(uc) - 1/sqrt(ui)| <= |uc - ui| / (2 * s_lo^3)`.
proof fn lemma_cut_rsqrt_err(uc: Cut, ui: Cut, eu: real, s_lo: real, etot: real)
    requires
        uc.wf(),
        ui.wf(),
        eu >= 0real,
        s_lo > 0real,
        !uc.below(s_lo * s_lo),
        !ui.below(s_lo * s_lo),
        uc.sub(ui).abs().le(Cut::point(eu)),
        eu / (2real * s_lo * s_lo * s_lo) <= etot,
    ensures
        uc.above(0real),
        ui.above(0real),
        uc.sqrt().wf(),
        ui.sqrt().wf(),
        uc.sqrt() != Cut::point(0real),
        ui.sqrt() != Cut::point(0real),
        Cut::point(1real).div(uc.sqrt()).wf(),
        Cut::point(1real).div(ui.sqrt()).wf(),
        Cut::point(1real).div(uc.sqrt()).sub(Cut::point(1real).div(ui.sqrt())).abs().le(
            Cut::point(etot),
        ),
{
    let sq = s_lo * s_lo;
    assert(sq > 0real) by (nonlinear_arith)
        requires
            s_lo > 0real,
            sq == s_lo * s_lo,
    ;
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(1real);
    cut_proofs::lemma_point(s_lo);
    cut_proofs::lemma_point(sq);
    lemma_cut_in_range_iff(uc, sq, sq);
    lemma_cut_in_range_iff(ui, sq, sq);
    assert(Cut::point(sq).above(0real));
    assert(uc.above(0real) && ui.above(0real));
    assert(uc.nonnegative() && ui.nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies uc.above(q)
            && ui.above(q) by {};
    };
    lemma_sqrt(uc);
    lemma_sqrt(ui);
    let a = uc.sqrt();
    let b = ui.sqrt();
    assert(!a.below(s_lo)) by {
        if a.below(s_lo) {
            let r = choose|r: real| r < s_lo && !a.above(r);
            if r < 0real {
                assert(Cut::point(0real).above(r));
                assert(a.above(r));
            } else {
                lemma_square_order(a, r);
                assert(!uc.above(r * r));
                assert(r * r < s_lo * s_lo) by (nonlinear_arith)
                    requires
                        0real <= r < s_lo,
                ;
                assert(uc.below(s_lo * s_lo));
            }
        }
    };
    assert(!b.below(s_lo)) by {
        if b.below(s_lo) {
            let r = choose|r: real| r < s_lo && !b.above(r);
            if r < 0real {
                assert(Cut::point(0real).above(r));
                assert(b.above(r));
            } else {
                lemma_square_order(b, r);
                assert(!ui.above(r * r));
                assert(r * r < s_lo * s_lo) by (nonlinear_arith)
                    requires
                        0real <= r < s_lo,
                ;
                assert(ui.below(s_lo * s_lo));
            }
        }
    };
    lemma_cut_in_range_iff(a, s_lo, s_lo);
    lemma_cut_in_range_iff(b, s_lo, s_lo);
    assert(Cut::point(s_lo).above(0real));
    assert(a.above(0real) && b.above(0real));
    assert(a != Cut::point(0real) && b != Cut::point(0real));
    lemma_div(Cut::point(1real), a);
    lemma_div(Cut::point(1real), b);
    lemma_reciprocal(a);
    lemma_reciprocal(b);
    reveal(Cut::div);
    assert(a.abs() == a && b.abs() == b);
    let ra = a.reciprocal();
    let rb = b.reciprocal();
    lemma_mul_one(ra);
    lemma_mul_one(rb);
    assert(Cut::point(1real).div(a) == ra && Cut::point(1real).div(b) == rb);

    lemma_cut_rsqrt_denom(a, b, s_lo);
    lemma_cut_rsqrt_identity(a, b, uc, ui);
    let d = a.mul(b).mul(a.add(b));
    let rd = d.reciprocal();
    let d_lo = 2real * s_lo * s_lo * s_lo;
    lemma_sub(ui, uc);
    lemma_sub(uc, ui);
    lemma_neg(uc);
    lemma_neg(ui);
    lemma_neg_add(uc, ui.neg());
    lemma_add(uc.neg(), ui);
    assert(ui.sub(uc) == uc.sub(ui).neg());
    lemma_abs(uc.sub(ui));
    assert(ui.sub(uc).abs() == uc.sub(ui).abs());
    lemma_cut_abs_mul(ui.sub(uc), rd);
    assert(rd.abs() == rd);
    let inv_d = 1real / d_lo;
    assert(inv_d > 0real && eu * inv_d == eu / d_lo) by (nonlinear_arith)
        requires
            d_lo > 0real,
            inv_d == 1real / d_lo,
    ;
    cut_proofs::lemma_point(eu);
    cut_proofs::lemma_point(inv_d);
    cut_proofs::lemma_point(etot);
    lemma_mul_order(ui.sub(uc).abs(), Cut::point(eu), rd);
    lemma_mul_order(rd, Cut::point(inv_d), Cut::point(eu));
    lemma_mul(rd, Cut::point(eu));
    lemma_mul(Cut::point(inv_d), Cut::point(eu));
    lemma_mul_points(eu, inv_d);
    limits_proofs::lemma_point_order(eu * inv_d, etot);
}

// ============================================================================
// Executable Abstract Real Constructors & Transfer Functions
// ============================================================================
pub(crate) fn abs_real_point(d: CoreDy) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> abs_real_sound(
            out->Some_0,
            Value::Real(exact(real_dy(d))),
            Value::Real(exact(real_dy(d))),
        ),
{
    let mag = dy_range_abs_max(d, d)?;
    let z = core_dy_zero();
    let env = make_flat_env(d, d, mag, z);
    proof {
        let x = real_dy(d);
        cut_proofs::lemma_point(x);
        cut_proofs::lemma_point(abs(x));
        lemma_abs_point(x);
        limits_proofs::lemma_point_order(abs(x), abs(x));
        limits_proofs::lemma_endpoints(Cut::point(x), x);
        lemma_dy_nonneg_real(mag);
        lemma_rat_le_real(rat_abs(dy_to_rat(d)), dy_to_rat(mag));
        assert(abs(x) <= real_dy(mag)) by {
            reveal(rat_abs);
            let r = dy_to_rat(d);
            number_proofs::lemma_rat_defs(r, r);
            assert(abs((r.num as real) / (r.den as real)) == (rat_abs(r).num as real) / (rat_abs(
                r,
            ).den as real)) by (nonlinear_arith)
                requires
                    r.den > 0,
                    rat_abs(r).den == r.den,
                    rat_abs(r).num == if r.num >= 0 {
                        r.num
                    } else {
                        -r.num
                    },
            ;
        };
        cut_proofs::lemma_point(real_dy(mag));
        limits_proofs::lemma_point_order(abs(x), real_dy(mag));
        lemma_cut_in_range_iff(Cut::point(abs(x)), 0real, real_dy(mag));
        lemma_cut_self_sub_zero(Cut::point(x));
        lemma_dy_zero_real();
        lemma_flat_env_sound(env, Cut::point(x), Cut::point(x), Cut::point(abs(x)));
    }
    Some(AbsReal { env, conc_mag_hi: mag, exact_zero_err: true })
}

pub(crate) proof fn lemma_abs_max_ge_bounds(lo: CoreDy, hi: CoreDy, m: CoreDy)
    requires
        rat_eq(dy_to_rat(m), rat_max(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi)))),
    ensures
        real_dy(m) >= 0real,
        -real_dy(m) <= real_dy(lo),
        real_dy(hi) <= real_dy(m),
        abs(real_dy(lo)) <= real_dy(m),
        abs(real_dy(hi)) <= real_dy(m),
{
    let rl = dy_to_rat(lo);
    let rh = dy_to_rat(hi);
    let rm = dy_to_rat(m);
    lemma_rat_abs_props(rl, rh);
    lemma_rat_order_props(rat_abs(rl), rat_abs(rh));
    lemma_rat_eq_le_congr(rat_abs(rl), rat_abs(rl), rat_max(rat_abs(rl), rat_abs(rh)), rm);
    lemma_rat_eq_le_congr(rat_abs(rh), rat_abs(rh), rat_max(rat_abs(rl), rat_abs(rh)), rm);
    lemma_rat_le_real(rat_abs(rl), rm);
    lemma_rat_le_real(rat_abs(rh), rm);
    number_proofs::lemma_rat_defs(rl, rh);
    reveal(rat_abs);
    assert(abs((rl.num as real) / (rl.den as real)) == (rat_abs(rl).num as real) / (rat_abs(
        rl,
    ).den as real)) by (nonlinear_arith)
        requires
            rl.den > 0,
            rat_abs(rl).den == rl.den,
            rat_abs(rl).num == if rl.num >= 0 {
                rl.num
            } else {
                -rl.num
            },
    ;
    assert(abs((rh.num as real) / (rh.den as real)) == (rat_abs(rh).num as real) / (rat_abs(
        rh,
    ).den as real)) by (nonlinear_arith)
        requires
            rh.den > 0,
            rat_abs(rh).den == rh.den,
            rat_abs(rh).num == if rh.num >= 0 {
                rh.num
            } else {
                -rh.num
            },
    ;
}

pub(crate) fn abs_real_add(a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Add, vc1, vc2),
                eval_binary(BinaryOp::Add, vi1, vi2),
            ),
{
    let lo = dy_add_down(a.env.ideal_lo, b.env.ideal_lo)?;
    let hi = dy_add_up(a.env.ideal_hi, b.env.ideal_hi)?;
    let mag_hi = dy_add_up(a.env.mag_hi, b.env.mag_hi)?;
    let conc_mag_hi = dy_add_up(a.conc_mag_hi, b.conc_mag_hi)?;
    let exact_zero_err = a.exact_zero_err && b.exact_zero_err;
    let err = if exact_zero_err {
        core_dy_zero()
    } else {
        dy_add_up(a.env.max_abs_err, b.env.max_abs_err)?
    };
    let env = make_flat_env(lo, hi, mag_hi, err);
    proof {
        lemma_rat_add_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo));
        lemma_rat_add_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi));
        lemma_rat_add_real(dy_to_rat(a.env.mag_hi), dy_to_rat(b.env.mag_hi));
        lemma_rat_add_real(dy_to_rat(a.conc_mag_hi), dy_to_rat(b.conc_mag_hi));
        lemma_rat_le_real(
            dy_to_rat(lo),
            rat_add(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_real(
            rat_add(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(hi),
        );
        lemma_rat_le_real(
            rat_add(dy_to_rat(a.env.mag_hi), dy_to_rat(b.env.mag_hi)),
            dy_to_rat(mag_hi),
        );
        lemma_rat_le_real(
            rat_add(dy_to_rat(a.conc_mag_hi), dy_to_rat(b.conc_mag_hi)),
            dy_to_rat(conc_mag_hi),
        );
        if !exact_zero_err {
            lemma_rat_add_real(dy_to_rat(a.env.max_abs_err), dy_to_rat(b.env.max_abs_err));
            lemma_rat_le_real(
                rat_add(dy_to_rat(a.env.max_abs_err), dy_to_rat(b.env.max_abs_err)),
                dy_to_rat(err),
            );
        } else {
            lemma_dy_zero_real();
        }
        assert forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) implies abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err },
            eval_binary(BinaryOp::Add, vc1, vc2),
            eval_binary(BinaryOp::Add, vi1, vi2),
        ) by {
            let qc1 = Quantity::read(vc1)->Some_0;
            let qi1 = Quantity::read(vi1)->Some_0;
            let qc2 = Quantity::read(vc2)->Some_0;
            let qi2 = Quantity::read(vi2)->Some_0;
            agreement::lemma_binary(BinaryOp::Add, vc1, vc2);
            agreement::lemma_binary(BinaryOp::Add, vi1, vi2);
            let qc = Quantity { x: qc1.x.add(qc2.x), mag: qc1.mag.add(qc2.mag) };
            let qi = Quantity { x: qi1.x.add(qi2.x), mag: qi1.mag.add(qi2.mag) };
            lemma_add(qc1.x, qc2.x);
            lemma_add(qc1.mag, qc2.mag);
            lemma_add(qi1.x, qi2.x);
            lemma_add(qi1.mag, qi2.mag);
            lemma_abs(qc1.x);
            lemma_abs(qc2.x);
            lemma_abs(qi1.x);
            lemma_abs(qi2.x);
            lemma_cut_abs_triangle(qc1.x, qc2.x);
            lemma_cut_abs_triangle(qi1.x, qi2.x);
            lemma_add_order(qc1.x.abs(), qc1.mag, qc2.x.abs());
            lemma_add_order(qc2.x.abs(), qc2.mag, qc1.mag);
            lemma_add(qc2.x.abs(), qc1.mag);
            lemma_add(qc2.mag, qc1.mag);
            lemma_add_order(qi1.x.abs(), qi1.mag, qi2.x.abs());
            lemma_add_order(qi2.x.abs(), qi2.mag, qi1.mag);
            lemma_add(qi2.x.abs(), qi1.mag);
            lemma_add(qi2.mag, qi1.mag);
            quantity_proofs::lemma_value(qc);
            quantity_proofs::lemma_value(qi);
            // Ideal range `[lo, hi]`
            lemma_cut_in_range_iff(qi1.x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
            lemma_cut_in_range_iff(qi2.x, real_dy(b.env.ideal_lo), real_dy(b.env.ideal_hi));
            cut_proofs::lemma_point(real_dy(a.env.ideal_lo));
            cut_proofs::lemma_point(real_dy(b.env.ideal_lo));
            cut_proofs::lemma_point(real_dy(a.env.ideal_hi));
            cut_proofs::lemma_point(real_dy(b.env.ideal_hi));
            cut_proofs::lemma_point(real_dy(lo));
            cut_proofs::lemma_point(real_dy(hi));
            lemma_add_order(
                Cut::point(real_dy(a.env.ideal_lo)),
                qi1.x,
                Cut::point(real_dy(b.env.ideal_lo)),
            );
            lemma_add_order(Cut::point(real_dy(b.env.ideal_lo)), qi2.x, qi1.x);
            lemma_add(Cut::point(real_dy(b.env.ideal_lo)), qi1.x);
            lemma_add(qi2.x, qi1.x);
            lemma_add_points(real_dy(a.env.ideal_lo), real_dy(b.env.ideal_lo));
            limits_proofs::lemma_point_order(
                real_dy(lo),
                real_dy(a.env.ideal_lo) + real_dy(b.env.ideal_lo),
            );
            lemma_add_order(qi1.x, Cut::point(real_dy(a.env.ideal_hi)), qi2.x);
            lemma_add_order(
                qi2.x,
                Cut::point(real_dy(b.env.ideal_hi)),
                Cut::point(real_dy(a.env.ideal_hi)),
            );
            lemma_add(qi2.x, Cut::point(real_dy(a.env.ideal_hi)));
            lemma_add(Cut::point(real_dy(b.env.ideal_hi)), Cut::point(real_dy(a.env.ideal_hi)));
            lemma_add_points(real_dy(a.env.ideal_hi), real_dy(b.env.ideal_hi));
            limits_proofs::lemma_point_order(
                real_dy(a.env.ideal_hi) + real_dy(b.env.ideal_hi),
                real_dy(hi),
            );
            lemma_cut_in_range_iff(qi.x, real_dy(lo), real_dy(hi));
            // Ideal mag_hi and conc_mag_hi
            lemma_cut_in_range_iff(qi1.mag, 0real, real_dy(a.env.mag_hi));
            lemma_cut_in_range_iff(qi2.mag, 0real, real_dy(b.env.mag_hi));
            cut_proofs::lemma_point(real_dy(a.env.mag_hi));
            cut_proofs::lemma_point(real_dy(b.env.mag_hi));
            cut_proofs::lemma_point(real_dy(mag_hi));
            lemma_add_order(qi1.mag, Cut::point(real_dy(a.env.mag_hi)), qi2.mag);
            lemma_add_order(
                qi2.mag,
                Cut::point(real_dy(b.env.mag_hi)),
                Cut::point(real_dy(a.env.mag_hi)),
            );
            lemma_add(qi2.mag, Cut::point(real_dy(a.env.mag_hi)));
            lemma_add(Cut::point(real_dy(b.env.mag_hi)), Cut::point(real_dy(a.env.mag_hi)));
            lemma_add_points(real_dy(a.env.mag_hi), real_dy(b.env.mag_hi));
            limits_proofs::lemma_point_order(
                real_dy(a.env.mag_hi) + real_dy(b.env.mag_hi),
                real_dy(mag_hi),
            );
            lemma_cut_in_range_iff(qi.mag, 0real, real_dy(mag_hi));
            cut_proofs::lemma_point(real_dy(a.conc_mag_hi));
            cut_proofs::lemma_point(real_dy(b.conc_mag_hi));
            cut_proofs::lemma_point(real_dy(conc_mag_hi));
            lemma_add_order(qc1.mag, Cut::point(real_dy(a.conc_mag_hi)), qc2.mag);
            lemma_add_order(
                qc2.mag,
                Cut::point(real_dy(b.conc_mag_hi)),
                Cut::point(real_dy(a.conc_mag_hi)),
            );
            lemma_add(qc2.mag, Cut::point(real_dy(a.conc_mag_hi)));
            lemma_add(Cut::point(real_dy(b.conc_mag_hi)), Cut::point(real_dy(a.conc_mag_hi)));
            lemma_add_points(real_dy(a.conc_mag_hi), real_dy(b.conc_mag_hi));
            limits_proofs::lemma_point_order(
                real_dy(a.conc_mag_hi) + real_dy(b.conc_mag_hi),
                real_dy(conc_mag_hi),
            );
            if exact_zero_err {
                lemma_cut_self_sub_zero(qi.x);
            } else {
                lemma_cut_add_err(
                    qc1.x,
                    qi1.x,
                    qc2.x,
                    qi2.x,
                    real_dy(a.env.max_abs_err),
                    real_dy(b.env.max_abs_err),
                    real_dy(err),
                );
            }
            lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
        };
    }
    Some(AbsReal { env, conc_mag_hi, exact_zero_err })
}

pub(crate) fn abs_real_neg(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Neg, vc),
                eval_unary(UnaryOp::Neg, vi),
            ),
{
    let z = core_dy_zero();
    let lo = dy_sub_down(z, a.env.ideal_hi)?;
    let hi = dy_sub_up(z, a.env.ideal_lo)?;
    let env = make_flat_env(lo, hi, a.env.mag_hi, a.env.max_abs_err);
    proof {
        lemma_dy_zero_real();
        lemma_rat_sub_real(dy_to_rat(z), dy_to_rat(a.env.ideal_hi));
        lemma_rat_sub_real(dy_to_rat(z), dy_to_rat(a.env.ideal_lo));
        lemma_rat_le_real(dy_to_rat(lo), rat_sub(dy_to_rat(z), dy_to_rat(a.env.ideal_hi)));
        lemma_rat_le_real(rat_sub(dy_to_rat(z), dy_to_rat(a.env.ideal_lo)), dy_to_rat(hi));
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            AbsReal { env, conc_mag_hi: a.conc_mag_hi, exact_zero_err: a.exact_zero_err },
            eval_unary(UnaryOp::Neg, vc),
            eval_unary(UnaryOp::Neg, vi),
        ) by {
            lemma_eval_unary_neg_q(vc);
            lemma_eval_unary_neg_q(vi);
            let qc0 = Quantity::read(vc)->Some_0;
            let qi0 = Quantity::read(vi)->Some_0;
            let qc = Quantity { x: qc0.x.neg(), mag: qc0.mag };
            let qi = Quantity { x: qi0.x.neg(), mag: qi0.mag };
            lemma_neg(qc0.x);
            lemma_neg(qi0.x);
            lemma_abs(qc0.x);
            lemma_abs(qi0.x);
            // Range `[-ideal_hi, -ideal_lo]`
            lemma_cut_in_range_iff(qi0.x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
            cut_proofs::lemma_point(real_dy(a.env.ideal_lo));
            cut_proofs::lemma_point(real_dy(a.env.ideal_hi));
            cut_proofs::lemma_point(-real_dy(a.env.ideal_hi));
            cut_proofs::lemma_point(-real_dy(a.env.ideal_lo));
            cut_proofs::lemma_point(real_dy(lo));
            cut_proofs::lemma_point(real_dy(hi));
            lemma_add_points(real_dy(a.env.ideal_lo), 0real);
            lemma_add_points(real_dy(a.env.ideal_hi), 0real);
            lemma_cut_neg_le(Cut::point(real_dy(a.env.ideal_lo)), qi0.x);
            lemma_cut_neg_le(qi0.x, Cut::point(real_dy(a.env.ideal_hi)));
            limits_proofs::lemma_point_order(real_dy(lo), -real_dy(a.env.ideal_hi));
            limits_proofs::lemma_point_order(-real_dy(a.env.ideal_lo), real_dy(hi));
            lemma_cut_in_range_iff(qi.x, real_dy(lo), real_dy(hi));
            // Error `|-qc0.x - (-qi0.x)| == |-(qc0.x - qi0.x)| == |qc0.x - qi0.x|`
            lemma_sub(qc0.x, qi0.x);
            lemma_neg_add(qc0.x, qi0.x.neg());
            assert(qc.x.sub(qi.x) == qc0.x.sub(qi0.x).neg());
            lemma_abs(qc0.x.sub(qi0.x));
            lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
        };
    }
    Some(AbsReal { env, conc_mag_hi: a.conc_mag_hi, exact_zero_err: a.exact_zero_err })
}

proof fn lemma_eval_unary_neg_q(v: Value)
    requires
        Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid(),
    ensures
        ({
            let q = Quantity::read(v)->Some_0;
            Quantity::read(eval_unary(UnaryOp::Neg, v)) == Some(
                Quantity { x: q.x.neg(), mag: q.mag },
            )
        }),
{
    let q = Quantity::read(v)->Some_0;
    match v {
        Value::Real(n) => {
            cut_proofs::lemma_point(n.x);
            cut_proofs::lemma_point(-n.x);
            lemma_add_points(n.x, 0real);
            assert(Cut::point(-n.x) == Cut::point(n.x).neg());
        },
        Value::Completed(q0) => {
            lemma_neg(q0.x);
            lemma_abs(q0.x);
            quantity_proofs::lemma_value(Quantity { x: q0.x.neg(), mag: q0.mag });
        },
        _ => {},
    }
}

pub(crate) fn abs_real_sub(a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Sub, vc1, vc2),
                eval_binary(BinaryOp::Sub, vi1, vi2),
            ),
{
    let nb = abs_real_neg(b)?;
    let out = abs_real_add(a, nb)?;
    proof {
        assert forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) implies abs_real_sound(
            out,
            eval_binary(BinaryOp::Sub, vc1, vc2),
            eval_binary(BinaryOp::Sub, vi1, vi2),
        ) by {
            let nvc2 = eval_unary(UnaryOp::Neg, vc2);
            let nvi2 = eval_unary(UnaryOp::Neg, vi2);
            lemma_eval_unary_neg_q(vc2);
            lemma_eval_unary_neg_q(vi2);
            agreement::lemma_binary(BinaryOp::Sub, vc1, vc2);
            agreement::lemma_binary(BinaryOp::Add, vc1, nvc2);
            agreement::lemma_binary(BinaryOp::Sub, vi1, vi2);
            agreement::lemma_binary(BinaryOp::Add, vi1, nvi2);
            assert(eval_binary(BinaryOp::Sub, vc1, vc2) == eval_binary(BinaryOp::Add, vc1, nvc2));
            assert(eval_binary(BinaryOp::Sub, vi1, vi2) == eval_binary(BinaryOp::Add, vi1, nvi2));
        };
    }
    Some(out)
}

pub(crate) fn abs_real_mul(a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Mul, vc1, vc2),
                eval_binary(BinaryOp::Mul, vi1, vi2),
            ),
{
    let p1_lo = dy_mul_down(a.env.ideal_lo, b.env.ideal_lo)?;
    let p2_lo = dy_mul_down(a.env.ideal_lo, b.env.ideal_hi)?;
    let p3_lo = dy_mul_down(a.env.ideal_hi, b.env.ideal_lo)?;
    let p4_lo = dy_mul_down(a.env.ideal_hi, b.env.ideal_hi)?;
    let lo12 = dy_min(p1_lo, p2_lo);
    let lo34 = dy_min(p3_lo, p4_lo);
    let lo = dy_min(lo12, lo34);
    let p1_hi = dy_mul_up(a.env.ideal_lo, b.env.ideal_lo)?;
    let p2_hi = dy_mul_up(a.env.ideal_lo, b.env.ideal_hi)?;
    let p3_hi = dy_mul_up(a.env.ideal_hi, b.env.ideal_lo)?;
    let p4_hi = dy_mul_up(a.env.ideal_hi, b.env.ideal_hi)?;
    let hi12 = dy_max(p1_hi, p2_hi);
    let hi34 = dy_max(p3_hi, p4_hi);
    let hi = dy_max(hi12, hi34);
    let mag_hi = dy_mul_up(a.env.mag_hi, b.env.mag_hi)?;
    let conc_mag_hi = dy_mul_up(a.conc_mag_hi, b.conc_mag_hi)?;
    let a_ideal_max = dy_range_abs_max(a.env.ideal_lo, a.env.ideal_hi)?;
    let b_ideal_max = dy_range_abs_max(b.env.ideal_lo, b.env.ideal_hi)?;
    let b_conc_max = dy_add_up(b_ideal_max, b.env.max_abs_err)?;
    let exact_zero_err = a.exact_zero_err && b.exact_zero_err;
    let (err, t1_v, t2_v) = if exact_zero_err {
        let z = core_dy_zero();
        (z, z, z)
    } else {
        let t1 = dy_mul_up(a.env.max_abs_err, b_conc_max)?;
        let t2 = dy_mul_up(a_ideal_max, b.env.max_abs_err)?;
        let s = dy_add_up(t1, t2)?;
        (s, t1, t2)
    };
    if a.env.max_abs_err.m < 0 || b.env.max_abs_err.m < 0 || a.env.mag_hi.m < 0 || b.env.mag_hi.m
        < 0 || a.conc_mag_hi.m < 0 || b.conc_mag_hi.m < 0 {
        return None;
    }
    let env = make_flat_env(lo, hi, mag_hi, err);
    proof {
        // Endpoint bounds for `lo <= a_i * b_j <= hi`.
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p1_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p1_lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p2_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p2_lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_hi)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p3_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p3_lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p4_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p4_lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi)),
        );
        lemma_rat_le_trans(dy_to_rat(p1_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo)),
            dy_to_rat(p1_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p2_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(p2_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p3_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_lo)),
            dy_to_rat(p3_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p4_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(p4_hi),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_hi));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_lo));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi));
        lemma_rat_le_real(
            dy_to_rat(lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_real(
            dy_to_rat(lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_hi)),
        );
        lemma_rat_le_real(
            dy_to_rat(lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_real(
            dy_to_rat(lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi)),
        );
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_lo)),
            dy_to_rat(hi),
        );
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(hi),
        );
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_lo)),
            dy_to_rat(hi),
        );
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(a.env.mag_hi), dy_to_rat(b.env.mag_hi));
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.mag_hi), dy_to_rat(b.env.mag_hi)),
            dy_to_rat(mag_hi),
        );
        lemma_rat_mul_real(dy_to_rat(a.conc_mag_hi), dy_to_rat(b.conc_mag_hi));
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.conc_mag_hi), dy_to_rat(b.conc_mag_hi)),
            dy_to_rat(conc_mag_hi),
        );
        lemma_abs_max_ge_bounds(a.env.ideal_lo, a.env.ideal_hi, a_ideal_max);
        lemma_abs_max_ge_bounds(b.env.ideal_lo, b.env.ideal_hi, b_ideal_max);
        lemma_rat_add_real(dy_to_rat(b_ideal_max), dy_to_rat(b.env.max_abs_err));
        lemma_rat_le_real(
            rat_add(dy_to_rat(b_ideal_max), dy_to_rat(b.env.max_abs_err)),
            dy_to_rat(b_conc_max),
        );
        lemma_dy_nonneg_real(a.env.max_abs_err);
        lemma_dy_nonneg_real(b.env.max_abs_err);
        lemma_dy_nonneg_real(a.env.mag_hi);
        lemma_dy_nonneg_real(b.env.mag_hi);
        lemma_dy_nonneg_real(a.conc_mag_hi);
        lemma_dy_nonneg_real(b.conc_mag_hi);
        lemma_dy_zero_real();
        if !exact_zero_err {
            lemma_rat_mul_real(dy_to_rat(a.env.max_abs_err), dy_to_rat(b_conc_max));
            lemma_rat_le_real(
                rat_mul(dy_to_rat(a.env.max_abs_err), dy_to_rat(b_conc_max)),
                dy_to_rat(t1_v),
            );
            lemma_rat_mul_real(dy_to_rat(a_ideal_max), dy_to_rat(b.env.max_abs_err));
            lemma_rat_le_real(
                rat_mul(dy_to_rat(a_ideal_max), dy_to_rat(b.env.max_abs_err)),
                dy_to_rat(t2_v),
            );
            lemma_rat_add_real(dy_to_rat(t1_v), dy_to_rat(t2_v));
            lemma_rat_le_real(rat_add(dy_to_rat(t1_v), dy_to_rat(t2_v)), dy_to_rat(err));
        }
        assert forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) implies abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err },
            eval_binary(BinaryOp::Mul, vc1, vc2),
            eval_binary(BinaryOp::Mul, vi1, vi2),
        ) by {
            lemma_abs_mul_pointwise(
                a,
                b,
                env,
                conc_mag_hi,
                exact_zero_err,
                a_ideal_max,
                b_ideal_max,
                b_conc_max,
                vc1,
                vi1,
                vc2,
                vi2,
            );
        };
    }
    Some(AbsReal { env, conc_mag_hi, exact_zero_err })
}

proof fn lemma_abs_mul_pointwise(
    a: AbsReal,
    b: AbsReal,
    env: CoreErrorEnvelope,
    conc_mag_hi: CoreDy,
    exact_zero_err: bool,
    a_ideal_max: CoreDy,
    b_ideal_max: CoreDy,
    b_conc_max: CoreDy,
    vc1: Value,
    vi1: Value,
    vc2: Value,
    vi2: Value,
)
    requires
        abs_real_sound(a, vc1, vi1),
        abs_real_sound(b, vc2, vi2),
        env.mag_lo == (CoreDy { m: 0, e: 0 }),
        env.exact_rel == (CoreDy { m: 0, e: 0 }),
        env.exact_abs == env.max_abs_err,
        env.mag_rel == (CoreDy { m: 0, e: 0 }),
        env.mag_abs == env.max_abs_err,
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_lo) * real_dy(b.env.ideal_lo),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_lo) * real_dy(b.env.ideal_hi),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_hi) * real_dy(b.env.ideal_lo),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_hi) * real_dy(b.env.ideal_hi),
        real_dy(a.env.ideal_lo) * real_dy(b.env.ideal_lo) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_lo) * real_dy(b.env.ideal_hi) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_hi) * real_dy(b.env.ideal_lo) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_hi) * real_dy(b.env.ideal_hi) <= real_dy(env.ideal_hi),
        real_dy(a.env.mag_hi) >= 0real && real_dy(b.env.mag_hi) >= 0real,
        real_dy(a.env.mag_hi) * real_dy(b.env.mag_hi) <= real_dy(env.mag_hi),
        real_dy(a.conc_mag_hi) >= 0real && real_dy(b.conc_mag_hi) >= 0real,
        real_dy(a.conc_mag_hi) * real_dy(b.conc_mag_hi) <= real_dy(conc_mag_hi),
        real_dy(a.env.max_abs_err) >= 0real && real_dy(b.env.max_abs_err) >= 0real,
        real_dy(a_ideal_max) >= 0real && -real_dy(a_ideal_max) <= real_dy(a.env.ideal_lo)
            && real_dy(a.env.ideal_hi) <= real_dy(a_ideal_max),
        real_dy(b_ideal_max) >= 0real && -real_dy(b_ideal_max) <= real_dy(b.env.ideal_lo)
            && real_dy(b.env.ideal_hi) <= real_dy(b_ideal_max),
        real_dy(b_ideal_max) + real_dy(b.env.max_abs_err) <= real_dy(b_conc_max),
        exact_zero_err ==> a.exact_zero_err && b.exact_zero_err && env.max_abs_err == (CoreDy {
            m: 0,
            e: 0,
        }),
        !exact_zero_err ==> real_dy(a.env.max_abs_err) * real_dy(b_conc_max) + real_dy(a_ideal_max)
            * real_dy(b.env.max_abs_err) <= real_dy(env.max_abs_err),
    ensures
        abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err },
            eval_binary(BinaryOp::Mul, vc1, vc2),
            eval_binary(BinaryOp::Mul, vi1, vi2),
        ),
{
    let qc1 = Quantity::read(vc1)->Some_0;
    let qi1 = Quantity::read(vi1)->Some_0;
    let qc2 = Quantity::read(vc2)->Some_0;
    let qi2 = Quantity::read(vi2)->Some_0;
    agreement::lemma_binary(BinaryOp::Mul, vc1, vc2);
    agreement::lemma_binary(BinaryOp::Mul, vi1, vi2);
    let qc = Quantity { x: qc1.x.mul(qc2.x), mag: qc1.mag.mul(qc2.mag) };
    let qi = Quantity { x: qi1.x.mul(qi2.x), mag: qi1.mag.mul(qi2.mag) };
    lemma_mul(qc1.x, qc2.x);
    lemma_mul(qc1.mag, qc2.mag);
    lemma_mul(qi1.x, qi2.x);
    lemma_mul(qi1.mag, qi2.mag);
    lemma_cut_abs_mul(qc1.x, qc2.x);
    lemma_cut_abs_mul(qi1.x, qi2.x);
    lemma_abs(qc1.x);
    lemma_abs(qc2.x);
    lemma_abs(qi1.x);
    lemma_abs(qi2.x);
    cut_proofs::lemma_point(0real);
    assert(qc1.mag.nonnegative() && qc2.mag.nonnegative() && qi1.mag.nonnegative()
        && qi2.mag.nonnegative());
    lemma_mul_order(qc1.x.abs(), qc1.mag, qc2.x.abs());
    lemma_mul_order(qc2.x.abs(), qc2.mag, qc1.mag);
    lemma_mul(qc2.x.abs(), qc1.mag);
    lemma_mul(qc2.mag, qc1.mag);
    lemma_mul_order(qi1.x.abs(), qi1.mag, qi2.x.abs());
    lemma_mul_order(qi2.x.abs(), qi2.mag, qi1.mag);
    lemma_mul(qi2.x.abs(), qi1.mag);
    lemma_mul(qi2.mag, qi1.mag);
    quantity_proofs::lemma_value(qc);
    quantity_proofs::lemma_value(qi);
    // Ideal range via `lemma_cut_mul_endpoints` (from witness, or inline call):
    super::witness::lemma_cut_mul_endpoints(
        qi1.x,
        qi2.x,
        real_dy(a.env.ideal_lo),
        real_dy(a.env.ideal_hi),
        real_dy(b.env.ideal_lo),
        real_dy(b.env.ideal_hi),
        real_dy(env.ideal_lo),
        real_dy(env.ideal_hi),
    );
    // Magnitude bounds
    lemma_cut_in_range_iff(qi1.mag, 0real, real_dy(a.env.mag_hi));
    lemma_cut_in_range_iff(qi2.mag, 0real, real_dy(b.env.mag_hi));
    cut_proofs::lemma_point(real_dy(a.env.mag_hi));
    cut_proofs::lemma_point(real_dy(b.env.mag_hi));
    cut_proofs::lemma_point(real_dy(env.mag_hi));
    lemma_mul_order(qi1.mag, Cut::point(real_dy(a.env.mag_hi)), qi2.mag);
    lemma_mul_order(qi2.mag, Cut::point(real_dy(b.env.mag_hi)), Cut::point(real_dy(a.env.mag_hi)));
    lemma_mul(qi2.mag, Cut::point(real_dy(a.env.mag_hi)));
    lemma_mul(Cut::point(real_dy(b.env.mag_hi)), Cut::point(real_dy(a.env.mag_hi)));
    lemma_mul_points(real_dy(a.env.mag_hi), real_dy(b.env.mag_hi));
    limits_proofs::lemma_point_order(
        real_dy(a.env.mag_hi) * real_dy(b.env.mag_hi),
        real_dy(env.mag_hi),
    );
    lemma_cut_in_range_iff(qi.mag, 0real, real_dy(env.mag_hi));

    cut_proofs::lemma_point(real_dy(a.conc_mag_hi));
    cut_proofs::lemma_point(real_dy(b.conc_mag_hi));
    cut_proofs::lemma_point(real_dy(conc_mag_hi));
    lemma_mul_order(qc1.mag, Cut::point(real_dy(a.conc_mag_hi)), qc2.mag);
    lemma_mul_order(
        qc2.mag,
        Cut::point(real_dy(b.conc_mag_hi)),
        Cut::point(real_dy(a.conc_mag_hi)),
    );
    lemma_mul(qc2.mag, Cut::point(real_dy(a.conc_mag_hi)));
    lemma_mul(Cut::point(real_dy(b.conc_mag_hi)), Cut::point(real_dy(a.conc_mag_hi)));
    lemma_mul_points(real_dy(a.conc_mag_hi), real_dy(b.conc_mag_hi));
    limits_proofs::lemma_point_order(
        real_dy(a.conc_mag_hi) * real_dy(b.conc_mag_hi),
        real_dy(conc_mag_hi),
    );

    if exact_zero_err {
        lemma_dy_zero_real();
        lemma_cut_self_sub_zero(qi.x);
    } else {
        lemma_cut_abs_le_from_bounds(
            qi1.x,
            real_dy(a.env.ideal_lo),
            real_dy(a.env.ideal_hi),
            real_dy(a_ideal_max),
        );
        lemma_cut_range_from_abs_err(
            qc2.x,
            qi2.x,
            real_dy(b.env.ideal_lo),
            real_dy(b.env.ideal_hi),
            real_dy(b.env.max_abs_err),
            -real_dy(b_conc_max),
            real_dy(b_conc_max),
        );
        lemma_cut_abs_le_from_bounds(
            qc2.x,
            -real_dy(b_conc_max),
            real_dy(b_conc_max),
            real_dy(b_conc_max),
        );
        lemma_cut_mul_err(
            qc1.x,
            qi1.x,
            qc2.x,
            qi2.x,
            real_dy(a.env.max_abs_err),
            real_dy(b.env.max_abs_err),
            real_dy(b_conc_max),
            real_dy(a_ideal_max),
            real_dy(env.max_abs_err),
        );
    }
    lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
}

/// Abstract self-product (`x * x`) transfer function tightening `ideal_lo >= 0`.
pub(crate) fn abs_real_square(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Mul, vc, vc),
                eval_binary(BinaryOp::Mul, vi, vi),
            ),
{
    let base = abs_real_mul(a, a)?;
    let z = core_dy_zero();
    let lo = if dy_le(z, base.env.ideal_lo) {
        base.env.ideal_lo
    } else {
        z
    };
    let env = make_flat_env(lo, base.env.ideal_hi, base.env.mag_hi, base.env.max_abs_err);
    let res = AbsReal { env, conc_mag_hi: base.conc_mag_hi, exact_zero_err: base.exact_zero_err };
    proof {
        lemma_dy_zero_real();
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            res,
            eval_binary(BinaryOp::Mul, vc, vc),
            eval_binary(BinaryOp::Mul, vi, vi),
        ) by {
            let vmc = eval_binary(BinaryOp::Mul, vc, vc);
            let vmi = eval_binary(BinaryOp::Mul, vi, vi);
            assert(abs_real_sound(base, vmc, vmi));
            let qi0 = Quantity::read(vi)->Some_0;
            let qmi = Quantity::read(vmi)->Some_0;
            let qmc = Quantity::read(vmc)->Some_0;
            agreement::lemma_binary(BinaryOp::Mul, vi, vi);
            assert(qmi.x == qi0.x.mul(qi0.x));
            lemma_mul(qi0.x, qi0.x);
            lemma_neg(qi0.x);
            reveal(Cut::mul);
            if qi0.x.nonnegative() {
                lemma_product_nonnegative(qi0.x, qi0.x);
            } else {
                lemma_product_nonnegative(qi0.x.neg(), qi0.x.neg());
            }
            assert(qmi.x.nonnegative());
            cut_proofs::lemma_point(0real);
            lemma_cut_in_range_iff(qmi.x, 0real, real_dy(base.env.ideal_hi));
            assert(!qmi.x.below(real_dy(lo)));
            lemma_flat_env_sound(env, qmc.x, qmi.x, qmi.mag);
        };
    }
    Some(res)
}

pub(crate) fn abs_real_div_pos(a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Div, vc1, vc2),
                eval_binary(BinaryOp::Div, vi1, vi2),
            ),
{
    let z = core_dy_zero();
    let one = core_dy_one();
    if a.env.max_abs_err.m < 0 || b.env.max_abs_err.m < 0 || a.env.mag_hi.m < 0 || a.conc_mag_hi.m
        < 0 {
        return None;
    }
    if !dy_lt(z, b.env.ideal_lo) || !dy_le(b.env.ideal_lo, b.env.ideal_hi) {
        return None;
    }
    let bc_lo = dy_sub_down(b.env.ideal_lo, b.env.max_abs_err)?;
    if !dy_lt(z, bc_lo) {
        return None;
    }
    let inv_bi_lo = dy_div_down(one, b.env.ideal_hi)?;
    let inv_bi_hi = dy_div_up(one, b.env.ideal_lo)?;
    let inv_bc_hi = dy_div_up(one, bc_lo)?;
    // Ideal interval of `a / b`: multiply `a.ideal` by `[inv_bi_lo, inv_bi_hi]`.
    let p1_lo = dy_mul_down(a.env.ideal_lo, inv_bi_lo)?;
    let p2_lo = dy_mul_down(a.env.ideal_lo, inv_bi_hi)?;
    let p3_lo = dy_mul_down(a.env.ideal_hi, inv_bi_lo)?;
    let p4_lo = dy_mul_down(a.env.ideal_hi, inv_bi_hi)?;
    let lo12 = dy_min(p1_lo, p2_lo);
    let lo34 = dy_min(p3_lo, p4_lo);
    let lo = dy_min(lo12, lo34);
    let p1_hi = dy_mul_up(a.env.ideal_lo, inv_bi_lo)?;
    let p2_hi = dy_mul_up(a.env.ideal_lo, inv_bi_hi)?;
    let p3_hi = dy_mul_up(a.env.ideal_hi, inv_bi_lo)?;
    let p4_hi = dy_mul_up(a.env.ideal_hi, inv_bi_hi)?;
    let hi12 = dy_max(p1_hi, p2_hi);
    let hi34 = dy_max(p3_hi, p4_hi);
    let hi = dy_max(hi12, hi34);
    let mag_hi = dy_mul_up(a.env.mag_hi, inv_bi_hi)?;
    let conc_mag_hi = dy_mul_up(a.conc_mag_hi, inv_bc_hi)?;
    let ai_max = dy_range_abs_max(a.env.ideal_lo, a.env.ideal_hi)?;
    let exact_zero_err = a.exact_zero_err && b.exact_zero_err;
    let (err, d_t1, d_eb1, d_eb2, d_t2) = if exact_zero_err {
        (z, z, z, z, z)
    } else {
        let t1 = dy_mul_up(a.env.max_abs_err, inv_bc_hi)?;
        let e_b1 = dy_mul_up(b.env.max_abs_err, inv_bc_hi)?;
        let e_b2 = dy_mul_up(e_b1, inv_bi_hi)?;
        let t2 = dy_mul_up(ai_max, e_b2)?;
        let s = dy_add_up(t1, t2)?;
        (s, t1, e_b1, e_b2, t2)
    };
    let env = make_flat_env(lo, hi, mag_hi, err);
    proof {
        lemma_dy_zero_real();
        lemma_dy_one_real();
        lemma_dy_lt_real(z, b.env.ideal_lo);
        lemma_dy_le_real(b.env.ideal_lo, b.env.ideal_hi);
        lemma_dy_lt_real(z, bc_lo);
        lemma_rat_sub_real(dy_to_rat(b.env.ideal_lo), dy_to_rat(b.env.max_abs_err));
        lemma_rat_le_real(
            dy_to_rat(bc_lo),
            rat_sub(dy_to_rat(b.env.ideal_lo), dy_to_rat(b.env.max_abs_err)),
        );
        lemma_rat_mul_real(dy_to_rat(inv_bi_lo), dy_to_rat(b.env.ideal_hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(inv_bi_lo), dy_to_rat(b.env.ideal_hi)), rat_one());
        lemma_rat_mul_real(dy_to_rat(inv_bi_hi), dy_to_rat(b.env.ideal_lo));
        lemma_rat_le_real(rat_one(), rat_mul(dy_to_rat(inv_bi_hi), dy_to_rat(b.env.ideal_lo)));
        lemma_rat_mul_real(dy_to_rat(inv_bc_hi), dy_to_rat(bc_lo));
        lemma_rat_le_real(rat_one(), rat_mul(dy_to_rat(inv_bc_hi), dy_to_rat(bc_lo)));
        assert(real_dy(inv_bi_lo) <= 1real / real_dy(b.env.ideal_hi)) by (nonlinear_arith)
            requires
                real_dy(b.env.ideal_hi) > 0real,
                real_dy(inv_bi_lo) * real_dy(b.env.ideal_hi) <= 1real,
        ;
        assert(1real / real_dy(b.env.ideal_lo) <= real_dy(inv_bi_hi)) by (nonlinear_arith)
            requires
                real_dy(b.env.ideal_lo) > 0real,
                1real <= real_dy(inv_bi_hi) * real_dy(b.env.ideal_lo),
        ;
        assert(1real / real_dy(bc_lo) <= real_dy(inv_bc_hi)) by (nonlinear_arith)
            requires
                real_dy(bc_lo) > 0real,
                1real <= real_dy(inv_bc_hi) * real_dy(bc_lo),
        ;
        // Connect `lo`/`hi` to endpoints of `a.ideal * [inv_bi_lo, inv_bi_hi]`.
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p1_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p1_lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p2_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p2_lo),
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_hi)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p3_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p3_lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p4_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p4_lo),
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_hi)),
        );
        lemma_rat_le_trans(dy_to_rat(p1_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_lo)),
            dy_to_rat(p1_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p2_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_hi)),
            dy_to_rat(p2_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p3_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_lo)),
            dy_to_rat(p3_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p4_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_hi)),
            dy_to_rat(p4_hi),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_lo));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_hi));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_lo));
        lemma_rat_mul_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_hi));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_hi)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_hi)));
        lemma_rat_le_real(rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(a.env.ideal_lo), dy_to_rat(inv_bi_hi)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(a.env.ideal_hi), dy_to_rat(inv_bi_hi)), dy_to_rat(hi));
        lemma_rat_mul_real(dy_to_rat(a.env.mag_hi), dy_to_rat(inv_bi_hi));
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.env.mag_hi), dy_to_rat(inv_bi_hi)),
            dy_to_rat(mag_hi),
        );
        lemma_rat_mul_real(dy_to_rat(a.conc_mag_hi), dy_to_rat(inv_bc_hi));
        lemma_rat_le_real(
            rat_mul(dy_to_rat(a.conc_mag_hi), dy_to_rat(inv_bc_hi)),
            dy_to_rat(conc_mag_hi),
        );
        lemma_abs_max_ge_bounds(a.env.ideal_lo, a.env.ideal_hi, ai_max);
        lemma_dy_nonneg_real(a.env.max_abs_err);
        lemma_dy_nonneg_real(b.env.max_abs_err);
        lemma_dy_nonneg_real(a.env.mag_hi);
        lemma_dy_nonneg_real(a.conc_mag_hi);
        if !exact_zero_err {
            lemma_rat_mul_real(dy_to_rat(a.env.max_abs_err), dy_to_rat(inv_bc_hi));
            lemma_rat_le_real(
                rat_mul(dy_to_rat(a.env.max_abs_err), dy_to_rat(inv_bc_hi)),
                dy_to_rat(d_t1),
            );
            lemma_rat_mul_real(dy_to_rat(b.env.max_abs_err), dy_to_rat(inv_bc_hi));
            lemma_rat_le_real(
                rat_mul(dy_to_rat(b.env.max_abs_err), dy_to_rat(inv_bc_hi)),
                dy_to_rat(d_eb1),
            );
            lemma_rat_mul_real(dy_to_rat(d_eb1), dy_to_rat(inv_bi_hi));
            lemma_rat_le_real(rat_mul(dy_to_rat(d_eb1), dy_to_rat(inv_bi_hi)), dy_to_rat(d_eb2));
            lemma_rat_mul_real(dy_to_rat(ai_max), dy_to_rat(d_eb2));
            lemma_rat_le_real(rat_mul(dy_to_rat(ai_max), dy_to_rat(d_eb2)), dy_to_rat(d_t2));
            lemma_rat_add_real(dy_to_rat(d_t1), dy_to_rat(d_t2));
            lemma_rat_le_real(rat_add(dy_to_rat(d_t1), dy_to_rat(d_t2)), dy_to_rat(err));
            assert(real_dy(a.env.max_abs_err) * (1real / real_dy(bc_lo)) + real_dy(ai_max) * (
            real_dy(b.env.max_abs_err) * (1real / real_dy(bc_lo)) * (1real / real_dy(
                b.env.ideal_lo,
            ))) <= real_dy(err)) by (nonlinear_arith)
                requires
                    real_dy(a.env.max_abs_err) >= 0real,
                    real_dy(b.env.max_abs_err) >= 0real,
                    real_dy(ai_max) >= 0real,
                    real_dy(bc_lo) > 0real,
                    real_dy(b.env.ideal_lo) > 0real,
                    1real / real_dy(bc_lo) <= real_dy(inv_bc_hi),
                    1real / real_dy(b.env.ideal_lo) <= real_dy(inv_bi_hi),
                    real_dy(a.env.max_abs_err) * real_dy(inv_bc_hi) <= real_dy(d_t1),
                    real_dy(b.env.max_abs_err) * real_dy(inv_bc_hi) <= real_dy(d_eb1),
                    real_dy(d_eb1) * real_dy(inv_bi_hi) <= real_dy(d_eb2),
                    real_dy(ai_max) * real_dy(d_eb2) <= real_dy(d_t2),
                    real_dy(d_t1) + real_dy(d_t2) <= real_dy(err),
            ;
        }
        assert forall|vc1: Value, vi1: Value, vc2: Value, vi2: Value|
            abs_real_sound(a, vc1, vi1) && abs_real_sound(b, vc2, vi2) implies abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err },
            eval_binary(BinaryOp::Div, vc1, vc2),
            eval_binary(BinaryOp::Div, vi1, vi2),
        ) by {
            lemma_abs_div_pointwise(
                a,
                b,
                env,
                conc_mag_hi,
                exact_zero_err,
                bc_lo,
                inv_bi_lo,
                inv_bi_hi,
                inv_bc_hi,
                ai_max,
                vc1,
                vi1,
                vc2,
                vi2,
            );
        };
    }
    Some(AbsReal { env, conc_mag_hi, exact_zero_err })
}

proof fn lemma_abs_div_pointwise(
    a: AbsReal,
    b: AbsReal,
    env: CoreErrorEnvelope,
    conc_mag_hi: CoreDy,
    exact_zero_err: bool,
    bc_lo: CoreDy,
    inv_bi_lo: CoreDy,
    inv_bi_hi: CoreDy,
    inv_bc_hi: CoreDy,
    ai_max: CoreDy,
    vc1: Value,
    vi1: Value,
    vc2: Value,
    vi2: Value,
)
    requires
        abs_real_sound(a, vc1, vi1),
        abs_real_sound(b, vc2, vi2),
        env.mag_lo == (CoreDy { m: 0, e: 0 }),
        env.exact_rel == (CoreDy { m: 0, e: 0 }),
        env.exact_abs == env.max_abs_err,
        env.mag_rel == (CoreDy { m: 0, e: 0 }),
        env.mag_abs == env.max_abs_err,
        real_dy(b.env.ideal_lo) > 0real && real_dy(b.env.ideal_lo) <= real_dy(b.env.ideal_hi),
        real_dy(bc_lo) > 0real && real_dy(bc_lo) <= real_dy(b.env.ideal_lo) - real_dy(
            b.env.max_abs_err,
        ),
        real_dy(inv_bi_lo) <= 1real / real_dy(b.env.ideal_hi),
        1real / real_dy(b.env.ideal_lo) <= real_dy(inv_bi_hi),
        1real / real_dy(bc_lo) <= real_dy(inv_bc_hi),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_lo) * real_dy(inv_bi_lo),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_lo) * real_dy(inv_bi_hi),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_hi) * real_dy(inv_bi_lo),
        real_dy(env.ideal_lo) <= real_dy(a.env.ideal_hi) * real_dy(inv_bi_hi),
        real_dy(a.env.ideal_lo) * real_dy(inv_bi_lo) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_lo) * real_dy(inv_bi_hi) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_hi) * real_dy(inv_bi_lo) <= real_dy(env.ideal_hi),
        real_dy(a.env.ideal_hi) * real_dy(inv_bi_hi) <= real_dy(env.ideal_hi),
        real_dy(a.env.mag_hi) >= 0real && real_dy(a.env.mag_hi) * real_dy(inv_bi_hi) <= real_dy(
            env.mag_hi,
        ),
        real_dy(a.conc_mag_hi) >= 0real && real_dy(a.conc_mag_hi) * real_dy(inv_bc_hi) <= real_dy(
            conc_mag_hi,
        ),
        real_dy(a.env.max_abs_err) >= 0real && real_dy(b.env.max_abs_err) >= 0real,
        real_dy(ai_max) >= 0real && -real_dy(ai_max) <= real_dy(a.env.ideal_lo) && real_dy(
            a.env.ideal_hi,
        ) <= real_dy(ai_max),
        exact_zero_err ==> a.exact_zero_err && b.exact_zero_err && env.max_abs_err == (CoreDy {
            m: 0,
            e: 0,
        }),
        !exact_zero_err ==> real_dy(a.env.max_abs_err) * (1real / real_dy(bc_lo)) + real_dy(ai_max)
            * (real_dy(b.env.max_abs_err) * (1real / real_dy(bc_lo)) * (1real / real_dy(
            b.env.ideal_lo,
        ))) <= real_dy(env.max_abs_err),
    ensures
        abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err },
            eval_binary(BinaryOp::Div, vc1, vc2),
            eval_binary(BinaryOp::Div, vi1, vi2),
        ),
{
    let qc1 = Quantity::read(vc1)->Some_0;
    let qi1 = Quantity::read(vi1)->Some_0;
    let qc2 = Quantity::read(vc2)->Some_0;
    let qi2 = Quantity::read(vi2)->Some_0;
    lemma_cut_range_from_abs_err(
        qc2.x,
        qi2.x,
        real_dy(b.env.ideal_lo),
        real_dy(b.env.ideal_hi),
        real_dy(b.env.max_abs_err),
        real_dy(bc_lo),
        real_dy(b.env.ideal_hi) + real_dy(b.env.max_abs_err),
    );
    lemma_cut_recip_le(qc2.x, real_dy(bc_lo));
    lemma_cut_recip_le(qi2.x, real_dy(b.env.ideal_lo));
    agreement::lemma_binary(BinaryOp::Div, vc1, vc2);
    agreement::lemma_binary(BinaryOp::Div, vi1, vi2);
    lemma_div(qc1.x, qc2.x);
    lemma_div_bound(qc1.x, qc2.x, qc1.mag);
    lemma_div(qi1.x, qi2.x);
    lemma_div_bound(qi1.x, qi2.x, qi1.mag);
    let qc = Quantity { x: qc1.x.div(qc2.x), mag: qc1.mag.div(qc2.x.abs()) };
    let qi = Quantity { x: qi1.x.div(qi2.x), mag: qi1.mag.div(qi2.x.abs()) };
    quantity_proofs::lemma_value(qc);
    quantity_proofs::lemma_value(qi);
    // Bound `qi2.x.reciprocal()` in `[inv_bi_lo, inv_bi_hi]`.
    lemma_inverse_order(qi2.x, real_dy(b.env.ideal_hi));
    lemma_inverse_order(qi2.x, real_dy(b.env.ideal_lo));
    assert(!qi2.x.reciprocal().below(real_dy(inv_bi_lo))) by {
        if qi2.x.reciprocal().below(real_dy(inv_bi_lo)) {
            let r = choose|r: real| r < real_dy(inv_bi_lo) && !qi2.x.reciprocal().above(r);
            assert(r < 1real / real_dy(b.env.ideal_hi));
            assert(qi2.x.reciprocal().below(1real / real_dy(b.env.ideal_hi)));
        }
    };
    assert(!qi2.x.reciprocal().above(real_dy(inv_bi_hi))) by {
        if qi2.x.reciprocal().above(real_dy(inv_bi_hi)) {
            if 1real / real_dy(b.env.ideal_lo) < real_dy(inv_bi_hi) {
                assert(qi2.x.reciprocal().above(1real / real_dy(b.env.ideal_lo)));
            }
        }
    };
    reveal(Cut::div);
    cut_proofs::lemma_point(0real);
    assert(qi2.x.nonnegative() && qc2.x.nonnegative()) by {
        assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies qi2.x.above(q)
            && qc2.x.above(q) by {};
    };
    assert(qi2.x.abs() == qi2.x && qc2.x.abs() == qc2.x);
    assert(qi.x == qi1.x.mul(qi2.x.reciprocal()));
    assert(qi.mag == qi1.mag.mul(qi2.x.reciprocal()));
    assert(qc.mag == qc1.mag.mul(qc2.x.reciprocal()));
    super::witness::lemma_cut_mul_endpoints(
        qi1.x,
        qi2.x.reciprocal(),
        real_dy(a.env.ideal_lo),
        real_dy(a.env.ideal_hi),
        real_dy(inv_bi_lo),
        real_dy(inv_bi_hi),
        real_dy(env.ideal_lo),
        real_dy(env.ideal_hi),
    );
    // Ideal `mag` and concrete `mag`
    lemma_cut_in_range_iff(qi1.mag, 0real, real_dy(a.env.mag_hi));
    cut_proofs::lemma_point(real_dy(a.env.mag_hi));
    cut_proofs::lemma_point(real_dy(inv_bi_hi));
    cut_proofs::lemma_point(real_dy(env.mag_hi));
    cut_proofs::lemma_point(1real / real_dy(b.env.ideal_lo));
    limits_proofs::lemma_point_order(1real / real_dy(b.env.ideal_lo), real_dy(inv_bi_hi));
    assert(qi2.x.reciprocal().le(Cut::point(real_dy(inv_bi_hi))));
    lemma_mul_order(qi1.mag, Cut::point(real_dy(a.env.mag_hi)), qi2.x.reciprocal());
    lemma_mul_order(
        qi2.x.reciprocal(),
        Cut::point(real_dy(inv_bi_hi)),
        Cut::point(real_dy(a.env.mag_hi)),
    );
    lemma_mul(qi2.x.reciprocal(), Cut::point(real_dy(a.env.mag_hi)));
    lemma_mul(Cut::point(real_dy(inv_bi_hi)), Cut::point(real_dy(a.env.mag_hi)));
    lemma_mul_points(real_dy(a.env.mag_hi), real_dy(inv_bi_hi));
    limits_proofs::lemma_point_order(
        real_dy(a.env.mag_hi) * real_dy(inv_bi_hi),
        real_dy(env.mag_hi),
    );
    lemma_cut_in_range_iff(qi.mag, 0real, real_dy(env.mag_hi));

    cut_proofs::lemma_point(real_dy(a.conc_mag_hi));
    cut_proofs::lemma_point(real_dy(inv_bc_hi));
    cut_proofs::lemma_point(real_dy(conc_mag_hi));
    cut_proofs::lemma_point(1real / real_dy(bc_lo));
    limits_proofs::lemma_point_order(1real / real_dy(bc_lo), real_dy(inv_bc_hi));
    assert(qc2.x.reciprocal().le(Cut::point(real_dy(inv_bc_hi))));
    lemma_mul_order(qc1.mag, Cut::point(real_dy(a.conc_mag_hi)), qc2.x.reciprocal());
    lemma_mul_order(
        qc2.x.reciprocal(),
        Cut::point(real_dy(inv_bc_hi)),
        Cut::point(real_dy(a.conc_mag_hi)),
    );
    lemma_mul(qc2.x.reciprocal(), Cut::point(real_dy(a.conc_mag_hi)));
    lemma_mul(Cut::point(real_dy(inv_bc_hi)), Cut::point(real_dy(a.conc_mag_hi)));
    lemma_mul_points(real_dy(a.conc_mag_hi), real_dy(inv_bc_hi));
    limits_proofs::lemma_point_order(
        real_dy(a.conc_mag_hi) * real_dy(inv_bc_hi),
        real_dy(conc_mag_hi),
    );

    if exact_zero_err {
        lemma_dy_zero_real();
        lemma_cut_self_sub_zero(qi.x);
    } else {
        lemma_cut_abs_le_from_bounds(
            qi1.x,
            real_dy(a.env.ideal_lo),
            real_dy(a.env.ideal_hi),
            real_dy(ai_max),
        );
        lemma_cut_div_err(
            qc1.x,
            qi1.x,
            qc2.x,
            qi2.x,
            real_dy(a.env.max_abs_err),
            real_dy(b.env.max_abs_err),
            real_dy(bc_lo),
            real_dy(b.env.ideal_lo),
            real_dy(ai_max),
            real_dy(env.max_abs_err),
        );
    }
    lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
}

pub(crate) fn abs_real_rsqrt(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Rsqrt, vc),
                eval_unary(UnaryOp::Rsqrt, vi),
            ),
{
    let z = core_dy_zero();
    let one = core_dy_one();
    let two_dy = CoreDy { m: 2, e: 0 };
    if a.env.max_abs_err.m < 0 || !dy_lt(z, a.env.ideal_lo) || !dy_le(
        a.env.ideal_lo,
        a.env.ideal_hi,
    ) {
        return None;
    }
    let c_lo = dy_sub_down(a.env.ideal_lo, a.env.max_abs_err)?;
    let c_hi = dy_add_up(a.env.ideal_hi, a.env.max_abs_err)?;
    if !dy_lt(z, c_lo) || !dy_le(c_lo, c_hi) {
        return None;
    }
    // Ideal `rsqrt` range `[r_lo, r_hi]` on `[a.env.ideal_lo, a.env.ideal_hi]`.

    let ideal_r = dy_rsqrt_interval(a.env.ideal_lo, a.env.ideal_hi)?;
    // Concrete `rsqrt` range `[rc_lo, rc_hi]` on `[c_lo, c_hi]`.
    let conc_r = dy_rsqrt_interval(c_lo, c_hi)?;
    // `s_lo = 1 / rc_hi` satisfies `s_lo > 0` and `s_lo^2 <= c_lo <= a.env.ideal_lo`!
    // Check `s_lo` directly via `dy_div_down(1, conc_r.hi)` and verify `s_lo * s_lo <= c_lo`!
    let s_lo = dy_div_down(one, conc_r.hi)?;
    if !dy_lt(z, s_lo) {
        return None;
    }
    let s2 = dy_mul_up(s_lo, s_lo)?;
    if !dy_le(s2, c_lo) {
        return None;
    }
    let exact_zero_err = a.exact_zero_err;
    let (err, r_s2, r_s3, r_den) = if exact_zero_err {
        (z, z, z, z)
    } else {
        let s2_dn = dy_mul_down(s_lo, s_lo)?;
        let s3_dn = dy_mul_down(s2_dn, s_lo)?;
        let denom = dy_mul_down(two_dy, s3_dn)?;
        if !dy_lt(z, denom) {
            return None;
        }
        let q = dy_div_up(a.env.max_abs_err, denom)?;
        (q, s2_dn, s3_dn, denom)
    };
    let env = make_flat_env(ideal_r.lo, ideal_r.hi, ideal_r.hi, err);
    proof {
        lemma_dy_zero_real();
        lemma_dy_one_real();
        lemma_dy_lt_real(z, a.env.ideal_lo);
        lemma_dy_le_real(a.env.ideal_lo, a.env.ideal_hi);
        lemma_dy_lt_real(z, c_lo);
        lemma_dy_le_real(c_lo, c_hi);
        lemma_dy_lt_real(z, s_lo);
        lemma_dy_nonneg_real(a.env.max_abs_err);
        lemma_rat_sub_real(dy_to_rat(a.env.ideal_lo), dy_to_rat(a.env.max_abs_err));
        lemma_rat_le_real(
            dy_to_rat(c_lo),
            rat_sub(dy_to_rat(a.env.ideal_lo), dy_to_rat(a.env.max_abs_err)),
        );
        lemma_rat_add_real(dy_to_rat(a.env.ideal_hi), dy_to_rat(a.env.max_abs_err));
        lemma_rat_le_real(
            rat_add(dy_to_rat(a.env.ideal_hi), dy_to_rat(a.env.max_abs_err)),
            dy_to_rat(c_hi),
        );
        lemma_rat_mul_real(dy_to_rat(s_lo), dy_to_rat(s_lo));
        lemma_rat_le_real(rat_mul(dy_to_rat(s_lo), dy_to_rat(s_lo)), dy_to_rat(s2));
        lemma_dy_le_real(s2, c_lo);
        assert(real_dy(s_lo) * real_dy(s_lo) <= real_dy(c_lo));
        assert(real_dy(c_lo) <= real_dy(a.env.ideal_lo));
        if !exact_zero_err {
            lemma_dy_lt_real(z, r_den);
            lemma_rat_mul_real(dy_to_rat(s_lo), dy_to_rat(s_lo));
            lemma_rat_le_real(dy_to_rat(r_s2), rat_mul(dy_to_rat(s_lo), dy_to_rat(s_lo)));
            lemma_rat_mul_real(dy_to_rat(r_s2), dy_to_rat(s_lo));
            lemma_rat_le_real(dy_to_rat(r_s3), rat_mul(dy_to_rat(r_s2), dy_to_rat(s_lo)));
            value_proofs::lemma_dy_scale(two_dy);
            assert(real_dy(two_dy) == 2real) by {
                vstd::arithmetic::power2::lemma2_to64();
                assert(two(0) == 1real);
                assert(2real * 1real == 2real) by (nonlinear_arith);
            };
            lemma_rat_mul_real(dy_to_rat(two_dy), dy_to_rat(r_s3));
            lemma_rat_le_real(dy_to_rat(r_den), rat_mul(dy_to_rat(two_dy), dy_to_rat(r_s3)));
            lemma_rat_mul_real(dy_to_rat(err), dy_to_rat(r_den));
            lemma_rat_le_real(
                dy_to_rat(a.env.max_abs_err),
                rat_mul(dy_to_rat(err), dy_to_rat(r_den)),
            );
            assert(real_dy(a.env.max_abs_err) / (2real * real_dy(s_lo) * real_dy(s_lo) * real_dy(
                s_lo,
            )) <= real_dy(err)) by (nonlinear_arith)
                requires
                    real_dy(s_lo) > 0real,
                    real_dy(r_den) > 0real,
                    real_dy(a.env.max_abs_err) >= 0real,
                    real_dy(r_s2) <= real_dy(s_lo) * real_dy(s_lo),
                    real_dy(r_s3) <= real_dy(r_s2) * real_dy(s_lo),
                    real_dy(r_den) <= 2real * real_dy(r_s3),
                    real_dy(a.env.max_abs_err) <= real_dy(err) * real_dy(r_den),
            ;
        }
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            AbsReal { env, conc_mag_hi: conc_r.hi, exact_zero_err },
            eval_unary(UnaryOp::Rsqrt, vc),
            eval_unary(UnaryOp::Rsqrt, vi),
        ) by {
            let qc0 = Quantity::read(vc)->Some_0;
            let qi0 = Quantity::read(vi)->Some_0;
            lemma_cut_range_from_abs_err(
                qc0.x,
                qi0.x,
                real_dy(a.env.ideal_lo),
                real_dy(a.env.ideal_hi),
                real_dy(a.env.max_abs_err),
                real_dy(c_lo),
                real_dy(c_hi),
            );
            lemma_cut_in_range_iff(qi0.x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
            lemma_cut_in_range_iff(qc0.x, real_dy(c_lo), real_dy(c_hi));
            cut_proofs::lemma_point(real_dy(a.env.ideal_lo));
            cut_proofs::lemma_point(real_dy(c_lo));
            assert(qi0.x.above(0real) && qc0.x.above(0real));
            let yi = Cut::point(1real).div(qi0.x.sqrt());
            let yc = Cut::point(1real).div(qc0.x.sqrt());
            lemma_abs(yi);
            lemma_abs(yc);
            quantity_proofs::lemma_value(Quantity::exact(yi));
            quantity_proofs::lemma_value(Quantity::exact(yc));
            assert(Quantity::read(eval_unary(UnaryOp::Rsqrt, vi)) == Some(Quantity::exact(yi)));
            assert(Quantity::read(eval_unary(UnaryOp::Rsqrt, vc)) == Some(Quantity::exact(yc)));
            // `yi > 0`, `yc > 0`, so `yi.abs() == yi <= ideal_r.hi` and `yc.abs() == yc <= conc_r.hi`.
            lemma_dy_lt_real(z, ideal_r.lo);
            lemma_dy_lt_real(z, conc_r.lo);
            lemma_cut_in_range_iff(yi, real_dy(ideal_r.lo), real_dy(ideal_r.hi));
            lemma_cut_in_range_iff(yc, real_dy(conc_r.lo), real_dy(conc_r.hi));
            cut_proofs::lemma_point(real_dy(ideal_r.lo));
            cut_proofs::lemma_point(real_dy(conc_r.lo));
            cut_proofs::lemma_point(0real);
            assert(yi.nonnegative() && yc.nonnegative()) by {
                assert forall|q: real| #[trigger] Cut::point(0real).above(q) implies yi.above(q)
                    && yc.above(q) by {};
            };
            assert(yi.abs() == yi && yc.abs() == yc);
            if exact_zero_err {
                lemma_cut_self_sub_zero(yi);
            } else {
                cut_proofs::lemma_point(real_dy(s_lo) * real_dy(s_lo));
                limits_proofs::lemma_point_order(real_dy(s_lo) * real_dy(s_lo), real_dy(c_lo));
                limits_proofs::lemma_point_order(real_dy(c_lo), real_dy(a.env.ideal_lo));
                lemma_cut_in_range_iff(qc0.x, real_dy(s_lo) * real_dy(s_lo), real_dy(c_hi));
                lemma_cut_in_range_iff(
                    qi0.x,
                    real_dy(s_lo) * real_dy(s_lo),
                    real_dy(a.env.ideal_hi),
                );
                lemma_cut_rsqrt_err(
                    qc0.x,
                    qi0.x,
                    real_dy(a.env.max_abs_err),
                    real_dy(s_lo),
                    real_dy(err),
                );
            }
            lemma_flat_env_sound(env, yc, yi, yi.abs());
        };
    }
    Some(AbsReal { env, conc_mag_hi: conc_r.hi, exact_zero_err })
}

// ============================================================================
// Per-Kernel Local Policy Composition & Output Tolerance Verification
// ============================================================================
/// Compose a call output's `Bounded` policy onto `abs_z` (sound for concrete decoded output `obs`).
pub(crate) fn abs_real_apply_bounded(
    z: AbsReal,
    dtype: Storage,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
) -> (out: Option<(CoreErrorEnvelope, CoreDy, CoreDy)>)
    requires
        0real <= real_dy(abs_tol),
        0real <= real_dy(rel_tol),
    ensures
        out is Some ==> {
            let (e, conc_lo, conc_hi) = out->Some_0;
            &&& e.ideal_lo == z.env.ideal_lo
            &&& e.ideal_hi == z.env.ideal_hi
            &&& e.mag_lo == (CoreDy { m: 0, e: 0 })
            &&& e.mag_hi == z.env.mag_hi
            &&& 0real <= real_dy(e.max_abs_err)
            &&& 0real <= real_dy(e.exact_rel) && 0real <= real_dy(e.exact_abs)
            &&& 0real <= real_dy(e.mag_rel) && 0real <= real_dy(e.mag_abs)
            &&& forall|vc: Value, vi: Value, obs_bits: int|
                abs_real_sound(z, vc, vi) && dtype.finite(obs_bits) && value_within(
                    &TolerancePolicy::Bounded { abs_tol, rel_tol, scale },
                    dtype.decode(obs_bits),
                    vc,
                ) ==> {
                    let qi = Quantity::read(vi)->Some_0;
                    let obs = dtype.decode(obs_bits);
                    &&& cut_env_sound(e, Cut::point(obs), qi.x, qi.mag)
                    &&& real_dy(conc_lo) <= obs <= real_dy(conc_hi)
                }
        },
{
    if abs_tol.m < 0 || rel_tol.m < 0 || z.env.max_abs_err.m < 0 || z.env.mag_hi.m < 0
        || z.conc_mag_hi.m < 0 {
        return None;
    }
    let ideal_max = dy_range_abs_max(z.env.ideal_lo, z.env.ideal_hi)?;
    let scale_hi = match scale {
        ToleranceScale::Exact => dy_add_up(ideal_max, z.env.max_abs_err)?,
        ToleranceScale::Magnitude => z.conc_mag_hi,
    };
    let rel_term = dy_mul_up(rel_tol, scale_hi)?;
    let local_err = dy_add_up(abs_tol, rel_term)?;
    let total_err = dy_add_up(z.env.max_abs_err, local_err)?;
    let zero = core_dy_zero();
    let env = if z.exact_zero_err {
        match scale {
            ToleranceScale::Exact => CoreErrorEnvelope {
                ideal_lo: z.env.ideal_lo,
                ideal_hi: z.env.ideal_hi,
                mag_lo: zero,
                mag_hi: z.env.mag_hi,
                exact_rel: rel_tol,
                exact_abs: abs_tol,
                mag_rel: rel_tol,
                mag_abs: abs_tol,
                max_abs_err: total_err,
            },
            ToleranceScale::Magnitude => CoreErrorEnvelope {
                ideal_lo: z.env.ideal_lo,
                ideal_hi: z.env.ideal_hi,
                mag_lo: zero,
                mag_hi: z.env.mag_hi,
                exact_rel: zero,
                exact_abs: total_err,
                mag_rel: rel_tol,
                mag_abs: abs_tol,
                max_abs_err: total_err,
            },
        }
    } else {
        make_flat_env(z.env.ideal_lo, z.env.ideal_hi, z.env.mag_hi, total_err)
    };
    let raw_lo = dy_sub_down(z.env.ideal_lo, total_err)?;
    let raw_hi = dy_add_up(z.env.ideal_hi, total_err)?;
    let (conc_lo, conc_hi) = if matches!(dtype, Storage::F32 | Storage::Bf16 | Storage::F16) {
        let mf = match dtype {
            Storage::F32 => CoreDy { m: 16777215, e: 104 },
            Storage::Bf16 => CoreDy { m: 255, e: 120 },
            _ => CoreDy { m: 2047, e: 5 },
        };
        let neg_mf = CoreDy { m: -mf.m, e: mf.e };
        (dy_max(raw_lo, neg_mf), dy_min(raw_hi, mf))
    } else {
        (raw_lo, raw_hi)
    };
    proof {
        lemma_dy_zero_real();
        lemma_abs_max_ge_bounds(z.env.ideal_lo, z.env.ideal_hi, ideal_max);
        lemma_dy_nonneg_real(z.env.max_abs_err);
        lemma_dy_nonneg_real(z.conc_mag_hi);
        if scale is Exact {
            lemma_rat_add_real(dy_to_rat(ideal_max), dy_to_rat(z.env.max_abs_err));
            lemma_rat_le_real(
                rat_add(dy_to_rat(ideal_max), dy_to_rat(z.env.max_abs_err)),
                dy_to_rat(scale_hi),
            );
        }
        lemma_rat_mul_real(dy_to_rat(rel_tol), dy_to_rat(scale_hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(rel_tol), dy_to_rat(scale_hi)), dy_to_rat(rel_term));
        lemma_rat_add_real(dy_to_rat(abs_tol), dy_to_rat(rel_term));
        lemma_rat_le_real(rat_add(dy_to_rat(abs_tol), dy_to_rat(rel_term)), dy_to_rat(local_err));
        lemma_rat_add_real(dy_to_rat(z.env.max_abs_err), dy_to_rat(local_err));
        lemma_rat_le_real(
            rat_add(dy_to_rat(z.env.max_abs_err), dy_to_rat(local_err)),
            dy_to_rat(total_err),
        );
        assert(0real <= real_dy(total_err)) by (nonlinear_arith)
            requires
                0real <= real_dy(abs_tol),
                0real <= real_dy(rel_tol),
                0real <= real_dy(z.env.max_abs_err),
                0real <= real_dy(ideal_max),
                0real <= real_dy(z.conc_mag_hi),
                scale is Exact ==> real_dy(ideal_max) + real_dy(z.env.max_abs_err) <= real_dy(
                    scale_hi,
                ),
                scale is Magnitude ==> scale_hi == z.conc_mag_hi,
                real_dy(rel_tol) * real_dy(scale_hi) <= real_dy(rel_term),
                real_dy(abs_tol) + real_dy(rel_term) <= real_dy(local_err),
                real_dy(z.env.max_abs_err) + real_dy(local_err) <= real_dy(total_err),
        ;
        lemma_rat_sub_real(dy_to_rat(z.env.ideal_lo), dy_to_rat(total_err));
        lemma_rat_le_real(
            dy_to_rat(raw_lo),
            rat_sub(dy_to_rat(z.env.ideal_lo), dy_to_rat(total_err)),
        );
        lemma_rat_add_real(dy_to_rat(z.env.ideal_hi), dy_to_rat(total_err));
        lemma_rat_le_real(
            rat_add(dy_to_rat(z.env.ideal_hi), dy_to_rat(total_err)),
            dy_to_rat(raw_hi),
        );
        assert forall|vc: Value, vi: Value, obs_bits: int|
            abs_real_sound(z, vc, vi) && dtype.finite(obs_bits) && value_within(
                &TolerancePolicy::Bounded { abs_tol, rel_tol, scale },
                dtype.decode(obs_bits),
                vc,
            ) implies {
            let qi = Quantity::read(vi)->Some_0;
            let obs = dtype.decode(obs_bits);
            &&& cut_env_sound(env, Cut::point(obs), qi.x, qi.mag)
            &&& real_dy(conc_lo) <= obs <= real_dy(conc_hi)
        } by {
            lemma_apply_bounded_pointwise(
                z,
                dtype,
                abs_tol,
                rel_tol,
                scale,
                ideal_max,
                scale_hi,
                local_err,
                total_err,
                env,
                raw_lo,
                raw_hi,
                conc_lo,
                conc_hi,
                vc,
                vi,
                obs_bits,
            );
        };
    }
    Some((env, conc_lo, conc_hi))
}

proof fn lemma_apply_bounded_pointwise(
    z: AbsReal,
    dtype: Storage,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
    ideal_max: CoreDy,
    scale_hi: CoreDy,
    local_err: CoreDy,
    total_err: CoreDy,
    env: CoreErrorEnvelope,
    raw_lo: CoreDy,
    raw_hi: CoreDy,
    conc_lo: CoreDy,
    conc_hi: CoreDy,
    vc: Value,
    vi: Value,
    obs_bits: int,
)
    requires
        abs_real_sound(z, vc, vi),
        dtype.finite(obs_bits),
        0real <= real_dy(abs_tol),
        0real <= real_dy(rel_tol),
        0real <= real_dy(z.env.max_abs_err),
        real_dy(ideal_max) >= 0real && -real_dy(ideal_max) <= real_dy(z.env.ideal_lo) && real_dy(
            z.env.ideal_hi,
        ) <= real_dy(ideal_max),
        scale is Exact ==> real_dy(ideal_max) + real_dy(z.env.max_abs_err) <= real_dy(scale_hi),
        scale is Magnitude ==> scale_hi == z.conc_mag_hi,
        real_dy(abs_tol) + real_dy(rel_tol) * real_dy(scale_hi) <= real_dy(local_err),
        real_dy(z.env.max_abs_err) + real_dy(local_err) <= real_dy(total_err),
        real_dy(raw_lo) <= real_dy(z.env.ideal_lo) - real_dy(total_err),
        real_dy(z.env.ideal_hi) + real_dy(total_err) <= real_dy(raw_hi),
        env.ideal_lo == z.env.ideal_lo && env.ideal_hi == z.env.ideal_hi,
        env.mag_lo == (CoreDy { m: 0, e: 0 }) && env.mag_hi == z.env.mag_hi,
        env.max_abs_err == total_err,
        if z.exact_zero_err {
            match scale {
                ToleranceScale::Exact => env.exact_rel == rel_tol && env.exact_abs == abs_tol
                    && env.mag_rel == rel_tol && env.mag_abs == abs_tol,
                ToleranceScale::Magnitude => env.exact_rel == (CoreDy { m: 0, e: 0 })
                    && env.exact_abs == total_err && env.mag_rel == rel_tol && env.mag_abs
                    == abs_tol,
            }
        } else {
            env.exact_rel == (CoreDy { m: 0, e: 0 }) && env.exact_abs == total_err && env.mag_rel
                == (CoreDy { m: 0, e: 0 }) && env.mag_abs == total_err
        },
        if dtype.is_acc_float() {
            let mf = acc_float_max_finite_dy(dtype);
            let neg_mf = CoreDy { m: (-mf.m) as i128, e: mf.e };
            (conc_lo == raw_lo || conc_lo == neg_mf) && (conc_hi == raw_hi || conc_hi == mf)
        } else {
            conc_lo == raw_lo && conc_hi == raw_hi
        },
        value_within(
            &TolerancePolicy::Bounded { abs_tol, rel_tol, scale },
            dtype.decode(obs_bits),
            vc,
        ),
    ensures
        ({
            let qi = Quantity::read(vi)->Some_0;
            let obs = dtype.decode(obs_bits);
            &&& cut_env_sound(env, Cut::point(obs), qi.x, qi.mag)
            &&& real_dy(conc_lo) <= obs <= real_dy(conc_hi)
        }),
{
    let pol = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
    let qc = Quantity::read(vc)->Some_0;
    let qi = Quantity::read(vi)->Some_0;
    let obs = dtype.decode(obs_bits);
    let pobs = Cut::point(obs);
    cut_proofs::lemma_point(obs);
    match vc {
        Value::Real(n) => agreement::lemma_policy(&pol, n, obs),
        _ => {},
    }
    assert(qc.within(&pol, obs));
    let s_cut = match scale {
        ToleranceScale::Exact => qc.x.abs(),
        ToleranceScale::Magnitude => qc.mag,
    };
    lemma_abs(qc.x);
    lemma_abs(qi.x);
    cut_proofs::lemma_point(real_dy(scale_hi));
    assert(s_cut.le(Cut::point(real_dy(scale_hi)))) by {
        match scale {
            ToleranceScale::Exact => {
                lemma_cut_range_from_abs_err(
                    qc.x,
                    qi.x,
                    real_dy(z.env.ideal_lo),
                    real_dy(z.env.ideal_hi),
                    real_dy(z.env.max_abs_err),
                    -real_dy(scale_hi),
                    real_dy(scale_hi),
                );
                lemma_cut_abs_le_from_bounds(
                    qc.x,
                    -real_dy(scale_hi),
                    real_dy(scale_hi),
                    real_dy(scale_hi),
                );
            },
            ToleranceScale::Magnitude => {},
        }
    };
    cut_proofs::lemma_point(real_dy(abs_tol));
    cut_proofs::lemma_point(real_dy(rel_tol));
    cut_proofs::lemma_point(real_dy(local_err));
    cut_proofs::lemma_point(real_dy(total_err));
    cut_proofs::lemma_point(real_dy(z.env.max_abs_err));
    lemma_mul_order(s_cut, Cut::point(real_dy(scale_hi)), Cut::point(real_dy(rel_tol)));
    lemma_mul(s_cut, Cut::point(real_dy(rel_tol)));
    lemma_mul(Cut::point(real_dy(scale_hi)), Cut::point(real_dy(rel_tol)));
    lemma_mul_points(real_dy(rel_tol), real_dy(scale_hi));
    lemma_add_order(
        Cut::point(real_dy(rel_tol)).mul(s_cut),
        Cut::point(real_dy(rel_tol) * real_dy(scale_hi)),
        Cut::point(real_dy(abs_tol)),
    );
    lemma_add(Cut::point(real_dy(rel_tol)).mul(s_cut), Cut::point(real_dy(abs_tol)));
    lemma_add(Cut::point(real_dy(rel_tol) * real_dy(scale_hi)), Cut::point(real_dy(abs_tol)));
    lemma_add_points(real_dy(abs_tol), real_dy(rel_tol) * real_dy(scale_hi));
    limits_proofs::lemma_point_order(
        real_dy(abs_tol) + real_dy(rel_tol) * real_dy(scale_hi),
        real_dy(local_err),
    );
    lemma_sub(pobs, qc.x);
    lemma_abs(pobs.sub(qc.x));
    lemma_sub(qc.x, qi.x);
    lemma_abs(qc.x.sub(qi.x));
    assert(pobs.sub(qc.x).abs().le(Cut::point(real_dy(local_err))));
    // Triangle inequality: `|obs - qi.x| <= |obs - qc.x| + |qc.x - qi.x| <= local_err + z.err <= total_err`
    lemma_cut_dist_triangle(pobs, qc.x, qi.x);
    lemma_add_order(pobs.sub(qc.x).abs(), Cut::point(real_dy(local_err)), qc.x.sub(qi.x).abs());
    lemma_add_order(
        qc.x.sub(qi.x).abs(),
        Cut::point(real_dy(z.env.max_abs_err)),
        Cut::point(real_dy(local_err)),
    );
    lemma_add(qc.x.sub(qi.x).abs(), Cut::point(real_dy(local_err)));
    lemma_add(Cut::point(real_dy(z.env.max_abs_err)), Cut::point(real_dy(local_err)));
    lemma_add_points(real_dy(local_err), real_dy(z.env.max_abs_err));
    limits_proofs::lemma_point_order(
        real_dy(z.env.max_abs_err) + real_dy(local_err),
        real_dy(total_err),
    );
    assert(pobs.sub(qi.x).abs().le(Cut::point(real_dy(total_err))));

    if z.exact_zero_err {
        lemma_dy_zero_real();
        cut_proofs::lemma_point(0real);
        lemma_cut_in_range_iff(qi.mag, 0real, real_dy(z.env.mag_hi));
        assert(Cut::point(0real).le(qi.mag)) by {
            assert(qi.x.abs().nonnegative());
        };
        lemma_add(Cut::point(real_dy(abs_tol)), Cut::point(real_dy(rel_tol)).mul(s_cut));
        match scale {
            ToleranceScale::Exact => {
                assert(s_cut == qi.x.abs());
                lemma_mul_order(qi.x.abs(), qi.mag, Cut::point(real_dy(rel_tol)));
                lemma_mul(qi.x.abs(), Cut::point(real_dy(rel_tol)));
                lemma_mul(qi.mag, Cut::point(real_dy(rel_tol)));
                lemma_add_order(
                    Cut::point(real_dy(rel_tol)).mul(qi.x.abs()),
                    Cut::point(real_dy(rel_tol)).mul(qi.mag),
                    Cut::point(real_dy(abs_tol)),
                );
            },
            ToleranceScale::Magnitude => {
                assert(s_cut == qi.mag);
                lemma_mul(Cut::point(0real), qi.x.abs());
                lemma_mul_zero(qi.x.abs());
                lemma_add(Cut::point(0real), Cut::point(real_dy(total_err)));
                lemma_add_zero(Cut::point(real_dy(total_err)));
            },
        }
        assert(cut_env_sound(env, pobs, qi.x, qi.mag));
    } else {
        lemma_flat_env_sound(env, pobs, qi.x, qi.mag);
    }

    // Concrete range `[conc_lo, conc_hi]`
    lemma_cut_range_from_abs_err(
        pobs,
        qi.x,
        real_dy(z.env.ideal_lo),
        real_dy(z.env.ideal_hi),
        real_dy(total_err),
        real_dy(raw_lo),
        real_dy(raw_hi),
    );
    lemma_cut_in_range_iff(pobs, real_dy(raw_lo), real_dy(raw_hi));
    limits_proofs::lemma_point_order(real_dy(raw_lo), obs);
    limits_proofs::lemma_point_order(obs, real_dy(raw_hi));
    if dtype.is_acc_float() {
        lemma_float_finite_bounded(dtype, obs_bits);
        let mf = acc_float_max_finite_dy(dtype);
        let neg_mf = CoreDy { m: (-mf.m) as i128, e: mf.e };
        value_proofs::lemma_dy_scale(mf);
        value_proofs::lemma_dy_scale(neg_mf);
        assert(real_dy(neg_mf) == -real_dy(mf)) by (nonlinear_arith)
            requires
                real_dy(mf) == (mf.m as real) * two(mf.e as int),
                real_dy(neg_mf) == ((-mf.m) as real) * two(mf.e as int),
        ;
    }
}

/// Compose a call output's `ExactBits` rounding error on an IEEE/BF16 float format (`F32`/`Bf16`/`F16`).
pub(crate) fn abs_real_apply_exact_bits(z: AbsReal, dtype: Storage) -> (out: Option<
    (CoreErrorEnvelope, CoreDy, CoreDy),
>)
    ensures
        out is Some ==> {
            let (e, conc_lo, conc_hi) = out->Some_0;
            &&& dtype.is_acc_float()
            &&& e.ideal_lo == z.env.ideal_lo
            &&& e.ideal_hi == z.env.ideal_hi
            &&& e.mag_lo == (CoreDy { m: 0, e: 0 })
            &&& e.mag_hi == z.env.mag_hi
            &&& 0real <= real_dy(e.max_abs_err)
            &&& 0real <= real_dy(e.exact_rel) && 0real <= real_dy(e.exact_abs)
            &&& 0real <= real_dy(e.mag_rel) && 0real <= real_dy(e.mag_abs)
            &&& forall|vc: Value, vi: Value, obs_bits: int|
                abs_real_sound(z, vc, vi) && reference_bits_defined(dtype, vc) && obs_bits
                    == reference_bits(dtype, vc) && dtype.finite(obs_bits) ==> {
                    let qi = Quantity::read(vi)->Some_0;
                    let obs = dtype.decode(obs_bits);
                    &&& cut_env_sound(e, Cut::point(obs), qi.x, qi.mag)
                    &&& real_dy(conc_lo) <= obs <= real_dy(conc_hi)
                    &&& (z.exact_zero_err ==> reference_bits_defined(dtype, vi) && obs_bits
                        == reference_bits(dtype, vi))
                }
        },
{
    let (u, eta, mf) = match dtype {
        Storage::F32 => (
            CoreDy { m: 1, e: -24 },
            CoreDy { m: 1, e: -150 },
            CoreDy { m: 16777215, e: 104 },
        ),
        Storage::Bf16 => (
            CoreDy { m: 1, e: -8 },
            CoreDy { m: 1, e: -134 },
            CoreDy { m: 255, e: 120 },
        ),
        Storage::F16 => (
            CoreDy { m: 1, e: -11 },
            CoreDy { m: 1, e: -25 },
            CoreDy { m: 2047, e: 5 },
        ),
        _ => return None,
    };
    if z.env.max_abs_err.m < 0 {
        return None;
    }
    let ideal_max = dy_range_abs_max(z.env.ideal_lo, z.env.ideal_hi)?;
    let conc_abs_max = dy_add_up(ideal_max, z.env.max_abs_err)?;
    if !dy_le(conc_abs_max, mf) {
        return None;
    }
    proof {
        lemma_dy_nonneg_real(u);
        lemma_dy_nonneg_real(eta);
    }
    let res = abs_real_apply_bounded(z, dtype, eta, u, ToleranceScale::Exact)?;
    proof {
        lemma_abs_max_ge_bounds(z.env.ideal_lo, z.env.ideal_hi, ideal_max);
        lemma_rat_add_real(dy_to_rat(ideal_max), dy_to_rat(z.env.max_abs_err));
        lemma_rat_le_real(
            rat_add(dy_to_rat(ideal_max), dy_to_rat(z.env.max_abs_err)),
            dy_to_rat(conc_abs_max),
        );
        lemma_dy_le_real(conc_abs_max, mf);
        assert forall|vc: Value, vi: Value, obs_bits: int|
            abs_real_sound(z, vc, vi) && reference_bits_defined(dtype, vc) && obs_bits
                == reference_bits(dtype, vc) && dtype.finite(obs_bits) implies {
            let qi = Quantity::read(vi)->Some_0;
            let obs = dtype.decode(obs_bits);
            &&& cut_env_sound(res.0, Cut::point(obs), qi.x, qi.mag)
            &&& real_dy(res.1) <= obs <= real_dy(res.2)
            &&& (z.exact_zero_err ==> reference_bits_defined(dtype, vi) && obs_bits
                == reference_bits(dtype, vi))
        } by {
            let qc = Quantity::read(vc)->Some_0;
            let qi = Quantity::read(vi)->Some_0;
            // Prove `codes::castable(dtype, qc.x)` and `codes::nearest_ok(dtype, qc.x)`.
            lemma_cut_range_from_abs_err(
                qc.x,
                qi.x,
                real_dy(z.env.ideal_lo),
                real_dy(z.env.ideal_hi),
                real_dy(z.env.max_abs_err),
                -real_dy(mf),
                real_dy(mf),
            );
            lemma_float_max_finite_castable(dtype, qc.x);
            match vc {
                Value::Real(n) => {
                    lemma_abs_point(n.x);
                    limits_proofs::lemma_point_order(abs(n.x), n.mag);
                    agreement::lemma_encoding(dtype, n);
                },
                _ => {},
            }
            assert(codes::nearest_ok(dtype, qc.x));
            assert(obs_bits == codes::nearest(dtype, qc.x));
            lemma_float_nearest_error(dtype, qc.x);
            // `|decode(obs_bits) - qc.x| <= u * |qc.x| + eta`, i.e. `value_within(Bounded(eta, u, Exact), ...)`!
            let pol = TolerancePolicy::Bounded {
                abs_tol: eta,
                rel_tol: u,
                scale: ToleranceScale::Exact,
            };
            cut_proofs::lemma_point(real_dy(eta));
            cut_proofs::lemma_point(real_dy(u));
            lemma_abs(qc.x);
            lemma_mul(Cut::point(real_dy(u)), qc.x.abs());
            lemma_add(Cut::point(real_dy(u)).mul(qc.x.abs()), Cut::point(real_dy(eta)));
            assert(qc.within(&pol, dtype.decode(obs_bits)));
            match vc {
                Value::Real(n) => agreement::lemma_policy(&pol, n, dtype.decode(obs_bits)),
                _ => {},
            }
            assert(value_within(&pol, dtype.decode(obs_bits), vc));
            if z.exact_zero_err {
                match vi {
                    Value::Real(ni) => {
                        lemma_abs_point(ni.x);
                        limits_proofs::lemma_point_order(abs(ni.x), ni.mag);
                        agreement::lemma_encoding(dtype, ni);
                    },
                    _ => {},
                }
                assert(reference_bits_defined(dtype, vi));
                assert(obs_bits == reference_bits(dtype, vi));
            }
        };
    }
    Some(res)
}

/// Check whether `e` meets a reference output's `Bounded` tolerance policy.
pub(crate) fn env_meets_bounded_policy(
    e: CoreErrorEnvelope,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
) -> (ok: bool)
    requires
        0real <= real_dy(abs_tol),
        0real <= real_dy(rel_tol),
    ensures
        ok ==> forall|obs: real, v: Value|
            Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid() && cut_env_sound(
                e,
                Cut::point(obs),
                Quantity::read(v)->Some_0.x,
                Quantity::read(v)->Some_0.mag,
            ) ==> value_within(&TolerancePolicy::Bounded { abs_tol, rel_tol, scale }, obs, v),
{
    let by_max = dy_le(e.max_abs_err, abs_tol);
    let by_exact = dy_le(e.exact_rel, rel_tol) && dy_le(e.exact_abs, abs_tol);
    let by_mag = dy_le(e.mag_rel, rel_tol) && dy_le(e.mag_abs, abs_tol);
    let ok = by_max || match scale {
        ToleranceScale::Exact => by_exact,
        ToleranceScale::Magnitude => by_mag || by_exact,
    };
    if ok {
        proof {
            let pol = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
            assert forall|obs: real, v: Value|
                Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid() && cut_env_sound(
                    e,
                    Cut::point(obs),
                    Quantity::read(v)->Some_0.x,
                    Quantity::read(v)->Some_0.mag,
                ) implies value_within(&pol, obs, v) by {
                let q = Quantity::read(v)->Some_0;
                let s = match scale {
                    ToleranceScale::Exact => q.x.abs(),
                    ToleranceScale::Magnitude => q.mag,
                };
                lemma_abs(q.x);
                cut_proofs::lemma_point(0real);
                cut_proofs::lemma_point(real_dy(abs_tol));
                cut_proofs::lemma_point(real_dy(rel_tol));
                assert(s.nonnegative());
                lemma_mul(Cut::point(real_dy(rel_tol)), s);
                assert(Cut::point(real_dy(rel_tol)).mul(s).nonnegative()) by {
                    assert(Cut::point(real_dy(rel_tol)).nonnegative());
                };
                if by_max {
                    lemma_dy_le_real(e.max_abs_err, abs_tol);
                    cut_proofs::lemma_point(real_dy(e.max_abs_err));
                    limits_proofs::lemma_point_order(real_dy(e.max_abs_err), real_dy(abs_tol));
                    lemma_add_order(
                        Cut::point(0real),
                        Cut::point(real_dy(rel_tol)).mul(s),
                        Cut::point(real_dy(abs_tol)),
                    );
                    lemma_add(Cut::point(0real), Cut::point(real_dy(abs_tol)));
                    lemma_add(Cut::point(real_dy(rel_tol)).mul(s), Cut::point(real_dy(abs_tol)));
                    lemma_add_zero(Cut::point(real_dy(abs_tol)));
                } else {
                    match scale {
                        ToleranceScale::Exact => {
                            lemma_dy_le_real(e.exact_rel, rel_tol);
                            lemma_dy_le_real(e.exact_abs, abs_tol);
                            cut_proofs::lemma_point(real_dy(e.exact_rel));
                            cut_proofs::lemma_point(real_dy(e.exact_abs));
                            limits_proofs::lemma_point_order(
                                real_dy(e.exact_rel),
                                real_dy(rel_tol),
                            );
                            limits_proofs::lemma_point_order(
                                real_dy(e.exact_abs),
                                real_dy(abs_tol),
                            );
                            lemma_mul(Cut::point(real_dy(e.exact_rel)), s);
                            lemma_mul_order(
                                Cut::point(real_dy(e.exact_rel)),
                                Cut::point(real_dy(rel_tol)),
                                s,
                            );
                            lemma_add_order(
                                Cut::point(real_dy(e.exact_rel)).mul(s),
                                Cut::point(real_dy(rel_tol)).mul(s),
                                Cut::point(real_dy(e.exact_abs)),
                            );
                            lemma_add_order(
                                Cut::point(real_dy(e.exact_abs)),
                                Cut::point(real_dy(abs_tol)),
                                Cut::point(real_dy(rel_tol)).mul(s),
                            );
                            lemma_add(
                                Cut::point(real_dy(e.exact_abs)),
                                Cut::point(real_dy(rel_tol)).mul(s),
                            );
                            lemma_add(
                                Cut::point(real_dy(abs_tol)),
                                Cut::point(real_dy(rel_tol)).mul(s),
                            );
                        },
                        ToleranceScale::Magnitude => {
                            if by_mag {
                                lemma_dy_le_real(e.mag_rel, rel_tol);
                                lemma_dy_le_real(e.mag_abs, abs_tol);
                                cut_proofs::lemma_point(real_dy(e.mag_rel));
                                cut_proofs::lemma_point(real_dy(e.mag_abs));
                                limits_proofs::lemma_point_order(
                                    real_dy(e.mag_rel),
                                    real_dy(rel_tol),
                                );
                                limits_proofs::lemma_point_order(
                                    real_dy(e.mag_abs),
                                    real_dy(abs_tol),
                                );
                                lemma_mul(Cut::point(real_dy(e.mag_rel)), s);
                                lemma_mul_order(
                                    Cut::point(real_dy(e.mag_rel)),
                                    Cut::point(real_dy(rel_tol)),
                                    s,
                                );
                                lemma_add_order(
                                    Cut::point(real_dy(e.mag_rel)).mul(s),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                    Cut::point(real_dy(e.mag_abs)),
                                );
                                lemma_add_order(
                                    Cut::point(real_dy(e.mag_abs)),
                                    Cut::point(real_dy(abs_tol)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                                lemma_add(
                                    Cut::point(real_dy(e.mag_abs)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                                lemma_add(
                                    Cut::point(real_dy(abs_tol)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                            } else {
                                lemma_dy_le_real(e.exact_rel, rel_tol);
                                lemma_dy_le_real(e.exact_abs, abs_tol);
                                cut_proofs::lemma_point(real_dy(e.exact_rel));
                                cut_proofs::lemma_point(real_dy(e.exact_abs));
                                limits_proofs::lemma_point_order(
                                    real_dy(e.exact_rel),
                                    real_dy(rel_tol),
                                );
                                limits_proofs::lemma_point_order(
                                    real_dy(e.exact_abs),
                                    real_dy(abs_tol),
                                );
                                lemma_mul(Cut::point(real_dy(e.exact_rel)), q.x.abs());
                                lemma_mul_order(
                                    Cut::point(real_dy(e.exact_rel)),
                                    Cut::point(real_dy(rel_tol)),
                                    q.x.abs(),
                                );
                                lemma_mul_order(q.x.abs(), s, Cut::point(real_dy(rel_tol)));
                                lemma_mul(q.x.abs(), Cut::point(real_dy(rel_tol)));
                                lemma_mul(s, Cut::point(real_dy(rel_tol)));
                                lemma_add_order(
                                    Cut::point(real_dy(e.exact_rel)).mul(q.x.abs()),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                    Cut::point(real_dy(e.exact_abs)),
                                );
                                lemma_add_order(
                                    Cut::point(real_dy(e.exact_abs)),
                                    Cut::point(real_dy(abs_tol)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                                lemma_add(
                                    Cut::point(real_dy(e.exact_abs)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                                lemma_add(
                                    Cut::point(real_dy(abs_tol)),
                                    Cut::point(real_dy(rel_tol)).mul(s),
                                );
                            }
                        },
                    }
                }
                assert(q.within(&pol, obs));
                match v {
                    Value::Real(n) => agreement::lemma_policy(&pol, n, obs),
                    _ => {},
                }
            };
        }
    }
    ok
}

/// Abstract `UnaryOp::Abs` transfer function.
pub(crate) fn abs_real_abs(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Abs, vc),
                eval_unary(UnaryOp::Abs, vi),
            ),
{
    let z = core_dy_zero();
    let abs_max = dy_range_abs_max(a.env.ideal_lo, a.env.ideal_hi)?;
    let lo = if dy_le(z, a.env.ideal_lo) {
        a.env.ideal_lo
    } else if dy_le(a.env.ideal_hi, z) {
        dy_sub_down(z, a.env.ideal_hi)?
    } else {
        z
    };
    let env = make_flat_env(lo, abs_max, a.env.mag_hi, a.env.max_abs_err);
    proof {
        lemma_dy_zero_real();
        lemma_abs_max_ge_bounds(a.env.ideal_lo, a.env.ideal_hi, abs_max);
        let pos_branch = rat_le(dy_to_rat(z), dy_to_rat(a.env.ideal_lo));
        let neg_branch = !pos_branch && rat_le(dy_to_rat(a.env.ideal_hi), dy_to_rat(z));
        if pos_branch {
            lemma_dy_le_real(z, a.env.ideal_lo);
        } else if neg_branch {
            lemma_dy_le_real(a.env.ideal_hi, z);
            lemma_rat_sub_real(dy_to_rat(z), dy_to_rat(a.env.ideal_hi));
            lemma_rat_le_real(dy_to_rat(lo), rat_sub(dy_to_rat(z), dy_to_rat(a.env.ideal_hi)));
        }
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            AbsReal { env, conc_mag_hi: a.conc_mag_hi, exact_zero_err: a.exact_zero_err },
            eval_unary(UnaryOp::Abs, vc),
            eval_unary(UnaryOp::Abs, vi),
        ) by {
            lemma_eval_unary_abs_q(vc);
            lemma_eval_unary_abs_q(vi);
            let qc0 = Quantity::read(vc)->Some_0;
            let qi0 = Quantity::read(vi)->Some_0;
            let qc = Quantity { x: qc0.x.abs(), mag: qc0.mag };
            let qi = Quantity { x: qi0.x.abs(), mag: qi0.mag };
            lemma_abs(qc0.x);
            lemma_abs(qi0.x);
            lemma_cut_abs_le_from_bounds(
                qi0.x,
                real_dy(a.env.ideal_lo),
                real_dy(a.env.ideal_hi),
                real_dy(abs_max),
            );
            cut_proofs::lemma_point(real_dy(lo));
            cut_proofs::lemma_point(real_dy(abs_max));
            cut_proofs::lemma_point(0real);
            assert(Cut::point(real_dy(lo)).le(qi.x)) by {
                lemma_cut_in_range_iff(qi0.x, real_dy(a.env.ideal_lo), real_dy(a.env.ideal_hi));
                if pos_branch {
                    cut_proofs::lemma_point(real_dy(a.env.ideal_lo));
                    limits_proofs::lemma_point_order(0real, real_dy(a.env.ideal_lo));
                    assert(qi0.x.nonnegative());
                } else if neg_branch {
                    cut_proofs::lemma_point(real_dy(a.env.ideal_hi));
                    cut_proofs::lemma_point(-real_dy(a.env.ideal_hi));
                    lemma_add_points(real_dy(a.env.ideal_hi), 0real);
                    lemma_cut_neg_le(qi0.x, Cut::point(real_dy(a.env.ideal_hi)));
                    limits_proofs::lemma_point_order(real_dy(lo), -real_dy(a.env.ideal_hi));
                    lemma_neg(qi0.x);
                    if qi0.x.nonnegative() {
                        limits_proofs::lemma_point_order(real_dy(a.env.ideal_hi), 0real);
                        cut_proofs::lemma_ext(qi0.x, Cut::point(0real));
                        assert(real_dy(a.env.ideal_hi) == 0real);
                    }
                } else {
                    assert(qi.x.nonnegative());
                }
            };
            lemma_cut_in_range_iff(qi.x, real_dy(lo), real_dy(abs_max));
            // Reverse triangle inequality: `||qc0.x| - |qi0.x|| <= |qc0.x - qi0.x|`.
            lemma_cut_reverse_triangle(qc0.x, qi0.x);
            lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
        };
    }
    Some(AbsReal { env, conc_mag_hi: a.conc_mag_hi, exact_zero_err: a.exact_zero_err })
}

proof fn lemma_eval_unary_abs_q(v: Value)
    requires
        Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid(),
    ensures
        ({
            let q = Quantity::read(v)->Some_0;
            Quantity::read(eval_unary(UnaryOp::Abs, v)) == Some(
                Quantity { x: q.x.abs(), mag: q.mag },
            )
        }),
{
    match v {
        Value::Real(n) => {
            lemma_abs_point(n.x);
        },
        Value::Completed(q0) => {
            lemma_abs(q0.x);
            quantity_proofs::lemma_value(Quantity { x: q0.x.abs(), mag: q0.mag });
        },
        _ => {},
    }
}

proof fn lemma_cut_reverse_triangle(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.abs().sub(b.abs()).abs().le(a.sub(b).abs()),
{
    lemma_abs(a);
    lemma_abs(b);
    lemma_sub(a, b);
    lemma_sub(b, a);
    lemma_sub(a.abs(), b.abs());
    lemma_sub(b.abs(), a.abs());
    lemma_abs(a.sub(b));
    lemma_abs(b.sub(a));
    lemma_abs(a.abs().sub(b.abs()));
    lemma_neg(b);
    lemma_neg(a);
    lemma_neg(b.abs());
    lemma_neg(a.abs());
    // `a == (a - b) + b`, so `|a| <= |a - b| + |b|`, hence `|a| - |b| <= |a - b|`.
    lemma_add_assoc(a, b.neg(), b);
    lemma_add(b.neg(), b);
    lemma_add_zero(a);
    assert(a.sub(b).add(b) == a);
    lemma_cut_abs_triangle(a.sub(b), b);
    lemma_add(a.sub(b).abs(), b.abs());
    lemma_add_order(a.abs(), a.sub(b).abs().add(b.abs()), b.abs().neg());
    lemma_add_assoc(a.sub(b).abs(), b.abs(), b.abs().neg());
    lemma_add_zero(a.sub(b).abs());
    assert(a.abs().sub(b.abs()).le(a.sub(b).abs()));
    // Symmetrically `|b| - |a| <= |b - a| == |a - b|`.
    lemma_add_assoc(b, a.neg(), a);
    lemma_add(a.neg(), a);
    lemma_add_zero(b);
    assert(b.sub(a).add(a) == b);
    lemma_cut_abs_triangle(b.sub(a), a);
    lemma_add(b.sub(a).abs(), a.abs());
    lemma_add_order(b.abs(), b.sub(a).abs().add(a.abs()), a.abs().neg());
    lemma_add_assoc(b.sub(a).abs(), a.abs(), a.abs().neg());
    lemma_add_zero(b.sub(a).abs());
    lemma_neg_add(a, b.neg());
    lemma_add(a.neg(), b);
    assert(b.sub(a) == a.sub(b).neg());
    assert(b.sub(a).abs() == a.sub(b).abs());
    lemma_neg_add(a.abs(), b.abs().neg());
    lemma_add(a.abs().neg(), b.abs());
    assert(a.abs().sub(b.abs()).neg() == b.abs().sub(a.abs()));
}

/// Inductive scaled sum invariant for `n` terms each enclosed by `b`.
pub(crate) open spec fn abs_sum_scaled(b: AbsReal, n: int, vc: Value, vi: Value) -> bool {
    Quantity::read(vc) is Some && Quantity::read(vi) is Some && {
        let qc = Quantity::read(vc)->Some_0;
        let qi = Quantity::read(vi)->Some_0;
        &&& qc.valid()
        &&& qi.valid()
        &&& !qi.x.below((n as real) * real_dy(b.env.ideal_lo))
        &&& !qi.x.above((n as real) * real_dy(b.env.ideal_hi))
        &&& qi.mag.le(Cut::point((n as real) * real_dy(b.env.mag_hi)))
        &&& qc.mag.le(Cut::point((n as real) * real_dy(b.conc_mag_hi)))
        &&& qc.x.sub(qi.x).abs().le(Cut::point((n as real) * real_dy(b.env.max_abs_err)))
        &&& (b.exact_zero_err ==> qc.x == qi.x && qc.mag == qi.mag)
    }
}

/// Abstract `Reduce(Sum)` envelope over `n` terms (`k_min <= n <= k_max`), each enclosed by `b`.
pub(crate) fn abs_real_sum_repeat(b: AbsReal, k_min: u64, k_max: u64) -> (out: Option<AbsReal>)
    requires
        1 <= k_min <= k_max <= i64::MAX as u64,
    ensures
        out is Some ==> {
            let r = out->Some_0;
            &&& r.exact_zero_err == b.exact_zero_err
            &&& forall|n: int, vc: Value, vi: Value|
                k_min as int <= n <= k_max as int && #[trigger] abs_sum_scaled(b, n, vc, vi)
                    ==> abs_real_sound(r, vc, vi)
        },
{
    if b.env.max_abs_err.m < 0 || b.env.mag_hi.m < 0 || b.conc_mag_hi.m < 0 {
        return None;
    }
    let dk_min = core_dy_from_int(k_min as i64);
    let dk_max = core_dy_from_int(k_max as i64);
    let lo1 = dy_mul_down(dk_min, b.env.ideal_lo)?;
    let lo2 = dy_mul_down(dk_max, b.env.ideal_lo)?;
    let lo = dy_min(lo1, lo2);
    let hi1 = dy_mul_up(dk_min, b.env.ideal_hi)?;
    let hi2 = dy_mul_up(dk_max, b.env.ideal_hi)?;
    let hi = dy_max(hi1, hi2);
    let mag_hi = dy_mul_up(dk_max, b.env.mag_hi)?;
    let conc_mag_hi = dy_mul_up(dk_max, b.conc_mag_hi)?;
    let err = if b.exact_zero_err {
        core_dy_zero()
    } else {
        dy_mul_up(dk_max, b.env.max_abs_err)?
    };
    let env = make_flat_env(lo, hi, mag_hi, err);
    proof {
        lemma_dy_zero_real();
        lemma_dy_nonneg_real(b.env.mag_hi);
        lemma_dy_nonneg_real(b.conc_mag_hi);
        lemma_dy_nonneg_real(b.env.max_abs_err);
        vstd::arithmetic::power2::lemma2_to64();
        value_proofs::lemma_dy_scale(dk_min);
        value_proofs::lemma_dy_scale(dk_max);
        assert(real_dy(dk_min) == k_min as real && real_dy(dk_max) == k_max as real)
            by (nonlinear_arith)
            requires
                two(0) == 1real,
                real_dy(dk_min) == (k_min as real) * two(0),
                real_dy(dk_max) == (k_max as real) * two(0),
        ;
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(lo1),
            rat_mul(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(lo2),
            rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_lo)),
        );
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(hi1),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_hi)),
            dy_to_rat(hi2),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_lo));
        lemma_rat_mul_real(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_lo));
        lemma_rat_mul_real(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_hi));
        lemma_rat_mul_real(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_hi));
        lemma_rat_mul_real(dy_to_rat(dk_max), dy_to_rat(b.env.mag_hi));
        lemma_rat_mul_real(dy_to_rat(dk_max), dy_to_rat(b.conc_mag_hi));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_lo)));
        lemma_rat_le_real(rat_mul(dy_to_rat(dk_min), dy_to_rat(b.env.ideal_hi)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.ideal_hi)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.mag_hi)), dy_to_rat(mag_hi));
        lemma_rat_le_real(
            rat_mul(dy_to_rat(dk_max), dy_to_rat(b.conc_mag_hi)),
            dy_to_rat(conc_mag_hi),
        );
        if !b.exact_zero_err {
            lemma_rat_mul_real(dy_to_rat(dk_max), dy_to_rat(b.env.max_abs_err));
            lemma_rat_le_real(
                rat_mul(dy_to_rat(dk_max), dy_to_rat(b.env.max_abs_err)),
                dy_to_rat(err),
            );
        }
        assert forall|n: int, vc: Value, vi: Value|
            k_min as int <= n <= k_max as int && #[trigger] abs_sum_scaled(
                b,
                n,
                vc,
                vi,
            ) implies abs_real_sound(
            AbsReal { env, conc_mag_hi, exact_zero_err: b.exact_zero_err },
            vc,
            vi,
        ) by {
            let qc = Quantity::read(vc)->Some_0;
            let qi = Quantity::read(vi)->Some_0;
            let nr = n as real;
            assert(real_dy(lo) <= nr * real_dy(b.env.ideal_lo) && nr * real_dy(b.env.ideal_hi)
                <= real_dy(hi)) by (nonlinear_arith)
                requires
                    ((k_min as real) <= nr) && (nr <= (k_max as real)),
                    real_dy(lo) <= (k_min as real) * real_dy(b.env.ideal_lo),
                    real_dy(lo) <= (k_max as real) * real_dy(b.env.ideal_lo),
                    (k_min as real) * real_dy(b.env.ideal_hi) <= real_dy(hi),
                    (k_max as real) * real_dy(b.env.ideal_hi) <= real_dy(hi),
            ;
            assert(nr * real_dy(b.env.mag_hi) <= real_dy(mag_hi) && nr * real_dy(b.conc_mag_hi)
                <= real_dy(conc_mag_hi)) by (nonlinear_arith)
                requires
                    0real <= nr <= k_max as real,
                    real_dy(b.env.mag_hi) >= 0real,
                    real_dy(b.conc_mag_hi) >= 0real,
                    (k_max as real) * real_dy(b.env.mag_hi) <= real_dy(mag_hi),
                    (k_max as real) * real_dy(b.conc_mag_hi) <= real_dy(conc_mag_hi),
            ;
            cut_proofs::lemma_point(real_dy(lo));
            cut_proofs::lemma_point(real_dy(hi));
            cut_proofs::lemma_point(nr * real_dy(b.env.ideal_lo));
            cut_proofs::lemma_point(nr * real_dy(b.env.ideal_hi));
            limits_proofs::lemma_point_order(real_dy(lo), nr * real_dy(b.env.ideal_lo));
            limits_proofs::lemma_point_order(nr * real_dy(b.env.ideal_hi), real_dy(hi));
            lemma_cut_in_range_iff(
                qi.x,
                nr * real_dy(b.env.ideal_lo),
                nr * real_dy(b.env.ideal_hi),
            );
            lemma_cut_in_range_iff(qi.x, real_dy(lo), real_dy(hi));
            cut_proofs::lemma_point(nr * real_dy(b.env.mag_hi));
            cut_proofs::lemma_point(real_dy(mag_hi));
            limits_proofs::lemma_point_order(nr * real_dy(b.env.mag_hi), real_dy(mag_hi));
            lemma_cut_in_range_iff(qi.mag, 0real, real_dy(mag_hi));
            cut_proofs::lemma_point(nr * real_dy(b.conc_mag_hi));
            cut_proofs::lemma_point(real_dy(conc_mag_hi));
            limits_proofs::lemma_point_order(nr * real_dy(b.conc_mag_hi), real_dy(conc_mag_hi));
            if b.exact_zero_err {
                lemma_cut_self_sub_zero(qi.x);
            } else {
                assert(nr * real_dy(b.env.max_abs_err) <= real_dy(err)) by (nonlinear_arith)
                    requires
                        0real <= nr <= k_max as real,
                        real_dy(b.env.max_abs_err) >= 0real,
                        (k_max as real) * real_dy(b.env.max_abs_err) <= real_dy(err),
                ;
                cut_proofs::lemma_point(nr * real_dy(b.env.max_abs_err));
                cut_proofs::lemma_point(real_dy(err));
                limits_proofs::lemma_point_order(nr * real_dy(b.env.max_abs_err), real_dy(err));
            }
            lemma_flat_env_sound(env, qc.x, qi.x, qi.mag);
        };
    }
    Some(AbsReal { env, conc_mag_hi, exact_zero_err: b.exact_zero_err })
}

} // verus!
