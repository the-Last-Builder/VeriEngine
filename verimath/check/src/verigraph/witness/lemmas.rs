//! Core dyadic/rational/Cut interval lemmas and witness data types.
use super::super::compose::*;
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::construct::*;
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
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};

/// Concrete bit-pattern assignment for one external input/state buffer.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) enum BufPattern {
    Const { bits: u64, val: CoreDy },
    AxisTwo { axis: u32, bits0: u64, val0: CoreDy, bits1: u64, val1: CoreDy },
}

/// Complete concrete witness input for `ref_spec`.
pub(crate) struct WitnessInput {
    pub dims: Vec<u64>,
    pub scalars: Vec<(u64, CoreDy)>,
    pub buffers: Vec<BufPattern>,
}

/// Sound value enclosure produced by the concrete interval evaluator.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) enum EvalVal {
    Bool(bool),
    Int(i128),
    Real(CoreValueRange),
}

// ============================================================================
// CoreDy / Real / Cut Bridge Lemmas
// ============================================================================
pub(crate) proof fn lemma_dy_le_real(a: CoreDy, b: CoreDy)
    requires
        rat_le(dy_to_rat(a), dy_to_rat(b)),
    ensures
        real_dy(a) <= real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = dy_to_rat(a);
    let rb = dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num as real) / (ra.den as real) <= (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) <= rb.num * (ra.den as int),
    ;
}

pub(crate) proof fn lemma_dy_lt_real(a: CoreDy, b: CoreDy)
    requires
        rat_lt(dy_to_rat(a), dy_to_rat(b)),
    ensures
        real_dy(a) < real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = dy_to_rat(a);
    let rb = dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num as real) / (ra.den as real) < (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) < rb.num * (ra.den as int),
    ;
}

pub(crate) proof fn lemma_rat_real(r: SpecRat) -> (x: real)
    requires
        rat_wf(r),
    ensures
        x == (r.num as real) / (r.den as real),
{
    (r.num as real) / (r.den as real)
}

pub(crate) proof fn lemma_rat_add_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_add(a, b).num as real) / (rat_add(a, b).den as real) == (a.num as real) / (
        a.den as real) + (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num * (b.den as int) + b.num * (a.den as int)) as real / ((a.den * b.den) as real)
        == (a.num as real) / (a.den as real) + (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_sub_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_sub(a, b).num as real) / (rat_sub(a, b).den as real) == (a.num as real) / (
        a.den as real) - (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num * (b.den as int) - b.num * (a.den as int)) as real / ((a.den * b.den) as real)
        == (a.num as real) / (a.den as real) - (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_mul_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_mul(a, b).num as real) / (rat_mul(a, b).den as real) == ((a.num as real) / (
        a.den as real)) * ((b.num as real) / (b.den as real)),
{
    number_proofs::lemma_rat_defs(a, b);
    assert(((a.num * b.num) as real) / ((a.den * b.den) as real) == ((a.num as real) / (
    a.den as real)) * ((b.num as real) / (b.den as real))) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_le_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_le(a, b),
    ensures
        (a.num as real) / (a.den as real) <= (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num as real) / (a.den as real) <= (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
            a.num * (b.den as int) <= b.num * (a.den as int),
    ;
}

pub(crate) proof fn lemma_cut_in_range_iff(x: Cut, lo: real, hi: real)
    requires
        x.wf(),
    ensures
        (!x.below(lo) <==> Cut::point(lo).le(x)),
        (!x.above(hi) <==> x.le(Cut::point(hi))),
{
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    if !x.below(lo) {
        assert forall|q: real| Cut::point(lo).above(q) implies x.above(q) by {
            if !x.above(q) {
                assert(q < lo && !x.above(q));
                assert(x.below(lo));
            }
        };
    } else {
        let r = choose|r: real| r < lo && !x.above(r);
        assert(Cut::point(lo).above(r) && !x.above(r));
    }
    if !x.above(hi) {
        assert forall|q: real| x.above(q) implies Cut::point(hi).above(q) by {
            cut_proofs::lemma_separate(x, q, hi);
        };
    } else {
        assert(x.above(hi) && !Cut::point(hi).above(hi));
    }
}

pub(crate) proof fn lemma_cut_disjoint_ranges(
    x: Cut,
    y: Cut,
    lo1: real,
    hi1: real,
    lo2: real,
    hi2: real,
)
    requires
        x.wf(),
        y.wf(),
        !x.below(lo1),
        !x.above(hi1),
        !y.below(lo2),
        !y.above(hi2),
        hi1 < lo2 || hi2 < lo1,
    ensures
        x != y,
{
    lemma_cut_in_range_iff(x, lo1, hi1);
    lemma_cut_in_range_iff(y, lo2, hi2);
    cut_proofs::lemma_point(hi1);
    cut_proofs::lemma_point(lo2);
    cut_proofs::lemma_point(hi2);
    cut_proofs::lemma_point(lo1);
    if x == y {
        if hi1 < lo2 {
            assert(Cut::point(lo2).above(hi1));
            assert(y.above(hi1));
            assert(!x.above(hi1));
        } else {
            assert(Cut::point(lo1).above(hi2));
            assert(x.above(hi2));
            assert(!y.above(hi2));
        }
    }
}

// ============================================================================
// Verified Concrete Dyadic Interval Evaluator (`eval_interval_node`)
// ============================================================================
pub(crate) open spec fn eval_val_matches(ev: EvalVal, v: Value) -> bool {
    match ev {
        EvalVal::Bool(b) => v == Value::Bool(b),
        EvalVal::Int(i) => v == Value::Int(i as int),
        EvalVal::Real(r) => match Quantity::read(v) {
            Some(q) => q.valid() && !q.x.below(real_dy(r.lo)) && !q.x.above(real_dy(r.hi)),
            None => false,
        },
    }
}

pub(crate) open spec fn eval_locals_match(ev_locals: Seq<EvalVal>, locals: Seq<Value>) -> bool {
    &&& ev_locals.len() == locals.len()
    &&& forall|d: int|
        0 <= d < ev_locals.len() ==> eval_val_matches(
            #[trigger] ev_locals[ev_locals.len() - 1 - d],
            locals[d],
        )
}

pub(crate) open spec fn coords_seq(coords: Seq<u64>) -> Seq<int> {
    Seq::new(coords.len(), |i: int| coords[i] as int)
}

/// Dyadic binary-search enclosure of `1 / sqrt(x)` for `x in [lo, hi]` with `lo > 0`.
pub(crate) fn dy_rsqrt_interval(lo: CoreDy, hi: CoreDy) -> (res: Option<CoreValueRange>)
    requires
        rat_lt(rat_zero(), dy_to_rat(lo)),
        rat_le(dy_to_rat(lo), dy_to_rat(hi)),
    ensures
        res is Some ==> {
            let r = res->Some_0;
            &&& rat_lt(rat_zero(), dy_to_rat(r.lo))
            &&& rat_le(dy_to_rat(r.lo), dy_to_rat(r.hi))
            &&& forall|x: Cut|
                x.wf() && !x.below(real_dy(lo)) && !x.above(real_dy(hi)) ==> {
                    let y = Cut::point(1real).div(x.sqrt());
                    &&& y.wf()
                    &&& !y.below(real_dy(r.lo))
                    &&& !y.above(real_dy(r.hi))
                }
        },
{
    let one = core_dy_one();
    let zero = core_dy_zero();
    // Initial coarse lower bracket `l` with `l^2 * hi <= 1` and upper bracket `u` with `u^2 * lo >= 1`.
    let mut l = CoreDy { m: 1, e: -64 };
    let mut u = CoreDy { m: 1, e: 64 };
    if !dy_le(l, u) || !dy_lt(zero, l) {
        return None;
    }
    let l2 = dy_mul_up(l, l)?;
    let l2hi = dy_mul_up(l2, hi)?;
    if !dy_le(l2hi, one) {
        return None;
    }
    let u2 = dy_mul_down(u, u)?;
    let u2lo = dy_mul_down(u2, lo)?;
    if !dy_le(one, u2lo) {
        return None;
    }
    proof {
        lemma_dy_zero_one_rat();
        lemma_rat_order_props(rat_zero(), dy_to_rat(lo));
        lemma_rat_le_trans(rat_zero(), dy_to_rat(lo), dy_to_rat(hi));
        lemma_rat_mul_le_nonneg(dy_to_rat(hi), rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(l2));
        lemma_rat_le_trans(
            rat_mul(rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(hi)),
            rat_mul(dy_to_rat(l2), dy_to_rat(hi)),
            dy_to_rat(l2hi),
        );
        lemma_rat_le_trans(
            rat_mul(rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(hi)),
            dy_to_rat(l2hi),
            rat_one(),
        );
        lemma_rat_mul_le_nonneg(dy_to_rat(lo), dy_to_rat(u2), rat_mul(dy_to_rat(u), dy_to_rat(u)));
        lemma_rat_le_trans(
            dy_to_rat(u2lo),
            rat_mul(dy_to_rat(u2), dy_to_rat(lo)),
            rat_mul(rat_mul(dy_to_rat(u), dy_to_rat(u)), dy_to_rat(lo)),
        );
        lemma_rat_le_trans(
            rat_one(),
            dy_to_rat(u2lo),
            rat_mul(rat_mul(dy_to_rat(u), dy_to_rat(u)), dy_to_rat(lo)),
        );
    }
    // Refine `l` upward (`r_lo`) so `l^2 * hi <= 1` by bisection on `[l, u]`.
    let mut r_lo = l;
    let mut hi_bound_for_lo = u;
    let mut iter: u32 = 0;
    while iter < 120
        invariant
            rat_lt(rat_zero(), dy_to_rat(lo)),
            rat_le(rat_zero(), dy_to_rat(lo)),
            rat_le(dy_to_rat(lo), dy_to_rat(hi)),
            rat_le(rat_zero(), dy_to_rat(hi)),
            dy_to_rat(one) == rat_one(),
            dy_to_rat(zero) == rat_zero(),
            rat_lt(rat_zero(), dy_to_rat(r_lo)),
            rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
            rat_le(dy_to_rat(r_lo), dy_to_rat(hi_bound_for_lo)),
            rat_le(dy_to_rat(hi_bound_for_lo), dy_to_rat(u)),
            iter <= 120,
        decreases 120 - iter,
    {
        let sum = match dy_add_down(r_lo, hi_bound_for_lo) {
            Some(v) => v,
            None => break,
        };
        let half = CoreDy { m: 1, e: -1 };
        let mid = match dy_mul_down(sum, half) {
            Some(v) => v,
            None => break,
        };
        let mid_c = match dy_cap_down(mid, 64) {
            Some(v) => v,
            None => break,
        };
        if !dy_lt(zero, mid_c) || !dy_lt(r_lo, mid_c) || !dy_lt(mid_c, hi_bound_for_lo) {
            break;
        }
        let m2 = match dy_mul_up(mid_c, mid_c) {
            Some(v) => v,
            None => break,
        };
        let m2hi = match dy_mul_up(m2, hi) {
            Some(v) => v,
            None => break,
        };
        if dy_le(m2hi, one) {
            proof {
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo));
                lemma_rat_mul_le_nonneg(
                    dy_to_rat(hi),
                    rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)),
                    dy_to_rat(m2),
                );
                lemma_rat_le_trans(
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(hi)),
                    rat_mul(dy_to_rat(m2), dy_to_rat(hi)),
                    dy_to_rat(m2hi),
                );
                lemma_rat_le_trans(
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(hi)),
                    dy_to_rat(m2hi),
                    rat_one(),
                );
            }
            r_lo = mid_c;
        } else {
            proof {
                lemma_rat_order_props(dy_to_rat(r_lo), dy_to_rat(mid_c));
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo));
                lemma_rat_le_trans(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo), dy_to_rat(u));
            }
            hi_bound_for_lo = mid_c;
        }
        iter += 1;
    }

    // Refine `u` downward (`r_hi`) so `u^2 * lo >= 1` by bisection on `[r_lo, u]`.
    proof {
        lemma_rat_le_trans(dy_to_rat(r_lo), dy_to_rat(hi_bound_for_lo), dy_to_rat(u));
    }
    let mut lo_bound_for_hi = r_lo;
    let mut r_hi = u;
    let mut iter2: u32 = 0;
    while iter2 < 120
        invariant
            rat_lt(rat_zero(), dy_to_rat(lo)),
            rat_le(rat_zero(), dy_to_rat(lo)),
            rat_le(dy_to_rat(lo), dy_to_rat(hi)),
            dy_to_rat(one) == rat_one(),
            dy_to_rat(zero) == rat_zero(),
            rat_lt(rat_zero(), dy_to_rat(r_lo)),
            rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
            rat_le(dy_to_rat(r_lo), dy_to_rat(lo_bound_for_hi)),
            rat_le(dy_to_rat(lo_bound_for_hi), dy_to_rat(r_hi)),
            rat_le(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo))),
            iter2 <= 120,
        decreases 120 - iter2,
    {
        let sum = match dy_add_up(lo_bound_for_hi, r_hi) {
            Some(v) => v,
            None => break,
        };
        let half = CoreDy { m: 1, e: -1 };
        let mid = match dy_mul_up(sum, half) {
            Some(v) => v,
            None => break,
        };
        let mid_c = match dy_cap_up(mid, 64) {
            Some(v) => v,
            None => break,
        };
        if !dy_lt(lo_bound_for_hi, mid_c) || !dy_lt(mid_c, r_hi) {
            break;
        }
        let m2 = match dy_mul_down(mid_c, mid_c) {
            Some(v) => v,
            None => break,
        };
        let m2lo = match dy_mul_down(m2, lo) {
            Some(v) => v,
            None => break,
        };
        if dy_le(one, m2lo) {
            proof {
                lemma_rat_order_props(dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
                lemma_rat_mul_le_nonneg(
                    dy_to_rat(lo),
                    dy_to_rat(m2),
                    rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)),
                );
                lemma_rat_le_trans(
                    dy_to_rat(m2lo),
                    rat_mul(dy_to_rat(m2), dy_to_rat(lo)),
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(lo)),
                );
                lemma_rat_le_trans(
                    rat_one(),
                    dy_to_rat(m2lo),
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(lo)),
                );
            }
            r_hi = mid_c;
        } else {
            proof {
                lemma_rat_order_props(dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(r_hi));
                lemma_rat_le_trans(dy_to_rat(r_lo), dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
            }
            lo_bound_for_hi = mid_c;
        }
        iter2 += 1;
    }

    if !dy_lt(zero, r_lo) || !dy_le(r_lo, r_hi) {
        return None;
    }
    proof {
        assert forall|x: Cut| x.wf() && !x.below(real_dy(lo)) && !x.above(real_dy(hi)) implies {
            let y = Cut::point(1real).div(x.sqrt());
            &&& y.wf()
            &&& !y.below(real_dy(r_lo))
            &&& !y.above(real_dy(r_hi))
        } by {
            lemma_rsqrt_cut_bounds(x, lo, hi, r_lo, r_hi);
        };
    }
    Some(CoreValueRange { lo: r_lo, hi: r_hi })
}

pub(super) proof fn lemma_rsqrt_cut_bounds(
    x: Cut,
    lo: CoreDy,
    hi: CoreDy,
    r_lo: CoreDy,
    r_hi: CoreDy,
)
    requires
        x.wf(),
        rat_lt(rat_zero(), dy_to_rat(lo)),
        rat_le(dy_to_rat(lo), dy_to_rat(hi)),
        rat_lt(rat_zero(), dy_to_rat(r_lo)),
        rat_le(dy_to_rat(r_lo), dy_to_rat(r_hi)),
        rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
        rat_le(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo))),
        !x.below(real_dy(lo)),
        !x.above(real_dy(hi)),
    ensures
        ({
            let y = Cut::point(1real).div(x.sqrt());
            &&& y.wf()
            &&& !y.below(real_dy(r_lo))
            &&& !y.above(real_dy(r_hi))
        }),
{
    let rlo = real_dy(lo);
    let rhi = real_dy(hi);
    let qlo = real_dy(r_lo);
    let qhi = real_dy(r_hi);
    lemma_dy_zero_one_rat();
    lemma_dy_lt_real(CoreDy { m: 0, e: 0 }, lo);
    lemma_dy_le_real(lo, hi);
    lemma_dy_lt_real(CoreDy { m: 0, e: 0 }, r_lo);
    lemma_dy_le_real(r_lo, r_hi);
    lemma_real_dy_mul_two(0, 0);
    lemma_rat_mul_real(dy_to_rat(r_lo), dy_to_rat(r_lo));
    lemma_rat_mul_real(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi));
    lemma_rat_le_real(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one());
    lemma_rat_mul_real(dy_to_rat(r_hi), dy_to_rat(r_hi));
    lemma_rat_mul_real(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo));
    lemma_rat_le_real(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo)));
    assert(rlo > 0real && rlo <= rhi && qlo > 0real && qlo <= qhi);
    assert(qlo * qlo * rhi <= 1real && 1real <= qhi * qhi * rlo);

    // Show `x.above(0real)` and `y == x.reciprocal().sqrt()`.
    lemma_cut_in_range_iff(x, rlo, rhi);
    cut_proofs::lemma_point(rlo);
    assert(Cut::point(rlo).above(0real));
    assert(x.above(0real));
    assert(x.nonnegative()) by {
        cut_proofs::lemma_point(0real);
        assert forall|q: real| Cut::point(0real).above(q) implies x.above(q) by {};
    };
    lemma_sqrt(x);
    lemma_reciprocal(x);
    lemma_sqrt(x.reciprocal());
    let sx = x.sqrt();
    let rx = x.reciprocal();
    let srx = rx.sqrt();
    // Show `sx != Cut::point(0real)` and `Cut::point(1real).div(sx) == srx`.
    assert(sx.above(0real)) by {
        lemma_square_order(sx, 0real);
        assert(0real * 0real == 0real);
    };
    cut_proofs::lemma_point(0real);
    assert(sx != Cut::point(0real));
    cut_proofs::lemma_point(1real);
    let y = Cut::point(1real).div(sx);
    lemma_div(Cut::point(1real), sx);
    // `(sx * srx)^2 == sx^2 * srx^2 == x * (1/x) == 1 == 1^2`, so `sx * srx == 1`, hence `y == srx`.
    lemma_mul(sx, srx);
    lemma_mul(sx, sx);
    lemma_mul(srx, srx);
    let p = sx.mul(srx);
    assert(p.nonnegative());
    lemma_mul(p, p);
    lemma_mul_assoc(sx, srx, p);
    lemma_mul_assoc(srx, sx, srx);
    lemma_mul(srx, sx);
    lemma_mul_assoc(sx, srx, srx);
    lemma_mul_assoc(sx, sx, srx.mul(srx));
    reveal(Cut::mul);
    assert(srx.mul(p) == (srx.mul(sx)).mul(srx));
    assert((srx.mul(sx)).mul(srx) == (sx.mul(srx)).mul(srx));
    assert((sx.mul(srx)).mul(srx) == sx.mul(srx.mul(srx)));
    assert(p.mul(p) == sx.mul(srx.mul(p)));
    assert(p.mul(p) == sx.mul(sx.mul(srx.mul(srx))));
    assert(p.mul(p) == (sx.mul(sx)).mul(srx.mul(srx)));
    assert(sx.mul(sx) == sx.product(sx));
    assert(srx.mul(srx) == srx.product(srx));
    assert(sx.mul(sx) == x);
    assert(srx.mul(srx) == rx);
    assert(x.mul(rx) == Cut::point(1real));
    assert(p.product(p) == p.mul(p));
    assert(p.product(p) == Cut::point(1real));
    lemma_sqrt(Cut::point(1real));
    lemma_mul_points(1real, 1real);
    assert(Cut::point(1real).product(Cut::point(1real)) == Cut::point(1real));
    assert(p == Cut::point(1real));
    // Now `y.mul(sx) == 1 == srx.mul(sx)` => `y == srx` via `lemma_div_cancel` / multiplying by `srx`.
    lemma_mul_assoc(y, sx, srx);
    lemma_mul_one(y);
    lemma_mul_one(srx);
    assert(y == srx);

    // Apply `lemma_inverse_root_order` at `qlo` and `qhi`.
    lemma_inverse_root_order(x, qlo);
    lemma_inverse_root_order(x, qhi);
    assert(rhi <= 1real / (qlo * qlo)) by (nonlinear_arith)
        requires
            qlo > 0real,
            qlo * qlo * rhi <= 1real,
    ;
    assert(1real / (qhi * qhi) <= rlo) by (nonlinear_arith)
        requires
            qhi > 0real,
            1real <= qhi * qhi * rlo,
    ;
    // `!x.above(rhi)` and `rhi <= 1/(qlo^2)` => `!x.above(1/(qlo^2))` => `!srx.below(qlo)`.
    assert(!x.above(1real / (qlo * qlo))) by {
        if x.above(1real / (qlo * qlo)) {
            if rhi < 1real / (qlo * qlo) {
                assert(x.above(rhi));
            }
        }
    };
    // `!x.below(rlo)` and `1/(qhi^2) <= rlo` => `!x.below(1/(qhi^2))` => `!srx.above(qhi)`.
    assert(!x.below(1real / (qhi * qhi))) by {
        if x.below(1real / (qhi * qhi)) {
            let r = choose|r: real| r < 1real / (qhi * qhi) && !x.above(r);
            assert(r < rlo && !x.above(r));
            assert(x.below(rlo));
        }
    };
}

// ============================================================================
// Modular Interval Helpers (Add, Sub, Mul, Div, Neg, Abs, Rsqrt)
// ============================================================================
pub(super) proof fn lemma_cut_interval_add(
    a: Cut,
    b: Cut,
    r1: CoreValueRange,
    r2: CoreValueRange,
    lo: CoreDy,
    hi: CoreDy,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(real_dy(r1.lo)),
        !a.above(real_dy(r1.hi)),
        !b.below(real_dy(r2.lo)),
        !b.above(real_dy(r2.hi)),
        rat_le(dy_to_rat(lo), rat_add(dy_to_rat(r1.lo), dy_to_rat(r2.lo))),
        rat_le(rat_add(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi)),
    ensures
        a.add(b).wf(),
        !a.add(b).below(real_dy(lo)),
        !a.add(b).above(real_dy(hi)),
{
    lemma_add(a, b);
    lemma_cut_in_range_iff(a, real_dy(r1.lo), real_dy(r1.hi));
    lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(r1.lo));
    cut_proofs::lemma_point(real_dy(r1.hi));
    cut_proofs::lemma_point(real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    lemma_add_points(real_dy(r1.lo), real_dy(r2.lo));
    lemma_add_points(real_dy(r1.hi), real_dy(r2.hi));
    lemma_add_order(Cut::point(real_dy(r1.lo)), a, Cut::point(real_dy(r2.lo)));
    lemma_add_order(Cut::point(real_dy(r2.lo)), b, a);
    lemma_add(Cut::point(real_dy(r2.lo)), a);
    lemma_add(b, a);
    lemma_add_order(a, Cut::point(real_dy(r1.hi)), b);
    lemma_add_order(b, Cut::point(real_dy(r2.hi)), Cut::point(real_dy(r1.hi)));
    lemma_add(b, Cut::point(real_dy(r1.hi)));
    lemma_add(Cut::point(real_dy(r2.hi)), Cut::point(real_dy(r1.hi)));
    lemma_rat_add_real(dy_to_rat(r1.lo), dy_to_rat(r2.lo));
    lemma_rat_add_real(dy_to_rat(r1.hi), dy_to_rat(r2.hi));
    lemma_rat_le_real(dy_to_rat(lo), rat_add(dy_to_rat(r1.lo), dy_to_rat(r2.lo)));
    lemma_rat_le_real(rat_add(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi));
    limits_proofs::lemma_point_order(real_dy(lo), real_dy(r1.lo) + real_dy(r2.lo));
    limits_proofs::lemma_point_order(real_dy(r1.hi) + real_dy(r2.hi), real_dy(hi));
    lemma_cut_in_range_iff(a.add(b), real_dy(lo), real_dy(hi));
}

pub(crate) proof fn lemma_cut_neg_le(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.le(y),
    ensures
        y.neg().le(x.neg()),
{
    lemma_neg(x);
    lemma_neg(y);
    assert forall|q: real| y.neg().above(q) implies x.neg().above(q) by {
        lemma_neg_order(y, q);
        lemma_neg_order(x, q);
        assert(y.below(-q));
        let r = choose|r: real| r < -q && !y.above(r);
        assert(!x.above(r));
        assert(x.below(-q));
    };
}

pub(super) proof fn lemma_cut_interval_sub(
    a: Cut,
    b: Cut,
    r1: CoreValueRange,
    r2: CoreValueRange,
    lo: CoreDy,
    hi: CoreDy,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(real_dy(r1.lo)),
        !a.above(real_dy(r1.hi)),
        !b.below(real_dy(r2.lo)),
        !b.above(real_dy(r2.hi)),
        rat_le(dy_to_rat(lo), rat_sub(dy_to_rat(r1.lo), dy_to_rat(r2.hi))),
        rat_le(rat_sub(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi)),
    ensures
        a.sub(b).wf(),
        !a.sub(b).below(real_dy(lo)),
        !a.sub(b).above(real_dy(hi)),
{
    lemma_sub(a, b);
    lemma_neg(b);
    lemma_cut_in_range_iff(a, real_dy(r1.lo), real_dy(r1.hi));
    lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r2.hi));
    lemma_add_points(real_dy(r2.lo), 0real);
    lemma_add_points(real_dy(r2.hi), 0real);
    lemma_cut_neg_le(Cut::point(real_dy(r2.lo)), b);
    lemma_cut_neg_le(b, Cut::point(real_dy(r2.hi)));
    cut_proofs::lemma_point(-real_dy(r2.hi));
    cut_proofs::lemma_point(-real_dy(r2.lo));
    lemma_cut_in_range_iff(b.neg(), -real_dy(r2.hi), -real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r1.lo));
    cut_proofs::lemma_point(real_dy(r1.hi));
    lemma_add_points(real_dy(r1.lo), -real_dy(r2.hi));
    lemma_add_points(real_dy(r1.hi), -real_dy(r2.lo));
    lemma_add_order(Cut::point(real_dy(r1.lo)), a, Cut::point(-real_dy(r2.hi)));
    lemma_add_order(Cut::point(-real_dy(r2.hi)), b.neg(), a);
    lemma_add(Cut::point(-real_dy(r2.hi)), a);
    lemma_add(b.neg(), a);
    lemma_add_order(a, Cut::point(real_dy(r1.hi)), b.neg());
    lemma_add_order(b.neg(), Cut::point(-real_dy(r2.lo)), Cut::point(real_dy(r1.hi)));
    lemma_add(b.neg(), Cut::point(real_dy(r1.hi)));
    lemma_add(Cut::point(-real_dy(r2.lo)), Cut::point(real_dy(r1.hi)));
    lemma_rat_sub_real(dy_to_rat(r1.lo), dy_to_rat(r2.hi));
    lemma_rat_sub_real(dy_to_rat(r1.hi), dy_to_rat(r2.lo));
    lemma_rat_le_real(dy_to_rat(lo), rat_sub(dy_to_rat(r1.lo), dy_to_rat(r2.hi)));
    lemma_rat_le_real(rat_sub(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    limits_proofs::lemma_point_order(real_dy(lo), real_dy(r1.lo) - real_dy(r2.hi));
    limits_proofs::lemma_point_order(real_dy(r1.hi) - real_dy(r2.lo), real_dy(hi));
    lemma_cut_in_range_iff(a.sub(b), real_dy(lo), real_dy(hi));
}

pub(crate) proof fn lemma_cut_mul_endpoints(
    a: Cut,
    b: Cut,
    a_lo: real,
    a_hi: real,
    b_lo: real,
    b_hi: real,
    lo: real,
    hi: real,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(a_lo),
        !a.above(a_hi),
        !b.below(b_lo),
        !b.above(b_hi),
        lo <= a_lo * b_lo && lo <= a_lo * b_hi && lo <= a_hi * b_lo && lo <= a_hi * b_hi,
        a_lo * b_lo <= hi && a_lo * b_hi <= hi && a_hi * b_lo <= hi && a_hi * b_hi <= hi,
    ensures
        a.mul(b).wf(),
        !a.mul(b).below(lo),
        !a.mul(b).above(hi),
{
    lemma_mul(a, b);
    lemma_cut_in_range_iff(a, a_lo, a_hi);
    lemma_cut_in_range_iff(b, b_lo, b_hi);
    cut_proofs::lemma_point(a_lo);
    cut_proofs::lemma_point(a_hi);
    cut_proofs::lemma_point(b_lo);
    cut_proofs::lemma_point(b_hi);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    cut_proofs::lemma_point(0real);
    // Case-split on the signs of `a` and `b` using `lemma_mul_order` on nonnegative factors.
    if b.nonnegative() {
        lemma_mul_order(Cut::point(a_lo), a, b);
        lemma_mul_order(a, Cut::point(a_hi), b);
    } else {
        lemma_neg(b);
        cut_proofs::lemma_order(Cut::point(0real), b);
        lemma_sub_order(Cut::point(0real), b);
        lemma_add(Cut::point(0real), b.neg());
        lemma_add_zero(b.neg());
        assert(Cut::point(0real).sub(b) == b.neg());
        assert(b.neg().nonnegative());
        lemma_mul_order(Cut::point(a_lo), a, b.neg());
        lemma_mul_order(a, Cut::point(a_hi), b.neg());
        lemma_mul(Cut::point(a_lo), b);
        lemma_mul(Cut::point(a_hi), b);
        lemma_mul_neg(Cut::point(a_lo), b);
        lemma_mul_neg(a, b);
        lemma_mul_neg(Cut::point(a_hi), b);
        lemma_neg(Cut::point(a_lo).mul(b));
        lemma_neg(a.mul(b));
        lemma_neg(Cut::point(a_hi).mul(b));
        lemma_cut_neg_le(Cut::point(a_lo).mul(b).neg(), a.mul(b).neg());
        lemma_cut_neg_le(a.mul(b).neg(), Cut::point(a_hi).mul(b).neg());
    }
    // Now `a*b` lies between `Cut::point(a_lo)*b` and `Cut::point(a_hi)*b`.
    // Each of those lies between the 4 products `a_i * b_j`.
    lemma_mul_point_bounds(a_lo, b, b_lo, b_hi, lo, hi);
    lemma_mul_point_bounds(a_hi, b, b_lo, b_hi, lo, hi);
    lemma_cut_in_range_iff(a.mul(b), lo, hi);
}

pub(super) proof fn lemma_mul_point_bounds(
    c: real,
    b: Cut,
    b_lo: real,
    b_hi: real,
    lo: real,
    hi: real,
)
    requires
        b.wf(),
        !b.below(b_lo),
        !b.above(b_hi),
        lo <= c * b_lo && lo <= c * b_hi,
        c * b_lo <= hi && c * b_hi <= hi,
    ensures
        Cut::point(lo).le(Cut::point(c).mul(b)),
        Cut::point(c).mul(b).le(Cut::point(hi)),
{
    lemma_cut_in_range_iff(b, b_lo, b_hi);
    cut_proofs::lemma_point(c);
    cut_proofs::lemma_point(b_lo);
    cut_proofs::lemma_point(b_hi);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    lemma_mul(Cut::point(c), b);
    lemma_mul_points(c, b_lo);
    lemma_mul_points(c, b_hi);
    if c >= 0real {
        assert(Cut::point(c).nonnegative());
        lemma_mul_order(Cut::point(b_lo), b, Cut::point(c));
        lemma_mul_order(b, Cut::point(b_hi), Cut::point(c));
        lemma_mul(Cut::point(b_lo), Cut::point(c));
        lemma_mul(Cut::point(b_hi), Cut::point(c));
        limits_proofs::lemma_point_order(lo, c * b_lo);
        limits_proofs::lemma_point_order(c * b_hi, hi);
    } else {
        cut_proofs::lemma_point(-c);
        assert(Cut::point(-c).nonnegative());
        lemma_add_points(c, 0real);
        assert(Cut::point(c).neg() == Cut::point(-c));
        lemma_mul_order(Cut::point(b_lo), b, Cut::point(-c));
        lemma_mul_order(b, Cut::point(b_hi), Cut::point(-c));
        lemma_mul(Cut::point(b_lo), Cut::point(-c));
        lemma_mul(Cut::point(b_hi), Cut::point(-c));
        lemma_mul(b, Cut::point(-c));
        lemma_mul(Cut::point(c), Cut::point(b_lo));
        lemma_mul(Cut::point(c), Cut::point(b_hi));
        lemma_mul_neg(Cut::point(c), b);
        lemma_mul_neg(Cut::point(c), Cut::point(b_lo));
        lemma_mul_neg(Cut::point(c), Cut::point(b_hi));
        lemma_neg(Cut::point(c).mul(b));
        lemma_neg(Cut::point(c).mul(Cut::point(b_lo)));
        lemma_neg(Cut::point(c).mul(Cut::point(b_hi)));
        lemma_cut_neg_le(Cut::point(c).mul(Cut::point(b_lo)).neg(), Cut::point(c).mul(b).neg());
        lemma_cut_neg_le(Cut::point(c).mul(b).neg(), Cut::point(c).mul(Cut::point(b_hi)).neg());
        limits_proofs::lemma_point_order(lo, c * b_hi);
        limits_proofs::lemma_point_order(c * b_lo, hi);
    }
}

pub(super) fn interval_add(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.add(b).wf() && !a.add(b).below(real_dy(r.lo)) && !a.add(b).above(real_dy(r.hi))
            },
{
    let lo = dy_add_down(r1.lo, r2.lo)?;
    let hi = dy_add_up(r1.hi, r2.hi)?;
    proof {
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.add(b).wf() && !a.add(b).below(real_dy(lo))
            && !a.add(b).above(real_dy(hi)) by {
            lemma_cut_interval_add(a, b, r1, r2, lo, hi);
        };
    }
    Some(CoreValueRange { lo, hi })
}

pub(super) fn interval_sub(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.sub(b).wf() && !a.sub(b).below(real_dy(r.lo)) && !a.sub(b).above(real_dy(r.hi))
            },
{
    let lo = dy_sub_down(r1.lo, r2.hi)?;
    let hi = dy_sub_up(r1.hi, r2.lo)?;
    proof {
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.sub(b).wf() && !a.sub(b).below(real_dy(lo))
            && !a.sub(b).above(real_dy(hi)) by {
            lemma_cut_interval_sub(a, b, r1, r2, lo, hi);
        };
    }
    Some(CoreValueRange { lo, hi })
}

pub(super) fn interval_mul(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.mul(b).wf() && !a.mul(b).below(real_dy(r.lo)) && !a.mul(b).above(real_dy(r.hi))
            },
{
    let p1_lo = dy_mul_down(r1.lo, r2.lo)?;
    let p2_lo = dy_mul_down(r1.lo, r2.hi)?;
    let p3_lo = dy_mul_down(r1.hi, r2.lo)?;
    let p4_lo = dy_mul_down(r1.hi, r2.hi)?;
    let lo12 = dy_min(p1_lo, p2_lo);
    let lo34 = dy_min(p3_lo, p4_lo);
    let lo = dy_min(lo12, lo34);
    let p1_hi = dy_mul_up(r1.lo, r2.lo)?;
    let p2_hi = dy_mul_up(r1.lo, r2.hi)?;
    let p3_hi = dy_mul_up(r1.hi, r2.lo)?;
    let p4_hi = dy_mul_up(r1.hi, r2.hi)?;
    let hi12 = dy_max(p1_hi, p2_hi);
    let hi34 = dy_max(p3_hi, p4_hi);
    let hi = dy_max(hi12, hi34);
    proof {
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p1_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p1_lo),
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p2_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p2_lo),
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p3_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p3_lo),
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p4_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p4_lo),
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)),
        );
        lemma_rat_le_trans(dy_to_rat(p1_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)),
            dy_to_rat(p1_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p2_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)),
            dy_to_rat(p2_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p3_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)),
            dy_to_rat(p3_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p4_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)),
            dy_to_rat(p4_hi),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(r1.lo), dy_to_rat(r2.lo));
        lemma_rat_mul_real(dy_to_rat(r1.lo), dy_to_rat(r2.hi));
        lemma_rat_mul_real(dy_to_rat(r1.hi), dy_to_rat(r2.lo));
        lemma_rat_mul_real(dy_to_rat(r1.hi), dy_to_rat(r2.hi));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi));
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.mul(b).wf() && !a.mul(b).below(real_dy(lo))
            && !a.mul(b).above(real_dy(hi)) by {
            lemma_cut_mul_endpoints(
                a,
                b,
                real_dy(r1.lo),
                real_dy(r1.hi),
                real_dy(r2.lo),
                real_dy(r2.hi),
                real_dy(lo),
                real_dy(hi),
            );
        };
    }
    Some(CoreValueRange { lo, hi })
}

/// Divide interval `r1` by a strictly positive interval `r2` (`0 < r2.lo <= r2.hi`).
pub(super) fn interval_div_pos(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<
    CoreValueRange,
>)
    ensures
        out is Some ==> {
            &&& rat_lt(rat_zero(), dy_to_rat(r2.lo))
            &&& forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> {
                    let r = out->Some_0;
                    b != Cut::point(0real) && a.div(b).wf() && !a.div(b).below(real_dy(r.lo))
                        && !a.div(b).above(real_dy(r.hi))
                }
        },
{
    let zero = core_dy_zero();
    let one = core_dy_one();
    if !dy_lt(zero, r2.lo) || !dy_le(r2.lo, r2.hi) {
        return None;
    }
    let inv_lo = dy_div_down(one, r2.hi)?;
    let inv_hi = dy_div_up(one, r2.lo)?;
    let inv_r = CoreValueRange { lo: inv_lo, hi: inv_hi };
    let res = interval_mul(r1, inv_r)?;
    proof {
        lemma_dy_zero_one_rat();
        lemma_dy_lt_real(zero, r2.lo);
        lemma_dy_le_real(r2.lo, r2.hi);
        lemma_real_dy_mul_two(0, 0);
        lemma_rat_mul_real(dy_to_rat(inv_lo), dy_to_rat(r2.hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(inv_lo), dy_to_rat(r2.hi)), rat_one());
        lemma_rat_mul_real(dy_to_rat(inv_hi), dy_to_rat(r2.lo));
        lemma_rat_le_real(rat_one(), rat_mul(dy_to_rat(inv_hi), dy_to_rat(r2.lo)));
        assert(real_dy(inv_lo) * real_dy(r2.hi) <= 1real);
        assert(1real <= real_dy(inv_hi) * real_dy(r2.lo));
        assert forall|a: Cut, b: Cut|
            #![trigger a.wf(), b.wf()]
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies b != Cut::point(0real) && a.div(b).wf() && !a.div(
            b,
        ).below(real_dy(res.lo)) && !a.div(b).above(real_dy(res.hi)) by {
            lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
            cut_proofs::lemma_point(real_dy(r2.lo));
            cut_proofs::lemma_point(0real);
            assert(Cut::point(real_dy(r2.lo)).above(0real));
            assert(b.above(0real));
            assert(b != Cut::point(0real));
            assert(b.nonnegative());
            lemma_reciprocal(b);
            reveal(Cut::div);
            assert(b.abs() == b);
            assert(a.div(b) == a.mul(b.reciprocal()));
            // Bound `b.reciprocal()` in `[inv_lo, inv_hi]`.
            lemma_inverse_order(b, real_dy(r2.hi));
            lemma_inverse_order(b, real_dy(r2.lo));
            assert(real_dy(inv_lo) <= 1real / real_dy(r2.hi)) by (nonlinear_arith)
                requires
                    real_dy(r2.hi) > 0real,
                    real_dy(inv_lo) * real_dy(r2.hi) <= 1real,
            ;
            assert(1real / real_dy(r2.lo) <= real_dy(inv_hi)) by (nonlinear_arith)
                requires
                    real_dy(r2.lo) > 0real,
                    1real <= real_dy(inv_hi) * real_dy(r2.lo),
            ;
            assert(!b.reciprocal().below(real_dy(inv_lo))) by {
                if b.reciprocal().below(real_dy(inv_lo)) {
                    let r = choose|r: real| r < real_dy(inv_lo) && !b.reciprocal().above(r);
                    assert(r < 1real / real_dy(r2.hi) && !b.reciprocal().above(r));
                    assert(b.reciprocal().below(1real / real_dy(r2.hi)));
                }
            };
            assert(!b.reciprocal().above(real_dy(inv_hi))) by {
                if b.reciprocal().above(real_dy(inv_hi)) {
                    if 1real / real_dy(r2.lo) < real_dy(inv_hi) {
                        assert(b.reciprocal().above(1real / real_dy(r2.lo)));
                    }
                }
            };
            assert(a.mul(b.reciprocal()).wf());
            assert(!a.mul(b.reciprocal()).below(real_dy(res.lo)));
            assert(!a.mul(b.reciprocal()).above(real_dy(res.hi)));
        };
    }
    Some(res)
}

} // verus!
