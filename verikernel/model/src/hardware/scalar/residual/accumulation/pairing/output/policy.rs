//! Select the radius before charging a store. Policy slots are buffer IDs,
//! not ordinals in the output table. No final-memory equality is inferred here.
use super::*;
use verimath_model::opspec::{OpSpec, TolerancePolicy, ToleranceScale};

verus! {

pub open spec fn absolute(s: &OpSpec, bid: int) -> Option<Cut> {
    match semantics::resolved_policy(s, bid) {
        Some(p) => match p {
            TolerancePolicy::Bounded { abs_tol, rel_tol, .. } if policy_well_formed(&p) && real_dy(
                rel_tol,
            ) == 0real => Some(Cut::point(real_dy(abs_tol))),
            _ => None,
        },
        None => None,
    }
}

pub proof fn lemma_radius(s: &OpSpec, bid: int, tolerance: Cut)
    requires
        absolute(s, bid) == Some(tolerance),
    ensures
        tolerance.wf(),
        tolerance.nonnegative(),
{
    if let Some(TolerancePolicy::Bounded { abs_tol, .. }) = semantics::resolved_policy(s, bid) {
        lemma_point(real_dy(abs_tol));
        lemma_point_order(0real, real_dy(abs_tol));
    }
}

proof fn lemma_within(s: &OpSpec, bid: int, tolerance: Cut, observed: real, v: value::Value, y: Cut)
    requires
        absolute(s, bid) == Some(tolerance),
        weighted::denotes(v, y),
    ensures
        semantics::resolved_policy(s, bid) matches Some(p) && (value_within(&p, observed, v)
            == Cut::point(observed).sub(y).abs().le(tolerance)),
{
    let p = semantics::resolved_policy(s, bid)->Some_0;
    let q = quantity::Quantity::read(v)->Some_0;
    lemma_radius(s, bid, tolerance);
    lemma_add_zero(tolerance);
    lemma_abs(y);
    lemma_mul_zero(y.abs());
    lemma_mul_zero(q.mag);
    assert(q.within(&p, observed) == Cut::point(observed).sub(y).abs().le(tolerance));
    if let value::Value::Real(n) = v {
        quantity::agreement::lemma_policy(&p, n, observed);
    }
}

// The normalized row bound also discharges the independent reference
// overflow check, even when the ideal value has no native representation.
proof fn lemma_storable(d: Storage, v: value::Value, y: Cut)
    requires
        element::supported(d),
        weighted::denotes(v, y),
        y.abs().le(Cut::point(1real)),
    ensures
        reference_finite_storable(d, v),
{
    reveal(vstd::arithmetic::power::pow);
    assert(1real < two(128) - two(103)) by (compute);
    assert(1real < two(128) - two(119)) by (compute);
    if let value::Value::Real(n) = v {
        lemma_abs_point(n.x);
        lemma_point_order(abs(n.x), 1real);
    } else {
        let limit = if d is F32 {
            two(128) - two(103)
        } else {
            two(128) - two(119)
        };
        lemma_point(0real);
        lemma_neg(y);
        lemma_abs(y);
        lemma_order(y, Cut::point(0real));
        lemma_order(y.neg(), Cut::point(0real));
        assert(!y.above(1real) && !y.neg().above(1real));
        assert(y.below(limit) && y.neg().below(limit));
        lemma_neg_order(y, limit);
    }
}

/// Apply to the word from `lemma_normalized_store`. To use the stronger
/// execution judgment, link that word to the observation and (when requested)
/// supply the ideal range already proved by `store::precision::row::lemma_tail`.
pub proof fn lemma_cell(
    e: weighted::Environment,
    out: Output,
    bits: int,
    y: Cut,
    tolerance: Cut,
    observation: &semantics::Execution,
)
    requires
        out.declared(e),
        absolute(&e.op, out.cell.buf as int) == Some(tolerance),
        out.dtype(e).finite(bits),
        weighted::denotes(
            expr::eval_expr(
                &e.op,
                &e.input,
                seq![out.cell.index],
                Seq::empty(),
                &e.op.math.outputs@[out.slot].body,
            ),
            y,
        ),
        Cut::point(out.dtype(e).decode(bits)).sub(y).abs().le(tolerance),
    ensures
        semantics::resolved_policy(&e.op, out.cell.buf as int) matches Some(p) && value_within(
            &p,
            out.dtype(e).decode(bits),
            expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root),
        ),
        (observation.bits)(out.cell.buf, e.coords) == bits && (!e.op.numerics.require_finite
            || y.abs().le(Cut::point(1real))) ==> semantics::output_value_ok(
            &e.op,
            &e.input,
            observation,
            out.cell.buf as int,
            e.coords,
            &out.root,
        ),
{
    hide(expr::eval_node);
    let v = expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root);
    lemma_within(&e.op, out.cell.buf as int, tolerance, out.dtype(e).decode(bits), v, y);
    if y.abs().le(Cut::point(1real)) {
        lemma_storable(out.dtype(e), v, y);
    }
}

/// The frozen dyadic immediately below 1/20 covers the row theorem's floor.
pub proof fn lemma_row_radius(s: &OpSpec, bid: int)
    requires
        semantics::resolved_policy(s, bid) == Some(
            TolerancePolicy::Bounded {
                abs_tol: CoreDy { m: 900719925474099, e: (-54) as i64 },
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            },
        ),
    ensures
        absolute(s, bid) matches Some(t) && t.wf() && t.nonnegative() && Cut::point(
            49real / 1000real,
        ).le(t),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(real_dy(CoreDy { m: 900719925474099, e: (-54) as i64 }) >= 49real / 1000real)
        by (compute);
    assert(real_dy(CoreDy { m: 0, e: 0 }) == 0real) by (compute);
    let a = real_dy(CoreDy { m: 900719925474099, e: (-54) as i64 });
    lemma_radius(s, bid, Cut::point(a));
    lemma_point_order(49real / 1000real, a);
}

// A positive error accepted by the default fails under the exact same
// scale and a zero absolute override. This is a policy failure, not just
// failure of the sufficient 49/1000 estimate.
proof fn tighter_override(s: &OpSpec, bid: int)
    requires
        0 <= bid < s.numerics.output_tolerance@.len(),
        s.numerics.default_tolerance == Some(
            TolerancePolicy::Bounded {
                abs_tol: CoreDy { m: 1, e: (-5) as i64 },
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            },
        ),
        s.numerics.output_tolerance@[bid] == Some(
            TolerancePolicy::Bounded {
                abs_tol: CoreDy { m: 0, e: 0 },
                rel_tol: CoreDy { m: 0, e: 0 },
                scale: ToleranceScale::Exact,
            },
        ),
    ensures
        ({
            let v = value::Value::Real(exact(1real / 32real));
            let observed = Storage::F32.decode(0);
            &&& Storage::F32.finite(0)
            &&& value_within(&s.numerics.default_tolerance->Some_0, observed, v)
            &&& absolute(s, bid) == Some(Cut::point(0real))
            &&& semantics::resolved_policy(s, bid) matches Some(p) && !value_within(&p, observed, v)
        }),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(vstd::arithmetic::power::pow);
    assert(real_dy(CoreDy { m: 1, e: (-5) as i64 }) == 1real / 32real) by (compute);
    assert(real_dy(CoreDy { m: 0, e: 0 }) == 0real) by (compute);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

} // verus!
