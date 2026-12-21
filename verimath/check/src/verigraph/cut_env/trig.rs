//! Range transfer for defined native series, with a separate definedness
//! obligation for the unconditional graph verifier.
use super::super::trigonometry::*;
use super::super::witness::*;
use super::lemmas::*;
use super::unary::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::native::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::opspec::value as values;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn zero_dy(d: CoreDy)
    requires
        d.m == 0,
    ensures
        real_dy(d) == 0real,
{
    values::lemma_dy_scale(d);
    assert(real_dy(d) == 0real) by (nonlinear_arith)
        requires
            real_dy(d) == 0real * two(d.e as int),
    ;
}

proof fn points(e: CoreErrorEnvelope, x: real, y: real)
    requires
        e.mag_lo == (CoreDy { m: 0, e: 0 }),
        e.exact_rel == e.mag_lo,
        e.mag_rel == e.mag_lo,
        e.exact_abs == e.max_abs_err,
        e.mag_abs == e.max_abs_err,
        real_dy(e.ideal_lo) <= y <= real_dy(e.ideal_hi),
        abs(y) <= real_dy(e.mag_hi),
        abs(x - y) <= real_dy(e.max_abs_err),
    ensures
        cut_env_sound(e, Cut::point(x), Cut::point(y), Cut::point(abs(y))),
{
    cuts::lemma_point(x);
    cuts::lemma_point(y);
    cuts::lemma_point(abs(y));
    lemma_abs_point(y);
    lemma_add_points(y, 0real);
    lemma_add_points(x, -y);
    lemma_abs_point(x - y);
    limits::lemma_point_order(abs(x - y), real_dy(e.max_abs_err));
    lemma_flat_env_sound(e, Cut::point(x), Cut::point(y), Cut::point(abs(y)));
}

/// Both model values are valid quantities and satisfy the dyadic envelope.
pub open spec fn encloses_values(e: CoreErrorEnvelope, vc: Value, vi: Value) -> bool {
    match (Quantity::read(vc), Quantity::read(vi)) {
        (Some(c), Some(i)) => c.valid() && i.valid() && cut_env_sound(e, c.x, i.x, i.mag),
        _ => false,
    }
}

proof fn argument(op: UnaryOp, v: Value) -> (x: real)
    requires
        op is Sin || op is Cos,
        Quantity::read(v) is Some,
        !(eval_unary(op, v) is Invalid),
    ensures
        Quantity::read(v)->Some_0.x == Cut::point(x),
        trig(x, parity(op)) is Some,
        eval_unary(op, v) == Value::Real(exact(trig(x, parity(op))->Some_0)),
        Quantity::read(eval_unary(op, v))->Some_0.valid(),
{
    let a = Quantity::read(v)->Some_0.x;
    assert(a.native() is Some);
    let x = a.native()->Some_0;
    lemma_native(a);
    assert(a == Cut::point(x));
    let y = trig(x, parity(op))->Some_0;
    cuts::lemma_point(y);
    cuts::lemma_point(abs(y));
    lemma_abs_point(y);
    x
}

/// Transfer a dyadic envelope through Sin or Cos for defined native series.
/// This bounds the numerical error only. The frozen model separately requires
/// native arguments and existence of each limit for a valid graph evaluation.
pub fn trig_envelope(op: UnaryOp, input: CoreErrorEnvelope) -> (out: Option<CoreErrorEnvelope>)
    ensures
        out is Some <==> op is Sin || op is Cos,
        out is Some ==> out->Some_0.max_abs_err == input.max_abs_err,
        out is Some ==> forall|vc: Value, vi: Value|
            #![trigger eval_unary(op, vc), eval_unary(op, vi)]
            encloses_values(input, vc, vi) && !(eval_unary(op, vc) is Invalid) && !(eval_unary(
                op,
                vi,
            ) is Invalid) ==> encloses_values(out->Some_0, eval_unary(op, vc), eval_unary(op, vi)),
{
    let o = core_dy_one();
    let z = core_dy_zero();
    let minus = CoreDy { m: -1, e: 0 };
    let at_zero = match op {
        UnaryOp::Sin => z,
        UnaryOp::Cos => o,
        _ => return None,
    };
    let (lo, hi) = if input.ideal_lo.m == 0 && input.ideal_hi.m == 0 {
        proof {
            zero_dy(input.ideal_lo);
            zero_dy(input.ideal_hi);
        }
        (at_zero, at_zero)
    } else {
        (minus, o)
    };
    let e = make_flat_env(lo, hi, hi, input.max_abs_err);
    proof {
        lemma_dy_zero_real();
        lemma_dy_one_real();
        values::lemma_dy_scale(minus);
        vstd::arithmetic::power2::lemma2_to64();
        assert(two(0) == 1real);
        assert(real_dy(minus) == -1real) by (nonlinear_arith)
            requires
                real_dy(minus) == (-1real) * two(0),
                two(0) == 1real,
        ;
        values::series_at_zero();
        let odd = parity(op);
        assert(trig(0real, odd) == Some(real_dy(at_zero)));
        assert forall|x: real, y: real|
            real_dy(input.ideal_lo) <= y <= real_dy(input.ideal_hi) && abs(x - y) <= real_dy(
                input.max_abs_err,
            ) && #[trigger] trig(x, odd) is Some && #[trigger] trig(
                y,
                odd,
            ) is Some implies cut_env_sound(
            e,
            Cut::point(trig(x, odd)->Some_0),
            Cut::point(trig(y, odd)->Some_0),
            Cut::point(abs(trig(y, odd)->Some_0)),
        ) by {
            lemma_trig_lipschitz(x, y, odd);
            if input.ideal_lo.m == 0 && input.ideal_hi.m == 0 {
                assert(y == 0real);
                assert(trig(y, odd) == Some(real_dy(at_zero)));
            }
            points(e, trig(x, odd)->Some_0, trig(y, odd)->Some_0);
        }
        assert forall|vc: Value, vi: Value|
            #![trigger eval_unary(op, vc), eval_unary(op, vi)]
            encloses_values(input, vc, vi) && !(eval_unary(op, vc) is Invalid) && !(eval_unary(
                op,
                vi,
            ) is Invalid) implies encloses_values(e, eval_unary(op, vc), eval_unary(op, vi)) by {
            let x = argument(op, vc);
            let y = argument(op, vi);
            lemma_cut_in_range_iff(Cut::point(y), real_dy(input.ideal_lo), real_dy(input.ideal_hi));
            limits::lemma_point_order(real_dy(input.ideal_lo), y);
            limits::lemma_point_order(y, real_dy(input.ideal_hi));
            lemma_add_points(y, 0real);
            lemma_add_points(x, -y);
            lemma_abs_point(x - y);
            limits::lemma_point_order(abs(x - y), real_dy(input.max_abs_err));
            assert(abs(x - y) <= real_dy(input.max_abs_err));
            assert(cut_env_sound(
                e,
                Cut::point(trig(x, odd)->Some_0),
                Cut::point(trig(y, odd)->Some_0),
                Cut::point(abs(trig(y, odd)->Some_0)),
            ));
        }
    }
    Some(e)
}

pub(crate) fn abs_real_trig(op: UnaryOp, a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(op, vc),
                eval_unary(op, vi),
            ),
{
    // At zero both native limits are established in the model proofs.
    // A nonzero interval alone does not witness a native series limit.
    if a.env.ideal_lo.m != 0 || a.env.ideal_hi.m != 0 || (!a.exact_zero_err && a.env.max_abs_err.m
        != 0) {
        return None;
    }
    let env = trig_envelope(op, a.env)?;
    let r = AbsReal { env, conc_mag_hi: core_dy_one(), exact_zero_err: true };
    proof {
        zero_dy(a.env.ideal_lo);
        zero_dy(a.env.ideal_hi);
        if !a.exact_zero_err {
            zero_dy(a.env.max_abs_err);
        }
        lemma_dy_one_real();
        cuts::lemma_point(0real);
        cuts::lemma_point(1real);
        lemma_native_point(0real);
        lemma_abs_point(0real);
        lemma_abs_point(1real);
        values::series_at_zero();
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(op, vc),
            eval_unary(op, vi),
        ) by {
            let c = Quantity::read(vc)->Some_0;
            let i = Quantity::read(vi)->Some_0;
            lemma_cut_in_range_iff(i.x, 0real, 0real);
            cuts::lemma_order(i.x, Cut::point(0real));
            if !a.exact_zero_err {
                arguments(a, c, i, 0real, 0real);
                cuts::lemma_order(c.x, Cut::point(0real));
            }
            assert(encloses_values(a.env, vc, vi));
            assert(!(eval_unary(op, vc) is Invalid) && !(eval_unary(op, vi) is Invalid));
            assert(encloses_values(env, eval_unary(op, vc), eval_unary(op, vi)));
        }
    }
    Some(r)
}

} // verus!
