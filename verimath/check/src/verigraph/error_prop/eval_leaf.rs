//! Abstract evaluators for scalar constants and integer-to-real casts.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::integer::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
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
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) fn eval_abs_scalar(ref_spec: &OpSpec, graph: &GraphSpec, ci: usize, id: u32) -> (res:
    Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
    ensures
        res is Some ==> {
            let call = &graph.calls@[ci as int];
            &&& (id as int) < call.spec.domain.scalars@.len()
            &&& forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> {
                    let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
                    let v = decode_bits_value(call.spec.domain.scalars@[id as int].dtype, bits);
                    abs_val_sound(res->Some_0, v, v) && abs_val_ideal_sound(res->Some_0, v)
                }
        },
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let si = id as usize;
    if si >= call.spec.domain.scalars.len() {
        return None;
    }
    let sc = call.spec.domain.scalars[si];
    if is_integer_storage(sc.dtype) {
        let r = index_range(sc.dtype, sc.value_range)?;
        proof {
            assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
                abs_val_ideal_sound(AbsVal::Int(r), decode_bits_value(sc.dtype, bits))
            } by {
                let rs = call.binding.scalars@[si as int];
                assert(scalar_input_ok(ref_spec, &inp, rs as int));
                let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
                decode_index(sc.dtype, bits);
                assert(allowed(sc.dtype, sc.value_range, decode_int_bits(sc.dtype, bits)));
            }
        }
        return Some(AbsVal::Int(r));
    }
    let (lo, hi) = if let Some(r) = sc.value_range {
        (r.lo, r.hi)
    } else if is_acc_float_storage(sc.dtype) {
        let mf = float_max_finite(sc.dtype);
        (CoreDy { m: -mf.m, e: mf.e }, mf)
    } else {
        return None;
    };
    let mag = dy_range_abs_max(lo, hi)?;
    let z = core_dy_zero();
    let env = make_flat_env(lo, hi, mag, z);
    let ar = AbsReal { env, conc_mag_hi: mag, exact_zero_err: true };
    proof {
        lemma_abs_max_ge_bounds(lo, hi, mag);
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
            let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
            let v = decode_bits_value(sc.dtype, bits);
            abs_real_sound(ar, v, v) && abs_val_ideal_sound(AbsVal::Real(ar), v)
        } by {
            let rs = call.binding.scalars@[si as int];
            assert(scalar_input_ok(ref_spec, &inp, rs as int));
            let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
            let x = sc.dtype.decode(bits);
            if sc.value_range is None {
                lemma_float_finite_bounded(sc.dtype, bits);
                lemma_neg_dy_real(acc_float_max_finite_dy(sc.dtype), lo);
            }
            lemma_exact_point_abs_real_sound(x, lo, hi, mag, env);
            lemma_witness_abs_real_ideal(ar, Value::Real(exact(x)), Value::Real(exact(x)));
        };
    }
    Some(AbsVal::Real(ar))
}

pub(super) fn eval_abs_to_real(ai: AbsInt) -> (res: Option<AbsVal>)
    ensures
        res is Some ==> res->Some_0 is Real,
        res is Some ==> forall|vc: Value, vi: Value|
            abs_val_sound(AbsVal::Int(ai), vc, vi) ==> abs_val_sound(
                res->Some_0,
                eval_unary(UnaryOp::ToReal, vc),
                eval_unary(UnaryOp::ToReal, vi),
            ),
        res is Some ==> forall|vi: Value|
            abs_val_ideal_sound(AbsVal::Int(ai), vi) ==> abs_val_ideal_sound(
                res->Some_0,
                eval_unary(UnaryOp::ToReal, vi),
            ),
{
    if ai.lo > ai.hi || ai.lo < i64::MIN as i128 || ai.hi > i64::MAX as i128 {
        return None;
    }
    let lo = core_dy_from_int(ai.lo as i64);
    let hi = core_dy_from_int(ai.hi as i64);
    let mag = dy_range_abs_max(lo, hi)?;
    let z = core_dy_zero();
    let env = make_flat_env(lo, hi, mag, z);
    let ar = AbsReal { env, conc_mag_hi: mag, exact_zero_err: true };
    proof {
        lemma2_to64();
        value_proofs::lemma_dy_scale(lo);
        value_proofs::lemma_dy_scale(hi);
        assert(real_dy(lo) == ai.lo as real && real_dy(hi) == ai.hi as real) by (nonlinear_arith)
            requires
                two(0) == 1real,
                real_dy(lo) == (ai.lo as real) * two(0),
                real_dy(hi) == (ai.hi as real) * two(0),
        ;
        lemma_abs_max_ge_bounds(lo, hi, mag);
        assert forall|v: Value| abs_val_ideal_sound(AbsVal::Int(ai), v) implies abs_real_sound(
            ar,
            eval_unary(UnaryOp::ToReal, v),
            eval_unary(UnaryOp::ToReal, v),
        ) && abs_val_ideal_sound(AbsVal::Real(ar), eval_unary(UnaryOp::ToReal, v)) by {
            if let Value::Int(i) = v {
                lemma_exact_point_abs_real_sound(i as real, lo, hi, mag, env);
                lemma_witness_abs_real_ideal(
                    ar,
                    eval_unary(UnaryOp::ToReal, v),
                    eval_unary(UnaryOp::ToReal, v),
                );
            }
        };
        assert forall|vc: Value, vi: Value|
            abs_val_sound(AbsVal::Int(ai), vc, vi) implies abs_val_sound(
            AbsVal::Real(ar),
            eval_unary(UnaryOp::ToReal, vc),
            eval_unary(UnaryOp::ToReal, vi),
        ) by {
            assert(vc == vi && abs_val_ideal_sound(AbsVal::Int(ai), vi));
        };
    }
    Some(AbsVal::Real(ar))
}

pub(super) fn eval_abs_cast(t: Storage, v: AbsVal) -> (res: Option<AbsVal>)
    ensures
        res is Some ==> forall|vc: Value, vi: Value|
            abs_val_sound(v, vc, vi) ==> abs_val_sound(
                res->Some_0,
                value_cast(t, vc),
                value_cast(t, vi),
            ),
        res is Some ==> forall|vi: Value|
            abs_val_ideal_sound(v, vi) ==> abs_val_ideal_sound(res->Some_0, value_cast(t, vi)),
{
    let a = match v {
        AbsVal::Real(a) => a,
        AbsVal::Int(i) => {
            let AbsVal::Real(r) = eval_abs_to_real(i)? else {
                return None;
            };
            r
        },
        _ => return None,
    };
    let r = abs_real_cast(t, a)?;
    proof {
        assert forall|vi: Value| abs_val_ideal_sound(v, vi) implies abs_val_ideal_sound(
            AbsVal::Real(r),
            value_cast(t, vi),
        ) by {
            let x = if v is Int {
                eval_unary(UnaryOp::ToReal, vi)
            } else {
                vi
            };
            let c = lemma_extract_abs_real_witness(a, x);
            lemma_witness_abs_real_ideal(r, value_cast(t, c), value_cast(t, x));
        }
        assert forall|vc: Value, vi: Value| abs_val_sound(v, vc, vi) implies abs_val_sound(
            AbsVal::Real(r),
            value_cast(t, vc),
            value_cast(t, vi),
        ) by {
            if v is Int {
                let x = eval_unary(UnaryOp::ToReal, vi);
                assert(abs_real_sound(a, x, x));
                assert(value_cast(t, vi) == value_cast(t, x));
            }
        }
    }
    Some(AbsVal::Real(r))
}

} // verus!
