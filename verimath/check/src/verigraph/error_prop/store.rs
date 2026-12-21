//! Apply a kernel's output policy to a propagated value before writing its slot.
use super::super::cut_env::*;
use super::super::types::*;
use super::super::well_formed::is_integer_storage;
use super::super::witness::*;
use super::index_slots::index_track;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::quotient::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) fn output_track(out_dtype: Storage, pol: TolerancePolicy, z: AbsVal) -> (res: Result<
    SlotTrack,
    GraphInconclusive,
>)
    requires
        policy_well_formed(&pol),
    ensures
        res is Ok ==> {
            let tr = res->Ok_0;
            &&& !tr.exact_zero_err
            &&& nonnegative_errors(tr.env)
            &&& forall|vi: Value| abs_val_ideal_sound(z, vi) ==> tracked_ideal(tr, out_dtype, vi)
            &&& forall|vc: Value, vi: Value, bits: int|
                abs_val_sound(z, vc, vi) && out_dtype.finite(bits) && (match pol {
                    TolerancePolicy::ExactBits => reference_bits_defined(out_dtype, vc) && bits
                        == reference_bits(out_dtype, vc),
                    _ => value_within(&pol, out_dtype.decode(bits), vc),
                }) ==> stored_value(tr, out_dtype, bits, vi)
        },
{
    if let (AbsVal::Int(r), TolerancePolicy::ExactBits) = (z, pol) {
        let tr = index_track(out_dtype, r)?;
        proof {
            assert forall|vc: Value, vi: Value, bits: int|
                abs_val_sound(z, vc, vi) && out_dtype.finite(bits) && reference_bits_defined(
                    out_dtype,
                    vc,
                ) && bits == reference_bits(out_dtype, vc) implies stored_value(
                tr,
                out_dtype,
                bits,
                vi,
            ) by {
                assert(vc == vi && abs_val_ideal_sound(AbsVal::Int(r), vi));
            }
        }
        return Ok(tr);
    }
    let AbsVal::Real(abs_z) = z else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    if is_integer_storage(out_dtype) {
        return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedStorage },
        );
    }
    let (new_env, conc_lo, conc_hi, exact_bits_unperturbed) = match pol {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
            let Some((e, clo, chi)) = abs_real_apply_bounded(
                abs_z,
                out_dtype,
                abs_tol,
                rel_tol,
                scale,
            ) else {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::ArithmeticOverflow,
                    },
                );
            };
            (e, clo, chi, false)
        },
        TolerancePolicy::ExactBits => {
            let Some((e, clo, chi)) = abs_real_apply_exact_bits(abs_z, out_dtype) else {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::UnsupportedStorage,
                    },
                );
            };
            (e, clo, chi, abs_z.exact_zero_err)
        },
    };
    let utr = SlotTrack {
        env: new_env,
        conc_lo,
        conc_hi,
        exact_zero_err: false,
        exact_bits_unperturbed,
        exact_bits_dtype: out_dtype,
    };
    proof {
        assert forall|iv: Value| abs_val_ideal_sound(z, iv) implies tracked_ideal(
            utr,
            out_dtype,
            iv,
        ) by {
            let _vc = lemma_extract_abs_real_witness(abs_z, iv);
            let qi = Quantity::read(iv)->Some_0;
            lemma_dy_zero_real();
            cut_proofs::lemma_point(0real);
            lemma_abs(qi.x);
            assert(Cut::point(0real).le(qi.mag)) by {
                assert(qi.x.abs().nonnegative());
            };
            lemma_cut_in_range_iff(qi.mag, 0real, real_dy(abs_z.env.mag_hi));
        }
    }
    Ok(utr)
}

} // verus!
