//! Resolve tolerance entries and validate the numerical part of an operator contract.
use super::dyadic::*;
use crate::model_proofs::rounding as rounding_proofs;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Resolve a table entry without validating it. Only an existing empty slot inherits.
pub fn policy_at(s: &OpSpec, bid: usize) -> (policy: Option<TolerancePolicy>)
    ensures
        policy == resolved_policy(s, bid as int),
{
    let slots = &s.numerics.output_tolerance;
    if bid >= slots.len() {
        return None;
    }
    match slots[bid] {
        Some(p) => Some(p),
        None => s.numerics.default_tolerance,
    }
}

fn nonnegative(d: &CoreDy) -> (ok: bool)
    ensures
        ok == (0real <= real_dy(*d)),
{
    proof {
        lemma_dy_nonneg_iff(*d);
        rounding_proofs::lemma_rat_abs(rat_zero());
        rounding_proofs::lemma_rat_compare(rat_zero(), dy_to_rat(*d));
    }
    d.m >= 0
}

fn valid_for_mode(mode: Mode, p: &TolerancePolicy) -> (ok: bool)
    ensures
        ok == (policy_well_formed(p) && policy_allowed_for_mode(mode, p)),
{
    match p {
        TolerancePolicy::ExactBits => true,
        TolerancePolicy::Bounded { abs_tol, rel_tol, .. } => matches!(mode, Mode::ExactAlgebraic)
            && nonnegative(abs_tol) && nonnegative(rel_tol),
    }
}

/// Check the default even if every writable buffer overrides it. Only the access
/// entries for declared buffers matter here; other effect checks are independent.
pub fn valid_policies(s: &OpSpec) -> (ok: bool)
    ensures
        ok == numerics_well_formed(s),
{
    let n = &s.numerics;
    let buffers = &s.domain.buffers;
    if !matches!(n.min_acc_dtype, Storage::F16 | Storage::Bf16 | Storage::F32)
        || n.output_tolerance.len() != buffers.len() {
        return false;
    }
    let default = match &n.default_tolerance {
        Some(p) => p,
        None => return false,
    };
    if !valid_for_mode(n.mode, default) {
        return false;
    }
    let mut i = 0;
    while i < buffers.len()
        invariant
            n == &s.numerics,
            buffers == &s.domain.buffers,
            n.min_acc_dtype.is_acc_float(),
            n.default_tolerance == Some(*default),
            policy_well_formed(default),
            policy_allowed_for_mode(n.mode, default),
            i <= buffers.len() == n.output_tolerance.len(),
            forall|j: int|
                #![trigger buffers@[j], n.output_tolerance@[j]]
                0 <= j < i ==> match access_at(s, j) {
                    Some(Access::In) => n.output_tolerance@[j] is None,
                    Some(Access::Out) | Some(Access::InOut) => match resolved_policy(s, j) {
                        Some(p) => policy_well_formed(&p) && policy_allowed_for_output(
                            n.mode,
                            buffers@[j].dtype,
                            &p,
                        ),
                        None => false,
                    },
                    None => false,
                },
        decreases buffers.len() - i,
    {
        let dtype = buffers[i].dtype;
        let slot = &n.output_tolerance[i];
        if i >= s.effects.access.len() {
            return false;
        }
        match s.effects.access[i] {
            Access::In => {
                if slot.is_some() {
                    return false;
                }
            },
            Access::Out | Access::InOut => {
                let selected = match slot {
                    Some(p) => {
                        if !valid_for_mode(n.mode, p) {
                            return false;
                        }
                        p
                    },
                    None => default,
                };
                if matches!(selected, TolerancePolicy::Bounded { .. })
                    && matches!(
                    dtype,
                    Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64,
                ) {
                    return false;
                }
            },
        }
        i += 1;
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn bounded(abs: i128, rel: i128) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: CoreDy {
                m: abs,
                e: i64::MIN,
            },
            rel_tol: CoreDy {
                m: rel,
                e: i64::MAX,
            },
            scale: ToleranceScale::Magnitude,
        }
    }

    fn contract() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                buffers: [Storage::U8, Storage::U32, Storage::F32]
                    .into_iter()
                    .map(|dtype| BufferDecl {
                        dtype,
                        shape: vec![Extent::Const { val: 1 }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
                constraints: vec![],
            },
            math: Math {
                nodes: vec![],
                outputs: vec![],
            },
            effects: Effects {
                access: vec![Access::In, Access::Out, Access::InOut],
                null_slot_protected: vec![false; 3],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::Bf16,
                require_finite: false,
                default_tolerance: Some(bounded(0, 1)),
                output_tolerance: vec![None, Some(TolerancePolicy::ExactBits), None],
            },
        }
    }

    #[test]
    fn lookup_distinguishes_inheritance_overrides_and_missing_slots() {
        let mut s = contract();
        assert!(valid_policies(&s));
        assert_eq!(policy_at(&s, 0), Some(bounded(0, 1)));
        assert_eq!(policy_at(&s, 1), Some(TolerancePolicy::ExactBits));
        assert_eq!(policy_at(&s, 2), Some(bounded(0, 1)));
        assert_eq!(policy_at(&s, usize::MAX), None);
        s.numerics.output_tolerance.pop();
        assert_eq!(policy_at(&s, 2), None);
        assert!(!valid_policies(&s));
        s.numerics.output_tolerance.extend([None, None]);
        assert_eq!(policy_at(&s, 3), Some(bounded(0, 1)));
        assert!(!valid_policies(&s));
    }

    #[test]
    fn default_is_required_and_checked_even_when_overridden() {
        let mut s = contract();
        s.numerics.output_tolerance[2] = Some(TolerancePolicy::ExactBits);
        s.numerics.default_tolerance = None;
        assert_eq!(policy_at(&s, 0), None);
        assert_eq!(policy_at(&s, 2), Some(TolerancePolicy::ExactBits));
        assert!(!valid_policies(&s));
        s.numerics.default_tolerance = Some(bounded(-1, 0));
        assert!(!valid_policies(&s));
        s.numerics.default_tolerance = Some(bounded(1, 0));
        assert!(valid_policies(&s));
        s.numerics.mode = Mode::ExactBitwise;
        assert!(!valid_policies(&s));
        s.numerics.default_tolerance = Some(TolerancePolicy::ExactBits);
        assert!(valid_policies(&s));
        s.numerics.output_tolerance[2] = Some(bounded(0, 0));
        assert!(!valid_policies(&s));
    }

    #[test]
    fn bounded_outputs_require_nonnegative_tolerances_and_noninteger_storage() {
        let mut s = contract();
        s.numerics.output_tolerance[1] = None;
        assert!(!valid_policies(&s));
        s.numerics.default_tolerance = Some(TolerancePolicy::ExactBits);
        assert!(valid_policies(&s));
        s.numerics.output_tolerance[1] = Some(bounded(0, 0));
        assert!(!valid_policies(&s));
        s.domain.buffers[1].dtype = Storage::E2m1x2;
        assert!(valid_policies(&s));
        s.numerics.output_tolerance[2] = Some(bounded(1, -1));
        assert!(!valid_policies(&s));
        s.numerics.output_tolerance[2] = Some(bounded(1, 0));
        assert!(valid_policies(&s));
        s.numerics.min_acc_dtype = Storage::E4m3;
        assert!(!valid_policies(&s));
    }

    #[test]
    fn each_buffer_needs_access_but_not_a_well_formed_effects_table() {
        let mut s = contract();
        s.numerics.output_tolerance[0] = Some(TolerancePolicy::ExactBits);
        assert!(!valid_policies(&s));
        s.numerics.output_tolerance[0] = None;
        s.effects.access.pop();
        assert!(!valid_policies(&s));
        s.effects.access.extend([Access::Out, Access::In]);
        s.effects.null_slot_protected.clear();
        assert!(valid_policies(&s));
    }
}
