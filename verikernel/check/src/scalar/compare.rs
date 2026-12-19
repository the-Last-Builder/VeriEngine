//! Compare a stored value in its declared format with the formula on the original input.
//! A mismatch identifies missing evidence, not a witnessed violation.
use super::coverage;
use super::float::{self, Float};
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::{
    affine::{self, Affine, Cell},
    policy,
};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

pub mod coordinate;

verus! {

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Mismatch {
    UnsupportedFormula,
    IdealMismatch,
    ExactBitsUnsupported,
    InsufficientBound,
    MissingPolicy,
}

/// Formula typing is independent of input validity, which itself requires a
/// well-formed output table. Only the value comparison needs a legal input.
pub open spec fn proved(s: &OpSpec, c: Cell, body: ValueId, v: Float) -> bool {
    let d = buffer_dtype_at(s, c.buffer as int);
    &&& coverage::declared(s, c)
    &&& out_or_inout_at(s, c.buffer as int) ==> output_def_well_formed(s, c.buffer, &body)
    &&& forall|inp: InputState| #[trigger]
        input_valid(s, &inp) ==> {
            let r = eval_expr(s, &inp, seq![c.index as int], Seq::empty(), &body);
            &&& r is Real
            &&& reference_value_defined(d, r)
            &&& value_to_number(r).x == affine::eval(v.ideal, old_at(s, &inp))
        }
    &&& match resolved_policy(s, c.buffer as int) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => {
            &&& 0real <= real_dy(rel_tol)
            &&& forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
                float::stored(v, at, d, bits, ideal) ==> d.castable(affine::eval(v.ideal, at))
                    && abs(d.decode(bits) - affine::eval(v.ideal, at)) <= real_dy(abs_tol)
        },
        _ => false,
    }
}

pub(super) fn compare(
    reference: Option<Affine>,
    s: &OpSpec,
    c: Cell,
    body: ValueId,
    v: Float,
) -> (res: Result<(), Mismatch>)
    requires
        static_vectors(s) && graph_ordered(s.math.nodes@) && reference is Some ==> projects(
            s,
            body,
            c.index,
            reference->Some_0,
        ),
    ensures
        res is Ok ==> reference is Some,
        res is Ok && coverage::declared(s, c) && graph_ordered(s.math.nodes@)
            && numerics_well_formed(s) ==> proved(s, c, body, v),
{
    // Bitwise mode constrains the canonical rounded word, not the ideal
    // arithmetic result. Do not mistake a different ideal for a violation.
    if matches!(s.numerics.mode, Mode::ExactBitwise) {
        return Err(Mismatch::ExactBitsUnsupported);
    }
    let Some(reference) = reference else {
        return Err(Mismatch::UnsupportedFormula);
    };
    if !affine::equivalent(reference, v.ideal) {
        return Err(Mismatch::IdealMismatch);
    }
    let b = c.buffer as usize;
    if b >= s.domain.buffers.len() {
        return Err(Mismatch::UnsupportedFormula);
    }
    let d = s.domain.buffers[b].dtype;
    let abs_tol = match policy::policy_at(s, b) {
        None => return Err(Mismatch::MissingPolicy),
        // Even zero decoded error cannot distinguish the two signs of zero.
        Some(TolerancePolicy::ExactBits) => return Err(Mismatch::ExactBitsUnsupported),
        Some(TolerancePolicy::Bounded { abs_tol, .. }) => abs_tol,
    };
    if !float::eligible(v, d, abs_tol) {
        return Err(Mismatch::InsufficientBound);
    }
    proof {
        if coverage::declared(s, c) && graph_ordered(s.math.nodes@) && numerics_well_formed(s) {
            assert(vector_buffer(&s.domain.buffers@[c.buffer as int]));
            assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
                let r = eval_expr(s, &inp, seq![c.index as int], Seq::empty(), &body);
                &&& r is Real
                &&& reference_value_defined(d, r)
                &&& value_to_number(r).x == affine::eval(v.ideal, old_at(s, &inp))
            } by {
                assert(affine::eval(reference, old_at(s, &inp)) == affine::eval(
                    v.ideal,
                    old_at(s, &inp),
                ));
            }
        }
    }
    Ok(())
}

pub proof fn lemma_defined(s: &OpSpec, inp: &InputState, c: Cell, body: ValueId, v: Float)
    requires
        proved(s, c, body, v),
        input_valid(s, inp),
    ensures
        ({
            let r = eval_expr(s, inp, seq![c.index as int], Seq::empty(), &body);
            &&& r is Real
            &&& reference_value_defined(s.domain.buffers@[c.buffer as int].dtype, r)
            &&& value_to_number(r).x == affine::eval(v.ideal, old_at(s, inp))
        }),
{
}

pub proof fn lemma_output(
    s: &OpSpec,
    inp: &InputState,
    c: Cell,
    body: ValueId,
    v: Float,
    exec: &Execution,
    ideal: Option<Cut>,
)
    requires
        proved(s, c, body, v),
        input_valid(s, inp),
        float::stored(
            v,
            old_at(s, inp),
            buffer_dtype_at(s, c.buffer as int),
            (exec.bits)(c.buffer, seq![c.index as int]),
            ideal,
        ),
    ensures
        ideal == Some(
            Cut::point(
                value_to_number(eval_expr(s, inp, seq![c.index as int], Seq::empty(), &body)).x,
            ),
        ),
        output_value_ok(s, inp, exec, c.buffer as int, seq![c.index as int], &body),
{
    lemma_defined(s, inp, c, body, v);
    let n = value_to_number(eval_expr(s, inp, seq![c.index as int], Seq::empty(), &body));
    if let Some(TolerancePolicy::Bounded { rel_tol, scale, .. }) = resolved_policy(
        s,
        c.buffer as int,
    ) {
        // Use only the absolute budget; cancellation may make the exact
        // scale zero. The original magnitude is still a nonnegative bound.
        let weight = match scale {
            ToleranceScale::Exact => abs(n.x),
            ToleranceScale::Magnitude => n.mag,
        };
        assert(0real <= real_dy(rel_tol) * weight) by (nonlinear_arith)
            requires
                0real <= weight,
                0real <= real_dy(rel_tol),
        ;
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::TargetArch;
    use verimath_model::{CoreDy, CoreValueRange};

    const C: Cell = Cell {
        buffer: 0,
        index: 1,
    };
    const BODY: ValueId = ValueId { node: 3, output: 0 };

    fn bounded(e: i64, scale: ToleranceScale) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 1, e },
            rel_tol: CoreDy { m: 1, e: -24 },
            scale,
        }
    }

    fn increment() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![BufferDecl {
                    dtype: Storage::F32,
                    shape: vec![Extent::Const { val: 2 }],
                    value_range: None,
                    elem_invariant: None,
                }],
            },
            effects: Effects {
                access: vec![Access::InOut],
                null_slot_protected: vec![false],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 0,
                        index: ValueId { node: 0, output: 0 },
                    },
                    Expr::RealLit {
                        real_val: CoreDy { m: 1, e: -24 },
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: ValueId { node: 1, output: 0 },
                        rhs: ValueId { node: 2, output: 0 },
                    },
                ],
                outputs: vec![OutputDef {
                    target: C.buffer,
                    body: BODY,
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(bounded(-24, ToleranceScale::Magnitude)),
                output_tolerance: vec![None],
            },
        }
    }

    #[test]
    fn independent_ideal_and_precision_checks() {
        let mut s = increment();
        let x = float::input(C, None);
        let y = float::fma(
            x,
            float::immediate(0x3f800000).unwrap(),
            float::immediate(0x33800000).unwrap(),
        )
        .unwrap();
        assert_eq!(compare(formula(&s, BODY, C.index), &s, C, BODY, y), Ok(()));
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, x),
            Err(Mismatch::IdealMismatch)
        );
        s.numerics.output_tolerance[0] = Some(bounded(-25, ToleranceScale::Exact));
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, y),
            Err(Mismatch::InsufficientBound)
        );
        s.numerics.output_tolerance.clear();
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, y),
            Err(Mismatch::MissingPolicy)
        );
    }

    #[test]
    fn bf16_output_charges_both_fma_and_cast_error() {
        let mut s = increment();
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        s.domain.buffers[0].value_range = range;
        s.effects.access[0] = Access::In;
        s.domain.buffers.push(BufferDecl {
            dtype: Storage::Bf16,
            shape: vec![Extent::Const { val: 2 }],
            value_range: None,
            elem_invariant: None,
        });
        s.effects.access.push(Access::Out);
        s.effects.null_slot_protected.push(false);
        s.math.outputs[0].target = 1;
        let out = Cell { buffer: 1, ..C };
        let y = float::fma(
            float::input(C, range),
            float::immediate(0x3f800000).unwrap(),
            float::immediate(0x33800000).unwrap(),
        )
        .unwrap();
        let reference = formula(&s, BODY, out.index);
        let narrowed = float::packed::cast(TargetArch::Sm90, y).unwrap();
        s.numerics
            .output_tolerance
            .push(Some(bounded(-7, ToleranceScale::Exact)));
        assert_eq!(compare(reference, &s, out, BODY, narrowed), Ok(()));
        // 2^-8 + 2^-25 covers the cast alone, not the inherited 2^-24.
        s.numerics.output_tolerance[1] = Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 131073, e: -25 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Magnitude,
        });
        assert_eq!(
            compare(reference, &s, out, BODY, narrowed),
            Err(Mismatch::InsufficientBound)
        );
        assert_eq!(
            compare(reference, &s, out, BODY, float::input(C, range)),
            Err(Mismatch::IdealMismatch)
        );
    }

    #[test]
    fn bf16_finite_margin_excludes_the_overflow_midpoint() {
        let mut s = increment();
        s.domain.buffers[0].dtype = Storage::Bf16;
        s.numerics.default_tolerance = Some(bounded(120, ToleranceScale::Exact));
        for sign in [0, 0x80000000] {
            // Distances from the largest finite BF16 in units of one F32 ulp.
            for (offset, expected) in [
                (32767, Ok(())),
                (32768, Err(Mismatch::InsufficientBound)),
                (32769, Err(Mismatch::InsufficientBound)),
            ] {
                let source = float::immediate(sign | (0x7f7f0000 + offset)).unwrap();
                s.math.nodes[BODY.node as usize] = Expr::RealLit {
                    real_val: source.ideal.bias,
                };
                let v = Float {
                    error: CoreDy {
                        m: offset as i128,
                        e: 104,
                    },
                    ..source
                };
                assert_eq!(
                    compare(formula(&s, BODY, C.index), &s, C, BODY, v),
                    expected
                );
            }
        }
    }

    #[test]
    fn bf16_identity_needs_a_bounded_policy_and_known_storage() {
        let mut s = increment();
        s.domain.buffers[0].dtype = Storage::Bf16;
        let read = ValueId { node: 1, output: 0 };
        s.math.outputs[0].body = read;
        let x = float::input(C, None);
        let reference = formula(&s, read, C.index);
        s.numerics.default_tolerance = Some(TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 0, e: 0 },
            rel_tol: CoreDy { m: 0, e: 0 },
            scale: ToleranceScale::Exact,
        });
        assert_eq!(compare(reference, &s, C, read, x), Ok(()));
        s.numerics.output_tolerance[0] = Some(TolerancePolicy::ExactBits);
        assert_eq!(
            compare(reference, &s, C, read, x),
            Err(Mismatch::ExactBitsUnsupported)
        );
        s.numerics.output_tolerance[0] = None;
        s.domain.buffers[0].dtype = Storage::F16;
        assert_eq!(
            compare(reference, &s, C, read, x),
            Err(Mismatch::InsufficientBound)
        );
    }

    #[test]
    fn decoded_zero_is_not_bit_evidence() {
        let mut s = increment();
        let neg_zero = float::immediate(0x80000000).unwrap();
        s.math.nodes[BODY.node as usize] = Expr::RealLit {
            real_val: CoreDy { m: 0, e: 0 },
        };
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, neg_zero),
            Ok(())
        );
        s.numerics.output_tolerance[0] = Some(TolerancePolicy::ExactBits);
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, neg_zero),
            Err(Mismatch::ExactBitsUnsupported)
        );
        s.math.nodes[BODY.node as usize] = Expr::Coord { axis: 0 };
        assert_eq!(
            compare(formula(&s, BODY, C.index), &s, C, BODY, neg_zero),
            Err(Mismatch::UnsupportedFormula)
        );
    }
}
