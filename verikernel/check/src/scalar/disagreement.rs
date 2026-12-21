//! A single exact-algebraic counterexample on the all-zero input. Distinct
//! affine expressions need not disagree there; only unequal values count.
use super::float::Float;
use super::{coverage, image};
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::{
    affine::{self, Affine, Cell},
    exact,
};
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Mode, OpSpec, Storage};
use vstd::prelude::*;

verus! {

pub open spec fn mismatch(s: &OpSpec, oi: int, c: Cell, w: Seq<Cell>, f: Seq<Float>) -> bool {
    &&& coverage::declared(s, c)
    &&& 0 <= oi < s.math.outputs@.len()
    &&& s.math.outputs@[oi].target == c.buffer
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& {
        let inp = vector_zero_input(s);
        let p = seq![c.index as int];
        let r = eval_expr(s, &inp, p, Seq::empty(), &s.math.outputs@[oi].body);
        &&& input_valid(s, &inp)
        &&& inside(buffer_shape(s, &inp, c.buffer as int), p)
        &&& r is Real
        &&& reference_value_defined(Storage::F32, r)
        &&& exists|x: Float| #[trigger]
            image::value(s.domain.buffers@, w, f, c, x) && affine::eval(x.ideal, old_at(s, &inp))
                != value_to_number(r).x
    }
}

// BitTensor::get returns a sentinel outside the shape, even on the zero
// input. Check the variable before dropping its term from the comparison.
fn zero_source(s: &OpSpec, v: Affine) -> (ok: bool)
    ensures
        ok && static_f32(s) ==> affine::eval(v, old_at(s, &vector_zero_input(s))) == real_dy(
            v.bias,
        ),
{
    let Some(c) = v.variable else {
        return true;
    };
    let b = c.buffer as usize;
    if !affine::singleton(v) || !coverage::in_vector(s, c) {
        return false;
    }
    proof {
        if static_f32(s) {
            let inp = vector_zero_input(s);
            lemma_vector_shape(s, &inp, b as int);
            lemma_vector_index(s, &inp, b as int, c.index as int);
            assert(old_bits(&inp, b as int, seq![c.index as int]) == 0);
            verimath_check::model_proofs::rounding::lemma_zero(false);
            assert(old_at(s, &inp)(c) == 0real);
            assert(real_dy(v.scale) * 0real == 0real) by (nonlinear_arith);
        }
    }
    true
}

/// A false result is inconclusive, including an unsupported projection or
/// coefficient overflow. Physical tolerance does not relax the ideal equation.
pub(super) fn differs(
    projection: Option<Affine>,
    s: &OpSpec,
    oi: usize,
    c: Cell,
    w: &Vec<Cell>,
    f: &Vec<Float>,
) -> (yes: bool)
    requires
        projection is Some && oi < s.math.outputs@.len() ==> projects(
            s,
            s.math.outputs@[oi as int].body,
            c.index,
            projection->Some_0,
        ),
    ensures
        yes && spec_valid(s) && static_f32(s) && oi < s.math.outputs@.len()
            && s.math.outputs@[oi as int].target == c.buffer && coverage::declared(s, c)
            ==> mismatch(s, oi as int, c, w@, f@),
{
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic) || oi >= s.math.outputs.len()
        || s.math.outputs[oi].target != c.buffer {
        return false;
    }
    let Some(x) = image::lookup(&s.domain.buffers, w, f, c) else {
        return false;
    };
    let body = s.math.outputs[oi].body;
    let Some(reference) = projection else {
        return false;
    };
    if exact::cmp(reference.bias, x.ideal.bias) == 0 || !zero_source(s, reference) || !zero_source(
        s,
        x.ideal,
    ) {
        return false;
    }
    proof {
        if spec_valid(s) && coverage::declared(s, c) {
            lemma_vector_nonempty(s);
            let inp = vector_zero_input(s);
            lemma_vector_index(s, &inp, c.buffer as int, c.index as int);
            let r = eval_expr(s, &inp, seq![c.index as int], Seq::empty(), &body);
            assert(value_to_number(r).x == affine::eval(reference, old_at(s, &inp)));
            assert(image::value(s.domain.buffers@, w@, f@, c, x));
        }
    }
    true
}

pub proof fn lemma_failure(
    s: &OpSpec,
    l: &CoreLaunch,
    oi: int,
    c: Cell,
    w: Seq<Cell>,
    f: Seq<Float>,
    ctx: ThreadContext,
    init: Map<int, int>,
    state: ThreadState,
    v: IdealValues,
)
    requires
        mismatch(s, oi, c, w, f),
        spec_valid(s),
        static_f32(s),
        kernel_binding(s, l, &vector_zero_input(s), ctx, init),
        coverage::covered(s, w),
        image::represented(s, &vector_zero_input(s), ctx, state, v, w, f),
    ensures
        !ideal_image_matches(s, &vector_zero_input(s), ctx, state, v),
        ({
            let inp = vector_zero_input(s);
            let p = seq![c.index as int];
            let r = eval_expr(s, &inp, p, Seq::empty(), &s.math.outputs@[oi].body);
            ideal_word(state, v, f32_address(ctx, c.buffer, p)) != Some(
                Cut::point(value_to_number(r).x),
            )
        }),
{
    hide(ideal_word);
    let inp = vector_zero_input(s);
    let p = seq![c.index as int];
    let r = eval_expr(s, &inp, p, Seq::empty(), &s.math.outputs@[oi].body);
    let x = choose|x: Float| #[trigger]
        image::value(s.domain.buffers@, w, f, c, x) && affine::eval(x.ideal, old_at(s, &inp))
            != value_to_number(r).x;
    if !w.contains(c) {
        // Coverage leaves only protected cells unwritten. They must be readable.
        let b = c.buffer as int;
        assert(protected_location(s, b, p));
        assert(vector_buffer(&s.domain.buffers@[b]));
        assert(!s.effects.null_slot_protected@[b] || readable_buffer(s, b));
        assert(readable_buffer(s, b));
    }
    image::lemma_value(s, &inp, l.params@, ctx, init, state, v, w, f, c, x);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(
        affine::eval(x.ideal, old_at(s, &inp)),
        value_to_number(r).x,
    );
    let d = buffer_dtype_at(s, c.buffer as int);
    let a = element::at(s, ctx, c.buffer, p);
    assert(ideal_cell(state, v, d, a) != Some(Cut::point(value_to_number(r).x)));
    assert(d == Storage::F32);
    assert(ideal_word(state, v, f32_address(ctx, c.buffer, p)) != Some(
        Cut::point(value_to_number(r).x),
    ));
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float;
    use verimath_model::opspec::*;
    use verimath_model::CoreDy;

    const C: Cell = Cell {
        buffer: 1,
        index: 1,
    };
    const X: Cell = Cell {
        buffer: 0,
        index: 1,
    };

    fn id(node: u32) -> ValueId {
        ValueId { node, output: 0 }
    }

    fn increment() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: (0..2)
                    .map(|_| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val: 2 }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                access: vec![Access::In, Access::Out],
                null_slot_protected: vec![false; 2],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: X.buffer,
                        index: id(0),
                    },
                    Expr::RealLit {
                        real_val: CoreDy { m: 1, e: -24 },
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: id(1),
                        rhs: id(2),
                    },
                ],
                outputs: vec![OutputDef {
                    target: C.buffer,
                    body: id(3),
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: CoreDy { m: 1, e: 0 },
                    rel_tol: CoreDy { m: 0, e: 0 },
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 2],
            },
        }
    }

    #[test]
    fn wrong_addend_despite_loose_tolerance() {
        let mut s = increment();
        let other = Cell { index: 0, ..C };
        let one = float::immediate(0x3f800000).unwrap();
        let identity =
            float::fma(float::input(X, None), one, float::immediate(0).unwrap()).unwrap();
        let correct = float::fma(
            float::input(Cell { index: 0, ..X }, None),
            one,
            float::immediate(0x33800000).unwrap(),
        )
        .unwrap();
        let w = vec![C, other];
        let f = vec![identity, correct];
        assert!(differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &f
        ));
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            other,
            &w,
            &f
        ));
        s.numerics.mode = Mode::ExactBitwise;
        s.numerics.default_tolerance = Some(TolerancePolicy::ExactBits);
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &f
        ));
    }

    #[test]
    fn different_sources_can_agree_at_zero() {
        let mut s = increment();
        s.math.outputs[0].body = id(1);
        let other = float::input(Cell { index: 0, ..X }, None);
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &vec![C],
            &vec![other]
        ));
    }

    #[test]
    fn unsupported_projection_or_invalid_source_is_not_evidence() {
        let mut s = increment();
        let w = vec![C];
        let f = vec![float::input(Cell { index: 2, ..X }, None)];
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &f
        ));
        let mut x = float::input(X, None);
        x.ideal = affine::add(x.ideal, f[0].ideal).unwrap();
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &vec![x]
        ));
        s.math.nodes[3] = Expr::Binary {
            binary_op: BinaryOp::Mul,
            lhs: id(1),
            rhs: id(1),
        };
        let one = vec![float::immediate(0x3f800000).unwrap()];
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &one
        ));
        s.math.nodes[1] = Expr::RealLit {
            real_val: CoreDy {
                m: (1 << 70) + 1,
                e: 0,
            },
        };
        assert!(!differs(
            formula(&s, s.math.outputs[0].body, C.index),
            &s,
            0,
            C,
            &w,
            &one
        ));
    }
}
