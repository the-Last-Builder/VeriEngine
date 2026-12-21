//! Operator equality, commutativity lemmas, and leaf equivalence checks.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use crate::model_proofs::number as number_proofs;
use crate::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

pub(super) fn binary_op_eq(a: BinaryOp, b: BinaryOp) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (BinaryOp::Add, BinaryOp::Add)
            | (BinaryOp::Sub, BinaryOp::Sub)
            | (BinaryOp::Mul, BinaryOp::Mul)
            | (BinaryOp::Div, BinaryOp::Div)
            | (BinaryOp::FloorDiv, BinaryOp::FloorDiv)
            | (BinaryOp::Mod, BinaryOp::Mod)
            | (BinaryOp::Min, BinaryOp::Min)
            | (BinaryOp::Max, BinaryOp::Max)
            | (BinaryOp::Eq, BinaryOp::Eq)
            | (BinaryOp::Ne, BinaryOp::Ne)
            | (BinaryOp::Lt, BinaryOp::Lt)
            | (BinaryOp::Gt, BinaryOp::Gt)
            | (BinaryOp::Le, BinaryOp::Le)
            | (BinaryOp::Ge, BinaryOp::Ge)
            | (BinaryOp::And, BinaryOp::And)
            | (BinaryOp::Or, BinaryOp::Or)
    )
}

pub(super) fn unary_op_eq(a: UnaryOp, b: UnaryOp) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (UnaryOp::Neg, UnaryOp::Neg)
            | (UnaryOp::Abs, UnaryOp::Abs)
            | (UnaryOp::Not, UnaryOp::Not)
            | (UnaryOp::ToReal, UnaryOp::ToReal)
            | (UnaryOp::ToInt, UnaryOp::ToInt)
            | (UnaryOp::Floor, UnaryOp::Floor)
            | (UnaryOp::Sqrt, UnaryOp::Sqrt)
            | (UnaryOp::Rsqrt, UnaryOp::Rsqrt)
            | (UnaryOp::Exp, UnaryOp::Exp)
            | (UnaryOp::Log, UnaryOp::Log)
            | (UnaryOp::Tanh, UnaryOp::Tanh)
            | (UnaryOp::Silu, UnaryOp::Silu)
            | (UnaryOp::Gelu, UnaryOp::Gelu)
            | (UnaryOp::Sigmoid, UnaryOp::Sigmoid)
            | (UnaryOp::Sin, UnaryOp::Sin)
            | (UnaryOp::Cos, UnaryOp::Cos)
    )
}

pub(super) fn reduce_kind_eq(a: ReduceKind, b: ReduceKind) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (ReduceKind::Sum, ReduceKind::Sum)
            | (ReduceKind::Product, ReduceKind::Product)
            | (ReduceKind::Max, ReduceKind::Max)
            | (ReduceKind::Min, ReduceKind::Min)
            | (ReduceKind::All, ReduceKind::All)
            | (ReduceKind::Any, ReduceKind::Any)
    )
}

proof fn lemma_cut_add_comm_uncond(x: Cut, y: Cut)
    ensures
        x.add(y) == y.add(x),
{
    reveal(Cut::add);
    assert(x.add(y).lower =~= y.add(x).lower) by {
        assert forall|q: real| x.add(y).lower.contains(q) == y.add(x).lower.contains(q) by {
            if x.add(y).lower.contains(q) {
                let (a, b) = choose|a: real, b: real| #[trigger]
                    x.above(a) && #[trigger] y.above(b) && q < a + b;
                assert(y.above(b) && x.above(a) && q < b + a);
            }
            if y.add(x).lower.contains(q) {
                let (b, a) = choose|b: real, a: real| #[trigger]
                    y.above(b) && #[trigger] x.above(a) && q < b + a;
                assert(x.above(a) && y.above(b) && q < a + b);
            }
        };
    };
}

proof fn lemma_cut_product_comm_uncond(x: Cut, y: Cut)
    ensures
        x.product(y) == y.product(x),
{
    reveal(Cut::product);
    assert(x.product(y).lower =~= y.product(x).lower) by {
        assert forall|q: real| x.product(y).lower.contains(q) == y.product(x).lower.contains(q) by {
            if q >= 0real {
                if x.product(y).lower.contains(q) {
                    let (a, b) = choose|a: real, b: real|
                        0real < a && 0real < b && #[trigger] x.above(a) && #[trigger] y.above(b)
                            && q < a * b;
                    assert(a * b == b * a) by (nonlinear_arith);
                    assert(0real < b && 0real < a && y.above(b) && x.above(a) && q < b * a);
                }
                if y.product(x).lower.contains(q) {
                    let (b, a) = choose|b: real, a: real|
                        0real < b && 0real < a && #[trigger] y.above(b) && #[trigger] x.above(a)
                            && q < b * a;
                    assert(b * a == a * b) by (nonlinear_arith);
                    assert(0real < a && 0real < b && x.above(a) && y.above(b) && q < a * b);
                }
            }
        };
    };
}

proof fn lemma_cut_mul_comm_uncond(x: Cut, y: Cut)
    ensures
        x.mul(y) == y.mul(x),
{
    reveal(Cut::mul);
    if x.nonnegative() {
        if y.nonnegative() {
            lemma_cut_product_comm_uncond(x, y);
        } else {
            lemma_cut_product_comm_uncond(x, y.neg());
        }
    } else if y.nonnegative() {
        lemma_cut_product_comm_uncond(x.neg(), y);
    } else {
        lemma_cut_product_comm_uncond(x.neg(), y.neg());
    }
}

pub(super) proof fn lemma_eval_binary_comm(op: BinaryOp, a: Value, b: Value)
    requires
        matches!(op, BinaryOp::Add | BinaryOp::Mul),
    ensures
        eval_binary(op, a, b) == eval_binary(op, b, a),
{
    match op {
        BinaryOp::Add => match (a, b) {
            (Value::Int(_), Value::Int(_)) => {},
            (Value::Real(x), Value::Real(y)) => {
                assert(x.plus(y) == y.plus(x));
            },
            _ => match (Quantity::read(a), Quantity::read(b)) {
                (Some(qa), Some(qb)) => {
                    lemma_cut_add_comm_uncond(qa.x, qb.x);
                    lemma_cut_add_comm_uncond(qa.mag, qb.mag);
                },
                _ => {},
            },
        },
        BinaryOp::Mul => match (a, b) {
            (Value::Int(x), Value::Int(y)) => {
                lemma_mul_is_commutative(x, y);
            },
            (Value::Real(x), Value::Real(y)) => {
                assert(x.x * y.x == y.x * x.x && x.mag * y.mag == y.mag * x.mag)
                    by (nonlinear_arith);
                assert(x.times(y) == y.times(x));
            },
            _ => match (Quantity::read(a), Quantity::read(b)) {
                (Some(qa), Some(qb)) => {
                    lemma_cut_mul_comm_uncond(qa.x, qb.x);
                    lemma_cut_mul_comm_uncond(qa.mag, qb.mag);
                },
                _ => {},
            },
        },
        _ => {},
    }
}

proof fn lemma_dy_eq_real(a: CoreDy, b: CoreDy)
    requires
        crate::numerics::rat_eq(crate::numerics::dy_to_rat(a), crate::numerics::dy_to_rat(b)),
    ensures
        real_dy(a) == real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = crate::numerics::dy_to_rat(a);
    let rb = crate::numerics::dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num * (rb.den as int)) as real == (rb.num * (ra.den as int)) as real);
    assert((ra.num as real) / (ra.den as real) == (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) == rb.num * (ra.den as int),
    ;
}

pub(super) proof fn lemma_equiv_steps(
    ref_spec: &OpSpec,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    s1: ValueId,
    s2: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        forall|fr: Seq<Value>| #[trigger]
            eval_node(ref_spec, n1, inp, coords, fr, &s1) == eval_node(
                ref_spec,
                n2,
                inp,
                coords,
                fr,
                &s2,
            ),
    ensures
        eval_steps(ref_spec, n1, inp, coords, locals, reduction, s1, i, hi, acc) == eval_steps(
            ref_spec,
            n2,
            inp,
            coords,
            locals,
            reduction,
            s2,
            i,
            hi,
            acc,
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let term = eval_node(ref_spec, n1, inp, coords, frame, &s1);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_equiv_steps(
                    ref_spec,
                    n1,
                    n2,
                    inp,
                    coords,
                    locals,
                    reduction,
                    s1,
                    s2,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

#[verifier::opaque]
pub(crate) open spec fn exprs_sem_equiv(
    ref_spec: &OpSpec,
    n1: Seq<Expr>,
    n2: Seq<Expr>,
    e1: ValueId,
    e2: ValueId,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) ==> eval_node(ref_spec, n1, &inp, coords, locals, &e1)
            == eval_node(ref_spec, n2, &inp, coords, locals, &e2)
}

fn check_length_int_equiv(ref_spec: &OpSpec, buf: u32, axis: u32, int_val: i64) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> (buf as int) < ref_spec.domain.buffers@.len() && (axis as int)
            < ref_spec.domain.buffers@[buf as int].shape@.len() && forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> shape(
                ref_spec.domain.buffers@[buf as int].shape@,
                inp.dims,
            )[axis as int] == int_val as int,
{
    let b = buf as usize;
    let a = axis as usize;
    if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
        match ref_spec.domain.buffers[b].shape[a] {
            Extent::Const { val } => int_val >= 0 && (int_val as u64) == val,
            _ => false,
        }
    } else {
        false
    }
}

fn check_length_dim_equiv(ref_spec: &OpSpec, buf: u32, axis: u32, dim_id: u32) -> (ok: bool)
    requires
        well_formed(ref_spec),
    ensures
        ok ==> (buf as int) < ref_spec.domain.buffers@.len() && (axis as int)
            < ref_spec.domain.buffers@[buf as int].shape@.len() && (dim_id as int)
            < ref_spec.domain.dims@.len() && forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> shape(
                ref_spec.domain.buffers@[buf as int].shape@,
                inp.dims,
            )[axis as int] == (inp.dims)(dim_id),
{
    let b = buf as usize;
    let a = axis as usize;
    if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
        match ref_spec.domain.buffers[b].shape[a] {
            Extent::Dim { dim_id: d } => d == dim_id && (dim_id as usize)
                < ref_spec.domain.dims.len(),
            _ => false,
        }
    } else {
        false
    }
}

pub(super) fn check_expr_equiv_leaf(
    ref_spec: &OpSpec,
    n1: &Vec<Expr>,
    n2: &Vec<Expr>,
    e1: ValueId,
    e2: ValueId,
    op1: Expr,
    op2: Expr,
) -> (eq: bool)
    requires
        well_formed(ref_spec),
        graph_ordered(n1@),
        graph_ordered(n2@),
        before(e1, n1@.len() as int),
        before(e2, n2@.len() as int),
        n1@[e1.node as int] == op1,
        n2@[e2.node as int] == op2,
    ensures
        eq ==> exprs_sem_equiv(ref_spec, n1@, n2@, e1, e2),
{
    let eq = match (op1, op2) {
        (Expr::BoolLit { bool_val: a }, Expr::BoolLit { bool_val: b }) => a == b,
        (Expr::IntLit { int_val: a }, Expr::IntLit { int_val: b }) => a == b,
        (Expr::RealLit { real_val: a }, Expr::RealLit { real_val: b }) => {
            if dy_cmp(a, b) == 0 {
                proof {
                    lemma_dy_eq_real(a, b);
                }
                true
            } else {
                false
            }
        },
        (Expr::Dim { id: a }, Expr::Dim { id: b }) => a == b,
        (Expr::Scalar { id: a }, Expr::Scalar { id: b }) => a == b,
        (Expr::Coord { axis: a }, Expr::Coord { axis: b }) => a == b,
        (Expr::Local { depth: a }, Expr::Local { depth: b }) => a == b,
        (Expr::Length { buf: b1, axis: a1 }, Expr::Length { buf: b2, axis: a2 }) => {
            if b1 == b2 && a1 == a2 {
                true
            } else {
                let bi1 = b1 as usize;
                let ax1 = a1 as usize;
                let bi2 = b2 as usize;
                let ax2 = a2 as usize;
                if bi1 < ref_spec.domain.buffers.len() && bi2 < ref_spec.domain.buffers.len() && ax1
                    < ref_spec.domain.buffers[bi1].shape.len() && ax2
                    < ref_spec.domain.buffers[bi2].shape.len() && check_extent_eq(
                    &ref_spec.domain.buffers[bi1].shape[ax1],
                    &ref_spec.domain.buffers[bi2].shape[ax2],
                ) {
                    proof {
                        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                            input_valid(ref_spec, &inp) implies eval_node(
                            ref_spec,
                            n1@,
                            &inp,
                            coords,
                            locals,
                            &e1,
                        ) == eval_node(ref_spec, n2@, &inp, coords, locals, &e2) by {
                            lemma_extent_eq(
                                ref_spec.domain.buffers@[bi1 as int].shape@[ax1 as int],
                                ref_spec.domain.buffers@[bi2 as int].shape@[ax2 as int],
                                inp.dims,
                            );
                        };
                    }
                    true
                } else {
                    false
                }
            }
        },
        (Expr::Length { buf, axis }, Expr::IntLit { int_val })
        | (Expr::IntLit { int_val }, Expr::Length { buf, axis }) => check_length_int_equiv(
            ref_spec,
            buf,
            axis,
            int_val,
        ),
        (Expr::Length { buf, axis }, Expr::Dim { id })
        | (Expr::Dim { id }, Expr::Length { buf, axis }) => check_length_dim_equiv(
            ref_spec,
            buf,
            axis,
            id,
        ),
        _ => false,
    };
    proof {
        if eq {
            reveal(exprs_sem_equiv);
        }
    }
    eq
}

} // verus!
