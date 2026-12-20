//! Verified structural well-formedness checking for arbitrary-rank `OpSpec` and `GraphSpec`.
use super::types::*;
use crate::graph::*;
use crate::model_proofs::rounding as rounding_proofs;
use crate::numerics::policy::valid_policies;
use crate::numerics::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub(crate) fn clone_extent(e: &Extent) -> (out: Extent)
    ensures
        extent_eq(out, *e),
        extent_eq(*e, out),
    decreases e,
{
    match e {
        Extent::Const { val } => Extent::Const { val: *val },
        Extent::Dim { dim_id } => Extent::Dim { dim_id: *dim_id },
        Extent::Div { dim_id, divisor } => Extent::Div { dim_id: *dim_id, divisor: *divisor },
        Extent::Cdiv { dim_id, divisor } => Extent::Cdiv { dim_id: *dim_id, divisor: *divisor },
        Extent::CeilDiv(a, divisor) => Extent::CeilDiv(Box::new(clone_extent(a)), *divisor),
        Extent::Add(a, b) => Extent::Add(Box::new(clone_extent(a)), Box::new(clone_extent(b))),
        Extent::Mul(a, b) => Extent::Mul(Box::new(clone_extent(a)), Box::new(clone_extent(b))),
    }
}

pub(crate) fn clone_shape(shape: &Vec<Extent>) -> (out: Vec<Extent>)
    ensures
        shape_eq(out@, shape@),
        shape_eq(shape@, out@),
{
    let mut out = Vec::with_capacity(shape.len());
    let mut i = 0;
    while i < shape.len()
        invariant
            i <= shape.len(),
            out.len() == i,
            forall|j: int| 0 <= j < i ==> extent_eq(#[trigger] out@[j], shape@[j]),
            forall|j: int| 0 <= j < i ==> extent_eq(#[trigger] shape@[j], out@[j]),
        decreases shape.len() - i,
    {
        out.push(clone_extent(&shape[i]));
        i += 1;
    }
    out
}

pub(crate) fn is_integer_storage(t: Storage) -> (ok: bool)
    ensures
        ok == t.integer(),
{
    matches!(t, Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64)
}

pub(crate) fn is_acc_float_storage(t: Storage) -> (ok: bool)
    ensures
        ok == t.is_acc_float(),
{
    matches!(t, Storage::F16 | Storage::Bf16 | Storage::F32)
}

pub(crate) fn storage_eq(a: Storage, b: Storage) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (Storage::U8, Storage::U8)
            | (Storage::U16, Storage::U16)
            | (Storage::U32, Storage::U32)
            | (Storage::I32, Storage::I32)
            | (Storage::U64, Storage::U64)
            | (Storage::F16, Storage::F16)
            | (Storage::Bf16, Storage::Bf16)
            | (Storage::F32, Storage::F32)
            | (Storage::E4m3, Storage::E4m3)
            | (Storage::E5m2, Storage::E5m2)
            | (Storage::E2m1x2, Storage::E2m1x2)
            | (Storage::Ue4m3, Storage::Ue4m3)
            | (Storage::Ue8m0, Storage::Ue8m0)
    )
}

pub(crate) fn access_eq(a: Access, b: Access) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (Access::In, Access::In) | (Access::Out, Access::Out) | (Access::InOut, Access::InOut)
    )
}

fn sort_eq(a: Sort, b: Sort) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!((a, b), (Sort::Bool, Sort::Bool) | (Sort::Int, Sort::Int) | (Sort::Real, Sort::Real))
}

pub(crate) fn check_acc_dtype_ok(actual: Storage, required: Storage) -> (ok: bool)
    ensures
        ok == acc_dtype_ok(actual, required),
{
    if storage_eq(actual, required) {
        true
    } else if !is_acc_float_storage(actual) || !is_acc_float_storage(required) {
        false
    } else {
        matches!(actual, Storage::F32)
    }
}

pub(crate) fn check_range_wf(r: CoreValueRange) -> (ok: bool)
    ensures
        ok == range_well_formed(r),
{
    proof {
        lemma_dy_to_rat_wf(r.lo);
        lemma_dy_to_rat_wf(r.hi);
        rounding_proofs::lemma_rat_compare(dy_to_rat(r.lo), dy_to_rat(r.hi));
    }
    dy_le(r.lo, r.hi)
}

pub(crate) fn check_extent_wf(dims: &Vec<DimBound>, e: &Extent) -> (ok: bool)
    ensures
        ok == extent_well_formed(dims@, *e),
    decreases e,
{
    match e {
        Extent::Const { .. } => true,
        Extent::Dim { dim_id } => (*dim_id as usize) < dims.len(),
        Extent::Div { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d >= dims.len() || *divisor == 0 {
                false
            } else {
                let b = dims[d];
                (b.min == b.max && b.min % *divisor == 0) || b.multiple_of % *divisor == 0
            }
        },
        Extent::Cdiv { dim_id, divisor } => (*dim_id as usize) < dims.len() && *divisor > 0,
        Extent::CeilDiv(a, divisor) => *divisor > 0 && check_extent_wf(dims, a),
        Extent::Add(a, b) | Extent::Mul(a, b) => check_extent_wf(dims, a) && check_extent_wf(
            dims,
            b,
        ),
    }
}

pub(crate) fn check_shape_wf(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (ok: bool)
    ensures
        ok == shape_well_formed(dims@, sh@),
{
    let mut i = 0;
    while i < sh.len()
        invariant
            i <= sh.len(),
            forall|j: int| 0 <= j < i ==> extent_well_formed(dims@, #[trigger] sh@[j]),
        decreases sh.len() - i,
    {
        if !check_extent_wf(dims, &sh[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) fn check_extent_eq(a: &Extent, b: &Extent) -> (ok: bool)
    ensures
        ok == extent_eq(*a, *b),
    decreases a,
{
    match (a, b) {
        (Extent::Const { val: x }, Extent::Const { val: y }) => *x == *y,
        (Extent::Dim { dim_id: x }, Extent::Dim { dim_id: y }) => *x == *y,
        (Extent::Div { dim_id: x, divisor: dx }, Extent::Div { dim_id: y, divisor: dy }) => {
            *x == *y && *dx == *dy
        },
        (Extent::Cdiv { dim_id: x, divisor: dx }, Extent::Cdiv { dim_id: y, divisor: dy }) => {
            *x == *y && *dx == *dy
        },
        (Extent::CeilDiv(x, dx), Extent::CeilDiv(y, dy)) => *dx == *dy && check_extent_eq(x, y),
        (Extent::Add(x1, x2), Extent::Add(y1, y2)) => check_extent_eq(x1, y1) && check_extent_eq(
            x2,
            y2,
        ),
        (Extent::Mul(x1, x2), Extent::Mul(y1, y2)) => check_extent_eq(x1, y1) && check_extent_eq(
            x2,
            y2,
        ),
        _ => false,
    }
}

pub(crate) fn check_shape_eq(a: &Vec<Extent>, b: &Vec<Extent>) -> (ok: bool)
    ensures
        ok == shape_eq(a@, b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            a.len() == b.len(),
            i <= a.len(),
            forall|j: int| 0 <= j < i ==> extent_eq(#[trigger] a@[j], b@[j]),
        decreases a.len() - i,
    {
        if !check_extent_eq(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) fn check_extent_equiv_under(e_call: &Extent, dim_map: &Vec<u32>, e_slot: &Extent) -> (ok:
    bool)
    ensures
        ok == extent_equiv_under(*e_call, dim_map@, *e_slot),
    decreases e_call,
{
    match (e_call, e_slot) {
        (Extent::Const { val: a }, Extent::Const { val: b }) => *a == *b,
        (Extent::Dim { dim_id: a }, Extent::Dim { dim_id: b }) => {
            (*a as usize) < dim_map.len() && dim_map[*a as usize] == *b
        },
        (Extent::Div { dim_id: a, divisor: da }, Extent::Div { dim_id: b, divisor: db }) => {
            (*a as usize) < dim_map.len() && dim_map[*a as usize] == *b && *da == *db
        },
        (Extent::Cdiv { dim_id: a, divisor: da }, Extent::Cdiv { dim_id: b, divisor: db }) => {
            (*a as usize) < dim_map.len() && dim_map[*a as usize] == *b && *da == *db
        },
        (Extent::CeilDiv(a, da), Extent::CeilDiv(b, db)) => *da == *db && check_extent_equiv_under(
            a,
            dim_map,
            b,
        ),
        (Extent::Add(a1, a2), Extent::Add(b1, b2)) => check_extent_equiv_under(a1, dim_map, b1)
            && check_extent_equiv_under(a2, dim_map, b2),
        (Extent::Mul(a1, a2), Extent::Mul(b1, b2)) => check_extent_equiv_under(a1, dim_map, b1)
            && check_extent_equiv_under(a2, dim_map, b2),
        _ => false,
    }
}

pub(crate) fn check_shape_equiv_under(
    s_call: &Vec<Extent>,
    dim_map: &Vec<u32>,
    s_slot: &Vec<Extent>,
) -> (ok: bool)
    ensures
        ok == shape_equiv_under(s_call@, dim_map@, s_slot@),
{
    if s_call.len() != s_slot.len() {
        return false;
    }
    let mut i = 0;
    while i < s_call.len()
        invariant
            s_call.len() == s_slot.len(),
            i <= s_call.len(),
            forall|j: int|
                0 <= j < i ==> extent_equiv_under(#[trigger] s_call@[j], dim_map@, s_slot@[j]),
        decreases s_call.len() - i,
    {
        if !check_extent_equiv_under(&s_call[i], dim_map, &s_slot[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_int_representable(dtype: Storage, v: i64) -> (ok: bool)
    ensures
        ok == int_representable(dtype, v as int),
{
    proof {
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(64) == 18446744073709551616) by (compute);
    }
    match dtype {
        Storage::U8 => 0 <= v && v <= u8::MAX as i64,
        Storage::U16 => 0 <= v && v <= u16::MAX as i64,
        Storage::U32 => 0 <= v && v <= u32::MAX as i64,
        Storage::U64 => 0 <= v,
        Storage::I32 => i32::MIN as i64 <= v && v <= i32::MAX as i64,
        _ => false,
    }
}

fn scalar_sort_exec(dtype: Storage) -> (out: Sort)
    ensures
        out == scalar_sort(dtype),
{
    if is_integer_storage(dtype) {
        Sort::Int
    } else {
        Sort::Real
    }
}

/// Stack order reversed into de Bruijn order (`0` is innermost = top of stack).
pub open spec fn rev_sorts(stack: Seq<Sort>) -> Seq<Sort> {
    Seq::new(stack.len(), |d: int| stack[stack.len() - 1 - d])
}

fn check_unary_sort(unary_op: UnaryOp, a: Option<Sort>) -> (out: Option<Sort>)
    ensures
        out == match (unary_op, a) {
            (UnaryOp::Not, Some(Sort::Bool)) => Some(Sort::Bool),
            (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Int)) => Some(Sort::Int),
            (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Real)) => Some(Sort::Real),
            (UnaryOp::ToReal, Some(Sort::Int)) => Some(Sort::Real),
            (UnaryOp::ToInt | UnaryOp::Floor, Some(Sort::Real)) => Some(Sort::Int),
            (
                UnaryOp::Sqrt
                | UnaryOp::Exp
                | UnaryOp::Tanh
                | UnaryOp::Silu
                | UnaryOp::Sigmoid
                | UnaryOp::Gelu
                | UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Log
                | UnaryOp::Rsqrt,
                Some(Sort::Real),
            ) => Some(Sort::Real),
            _ => None,
        },
{
    match (unary_op, a) {
        (UnaryOp::Not, Some(Sort::Bool)) => Some(Sort::Bool),
        (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Int)) => Some(Sort::Int),
        (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Real)) => Some(Sort::Real),
        (UnaryOp::ToReal, Some(Sort::Int)) => Some(Sort::Real),
        (UnaryOp::ToInt | UnaryOp::Floor, Some(Sort::Real)) => Some(Sort::Int),
        (
            UnaryOp::Sqrt
            | UnaryOp::Exp
            | UnaryOp::Tanh
            | UnaryOp::Silu
            | UnaryOp::Sigmoid
            | UnaryOp::Gelu
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Log
            | UnaryOp::Rsqrt,
            Some(Sort::Real),
        ) => Some(Sort::Real),
        _ => None,
    }
}

fn check_binary_sort(binary_op: BinaryOp, l: Option<Sort>, r: Option<Sort>) -> (out: Option<Sort>)
    ensures
        out == match (binary_op, l, r) {
            (
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Min
                | BinaryOp::Max,
                Some(Sort::Int),
                Some(Sort::Int),
            ) => Some(Sort::Int),
            (
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Min
                | BinaryOp::Max,
                Some(Sort::Real),
                Some(Sort::Real),
            ) => Some(Sort::Real),
            (BinaryOp::Div, Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Real),
            (BinaryOp::FloorDiv | BinaryOp::Mod, Some(Sort::Int), Some(Sort::Int)) => {
                Some(Sort::Int)
            },
            (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Bool), Some(Sort::Bool)) => Some(Sort::Bool),
            (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Int), Some(Sort::Int)) => Some(Sort::Bool),
            (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Bool),
            (
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
                Some(Sort::Int),
                Some(Sort::Int),
            ) => Some(Sort::Bool),
            (
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
                Some(Sort::Real),
                Some(Sort::Real),
            ) => Some(Sort::Bool),
            (BinaryOp::And | BinaryOp::Or, Some(Sort::Bool), Some(Sort::Bool)) => Some(Sort::Bool),
            _ => None,
        },
{
    match (binary_op, l, r) {
        (
            BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Min
            | BinaryOp::Max,
            Some(Sort::Int),
            Some(Sort::Int),
        ) => Some(Sort::Int),
        (
            BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Min
            | BinaryOp::Max,
            Some(Sort::Real),
            Some(Sort::Real),
        ) => Some(Sort::Real),
        (BinaryOp::Div, Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Real),
        (BinaryOp::FloorDiv | BinaryOp::Mod, Some(Sort::Int), Some(Sort::Int)) => Some(Sort::Int),
        (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Bool), Some(Sort::Bool)) => Some(Sort::Bool),
        (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Int), Some(Sort::Int)) => Some(Sort::Bool),
        (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Bool),
        (
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge,
            Some(Sort::Int),
            Some(Sort::Int),
        ) => Some(Sort::Bool),
        (
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge,
            Some(Sort::Real),
            Some(Sort::Real),
        ) => Some(Sort::Bool),
        (BinaryOp::And | BinaryOp::Or, Some(Sort::Bool), Some(Sort::Bool)) => Some(Sort::Bool),
        _ => None,
    }
}

fn check_reduce_sort(kind: ReduceKind, bs: Option<Sort>) -> (out: Option<Sort>)
    ensures
        out == match (kind, bs) {
            (
                ReduceKind::Sum
                | ReduceKind::Product
                | ReduceKind::Min
                | ReduceKind::Max,
                Some(Sort::Int),
            ) => Some(Sort::Int),
            (
                ReduceKind::Sum
                | ReduceKind::Product
                | ReduceKind::Min
                | ReduceKind::Max,
                Some(Sort::Real),
            ) => Some(Sort::Real),
            (ReduceKind::All | ReduceKind::Any, Some(Sort::Bool)) => Some(Sort::Bool),
            _ => None,
        },
{
    match (kind, bs) {
        (
            ReduceKind::Sum
            | ReduceKind::Product
            | ReduceKind::Min
            | ReduceKind::Max,
            Some(Sort::Int),
        ) => Some(Sort::Int),
        (
            ReduceKind::Sum
            | ReduceKind::Product
            | ReduceKind::Min
            | ReduceKind::Max,
            Some(Sort::Real),
        ) => Some(Sort::Real),
        (ReduceKind::All | ReduceKind::Any, Some(Sort::Bool)) => Some(Sort::Bool),
        _ => None,
    }
}

fn check_expr_sort_binders(
    s: &OpSpec,
    rank: usize,
    stack: &mut Vec<Sort>,
    e: ValueId,
    op: Expr,
) -> (out: Option<Sort>)
    requires
        graph_ordered(s.math.nodes@),
        s.effects.access@.len() == s.domain.buffers@.len(),
        node_at(s.math.nodes@, e) == Some(op),
        matches!(op, Expr::Reduce { .. } | Expr::Fold { .. } | Expr::Let { .. }),
    ensures
        final(stack)@ == old(stack)@,
        out == expr_sort(s, rank as int, rev_sorts(old(stack)@), &e),
    decreases e.node, 0nat,
{
    match op {
        Expr::Reduce { kind, lo, hi, body } => {
            if !matches!(check_expr_sort(s, rank, stack, lo), Some(Sort::Int))
                || !matches!(check_expr_sort(s, rank, stack, hi), Some(Sort::Int)) {
                return None;
            }
            let ghost orig = stack@;
            stack.push(Sort::Int);
            assert(rev_sorts(stack@) =~= seq![Sort::Int] + rev_sorts(orig));
            let bs = check_expr_sort(s, rank, stack, body);
            let _ = stack.pop();
            assert(stack@ =~= orig);
            check_reduce_sort(kind, bs)
        },
        Expr::Fold { init, lo, hi, step } => {
            if !matches!(check_expr_sort(s, rank, stack, lo), Some(Sort::Int))
                || !matches!(check_expr_sort(s, rank, stack, hi), Some(Sort::Int)) {
                return None;
            }
            let Some(init_sort) = check_expr_sort(s, rank, stack, init) else {
                return None;
            };
            let ghost orig = stack@;
            stack.push(init_sort);
            stack.push(Sort::Int);
            assert(rev_sorts(stack@) =~= seq![Sort::Int, init_sort] + rev_sorts(orig));
            let ss = check_expr_sort(s, rank, stack, step);
            let _ = stack.pop();
            let _ = stack.pop();
            assert(stack@ =~= orig);
            match ss {
                Some(u) if sort_eq(u, init_sort) => Some(init_sort),
                _ => None,
            }
        },
        Expr::Let { value, body } => {
            let Some(vt) = check_expr_sort(s, rank, stack, value) else {
                return None;
            };
            let ghost orig = stack@;
            stack.push(vt);
            assert(rev_sorts(stack@) =~= seq![vt] + rev_sorts(orig));
            let bs = check_expr_sort(s, rank, stack, body);
            let _ = stack.pop();
            assert(stack@ =~= orig);
            bs
        },
        _ => None,
    }
}

fn check_expr_sort_leaf(s: &OpSpec, rank: usize, stack: &Vec<Sort>, op: Expr) -> (out: Option<Sort>)
    requires
        s.effects.access@.len() == s.domain.buffers@.len(),
        matches!(
            op,
            Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
                | Expr::Coord { .. }
                | Expr::Local { .. }
                | Expr::Length { .. }
        ),
    ensures
        out == match op {
            Expr::BoolLit { .. } => Some(Sort::Bool),
            Expr::IntLit { .. } => Some(Sort::Int),
            Expr::RealLit { .. } => Some(Sort::Real),
            Expr::Dim { id } => if (id as int) < s.domain.dims@.len() {
                Some(Sort::Int)
            } else {
                None
            },
            Expr::Scalar { id } => if (id as int) < s.domain.scalars@.len() {
                Some(scalar_sort(s.domain.scalars@[id as int].dtype))
            } else {
                None
            },
            Expr::Coord { axis } => if (axis as int) < rank as int {
                Some(Sort::Int)
            } else {
                None
            },
            Expr::Local { depth } => if (depth as int) < rev_sorts(stack@).len() {
                Some(rev_sorts(stack@)[depth as int])
            } else {
                None
            },
            Expr::Length { buf, axis } => if (buf as int) < s.domain.buffers@.len() && (axis as int)
                < s.domain.buffers@[buf as int].shape@.len() {
                Some(Sort::Int)
            } else {
                None
            },
            _ => None,
        },
{
    match op {
        Expr::BoolLit { .. } => Some(Sort::Bool),
        Expr::IntLit { .. } => Some(Sort::Int),
        Expr::RealLit { .. } => Some(Sort::Real),
        Expr::Dim { id } => if (id as usize) < s.domain.dims.len() {
            Some(Sort::Int)
        } else {
            None
        },
        Expr::Scalar { id } => if (id as usize) < s.domain.scalars.len() {
            Some(scalar_sort_exec(s.domain.scalars[id as usize].dtype))
        } else {
            None
        },
        Expr::Coord { axis } => if (axis as usize) < rank {
            Some(Sort::Int)
        } else {
            None
        },
        Expr::Local { depth } => if (depth as usize) < stack.len() {
            Some(stack[stack.len() - 1 - (depth as usize)])
        } else {
            None
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            if b < s.domain.buffers.len() && (axis as usize) < s.domain.buffers[b].shape.len() {
                Some(Sort::Int)
            } else {
                None
            }
        },
        _ => None,
    }
}

fn check_expr_sort_mem_cast(
    s: &OpSpec,
    rank: usize,
    stack: &mut Vec<Sort>,
    e: ValueId,
    op: Expr,
) -> (out: Option<Sort>)
    requires
        graph_ordered(s.math.nodes@),
        s.effects.access@.len() == s.domain.buffers@.len(),
        node_at(s.math.nodes@, e) == Some(op),
        operands_before(op, e.node as int),
        matches!(
            op,
            Expr::At { .. }
                | Expr::Read { .. }
                | Expr::Cast { .. }
                | Expr::Quantize { .. }
                | Expr::Decode { .. }
        ),
    ensures
        final(stack)@ == old(stack)@,
        out == expr_sort(s, rank as int, rev_sorts(old(stack)@), &e),
    decreases e.node, 0nat,
{
    match op {
        Expr::At { value, index, .. } => {
            if matches!(check_expr_sort(s, rank, stack, index), Some(Sort::Int)) {
                check_expr_sort(s, 1, stack, value)
            } else {
                None
            }
        },
        Expr::Read { buf, index } => {
            let b = buf as usize;
            if b < s.domain.buffers.len()
                && matches!(
                s.effects.access[b],
                Access::In | Access::InOut,
            )
                && matches!(check_expr_sort(s, rank, stack, index), Some(Sort::Int)) {
                Some(scalar_sort_exec(s.domain.buffers[b].dtype))
            } else {
                None
            }
        },
        Expr::Cast { arg, .. } => match check_expr_sort(s, rank, stack, arg) {
            Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Real),
            _ => None,
        },
        Expr::Quantize { arg, .. } => match check_expr_sort(s, rank, stack, arg) {
            Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Int),
            _ => None,
        },
        Expr::Decode { from, bits } => {
            if matches!(check_expr_sort(s, rank, stack, bits), Some(Sort::Int)) {
                Some(scalar_sort_exec(from))
            } else {
                None
            }
        },
        _ => None,
    }
}

fn check_expr_sort_arith_if(
    s: &OpSpec,
    rank: usize,
    stack: &mut Vec<Sort>,
    e: ValueId,
    op: Expr,
) -> (out: Option<Sort>)
    requires
        graph_ordered(s.math.nodes@),
        s.effects.access@.len() == s.domain.buffers@.len(),
        node_at(s.math.nodes@, e) == Some(op),
        operands_before(op, e.node as int),
        matches!(op, Expr::If { .. } | Expr::Unary { .. } | Expr::Binary { .. }),
    ensures
        final(stack)@ == old(stack)@,
        out == expr_sort(s, rank as int, rev_sorts(old(stack)@), &e),
    decreases e.node, 0nat,
{
    match op {
        Expr::If { cond, then_expr, else_expr } => {
            let c = check_expr_sort(s, rank, stack, cond);
            let t = check_expr_sort(s, rank, stack, then_expr);
            match (c, t) {
                (Some(Sort::Bool), Some(ts)) => {
                    let es = check_expr_sort(s, rank, stack, else_expr);
                    match es {
                        Some(u) if sort_eq(u, ts) => Some(ts),
                        _ => None,
                    }
                },
                _ => None,
            }
        },
        Expr::Unary { unary_op, arg } => check_unary_sort(
            unary_op,
            check_expr_sort(s, rank, stack, arg),
        ),
        Expr::Binary { binary_op, lhs, rhs } => {
            let l = check_expr_sort(s, rank, stack, lhs);
            let r = check_expr_sort(s, rank, stack, rhs);
            check_binary_sort(binary_op, l, r)
        },
        _ => None,
    }
}

fn check_expr_sort(s: &OpSpec, rank: usize, stack: &mut Vec<Sort>, e: ValueId) -> (out: Option<
    Sort,
>)
    requires
        graph_ordered(s.math.nodes@),
        s.effects.access@.len() == s.domain.buffers@.len(),
    ensures
        final(stack)@ == old(stack)@,
        out == expr_sort(s, rank as int, rev_sorts(old(stack)@), &e),
    decreases e.node, 1nat,
{
    if e.output != 0 || (e.node as usize) >= s.math.nodes.len() {
        return None;
    }
    let op = s.math.nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    assert(node_at(s.math.nodes@, e) == Some(op));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => check_expr_sort_leaf(s, rank, stack, op),
        Expr::At { .. }
        | Expr::Read { .. }
        | Expr::Cast { .. }
        | Expr::Quantize { .. }
        | Expr::Decode { .. } => check_expr_sort_mem_cast(s, rank, stack, e, op),
        Expr::If { .. } | Expr::Unary { .. } | Expr::Binary { .. } => check_expr_sort_arith_if(
            s,
            rank,
            stack,
            e,
            op,
        ),
        Expr::Reduce { .. } | Expr::Fold { .. } | Expr::Let { .. } => check_expr_sort_binders(
            s,
            rank,
            stack,
            e,
            op,
        ),
    }
}

/// Complete executable structural well-formedness checker for arbitrary-rank `OpSpec`s.
pub fn check_spec_well_formed(s: &OpSpec) -> (res: Result<Vec<Option<usize>>, StructureError>)
    ensures
        res is Ok ==> well_formed(s) && crate::graph::indexed(s, res->Ok_0@),
        res is Err ==> !well_formed(s),
{
    let slots = match index_outputs(s) {
        Ok(v) => v,
        Err(_) => return Err(StructureError::InvalidMathGraph),
    };
    if !valid_policies(s) {
        return Err(StructureError::InvalidNumerics);
    }
    let d = &s.domain;
    if d.dims.len() as u64 > 4294967296u64 || d.scalars.len() as u64 > 4294967296u64
        || d.buffers.len() as u64 > 4294967296u64 {
        return Err(StructureError::Capacity);
    }
    let mut i = 0;
    while i < d.dims.len()
        invariant
            d == &s.domain,
            i <= d.dims.len(),
            forall|j: int| 0 <= j < i ==> dim_bound_well_formed(#[trigger] d.dims@[j]),
        decreases d.dims.len() - i,
    {
        let b = d.dims[i];
        if b.multiple_of == 0 || b.min > b.max {
            assert(!dim_bound_well_formed(d.dims@[i as int]));
            return Err(StructureError::InvalidDimBound);
        }
        i += 1;
    }
    let mut si = 0;
    while si < d.scalars.len()
        invariant
            d == &s.domain,
            si <= d.scalars.len(),
            forall|j: int| 0 <= j < si ==> scalar_well_formed(s, j),
        decreases d.scalars.len() - si,
    {
        let sc = d.scalars[si];
        if let Some(dim_id) = sc.binds_dim {
            if (dim_id as usize) >= d.dims.len() || !is_integer_storage(sc.dtype) {
                assert(!scalar_well_formed(s, si as int));
                return Err(StructureError::InvalidScalarDecl);
            }
        }
        if let Some(r) = sc.value_range {
            if !check_range_wf(r) {
                assert(!scalar_well_formed(s, si as int));
                return Err(StructureError::InvalidScalarDecl);
            }
        }
        si += 1;
    }
    let mut bi = 0;
    while bi < d.buffers.len()
        invariant
            d == &s.domain,
            effects_well_formed(s),
            bi <= d.buffers.len(),
            forall|j: int| 0 <= j < bi ==> buffer_well_formed(s, j),
        decreases d.buffers.len() - bi,
    {
        let b = &d.buffers[bi];
        if b.shape.is_empty() || !check_shape_wf(&d.dims, &b.shape) {
            assert(!buffer_well_formed(s, bi as int));
            return Err(StructureError::InvalidBufferDecl);
        }
        if let Some(r) = b.value_range {
            if !check_range_wf(r) || !matches!(s.effects.access[bi], Access::In | Access::InOut) {
                assert(!buffer_well_formed(s, bi as int));
                return Err(StructureError::InvalidBufferDecl);
            }
        }
        if let Some(inv) = b.elem_invariant {
            if !matches!(s.effects.access[bi], Access::In) || !is_integer_storage(b.dtype) {
                assert(!buffer_well_formed(s, bi as int));
                return Err(StructureError::InvalidBufferDecl);
            }
            if let Uniqueness::UniqueExcept(v) = inv {
                if !check_int_representable(b.dtype, v) {
                    assert(!buffer_well_formed(s, bi as int));
                    return Err(StructureError::InvalidBufferDecl);
                }
            }
        }
        bi += 1;
    }
    let mut stack: Vec<Sort> = Vec::new();
    let mut ci = 0;
    while ci < d.constraints.len()
        invariant
            d == &s.domain,
            crate::graph::indexed(s, slots@),
            stack@.len() == 0,
            ci <= d.constraints.len(),
            forall|j: int|
                0 <= j < ci ==> expr_sort(s, 0, Seq::empty(), #[trigger] &d.constraints@[j])
                    == Some(Sort::Bool),
        decreases d.constraints.len() - ci,
    {
        assert(rev_sorts(stack@) =~= Seq::<Sort>::empty());
        if !matches!(check_expr_sort(s, 0, &mut stack, d.constraints[ci]), Some(Sort::Bool)) {
            assert(expr_sort(s, 0, Seq::empty(), &d.constraints@[ci as int]) != Some(Sort::Bool));
            return Err(StructureError::InvalidConstraint);
        }
        ci += 1;
    }
    let mut oi = 0;
    while oi < s.math.outputs.len()
        invariant
            crate::graph::indexed(s, slots@),
            domain_well_formed(s),
            stack@.len() == 0,
            oi <= s.math.outputs.len(),
            forall|j: int|
                0 <= j < oi ==> {
                    let o = #[trigger] s.math.outputs@[j];
                    output_def_well_formed(s, o.target, &o.body)
                },
        decreases s.math.outputs.len() - oi,
    {
        let o = &s.math.outputs[oi];
        let target = o.target as usize;
        assert(target < s.domain.buffers.len());
        let rank = s.domain.buffers[target].shape.len();
        let expected = scalar_sort_exec(s.domain.buffers[target].dtype);
        assert(rev_sorts(stack@) =~= Seq::<Sort>::empty());
        let actual = check_expr_sort(s, rank, &mut stack, o.body);
        if !matches!(actual, Some(t) if sort_eq(t, expected)) {
            assert(!output_def_well_formed(s, o.target, &o.body));
            return Err(StructureError::InvalidOutputTyping);
        }
        oi += 1;
    }
    proof {
        lemma_indexed_math(s, slots@);
    }
    Ok(slots)
}

/// Verified layout tables computed by `check_graph_well_formed`.
pub struct GraphLayout {
    /// Output slot index for `ref_spec` (`ref_buf -> Some(output_idx)` for `Out|InOut`).
    pub ref_output_slots: Vec<Option<usize>>,
    /// Bijection from `ref_buf` to its unique external slot ID in `graph.slots`.
    pub ref_buf_to_slot: Vec<u32>,
    /// Per-call output index maps (`call_idx -> (local_buf -> Some(call_output_idx))`).
    pub call_output_slots: Vec<Vec<Option<usize>>>,
}

impl GraphLayout {
    pub open spec fn valid(&self, ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
        &&& crate::graph::indexed(ref_spec, self.ref_output_slots@)
        &&& self.ref_buf_to_slot@.len() == ref_spec.domain.buffers@.len()
        &&& forall|rb: int|
            0 <= rb < self.ref_buf_to_slot@.len() ==> {
                let sid = #[trigger] self.ref_buf_to_slot@[rb];
                (sid as int) < graph.slots@.len() && slot_ref_buf(graph.slots@[sid as int].kind)
                    == Some(rb as u32) && slot_for_ref_buf(graph, rb as u32) == Some(sid)
            }
        &&& self.call_output_slots@.len() == graph.calls@.len()
        &&& forall|ci: int|
            0 <= ci < graph.calls@.len() ==> crate::graph::indexed(
                &graph.calls@[ci].spec,
                #[trigger] self.call_output_slots@[ci]@,
            )
    }
}

fn check_dim_bound_covers(call_b: DimBound, ref_b: DimBound) -> (ok: bool)
    ensures
        ok == dim_bound_covers(call_b, ref_b),
{
    call_b.multiple_of > 0 && call_b.min <= ref_b.min && ref_b.max <= call_b.max && (
    ref_b.multiple_of % call_b.multiple_of == 0 || (ref_b.min == ref_b.max && ref_b.min
        % call_b.multiple_of == 0))
}

fn check_range_covers(call_r: Option<CoreValueRange>, ref_r: Option<CoreValueRange>) -> (ok: bool)
    ensures
        ok == range_covers(call_r, ref_r),
{
    match call_r {
        None => true,
        Some(cr) => match ref_r {
            Some(rr) => {
                proof {
                    lemma_dy_to_rat_wf(cr.lo);
                    lemma_dy_to_rat_wf(rr.lo);
                    lemma_dy_to_rat_wf(rr.hi);
                    lemma_dy_to_rat_wf(cr.hi);
                    rounding_proofs::lemma_rat_compare(dy_to_rat(cr.lo), dy_to_rat(rr.lo));
                    rounding_proofs::lemma_rat_compare(dy_to_rat(rr.hi), dy_to_rat(cr.hi));
                }
                dy_le(cr.lo, rr.lo) && dy_le(rr.hi, cr.hi)
            },
            None => false,
        },
    }
}

fn check_scalar_decl_covers(call_sc: ScalarDecl, ref_sc: ScalarDecl, dim_map: &Vec<u32>) -> (ok:
    bool)
    ensures
        ok == scalar_decl_covers(call_sc, ref_sc, dim_map@),
{
    if !storage_eq(call_sc.dtype, ref_sc.dtype) || (call_sc.positive && !ref_sc.positive)
        || !check_range_covers(call_sc.value_range, ref_sc.value_range) {
        return false;
    }
    match call_sc.binds_dim {
        None => true,
        Some(cd) => {
            if (cd as usize) >= dim_map.len() {
                false
            } else {
                let mapped = dim_map[cd as usize];
                matches!(ref_sc.binds_dim, Some(rd) if rd == mapped)
            }
        },
    }
}

fn check_slots_and_bijection(ref_spec: &OpSpec, graph: &GraphSpec) -> (res: Result<
    Vec<u32>,
    GraphViolation,
>)
    requires
        well_formed(ref_spec),
    ensures
        res is Ok ==> {
            let map = res->Ok_0@;
            &&& graph.slots@.len() <= 4294967296
            &&& forall|sid: int|
                0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid)
            &&& forall|s1: int, s2: int|
                0 <= s1 < graph.slots@.len() && 0 <= s2 < graph.slots@.len() && s1 != s2
                    && slot_ref_buf(#[trigger] graph.slots@[s1].kind) is Some ==> slot_ref_buf(
                    graph.slots@[s1].kind,
                ) != slot_ref_buf(#[trigger] graph.slots@[s2].kind)
            &&& map.len() == ref_spec.domain.buffers@.len()
            &&& forall|rb: int|
                0 <= rb < map.len() ==> {
                    let sid = #[trigger] map[rb];
                    (sid as int) < graph.slots@.len() && slot_ref_buf(graph.slots@[sid as int].kind)
                        == Some(rb as u32) && slot_for_ref_buf(graph, rb as u32) == Some(sid)
                }
        },
        res is Err ==> !graph_well_formed(ref_spec, graph),
{
    if graph.slots.len() as u64 > 4294967296u64 {
        return Err(
            GraphViolation::MalformedGraph {
                opt_call: None,
                opt_slot: None,
                code: StructureError::Capacity,
            },
        );
    }
    let n_ref = ref_spec.domain.buffers.len();
    let mut ref_to_slot: Vec<Option<u32>> = Vec::with_capacity(n_ref);
    let mut k = 0;
    while k < n_ref
        invariant
            k <= n_ref,
            ref_to_slot.len() == k,
            forall|j: int| 0 <= j < k ==> (#[trigger] ref_to_slot@[j]) is None,
        decreases n_ref - k,
    {
        ref_to_slot.push(None);
        k += 1;
    }

    let mut sid = 0;
    while sid < graph.slots.len()
        invariant
            well_formed(ref_spec),
            n_ref == ref_spec.domain.buffers.len(),
            ref_to_slot.len() == n_ref,
            sid <= graph.slots.len() <= 4294967296,
            forall|j: int| 0 <= j < sid ==> slot_well_formed(ref_spec, graph, j),
            forall|s1: int, s2: int|
                0 <= s1 < sid && 0 <= s2 < sid && s1 != s2 && slot_ref_buf(
                    #[trigger] graph.slots@[s1].kind,
                ) is Some ==> slot_ref_buf(graph.slots@[s1].kind) != slot_ref_buf(
                    #[trigger] graph.slots@[s2].kind,
                ),
            forall|rb: int|
                0 <= rb < n_ref ==> match #[trigger] ref_to_slot@[rb] {
                    None => forall|j: int|
                        0 <= j < sid ==> slot_ref_buf(#[trigger] graph.slots@[j].kind) != Some(
                            rb as u32,
                        ),
                    Some(s) => (s as int) < sid && slot_ref_buf(graph.slots@[s as int].kind)
                        == Some(rb as u32),
                },
        decreases graph.slots.len() - sid,
    {
        let sl = &graph.slots[sid];
        if sl.shape.is_empty() || !check_shape_wf(&ref_spec.domain.dims, &sl.shape) {
            assert(!slot_well_formed(ref_spec, graph, sid as int));
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: None,
                    opt_slot: Some(sid as u32),
                    code: StructureError::InvalidSlotDecl,
                },
            );
        }
        if let Some(r) = sl.value_range {
            if !check_range_wf(r) {
                assert(!slot_well_formed(ref_spec, graph, sid as int));
                return Err(
                    GraphViolation::MalformedGraph {
                        opt_call: None,
                        opt_slot: Some(sid as u32),
                        code: StructureError::InvalidSlotDecl,
                    },
                );
            }
        }
        let maybe_rb = match sl.kind {
            SlotKind::ExternalIn { ref_buf } => Some((ref_buf, Access::In)),
            SlotKind::ExternalOut { ref_buf } => Some((ref_buf, Access::Out)),
            SlotKind::State { ref_buf } => Some((ref_buf, Access::InOut)),
            SlotKind::Intermediate => None,
        };
        if let Some((rb, req_access)) = maybe_rb {
            let rbi = rb as usize;
            if rbi >= n_ref || !access_eq(ref_spec.effects.access[rbi], req_access) || !storage_eq(
                sl.dtype,
                ref_spec.domain.buffers[rbi].dtype,
            ) || !check_shape_eq(&sl.shape, &ref_spec.domain.buffers[rbi].shape) {
                assert(!slot_well_formed(ref_spec, graph, sid as int));
                return Err(
                    GraphViolation::MalformedGraph {
                        opt_call: None,
                        opt_slot: Some(sid as u32),
                        code: StructureError::InvalidSlotDecl,
                    },
                );
            }
            if let Some(prev) = ref_to_slot[rbi] {
                assert(prev < sid && slot_ref_buf(graph.slots@[prev as int].kind) == Some(rb));
                assert(slot_ref_buf(graph.slots@[sid as int].kind) == Some(rb));
                return Err(
                    GraphViolation::MalformedGraph {
                        opt_call: None,
                        opt_slot: Some(sid as u32),
                        code: StructureError::DuplicateExternalSlot,
                    },
                );
            }
            ref_to_slot[rbi] = Some(sid as u32);
        }
        sid += 1;
    }

    let mut map: Vec<u32> = Vec::with_capacity(n_ref);
    let mut rb = 0;
    while rb < n_ref
        invariant
            well_formed(ref_spec),
            n_ref == ref_spec.domain.buffers.len(),
            ref_to_slot.len() == n_ref,
            rb <= n_ref,
            map.len() == rb,
            forall|s1: int, s2: int|
                0 <= s1 < graph.slots@.len() && 0 <= s2 < graph.slots@.len() && s1 != s2
                    && slot_ref_buf(#[trigger] graph.slots@[s1].kind) is Some ==> slot_ref_buf(
                    graph.slots@[s1].kind,
                ) != slot_ref_buf(#[trigger] graph.slots@[s2].kind),
            forall|r: int|
                0 <= r < n_ref ==> match #[trigger] ref_to_slot@[r] {
                    None => forall|j: int|
                        0 <= j < graph.slots@.len() ==> slot_ref_buf(
                            #[trigger] graph.slots@[j].kind,
                        ) != Some(r as u32),
                    Some(s) => (s as int) < graph.slots@.len() && slot_ref_buf(
                        graph.slots@[s as int].kind,
                    ) == Some(r as u32),
                },
            forall|r: int|
                0 <= r < rb ==> {
                    let s = #[trigger] map@[r];
                    (s as int) < graph.slots@.len() && slot_ref_buf(graph.slots@[s as int].kind)
                        == Some(r as u32) && slot_for_ref_buf(graph, r as u32) == Some(s)
                },
        decreases n_ref - rb,
    {
        match ref_to_slot[rb] {
            Some(s) => {
                proof {
                    assert(slot_ref_buf(graph.slots@[s as int].kind) == Some(rb as u32));
                    assert(exists|j: int|
                        0 <= j < graph.slots@.len() && slot_ref_buf(#[trigger] graph.slots@[j].kind)
                            == Some(rb as u32));
                    let chosen = choose|j: int|
                        0 <= j < graph.slots@.len() && slot_ref_buf(#[trigger] graph.slots@[j].kind)
                            == Some(rb as u32);
                    if chosen != s as int {
                        assert(slot_ref_buf(graph.slots@[chosen].kind) != slot_ref_buf(
                            graph.slots@[s as int].kind,
                        ));
                    }
                    assert(slot_for_ref_buf(graph, rb as u32) == Some(s));
                }
                map.push(s);
            },
            None => {
                assert(forall|j: int|
                    0 <= j < graph.slots@.len() ==> slot_ref_buf(#[trigger] graph.slots@[j].kind)
                        != Some(rb as u32));
                assert(slot_for_ref_buf(graph, rb as u32) is None);
                return Err(
                    GraphViolation::MalformedGraph {
                        opt_call: None,
                        opt_slot: None,
                        code: StructureError::MissingExternalSlot,
                    },
                );
            },
        }
        rb += 1;
    }
    Ok(map)
}

fn check_state_transitions(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ref_buf_to_slot: &Vec<u32>,
) -> (res: Result<(), GraphViolation>)
    requires
        well_formed(ref_spec),
        ref_buf_to_slot@.len() == ref_spec.domain.buffers@.len(),
        forall|rb: int|
            0 <= rb < ref_buf_to_slot@.len() ==> {
                let s = #[trigger] ref_buf_to_slot@[rb];
                (s as int) < graph.slots@.len() && slot_ref_buf(graph.slots@[s as int].kind)
                    == Some(rb as u32)
            },
        forall|sid: int| 0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
        forall|s1: int, s2: int|
            0 <= s1 < graph.slots@.len() && 0 <= s2 < graph.slots@.len() && s1 != s2
                && slot_ref_buf(#[trigger] graph.slots@[s1].kind) is Some ==> slot_ref_buf(
                graph.slots@[s1].kind,
            ) != slot_ref_buf(#[trigger] graph.slots@[s2].kind),
    ensures
        res is Ok ==> {
            &&& forall|ti: int|
                0 <= ti < graph.states@.len() ==> state_transition_well_formed(ref_spec, graph, ti)
            &&& forall|t1: int, t2: int|
                0 <= t1 < graph.states@.len() && 0 <= t2 < graph.states@.len() && t1 != t2 ==> (
                #[trigger] graph.states@[t1]).ref_state_buf != (
                #[trigger] graph.states@[t2]).ref_state_buf
            &&& forall|rb: int|
                0 <= rb < ref_spec.domain.buffers@.len() && access_at(ref_spec, rb) == Some(
                    Access::InOut,
                ) ==> exists|ti: int|
                    0 <= ti < graph.states@.len() && (#[trigger] graph.states@[ti]).ref_state_buf
                        == rb as u32
        },
        res is Err ==> !graph_well_formed(ref_spec, graph),
{
    let n_ref = ref_spec.domain.buffers.len();
    let mut seen: Vec<Option<usize>> = Vec::with_capacity(n_ref);
    let mut k = 0;
    while k < n_ref
        invariant
            k <= n_ref,
            seen.len() == k,
            forall|j: int| 0 <= j < k ==> (#[trigger] seen@[j]) is None,
        decreases n_ref - k,
    {
        seen.push(None);
        k += 1;
    }

    let mut ti = 0;
    while ti < graph.states.len()
        invariant
            well_formed(ref_spec),
            n_ref == ref_spec.domain.buffers.len(),
            seen.len() == n_ref,
            ref_buf_to_slot@.len() == n_ref,
            forall|rb: int|
                0 <= rb < n_ref ==> {
                    let s = #[trigger] ref_buf_to_slot@[rb];
                    (s as int) < graph.slots@.len() && slot_ref_buf(graph.slots@[s as int].kind)
                        == Some(rb as u32)
                },
            forall|sid: int|
                0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
            forall|s1: int, s2: int|
                0 <= s1 < graph.slots@.len() && 0 <= s2 < graph.slots@.len() && s1 != s2
                    && slot_ref_buf(#[trigger] graph.slots@[s1].kind) is Some ==> slot_ref_buf(
                    graph.slots@[s1].kind,
                ) != slot_ref_buf(#[trigger] graph.slots@[s2].kind),
            ti <= graph.states.len(),
            forall|j: int| 0 <= j < ti ==> state_transition_well_formed(ref_spec, graph, j),
            forall|t1: int, t2: int|
                0 <= t1 < ti && 0 <= t2 < ti && t1 != t2 ==> (
                #[trigger] graph.states@[t1]).ref_state_buf != (
                #[trigger] graph.states@[t2]).ref_state_buf,
            forall|rb: int|
                0 <= rb < n_ref ==> match #[trigger] seen@[rb] {
                    None => forall|j: int|
                        0 <= j < ti ==> (#[trigger] graph.states@[j]).ref_state_buf != rb as u32,
                    Some(idx) => idx < ti && graph.states@[idx as int].ref_state_buf == rb as u32,
                },
        decreases graph.states.len() - ti,
    {
        let tr = graph.states[ti];
        let rbi = tr.ref_state_buf as usize;
        if rbi >= n_ref || !matches!(ref_spec.effects.access[rbi], Access::InOut) {
            assert(!state_transition_well_formed(ref_spec, graph, ti as int));
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: None,
                    opt_slot: Some(tr.write_slot),
                    code: StructureError::InvalidSlotDecl,
                },
            );
        }
        let expected_slot = ref_buf_to_slot[rbi];
        if tr.read_slot != expected_slot {
            assert(!state_transition_well_formed(ref_spec, graph, ti as int)) by {
                if state_transition_well_formed(ref_spec, graph, ti as int) {
                    assert(slot_ref_buf(graph.slots@[tr.read_slot as int].kind) == Some(
                        tr.ref_state_buf,
                    ));
                    assert(slot_ref_buf(graph.slots@[expected_slot as int].kind) == Some(
                        tr.ref_state_buf,
                    ));
                }
            };
            return Err(
                GraphViolation::WrongStateSlot {
                    ref_state_buf: tr.ref_state_buf,
                    expected_slot,
                    actual_slot: tr.read_slot,
                },
            );
        }
        if tr.write_slot != expected_slot {
            assert(!state_transition_well_formed(ref_spec, graph, ti as int));
            return Err(
                GraphViolation::WrongStateSlot {
                    ref_state_buf: tr.ref_state_buf,
                    expected_slot,
                    actual_slot: tr.write_slot,
                },
            );
        }
        if tr.null_slot_protected != ref_spec.effects.null_slot_protected[rbi] {
            assert(!state_transition_well_formed(ref_spec, graph, ti as int));
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: None,
                    opt_slot: Some(expected_slot),
                    code: StructureError::InvalidEffects,
                },
            );
        }
        assert(graph.slots@[expected_slot as int].kind == (SlotKind::State {
            ref_buf: tr.ref_state_buf,
        })) by {
            assert(slot_well_formed(ref_spec, graph, expected_slot as int));
            assert(slot_ref_buf(graph.slots@[expected_slot as int].kind) == Some(tr.ref_state_buf));
        };
        if let Some(prev) = seen[rbi] {
            assert(prev < ti && graph.states@[prev as int].ref_state_buf == tr.ref_state_buf);
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: None,
                    opt_slot: Some(expected_slot),
                    code: StructureError::DuplicateStateTransition,
                },
            );
        }
        seen[rbi] = Some(ti);
        ti += 1;
    }

    let mut rb = 0;
    while rb < n_ref
        invariant
            well_formed(ref_spec),
            n_ref == ref_spec.domain.buffers.len(),
            seen.len() == n_ref,
            rb <= n_ref,
            forall|r: int|
                0 <= r < n_ref ==> match #[trigger] seen@[r] {
                    None => forall|j: int|
                        0 <= j < graph.states@.len() ==> (#[trigger] graph.states@[j]).ref_state_buf
                            != r as u32,
                    Some(idx) => idx < graph.states@.len()
                        && graph.states@[idx as int].ref_state_buf == r as u32,
                },
            forall|r: int|
                0 <= r < rb && access_at(ref_spec, r) == Some(Access::InOut) ==> exists|ti: int|
                    0 <= ti < graph.states@.len() && (#[trigger] graph.states@[ti]).ref_state_buf
                        == r as u32,
        decreases n_ref - rb,
    {
        if matches!(ref_spec.effects.access[rb], Access::InOut) && seen[rb].is_none() {
            assert(forall|j: int|
                0 <= j < graph.states@.len() ==> (#[trigger] graph.states@[j]).ref_state_buf
                    != rb as u32);
            proof {
                if graph_well_formed(ref_spec, graph) {
                    assert(access_at(ref_spec, rb as int) == Some(Access::InOut));
                    assert(exists|ti: int|
                        0 <= ti < graph.states@.len() && (
                        #[trigger] graph.states@[ti]).ref_state_buf == rb as u32);
                    assert(false);
                }
            }
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: None,
                    opt_slot: None,
                    code: StructureError::MissingStateTransition,
                },
            );
        }
        rb += 1;
    }
    Ok(())
}

fn check_single_call(ref_spec: &OpSpec, graph: &GraphSpec, ci: usize) -> (res: Result<
    Vec<Option<usize>>,
    GraphViolation,
>)
    requires
        well_formed(ref_spec),
        ci < graph.calls@.len(),
        forall|sid: int| 0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
    ensures
        res is Ok ==> call_well_formed(ref_spec, graph, ci as int) && crate::graph::indexed(
            &graph.calls@[ci as int].spec,
            res->Ok_0@,
        ),
        res is Err ==> !call_well_formed(ref_spec, graph, ci as int),
{
    let call = &graph.calls[ci];
    let bnd = &call.binding;
    let call_slots = match check_spec_well_formed(&call.spec) {
        Ok(v) => v,
        Err(code) => {
            return Err(GraphViolation::MalformedGraph { opt_call: Some(ci), opt_slot: None, code });
        },
    };
    if !check_acc_dtype_ok(call.spec.numerics.min_acc_dtype, ref_spec.numerics.min_acc_dtype) {
        return Err(
            GraphViolation::InsufficientAccDtype {
                call: ci,
                actual: call.spec.numerics.min_acc_dtype,
                required: ref_spec.numerics.min_acc_dtype,
            },
        );
    }
    if matches!(ref_spec.numerics.mode, Mode::ExactAlgebraic)
        && !matches!(
        call.spec.numerics.mode,
        Mode::ExactAlgebraic
    ) {
        proof {
            if call_contract_strict(ref_spec, graph, ci as int) {
                reveal(call_contract_strict);
                assert(false);
            }
        }
        return Err(
            GraphViolation::MalformedGraph {
                opt_call: Some(ci),
                opt_slot: None,
                code: StructureError::CallModeIncompatible,
            },
        );
    }
    if bnd.dims.len() != call.spec.domain.dims.len() || bnd.scalars.len()
        != call.spec.domain.scalars.len() || bnd.buffers.len() != call.spec.domain.buffers.len() {
        return Err(
            GraphViolation::MalformedGraph {
                opt_call: Some(ci),
                opt_slot: None,
                code: StructureError::CallBindingLength,
            },
        );
    }
    let mut di = 0;
    while di < bnd.dims.len()
        invariant
            call == &graph.calls@[ci as int],
            bnd == &call.binding,
            bnd.dims.len() == call.spec.domain.dims.len(),
            di <= bnd.dims.len(),
            forall|j: int|
                0 <= j < di ==> {
                    let rd = #[trigger] bnd.dims@[j];
                    (rd as int) < ref_spec.domain.dims@.len() && dim_bound_covers(
                        call.spec.domain.dims@[j],
                        ref_spec.domain.dims@[rd as int],
                    )
                },
        decreases bnd.dims.len() - di,
    {
        let rd = bnd.dims[di] as usize;
        if rd >= ref_spec.domain.dims.len() {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: None,
                    code: StructureError::CallDimOutOfRange,
                },
            );
        }
        if !check_dim_bound_covers(call.spec.domain.dims[di], ref_spec.domain.dims[rd]) {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: None,
                    code: StructureError::CallDimNarrowed,
                },
            );
        }
        di += 1;
    }

    let mut si = 0;
    while si < bnd.scalars.len()
        invariant
            call == &graph.calls@[ci as int],
            bnd == &call.binding,
            bnd.scalars.len() == call.spec.domain.scalars.len(),
            si <= bnd.scalars.len(),
            forall|j: int|
                0 <= j < si ==> {
                    let rs = #[trigger] bnd.scalars@[j];
                    (rs as int) < ref_spec.domain.scalars@.len() && scalar_decl_covers(
                        call.spec.domain.scalars@[j],
                        ref_spec.domain.scalars@[rs as int],
                        bnd.dims@,
                    )
                },
        decreases bnd.scalars.len() - si,
    {
        let rs = bnd.scalars[si] as usize;
        if rs >= ref_spec.domain.scalars.len() {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: None,
                    code: StructureError::CallScalarOutOfRange,
                },
            );
        }
        if !check_scalar_decl_covers(
            call.spec.domain.scalars[si],
            ref_spec.domain.scalars[rs],
            &bnd.dims,
        ) {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: None,
                    code: StructureError::CallScalarIncompatible,
                },
            );
        }
        si += 1;
    }

    let mut bi = 0;
    while bi < bnd.buffers.len()
        invariant
            well_formed(ref_spec),
            well_formed(&call.spec),
            call == &graph.calls@[ci as int],
            bnd == &call.binding,
            bnd.buffers.len() == call.spec.domain.buffers.len(),
            forall|sid: int|
                0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
            bi <= bnd.buffers.len(),
            forall|j: int|
                0 <= j < bi ==> {
                    let sid = #[trigger] bnd.buffers@[j];
                    &&& (sid as int) < graph.slots@.len()
                    &&& call.spec.domain.buffers@[j].dtype == graph.slots@[sid as int].dtype
                    &&& shape_equiv_under(
                        call.spec.domain.buffers@[j].shape@,
                        bnd.dims@,
                        graph.slots@[sid as int].shape@,
                    )
                    &&& out_or_inout_at(&call.spec, j) ==> {
                        &&& !(graph.slots@[sid as int].kind is ExternalIn)
                        &&& match graph.slots@[sid as int].kind {
                            SlotKind::ExternalOut { .. } => !null_slot_protected_at(&call.spec, j),
                            SlotKind::State { ref_buf } => {
                                &&& null_slot_protected_at(&call.spec, j) == null_slot_protected_at(
                                    ref_spec,
                                    ref_buf as int,
                                )
                                &&& (!null_slot_protected_at(ref_spec, ref_buf as int) || access_at(
                                    &call.spec,
                                    j,
                                ) == Some(Access::InOut))
                            },
                            _ => true,
                        }
                    }
                },
            forall|j1: int, j2: int|
                0 <= j1 < bi && 0 <= j2 < bi && j1 != j2 && (out_or_inout_at(&call.spec, j1)
                    || out_or_inout_at(&call.spec, j2)) ==> #[trigger] bnd.buffers@[j1]
                    != #[trigger] bnd.buffers@[j2],
        decreases bnd.buffers.len() - bi,
    {
        let sid = bnd.buffers[bi];
        let sidx = sid as usize;
        if sidx >= graph.slots.len() {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: Some(sid),
                    code: StructureError::CallSlotOutOfRange,
                },
            );
        }
        if !storage_eq(call.spec.domain.buffers[bi].dtype, graph.slots[sidx].dtype) {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: Some(sid),
                    code: StructureError::CallSlotTypeMismatch,
                },
            );
        }
        if !check_shape_equiv_under(
            &call.spec.domain.buffers[bi].shape,
            &bnd.dims,
            &graph.slots[sidx].shape,
        ) {
            return Err(
                GraphViolation::MalformedGraph {
                    opt_call: Some(ci),
                    opt_slot: Some(sid),
                    code: StructureError::CallSlotShapeMismatch,
                },
            );
        }
        let bi_writable = matches!(call.spec.effects.access[bi], Access::Out | Access::InOut);
        if bi_writable {
            match graph.slots[sidx].kind {
                SlotKind::ExternalIn { .. } => {
                    return Err(
                        GraphViolation::IllegalWrite { call: ci, local_buf: bi as u32, slot: sid },
                    );
                },
                SlotKind::ExternalOut { .. } => {
                    if call.spec.effects.null_slot_protected[bi] {
                        proof {
                            if call_contract_strict(ref_spec, graph, ci as int) {
                                reveal(call_contract_strict);
                                assert(bnd.buffers@[bi as int] == sid);
                                assert(false);
                            }
                        }
                        return Err(
                            GraphViolation::ProtectedSlotViolation {
                                call: ci,
                                local_buf: bi as u32,
                                slot: sid,
                            },
                        );
                    }
                },
                SlotKind::State { ref_buf } => {
                    assert(slot_well_formed(ref_spec, graph, sidx as int));
                    let ref_prot = ref_spec.effects.null_slot_protected[ref_buf as usize];
                    let call_prot = call.spec.effects.null_slot_protected[bi];
                    if call_prot != ref_prot || (ref_prot
                        && !matches!(
                        call.spec.effects.access[bi],
                        Access::InOut
                    )) {
                        proof {
                            if call_contract_strict(ref_spec, graph, ci as int) {
                                reveal(call_contract_strict);
                                assert(bnd.buffers@[bi as int] == sid);
                                assert(false);
                            }
                        }
                        return Err(
                            GraphViolation::ProtectedSlotViolation {
                                call: ci,
                                local_buf: bi as u32,
                                slot: sid,
                            },
                        );
                    }
                },
                _ => {},
            }
        }
        let mut prev = 0;
        while prev < bi
            invariant
                call == &graph.calls@[ci as int],
                bnd == &call.binding,
                bnd.buffers.len() == call.spec.domain.buffers.len(),
                well_formed(&call.spec),
                prev <= bi < bnd.buffers.len(),
                sid == bnd.buffers@[bi as int],
                bi_writable == out_or_inout_at(&call.spec, bi as int),
                forall|j: int|
                    0 <= j < prev && (out_or_inout_at(&call.spec, bi as int) || out_or_inout_at(
                        &call.spec,
                        j,
                    )) ==> #[trigger] bnd.buffers@[j] != sid,
            decreases bi - prev,
        {
            let prev_writable =
                matches!(
                call.spec.effects.access[prev],
                Access::Out | Access::InOut
            );
            if (bi_writable || prev_writable) && bnd.buffers[prev] == sid {
                proof {
                    if call_contract_strict(ref_spec, graph, ci as int) {
                        reveal(call_contract_strict);
                        assert(bnd.buffers@[prev as int] == bnd.buffers@[bi as int]);
                        assert(false);
                    }
                }
                return Err(
                    GraphViolation::IllegalWrite { call: ci, local_buf: bi as u32, slot: sid },
                );
            }
            prev += 1;
        }
        bi += 1;
    }
    proof {
        reveal(call_contract_strict);
    }
    Ok(call_slots)
}

fn check_all_calls(ref_spec: &OpSpec, graph: &GraphSpec) -> (res: Result<
    Vec<Vec<Option<usize>>>,
    GraphViolation,
>)
    requires
        well_formed(ref_spec),
        forall|sid: int| 0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
    ensures
        res is Ok ==> {
            let cs = res->Ok_0@;
            &&& cs.len() == graph.calls@.len()
            &&& forall|j: int| 0 <= j < graph.calls@.len() ==> call_well_formed(ref_spec, graph, j)
            &&& forall|j: int|
                0 <= j < graph.calls@.len() ==> crate::graph::indexed(
                    &graph.calls@[j].spec,
                    #[trigger] cs[j]@,
                )
        },
        res is Err ==> !graph_well_formed(ref_spec, graph),
{
    let mut call_output_slots: Vec<Vec<Option<usize>>> = Vec::with_capacity(graph.calls.len());
    let mut ci = 0;
    while ci < graph.calls.len()
        invariant
            well_formed(ref_spec),
            forall|sid: int|
                0 <= sid < graph.slots@.len() ==> slot_well_formed(ref_spec, graph, sid),
            ci <= graph.calls.len(),
            call_output_slots.len() == ci,
            forall|j: int| 0 <= j < ci ==> call_well_formed(ref_spec, graph, j),
            forall|j: int|
                0 <= j < ci ==> crate::graph::indexed(
                    &graph.calls@[j].spec,
                    #[trigger] call_output_slots@[j]@,
                ),
        decreases graph.calls.len() - ci,
    {
        let cslots = check_single_call(ref_spec, graph, ci)?;
        call_output_slots.push(cslots);
        ci += 1;
    }
    Ok(call_output_slots)
}

/// Complete executable structural well-formedness checker for a candidate `GraphSpec`.
pub fn check_graph_well_formed(ref_spec: &OpSpec, graph: &GraphSpec) -> (res: Result<
    GraphLayout,
    GraphViolation,
>)
    ensures
        res is Ok ==> graph_well_formed(ref_spec, graph) && res->Ok_0.valid(ref_spec, graph),
        res is Err ==> !graph_well_formed(ref_spec, graph),
{
    let ref_output_slots = match check_spec_well_formed(ref_spec) {
        Ok(v) => v,
        Err(code) => return Err(GraphViolation::MalformedReference { code }),
    };
    let ref_buf_to_slot = check_slots_and_bijection(ref_spec, graph)?;
    check_state_transitions(ref_spec, graph, &ref_buf_to_slot)?;
    let call_output_slots = check_all_calls(ref_spec, graph)?;
    proof {
        assert forall|rb: u32| (rb as int) < ref_spec.domain.buffers@.len() implies (
        #[trigger] slot_for_ref_buf(graph, rb)) is Some by {
            let _s = ref_buf_to_slot@[rb as int];
        }
        assert(graph_well_formed(ref_spec, graph));
        let layout = GraphLayout { ref_output_slots, ref_buf_to_slot, call_output_slots };
        assert(layout.valid(ref_spec, graph));
    }
    Ok(GraphLayout { ref_output_slots, ref_buf_to_slot, call_output_slots })
}

fn call_writes_slot_exec(call: &CallCut, sid: u32) -> (writes: bool)
    requires
        well_formed(&call.spec),
        call.binding.buffers@.len() == call.spec.domain.buffers@.len(),
    ensures
        writes == (call_writable_buf_for_slot(call, sid) is Some),
{
    let mut bi = 0;
    while bi < call.binding.buffers.len()
        invariant
            well_formed(&call.spec),
            call.binding.buffers@.len() == call.spec.domain.buffers@.len(),
            bi <= call.binding.buffers@.len(),
            forall|j: int|
                0 <= j < bi && out_or_inout_at(&call.spec, j) ==> (
                #[trigger] call.binding.buffers@[j]) != sid,
        decreases call.binding.buffers.len() - bi,
    {
        if matches!(call.spec.effects.access[bi], Access::Out | Access::InOut)
            && call.binding.buffers[bi] == sid {
            assert(out_or_inout_at(&call.spec, bi as int));
            assert(call.binding.buffers@[bi as int] == sid);
            return true;
        }
        bi += 1;
    }
    false
}

/// Verify that every external output and persistent state slot in `graph` is written
/// by exactly one call (`graph_external_write_multiplicity`), rejecting both 0-write
/// omitted outputs/states (`UnwrittenOutput`) and duplicate writes (`DuplicateOutputWrite`).
pub(crate) fn check_external_write_multiplicity(ref_spec: &OpSpec, graph: &GraphSpec) -> (res:
    Result<(), GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
    ensures
        res is Ok ==> graph_external_write_multiplicity(graph),
        res is Err ==> !graph_external_write_multiplicity(graph),
{
    let mut sid = 0;
    while sid < graph.slots.len()
        invariant
            graph_well_formed(ref_spec, graph),
            sid <= graph.slots.len(),
            forall|s: int|
                0 <= s < sid ==> match #[trigger] graph.slots@[s].kind {
                    SlotKind::ExternalOut { .. } | SlotKind::State { .. } => exists|ci: int|
                        0 <= ci < graph.calls@.len() && #[trigger] call_writable_buf_for_slot(
                            &graph.calls@[ci],
                            s as u32,
                        ) is Some && forall|cj: int|
                            0 <= cj < graph.calls@.len() && cj != ci
                                ==> #[trigger] call_writable_buf_for_slot(
                                &graph.calls@[cj],
                                s as u32,
                            ) is None,
                    _ => true,
                },
        decreases graph.slots.len() - sid,
    {
        let opt_ref = match graph.slots[sid].kind {
            SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => Some(ref_buf),
            _ => None,
        };
        if let Some(ref_buf) = opt_ref {
            let sid_u32 = sid as u32;
            let mut first_call: Option<usize> = None;
            let mut ci = 0;
            while ci < graph.calls.len()
                invariant
                    graph_well_formed(ref_spec, graph),
                    sid < graph.slots.len(),
                    sid_u32 == sid as u32,
                    graph.slots@[sid as int].kind is ExternalOut
                        || graph.slots@[sid as int].kind is State,
                    ci <= graph.calls.len(),
                    first_call is None ==> forall|k: int|
                        0 <= k < ci ==> #[trigger] call_writable_buf_for_slot(
                            &graph.calls@[k],
                            sid_u32,
                        ) is None,
                    match first_call {
                        Some(fc) => {
                            &&& (fc as int) < ci
                            &&& call_writable_buf_for_slot(
                                &graph.calls@[fc as int],
                                sid_u32,
                            ) is Some
                            &&& forall|k: int|
                                0 <= k < ci && k != fc as int
                                    ==> #[trigger] call_writable_buf_for_slot(
                                    &graph.calls@[k],
                                    sid_u32,
                                ) is None
                        },
                        None => true,
                    },
                decreases graph.calls.len() - ci,
            {
                assert(call_well_formed(ref_spec, graph, ci as int));
                if call_writes_slot_exec(&graph.calls[ci], sid_u32) {
                    if let Some(fc) = first_call {
                        proof {
                            if graph_external_write_multiplicity(graph) {
                                reveal(graph_external_write_multiplicity);
                                assert(graph.slots@[sid as int].kind
                                    == graph.slots@[sid as int].kind);
                                let w = choose|w: int|
                                    0 <= w < graph.calls@.len()
                                        && #[trigger] call_writable_buf_for_slot(
                                        &graph.calls@[w],
                                        sid_u32,
                                    ) is Some && forall|cj: int|
                                        0 <= cj < graph.calls@.len() && cj != w
                                            ==> #[trigger] call_writable_buf_for_slot(
                                            &graph.calls@[cj],
                                            sid_u32,
                                        ) is None;
                                if w == fc as int {
                                    assert(call_writable_buf_for_slot(
                                        &graph.calls@[ci as int],
                                        sid_u32,
                                    ) is None);
                                } else {
                                    assert(call_writable_buf_for_slot(
                                        &graph.calls@[fc as int],
                                        sid_u32,
                                    ) is None);
                                }
                                assert(false);
                            }
                        }
                        return Err(
                            GraphViolation::DuplicateOutputWrite {
                                ref_buf,
                                slot: sid_u32,
                                first_call: fc,
                                second_call: ci,
                            },
                        );
                    }
                    first_call = Some(ci);
                }
                ci += 1;
            }
            match first_call {
                None => {
                    proof {
                        if graph_external_write_multiplicity(graph) {
                            reveal(graph_external_write_multiplicity);
                            assert(graph.slots@[sid as int].kind == graph.slots@[sid as int].kind);
                            let w = choose|w: int|
                                0 <= w < graph.calls@.len()
                                    && #[trigger] call_writable_buf_for_slot(
                                    &graph.calls@[w],
                                    sid_u32,
                                ) is Some && forall|cj: int|
                                    0 <= cj < graph.calls@.len() && cj != w
                                        ==> #[trigger] call_writable_buf_for_slot(
                                        &graph.calls@[cj],
                                        sid_u32,
                                    ) is None;
                            assert(call_writable_buf_for_slot(&graph.calls@[w], sid_u32) is None);
                            assert(false);
                        }
                    }
                    return Err(GraphViolation::UnwrittenOutput { ref_buf, slot: sid_u32 });
                },
                Some(fc_u) => {
                    proof {
                        let fc = fc_u as int;
                        assert(0 <= fc < graph.calls@.len());
                        assert(call_writable_buf_for_slot(&graph.calls@[fc], sid_u32) is Some);
                    }
                },
            }
        }
        sid += 1;
    }
    proof {
        reveal(graph_external_write_multiplicity);
    }
    Ok(())
}

} // verus!
