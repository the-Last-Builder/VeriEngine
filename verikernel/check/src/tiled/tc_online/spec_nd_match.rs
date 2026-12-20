//! Executable AST/domain matching helpers for 4D causal online specs.
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_domain::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, DimBound, Expr, Extent, OpSpec, Storage, ValueId};
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

fn before_ok(id: ValueId, end: u32) -> (ok: bool)
    ensures
        ok <==> before(id, end as int),
{
    id.output == 0 && id.node < end
}

pub fn check_graph_ordered_nd(nodes: &Vec<Expr>) -> (ok: bool)
    ensures
        ok ==> graph_ordered(nodes@),
{
    if nodes.len() > u32::MAX as usize {
        return false;
    }
    let mut i: usize = 0;
    while i < nodes.len()
        invariant
            i <= nodes@.len() <= u32::MAX as usize,
            forall|k: int| 0 <= k < i ==> operands_before(#[trigger] nodes@[k], k),
        decreases nodes.len() - i,
    {
        let end = i as u32;
        let ok = match &nodes[i] {
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. }
            | Expr::Length { .. } => true,
            Expr::At { value, index, .. } => before_ok(*value, end) && before_ok(*index, end),
            Expr::Read { index, .. } => before_ok(*index, end),
            Expr::If { cond, then_expr, else_expr } => {
                before_ok(*cond, end) && before_ok(*then_expr, end) && before_ok(*else_expr, end)
            },
            Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                before_ok(*arg, end)
            },
            Expr::Binary { lhs, rhs, .. } => before_ok(*lhs, end) && before_ok(*rhs, end),
            Expr::Decode { bits, .. } => before_ok(*bits, end),
            Expr::Reduce { lo, hi, body, .. } => {
                before_ok(*lo, end) && before_ok(*hi, end) && before_ok(*body, end)
            },
            Expr::Fold { init, lo, hi, step } => {
                before_ok(*init, end) && before_ok(*lo, end) && before_ok(*hi, end) && before_ok(
                    *step,
                    end,
                )
            },
            Expr::Let { value, body } => before_ok(*value, end) && before_ok(*body, end),
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) fn expr_get_nd(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<&Expr>)
    requires
        graph_ordered(nodes@),
    ensures
        match out {
            Some(e) => node_at(nodes@, id) == Some(*e),
            None => node_at(nodes@, id) is None,
        },
{
    let idx = id.node as usize;
    if id.output == 0 && idx < nodes.len() {
        Some(&nodes[idx])
    } else {
        None
    }
}

pub(crate) fn match_bin_nd(nodes: &Vec<Expr>, id: ValueId, op: BinaryOp) -> (out: Option<
    (ValueId, ValueId),
>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> {
            let (l, r) = out->Some_0;
            node_at(nodes@, id) == Some(Expr::Binary { binary_op: op, lhs: l, rhs: r })
        },
{
    match expr_get_nd(nodes, id) {
        Some(Expr::Binary { binary_op, lhs, rhs }) => {
            let eq =
                matches!(
                (binary_op, op),
                (BinaryOp::Add, BinaryOp::Add)
                    | (BinaryOp::Mul, BinaryOp::Mul)
                    | (BinaryOp::Div, BinaryOp::Div)
                    | (BinaryOp::FloorDiv, BinaryOp::FloorDiv)
            );
            if eq {
                Some((*lhs, *rhs))
            } else {
                None
            }
        },
        _ => None,
    }
}

pub(crate) fn check_const_or_len(
    nodes: &Vec<Expr>,
    id: ValueId,
    val: u64,
    buf: u32,
    axis: u32,
) -> (ok: bool)
    requires
        graph_ordered(nodes@),
    ensures
        ok ==> const_or_len_ok(nodes@, id, val, buf, axis),
{
    match expr_get_nd(nodes, id) {
        Some(Expr::IntLit { int_val }) => *int_val > 0 && (*int_val as u64) == val,
        Some(Expr::Length { buf: lb, axis: la }) => *lb == buf && *la == axis,
        _ => false,
    }
}

pub(crate) fn check_group_head(nodes: &Vec<Expr>, id: ValueId, per_group: u32) -> (ok: bool)
    requires
        graph_ordered(nodes@),
    ensures
        ok ==> group_head_ok(nodes@, id, per_group),
{
    if per_group == 1 {
        if let Some(Expr::Coord { axis }) = expr_get_nd(nodes, id) {
            if *axis == 1 {
                return true;
            }
        }
    }
    let Some((lhs, rhs)) = match_bin_nd(nodes, id, BinaryOp::FloorDiv) else { return false };
    matches!(expr_get_nd(nodes, lhs), Some(Expr::Coord { axis: 1 }))
        && matches!(expr_get_nd(nodes, rhs), Some(Expr::IntLit { int_val }) if *int_val == per_group as i64)
}

pub(crate) fn match_idx_4d(
    nodes: &Vec<Expr>,
    idx_id: ValueId,
    h_dim: u32,
    seq_len: u64,
    feat_dim: u32,
    buf: u32,
) -> (out: Option<(ValueId, ValueId, ValueId)>)
    requires
        graph_ordered(nodes@),
    ensures
        out is Some ==> {
            let (hg, pos, comp) = out->Some_0;
            idx_4d_ok(
                nodes@,
                idx_id,
                h_dim,
                seq_len,
                feat_dim,
                buf,
                |x: ValueId| x == hg,
                |x: ValueId| x == pos,
                |x: ValueId| x == comp,
            )
        },
{
    let (mul_d, comp_id) = match_bin_nd(nodes, idx_id, BinaryOp::Add)?;
    let (row_id, d_lit) = match_bin_nd(nodes, mul_d, BinaryOp::Mul)?;
    if !check_const_or_len(nodes, d_lit, feat_dim as u64, buf, 3) {
        return None;
    }
    let (mul_s, pos_id) = match_bin_nd(nodes, row_id, BinaryOp::Add)?;
    let (bh_id, s_lit) = match_bin_nd(nodes, mul_s, BinaryOp::Mul)?;
    if !check_const_or_len(nodes, s_lit, seq_len, buf, 2) {
        return None;
    }
    let (mul_h, hg_id) = match_bin_nd(nodes, bh_id, BinaryOp::Add)?;
    let (b_id, h_lit) = match_bin_nd(nodes, mul_h, BinaryOp::Mul)?;
    if !matches!(expr_get_nd(nodes, b_id), Some(Expr::Coord { axis: 0 })) || !check_const_or_len(
        nodes,
        h_lit,
        h_dim as u64,
        buf,
        1,
    ) {
        return None;
    }
    Some((hg_id, pos_id, comp_id))
}

pub fn check_unit_range(vr: Option<CoreValueRange>) -> (ok: bool)
    ensures
        ok ==> unit_range_with_zero(vr),
{
    let Some(rng) = vr else { return false };
    let n1 = CoreDy { m: -1, e: 0 };
    let z = CoreDy { m: 0, e: 0 };
    let p1 = CoreDy { m: 1, e: 0 };
    if !dy_le(n1, rng.lo) || !dy_le(rng.lo, z) || !dy_le(z, rng.hi) || !dy_le(rng.hi, p1) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(n1);
        lemma_dy_to_rat_wf(z);
        lemma_dy_to_rat_wf(p1);
        lemma_dy_to_rat_wf(rng.lo);
        lemma_dy_to_rat_wf(rng.hi);
        lemma_dy_to_rat_def(n1);
        lemma_dy_to_rat_def(z);
        lemma_dy_to_rat_def(p1);
        lemma_dy_to_rat_def(rng.lo);
        lemma_dy_to_rat_def(rng.hi);
        lemma_rat_compare(dy_to_rat(n1), dy_to_rat(rng.lo));
        lemma_rat_compare(dy_to_rat(rng.lo), dy_to_rat(z));
        lemma_rat_compare(dy_to_rat(z), dy_to_rat(rng.hi));
        lemma_rat_compare(dy_to_rat(rng.hi), dy_to_rat(p1));
        lemma_dy_scale(n1);
        lemma_dy_scale(z);
        lemma_dy_scale(p1);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
        assert(real_dy(n1) == -1real && real_dy(z) == 0real && real_dy(p1) == 1real)
            by (nonlinear_arith)
            requires
                real_dy(n1) == (-1real) * two(0),
                real_dy(z) == 0real * two(0),
                real_dy(p1) == 1real * two(0),
                two(0) == 1real,
        ;
    }
    true
}

pub fn check_shape_4d(shape: &Vec<Extent>, d0: u64, d1: u64, d2: u64, d3: u64) -> (ok: bool)
    ensures
        ok <==> shape@ == seq![
            Extent::Const { val: d0 },
            Extent::Const { val: d1 },
            Extent::Const { val: d2 },
            Extent::Const { val: d3 },
        ],
{
    if shape.len() != 4 {
        return false;
    }
    let ok = matches!(shape[0], Extent::Const { val } if val == d0)
        && matches!(shape[1], Extent::Const { val } if val == d1)
        && matches!(shape[2], Extent::Const { val } if val == d2)
        && matches!(shape[3], Extent::Const { val } if val == d3);
    proof {
        if ok {
            assert(shape@ =~= seq![
                Extent::Const { val: d0 },
                Extent::Const { val: d1 },
                Extent::Const { val: d2 },
                Extent::Const { val: d3 },
            ]);
        }
    }
    ok
}

pub fn check_dims_witness(dims: &Vec<DimBound>) -> (out: Option<Vec<u64>>)
    ensures
        out is Some ==> {
            let w = out->Some_0@;
            &&& dims@.len() <= 64
            &&& w.len() == dims@.len()
            &&& forall|i: int|
                0 <= i < dims@.len() ==> {
                    let d = #[trigger] dims@[i];
                    &&& d.min > 0 && d.min <= d.max && d.multiple_of > 0
                    &&& d.min <= w[i] && w[i] <= d.max && (w[i] as int) % (d.multiple_of as int)
                        == 0
                }
        },
{
    if dims.len() > 64 {
        return None;
    }
    let mut w: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            0 <= i <= dims@.len() && w@.len() == i,
            forall|k: int|
                0 <= k < i ==> {
                    let d = #[trigger] dims@[k];
                    &&& d.min > 0 && d.min <= d.max && d.multiple_of > 0
                    &&& d.min <= w@[k] && w@[k] <= d.max && (w@[k] as int) % (d.multiple_of as int)
                        == 0
                },
        decreases dims@.len() - i,
    {
        let d = dims[i];
        if d.min == 0 || d.min > d.max || d.multiple_of == 0 {
            return None;
        }
        let rem = d.min % d.multiple_of;
        let v = if rem == 0 {
            d.min
        } else {
            let Some(s) = d.min.checked_add(d.multiple_of - rem) else { return None };
            proof {
                lemma_fundamental_div_mod(d.min as int, d.multiple_of as int);
                let q = (d.min as int) / (d.multiple_of as int);
                assert(s as int == (q + 1) * (d.multiple_of as int)) by (nonlinear_arith)
                    requires
                        d.min as int == (d.multiple_of as int) * q + (rem as int),
                        s as int == (d.min as int) + ((d.multiple_of as int) - (rem as int)),
                ;
                lemma_fundamental_div_mod_converse(s as int, d.multiple_of as int, q + 1, 0);
            }
            s
        };
        if v > d.max {
            return None;
        }
        w.push(v);
        i = i + 1;
    }
    Some(w)
}

pub proof fn lemma_zero_input_valid(s: &OpSpec, w: Seq<u64>) -> (inp: InputState)
    requires
        s.domain.constraints@.len() == 0,
        s.domain.scalars@.len() == 0,
        s.domain.dims@.len() <= 64,
        s.domain.buffers@.len() == 4,
        s.effects.access@.len() == 4,
        w.len() == s.domain.dims@.len(),
        forall|i: int|
            0 <= i < s.domain.dims@.len() ==> {
                let d = #[trigger] s.domain.dims@[i];
                &&& d.min > 0 && d.min <= d.max && d.multiple_of > 0
                &&& d.min <= w[i] && w[i] <= d.max && (w[i] as int) % (d.multiple_of as int) == 0
            },
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> {
                let buf = #[trigger] s.domain.buffers@[b];
                &&& buf.shape@.len() == 4
                &&& buf.elem_invariant is None
                &&& (forall|a: int|
                    0 <= a < 4 ==> match #[trigger] buf.shape@[a] {
                        Extent::Const { val } => 0 < val <= u32::MAX as u64,
                        _ => false,
                    })
                &&& (buf.dtype is Bf16 || buf.dtype is F32)
                &&& (buf.value_range is Some ==> unit_range_with_zero(buf.value_range))
            },
    ensures
        domain_assumptions(s, &inp),
        constraints_hold(s, &inp),
{
    let dims_fn = |id: u32| -> int
        {
            if (id as int) < w.len() {
                w[id as int] as int
            } else {
                1int
            }
        };
    let tensors_fn = |bid: u32| -> BitTensor
        {
            let sh = if (bid as int) < s.domain.buffers@.len() {
                let exts = s.domain.buffers@[bid as int].shape@;
                Seq::new(exts.len(), |ax: int| extent(exts[ax], dims_fn))
            } else {
                Seq::empty()
            };
            BitTensor { dims: sh, at: |_cs: Shape| 0int, defined: true }
        };
    let inp = InputState { dims: dims_fn, scalar_bits: |_id: u32| 0int, tensors: tensors_fn };
    assert forall|id: int| 0 <= id < s.domain.dims@.len() implies dim_assignment_ok(
        s,
        &inp,
        id,
    ) by {
        let d = s.domain.dims@[id];
        assert((inp.dims)(id as u32) == w[id] as int);
        assert(d.min <= w[id] && w[id] <= d.max && (w[id] as int) % (d.multiple_of as int) == 0);
    }
    assert forall|b: int| 0 <= b < s.domain.buffers@.len() implies #[trigger] buffer_input_ok(
        s,
        &inp,
        b,
    ) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::Bf16.bits() == 16 && Storage::Bf16.fraction_bits() == 7
            && Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128 && pow2(16) == 65536)
            by (compute);
        assert(Storage::F32.bits() == 32 && Storage::F32.fraction_bits() == 23
            && Storage::F32.sign_bit() == 0x80000000 && pow2(23) == 8388608 && pow2(32)
            == 0x100000000) by (compute);
        lemma_scale(-126);
        assert(Storage::Bf16.finite(0) && Storage::F32.finite(0));
        assert((0 as real) / (128 as real) == 0real && (0 as real) / (8388608 as real) == 0real);
        assert(0real * two(-126) == 0real) by (nonlinear_arith);
        assert(Storage::Bf16.decode(0) == 0real && Storage::F32.decode(0) == 0real);
        let sh = buffer_shape(s, &inp, b);
        let td = (inp.tensors)(b as u32).dims;
        assert(sh =~= td);
        assert forall|ax: int| 0 <= ax < 4 implies sh[ax] > 0 by {
            match s.domain.buffers@[b].shape@[ax] {
                Extent::Const { .. } => {},
                _ => {},
            }
        }
        assert(positive(sh));
    }
    inp
}

} // verus!
