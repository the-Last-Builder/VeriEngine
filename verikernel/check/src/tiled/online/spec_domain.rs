//! Domain, range, dimension, and non-emptiness helpers for `online::spec`.
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, DimBound, Expr, Extent, Mode, OpSpec, Sort, Storage, TolerancePolicy,
    ToleranceScale, UnaryOp, ValueId,
};
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Unit input range predicate: `[-1, 1]` containing `0`.
pub open spec fn unit_range_with_zero(vr: Option<CoreValueRange>) -> bool {
    match vr {
        Some(rng) => {
            &&& -1real <= real_dy(rng.lo)
            &&& real_dy(rng.lo) <= 0real
            &&& 0real <= real_dy(rng.hi)
            &&& real_dy(rng.hi) <= 1real
        },
        None => false,
    }
}

pub(super) fn first_multiple(min: u64, m: u64) -> (out: Option<u64>)
    requires
        m > 0,
    ensures
        out is Some ==> out->Some_0 >= min && (out->Some_0 as int) % (m as int) == 0,
{
    let rem = min % m;
    if rem == 0 {
        Some(min)
    } else {
        let v = min.checked_add(m - rem)?;
        proof {
            lemma_fundamental_div_mod(min as int, m as int);
            let q = (min as int) / (m as int);
            assert(v as int == (q + 1) * (m as int)) by (nonlinear_arith)
                requires
                    min as int == (m as int) * q + (rem as int),
                    v as int == (min as int) + ((m as int) - (rem as int)),
            ;
            lemma_fundamental_div_mod_converse(v as int, m as int, q + 1, 0);
        }
        Some(v)
    }
}

pub(super) fn extract_dim(dims: &Vec<DimBound>, ext: &Extent) -> (out: Option<DimSource>)
    ensures
        out is Some ==> out->Some_0.valid_in(dims@) && out->Some_0.matches_extent(*ext),
{
    match ext {
        Extent::Const { val } => {
            if *val == 0 || *val > u32::MAX as u64 {
                None
            } else {
                Some(DimSource::Const(*val))
            }
        },
        Extent::Dim { dim_id } => {
            let idx = *dim_id as usize;
            if idx >= dims.len() {
                return None;
            }
            let d = dims[idx];
            if d.min == 0 || d.min > d.max || d.max > u32::MAX as u64 || d.multiple_of == 0 {
                return None;
            }
            Some(
                DimSource::Sym {
                    dim_id: *dim_id,
                    min: d.min,
                    max: d.max,
                    multiple_of: d.multiple_of,
                },
            )
        },
        _ => None,
    }
}

pub(super) fn check_unit_range_zero(vr: Option<CoreValueRange>) -> (ok: bool)
    ensures
        ok ==> unit_range_with_zero(vr),
{
    let Some(rng) = vr else { return false };
    let neg_one = CoreDy { m: -1, e: 0 };
    let zero = CoreDy { m: 0, e: 0 };
    let pos_one = CoreDy { m: 1, e: 0 };
    if !dy_le(neg_one, rng.lo) || !dy_le(rng.lo, zero) || !dy_le(zero, rng.hi) || !dy_le(
        rng.hi,
        pos_one,
    ) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(neg_one);
        lemma_dy_to_rat_wf(zero);
        lemma_dy_to_rat_wf(pos_one);
        lemma_dy_to_rat_wf(rng.lo);
        lemma_dy_to_rat_wf(rng.hi);
        lemma_dy_to_rat_def(neg_one);
        lemma_dy_to_rat_def(zero);
        lemma_dy_to_rat_def(pos_one);
        lemma_dy_to_rat_def(rng.lo);
        lemma_dy_to_rat_def(rng.hi);
        lemma_rat_compare(dy_to_rat(neg_one), dy_to_rat(rng.lo));
        lemma_rat_compare(dy_to_rat(rng.lo), dy_to_rat(zero));
        lemma_rat_compare(dy_to_rat(zero), dy_to_rat(rng.hi));
        lemma_rat_compare(dy_to_rat(rng.hi), dy_to_rat(pos_one));
        lemma_dy_scale(neg_one);
        lemma_dy_scale(zero);
        lemma_dy_scale(pos_one);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
        assert(real_dy(neg_one) == -1real && real_dy(zero) == 0real && real_dy(pos_one) == 1real)
            by (nonlinear_arith)
            requires
                real_dy(neg_one) == (-1real) * two(0),
                real_dy(zero) == 0real * two(0),
                real_dy(pos_one) == 1real * two(0),
                two(0) == 1real,
        ;
    }
    true
}

pub(super) fn check_nonneg_dy(d: CoreDy) -> (ok: bool)
    ensures
        ok ==> real_dy(d) >= 0real,
{
    let zero = CoreDy { m: 0, e: 0 };
    if !dy_le(zero, d) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(zero);
        lemma_dy_to_rat_wf(d);
        lemma_dy_to_rat_def(zero);
        lemma_dy_to_rat_def(d);
        lemma_rat_compare(dy_to_rat(zero), dy_to_rat(d));
        lemma_dy_scale(zero);
        assert(real_dy(zero) == 0real) by (nonlinear_arith)
            requires
                real_dy(zero) == 0real * two(0),
        ;
    }
    true
}

fn before_ok(v: ValueId, end: u32) -> (ok: bool)
    ensures
        ok == before(v, end as int),
{
    v.output == 0 && v.node < end
}

pub(super) fn check_graph_ordered_exec(nodes: &Vec<Expr>) -> (ok: bool)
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

pub(super) proof fn lemma_zero_bits_ok(dtype: Storage, rng: Option<CoreValueRange>)
    requires
        matches!(
            dtype,
            Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                | Storage::F16 | Storage::Bf16 | Storage::F32
        ),
        match rng {
            Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
            None => true,
        },
    ensures
        input_bits_value_ok(dtype, 0int, rng),
{
    reveal(vstd::arithmetic::power::pow);
    match dtype {
        Storage::U8 | Storage::U16 | Storage::U32 | Storage::U64 => {
            lemma_pow2_pos(dtype.bits());
            assert(dtype.finite(0) && dtype.decode(0) == 0real);
        },
        Storage::I32 => {
            assert(Storage::I32.bits() == 32 && Storage::I32.sign_bit() == 0x80000000 && pow2(32)
                == 0x100000000) by (compute);
            assert(Storage::I32.finite(0) && Storage::I32.decode(0) == 0real);
        },
        Storage::F16 => {
            assert(Storage::F16.finite(0) && Storage::F16.decode(0) == 0real) by (compute);
        },
        Storage::Bf16 => {
            assert(Storage::Bf16.bits() == 16 && Storage::Bf16.fraction_bits() == 7
                && Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128 && pow2(16) == 65536)
                by (compute);
            lemma_scale(-126);
            assert(Storage::Bf16.finite(0));
            assert((0 as real) / (128 as real) == 0real);
            assert(0real * two(-126) == 0real) by (nonlinear_arith);
            assert(Storage::Bf16.decode(0) == 0real);
        },
        Storage::F32 => {
            assert(Storage::F32.bits() == 32 && Storage::F32.fraction_bits() == 23
                && Storage::F32.sign_bit() == 0x80000000 && pow2(23) == 8388608 && pow2(32)
                == 0x100000000) by (compute);
            lemma_scale(-126);
            assert(Storage::F32.finite(0));
            assert((0 as real) / (8388608 as real) == 0real);
            assert(0real * two(-126) == 0real) by (nonlinear_arith);
            assert(Storage::F32.decode(0) == 0real);
        },
        _ => {},
    }
}

pub(super) proof fn lemma_witness_input_valid(s: &OpSpec, dim_witnesses: Seq<u64>) -> (inp:
    InputState)
    requires
        s.domain.constraints@.len() == 0,
        s.domain.dims@.len() <= 64 && s.domain.scalars@.len() <= 64 && s.domain.buffers@.len()
            <= 64,
        dim_witnesses.len() == s.domain.dims@.len(),
        s.effects.access@.len() == s.domain.buffers@.len(),
        forall|k: int|
            0 <= k < s.domain.dims@.len() ==> {
                let d = #[trigger] s.domain.dims@[k];
                let w = dim_witnesses[k];
                d.multiple_of > 0 && 0 < d.min && d.min <= w <= d.max <= u32::MAX && (w as int) % (
                d.multiple_of as int) == 0
            },
        forall|k: int|
            0 <= k < s.domain.scalars@.len() ==> {
                let sc = #[trigger] s.domain.scalars@[k];
                &&& sc.dtype == Storage::U32 && sc.value_range is None && !sc.positive
                &&& match sc.binds_dim {
                    Some(d) => (d as int) < s.domain.dims@.len(),
                    None => true,
                }
            },
        forall|k: int|
            0 <= k < s.domain.buffers@.len() ==> {
                let b = #[trigger] s.domain.buffers@[k];
                &&& matches!(
                    b.dtype,
                    Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                        | Storage::F16 | Storage::Bf16 | Storage::F32
                )
                &&& b.shape@.len() > 0 && b.elem_invariant is None
                &&& (match b.value_range {
                    Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
                    None => true,
                })
                &&& (forall|ax: int|
                    0 <= ax < b.shape@.len() ==> match #[trigger] b.shape@[ax] {
                        Extent::Const { val } => val > 0,
                        Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len(),
                        _ => false,
                    })
            },
    ensures
        domain_assumptions(s, &inp),
        constraints_hold(s, &inp),
{
    let dims_fn = |id: u32| -> int
        {
            if (id as int) < dim_witnesses.len() {
                dim_witnesses[id as int] as int
            } else {
                1
            }
        };
    let scalar_fn = |id: u32| -> int
        {
            if (id as int) < s.domain.scalars@.len() {
                match s.domain.scalars@[id as int].binds_dim {
                    Some(d) => dims_fn(d),
                    None => 0,
                }
            } else {
                0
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
    let inp = InputState { dims: dims_fn, scalar_bits: scalar_fn, tensors: tensors_fn };
    assert(domain_assumptions(s, &inp)) by {
        assert forall|i: int| 0 <= i < s.domain.scalars@.len() implies {
            let sc = #[trigger] s.domain.scalars@[i];
            let bits = (inp.scalar_bits)(i as u32);
            &&& input_bits_value_ok(sc.dtype, bits, sc.value_range)
            &&& (!sc.positive || sc.dtype.decode(bits) > 0real)
            &&& match sc.binds_dim {
                Some(d) => bits == (inp.dims)(d),
                None => true,
            }
        } by {
            let sc = s.domain.scalars@[i];
            let bits = (inp.scalar_bits)(i as u32);
            if let Some(d) = sc.binds_dim {
                let _dm = s.domain.dims@[d as int];
                assert(0 < dim_witnesses[d as int] <= u32::MAX);
            }
            reveal(vstd::arithmetic::power::pow);
            assert(vstd::arithmetic::power2::pow2(32) == 4294967296) by (compute);
            assert(0 <= bits <= u32::MAX);
            assert(Storage::U32.finite(bits));
        }
        assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_input_ok(
            s,
            &inp,
            i,
        ) by {
            let b = &s.domain.buffers@[i];
            lemma_zero_bits_ok(b.dtype, b.value_range);
            assert(buffer_shape(s, &inp, i) =~= (inp.tensors)(i as u32).dims);
            assert forall|ax: int| 0 <= ax < b.shape@.len() implies buffer_shape(s, &inp, i)[ax]
                > 0 by {
                match b.shape@[ax] {
                    Extent::Const { val } => {},
                    Extent::Dim { dim_id } => {
                        let _dm = s.domain.dims@[dim_id as int];
                    },
                    _ => {},
                }
            }
        }
    }
    assert(domain_assumptions(s, &inp) && constraints_hold(s, &inp));
    inp
}

pub(super) proof fn lemma_sort_leaf(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    id: ValueId,
    expected: Sort,
)
    requires
        match node_at(s.math.nodes@, id) {
            Some(Expr::Coord { axis }) => 0 <= axis < rank && expected == Sort::Int,
            Some(Expr::IntLit { .. }) => expected == Sort::Int,
            Some(Expr::RealLit { .. }) => expected == Sort::Real,
            Some(Expr::Local { depth }) => (depth as int) < lsorts.len() && lsorts[depth as int]
                == expected,
            _ => false,
        },
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(expected),
{
}

pub(super) proof fn lemma_sort_bin(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    id: ValueId,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    arg_s: Sort,
    out_s: Sort,
)
    requires
        node_at(s.math.nodes@, id) == Some(Expr::Binary { binary_op: op, lhs, rhs }),
        expr_sort(s, rank, lsorts, &lhs) == Some(arg_s),
        expr_sort(s, rank, lsorts, &rhs) == Some(arg_s),
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => (arg_s == Sort::Int || arg_s
                == Sort::Real) && out_s == arg_s,
            BinaryOp::Div => arg_s == Sort::Real && out_s == Sort::Real,
            BinaryOp::FloorDiv | BinaryOp::Mod => arg_s == Sort::Int && out_s == Sort::Int,
            BinaryOp::Lt | BinaryOp::Gt | BinaryOp::Ge => arg_s == Sort::Int && out_s == Sort::Bool,
            BinaryOp::Or => arg_s == Sort::Bool && out_s == Sort::Bool,
            _ => false,
        },
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(out_s),
{
}

pub(super) proof fn lemma_sort_un_read_at(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    id: ValueId,
    expected: Sort,
)
    requires
        match node_at(s.math.nodes@, id) {
            Some(Expr::Unary { unary_op: UnaryOp::ToReal, arg }) => expr_sort(s, rank, lsorts, &arg)
                == Some(Sort::Int) && expected == Sort::Real,
            Some(Expr::Unary { unary_op: UnaryOp::Sqrt | UnaryOp::Exp, arg }) => expr_sort(
                s,
                rank,
                lsorts,
                &arg,
            ) == Some(Sort::Real) && expected == Sort::Real,
            Some(Expr::Read { buf, index }) => (buf as int) < s.domain.buffers@.len()
                && readable_buffer(s, buf as int) && s.domain.buffers@[buf as int].dtype
                == Storage::Bf16 && expr_sort(s, rank, lsorts, &index) == Some(Sort::Int)
                && expected == Sort::Real,
            Some(Expr::At { value, extent, index }) => extent > 0 && expr_sort(
                s,
                rank,
                lsorts,
                &index,
            ) == Some(Sort::Int) && expr_sort(s, 1, lsorts, &value) == Some(expected),
            Some(Expr::If { cond, then_expr, else_expr }) => expr_sort(s, rank, lsorts, &cond)
                == Some(Sort::Bool) && expr_sort(s, rank, lsorts, &then_expr) == Some(expected)
                && expr_sort(s, rank, lsorts, &else_expr) == Some(expected),
            _ => false,
        },
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(expected),
{
}

pub(super) proof fn lemma_sort_fold(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    id: ValueId,
    init: ValueId,
    lo: ValueId,
    hi: ValueId,
    step: ValueId,
)
    requires
        node_at(s.math.nodes@, id) == Some(Expr::Fold { init, lo, hi, step }),
        expr_sort(s, rank, lsorts, &init) == Some(Sort::Real),
        expr_sort(s, rank, lsorts, &lo) == Some(Sort::Int),
        expr_sort(s, rank, lsorts, &hi) == Some(Sort::Int),
        expr_sort(s, rank, seq![Sort::Int, Sort::Real] + lsorts, &step) == Some(Sort::Real),
    ensures
        expr_sort(s, rank, lsorts, &id) == Some(Sort::Real),
{
}

pub(super) proof fn lemma_eval_int_bin(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    id: ValueId,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    lv: int,
    rv: int,
    res: int,
)
    requires
        node_at(s.math.nodes@, id) == Some(Expr::Binary { binary_op: op, lhs, rhs }),
        eval_node(s, s.math.nodes@, inp, coords, locals, &lhs) == Value::Int(lv),
        eval_node(s, s.math.nodes@, inp, coords, locals, &rhs) == Value::Int(rv),
        match op {
            BinaryOp::Add => res == lv + rv,
            BinaryOp::Mul => res == lv * rv,
            BinaryOp::FloorDiv => lv >= 0 && rv > 0 && res == lv / rv,
            BinaryOp::Mod => lv >= 0 && rv > 0 && res == lv % rv,
            _ => false,
        },
    ensures
        eval_node(s, s.math.nodes@, inp, coords, locals, &id) == Value::Int(res),
{
    match op {
        BinaryOp::FloorDiv | BinaryOp::Mod => {
            lemma_fundamental_div_mod(lv, rv);
            lemma_mod_bound(lv, rv);
            let q = lv / rv;
            let rem = lv % rv;
            assert((q as real) <= (lv as real) / (rv as real) && (lv as real) / (rv as real) < ((q
                + 1) as real)) by (nonlinear_arith)
                requires
                    rv > 0,
                    lv == rv * q + rem,
                    0 <= rem < rv,
            ;
            assert(int_floor_div(lv, rv) == q);
        },
        _ => {},
    }
}

pub(super) proof fn lemma_eval_leaf_val(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    id: ValueId,
    expected: Value,
)
    requires
        match node_at(s.math.nodes@, id) {
            Some(Expr::Coord { axis }) => (axis as int) < coords.len() && expected == Value::Int(
                coords[axis as int],
            ),
            Some(Expr::IntLit { int_val }) => expected == Value::Int(int_val as int),
            Some(Expr::RealLit { real_val }) => real_val == (CoreDy { m: 0, e: 0 }) && expected
                == Value::Real(exact(0real)),
            Some(Expr::Local { depth }) => (depth as int) < locals.len() && expected
                == locals[depth as int],
            _ => false,
        },
    ensures
        eval_node(s, s.math.nodes@, inp, coords, locals, &id) == expected,
{
    let zero_dy = CoreDy { m: 0, e: 0 };
    lemma_dy_scale(zero_dy);
    assert(real_dy(zero_dy) == 0real) by (nonlinear_arith)
        requires
            real_dy(zero_dy) == 0real * two(0),
    ;
}

pub(super) proof fn lemma_eval_at_and_read(
    s: &OpSpec,
    inp: &InputState,
    coords: Shape,
    locals: Seq<Value>,
    id: ValueId,
    expected: Value,
)
    requires
        match node_at(s.math.nodes@, id) {
            Some(Expr::At { value, extent, index }) => {
                let iv = eval_node(s, s.math.nodes@, inp, coords, locals, &index);
                &&& iv is Int
                &&& 0 <= iv->Int_0 < extent as int
                &&& eval_node(s, s.math.nodes@, inp, seq![iv->Int_0], locals, &value) == expected
            },
            Some(Expr::Read { buf, index }) => {
                let sh = buffer_shape(s, inp, buf as int);
                let iv = eval_node(s, s.math.nodes@, inp, coords, locals, &index);
                &&& (buf as int) < s.domain.buffers@.len() && readable_buffer(s, buf as int)
                &&& s.domain.buffers@[buf as int].dtype == Storage::Bf16
                &&& buffer_input_ok(s, inp, buf as int)
                &&& iv is Int && 0 <= iv->Int_0 < size(sh) as int
                &&& expected == Value::Real(
                    exact(Storage::Bf16.decode(old_bits(inp, buf as int, coord(sh, iv->Int_0)))),
                )
            },
            _ => false,
        },
    ensures
        eval_node(s, s.math.nodes@, inp, coords, locals, &id) == expected,
{
}

pub(super) proof fn lemma_denotes_exact_real(x: real)
    ensures
        expr_w::denotes(Value::Real(exact(x)), Cut::point(x)),
{
    lemma_point(x);
    lemma_point(abs(x));
    ring::quotient::lemma_abs_point(x);
}

pub(super) open spec fn spec_preamble_ok(
    s: &OpSpec,
    out_buf: u32,
    root: ValueId,
    out_dtype: Storage,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
    dim_witnesses: Seq<u64>,
) -> bool {
    &&& 4 <= s.domain.buffers@.len() <= 64
    &&& s.domain.dims@.len() <= 64 && s.domain.scalars@.len() <= 64
    &&& s.domain.constraints@.len() == 0
    &&& s.effects.access@.len() == s.domain.buffers@.len()
    &&& s.effects.null_slot_protected@.len() == s.domain.buffers@.len()
    &&& s.numerics.output_tolerance@.len() == s.domain.buffers@.len()
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& numerics_well_formed(s)
    &&& graph_ordered(s.math.nodes@)
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == out_buf
    &&& s.math.outputs@[0].body == root
    &&& (out_buf as int) < s.domain.buffers@.len()
    &&& (out_dtype is Bf16 || out_dtype is F32)
    &&& s.domain.buffers@[out_buf as int].dtype == out_dtype
    &&& s.effects.access@[out_buf as int] == Access::Out
    &&& !s.effects.null_slot_protected@[out_buf as int]
    &&& resolved_policy(s, out_buf as int) == Some(
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale },
    )
    &&& real_dy(abs_tol) >= 0real && real_dy(rel_tol) >= 0real
    &&& dim_witnesses.len() == s.domain.dims@.len()
    &&& forall|k: int|
        0 <= k < s.domain.dims@.len() ==> {
            let d = #[trigger] s.domain.dims@[k];
            let w = dim_witnesses[k];
            d.multiple_of > 0 && 0 < d.min && d.min <= w <= d.max <= u32::MAX && (w as int) % (
            d.multiple_of as int) == 0
        }
    &&& forall|k: int|
        0 <= k < s.domain.scalars@.len() ==> {
            let sc = #[trigger] s.domain.scalars@[k];
            &&& sc.dtype == Storage::U32 && sc.value_range is None && !sc.positive
            &&& match sc.binds_dim {
                Some(d) => (d as int) < s.domain.dims@.len(),
                None => true,
            }
        }
    &&& forall|k: int|
        0 <= k < s.domain.buffers@.len() ==> {
            let b = #[trigger] s.domain.buffers@[k];
            &&& matches!(
                b.dtype,
                Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                    | Storage::F16 | Storage::Bf16 | Storage::F32
            )
            &&& b.shape@.len() > 0 && b.elem_invariant is None
            &&& !s.effects.null_slot_protected@[k]
            &&& (k == out_buf as int || s.effects.access@[k] == Access::In)
            &&& (k == out_buf as int ==> b.value_range is None)
            &&& (match b.value_range {
                Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
                None => true,
            })
            &&& (forall|ax: int|
                0 <= ax < b.shape@.len() ==> match #[trigger] b.shape@[ax] {
                    Extent::Const { val } => val > 0,
                    Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len(),
                    _ => false,
                })
        }
}

pub(super) proof fn lemma_math_well_formed_single(s: &OpSpec, out_buf: u32, root: ValueId)
    requires
        graph_ordered(s.math.nodes@),
        s.math.outputs@.len() == 1,
        s.math.outputs@[0].target == out_buf,
        s.math.outputs@[0].body == root,
        (out_buf as int) < s.domain.buffers@.len(),
        s.effects.access@.len() == s.domain.buffers@.len(),
        s.effects.access@[out_buf as int] == Access::Out,
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In,
        output_def_well_formed(s, out_buf, &root),
    ensures
        math_well_formed(s),
{
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {
        assert(oi == 0);
    }
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        if bid == out_buf as int {
            assert(0 <= 0int < s.math.outputs@.len() && s.math.outputs@[0].target == bid);
        } else {
            assert(s.effects.access@[bid] == Access::In);
        }
    }
}

pub(super) proof fn lemma_outputs_defined_single(s: &OpSpec, inp: &InputState, out_buf: u32)
    requires
        s.math.outputs@.len() == 1,
        s.math.outputs@[0].target == out_buf,
        (out_buf as int) < s.domain.buffers@.len(),
        positive(buffer_shape(s, inp, out_buf as int)),
        forall|p: Shape|
            inside(buffer_shape(s, inp, out_buf as int), p) ==> reference_value_defined(
                s.domain.buffers@[out_buf as int].dtype,
                #[trigger] out_expr_eval(s, inp, p),
            ),
    ensures
        outputs_defined(s, inp),
{
    assert forall|oi: int| #![trigger s.math.outputs@[oi]] 0 <= oi < s.math.outputs@.len() implies {
        let o = s.math.outputs@[oi];
        if 0 <= o.target < s.domain.buffers@.len() {
            let b = &s.domain.buffers@[o.target as int];
            let sh = buffer_shape(s, inp, o.target as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    b.dtype,
                    eval_expr(s, inp, p, Seq::empty(), &o.body),
                )
        } else {
            false
        }
    } by {
        assert(oi == 0);
        let sh = buffer_shape(s, inp, out_buf as int);
        assert forall|p: Shape| inside(sh, p) implies reference_value_defined(
            s.domain.buffers@[out_buf as int].dtype,
            eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body),
        ) by {
            assert(out_expr_eval(s, inp, p) == eval_expr(
                s,
                inp,
                p,
                Seq::empty(),
                &s.math.outputs@[0].body,
            ));
        }
    }
}

} // verus!
