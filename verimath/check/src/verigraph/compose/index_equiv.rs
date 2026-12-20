//! Algebraic equivalence of arbitrary-rank (`1D..ND`) row-major flat index polynomials
//! (left-associated Horner, right-associated strided, and left-associated strided).
use super::super::lemmas::*;
use super::super::well_formed::*;
use super::decode_domain::*;
use super::equiv_lemmas::*;
use super::extent::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn poly_int(vals: Seq<int>, dims: Seq<int>) -> int
    recommends
        vals.len() == dims.len(),
        vals.len() >= 1,
    decreases vals.len(),
{
    if vals.len() <= 1 {
        if vals.len() == 1 {
            vals[0]
        } else {
            0
        }
    } else {
        let last = vals.len() - 1;
        poly_int(vals.take(last), dims.take(last)) * dims[last] + vals[last]
    }
}

pub(super) open spec fn all_values_int(vals: Seq<Value>) -> bool {
    forall|k: int| 0 <= k < vals.len() ==> (#[trigger] vals[k]) is Int
}

pub(super) open spec fn unwrap_ints(vals: Seq<Value>) -> Seq<int> {
    Seq::new(
        vals.len(),
        |k: int|
            match vals[k] {
                Value::Int(v) => v,
                _ => 0,
            },
    )
}

pub(super) open spec fn flat_index_val(vals: Seq<Value>, dims: Seq<int>) -> Value
    recommends
        vals.len() == dims.len(),
        vals.len() >= 1,
{
    if vals.len() == 1 {
        vals[0]
    } else if all_values_int(vals) {
        Value::Int(poly_int(unwrap_ints(vals), dims))
    } else {
        Value::Invalid
    }
}

pub(super) open spec fn eval_coords_vals(
    spec: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    ces: Seq<ValueId>,
) -> Seq<Value> {
    Seq::new(ces.len(), |k: int| eval_node(spec, nodes, inp, coords, locals, &ces[k]))
}

pub(super) open spec fn flat_index_decoded(
    spec: &OpSpec,
    nodes: Seq<Expr>,
    idx_e: ValueId,
    sh: Seq<Extent>,
    lo: int,
    hi: int,
    ces: Seq<ValueId>,
) -> bool {
    &&& ces.len() == hi - lo
    &&& forall|k: int| 0 <= k < ces.len() ==> before(#[trigger] ces[k], (idx_e.node as int) + 1)
    &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(spec, &inp) ==> #[trigger] eval_node(spec, nodes, &inp, coords, locals, &idx_e)
            == flat_index_val(
            eval_coords_vals(spec, nodes, &inp, coords, locals, ces),
            shape(sh.subrange(lo, hi), inp.dims),
        )
}

proof fn lemma_poly_int_cons(v0: int, tail_v: Seq<int>, d0: int, tail_d: Seq<int>)
    requires
        tail_v.len() == tail_d.len(),
        tail_v.len() >= 1,
        forall|k: int| 0 <= k < tail_d.len() ==> #[trigger] tail_d[k] > 0,
    ensures
        poly_int(seq![v0] + tail_v, seq![d0] + tail_d) == v0 * (size(tail_d) as int) + poly_int(
            tail_v,
            tail_d,
        ),
    decreases tail_v.len(),
{
    let vs = seq![v0] + tail_v;
    let ds = seq![d0] + tail_d;
    let n = tail_v.len();
    if n == 1 {
        assert(vs.len() == 2 && ds.len() == 2);
        assert(vs[0] == v0 && vs[1] == tail_v[0] && ds[1] == tail_d[0]);
        assert(vs.take(1) =~= seq![v0]);
        assert(ds.take(1) =~= seq![d0]);
        assert(poly_int(vs.take(1), ds.take(1)) == v0);
        assert(tail_d.skip(1).len() == 0 && size(tail_d.skip(1)) == 1nat);
        assert(size(tail_d) == (tail_d[0] as nat) * 1nat);
        assert(poly_int(vs, ds) == v0 * tail_d[0] + tail_v[0]);
        assert(poly_int(tail_v, tail_d) == tail_v[0]);
    } else {
        let p_v = tail_v.take(n - 1);
        let p_d = tail_d.take(n - 1);
        assert(vs.take(n as int) =~= seq![v0] + p_v);
        assert(ds.take(n as int) =~= seq![d0] + p_d);
        assert(tail_d =~= p_d.push(tail_d[n - 1]));
        lemma_size_snoc(p_d, tail_d[n - 1]);
        lemma_poly_int_cons(v0, p_v, d0, p_d);
        let ps = size(p_d) as int;
        let dn = tail_d[n - 1];
        let pt = poly_int(p_v, p_d);
        assert((v0 * ps + pt) * dn + tail_v[n - 1] == v0 * (ps * dn) + (pt * dn + tail_v[n - 1]))
            by (nonlinear_arith);
    }
}

proof fn lemma_flat_index_horner_step(
    pre_vals: Seq<Value>,
    c_last: Value,
    pre_dims: Seq<int>,
    d_last: int,
)
    requires
        pre_vals.len() == pre_dims.len(),
        pre_vals.len() >= 1,
    ensures
        eval_binary(
            BinaryOp::Add,
            eval_binary(BinaryOp::Mul, flat_index_val(pre_vals, pre_dims), Value::Int(d_last)),
            c_last,
        ) == flat_index_val(pre_vals.push(c_last), pre_dims.push(d_last)),
{
    let vs = pre_vals.push(c_last);
    let ds = pre_dims.push(d_last);
    let n = pre_vals.len();
    assert(vs.take(n as int) =~= pre_vals);
    assert(ds.take(n as int) =~= pre_dims);
    if all_values_int(vs) {
        assert(all_values_int(pre_vals)) by {
            assert forall|k: int| 0 <= k < n implies (#[trigger] pre_vals[k]) is Int by {
                assert(vs[k] == pre_vals[k]);
            };
        };
        assert(vs[n as int] == c_last && c_last is Int);
        let vl = unwrap_ints(vs)[n as int];
        assert(c_last == Value::Int(vl));
        assert(unwrap_ints(vs).take(n as int) =~= unwrap_ints(pre_vals));
        if n == 1 {
            assert(pre_vals[0] == Value::Int(unwrap_ints(pre_vals)[0]));
            assert(poly_int(unwrap_ints(pre_vals), pre_dims) == unwrap_ints(pre_vals)[0]);
        }
        let vp = poly_int(unwrap_ints(pre_vals), pre_dims);
        assert(flat_index_val(pre_vals, pre_dims) == Value::Int(vp));
        assert(poly_int(unwrap_ints(vs), ds) == vp * d_last + vl);
    } else {
        if all_values_int(pre_vals) {
            assert(!(c_last is Int)) by {
                if c_last is Int {
                    assert forall|k: int| 0 <= k < vs.len() implies (#[trigger] vs[k]) is Int by {
                        if k < n {
                            assert(vs[k] == pre_vals[k]);
                        }
                    };
                }
            };
        } else if n == 1 {
            assert(!(pre_vals[0] is Int));
        }
    }
}

proof fn lemma_flat_index_cons_step(c0: Value, tail_vals: Seq<Value>, d0: int, tail_dims: Seq<int>)
    requires
        tail_vals.len() == tail_dims.len(),
        tail_vals.len() >= 1,
        forall|k: int| 0 <= k < tail_dims.len() ==> #[trigger] tail_dims[k] > 0,
    ensures
        eval_binary(
            BinaryOp::Add,
            eval_binary(BinaryOp::Mul, c0, Value::Int(size(tail_dims) as int)),
            flat_index_val(tail_vals, tail_dims),
        ) == flat_index_val(seq![c0] + tail_vals, seq![d0] + tail_dims),
{
    let vs = seq![c0] + tail_vals;
    let ds = seq![d0] + tail_dims;
    if all_values_int(vs) {
        assert(c0 is Int) by {
            assert(vs[0] == c0);
        };
        assert(all_values_int(tail_vals)) by {
            assert forall|k: int| 0 <= k < tail_vals.len() implies (
            #[trigger] tail_vals[k]) is Int by {
                assert(vs[k + 1] == tail_vals[k]);
            };
        };
        let v0 = match c0 {
            Value::Int(x) => x,
            _ => 0,
        };
        assert(unwrap_ints(vs) =~= seq![v0] + unwrap_ints(tail_vals));
        lemma_poly_int_cons(v0, unwrap_ints(tail_vals), d0, tail_dims);
        if tail_vals.len() == 1 {
            assert(tail_vals[0] == Value::Int(unwrap_ints(tail_vals)[0]));
        }
    } else {
        if c0 is Int {
            assert(!all_values_int(tail_vals)) by {
                if all_values_int(tail_vals) {
                    assert forall|k: int| 0 <= k < vs.len() implies (#[trigger] vs[k]) is Int by {
                        if k == 0 {
                            assert(vs[0] == c0);
                        } else {
                            assert(vs[k] == tail_vals[k - 1]);
                        }
                    };
                }
            };
            if tail_vals.len() == 1 {
                assert(!(tail_vals[0] is Int));
            }
        }
    }
}

/// Filter out `Extent::Const { val: 1 }` axes from `sh`.
pub(super) fn non_unit_extents(sh: &Vec<Extent>) -> (out: Vec<Extent>) {
    let mut out: Vec<Extent> = Vec::new();
    let mut i = 0;
    while i < sh.len()
        invariant
            i <= sh.len(),
        decreases sh.len() - i,
    {
        if !matches!(sh[i], Extent::Const { val: 1 }) {
            out.push(clone_extent(&sh[i]));
        }
        i += 1;
    }
    out
}

fn prepend_vid(first: ValueId, tail: &Vec<ValueId>) -> (out: Vec<ValueId>)
    ensures
        out@.len() == tail@.len() + 1,
        out@[0] == first,
        forall|k: int| 0 <= k < tail@.len() ==> out@[k + 1] == tail@[k],
{
    let mut out: Vec<ValueId> = Vec::new();
    out.push(first);
    let mut i = 0;
    while i < tail.len()
        invariant
            i <= tail.len(),
            out@.len() == i + 1,
            out@[0] == first,
            forall|k: int| 0 <= k < i ==> out@[k + 1] == tail@[k],
        decreases tail.len() - i,
    {
        out.push(tail[i]);
        i += 1;
    }
    out
}

fn try_decode_flat_horner(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    idx_e: ValueId,
    sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    mul_side: ValueId,
    last_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(last_cand, idx_e.node as int),
        lo + 2 <= hi <= sh@.len(),
        slice_extents_positive(spec.domain.dims@, sh@, lo as int, hi as int),
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: last_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: last_cand, rhs: mul_side }
        },
    ensures
        match res {
            Some(ces) => flat_index_decoded(spec, nodes@, idx_e, sh@, lo as int, hi as int, ces@),
            None => true,
        },
    decreases hi - lo, 0nat,
{
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return None;
    };
    let (prefix_e, len_e, mul_commuted) = if expr_matches_extent(spec, nodes, m1, &sh[hi - 1]) {
        (m0, m1, false)
    } else if expr_matches_extent(spec, nodes, m0, &sh[hi - 1]) {
        (m1, m0, true)
    } else {
        return None;
    };
    let mut pre = decode_flat_index_slice(spec, nodes, prefix_e, sh, lo, hi - 1)?;
    let ghost pre_seq = pre@;
    pre.push(last_cand);
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(spec, &inp) implies #[trigger] eval_node(
            spec,
            nodes@,
            &inp,
            coords,
            locals,
            &idx_e,
        ) == flat_index_val(
            eval_coords_vals(spec, nodes@, &inp, coords, locals, pre@),
            shape(sh@.subrange(lo as int, hi as int), inp.dims),
        ) by {
            let pre_dims = shape(sh@.subrange(lo as int, (hi - 1) as int), inp.dims);
            let d_last = extent(sh@[(hi - 1) as int], inp.dims);
            let pre_vals = eval_coords_vals(spec, nodes@, &inp, coords, locals, pre_seq);
            let c_last = eval_node(spec, nodes@, &inp, coords, locals, &last_cand);
            assert(eval_coords_vals(spec, nodes@, &inp, coords, locals, pre@) =~= pre_vals.push(
                c_last,
            ));
            assert(shape(sh@.subrange(lo as int, hi as int), inp.dims) =~= pre_dims.push(d_last));
            let vp = eval_node(spec, nodes@, &inp, coords, locals, &prefix_e);
            let vl = eval_node(spec, nodes@, &inp, coords, locals, &len_e);
            assert(vp == flat_index_val(pre_vals, pre_dims));
            assert(vl == Value::Int(d_last));
            if mul_commuted {
                lemma_eval_binary_comm(BinaryOp::Mul, vl, vp);
            }
            let vm = eval_node(spec, nodes@, &inp, coords, locals, &mul_side);
            assert(vm == eval_binary(BinaryOp::Mul, vp, Value::Int(d_last)));
            if add_commuted {
                lemma_eval_binary_comm(BinaryOp::Add, c_last, vm);
            }
            lemma_flat_index_horner_step(pre_vals, c_last, pre_dims, d_last);
        };
    }
    Some(pre)
}

fn expr_matches_shape_prod(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    e: ValueId,
    sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        lo < hi <= sh@.len(),
        slice_extents_positive(spec.domain.dims@, sh@, lo as int, hi as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(spec, &inp) ==> #[trigger] eval_node(spec, nodes@, &inp, coords, locals, &e)
                == Value::Int(size(shape(sh@.subrange(lo as int, hi as int), inp.dims)) as int),
{
    if !expr_matches_shape_prod_env(spec, nodes, e, sh, lo, hi) {
        return false;
    }
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(spec, &inp) implies eval_node(spec, nodes@, &inp, coords, locals, &e)
            == Value::Int(size(shape(sh@.subrange(lo as int, hi as int), inp.dims)) as int) by {
            assert forall|d: u32| (d as int) < spec.domain.dims@.len() implies {
                let b = spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(spec, &inp, d as int));
            };
            let ibufs = |b: u32|
                decode_ideal_tensor(spec.domain.buffers@[b as int].dtype, (inp.tensors)(b));
            lemma_eval_ideal_matches_bits(spec, nodes@, &inp, ibufs, coords, locals, e);
        };
    }
    true
}

fn try_decode_flat_leading_stride(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    idx_e: ValueId,
    sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    mul_side: ValueId,
    tail_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(tail_cand, idx_e.node as int),
        lo + 2 <= hi <= sh@.len(),
        slice_extents_positive(spec.domain.dims@, sh@, lo as int, hi as int),
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: tail_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: tail_cand, rhs: mul_side }
        },
    ensures
        match res {
            Some(ces) => flat_index_decoded(spec, nodes@, idx_e, sh@, lo as int, hi as int, ces@),
            None => true,
        },
    decreases hi - lo, 0nat,
{
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return None;
    };
    let (head_e, stride_e, mul_commuted) = if expr_matches_shape_prod(
        spec,
        nodes,
        m1,
        sh,
        lo + 1,
        hi,
    ) {
        (m0, m1, false)
    } else if expr_matches_shape_prod(spec, nodes, m0, sh, lo + 1, hi) {
        (m1, m0, true)
    } else {
        return None;
    };
    let tail = decode_flat_index_slice(spec, nodes, tail_cand, sh, lo + 1, hi)?;
    let out = prepend_vid(head_e, &tail);
    proof {
        assert forall|k: int| 0 <= k < out@.len() implies before(
            #[trigger] out@[k],
            (idx_e.node as int) + 1,
        ) by {
            if k == 0 {
                assert(out@[0] == head_e);
                assert(before(head_e, mul_side.node as int));
            } else {
                assert(out@[k] == tail@[k - 1]);
                assert(before(tail@[k - 1], (tail_cand.node as int) + 1));
            }
        };
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(spec, &inp) implies #[trigger] eval_node(
            spec,
            nodes@,
            &inp,
            coords,
            locals,
            &idx_e,
        ) == flat_index_val(
            eval_coords_vals(spec, nodes@, &inp, coords, locals, out@),
            shape(sh@.subrange(lo as int, hi as int), inp.dims),
        ) by {
            let d0 = extent(sh@[lo as int], inp.dims);
            let tail_dims = shape(sh@.subrange((lo + 1) as int, hi as int), inp.dims);
            let c0 = eval_node(spec, nodes@, &inp, coords, locals, &head_e);
            let tail_vals = eval_coords_vals(spec, nodes@, &inp, coords, locals, tail@);
            assert(eval_coords_vals(spec, nodes@, &inp, coords, locals, out@) =~= seq![c0]
                + tail_vals);
            assert(shape(sh@.subrange(lo as int, hi as int), inp.dims) =~= seq![d0] + tail_dims);
            assert forall|d: u32| (d as int) < spec.domain.dims@.len() implies {
                let b = spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(spec, &inp, d as int));
            };
            assert forall|k: int| 0 <= k < tail_dims.len() implies #[trigger] tail_dims[k] > 0 by {
                assert(tail_dims[k] == extent(sh@[(lo + 1) as int + k], inp.dims));
            };
            let vs = eval_node(spec, nodes@, &inp, coords, locals, &stride_e);
            assert(vs == Value::Int(size(tail_dims) as int));
            if mul_commuted {
                lemma_eval_binary_comm(BinaryOp::Mul, vs, c0);
            }
            let vm = eval_node(spec, nodes@, &inp, coords, locals, &mul_side);
            assert(vm == eval_binary(BinaryOp::Mul, c0, Value::Int(size(tail_dims) as int)));
            let vt = eval_node(spec, nodes@, &inp, coords, locals, &tail_cand);
            assert(vt == flat_index_val(tail_vals, tail_dims));
            if add_commuted {
                lemma_eval_binary_comm(BinaryOp::Add, vt, vm);
            }
            lemma_flat_index_cons_step(c0, tail_vals, d0, tail_dims);
        };
    }
    Some(out)
}

/// Decode an arbitrary-rank Horner or right-associated strided index into its coordinate DAG nodes.
pub(super) fn decode_flat_index_slice(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    idx_e: ValueId,
    sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        lo < hi <= sh@.len(),
        slice_extents_positive(spec.domain.dims@, sh@, lo as int, hi as int),
    ensures
        match res {
            Some(ces) => flat_index_decoded(spec, nodes@, idx_e, sh@, lo as int, hi as int, ces@),
            None => true,
        },
    decreases hi - lo, 1nat,
{
    if hi - lo == 1 {
        let mut out: Vec<ValueId> = Vec::new();
        out.push(idx_e);
        proof {
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(spec, &inp) implies #[trigger] eval_node(
                spec,
                nodes@,
                &inp,
                coords,
                locals,
                &idx_e,
            ) == flat_index_val(
                eval_coords_vals(spec, nodes@, &inp, coords, locals, out@),
                shape(sh@.subrange(lo as int, hi as int), inp.dims),
            ) by {
                assert(eval_coords_vals(spec, nodes@, &inp, coords, locals, out@)[0] == eval_node(
                    spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &idx_e,
                ));
            };
        }
        return Some(out);
    }
    let op = nodes[idx_e.node as usize];
    assert(operands_before(op, idx_e.node as int));
    let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = op else {
        return None;
    };
    if let Some(c) = try_decode_flat_horner(spec, nodes, idx_e, sh, lo, hi, lhs, rhs, false) {
        return Some(c);
    }
    if let Some(c) = try_decode_flat_horner(spec, nodes, idx_e, sh, lo, hi, rhs, lhs, true) {
        return Some(c);
    }
    if let Some(c) = try_decode_flat_leading_stride(
        spec,
        nodes,
        idx_e,
        sh,
        lo,
        hi,
        lhs,
        rhs,
        false,
    ) {
        return Some(c);
    }
    try_decode_flat_leading_stride(spec, nodes, idx_e, sh, lo, hi, rhs, lhs, true)
}

} // verus!
