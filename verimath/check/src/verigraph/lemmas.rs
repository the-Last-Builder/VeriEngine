//! Fundamental equivalence lemmas bridging `verimath_model::graph` declarative specs
//! (`extent_equiv_under`, `shape_equiv_under`, `extent_eq`, `shape_eq`, `eval_node_ideal`)
//! to concrete evaluation semantics.
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_extent_equiv_under(
    e_call: Extent,
    dim_map: Seq<u32>,
    e_slot: Extent,
    dims: spec_fn(u32) -> int,
    mapped: spec_fn(u32) -> int,
)
    requires
        extent_equiv_under(e_call, dim_map, e_slot),
        forall|d: u32|
            (d as int) < dim_map.len() ==> #[trigger] mapped(d) == dims(dim_map[d as int]),
    ensures
        extent(e_call, mapped) == extent(e_slot, dims),
    decreases e_call,
{
    match (e_call, e_slot) {
        (Extent::Const { .. }, Extent::Const { .. }) => {},
        (Extent::Dim { dim_id: a }, Extent::Dim { dim_id: b }) => {
            assert(mapped(a) == dims(b));
        },
        (Extent::Div { dim_id: a, .. }, Extent::Div { dim_id: b, .. }) => {
            assert(mapped(a) == dims(b));
        },
        (Extent::Cdiv { dim_id: a, .. }, Extent::Cdiv { dim_id: b, .. }) => {
            assert(mapped(a) == dims(b));
        },
        (Extent::CeilDiv(a, _), Extent::CeilDiv(b, _)) => {
            lemma_extent_equiv_under(*a, dim_map, *b, dims, mapped);
        },
        (Extent::Add(a1, a2), Extent::Add(b1, b2)) => {
            lemma_extent_equiv_under(*a1, dim_map, *b1, dims, mapped);
            lemma_extent_equiv_under(*a2, dim_map, *b2, dims, mapped);
        },
        (Extent::Mul(a1, a2), Extent::Mul(b1, b2)) => {
            lemma_extent_equiv_under(*a1, dim_map, *b1, dims, mapped);
            lemma_extent_equiv_under(*a2, dim_map, *b2, dims, mapped);
        },
        _ => {},
    }
}

pub proof fn lemma_shape_equiv_under(
    s_call: Seq<Extent>,
    dim_map: Seq<u32>,
    s_slot: Seq<Extent>,
    dims: spec_fn(u32) -> int,
    mapped: spec_fn(u32) -> int,
)
    requires
        shape_equiv_under(s_call, dim_map, s_slot),
        forall|d: u32|
            (d as int) < dim_map.len() ==> #[trigger] mapped(d) == dims(dim_map[d as int]),
    ensures
        shape(s_call, mapped) == shape(s_slot, dims),
{
    assert forall|i: int| 0 <= i < s_call.len() implies extent(#[trigger] s_call[i], mapped)
        == extent(#[trigger] s_slot[i], dims) by {
        lemma_extent_equiv_under(s_call[i], dim_map, s_slot[i], dims, mapped);
    }
    assert(shape(s_call, mapped) =~= shape(s_slot, dims));
}

pub proof fn lemma_extent_eq(a: Extent, b: Extent, dims: spec_fn(u32) -> int)
    requires
        extent_eq(a, b),
    ensures
        extent(a, dims) == extent(b, dims),
    decreases a,
{
    match (a, b) {
        (Extent::CeilDiv(x, _), Extent::CeilDiv(y, _)) => lemma_extent_eq(*x, *y, dims),
        (Extent::Add(x1, x2), Extent::Add(y1, y2)) => {
            lemma_extent_eq(*x1, *y1, dims);
            lemma_extent_eq(*x2, *y2, dims);
        },
        (Extent::Mul(x1, x2), Extent::Mul(y1, y2)) => {
            lemma_extent_eq(*x1, *y1, dims);
            lemma_extent_eq(*x2, *y2, dims);
        },
        _ => {},
    }
}

pub proof fn lemma_shape_eq(a: Seq<Extent>, b: Seq<Extent>, dims: spec_fn(u32) -> int)
    requires
        shape_eq(a, b),
    ensures
        shape(a, dims) == shape(b, dims),
{
    assert forall|i: int| 0 <= i < a.len() implies extent(#[trigger] a[i], dims) == extent(
        #[trigger] b[i],
        dims,
    ) by {
        lemma_extent_eq(a[i], b[i], dims);
    }
    assert(shape(a, dims) =~= shape(b, dims));
}

pub proof fn lemma_size_pos(s: Shape)
    requires
        positive(s),
    ensures
        size(s) >= 1nat,
    decreases s.len(),
{
    if s.len() > 0 {
        let tail = s.skip(1);
        assert forall|i: int| 0 <= i < tail.len() implies #[trigger] tail[i] > 0 by {
            assert(tail[i] == s[i + 1]);
        };
        lemma_size_pos(tail);
        assert((s[0] as nat) * size(tail) >= 1nat) by (nonlinear_arith)
            requires
                s[0] >= 1,
                size(tail) >= 1nat,
        ;
    }
}

pub proof fn lemma_coord_inside(sh: Shape, idx: int)
    requires
        positive(sh),
        0 <= idx,
        (idx as nat) < size(sh),
    ensures
        inside(sh, coord(sh, idx)),
{
    let p = coord(sh, idx);
    assert forall|j: int| 0 <= j < sh.len() implies 0 <= #[trigger] p[j] < sh[j] by {
        let suf = sh.skip(j + 1);
        assert forall|k: int| 0 <= k < suf.len() implies #[trigger] suf[k] > 0 by {
            assert(suf[k] == sh[j + 1 + k]);
        };
        lemma_size_pos(suf);
        let step = size(suf) as int;
        vstd::arithmetic::div_mod::lemma_mod_bound(idx / step, sh[j]);
    };
}

/// `eval_node_ideal` on decoded bit tensors matches `eval_node` identically.
pub proof fn lemma_eval_ideal_matches_bits(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
)
    requires
        forall|b: u32|
            (b as int) < s.domain.buffers@.len() ==> #[trigger] ideal_bufs(b)
                == decode_ideal_tensor(s.domain.buffers@[b as int].dtype, (inp.tensors)(b)),
    ensures
        eval_node_ideal(s, nodes, inp.dims, inp.scalar_bits, ideal_bufs, coords, locals, &e)
            == eval_node(s, nodes, inp, coords, locals, &e),
    decreases e.node, 0nat,
{
    match node_at(nodes, e) {
        None => {},
        Some(op) => match op {
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. }
            | Expr::Length { .. } => {},
            Expr::At { value, extent, index } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, index);
                if let Value::Int(i) = eval_node(s, nodes, inp, coords, locals, &index) {
                    if 0 <= i < extent {
                        lemma_eval_ideal_matches_bits(
                            s,
                            nodes,
                            inp,
                            ideal_bufs,
                            seq![i],
                            locals,
                            value,
                        );
                    }
                }
            },
            Expr::Read { buf, index } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, index);
                if buf < s.domain.buffers@.len() {
                    assert(ideal_bufs(buf) == decode_ideal_tensor(
                        s.domain.buffers@[buf as int].dtype,
                        (inp.tensors)(buf),
                    ));
                }
            },
            Expr::If { cond, then_expr, else_expr } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, cond);
                if let Value::Bool(b) = eval_node(s, nodes, inp, coords, locals, &cond) {
                    if b {
                        lemma_eval_ideal_matches_bits(
                            s,
                            nodes,
                            inp,
                            ideal_bufs,
                            coords,
                            locals,
                            then_expr,
                        );
                    } else {
                        lemma_eval_ideal_matches_bits(
                            s,
                            nodes,
                            inp,
                            ideal_bufs,
                            coords,
                            locals,
                            else_expr,
                        );
                    }
                }
            },
            Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, arg);
            },
            Expr::Decode { bits, .. } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, bits);
            },
            Expr::Binary { binary_op, lhs, rhs } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, lhs);
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, rhs);
            },
            Expr::Reduce { kind, lo, hi, body } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, lo);
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, hi);
                match (
                    eval_node(s, nodes, inp, coords, locals, &lo),
                    eval_node(s, nodes, inp, coords, locals, &hi),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        lemma_eval_ideal_matches_bits(
                            s,
                            nodes,
                            inp,
                            ideal_bufs,
                            coords,
                            seq![Value::Int(l)] + locals,
                            body,
                        );
                        let first = eval_node(
                            s,
                            nodes,
                            inp,
                            coords,
                            seq![Value::Int(l)] + locals,
                            &body,
                        );
                        if value_valid(first) && l + 1 < h {
                            lemma_eval_steps_ideal_matches_bits(
                                s,
                                nodes,
                                inp,
                                ideal_bufs,
                                coords,
                                locals,
                                Some(kind),
                                body,
                                l + 1,
                                h,
                                first,
                            );
                        }
                    },
                    _ => {},
                }
            },
            Expr::Fold { init, lo, hi, step } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, init);
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, lo);
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, hi);
                match (
                    eval_node(s, nodes, inp, coords, locals, &init),
                    eval_node(s, nodes, inp, coords, locals, &lo),
                    eval_node(s, nodes, inp, coords, locals, &hi),
                ) {
                    (v, Value::Int(l), Value::Int(h)) if value_valid(v) && l < h => {
                        lemma_eval_steps_ideal_matches_bits(
                            s,
                            nodes,
                            inp,
                            ideal_bufs,
                            coords,
                            locals,
                            None,
                            step,
                            l,
                            h,
                            v,
                        );
                    },
                    _ => {},
                }
            },
            Expr::Let { value, body } => {
                lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, locals, value);
                let v = eval_node(s, nodes, inp, coords, locals, &value);
                if value_valid(v) {
                    lemma_eval_ideal_matches_bits(
                        s,
                        nodes,
                        inp,
                        ideal_bufs,
                        coords,
                        seq![v] + locals,
                        body,
                    );
                }
            },
        },
    }
}

proof fn lemma_eval_steps_ideal_matches_bits(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        forall|b: u32|
            (b as int) < s.domain.buffers@.len() ==> #[trigger] ideal_bufs(b)
                == decode_ideal_tensor(s.domain.buffers@[b as int].dtype, (inp.tensors)(b)),
    ensures
        eval_steps_ideal(
            s,
            nodes,
            inp.dims,
            inp.scalar_bits,
            ideal_bufs,
            coords,
            locals,
            reduction,
            step,
            i,
            hi,
            acc,
        ) == eval_steps(s, nodes, inp, coords, locals, reduction, step, i, hi, acc),
    decreases
            step.node,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        lemma_eval_ideal_matches_bits(s, nodes, inp, ideal_bufs, coords, frame, step);
        let term = eval_node(s, nodes, inp, coords, frame, &step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_eval_steps_ideal_matches_bits(
                    s,
                    nodes,
                    inp,
                    ideal_bufs,
                    coords,
                    locals,
                    reduction,
                    step,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

} // verus!
