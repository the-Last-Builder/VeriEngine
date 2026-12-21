//! Fundamental equivalence lemmas bridging `verimath_model::graph` declarative specs
//! (`extent_equiv_under`, `shape_equiv_under`, `extent_eq`, `shape_eq`, `eval_node_ideal`)
//! to concrete evaluation semantics.
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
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

/// Connect `Expr`'s `int_floor_div` (`floor(a / b)`) to Verus integer Euclidean division for `b > 0`.
pub proof fn lemma_int_floor_div(a: int, b: int)
    requires
        b > 0,
    ensures
        int_floor_div(a, b) == a / b,
        a - b * int_floor_div(a, b) == a % b,
{
    let q = a / b;
    let r = a % b;
    lemma_fundamental_div_mod(a, b);
    lemma_mod_bound(a, b);
    let z = (a as real) / (b as real);
    let lower = q as real;
    assert((lower <= z) && (z < lower + 1real)) by (nonlinear_arith)
        requires
            lower == q as real,
            z == (a as real) / (b as real),
            a == b * q + r,
            0 <= r,
            r < b,
    ;
    let actual = floor(z) as real;
    assert((actual <= z) && (z < actual + 1real));
    assert(floor(z) == q);
}

/// Appending one positive axis multiplies tensor element count by that axis extent.
pub proof fn lemma_size_snoc(prefix: Shape, d: int)
    requires
        positive(prefix),
        d > 0,
    ensures
        positive(prefix.push(d)),
        size(prefix.push(d)) == size(prefix) * (d as nat),
    decreases prefix.len(),
{
    let sh = prefix.push(d);
    assert forall|i: int| 0 <= i < sh.len() implies #[trigger] sh[i] > 0 by {
        if i < prefix.len() {
            assert(sh[i] == prefix[i]);
        }
    };
    if prefix.len() == 0 {
        assert(sh =~= seq![d]);
        assert(sh.skip(1).len() == 0);
        assert(size(sh.skip(1)) == 1nat);
        assert(size(sh) == (d as nat) * 1nat);
        assert(size(prefix) == 1nat);
    } else {
        let tail = prefix.skip(1);
        assert forall|i: int| 0 <= i < tail.len() implies #[trigger] tail[i] > 0 by {
            assert(tail[i] == prefix[i + 1]);
        };
        assert(sh.skip(1) =~= tail.push(d));
        lemma_size_snoc(tail, d);
        lemma_mul_is_associative(prefix[0], size(tail) as int, d);
    }
}

/// Splitting a positive shape at index `k` factors `size(s)` into prefix and suffix products.
pub proof fn lemma_size_split(s: Shape, k: int)
    requires
        positive(s),
        0 <= k <= s.len(),
    ensures
        positive(s.take(k)),
        positive(s.skip(k)),
        size(s) == size(s.take(k)) * size(s.skip(k)),
    decreases k,
{
    assert forall|i: int| 0 <= i < s.take(k).len() implies #[trigger] s.take(k)[i] > 0 by {
        assert(s.take(k)[i] == s[i]);
    };
    assert forall|i: int| 0 <= i < s.skip(k).len() implies #[trigger] s.skip(k)[i] > 0 by {
        assert(s.skip(k)[i] == s[k + i]);
    };
    if k == 0 {
        assert(s.take(0).len() == 0);
        assert(s.skip(0) =~= s);
        assert(size(s.take(0)) == 1nat);
        lemma_mul_basics(size(s) as int);
    } else {
        let tail = s.skip(1);
        assert forall|i: int| 0 <= i < tail.len() implies #[trigger] tail[i] > 0 by {
            assert(tail[i] == s[i + 1]);
        };
        assert(s.take(k).len() > 0 && s.take(k)[0] == s[0]);
        assert(s.take(k).skip(1) =~= tail.take(k - 1));
        assert(s.skip(k) =~= tail.skip(k - 1));
        lemma_size_split(tail, k - 1);
        assert(size(s) == (s[0] as nat) * size(tail));
        assert(size(s.take(k)) == (s[0] as nat) * size(tail.take(k - 1)));
        assert(size(s) == size(s.take(k)) * size(s.skip(k))) by (nonlinear_arith)
            requires
                size(s) == (s[0] as nat) * size(tail),
                size(tail) == size(tail.take(k - 1)) * size(tail.skip(k - 1)),
                size(s.take(k)) == (s[0] as nat) * size(tail.take(k - 1)),
                size(s.skip(k)) == size(tail.skip(k - 1)),
        ;
    }
}

/// Arbitrary-rank Horner right-extension law: `coord(prefix ++ [d], q * d + r) == coord(prefix, q) ++ [r]`.
pub proof fn lemma_coord_snoc(prefix: Shape, d: int, q: int, r: int)
    requires
        positive(prefix),
        d > 0,
        0 <= q < size(prefix) as int,
        0 <= r < d,
    ensures
        positive(prefix.push(d)),
        size(prefix.push(d)) == size(prefix) * (d as nat),
        0 <= q * d + r < size(prefix.push(d)) as int,
        coord(prefix.push(d), q * d + r) =~= coord(prefix, q).push(r),
        inside(prefix.push(d), coord(prefix.push(d), q * d + r)),
{
    let sh = prefix.push(d);
    let idx = q * d + r;
    lemma_size_snoc(prefix, d);
    assert(0 <= idx && idx < (size(sh) as int)) by (nonlinear_arith)
        requires
            0 <= q < size(prefix) as int,
            0 <= r < d,
            size(sh) == size(prefix) * (d as nat),
            idx == q * d + r,
    ;
    lemma_fundamental_div_mod_converse(idx, d, q, r);
    lemma_coord_inside(sh, idx);
    let lhs = coord(sh, idx);
    let rhs = coord(prefix, q).push(r);
    assert forall|j: int| 0 <= j < sh.len() implies lhs[j] == rhs[j] by {
        if j == prefix.len() {
            assert(sh.skip(j + 1).len() == 0);
            assert(size(sh.skip(j + 1)) == 1nat);
            assert(idx / 1 == idx);
            assert(idx % d == r);
        } else {
            let suf = prefix.skip(j + 1);
            assert forall|m: int| 0 <= m < suf.len() implies #[trigger] suf[m] > 0 by {
                assert(suf[m] == prefix[j + 1 + m]);
            };
            assert(sh.skip(j + 1) =~= suf.push(d));
            lemma_size_pos(suf);
            lemma_size_snoc(suf, d);
            let step = size(suf) as int;
            lemma_mul_is_commutative(step, d);
            lemma_div_denominator(idx, d, step);
            assert(size(sh.skip(j + 1)) as int == d * step);
            assert(idx / (d * step) == (idx / d) / step);
            assert(idx / d == q);
            assert(lhs[j] == (q / step) % prefix[j]);
        }
    };
    assert(lhs =~= rhs);
}

/// Arbitrary-rank leading-axis extension law:
/// `coord([d] ++ suffix, i0 * size(suffix) + rest) == [i0] ++ coord(suffix, rest)`.
pub proof fn lemma_coord_cons(d: int, suffix: Shape, i0: int, rest: int)
    requires
        d > 0,
        positive(suffix),
        0 <= i0 < d,
        0 <= rest < size(suffix) as int,
    ensures
        positive(seq![d].add(suffix)),
        size(seq![d].add(suffix)) == (d as nat) * size(suffix),
        0 <= i0 * (size(suffix) as int) + rest < size(seq![d].add(suffix)) as int,
        coord(seq![d].add(suffix), i0 * (size(suffix) as int) + rest) =~= seq![i0].add(
            coord(suffix, rest),
        ),
        inside(seq![d].add(suffix), coord(seq![d].add(suffix), i0 * (size(suffix) as int) + rest)),
{
    let sh = seq![d].add(suffix);
    let stride = size(suffix) as int;
    let idx = i0 * stride + rest;
    lemma_size_pos(suffix);
    assert forall|k: int| 0 <= k < sh.len() implies #[trigger] sh[k] > 0 by {
        if k > 0 {
            assert(sh[k] == suffix[k - 1]);
        }
    };
    assert(sh.skip(1) =~= suffix);
    assert(size(sh) == (d as nat) * size(suffix));
    assert(0 <= idx && idx < (size(sh) as int)) by (nonlinear_arith)
        requires
            0 <= i0 < d,
            0 <= rest < stride,
            stride == size(suffix) as int,
            size(sh) == (d as nat) * size(suffix),
            idx == i0 * stride + rest,
    ;
    lemma_fundamental_div_mod_converse(idx, stride, i0, rest);
    lemma_small_mod(i0 as nat, d as nat);
    lemma_coord_inside(sh, idx);
    let lhs = coord(sh, idx);
    let rhs = seq![i0].add(coord(suffix, rest));
    assert forall|j: int| 0 <= j < sh.len() implies lhs[j] == rhs[j] by {
        if j == 0 {
            assert(sh.skip(1) =~= suffix);
            assert(lhs[0] == (idx / stride) % d);
            assert(lhs[0] == i0);
        } else {
            let a = j - 1;
            let suf_j = suffix.skip(a + 1);
            assert(sh.skip(j + 1) =~= suf_j);
            lemma_size_split(suffix, a + 1);
            lemma_size_split(suffix, a);
            assert(suffix.take(a + 1) =~= suffix.take(a).push(suffix[a]));
            lemma_size_snoc(suffix.take(a), suffix[a]);
            lemma_size_pos(suf_j);
            let step = size(suf_j) as int;
            let pre_sz = size(suffix.take(a)) as int;
            let da = suffix[a];
            assert(da > 0);
            assert(size(suffix.take(a + 1)) as int == pre_sz * da) by (nonlinear_arith)
                requires
                    da > 0,
                    pre_sz == size(suffix.take(a)) as int,
                    size(suffix.take(a + 1)) == size(suffix.take(a)) * (da as nat),
            ;
            assert(stride == (pre_sz * da) * step) by (nonlinear_arith)
                requires
                    size(suffix) == size(suffix.take(a + 1)) * size(suf_j),
                    size(suffix.take(a + 1)) as int == pre_sz * da,
                    stride == size(suffix) as int,
                    step == size(suf_j) as int,
            ;
            let k_mult = i0 * pre_sz;
            let rq = rest / step;
            let rr = rest % step;
            lemma_fundamental_div_mod(rest, step);
            lemma_mod_bound(rest, step);
            assert(idx == (k_mult * da + rq) * step + rr) by (nonlinear_arith)
                requires
                    idx == i0 * stride + rest,
                    stride == (pre_sz * da) * step,
                    k_mult == i0 * pre_sz,
                    rest == step * rq + rr,
            ;
            lemma_fundamental_div_mod_converse(idx, step, k_mult * da + rq, rr);
            assert(idx / step == k_mult * da + rq);
            lemma_mod_multiples_vanish(k_mult, rq, da);
            assert((idx / step) % da == rq % da);
        }
    };
    assert(lhs =~= rhs);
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
