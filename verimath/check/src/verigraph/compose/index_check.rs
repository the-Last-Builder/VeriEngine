//! Arbitrary-rank (`1D..ND`) symbolic read-index bounds checker for `error_prop`.
use super::super::lemmas::*;
use super::decode_domain::*;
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

#[verifier::opaque]
pub(crate) open spec fn index_in_slice_sound(
    spec: &OpSpec,
    nodes: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    buf_sh: Seq<Extent>,
    lo: int,
    hi: int,
    idx_e: ValueId,
) -> bool {
    forall|
        dim_env: spec_fn(u32) -> int,
        sc: spec_fn(u32) -> int,
        bufs: spec_fn(u32) -> IdealTensor,
        coords: Seq<int>,
        locals: Seq<Value>,
    |
        dim_env_valid(spec.domain.dims@, dim_env) && inside(shape(out_shape, dim_env), coords)
            && local_domains_hold_env(dim_env, local_doms, locals)
            ==> match #[trigger] eval_node_ideal(
            spec,
            nodes,
            dim_env,
            sc,
            bufs,
            coords,
            locals,
            &idx_e,
        ) {
            Value::Int(idx) => 0 <= idx < size(shape(buf_sh.subrange(lo, hi), dim_env)) as int,
            _ => false,
        }
}

fn try_horner_right_in_slice(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    buf_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
    mul_side: ValueId,
    last_cand: ValueId,
    add_commuted: bool,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(last_cand, idx_e.node as int),
        lo + 2 <= hi <= buf_sh@.len(),
        slice_extents_positive(spec.domain.dims@, buf_sh@, lo as int, hi as int),
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: last_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: last_cand, rhs: mul_side }
        },
    ensures
        ok ==> index_in_slice_sound(
            spec,
            nodes@,
            out_shape@,
            local_doms@,
            buf_sh@,
            lo as int,
            hi as int,
            idx_e,
        ),
    decreases hi - lo, 0nat,
{
    if !expr_in_extent_env(spec, nodes, out_shape, local_doms, last_cand, &buf_sh[hi - 1]) {
        return false;
    }
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return false;
    };
    let direct = expr_matches_extent_env(spec, nodes, m1, &buf_sh[hi - 1])
        && check_index_in_shape_slice(spec, nodes, out_shape, local_doms, buf_sh, lo, hi - 1, m0);
    let swapped = !direct && expr_matches_extent_env(spec, nodes, m0, &buf_sh[hi - 1])
        && check_index_in_shape_slice(spec, nodes, out_shape, local_doms, buf_sh, lo, hi - 1, m1);
    if !direct && !swapped {
        return false;
    }
    let (prefix_e, len_e) = if direct {
        (m0, m1)
    } else {
        (m1, m0)
    };
    proof {
        reveal(index_in_slice_sound);
        assert forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) && inside(shape(out_shape@, dim_env), coords)
                && local_domains_hold_env(
                dim_env,
                local_doms@,
                locals,
            ) implies match #[trigger] eval_node_ideal(
            spec,
            nodes@,
            dim_env,
            sc,
            bufs,
            coords,
            locals,
            &idx_e,
        ) {
            Value::Int(idx) => 0 <= idx < size(
                shape(buf_sh@.subrange(lo as int, hi as int), dim_env),
            ) as int,
            _ => false,
        } by {
            let s = shape(buf_sh@.subrange(lo as int, hi as int), dim_env);
            let pre = shape(buf_sh@.subrange(lo as int, (hi - 1) as int), dim_env);
            let dl = extent(buf_sh@[(hi - 1) as int], dim_env);
            assert(s =~= pre.push(dl));
            assert forall|k: int| 0 <= k < pre.len() implies #[trigger] pre[k] > 0 by {
                assert(pre[k] == extent(buf_sh@[lo as int + k], dim_env));
            };
            lemma_size_snoc(pre, dl);
            assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &len_e)
                == Value::Int(dl));
            if let (Value::Int(q), Value::Int(r)) = (
                eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &prefix_e),
                eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &last_cand),
            ) {
                if swapped {
                    lemma_mul_is_commutative(dl, q);
                }
                assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &mul_side)
                    == Value::Int(q * dl));
                assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &idx_e)
                    == Value::Int(q * dl + r));
                assert(0 <= q * dl + r && q * dl + r < (size(s) as int)) by (nonlinear_arith)
                    requires
                        0 <= q < size(pre) as int,
                        0 <= r < dl,
                        size(s) == size(pre) * (dl as nat),
                ;
            }
        };
    }
    true
}

fn try_leading_in_slice(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    buf_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
    mul_side: ValueId,
    rest_cand: ValueId,
    add_commuted: bool,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(rest_cand, idx_e.node as int),
        lo + 2 <= hi <= buf_sh@.len(),
        slice_extents_positive(spec.domain.dims@, buf_sh@, lo as int, hi as int),
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: rest_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: rest_cand, rhs: mul_side }
        },
    ensures
        ok ==> index_in_slice_sound(
            spec,
            nodes@,
            out_shape@,
            local_doms@,
            buf_sh@,
            lo as int,
            hi as int,
            idx_e,
        ),
    decreases hi - lo, 0nat,
{
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return false;
    };
    let direct = expr_in_extent_env(spec, nodes, out_shape, local_doms, m0, &buf_sh[lo])
        && expr_matches_shape_prod_env(spec, nodes, m1, buf_sh, lo + 1, hi);
    let swapped = !direct && expr_in_extent_env(spec, nodes, out_shape, local_doms, m1, &buf_sh[lo])
        && expr_matches_shape_prod_env(spec, nodes, m0, buf_sh, lo + 1, hi);
    if !direct && !swapped {
        return false;
    }
    if !check_index_in_shape_slice(
        spec,
        nodes,
        out_shape,
        local_doms,
        buf_sh,
        lo + 1,
        hi,
        rest_cand,
    ) {
        return false;
    }
    let (first_e, stride_e) = if direct {
        (m0, m1)
    } else {
        (m1, m0)
    };
    proof {
        reveal(index_in_slice_sound);
        assert forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) && inside(shape(out_shape@, dim_env), coords)
                && local_domains_hold_env(
                dim_env,
                local_doms@,
                locals,
            ) implies match #[trigger] eval_node_ideal(
            spec,
            nodes@,
            dim_env,
            sc,
            bufs,
            coords,
            locals,
            &idx_e,
        ) {
            Value::Int(idx) => 0 <= idx < size(
                shape(buf_sh@.subrange(lo as int, hi as int), dim_env),
            ) as int,
            _ => false,
        } by {
            let s = shape(buf_sh@.subrange(lo as int, hi as int), dim_env);
            let suf = shape(buf_sh@.subrange((lo + 1) as int, hi as int), dim_env);
            let d0 = extent(buf_sh@[lo as int], dim_env);
            assert(s =~= seq![d0].add(suf));
            assert forall|k: int| 0 <= k < suf.len() implies #[trigger] suf[k] > 0 by {
                assert(suf[k] == extent(buf_sh@[(lo + 1) as int + k], dim_env));
            };
            assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &stride_e)
                == Value::Int(size(suf) as int));
            if let (Value::Int(i0), Value::Int(rest)) = (
                eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &first_e),
                eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &rest_cand),
            ) {
                if swapped {
                    lemma_mul_is_commutative(size(suf) as int, i0);
                }
                assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &mul_side)
                    == Value::Int(i0 * (size(suf) as int)));
                assert(eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &idx_e)
                    == Value::Int(i0 * (size(suf) as int) + rest));
                lemma_coord_cons(d0, suf, i0, rest);
            }
        };
    }
    true
}

fn check_index_in_shape_slice(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    buf_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        lo < hi <= buf_sh@.len(),
        slice_extents_positive(spec.domain.dims@, buf_sh@, lo as int, hi as int),
    ensures
        ok ==> index_in_slice_sound(
            spec,
            nodes@,
            out_shape@,
            local_doms@,
            buf_sh@,
            lo as int,
            hi as int,
            idx_e,
        ),
    decreases hi - lo, 1nat,
{
    if hi - lo == 1 {
        if expr_in_extent_env(spec, nodes, out_shape, local_doms, idx_e, &buf_sh[lo]) {
            proof {
                reveal(index_in_slice_sound);
                assert forall|
                    dim_env: spec_fn(u32) -> int,
                    sc: spec_fn(u32) -> int,
                    bufs: spec_fn(u32) -> IdealTensor,
                    coords: Seq<int>,
                    locals: Seq<Value>,
                |
                    dim_env_valid(spec.domain.dims@, dim_env) && inside(
                        shape(out_shape@, dim_env),
                        coords,
                    ) && local_domains_hold_env(
                        dim_env,
                        local_doms@,
                        locals,
                    ) implies match #[trigger] eval_node_ideal(
                    spec,
                    nodes@,
                    dim_env,
                    sc,
                    bufs,
                    coords,
                    locals,
                    &idx_e,
                ) {
                    Value::Int(idx) => 0 <= idx < size(
                        shape(buf_sh@.subrange(lo as int, hi as int), dim_env),
                    ) as int,
                    _ => false,
                } by {
                    let s = shape(buf_sh@.subrange(lo as int, hi as int), dim_env);
                    assert(s.len() == 1 && s[0] == extent(buf_sh@[lo as int], dim_env));
                    if let Value::Int(idx) = eval_node_ideal(
                        spec,
                        nodes@,
                        dim_env,
                        sc,
                        bufs,
                        coords,
                        locals,
                        &idx_e,
                    ) {
                        lemma_coord_rank1(s, idx);
                    }
                };
            }
            return true;
        }
        return false;
    }
    let op = nodes[idx_e.node as usize];
    assert(operands_before(op, idx_e.node as int));
    if let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = op {
        if try_horner_right_in_slice(
            spec,
            nodes,
            out_shape,
            local_doms,
            buf_sh,
            lo,
            hi,
            idx_e,
            lhs,
            rhs,
            false,
        ) || try_horner_right_in_slice(
            spec,
            nodes,
            out_shape,
            local_doms,
            buf_sh,
            lo,
            hi,
            idx_e,
            rhs,
            lhs,
            true,
        ) || try_leading_in_slice(
            spec,
            nodes,
            out_shape,
            local_doms,
            buf_sh,
            lo,
            hi,
            idx_e,
            lhs,
            rhs,
            false,
        ) || try_leading_in_slice(
            spec,
            nodes,
            out_shape,
            local_doms,
            buf_sh,
            lo,
            hi,
            idx_e,
            rhs,
            lhs,
            true,
        ) {
            return true;
        }
    }
    if matches!(buf_sh[hi - 1], Extent::Const { val: 1 }) && check_index_in_shape_slice(
        spec,
        nodes,
        out_shape,
        local_doms,
        buf_sh,
        lo,
        hi - 1,
        idx_e,
    ) {
        proof {
            reveal(index_in_slice_sound);
            assert forall|dim_env: spec_fn(u32) -> int|
                dim_env_valid(spec.domain.dims@, dim_env) implies size(
                shape(buf_sh@.subrange(lo as int, hi as int), dim_env),
            ) == size(shape(buf_sh@.subrange(lo as int, (hi - 1) as int), dim_env)) by {
                let s = shape(buf_sh@.subrange(lo as int, hi as int), dim_env);
                let p = shape(buf_sh@.subrange(lo as int, (hi - 1) as int), dim_env);
                assert(s =~= p.push(1int));
                assert forall|k: int| 0 <= k < p.len() implies #[trigger] p[k] > 0 by {
                    assert(p[k] == extent(buf_sh@[lo as int + k], dim_env));
                };
                lemma_size_snoc(p, 1int);
                lemma_mul_basics(size(p) as int);
            };
        }
        return true;
    }
    if matches!(buf_sh[lo], Extent::Const { val: 1 }) && check_index_in_shape_slice(
        spec,
        nodes,
        out_shape,
        local_doms,
        buf_sh,
        lo + 1,
        hi,
        idx_e,
    ) {
        proof {
            reveal(index_in_slice_sound);
            assert forall|dim_env: spec_fn(u32) -> int|
                dim_env_valid(spec.domain.dims@, dim_env) implies size(
                shape(buf_sh@.subrange(lo as int, hi as int), dim_env),
            ) == size(shape(buf_sh@.subrange((lo + 1) as int, hi as int), dim_env)) by {
                let s = shape(buf_sh@.subrange(lo as int, hi as int), dim_env);
                let t = shape(buf_sh@.subrange((lo + 1) as int, hi as int), dim_env);
                assert(s[0] == 1 && s.skip(1) =~= t);
                assert(size(s) == 1nat * size(t));
                lemma_mul_basics(size(t) as int);
            };
        }
        return true;
    }
    false
}

/// Verified symbolic check proving `nodes[idx_e]` evaluates to an integer in
/// `[0, size(shape(buf_sh, dim_env)))` for all valid `dim_env`, `coords`, and `locals`.
pub(crate) fn check_index_in_shape(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    buf_sh: &Vec<Extent>,
    idx_e: ValueId,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        buf_sh@.len() > 0,
    ensures
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) && inside(shape(out_shape@, dim_env), coords)
                && local_domains_hold_env(dim_env, local_doms@, locals)
                ==> match #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &idx_e,
            ) {
                Value::Int(idx) => 0 <= idx < size(shape(buf_sh@, dim_env)) as int,
                _ => false,
            },
{
    if !check_shape_positive_dims(&spec.domain.dims, buf_sh) {
        return false;
    }
    proof {
        assert forall|k: int, dim_env: spec_fn(u32) -> int|
            0 <= k < buf_sh@.len() && dim_env_valid(
                spec.domain.dims@,
                dim_env,
            ) implies #[trigger] extent(buf_sh@[k], dim_env) > 0 by {
            let s = shape(buf_sh@, dim_env);
            assert(positive(s));
            assert(s[k] == extent(buf_sh@[k], dim_env));
        };
    }
    let ok = check_index_in_shape_slice(
        spec,
        nodes,
        out_shape,
        local_doms,
        buf_sh,
        0,
        buf_sh.len(),
        idx_e,
    );
    if ok {
        proof {
            reveal(index_in_slice_sound);
            assert(buf_sh@.subrange(0, buf_sh@.len() as int) =~= buf_sh@);
        }
    }
    ok
}

} // verus!
