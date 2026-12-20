//! Integer index domain tracking, symbolic extent matching, and shape-product matching.
use super::super::lemmas::*;
use super::super::well_formed::*;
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

pub(crate) enum IntDomain {
    Unknown,
    BelowExtent(Extent),
}

pub(crate) open spec fn dim_env_valid(dims: Seq<DimBound>, dim_env: spec_fn(u32) -> int) -> bool {
    forall|d: u32|
        (d as int) < dims.len() ==> dims[d as int].min as int <= #[trigger] dim_env(d) && dim_env(d)
            <= dims[d as int].max as int && dim_env(d) % (dims[d as int].multiple_of as int) == 0
}

pub(crate) open spec fn int_domain_holds_env(
    dim_env: spec_fn(u32) -> int,
    d: IntDomain,
    v: Value,
) -> bool {
    match d {
        IntDomain::Unknown => true,
        IntDomain::BelowExtent(ext) => match v {
            Value::Int(i) => 0 <= i < extent(ext, dim_env),
            _ => false,
        },
    }
}

pub(crate) open spec fn local_domains_hold_env(
    dim_env: spec_fn(u32) -> int,
    doms: Seq<IntDomain>,
    locals: Seq<Value>,
) -> bool {
    &&& locals.len() == doms.len()
    &&& forall|d: int|
        0 <= d < doms.len() ==> int_domain_holds_env(
            dim_env,
            #[trigger] doms[doms.len() - 1 - d],
            locals[d],
        )
}

pub(super) open spec fn int_domain_holds(
    ref_spec: &OpSpec,
    inp: &InputState,
    d: IntDomain,
    v: Value,
) -> bool {
    int_domain_holds_env(inp.dims, d, v)
}

pub(super) open spec fn local_domains_hold(
    ref_spec: &OpSpec,
    inp: &InputState,
    doms: Seq<IntDomain>,
    locals: Seq<Value>,
) -> bool {
    local_domains_hold_env(inp.dims, doms, locals)
}

pub(crate) open spec fn slice_extents_positive(
    dims: Seq<DimBound>,
    sh: Seq<Extent>,
    lo: int,
    hi: int,
) -> bool {
    forall|k: int, dim_env: spec_fn(u32) -> int|
        lo <= k < hi && dim_env_valid(dims, dim_env) ==> #[trigger] extent(sh[k], dim_env) > 0
}

fn match_cdiv_num_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    lhs: ValueId,
    inner_ext: &Extent,
    divisor: u64,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(lhs, nodes@.len() as int),
        divisor > 0,
    ensures
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) ==> #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &lhs,
            ) == Value::Int(extent(*inner_ext, dim_env) + (divisor as int) - 1) && extent(
                *inner_ext,
                dim_env,
            ) >= 0,
    decreases lhs.node, 0nat,
{
    let op = nodes[lhs.node as usize];
    assert(operands_before(op, lhs.node as int));
    let Expr::Binary { binary_op: BinaryOp::Add, lhs: a, rhs: b } = op else {
        return false;
    };
    if !check_extent_positive(&spec.domain.dims, inner_ext) {
        return false;
    }
    let dm1 = Extent::Const { val: divisor - 1 };
    let direct = expr_matches_extent_env(spec, nodes, a, inner_ext) && expr_matches_extent_env(
        spec,
        nodes,
        b,
        &dm1,
    );
    let swapped = !direct && expr_matches_extent_env(spec, nodes, b, inner_ext)
        && expr_matches_extent_env(spec, nodes, a, &dm1);
    if direct || swapped {
        proof {
            assert forall|
                dim_env: spec_fn(u32) -> int,
                sc: spec_fn(u32) -> int,
                bufs: spec_fn(u32) -> IdealTensor,
                coords: Seq<int>,
                locals: Seq<Value>,
            |
                dim_env_valid(spec.domain.dims@, dim_env) implies #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &lhs,
            ) == Value::Int(extent(*inner_ext, dim_env) + (divisor as int) - 1) && extent(
                *inner_ext,
                dim_env,
            ) >= 0 by {
                let va = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &a);
                let vb = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &b);
                assert(extent(*inner_ext, dim_env) > 0);
                if direct {
                    assert(va == Value::Int(extent(*inner_ext, dim_env)));
                    assert(vb == Value::Int((divisor as int) - 1));
                } else {
                    assert(vb == Value::Int(extent(*inner_ext, dim_env)));
                    assert(va == Value::Int((divisor as int) - 1));
                }
            };
        }
        true
    } else {
        false
    }
}

fn match_extent_floordiv_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    e: ValueId,
    lhs: ValueId,
    rhs: ValueId,
    target: &Extent,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) ==> #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &e,
            ) == Value::Int(extent(*target, dim_env)),
    decreases e.node, 0nat,
{
    match target {
        Extent::Div { dim_id, divisor } => {
            if *divisor == 0 || (*dim_id as usize) >= spec.domain.dims.len() || !check_extent_wf(
                &spec.domain.dims,
                target,
            ) {
                return false;
            }
            let d_ext = Extent::Dim { dim_id: *dim_id };
            let c_ext = Extent::Const { val: *divisor };
            if expr_matches_extent_env(spec, nodes, lhs, &d_ext) && expr_matches_extent_env(
                spec,
                nodes,
                rhs,
                &c_ext,
            ) {
                proof {
                    assert forall|
                        dim_env: spec_fn(u32) -> int,
                        sc: spec_fn(u32) -> int,
                        bufs: spec_fn(u32) -> IdealTensor,
                        coords: Seq<int>,
                        locals: Seq<Value>,
                    |
                        dim_env_valid(
                            spec.domain.dims@,
                            dim_env,
                        ) implies #[trigger] eval_node_ideal(
                        spec,
                        nodes@,
                        dim_env,
                        sc,
                        bufs,
                        coords,
                        locals,
                        &e,
                    ) == Value::Int(extent(*target, dim_env)) by {
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &lhs,
                        ) == Value::Int(dim_env(*dim_id)));
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &rhs,
                        ) == Value::Int(*divisor as int));
                        let b = spec.domain.dims@[*dim_id as int];
                        let x = dim_env(*dim_id);
                        let dv = *divisor as int;
                        if b.multiple_of % *divisor == 0 {
                            lemma_mod_trans(x, b.multiple_of as int, dv);
                        } else {
                            assert(b.min == b.max && x == b.min as int);
                        }
                        lemma_int_floor_div(x, dv);
                    };
                }
                true
            } else {
                false
            }
        },
        Extent::Cdiv { dim_id, divisor } => {
            if *divisor == 0 || (*dim_id as usize) >= spec.domain.dims.len() {
                return false;
            }
            let d_ext = Extent::Dim { dim_id: *dim_id };
            let c_ext = Extent::Const { val: *divisor };
            if expr_matches_extent_env(spec, nodes, rhs, &c_ext) && match_cdiv_num_env(
                spec,
                nodes,
                lhs,
                &d_ext,
                *divisor,
            ) {
                proof {
                    assert forall|
                        dim_env: spec_fn(u32) -> int,
                        sc: spec_fn(u32) -> int,
                        bufs: spec_fn(u32) -> IdealTensor,
                        coords: Seq<int>,
                        locals: Seq<Value>,
                    |
                        dim_env_valid(
                            spec.domain.dims@,
                            dim_env,
                        ) implies #[trigger] eval_node_ideal(
                        spec,
                        nodes@,
                        dim_env,
                        sc,
                        bufs,
                        coords,
                        locals,
                        &e,
                    ) == Value::Int(extent(*target, dim_env)) by {
                        let x = dim_env(*dim_id);
                        let dv = *divisor as int;
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &lhs,
                        ) == Value::Int(x + dv - 1));
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &rhs,
                        ) == Value::Int(dv));
                        lemma_int_floor_div(x + dv - 1, dv);
                    };
                }
                true
            } else {
                false
            }
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return false;
            }
            let c_ext = Extent::Const { val: *divisor };
            if expr_matches_extent_env(spec, nodes, rhs, &c_ext) && match_cdiv_num_env(
                spec,
                nodes,
                lhs,
                inner,
                *divisor,
            ) {
                proof {
                    assert forall|
                        dim_env: spec_fn(u32) -> int,
                        sc: spec_fn(u32) -> int,
                        bufs: spec_fn(u32) -> IdealTensor,
                        coords: Seq<int>,
                        locals: Seq<Value>,
                    |
                        dim_env_valid(
                            spec.domain.dims@,
                            dim_env,
                        ) implies #[trigger] eval_node_ideal(
                        spec,
                        nodes@,
                        dim_env,
                        sc,
                        bufs,
                        coords,
                        locals,
                        &e,
                    ) == Value::Int(extent(*target, dim_env)) by {
                        let n = extent(**inner, dim_env);
                        let dv = *divisor as int;
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &lhs,
                        ) == Value::Int(n + dv - 1));
                        assert(eval_node_ideal(
                            spec,
                            nodes@,
                            dim_env,
                            sc,
                            bufs,
                            coords,
                            locals,
                            &rhs,
                        ) == Value::Int(dv));
                        lemma_int_floor_div(n + dv - 1, dv);
                    };
                }
                true
            } else {
                false
            }
        },
        _ => false,
    }
}

fn match_extent_add_mul_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    e: ValueId,
    is_mul: bool,
    lhs: ValueId,
    rhs: ValueId,
    ta: &Extent,
    tb: &Extent,
    target: &Extent,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
        !is_mul ==> (nodes@[e.node as int] == (Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs })
            && *target == Extent::Add(Box::new(*ta), Box::new(*tb))),
        is_mul ==> (nodes@[e.node as int] == (Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs })
            && *target == Extent::Mul(Box::new(*ta), Box::new(*tb))),
    ensures
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) ==> #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &e,
            ) == Value::Int(extent(*target, dim_env)),
    decreases e.node, 0nat,
{
    if !check_extent_positive(&spec.domain.dims, ta) || !check_extent_positive(
        &spec.domain.dims,
        tb,
    ) {
        return false;
    }
    let direct = expr_matches_extent_env(spec, nodes, lhs, ta) && expr_matches_extent_env(
        spec,
        nodes,
        rhs,
        tb,
    );
    let swapped = !direct && expr_matches_extent_env(spec, nodes, lhs, tb)
        && expr_matches_extent_env(spec, nodes, rhs, ta);
    if !direct && !swapped {
        return false;
    }
    proof {
        assert forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) implies #[trigger] eval_node_ideal(
            spec,
            nodes@,
            dim_env,
            sc,
            bufs,
            coords,
            locals,
            &e,
        ) == Value::Int(extent(*target, dim_env)) by {
            let xa = extent(*ta, dim_env);
            let xb = extent(*tb, dim_env);
            assert(xa > 0 && xb > 0);
            let vl = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &lhs);
            let vr = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &rhs);
            if direct {
                assert(vl == Value::Int(xa) && vr == Value::Int(xb));
            } else {
                assert(vl == Value::Int(xb) && vr == Value::Int(xa));
                if is_mul {
                    lemma_mul_is_commutative(xb, xa);
                }
            }
        };
    }
    true
}

/// Check whether `nodes[e]` evaluates identically to `Value::Int(extent(*target, dim_env))`
/// for all valid dimension environments `dim_env`.
pub(crate) fn expr_matches_extent_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    e: ValueId,
    target: &Extent,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) ==> #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &e,
            ) == Value::Int(extent(*target, dim_env)),
    decreases e.node, 1nat,
{
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::IntLit { int_val } => match target {
            Extent::Const { val } => int_val >= 0 && (int_val as u64) == *val,
            _ => false,
        },
        Expr::Dim { id } => match target {
            Extent::Dim { dim_id } => id == *dim_id && (id as usize) < spec.domain.dims.len(),
            _ => false,
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < spec.domain.buffers.len() && a < spec.domain.buffers[b].shape.len()
                && check_extent_eq(&spec.domain.buffers[b].shape[a], target) {
                proof {
                    assert forall|
                        dim_env: spec_fn(u32) -> int,
                        sc: spec_fn(u32) -> int,
                        bufs: spec_fn(u32) -> IdealTensor,
                        coords: Seq<int>,
                        locals: Seq<Value>,
                    |
                        dim_env_valid(spec.domain.dims@, dim_env) implies eval_node_ideal(
                        spec,
                        nodes@,
                        dim_env,
                        sc,
                        bufs,
                        coords,
                        locals,
                        &e,
                    ) == Value::Int(extent(*target, dim_env)) by {
                        lemma_extent_eq(
                            spec.domain.buffers@[b as int].shape@[a as int],
                            *target,
                            dim_env,
                        );
                    };
                }
                true
            } else {
                false
            }
        },
        Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } => match target {
            Extent::Add(ta, tb) => match_extent_add_mul_env(
                spec,
                nodes,
                e,
                false,
                lhs,
                rhs,
                ta,
                tb,
                target,
            ),
            _ => false,
        },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } => match target {
            Extent::Mul(ta, tb) => match_extent_add_mul_env(
                spec,
                nodes,
                e,
                true,
                lhs,
                rhs,
                ta,
                tb,
                target,
            ),
            _ => false,
        },
        Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs, rhs } => match_extent_floordiv_env(
            spec,
            nodes,
            e,
            lhs,
            rhs,
            target,
        ),
        _ => false,
    }
}

/// Bridge wrapper of `expr_matches_extent_env` for `eval_node` under `input_valid`.
pub(crate) fn expr_matches_extent(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    e: ValueId,
    target: &Extent,
) -> (ok: bool)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) ==> eval_node(ref_spec, nodes@, &inp, coords, locals, &e)
                == Value::Int(extent(*target, inp.dims)),
{
    if !expr_matches_extent_env(ref_spec, nodes, e, target) {
        return false;
    }
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) implies eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &e,
        ) == Value::Int(extent(*target, inp.dims)) by {
            assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                let b = ref_spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(ref_spec, &inp, d as int));
            };
            let ibufs = |b: u32|
                decode_ideal_tensor(ref_spec.domain.buffers@[b as int].dtype, (inp.tensors)(b));
            lemma_eval_ideal_matches_bits(ref_spec, nodes@, &inp, ibufs, coords, locals, e);
        };
    }
    true
}

/// Check whether `nodes[e]` evaluates identically to `size(shape(sh[lo..hi], dim_env))`.
pub(crate) fn expr_matches_shape_prod_env(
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
        ok ==> forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
        |
            dim_env_valid(spec.domain.dims@, dim_env) ==> #[trigger] eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &e,
            ) == Value::Int(size(shape(sh@.subrange(lo as int, hi as int), dim_env)) as int),
    decreases hi - lo,
{
    if hi - lo == 1 {
        if expr_matches_extent_env(spec, nodes, e, &sh[lo]) {
            proof {
                assert forall|
                    dim_env: spec_fn(u32) -> int,
                    sc: spec_fn(u32) -> int,
                    bufs: spec_fn(u32) -> IdealTensor,
                    coords: Seq<int>,
                    locals: Seq<Value>,
                |
                    dim_env_valid(spec.domain.dims@, dim_env) implies eval_node_ideal(
                    spec,
                    nodes@,
                    dim_env,
                    sc,
                    bufs,
                    coords,
                    locals,
                    &e,
                ) == Value::Int(
                    size(shape(sh@.subrange(lo as int, hi as int), dim_env)) as int,
                ) by {
                    let s = shape(sh@.subrange(lo as int, hi as int), dim_env);
                    assert(s.len() == 1 && s[0] == extent(sh@[lo as int], dim_env));
                    assert(s.skip(1).len() == 0 && size(s.skip(1)) == 1nat);
                    assert(size(s) == (s[0] as nat) * 1nat);
                };
            }
            return true;
        }
        return false;
    }
    if matches!(sh[lo], Extent::Const { val: 1 }) && expr_matches_shape_prod_env(
        spec,
        nodes,
        e,
        sh,
        lo + 1,
        hi,
    ) {
        proof {
            assert forall|dim_env: spec_fn(u32) -> int|
                dim_env_valid(spec.domain.dims@, dim_env) implies size(
                shape(sh@.subrange(lo as int, hi as int), dim_env),
            ) == size(shape(sh@.subrange((lo + 1) as int, hi as int), dim_env)) by {
                let s = shape(sh@.subrange(lo as int, hi as int), dim_env);
                let t = shape(sh@.subrange((lo + 1) as int, hi as int), dim_env);
                assert(s[0] == 1 && s.skip(1) =~= t);
                assert(size(s) == 1nat * size(t));
                lemma_mul_basics(size(t) as int);
            };
        }
        return true;
    }
    if matches!(sh[hi - 1], Extent::Const { val: 1 }) && expr_matches_shape_prod_env(
        spec,
        nodes,
        e,
        sh,
        lo,
        hi - 1,
    ) {
        proof {
            assert forall|dim_env: spec_fn(u32) -> int|
                dim_env_valid(spec.domain.dims@, dim_env) implies size(
                shape(sh@.subrange(lo as int, hi as int), dim_env),
            ) == size(shape(sh@.subrange(lo as int, (hi - 1) as int), dim_env)) by {
                let s = shape(sh@.subrange(lo as int, hi as int), dim_env);
                let p = shape(sh@.subrange(lo as int, (hi - 1) as int), dim_env);
                assert(s =~= p.push(1int));
                assert forall|j: int| 0 <= j < p.len() implies #[trigger] p[j] > 0 by {
                    assert(p[j] == extent(sh@[lo as int + j], dim_env));
                };
                lemma_size_snoc(p, 1int);
                lemma_mul_basics(size(p) as int);
            };
        }
        return true;
    }
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    if let Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs } = op {
        let head_direct = expr_matches_extent_env(spec, nodes, lhs, &sh[lo])
            && expr_matches_shape_prod_env(spec, nodes, rhs, sh, lo + 1, hi);
        let head_swapped = !head_direct && expr_matches_extent_env(spec, nodes, rhs, &sh[lo])
            && expr_matches_shape_prod_env(spec, nodes, lhs, sh, lo + 1, hi);
        if head_direct || head_swapped {
            proof {
                assert forall|
                    dim_env: spec_fn(u32) -> int,
                    sc: spec_fn(u32) -> int,
                    bufs: spec_fn(u32) -> IdealTensor,
                    coords: Seq<int>,
                    locals: Seq<Value>,
                |
                    dim_env_valid(spec.domain.dims@, dim_env) implies #[trigger] eval_node_ideal(
                    spec,
                    nodes@,
                    dim_env,
                    sc,
                    bufs,
                    coords,
                    locals,
                    &e,
                ) == Value::Int(
                    size(shape(sh@.subrange(lo as int, hi as int), dim_env)) as int,
                ) by {
                    let s = shape(sh@.subrange(lo as int, hi as int), dim_env);
                    let t = shape(sh@.subrange((lo + 1) as int, hi as int), dim_env);
                    let d0 = extent(sh@[lo as int], dim_env);
                    assert(s[0] == d0 && s.skip(1) =~= t);
                    assert(d0 > 0);
                    let vl = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &lhs);
                    let vr = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &rhs);
                    if head_direct {
                        assert(vl == Value::Int(d0) && vr == Value::Int(size(t) as int));
                    } else {
                        assert(vr == Value::Int(d0) && vl == Value::Int(size(t) as int));
                        lemma_mul_is_commutative(size(t) as int, d0);
                    }
                };
            }
            return true;
        }
        let tail_direct = expr_matches_shape_prod_env(spec, nodes, lhs, sh, lo, hi - 1)
            && expr_matches_extent_env(spec, nodes, rhs, &sh[hi - 1]);
        let tail_swapped = !tail_direct && expr_matches_shape_prod_env(
            spec,
            nodes,
            rhs,
            sh,
            lo,
            hi - 1,
        ) && expr_matches_extent_env(spec, nodes, lhs, &sh[hi - 1]);
        if tail_direct || tail_swapped {
            proof {
                assert forall|
                    dim_env: spec_fn(u32) -> int,
                    sc: spec_fn(u32) -> int,
                    bufs: spec_fn(u32) -> IdealTensor,
                    coords: Seq<int>,
                    locals: Seq<Value>,
                |
                    dim_env_valid(spec.domain.dims@, dim_env) implies #[trigger] eval_node_ideal(
                    spec,
                    nodes@,
                    dim_env,
                    sc,
                    bufs,
                    coords,
                    locals,
                    &e,
                ) == Value::Int(
                    size(shape(sh@.subrange(lo as int, hi as int), dim_env)) as int,
                ) by {
                    let s = shape(sh@.subrange(lo as int, hi as int), dim_env);
                    let p = shape(sh@.subrange(lo as int, (hi - 1) as int), dim_env);
                    let dl = extent(sh@[(hi - 1) as int], dim_env);
                    assert(s =~= p.push(dl));
                    assert forall|j: int| 0 <= j < p.len() implies #[trigger] p[j] > 0 by {
                        assert(p[j] == extent(sh@[lo as int + j], dim_env));
                    };
                    lemma_size_snoc(p, dl);
                    let vl = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &lhs);
                    let vr = eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &rhs);
                    if tail_direct {
                        assert(vl == Value::Int(size(p) as int) && vr == Value::Int(dl));
                    } else {
                        assert(vr == Value::Int(size(p) as int) && vl == Value::Int(dl));
                        lemma_mul_is_commutative(dl, size(p) as int);
                    }
                };
            }
            return true;
        }
    }
    false
}

/// Check whether `nodes[e]` evaluates to an integer in `[0, extent(*bound, dim_env))`
/// under valid `dim_env`, output coordinates `inside(out_shape, coords)`, and `local_doms`.
pub(crate) fn expr_in_extent_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    e: ValueId,
    bound: &Extent,
) -> (ok: bool)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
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
                &e,
            ) {
                Value::Int(i) => 0 <= i < extent(*bound, dim_env),
                _ => false,
            },
{
    match nodes[e.node as usize] {
        Expr::IntLit { int_val } => {
            if int_val < 0 {
                return false;
            }
            match bound {
                Extent::Const { val } => (int_val as u64) < *val,
                _ => int_val == 0 && check_extent_positive(&spec.domain.dims, bound),
            }
        },
        Expr::Coord { axis } => {
            let a = axis as usize;
            if a < out_shape.len() && check_extent_eq(&out_shape[a], bound) {
                proof {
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
                        &e,
                    ) {
                        Value::Int(i) => 0 <= i < extent(*bound, dim_env),
                        _ => false,
                    } by {
                        lemma_extent_eq(out_shape@[a as int], *bound, dim_env);
                    };
                }
                true
            } else {
                false
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < local_doms.len() {
                match &local_doms[local_doms.len() - 1 - d] {
                    IntDomain::BelowExtent(ext) => {
                        if check_extent_eq(ext, bound) {
                            proof {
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
                                    &e,
                                ) {
                                    Value::Int(i) => 0 <= i < extent(*bound, dim_env),
                                    _ => false,
                                } by {
                                    lemma_extent_eq(*ext, *bound, dim_env);
                                    assert(int_domain_holds_env(
                                        dim_env,
                                        local_doms@[local_doms@.len() - 1 - (d as int)],
                                        locals[d as int],
                                    ));
                                };
                            }
                            true
                        } else {
                            false
                        }
                    },
                    IntDomain::Unknown => false,
                }
            } else {
                false
            }
        },
        _ => false,
    }
}

/// Bridge wrapper of `expr_in_extent_env` for `eval_node` under `input_valid`.
pub(super) fn expr_in_extent(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    e: ValueId,
    bound: &Extent,
) -> (ok: bool)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> match eval_node(
                ref_spec,
                nodes@,
                &inp,
                coords,
                locals,
                &e,
            ) {
                Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
                _ => false,
            },
{
    if !expr_in_extent_env(ref_spec, nodes, out_shape, local_doms, e, bound) {
        return false;
    }
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies match eval_node(
            ref_spec,
            nodes@,
            &inp,
            coords,
            locals,
            &e,
        ) {
            Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
            _ => false,
        } by {
            assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                let b = ref_spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(ref_spec, &inp, d as int));
            };
            let ibufs = |b: u32|
                decode_ideal_tensor(ref_spec.domain.buffers@[b as int].dtype, (inp.tensors)(b));
            lemma_eval_ideal_matches_bits(ref_spec, nodes@, &inp, ibufs, coords, locals, e);
        };
    }
    true
}

/// Infer a symbolic `IntDomain` for a `Reduce(lo..hi)` loop index under `dim_env_valid`.
pub(crate) fn infer_reduce_bound_env(
    spec: &OpSpec,
    nodes: &Vec<Expr>,
    lo: ValueId,
    hi: ValueId,
) -> (dom: IntDomain)
    requires
        well_formed(spec),
        spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(lo, nodes@.len() as int),
        before(hi, nodes@.len() as int),
    ensures
        nodes@[lo.node as int] != (Expr::IntLit { int_val: 0 }) ==> dom is Unknown,
        forall|
            dim_env: spec_fn(u32) -> int,
            sc: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            coords: Seq<int>,
            locals: Seq<Value>,
            i: int,
        |
            #![trigger eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &lo), eval_node_ideal(spec, nodes@, dim_env, sc, bufs, coords, locals, &hi), int_domain_holds_env(dim_env, dom, Value::Int(i))]
            dim_env_valid(spec.domain.dims@, dim_env) && eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &lo,
            ) == Value::Int(0) && match eval_node_ideal(
                spec,
                nodes@,
                dim_env,
                sc,
                bufs,
                coords,
                locals,
                &hi,
            ) {
                Value::Int(h) => 0 <= i < h,
                _ => false,
            } ==> int_domain_holds_env(dim_env, dom, Value::Int(i)),
{
    if !matches!(nodes[lo.node as usize], Expr::IntLit { int_val: 0 }) {
        return IntDomain::Unknown;
    }
    match nodes[hi.node as usize] {
        Expr::IntLit { int_val } if int_val > 0 => IntDomain::BelowExtent(
            Extent::Const { val: int_val as u64 },
        ),
        Expr::Dim { id } if (id as usize) < spec.domain.dims.len() => IntDomain::BelowExtent(
            Extent::Dim { dim_id: id },
        ),
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < spec.domain.buffers.len() && a < spec.domain.buffers[b].shape.len() {
                let ext = clone_extent(&spec.domain.buffers[b].shape[a]);
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_valid(spec.domain.dims@, dim_env) implies extent(ext, dim_env)
                        == extent(spec.domain.buffers@[b as int].shape@[a as int], dim_env) by {
                        lemma_extent_eq(
                            ext,
                            spec.domain.buffers@[b as int].shape@[a as int],
                            dim_env,
                        );
                    };
                }
                IntDomain::BelowExtent(ext)
            } else {
                IntDomain::Unknown
            }
        },
        _ => IntDomain::Unknown,
    }
}

} // verus!
