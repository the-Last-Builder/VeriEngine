//! Integer index domain tracking and affine stride decoding.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::extent::*;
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

pub(super) enum IntDomain {
    Unknown,
    BelowExtent(Extent),
}

pub(super) open spec fn int_domain_holds(
    ref_spec: &OpSpec,
    inp: &InputState,
    d: IntDomain,
    v: Value,
) -> bool {
    match d {
        IntDomain::Unknown => true,
        IntDomain::BelowExtent(ext) => match v {
            Value::Int(i) => 0 <= i < extent(ext, inp.dims),
            _ => false,
        },
    }
}

pub(super) open spec fn local_domains_hold(
    ref_spec: &OpSpec,
    inp: &InputState,
    doms: Seq<IntDomain>,
    locals: Seq<Value>,
) -> bool {
    &&& locals.len() == doms.len()
    &&& forall|d: int|
        0 <= d < doms.len() ==> int_domain_holds(
            ref_spec,
            inp,
            #[trigger] doms[doms.len() - 1 - d],
            locals[d],
        )
}

fn expr_matches_extent(ref_spec: &OpSpec, nodes: &Vec<Expr>, e: ValueId, target: &Extent) -> (ok:
    bool)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) ==> eval_node(ref_spec, nodes@, &inp, coords, locals, &e)
                == Value::Int(extent(*target, inp.dims)),
{
    match nodes[e.node as usize] {
        Expr::IntLit { int_val } => match target {
            Extent::Const { val } => int_val >= 0 && (int_val as u64) == *val,
            _ => false,
        },
        Expr::Dim { id } => match target {
            Extent::Dim { dim_id } => id == *dim_id && (id as usize) < ref_spec.domain.dims.len(),
            _ => false,
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                if check_extent_eq(&ref_spec.domain.buffers[b].shape[a], target) {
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
                            lemma_extent_eq(
                                ref_spec.domain.buffers@[b as int].shape@[a as int],
                                *target,
                                inp.dims,
                            );
                        };
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            }
        },
        _ => false,
    }
}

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
    match nodes[e.node as usize] {
        Expr::IntLit { int_val } => {
            if int_val < 0 {
                return false;
            }
            match bound {
                Extent::Const { val } => (int_val as u64) < *val,
                _ => {
                    if int_val == 0 && check_extent_positive(&ref_spec.domain.dims, bound) {
                        proof {
                            assert forall|inp: InputState|
                                input_valid(ref_spec, &inp) implies extent(*bound, inp.dims)
                                > 0 by {
                                assert forall|d: u32|
                                    (d as int)
                                        < ref_spec.domain.dims@.len() implies ref_spec.domain.dims@[d as int].min as int
                                    <= #[trigger] (inp.dims)(d)
                                    <= ref_spec.domain.dims@[d as int].max as int && (inp.dims)(d)
                                    % (ref_spec.domain.dims@[d as int].multiple_of as int) == 0 by {
                                    assert(dim_assignment_ok(ref_spec, &inp, d as int));
                                };
                            };
                        }
                        true
                    } else {
                        false
                    }
                },
            }
        },
        Expr::Coord { axis } => {
            let a = axis as usize;
            if a < out_shape.len() && check_extent_eq(&out_shape[a], bound) {
                proof {
                    assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                        input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                            && local_domains_hold(
                            ref_spec,
                            &inp,
                            local_doms@,
                            locals,
                        ) implies match eval_node(ref_spec, nodes@, &inp, coords, locals, &e) {
                        Value::Int(i) => 0 <= i < extent(*bound, inp.dims),
                        _ => false,
                    } by {
                        lemma_extent_eq(out_shape@[a as int], *bound, inp.dims);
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
                                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|

                                    input_valid(ref_spec, &inp) && inside(
                                        shape(out_shape@, inp.dims),
                                        coords,
                                    ) && local_domains_hold(
                                        ref_spec,
                                        &inp,
                                        local_doms@,
                                        locals,
                                    ) implies match eval_node(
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
                                    lemma_extent_eq(*ext, *bound, inp.dims);
                                    assert(int_domain_holds(
                                        ref_spec,
                                        &inp,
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

fn try_decode_mul_order(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    mul_side: ValueId,
    e0: ValueId,
    len1: ValueId,
    e1_cand: ValueId,
    mul_commuted: bool,
    add_commuted: bool,
) -> (ok: bool)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(e1_cand, idx_e.node as int),
        before(e0, mul_side.node as int),
        before(len1, mul_side.node as int),
        slot_sh@.len() == 2,
        nodes@[mul_side.node as int] == if !mul_commuted {
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: e0, rhs: len1 }
        } else {
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: len1, rhs: e0 }
        },
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: e1_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: e1_cand, rhs: mul_side }
        },
    ensures
        ok ==> forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> {
                let sh = shape(slot_sh@, inp.dims);
                match (
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                    eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand),
                ) {
                    (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1]
                        && eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) == Value::Int(
                        i0 * sh[1] + i1,
                    ),
                    _ => false,
                }
            },
{
    if !expr_matches_extent(ref_spec, nodes, len1, &slot_sh[1]) {
        return false;
    }
    if !expr_in_extent(ref_spec, nodes, out_shape, local_doms, e0, &slot_sh[0]) {
        return false;
    }
    if !expr_in_extent(ref_spec, nodes, out_shape, local_doms, e1_cand, &slot_sh[1]) {
        return false;
    }
    proof {
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@, inp.dims);
            match (
                eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand),
            ) {
                (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1] && eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    &idx_e,
                ) == Value::Int(i0 * sh[1] + i1),
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@, inp.dims);
            let vl = eval_node(ref_spec, nodes@, &inp, coords, locals, &len1);
            let v0 = eval_node(ref_spec, nodes@, &inp, coords, locals, &e0);
            let v1 = eval_node(ref_spec, nodes@, &inp, coords, locals, &e1_cand);
            assert(vl == Value::Int(sh[1]));
            if let (Value::Int(i0), Value::Int(i1)) = (v0, v1) {
                if mul_commuted {
                    lemma_mul_is_commutative(sh[1], i0);
                }
                assert(eval_node(ref_spec, nodes@, &inp, coords, locals, &mul_side) == Value::Int(
                    i0 * sh[1],
                ));
            }
        };
    }
    true
}

pub(super) fn try_decode_add_mul(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    mul_side: ValueId,
    e1_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<(ValueId, ValueId)>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        before(mul_side, idx_e.node as int),
        before(e1_cand, idx_e.node as int),
        slot_sh@.len() == 2,
        nodes@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: e1_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: e1_cand, rhs: mul_side }
        },
    ensures
        res is Some ==> {
            let (e0, e1) = res->Some_0;
            &&& before(e0, nodes@.len() as int)
            &&& before(e1, nodes@.len() as int)
            &&& forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                    && local_domains_hold(ref_spec, &inp, local_doms@, locals) ==> {
                    let sh = shape(slot_sh@, inp.dims);
                    match (
                        eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                        eval_node(ref_spec, nodes@, &inp, coords, locals, &e1),
                    ) {
                        (Value::Int(i0), Value::Int(i1)) => 0 <= i0 < sh[0] && 0 <= i1 < sh[1]
                            && eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e)
                            == Value::Int(i0 * sh[1] + i1),
                        _ => false,
                    }
                }
        },
{
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    if let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op {
        if try_decode_mul_order(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            mul_side,
            m0,
            m1,
            e1_cand,
            false,
            add_commuted,
        ) {
            return Some((m0, e1_cand));
        }
        if try_decode_mul_order(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            mul_side,
            m1,
            m0,
            e1_cand,
            true,
            add_commuted,
        ) {
            return Some((m1, e1_cand));
        }
    }
    None
}

} // verus!
