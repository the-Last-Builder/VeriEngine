//! 1D and 2D coordinate decoding for inlined read expressions.
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::decode_domain::*;
use super::extent::*;
use super::types::*;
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

#[verifier::opaque]
pub(super) open spec fn decoded_coords_sound(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    slot_sh: Seq<Extent>,
    idx_e: ValueId,
    repls: Seq<ValueId>,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) && inside(shape(out_shape, inp.dims), coords)
            && local_domains_hold(ref_spec, &inp, local_doms, locals) ==> {
            let sh = shape(slot_sh, inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < repls.len() ==> eval_node(
                            ref_spec,
                            cur,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        }
}

fn decode_rank1_coord(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(nodes@),
        before(idx_e, nodes@.len() as int),
        slot_sh@.len() == 1,
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == 1
            &&& before(repls[0], nodes@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                nodes@,
                nodes@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    if expr_in_extent(ref_spec, nodes, out_shape, local_doms, idx_e, &slot_sh[0]) {
        let mut v = Vec::with_capacity(1);
        v.push(idx_e);
        proof {
            reveal(decoded_coords_sound);
            assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                    && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                let sh = shape(slot_sh@, inp.dims);
                match eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                    Value::Int(idx) => {
                        &&& 0 <= idx < size(sh) as int
                        &&& inside(sh, coord(sh, idx))
                        &&& forall|a: int|
                            0 <= a < v@.len() ==> eval_node(
                                ref_spec,
                                nodes@,
                                &inp,
                                coords,
                                locals,
                                #[trigger] &v@[a],
                            ) == Value::Int(coord(sh, idx)[a])
                    },
                    _ => false,
                }
            } by {
                let sh = shape(slot_sh@, inp.dims);
                if let Value::Int(idx) = eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                    lemma_coord_rank1(sh, idx);
                }
            };
        }
        return Some(v);
    }
    None
}

fn decode_rank2_bcast(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
    axis_const_one: usize,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        before(idx_e, old(nodes)@.len() as int),
        slot_sh@.len() == 2,
        axis_const_one == 0 || axis_const_one == 1,
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        graph_ordered(final(nodes)@),
        final(nodes)@.len() >= old(nodes)@.len(),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == 2
            &&& before(repls[0], final(nodes)@.len() as int)
            &&& before(repls[1], final(nodes)@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    let ghost orig = nodes@;
    let active_axis = 1 - axis_const_one;
    if !matches!(slot_sh[axis_const_one], Extent::Const { val: 1 }) || !expr_in_extent(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        idx_e,
        &slot_sh[active_axis],
    ) {
        return None;
    }
    let Ok(zero_id) = push_node(nodes, Expr::IntLit { int_val: 0 }) else {
        return None;
    };
    let mut v = Vec::with_capacity(2);
    if axis_const_one == 1 {
        v.push(idx_e);
        v.push(zero_id);
    } else {
        v.push(zero_id);
        v.push(idx_e);
    }
    proof {
        reveal(decoded_coords_sound);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@, inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < v@.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &v@[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@, inp.dims);
            lemma_eval_node_prefix(ref_spec, orig, nodes@, &inp, coords, locals, idx_e);
            if let Value::Int(idx) = eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                if axis_const_one == 1 {
                    assert(sh[1] == 1);
                    assert(idx * sh[1] + 0 == idx) by (nonlinear_arith)
                        requires
                            sh[1] == 1,
                    ;
                    lemma_coord_rank2(sh, idx, 0);
                } else {
                    assert(sh[0] == 1);
                    assert(0 * sh[1] + idx == idx);
                    lemma_coord_rank2(sh, 0, idx);
                }
            }
        };
    }
    Some(v)
}

pub(super) fn decode_read_coords(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    idx_e: ValueId,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        before(idx_e, old(nodes)@.len() as int),
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> positive(#[trigger] shape(slot_sh@, inp.dims)),
    ensures
        graph_ordered(final(nodes)@),
        final(nodes)@.len() >= old(nodes)@.len(),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == slot_sh@.len()
            &&& forall|a: int|
                0 <= a < repls.len() ==> before(#[trigger] repls[a], final(nodes)@.len() as int)
            &&& decoded_coords_sound(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                idx_e,
                repls,
            )
        },
{
    if slot_sh.len() == 1 {
        return decode_rank1_coord(ref_spec, nodes, out_shape, local_doms, slot_sh, idx_e);
    }
    if slot_sh.len() == 2 {
        let op = nodes[idx_e.node as usize];
        assert(operands_before(op, idx_e.node as int));
        if let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = op {
            let decoded = match try_decode_add_mul(
                ref_spec,
                nodes,
                out_shape,
                local_doms,
                slot_sh,
                idx_e,
                lhs,
                rhs,
                false,
            ) {
                Some(pair) => Some(pair),
                None => try_decode_add_mul(
                    ref_spec,
                    nodes,
                    out_shape,
                    local_doms,
                    slot_sh,
                    idx_e,
                    rhs,
                    lhs,
                    true,
                ),
            };
            if let Some((e0, e1)) = decoded {
                let mut v = Vec::with_capacity(2);
                v.push(e0);
                v.push(e1);
                proof {
                    reveal(decoded_coords_sound);
                    assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                        input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                            && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                        let sh = shape(slot_sh@, inp.dims);
                        match eval_node(ref_spec, nodes@, &inp, coords, locals, &idx_e) {
                            Value::Int(idx) => {
                                &&& 0 <= idx < size(sh) as int
                                &&& inside(sh, coord(sh, idx))
                                &&& forall|a: int|
                                    0 <= a < v@.len() ==> eval_node(
                                        ref_spec,
                                        nodes@,
                                        &inp,
                                        coords,
                                        locals,
                                        #[trigger] &v@[a],
                                    ) == Value::Int(coord(sh, idx)[a])
                            },
                            _ => false,
                        }
                    } by {
                        let sh = shape(slot_sh@, inp.dims);
                        if let (Value::Int(i0), Value::Int(i1)) = (
                            eval_node(ref_spec, nodes@, &inp, coords, locals, &e0),
                            eval_node(ref_spec, nodes@, &inp, coords, locals, &e1),
                        ) {
                            lemma_coord_rank2(sh, i0, i1);
                        }
                    };
                }
                return Some(v);
            }
        }
        if let Some(v) = decode_rank2_bcast(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            idx_e,
            1,
        ) {
            return Some(v);
        }
        return decode_rank2_bcast(ref_spec, nodes, out_shape, local_doms, slot_sh, idx_e, 0);
    }
    None
}

} // verus!
