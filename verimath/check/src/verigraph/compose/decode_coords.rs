//! Arbitrary-rank (`1D..ND`) coordinate decoding for inlined read expressions.
use super::super::lemmas::*;
use super::super::well_formed::*;
use super::decode_domain::*;
use super::extent::*;
use super::types::*;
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
pub(super) open spec fn decoded_coords_sound_slice(
    ref_spec: &OpSpec,
    orig: Seq<Expr>,
    cur: Seq<Expr>,
    out_shape: Seq<Extent>,
    local_doms: Seq<IntDomain>,
    slot_sh: Seq<Extent>,
    lo: int,
    hi: int,
    idx_e: ValueId,
    repls: Seq<ValueId>,
) -> bool {
    forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
        input_valid(ref_spec, &inp) && inside(shape(out_shape, inp.dims), coords)
            && local_domains_hold(ref_spec, &inp, local_doms, locals) ==> {
            let sh = shape(slot_sh.subrange(lo, hi), inp.dims);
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

fn prepend_coord(first: ValueId, tail: Vec<ValueId>) -> (out: Vec<ValueId>)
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
            out.len() == i + 1,
            out@[0] == first,
            forall|k: int| 0 <= k < i ==> out@[k + 1] == tail@[k],
        decreases tail.len() - i,
    {
        out.push(tail[i]);
        i += 1;
    }
    out
}

fn try_decode_horner_right(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
    mul_side: ValueId,
    last_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        (old(nodes)@.len() as int) + (hi - lo) <= u32::MAX,
        before(idx_e, old(nodes)@.len() as int),
        before(mul_side, idx_e.node as int),
        before(last_cand, idx_e.node as int),
        lo + 2 <= hi <= slot_sh@.len(),
        slice_extents_positive(ref_spec.domain.dims@, slot_sh@, lo as int, hi as int),
        old(nodes)@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: last_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: last_cand, rhs: mul_side }
        },
    ensures
        graph_ordered(final(nodes)@),
        old(nodes)@.len() <= final(nodes)@.len() <= old(nodes)@.len() + (hi - lo),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == hi - lo
            &&& forall|a: int|
                0 <= a < repls.len() ==> before(#[trigger] repls[a], final(nodes)@.len() as int)
            &&& decoded_coords_sound_slice(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                lo as int,
                hi as int,
                idx_e,
                repls,
            )
        },
    decreases hi - lo, 0nat,
{
    let ghost orig = nodes@;
    if !expr_in_extent(ref_spec, nodes, out_shape, local_doms, last_cand, &slot_sh[hi - 1]) {
        return None;
    }
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return None;
    };
    let (prefix_e, len_e, mul_commuted) = if expr_matches_extent(
        ref_spec,
        nodes,
        m1,
        &slot_sh[hi - 1],
    ) {
        (m0, m1, false)
    } else if expr_matches_extent(ref_spec, nodes, m0, &slot_sh[hi - 1]) {
        (m1, m0, true)
    } else {
        return None;
    };
    let mut repls = decode_read_coords_slice(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        slot_sh,
        lo,
        hi - 1,
        prefix_e,
    )?;
    repls.push(last_cand);
    proof {
        reveal(decoded_coords_sound_slice);
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < repls@.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls@[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
            let pre = shape(slot_sh@.subrange(lo as int, (hi - 1) as int), inp.dims);
            let dl = extent(slot_sh@[(hi - 1) as int], inp.dims);
            assert(sh =~= pre.push(dl));
            assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                let b = ref_spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(ref_spec, &inp, d as int));
            };
            assert forall|k: int| 0 <= k < pre.len() implies #[trigger] pre[k] > 0 by {
                assert(pre[k] == extent(slot_sh@[lo as int + k], inp.dims));
            };
            lemma_eval_node_prefix(ref_spec, orig, nodes@, &inp, coords, locals, last_cand);
            assert(eval_node(ref_spec, orig, &inp, coords, locals, &len_e) == Value::Int(dl));
            if let (Value::Int(q), Value::Int(r)) = (
                eval_node(ref_spec, orig, &inp, coords, locals, &prefix_e),
                eval_node(ref_spec, orig, &inp, coords, locals, &last_cand),
            ) {
                if mul_commuted {
                    lemma_mul_is_commutative(dl, q);
                }
                lemma_coord_snoc(pre, dl, q, r);
                assert(eval_node(ref_spec, orig, &inp, coords, locals, &mul_side) == Value::Int(
                    q * dl,
                ));
                assert(eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) == Value::Int(
                    q * dl + r,
                ));
            }
        };
    }
    Some(repls)
}

fn try_decode_leading_stride(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
    mul_side: ValueId,
    rest_cand: ValueId,
    add_commuted: bool,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        (old(nodes)@.len() as int) + (hi - lo) <= u32::MAX,
        before(idx_e, old(nodes)@.len() as int),
        before(mul_side, idx_e.node as int),
        before(rest_cand, idx_e.node as int),
        lo + 2 <= hi <= slot_sh@.len(),
        slice_extents_positive(ref_spec.domain.dims@, slot_sh@, lo as int, hi as int),
        old(nodes)@[idx_e.node as int] == if !add_commuted {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: mul_side, rhs: rest_cand }
        } else {
            Expr::Binary { binary_op: BinaryOp::Add, lhs: rest_cand, rhs: mul_side }
        },
    ensures
        graph_ordered(final(nodes)@),
        old(nodes)@.len() <= final(nodes)@.len() <= old(nodes)@.len() + (hi - lo),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == hi - lo
            &&& forall|a: int|
                0 <= a < repls.len() ==> before(#[trigger] repls[a], final(nodes)@.len() as int)
            &&& decoded_coords_sound_slice(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                lo as int,
                hi as int,
                idx_e,
                repls,
            )
        },
    decreases hi - lo, 0nat,
{
    let ghost orig = nodes@;
    let op = nodes[mul_side.node as usize];
    assert(operands_before(op, mul_side.node as int));
    let Expr::Binary { binary_op: BinaryOp::Mul, lhs: m0, rhs: m1 } = op else {
        return None;
    };
    let (first_e, stride_e, mul_commuted) = if expr_in_extent(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        m0,
        &slot_sh[lo],
    ) && expr_matches_shape_prod_env(ref_spec, nodes, m1, slot_sh, lo + 1, hi) {
        (m0, m1, false)
    } else if expr_in_extent(ref_spec, nodes, out_shape, local_doms, m1, &slot_sh[lo])
        && expr_matches_shape_prod_env(ref_spec, nodes, m0, slot_sh, lo + 1, hi) {
        (m1, m0, true)
    } else {
        return None;
    };
    let tail_repls = decode_read_coords_slice(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        slot_sh,
        lo + 1,
        hi,
        rest_cand,
    )?;
    let repls = prepend_coord(first_e, tail_repls);
    proof {
        reveal(decoded_coords_sound_slice);
        assert forall|a: int| 0 <= a < repls@.len() implies before(
            #[trigger] repls@[a],
            nodes@.len() as int,
        ) by {
            if a > 0 {
                assert(repls@[a] == tail_repls@[a - 1]);
            }
        };
        assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
            input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
            let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
            match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                Value::Int(idx) => {
                    &&& 0 <= idx < size(sh) as int
                    &&& inside(sh, coord(sh, idx))
                    &&& forall|a: int|
                        0 <= a < repls@.len() ==> eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls@[a],
                        ) == Value::Int(coord(sh, idx)[a])
                },
                _ => false,
            }
        } by {
            let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
            let suf = shape(slot_sh@.subrange((lo + 1) as int, hi as int), inp.dims);
            let d0 = extent(slot_sh@[lo as int], inp.dims);
            assert(sh =~= seq![d0].add(suf));
            assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                let b = ref_spec.domain.dims@[d as int];
                b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d) % (
                b.multiple_of as int) == 0
            } by {
                assert(dim_assignment_ok(ref_spec, &inp, d as int));
            };
            assert forall|k: int| 0 <= k < suf.len() implies #[trigger] suf[k] > 0 by {
                assert(suf[k] == extent(slot_sh@[(lo + 1) as int + k], inp.dims));
            };
            let ibufs = |b: u32|
                decode_ideal_tensor(ref_spec.domain.buffers@[b as int].dtype, (inp.tensors)(b));
            lemma_eval_ideal_matches_bits(ref_spec, orig, &inp, ibufs, coords, locals, stride_e);
            lemma_eval_node_prefix(ref_spec, orig, nodes@, &inp, coords, locals, first_e);
            if let (Value::Int(i0), Value::Int(rest)) = (
                eval_node(ref_spec, orig, &inp, coords, locals, &first_e),
                eval_node(ref_spec, orig, &inp, coords, locals, &rest_cand),
            ) {
                if mul_commuted {
                    lemma_mul_is_commutative(size(suf) as int, i0);
                }
                lemma_coord_cons(d0, suf, i0, rest);
                assert(eval_node(ref_spec, orig, &inp, coords, locals, &mul_side) == Value::Int(
                    i0 * (size(suf) as int),
                ));
                assert(eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) == Value::Int(
                    i0 * (size(suf) as int) + rest,
                ));
                assert forall|a: int| 0 <= a < repls@.len() implies eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords,
                    locals,
                    #[trigger] &repls@[a],
                ) == Value::Int(coord(sh, i0 * (size(suf) as int) + rest)[a]) by {
                    if a > 0 {
                        assert(repls@[a] == tail_repls@[a - 1]);
                    }
                };
            }
        };
    }
    Some(repls)
}

fn decode_read_coords_slice(
    ref_spec: &OpSpec,
    nodes: &mut Vec<Expr>,
    out_shape: &Vec<Extent>,
    local_doms: &Vec<IntDomain>,
    slot_sh: &Vec<Extent>,
    lo: usize,
    hi: usize,
    idx_e: ValueId,
) -> (res: Option<Vec<ValueId>>)
    requires
        well_formed(ref_spec),
        ref_spec.domain.dims@.len() <= u32::MAX,
        graph_ordered(old(nodes)@),
        (old(nodes)@.len() as int) + (hi - lo) <= u32::MAX,
        before(idx_e, old(nodes)@.len() as int),
        lo < hi <= slot_sh@.len(),
        slice_extents_positive(ref_spec.domain.dims@, slot_sh@, lo as int, hi as int),
    ensures
        graph_ordered(final(nodes)@),
        old(nodes)@.len() <= final(nodes)@.len() <= old(nodes)@.len() + (hi - lo),
        forall|i: int| 0 <= i < old(nodes)@.len() ==> final(nodes)@[i] == old(nodes)@[i],
        res is None ==> final(nodes)@ == old(nodes)@,
        res is Some ==> {
            let repls = res->Some_0@;
            &&& repls.len() == hi - lo
            &&& forall|a: int|
                0 <= a < repls.len() ==> before(#[trigger] repls[a], final(nodes)@.len() as int)
            &&& decoded_coords_sound_slice(
                ref_spec,
                old(nodes)@,
                final(nodes)@,
                out_shape@,
                local_doms@,
                slot_sh@,
                lo as int,
                hi as int,
                idx_e,
                repls,
            )
        },
    decreases hi - lo, 1nat,
{
    let ghost orig = nodes@;
    if hi - lo == 1 {
        if expr_in_extent(ref_spec, nodes, out_shape, local_doms, idx_e, &slot_sh[lo]) {
            let mut v = Vec::with_capacity(1);
            v.push(idx_e);
            proof {
                reveal(decoded_coords_sound_slice);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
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
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
                    assert(sh.len() == 1 && sh[0] == extent(slot_sh@[lo as int], inp.dims));
                    if let Value::Int(idx) = eval_node(
                        ref_spec,
                        orig,
                        &inp,
                        coords,
                        locals,
                        &idx_e,
                    ) {
                        lemma_coord_rank1(sh, idx);
                    }
                };
            }
            return Some(v);
        }
        return None;
    }
    let op = nodes[idx_e.node as usize];
    assert(operands_before(op, idx_e.node as int));
    if let Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs } = op {
        if let Some(r) = try_decode_horner_right(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo,
            hi,
            idx_e,
            lhs,
            rhs,
            false,
        ) {
            return Some(r);
        }
        if let Some(r) = try_decode_horner_right(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo,
            hi,
            idx_e,
            rhs,
            lhs,
            true,
        ) {
            return Some(r);
        }
        if let Some(r) = try_decode_leading_stride(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo,
            hi,
            idx_e,
            lhs,
            rhs,
            false,
        ) {
            return Some(r);
        }
        if let Some(r) = try_decode_leading_stride(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo,
            hi,
            idx_e,
            rhs,
            lhs,
            true,
        ) {
            return Some(r);
        }
    }
    if matches!(slot_sh[hi - 1], Extent::Const { val: 1 }) {
        if let Some(mut repls) = decode_read_coords_slice(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo,
            hi - 1,
            idx_e,
        ) {
            let ghost mid = nodes@;
            let zero_id = ValueId { node: nodes.len() as u32, output: 0 };
            nodes.push(Expr::IntLit { int_val: 0 });
            repls.push(zero_id);
            proof {
                reveal(decoded_coords_sound_slice);
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
                    match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                        Value::Int(idx) => {
                            &&& 0 <= idx < size(sh) as int
                            &&& inside(sh, coord(sh, idx))
                            &&& forall|a: int|
                                0 <= a < repls@.len() ==> eval_node(
                                    ref_spec,
                                    nodes@,
                                    &inp,
                                    coords,
                                    locals,
                                    #[trigger] &repls@[a],
                                ) == Value::Int(coord(sh, idx)[a])
                        },
                        _ => false,
                    }
                } by {
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
                    let pre = shape(slot_sh@.subrange(lo as int, (hi - 1) as int), inp.dims);
                    assert(sh =~= pre.push(1int));
                    assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                        let b = ref_spec.domain.dims@[d as int];
                        b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d)
                            % (b.multiple_of as int) == 0
                    } by {
                        assert(dim_assignment_ok(ref_spec, &inp, d as int));
                    };
                    assert forall|k: int| 0 <= k < pre.len() implies #[trigger] pre[k] > 0 by {
                        assert(pre[k] == extent(slot_sh@[lo as int + k], inp.dims));
                    };
                    if let Value::Int(idx) = eval_node(
                        ref_spec,
                        orig,
                        &inp,
                        coords,
                        locals,
                        &idx_e,
                    ) {
                        assert(idx * 1 + 0 == idx);
                        lemma_coord_snoc(pre, 1int, idx, 0);
                        assert forall|a: int| 0 <= a < repls@.len() implies eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls@[a],
                        ) == Value::Int(coord(sh, idx)[a]) by {
                            if a < pre.len() {
                                lemma_eval_node_prefix(
                                    ref_spec,
                                    mid,
                                    nodes@,
                                    &inp,
                                    coords,
                                    locals,
                                    repls@[a],
                                );
                            }
                        };
                    }
                };
            }
            return Some(repls);
        }
    }
    if matches!(slot_sh[lo], Extent::Const { val: 1 }) {
        if let Some(tail_repls) = decode_read_coords_slice(
            ref_spec,
            nodes,
            out_shape,
            local_doms,
            slot_sh,
            lo + 1,
            hi,
            idx_e,
        ) {
            let ghost mid = nodes@;
            let zero_id = ValueId { node: nodes.len() as u32, output: 0 };
            nodes.push(Expr::IntLit { int_val: 0 });
            let repls = prepend_coord(zero_id, tail_repls);
            proof {
                reveal(decoded_coords_sound_slice);
                assert forall|a: int| 0 <= a < repls@.len() implies before(
                    #[trigger] repls@[a],
                    nodes@.len() as int,
                ) by {
                    if a > 0 {
                        assert(repls@[a] == tail_repls@[a - 1]);
                    }
                };
                assert forall|inp: InputState, coords: Seq<int>, locals: Seq<Value>|
                    input_valid(ref_spec, &inp) && inside(shape(out_shape@, inp.dims), coords)
                        && local_domains_hold(ref_spec, &inp, local_doms@, locals) implies {
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
                    match eval_node(ref_spec, orig, &inp, coords, locals, &idx_e) {
                        Value::Int(idx) => {
                            &&& 0 <= idx < size(sh) as int
                            &&& inside(sh, coord(sh, idx))
                            &&& forall|a: int|
                                0 <= a < repls@.len() ==> eval_node(
                                    ref_spec,
                                    nodes@,
                                    &inp,
                                    coords,
                                    locals,
                                    #[trigger] &repls@[a],
                                ) == Value::Int(coord(sh, idx)[a])
                        },
                        _ => false,
                    }
                } by {
                    let sh = shape(slot_sh@.subrange(lo as int, hi as int), inp.dims);
                    let suf = shape(slot_sh@.subrange((lo + 1) as int, hi as int), inp.dims);
                    assert(sh =~= seq![1int].add(suf));
                    assert forall|d: u32| (d as int) < ref_spec.domain.dims@.len() implies {
                        let b = ref_spec.domain.dims@[d as int];
                        b.min as int <= #[trigger] (inp.dims)(d) <= b.max as int && (inp.dims)(d)
                            % (b.multiple_of as int) == 0
                    } by {
                        assert(dim_assignment_ok(ref_spec, &inp, d as int));
                    };
                    assert forall|k: int| 0 <= k < suf.len() implies #[trigger] suf[k] > 0 by {
                        assert(suf[k] == extent(slot_sh@[(lo + 1) as int + k], inp.dims));
                    };
                    if let Value::Int(idx) = eval_node(
                        ref_spec,
                        orig,
                        &inp,
                        coords,
                        locals,
                        &idx_e,
                    ) {
                        assert(0 * (size(suf) as int) + idx == idx);
                        lemma_coord_cons(1int, suf, 0, idx);
                        assert forall|a: int| 0 <= a < repls@.len() implies eval_node(
                            ref_spec,
                            nodes@,
                            &inp,
                            coords,
                            locals,
                            #[trigger] &repls@[a],
                        ) == Value::Int(coord(sh, idx)[a]) by {
                            if a > 0 {
                                assert(repls@[a] == tail_repls@[a - 1]);
                                lemma_eval_node_prefix(
                                    ref_spec,
                                    mid,
                                    nodes@,
                                    &inp,
                                    coords,
                                    locals,
                                    tail_repls@[a - 1],
                                );
                            }
                        };
                    }
                };
            }
            return Some(repls);
        }
    }
    None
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
    if slot_sh.is_empty() || (nodes.len() as u128) + (slot_sh.len() as u128) > u32::MAX as u128 {
        return None;
    }
    if !check_shape_positive_dims(&ref_spec.domain.dims, slot_sh) {
        return None;
    }
    proof {
        assert forall|k: int, dim_env: spec_fn(u32) -> int|
            0 <= k < slot_sh@.len() && dim_env_valid(
                ref_spec.domain.dims@,
                dim_env,
            ) implies #[trigger] extent(slot_sh@[k], dim_env) > 0 by {
            let s = shape(slot_sh@, dim_env);
            assert(positive(s));
            assert(s[k] == extent(slot_sh@[k], dim_env));
        };
    }
    let res = decode_read_coords_slice(
        ref_spec,
        nodes,
        out_shape,
        local_doms,
        slot_sh,
        0,
        slot_sh.len(),
        idx_e,
    );
    if res.is_some() {
        proof {
            reveal(decoded_coords_sound);
            reveal(decoded_coords_sound_slice);
            assert(slot_sh@.subrange(0, slot_sh@.len() as int) =~= slot_sh@);
        }
    }
    res
}

} // verus!
