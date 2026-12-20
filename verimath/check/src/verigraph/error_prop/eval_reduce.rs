//! Abstract evaluators for reduction and let expressions.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::eval_node::*;
use super::lemmas::*;
use super::spec::*;
use super::sum_concrete::*;
use super::sum_ideal::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) fn eval_abs_reduce(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Reduce {
            kind,
            lo,
            hi,
            body,
        }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        final(local_doms)@ == old(local_doms)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_sound(
                    res->Some_0,
                    eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cinp.dims,
                        cinp.scalar_bits,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
        res is Some ==> forall|
            inp: InputState,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            li: Seq<Value>,
        |
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cdims = call_ideal_dims(graph, &inp, ci as int);
                let csc = call_ideal_scalars(graph, &inp, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_ideal_sound(
                    res->Some_0,
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
    decreases e.node, 0nat,
{
    if !matches!(kind, ReduceKind::Sum) {
        return None;
    }
    let Some(AbsVal::Int(lo_b)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        lo,
    ) else {
        return None;
    };
    let Some(AbsVal::Int(hi_b)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        hi,
    ) else {
        return None;
    };
    let k_min_i = hi_b.lo.checked_sub(lo_b.hi)?;
    let k_max_i = hi_b.hi.checked_sub(lo_b.lo)?;
    if k_min_i < 1 || k_max_i < k_min_i || k_max_i > i64::MAX as i128 {
        return None;
    }
    let idx_hi = hi_b.hi.checked_sub(1)?;
    if lo_b.lo > idx_hi {
        return None;
    }
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let rdom = if call.spec.domain.dims.len() <= u32::MAX as usize {
        infer_reduce_bound_env(&call.spec, &call.spec.math.nodes, lo, hi)
    } else {
        IntDomain::Unknown
    };
    let ghost rdom_g = rdom;
    let ghost orig = abs_locals@;
    let ghost orig_doms = local_doms@;
    abs_locals.push(AbsVal::Int(AbsInt { lo: lo_b.lo, hi: idx_hi }));
    local_doms.push(rdom);
    let b_opt = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        body,
    );
    let _ = abs_locals.pop();
    let _ = local_doms.pop();
    assert(abs_locals@ =~= orig);
    assert(local_doms@ =~= orig_doms);
    let Some(AbsVal::Real(abs_b)) = b_opt else {
        return None;
    };
    let out = abs_real_sum_repeat(abs_b, k_min_i as u64, k_max_i as u64)?;
    proof {
        assert forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(orig, lc, li)
                && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                orig_doms,
                li,
            ) implies {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_sound(
                AbsVal::Real(out),
                eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cinp.dims,
                    cinp.scalar_bits,
                    cbufs,
                    coords,
                    li,
                    &e,
                ),
            )
        } by {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            let vl = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &lo);
            let vh = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &hi);
            let vl_i = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                cbufs,
                coords,
                li,
                &lo,
            );
            let vh_i = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                cbufs,
                coords,
                li,
                &hi,
            );
            assert(vl == vl_i && vh == vh_i);
            if let (Value::Int(l), Value::Int(h)) = (vl, vh) {
                assert forall|d: u32| (d as int) < call.spec.domain.dims@.len() implies {
                    let bd = call.spec.domain.dims@[d as int];
                    bd.min as int <= #[trigger] (cinp.dims)(d) <= bd.max as int && (cinp.dims)(d)
                        % (bd.multiple_of as int) == 0
                } by {
                    let di = d as int;
                    assert(di as u32 == d);
                };
                assert forall|k: int| l <= k < h implies abs_real_sound(
                    abs_b,
                    eval_node(
                        &call.spec,
                        call.spec.math.nodes@,
                        &cinp,
                        coords,
                        seq![Value::Int(k)] + lc,
                        &body,
                    ),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cinp.dims,
                        cinp.scalar_bits,
                        cbufs,
                        coords,
                        seq![Value::Int(k)] + li,
                        &body,
                    ),
                ) by {
                    lemma_push_abs_local(
                        orig,
                        lc,
                        li,
                        AbsVal::Int(AbsInt { lo: lo_b.lo, hi: idx_hi }),
                        Value::Int(k),
                        Value::Int(k),
                    );
                    assert(int_domain_holds_env(cinp.dims, rdom_g, Value::Int(k)));
                    let ext_doms = orig_doms.push(rdom_g);
                    let ext_li = seq![Value::Int(k)] + li;
                    assert(local_domains_hold_env(cinp.dims, ext_doms, ext_li)) by {
                        assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds_env(
                            cinp.dims,
                            #[trigger] ext_doms[ext_doms.len() - 1 - d],
                            ext_li[d],
                        ) by {
                            if d > 0 {
                                assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len()
                                    - 1 - (d - 1)]);
                                assert(ext_li[d] == li[d - 1]);
                            }
                        };
                    };
                };
                let fc = eval_node(
                    &call.spec,
                    call.spec.math.nodes@,
                    &cinp,
                    coords,
                    seq![Value::Int(l)] + lc,
                    &body,
                );
                let fi = eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cinp.dims,
                    cinp.scalar_bits,
                    cbufs,
                    coords,
                    seq![Value::Int(l)] + li,
                    &body,
                );
                lemma_abs_val_valid(AbsVal::Real(abs_b), fc, fi);
                assert(abs_sum_scaled(abs_b, 1, fc, fi)) by {
                    let qfi = Quantity::read(fi)->Some_0;
                    lemma_cut_in_range_iff(qfi.mag, 0real, real_dy(abs_b.env.mag_hi));
                };
                if l + 1 < h {
                    lemma_eval_steps_abs_sum(
                        &call.spec,
                        &cinp,
                        cbufs,
                        coords,
                        lc,
                        li,
                        body,
                        l + 1,
                        h,
                        1,
                        fc,
                        fi,
                        abs_b,
                    );
                }
            }
        };
        assert forall|inp: InputState, ideal_mem: IdealMem, coords: Seq<int>, li: Seq<Value>|
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(orig, li)
                && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                orig_doms,
                li,
            ) implies {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_ideal_sound(
                AbsVal::Real(out),
                eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cdims,
                    csc,
                    cbufs,
                    coords,
                    li,
                    &e,
                ),
            )
        } by {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            let vl = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cdims,
                csc,
                cbufs,
                coords,
                li,
                &lo,
            );
            let vh = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cdims,
                csc,
                cbufs,
                coords,
                li,
                &hi,
            );
            if let (Value::Int(l), Value::Int(h)) = (vl, vh) {
                assert forall|d: u32| (d as int) < call.spec.domain.dims@.len() implies {
                    let bd = call.spec.domain.dims@[d as int];
                    bd.min as int <= #[trigger] cdims(d) <= bd.max as int && cdims(d) % (
                    bd.multiple_of as int) == 0
                } by {
                    let di = d as int;
                    assert(di as u32 == d);
                };
                assert forall|k: int| l <= k < h implies abs_val_ideal_sound(
                    AbsVal::Real(abs_b),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        seq![Value::Int(k)] + li,
                        &body,
                    ),
                ) by {
                    lemma_push_abs_local_ideal(
                        orig,
                        li,
                        AbsVal::Int(AbsInt { lo: lo_b.lo, hi: idx_hi }),
                        Value::Int(k),
                    );
                    assert(int_domain_holds_env(cdims, rdom_g, Value::Int(k)));
                    let ext_doms = orig_doms.push(rdom_g);
                    let ext_li = seq![Value::Int(k)] + li;
                    assert(local_domains_hold_env(cdims, ext_doms, ext_li)) by {
                        assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds_env(
                            cdims,
                            #[trigger] ext_doms[ext_doms.len() - 1 - d],
                            ext_li[d],
                        ) by {
                            if d > 0 {
                                assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len()
                                    - 1 - (d - 1)]);
                                assert(ext_li[d] == li[d - 1]);
                            }
                        };
                    };
                };
                let fi = eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cdims,
                    csc,
                    cbufs,
                    coords,
                    seq![Value::Int(l)] + li,
                    &body,
                );
                let fc = lemma_extract_abs_real_witness(abs_b, fi);
                lemma_abs_val_valid(AbsVal::Real(abs_b), fc, fi);
                assert(abs_sum_scaled(abs_b, 1, fc, fi)) by {
                    let qfi = Quantity::read(fi)->Some_0;
                    lemma_cut_in_range_iff(qfi.mag, 0real, real_dy(abs_b.env.mag_hi));
                };
                if l + 1 < h {
                    lemma_eval_steps_abs_sum_ideal(
                        &call.spec,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        body,
                        l + 1,
                        h,
                        1,
                        fc,
                        fi,
                        abs_b,
                    );
                    let res_i = eval_steps_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        Some(ReduceKind::Sum),
                        body,
                        l + 1,
                        h,
                        fi,
                    );
                    let res_c = choose|rc: Value| #[trigger]
                        abs_sum_scaled(abs_b, h - l, rc, res_i);
                    lemma_witness_abs_real_ideal(out, res_c, res_i);
                } else {
                    lemma_witness_abs_real_ideal(out, fc, fi);
                }
            }
        };
    }
    Some(AbsVal::Real(out))
}

pub(super) fn eval_abs_let(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        final(local_doms)@ == old(local_doms)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_sound(
                    res->Some_0,
                    eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cinp.dims,
                        cinp.scalar_bits,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
        res is Some ==> forall|
            inp: InputState,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            li: Seq<Value>,
        |
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) ==> {
                let call = &graph.calls@[ci as int];
                let cdims = call_ideal_dims(graph, &inp, ci as int);
                let csc = call_ideal_scalars(graph, &inp, ci as int);
                let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
                abs_val_ideal_sound(
                    res->Some_0,
                    eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        coords,
                        li,
                        &e,
                    ),
                )
            },
    decreases e.node, 0nat,
{
    let call = &graph.calls[ci];
    let vv = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        value,
    )?;
    let ghost orig = abs_locals@;
    let ghost orig_doms = local_doms@;
    abs_locals.push(vv);
    local_doms.push(IntDomain::Unknown);
    let bv = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        body,
    );
    let _ = abs_locals.pop();
    let _ = local_doms.pop();
    assert(abs_locals@ =~= orig);
    assert(local_doms@ =~= orig_doms);
    let Some(res_v) = bv else {
        return None;
    };
    proof {
        assert forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && inside(shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)), coords)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(orig, lc, li)
                && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                orig_doms,
                li,
            ) implies {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_sound(
                res_v,
                eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &e),
                eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cinp.dims,
                    cinp.scalar_bits,
                    cbufs,
                    coords,
                    li,
                    &e,
                ),
            )
        } by {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            let vc = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &value);
            let vi = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                cbufs,
                coords,
                li,
                &value,
            );
            lemma_abs_val_valid(vv, vc, vi);
            lemma_push_abs_local(orig, lc, li, vv, vc, vi);
            let ext_doms = orig_doms.push(IntDomain::Unknown);
            let ext_li = seq![vi] + li;
            assert(local_domains_hold_env(cinp.dims, ext_doms, ext_li)) by {
                assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds_env(
                    cinp.dims,
                    #[trigger] ext_doms[ext_doms.len() - 1 - d],
                    ext_li[d],
                ) by {
                    if d > 0 {
                        assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1 - (
                        d - 1)]);
                        assert(ext_li[d] == li[d - 1]);
                    }
                };
            };
        };
        assert forall|inp: InputState, ideal_mem: IdealMem, coords: Seq<int>, li: Seq<Value>|
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) && inside(
                shape(out_shape@, call_ideal_dims(graph, &inp, ci as int)),
                coords,
            ) && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(orig, li)
                && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                orig_doms,
                li,
            ) implies {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_ideal_sound(
                res_v,
                eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cdims,
                    csc,
                    cbufs,
                    coords,
                    li,
                    &e,
                ),
            )
        } by {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            let vi = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cdims,
                csc,
                cbufs,
                coords,
                li,
                &value,
            );
            lemma_abs_val_ideal_valid(vv, vi);
            lemma_push_abs_local_ideal(orig, li, vv, vi);
            let ext_doms = orig_doms.push(IntDomain::Unknown);
            let ext_li = seq![vi] + li;
            assert(local_domains_hold_env(cdims, ext_doms, ext_li)) by {
                assert forall|d: int| 0 <= d < ext_doms.len() implies int_domain_holds_env(
                    cdims,
                    #[trigger] ext_doms[ext_doms.len() - 1 - d],
                    ext_li[d],
                ) by {
                    if d > 0 {
                        assert(ext_doms[ext_doms.len() - 1 - d] == orig_doms[orig_doms.len() - 1 - (
                        d - 1)]);
                        assert(ext_li[d] == li[d - 1]);
                    }
                };
            };
        };
    }
    Some(res_v)
}

} // verus!
