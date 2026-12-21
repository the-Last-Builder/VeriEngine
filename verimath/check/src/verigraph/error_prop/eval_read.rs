//! Abstract evaluator for tensor buffer reads.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::bounds::*;
use super::eval_node::*;
use super::lemmas::*;
use super::spec::*;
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

pub(super) fn eval_abs_read(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    out_shape: &Vec<Extent>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    local_doms: &mut Vec<IntDomain>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        old(abs_locals)@.len() == old(local_doms)@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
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
    assert(call_well_formed(ref_spec, graph, ci as int));
    let b = buf as usize;
    if b >= call.spec.domain.buffers.len()
        || !matches!(call.spec.effects.access[b], Access::In | Access::InOut) {
        return None;
    }
    let Some(AbsVal::Int(idx_b)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        out_shape,
        coord_bounds,
        abs_locals,
        local_doms,
        index,
    ) else {
        return None;
    };
    let sym_in_bounds = call.spec.domain.dims.len() <= u32::MAX as usize
        && !call.spec.domain.buffers[b].shape.is_empty() && check_index_in_shape(
        &call.spec,
        &call.spec.math.nodes,
        out_shape,
        local_doms,
        &call.spec.domain.buffers[b].shape,
        index,
    );
    if !sym_in_bounds {
        let sz_min = eval_shape_size_min(
            &call.spec.domain.dims,
            &call.spec.domain.buffers[b].shape,
        )?;
        if idx_b.lo < 0 || (idx_b.hi as u128) >= sz_min {
            return None;
        }
    } else if !check_shape_positive_dims(
        &call.spec.domain.dims,
        &call.spec.domain.buffers[b].shape,
    ) {
        return None;
    }
    let sid = call.binding.buffers[b] as usize;
    let Some(tr) = tracks[sid] else {
        return None;
    };
    let raw_conc_mag = dy_range_abs_max(tr.conc_lo, tr.conc_hi)?;
    let ideal_mag = dy_range_abs_max(tr.env.ideal_lo, tr.env.ideal_hi)?;
    let conc_mag_hi = dy_max(raw_conc_mag, ideal_mag);
    let ar = AbsReal { env: tr.env, conc_mag_hi, exact_zero_err: tr.exact_zero_err };
    let result = if is_integer_storage(call.spec.domain.buffers[b].dtype) {
        AbsVal::Int(AbsInt { lo: tr.conc_lo.m, hi: tr.conc_hi.m })
    } else {
        AbsVal::Real(ar)
    };
    proof {
        lemma_abs_max_ge_bounds(tr.conc_lo, tr.conc_hi, raw_conc_mag);
        lemma_abs_max_ge_bounds(tr.env.ideal_lo, tr.env.ideal_hi, ideal_mag);
        lemma_dy_le_real(raw_conc_mag, conc_mag_hi);
        lemma_dy_le_real(ideal_mag, conc_mag_hi);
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
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) && local_domains_hold_env(
                call_ideal_dims(graph, &inp, ci as int),
                old(local_doms)@,
                li,
            ) implies {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_sound(
                result,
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
            reveal(tracks_sound_at);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &mem,
                &ideal_mem,
                sid as int,
                tracks@[sid as int],
            ));
            lemma_shape_equiv_under(
                call.spec.domain.buffers@[b as int].shape@,
                call.binding.dims@,
                graph.slots@[sid as int].shape@,
                inp.dims,
                cinp.dims,
            );
            let sh = shape(call.spec.domain.buffers@[b as int].shape@, cinp.dims);
            let iv = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &index);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            let iv_i = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                cbufs,
                coords,
                li,
                &index,
            );
            assert(iv == iv_i);
            if sym_in_bounds {
                assert forall|d: u32| (d as int) < call.spec.domain.dims@.len() implies {
                    let bd = call.spec.domain.dims@[d as int];
                    bd.min as int <= #[trigger] (cinp.dims)(d) <= bd.max as int && (cinp.dims)(d)
                        % (bd.multiple_of as int) == 0
                } by {
                    let di = d as int;
                    assert(di as u32 == d);
                };
            }
            if let Value::Int(idx) = iv {
                lemma_coord_inside(sh, idx);
                let p = coord(sh, idx);
                let dtype = call.spec.domain.buffers@[b as int].dtype;
                let x = dtype.decode(((mem.tensors)(sid as u32).at)(p));
                cut_proofs::lemma_point(x);
                cut_proofs::lemma_point(abs(x));
                lemma_abs_point(x);
                limits_proofs::lemma_point_order(abs(x), abs(x));
                cut_proofs::lemma_point(real_dy(conc_mag_hi));
                limits_proofs::lemma_point_order(abs(x), real_dy(conc_mag_hi));
            }
        };
        assert forall|inp: InputState, ideal_mem: IdealMem, coords: Seq<int>, li: Seq<Value>|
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
            ) implies {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_ideal_sound(
                result,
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
            reveal(ideal_tracks_sound_at);
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            assert(ideal_slot_sound_one(
                ref_spec,
                graph,
                &inp,
                &ideal_mem,
                sid as int,
                tracks@[sid as int],
            ));
            lemma_shape_equiv_under(
                call.spec.domain.buffers@[b as int].shape@,
                call.binding.dims@,
                graph.slots@[sid as int].shape@,
                inp.dims,
                cdims,
            );
            let sh = shape(call.spec.domain.buffers@[b as int].shape@, cdims);
            let iv_idx = eval_node_ideal(
                &call.spec,
                call.spec.math.nodes@,
                cdims,
                csc,
                cbufs,
                coords,
                li,
                &index,
            );
            if sym_in_bounds {
                assert forall|d: u32| (d as int) < call.spec.domain.dims@.len() implies {
                    let bd = call.spec.domain.dims@[d as int];
                    bd.min as int <= #[trigger] cdims(d) <= bd.max as int && cdims(d) % (
                    bd.multiple_of as int) == 0
                } by {
                    let di = d as int;
                    assert(di as u32 == d);
                };
            }
            if let Value::Int(idx) = iv_idx {
                lemma_coord_inside(sh, idx);
                let p = coord(sh, idx);
                let val_i = ((ideal_mem.tensors)(sid as u32).at)(p);
                if !call.spec.domain.buffers@[b as int].dtype.integer() {
                    lemma_ideal_slot_abs_witness(tr, ideal_mag, conc_mag_hi, val_i);
                }
            }
        };
    }
    Some(result)
}

} // verus!
