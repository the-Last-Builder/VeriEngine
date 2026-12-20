//! Initial slot tracking, call input checks, and single-output abstract evaluation.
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

fn init_one_slot_track(ref_spec: &OpSpec, graph: &GraphSpec, sid: usize) -> (res: Result<
    Option<SlotTrack>,
    GraphInconclusive,
>)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        sid < graph.slots@.len(),
    ensures
        res is Ok ==> forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &init_graph_mem(ref_spec, graph, &inp),
                &init_ideal_mem(ref_spec, graph, &inp),
                sid as int,
                res->Ok_0,
            ) && ideal_slot_sound_one(
                ref_spec,
                graph,
                &inp,
                &init_ideal_mem(ref_spec, graph, &inp),
                sid as int,
                res->Ok_0,
            ),
{
    let sl = &graph.slots[sid];
    assert(slot_well_formed(ref_spec, graph, sid as int));
    match sl.kind {
        SlotKind::ExternalIn { ref_buf } | SlotKind::State { ref_buf } => {
            if !is_acc_float_storage(sl.dtype) {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::UnsupportedStorage,
                    },
                );
            }
            let b = &ref_spec.domain.buffers[ref_buf as usize];
            let (lo, hi) = if let Some(r) = b.value_range {
                (r.lo, r.hi)
            } else {
                let mf = match sl.dtype {
                    Storage::F32 => CoreDy { m: 16777215, e: 104 },
                    Storage::Bf16 => CoreDy { m: 255, e: 120 },
                    _ => CoreDy { m: 2047, e: 5 },
                };
                (CoreDy { m: -mf.m, e: mf.e }, mf)
            };
            let Some(mag) = dy_range_abs_max(lo, hi) else {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::ArithmeticOverflow,
                    },
                );
            };
            let z = core_dy_zero();
            let env = make_flat_env(lo, hi, mag, z);
            let tr = SlotTrack {
                env,
                conc_lo: lo,
                conc_hi: hi,
                exact_zero_err: true,
                exact_bits_unperturbed: false,
                exact_bits_dtype: sl.dtype,
            };
            proof {
                lemma_dy_zero_real();
                lemma_abs_max_ge_bounds(lo, hi, mag);
                assert forall|inp: InputState|
                    input_valid(ref_spec, &inp) implies slot_track_sound_one(
                    ref_spec,
                    graph,
                    &inp,
                    &init_graph_mem(ref_spec, graph, &inp),
                    &init_ideal_mem(ref_spec, graph, &inp),
                    sid as int,
                    Some(tr),
                ) && ideal_slot_sound_one(
                    ref_spec,
                    graph,
                    &inp,
                    &init_ideal_mem(ref_spec, graph, &inp),
                    sid as int,
                    Some(tr),
                ) by {
                    assert(buffer_input_ok(ref_spec, &inp, ref_buf as int));
                    lemma_shape_eq(
                        sl.shape@,
                        ref_spec.domain.buffers@[ref_buf as int].shape@,
                        inp.dims,
                    );
                    let sh = slot_shape(ref_spec, graph, &inp, sid as int);
                    let tc = (init_graph_mem(ref_spec, graph, &inp).tensors)(sid as u32);
                    assert forall|p: Shape| inside(sh, p) implies {
                        let bits = (tc.at)(p);
                        let x = sl.dtype.decode(bits);
                        &&& sl.dtype.finite(bits)
                        &&& real_dy(lo) <= x <= real_dy(hi)
                        &&& Quantity::read(Value::Real(exact(x))) is Some
                        &&& Quantity::read(Value::Real(exact(x)))->Some_0.valid()
                        &&& cut_env_sound(env, Cut::point(x), Cut::point(x), Cut::point(abs(x)))
                        &&& Quantity::read(Value::Real(exact(x)))->Some_0.mag == Quantity::read(
                            Value::Real(exact(x)),
                        )->Some_0.x.abs()
                    } by {
                        let bits = (tc.at)(p);
                        let x = sl.dtype.decode(bits);
                        if b.value_range is None {
                            lemma_float_finite_bounded(sl.dtype, bits);
                            lemma_neg_dy_real(acc_float_max_finite_dy(sl.dtype), lo);
                        }
                        lemma_exact_point_abs_real_sound(x, lo, hi, mag, env);
                    };
                };
            }
            Ok(Some(tr))
        },
        SlotKind::ExternalOut { .. } | SlotKind::Intermediate => Ok(None),
    }
}

pub(super) fn init_slot_tracks(ref_spec: &OpSpec, graph: &GraphSpec) -> (res: Result<
    Vec<Option<SlotTrack>>,
    GraphInconclusive,
>)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
    ensures
        res is Ok ==> step_invariant_at(ref_spec, graph, 0, res->Ok_0@),
{
    let mut tracks: Vec<Option<SlotTrack>> = Vec::with_capacity(graph.slots.len());
    let mut sid = 0;
    while sid < graph.slots.len()
        invariant
            graph_well_formed(ref_spec, graph),
            all_slots_positive(ref_spec, graph),
            sid <= graph.slots.len(),
            tracks.len() == sid,
            forall|j: int, inp: InputState|
                #![trigger input_valid(ref_spec, &inp), tracks@[j]]
                0 <= j < sid && input_valid(ref_spec, &inp) ==> slot_track_sound_one(
                    ref_spec,
                    graph,
                    &inp,
                    &init_graph_mem(ref_spec, graph, &inp),
                    &init_ideal_mem(ref_spec, graph, &inp),
                    j,
                    tracks@[j],
                ) && ideal_slot_sound_one(
                    ref_spec,
                    graph,
                    &inp,
                    &init_ideal_mem(ref_spec, graph, &inp),
                    j,
                    tracks@[j],
                ),
        decreases graph.slots.len() - sid,
    {
        let tr = init_one_slot_track(ref_spec, graph, sid)?;
        tracks.push(tr);
        sid += 1;
    }
    proof {
        reveal(tracks_sound_at);
        reveal(ideal_tracks_sound_at);
    }
    Ok(tracks)
}

pub(super) proof fn lemma_call_input_valid_step(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
    mem: &GraphMem,
    ideal_mem: &IdealMem,
    tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
        tracks_sound_at(ref_spec, graph, inp, mem, ideal_mem, tracks),
        graph.calls@[ci].spec.domain.constraints@.len() == 0,
        forall|bi: int|
            0 <= bi < graph.calls@[ci].spec.domain.buffers@.len() && readable_buffer(
                &graph.calls@[ci].spec,
                bi,
            ) ==> {
                let b = &graph.calls@[ci].spec.domain.buffers@[bi];
                let sid = graph.calls@[ci].binding.buffers@[bi] as int;
                &&& tracks[sid] is Some
                &&& b.elem_invariant is None
                &&& match b.value_range {
                    None => true,
                    Some(cr) => {
                        let tr = tracks[sid]->Some_0;
                        real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                            cr.hi,
                        )
                    },
                }
            },
    ensures
        call_inputs_ready(graph, mem, ci),
        input_valid(&graph.calls@[ci].spec, &call_input_state(ref_spec, graph, inp, mem, ci)),
{
    reveal(tracks_sound_at);
    let call = &graph.calls@[ci];
    let cinp = call_input_state(ref_spec, graph, inp, mem, ci);
    assert(call_well_formed(ref_spec, graph, ci));
    assert forall|id: int| 0 <= id < call.spec.domain.dims@.len() implies dim_assignment_ok(
        &call.spec,
        &cinp,
        id,
    ) by {
        let rd = call.binding.dims@[id];
        assert(dim_assignment_ok(ref_spec, inp, rd as int));
        lemma_dim_covers_ok(
            call.spec.domain.dims@[id],
            ref_spec.domain.dims@[rd as int],
            (inp.dims)(rd),
        );
    };
    assert forall|si: int| 0 <= si < call.spec.domain.scalars@.len() implies scalar_input_ok(
        &call.spec,
        &cinp,
        si,
    ) by {
        let rs = call.binding.scalars@[si];
        assert(scalar_input_ok(ref_spec, inp, rs as int));
    };
    assert forall|bi: int| 0 <= bi < call.spec.domain.buffers@.len() implies buffer_input_ok(
        &call.spec,
        &cinp,
        bi,
    ) by {
        let sid = call.binding.buffers@[bi];
        lemma_shape_equiv_under(
            call.spec.domain.buffers@[bi].shape@,
            call.binding.dims@,
            graph.slots@[sid as int].shape@,
            inp.dims,
            cinp.dims,
        );
        assert(buffer_shape(&call.spec, &cinp, bi) == slot_shape(ref_spec, graph, inp, sid as int));
        if readable_buffer(&call.spec, bi) {
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                inp,
                mem,
                ideal_mem,
                sid as int,
                tracks[sid as int],
            ));
        }
    };
}

pub(super) fn check_call_inputs(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
) -> (res: Result<(), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks.len() == graph.slots.len(),
    ensures
        res is Ok ==> {
            let call = &graph.calls@[ci as int];
            &&& call.spec.domain.constraints@.len() == 0
            &&& forall|j: int|
                0 <= j < call.spec.domain.buffers@.len() && readable_buffer(&call.spec, j) ==> {
                    let b = &call.spec.domain.buffers@[j];
                    let target_sid = call.binding.buffers@[j] as int;
                    &&& tracks@[target_sid] is Some
                    &&& b.elem_invariant is None
                    &&& match b.value_range {
                        None => true,
                        Some(cr) => {
                            let tr = tracks@[target_sid]->Some_0;
                            real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                                cr.hi,
                            )
                        },
                    }
                }
        },
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    if !call.spec.domain.constraints.is_empty() {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    }
    let mut bi = 0;
    while bi < call.spec.domain.buffers.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            call_well_formed(ref_spec, graph, ci as int),
            tracks.len() == graph.slots.len(),
            bi <= call.spec.domain.buffers.len(),
            forall|j: int|
                0 <= j < bi && readable_buffer(&call.spec, j) ==> {
                    let b = &call.spec.domain.buffers@[j];
                    let target_sid = call.binding.buffers@[j] as int;
                    &&& tracks@[target_sid] is Some
                    &&& b.elem_invariant is None
                    &&& match b.value_range {
                        None => true,
                        Some(cr) => {
                            let tr = tracks@[target_sid]->Some_0;
                            real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                                cr.hi,
                            )
                        },
                    }
                },
        decreases call.spec.domain.buffers.len() - bi,
    {
        if matches!(call.spec.effects.access[bi], Access::In | Access::InOut) {
            let b = &call.spec.domain.buffers[bi];
            if b.elem_invariant.is_some() {
                return Err(
                    GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr },
                );
            }
            let target_sid = call.binding.buffers[bi];
            let Some(tr) = tracks[target_sid as usize] else {
                return Err(
                    GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr },
                );
            };
            if let Some(cr) = b.value_range {
                if !dy_le(cr.lo, tr.conc_lo) || !dy_le(tr.conc_hi, cr.hi) {
                    return Err(
                        GraphInconclusive::IntermediateRangeExceeded {
                            call: ci,
                            local_buf: bi as u32,
                            slot: target_sid,
                            propagated: tr.env,
                        },
                    );
                }
                proof {
                    lemma_dy_le_real(cr.lo, tr.conc_lo);
                    lemma_dy_le_real(tr.conc_hi, cr.hi);
                }
            }
        }
        bi += 1;
    }
    Ok(())
}

pub(super) fn eval_one_call_output(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    oi: usize,
    tracks: &Vec<Option<SlotTrack>>,
) -> (res: Result<(usize, SlotTrack), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        oi < graph.calls@[ci as int].spec.math.outputs@.len(),
        tracks.len() == graph.slots.len(),
    ensures
        res is Ok ==> call_output_update_ok(
            ref_spec,
            graph,
            ci as int,
            oi as int,
            tracks@,
            res->Ok_0.0,
            res->Ok_0.1,
        ),
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let o = &call.spec.math.outputs[oi];
    assert(output_def_well_formed(&call.spec, o.target, &o.body));
    let target_bi = o.target as usize;
    let out_sid = call.binding.buffers[target_bi] as usize;
    let out_dtype = call.spec.domain.buffers[target_bi].dtype;
    let Some(cbounds) = build_coord_bounds(
        &call.spec.domain.dims,
        &call.spec.domain.buffers[target_bi].shape,
    ) else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::NonConstExtent });
    };
    let mut abs_locals: Vec<AbsVal> = Vec::new();
    let mut local_doms: Vec<IntDomain> = Vec::new();
    let Some(AbsVal::Real(abs_z)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        &call.spec.domain.buffers[target_bi].shape,
        &cbounds,
        &mut abs_locals,
        &mut local_doms,
        o.body,
    ) else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    let Some(pol) = policy_at(&call.spec, target_bi) else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    let (new_env, conc_lo, conc_hi, exact_bits_unperturbed) = match pol {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
            let Some((e, clo, chi)) = abs_real_apply_bounded(
                abs_z,
                out_dtype,
                abs_tol,
                rel_tol,
                scale,
            ) else {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::ArithmeticOverflow,
                    },
                );
            };
            (e, clo, chi, false)
        },
        TolerancePolicy::ExactBits => {
            let Some((e, clo, chi)) = abs_real_apply_exact_bits(abs_z, out_dtype) else {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::UnsupportedStorage,
                    },
                );
            };
            (e, clo, chi, abs_z.exact_zero_err)
        },
    };
    let utr = SlotTrack {
        env: new_env,
        conc_lo,
        conc_hi,
        exact_zero_err: false,
        exact_bits_unperturbed,
        exact_bits_dtype: out_dtype,
    };
    proof {
        assert forall|inp: InputState, mem: GraphMem, ideal_mem: IdealMem, exec: Execution|
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && run_obligations(
                &call.spec,
                &call_input_state(ref_spec, graph, &inp, &mem, ci as int),
                &exec,
            ) implies {
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            let dtype = graph.slots@[out_sid as int].dtype;
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            forall|p: Shape|
                inside(sh, p) ==> {
                    let bits = (exec.bits)(o.target, p);
                    let iv = eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        p,
                        Seq::empty(),
                        &o.body,
                    );
                    &&& dtype.finite(bits)
                    &&& real_dy(utr.conc_lo) <= dtype.decode(bits) <= real_dy(utr.conc_hi)
                    &&& Quantity::read(iv) is Some
                    &&& Quantity::read(iv)->Some_0.valid()
                    &&& cut_env_sound(
                        utr.env,
                        Cut::point(dtype.decode(bits)),
                        Quantity::read(iv)->Some_0.x,
                        Quantity::read(iv)->Some_0.mag,
                    )
                    &&& (utr.exact_bits_unperturbed ==> dtype == utr.exact_bits_dtype
                        && reference_bits_defined(dtype, iv) && bits == reference_bits(dtype, iv))
                }
        } by {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            lemma_shape_equiv_under(
                call.spec.domain.buffers@[target_bi as int].shape@,
                call.binding.dims@,
                graph.slots@[out_sid as int].shape@,
                inp.dims,
                cinp.dims,
            );
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            assert(sh == buffer_shape(&call.spec, &cinp, target_bi as int));
            assert forall|p: Shape| inside(sh, p) implies {
                let bits = (exec.bits)(o.target, p);
                let iv = eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    call_ideal_dims(graph, &inp, ci as int),
                    call_ideal_scalars(graph, &inp, ci as int),
                    call_ideal_bufs(graph, &ideal_mem, ci as int),
                    p,
                    Seq::empty(),
                    &o.body,
                );
                &&& out_dtype.finite(bits)
                &&& real_dy(utr.conc_lo) <= out_dtype.decode(bits) <= real_dy(utr.conc_hi)
                &&& Quantity::read(iv) is Some
                &&& Quantity::read(iv)->Some_0.valid()
                &&& cut_env_sound(
                    utr.env,
                    Cut::point(out_dtype.decode(bits)),
                    Quantity::read(iv)->Some_0.x,
                    Quantity::read(iv)->Some_0.mag,
                )
                &&& (utr.exact_bits_unperturbed ==> out_dtype == utr.exact_bits_dtype
                    && reference_bits_defined(out_dtype, iv) && bits == reference_bits(
                    out_dtype,
                    iv,
                ))
            } by {
                assert(coord_bounds_sound(cbounds@, p));
                assert(abs_locals_sound(Seq::empty(), Seq::empty(), Seq::empty()));
                assert(local_domains_hold_env(
                    call_ideal_dims(graph, &inp, ci as int),
                    Seq::empty(),
                    Seq::empty(),
                ));
                assert(output_value_ok(&call.spec, &cinp, &exec, target_bi as int, p, &o.body));
            };
        };
        assert forall|inp: InputState, ideal_mem: IdealMem|
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@) implies {
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            forall|p: Shape|
                inside(sh, p) ==> {
                    let iv = eval_node_ideal(
                        &call.spec,
                        call.spec.math.nodes@,
                        cdims,
                        csc,
                        cbufs,
                        p,
                        Seq::empty(),
                        &o.body,
                    );
                    &&& Quantity::read(iv) is Some
                    &&& Quantity::read(iv)->Some_0.valid()
                    &&& !Quantity::read(iv)->Some_0.x.below(real_dy(utr.env.ideal_lo))
                    &&& !Quantity::read(iv)->Some_0.x.above(real_dy(utr.env.ideal_hi))
                    &&& !Quantity::read(iv)->Some_0.mag.below(real_dy(utr.env.mag_lo))
                    &&& !Quantity::read(iv)->Some_0.mag.above(real_dy(utr.env.mag_hi))
                }
        } by {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
            lemma_shape_equiv_under(
                call.spec.domain.buffers@[target_bi as int].shape@,
                call.binding.dims@,
                graph.slots@[out_sid as int].shape@,
                inp.dims,
                cdims,
            );
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            assert forall|p: Shape| inside(sh, p) implies {
                let iv = eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cdims,
                    csc,
                    cbufs,
                    p,
                    Seq::empty(),
                    &o.body,
                );
                &&& Quantity::read(iv) is Some
                &&& Quantity::read(iv)->Some_0.valid()
                &&& !Quantity::read(iv)->Some_0.x.below(real_dy(utr.env.ideal_lo))
                &&& !Quantity::read(iv)->Some_0.x.above(real_dy(utr.env.ideal_hi))
                &&& !Quantity::read(iv)->Some_0.mag.below(real_dy(utr.env.mag_lo))
                &&& !Quantity::read(iv)->Some_0.mag.above(real_dy(utr.env.mag_hi))
            } by {
                assert(coord_bounds_sound(cbounds@, p));
                assert(abs_locals_ideal_sound(Seq::empty(), Seq::empty()));
                assert(local_domains_hold_env(cdims, Seq::empty(), Seq::empty()));
                let iv = eval_node_ideal(
                    &call.spec,
                    call.spec.math.nodes@,
                    cdims,
                    csc,
                    cbufs,
                    p,
                    Seq::empty(),
                    &o.body,
                );
                let _vc = lemma_extract_abs_real_witness(abs_z, iv);
                let qi = Quantity::read(iv)->Some_0;
                lemma_dy_zero_real();
                cut_proofs::lemma_point(0real);
                lemma_abs(qi.x);
                assert(Cut::point(0real).le(qi.mag)) by {
                    assert(qi.x.abs().nonnegative());
                };
                lemma_cut_in_range_iff(qi.mag, 0real, real_dy(abs_z.env.mag_hi));
            };
        };
    }
    Ok((out_sid, utr))
}

} // verus!
