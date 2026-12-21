//! Abstract value domain, slot-tracking invariants, and call-update specifications.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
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

/// Closed integer interval `[lo, hi]` sound for both concrete and ideal evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AbsInt {
    pub lo: i128,
    pub hi: i128,
}

/// Both evaluations choose the same truth value, even when it varies across a domain.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum AbsBool {
    ExactTrue,
    ExactFalse,
    ExactEither,
}

pub(crate) open spec fn bool_contains(b: AbsBool, v: Value) -> bool {
    match b {
        AbsBool::ExactTrue => v == Value::Bool(true),
        AbsBool::ExactFalse => v == Value::Bool(false),
        AbsBool::ExactEither => v is Bool,
    }
}

/// Exact discrete values and completed-real error envelopes.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum AbsVal {
    Bool(AbsBool),
    Int(AbsInt),
    Real(AbsReal),
}

/// Per-slot abstract numerical state across graph execution steps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotTrack {
    pub env: CoreErrorEnvelope,
    pub conc_lo: CoreDy,
    pub conc_hi: CoreDy,
    pub exact_zero_err: bool,
    pub exact_bits_unperturbed: bool,
    pub exact_bits_dtype: Storage,
}

pub(crate) open spec fn dims_wf(dims: Seq<DimBound>) -> bool {
    &&& dims.len() <= 4294967296
    &&& forall|d: int|
        0 <= d < dims.len() ==> (#[trigger] dims[d]).multiple_of > 0 && dims[d].min <= dims[d].max
}

pub(crate) open spec fn dim_env_ok(dims: Seq<DimBound>, dim_env: spec_fn(u32) -> int) -> bool {
    forall|d: int|
        0 <= d < dims.len() ==> dims[d].min as int <= #[trigger] dim_env(d as u32) && dim_env(
            d as u32,
        ) <= dims[d].max as int && dim_env(d as u32) % (dims[d].multiple_of as int) == 0
}

pub(crate) open spec fn abs_val_sound(av: AbsVal, vc: Value, vi: Value) -> bool {
    match av {
        AbsVal::Bool(b) => vc == vi && bool_contains(b, vi),
        AbsVal::Int(ai) => match (vc, vi) {
            (Value::Int(ic), Value::Int(ii)) => ic == ii && ai.lo as int <= ic && ic
                <= ai.hi as int,
            _ => false,
        },
        AbsVal::Real(ar) => abs_real_sound(ar, vc, vi),
    }
}

#[verifier::opaque]
pub(crate) open spec fn abs_real_witness_ok(ar: AbsReal, vc: Value, vi: Value) -> bool {
    abs_real_sound(ar, vc, vi)
}

pub(crate) open spec fn abs_val_ideal_sound(av: AbsVal, vi: Value) -> bool {
    match av {
        AbsVal::Bool(b) => bool_contains(b, vi),
        AbsVal::Int(ai) => match vi {
            Value::Int(ii) => ai.lo as int <= ii && ii <= ai.hi as int,
            _ => false,
        },
        AbsVal::Real(ar) => exists|vc: Value| #[trigger] abs_real_witness_ok(ar, vc, vi),
    }
}

pub(crate) open spec fn abs_locals_sound(
    abs_locals: Seq<AbsVal>,
    lc: Seq<Value>,
    li: Seq<Value>,
) -> bool {
    &&& abs_locals.len() == lc.len()
    &&& lc.len() == li.len()
    &&& forall|d: int|
        0 <= d < abs_locals.len() ==> abs_val_sound(
            #[trigger] abs_locals[abs_locals.len() - 1 - d],
            lc[d],
            li[d],
        )
}

pub(crate) open spec fn abs_locals_ideal_sound(abs_locals: Seq<AbsVal>, li: Seq<Value>) -> bool {
    &&& abs_locals.len() == li.len()
    &&& forall|d: int|
        0 <= d < abs_locals.len() ==> abs_val_ideal_sound(
            #[trigger] abs_locals[abs_locals.len() - 1 - d],
            li[d],
        )
}

pub(crate) open spec fn coord_bounds_sound(bounds: Seq<AbsInt>, coords: Seq<int>) -> bool {
    &&& bounds.len() == coords.len()
    &&& forall|a: int|
        0 <= a < bounds.len() ==> (bounds[a].lo as int) <= #[trigger] coords[a] && coords[a] <= (
        bounds[a].hi as int)
}

pub(crate) open spec fn nonnegative_errors(e: CoreErrorEnvelope) -> bool {
    &&& 0real <= real_dy(e.max_abs_err)
    &&& 0real <= real_dy(e.exact_rel) && 0real <= real_dy(e.exact_abs)
    &&& 0real <= real_dy(e.mag_rel) && 0real <= real_dy(e.mag_abs)
}

/// Integer tensors carry the same mathematical integer through both evaluations.
pub(crate) open spec fn index_value(tr: SlotTrack, t: Storage, v: Value) -> bool {
    &&& v is Int
    &&& int_representable(t, v->Int_0)
    &&& tr.conc_lo.m <= v->Int_0 <= tr.conc_hi.m
    &&& tr.env.ideal_lo == tr.conc_lo && tr.env.ideal_hi == tr.conc_hi
    &&& real_dy(tr.env.ideal_lo) <= (v->Int_0 as real) <= real_dy(tr.env.ideal_hi)
    &&& real_dy(tr.env.max_abs_err) == 0real
}

pub(crate) open spec fn tracked_ideal(tr: SlotTrack, t: Storage, v: Value) -> bool {
    if t.integer() {
        index_value(tr, t, v)
    } else {
        &&& Quantity::read(v) is Some
        &&& Quantity::read(v)->Some_0.valid()
        &&& !Quantity::read(v)->Some_0.x.below(real_dy(tr.env.ideal_lo))
        &&& !Quantity::read(v)->Some_0.x.above(real_dy(tr.env.ideal_hi))
        &&& !Quantity::read(v)->Some_0.mag.below(real_dy(tr.env.mag_lo))
        &&& !Quantity::read(v)->Some_0.mag.above(real_dy(tr.env.mag_hi))
        &&& (tr.exact_zero_err ==> Quantity::read(v)->Some_0.mag == Quantity::read(
            v,
        )->Some_0.x.abs())
    }
}

pub(crate) open spec fn stored_value(tr: SlotTrack, t: Storage, bits: int, v: Value) -> bool {
    let x = t.decode(bits);
    &&& t.finite(bits)
    &&& real_dy(tr.conc_lo) <= x <= real_dy(tr.conc_hi)
    &&& (tr.exact_bits_unperturbed ==> t == tr.exact_bits_dtype && reference_bits_defined(t, v)
        && bits == reference_bits(t, v))
    &&& if t.integer() {
        &&& index_value(tr, t, v)
        &&& decode_bits_value(t, bits) == v
        &&& cut_env_sound(
            tr.env,
            Cut::point(x),
            Cut::point(v->Int_0 as real),
            Cut::point(abs(v->Int_0 as real)),
        )
    } else {
        let q = Quantity::read(v);
        &&& q is Some && q->Some_0.valid()
        &&& cut_env_sound(tr.env, Cut::point(x), q->Some_0.x, q->Some_0.mag)
        &&& (tr.exact_zero_err ==> Cut::point(x) == q->Some_0.x && Cut::point(abs(x))
            == q->Some_0.mag)
    }
}

pub(crate) open spec fn slot_track_sound_one(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    mem: &GraphMem,
    ideal_mem: &IdealMem,
    sid: int,
    track: Option<SlotTrack>,
) -> bool {
    let sh = slot_shape(ref_spec, graph, inp, sid);
    let sl = &graph.slots@[sid];
    &&& (track is Some) == (mem.init)(sid as u32)
    &&& (mem.init)(sid as u32) == (ideal_mem.init)(sid as u32)
    &&& match sl.kind {
        SlotKind::ExternalIn { ref_buf } => {
            let rsh = buffer_shape(ref_spec, inp, ref_buf as int);
            &&& (mem.tensors)(sid as u32) == (inp.tensors)(ref_buf)
            &&& forall|p: Shape|
                inside(rsh, p) ==> (mem.writes)(sid as u32, p) == 0nat && (mem.tensors)(
                    sid as u32,
                ).get(p) == old_bits(inp, ref_buf as int, p)
        },
        SlotKind::State { ref_buf } => null_slot_protected_at(ref_spec, ref_buf as int) ==> {
            let rsh = buffer_shape(ref_spec, inp, ref_buf as int);
            forall|p: Shape|
                inside(rsh, p) && p.len() > 0 && p[0] == 0 ==> (mem.writes)(sid as u32, p) == 0nat
                    && (mem.tensors)(sid as u32).get(p) == old_bits(inp, ref_buf as int, p)
        },
        _ => true,
    }
    &&& match track {
        None => true,
        Some(tr) => {
            let tc = (mem.tensors)(sid as u32);
            let ti = (ideal_mem.tensors)(sid as u32);
            &&& tc.defined && tc.dims == sh
            &&& ti.defined && ti.dims == sh
            &&& forall|p: Shape|
                inside(sh, p) ==> {
                    let bits = (tc.at)(p);
                    let iv = (ti.at)(p);
                    stored_value(tr, sl.dtype, bits, iv)
                }
        },
    }
}

#[verifier::opaque]
pub(crate) open spec fn tracks_sound_at(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    mem: &GraphMem,
    ideal_mem: &IdealMem,
    tracks: Seq<Option<SlotTrack>>,
) -> bool {
    &&& tracks.len() == graph.slots@.len()
    &&& forall|sid: int|
        0 <= sid < graph.slots@.len() ==> slot_track_sound_one(
            ref_spec,
            graph,
            inp,
            mem,
            ideal_mem,
            sid,
            #[trigger] tracks[sid],
        )
}

pub(crate) open spec fn ideal_slot_sound_one(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    ideal_mem: &IdealMem,
    sid: int,
    track: Option<SlotTrack>,
) -> bool {
    let sh = slot_shape(ref_spec, graph, inp, sid);
    &&& (track is Some) == (ideal_mem.init)(sid as u32)
    &&& match track {
        None => true,
        Some(tr) => {
            let ti = (ideal_mem.tensors)(sid as u32);
            &&& ti.defined && ti.dims == sh
            &&& nonnegative_errors(tr.env)
            &&& forall|p: Shape|
                inside(sh, p) ==> {
                    let iv = (ti.at)(p);
                    tracked_ideal(tr, graph.slots@[sid].dtype, iv)
                }
        },
    }
}

#[verifier::opaque]
pub(crate) open spec fn ideal_tracks_sound_at(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    ideal_mem: &IdealMem,
    tracks: Seq<Option<SlotTrack>>,
) -> bool {
    &&& tracks.len() == graph.slots@.len()
    &&& forall|sid: int|
        0 <= sid < graph.slots@.len() ==> ideal_slot_sound_one(
            ref_spec,
            graph,
            inp,
            ideal_mem,
            sid,
            #[trigger] tracks[sid],
        )
}

pub open spec fn execs_valid_prefix(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    inp: &InputState,
    execs: Seq<Execution>,
    n: int,
) -> bool {
    forall|k: int|
        #![trigger graph.calls@[k], execs[k]]
        0 <= k < n ==> {
            let mem_k = exec_graph_mem(ref_spec, graph, inp, execs, k);
            let cinp = call_input_state(ref_spec, graph, inp, &mem_k, k);
            call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                ==> run_obligations(&graph.calls@[k].spec, &cinp, &execs[k])
        }
}

pub(crate) open spec fn all_slots_positive(ref_spec: &OpSpec, graph: &GraphSpec) -> bool {
    forall|s: int, inp: InputState|
        0 <= s < graph.slots@.len() && input_valid(ref_spec, &inp) ==> positive(
            #[trigger] slot_shape(ref_spec, graph, &inp, s),
        )
}

pub(crate) open spec fn step_invariant_at(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    tracks: Seq<Option<SlotTrack>>,
) -> bool {
    &&& tracks.len() == graph.slots@.len()
    &&& forall|inp: InputState|
        input_valid(ref_spec, &inp) ==> ideal_tracks_sound_at(
            ref_spec,
            graph,
            &inp,
            &eval_graph_ideal(ref_spec, graph, &inp, ci),
            tracks,
        )
    &&& forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(ref_spec, graph, &inp, execs, ci) ==> {
            &&& forall|k: int|
                #![trigger graph.calls@[k]]
                0 <= k < ci ==> {
                    let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                    let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                    call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
                }
            &&& tracks_sound_at(
                ref_spec,
                graph,
                &inp,
                &exec_graph_mem(ref_spec, graph, &inp, execs, ci),
                &eval_graph_ideal(ref_spec, graph, &inp, ci),
                tracks,
            )
        }
}

pub(crate) open spec fn outputs_ideally_match(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
) -> bool {
    forall|inp: InputState, oi: int|
        #![trigger input_valid(ref_spec, &inp), ref_spec.math.outputs@[oi]]
        input_valid(ref_spec, &inp) && 0 <= oi < ref_spec.math.outputs@.len() ==> {
            let o = ref_spec.math.outputs@[oi];
            let sid = layout.ref_buf_to_slot@[o.target as int];
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let sh = buffer_shape(ref_spec, &inp, o.target as int);
            let t = (final_ideal.tensors)(sid);
            (final_ideal.init)(sid) && t.defined && t.dims == sh && forall|p: Shape|
                inside(sh, p) ==> #[trigger] (t.at)(p) == eval_expr(
                    ref_spec,
                    &inp,
                    p,
                    Seq::empty(),
                    &o.body,
                )
        }
}

/// Uniqueness is inherited only from an immutable reference tensor.
pub(super) open spec fn inherits_invariant(s: &OpSpec, slot: &SlotDecl, b: &BufferDecl) -> bool {
    b.elem_invariant is None || match slot.kind {
        SlotKind::ExternalIn { ref_buf } => {
            let inv = s.domain.buffers@[ref_buf as int].elem_invariant;
            inv == b.elem_invariant || inv == Some(Uniqueness::Unique)
        },
        _ => false,
    }
}

pub(super) open spec fn accepts(
    s: &OpSpec,
    graph: &GraphSpec,
    call: &CallCut,
    tracks: Seq<Option<SlotTrack>>,
    bi: int,
) -> bool {
    let b = &call.spec.domain.buffers@[bi];
    let sid = call.binding.buffers@[bi] as int;
    &&& tracks[sid] is Some
    &&& inherits_invariant(s, &graph.slots@[sid], b)
    &&& match b.value_range {
        None => true,
        Some(r) => {
            let tr = tracks[sid]->Some_0;
            &&& real_dy(r.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(r.hi)
            &&& real_dy(r.lo) <= real_dy(tr.env.ideal_lo) && real_dy(tr.env.ideal_hi) <= real_dy(
                r.hi,
            )
        },
    }
}

pub(crate) open spec fn call_eval_env_valid(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
    mem: &GraphMem,
    ideal_mem: &IdealMem,
    tracks: Seq<Option<SlotTrack>>,
) -> bool {
    let call = &graph.calls@[ci];
    let cinp = call_input_state(ref_spec, graph, inp, mem, ci);
    &&& input_valid(ref_spec, inp)
    &&& call_inputs_ready(graph, mem, ci)
    &&& input_valid(&call.spec, &cinp)
    &&& tracks_sound_at(ref_spec, graph, inp, mem, ideal_mem, tracks)
}

pub(crate) open spec fn ideal_eval_env_valid(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
    ideal_mem: &IdealMem,
    tracks: Seq<Option<SlotTrack>>,
) -> bool {
    &&& input_valid(ref_spec, inp)
    &&& ideal_tracks_sound_at(ref_spec, graph, inp, ideal_mem, tracks)
}

pub(crate) open spec fn call_output_update_ok(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    oi: int,
    tracks: Seq<Option<SlotTrack>>,
    usid: usize,
    utr: SlotTrack,
) -> bool {
    let call = &graph.calls@[ci];
    let o = call.spec.math.outputs@[oi];
    let out_sid = call.binding.buffers@[o.target as int];
    &&& usid == out_sid as usize
    &&& !utr.exact_zero_err
    &&& nonnegative_errors(utr.env)
    &&& forall|inp: InputState, ideal_mem: IdealMem|
        ideal_eval_env_valid(ref_spec, graph, ci, &inp, &ideal_mem, tracks) ==> {
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            let cdims = call_ideal_dims(graph, &inp, ci);
            let csc = call_ideal_scalars(graph, &inp, ci);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci);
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
                    tracked_ideal(utr, graph.slots@[out_sid as int].dtype, iv)
                }
        }
    &&& forall|inp: InputState, mem: GraphMem, ideal_mem: IdealMem, exec: Execution|
        call_eval_env_valid(ref_spec, graph, ci, &inp, &mem, &ideal_mem, tracks) && run_obligations(
            &call.spec,
            &call_input_state(ref_spec, graph, &inp, &mem, ci),
            &exec,
        ) ==> {
            let sh = slot_shape(ref_spec, graph, &inp, out_sid as int);
            let dtype = graph.slots@[out_sid as int].dtype;
            let cdims = call_ideal_dims(graph, &inp, ci);
            let csc = call_ideal_scalars(graph, &inp, ci);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci);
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
                    stored_value(utr, dtype, bits, iv)
                }
        }
}

pub(crate) open spec fn output_envelope_ok(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: Seq<Option<SlotTrack>>,
    oi: int,
) -> bool {
    let o = ref_spec.math.outputs@[oi];
    let sid = layout.ref_buf_to_slot@[o.target as int];
    &&& tracks[sid as int] is Some
    &&& forall|inp: InputState|
        input_valid(ref_spec, &inp) ==> {
            let sh = buffer_shape(ref_spec, &inp, o.target as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    ref_spec.domain.buffers@[o.target as int].dtype,
                    eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
                )
        }
    &&& forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(
            ref_spec,
            graph,
            &inp,
            execs,
            graph.calls@.len() as int,
        ) ==> {
            let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
            let proj = projected_execution(ref_spec, graph, &final_mem);
            let sh = buffer_shape(ref_spec, &inp, o.target as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(
                    ref_spec,
                    &inp,
                    &proj,
                    o.target as int,
                    p,
                    &o.body,
                )
        }
}

pub(super) open spec fn make_flat_env_spec(
    ideal_lo: CoreDy,
    ideal_hi: CoreDy,
    mag_hi: CoreDy,
    max_abs_err: CoreDy,
) -> CoreErrorEnvelope {
    let z = CoreDy { m: 0, e: 0 };
    CoreErrorEnvelope {
        ideal_lo,
        ideal_hi,
        mag_lo: z,
        mag_hi,
        exact_rel: z,
        exact_abs: max_abs_err,
        mag_rel: z,
        mag_abs: max_abs_err,
        max_abs_err,
    }
}

} // verus!
