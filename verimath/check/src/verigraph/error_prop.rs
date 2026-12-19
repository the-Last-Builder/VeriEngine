//! Verified end-to-end numerical error propagation and concrete execution soundness
//! (`check_graph_numerics`) across multi-kernel `GraphSpec` realizations.
use super::compose::*;
use super::cut_env::*;
use super::lemmas::*;
use super::rounding_err::*;
use super::types::*;
use super::well_formed::*;
use super::witness::*;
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

/// Abstract value tracking exact integer intervals or completed-real error envelopes.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum AbsVal {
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
            forall|p: Shape|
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
                    &&& sl.dtype.finite(bits)
                    &&& real_dy(tr.conc_lo) <= sl.dtype.decode(bits) <= real_dy(tr.conc_hi)
                    &&& Quantity::read(iv) is Some
                    &&& Quantity::read(iv)->Some_0.valid()
                    &&& cut_env_sound(
                        tr.env,
                        Cut::point(sl.dtype.decode(bits)),
                        Quantity::read(iv)->Some_0.x,
                        Quantity::read(iv)->Some_0.mag,
                    )
                    &&& (tr.exact_zero_err ==> Cut::point(sl.dtype.decode(bits)) == Quantity::read(
                        iv,
                    )->Some_0.x && Cut::point(abs(sl.dtype.decode(bits))) == Quantity::read(
                        iv,
                    )->Some_0.mag)
                    &&& (tr.exact_bits_unperturbed ==> sl.dtype == tr.exact_bits_dtype
                        && reference_bits_defined(sl.dtype, iv) && bits == reference_bits(
                        sl.dtype,
                        iv,
                    ))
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
            &&& 0real <= real_dy(tr.env.max_abs_err)
            &&& 0real <= real_dy(tr.env.exact_rel) && 0real <= real_dy(tr.env.exact_abs)
            &&& 0real <= real_dy(tr.env.mag_rel) && 0real <= real_dy(tr.env.mag_abs)
            &&& forall|p: Shape|
                inside(sh, p) ==> {
                    let iv = (ti.at)(p);
                    &&& Quantity::read(iv) is Some
                    &&& Quantity::read(iv)->Some_0.valid()
                    &&& !Quantity::read(iv)->Some_0.x.below(real_dy(tr.env.ideal_lo))
                    &&& !Quantity::read(iv)->Some_0.x.above(real_dy(tr.env.ideal_hi))
                    &&& !Quantity::read(iv)->Some_0.mag.below(real_dy(tr.env.mag_lo))
                    &&& !Quantity::read(iv)->Some_0.mag.above(real_dy(tr.env.mag_hi))
                    &&& (tr.exact_zero_err ==> Quantity::read(iv)->Some_0.mag == Quantity::read(
                        iv,
                    )->Some_0.x.abs())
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

pub(crate) open spec fn execs_valid_prefix(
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
    &&& 0real <= real_dy(utr.env.max_abs_err)
    &&& 0real <= real_dy(utr.env.exact_rel) && 0real <= real_dy(utr.env.exact_abs)
    &&& 0real <= real_dy(utr.env.mag_rel) && 0real <= real_dy(utr.env.mag_abs)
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
                    &&& Quantity::read(iv) is Some
                    &&& Quantity::read(iv)->Some_0.valid()
                    &&& !Quantity::read(iv)->Some_0.x.below(real_dy(utr.env.ideal_lo))
                    &&& !Quantity::read(iv)->Some_0.x.above(real_dy(utr.env.ideal_hi))
                    &&& !Quantity::read(iv)->Some_0.mag.below(real_dy(utr.env.mag_lo))
                    &&& !Quantity::read(iv)->Some_0.mag.above(real_dy(utr.env.mag_hi))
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
    &&& !ref_spec.domain.buffers@[o.target as int].dtype.integer()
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

// ============================================================================
// Small Reusable Proof Helpers
// ============================================================================
proof fn lemma_witness_abs_real_ideal(ar: AbsReal, vc: Value, vi: Value)
    requires
        abs_real_sound(ar, vc, vi),
    ensures
        abs_val_ideal_sound(AbsVal::Real(ar), vi),
{
    reveal(abs_real_witness_ok);
    let av = AbsVal::Real(ar);
    assert(av is Real && av->Real_0 == ar);
    assert(abs_real_witness_ok(av->Real_0, vc, vi));
    assert(exists|v: Value| #[trigger] abs_real_witness_ok(av->Real_0, v, vi));
}

proof fn lemma_extract_abs_real_witness(ar: AbsReal, vi: Value) -> (vc: Value)
    requires
        abs_val_ideal_sound(AbsVal::Real(ar), vi),
    ensures
        abs_real_sound(ar, vc, vi),
{
    reveal(abs_real_witness_ok);
    choose|vc: Value| #[trigger] abs_real_witness_ok(ar, vc, vi)
}

proof fn lemma_exact_point_abs_real_sound(
    x: real,
    lo: CoreDy,
    hi: CoreDy,
    mag: CoreDy,
    env: CoreErrorEnvelope,
)
    requires
        real_dy(lo) <= x <= real_dy(hi),
        real_dy(mag) >= 0real,
        -real_dy(mag) <= real_dy(lo),
        real_dy(hi) <= real_dy(mag),
        env == make_flat_env_spec(lo, hi, mag, CoreDy { m: 0, e: 0 }),
    ensures
        abs_real_sound(
            AbsReal { env, conc_mag_hi: mag, exact_zero_err: true },
            Value::Real(exact(x)),
            Value::Real(exact(x)),
        ),
        Quantity::read(Value::Real(exact(x))) is Some,
        Quantity::read(Value::Real(exact(x)))->Some_0.valid(),
        Quantity::read(Value::Real(exact(x)))->Some_0.mag == Quantity::read(
            Value::Real(exact(x)),
        )->Some_0.x.abs(),
{
    lemma_dy_zero_real();
    cut_proofs::lemma_point(x);
    cut_proofs::lemma_point(abs(x));
    lemma_abs_point(x);
    limits_proofs::lemma_point_order(abs(x), abs(x));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    cut_proofs::lemma_point(real_dy(mag));
    limits_proofs::lemma_point_order(real_dy(lo), x);
    limits_proofs::lemma_point_order(x, real_dy(hi));
    lemma_cut_in_range_iff(Cut::point(x), real_dy(lo), real_dy(hi));
    assert(abs(x) <= real_dy(mag));
    limits_proofs::lemma_point_order(abs(x), real_dy(mag));
    lemma_cut_in_range_iff(Cut::point(abs(x)), 0real, real_dy(mag));
    lemma_cut_self_sub_zero(Cut::point(x));
    lemma_flat_env_sound(env, Cut::point(x), Cut::point(x), Cut::point(abs(x)));
}

spec fn make_flat_env_spec(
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

proof fn lemma_abs_val_valid(av: AbsVal, vc: Value, vi: Value)
    requires
        abs_val_sound(av, vc, vi),
    ensures
        value_valid(vc),
        value_valid(vi),
{
    match av {
        AbsVal::Int(_) => {},
        AbsVal::Real(_) => {
            match vc {
                Value::Real(n) => {
                    lemma_abs_point(n.x);
                    limits_proofs::lemma_point_order(abs(n.x), n.mag);
                },
                _ => {},
            }
            match vi {
                Value::Real(n) => {
                    lemma_abs_point(n.x);
                    limits_proofs::lemma_point_order(abs(n.x), n.mag);
                },
                _ => {},
            }
        },
    }
}

proof fn lemma_abs_val_ideal_valid(av: AbsVal, vi: Value)
    requires
        abs_val_ideal_sound(av, vi),
    ensures
        value_valid(vi),
{
    match av {
        AbsVal::Int(_) => {},
        AbsVal::Real(ar) => {
            let vc = lemma_extract_abs_real_witness(ar, vi);
            lemma_abs_val_valid(AbsVal::Real(ar), vc, vi);
        },
    }
}

proof fn lemma_abs_sum_scaled_valid(b: AbsReal, n: int, vc: Value, vi: Value)
    requires
        abs_sum_scaled(b, n, vc, vi),
    ensures
        value_valid(vc),
        value_valid(vi),
{
    match vc {
        Value::Real(num) => {
            lemma_abs_point(num.x);
            limits_proofs::lemma_point_order(abs(num.x), num.mag);
        },
        _ => {},
    }
    match vi {
        Value::Real(num) => {
            lemma_abs_point(num.x);
            limits_proofs::lemma_point_order(abs(num.x), num.mag);
        },
        _ => {},
    }
}

proof fn lemma_push_abs_local(
    abs_locals: Seq<AbsVal>,
    lc: Seq<Value>,
    li: Seq<Value>,
    av: AbsVal,
    vc: Value,
    vi: Value,
)
    requires
        abs_locals_sound(abs_locals, lc, li),
        abs_val_sound(av, vc, vi),
    ensures
        abs_locals_sound(abs_locals.push(av), seq![vc] + lc, seq![vi] + li),
{
    let a2 = abs_locals.push(av);
    let lc2 = seq![vc] + lc;
    let li2 = seq![vi] + li;
    assert forall|d: int| 0 <= d < a2.len() implies abs_val_sound(
        #[trigger] a2[a2.len() - 1 - d],
        lc2[d],
        li2[d],
    ) by {
        if d == 0 {
            assert(a2[a2.len() - 1] == av);
        } else {
            assert(a2[a2.len() - 1 - d] == abs_locals[abs_locals.len() - 1 - (d - 1)]);
            assert(lc2[d] == lc[d - 1] && li2[d] == li[d - 1]);
        }
    };
}

proof fn lemma_push_abs_local_ideal(abs_locals: Seq<AbsVal>, li: Seq<Value>, av: AbsVal, vi: Value)
    requires
        abs_locals_ideal_sound(abs_locals, li),
        abs_val_ideal_sound(av, vi),
    ensures
        abs_locals_ideal_sound(abs_locals.push(av), seq![vi] + li),
{
    let a2 = abs_locals.push(av);
    let li2 = seq![vi] + li;
    assert forall|d: int| 0 <= d < a2.len() implies abs_val_ideal_sound(
        #[trigger] a2[a2.len() - 1 - d],
        li2[d],
    ) by {
        if d == 0 {
            assert(a2[a2.len() - 1] == av);
        } else {
            assert(a2[a2.len() - 1 - d] == abs_locals[abs_locals.len() - 1 - (d - 1)]);
            assert(li2[d] == li[d - 1]);
        }
    };
}

proof fn lemma_dim_covers_ok(call_b: DimBound, ref_b: DimBound, d: int)
    requires
        dim_bound_covers(call_b, ref_b),
        ref_b.multiple_of > 0,
        ref_b.min as int <= d && d <= ref_b.max as int,
        d % (ref_b.multiple_of as int) == 0,
    ensures
        call_b.min as int <= d && d <= call_b.max as int,
        d % (call_b.multiple_of as int) == 0,
{
    if ref_b.min == ref_b.max && ref_b.min % call_b.multiple_of == 0 {
        assert(d == ref_b.min as int);
    } else {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, ref_b.multiple_of as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            ref_b.multiple_of as int,
            call_b.multiple_of as int,
        );
        let q1 = d / (ref_b.multiple_of as int);
        let q2 = (ref_b.multiple_of as int) / (call_b.multiple_of as int);
        assert(d == (call_b.multiple_of as int) * (q2 * q1)) by (nonlinear_arith)
            requires
                d == (ref_b.multiple_of as int) * q1,
                ref_b.multiple_of as int == (call_b.multiple_of as int) * q2,
        ;
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q2 * q1, call_b.multiple_of as int);
    }
}

proof fn lemma_call_ideal_dims_ok(ref_spec: &OpSpec, graph: &GraphSpec, ci: int, inp: &InputState)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
    ensures
        dim_env_ok(graph.calls@[ci].spec.domain.dims@, call_ideal_dims(graph, inp, ci)),
{
    let call = &graph.calls@[ci];
    assert(call_well_formed(ref_spec, graph, ci));
    assert forall|d: int| 0 <= d < call.spec.domain.dims@.len() implies {
        let db = call.spec.domain.dims@[d];
        let v = #[trigger] call_ideal_dims(graph, inp, ci)(d as u32);
        db.min as int <= v && v <= db.max as int && v % (db.multiple_of as int) == 0
    } by {
        let rd = call.binding.dims@[d];
        assert(dim_assignment_ok(ref_spec, inp, rd as int));
        lemma_dim_covers_ok(
            call.spec.domain.dims@[d],
            ref_spec.domain.dims@[rd as int],
            (inp.dims)(rd),
        );
    };
}

proof fn lemma_ideal_slot_abs_witness(
    tr: SlotTrack,
    ideal_mag: CoreDy,
    conc_mag_hi: CoreDy,
    iv: Value,
)
    requires
        0real <= real_dy(tr.env.max_abs_err),
        0real <= real_dy(tr.env.exact_rel) && 0real <= real_dy(tr.env.exact_abs),
        0real <= real_dy(tr.env.mag_rel) && 0real <= real_dy(tr.env.mag_abs),
        0real <= real_dy(ideal_mag),
        -real_dy(ideal_mag) <= real_dy(tr.env.ideal_lo),
        real_dy(tr.env.ideal_hi) <= real_dy(ideal_mag),
        real_dy(ideal_mag) <= real_dy(conc_mag_hi),
        Quantity::read(iv) is Some,
        Quantity::read(iv)->Some_0.valid(),
        !Quantity::read(iv)->Some_0.x.below(real_dy(tr.env.ideal_lo)),
        !Quantity::read(iv)->Some_0.x.above(real_dy(tr.env.ideal_hi)),
        !Quantity::read(iv)->Some_0.mag.below(real_dy(tr.env.mag_lo)),
        !Quantity::read(iv)->Some_0.mag.above(real_dy(tr.env.mag_hi)),
        tr.exact_zero_err ==> Quantity::read(iv)->Some_0.mag == Quantity::read(iv)->Some_0.x.abs(),
    ensures
        abs_val_ideal_sound(
            AbsVal::Real(AbsReal { env: tr.env, conc_mag_hi, exact_zero_err: tr.exact_zero_err }),
            iv,
        ),
{
    let qi = Quantity::read(iv)->Some_0;
    lemma_abs(qi.x);
    let qc = Quantity { x: qi.x, mag: qi.x.abs() };
    let vc = Value::Completed(qc);
    quantity_proofs::lemma_value(qc);
    lemma_cut_self_sub_zero(qi.x);
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(real_dy(tr.env.max_abs_err));
    cut_proofs::lemma_point(real_dy(tr.env.exact_rel));
    cut_proofs::lemma_point(real_dy(tr.env.exact_abs));
    cut_proofs::lemma_point(real_dy(tr.env.mag_rel));
    cut_proofs::lemma_point(real_dy(tr.env.mag_abs));
    cut_proofs::lemma_point(real_dy(ideal_mag));
    cut_proofs::lemma_point(real_dy(conc_mag_hi));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.max_abs_err));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.exact_rel));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.exact_abs));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.mag_rel));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.mag_abs));
    limits_proofs::lemma_point_order(real_dy(ideal_mag), real_dy(conc_mag_hi));
    lemma_mul(Cut::point(real_dy(tr.env.exact_rel)), qi.x.abs());
    lemma_add(
        Cut::point(real_dy(tr.env.exact_rel)).mul(qi.x.abs()),
        Cut::point(real_dy(tr.env.exact_abs)),
    );
    lemma_add_order(
        Cut::point(0real),
        Cut::point(real_dy(tr.env.exact_rel)).mul(qi.x.abs()),
        Cut::point(real_dy(tr.env.exact_abs)),
    );
    lemma_add(Cut::point(0real), Cut::point(real_dy(tr.env.exact_abs)));
    lemma_add_zero(Cut::point(real_dy(tr.env.exact_abs)));
    assert(qi.mag.nonnegative()) by {
        assert(qi.x.abs().nonnegative());
    };
    lemma_mul(Cut::point(real_dy(tr.env.mag_rel)), qi.mag);
    lemma_add(Cut::point(real_dy(tr.env.mag_rel)).mul(qi.mag), Cut::point(real_dy(tr.env.mag_abs)));
    lemma_add_order(
        Cut::point(0real),
        Cut::point(real_dy(tr.env.mag_rel)).mul(qi.mag),
        Cut::point(real_dy(tr.env.mag_abs)),
    );
    lemma_add(Cut::point(0real), Cut::point(real_dy(tr.env.mag_abs)));
    lemma_add_zero(Cut::point(real_dy(tr.env.mag_abs)));
    lemma_cut_abs_le_from_bounds(
        qi.x,
        real_dy(tr.env.ideal_lo),
        real_dy(tr.env.ideal_hi),
        real_dy(ideal_mag),
    );
    let ar = AbsReal { env: tr.env, conc_mag_hi, exact_zero_err: tr.exact_zero_err };
    lemma_witness_abs_real_ideal(ar, vc, iv);
}

proof fn lemma_neg_dy_real(mf: CoreDy, neg_mf: CoreDy)
    requires
        neg_mf.m == -mf.m,
        neg_mf.e == mf.e,
    ensures
        real_dy(neg_mf) == -real_dy(mf),
{
    value_proofs::lemma_dy_scale(mf);
    value_proofs::lemma_dy_scale(neg_mf);
    assert(real_dy(neg_mf) == -real_dy(mf)) by (nonlinear_arith)
        requires
            real_dy(mf) == (mf.m as real) * two(mf.e as int),
            real_dy(neg_mf) == ((-mf.m) as real) * two(mf.e as int),
    ;
}

// ============================================================================
// Extent & Shape Interval Bounds (for Total In-Bounds `Read` Verification)
// ============================================================================
fn eval_extent_bounds(dims: &Vec<DimBound>, e: &Extent) -> (res: Option<(u64, u64)>)
    requires
        dims_wf(dims@),
        extent_well_formed(dims@, *e),
    ensures
        res is Some ==> {
            let (lo, hi) = res->Some_0;
            &&& 1 <= lo <= hi
            &&& forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> lo as int <= extent(*e, dim_env) && extent(
                    *e,
                    dim_env,
                ) <= hi as int
        },
    decreases e,
{
    match e {
        Extent::Const { val } => if *val >= 1 {
            Some((*val, *val))
        } else {
            None
        },
        Extent::Dim { dim_id } => {
            let d = dims[*dim_id as usize];
            if d.min >= 1 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies d.min as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= d.max as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                    };
                }
                Some((d.min, d.max))
            } else {
                None
            }
        },
        Extent::Div { dim_id, divisor } => {
            let d = dims[*dim_id as usize];
            if *divisor == 0 {
                return None;
            }
            let lo = d.min / *divisor;
            let hi = d.max / *divisor;
            if lo >= 1 && lo <= hi && d.min % *divisor == 0 && d.max % *divisor == 0 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                        let x = dim_env(*dim_id);
                        let dv = *divisor as int;
                        if d.min == d.max {
                            assert(x == d.min as int);
                            assert(x % dv == 0);
                        } else {
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                                x,
                                d.multiple_of as int,
                            );
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                                d.multiple_of as int,
                                dv,
                            );
                            assert(x == ((d.multiple_of as int / dv) * (x / (d.multiple_of as int)))
                                * dv) by (nonlinear_arith)
                                requires
                                    x == (d.multiple_of as int) * (x / (d.multiple_of as int)),
                                    d.multiple_of as int == dv * (d.multiple_of as int / dv),
                            ;
                            vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
                                (d.multiple_of as int / dv) * (x / (d.multiple_of as int)),
                                dv,
                            );
                            assert(x % dv == 0);
                        }
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(d.min as int, x, dv);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(x, d.max as int, dv);
                    };
                }
                Some((lo, hi))
            } else {
                None
            }
        },
        Extent::Cdiv { dim_id, divisor } => {
            let d = dims[*dim_id as usize];
            if *divisor == 0 {
                return None;
            }
            let dv = *divisor as u128;
            let lo = ((d.min as u128) + dv - 1) / dv;
            let hi = ((d.max as u128) + dv - 1) / dv;
            if lo >= 1 && lo <= hi && hi <= u64::MAX as u128 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let di = *dim_id as int;
                        assert(di as u32 == *dim_id);
                        let x = dim_env(*dim_id);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            (d.min as int) + (dv as int) - 1,
                            x + (dv as int) - 1,
                            dv as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            x + (dv as int) - 1,
                            (d.max as int) + (dv as int) - 1,
                            dv as int,
                        );
                    };
                }
                Some((lo as u64, hi as u64))
            } else {
                None
            }
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return None;
            }
            let (ilo, ihi) = eval_extent_bounds(dims, inner)?;
            let dv = *divisor as u128;
            let lo = ((ilo as u128) + dv - 1) / dv;
            let hi = ((ihi as u128) + dv - 1) / dv;
            if lo >= 1 && lo <= hi && hi <= u64::MAX as u128 {
                proof {
                    assert forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env)
                        && extent(*e, dim_env) <= hi as int by {
                        let n = extent(**inner, dim_env);
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            (ilo as int) + (dv as int) - 1,
                            n + (dv as int) - 1,
                            dv as int,
                        );
                        vstd::arithmetic::div_mod::lemma_div_is_ordered(
                            n + (dv as int) - 1,
                            (ihi as int) + (dv as int) - 1,
                            dv as int,
                        );
                    };
                }
                Some((lo as u64, hi as u64))
            } else {
                None
            }
        },
        Extent::Add(a, b) => {
            let (alo, ahi) = eval_extent_bounds(dims, a)?;
            let (blo, bhi) = eval_extent_bounds(dims, b)?;
            let lo = alo.checked_add(blo)?;
            let hi = ahi.checked_add(bhi)?;
            Some((lo, hi))
        },
        Extent::Mul(a, b) => {
            let (alo, ahi) = eval_extent_bounds(dims, a)?;
            let (blo, bhi) = eval_extent_bounds(dims, b)?;
            let lo = alo.checked_mul(blo)?;
            let hi = ahi.checked_mul(bhi)?;
            proof {
                assert(1 <= lo && lo <= hi) by (nonlinear_arith)
                    requires
                        1 <= alo <= ahi,
                        1 <= blo <= bhi,
                        lo == alo * blo,
                        hi == ahi * bhi,
                ;
                assert forall|dim_env: spec_fn(u32) -> int|
                    dim_env_ok(dims@, dim_env) implies lo as int <= extent(*e, dim_env) && extent(
                    *e,
                    dim_env,
                ) <= hi as int by {
                    let xa = extent(**a, dim_env);
                    let xb = extent(**b, dim_env);
                    assert((alo as int) * (blo as int) <= xa * xb && xa * xb <= (ahi as int) * (
                    bhi as int)) by (nonlinear_arith)
                        requires
                            1 <= alo as int <= xa <= ahi as int,
                            1 <= blo as int <= xb <= bhi as int,
                    ;
                };
            }
            Some((lo, hi))
        },
    }
}

fn eval_shape_size_min(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (res: Option<u128>)
    requires
        dims_wf(dims@),
        shape_well_formed(dims@, sh@),
    ensures
        res is Some ==> {
            let sz_min = res->Some_0;
            sz_min >= 1 && forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> positive(shape(sh@, dim_env)) && (sz_min as nat)
                    <= size(shape(sh@, dim_env))
        },
{
    let mut mins: Vec<u64> = Vec::with_capacity(sh.len());
    let mut i = 0;
    while i < sh.len()
        invariant
            dims_wf(dims@),
            shape_well_formed(dims@, sh@),
            i <= sh.len(),
            mins.len() == i,
            forall|k: int|
                0 <= k < i ==> {
                    let m = #[trigger] mins@[k];
                    1 <= m && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> m as int <= extent(sh@[k], dim_env)
                },
        decreases sh.len() - i,
    {
        let (lo, _) = eval_extent_bounds(dims, &sh[i])?;
        mins.push(lo);
        i += 1;
    }
    let mut prod: u128 = 1;
    let mut j = sh.len();
    while j > 0
        invariant
            0 <= j <= sh.len(),
            mins.len() == sh.len(),
            prod >= 1,
            forall|k: int|
                0 <= k < sh.len() ==> {
                    let m = #[trigger] mins@[k];
                    1 <= m && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> m as int <= extent(sh@[k], dim_env)
                },
            forall|dim_env: spec_fn(u32) -> int|
                dim_env_ok(dims@, dim_env) ==> (prod as nat) <= size(
                    shape(sh@, dim_env).skip(j as int),
                ),
        decreases j,
    {
        j -= 1;
        let next_prod = prod.checked_mul(mins[j] as u128)?;
        proof {
            assert(next_prod >= 1) by (nonlinear_arith)
                requires
                    prod >= 1,
                    mins@[j as int] >= 1,
                    next_prod == prod * (mins@[j as int] as u128),
            ;
            assert forall|dim_env: spec_fn(u32) -> int| dim_env_ok(dims@, dim_env) implies (
            next_prod as nat) <= size(shape(sh@, dim_env).skip(j as int)) by {
                let s = shape(sh@, dim_env);
                let sj = s.skip(j as int);
                assert(sj.len() > 0 && sj[0] == s[j as int]);
                assert(sj.skip(1) =~= s.skip((j + 1) as int));
                assert(size(sj) == (sj[0] as nat) * size(sj.skip(1)));
                assert((mins@[j as int] as nat) <= (sj[0] as nat));
                assert((prod as nat) <= size(sj.skip(1)));
                assert((prod as nat) * (mins@[j as int] as nat) <= (sj[0] as nat) * size(
                    sj.skip(1),
                )) by (nonlinear_arith)
                    requires
                        (mins@[j as int] as nat) <= (sj[0] as nat),
                        (prod as nat) <= size(sj.skip(1)),
                ;
            };
        }
        prod = next_prod;
    }
    proof {
        assert forall|dim_env: spec_fn(u32) -> int| dim_env_ok(dims@, dim_env) implies positive(
            shape(sh@, dim_env),
        ) && (prod as nat) <= size(shape(sh@, dim_env)) by {
            let s = shape(sh@, dim_env);
            assert(s.skip(0) =~= s);
            assert forall|k: int| 0 <= k < s.len() implies #[trigger] s[k] > 0 by {
                assert(mins@[k] >= 1);
            };
        };
    }
    Some(prod)
}

fn build_coord_bounds(dims: &Vec<DimBound>, sh: &Vec<Extent>) -> (res: Option<Vec<AbsInt>>)
    requires
        dims_wf(dims@),
        shape_well_formed(dims@, sh@),
    ensures
        res is Some ==> {
            let b = res->Some_0@;
            b.len() == sh@.len() && forall|dim_env: spec_fn(u32) -> int, p: Shape|
                dim_env_ok(dims@, dim_env) && inside(shape(sh@, dim_env), p) ==> coord_bounds_sound(
                    b,
                    p,
                )
        },
{
    let mut bounds: Vec<AbsInt> = Vec::with_capacity(sh.len());
    let mut a = 0;
    while a < sh.len()
        invariant
            dims_wf(dims@),
            shape_well_formed(dims@, sh@),
            a <= sh.len(),
            bounds.len() == a,
            forall|k: int|
                0 <= k < a ==> {
                    let ab = #[trigger] bounds@[k];
                    ab.lo == 0 && forall|dim_env: spec_fn(u32) -> int|
                        dim_env_ok(dims@, dim_env) ==> extent(sh@[k], dim_env) <= (ab.hi as int) + 1
                },
        decreases sh.len() - a,
    {
        let (_, hi) = eval_extent_bounds(dims, &sh[a])?;
        bounds.push(AbsInt { lo: 0, hi: (hi as i128) - 1 });
        a += 1;
    }
    Some(bounds)
}

// ============================================================================
// Sum-Reduction Step Proofs
// ============================================================================
proof fn lemma_abs_sum_step_add(
    b: AbsReal,
    n: int,
    acc_c: Value,
    acc_i: Value,
    tc: Value,
    ti: Value,
)
    requires
        n >= 1,
        abs_sum_scaled(b, n, acc_c, acc_i),
        abs_real_sound(b, tc, ti),
    ensures
        abs_sum_scaled(
            b,
            n + 1,
            combine_reduce(ReduceKind::Sum, acc_c, tc),
            combine_reduce(ReduceKind::Sum, acc_i, ti),
        ),
{
    let qac = Quantity::read(acc_c)->Some_0;
    let qai = Quantity::read(acc_i)->Some_0;
    let qtc = Quantity::read(tc)->Some_0;
    let qti = Quantity::read(ti)->Some_0;
    agreement::lemma_binary(BinaryOp::Add, acc_c, tc);
    agreement::lemma_binary(BinaryOp::Add, acc_i, ti);
    let qc = Quantity { x: qac.x.add(qtc.x), mag: qac.mag.add(qtc.mag) };
    let qi = Quantity { x: qai.x.add(qti.x), mag: qai.mag.add(qti.mag) };
    lemma_add(qac.x, qtc.x);
    lemma_add(qac.mag, qtc.mag);
    lemma_add(qai.x, qti.x);
    lemma_add(qai.mag, qti.mag);
    lemma_abs(qac.x);
    lemma_abs(qtc.x);
    lemma_abs(qai.x);
    lemma_abs(qti.x);
    lemma_cut_abs_triangle(qac.x, qtc.x);
    lemma_cut_abs_triangle(qai.x, qti.x);
    lemma_add_order(qac.x.abs(), qac.mag, qtc.x.abs());
    lemma_add_order(qtc.x.abs(), qtc.mag, qac.mag);
    lemma_add(qtc.x.abs(), qac.mag);
    lemma_add(qtc.mag, qac.mag);
    lemma_add_order(qai.x.abs(), qai.mag, qti.x.abs());
    lemma_add_order(qti.x.abs(), qti.mag, qai.mag);
    lemma_add(qti.x.abs(), qai.mag);
    lemma_add(qti.mag, qai.mag);
    quantity_proofs::lemma_value(qc);
    quantity_proofs::lemma_value(qi);
    let nr = n as real;
    let n1r = (n + 1) as real;
    let lo = real_dy(b.env.ideal_lo);
    let hi = real_dy(b.env.ideal_hi);
    let mh = real_dy(b.env.mag_hi);
    let cmh = real_dy(b.conc_mag_hi);
    let err = real_dy(b.env.max_abs_err);
    assert(nr * lo + lo == n1r * lo && nr * hi + hi == n1r * hi && nr * mh + mh == n1r * mh && nr
        * cmh + cmh == n1r * cmh && nr * err + err == n1r * err) by (nonlinear_arith)
        requires
            n1r == nr + 1real,
    ;
    lemma_cut_in_range_iff(qai.x, nr * lo, nr * hi);
    lemma_cut_in_range_iff(qti.x, lo, hi);
    cut_proofs::lemma_point(nr * lo);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(nr * hi);
    cut_proofs::lemma_point(hi);
    cut_proofs::lemma_point(n1r * lo);
    cut_proofs::lemma_point(n1r * hi);
    lemma_add_order(Cut::point(nr * lo), qai.x, Cut::point(lo));
    lemma_add_order(Cut::point(lo), qti.x, qai.x);
    lemma_add(Cut::point(lo), qai.x);
    lemma_add(qti.x, qai.x);
    lemma_add_points(nr * lo, lo);
    lemma_add_order(qai.x, Cut::point(nr * hi), qti.x);
    lemma_add_order(qti.x, Cut::point(hi), Cut::point(nr * hi));
    lemma_add(qti.x, Cut::point(nr * hi));
    lemma_add(Cut::point(hi), Cut::point(nr * hi));
    lemma_add_points(nr * hi, hi);
    lemma_cut_in_range_iff(qi.x, n1r * lo, n1r * hi);
    lemma_cut_in_range_iff(qti.mag, 0real, mh);
    cut_proofs::lemma_point(nr * mh);
    cut_proofs::lemma_point(mh);
    lemma_add_order(qai.mag, Cut::point(nr * mh), qti.mag);
    lemma_add_order(qti.mag, Cut::point(mh), Cut::point(nr * mh));
    lemma_add(qti.mag, Cut::point(nr * mh));
    lemma_add(Cut::point(mh), Cut::point(nr * mh));
    lemma_add_points(nr * mh, mh);
    cut_proofs::lemma_point(nr * cmh);
    cut_proofs::lemma_point(cmh);
    lemma_add_order(qac.mag, Cut::point(nr * cmh), qtc.mag);
    lemma_add_order(qtc.mag, Cut::point(cmh), Cut::point(nr * cmh));
    lemma_add(qtc.mag, Cut::point(nr * cmh));
    lemma_add(Cut::point(cmh), Cut::point(nr * cmh));
    lemma_add_points(nr * cmh, cmh);
    lemma_neg(qai.x);
    lemma_neg(qti.x);
    lemma_add(qai.x.neg(), qti.x.neg());
    lemma_neg_add(qai.x, qti.x);
    lemma_sub(qac.x, qai.x);
    lemma_sub(qtc.x, qti.x);
    lemma_add_assoc(qac.x, qtc.x, qai.x.neg().add(qti.x.neg()));
    lemma_add_assoc(qtc.x, qai.x.neg(), qti.x.neg());
    lemma_add(qtc.x, qai.x.neg());
    lemma_add_assoc(qai.x.neg(), qtc.x, qti.x.neg());
    lemma_add_assoc(qac.x, qai.x.neg(), qtc.x.add(qti.x.neg()));
    assert(qc.x.sub(qi.x) == qac.x.sub(qai.x).add(qtc.x.sub(qti.x)));
    lemma_cut_abs_triangle(qac.x.sub(qai.x), qtc.x.sub(qti.x));
    lemma_abs(qac.x.sub(qai.x));
    lemma_abs(qtc.x.sub(qti.x));
    cut_proofs::lemma_point(nr * err);
    cut_proofs::lemma_point(err);
    lemma_add_order(qac.x.sub(qai.x).abs(), Cut::point(nr * err), qtc.x.sub(qti.x).abs());
    lemma_add_order(qtc.x.sub(qti.x).abs(), Cut::point(err), Cut::point(nr * err));
    lemma_add(qtc.x.sub(qti.x).abs(), Cut::point(nr * err));
    lemma_add(Cut::point(err), Cut::point(nr * err));
    lemma_add_points(nr * err, err);
}

proof fn lemma_eval_steps_abs_sum(
    s: &OpSpec,
    cinp: &InputState,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    lc: Seq<Value>,
    li: Seq<Value>,
    body: ValueId,
    i: int,
    hi: int,
    n_so_far: int,
    acc_c: Value,
    acc_i: Value,
    b: AbsReal,
)
    requires
        i <= hi,
        n_so_far >= 1,
        abs_sum_scaled(b, n_so_far, acc_c, acc_i),
        forall|k: int|
            i <= k < hi ==> abs_real_sound(
                b,
                eval_node(s, s.math.nodes@, cinp, coords, seq![Value::Int(k)] + lc, &body),
                eval_node_ideal(
                    s,
                    s.math.nodes@,
                    cinp.dims,
                    cinp.scalar_bits,
                    ideal_bufs,
                    coords,
                    seq![Value::Int(k)] + li,
                    &body,
                ),
            ),
    ensures
        abs_sum_scaled(
            b,
            n_so_far + (hi - i),
            eval_steps(
                s,
                s.math.nodes@,
                cinp,
                coords,
                lc,
                Some(ReduceKind::Sum),
                body,
                i,
                hi,
                acc_c,
            ),
            eval_steps_ideal(
                s,
                s.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                ideal_bufs,
                coords,
                li,
                Some(ReduceKind::Sum),
                body,
                i,
                hi,
                acc_i,
            ),
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let tc = eval_node(s, s.math.nodes@, cinp, coords, seq![Value::Int(i)] + lc, &body);
        let ti = eval_node_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            seq![Value::Int(i)] + li,
            &body,
        );
        assert(abs_real_sound(b, tc, ti));
        lemma_abs_val_valid(AbsVal::Real(b), tc, ti);
        lemma_abs_sum_step_add(b, n_so_far, acc_c, acc_i, tc, ti);
        let next_c = combine_reduce(ReduceKind::Sum, acc_c, tc);
        let next_i = combine_reduce(ReduceKind::Sum, acc_i, ti);
        lemma_abs_sum_scaled_valid(b, n_so_far + 1, next_c, next_i);
        assert(eval_steps(
            s,
            s.math.nodes@,
            cinp,
            coords,
            lc,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_c,
        ) == eval_steps(
            s,
            s.math.nodes@,
            cinp,
            coords,
            lc,
            Some(ReduceKind::Sum),
            body,
            i + 1,
            hi,
            next_c,
        ));
        assert(eval_steps_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        ) == eval_steps_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i + 1,
            hi,
            next_i,
        ));
        lemma_eval_steps_abs_sum(
            s,
            cinp,
            ideal_bufs,
            coords,
            lc,
            li,
            body,
            i + 1,
            hi,
            n_so_far + 1,
            next_c,
            next_i,
            b,
        );
    }
}

proof fn lemma_eval_steps_abs_sum_ideal(
    s: &OpSpec,
    cdims: spec_fn(u32) -> int,
    csc: spec_fn(u32) -> int,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    li: Seq<Value>,
    body: ValueId,
    i: int,
    hi: int,
    n_so_far: int,
    acc_c: Value,
    acc_i: Value,
    b: AbsReal,
)
    requires
        i <= hi,
        n_so_far >= 1,
        abs_sum_scaled(b, n_so_far, acc_c, acc_i),
        forall|k: int|
            i <= k < hi ==> abs_val_ideal_sound(
                AbsVal::Real(b),
                eval_node_ideal(
                    s,
                    s.math.nodes@,
                    cdims,
                    csc,
                    ideal_bufs,
                    coords,
                    seq![Value::Int(k)] + li,
                    &body,
                ),
            ),
    ensures
        exists|res_c: Value| #[trigger]
            abs_sum_scaled(
                b,
                n_so_far + (hi - i),
                res_c,
                eval_steps_ideal(
                    s,
                    s.math.nodes@,
                    cdims,
                    csc,
                    ideal_bufs,
                    coords,
                    li,
                    Some(ReduceKind::Sum),
                    body,
                    i,
                    hi,
                    acc_i,
                ),
            ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i >= hi {
        let res_i = eval_steps_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        );
        assert(abs_sum_scaled(b, n_so_far + (hi - i), acc_c, res_i));
    } else {
        let ti = eval_node_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            seq![Value::Int(i)] + li,
            &body,
        );
        let tc = lemma_extract_abs_real_witness(b, ti);
        lemma_abs_val_valid(AbsVal::Real(b), tc, ti);
        lemma_abs_sum_step_add(b, n_so_far, acc_c, acc_i, tc, ti);
        let next_c = combine_reduce(ReduceKind::Sum, acc_c, tc);
        let next_i = combine_reduce(ReduceKind::Sum, acc_i, ti);
        lemma_abs_sum_scaled_valid(b, n_so_far + 1, next_c, next_i);
        lemma_eval_steps_abs_sum_ideal(
            s,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            body,
            i + 1,
            hi,
            n_so_far + 1,
            next_c,
            next_i,
            b,
        );
        let res_i = eval_steps_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        );
        let rc = choose|rc: Value| #[trigger]
            abs_sum_scaled(b, (n_so_far + 1) + (hi - (i + 1)), rc, res_i);
        assert(abs_sum_scaled(b, n_so_far + (hi - i), rc, res_i));
    }
}

// ============================================================================
// Abstract Expression Evaluator (`eval_abs_node` and Per-Form Helpers)
// ============================================================================
fn eval_abs_scalar(ref_spec: &OpSpec, graph: &GraphSpec, ci: usize, id: u32) -> (res: Option<
    AbsVal,
>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
    ensures
        res is Some ==> {
            let call = &graph.calls@[ci as int];
            &&& (id as int) < call.spec.domain.scalars@.len()
            &&& forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> {
                    let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
                    let v = decode_bits_value(call.spec.domain.scalars@[id as int].dtype, bits);
                    abs_val_sound(res->Some_0, v, v) && abs_val_ideal_sound(res->Some_0, v)
                }
        },
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let si = id as usize;
    if si >= call.spec.domain.scalars.len() {
        return None;
    }
    let sc = call.spec.domain.scalars[si];
    if is_integer_storage(sc.dtype) {
        return None;
    }
    let (lo, hi) = if let Some(r) = sc.value_range {
        (r.lo, r.hi)
    } else if is_acc_float_storage(sc.dtype) {
        let mf = match sc.dtype {
            Storage::F32 => CoreDy { m: 16777215, e: 104 },
            Storage::Bf16 => CoreDy { m: 255, e: 120 },
            _ => CoreDy { m: 2047, e: 5 },
        };
        (CoreDy { m: -mf.m, e: mf.e }, mf)
    } else {
        return None;
    };
    let mag = dy_range_abs_max(lo, hi)?;
    let z = core_dy_zero();
    let env = make_flat_env(lo, hi, mag, z);
    let ar = AbsReal { env, conc_mag_hi: mag, exact_zero_err: true };
    proof {
        lemma_abs_max_ge_bounds(lo, hi, mag);
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
            let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
            let v = decode_bits_value(sc.dtype, bits);
            abs_real_sound(ar, v, v) && abs_val_ideal_sound(AbsVal::Real(ar), v)
        } by {
            let rs = call.binding.scalars@[si as int];
            assert(scalar_input_ok(ref_spec, &inp, rs as int));
            let bits = call_ideal_scalars(graph, &inp, ci as int)(id);
            let x = sc.dtype.decode(bits);
            if sc.value_range is None {
                lemma_float_finite_bounded(sc.dtype, bits);
                lemma_neg_dy_real(acc_float_max_finite_dy(sc.dtype), lo);
            }
            lemma_exact_point_abs_real_sound(x, lo, hi, mag, env);
            lemma_witness_abs_real_ideal(ar, Value::Real(exact(x)), Value::Real(exact(x)));
        };
    }
    Some(AbsVal::Real(ar))
}

fn eval_abs_to_real(ai: AbsInt) -> (res: Option<AbsVal>)
    ensures
        res is Some ==> forall|vc: Value, vi: Value|
            abs_val_sound(AbsVal::Int(ai), vc, vi) ==> abs_val_sound(
                res->Some_0,
                eval_unary(UnaryOp::ToReal, vc),
                eval_unary(UnaryOp::ToReal, vi),
            ),
        res is Some ==> forall|vi: Value|
            abs_val_ideal_sound(AbsVal::Int(ai), vi) ==> abs_val_ideal_sound(
                res->Some_0,
                eval_unary(UnaryOp::ToReal, vi),
            ),
{
    if ai.lo > ai.hi || ai.lo < i64::MIN as i128 || ai.hi > i64::MAX as i128 {
        return None;
    }
    let lo = core_dy_from_int(ai.lo as i64);
    let hi = core_dy_from_int(ai.hi as i64);
    let mag = dy_range_abs_max(lo, hi)?;
    let z = core_dy_zero();
    let env = make_flat_env(lo, hi, mag, z);
    let ar = AbsReal { env, conc_mag_hi: mag, exact_zero_err: true };
    proof {
        lemma2_to64();
        value_proofs::lemma_dy_scale(lo);
        value_proofs::lemma_dy_scale(hi);
        assert(real_dy(lo) == ai.lo as real && real_dy(hi) == ai.hi as real) by (nonlinear_arith)
            requires
                two(0) == 1real,
                real_dy(lo) == (ai.lo as real) * two(0),
                real_dy(hi) == (ai.hi as real) * two(0),
        ;
        lemma_abs_max_ge_bounds(lo, hi, mag);
        assert forall|v: Value| abs_val_ideal_sound(AbsVal::Int(ai), v) implies abs_real_sound(
            ar,
            eval_unary(UnaryOp::ToReal, v),
            eval_unary(UnaryOp::ToReal, v),
        ) && abs_val_ideal_sound(AbsVal::Real(ar), eval_unary(UnaryOp::ToReal, v)) by {
            if let Value::Int(i) = v {
                lemma_exact_point_abs_real_sound(i as real, lo, hi, mag, env);
                lemma_witness_abs_real_ideal(
                    ar,
                    eval_unary(UnaryOp::ToReal, v),
                    eval_unary(UnaryOp::ToReal, v),
                );
            }
        };
        assert forall|vc: Value, vi: Value|
            abs_val_sound(AbsVal::Int(ai), vc, vi) implies abs_val_sound(
            AbsVal::Real(ar),
            eval_unary(UnaryOp::ToReal, vc),
            eval_unary(UnaryOp::ToReal, vi),
        ) by {
            assert(vc == vi && abs_val_ideal_sound(AbsVal::Int(ai), vi));
        };
    }
    Some(AbsVal::Real(ar))
}

fn eval_abs_read(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
        || !matches!(call.spec.effects.access[b], Access::In | Access::InOut) || is_integer_storage(
        call.spec.domain.buffers[b].dtype,
    ) {
        return None;
    }
    let Some(AbsVal::Int(idx_b)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        coord_bounds,
        abs_locals,
        index,
    ) else {
        return None;
    };
    let sz_min = eval_shape_size_min(&call.spec.domain.dims, &call.spec.domain.buffers[b].shape)?;
    if idx_b.lo < 0 || (idx_b.hi as u128) >= sz_min {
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
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
                li,
            ) implies {
            let cinp = call_input_state(ref_spec, graph, &inp, &mem, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_sound(
                AbsVal::Real(ar),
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
                li,
            ) implies {
            let cdims = call_ideal_dims(graph, &inp, ci as int);
            let csc = call_ideal_scalars(graph, &inp, ci as int);
            let cbufs = call_ideal_bufs(graph, &ideal_mem, ci as int);
            abs_val_ideal_sound(
                AbsVal::Real(ar),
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
            if let Value::Int(idx) = iv_idx {
                lemma_coord_inside(sh, idx);
                let p = coord(sh, idx);
                let val_i = ((ideal_mem.tensors)(sid as u32).at)(p);
                lemma_ideal_slot_abs_witness(tr, ideal_mag, conc_mag_hi, val_i);
            }
        };
    }
    Some(AbsVal::Real(ar))
}

fn eval_abs_unary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    e: ValueId,
    unary_op: UnaryOp,
    arg: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Unary { unary_op, arg }),
        before(arg, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
    let av = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, arg)?;
    match (unary_op, av) {
        (UnaryOp::Neg, AbsVal::Real(r)) => {
            let out = abs_real_neg(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Neg, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Neg, vc),
                        eval_unary(UnaryOp::Neg, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::Abs, AbsVal::Real(r)) => {
            let out = abs_real_abs(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Abs, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Abs, vc),
                        eval_unary(UnaryOp::Abs, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::Rsqrt, AbsVal::Real(r)) => {
            let out = abs_real_rsqrt(r)?;
            proof {
                assert forall|vi: Value|
                    abs_val_ideal_sound(AbsVal::Real(r), vi) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_unary(UnaryOp::Rsqrt, vi),
                ) by {
                    let vc = lemma_extract_abs_real_witness(r, vi);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_unary(UnaryOp::Rsqrt, vc),
                        eval_unary(UnaryOp::Rsqrt, vi),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (UnaryOp::ToReal, AbsVal::Int(ai)) => eval_abs_to_real(ai),
        _ => None,
    }
}

fn eval_abs_binary(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Binary {
            binary_op,
            lhs,
            rhs,
        }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
    let lv = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, lhs)?;
    let rv = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, rhs)?;
    match (binary_op, lv, rv) {
        (BinaryOp::Add, AbsVal::Int(a), AbsVal::Int(b)) => {
            let lo = a.lo.checked_add(b.lo)?;
            let hi = a.hi.checked_add(b.hi)?;
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Sub, AbsVal::Int(a), AbsVal::Int(b)) => {
            let lo = a.lo.checked_sub(b.hi)?;
            let hi = a.hi.checked_sub(b.lo)?;
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Mul, AbsVal::Int(a), AbsVal::Int(b)) if a.lo >= 0 && b.lo >= 0 => {
            let lo = a.lo.checked_mul(b.lo)?;
            let hi = a.hi.checked_mul(b.hi)?;
            proof {
                assert forall|vx: Value, vy: Value|
                    abs_val_ideal_sound(AbsVal::Int(a), vx) && abs_val_ideal_sound(
                        AbsVal::Int(b),
                        vy,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Int(AbsInt { lo, hi }),
                    eval_binary(BinaryOp::Mul, vx, vy),
                ) by {
                    if let (Value::Int(x), Value::Int(y)) = (vx, vy) {
                        assert((a.lo as int) * (b.lo as int) <= x * y && x * y <= (a.hi as int) * (
                        b.hi as int)) by (nonlinear_arith)
                            requires
                                0 <= a.lo as int <= x <= a.hi as int,
                                0 <= b.lo as int <= y <= b.hi as int,
                        ;
                    }
                };
            }
            Some(AbsVal::Int(AbsInt { lo, hi }))
        },
        (BinaryOp::Add, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_add(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Add, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Add, vc1, vc2),
                        eval_binary(BinaryOp::Add, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (BinaryOp::Sub, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_sub(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Sub, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Sub, vc1, vc2),
                        eval_binary(BinaryOp::Sub, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        (BinaryOp::Mul, AbsVal::Real(a), AbsVal::Real(b)) => {
            if lhs.node == rhs.node && lhs.output == rhs.output {
                let out = abs_real_square(a)?;
                proof {
                    assert forall|vi: Value|
                        abs_val_ideal_sound(AbsVal::Real(a), vi) implies abs_val_ideal_sound(
                        AbsVal::Real(out),
                        eval_binary(BinaryOp::Mul, vi, vi),
                    ) by {
                        let vc = lemma_extract_abs_real_witness(a, vi);
                        lemma_witness_abs_real_ideal(
                            out,
                            eval_binary(BinaryOp::Mul, vc, vc),
                            eval_binary(BinaryOp::Mul, vi, vi),
                        );
                    };
                }
                Some(AbsVal::Real(out))
            } else {
                let out = abs_real_mul(a, b)?;
                proof {
                    assert forall|vi1: Value, vi2: Value|
                        abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                            AbsVal::Real(b),
                            vi2,
                        ) implies abs_val_ideal_sound(
                        AbsVal::Real(out),
                        eval_binary(BinaryOp::Mul, vi1, vi2),
                    ) by {
                        let vc1 = lemma_extract_abs_real_witness(a, vi1);
                        let vc2 = lemma_extract_abs_real_witness(b, vi2);
                        lemma_witness_abs_real_ideal(
                            out,
                            eval_binary(BinaryOp::Mul, vc1, vc2),
                            eval_binary(BinaryOp::Mul, vi1, vi2),
                        );
                    };
                }
                Some(AbsVal::Real(out))
            }
        },
        (BinaryOp::Div, AbsVal::Real(a), AbsVal::Real(b)) => {
            let out = abs_real_div_pos(a, b)?;
            proof {
                assert forall|vi1: Value, vi2: Value|
                    abs_val_ideal_sound(AbsVal::Real(a), vi1) && abs_val_ideal_sound(
                        AbsVal::Real(b),
                        vi2,
                    ) implies abs_val_ideal_sound(
                    AbsVal::Real(out),
                    eval_binary(BinaryOp::Div, vi1, vi2),
                ) by {
                    let vc1 = lemma_extract_abs_real_witness(a, vi1);
                    let vc2 = lemma_extract_abs_real_witness(b, vi2);
                    lemma_witness_abs_real_ideal(
                        out,
                        eval_binary(BinaryOp::Div, vc1, vc2),
                        eval_binary(BinaryOp::Div, vi1, vi2),
                    );
                };
            }
            Some(AbsVal::Real(out))
        },
        _ => None,
    }
}

fn eval_abs_reduce(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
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
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
        coord_bounds,
        abs_locals,
        lo,
    ) else {
        return None;
    };
    let Some(AbsVal::Int(hi_b)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        coord_bounds,
        abs_locals,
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
    let ghost orig = abs_locals@;
    abs_locals.push(AbsVal::Int(AbsInt { lo: lo_b.lo, hi: idx_hi }));
    let b_opt = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, body);
    let _ = abs_locals.pop();
    assert(abs_locals@ =~= orig);
    let Some(AbsVal::Real(abs_b)) = b_opt else {
        return None;
    };
    let out = abs_real_sum_repeat(abs_b, k_min_i as u64, k_max_i as u64)?;
    proof {
        let call = &graph.calls@[ci as int];
        assert forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                orig,
                lc,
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
            let vl = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &lo);
            let vh = eval_node(&call.spec, call.spec.math.nodes@, &cinp, coords, lc, &hi);
            if let (Value::Int(l), Value::Int(h)) = (vl, vh) {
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                orig,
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

fn eval_abs_let(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    e: ValueId,
    value: ValueId,
    body: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
        graph.calls@[ci as int].spec.math.nodes@[e.node as int] == (Expr::Let { value, body }),
        before(value, e.node as int),
        before(body, e.node as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
    let vv = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, value)?;
    let ghost orig = abs_locals@;
    abs_locals.push(vv);
    let bv = eval_abs_node(ref_spec, graph, ci, tracks, coord_bounds, abs_locals, body);
    let _ = abs_locals.pop();
    assert(abs_locals@ =~= orig);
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
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                orig,
                lc,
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
        };
        assert forall|inp: InputState, ideal_mem: IdealMem, coords: Seq<int>, li: Seq<Value>|
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                orig,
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
        };
    }
    Some(res_v)
}

fn eval_abs_node(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &Vec<Option<SlotTrack>>,
    coord_bounds: &Vec<AbsInt>,
    abs_locals: &mut Vec<AbsVal>,
    e: ValueId,
) -> (res: Option<AbsVal>)
    requires
        graph_well_formed(ref_spec, graph),
        ci < graph.calls@.len(),
        tracks@.len() == graph.slots@.len(),
        before(e, graph.calls@[ci as int].spec.math.nodes@.len() as int),
    ensures
        final(abs_locals)@ == old(abs_locals)@,
        res is Some ==> forall|
            inp: InputState,
            mem: GraphMem,
            ideal_mem: IdealMem,
            coords: Seq<int>,
            lc: Seq<Value>,
            li: Seq<Value>,
        |
            call_eval_env_valid(ref_spec, graph, ci as int, &inp, &mem, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_sound(
                old(abs_locals)@,
                lc,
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
            ideal_eval_env_valid(ref_spec, graph, ci as int, &inp, &ideal_mem, tracks@)
                && coord_bounds_sound(coord_bounds@, coords) && abs_locals_ideal_sound(
                old(abs_locals)@,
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
    decreases e.node, 1nat,
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    let op = call.spec.math.nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::IntLit { int_val } => {
            let v = int_val as i128;
            Some(AbsVal::Int(AbsInt { lo: v, hi: v }))
        },
        Expr::RealLit { real_val } => {
            let ar = abs_real_point(real_val)?;
            proof {
                let v = Value::Real(exact(real_dy(real_val)));
                lemma_witness_abs_real_ideal(ar, v, v);
            }
            Some(AbsVal::Real(ar))
        },
        Expr::Dim { id } => {
            let d = id as usize;
            if d < call.spec.domain.dims.len() {
                let b = call.spec.domain.dims[d];
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                        let v = call_ideal_dims(graph, &inp, ci as int)(id);
                        b.min as int <= v && v <= b.max as int
                    } by {
                        lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
                        let di = id as int;
                        assert(di as u32 == id);
                    };
                }
                Some(AbsVal::Int(AbsInt { lo: b.min as i128, hi: b.max as i128 }))
            } else {
                None
            }
        },
        Expr::Coord { axis } => {
            let a = axis as usize;
            if a < coord_bounds.len() {
                Some(AbsVal::Int(coord_bounds[a]))
            } else {
                None
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < abs_locals.len() {
                let av = abs_locals[abs_locals.len() - 1 - d];
                proof {
                    assert forall|lc: Seq<Value>, li: Seq<Value>|
                        abs_locals_sound(abs_locals@, lc, li) implies abs_val_sound(
                        av,
                        lc[d as int],
                        li[d as int],
                    ) by {
                        assert(abs_locals@[abs_locals@.len() - 1 - (d as int)] == av);
                    };
                    assert forall|li: Seq<Value>|
                        abs_locals_ideal_sound(abs_locals@, li) implies abs_val_ideal_sound(
                        av,
                        li[d as int],
                    ) by {
                        assert(abs_locals@[abs_locals@.len() - 1 - (d as int)] == av);
                    };
                }
                Some(av)
            } else {
                None
            }
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < call.spec.domain.buffers.len() && a < call.spec.domain.buffers[b].shape.len() {
                let (lo, hi) = eval_extent_bounds(
                    &call.spec.domain.dims,
                    &call.spec.domain.buffers[b].shape[a],
                )?;
                proof {
                    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
                        let cdims = call_ideal_dims(graph, &inp, ci as int);
                        let sh = shape(call.spec.domain.buffers@[b as int].shape@, cdims);
                        lo as int <= sh[a as int] && sh[a as int] <= hi as int
                    } by {
                        lemma_call_ideal_dims_ok(ref_spec, graph, ci as int, &inp);
                    };
                }
                Some(AbsVal::Int(AbsInt { lo: lo as i128, hi: hi as i128 }))
            } else {
                None
            }
        },
        Expr::Scalar { id } => eval_abs_scalar(ref_spec, graph, ci, id),
        Expr::Read { buf, index } => eval_abs_read(
            ref_spec,
            graph,
            ci,
            tracks,
            coord_bounds,
            abs_locals,
            e,
            buf,
            index,
        ),
        Expr::Unary { unary_op, arg } => eval_abs_unary(
            ref_spec,
            graph,
            ci,
            tracks,
            coord_bounds,
            abs_locals,
            e,
            unary_op,
            arg,
        ),
        Expr::Binary { binary_op, lhs, rhs } => eval_abs_binary(
            ref_spec,
            graph,
            ci,
            tracks,
            coord_bounds,
            abs_locals,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::Reduce { kind, lo, hi, body } => eval_abs_reduce(
            ref_spec,
            graph,
            ci,
            tracks,
            coord_bounds,
            abs_locals,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => eval_abs_let(
            ref_spec,
            graph,
            ci,
            tracks,
            coord_bounds,
            abs_locals,
            e,
            value,
            body,
        ),
        _ => None,
    }
}

// ============================================================================
// Step-Wise Helpers for `check_graph_numerics` (1-Line Loop Bodies)
// ============================================================================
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

fn init_slot_tracks(ref_spec: &OpSpec, graph: &GraphSpec) -> (res: Result<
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

proof fn lemma_call_input_valid_step(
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

fn check_call_inputs(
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

fn eval_one_call_output(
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
    let Some(AbsVal::Real(abs_z)) = eval_abs_node(
        ref_spec,
        graph,
        ci,
        tracks,
        &cbounds,
        &mut abs_locals,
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

proof fn lemma_advance_ideal_tracks(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci, prev_tracks),
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|s: int|
            0 <= s < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != s)
                ==> #[trigger] new_tracks[s] == prev_tracks[s],
    ensures
        forall|inp: InputState|
            input_valid(ref_spec, &inp) ==> ideal_tracks_sound_at(
                ref_spec,
                graph,
                &inp,
                &eval_graph_ideal(ref_spec, graph, &inp, ci + 1),
                new_tracks,
            ),
{
    let call = &graph.calls@[ci];
    assert(call_well_formed(ref_spec, graph, ci));
    let next_ci = ci + 1;
    assert forall|inp: InputState| input_valid(ref_spec, &inp) implies ideal_tracks_sound_at(
        ref_spec,
        graph,
        &inp,
        &eval_graph_ideal(ref_spec, graph, &inp, next_ci),
        new_tracks,
    ) by {
        let prev_ideal = eval_graph_ideal(ref_spec, graph, &inp, ci);
        let next_ideal = eval_graph_ideal(ref_spec, graph, &inp, next_ci);
        assert(ideal_eval_env_valid(ref_spec, graph, ci, &inp, &prev_ideal, prev_tracks));
        reveal(ideal_tracks_sound_at);
        assert forall|s: int| 0 <= s < graph.slots@.len() implies ideal_slot_sound_one(
            ref_spec,
            graph,
            &inp,
            &next_ideal,
            s,
            #[trigger] new_tracks[s],
        ) by {
            assert(ideal_slot_sound_one(ref_spec, graph, &inp, &prev_ideal, s, prev_tracks[s]));
            match call_writes_slot(call, s as u32) {
                Some(ko) => {
                    assert(call_output_update_ok(
                        ref_spec,
                        graph,
                        ci,
                        ko,
                        prev_tracks,
                        updates[ko].0,
                        updates[ko].1,
                    ));
                    assert(updates[ko].0 == s as usize);
                    assert(new_tracks[s] == Some(updates[ko].1));
                    assert(positive(slot_shape(ref_spec, graph, &inp, s)));
                },
                None => {
                    assert forall|j: int| 0 <= j < updates.len() implies (#[trigger] updates[j]).0
                        != s by {
                        let o_j = call.spec.math.outputs@[j];
                        assert(call.binding.buffers@[o_j.target as int] != s as u32);
                    };
                    assert(new_tracks[s] == prev_tracks[s]);
                },
            }
        };
    };
}

proof fn lemma_advance_concrete_slot_one(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
    prev_mem: &GraphMem,
    prev_ideal: &IdealMem,
    exec: &Execution,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
    s: int,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        0 <= s < graph.slots@.len(),
        call_eval_env_valid(ref_spec, graph, ci, inp, prev_mem, prev_ideal, prev_tracks),
        run_obligations(
            &graph.calls@[ci].spec,
            &call_input_state(ref_spec, graph, inp, prev_mem, ci),
            exec,
        ),
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|k: int|
            0 <= k < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != k)
                ==> #[trigger] new_tracks[k] == prev_tracks[k],
    ensures
        slot_track_sound_one(
            ref_spec,
            graph,
            inp,
            &apply_call_exec(ref_spec, graph, inp, ci, prev_mem, exec),
            &apply_call_ideal(ref_spec, graph, inp, prev_ideal, ci),
            s,
            new_tracks[s],
        ),
{
    reveal(tracks_sound_at);
    let call = &graph.calls@[ci];
    let cinp = call_input_state(ref_spec, graph, inp, prev_mem, ci);
    let next_mem = apply_call_exec(ref_spec, graph, inp, ci, prev_mem, exec);
    let next_ideal = apply_call_ideal(ref_spec, graph, inp, prev_ideal, ci);
    assert(call_well_formed(ref_spec, graph, ci));
    assert(slot_well_formed(ref_spec, graph, s));
    assert(slot_track_sound_one(ref_spec, graph, inp, prev_mem, prev_ideal, s, prev_tracks[s]));
    match call_writes_slot(call, s as u32) {
        Some(ko) => {
            assert(call_output_update_ok(
                ref_spec,
                graph,
                ci,
                ko,
                prev_tracks,
                updates[ko].0,
                updates[ko].1,
            ));
            let o_k = call.spec.math.outputs@[ko];
            assert(output_def_well_formed(&call.spec, o_k.target, &o_k.body));
            assert(out_or_inout_at(&call.spec, o_k.target as int));
            assert(call_writable_buf_for_slot(call, s as u32) == Some(o_k.target));
            assert(updates[ko].0 == s as usize);
            assert(new_tracks[s] == Some(updates[ko].1));
            if let SlotKind::State { ref_buf } = graph.slots@[s].kind {
                if null_slot_protected_at(ref_spec, ref_buf as int) {
                    assert(access_at(&call.spec, o_k.target as int) == Some(Access::InOut)
                        && null_slot_protected_at(&call.spec, o_k.target as int));
                    lemma_shape_eq(
                        graph.slots@[s].shape@,
                        ref_spec.domain.buffers@[ref_buf as int].shape@,
                        inp.dims,
                    );
                    lemma_shape_equiv_under(
                        call.spec.domain.buffers@[o_k.target as int].shape@,
                        call.binding.dims@,
                        graph.slots@[s].shape@,
                        inp.dims,
                        cinp.dims,
                    );
                    let rsh = buffer_shape(ref_spec, inp, ref_buf as int);
                    assert forall|p: Shape| inside(rsh, p) && p.len() > 0 && p[0] == 0 implies (
                    next_mem.writes)(s as u32, p) == 0nat && (next_mem.tensors)(s as u32).get(p)
                        == old_bits(inp, ref_buf as int, p) by {
                        assert((exec.writes)(o_k.target, p) == 0nat);
                        assert((exec.bits)(o_k.target, p) == old_bits(&cinp, o_k.target as int, p));
                    };
                }
            }
        },
        None => {
            assert(call_writable_buf_for_slot(call, s as u32) is None) by {
                if let Some(wb) = call_writable_buf_for_slot(call, s as u32) {
                    assert(out_or_inout_at(&call.spec, wb as int));
                    assert(exists|ko: int|
                        0 <= ko < call.spec.math.outputs@.len() && (
                        #[trigger] call.spec.math.outputs@[ko]).target == wb);
                }
            };
            assert forall|j: int| 0 <= j < updates.len() implies (#[trigger] updates[j]).0 != s by {
                let o_j = call.spec.math.outputs@[j];
                assert(call.binding.buffers@[o_j.target as int] != s as u32);
            };
            assert(new_tracks[s] == prev_tracks[s]);
        },
    }
}

proof fn lemma_advance_concrete_tracks(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci, prev_tracks),
        graph.calls@[ci].spec.domain.constraints@.len() == 0,
        forall|j: int|
            0 <= j < graph.calls@[ci].spec.domain.buffers@.len() && readable_buffer(
                &graph.calls@[ci].spec,
                j,
            ) ==> {
                let b = &graph.calls@[ci].spec.domain.buffers@[j];
                let target_sid = graph.calls@[ci].binding.buffers@[j] as int;
                &&& prev_tracks[target_sid] is Some
                &&& b.elem_invariant is None
                &&& match b.value_range {
                    None => true,
                    Some(cr) => {
                        let tr = prev_tracks[target_sid]->Some_0;
                        real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                            cr.hi,
                        )
                    },
                }
            },
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|s: int|
            0 <= s < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != s)
                ==> #[trigger] new_tracks[s] == prev_tracks[s],
    ensures
        forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(ref_spec, graph, &inp, execs, ci + 1) ==> {
                &&& forall|k: int|
                    #![trigger graph.calls@[k]]
                    0 <= k < ci + 1 ==> {
                        let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                        let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                        call_inputs_ready(graph, &mem_k, k) && input_valid(
                            &graph.calls@[k].spec,
                            &cinp,
                        )
                    }
                &&& tracks_sound_at(
                    ref_spec,
                    graph,
                    &inp,
                    &exec_graph_mem(ref_spec, graph, &inp, execs, ci + 1),
                    &eval_graph_ideal(ref_spec, graph, &inp, ci + 1),
                    new_tracks,
                )
            },
{
    let next_ci = ci + 1;
    assert forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(ref_spec, graph, &inp, execs, next_ci) implies {
        &&& forall|k: int|
            #![trigger graph.calls@[k]]
            0 <= k < next_ci ==> {
                let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                call_inputs_ready(graph, &mem_k, k) && input_valid(&graph.calls@[k].spec, &cinp)
            }
        &&& tracks_sound_at(
            ref_spec,
            graph,
            &inp,
            &exec_graph_mem(ref_spec, graph, &inp, execs, next_ci),
            &eval_graph_ideal(ref_spec, graph, &inp, next_ci),
            new_tracks,
        )
    } by {
        assert(execs_valid_prefix(ref_spec, graph, &inp, execs, ci));
        let prev_mem = exec_graph_mem(ref_spec, graph, &inp, execs, ci);
        let next_mem = exec_graph_mem(ref_spec, graph, &inp, execs, next_ci);
        let prev_ideal = eval_graph_ideal(ref_spec, graph, &inp, ci);
        let next_ideal = eval_graph_ideal(ref_spec, graph, &inp, next_ci);
        lemma_call_input_valid_step(ref_spec, graph, ci, &inp, &prev_mem, &prev_ideal, prev_tracks);
        let cinp = call_input_state(ref_spec, graph, &inp, &prev_mem, ci);
        let exec = execs[ci];
        assert(run_obligations(&graph.calls@[ci].spec, &cinp, &exec));
        assert(call_eval_env_valid(ref_spec, graph, ci, &inp, &prev_mem, &prev_ideal, prev_tracks));
        reveal(tracks_sound_at);
        assert forall|s: int| 0 <= s < graph.slots@.len() implies slot_track_sound_one(
            ref_spec,
            graph,
            &inp,
            &next_mem,
            &next_ideal,
            s,
            #[trigger] new_tracks[s],
        ) by {
            lemma_advance_concrete_slot_one(
                ref_spec,
                graph,
                ci,
                &inp,
                &prev_mem,
                &prev_ideal,
                &exec,
                prev_tracks,
                updates,
                new_tracks,
                s,
            );
        };
    };
}

proof fn lemma_advance_step_invariant(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    prev_tracks: Seq<Option<SlotTrack>>,
    updates: Seq<(usize, SlotTrack)>,
    new_tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci, prev_tracks),
        graph.calls@[ci].spec.domain.constraints@.len() == 0,
        forall|j: int|
            0 <= j < graph.calls@[ci].spec.domain.buffers@.len() && readable_buffer(
                &graph.calls@[ci].spec,
                j,
            ) ==> {
                let b = &graph.calls@[ci].spec.domain.buffers@[j];
                let target_sid = graph.calls@[ci].binding.buffers@[j] as int;
                &&& prev_tracks[target_sid] is Some
                &&& b.elem_invariant is None
                &&& match b.value_range {
                    None => true,
                    Some(cr) => {
                        let tr = prev_tracks[target_sid]->Some_0;
                        real_dy(cr.lo) <= real_dy(tr.conc_lo) && real_dy(tr.conc_hi) <= real_dy(
                            cr.hi,
                        )
                    },
                }
            },
        updates.len() == graph.calls@[ci].spec.math.outputs@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> call_output_update_ok(
                ref_spec,
                graph,
                ci,
                j,
                prev_tracks,
                (#[trigger] updates[j]).0,
                updates[j].1,
            ),
        new_tracks.len() == graph.slots@.len(),
        forall|j: int|
            0 <= j < updates.len() ==> new_tracks[(#[trigger] updates[j]).0 as int] == Some(
                updates[j].1,
            ),
        forall|s: int|
            0 <= s < graph.slots@.len() && (forall|j: int|
                0 <= j < updates.len() ==> (#[trigger] updates[j]).0 != s)
                ==> #[trigger] new_tracks[s] == prev_tracks[s],
    ensures
        step_invariant_at(ref_spec, graph, ci + 1, new_tracks),
{
    lemma_advance_ideal_tracks(ref_spec, graph, ci, prev_tracks, updates, new_tracks);
    lemma_advance_concrete_tracks(ref_spec, graph, ci, prev_tracks, updates, new_tracks);
}

fn propagate_one_call(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: usize,
    tracks: &mut Vec<Option<SlotTrack>>,
) -> (res: Result<(), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        ci < graph.calls@.len(),
        step_invariant_at(ref_spec, graph, ci as int, old(tracks)@),
    ensures
        res is Ok ==> step_invariant_at(ref_spec, graph, (ci + 1) as int, final(tracks)@),
{
    let call = &graph.calls[ci];
    assert(call_well_formed(ref_spec, graph, ci as int));
    check_call_inputs(ref_spec, graph, ci, tracks)?;
    let mut updates: Vec<(usize, SlotTrack)> = Vec::with_capacity(call.spec.math.outputs.len());
    let mut oi = 0;
    while oi < call.spec.math.outputs.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            tracks.len() == graph.slots.len(),
            oi <= call.spec.math.outputs.len(),
            updates.len() == oi,
            forall|j: int|
                0 <= j < oi ==> call_output_update_ok(
                    ref_spec,
                    graph,
                    ci as int,
                    j,
                    tracks@,
                    (#[trigger] updates@[j]).0,
                    updates@[j].1,
                ),
        decreases call.spec.math.outputs.len() - oi,
    {
        let upd = eval_one_call_output(ref_spec, graph, ci, oi, tracks)?;
        updates.push(upd);
        oi += 1;
    }
    let ghost prev_tracks = tracks@;
    let mut ui = 0;
    while ui < updates.len()
        invariant
            graph_well_formed(ref_spec, graph),
            ci < graph.calls.len(),
            call == &graph.calls@[ci as int],
            call_well_formed(ref_spec, graph, ci as int),
            updates.len() == call.spec.math.outputs.len(),
            tracks.len() == graph.slots.len(),
            prev_tracks.len() == graph.slots.len(),
            ui <= updates.len(),
            forall|j: int|
                0 <= j < updates@.len() ==> (#[trigger] updates@[j]).0
                    == call.binding.buffers@[call.spec.math.outputs@[j].target as int] as usize,
            forall|j: int|
                0 <= j < ui ==> tracks@[#[trigger] updates@[j].0 as int] == Some(updates@[j].1),
            forall|s: int|
                0 <= s < graph.slots@.len() && (forall|j: int|
                    0 <= j < ui ==> (#[trigger] updates@[j]).0 != s) ==> #[trigger] tracks@[s]
                    == prev_tracks[s],
        decreases updates.len() - ui,
    {
        let (usid, utr) = updates[ui];
        tracks[usid] = Some(utr);
        proof {
            assert forall|j: int| 0 <= j < ui + 1 implies tracks@[#[trigger] updates@[j].0 as int]
                == Some(updates@[j].1) by {
                if j < ui {
                    let t1 = call.spec.math.outputs@[j].target as int;
                    let t2 = call.spec.math.outputs@[ui as int].target as int;
                    assert(output_def_well_formed(
                        &call.spec,
                        call.spec.math.outputs@[j].target,
                        &call.spec.math.outputs@[j].body,
                    ));
                    assert(output_def_well_formed(
                        &call.spec,
                        call.spec.math.outputs@[ui as int].target,
                        &call.spec.math.outputs@[ui as int].body,
                    ));
                    assert(t1 != t2);
                    assert(out_or_inout_at(&call.spec, t1) && out_or_inout_at(&call.spec, t2));
                    assert(call.binding.buffers@[t1] != call.binding.buffers@[t2]);
                }
            };
        }
        ui += 1;
    }
    proof {
        lemma_advance_step_invariant(ref_spec, graph, ci as int, prev_tracks, updates@, tracks@);
    }
    Ok(())
}

fn check_one_output_envelope(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: &Vec<Option<SlotTrack>>,
    oi: usize,
) -> (res: Result<(u32, CoreErrorEnvelope), GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        all_slots_positive(ref_spec, graph),
        outputs_ideally_match(ref_spec, graph, layout),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks@),
        oi < ref_spec.math.outputs@.len(),
    ensures
        res is Ok ==> output_envelope_ok(ref_spec, graph, layout, tracks@, oi as int),
{
    let o = &ref_spec.math.outputs[oi];
    assert(output_def_well_formed(ref_spec, o.target, &o.body));
    let ref_buf = o.target;
    let sid = layout.ref_buf_to_slot[ref_buf as usize];
    let dtype = ref_spec.domain.buffers[ref_buf as usize].dtype;
    let Some(tr) = tracks[sid as usize] else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    if !is_acc_float_storage(dtype) {
        return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedStorage },
        );
    }
    if ref_spec.numerics.require_finite {
        let mf = match dtype {
            Storage::F32 => CoreDy { m: 16777215, e: 104 },
            Storage::Bf16 => CoreDy { m: 255, e: 120 },
            _ => CoreDy { m: 2047, e: 5 },
        };
        let neg_mf = CoreDy { m: -mf.m, e: mf.e };
        if !dy_le(neg_mf, tr.env.ideal_lo) || !dy_le(tr.env.ideal_hi, mf) {
            return Err(
                GraphInconclusive::Unsupported { reason: UnsupportedReason::ArithmeticOverflow },
            );
        }
        proof {
            lemma_dy_le_real(neg_mf, tr.env.ideal_lo);
            lemma_dy_le_real(tr.env.ideal_hi, mf);
            lemma_neg_dy_real(mf, neg_mf);
        }
    }
    let Some(pol) = policy_at(ref_spec, ref_buf as usize) else {
        return Err(GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedExpr });
    };
    match pol {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
            if !env_meets_bounded_policy(tr.env, abs_tol, rel_tol, scale) {
                return Err(
                    GraphInconclusive::ErrorBudgetExceeded {
                        ref_buf,
                        required_policy: pol,
                        propagated: tr.env,
                    },
                );
            }
        },
        TolerancePolicy::ExactBits => {
            if !tr.exact_bits_unperturbed || !storage_eq(tr.exact_bits_dtype, dtype) {
                return Err(
                    GraphInconclusive::Unsupported {
                        reason: UnsupportedReason::ExactBitsAfterApproximation,
                    },
                );
            }
        },
    }
    proof {
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies {
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            positive(sh) && forall|p: Shape|
                inside(sh, p) ==> reference_value_defined(
                    dtype,
                    eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
                )
        } by {
            reveal(ideal_tracks_sound_at);
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            assert(slot_well_formed(ref_spec, graph, sid as int));
            lemma_shape_eq(
                graph.slots@[sid as int].shape@,
                ref_spec.domain.buffers@[ref_buf as int].shape@,
                inp.dims,
            );
            assert(sh == slot_shape(ref_spec, graph, &inp, sid as int));
            assert(ideal_slot_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_ideal,
                sid as int,
                tracks@[sid as int],
            ));
            assert forall|p: Shape| inside(sh, p) implies reference_value_defined(
                dtype,
                eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body),
            ) by {
                let ref_v = eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body);
                assert(((final_ideal.tensors)(sid).at)(p) == ref_v);
                match ref_v {
                    Value::Real(n) => {
                        lemma_abs_point(n.x);
                        limits_proofs::lemma_point_order(abs(n.x), n.mag);
                    },
                    _ => {},
                }
            };
        };
        assert forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(
                ref_spec,
                graph,
                &inp,
                execs,
                graph.calls@.len() as int,
            ) implies {
            let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
            let proj = projected_execution(ref_spec, graph, &final_mem);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            forall|p: Shape|
                inside(sh, p) ==> output_value_ok(ref_spec, &inp, &proj, ref_buf as int, p, &o.body)
        } by {
            reveal(tracks_sound_at);
            let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let proj = projected_execution(ref_spec, graph, &final_mem);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            assert(slot_well_formed(ref_spec, graph, sid as int));
            lemma_shape_eq(
                graph.slots@[sid as int].shape@,
                ref_spec.domain.buffers@[ref_buf as int].shape@,
                inp.dims,
            );
            assert(sh == slot_shape(ref_spec, graph, &inp, sid as int));
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_mem,
                &final_ideal,
                sid as int,
                tracks@[sid as int],
            ));
            assert(slot_for_ref_buf(graph, ref_buf) == Some(sid));
            assert forall|p: Shape| inside(sh, p) implies output_value_ok(
                ref_spec,
                &inp,
                &proj,
                ref_buf as int,
                p,
                &o.body,
            ) by {
                let ref_v = eval_expr(ref_spec, &inp, p, Seq::empty(), &o.body);
                assert(((final_ideal.tensors)(sid).at)(p) == ref_v);
                let qi = Quantity::read(ref_v)->Some_0;
                match ref_v {
                    Value::Real(n) => {
                        lemma_abs_point(n.x);
                        limits_proofs::lemma_point_order(abs(n.x), n.mag);
                    },
                    _ => {},
                }
                if ref_spec.numerics.require_finite {
                    let mf = acc_float_max_finite_dy(dtype);
                    cut_proofs::lemma_point(-real_dy(mf));
                    cut_proofs::lemma_point(real_dy(mf));
                    cut_proofs::lemma_point(real_dy(tr.env.ideal_lo));
                    cut_proofs::lemma_point(real_dy(tr.env.ideal_hi));
                    limits_proofs::lemma_point_order(-real_dy(mf), real_dy(tr.env.ideal_lo));
                    limits_proofs::lemma_point_order(real_dy(tr.env.ideal_hi), real_dy(mf));
                    lemma_cut_in_range_iff(
                        qi.x,
                        real_dy(tr.env.ideal_lo),
                        real_dy(tr.env.ideal_hi),
                    );
                    lemma_cut_in_range_iff(qi.x, -real_dy(mf), real_dy(mf));
                    lemma_float_max_finite_castable(dtype, qi.x);
                    match ref_v {
                        Value::Real(n) => agreement::lemma_encoding(dtype, n),
                        _ => {},
                    }
                }
            };
        };
    }
    Ok((ref_buf, tr.env))
}

proof fn lemma_finalize_ideal_agreement(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks),
        forall|k: int|
            #![trigger ref_spec.math.outputs@[k]]
            0 <= k < ref_spec.math.outputs@.len() ==> output_envelope_ok(
                ref_spec,
                graph,
                layout,
                tracks,
                k,
            ),
    ensures
        forall|inp: InputState| input_valid(ref_spec, &inp) ==> outputs_defined(ref_spec, &inp),
        forall|inp: InputState, sid: int|
            #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
            input_valid(ref_spec, &inp) && 0 <= sid < graph.slots@.len()
                ==> match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    let final_ideal = eval_graph_ideal(
                        ref_spec,
                        graph,
                        &inp,
                        graph.calls@.len() as int,
                    );
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    let t = (final_ideal.tensors)(sid as u32);
                    forall|p: Shape|
                        inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
                },
                _ => true,
            },
{
    assert forall|inp: InputState, sid: int|
        #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
        input_valid(ref_spec, &inp) && 0 <= sid
            < graph.slots@.len() implies match graph.slots@[sid].kind {
        SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
            let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
            let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
            let t = (final_ideal.tensors)(sid as u32);
            forall|p: Shape| inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
        },
        _ => true,
    } by {
        reveal(ideal_tracks_sound_at);
        assert(slot_well_formed(ref_spec, graph, sid));
        match graph.slots@[sid].kind {
            SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                assert(exists|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                let k = choose|k: int|
                    0 <= k < ref_spec.math.outputs@.len() && (
                    #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                assert(output_envelope_ok(ref_spec, graph, layout, tracks, k));
                assert(layout.ref_buf_to_slot@[ref_buf as int] == sid as u32);
                assert(tracks[sid] is Some);
                let final_ideal = eval_graph_ideal(
                    ref_spec,
                    graph,
                    &inp,
                    graph.calls@.len() as int,
                );
                lemma_shape_eq(
                    graph.slots@[sid].shape@,
                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                    inp.dims,
                );
                assert(ideal_slot_sound_one(ref_spec, graph, &inp, &final_ideal, sid, tracks[sid]));
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                let t = (final_ideal.tensors)(sid as u32);
                assert forall|p: Shape| inside(sh, p) implies value_agrees_exact(
                    #[trigger] (t.at)(p),
                    (t.at)(p),
                ) by {
                    let v = (t.at)(p);
                    assert(Quantity::read(v) is Some && Quantity::read(v)->Some_0.valid());
                };
            },
            _ => {},
        }
    };
}

proof fn lemma_finalize_graph_obligations(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    tracks: Seq<Option<SlotTrack>>,
)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks),
        forall|k: int|
            #![trigger ref_spec.math.outputs@[k]]
            0 <= k < ref_spec.math.outputs@.len() ==> output_envelope_ok(
                ref_spec,
                graph,
                layout,
                tracks,
                k,
            ),
    ensures
        forall|inp: InputState, execs: Seq<Execution>|
            input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
                && #[trigger] execs_valid_prefix(
                ref_spec,
                graph,
                &inp,
                execs,
                graph.calls@.len() as int,
            ) ==> graph_final_obligations(
                ref_spec,
                graph,
                &inp,
                &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
            ),
{
    assert forall|inp: InputState, execs: Seq<Execution>|
        input_valid(ref_spec, &inp) && execs.len() == graph.calls@.len()
            && #[trigger] execs_valid_prefix(
            ref_spec,
            graph,
            &inp,
            execs,
            graph.calls@.len() as int,
        ) implies graph_final_obligations(
        ref_spec,
        graph,
        &inp,
        &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
    ) by {
        reveal(tracks_sound_at);
        let final_mem = exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int);
        let final_ideal = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
        assert forall|sid: int|
            0 <= sid < graph.slots@.len() implies match #[trigger] graph.slots@[sid].kind {
            SlotKind::ExternalIn { ref_buf } => {
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                forall|p: Shape|
                    inside(sh, p) ==> (final_mem.writes)(sid as u32, p) == 0nat && (
                    final_mem.tensors)(sid as u32).get(p) == old_bits(&inp, ref_buf as int, p)
            },
            SlotKind::ExternalOut { .. } => (final_mem.init)(sid as u32),
            SlotKind::State { ref_buf } => {
                &&& (final_mem.init)(sid as u32)
                &&& null_slot_protected_at(ref_spec, ref_buf as int) ==> {
                    let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                    forall|p: Shape|
                        inside(sh, p) && p.len() > 0 && p[0] == 0 ==> (final_mem.writes)(
                            sid as u32,
                            p,
                        ) == 0nat && (final_mem.tensors)(sid as u32).get(p) == old_bits(
                            &inp,
                            ref_buf as int,
                            p,
                        )
                }
            },
            SlotKind::Intermediate => true,
        } by {
            assert(slot_well_formed(ref_spec, graph, sid));
            assert(slot_track_sound_one(
                ref_spec,
                graph,
                &inp,
                &final_mem,
                &final_ideal,
                sid,
                tracks[sid],
            ));
            match graph.slots@[sid].kind {
                SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                    assert(exists|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf);
                    let k = choose|k: int|
                        0 <= k < ref_spec.math.outputs@.len() && (
                        #[trigger] ref_spec.math.outputs@[k]).target == ref_buf;
                    assert(output_envelope_ok(ref_spec, graph, layout, tracks, k));
                    assert(layout.ref_buf_to_slot@[ref_buf as int] == sid as u32);
                    assert(tracks[sid] is Some);
                },
                _ => {},
            }
        };
    };
}

/// Complete verified forward error propagation and concrete execution soundness checker.
pub(crate) fn check_graph_numerics(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    layout: &GraphLayout,
    composed: &ComposedGraph,
) -> (res: Result<Vec<(u32, CoreErrorEnvelope)>, GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        layout.valid(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        ref_spec.domain.constraints@.len() == 0,
        outputs_ideally_match(ref_spec, graph, layout),
    ensures
        res is Ok ==> {
            &&& forall|inp: InputState|
                input_valid(ref_spec, &inp) ==> outputs_defined(ref_spec, &inp)
            &&& forall|inp: InputState, sid: int|
                #![trigger input_valid(ref_spec, &inp), graph.slots@[sid]]
                input_valid(ref_spec, &inp) && 0 <= sid < graph.slots@.len()
                    ==> match graph.slots@[sid].kind {
                    SlotKind::ExternalOut { ref_buf } | SlotKind::State { ref_buf } => {
                        let final_ideal = eval_graph_ideal(
                            ref_spec,
                            graph,
                            &inp,
                            graph.calls@.len() as int,
                        );
                        let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                        let t = (final_ideal.tensors)(sid as u32);
                        forall|p: Shape|
                            inside(sh, p) ==> value_agrees_exact(#[trigger] (t.at)(p), (t.at)(p))
                    },
                    _ => true,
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
                    &&& forall|k: int|
                        #![trigger graph.calls@[k]]
                        0 <= k < graph.calls@.len() ==> {
                            let mem_k = exec_graph_mem(ref_spec, graph, &inp, execs, k);
                            let cinp = call_input_state(ref_spec, graph, &inp, &mem_k, k);
                            call_inputs_ready(graph, &mem_k, k) && input_valid(
                                &graph.calls@[k].spec,
                                &cinp,
                            )
                        }
                    &&& graph_final_obligations(
                        ref_spec,
                        graph,
                        &inp,
                        &exec_graph_mem(ref_spec, graph, &inp, execs, graph.calls@.len() as int),
                    )
                }
        },
{
    // 1. Check all slot shapes are strictly positive on all legal inputs.
    let mut s_chk = 0;
    while s_chk < graph.slots.len()
        invariant
            graph_well_formed(ref_spec, graph),
            s_chk <= graph.slots.len(),
            forall|s: int, inp: InputState|
                0 <= s < s_chk && input_valid(ref_spec, &inp) ==> positive(
                    #[trigger] slot_shape(ref_spec, graph, &inp, s),
                ),
        decreases graph.slots.len() - s_chk,
    {
        if !check_shape_positive(ref_spec, &graph.slots[s_chk].shape) {
            return Err(
                GraphInconclusive::Unsupported { reason: UnsupportedReason::NonConstExtent },
            );
        }
        s_chk += 1;
    }

    // 2. Initialize slot tracks for step 0.
    let mut tracks = init_slot_tracks(ref_spec, graph)?;

    // 3. Propagate through calls `ci = 0..graph.calls.len()` (1-line loop body).
    let mut ci = 0;
    while ci < graph.calls.len()
        invariant
            graph_well_formed(ref_spec, graph),
            all_slots_positive(ref_spec, graph),
            ci <= graph.calls.len(),
            step_invariant_at(ref_spec, graph, ci as int, tracks@),
        decreases graph.calls.len() - ci,
    {
        propagate_one_call(ref_spec, graph, ci, &mut tracks)?;
        ci += 1;
    }

    // 4. Verify every `ref_spec` output against its tolerance policy and `require_finite`.
    let mut output_envelopes: Vec<(u32, CoreErrorEnvelope)> = Vec::with_capacity(
        ref_spec.math.outputs.len(),
    );
    let mut oi = 0;
    while oi < ref_spec.math.outputs.len()
        invariant
            graph_well_formed(ref_spec, graph),
            layout.valid(ref_spec, graph),
            all_slots_positive(ref_spec, graph),
            outputs_ideally_match(ref_spec, graph, layout),
            step_invariant_at(ref_spec, graph, graph.calls@.len() as int, tracks@),
            oi <= ref_spec.math.outputs.len(),
            forall|k: int|
                #![trigger ref_spec.math.outputs@[k]]
                0 <= k < oi ==> output_envelope_ok(ref_spec, graph, layout, tracks@, k),
        decreases ref_spec.math.outputs.len() - oi,
    {
        let pair = check_one_output_envelope(ref_spec, graph, layout, &tracks, oi)?;
        output_envelopes.push(pair);
        oi += 1;
    }

    // 5. Finalize `outputs_defined`, `value_agrees_exact`, and `graph_final_obligations`.
    proof {
        lemma_finalize_ideal_agreement(ref_spec, graph, layout, tracks@);
        lemma_finalize_graph_obligations(ref_spec, graph, layout, tracks@);
    }
    Ok(output_envelopes)
}

} // verus!
