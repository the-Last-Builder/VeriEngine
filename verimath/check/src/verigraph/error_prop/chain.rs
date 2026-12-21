//! Propagate a sequence of bound calls over the same evolving graph memory.
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::find_valid_witness;
use super::advance::*;
use super::spec::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// A materialized slot after the last call. The ideal interval is in `envelope`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainEnvelope {
    /// Enclosure of every finite value decoded from storage.
    pub concrete: CoreValueRange,
    /// Ideal value and magnitude intervals with the accumulated error.
    pub envelope: CoreErrorEnvelope,
}

/// Structural errors are distinguished from conservative propagation failures.
#[derive(Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum ChainError {
    InvalidGraph(GraphViolation),
    Inconclusive(GraphInconclusive),
    UninitializedOutput { slot: usize },
}

/// Agreement with a single final tensor element, including exact integer storage.
pub open spec fn encloses(r: ChainEnvelope, t: Storage, bits: int, ideal: Value) -> bool {
    let x = t.decode(bits);
    &&& t.finite(bits)
    &&& real_dy(r.concrete.lo) <= x <= real_dy(r.concrete.hi)
    &&& if t.integer() {
        let i = ideal->Int_0 as real;
        &&& ideal is Int && decode_bits_value(t, bits) == ideal
        &&& cut_env_sound(r.envelope, Cut::point(x), Cut::point(i), Cut::point(abs(i)))
    } else {
        let q = Quantity::read(ideal);
        &&& q is Some && q->Some_0.valid()
        &&& cut_env_sound(r.envelope, Cut::point(x), q->Some_0.x, q->Some_0.mag)
    }
}

/// The ideal evaluation alone has defined values in the stated intervals.
pub open spec fn ideal_bounds(
    s: &OpSpec,
    g: &GraphSpec,
    inp: &InputState,
    rs: Seq<Option<ChainEnvelope>>,
) -> bool {
    let mi = eval_graph_ideal(s, g, inp, g.calls@.len() as int);
    forall|sid: int|
        0 <= sid < rs.len() ==> {
            let r = #[trigger] rs[sid];
            let t = (mi.tensors)(sid as u32);
            &&& (r is Some) == (mi.init)(sid as u32)
            &&& r is Some ==> {
                let e = r->Some_0.envelope;
                let sh = slot_shape(s, g, inp, sid);
                &&& t.defined && t.dims == sh
                &&& forall|p: Shape|
                    inside(sh, p) ==> {
                        let v = #[trigger] (t.at)(p);
                        if g.slots@[sid].dtype.integer() {
                            &&& v is Int
                            &&& real_dy(e.ideal_lo) <= (v->Int_0 as real) <= real_dy(e.ideal_hi)
                            &&& real_dy(e.max_abs_err) == 0real
                        } else {
                            let q = Quantity::read(v);
                            &&& q is Some && q->Some_0.valid()
                            &&& !q->Some_0.x.below(real_dy(e.ideal_lo))
                            &&& !q->Some_0.x.above(real_dy(e.ideal_hi))
                            &&& !q->Some_0.mag.below(real_dy(e.mag_lo))
                            &&& !q->Some_0.mag.above(real_dy(e.mag_hi))
                        }
                    }
            }
        }
}

/// Every admissible run satisfies each downstream contract and the returned bounds.
pub open spec fn chain_sound(s: &OpSpec, g: &GraphSpec, rs: Seq<Option<ChainEnvelope>>) -> bool {
    let n = g.calls@.len() as int;
    &&& graph_well_formed(s, g)
    &&& input_domain_nonempty(s)
    &&& rs.len() == g.slots@.len()
    &&& forall|inp: InputState| input_valid(s, &inp) ==> #[trigger] ideal_bounds(s, g, &inp, rs)
    &&& forall|sid: int|
        0 <= sid < rs.len() && !(g.slots@[sid].kind is Intermediate) ==> #[trigger] rs[sid] is Some
    &&& forall|inp: InputState, execs: Seq<Execution>|
        input_valid(s, &inp) && execs.len() == n && #[trigger] execs_valid_prefix(
            s,
            g,
            &inp,
            execs,
            n,
        ) ==> {
            let mc = exec_graph_mem(s, g, &inp, execs, n);
            let mi = eval_graph_ideal(s, g, &inp, n);
            &&& forall|k: int|
                #![trigger g.calls@[k]]
                0 <= k < n ==> {
                    let m = exec_graph_mem(s, g, &inp, execs, k);
                    let ci = call_input_state(s, g, &inp, &m, k);
                    call_inputs_ready(g, &m, k) && input_valid(&g.calls@[k].spec, &ci)
                }
            &&& forall|sid: int|
                0 <= sid < rs.len() ==> {
                    let r = #[trigger] rs[sid];
                    let id = sid as u32;
                    &&& (r is Some) == (mc.init)(id)
                    &&& (r is Some) == (mi.init)(id)
                    &&& r is Some ==> forall|p: Shape|
                        inside(slot_shape(s, g, &inp, sid), p) ==> encloses(
                            r->Some_0,
                            g.slots@[sid].dtype,
                            #[trigger] ((mc.tensors)(id).at)(p),
                            ((mi.tensors)(id).at)(p),
                        )
                }
        }
}

spec fn projects(tr: Option<SlotTrack>, r: Option<ChainEnvelope>) -> bool {
    &&& (tr is Some) == (r is Some)
    &&& tr is Some ==> {
        &&& tr->Some_0.env == r->Some_0.envelope
        &&& tr->Some_0.conc_lo == r->Some_0.concrete.lo
        &&& tr->Some_0.conc_hi == r->Some_0.concrete.hi
    }
}

proof fn export(
    s: &OpSpec,
    g: &GraphSpec,
    ts: Seq<Option<SlotTrack>>,
    rs: Seq<Option<ChainEnvelope>>,
)
    requires
        graph_well_formed(s, g),
        input_domain_nonempty(s),
        step_invariant_at(s, g, g.calls@.len() as int, ts),
        rs.len() == ts.len(),
        forall|sid: int| 0 <= sid < rs.len() ==> projects(ts[sid], #[trigger] rs[sid]),
        forall|sid: int|
            0 <= sid < rs.len() && !(g.slots@[sid].kind is Intermediate)
                ==> #[trigger] rs[sid] is Some,
    ensures
        chain_sound(s, g, rs),
{
    reveal(tracks_sound_at);
    reveal(ideal_tracks_sound_at);
    let n = g.calls@.len() as int;
    assert forall|inp: InputState| input_valid(s, &inp) implies #[trigger] ideal_bounds(
        s,
        g,
        &inp,
        rs,
    ) by {
        let mi = eval_graph_ideal(s, g, &inp, n);
        assert(ideal_tracks_sound_at(s, g, &inp, &mi, ts));
    }
    assert forall|inp: InputState, execs: Seq<Execution>|
        input_valid(s, &inp) && execs.len() == n && #[trigger] execs_valid_prefix(
            s,
            g,
            &inp,
            execs,
            n,
        ) implies {
        let mc = exec_graph_mem(s, g, &inp, execs, n);
        let mi = eval_graph_ideal(s, g, &inp, n);
        forall|sid: int|
            0 <= sid < rs.len() ==> {
                let r = #[trigger] rs[sid];
                let id = sid as u32;
                &&& (r is Some) == (mc.init)(id)
                &&& (r is Some) == (mi.init)(id)
                &&& r is Some ==> forall|p: Shape|
                    inside(slot_shape(s, g, &inp, sid), p) ==> encloses(
                        r->Some_0,
                        g.slots@[sid].dtype,
                        #[trigger] ((mc.tensors)(id).at)(p),
                        ((mi.tensors)(id).at)(p),
                    )
            }
    } by {
        let mc = exec_graph_mem(s, g, &inp, execs, n);
        let mi = eval_graph_ideal(s, g, &inp, n);
        assert(tracks_sound_at(s, g, &inp, &mc, &mi, ts));
    }
}

/// Witness a valid input and propagate through all bound calls in order.
/// Repeated calls can read the previous layer's intermediate slots or update
/// persistent state. Entries are indexed by graph slot, with `None` for unused
/// intermediate storage.
///
/// This checks numerical composition relative to the graph's ideal evaluation.
/// Use `verify_graph_decomposition` to also certify reference equivalence and budgets.
pub fn propagate_chain_envelopes(ref_spec: &OpSpec, graph: &GraphSpec) -> (out: Result<
    Vec<Option<ChainEnvelope>>,
    ChainError,
>)
    ensures
        out is Ok ==> chain_sound(ref_spec, graph, out->Ok_0@),
{
    if let Err(e) = check_graph_well_formed(ref_spec, graph) {
        return Err(ChainError::InvalidGraph(e));
    }
    if find_valid_witness(ref_spec).is_none() {
        return Err(
            ChainError::Inconclusive(
                GraphInconclusive::Unsupported {
                    reason: UnsupportedReason::DomainNonEmptinessUnproved,
                },
            ),
        );
    }
    let tracks = match propagate_tracks(ref_spec, graph) {
        Ok(ts) => ts,
        Err(e) => return Err(ChainError::Inconclusive(e)),
    };
    let mut rs: Vec<Option<ChainEnvelope>> = Vec::with_capacity(tracks.len());
    while rs.len() < tracks.len()
        invariant
            tracks.len() == graph.slots.len(),
            rs.len() <= tracks.len(),
            forall|sid: int| 0 <= sid < rs.len() ==> projects(tracks@[sid], #[trigger] rs@[sid]),
            forall|sid: int|
                0 <= sid < rs.len() && !(graph.slots@[sid].kind is Intermediate)
                    ==> #[trigger] rs@[sid] is Some,
        decreases tracks.len() - rs.len(),
    {
        let slot = rs.len();
        match tracks[slot] {
            None => {
                if !matches!(graph.slots[slot].kind, SlotKind::Intermediate) {
                    return Err(ChainError::UninitializedOutput { slot });
                }
                rs.push(None);
            },
            Some(tr) => rs.push(
                Some(
                    ChainEnvelope {
                        concrete: CoreValueRange { lo: tr.conc_lo, hi: tr.conc_hi },
                        envelope: tr.env,
                    },
                ),
            ),
        }
    }
    proof {
        export(ref_spec, graph, tracks@, rs@);
    }
    Ok(rs)
}

} // verus!
