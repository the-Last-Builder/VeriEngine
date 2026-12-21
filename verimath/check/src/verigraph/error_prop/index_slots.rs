//! Exact integer state, with zero decoded error and a representability check at every write.
use super::super::cut_env::*;
use super::super::integer::*;
use super::super::lemmas::*;
use super::super::types::*;
use super::lemmas::*;
use super::spec::*;
use crate::numerics::*;
use verimath_model::graph::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) fn index_track(t: Storage, r: AbsInt) -> (res: Result<SlotTrack, GraphInconclusive>)
    ensures
        res is Ok ==> {
            let tr = res->Ok_0;
            &&& t is U32 || t is I32
            &&& !tr.exact_zero_err
            &&& nonnegative_errors(tr.env)
            &&& forall|v: Value| #[trigger]
                abs_val_ideal_sound(AbsVal::Int(r), v) ==> tracked_ideal(tr, t, v) && stored_value(
                    tr,
                    t,
                    reference_bits(t, v),
                    v,
                )
        },
{
    let fits = match t {
        Storage::I32 => i32::MIN as i128 <= r.lo && r.hi <= i32::MAX as i128,
        Storage::U32 => 0 <= r.lo && r.hi <= u32::MAX as i128,
        _ => return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::UnsupportedStorage },
        ),
    };
    if !fits || r.lo > r.hi {
        return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::ArithmeticOverflow },
        );
    }
    let lo = core_dy_from_int(r.lo as i64);
    let hi = core_dy_from_int(r.hi as i64);
    let Some(mag) = dy_range_abs_max(lo, hi) else {
        return Err(
            GraphInconclusive::Unsupported { reason: UnsupportedReason::ArithmeticOverflow },
        );
    };
    let env = make_flat_env(lo, hi, mag, core_dy_zero());
    let tr = SlotTrack {
        env,
        conc_lo: lo,
        conc_hi: hi,
        exact_zero_err: false,
        exact_bits_unperturbed: true,
        exact_bits_dtype: t,
    };
    proof {
        integer_dy(lo);
        integer_dy(hi);
        lemma_dy_zero_real();
        lemma_abs_max_ge_bounds(lo, hi, mag);
        assert forall|v: Value| #[trigger]
            abs_val_ideal_sound(AbsVal::Int(r), v) implies tracked_ideal(tr, t, v) && stored_value(
            tr,
            t,
            reference_bits(t, v),
            v,
        ) by {
            let i = v->Int_0;
            encode_index(t, i);
            lemma_exact_point_abs_real_sound(i as real, lo, hi, mag, env);
        }
    }
    Ok(tr)
}

pub(super) fn initial_index(ref_spec: &OpSpec, graph: &GraphSpec, sid: usize, rb: u32) -> (res:
    Result<Option<SlotTrack>, GraphInconclusive>)
    requires
        graph_well_formed(ref_spec, graph),
        sid < graph.slots@.len(),
        graph.slots@[sid as int].kind == (SlotKind::ExternalIn { ref_buf: rb })
            || graph.slots@[sid as int].kind == (SlotKind::State { ref_buf: rb }),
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
    assert(slot_well_formed(ref_spec, graph, sid as int));
    let sl = &graph.slots[sid];
    let b = &ref_spec.domain.buffers[rb as usize];
    let Some(bound) = index_range(sl.dtype, b.value_range) else {
        let reason = match sl.dtype {
            Storage::U32 | Storage::I32 => UnsupportedReason::DomainNonEmptinessUnproved,
            _ => UnsupportedReason::UnsupportedStorage,
        };
        return Err(GraphInconclusive::Unsupported { reason });
    };
    let tr = index_track(sl.dtype, bound)?;
    proof {
        assert forall|inp: InputState| input_valid(ref_spec, &inp) implies slot_track_sound_one(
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
            assert(buffer_input_ok(ref_spec, &inp, rb as int));
            lemma_shape_eq(sl.shape@, b.shape@, inp.dims);
            let sh = slot_shape(ref_spec, graph, &inp, sid as int);
            let t = sl.dtype;
            assert forall|p: Shape| inside(sh, p) implies {
                let bits = ((inp.tensors)(rb).at)(p);
                let v = decode_bits_value(t, bits);
                &&& tracked_ideal(tr, t, v)
                &&& stored_value(tr, t, bits, v)
            } by {
                let bits = ((inp.tensors)(rb).at)(p);
                decode_index(t, bits);
                let i = decode_int_bits(t, bits);
                assert(allowed(t, b.value_range, i));
                assert(abs_val_ideal_sound(AbsVal::Int(bound), Value::Int(i)));
            }
        }
    }
    Ok(Some(tr))
}

} // verus!
