//! Verified concrete counterexample synthesis and mismatch refutation.
use super::super::compose::*;
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::construct::*;
use super::eval::*;
use super::lemmas::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::root::*;
use crate::model_proofs::number as number_proofs;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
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
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};
// ============================================================================
// Verified Counterexample Synthesis & Refutation (`try_refute_mismatch`)
// ============================================================================

fn test_single_witness_at(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
    w: &WitnessInput,
    coord: &Vec<u64>,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
        w.wf(ref_spec),
        inside(
            buffer_shape(ref_spec, &w.to_input_state(ref_spec), ref_buf as int),
            coords_seq(coord@),
        ),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let mut locals_tmp: Vec<EvalVal> = Vec::new();
    let Some(EvalVal::Real(r_ref)) = eval_interval_node(
        ref_spec,
        &ref_spec.math.nodes,
        w,
        coord,
        &mut locals_tmp,
        ref_body,
    ) else {
        return None;
    };
    let Some(EvalVal::Real(r_cand)) = eval_interval_node(
        ref_spec,
        &composed.nodes,
        w,
        coord,
        &mut locals_tmp,
        cand_body,
    ) else {
        return None;
    };
    if dy_lt(r_ref.hi, r_cand.lo) || dy_lt(r_cand.hi, r_ref.lo) {
        proof {
            let inp = w.to_input_state(ref_spec);
            let p = coords_seq(coord@);
            assert(eval_locals_match(Seq::empty(), Seq::empty()));
            let v_ref = eval_expr(ref_spec, &inp, p, Seq::empty(), &ref_body);
            let v_cand = eval_node(ref_spec, composed.nodes@, &inp, p, Seq::empty(), &cand_body);
            if rat_lt(dy_to_rat(r_ref.hi), dy_to_rat(r_cand.lo)) {
                lemma_dy_lt_real(r_ref.hi, r_cand.lo);
            } else {
                lemma_dy_lt_real(r_cand.hi, r_ref.lo);
            }
            if let (Some(qr), Some(qc)) = (Quantity::read(v_ref), Quantity::read(v_cand)) {
                lemma_cut_disjoint_ranges(
                    qr.x,
                    qc.x,
                    real_dy(r_ref.lo),
                    real_dy(r_ref.hi),
                    real_dy(r_cand.lo),
                    real_dy(r_cand.hi),
                );
                assert(!value_agrees_exact(v_cand, v_ref));
            }
            if graph_ideal_satisfied(ref_spec, graph) {
                let final_mem = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                assert(slot_well_formed(ref_spec, graph, slot_sid as int));
                lemma_shape_eq(
                    graph.slots@[slot_sid as int].shape@,
                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                    inp.dims,
                );
                reveal(slots_match_ideal_mem);
                assert(slot_expr_matches_ideal(
                    ref_spec,
                    composed.nodes@,
                    &inp,
                    composed.final_slots@[slot_sid as int],
                    (final_mem.tensors)(slot_sid as u32),
                    (final_mem.init)(slot_sid as u32),
                    slot_shape(ref_spec, graph, &inp, slot_sid as int),
                ));
                assert(((final_mem.tensors)(slot_sid as u32).at)(p) == v_cand);
                assert(value_agrees_exact(((final_mem.tensors)(slot_sid as u32).at)(p), v_ref));
                assert(false);
            }
        }
        let mut wc: Vec<u64> = Vec::with_capacity(coord.len());
        let mut i = 0;
        while i < coord.len()
            invariant
                i <= coord.len(),
            decreases coord.len() - i,
        {
            wc.push(coord[i]);
            i += 1;
        }
        return Some(
            GraphViolation::SemanticMismatch {
                ref_buf,
                is_state,
                diff,
                witness_coord: wc,
                ref_interval: r_ref,
                cand_interval: r_cand,
            },
        );
    }
    None
}

fn try_witness_coords(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
    w: &WitnessInput,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
        w.wf(ref_spec),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[ref_buf as usize].shape)?;
    // Probe coordinate `[0, 0, ...]`, then unit basis vectors `e_a` along every axis `a` with `sh[a] > 1`.
    let mut c0: Vec<u64> = Vec::with_capacity(sh.len());
    let mut i = 0;
    while i < sh.len()
        invariant
            i <= sh.len(),
            c0.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] c0@[k]) == 0u64,
        decreases sh.len() - i,
    {
        c0.push(0);
        i += 1;
    }
    if let Some(v) = test_single_witness_at(
        ref_spec,
        graph,
        composed,
        ref_buf,
        is_state,
        slot_sid,
        ref_body,
        cand_body,
        diff,
        w,
        &c0,
    ) {
        return Some(v);
    }
    let mut axis = 0;
    while axis < sh.len()
        invariant
            graph_well_formed(ref_spec, graph),
            composed.matches_ideal(ref_spec, graph),
            (ref_buf as int) < ref_spec.domain.buffers@.len(),
            slot_sid < graph.slots@.len(),
            slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
            graph.slots@[slot_sid as int].kind is ExternalOut
                || graph.slots@[slot_sid as int].kind is State,
            match ref_output_for_buf(ref_spec, ref_buf) {
                Some(o) => o.body == ref_body,
                None => false,
            },
            match composed.final_slots@[slot_sid as int] {
                Some(SlotExpr::Computed { body, .. }) => body == cand_body,
                _ => false,
            },
            before(ref_body, ref_spec.math.nodes@.len() as int),
            before(cand_body, composed.nodes@.len() as int),
            w.wf(ref_spec),
            sh@.len() == ref_spec.domain.buffers@[ref_buf as int].shape@.len(),
            positive(buffer_shape(ref_spec, &w.to_input_state(ref_spec), ref_buf as int)),
            forall|k: int|
                0 <= k < sh@.len() ==> buffer_shape(
                    ref_spec,
                    &w.to_input_state(ref_spec),
                    ref_buf as int,
                )[k] == (#[trigger] sh@[k]) as int,
            axis <= sh.len(),
        decreases sh.len() - axis,
    {
        if sh[axis] > 1 {
            let mut ca: Vec<u64> = Vec::with_capacity(sh.len());
            let mut k = 0;
            while k < sh.len()
                invariant
                    k <= sh.len(),
                    ca.len() == k,
                    axis < sh.len(),
                    sh@[axis as int] > 1,
                    forall|j: int|
                        0 <= j < k ==> (#[trigger] ca@[j]) == (if j == axis as int {
                            1u64
                        } else {
                            0u64
                        }),
                decreases sh.len() - k,
            {
                ca.push(
                    if k == axis {
                        1
                    } else {
                        0
                    },
                );
                k += 1;
            }
            if let Some(v) = test_single_witness_at(
                ref_spec,
                graph,
                composed,
                ref_buf,
                is_state,
                slot_sid,
                ref_body,
                cand_body,
                diff,
                w,
                &ca,
            ) {
                return Some(v);
            }
        }
        axis += 1;
    }
    None
}

fn try_axis_varying_witness(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
    vary_axis: u32,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let n_buf = ref_spec.domain.buffers.len();
    let mut overrides: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi = 0;
    while bi < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi <= n_buf,
            overrides.len() == bi,
            forall|k: int|
                0 <= k < bi ==> match #[trigger] overrides@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::AxisTwo { bits0, val0, bits1, val1, .. }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits0 as int) && b.dtype.decode(bits0 as int) == real_dy(
                            val0,
                        ) && input_bits_value_ok(b.dtype, bits0 as int, b.value_range)
                            && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int)
                            == real_dy(val1) && input_bits_value_ok(
                            b.dtype,
                            bits1 as int,
                            b.value_range,
                        )
                    },
                },
        decreases n_buf - bi,
    {
        let b = &ref_spec.domain.buffers[bi];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.len() >= 2 && (vary_axis as usize) < b.shape.len() {
            Some(
                BufPattern::AxisTwo {
                    axis: vary_axis,
                    bits0: cands[0].0,
                    val0: cands[0].1,
                    bits1: cands[1].0,
                    val1: cands[1].1,
                },
            )
        } else if !cands.is_empty() {
            Some(BufPattern::Const { bits: cands[0].0, val: cands[0].1 })
        } else {
            None
        };
        overrides.push(pat);
        bi += 1;
    }
    let w_opt = match build_witness_mode(ref_spec, &overrides, true) {
        Some(w) => Some(w),
        None => build_witness_mode(ref_spec, &overrides, false),
    };
    if let Some(w) = w_opt {
        return try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w,
        );
    }
    None
}

/// Synthesize concrete witnesses tailored to `diff` and try to refute ideal agreement.
pub(crate) fn try_refute_mismatch(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let n_buf = ref_spec.domain.buffers.len();
    // Strategy 1: assign distinct constant values across input buffers (and specifically separate
    // `expected_buf` vs `actual_buf` if `WrongBufferRead`).
    let mut overrides1: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi = 0;
    while bi < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi <= n_buf,
            overrides1.len() == bi,
            forall|k: int|
                0 <= k < bi ==> match #[trigger] overrides1@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::AxisTwo { bits0, val0, bits1, val1, .. }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits0 as int) && b.dtype.decode(bits0 as int) == real_dy(
                            val0,
                        ) && input_bits_value_ok(b.dtype, bits0 as int, b.value_range)
                            && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int)
                            == real_dy(val1) && input_bits_value_ok(
                            b.dtype,
                            bits1 as int,
                            b.value_range,
                        )
                    },
                },
        decreases n_buf - bi,
    {
        let b = &ref_spec.domain.buffers[bi];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.is_empty() {
            None
        } else {
            let pick_idx = match diff {
                DependencyDiff::WrongBufferRead { expected_buf, actual_buf } => {
                    if bi as u32 == expected_buf {
                        0usize
                    } else if bi as u32 == actual_buf && cands.len() > 1 {
                        1usize
                    } else {
                        0usize
                    }
                },
                _ => bi % cands.len(),
            };
            Some(BufPattern::Const { bits: cands[pick_idx].0, val: cands[pick_idx].1 })
        };
        overrides1.push(pat);
        bi += 1;
    }
    let w1_opt = match build_witness_mode(ref_spec, &overrides1, true) {
        Some(w) => Some(w),
        None => build_witness_mode(ref_spec, &overrides1, false),
    };
    if let Some(w1) = w1_opt {
        if let Some(v) = try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w1,
        ) {
            return Some(v);
        }
    }
    // Strategy 2: assign axis-varying `AxisTwo` patterns along the expected/mismatched axis
    // and along axes `0..min(rank, 4)` (catches transposed broadcasts in 2D..4D even on square/hypercube shapes!).

    if let DependencyDiff::WrongCoordAxis { expected_axis, .. } = diff {
        if let Some(v) = try_axis_varying_witness(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            expected_axis,
        ) {
            return Some(v);
        }
    }
    let out_rank = ref_spec.domain.buffers[ref_buf as usize].shape.len();
    let max_axes: u32 = if out_rank > 4 {
        4
    } else {
        out_rank as u32
    };
    let mut ax: u32 = 0;
    while ax < max_axes
        invariant
            graph_well_formed(ref_spec, graph),
            composed.matches_ideal(ref_spec, graph),
            (ref_buf as int) < ref_spec.domain.buffers@.len(),
            slot_sid < graph.slots@.len(),
            slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
            graph.slots@[slot_sid as int].kind is ExternalOut
                || graph.slots@[slot_sid as int].kind is State,
            match ref_output_for_buf(ref_spec, ref_buf) {
                Some(o) => o.body == ref_body,
                None => false,
            },
            match composed.final_slots@[slot_sid as int] {
                Some(SlotExpr::Computed { body, .. }) => body == cand_body,
                _ => false,
            },
            before(ref_body, ref_spec.math.nodes@.len() as int),
            before(cand_body, composed.nodes@.len() as int),
            ax <= max_axes,
        decreases max_axes - ax,
    {
        if let Some(v) = try_axis_varying_witness(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            ax,
        ) {
            return Some(v);
        }
        ax += 1;
    }
    // Strategy 3: try alternative constant combinations (e.g., distinct buffers cycling from offset 1).

    let mut overrides3: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi3 = 0;
    while bi3 < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi3 <= n_buf,
            overrides3.len() == bi3,
            forall|k: int|
                0 <= k < bi3 ==> match #[trigger] overrides3@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::AxisTwo { bits0, val0, bits1, val1, .. }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits0 as int) && b.dtype.decode(bits0 as int) == real_dy(
                            val0,
                        ) && input_bits_value_ok(b.dtype, bits0 as int, b.value_range)
                            && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int)
                            == real_dy(val1) && input_bits_value_ok(
                            b.dtype,
                            bits1 as int,
                            b.value_range,
                        )
                    },
                },
        decreases n_buf - bi3,
    {
        let b = &ref_spec.domain.buffers[bi3];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.is_empty() {
            None
        } else {
            let pick_idx = (bi3 + 1) % cands.len();
            Some(BufPattern::Const { bits: cands[pick_idx].0, val: cands[pick_idx].1 })
        };
        overrides3.push(pat);
        bi3 += 1;
    }
    let w3_opt = match build_witness_mode(ref_spec, &overrides3, true) {
        Some(w) => Some(w),
        None => build_witness_mode(ref_spec, &overrides3, false),
    };
    if let Some(w3) = w3_opt {
        if let Some(v) = try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w3,
        ) {
            return Some(v);
        }
    }
    None
}

} // verus!
