//! Verified proof lemmas for `ideal` declarative specifications.
pub use super::ideal_grid as grid;

pub mod core {
    use crate::model_proofs::effects::core::*;
    use verikernel_model::effects::*;
    use verikernel_model::hardware::scalar::ex2;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::operational::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn lemma_transport_transfer(inst: KernelInst, ctx: ThreadContext, pre: ThreadState)
    requires
        spec_transport_inst(inst),
        spec_exec_inst(inst, ctx, pre) is Ok,
    ensures
        ideal_transfer(inst, pre, empty_ideal()) == Some(empty_ideal()),
{
    // With no overrides to copy, every F32 transfer either leaves the maps
    // alone or removes an absent key. Extensional equality (~=) proves the
    // latter changes neither the domain nor any mapped value.
    let v = empty_ideal();
    assert forall|id: u32| v.regs.remove(id) == v.regs by {
        assert(v.regs.remove(id) =~= v.regs);
    }
    assert forall|addr: int| v.words.remove(addr) == v.words by {
        assert(v.words.remove(addr) =~= v.words);
    }
    match inst {
        KernelInst::MovF32 { src_f32, .. } | KernelInst::SelpF32 { a_f32: src_f32, .. } => {
            assert(operand_override(v, src_f32) == None::<Cut>);
        },
        KernelInst::LdGlobalF32 { .. } | KernelInst::StGlobalF32 { .. } => {},
        _ => {},
    }
}

/// Conservation for any successful prefix, even without a finite endpoint.
pub proof fn lemma_transport_shadow_agrees(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        transport_lines(lines),
        forall|k: nat|
            k < n ==> #[trigger] spec_is_next(
                lines,
                ctx,
                spec_trace_state_after(lines, ctx, init, k),
            ),
    ensures
        ideal_after(lines, ctx, init, n) == Some(empty_ideal()),
    decreases n,
{
    hide(ideal_transfer);
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    if n > 0 {
        let k = (n - 1) as nat;
        let pre = spec_trace_state_after(lines, ctx, init, k);
        lemma_transport_shadow_agrees(lines, ctx, init, k);
        assert(spec_is_next(lines, ctx, pre));
        if let FlatPtxLine::Inst { inst } = lines[pre.pc as int] {
            lemma_transport_transfer(inst, ctx, pre);
        }
    }
}

pub proof fn lemma_trace_successful_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    outcome: StepOutcome,
)
    requires
        spec_trace_ends(lines, ctx, init, n, outcome),
    ensures
        forall|k: nat|
            k < n ==> #[trigger] spec_is_next(
                lines,
                ctx,
                spec_trace_state_after(lines, ctx, init, k),
            ),
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        let next = spec_next_state(lines, ctx, init);
        lemma_trace_successful_prefix(lines, ctx, next, (n - 1) as nat, outcome);
        assert forall|k: nat| k < n implies #[trigger] spec_is_next(
            lines,
            ctx,
            spec_trace_state_after(lines, ctx, init, k),
        ) by {
            if k > 0 {
                assert(spec_is_next(
                    lines,
                    ctx,
                    spec_trace_state_after(lines, ctx, next, (k - 1) as nat),
                ));
            }
        }
    }
}

/// On transport traces, once physical effects establish initialization, ideal equality
/// is equivalent to comparing the decoded final observation to the formula.
pub proof fn lemma_transport_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        transport_lines(lines),
        f32_binding(s, inp, params, ctx, init.mem),
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(
                spec_trace_state_after(lines, ctx, init, n).mem,
                f32_address(ctx, b, pos),
                4,
            ),
    ensures
        ideal_outputs_match(s, inp, lines, ctx, init, n) == f32_transport_algebraic(
            s,
            inp,
            &f32_observation(s, inp, lines, ctx, init, n, Storage::F32),
        ),
{
    hide(f32_binding);
    hide(spec_trace_state_after);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(ideal_image_matches);
    hide(f32_transport_algebraic);
    let state = spec_trace_state_after(lines, ctx, init, n);
    lemma_trace_successful_prefix(lines, ctx, init, n, StepOutcome::Terminated(state));
    lemma_transport_shadow_agrees(lines, ctx, init, n);
    lemma_transport_image_matches(
        s,
        inp,
        params,
        ctx,
        init.mem,
        state,
        spec_collect_trace_events(lines, ctx, init, n),
    );
}

/// Without overrides, both algebraic checks use the same finite F32 decoding
/// even for protected cells. Event counts do not enter this comparison.
pub(crate) proof fn lemma_transport_image_matches(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    state: ThreadState,
    events: Seq<MemoryEvent>,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(
                state.mem,
                f32_address(ctx, b, pos),
                4,
            ),
    ensures
        ideal_image_matches(s, inp, ctx, state, empty_ideal()) == f32_transport_algebraic(
            s,
            inp,
            &f32_image_observation(s, inp, ctx, state.mem, events, Storage::F32),
        ),
{
    hide(input_valid);
    hide(eval_expr);
    hide(reference_value_defined);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(spec_load_u32_le);
    // Empty maps alone do not justify decoding memory. Cell bounds give
    // aligned addresses and the initialization premise (available from
    // lemma_f32_trace_effects) makes the four-byte read meaningful. Both
    // comparisons still reject nonfinite words in ExactAlgebraic mode.
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_dtype_at(s, i)
        == Storage::F32 by {
        lemma_f32_buffer_id(s, inp, params, ctx, before, i);
    }
    let exec = f32_image_observation(s, inp, ctx, state.mem, events, Storage::F32);
    assert forall|b: u32, pos: Shape|
        b < s.domain.buffers@.len() && #[trigger] inside(
            buffer_shape(s, inp, b as int),
            pos,
        ) implies {
        let bits = (exec.bits)(b, pos);
        &&& pos.len() == 1
        &&& ideal_word(state, empty_ideal(), f32_address(ctx, b, pos)) == ideal_f32(bits, None)
    } by {
        assert(f32_cell(s, inp, b, pos));
        lemma_f32_cell_bounds(s, inp, params, ctx, before, b, pos);
    }
}

} // verus!
}

pub mod sfu {
    use verikernel_model::effects::*;
    use verikernel_model::hardware::scalar::ex2;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::operational::*;
    use verimath_model::analysis;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::positive;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

/// The scale is part of the fetched multiply, not inferred from a familiar
/// word. Read the product before overwriting its register, including in place.
pub proof fn lemma_scaled_exponent(
    pre: ThreadState,
    next: ThreadState,
    v: IdealValues,
    delta: RegF32,
    arg: RegF32,
    dst: RegF32,
    bits: u32,
    score: Cut,
    shift: Cut,
)
    requires
        score.wf(),
        shift.wf(),
        ideal_reg(pre, v, delta) == Some(score.sub(shift)),
        Storage::F32.finite(bits as int),
        spec_current_f(next, arg) matches Ok(word) && Storage::F32.finite(word),
    ensures
        ({
            let scale = Constant::InvLog { n: 2 };
            let source = F32Operand::Rounded { value: scale, bits };
            let mul = KernelInst::MulRnF32 { dst_f: arg, lhs_f: delta, rhs_f32: source };
            let exp = KernelInst::Ex2ApproxF32 { dst_f: dst, src_f: arg, ftz: true };
            let x = score.sub(shift);
            let product = x.mul(scale.exact());
            let w = write_ideal_reg(v, arg, Some(product));
            &&& product.wf() && x.exp().wf() && x.exp().above(0real)
            &&& ideal_transfer(mul, pre, v) == Some(w)
            &&& ideal_transfer(exp, next, w) == Some(write_ideal_reg(w, dst, Some(x.exp())))
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    crate::model_proofs::hardware_ex2::base::lemma_scaled_difference(score, shift);
}

/// On a positive exact operand the signed quotient agrees with the
/// reciprocal used by normalization. The stored word need not be exact.
pub proof fn lemma_reciprocal(pre: ThreadState, v: IdealValues, src: RegF32, dst: RegF32, x: Cut)
    requires
        x.wf(),
        x.above(0real),
        ideal_reg(pre, v, src) == Some(x),
    ensures
        x.reciprocal().wf(),
        x.reciprocal().above(0real),
        ideal_transfer(KernelInst::RcpApproxFtzF32 { dst_f: dst, src_f: src }, pre, v) == Some(
            write_ideal_reg(v, dst, Some(x.reciprocal())),
        ),
{
    hide(Storage::finite);
    hide(Storage::decode);
    verimath_check::model_proofs::analysis::lemma_point(0real);
    assert(x != Cut::point(0real));
    verimath_check::model_proofs::analysis::positive::lemma_reciprocal(x);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(x, 0real);
    verimath_check::model_proofs::analysis::ring::lemma_mul_one(x.reciprocal());
    reveal(Cut::div);
    reveal(Cut::abs);
}

} // verus!
}

pub mod views {
    use crate::model_proofs::ideal::core::*;
    use crate::model_proofs::operational::core::*;
    use crate::model_proofs::visibility::*;
    use verikernel_model::effects::*;
    use verikernel_model::footprint::*;
    use verikernel_model::hardware::scalar::ex2;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::views::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::operational::scalar::*;
    use verikernel_model::operational::*;
    use verikernel_model::visibility::*;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

/// Transfers inspect registers and sparse overrides, not the refreshed byte map.
pub(crate) proof fn lemma_private_transfer(
    inst: KernelInst,
    a: ThreadState,
    b: ThreadState,
    v: IdealValues,
)
    requires
        spec_same_private(a, b),
    ensures
        ideal_transfer(inst, a, v) == ideal_transfer(inst, b, v),
{
    hide(ideal_f32);
}

/// One context fixes the choice stream. No final successful attempt or defined
/// ideal result is assumed. Including the terminal attempt yields `None`.
pub proof fn lemma_visible_ideal_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    states: Seq<ThreadState>,
    k: nat,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        spec_candidate_prefix(lines, ctx, init, states),
        spec_local_visibility(lines, ctx, init, states),
        k <= states.len(),
    ensures
        k <= n + 1,
        local_ideal_after(lines, ctx, states, k) == ideal_after(lines, ctx, init, k),
        k > n ==> local_ideal_after(lines, ctx, states, k) is None,
        spec_local_events_before(lines, ctx, states, k) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            k,
        ),
    decreases k,
{
    hide(ideal_transfer);
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_visible_ideal_replay(lines, ctx, init, n, states, i);
        lemma_visible_replay(lines, ctx, init, n, states, i);
        let s = states[i as int];
        let reference = spec_trace_state_after(lines, ctx, init, i);
        if i < n {
            lemma_trace_successful_prefix(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            );
            assert(spec_is_next(lines, ctx, reference));
            if let Some(v) = local_ideal_after(lines, ctx, states, i) {
                if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
                    lemma_private_transfer(inst, s, reference, v);
                }
            }
        } else {
            assert(lines[reference.pc as int] is Ret);
        }
    }
}

/// The incoming ideal registers may come from either a scalar fold or a joint shuffle.
pub proof fn lemma_word_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    i: nat,
    addr: int,
    before: IdealValues,
    after: IdealValues,
)
    requires
        ideal_step(lines, ctx, s, before) == Some(after),
    ensures
        match spec_step_mem_event(lines, ctx, s, i) {
            Some(e) => {
                &&& spec_mem_event_fields(lines, ctx, s, i, e)
                &&& if e.is_write && e.addr == addr {
                    match lines[s.pc as int] {
                        FlatPtxLine::Inst { inst } => store_provenance(inst, s, before) == Some(
                            after.words.get(addr),
                        ),
                        _ => false,
                    }
                } else {
                    after.words.get(addr) == before.words.get(addr)
                }
            },
            None => after.words.get(addr) == before.words.get(addr),
        },
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(store_provenance);
    hide(ideal_reg);
    lemma_step_mem_event_iff_access(lines, ctx, s, i);
    if let Some(e) = spec_step_mem_event(lines, ctx, s, i) {
        lemma_step_mem_event_fields(lines, ctx, s, i, e);
    }
}

/// Return the *event index* of the last write starting at `addr`, distinct from its step index.
/// Absence of a write excludes any entry; absence of an entry alone does not
/// exclude writes. This needs only a defined fold, even before replay.
pub proof fn lemma_local_word_override(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
    addr: int,
    v: IdealValues,
) -> (last: Option<int>)
    requires
        k <= states.len(),
        local_ideal_after(lines, ctx, states, k) == Some(v),
    ensures
        ({
            let events = spec_local_events_before(lines, ctx, states, k);
            match last {
                None => {
                    &&& !v.words.dom().contains(addr)
                    &&& forall|j: int|
                        0 <= j < events.len() ==> !(#[trigger] events[j].is_write && events[j].addr
                            == addr)
                },
                Some(i) => {
                    &&& 0 <= i < events.len()
                    &&& events[i].step_index < k
                    &&& events[i].is_write && events[i].addr == addr
                    &&& store_override(lines, ctx, states, events[i], v.words.get(addr))
                    &&& forall|j: int|
                        i < j < events.len() ==> !(#[trigger] events[j].is_write && events[j].addr
                            == addr)
                },
            }
        }),
    decreases k,
{
    hide(ideal_step);
    hide(store_override);
    hide(spec_step_mem_event);
    if k == 0 {
        None
    } else {
        let i = (k - 1) as nat;
        let before = local_ideal_after(lines, ctx, states, i)->Some_0;
        let prior = spec_local_events_before(lines, ctx, states, i);
        lemma_word_step(lines, ctx, states[i as int], i, addr, before, v);
        match spec_step_mem_event(lines, ctx, states[i as int], i) {
            Some(e) if e.is_write && e.addr == addr => {
                reveal(store_override);
                assert(store_override(lines, ctx, states, e, v.words.get(addr)));
                Some(prior.len() as int)
            },
            _ => lemma_local_word_override(lines, ctx, states, i, addr, before),
        }
    }
}

} // verus!
}
