//! Verified proof lemmas for `effects` declarative specifications.
pub use super::effects_store as store;

pub mod core {
    use crate::model_proofs::operational::core::*;
    use verikernel_model::effects::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::operational::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

/// Every declaration has a representable index in both the parameter map and Execution.
pub proof fn lemma_f32_buffer_id(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    i: int,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        0 <= i < s.domain.buffers@.len(),
    ensures
        (i as u32) as int == i,
        params[i].param_id as int == i,
        params[i].kind == (CoreParamKind::Ptr { buf_id: i as u32 }),
        ctx.params_u64.dom().contains(i as u32),
{
    hide(input_valid);
}

pub proof fn lemma_f32_cell_bounds(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    b: u32,
    p: Shape,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        f32_cell(s, inp, b, p),
    ensures
        p.len() == 1,
        ctx.params_u64.dom().contains(b),
        ctx.params_u64[b] as int <= f32_address(ctx, b, p),
        f32_address(ctx, b, p) % 4 == 0,
        f32_address(ctx, b, p) + 4 <= f32_end(s, inp, ctx, b) <= 18446744073709551616,
{
    lemma_f32_buffer_id(s, inp, params, ctx, mem, b as int);
    assert(params[b as int].param_id == b);
    assert(0 <= p[0] < buffer_shape(s, inp, b as int)[0]);
    crate::model_proofs::effects_ownership::element::lemma_bounds(
        Storage::F32,
        ctx.params_u64[b] as int,
        buffer_shape(s, inp, b as int)[0],
        p[0],
    );
}

pub(crate) proof fn lemma_overlapping_words(base: int, x: int, y: int)
    requires
        base + 4 * x < base + 4 * y + 4,
        base + 4 * y < base + 4 * x + 4,
    ensures
        x == y,
{
}

/// Even a single shared byte determines the same logical cell.
pub proof fn lemma_f32_overlap(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    b: u32,
    p: Shape,
    c: u32,
    q: Shape,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        f32_cell(s, inp, b, p),
        f32_cell(s, inp, c, q),
        f32_address(ctx, b, p) < f32_address(ctx, c, q) + 4,
        f32_address(ctx, c, q) < f32_address(ctx, b, p) + 4,
    ensures
        b == c,
        p == q,
{
    hide(input_valid);
    hide(buffer_shape);
    lemma_f32_cell_bounds(s, inp, params, ctx, mem, b, p);
    lemma_f32_cell_bounds(s, inp, params, ctx, mem, c, q);
    // Disjoint ranges exclude different buffers. Within one vector the
    // offsets differ by a multiple of four, but strict overlap makes that
    // difference smaller than four in magnitude. With rank one, equality
    // of the first indices gives equal coordinates.
    if b != c {
        assert(f32_end(s, inp, ctx, b) <= ctx.params_u64[c] as int || f32_end(s, inp, ctx, c)
            <= ctx.params_u64[b] as int);
        assert(false);
    }
    lemma_overlapping_words(ctx.params_u64[b] as int, p[0], q[0]);
    assert(p =~= q);
}

pub proof fn lemma_f32_write_index(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
)
    ensures
        forall|i: int| #[trigger]
            f32_write_indices(s, inp, ctx, events, b, p).contains(i) <==> 0 <= i < events.len()
                && events[i].is_write && f32_event_at(s, inp, ctx, events[i], b, p),
{
    lemma_int_range(0, events.len() as int);
}

/// An unowned byte in a read or write defeats permission, even if all required stores
/// are also present and all in-shape logical write counts look correct.
pub proof fn lemma_f32_unowned_byte(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    i: int,
    a: int,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        0 <= i < events.len(),
        events[i].addr <= a < events[i].addr + events[i].width,
        forall|b: u32|
            b < params.len() ==> a < ctx.params_u64[b] as int || a >= #[trigger] f32_end(
                s,
                inp,
                ctx,
                b,
            ),
    ensures
        !f32_accesses_allowed(s, inp, ctx, events),
{
    hide(f32_binding);
    if f32_accesses_allowed(s, inp, ctx, events) {
        let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, events[i], b, p);
        lemma_f32_cell_bounds(s, inp, params, ctx, mem, b, p);
        assert(b < params.len()) by {
            reveal(f32_binding);
        }
    }
}

pub proof fn lemma_step_byte(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    base: nat,
    a: int,
)
    requires
        spec_is_next(lines, ctx, state),
    ensures
        ({
            let mem = spec_next_state(lines, ctx, state).mem;
            match spec_step_mem_event(lines, ctx, state, base) {
                Some(e) if writes_byte(e, a) => mem.dom().contains(a) && mem[a] == e.bytes[a
                    - e.addr],
                _ => byte_unchanged(state.mem, mem, a),
            }
        }),
{
    // Derive the byte relation from the fetched instruction, not from an
    // assumed event log. On a successful store, spec_step_mem_event and the
    // memory update both use the pre-step address and source bits. A load
    // emits bytes too, but writes_byte excludes it from the update case.
    match lines[state.pc as int] {
        FlatPtxLine::Inst { inst } => {
            match inst {
                KernelInst::StGlobalF32 { addr_rd, val_f } => {
                    let addr = spec_current_rd(state, addr_rd)->Ok_0;
                    let word = spec_current_f(state, val_f)->Ok_0;
                    assert(spec_store_global_f32(state, addr_rd, val_f) is Ok);
                    assert(spec_next_state(lines, ctx, state).mem == spec_store_u32_le(
                        state.mem,
                        addr,
                        word,
                    ));
                    if addr <= a < addr + 4 {
                        assert(a == addr || a == addr + 1 || a == addr + 2 || a == addr + 3);
                    }
                },
                KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
                    crate::model_proofs::operational::bf16::lemma_store_effects(
                        ctx,
                        state,
                        addr_rd,
                        tmp_h,
                        val_f,
                        base,
                    );
                    let e = spec_step_mem_event(lines, ctx, state, base)->Some_0;
                    if e.addr <= a < e.addr + 2 {
                        assert(a == e.addr || a == e.addr + 1);
                    }
                },
                KernelInst::StGlobalU32 { addr_rd, val_r }
                | KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => {
                    let addr = spec_current_rd(state, addr_rd)->Ok_0;
                    let word = spec_current_r(state, val_r)->Ok_0;
                    assert(spec_next_state(lines, ctx, state).mem == spec_store_u32_le(
                        state.mem,
                        addr,
                        word,
                    ));
                    if addr <= a < addr + 4 {
                        assert(a == addr || a == addr + 1 || a == addr + 2 || a == addr + 3);
                    }
                },
                _ => {
                    assert(spec_next_state(lines, ctx, state).mem == state.mem);
                },
            }
        },
        _ => {},
    }
}

// This induction needs neither termination nor permission. Both projections
// stop at the first non-Next step. If that happens immediately (or n is zero),
// the collected sequence is empty and the original memory supplies the frame.
pub proof fn lemma_trace_byte(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    base: nat,
    n: nat,
    a: int,
)
    ensures
        trace_byte_effect(
            state.mem,
            spec_trace_state_after(lines, ctx, state, n).mem,
            spec_collect_trace_events_from(lines, ctx, state, base, n),
            a,
        ),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    if n > 0 && spec_is_next(lines, ctx, state) {
        let next = spec_next_state(lines, ctx, state);
        let rest = spec_collect_trace_events_from(lines, ctx, next, base + 1, (n - 1) as nat);
        let events = spec_collect_trace_events_from(lines, ctx, state, base, n);
        let after = spec_trace_state_after(lines, ctx, state, n).mem;
        lemma_step_byte(lines, ctx, state, base, a);
        lemma_trace_byte(lines, ctx, next, base + 1, (n - 1) as nat, a);
        assert(trace_byte_effect(next.mem, after, rest, a));
        // The suffix starts one dynamic step later in all cases. Shift its
        // event positions by one only if the head emitted an event. A store
        // at the head determines the final byte only if the suffix spares it.
        if let Some(e) = spec_step_mem_event(lines, ctx, state, base) {
            assert(events == seq![e] + rest);
            if forall|i: int| 0 <= i < rest.len() ==> !writes_byte(#[trigger] rest[i], a) {
                assert forall|j: int| 0 < j < events.len() implies !writes_byte(
                    #[trigger] events[j],
                    a,
                ) by {
                    assert(events[j] == rest[j - 1]);
                }
                assert(events[0] == e);
                if writes_byte(e, a) {
                    assert(after[a] == events[0].bytes[a - events[0].addr]);
                }
            } else {
                // The induction hypothesis supplies the *last* covering
                // store in rest. Reuse that witness in the longer sequence.
                let i = choose|i: int|
                    {
                        &&& 0 <= i < rest.len()
                        &&& writes_byte(#[trigger] rest[i], a)
                        &&& after[a] == rest[i].bytes[a - rest[i].addr]
                        &&& forall|j: int|
                            i < j < rest.len() ==> !writes_byte(#[trigger] rest[j], a)
                    };
                assert(events[i + 1] == rest[i]);
                assert forall|j: int| i + 1 < j < events.len() implies !writes_byte(
                    #[trigger] events[j],
                    a,
                ) by {
                    assert(events[j] == rest[j - 1]);
                }
            }
        }
    }
}

/// Every byte of a cell has exactly the same set of covering stores. This also rules out
/// stores overlapping a protected cell through a different tensor or coordinate.
pub proof fn lemma_f32_byte_writes(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
    a: int,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        f32_accesses_allowed(s, inp, ctx, events),
        f32_cell(s, inp, b, p),
        f32_address(ctx, b, p) <= a < f32_address(ctx, b, p) + 4,
    ensures
        forall|i: int| #[trigger]
            f32_write_indices(s, inp, ctx, events, b, p).contains(i) <==> 0 <= i < events.len()
                && writes_byte(events[i], a),
        protected_location(s, b as int, p) ==> f32_write_indices(s, inp, ctx, events, b, p)
            == Set::<int>::empty(),
{
    lemma_f32_write_index(s, inp, ctx, events, b, p);
    let indices = f32_write_indices(s, inp, ctx, events, b, p);
    assert forall|i: int|
        0 <= i < events.len() && writes_byte(#[trigger] events[i], a) implies indices.contains(i)
        && !protected_location(s, b as int, p) by {
        let e = events[i];
        let (c, q) = choose|c: u32, q: Shape| f32_permitted_at(s, inp, ctx, e, c, q);
        lemma_f32_overlap(s, inp, params, ctx, mem, b, p, c, q);
    }
    if protected_location(s, b as int, p) {
        assert(indices =~= Set::<int>::empty());
    }
}

pub(crate) proof fn lemma_f32_covered_store(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
)
    requires
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
        f32_cell(s, inp, b, p),
        !protected_location(s, b as int, p),
    ensures
        f32_write_indices(s, inp, ctx, events, b, p).len() == 1,
{
    let i = choose|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
            ctx,
            b,
            p,
        );
    // Coverage supplied an address match and rules out a second index.
    // Permission supplies the width missing from the coverage witness.
    let e = events[i];
    let (c, q) = choose|c: u32, q: Shape| f32_permitted_at(s, inp, ctx, e, c, q);
    assert(e.width == 4);
    lemma_f32_write_index(s, inp, ctx, events, b, p);
    assert(f32_write_indices(s, inp, ctx, events, b, p) =~= set![i]);
}

pub(crate) proof fn lemma_f32_image_byte(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
    a: int,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        trace_byte_effect(before, mem, events, a),
        f32_accesses_allowed(s, inp, ctx, events),
        f32_cell(s, inp, b, p),
        f32_address(ctx, b, p) <= a < f32_address(ctx, b, p) + 4,
    ensures
        if f32_write_indices(s, inp, ctx, events, b, p).len() == 0 {
            byte_unchanged(before, mem, a)
        } else {
            mem.dom().contains(a)
        },
{
    hide(f32_binding);
    hide(f32_accesses_allowed);
    hide(f32_write_indices);
    let indices = f32_write_indices(s, inp, ctx, events, b, p);
    lemma_f32_byte_writes(s, inp, params, ctx, before, events, b, p, a);
    if indices.len() == 0 {
        indices.lemma_len0_is_empty();
        assert forall|i: int| 0 <= i < events.len() implies !writes_byte(
            #[trigger] events[i],
            a,
        ) by {
            assert(!indices.contains(i));
        }
    } else {
        assert(indices.contains(indices.choose()));
        assert(writes_byte(events[indices.choose()], a));
    }
}

pub(crate) proof fn lemma_word_frame(before: Map<int, int>, after: Map<int, int>, addr: int)
    requires
        spec_bytes_initialized(before, addr, 4),
        byte_unchanged(before, after, addr),
        byte_unchanged(before, after, addr + 1),
        byte_unchanged(before, after, addr + 2),
        byte_unchanged(before, after, addr + 3),
    ensures
        spec_bytes_initialized(after, addr, 4),
        spec_load_u32_le(after, addr) == spec_load_u32_le(before, addr),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
}

pub(crate) proof fn lemma_word_initialized(mem: Map<int, int>, addr: int)
    requires
        mem.dom().contains(addr),
        mem.dom().contains(addr + 1),
        mem.dom().contains(addr + 2),
        mem.dom().contains(addr + 3),
    ensures
        spec_bytes_initialized(mem, addr, 4),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
}

pub(crate) proof fn lemma_f32_cell_effect(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    b: u32,
    p: Shape,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        forall|a: int| #[trigger] trace_byte_effect(before, mem, events, a),
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
        f32_cell(s, inp, b, p),
    ensures
        ({
            let addr = f32_address(ctx, b, p);
            let count = f32_write_indices(s, inp, ctx, events, b, p).len();
            &&& spec_bytes_initialized(mem, addr, 4)
            &&& if protected_location(s, b as int, p) {
                count == 0 && spec_load_u32_le(mem, addr) == old_bits(inp, b as int, p)
            } else {
                count == 1
            }
        }),
{
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(f32_write_indices);
    hide(spec_bytes_initialized);
    hide(spec_load_u32_le);
    hide(byte_unchanged);
    hide(domain_assumptions);
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    let addr = f32_address(ctx, b, p);
    // Protected cells inherit initialized input bits, so prove no byte
    // changed. For writable cells use the required store instead: it supplies
    // all four bytes, even when an Out cell was initially absent.
    let protected = protected_location(s, b as int, p);
    if protected {
        assert(readable_buffer(s, b as int));
        assert(spec_bytes_initialized(before, addr, 4));
        lemma_f32_byte_writes(s, inp, params, ctx, before, events, b, p, addr);
    } else {
        lemma_f32_covered_store(s, inp, ctx, events, b, p);
    }
    lemma_f32_image_byte(s, inp, params, ctx, before, mem, events, b, p, addr);
    lemma_f32_image_byte(s, inp, params, ctx, before, mem, events, b, p, addr + 1);
    lemma_f32_image_byte(s, inp, params, ctx, before, mem, events, b, p, addr + 2);
    lemma_f32_image_byte(s, inp, params, ctx, before, mem, events, b, p, addr + 3);
    if protected {
        lemma_word_frame(before, mem, addr);
    } else {
        lemma_word_initialized(mem, addr);
    }
}

pub proof fn lemma_f32_image_effects(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    acc_dtype: Storage,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        forall|a: int| #[trigger] trace_byte_effect(before, mem, events, a),
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
    ensures
        effects_satisfied(s, inp, &f32_image_observation(s, inp, ctx, mem, events, acc_dtype)),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> spec_bytes_initialized(mem, f32_address(ctx, b, p), 4),
{
    let ex = f32_image_observation(s, inp, ctx, mem, events, acc_dtype);
    assert forall|b: u32, p: Shape|
        #![trigger f32_cell(s, inp, b, p)]
        #![trigger (ex.writes)(b, p)]
        f32_cell(s, inp, b, p) implies {
        &&& spec_bytes_initialized(mem, f32_address(ctx, b, p), 4)
        &&& if protected_location(s, b as int, p) {
            (ex.writes)(b, p) == 0 && (ex.bits)(b, p) == old_bits(inp, b as int, p)
        } else {
            (ex.writes)(b, p) == 1
        }
    } by {
        lemma_f32_cell_effect(s, inp, params, ctx, before, mem, events, b, p);
    }
    assert forall|b: u32, p: Shape| #![trigger (ex.writes)(b, p)] !f32_cell(s, inp, b, p) implies (
    ex.writes)(b, p) == 0 by {
        lemma_f32_write_index(s, inp, ctx, events, b, p);
        assert(f32_write_indices(s, inp, ctx, events, b, p) =~= Set::<int>::empty());
    }
    assert(effects_satisfied(s, inp, &ex));
}

pub proof fn lemma_return_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    n: nat,
)
    requires
        spec_state_well_formed(state),
        spec_trace_ends(lines, ctx, state, n, spec_trace_outcome(lines, ctx, state, n)),
        spec_trace_outcome(lines, ctx, state, n) is Terminated,
    ensures
        spec_state_well_formed(spec_trace_state_after(lines, ctx, state, n)),
        spec_trace_outcome(lines, ctx, state, n) == StepOutcome::Terminated(
            spec_trace_state_after(lines, ctx, state, n),
        ),
    decreases n,
{
    if n > 0 {
        let next = spec_next_state(lines, ctx, state);
        assert(spec_step(lines, ctx, state) == StepOutcome::Next(next));
        lemma_step_result_well_formed(lines, ctx, state);
        lemma_return_state(lines, ctx, next, (n - 1) as nat);
    }
}

/// A finite event trace alone is insufficient: fault traces exist as well. Require a real
/// return, independent caller binding, access permissions, and physical store coverage.
pub proof fn lemma_f32_trace_effects(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
    acc_dtype: Storage,
)
    requires
        f32_binding(s, inp, params, ctx, state.mem),
        spec_state_well_formed(state),
        spec_trace_events(lines, ctx, state, n, events),
        spec_trace_outcome(lines, ctx, state, n) is Terminated,
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
    ensures
        spec_state_well_formed(spec_trace_state_after(lines, ctx, state, n)),
        spec_trace_ends(
            lines,
            ctx,
            state,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, state, n)),
        ),
        effects_satisfied(s, inp, &f32_observation(s, inp, lines, ctx, state, n, acc_dtype)),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> spec_bytes_initialized(
                spec_trace_state_after(lines, ctx, state, n).mem,
                f32_address(ctx, b, p),
                4,
            ),
{
    // spec_trace_events fixes both the endpoint length and equality to the
    // operational collector, so the events in the premises are exactly the
    // ones reconstructed inside the observation, including all loads.
    lemma_return_state(lines, ctx, state, n);
    let mem = spec_trace_state_after(lines, ctx, state, n).mem;
    assert forall|a: int| #[trigger] trace_byte_effect(state.mem, mem, events, a) by {
        lemma_trace_byte(lines, ctx, state, 0, n, a);
    }
    lemma_f32_image_effects(s, inp, params, ctx, state.mem, mem, events, acc_dtype);
}

/// A missing or duplicate store, or even a same-value protected store, independently
/// falsifies OpSpec effects. No assumption that the memory image changed is needed.
pub proof fn lemma_f32_write_violation(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    n: nat,
    events: Seq<MemoryEvent>,
    acc_dtype: Storage,
    b: u32,
    p: Shape,
)
    requires
        spec_trace_events(lines, ctx, state, n, events),
        f32_cell(s, inp, b, p),
        ({
            let addr = f32_address(ctx, b, p);
            if protected_location(s, b as int, p) {
                exists|i: int| f32_store_at(events, i, addr)
            } else {
                (forall|i: int| !f32_store_at(events, i, addr)) || (exists|i: int, j: int|
                    i < j && f32_store_at(events, i, addr) && f32_store_at(events, j, addr))
            }
        }),
    ensures
        !effects_satisfied(s, inp, &f32_observation(s, inp, lines, ctx, state, n, acc_dtype)),
{
    let ex = f32_observation(s, inp, lines, ctx, state, n, acc_dtype);
    let indices = f32_write_indices(s, inp, ctx, events, b, p);
    lemma_f32_write_index(s, inp, ctx, events, b, p);
    let addr = f32_address(ctx, b, p);
    assert forall|i: int| #[trigger] indices.contains(i) <==> f32_store_at(events, i, addr) by {}
    Set::lemma_is_singleton(indices);
    if effects_satisfied(s, inp, &ex) {
        assert((ex.writes)(b, p) == indices.len());
        if protected_location(s, b as int, p) {
            assert(indices.len() == 0);
            indices.lemma_len0_is_empty();
            let i = choose|i: int| f32_store_at(events, i, addr);
            assert(indices.contains(i));
        } else {
            // A singleton supplies a store, excluding the missing case.
            // The remaining violation supplies two different members.
            assert(indices.is_singleton());
            assert(indices.contains(indices.choose()));
            assert(f32_store_at(events, indices.choose(), addr));
            let (i, j) = choose|i: int, j: int|
                i < j && f32_store_at(events, i, addr) && f32_store_at(events, j, addr);
            assert(indices.contains(i) && indices.contains(j));
        }
    }
}

} // verus!
}
