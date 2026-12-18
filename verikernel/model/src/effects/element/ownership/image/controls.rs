//! Physical traces, not witnesses of instruction execution.
use super::*;
use verimath_model::opspec::Access;

verus! {

spec fn first() -> int {
    18446744073709551608
}

/// F32 Out[1] followed by BF16 InOut[2]. Both halfwords initially hold -0.
spec fn adjacent(s: &OpSpec, inp: &InputState, ctx: ThreadContext) -> bool {
    &&& s.domain.buffers@.len() == 2
    &&& ctx.params_u64[0] == first() && ctx.params_u64[1] == first() + 4
    &&& buffer_dtype_at(s, 0) == Storage::F32 && buffer_dtype_at(s, 1) == Storage::Bf16
    &&& buffer_shape(s, inp, 0) == seq![1int] && buffer_shape(s, inp, 1) == seq![2int]
    &&& access_at(s, 0) == Some(Access::Out) && !null_slot_protected_at(s, 0)
    &&& access_at(s, 1) == Some(Access::InOut) && null_slot_protected_at(s, 1)
    &&& old_bits(inp, 1, seq![0int]) == 0x8000 && old_bits(inp, 1, seq![1int]) == 0x8000
}

spec fn mixed() -> Seq<Seq<MemoryEvent>> {
    let read = MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: false,
        addr: first() + 4,
        width: 2,
        bytes: seq![0int, 128int],
    };
    let word = MemoryEvent {
        step_index: 1,
        pc: 1,
        is_write: true,
        addr: first(),
        width: 4,
        bytes: seq![0int, 0int, 0int, 128int],
    };
    let half = MemoryEvent { step_index: 1, pc: 2, addr: first() + 6, is_write: true, ..read };
    seq![
        seq![read, word],
        seq![read, half, MemoryEvent { step_index: 2, pc: 3, is_write: false, ..half }],
    ]
}

proof fn mixed_data()
    ensures
        conflict_free(mixed()),
        grid_event_data(mixed()),
{
    let ts = mixed();
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(ts, t, i) && occurrence(ts, u, j) && t != u implies !conflicts(
        #[trigger] ts[t][i],
        #[trigger] ts[u][j],
    ) by {
        assert(t == 0 && u == 1 || t == 1 && u == 0);
        assert((i == 0 || i == 1 || i == 2) && (j == 0 || j == 1 || j == 2));
    }
    assert forall|t: int, i: int| occurrence(ts, t, i) implies valid_event_data(
        #[trigger] ts[t][i],
    ) by {
        assert(t == 0 || t == 1);
        assert(i == 0 || i == 1 || i == 2);
    }
}

proof fn mixed_events(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    requires
        adjacent(s, inp, ctx),
    ensures
        accesses_allowed(s, inp, ctx, grid_events(mixed())),
        store_coverage(s, inp, ctx, grid_events(mixed())),
{
    hide(buffer_shape);
    hide(grid_events);
    hide(grid_origin);
    hide(grid_index);
    let ts = mixed();
    let events = grid_events(ts);
    let zero = seq![0int];
    let one = seq![1int];
    lemma_grid_index(ts, 0, 1);
    lemma_grid_index(ts, 1, 1);
    let word = grid_index(ts, 0, 1);
    let half = grid_index(ts, 1, 1);
    assert(events[word].is_write && events[half].is_write);
    assert(events[word].addr != events[half].addr);
    let allowed = |e: MemoryEvent| exists|b: u32, p: Shape| permitted_at(s, inp, ctx, e, b, p);
    assert forall|k: int| 0 <= k < events.len() implies allowed(#[trigger] events[k]) && (
    events[k].is_write ==> k == word || k == half) by {
        lemma_grid_origin(ts, k);
        let (t, i) = grid_origin(ts, k);
        assert(t == 0 || t == 1);
        if i == 0 {
            assert(permitted_at(s, inp, ctx, events[k], 1, zero));
        } else if t == 0 {
            assert(i == 1 && permitted_at(s, inp, ctx, events[k], 0, zero));
        } else {
            assert(i == 1 || i == 2);
            assert(permitted_at(s, inp, ctx, events[k], 1, one));
        }
    }
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && event_at(
            s,
            inp,
            ctx,
            events[i],
            b,
            p,
        ) by {
        assert(0 <= p[0] < buffer_shape(s, inp, b as int)[0]);
        if b == 0 {
            assert(p =~= zero);
            assert(event_at(s, inp, ctx, events[word], b, p));
        } else {
            assert(b == 1);
            assert(p =~= one);
            assert(event_at(s, inp, ctx, events[half], b, p));
        }
    }
}

proof fn rejected_counts(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    requires
        adjacent(s, inp, ctx),
{
    hide(buffer_shape);
    let word = mixed()[0][1];
    let half = mixed()[1][1];
    let missing = seq![word];
    let twice = seq![word, half, MemoryEvent { step_index: 2, ..half }];
    lemma_single_thread(missing);
    lemma_single_thread(twice);
    assert(!store_coverage(s, inp, ctx, grid_events(seq![missing]))) by {
        assert(f32_cell(s, inp, 1, seq![1int]));
        assert forall|i: int| 0 <= i < missing.len() implies !event_at(
            s,
            inp,
            ctx,
            #[trigger] missing[i],
            1,
            seq![1int],
        ) by {
            assert(i == 0);
        }
    }
    if store_coverage(s, inp, ctx, grid_events(seq![twice])) {
        assert(twice[1].bytes == twice[2].bytes);
        lemma_store_unique(s, inp, ctx, seq![twice], 0, 1, 0, 2);
        assert(false);
    }
}

proof fn rejected_images(before: Map<int, int>, after: Map<int, int>)
    requires
        grid_completion(before, after, mixed()),
        after.dom().contains(first() + 5) && after[first() + 5] == 128,
        after.dom().contains(first() + 7) && after[first() + 7] == 128,
        !after.dom().contains(first() - 1),
{
    let a = first();
    let bad = seq![
        after.insert(a + 7, 0),
        after.remove(a + 7),
        after.insert(a + 5, 0),
        after.remove(a + 5),
        after.insert(a - 1, 0),
    ];
    assert forall|i: int| 0 <= i < bad.len() implies !grid_completion(
        before,
        #[trigger] bad[i],
        mixed(),
    ) by {
        if grid_completion(before, bad[i], mixed()) {
            lemma_grid_completion_unique(before, after, bad[i], mixed());
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
            assert(bad[0][a + 7] == 0 && !bad[1].dom().contains(a + 7));
            assert(bad[2][a + 5] == 0 && !bad[3].dom().contains(a + 5));
            assert(bad[4].dom().contains(a - 1));
            assert(bad[i] != after);
        }
    }
}

/// Realize a sparse input, then derive the completion rather than supplying
/// final words. The last event in thread one reads, but does not replace, -0.
proof fn last_halfword(s: &OpSpec, inp: &InputState, params: Seq<CoreParamDecl>, ctx: ThreadContext)
    requires
        layout(s, inp, params, ctx),
        adjacent(s, inp, ctx),
{
    hide(layout);
    hide(binding);
    hide(buffer_shape);
    hide(accesses_allowed);
    hide(store_coverage);
    hide(grid_completion);
    hide(effects_satisfied);
    hide(write_indices);
    let before = lemma_realize(s, inp, params, ctx);
    let a = first();
    let zero = seq![0int];
    let one = seq![1int];
    assert(!before.dom().contains(a - 1)) by {
        if before.dom().contains(a - 1) {
            let gap = a - 1;
            let b = choose|b: u32| supplies_byte(s, inp, ctx, b, gap);
            assert(b == 0 || b == 1);
        }
    }
    let ts = mixed();
    mixed_events(s, inp, ctx);
    mixed_data();
    lemma_grid_completion_exists(before, ts);
    let after = choose|after: Map<int, int>| grid_completion(before, after, ts);
    lemma_effects(s, inp, params, ctx, before, after, ts, Storage::F32);
    let ex = observation(s, inp, ctx, after, ts, Storage::F32);
    let word = lemma_writer(s, inp, params, ctx, before, after, ts, 0, zero);
    let half = lemma_writer(s, inp, params, ctx, before, after, ts, 1, one);
    lemma_store_unique(s, inp, ctx, ts, word.0, word.1, 0, 1);
    lemma_store_unique(s, inp, ctx, ts, half.0, half.1, 1, 1);
    assert(latest_store(ts, 1, 1, a + 7));
    assert(after.dom().contains(a + 7) && after[a + 7] == 128);
    assert((ex.bits)(0, zero) == 0x80000000 && (ex.writes)(0, zero) == 1);
    assert((ex.bits)(1, one) == 0x8000 && (ex.writes)(1, one) == 1);
    assert((ex.bits)(1, one) == old_bits(inp, 1, one) && (ex.bits)(1, one) != 0);
    lemma_protected(s, inp, params, ctx, before, after, ts, 1, zero);
    assert((ex.bits)(1, zero) == 0x8000 && (ex.writes)(1, zero) == 0);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(after.dom().contains(a + 5) && after[a + 5] == 128);
    assert forall|b: u32, p: Shape| #[trigger]
        owns_byte(s, inp, ctx, b, p, a - 1) implies protected_location(s, b as int, p) by {
        lemma_cell_bounds(s, inp, params, ctx, before, b, p);
        assert(b == 0 || b == 1);
    }
    lemma_frame(s, inp, ctx, before, after, ts, a - 1);
    rejected_images(before, after);
    rejected_counts(s, inp, ctx);
}

/// The empty grid of events is sufficient when all slots are protected.
/// In particular, a one-element InOut with a protected first slot need not
/// execute a same-value store to obtain a completed observation.
proof fn no_writes(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
)
    requires
        binding(s, inp, params, ctx, before),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> protected_location(s, b as int, p),
    ensures
        effects_satisfied(s, inp, &observation(s, inp, ctx, before, seq![seq![]], Storage::F32)),
{
    hide(binding);
    hide(effects_satisfied);
    let events = Seq::<MemoryEvent>::empty();
    let ts = seq![events];
    lemma_single_thread(events);
    assert forall|a: int| #[trigger] grid_byte_effect(before, before, ts, a) by {
        lemma_grid_byte(ts, a);
    }
    lemma_effects(s, inp, params, ctx, before, before, ts, Storage::F32);
}

} // verus!
