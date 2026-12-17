//! Byte and occurrence controls for the completion relation, not execution witnesses.
use super::*;

verus! {

spec fn store(addr: int, word: int) -> MemoryEvent {
    MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: true,
        addr,
        width: 4,
        bytes: spec_u32_le_bytes(word),
    }
}

proof fn lemma_separate_writers()
    ensures
        ({
            let traces = seq![seq![store(16, 1)], seq![store(20, 2)]];
            let before = map![8int => 7int];
            let expected = spec_store_u32_le(spec_store_u32_le(before, 16, 1), 20, 2);
            &&& grid_completion(before, expected, traces)
            &&& expected[8] == 7 && !expected.dom().contains(9)
            &&& !grid_completion(before, expected.insert(9, 0), traces)
            &&& !grid_completion(before, expected.remove(8), traces)
        }),
{
    let traces = seq![seq![store(16, 1)], seq![store(20, 2)]];
    let before = map![8int => 7int];
    let expected = spec_store_u32_le(spec_store_u32_le(before, 16, 1), 20, 2);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        assert(t == 0 && u == 1 || t == 1 && u == 0);
    }
    assert forall|t: int, i: int| occurrence(traces, t, i) implies valid_event_data(
        #[trigger] traces[t][i],
    ) by {
        assert(t == 0 || t == 1);
        assert(i == 0);
    }
    lemma_grid_completion_exists(before, traces);
    let after = choose|after: Map<int, int>| grid_completion(before, after, traces);
    assert forall|a: int| #[trigger]
        expected.dom().contains(a) == after.dom().contains(a) && (expected.dom().contains(a)
            ==> expected[a] == after[a]) by {
        assert(grid_byte_effect(before, after, traces, a));
        if 16 <= a < 24 {
            let t = if a < 20 {
                0int
            } else {
                1int
            };
            assert(thread_writes_byte(traces, t, a)) by {
                assert(writes_byte(traces[t][0], a));
            }
            assert(latest_store(traces, t, 0, a));
            assert(a == 16 || a == 17 || a == 18 || a == 19 || a == 20 || a == 21 || a == 22 || a
                == 23);
        } else if exists|t: int| thread_writes_byte(traces, t, a) {
            let t = choose|t: int| thread_writes_byte(traces, t, a);
            let i = choose|i: int|
                occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a);
            assert(t == 0 || t == 1);
            assert(i == 0);
        }
    }
    assert(expected =~= after);
    assert(expected.dom().contains(8) && expected[8] == 7 && !expected.dom().contains(9));
    assert(expected.insert(9, 0).dom().contains(9));
    assert(!expected.remove(8).dom().contains(8));
    if grid_completion(before, expected.insert(9, 0), traces) {
        lemma_grid_completion_unique(before, expected, expected.insert(9, 0), traces);
    }
    if grid_completion(before, expected.remove(8), traces) {
        lemma_grid_completion_unique(before, expected, expected.remove(8), traces);
    }
}

proof fn lemma_conflicting_writers(before: Map<int, int>, after: Map<int, int>, word: int)
    ensures
        !grid_completion(before, after, seq![seq![store(16, 1)], seq![store(16, word)]]),
{
    let traces = seq![seq![store(16, 1)], seq![store(16, word)]];
    assert(conflicts(traces[0][0], traces[1][0]));
}

/// Coverage alone does not preserve a word. A second store at a different
/// address clears the sign byte of -0 without counting as a second cell write.
proof fn lemma_overlapping_store(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    b: u32,
    p: Shape,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        f32_cell(s, inp, b, p),
        f32_address(ctx, b, p) == 16,
        !protected_location(s, b as int, p),
        forall|c: u32, q: Shape| #[trigger]
            f32_cell(s, inp, c, q) && !protected_location(s, c as int, q) ==> c == b && q == p,
    ensures
        ({
            let traces = seq![
                seq![store(16, 0x80000000), MemoryEvent { step_index: 1, ..store(19, 0) }],
            ];
            &&& f32_store_coverage(s, inp, ctx, grid_events(traces))
            &&& !f32_accesses_allowed(s, inp, ctx, grid_events(traces))
            &&& exists|after: Map<int, int>|
                {
                    let ex = grid_f32_observation(s, inp, ctx, after, traces, Storage::F32);
                    &&& #[trigger] grid_completion(before, after, traces)
                    &&& (ex.writes)(b, p) == 1
                    &&& (ex.bits)(b, p) == 0
                }
        }),
{
    hide(f32_binding);
    let events = seq![store(16, 0x80000000), MemoryEvent { step_index: 1, ..store(19, 0) }];
    let traces = seq![events];
    lemma_single_thread(events);
    assert(f32_store_at(traces[0], 0, f32_address(ctx, b, p)));
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && #[trigger] traces[t][i].is_write
            && #[trigger] traces[u][j].is_write && traces[t][i].addr == traces[u][j].addr implies t
        == u && i == j by {
        assert(t == 0 && u == 0);
        assert((i == 0 || i == 1) && (j == 0 || j == 1));
    }
    lemma_grid_store_coverage(s, inp, ctx, traces);
    lemma_f32_write_index(s, inp, ctx, events, b, p);
    let indices = f32_write_indices(s, inp, ctx, events, b, p);
    assert(indices =~= set![0int]);
    if f32_accesses_allowed(s, inp, ctx, events) {
        lemma_f32_byte_writes(s, inp, params, ctx, before, events, b, p, 19);
        assert(indices.contains(1));
    }
    assert forall|t: int, i: int| occurrence(traces, t, i) implies valid_event_data(
        #[trigger] traces[t][i],
    ) by {
        assert(t == 0);
        assert(i == 0 || i == 1);
    }
    lemma_grid_completion_exists(before, traces);
    let after = choose|after: Map<int, int>| grid_completion(before, after, traces);
    assert forall|a: int| 16 <= a < 20 implies #[trigger] after[a] == 0 by {
        let i = if a == 19 {
            1int
        } else {
            0int
        };
        assert(a == 16 || a == 17 || a == 18 || a == 19);
        assert(latest_store(traces, 0, i, a));
        assert(thread_writes_byte(traces, 0, a));
        assert(grid_byte_effect(before, after, traces, a));
    }
    let ex = grid_f32_observation(s, inp, ctx, after, traces, Storage::F32);
    assert((ex.bits)(b, p) == 0 && (ex.writes)(b, p) == 1);
}

/// Even on identical final images the counts distinguish absence, one store,
/// and a repeated local store. The latter does not require a cross-thread race.
proof fn lemma_equal_store_counts(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    b: u32,
    p: Shape,
)
    requires
        f32_cell(s, inp, b, p),
    ensures
        ({
            let addr = f32_address(ctx, b, p);
            let w = store(addr, 1);
            let mem = spec_store_u32_le(Map::empty(), addr, 1);
            let observe = |traces: Seq<Seq<MemoryEvent>>|
                grid_f32_observation(s, inp, ctx, mem, traces, Storage::F32);
            let missing = observe(seq![seq![]]);
            let once = observe(seq![seq![w]]);
            let twice = observe(seq![seq![w, MemoryEvent { step_index: 1, ..w }]]);
            &&& (missing.writes)(b, p) == 0 && (once.writes)(b, p) == 1 && (twice.writes)(b, p) == 2
            &&& (missing.bits)(b, p) == 1 && (once.bits)(b, p) == 1 && (twice.bits)(b, p) == 1
            &&& !effects_satisfied(s, inp, &twice)
            &&& if protected_location(s, b as int, p) {
                !effects_satisfied(s, inp, &once)
            } else {
                !effects_satisfied(s, inp, &missing)
            }
        }),
{
    let addr = f32_address(ctx, b, p);
    let w = store(addr, 1);
    let zero: Seq<MemoryEvent> = seq![];
    let one = seq![w];
    let two = seq![w, MemoryEvent { step_index: 1, ..w }];
    lemma_single_thread(zero);
    lemma_single_thread(one);
    lemma_single_thread(two);
    lemma_f32_write_index(s, inp, ctx, zero, b, p);
    lemma_f32_write_index(s, inp, ctx, one, b, p);
    lemma_f32_write_index(s, inp, ctx, two, b, p);
    assert(f32_write_indices(s, inp, ctx, zero, b, p) =~= Set::<int>::empty());
    assert(f32_write_indices(s, inp, ctx, one, b, p) =~= set![0int]);
    assert(f32_write_indices(s, inp, ctx, two, b, p) =~= set![0int, 1int]);
    let mem = spec_store_u32_le(Map::empty(), addr, 1);
    let observe = |traces: Seq<Seq<MemoryEvent>>|
        grid_f32_observation(s, inp, ctx, mem, traces, Storage::F32);
    let missing = observe(seq![zero]);
    let once = observe(seq![one]);
    let twice = observe(seq![two]);
    assert((missing.writes)(b, p) == 0 && (once.writes)(b, p) == 1 && (twice.writes)(b, p) == 2);
    assert((missing.bits)(b, p) == 1 && (once.bits)(b, p) == 1 && (twice.bits)(b, p) == 1);
    assert(!effects_satisfied(s, inp, &twice));
    if protected_location(s, b as int, p) {
        assert(!effects_satisfied(s, inp, &once));
    } else {
        assert(!effects_satisfied(s, inp, &missing));
    }
}

} // verus!
