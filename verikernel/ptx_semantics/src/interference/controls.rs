//! Concrete access patterns, independent of a scheduler or a memory join.
use super::*;
use verikernel_spec_model::opspec::expr::*;

verus! {

proof fn lemma_pair(e: MemoryEvent, f: MemoryEvent)
    ensures
        grid_events(seq![seq![e], seq![f]]) == seq![e, f],
        conflict_free(seq![seq![e], seq![f]]) <==> !conflicts(e, f),
{
    let traces = seq![seq![e], seq![f]];
    reveal_with_fuel(Seq::<_>::flatten, 3);
    assert(grid_events(traces) =~= seq![e, f]);
    assert(traces[0][0] == e && traces[1][0] == f);
    if !conflicts(e, f) {
        assert forall|t: int, i: int, u: int, j: int|
            occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
            #[trigger] traces[t][i],
            #[trigger] traces[u][j],
        ) by {
            assert(t == 0 && u == 1 || t == 1 && u == 0);
        }
    }
}

spec fn store() -> MemoryEvent {
    MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: true,
        addr: 16,
        width: 4,
        bytes: spec_u32_le_bytes(0x40000000),
    }
}

proof fn lemma_shared_and_disjoint_accesses()
    ensures
        ({
            let w = store();
            let r = MemoryEvent { is_write: false, ..w };
            &&& conflict_free(seq![seq![r], seq![r]])
            &&& !conflict_free(seq![seq![w], seq![MemoryEvent { addr: 19, ..r }]])
            &&& !conflict_free(seq![seq![w], seq![MemoryEvent { addr: 19, ..w }]])
            &&& conflict_free(seq![seq![w], seq![MemoryEvent { addr: 20, ..w }]])
            &&& conflict_free(
                seq![seq![w], seq![MemoryEvent { addr: 17, width: 0, bytes: seq![], ..r }]],
            )
        }),
{
    let w = store();
    let r = MemoryEvent { is_write: false, ..w };
    lemma_pair(r, r);
    lemma_pair(w, MemoryEvent { addr: 19, ..r });
    lemma_pair(w, MemoryEvent { addr: 19, ..w });
    lemma_pair(w, MemoryEvent { addr: 20, ..w });
    lemma_pair(w, MemoryEvent { addr: 17, width: 0, bytes: seq![], ..r });
}

proof fn lemma_equal_stores(s: &OpSpec, inp: &InputState, ctx: ThreadContext)
    ensures
        ({
            let w = store();
            let local = seq![seq![w, MemoryEvent { step_index: 1, ..w }]];
            let shared = seq![seq![w], seq![w]];
            &&& conflict_free(local)
            &&& !conflict_free(shared)
            &&& !f32_store_coverage(s, inp, ctx, grid_events(local))
            &&& !f32_store_coverage(s, inp, ctx, grid_events(shared))
        }),
{
    let w = store();
    let local = seq![seq![w, MemoryEvent { step_index: 1, ..w }]];
    let shared = seq![seq![w], seq![w]];
    lemma_single_thread(local[0]);
    lemma_pair(w, w);
    if f32_store_coverage(s, inp, ctx, grid_events(local)) {
        lemma_grid_store_unique(s, inp, ctx, local, 0, 0, 0, 1);
    }
    if f32_store_coverage(s, inp, ctx, grid_events(shared)) {
        lemma_grid_store_unique(s, inp, ctx, shared, 0, 0, 1, 0);
    }
}

/// The only writer stores two; a different thread reads the old one. Store coverage
/// cannot distinguish this InOut hazard from the lone store. Own reloads are allowed.
proof fn lemma_inout_hazard(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32, p: Shape)
    ensures
        ({
            let w = store();
            let r = MemoryEvent { is_write: false, bytes: spec_u32_le_bytes(0x3f800000), ..w };
            let traces = seq![seq![w], seq![r]];
            let events = grid_events(traces);
            &&& !conflict_free(traces)
            &&& f32_store_at(events, 0, 16) && events.len() == 2 && !events[1].is_write
            &&& f32_store_coverage(s, inp, ctx, events) <==> forall|c: u32, q: Shape| #[trigger]
                f32_cell(s, inp, c, q) && !protected_location(s, c as int, q) ==> f32_address(
                    ctx,
                    c,
                    q,
                ) == 16
            &&& f32_cell(s, inp, b, p) && f32_address(ctx, b, p) == 16 && !protected_location(
                s,
                b as int,
                p,
            ) && readable_buffer(s, b as int) ==> f32_accesses_allowed(s, inp, ctx, events)
            &&& conflict_free(
                seq![seq![w, MemoryEvent { step_index: 1, pc: 1, is_write: false, ..w }]],
            )
        }),
{
    let w = store();
    let r = MemoryEvent { is_write: false, bytes: spec_u32_le_bytes(0x3f800000), ..w };
    lemma_pair(w, r);
    lemma_single_thread(seq![w, MemoryEvent { step_index: 1, pc: 1, is_write: false, ..w }]);
    if f32_cell(s, inp, b, p) && f32_address(ctx, b, p) == 16 && !protected_location(s, b as int, p)
        && readable_buffer(s, b as int) {
        let events = seq![w, r];
        assert forall|i: int| 0 <= i < events.len() implies f32_permitted_at(
            s,
            inp,
            ctx,
            #[trigger] events[i],
            b,
            p,
        ) by {
            assert(i == 0 || i == 1);
            assert(f32_permitted_at(s, inp, ctx, events[i], b, p));
        }
    }
}

} // verus!
