//! An ideal override follows the last store *starting* at an address. A byte
//! follows the last store *covering* it. They agree on a whole logical cell
//! only after proving that no physical store splits that cell.
use super::*;
use crate::effects::element::*;
use verimath_model::opspec::expr::*;

verus! {

pub open spec fn last_start(es: Seq<MemoryEvent>, a: int, last: Option<int>) -> bool {
    match last {
        None => forall|j: int|
            0 <= j < es.len() ==> !(#[trigger] es[j].is_write && es[j].addr == a),
        Some(i) => {
            &&& 0 <= i < es.len() && es[i].is_write && es[i].addr == a
            &&& forall|j: int| i < j < es.len() ==> !(#[trigger] es[j].is_write && es[j].addr == a)
        },
    }
}

pub proof fn lemma_append(es: Seq<MemoryEvent>, a: int, last: Option<int>, e: MemoryEvent)
    requires
        last_start(es, a, last),
    ensures
        last_start(
            es.push(e),
            a,
            if e.is_write && e.addr == a {
                Some(es.len() as int)
            } else {
                last
            },
        ),
{
    if !e.is_write || e.addr != a {
        let lo = match last {
            None => 0int,
            Some(i) => i + 1,
        };
        assert forall|j: int| lo <= j < es.push(e).len() implies !(#[trigger] es.push(e)[j].is_write
            && es.push(e)[j].addr == a) by {
            if j < es.len() {
                assert(es.push(e)[j] == es[j]);
            }
        }
    }
}

/// Repeated stores and arbitrary reads are allowed here. This is neither
/// permission, write coverage nor a restriction on other cells' widths.
pub open spec fn whole(ts: Seq<Seq<MemoryEvent>>, a: int, n: nat) -> bool {
    &&& n > 0
    &&& forall|t: int, i: int|
        occurrence(ts, t, i) ==> {
            let e = #[trigger] ts[t][i];
            e.is_write && (e.addr == a || (e.addr < a + n && a < e.addr + e.width)) ==> e.addr == a
                && e.width == n
        }
}

/// Derive cell integrity even when the logical vector abuts a differently
/// typed one. A single overlapping byte fixes the owner, offset and width.
pub proof fn lemma_declared(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    ts: Seq<Seq<MemoryEvent>>,
    b: u32,
    p: Shape,
)
    requires
        ownership::binding(s, inp, params, ctx, mem),
        ownership::accesses_allowed(s, inp, ctx, grid_events(ts)),
        f32_cell(s, inp, b, p),
    ensures
        whole(ts, at(s, ctx, b, p), width(buffer_dtype_at(s, b as int))),
{
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    let a = at(s, ctx, b, p);
    let n = width(buffer_dtype_at(s, b as int));
    ownership::lemma_cell_bounds(s, inp, params, ctx, mem, b, p);
    assert forall|t: int, i: int| occurrence(ts, t, i) implies {
        let e = #[trigger] ts[t][i];
        e.is_write && (e.addr == a || (e.addr < a + n && a < e.addr + e.width)) ==> e.addr == a
            && e.width == n
    } by {
        let e = ts[t][i];
        if e.is_write && (e.addr == a || (e.addr < a + n && a < e.addr + e.width)) {
            lemma_grid_index(ts, t, i);
            let k = grid_index(ts, t, i);
            let events = grid_events(ts);
            assert(e == events[k]);
            ownership::lemma_event_owner(s, inp, params, ctx, mem, events, k);
            let (c, q) = choose|c: u32, q: Shape| ownership::permitted_at(s, inp, ctx, e, c, q);
            ownership::lemma_cell_bounds(s, inp, params, ctx, mem, c, q);
            let x = if a < e.addr {
                e.addr
            } else {
                a
            };
            assert(ownership::owns_byte(s, inp, ctx, b, p, x));
            ownership::lemma_access_byte(s, inp, params, ctx, mem, events, k, b, p, x);
        }
    }
}

/// The all-F32 consumer also needs a frame for aligned addresses outside
/// every declared vector, so derive its stronger statement from its binding.
pub proof fn lemma_words(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
    ts: Seq<Seq<MemoryEvent>>,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        f32_accesses_allowed(s, inp, ctx, grid_events(ts)),
    ensures
        forall|a: int| a % 4 == 0 ==> #[trigger] whole(ts, a, 4),
{
    hide(f32_binding);
    let events = grid_events(ts);
    assert forall|t: int, i: int| occurrence(ts, t, i) implies (#[trigger] ts[t][i]).width == 4
        && ts[t][i].addr % 4 == 0 by {
        lemma_grid_index(ts, t, i);
        let k = grid_index(ts, t, i);
        let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, events[k], b, p);
        lemma_f32_cell_bounds(s, inp, params, ctx, mem, b, p);
    }
    assert forall|a: int| a % 4 == 0 implies #[trigger] whole(ts, a, 4) by {
        assert forall|t: int, i: int| occurrence(ts, t, i) implies {
            let e = #[trigger] ts[t][i];
            e.is_write && (e.addr == a || (e.addr < a + 4 && a < e.addr + e.width)) ==> e.addr == a
                && e.width == 4
        } by {
            assert(ts[t][i].addr % 4 == 0);
        }
    }
}

/// Identify the exact writer even if a later instruction at the same PC
/// carried identical bits. Each byte uses that same local event index.
pub proof fn lemma_written(ts: Seq<Seq<MemoryEvent>>, t: int, a: int, n: nat) -> (i: int)
    requires
        conflict_free(ts),
        whole(ts, a, n),
        thread_writes_byte(ts, t, a),
    ensures
        occurrence(ts, t, i),
        ts[t][i].is_write,
        ts[t][i].addr == a,
        ts[t][i].width == n,
        forall|b: int| a <= b < a + n ==> #[trigger] latest_store(ts, t, i, b),
        forall|last: Option<int>| #[trigger] last_start(ts[t], a, last) ==> last == Some(i),
{
    lemma_latest_store(ts, a);
    let (u, i) = choose|u: int, i: int| latest_store(ts, u, i, a);
    lemma_unique_writing_thread(ts, t, u, a);
    assert(ts[t][i].width == n);
    assert forall|b: int| a <= b < a + n implies #[trigger] latest_store(ts, t, i, b) by {
        assert forall|j: int| i < j < ts[t].len() implies !writes_byte(#[trigger] ts[t][j], b) by {
            if writes_byte(ts[t][j], b) {
                assert(writes_byte(ts[t][j], a));
            }
        }
    }
    assert forall|last: Option<int>| #[trigger] last_start(ts[t], a, last) implies last == Some(
        i,
    ) by {
        assert(ts[t][i].is_write && ts[t][i].addr == a);
        if let Some(j) = last {
            if i < j {
                assert(!writes_byte(ts[t][j], a));
            }
        }
    }
    i
}

pub proof fn lemma_unwritten(
    before: Map<int, int>,
    after: Map<int, int>,
    ts: Seq<Seq<MemoryEvent>>,
    a: int,
    n: nat,
)
    requires
        grid_completion(before, after, ts),
        whole(ts, a, n),
        !(exists|t: int| thread_writes_byte(ts, t, a)),
    ensures
        forall|b: int| a <= b < a + n ==> #[trigger] byte_unchanged(before, after, b),
{
    assert forall|b: int| a <= b < a + n implies #[trigger] byte_unchanged(before, after, b) by {
        assert(grid_byte_effect(before, after, ts, b));
        if exists|t: int| thread_writes_byte(ts, t, b) {
            let t = choose|t: int| thread_writes_byte(ts, t, b);
            let i = choose|i: int| occurrence(ts, t, i) && writes_byte(#[trigger] ts[t][i], b);
            assert(writes_byte(ts[t][i], a));
            assert(thread_writes_byte(ts, t, a));
        }
    }
}

// Equal endpoint bytes do not make partial aliases legal. The first store
// still starts at 4, but the later halfword supplies the two high bytes.
proof fn example_last_start() {
    let w = MemoryEvent {
        pc: 0,
        step_index: 0,
        is_write: true,
        addr: 4,
        width: 4,
        bytes: seq![0int, 0, 0, 128],
    };
    let h = MemoryEvent {
        pc: 1,
        step_index: 1,
        is_write: true,
        addr: 6,
        width: 2,
        bytes: seq![0int, 128],
    };
    let mixed = seq![seq![w, h]];
    assert(last_start(mixed[0], 4, Some(0int)));
    assert(latest_store(mixed, 0, 0, 4) && latest_store(mixed, 0, 1, 6));
    assert(!latest_store(mixed, 0, 0, 6));
    assert(!whole(mixed, 4, 4) && !whole(mixed, 6, 2));
    let left = MemoryEvent { addr: 4, bytes: seq![0int, 0], step_index: 0, ..h };
    let repeated = seq![seq![left, h, MemoryEvent { step_index: 3, ..left }]];
    assert forall|t: int, i: int| occurrence(repeated, t, i) implies {
        let e = #[trigger] repeated[t][i];
        e.width == 2 && (e.addr == 4 || e.addr == 6)
    } by {
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(whole(repeated, 4, 2) && whole(repeated, 6, 2));
    assert(writes_byte(repeated[0][0], 4));
    assert(thread_writes_byte(repeated, 0, 4));
    let i = lemma_written(repeated, 0, 4, 2);
    assert(last_start(repeated[0], 4, Some(2int)));
    assert(Some(i) == Some(2int));
    assert(i == 2 && latest_store(repeated, 0, i, 5));
}

} // verus!
