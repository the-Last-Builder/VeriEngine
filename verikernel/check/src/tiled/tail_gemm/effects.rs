//! Count write occurrences and preserve all read-only bytes.
use super::grid::*;
use super::ownership::*;
use crate::model_proofs::interference::*;
use vstd::set_lib::*;

verus! {

pub(super) proof fn same_bytes(d: Storage, m: Map<int, int>, m2: Map<int, int>, a: int)
    requires
        element::transferable(d),
        spec_bytes_initialized(m, a, element::width(d)),
        forall|b: int|
            a <= b < a + element::width(d) ==> #[trigger] effects::byte_unchanged(m2, m, b),
    ensures
        element::load(d, m, a) == element::load(d, m2, a),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(effects::byte_unchanged(m2, m, a));
    assert(effects::byte_unchanged(m2, m, a + 1));
    if element::width(d) == 4 {
        assert(effects::byte_unchanged(m2, m, a + 2));
        assert(effects::byte_unchanged(m2, m, a + 3));
    }
}

proof fn preserve(g: Grid, rs: Seq<Trace>, after: Map<int, int>, x: Cell)
    requires
        g.wf(),
        g.complete(rs),
        g.input(x),
        grid_completion(g.mem, after, events(rs)),
    ensures
        element::load(g.dtype(x), after, g.addr(x)) == old_bits(&g.inp, x.b as int, x.pos),
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    let a = g.addr(x);
    let d = g.dtype(x);
    let n = element::width(d);
    let es = events(rs);
    assert(gen_grid::cell(&g.s, &g.inp, x.b, x.pos));
    assert(readable_buffer(&g.s, x.b as int));
    assert(element::load(d, g.mem, a) == old_bits(&g.inp, x.b as int, x.pos));
    assert(element::transferable(buffer_dtype_at(&g.s, x.b as int)));
    assert(n == 2 || n == 4);
    assert forall|b: int| a <= b < a + n implies #[trigger] effects::byte_unchanged(
        after,
        g.mem,
        b,
    ) by {
        assert(grid_byte_effect(g.mem, after, es, b));
        if exists|t: int| thread_writes_byte(es, t, b) {
            let t = choose|t: int| thread_writes_byte(es, t, b);
            let i = choose|i: int|
                occurrence(es, t, i) && effects::writes_byte(#[trigger] es[t][i], b);
            let y = access(g, rs, t, i);
            disjoint(g, x, y);
        }
    }
    assert(spec_bytes_initialized(g.mem, a, n));
    same_bytes(d, g.mem, after, a);
}

proof fn counts(g: Grid, rs: Seq<Trace>, x: Cell)
    requires
        g.wf(),
        g.complete(rs),
        gen_grid::store_coverage(&g.s, &g.inp, g.ctxs()[0], grid_events(events(rs))),
    ensures
        gen_grid::write_indices(
            &g.s,
            &g.inp,
            g.ctxs()[0],
            grid_events(events(rs)),
            x.b,
            x.pos,
        ).len() == if g.output(x) {
            1nat
        } else {
            0nat
        },
{
    reveal(Grid::wf);
    let es = events(rs);
    let ev = grid_events(es);
    let ctx = g.ctxs()[0];
    assert(ctx.params_u64 == g.base.params_u64);
    let wi = gen_grid::write_indices(&g.s, &g.inp, ctx, ev, x.b, x.pos);
    if g.output(x) {
        let t = (g.owner)(x.b, x.pos);
        let i = writer(g, rs, x);
        lemma_grid_index(es, t, i);
        let k = grid_index(es, t, i);
        assert(wi =~= Set::empty().insert(k)) by {
            assert forall|j: int| wi.contains(j) implies j == k by {
                assert(ev[j].addr == ev[k].addr);
                assert(ev[j].is_write && ev[k].is_write);
            }
        }
    } else {
        assert(wi =~= Set::empty()) by {
            assert forall|j: int| !wi.contains(j) by {
                if wi.contains(j) {
                    lemma_grid_origin(es, j);
                    let (t, i) = grid_origin(es, j);
                    let y = access(g, rs, t, i);
                    disjoint(g, x, y);
                }
            }
        }
    }
}

pub(crate) proof fn pack(s: &OpSpec, inp: &InputState, obs: Execution)
    requires
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> #[trigger] access_at(s, i) == Some(Access::In) || (
            access_at(s, i) == Some(Access::Out) && !null_slot_protected_at(s, i)),
        forall|b: u32, p: Shape|
            #![trigger (obs.writes)(b,p)]
            (obs.writes)(b, p) == if b < s.domain.buffers@.len() && inside(
                buffer_shape(s, inp, b as int),
                p,
            ) && access_at(s, b as int) == Some(Access::Out) {
                1nat
            } else {
                0nat
            },
        forall|b: u32, p: Shape|
            b < s.domain.buffers@.len() && inside(buffer_shape(s, inp, b as int), p) && access_at(
                s,
                b as int,
            ) == Some(Access::In) ==> #[trigger] (obs.bits)(b, p) == old_bits(inp, b as int, p),
    ensures
        effects_satisfied(s, inp, &obs),
{
    hide(buffer_shape);
    hide(inside);
    hide(null_slot_protected_at);
    hide(old_bits);
}

pub(super) proof fn effects_ok(g: Grid, rs: Seq<Trace>, after: Map<int, int>)
    requires
        g.wf(),
        g.complete(rs),
        grid_completion(g.mem, after, events(rs)),
    ensures
        effects_satisfied(&g.s, &g.inp, &g.obs(lengths(rs), after)),
{
    reveal(Grid::wf);
    coverage(g, rs);
    complete_traces(g, rs);
    let obs = g.obs(lengths(rs), after);
    let s = &g.s;
    let inp = &g.inp;
    assert forall|b: u32, p: Shape|
        #![trigger (obs.writes)(b,p)]
        (obs.writes)(b, p) == if b < s.domain.buffers@.len() && inside(
            buffer_shape(s, inp, b as int),
            p,
        ) && access_at(s, b as int) == Some(Access::Out) {
            1nat
        } else {
            0nat
        } by {
        counts(g, rs, Cell { b, pos: p });
    }
    assert forall|b: u32, p: Shape|
        b < s.domain.buffers@.len() && inside(buffer_shape(s, inp, b as int), p) && access_at(
            s,
            b as int,
        ) == Some(Access::In) implies #[trigger] (obs.bits)(b, p) == old_bits(inp, b as int, p) by {
        assert(element::transferable(buffer_dtype_at(s, b as int)));
        preserve(g, rs, after, Cell { b, pos: p });
        assert(g.ctxs()[0].params_u64 == g.base.params_u64);
    }
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] access_at(s, i)
        == Some(Access::In) || (access_at(s, i) == Some(Access::Out) && !null_slot_protected_at(
        s,
        i,
    )) by {
        assert(element::transferable(buffer_dtype_at(s, i)));
    }
    pack(&g.s, &g.inp, obs);
}

} // verus!
