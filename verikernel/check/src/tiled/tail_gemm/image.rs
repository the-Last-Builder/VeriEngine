//! Read back the unique F32 writer and prove preservation of all input cells,
//! including integer metadata. No premise restricts the initial output image.
use super::effects::*;
use super::grid::*;
use super::ownership::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal_grid::*;
use crate::model_proofs::interference::*;
use verikernel_model::global_effects;

verus! {

proof fn output_cell(g: Grid, rs: Seq<Trace>, after: Map<int, int>, words: Map<int, Cut>, x: Cell)
    requires
        g.wf(),
        g.complete(rs),
        g.output(x),
        grid_ideal_completion(g.lines(), g.ctxs(), g.init(), lengths(rs), after, words),
    ensures
        ({
            let obs = g.obs(lengths(rs), after);
            let a = g.addr(x);
            &&& g.value(x, (obs.bits)(x.b, x.pos), words.get(a))
            &&& ideal_cell(
                ThreadState { mem: after, ..g.init() },
                IdealValues { words, ..empty_ideal() },
                Storage::F32,
                a,
            ) == ideal_f32((obs.bits)(x.b, x.pos), words.get(a))
        }),
{
    reveal(Grid::wf);
    complete_traces(g, rs);
    let ns = lengths(rs);
    let es = events(rs);
    let t = (g.owner)(x.b, x.pos);
    let i = writer(g, rs, x);
    let a = g.addr(x);
    assert(element::transferable(buffer_dtype_at(&g.s, x.b as int)));
    assert(g.dtype(x) == Storage::F32);
    assert(global_effects::cell::whole(es, a, 4)) by {
        assert forall|u: int, j: int| occurrence(es, u, j) implies {
            let e = #[trigger] es[u][j];
            e.is_write && (e.addr == a || (e.addr < a + 4 && a < e.addr + e.width)) ==> e.addr == a
                && e.width == 4
        } by {
            let y = access(g, rs, u, j);
            if y != x {
                disjoint(g, x, y);
            }
        }
    }
    assert forall|b: int| a <= b < a + 4 implies #[trigger] effects::byte_unchanged(
        rs[t].st.mem,
        after,
        b,
    ) by {
        assert(effects::writes_byte(es[t][i], b));
        assert(thread_writes_byte(es, t, b));
        lemma_isolated_byte(g.lines(), g.ctxs(), g.init(), ns, after, t, b);
    }
    assert(thread_writes_byte(es, t, a)) by {
        assert(effects::writes_byte(es[t][i], a));
    }
    lemma_grid_ideal_writer(g.lines(), g.ctxs(), g.init(), ns, after, words, t, a, 4);
    assert(words.get(a) == rs[t].iv.words.get(a));
    assert(a % 4 == 0) by {
        reveal(gen_grid::binding);
        assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, x.b));
    }
    same_bytes(Storage::F32, after, rs[t].st.mem, a);
    assert(spec_load_u32_le(after, a) == spec_load_u32_le(rs[t].st.mem, a));
    assert(g.ctxs()[0].params_u64 == g.base.params_u64);
}

pub open spec fn terminates(g: Grid, t: int) -> bool {
    exists|z: Trace| g.finished(t, z)
}

pub proof fn returns(g: Grid)
    requires
        g.wf(),
        forall|t: int| 0 <= t < g.ctxs().len() ==> #[trigger] terminates(g, t),
    ensures
        exists|ns: Seq<nat>, after: Map<int, int>|
            gen_grid::grid_return(&g.s, &g.p, &g.inp, g.ctxs(), g.mem, ns, after),
{
    reveal(Grid::wf);
    let rs = Seq::new(g.ctxs().len(), |t: int| choose|z: Trace| g.finished(t, z));
    assert forall|t: int| 0 <= t < rs.len() implies g.finished(t, #[trigger] rs[t]) by {
        assert(terminates(g, t));
    }
    complete_traces(g, rs);
    conflict(g, rs);
    coverage(g, rs);
    let ns = lengths(rs);
    let cs = g.ctxs();
    lemma_grid_ideal_exists(g.lines(), cs, g.init(), ns);
    let (after, words) = choose|after: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(g.lines(), cs, g.init(), ns, after, words);
    effects_ok(g, rs, after);
    let obs = g.obs(ns, after);
    let state = ThreadState { mem: after, ..g.init() };
    let iv = IdealValues { words, ..empty_ideal() };
    assert forall|i: int| 0 <= i < g.s.math.outputs@.len() implies {
        let o = #[trigger] g.s.math.outputs@[i];
        &&& o.target < g.s.domain.buffers@.len()
        &&& buffer_dtype_at(&g.s, o.target as int) == Storage::F32
        &&& cs[0].params_u64.dom().contains(o.target)
        &&& forall|pos: Shape| #[trigger]
            inside(buffer_shape(&g.s, &g.inp, o.target as int), pos) ==> {
                let v = eval_expr(&g.s, &g.inp, pos, seq![], &o.body);
                &&& output_value_ok(&g.s, &g.inp, &obs, o.target as int, pos, &o.body)
                &&& reference_value_defined(Storage::F32, v)
                &&& quantity::agrees(
                    v,
                    ideal_cell(
                        state,
                        iv,
                        Storage::F32,
                        gen_grid::cell_address(&g.s, &g.inp, cs[0], o.target, pos),
                    ),
                )
            }
    } by {
        let o = g.s.math.outputs@[i];
        let b = o.target;
        assert(element::transferable(buffer_dtype_at(&g.s, b as int)));
        assert(cs[0].params_u64 == g.base.params_u64);
        assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, b)) by {
            reveal(gen_grid::binding);
        }
        assert forall|pos: Shape| #[trigger]
            inside(buffer_shape(&g.s, &g.inp, b as int), pos) implies {
            let v = eval_expr(&g.s, &g.inp, pos, seq![], &o.body);
            &&& output_value_ok(&g.s, &g.inp, &obs, b as int, pos, &o.body)
            &&& reference_value_defined(Storage::F32, v)
            &&& quantity::agrees(
                v,
                ideal_cell(
                    state,
                    iv,
                    Storage::F32,
                    gen_grid::cell_address(&g.s, &g.inp, cs[0], b, pos),
                ),
            )
        } by {
            output_cell(g, rs, after, words, Cell { b, pos });
        }
    }
    assert(gen_grid::ideal_image_matches(&g.s, &g.inp, cs[0], state, iv));
    assert(outputs_numeric_satisfied(&g.s, &g.inp, &obs));
    assert(gen_grid::grid_return(&g.s, &g.p, &g.inp, cs, g.mem, ns, after));
}

} // verus!
