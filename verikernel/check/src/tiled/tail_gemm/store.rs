//! A predicated epilogue writes one owned cell or returns without a write.
use super::grid::*;
use super::index::*;
use super::memory::*;
use super::op::*;
use super::trace::*;
use crate::model_proofs::satisfaction::core::*;

verus! {

pub open spec fn word_at(z: Trace, d: u32) -> int {
    z.st.f[d as int]->Some_0
}

pub open spec fn defined(z: Trace, d: u32) -> bool {
    d < z.st.f.len() && z.st.f[d as int] is Some
}

pub open spec fn stored(z: Trace, addr: int, d: u32) -> Trace {
    let w = word_at(z, d);
    let bytes = spec_u32_le_bytes(w);
    let e = MemoryEvent { step_index: z.k, pc: z.st.pc, is_write: true, addr, width: 4, bytes };
    let post = ThreadState { mem: spec_store_u32_le(z.st.mem, addr, w), ..z.st };
    Trace {
        ev: z.ev.push(e),
        iv: IdealValues { words: replace_override(z.iv.words, addr, z.iv.regs.get(d)), ..z.iv },
        ..moved(z, post)
    }
}

pub proof fn store(g: Grid, t: int, z: Trace, x: Cell, a: u32, d: u32) -> (u: Trace)
    requires
        g.wf(),
        g.writes(t, x),
        runs(g.lane(t), z, Op::Write(a, d)),
        defined(z, d),
        ready(z, a),
        ptr(z, a) == g.addr(x),
    ensures
        g.lane(t).trace_at(u),
        u == stored(z, g.addr(x), d),
        spec_load_u32_le(u.st.mem, g.addr(x)) == word_at(z, d),
        u.iv.words.get(g.addr(x)) == z.iv.regs.get(d),
        u.ev.last().is_write && g.at(u.ev.last(), x),
{
    reveal(Grid::wf);
    let ec = g.lane(t);
    let addr = g.addr(x);
    let w = word_at(z, d);
    state(ec, z);
    span(g, x);
    assert(element::transferable(buffer_dtype_at(&g.s, x.b as int)));
    assert(g.dtype(x) == Storage::F32);
    assert(0 <= w < 4294967296);
    lemma_u32_store_readback(z.st.mem, addr, w);
    let u = stored(z, addr, d);
    assert(spec_mem_well_formed(u.st.mem));
    step(ec, z, u, Some(u.ev.last()));
    u
}

pub open spec fn done(g: Grid, t: int, z: Trace) -> bool {
    &&& g.lane(t).trace_at(z)
    &&& g.summary(t, z.ev, z.st.mem, z.iv)
}

pub open spec fn sole(g: Grid, t: int, x: Cell) -> bool {
    g.writes(t, x) && forall|y: Cell| #[trigger] g.writes(t, y) ==> y == x
}

pub proof fn empty(g: Grid, t: int, z: Trace)
    requires
        g.lane(t).trace_at(z),
        z.ev.len() == 0,
        forall|x: Cell| !#[trigger] g.writes(t, x),
    ensures
        done(g, t, z),
{
    reveal(Grid::summary);
}

pub proof fn one(g: Grid, t: int, z: Trace, x: Cell, a: u32, d: u32) -> (u: Trace)
    requires
        g.wf(),
        sole(g, t, x),
        g.reads(z.ev),
        runs(g.lane(t), z, Op::Write(a, d)),
        defined(z, d),
        ready(z, a),
        ptr(z, a) == g.addr(x),
        g.value(x, word_at(z, d), z.iv.regs.get(d)),
    ensures
        done(g, t, u),
        u == stored(z, g.addr(x), d),
{
    reveal(Grid::summary);
    let u = store(g, t, z, x, a, d);
    assert forall|i: int| 0 <= i < u.ev.len() implies g.permitted(t, #[trigger] u.ev[i]) by {
        if i == z.ev.len() {
            assert(g.at(u.ev[i], x));
        } else {
            assert(u.ev[i] == z.ev[i]);
        }
    }
    assert forall|i: int, j: int|
        0 <= i < j < u.ev.len() && (#[trigger] u.ev[i]).is_write && (
        #[trigger] u.ev[j]).is_write implies u.ev[i].addr != u.ev[j].addr by {
        assert(z.ev[i] == u.ev[i]);
    }
    assert(u.ev[z.ev.len() as int].is_write);
    assert(g.delivered(x, u.ev, u.st.mem, u.iv));
    u
}

pub proof fn finish(g: Grid, t: int, z: Trace)
    requires
        done(g, t, z),
        Op::Return.at(g.lines(), z.st.pc as int),
    ensures
        g.finished(t, z),
{
    reveal(Grid::finished);
}

pub proof fn finish_label(g: Grid, t: int, z: Trace) -> (u: Trace)
    requires
        done(g, t, z),
        z.st.pc < g.lines().len(),
        g.lines()[z.st.pc as int] is Label,
        Op::Return.at(g.lines(), z.st.pc as int + 1),
    ensures
        g.finished(t, u),
        u.ev == z.ev,
{
    let u = label(g.lane(t), z);
    finish(g, t, u);
    u
}

} // verus!
