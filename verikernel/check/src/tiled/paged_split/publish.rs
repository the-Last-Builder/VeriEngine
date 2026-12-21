//! Incremental store invariant. Each additional field preserves the bytes
//! and the ideal value of every already published field.
use super::domain::*;
use super::ownership::*;
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, ownership, store::*};

verus! {

pub open spec fn prefix(l: Work, z: Trace, b: u32) -> bool {
    let g = l.g;
    let ev = z.ev;
    &&& forall|i: int|
        0 <= i < ev.len() ==> {
            let e = #[trigger] ev[i];
            &&& g.permitted(l.t, e)
            &&& e.is_write ==> exists|r: u32| 5 <= r < b && g.at(e, #[trigger] l.dst(r))
        }
    &&& forall|i: int, j: int|
        0 <= i < j < ev.len() && (#[trigger] ev[i]).is_write && (#[trigger] ev[j]).is_write
            ==> ev[i].addr != ev[j].addr
    &&& forall|r: u32| 5 <= r < b ==> g.delivered(#[trigger] l.dst(r), ev, z.st.mem, z.iv)
}

pub proof fn begin(l: Work, z: Trace)
    requires
        l.g.reads(z.ev),
    ensures
        prefix(l, z, 5),
{
    assert forall|i: int| 0 <= i < z.ev.len() implies l.g.permitted(l.t, #[trigger] z.ev[i]) by {
        assert(!z.ev[i].is_write);
    }
}

proof fn previous(l: Work, x: Cell, y: Cell, z: Trace, u: Trace, d: u32)
    requires
        l.g.wf(),
        l.g.output(x),
        l.g.output(y),
        x != y,
        l.g.dtype(x) == Storage::F32,
        l.g.dtype(y) == Storage::F32,
        u == stored(z, l.g.addr(y), d),
        l.g.delivered(x, z.ev, z.st.mem, z.iv),
    ensures
        l.g.delivered(x, u.ev, u.st.mem, u.iv),
{
    let g = l.g;
    let a = g.addr(x);
    ownership::disjoint(g, x, y);
    assert(a + 4 <= g.addr(y) || g.addr(y) + 4 <= a);
    assert forall|i: int| a <= i < a + 4 implies #[trigger] u.st.mem[i] == z.st.mem[i] by {}
    assert(spec_load_u32_le(u.st.mem, a) == spec_load_u32_le(z.st.mem, a));
    assert(u.iv.words.get(a) == z.iv.words.get(a));
    let i = choose|i: int| 0 <= i < z.ev.len() && (#[trigger] z.ev[i]).is_write && g.at(z.ev[i], x);
    assert(u.ev[i] == z.ev[i]);
}

#[verifier::rlimit(40)]
pub proof fn publish(l: Work, z: Trace, b: u32, a: u32, d: u32) -> (u: Trace)
    requires
        l.ready(),
        l.k is Parts,
        5 <= b < 8,
        b == 5 || l.stats(),
        prefix(l, z, b),
        runs(l.ec(), z, Op::Write(a, d)),
        defined(z, d),
        ready(z, a),
        ptr(z, a) == l.g.addr(l.dst(b)),
        l.g.value(l.dst(b), word_at(z, d), z.iv.regs.get(d)),
    ensures
        l.ec().trace_at(u),
        u == stored(z, l.g.addr(l.dst(b)), d),
        prefix(l, u, (b + 1) as u32),
{
    let g = l.g;
    let x = l.dst(b);
    writes(l);
    assert(b == 5 || b == 6 || b == 7);
    let u = store(g, l.t, z, x, a, d);
    let n = z.ev.len() as int;
    assert(u.ev[n].is_write && g.at(u.ev[n], x));
    assert forall|i: int| 0 <= i < u.ev.len() implies {
        let e = #[trigger] u.ev[i];
        &&& g.permitted(l.t, e)
        &&& e.is_write ==> exists|r: u32| 5 <= r < b + 1 && g.at(e, #[trigger] l.dst(r))
    } by {
        if i < n {
            assert(u.ev[i] == z.ev[i]);
            if z.ev[i].is_write {
                let r = choose|r: u32| 5 <= r < b && g.at(z.ev[i], #[trigger] l.dst(r));
                assert(g.at(u.ev[i], l.dst(r)));
            }
        }
    }
    assert forall|i: int, j: int|
        0 <= i < j < u.ev.len() && (#[trigger] u.ev[i]).is_write && (
        #[trigger] u.ev[j]).is_write implies u.ev[i].addr != u.ev[j].addr by {
        assert(u.ev[i] == z.ev[i]);
        if j < n {
            assert(u.ev[j] == z.ev[j]);
        } else {
            let r = choose|r: u32| 5 <= r < b && g.at(z.ev[i], #[trigger] l.dst(r));
            assert(r == 5 || r == 6);
            ownership::disjoint(g, l.dst(r), x);
        }
    }
    assert forall|r: u32| 5 <= r < b + 1 implies g.delivered(
        #[trigger] l.dst(r),
        u.ev,
        u.st.mem,
        u.iv,
    ) by {
        if r < b {
            assert(r == 5 || r == 6);
            previous(l, l.dst(r), x, z, u, d);
        }
    }
    u
}

pub proof fn complete(l: Work, z: Trace)
    requires
        l.ready(),
        l.k is Parts,
        l.ec().trace_at(z),
        prefix(
            l,
            z,
            if l.stats() {
                8u32
            } else {
                6u32
            },
        ),
    ensures
        done(l.g, l.t, z),
{
    reveal(Grid::summary);
    writes(l);
    let g = l.g;
    assert forall|x: Cell| #[trigger] g.writes(l.t, x) implies g.delivered(
        x,
        z.ev,
        z.st.mem,
        z.iv,
    ) by {
        assert(g.delivered(l.dst(5), z.ev, z.st.mem, z.iv));
        if l.stats() {
            assert(g.delivered(l.dst(6), z.ev, z.st.mem, z.iv));
            assert(g.delivered(l.dst(7), z.ev, z.st.mem, z.iv));
        }
    }
}

} // verus!
