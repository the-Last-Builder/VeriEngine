//! Combine equal-length ordinary lane histories into one concrete warp
//! prefix. Every column of the histories is one model round, with a
//! shared dynamic step number for memory events.
use super::*;
use crate::model_proofs::warp_rounds::rounds::*;

verus! {

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Warp {
    pub r: Row,
    pub n: nat,
    pub state: WarpState,
}

pub open spec fn at(s: WarpState, l: int) -> Snapshot {
    Snapshot { s: s.threads[l], v: s.ideals[l], ev: s.traces[l] }
}

impl Warp {
    #[verifier::opaque]
    pub open spec fn valid(self) -> bool {
        let r = self.r;
        r.ready() && rounds::prefix(r.h.lines(), r.members(), r.h.init(), self.n, self.state)
    }

    pub open spec fn source(self, l: int) -> Source {
        Source {
            lines: self.r.h.lines(),
            ctx: self.r.members()[l],
            first: self.n,
            start: at(self.state, l),
        }
    }

    pub open spec fn lane(self, l: int) -> Run {
        let src = self.source(l);
        Run { src, n: 0, end: src.start }
    }

    pub open spec fn accepts(self, a: Run, l: int, n: nat) -> bool {
        a.src == self.source(l) && a.valid() && a.n == n
    }
}

pub proof fn start(r: Row) -> (w: Warp)
    requires
        r.ready(),
    ensures
        w.valid(),
        w.r == r,
        w.n == 0,
        w.state == rounds::start(r.h.init()),
{
    geometry::participants(r);
    lemma_zero(r.h.lines(), r.members(), r.h.init());
    reveal(Warp::valid);
    Warp { r, n: 0, state: rounds::start(r.h.init()) }
}

pub proof fn resume(w: Warp, l: int)
    requires
        w.valid(),
        0 <= l < 32,
    ensures
        w.r.ready(),
        w.lane(l).valid(),
        w.lane(l).ctx() == w.r.h.contexts()[w.r.thread(l)],
{
    reveal(Warp::valid);
    geometry::locate(w.r, l);
    let a = trace::start(w.source(l));
    assert(a == w.lane(l));
}

pub proof fn next(w: Warp, s: WarpState) -> (b: Warp)
    requires
        w.valid(),
        rounds::ordinary(w.r.h.lines(), w.r.members(), w.n, w.state, s) || rounds::collective(
            w.r.h.lines(),
            w.state,
            s,
        ),
    ensures
        b.valid(),
        b.r == w.r,
        b.n == w.n + 1,
        b.state == s,
{
    hide(rounds::ordinary);
    hide(rounds::collective);
    reveal(Warp::valid);
    lemma_next(w.r.h.lines(), w.r.members(), w.r.h.init(), w.n, w.state, s);
    Warp { r: w.r, n: w.n + 1, state: s }
}

pub open spec fn column(m: Seq<Seq<Snapshot>>, k: nat) -> WarpState {
    WarpState {
        threads: Seq::new(32, |l: int| m[l][k as int].s),
        ideals: Seq::new(32, |l: int| m[l][k as int].v),
        traces: Seq::new(32, |l: int| m[l][k as int].ev),
    }
}

proof fn history(w: Warp, m: Seq<Seq<Snapshot>>, n: nat) -> (b: Warp)
    requires
        w.valid(),
        m.len() == 32,
        forall|l: int| 0 <= l < 32 ==> w.source(l).path(#[trigger] m[l]) && n < m[l].len(),
    ensures
        b.valid(),
        b.r == w.r,
        b.n == w.n + n,
        b.state == column(m, n),
    decreases n,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    reveal(Warp::valid);
    let s = column(m, n);
    if n == 0 {
        assert(s.threads =~= w.state.threads) by {
            assert forall|l: int| 0 <= l < 32 implies #[trigger] s.threads[l]
                == w.state.threads[l] by {
                assert(m[l][0] == w.source(l).start);
            }
        }
        assert(s.ideals =~= w.state.ideals) by {
            assert forall|l: int| 0 <= l < 32 implies #[trigger] s.ideals[l]
                == w.state.ideals[l] by {
                assert(m[l][0] == w.source(l).start);
            }
        }
        assert(s.traces =~= w.state.traces) by {
            assert forall|l: int| 0 <= l < 32 implies #[trigger] s.traces[l]
                == w.state.traces[l] by {
                assert(m[l][0] == w.source(l).start);
            }
        }
        w
    } else {
        let k = (n - 1) as nat;
        let a = history(w, m, k);
        assert forall|l: int| #![trigger a.state.threads[l]] 0 <= l < 32 implies w.source(l).step(
            k,
            at(a.state, l),
            at(s, l),
        ) by {
            assert(w.source(l).step(k, m[l][k as int], m[l][n as int]));
        }
        assert(rounds::ordinary(w.r.h.lines(), w.r.members(), a.n, a.state, s));
        next(a, s)
    }
}

pub proof fn append(w: Warp, a: Seq<Run>, n: nat) -> (b: Warp)
    requires
        w.valid(),
        a.len() == 32,
        forall|l: int| 0 <= l < 32 ==> w.accepts(#[trigger] a[l], l, n),
    ensures
        b.valid(),
        b.r == w.r,
        b.n == w.n + n,
        forall|l: int| 0 <= l < 32 ==> b.lane(l).end == #[trigger] a[l].end,
{
    hide(Source::step);
    reveal(Run::valid);
    let path = |l: int, x: Seq<Snapshot>|
        w.source(l).path(x) && x.len() == n + 1 && x.last() == a[l].end;
    let m = Seq::new(32, |l: int| choose|x: Seq<Snapshot>| #[trigger] path(l, x));
    assert forall|l: int| 0 <= l < 32 implies path(l, #[trigger] m[l]) by {
        let u = a[l];
        assert(w.accepts(a[l], l, n));
        let x = choose|x: Seq<Snapshot>| #[trigger]
            u.src.path(x) && x.len() == u.n + 1 && x.last() == u.end;
        assert(path(l, x));
    }
    let b = history(w, m, n);
    assert forall|l: int| 0 <= l < 32 implies b.lane(l).end == #[trigger] a[l].end by {
        assert(m[l].last() == a[l].end);
    }
    b
}

} // verus!
