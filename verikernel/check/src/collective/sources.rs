//! Determine where every non-initial read in an independent execution
//! came from. Its writer always has a strictly smaller event index, even
//! when the read and write belong to different ranks.
use super::causality::*;
use super::history::*;
use super::journal::*;
use super::profiles::*;
use verikernel_model::coherence::sys::*;
use vstd::prelude::*;

verus! {

/// Once the addresses are fixed, a committed write in the observed log
/// can only be the one writer in the reference log.
proof fn writer(v: Comparison, x: SysLoc, w: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        write_source(v.run.h, x, w),
    ensures
        w.idx < x.idx,
        present(v.s.h(), w),
        access(v.s.h(), w).event.is_write,
        v.s.op(x) is Probe || v.s.op(x) is Gather,
        v.s.op(x) is Probe ==> w == v.s.rel(v.s.op(x)->Probe_0, x.rank),
        v.s.op(x) is Gather ==> w == v.s.store(v.s.op(x)->Gather_0, v.s.op(x)->Gather_0),
{
    let s = v.s;
    let p = s.a.plan;
    assert(v.shape(x) && v.shape(w));
    lookup(s, x);
    lookup(s, w);
    same(s, x, w);
    match s.op(x) {
        Transfer::Probe(c, _) => {
            assert(s.op(w) == Transfer::Publish(x.rank));
            lemma_pair(p, x.rank, c);
            lemma_pair(p, c, x.rank);
        },
        Transfer::Gather(j) => {
            assert(s.op(w) == Transfer::Store(j));
            lemma_pair(p, x.rank, j);
            lemma_pair(p, j, x.rank);
        },
        _ => {},
    }
}

proof fn probe(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        present(v.run.h, x),
        v.s.op(x) is Probe,
    ensures
        (access(v.run.h, x).stamp > 0 <==> access(v.s.h(), x).stamp > 0),
        access(v.s.h(), x).stamp > 0 ==> synchronizes(
            v.run.h,
            v.s.rel(v.s.op(x)->Probe_0, x.rank),
            x,
        ),
{
    let s = v.s;
    let h = v.run.h;
    let c = s.op(x)->Probe_0;
    let t = s.op(x)->Probe_1;
    let q = x.rank;
    assert(v.shape(x));
    lookup(s, x);
    assert(x == s.a.polls()(q as nat, c as nat)[t]);
    assert(access(h, x).stamp > 0 <==> (s.a.delay)(q as nat, c as nat) <= t);
    if access(h, x).stamp > 0 {
        let w = choose|w: SysLoc| #[trigger] write_source(h, x, w);
        writer(v, x, w);
        lookup(s, w);
        assert(v.shape(w));
    }
}

/// The acquire carries visibility of the home shard. Reading the initial
/// output instead would contradict happens-before coherence.
proof fn gather(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        present(v.run.h, x),
        v.s.op(x) is Gather,
    ensures
        access(v.run.h, x).stamp > 0,
{
    let s = v.s;
    let h = v.run.h;
    let j = s.op(x)->Gather_0;
    let q = x.rank;
    assert(v.shape(x));
    lookup(s, x);
    lemma_pair(s.a.plan, q, j);
    lemma_pair(s.a.plan, j, q);
    positions(s, j, q, 3);
    let a = s.rel(j, q);
    let b = s.acq(q, j, 3);
    let home = s.store(j, j);
    assert(b.idx < x.idx && present(h, b));
    probe(v, b);
    lookup(s, b);
    assert(access(s.h(), b).stamp > 0);
    assert(synchronizes(h, a, b));
    assert(home.idx < a.idx && present(h, home));
    stored(s, j, j);
    assert(v.shape(home));
    assert(access(h, home).stamp > 0);
    relay(h, home, a, b, x);
    assert(same_cell(access(h, home).event, access(h, x).event));
}

pub proof fn source(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        present(v.run.h, x),
        !access(v.run.h, x).event.is_write,
    ensures
        (access(v.run.h, x).stamp > 0 <==> access(v.s.h(), x).stamp > 0),
        access(v.run.h, x).stamp == 0 ==> access(v.run.h, x).event.bytes == access(
            v.s.h(),
            x,
        ).event.bytes,
        access(v.run.h, x).stamp > 0 ==> exists|w: SysLoc| #[trigger]
            write_source(v.run.h, x, w) && write_source(v.s.h(), x, w) && w.idx < x.idx,
{
    let s = v.s;
    let h = v.run.h;
    assert(v.shape(x));
    lookup(s, x);
    match s.op(x) {
        Transfer::Probe(..) => probe(v, x),
        Transfer::Gather(_) => gather(v, x),
        _ => {},
    }
    if access(h, x).stamp > 0 {
        let w = choose|w: SysLoc| #[trigger] write_source(h, x, w);
        writer(v, x, w);
        assert(access(s.h(), x).stamp > 0);
        let y = choose|y: SysLoc| #[trigger] write_source(s.h(), x, y);
        one_writer(s, w, y);
        assert(write_source(s.h(), x, w));
    }
}

} // verus!
