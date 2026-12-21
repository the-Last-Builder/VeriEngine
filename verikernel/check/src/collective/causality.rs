//! Releases precede all acquire polls. Thus a happens-before path can
//! cross ranks at most once, and that crossing sees the current generation.
use super::history::*;
use super::journal::*;
use super::layout::*;
use verikernel_model::coherence::sys::*;
use vstd::prelude::*;

verus! {

pub open spec fn before(s: History, x: SysLoc, y: SysLoc) -> bool {
    let p = s.a.plan;
    let d = (s.a.delay)(y.rank as nat, x.rank as nat);
    &&& x.idx < y.idx
    &&& x.rank != y.rank ==> {
        &&& x.idx <= p.release(x.rank, y.rank) < p.incoming()
        &&& p.incoming() <= p.probe(y.rank, x.rank, d as int) <= y.idx
    }
}

proof fn edge(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
        present(s.h(), y),
        direct_edge(s.h(), 1, no_bars(), x, y),
    ensures
        before(s, x, y),
{
    if x.rank != y.rank {
        let p = s.a.plan;
        assert(synchronizes(s.h(), x, y));
        lookup(s, x);
        lookup(s, y);
        same(s, x, y);
        assert(s.op(x) == Transfer::Publish(y.rank));
        let t = s.op(y)->Probe_1;
        assert(s.op(y) == Transfer::Probe(x.rank, t));
        assert((s.a.delay)(y.rank as nat, x.rank as nat) <= t);
        lemma_pair(p, x.rank, y.rank);
        lemma_pair(p, y.rank, x.rank);
    } else {
        assert(forall|ep: nat| #[trigger] no_bars()(x.rank, x.thread, ep) == None);
    }
}

proof fn segment(s: History, path: Seq<SysLoc>, i: int)
    requires
        s.valid(),
        valid_hb_path(s.h(), 1, no_bars(), path),
        0 < i < path.len(),
    ensures
        before(s, path[0], path[i]),
    decreases i,
{
    edge(s, path[i - 1], path[i]);
    if i > 1 {
        segment(s, path, i - 1);
    }
}

proof fn ordered(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        hb(s.h(), 1, no_bars(), x, y),
    ensures
        present(s.h(), x),
        present(s.h(), y),
        before(s, x, y),
{
    let path = choose|path: Seq<SysLoc>| #[trigger]
        valid_hb_path(s.h(), 1, no_bars(), path) && path[0] == x && path[path.len() - 1] == y;
    segment(s, path, path.len() - 1);
}

proof fn coherence(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        hb(s.h(), 1, no_bars(), x, y),
        same_cell(access(s.h(), x).event, access(s.h(), y).event),
    ensures
        !access(s.h(), y).event.is_write,
        access(s.h(), x).stamp <= access(s.h(), y).stamp,
{
    let p = s.a.plan;
    ordered(s, x, y);
    lookup(s, x);
    lookup(s, y);
    same(s, x, y);
    if access(s.h(), x).event.is_write && access(s.h(), y).event.is_write {
        one_writer(s, x, y);
    }
    match s.op(x) {
        Transfer::Probe(c, t) => {
            lemma_pair(p, x.rank, c);
            lemma_pair(p, c, x.rank);
            if let Transfer::Probe(d, u) = s.op(y) {
                assert(c == d && x.rank == y.rank && t < u);
            }
        },
        Transfer::Publish(q) => {
            assert(s.op(y) is Probe);
            assert(s.op(y).fresh(s.a, y.rank));
        },
        Transfer::Gather(j) => {
            lemma_pair(p, x.rank, j);
            assert(p.write(j, j) < x.idx);
        },
        _ => {},
    }
}

/// A shard is committed before its owner's release. The receiver reads
/// that same shard only after the final successful acquire.
pub proof fn payload(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
        present(s.h(), y),
        s.op(x) is Store,
        s.op(y) is Gather,
        s.cell(x) == s.cell(y),
    ensures
        hb(s.h(), 1, no_bars(), x, y),
        write_source(s.h(), y, x),
{
    let h = s.h();
    let p = s.a.plan;
    lookup(s, x);
    lookup(s, y);
    let c = x.rank;
    let q = y.rank;
    lemma_pair(p, q, c);
    lemma_pair(p, c, q);
    positions(s, c, q, 3);
    let a = s.rel(c, q);
    let b = s.acq(q, c, 3);
    assert(synchronizes(h, a, b));
    assert(x.idx < a.idx && b.idx < y.idx);
    relay(h, x, a, b, y);
}

pub proof fn relay(h: SysHistory, x: SysLoc, a: SysLoc, b: SysLoc, y: SysLoc)
    requires
        present(h, x),
        present(h, y),
        synchronizes(h, a, b),
        x.rank == a.rank,
        x.thread == a.thread,
        x.idx < a.idx,
        b.rank == y.rank,
        b.thread == y.thread,
        b.idx < y.idx,
    ensures
        hb(h, 1, no_bars(), x, y),
{
    let path = seq![x, a, b, y];
    assert forall|i: int| 0 <= i < path.len() implies {
        &&& present(h, #[trigger] path[i])
        &&& i + 1 < path.len() ==> direct_edge(h, 1, no_bars(), path[i], path[i + 1])
    } by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
        if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        }
    }
    assert(valid_hb_path(h, 1, no_bars(), path));
}

proof fn conflict(s: History, x: SysLoc, y: SysLoc)
    requires
        s.valid(),
        present(s.h(), x),
        present(s.h(), y),
        x != y,
        byte_overlaps(access(s.h(), x).event, access(s.h(), y).event),
        access(s.h(), x).event.is_write,
    ensures
        hb(s.h(), 1, no_bars(), x, y) || (same_cell(access(s.h(), x).event, access(s.h(), y).event)
            && access(s.h(), x).order is Some && access(s.h(), y).order is Some),
{
    lookup(s, x);
    lookup(s, y);
    same(s, x, y);
    if access(s.h(), y).event.is_write {
        one_writer(s, x, y);
    }
    if s.op(x) is Store {
        payload(s, x, y);
    }
}

pub proof fn consistent(s: History)
    requires
        s.valid(),
    ensures
        sys_consistent(s.h(), s.a.init(), 1, no_bars()),
{
    let h = s.h();
    let b = no_bars();
    sources(s);
    assert forall|x: SysLoc| #![trigger hb(h,1,b,x,x)] present(h, x) implies !hb(h, 1, b, x, x) by {
        if hb(h, 1, b, x, x) {
            ordered(s, x, x);
        }
    }
    assert forall|x: SysLoc, y: SysLoc| #[trigger]
        hb(h, 1, b, x, y) && same_cell(access(h, x).event, access(h, y).event) implies {
        &&& !access(h, y).event.is_write
        &&& access(h, x).stamp <= access(h, y).stamp
    } by {
        coherence(s, x, y);
    }
    assert forall|x: SysLoc, y: SysLoc| #[trigger] write_source(h, x, y) implies !hb(
        h,
        1,
        b,
        x,
        y,
    ) by {
        if hb(h, 1, b, x, y) {
            coherence(s, x, y);
        }
    }
    assert forall|x: SysLoc, y: SysLoc|
        #![trigger access(h,x),access(h,y)]
        present(h, x) && present(h, y) && x != y && byte_overlaps(
            access(h, x).event,
            access(h, y).event,
        ) && (access(h, x).event.is_write || access(h, y).event.is_write) implies {
        ||| hb(h, 1, b, x, y)
        ||| hb(h, 1, b, y, x)
        ||| same_cell(access(h, x).event, access(h, y).event) && access(h, x).order is Some
            && access(h, y).order is Some
    } by {
        if access(h, x).event.is_write {
            conflict(s, x, y);
        } else {
            conflict(s, y, x);
        }
    }
}

} // verus!
