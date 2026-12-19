//! Visibility of synchronous x4 transfers across full-CTA barrier releases.
//! A key is (physical warp ordinal, committed round), never a static PC.
//! The scheduler supplies the generation from that warp's arrival history.
//! No writes are initially visible. Concurrent claims are checked from the
//! fetched addresses, before inspecting initialization or loaded values.
use crate::ir::*;
use crate::operational::*;
use crate::warp::matrix::*;
use crate::warp::rounds::WarpState;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

mod controls;

verus! {

pub type Issue = (int, nat);

pub ghost struct Access {
    pub generation: nat,
    pub reads: Set<int>,
    pub writes: Map<int, (u16, Cut)>,
}

/// A single attempted half anywhere in the row is enough. Compare byte
/// addresses before narrowing; the last aligned row ends at 2^32.
pub open spec fn row_starts(e: Option<Access>) -> Set<u32> {
    match e {
        None => Set::empty(),
        Some(t) => {
            let touched = t.reads.union(t.writes.dom());
            Set::range(0u32, u32::MAX).filter(
                |a: u32|
                    a % 16 == 0 && exists|v: int| #[trigger]
                        touched.contains(v) && a as int <= v < a as int + 16,
            )
        },
    }
}

/// Addresses are independent of data availability. Even a faulting load
/// cannot hide an overlap by failing the initialization check first.
pub open spec fn footprint_at(inst: KernelInst, pre: WarpState) -> (Set<int>, Set<int>) {
    match inst {
        KernelInst::LdMatrixX4B16 { addr_r, .. } => (footprint(rows(pre, addr_r)), Set::empty()),
        KernelInst::StMatrixX4B16 { addr_r, .. } => (Set::empty(), footprint(rows(pre, addr_r))),
        _ => (Set::empty(), Set::empty()),
    }
}

pub open spec fn record(generation: nat, t: Transfer, exact: Map<int, Cut>) -> Access {
    Access {
        generation,
        reads: t.reads,
        writes: Map::new(t.writes, |a: int| (t.shared[a], exact[a])),
    }
}

/// The callee supplies the companion ideal transfer. Its initialized
/// written halves are paired with the physical halves at the same keys.
pub proof fn lemma_record(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    out: Transfer,
    exact: Map<int, Cut>,
    k: nat,
)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(out),
        out.writes.subset_of(exact.dom()),
    ensures
        ({
            let t = record(k, out, exact);
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            &&& (t.reads, t.writes.dom()) == footprint_at(inst, pre)
            &&& t.reads.subset_of(shared.dom())
            &&& forall|a: int| #[trigger]
                t.writes.dom().contains(a) ==> {
                    &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                    &&& out.shared.get(a) == Some(t.writes[a].0)
                    &&& exact.get(a) == Some(t.writes[a].1)
                }
        }),
{
    match lines[pre.threads[0].pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } } => {
            lemma_store_frame(lines, contexts, range, pre, shared, out, addr_r, vals_r4, trans);
            assert forall|a: int| #[trigger]
                record(k, out, exact).writes.dom().contains(a) implies {
                &&& 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
                &&& out.shared.get(a) == Some(record(k, out, exact).writes[a].0)
                &&& exact.get(a) == Some(record(k, out, exact).writes[a].1)
            } by {
                assert(out.shared.dom().contains(a));
            }
        },
        _ => {},
    }
}

/// Half starts are even byte addresses. Disallow unordered reuse even by
/// one warp: a later instruction is not by itself a shared-memory fence.
pub open spec fn compatible(r: Set<int>, w: Set<int>, other: Access) -> bool {
    &&& forall|a: int| #[trigger]
        w.contains(a) ==> !other.reads.contains(a) && !other.writes.dom().contains(a)
    &&& forall|a: int| #[trigger] r.contains(a) ==> !other.writes.dom().contains(a)
}

pub open spec fn separated(events: Map<Issue, Access>) -> bool {
    forall|i: Issue, j: Issue|
        #![trigger events[i],events[j]]
        i != j && events.dom().contains(i) && events.dom().contains(j) && events[i].generation
            == events[j].generation ==> compatible(
            events[i].reads,
            events[i].writes.dom(),
            events[j],
        )
}

/// Check a new attempted footprint against every earlier issue in this
/// generation, including outstanding readers. This test needs no read value.
pub open spec fn clear(events: Map<Issue, Access>, k: nat, r: Set<int>, w: Set<int>) -> bool {
    forall|i: Issue|
        events.dom().contains(i) && (#[trigger] events[i]).generation == k ==> compatible(
            r,
            w,
            events[i],
        )
}

pub proof fn lemma_add(events: Map<Issue, Access>, i: Issue, e: Access)
    requires
        separated(events),
        !events.dom().contains(i),
        clear(events, e.generation, e.reads, e.writes.dom()),
    ensures
        separated(events.insert(i, e)),
{
    let next = events.insert(i, e);
    assert forall|x: Issue, y: Issue|
        #![trigger next[x], next[y]]
        x != y && next.dom().contains(x) && next.dom().contains(y) && next[x].generation
            == next[y].generation implies compatible(
        next[x].reads,
        next[x].writes.dom(),
        next[y],
    ) by {
        if i == y {
            assert(compatible(e.reads, e.writes.dom(), events[x]));
            assert forall|a: int| #[trigger]
                events[x].writes.dom().contains(a) implies !e.reads.contains(a)
                && !e.writes.dom().contains(a) by {
                if e.reads.contains(a) || e.writes.dom().contains(a) {
                    assert(!events[x].writes.dom().contains(a));
                }
            }
            assert forall|a: int| #[trigger]
                events[x].reads.contains(a) implies !e.writes.dom().contains(a) by {
                if e.writes.dom().contains(a) {
                    assert(!events[x].reads.contains(a));
                }
            }
        }
    }
}

pub open spec fn writer(events: Map<Issue, Access>, i: Issue, k: nat, a: int) -> bool {
    events.dom().contains(i) && events[i].generation == k && events[i].writes.dom().contains(a)
}

/// Apply exactly one generation per release. An unwritten half retains
/// its producer, even across an arbitrary number of empty generations.
pub open spec fn source(events: Map<Issue, Access>, k: nat, a: int) -> Option<Issue>
    decreases k,
{
    if k == 0 {
        None
    } else if exists|i: Issue| #[trigger] writer(events, i, (k - 1) as nat, a) {
        Some(choose|i: Issue| #[trigger] writer(events, i, (k - 1) as nat, a))
    } else {
        source(events, (k - 1) as nat, a)
    }
}

pub open spec fn latest(events: Map<Issue, Access>, k: nat, a: int, i: Issue) -> bool {
    &&& events.dom().contains(i) && events[i].writes.dom().contains(a)
    &&& events[i].generation < k
    &&& forall|j: Issue|
        events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
            && events[j].generation < k && j != i ==> events[j].generation < events[i].generation
}

pub proof fn lemma_source(events: Map<Issue, Access>, k: nat, a: int)
    requires
        separated(events),
    ensures
        match source(events, k, a) {
            Some(i) => latest(events, k, a, i),
            None => forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    ==> events[j].generation >= k,
        },
    decreases k,
{
    if k != 0 {
        let h = (k - 1) as nat;
        if exists|i: Issue| #[trigger] writer(events, i, h, a) {
            let i = choose|i: Issue| #[trigger] writer(events, i, h, a);
            assert forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    && events[j].generation < k && j != i implies events[j].generation
                < events[i].generation by {
                if events[j].generation == h {
                    assert(compatible(events[i].reads, events[i].writes.dom(), events[j]));
                    assert(events[i].writes.dom().contains(a));
                }
            }
        } else {
            lemma_source(events, h, a);
            assert forall|j: Issue|
                events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
                    && events[j].generation < k implies events[j].generation < h by {
                assert(!writer(events, j, h, a));
            }
        }
    }
}

pub open spec fn earlier(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat) -> bool {
    forall|i: Issue|
        xs.dom().contains(i) && (#[trigger] xs[i]).generation < k ==> ys.get(i) == Some(xs[i])
}

/// Two prefixes may contain different subsets of outstanding work. If
/// they agree through the last release, both select the identical dynamic
/// producer, not just equal bits or matching slot parity.
pub proof fn lemma_independent(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat, a: int)
    requires
        separated(xs),
        separated(ys),
        earlier(xs, ys, k),
        earlier(ys, xs, k),
    ensures
        source(xs, k, a) == source(ys, k, a),
        source(xs, k, a) is Some ==> ({
            let i = source(xs, k, a)->Some_0;
            xs.dom().contains(i) && ys.dom().contains(i) && xs[i] == ys[i]
        }),
{
    lemma_source(xs, k, a);
    lemma_source(ys, k, a);
    if let Some(i) = source(xs, k, a) {
        assert(ys.get(i) == Some(xs[i]));
        assert(ys[i].writes.dom().contains(a));
    }
    if let Some(j) = source(ys, k, a) {
        assert(xs.get(j) == Some(ys[j]));
        assert(xs[j].writes.dom().contains(a));
    }
}

pub open spec fn bits(events: Map<Issue, Access>, k: nat) -> Map<int, u16> {
    Map::new(
        Set::range(0, 4294967296).filter(|a: int| source(events, k, a) is Some),
        |a: int| events[source(events, k, a)->Some_0].writes[a].0,
    )
}

pub open spec fn ideals(events: Map<Issue, Access>, k: nat) -> Map<int, Cut> {
    Map::new(bits(events, k).dom(), |a: int| events[source(events, k, a)->Some_0].writes[a].1)
}

pub proof fn lemma_images(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat)
    requires
        separated(xs),
        separated(ys),
        earlier(xs, ys, k),
        earlier(ys, xs, k),
    ensures
        bits(xs, k) == bits(ys, k),
        ideals(xs, k) == ideals(ys, k),
{
    assert forall|a: int| #[trigger]
        bits(xs, k).dom().contains(a) <==> bits(ys, k).dom().contains(a) by {
        lemma_independent(xs, ys, k, a);
    }
    assert(bits(xs, k).dom() =~= bits(ys, k).dom());
    assert forall|a: int| #[trigger] bits(xs, k).dom().contains(a) implies bits(xs, k)[a] == bits(
        ys,
        k,
    )[a] && ideals(xs, k)[a] == ideals(ys, k)[a] by {
        lemma_independent(xs, ys, k, a);
    }
    assert(bits(xs, k) =~= bits(ys, k));
    assert(ideals(xs, k) =~= ideals(ys, k));
}

pub proof fn lemma_read(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    events: Map<Issue, Access>,
    k: nat,
    out: Transfer,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    l: int,
    i: int,
    h: int,
) -> (owner: Issue)
    requires
        separated(events),
        matrix_step(lines, contexts, range, pre, bits(events, k)) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        0 <= l < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        ({
            let a = matrix_addr(rows(pre, addr), trans, l, i, h);
            &&& out.reads.contains(a)
            &&& latest(events, k, a, owner)
            &&& source(events, k, a) == Some(owner)
            &&& bits(events, k).get(a) == Some(events[owner].writes[a].0)
            &&& ideals(events, k).get(a) == Some(events[owner].writes[a].1)
            &&& spec_current_r(out.warp.threads[l], d[i]) == Ok(
                packed(bits(events, k), rows(pre, addr), trans, l, i),
            )
        }),
{
    hide(matrix_step);
    lemma_load_word(lines, contexts, range, pre, bits(events, k), out, addr, d, trans, l, i);
    let a = matrix_addr(rows(pre, addr), trans, l, i, h);
    assert(h == 0 || h == 1);
    assert(bits(events, k).dom().contains(a));
    lemma_source(events, k, a);
    source(events, k, a)->Some_0
}

} // verus!
