//! Data effect of servicing one fetched tile. Global and CTA keys are byte
//! addresses in separate spaces. The service compares the issue and service
//! views on the read footprint only. This is a snapshot relation, not evidence
//! of no intervening writers, atomic tile visibility, or eventual completion.
//! A concurrent consumer must independently justify source stability throughout
//! the transfer, noninterference, publication and safe reuse.
use super::*;
use crate::effects::*;
use footprint::*;
use verimath_model::opspec::expr::*;
use vstd::set_lib::*;

mod controls;
pub mod halves;
pub mod lifetime;

verus! {

pub ghost struct Images {
    pub global: Map<int, int>,
    pub shared: Map<int, int>,
}

impl Images {
    pub open spec fn bounded(self) -> bool {
        &&& spec_mem_well_formed(self.global)
        &&& spec_mem_well_formed(self.shared)
        &&& forall|a: int| #[trigger] self.shared.dom().contains(a) ==> a < 4294967296
    }

    pub open spec fn source(self, q: Request) -> Map<int, int> {
        if q.barrier is Some {
            self.global
        } else {
            self.shared
        }
    }

    pub open spec fn destination(self, q: Request) -> Map<int, int> {
        if q.barrier is Some {
            self.shared
        } else {
            self.global
        }
    }
}

/// A G2S zero-fill cell has a destination but no source. No initialization
/// or permissions enter the access calculation, including on refusal.
pub open spec fn base(q: Request, write: bool, i: int) -> Option<int> {
    if write == (q.barrier is Some) {
        Some(shared(q, i))
    } else {
        footprint::global(q, i)
    }
}

pub open spec fn hits(q: Request, write: bool, i: int, a: int) -> bool {
    &&& 0 <= i < q.count()
    &&& match base(q, write, i) {
        Some(b) => b <= a < b + q.width(),
        None => false,
    }
}

pub open spec fn touched(q: Request, write: bool) -> Set<int> {
    set_int_range(0, 18446744073709551616).filter(|a: int| exists|i: int| hits(q, write, i, a))
}

/// Unique only on `touched(q, write)`, by `lemma_access`.
pub open spec fn index(q: Request, write: bool, a: int) -> int {
    choose|i: int| hits(q, write, i, a)
}

/// Reverse coverage and multiplicity for both directions, including any
/// same-value write. The witness is an actual box index, not a range bound.
pub proof fn lemma_access(q: Request, write: bool, a: int) -> (i: int)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        touched(q, write).contains(a),
    ensures
        i == index(q, write, a),
        hits(q, write, i, a),
        forall|j: int| #[trigger] hits(q, write, j, a) ==> j == i,
        if write == (q.barrier is Some) {
            q.shared <= a < q.shared + q.bytes()
        } else {
            q.allocation.base <= a < q.allocation.base + q.allocation.bytes
        },
{
    let i = index(q, write, a);
    assert(exists|j: int| hits(q, write, j, a));
    assert(hits(q, write, i, a));
    footprint::lemma_element(q, i);
    assert forall|j: int| #[trigger] hits(q, write, j, a) implies j == i by {
        if i < j {
            footprint::lemma_distinct(q, i, j);
        } else if j < i {
            footprint::lemma_distinct(q, j, i);
        }
    }
    i
}

proof fn lemma_hit(q: Request, write: bool, i: int, a: int)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        hits(q, write, i, a),
    ensures
        touched(q, write).contains(a),
        index(q, write, a) == i,
{
    footprint::lemma_element(q, i);
    lemma_int_range(0, 18446744073709551616);
    assert(exists|j: int| hits(q, write, j, a));
    lemma_access(q, write, a);
}

pub proof fn lemma_shared(q: Request, a: int)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
    ensures
        touched(q, q.barrier is Some).contains(a) <==> q.shared <= a < q.shared + q.bytes(),
{
    if q.shared <= a < q.shared + q.bytes() {
        let i = footprint::lemma_byte(q, a);
        lemma_hit(q, q.barrier is Some, i, a);
    } else if touched(q, q.barrier is Some).contains(a) {
        lemma_access(q, q.barrier is Some, a);
    }
}

/// Permission for this operation only. In particular a store neither requires
/// an old destination value nor proves coverage of the other required outputs.
pub open spec fn permitted(op: &OpSpec, q: Request) -> bool {
    let id = q.desc.map.buf_id as int;
    &&& effects_well_formed(op)
    &&& id < op.domain.buffers@.len()
    &&& if q.barrier is Some {
        readable_buffer(op, id)
    } else {
        &&& out_or_inout_at(op, id)
        &&& forall|i: int|
            0 <= i < q.count() ==> !protected_location(op, id, #[trigger] position(q, i))
    }
}

pub open spec fn stable(q: Request, issue: Images, now: Images) -> bool {
    forall|a: int| #[trigger]
        touched(q, false).contains(a) ==> {
            &&& issue.source(q).dom().contains(a)
            &&& byte_unchanged(issue.source(q), now.source(q), a)
        }
}

/// A partial map of writes, not a difference between pre- and post-images.
pub open spec fn writes(q: Request, now: Images) -> Map<int, int> {
    Map::new(
        touched(q, true),
        |a: int|
            {
                let i = index(q, true, a);
                match base(q, false, i) {
                    Some(b) => now.source(q)[b + (a - base(q, true, i)->Some_0)],
                    None => 0,
                }
            },
    )
}

pub open spec fn after(q: Request, now: Images) -> Images {
    let w = writes(q, now);
    let m = now.destination(q);
    let dst = Map::new(
        m.dom().union(w.dom()),
        |a: int|
            if w.dom().contains(a) {
                w[a]
            } else {
                m[a]
            },
    );
    if q.barrier is Some {
        Images { shared: dst, ..now }
    } else {
        Images { global: dst, ..now }
    }
}

/// The issue view is the reached thread's global memory and the corresponding
/// CTA bytes. Apply the writes to the service-time destination, not its stale
/// issue image. None means this local relation grants no transfer.
pub open spec fn service(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    smem: Map<int, int>,
    now: Images,
) -> Option<(Request, Images)> {
    let issue = Images { global: s.mem, shared: smem };
    match request(op, inp, l, b, p, lines, ctx, s) {
        Some(q) if issue.bounded() && now.bounded() && permitted(op, q) && stable(
            q,
            issue,
            now,
        ) => Some((q, after(q, now))),
        _ => None,
    }
}

/// Forward coverage: every byte of every box cell is written once, preserving
/// its within-cell offset. Only an out-of-bounds G2S cell synthesizes zero.
pub proof fn lemma_byte(q: Request, issue: Images, now: Images, i: int, k: int)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        stable(q, issue, now),
        0 <= i < q.count(),
        0 <= k < q.width(),
    ensures
        base(q, true, i) is Some,
        ({
            let a = base(q, true, i)->Some_0 + k;
            let v = writes(q, now)[a];
            &&& touched(q, true).contains(a) && writes(q, now).dom().contains(a)
            &&& after(q, now).destination(q).get(a) == Some(v)
            &&& match base(q, false, i) {
                Some(b) => {
                    &&& inside(q.shape, position(q, i))
                    &&& touched(q, false).contains(b + k)
                    &&& issue.source(q).get(b + k) == Some(v)
                    &&& now.source(q).get(b + k) == Some(v)
                },
                None => q.barrier is Some && q.desc.map.oob_zero && !inside(q.shape, position(q, i))
                    && v == 0,
            }
        }),
{
    footprint::lemma_element(q, i);
    let a = base(q, true, i)->Some_0 + k;
    lemma_hit(q, true, i, a);
    if let Some(b) = base(q, false, i) {
        lemma_hit(q, false, i, b + k);
        assert(byte_unchanged(issue.source(q), now.source(q), b + k));
    }
}

/// The frame includes absent keys and gaps between successive global rows.
pub proof fn lemma_frame(q: Request, issue: Images, now: Images)
    requires
        q.supported(),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        now.bounded(),
        stable(q, issue, now),
    ensures
        ({
            let post = after(q, now);
            let dst = post.destination(q);
            let old = now.destination(q);
            &&& post.bounded() && post.source(q) == now.source(q)
            &&& writes(q, now).dom() == touched(q, true)
            &&& dst.dom() == old.dom().union(touched(q, true))
            &&& forall|a: int|
                !touched(q, true).contains(a) ==> #[trigger] byte_unchanged(old, dst, a)
        }),
{
    let dst = after(q, now).destination(q);
    assert forall|a: int| #[trigger] dst.dom().contains(a) implies {
        &&& 0 <= a < 18446744073709551616 && 0 <= dst[a] < 256
        &&& q.barrier is Some ==> a < 4294967296
    } by {
        if touched(q, true).contains(a) {
            let i = lemma_access(q, true, a);
            let k = a - base(q, true, i)->Some_0;
            lemma_byte(q, issue, now, i, k);
            if let Some(b) = base(q, false, i) {
                assert(now.source(q).dom().contains(b + k));
            }
        } else {
            assert(now.destination(q).dom().contains(a));
        }
    }
}

/// Exact acceptance and frame at a reached fetch. The returned request feeds
/// `lemma_request`, `lemma_access` and `lemma_byte` at the same physical sites.
pub proof fn lemma_service(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    smem: Map<int, int>,
    now: Images,
)
    ensures
        ({
            let issue = Images { global: s.mem, shared: smem };
            let out = service(op, inp, l, b, p, lines, ctx, s, smem, now);
            match request(op, inp, l, b, p, lines, ctx, s) {
                Some(q) => {
                    &&& q.supported() && 0 <= q.shared && q.shared + q.bytes() <= 4294967296
                    &&& if issue.bounded() && now.bounded() && permitted(op, q) && stable(
                        q,
                        issue,
                        now,
                    ) {
                        let post = after(q, now);
                        &&& out == Some((q, post)) && post.bounded()
                        &&& post.source(q) == now.source(q)
                        &&& post.destination(q).dom() == now.destination(q).dom().union(
                            touched(q, true),
                        )
                    } else {
                        out is None
                    }
                },
                None => out is None,
            }
        }),
{
    hide(request);
    hide(permitted);
    hide(stable);
    hide(after);
    let issue = Images { global: s.mem, shared: smem };
    if let Some(q) = request(op, inp, l, b, p, lines, ctx, s) {
        lemma_request(op, inp, l, b, p, lines, ctx, s, q);
        if issue.bounded() && now.bounded() && permitted(op, q) && stable(q, issue, now) {
            lemma_frame(q, issue, now);
        }
    }
}

} // verus!
