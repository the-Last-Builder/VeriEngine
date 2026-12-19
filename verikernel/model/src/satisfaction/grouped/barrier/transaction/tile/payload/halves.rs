//! BF16 G2S at the service cut. Keys are absolute CTA byte addresses, as in
//! matrix and descriptor reads. Only complete aligned pairs enter the physical
//! view. The Access is a data projection, not an insertion into a history:
//! the caller must establish its CTA epoch, ordering, and later visibility.
use super::*;
use crate::satisfaction::grouped::publication::Access;
use crate::warp::matrix;
use verimath_model::analysis::Cut;
use vstd::arithmetic::power2::*;

mod controls;
pub mod publication;
pub mod release;

verus! {

pub open spec fn physical(bytes: Map<int, int>) -> Map<int, u16> {
    Map::new(
        bytes.dom().filter(|a: int| a % 2 == 0 && bytes.dom().contains(a + 1)),
        |a: int| spec_load_u16_le(bytes, a) as u16,
    )
}

/// Compute the write set before consulting any image, including for an
/// identical overwrite. `lemma_key` also accounts for the odd byte of a pair.
pub open spec fn keys(q: Request) -> Set<int> {
    touched(q, true).filter(|a: int| a % 2 == 0)
}

pub proof fn lemma_key(q: Request, a: int)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
    ensures
        keys(q).contains(a) <==> a % 2 == 0 && q.shared <= a && a + 2 <= q.shared + q.bytes(),
        touched(q, true).contains(a) <==> keys(q).contains(a - a % 2),
{
    lemma_shared(q, a);
    lemma_shared(q, a - a % 2);
}

/// Invert an arbitrary consumer key, not an index chosen by the producer.
pub proof fn lemma_index(q: Request, a: int) -> (i: int)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        keys(q).contains(a),
    ensures
        0 <= i < q.count() && shared(q, i) == a,
        index(q, true, a) == i && index(q, true, a + 1) == i,
        touched(q, true).contains(a) && touched(q, true).contains(a + 1),
        forall|j: int| #[trigger] shared(q, j) == a ==> j == i,
{
    lemma_key(q, a);
    let i = footprint::lemma_byte(q, a);
    footprint::lemma_element(q, i);
    lemma_hit(q, true, i, a);
    lemma_hit(q, true, i, a + 1);
    i
}

/// Only the newly written cells are decoded. A pre-existing ideal can differ
/// from the decoded bits and must survive outside this transfer.
pub open spec fn record(q: Request, post: Images, epoch: nat) -> Access {
    Access {
        generation: epoch,
        reads: Set::empty(),
        writes: Map::new(
            keys(q),
            |a: int|
                {
                    let w = physical(post.shared)[a];
                    (w, Cut::point(Storage::Bf16.decode(w as int)))
                },
        ),
    }
}

pub open spec fn ideals(old: Map<int, Cut>, e: Access) -> Map<int, Cut> {
    Map::new(
        old.dom().union(e.writes.dom()),
        |a: int|
            if e.writes.dom().contains(a) {
                e.writes[a].1
            } else {
                old[a]
            },
    )
}

pub open spec fn frame(
    q: Request,
    now: Images,
    post: Images,
    old: Map<int, Cut>,
    e: Access,
) -> bool {
    let pre = physical(now.shared);
    let bits = physical(post.shared);
    let exact = ideals(old, e);
    &&& e.reads == Set::<int>::empty() && e.writes.dom() == keys(q)
    &&& matrix::valid_shared(bits)
    &&& bits.dom() == pre.dom().union(keys(q))
    &&& exact.dom() == old.dom().union(keys(q))
    &&& old.dom().subset_of(pre.dom()) ==> exact.dom().subset_of(bits.dom())
    &&& forall|a: int| #[trigger]
        keys(q).contains(a) ==> {
            &&& bits.get(a) == Some(e.writes[a].0)
            &&& exact.get(a) == Some(e.writes[a].1)
        }
    &&& forall|a: int|
        !keys(q).contains(a) ==> {
            &&& #[trigger] bits.get(a) == pre.get(a)
            &&& #[trigger] exact.get(a) == old.get(a)
        }
}

proof fn lemma_pair_frame(q: Request, now: Images, post: Images, old: Map<int, Cut>, epoch: nat)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        post.bounded(),
        post.shared.dom() == now.shared.dom().union(touched(q, true)),
        forall|b: int|
            !touched(q, true).contains(b) ==> #[trigger] byte_unchanged(now.shared, post.shared, b),
    ensures
        frame(q, now, post, old, record(q, post, epoch)),
{
    hide(touched);
    let pre = physical(now.shared);
    let bits = physical(post.shared);
    assert forall|a: int| #[trigger] bits.dom().contains(a) implies 0 <= a && a % 2 == 0 && a + 2
        <= 4294967296 by {
        assert(post.shared.dom().contains(a + 1));
    }
    assert forall|a: int| #[trigger] keys(q).contains(a) implies bits.dom().contains(a) by {
        lemma_index(q, a);
    }
    assert forall|a: int| !keys(q).contains(a) implies #[trigger] bits.get(a) == pre.get(a) by {
        if a % 2 == 0 {
            lemma_key(q, a);
            lemma_key(q, a + 1);
            assert(byte_unchanged(now.shared, post.shared, a));
            assert(byte_unchanged(now.shared, post.shared, a + 1));
        }
    }
    assert(bits.dom() =~= pre.dom().union(keys(q))) by {
        assert forall|a: int| #[trigger]
            bits.dom().contains(a) <==> pre.dom().contains(a) || keys(q).contains(a) by {
            assert(!keys(q).contains(a) ==> bits.get(a) == pre.get(a));
        }
    }
}

/// Initial realization on the requested source footprint only. The address
/// uses the backing shape's pitch, not the box stride. No source is required
/// for an out-of-bounds cell.
pub open spec fn initialized(q: Request, inp: &InputState, mem: Map<int, int>) -> bool {
    forall|i: int|
        0 <= i < q.count() && inside(q.shape, #[trigger] position(q, i)) ==> {
            let p = position(q, i);
            let b = q.allocation.base + 2 * offset(q.shape, p);
            let bytes = element::bytes(Storage::Bf16, old_bits(inp, q.desc.map.buf_id as int, p));
            &&& mem.get(b) == Some(bytes[0])
            &&& mem.get(b + 1) == Some(bytes[1])
        }
}

pub open spec fn finite(q: Request, inp: &InputState) -> bool {
    forall|i: int|
        0 <= i < q.count() && inside(q.shape, #[trigger] position(q, i)) ==> Storage::Bf16.finite(
            old_bits(inp, q.desc.map.buf_id as int, position(q, i)),
        )
}

/// Position, both physical bytes, and the exact value of one published pair.
pub open spec fn cell(
    q: Request,
    inp: &InputState,
    issue: Images,
    now: Images,
    post: Images,
    e: Access,
    i: int,
) -> bool {
    let a = shared(q, i);
    let p = position(q, i);
    let w = if inside(q.shape, p) {
        old_bits(inp, q.desc.map.buf_id as int, p)
    } else {
        0
    };
    let bytes = element::bytes(Storage::Bf16, w);
    &&& keys(q).contains(a) && a == q.shared + 2 * i
    &&& Storage::Bf16.finite(w) && 0 <= w < 65536
    &&& post.shared.get(a) == Some(bytes[0]) && post.shared.get(a + 1) == Some(bytes[1])
    &&& physical(post.shared).get(a) == Some(w as u16)
    &&& e.writes.get(a) == Some((w as u16, Cut::point(Storage::Bf16.decode(w))))
    &&& if inside(q.shape, p) {
        let b = q.allocation.base + 2 * offset(q.shape, p);
        &&& global(q, i) == Some(b)
        &&& b == q.allocation.base + 2 * ((q.y + i / q.cols()) * q.pitch() + (q.x + i % q.cols()))
        &&& touched(q, false).contains(b) && touched(q, false).contains(b + 1)
        &&& issue.global.get(b) == Some(bytes[0]) && issue.global.get(b + 1) == Some(bytes[1])
        &&& now.global.get(b) == Some(bytes[0]) && now.global.get(b + 1) == Some(bytes[1])
    } else {
        &&& global(q, i) is None && q.desc.map.oob_zero
        &&& post.shared.get(a) == Some(0int) && post.shared.get(a + 1) == Some(0int)
        &&& e.writes.get(a) == Some((0u16, Cut::point(0real)))
    }
}

proof fn lemma_zero()
    ensures
        Storage::Bf16.finite(0),
        Storage::Bf16.decode(0) == 0real,
        pow2(Storage::Bf16.bits()) == 65536,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real && pow2(16) == 65536)
        by (compute);
}

proof fn lemma_cell(q: Request, inp: &InputState, issue: Images, now: Images, epoch: nat, i: int)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        initialized(q, inp, issue.global) && finite(q, inp),
        stable(q, issue, now),
        0 <= i < q.count(),
    ensures
        cell(q, inp, issue, now, after(q, now), record(q, after(q, now), epoch), i),
{
    hide(touched);
    hide(stable);
    hide(after);
    hide(writes);
    hide(Storage::decode);
    lemma_zero();
    footprint::lemma_element(q, i);
    super::lemma_byte(q, issue, now, i, 0);
    super::lemma_byte(q, issue, now, i, 1);
    let a = shared(q, i);
    let p = position(q, i);
    let w = if inside(q.shape, p) {
        old_bits(inp, q.desc.map.buf_id as int, p)
    } else {
        0int
    };
    let post = after(q, now);
    assert(Storage::Bf16.finite(w));
    assert(0 <= w < 65536);
    let bytes = element::bytes(Storage::Bf16, w);
    assert(post.shared.get(a) == Some(bytes[0]) && post.shared.get(a + 1) == Some(bytes[1]));
    assert forall|b: int| a <= b < a + 2 implies #[trigger] post.shared.dom().contains(b)
        && post.shared[b] == bytes[b - a] by {
        assert(b == a || b == a + 1);
    }
    element::lemma_readback(Storage::Bf16, post.shared, a, w);
    assert(physical(post.shared).get(a) == Some(w as u16));
}

/// Apply the byte service to the current destination. `release::lemma_release`
/// discharges the input and stability premises at the completed operation.
pub proof fn lemma_copy(
    q: Request,
    inp: &InputState,
    issue: Images,
    now: Images,
    old: Map<int, Cut>,
    epoch: nat,
)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        initialized(q, inp, issue.global) && finite(q, inp),
        now.bounded() && stable(q, issue, now),
    ensures
        ({
            let post = after(q, now);
            let e = record(q, post, epoch);
            &&& frame(q, now, post, old, e)
            &&& forall|i: int|
                0 <= i < q.count() ==> #[trigger] cell(q, inp, issue, now, post, e, i)
        }),
{
    hide(Request::supported);
    hide(touched);
    hide(stable);
    hide(after);
    hide(initialized);
    hide(finite);
    hide(frame);
    hide(cell);
    lemma_frame(q, issue, now);
    lemma_pair_frame(q, now, after(q, now), old, epoch);
    assert forall|i: int| 0 <= i < q.count() implies #[trigger] cell(
        q,
        inp,
        issue,
        now,
        after(q, now),
        record(q, after(q, now), epoch),
        i,
    ) by {
        lemma_cell(q, inp, issue, now, epoch, i);
    }
}

} // verus!
