//! The first cell is outside the buffer but still costs four bytes. The
//! last credit covers the high byte of the last in-bounds source cell.
use super::*;
use tile::footprint;

verus! {

spec fn before() -> Images {
    Images { global: source(), shared: Map::new(set_int_range(128, 152), |a: int| a) }
}

proof fn exact(q: Request, post: Images)
    requires
        q.supported() && q.count() == 4 && q.width() == 4 && q.cols() == 4,
        q.x == -1 && q.shape == seq![4int] && q.allocation.base == 4096,
        q.shared == 128 && q.barrier == Some(144int),
        payload::stable(q, before(), before()),
        post == payload::after(q, before()),
    ensures
        forall|b: int|
            128 <= b < 144 ==> #[trigger] post.shared.get(b) == Some(
                if b < 132 {
                    0int
                } else {
                    160 + (b - 132)
                },
            ),
{
    hide(Request::supported);
    hide(payload::stable);
    hide(payload::after);
    hide(payload::touched);
    hide(payload::writes);
    lemma_int_range(4096, 4112);
    assert forall|b: int| 128 <= b < 144 implies #[trigger] post.shared.get(b) == Some(
        if b < 132 {
            0int
        } else {
            160 + (b - 132)
        },
    ) by {
        let i = footprint::lemma_byte(q, b);
        let k = b - footprint::shared(q, i);
        assert(0 <= k < 4 && b == 128 + 4 * i + k);
        assert(footprint::position(q, i) =~= seq![i - 1]);
        payload::lemma_byte(q, before(), before(), i, k);
        if i == 0 {
            assert(footprint::global(q, i) is None);
        } else {
            footprint::lemma_element(q, i);
            assert(verimath_model::opspec::tensor::inside(q.shape, footprint::position(q, i)));
            assert(footprint::global(q, i) == Some(4096 + (i - 1) * 4));
            assert(source().get(4096 + (i - 1) * 4 + k) == Some(160 + (b - 132)));
        }
    }
}

proof fn interference(g: Projection, q: Request, h: Seq<Step>)
    requires
        q.supported() && q.shared == 128 && q.bytes() == 16 && q.barrier == Some(144int),
{
    hide(tile::request);
    hide(Request::supported);
    hide(payload::touched);
    let x = before();
    let same = seq![x, x];
    payload::lemma_shared(q, 143);
    // A still-pending identical box already claims the destination.
    let pending = seq![Access::Pending(q)];
    assert(lifetime::continuous(pending, same));
    assert(lifetime::conflict(q, pending[0], true, 143));
    assert(!interval(g, q, h, pending, same));
    // Rewriting just the final byte with its current value preserves both
    // images as well. It too is a real write, even before the last credit.
    let reuse = seq![Access::Shared { addr: 143, write: true, bytes: seq![143int] }];
    lemma_int_range(128, 152);
    assert(x.shared.get(143) == Some(143int));
    assert(lifetime::ordinary_frame(x.shared, x.shared, 143, true, seq![143int]));
    assert(lifetime::continuous(reuse, same));
    assert(lifetime::conflict(q, reuse[0], true, 143));
    assert(!interval(g, q, h, reuse, same));
}

pub(super) proof fn copy(g: Projection, a: Fetch, q: Request, h: Seq<Step>)
    requires
        issued_at(g, a, q),
        h == payment::history_of(a),
        complete(g, h),
{
    hide(Fetch::request);
    hide(tile::request);
    hide(payload::service);
    hide(payload::after);
    hide(payload::stable);
    hide(payload::permitted);
    hide(payload::touched);
    hide(payload::writes);
    hide(history::replay);
    hide(history::paid);
    hide(complete);
    hide(wait_layout);
    hide(placement::binding);
    let x = before();
    lemma_int_range(4096, 4112);
    lemma_int_range(128, 152);
    assert(x.bounded());
    assert forall|b: int| #[trigger]
        payload::touched(q, false).contains(b) implies x.global.dom().contains(b) by {
        payload::lemma_access(q, false, b);
    }
    // The only subsequent steps are expectation and two completions. No
    // other memory accesses occur in this projection.
    let events = Seq::<Access>::empty();
    let images = seq![x];
    assert forall|j: int| 0 < j < h.len() implies !(#[trigger] h[j] is Load) by {
        assert(j == 1 || j == 2 || j == 3);
    }
    assert(interval(g, q, h, events, images));
    let post = lemma_release(g, a, q, h, events, images);
    assert(payload::service(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        x.shared,
        x,
    ) == Some((q, post)));
    // This control receives the byte count, not the declaration table.
    // Recover the descriptor extent before using it to index the payload.
    assert(q.desc.map.box_dims@.len() == 1);
    assert(q.rows() == 1 && q.width() == 4);
    assert(q.count() == q.cols());
    assert(q.count() * 4 == 16);
    assert(q.cols() == 4 && q.count() == 4 && q.width() == 4);
    exact(q, post);
    assert(x.shared[128] == 128 && post.shared.get(128) == Some(0int));
    assert(x.shared[143] == 143 && post.shared.get(143) == Some(171int));
    assert(post.global == source());
    assert forall|b: int| 144 <= b < 152 implies #[trigger] post.shared.get(b) == Some(b) by {
        assert(crate::effects::byte_unchanged(x.shared, post.shared, b));
    }
    interference(g, q, h);
}

} // verus!
