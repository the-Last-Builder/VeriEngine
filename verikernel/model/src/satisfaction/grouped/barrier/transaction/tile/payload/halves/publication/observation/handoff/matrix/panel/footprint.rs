//! Pre-load geometry. All 32 providers contribute, independently of which
//! operand cells will be consumed or masked after the transfer.
use super::*;

verus! {

pub proof fn lemma_rows(load: Load, base: int, range: x4::SharedRange)
    requires
        providers(load, base),
        base % 16 == 0,
        range.base <= base,
        base + 512 <= range.base + range.bytes <= 4294967296,
    ensures
        x4::valid_rows(range, load.trace.live.xs[load.warp].group.warp, load.addr),
        x4::disjoint_rows(load.rows()),
        forall|a: int| #[trigger]
            x4::footprint(load.rows()).contains(a) <==> a % 2 == 0 && base <= a < base + 512,
{
    hide(spec_current_r);
    let pre = load.trace.live.xs[load.warp].group.warp;
    let r = load.rows();
    assert forall|p: int| 0 <= p < 32 implies {
        let b = #[trigger] r[p];
        &&& spec_current_r(pre.threads[p], load.addr) == Ok(b)
        &&& b == start(base, p)
        &&& b % 16 == 0 && base <= b && b + 16 <= base + 512
    } by {
        assert(spec_current_r(pre.threads[p], load.addr) == Ok(start(base, p)));
    }
    assert forall|p: int, q: int|
        #![trigger r[p], r[q]]
        0 <= p < 32 && 0 <= q < 32 && p != q implies r[p] + 16 <= r[q] || r[q] + 16 <= r[p] by {
        assert(r[p] == start(base, p) && r[q] == start(base, q));
    }
    vstd::set_lib::lemma_int_range(0, 4294967296);
    assert forall|a: int| #[trigger]
        x4::footprint(r).contains(a) <==> a % 2 == 0 && base <= a < base + 512 by {
        if x4::footprint(r).contains(a) {
            let p = choose|p: int| x4::in_row(r, p, a);
            assert(base <= r[p] && r[p] + 16 <= base + 512);
        }
        if a % 2 == 0 && base <= a < base + 512 {
            let d = a - base;
            let p = d / 32 + 16 * ((d % 32) / 16);
            assert(0 <= p < 32);
            assert(r[p] == start(base, p));
            assert(x4::in_row(r, p, a));
        }
    }
}

/// `keys` denotes writes: the request must be global-to-shared.
pub proof fn lemma_footprint(load: Load, q: Request, range: x4::SharedRange)
    requires
        providers(load, q.shared),
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        256 <= q.count(),
        range.base <= q.shared,
        q.shared + q.bytes() <= range.base + range.bytes <= 4294967296,
    ensures
        x4::valid_rows(range, load.trace.live.xs[load.warp].group.warp, load.addr),
        x4::disjoint_rows(load.rows()),
        x4::footprint(load.rows()).subset_of(keys(q)),
        forall|a: int| #[trigger]
            x4::footprint(load.rows()).contains(a) <==> a % 2 == 0 && q.shared <= a < q.shared
                + 512,
{
    hide(spec_current_r);
    hide(Request::count);
    hide(keys);
    assert(q.shared % 128 == 0);
    assert(q.bytes() == 2 * q.count());
    lemma_rows(load, q.shared, range);
    assert forall|a: int| #[trigger] x4::footprint(load.rows()).contains(a) implies keys(
        q,
    ).contains(a) by {
        lemma_key(q, a);
    }
}

/// Even if the last provider's start fits, its entire 16-byte row must fit.
pub proof fn lemma_short_range(load: Load, base: int, range: x4::SharedRange)
    requires
        providers(load, base),
        range.base + range.bytes < base + 512,
    ensures
        !x4::valid_rows(range, load.trace.live.xs[load.warp].group.warp, load.addr),
{
    hide(spec_current_r);
    let pre = load.trace.live.xs[load.warp].group.warp;
    assert(spec_current_r(pre.threads[31], load.addr) == Ok(start(base, 31)));
    assert(load.rows()[31] == base + 496);
}

} // verus!
