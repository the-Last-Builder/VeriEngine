//! A dense row-major 16 by 16 BF16 panel. Each octet supplies eight
//! half-rows. Map every A coordinate to its actual packed operand slot.
use super::*;
use crate::fragments;

pub mod address;
pub mod footprint;
pub mod load;

verus! {

pub open spec fn slot(row: int, col: int) -> origin::Slot {
    let (lane, pos, half) = fragments::a_slot(row, col);
    origin::Slot { lane, pos, half }
}

pub open spec fn start(base: int, p: int) -> int {
    base + 32 * (p % 16) + 16 * (p / 16)
}

/// The live register bank, not a supplied table of shared-memory keys.
pub open spec fn providers(load: Load, base: int) -> bool {
    let pre = load.trace.live.xs[load.warp].group.warp;
    forall|p: int|
        0 <= p < 32 ==> #[trigger] spec_current_r(pre.threads[p], load.addr) == Ok(start(base, p))
}

pub proof fn lemma_route(load: Load, base: int, row: int, col: int)
    requires
        providers(load, base),
        0 <= row < 16 && 0 <= col < 16,
    ensures
        ({
            let s = slot(row, col);
            &&& origin::valid(s)
            &&& x4::matrix_coord(false, s.lane, s.pos, s.half) == (row + 16 * (col / 8), col % 8)
            &&& load.address(s) == base + 2 * (16 * row + col)
        }),
{
    hide(spec_current_r);
    let pre = load.trace.live.xs[load.warp].group.warp;
    let p = row + 16 * (col / 8);
    assert(spec_current_r(pre.threads[p], load.addr) == Ok(start(base, p)));
    assert(load.rows()[p] == start(base, p));
}

proof fn lemma_apart(g: Projection, a: Fetch, q: Request, load: Load)
    requires
        a.request(g) == Some(q),
        providers(load, q.shared),
        512 <= q.bytes(),
    ensures
        load.apart(g.initial.address),
{
    hide(Fetch::request);
    hide(generation::reached);
    hide(Request::supported);
    hide(Request::bytes);
    hide(spec_current_r);
    operation::lemma_issue(g, a, q);
    let b = g.initial.address;
    let pre = load.trace.live.xs[load.warp].group.warp;
    assert forall|p: int| 0 <= p < 32 implies {
        let r = #[trigger] load.rows()[p];
        r + 16 <= b || b + 8 <= r
    } by {
        assert(spec_current_r(pre.threads[p], load.addr) == Ok(start(q.shared, p)));
    }
}

/// The load may target the first panel of a larger request. No initialized
/// address, source, reservation for the new read, or packed output is given.
pub proof fn lemma_panel(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    load: Load,
)
    requires
        evidence(g, a, q, w, lane, bytes),
        load.issued(g, a, bytes.inserted(g, a, q, w)),
        providers(load, q.shared),
        256 <= q.count(),
    ensures
        published(g, a, q, w, lane, bytes),
        load.apart(g.initial.address),
        forall|row: int, col: int|
            0 <= row < 16 && 0 <= col < 16 ==> #[trigger] received(
                g,
                a,
                q,
                w,
                lane,
                bytes,
                load,
                slot(row, col),
                16 * row + col,
            ),
{
    hide(Load::issued);
    hide(Load::apart);
    hide(Load::address);
    hide(providers);
    hide(received);
    hide(Cut::publish);
    hide(Cut::ready);
    hide(Cut::observed);
    hide(Cut::delivered);
    hide(vacant);
    hide(reuse::linked);
    hide(Fetch::request);
    hide(after);
    hide(record);
    hide(keys);
    hide(Request::supported);
    hide(Request::count);
    hide(dispatch::coherent);
    hide(init_log::reserved);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    lemma_bind(g, a, q, w, lane, bytes);
    let c = bytes.cut(g, w, lane);
    lemma_delivery(g, a, q, c);
    assert(q.shared % 128 == 0) by {
        reveal(Request::supported);
    }
    lemma_apart(g, a, q, load);
    assert forall|row: int, col: int| 0 <= row < 16 && 0 <= col < 16 implies #[trigger] received(
        g,
        a,
        q,
        w,
        lane,
        bytes,
        load,
        slot(row, col),
        16 * row + col,
    ) by {
        let s = slot(row, col);
        lemma_route(load, q.shared, row, col);
        let b = load.address(s);
        lemma_key(q, b);
        let i = lemma_half(g, a, q, w, lane, bytes, load, s);
        assert(i == 16 * row + col);
    }
}

} // verus!
