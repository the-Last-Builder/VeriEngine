//! Negative controls do not rely on different numerical values.
use super::*;

verus! {

// Recover the coordinate and its address before comparing row-major offsets.
proof fn lemma_inverse_route(load: Load, base: int, s: origin::Slot) -> (coord: (int, int))
    requires
        panel::providers(load, base),
        origin::valid(s),
    ensures
        ({
            let (r, c) = coord;
            &&& 0 <= r < 16 && 0 <= c < 16
            &&& panel::slot(r, c) == s
            &&& load.address(s) == base + 2 * (16 * r + c)
        }),
{
    hide(panel::providers);
    hide(Load::address);
    let (r, c) = crate::fragments::a_coord(s.lane, s.pos, s.half);
    crate::fragments::lemma_lane_coverage(s.lane, s.pos, s.half);
    assert(panel::slot(r, c) == s);
    panel::lemma_route(load, base, r, c);
    (r, c)
}

/// Another data lane, register position, or half cannot stand in for the
/// requested panel coordinate, even if all 256 halves have equal contents.
proof fn wrong_slot(load: Load, base: int, row: int, col: int, other: origin::Slot)
    requires
        panel::providers(load, base),
        0 <= row < 16 && 0 <= col < 16,
        origin::valid(other) && other != panel::slot(row, col),
    ensures
        load.address(other) != base + 2 * (16 * row + col),
{
    hide(panel::providers);
    hide(Load::address);
    let (r, c) = lemma_inverse_route(load, base, other);
    if load.address(other) == base + 2 * (16 * row + col) {
        assert(r == row && c == col);
    }
}

/// A corrupted row address misroutes every one of the provider's halves,
/// even when it still names an aligned row inside the same declaration.
proof fn wrong_provider(load: Load, base: int, p: int, address: int, col: int)
    requires
        0 <= p < 32 && address != panel::start(base, p),
        0 <= col < 8,
        spec_current_r(load.trace.live.xs[load.warp].group.warp.threads[p], load.addr) == Ok(
            address,
        ),
    ensures
        ({
            let s = panel::slot(p % 16, 8 * (p / 16) + col);
            &&& load.address(s) == address + 2 * col
            &&& load.address(s) != panel::start(base, p) + 2 * col
        }),
{
    hide(spec_current_r);
    assert(load.rows()[p] == address);
    let s = panel::slot(p % 16, 8 * (p / 16) + col);
    assert(x4::matrix_coord(false, s.lane, s.pos, s.half) == (p, col));
}

/// A matching PC cannot make an unreleased load dispatchable. Even if
/// released, the old generation collides with its own outstanding writer.
proof fn blocked(g: Projection, a: Fetch, load: Load, b: int)
    requires
        ({
            let u = load.trace.live;
            let x = u.xs[load.warp];
            let k = epoch(a);
            &&& barrier::at_work(a.publication.cta, load.warp, x)
            &&& a.publication.cta.lines[x.group.warp.threads[0].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 {
                    addr_r: load.addr,
                    dst_r4: load.dst,
                    trans: false,
                },
            })
            &&& (x.visits.len() == k + 1 && !barrier::released(
                a.publication.cta,
                u.xs,
                k as int,
                x.visits[k as int],
            )) || (x.visits.len() == k && shared_log::writer(u.seen, key(a), k, b) && x4::footprint(
                load.rows(),
            ).contains(b))
        }),
    ensures
        dispatch::apply(
            &g.launch,
            g.placement,
            a.publication.cta,
            a.publication.choices,
            load.trace.live,
            load.warp,
        ) is None,
{
    hide(barrier::at_work);
    hide(barrier::released);
    hide(barrier::fixed);
    hide(barrier::step);
    hide(realization::response);
    hide(packet::service);
    hide(x4::footprint);
    hide(crate::warp::rounds::words::advance);
    let u = load.trace.live;
    let k = epoch(a);
    let x = u.xs[load.warp];
    if x.visits.len() == k {
        if realization::safe_issue(a.publication.cta, load.warp, x, u.seen) {
            assert(shared_log::compatible(
                x4::footprint(load.rows()),
                Set::empty(),
                u.seen[key(a)],
            ));
        }
    } else if barrier::eligible(a.publication.cta, u.xs, load.warp) {
        assert(barrier::released(a.publication.cta, u.xs, k as int, x.visits[k as int]));
    }
}

} // verus!
