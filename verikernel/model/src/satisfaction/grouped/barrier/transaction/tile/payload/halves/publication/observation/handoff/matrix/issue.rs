//! Invert the ordinary dispatcher without requiring a realized family or a
//! callback. The response and log entry must come from one placed transfer.
use super::*;

verus! {

proof fn lemma_transfer(g: Projection, a: Fetch, z: Live, load: Load) -> (out: (
    SharedRange,
    values::ValueTransfer,
))
    requires
        load.issued(g, a, z),
    ensures
        ({
            let b = a.publication.cta;
            let h = load.warp;
            let u = load.trace.live;
            let x = u.xs[h];
            let pre = x.group.warp;
            let id = (h, x.group.round);
            let k = epoch(a) + 1;
            let (r, t) = out;
            let e = shared_log::record(k, t.physical, t.values.shared);
            &&& placement::admissible(&g.launch, g.placement)
            &&& placement::matrix::resolve(&g.launch, g.placement, pre, load.addr) == Some(r)
            &&& x4::valid_rows(r, pre, load.addr)
            &&& values::matrix_value_step(
                b.lines,
                grouped::members(b.contexts, h),
                r,
                pre,
                shared_log::bits(u.seen, k),
                origin::values(u, h),
            ) == Some(t)
            &&& load.next.xs[h].group.warp == t.physical.warp && load.next.views[h]
                == t.values.packed
            &&& load.next.xs[h].group.round == x.group.round + 1
            &&& load.next.seen == u.seen.insert(id, e)
            &&& e.reads == x4::footprint(load.rows()) && e.writes.dom() == Set::<int>::empty()
            &&& shared_log::clear(u.seen, k, e.reads, e.writes.dom())
        }),
{
    hide(run::steps);
    hide(init_log::reserved);
    hide(barrier::at_work);
    hide(barrier::eligible);
    hide(barrier::step);
    hide(packet::service);
    hide(work::evaluate);
    hide(crate::warp::rounds::words::advance);
    hide(placement::matrix::step);
    hide(placement::matrix::resolve);
    hide(placement::admissible);
    hide(values::matrix_value_step);
    hide(x4::matrix_step);
    hide(x4::valid_rows);
    hide(x4::footprint);
    hide(shared_log::record);
    hide(shared_log::clear);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    let p = a.publication;
    let b = p.cta;
    let h = load.warp;
    let u = load.trace.live;
    let x = u.xs[h];
    let pre = x.group.warp;
    let c = grouped::members(b.contexts, h);
    let shared = shared_log::bits(u.seen, x.visits.len());
    let v = origin::values(u, h);
    assert(!packet::handles(b, h, x));
    assert(realization::service(&g.launch, g.placement, b, p.choices, u, h) == Some(load.next));
    let y = realization::response(
        &g.launch,
        g.placement,
        b,
        h,
        x,
        u.views[h],
        u.seen,
        p.choices,
    )->Some_0;
    work::lemma_effect(
        &g.launch,
        g.placement,
        b,
        h,
        x,
        shared,
        v,
        (p.choices)((h, x.group.round)),
        y,
    );
    assert(y.event is Some);
    let t = placement::matrix::step(&g.launch, g.placement, b.lines, c, pre, shared, v)->Some_0;
    let (_, _, r) = placement::matrix::lemma_step(
        &g.launch,
        g.placement,
        b.lines,
        c,
        pre,
        shared,
        v,
        t,
    );
    (r, t)
}

proof fn lemma_reserved(load: Load, object: int, e: Access, r: SharedRange)
    requires
        init_log::reserved(load.trace.live.seen, object),
        x4::valid_rows(r, load.trace.live.xs[load.warp].group.warp, load.addr),
        load.apart(object),
        e.reads == x4::footprint(load.rows()) && e.writes.dom() == Set::<int>::empty(),
        load.next.seen == load.trace.live.seen.insert(
            (load.warp, load.trace.live.xs[load.warp].group.round),
            e,
        ),
    ensures
        init_log::reserved(load.next.seen, object),
{
    hide(x4::rows);
    let u = load.trace.live;
    let s = load.next.seen;
    assert forall|i: Issue, v: int|
        #![trigger s[i].reads.contains(v)]
        #![trigger s[i].writes.dom().contains(v)]
        s.dom().contains(i) && (s[i].reads.contains(v) || s[i].writes.dom().contains(v)) implies v
        + 2 <= object || object + 8 <= v by {
        if i == (load.warp, u.xs[load.warp].group.round) {
            let p = choose|p: int| x4::in_row(load.rows(), p, v);
            assert(x4::in_row(load.rows(), p, v));
            assert(load.rows()[p] % 16 == 0);
            assert(load.rows()[p] + 16 <= object || object + 8 <= load.rows()[p]);
        } else {
            assert(u.seen[i].reads.contains(v) || u.seen[i].writes.dom().contains(v));
        }
    }
}

pub(super) proof fn lemma_reader(g: Projection, a: Fetch, z: Live, load: Load, slot: origin::Slot)
    requires
        load.issued(g, a, z),
        load.apart(g.initial.address),
        origin::valid(slot),
    ensures
        load.routed(g, a, z, slot),
{
    hide(run::steps);
    hide(dispatch::apply);
    hide(barrier::at_work);
    hide(init_log::reserved);
    hide(placement::admissible);
    hide(placement::matrix::resolve);
    hide(x4::matrix_step);
    hide(x4::valid_rows);
    hide(x4::footprint);
    hide(values::matrix_value_step);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::clear);
    hide(shared_log::record);
    hide(spec_current_r);
    let (r, t) = lemma_transfer(g, a, z, load);
    let b = a.publication.cta;
    let h = load.warp;
    let u = load.trace.live;
    let x = u.xs[h];
    let pre = x.group.warp;
    let k = x.visits.len();
    let v = origin::values(u, h);
    lemma_reserved(load, g.initial.address, shared_log::record(k, t.physical, t.values.shared), r);
    x4::lemma_matrix_coord(r, pre, load.addr, false, slot.lane, slot.pos, slot.half);
    values::lemma_load_values(
        b.lines,
        grouped::members(b.contexts, h),
        r,
        pre,
        shared_log::bits(u.seen, k),
        v,
        t,
        load.addr,
        load.dst,
        false,
        slot.lane,
        slot.pos,
        slot.half,
    );
}

} // verus!
