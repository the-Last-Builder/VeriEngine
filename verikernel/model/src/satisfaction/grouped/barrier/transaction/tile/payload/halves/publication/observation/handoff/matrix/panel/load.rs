//! Select a non-transposed x4 load after a positive wait. The candidate
//! names a prefix and registers, not the result: `plan.next` is unused.
use super::*;
use crate::satisfaction::grouped::barrier::transaction::tile;
use crate::warp::rounds;

pub mod issue;

verus! {

proof fn target(g: Projection, a: Fetch)
    requires
        init_log::available(
            &g.launch,
            g.placement,
            a.publication,
            a.prefix,
            a.live,
            a.warp,
            a.lane,
        ),
    ensures
        a.publication.cta.contexts[0].target_arch == a.ctx().target_arch,
{
    hide(init_log::published);
    hide(init_log::preserves);
    hide(barrier::released);
    reveal(init_log::available);
    let b = a.publication.cta;
    let c = grouped::members(b.contexts, a.warp);
    assert(rounds::participants(c));
    assert(c[a.lane] == a.ctx());
}

// Use the actual request's placement, not a shared range supplied by
// the reader. The requesting thread fixes the architecture of the CTA.
proof fn region(g: Projection, a: Fetch, q: Request) -> (id: u32)
    requires
        a.request(g) == Some(q),
    ensures
        a.publication.cta.contexts[0].target_arch == g.launch.target_arch,
        placement::binding(&g.launch, g.placement, id) matches Some(range) && {
            &&& range.base <= q.shared
            &&& q.shared + q.bytes() <= range.base + range.bytes <= 4294967296
        },
{
    hide(tile::request);
    hide(placement::binding);
    let l = &g.launch;
    target(g, a);
    let id = tile::lemma_request(
        &g.op,
        &g.inp,
        l,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        q,
    );
    let range = placement::binding(l, g.placement, id)->Some_0;
    placement::lemma_bound_region(l, g.placement, id, range);
    id
}

// Project the image and lane banks before interpreting any reader address.
proof fn image(g: Projection, a: Fetch, q: Request, c: Cut, plan: Load)
    requires
        c.ready(g, a, q),
        ({
            let p = a.publication;
            let z = c.publish(g, a, q)->Some_0;
            &&& 0 <= plan.warp < z.xs.len() && z.views[plan.warp].len() == 32
            &&& run::steps(&g.launch, g.placement, p.cta, p.choices, run::empty(z), plan.suffix)
                == Some(plan.trace)
        }),
    ensures
        ({
            let u = plan.trace.live;
            let bits = shared_log::bits(u.seen, epoch(a) + 1);
            &&& dispatch::coherent(c.publish(g, a, q)->Some_0)
            &&& u.views.len() == u.xs.len() && u.views[plan.warp].len() == 32
            &&& x4::valid_shared(bits) && keys(q).subset_of(bits.dom())
            &&& q.supported() && q.barrier is Some
        }),
{
    hide(Cut::ready);
    hide(Cut::publish);
    hide(run::steps);
    hide(dispatch::coherent);
    hide(keys);
    hide(record);
    hide(shared_log::bits);
    hide(x4::valid_shared);
    hide(Request::supported);
    lemma_publish(g, a, q, c);
    let p = a.publication;
    let z = c.publish(g, a, q)->Some_0;
    run::views::lemma_reached(
        &g.launch,
        g.placement,
        p.cta,
        p.choices,
        z,
        plan.suffix,
        plan.trace,
        plan.warp,
    );
    reader::visible::lemma_image(g, a, q, c, plan.suffix, plan.trace);
}

// Recompute the instruction, shared rows and their extent from the last four
// selections of the reader. This calculation does not inspect the payload.
proof fn prepare(
    g: Projection,
    a: Fetch,
    q: Request,
    z: Live,
    plan: Load,
    r: address::Registers,
) -> (id: u32)
    requires
        a.request(g) == Some(q),
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16 && 256 <= q.count(),
        address::setup(a.publication.cta, plan, q.shared, r, 15, 16),
        dispatch::coherent(z),
        run::steps(
            &g.launch,
            g.placement,
            a.publication.cta,
            a.publication.choices,
            run::empty(z),
            plan.suffix,
        ) == Some(plan.trace),
    ensures
        providers(plan, q.shared),
        x4::footprint(plan.rows()).subset_of(keys(q)),
        a.publication.cta.contexts[0].target_arch == g.launch.target_arch,
        ({
            let pre = plan.trace.live.xs[plan.warp].group.warp;
            &&& a.publication.cta.lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 {
                    addr_r: plan.addr,
                    dst_r4: plan.dst,
                    trans: false,
                },
            })
            &&& placement::binding(&g.launch, g.placement, id) matches Some(range)
                && x4::valid_rows(range, pre, plan.addr)
        }),
{
    hide(Fetch::request);
    hide(Request::supported);
    hide(placement::binding);
    hide(run::steps);
    hide(dispatch::coherent);
    hide(address::slice);
    hide(x4::valid_rows);
    hide(x4::footprint);
    hide(keys);
    let p = a.publication;
    let l = &g.launch;
    let id = region(g, a, q);
    let range = placement::binding(l, g.placement, id)->Some_0;
    address::history::lemma_slice(l, g.placement, p.cta, p.choices, z, plan, q.shared, r, 15, 16);
    address::lemma_providers(a, q, plan, r);
    footprint::lemma_footprint(plan, q, range);
    id
}

pub open spec fn reader(
    g: Projection,
    a: Fetch,
    q: Request,
    z: Live,
    plan: Load,
    r: address::Registers,
) -> bool {
    &&& address::setup(a.publication.cta, plan, q.shared, r, 15, 16)
    &&& ({
        let p = a.publication;
        let h = plan.warp;
        let u = plan.trace.live;
        let x = u.xs[h];
        let k = x.visits.len();
        &&& 0 <= h < z.xs.len() && z.views[h].len() == 32
        &&& run::steps(&g.launch, g.placement, p.cta, p.choices, run::empty(z), plan.suffix)
            == Some(plan.trace)
        &&& init_log::reserved(u.seen, g.initial.address)
        &&& barrier::eligible(p.cta, u.xs, h) && k == epoch(a) + 1
        &&& barrier::at_work(p.cta, h, x)
        &&& x4::destinations(x.group.warp, plan.dst)
        &&& shared_log::clear(u.seen, k, x4::footprint(plan.rows()), Set::empty())
    })
}

proof fn extend(
    g: Projection,
    a: Fetch,
    q: Request,
    c: Cut,
    z: Live,
    plan: Load,
    r: address::Registers,
) -> (load: Load)
    requires
        256 <= q.count(),
        c.ready(g, a, q),
        c.publish(g, a, q) == Some(z),
        reader(g, a, q, z, plan, r),
    ensures
        providers(load, q.shared),
        load.suffix == plan.suffix && load.trace == plan.trace && load.warp == plan.warp,
        load.addr == plan.addr && load.dst == plan.dst,
        load.issued(g, a, z),
        ({
            let p = a.publication;
            &&& run::steps(
                &g.launch,
                g.placement,
                p.cta,
                p.choices,
                run::empty(z),
                plan.suffix.push(plan.warp),
            ) == Some(run::record(p.cta, plan.trace, plan.warp, load.next))
        }),
{
    hide(Fetch::request);
    hide(Cut::ready);
    hide(Cut::publish);
    hide(dispatch::coherent);
    hide(dispatch::apply);
    hide(run::steps);
    hide(run::record);
    hide(Load::issued);
    hide(barrier::at_work);
    hide(address::setup);
    hide(shared_log::bits);
    hide(shared_log::clear);
    hide(x4::valid_rows);
    hide(x4::valid_shared);
    hide(x4::destinations);
    hide(barrier::eligible);
    hide(init_log::reserved);
    let l = &g.launch;
    let h = plan.warp;
    let s = plan.suffix;
    let t = plan.trace;
    assert(a.request(g) == Some(q) && q.dtype == Storage::Bf16) by {
        reveal(Cut::ready);
    }
    image(g, a, q, c, plan);
    let id = prepare(g, a, q, z, plan, r);
    let range = placement::binding(l, g.placement, id)->Some_0;
    let bits = shared_log::bits(t.live.seen, epoch(a) + 1);
    assert(x4::footprint(plan.rows()).subset_of(bits.dom()));
    let load = progress::lemma_issue(g, a, z, s, t, h, plan.addr, plan.dst, id, range);
    load
}

/// The caller identifies the reached suffix, an eligible reader and its
/// live address setup. The suffix may interleave other warps. Reservation
/// and generation-local conflicts are checked on its pre-issue log.
pub proof fn lemma_load(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    plan: Load,
    r: address::Registers,
) -> (load: Load)
    requires
        evidence(g, a, q, w, lane, bytes),
        256 <= q.count(),
        reader(g, a, q, bytes.inserted(g, a, q, w), plan, r),
    ensures
        published(g, a, q, w, lane, bytes),
        load.suffix == plan.suffix && load.trace == plan.trace && load.warp == plan.warp,
        load.addr == plan.addr && load.dst == plan.dst,
        load.issued(g, a, bytes.inserted(g, a, q, w)),
        load.apart(g.initial.address),
        ({
            let p = a.publication;
            let z = bytes.inserted(g, a, q, w);
            &&& run::steps(
                &g.launch,
                g.placement,
                p.cta,
                p.choices,
                run::empty(z),
                plan.suffix.push(plan.warp),
            ) == Some(run::record(p.cta, plan.trace, plan.warp, load.next))
        }),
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
    hide(Fetch::request);
    hide(Cut::ready);
    hide(Cut::publish);
    hide(Cut::observed);
    hide(Cut::delivered);
    hide(vacant);
    hide(reuse::linked);
    hide(Load::apart);
    hide(reader);
    hide(run::steps);
    hide(run::record);
    hide(Load::issued);
    hide(providers);
    hide(received);
    lemma_bind(g, a, q, w, lane, bytes);
    let c = bytes.cut(g, w, lane);
    let z = bytes.inserted(g, a, q, w);
    let load = extend(g, a, q, c, z, plan, r);
    lemma_panel(g, a, q, w, lane, bytes, load);
    load
}

} // verus!
