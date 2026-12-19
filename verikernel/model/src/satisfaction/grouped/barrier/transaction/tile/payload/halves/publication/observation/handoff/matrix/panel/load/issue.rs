//! Execute one permutation of the common barrier, then select one warp
//! for four address instructions and a non-transposed x4 load.
use super::*;
use run::rendezvous;

pub mod arrival;

verus! {

/// The old log is bounded by continuity through the positive vote. The
/// insertion reserves the mbarrier and contributes only an old-epoch write.
proof fn lemma_log(g: Projection, a: Fetch, q: Request, w: wait::Cut, lane: int, bytes: ByteHistory)
    requires
        evidence(g, a, q, w, lane, bytes),
        256 <= q.count(),
    ensures
        0 <= q.shared && q.shared + 512 <= 4294967296,
        ({
            let z = bytes.inserted(g, a, q, w);
            &&& init_log::reserved(z.seen, g.initial.address)
            &&& forall|i: Issue|
                z.seen.dom().contains(i) ==> (#[trigger] z.seen[i]).generation <= epoch(a)
        }),
{
    hide(Cut::ready);
    hide(Cut::observed);
    hide(Cut::delivered);
    hide(reuse::linked);
    hide(Request::supported);
    hide(Request::count);
    hide(record);
    hide(after);
    hide(keys);
    hide(dispatch::coherent);
    hide(init_log::reserved);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::clear);
    lemma_bind(g, a, q, w, lane, bytes);
    let c = bytes.cut(g, w, lane);
    let z = bytes.inserted(g, a, q, w);
    lemma_publish(g, a, q, c);
    assert forall|i: Issue| z.seen.dom().contains(i) implies (#[trigger] z.seen[i]).generation
        <= epoch(a) by {
        if i != key(a) {
            assert(c.live.seen.dom().contains(i));
            assert(z.seen[i] == c.live.seen[i]);
        }
    }
}

/// Only the pre-barrier words and capacities are supplied. Derive the
/// uniform, well-formed fallthrough fetch from this particular arrival.
proof fn lemma_entry(
    b: barrier::Cta,
    h: int,
    x: barrier::Local,
    y: barrier::Local,
    k: nat,
    pc: nat,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: address::Registers,
)
    requires
        0 <= h < b.warps,
        rounds::participants(grouped::members(b.contexts, h)),
        rendezvous::advanced(x, y, k, pc),
        0 <= base && base + 512 <= 4294967296,
        address::operands(b, x.group.warp, pc + 1, d, dst, base, r, 15, 16),
        x4::destinations(x.group.warp, dst),
    ensures
        address::entry(b, h, y, d, dst, base, r, 15, 16),
        x4::destinations(y.group.warp, dst),
        y.visits.len() == k + 1,
{
    hide(rounds::participants);
    hide(spec_state_well_formed);
    assert forall|i: int| 0 <= i < 32 implies (#[trigger] y.group.warp.threads[i]).r
        == x.group.warp.threads[i].r by {
        assert(y.group.warp.threads[i] == spec_with_pc(x.group.warp.threads[i], pc + 1));
    }
}

/// Register and instruction requirements at the common BarSync, before
/// any warp has arrived. This does not test a successor or a dispatch log.
pub open spec fn inputs(
    b: barrier::Cta,
    z: Live,
    pc: nat,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: address::Registers,
) -> bool {
    let x = z.xs[h];
    &&& 0 <= h < b.warps
    &&& address::operands(b, x.group.warp, pc + 1, d, dst, base, r, 15, 16)
    &&& x4::destinations(x.group.warp, dst)
}

/// Project just the selected reader from the all-warp release. Its path
/// and live state are from the same dispatch run used for the setup.
proof fn lemma_cursor(
    g: Projection,
    a: Fetch,
    z: Live,
    pc: nat,
    order: Seq<int>,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: address::Registers,
) -> (t: run::Trace)
    requires
        rendezvous::poised(a.publication.cta, z, epoch(a), pc),
        rendezvous::permutation(a.publication.cta.warps, order),
        inputs(a.publication.cta, z, pc, h, d, dst, base, r),
        0 <= base && base + 512 <= 4294967296,
    ensures
        ({
            let p = a.publication;
            let x = t.live.xs[h];
            &&& run::steps(&g.launch, g.placement, p.cta, p.choices, run::empty(z), order) == Some(
                t,
            )
            &&& 0 <= h < z.xs.len() && z.views[h].len() == 32
            &&& t.paths.len() == t.live.xs.len() && dispatch::coherent(t.live)
            &&& t.live.views == z.views && t.live.seen == z.seen
            &&& barrier::eligible(p.cta, t.live.xs, h) && x.visits.len() == epoch(a) + 1
            &&& address::entry(p.cta, h, x, d, dst, base, r, 15, 16)
            &&& x4::destinations(x.group.warp, dst)
        }),
{
    hide(run::steps);
    hide(rendezvous::permutation);
    hide(rendezvous::advanced);
    hide(barrier::fixed);
    hide(barrier::step);
    hide(barrier::eligible);
    hide(barrier::released);
    hide(barrier::at_barrier);
    hide(dispatch::coherent);
    hide(rounds::participants);
    hide(address::operands);
    hide(address::entry);
    hide(x4::destinations);
    let p = a.publication;
    let b = p.cta;
    let t = rendezvous::lemma_rendezvous(
        &g.launch,
        g.placement,
        b,
        p.choices,
        z,
        epoch(a),
        pc,
        order,
    );
    assert(rounds::participants(grouped::members(b.contexts, h))) by {
        reveal(barrier::at_barrier);
        assert(barrier::at_barrier(b.lines, grouped::members(b.contexts, h), z.xs[h].group.warp));
    }
    lemma_entry(b, h, z.xs[h], t.live.xs[h], epoch(a), pc, d, dst, base, r);
    t
}

proof fn lemma_plan(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    pc: nat,
    order: Seq<int>,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
) -> (plan: Load)
    requires
        evidence(g, a, q, w, lane, bytes),
        256 <= q.count(),
        rendezvous::permutation(a.publication.cta.warps, order),
        ({
            let z = bytes.inserted(g, a, q, w);
            &&& rendezvous::poised(a.publication.cta, z, epoch(a), pc)
            &&& inputs(a.publication.cta, z, pc, h, d, dst, q.shared, r)
        }),
    ensures
        plan.suffix == order + seq![h, h, h, h],
        plan.warp == h && plan.addr == d && plan.dst == dst,
        plan.trace.live.seen == bytes.inserted(g, a, q, w).seen,
        providers(plan, q.shared),
        reader(g, a, q, bytes.inserted(g, a, q, w), plan, r),
{
    hide(ByteHistory::inserted);
    hide(Request::count);
    hide(run::steps);
    hide(rendezvous::permutation);
    hide(rendezvous::poised);
    hide(inputs);
    hide(barrier::eligible);
    hide(barrier::at_work);
    hide(dispatch::coherent);
    hide(address::entry);
    hide(address::slice);
    hide(address::executed);
    hide(address::issue::erase);
    hide(init_log::reserved);
    hide(shared_log::compatible);
    hide(x4::destinations);
    hide(x4::footprint);
    hide(spec_current_r);
    let z = bytes.inserted(g, a, q, w);
    let p = a.publication;
    let b = p.cta;
    let l = &g.launch;
    lemma_log(g, a, q, w, lane, bytes);
    let t = lemma_cursor(g, a, z, pc, order, h, d, dst, q.shared, r);
    let s = address::issue::lemma_setup(l, g.placement, b, p.choices, t, h, d, dst, q.shared, r);
    run::lemma_join(l, g.placement, b, p.choices, run::empty(z), order, s.suffix);
    let plan = Load { suffix: order + s.suffix, ..s };
    assert(shared_log::clear(z.seen, epoch(a) + 1, x4::footprint(plan.rows()), Set::empty()));
    plan
}

/// A reached physical suffix and its logical panel. Keep the correspondence
/// attached to this exact trace when composing with other service steps.
pub open spec fn observed(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    order: Seq<int>,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    load: Load,
) -> bool {
    let p = a.publication;
    let z = bytes.inserted(g, a, q, w);
    &&& published(g, a, q, w, lane, bytes)
    &&& load.suffix == order + seq![h, h, h, h]
    &&& load.warp == h && load.addr == d && load.dst == dst
    &&& providers(load, q.shared) && load.apart(g.initial.address)
    &&& load.trace.live.seen == z.seen && load.issued(g, a, z)
    &&& run::steps(&g.launch, g.placement, p.cta, p.choices, run::empty(z), load.suffix.push(h))
        == Some(run::record(p.cta, load.trace, h, load.next))
    &&& forall|row: int, col: int|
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
        )
}

/// For any reader and any barrier arrival permutation (including a single
/// warp), issue the first 16 by 16 BF16 panel from the inserted publication.
/// No other service is interleaved with this reader after release.
pub proof fn lemma_issue(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    pc: nat,
    order: Seq<int>,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    r: address::Registers,
) -> (load: Load)
    requires
        evidence(g, a, q, w, lane, bytes),
        256 <= q.count(),
        rendezvous::permutation(a.publication.cta.warps, order),
        ({
            let z = bytes.inserted(g, a, q, w);
            &&& rendezvous::poised(a.publication.cta, z, epoch(a), pc)
            &&& inputs(a.publication.cta, z, pc, h, d, dst, q.shared, r)
        }),
    ensures
        observed(g, a, q, w, lane, bytes, order, h, d, dst, load),
{
    hide(ByteHistory::inserted);
    hide(Request::count);
    hide(rendezvous::permutation);
    hide(rendezvous::poised);
    hide(inputs);
    hide(published);
    hide(reader);
    hide(run::steps);
    hide(run::record);
    hide(Load::issued);
    hide(Load::apart);
    hide(spec_current_r);
    hide(received);
    let plan = lemma_plan(g, a, q, w, lane, bytes, pc, order, h, d, dst, r);
    lemma_load(g, a, q, w, lane, bytes, plan, r)
}

} // verus!
