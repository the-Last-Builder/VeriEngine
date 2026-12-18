//! Concrete reached fetches with no work callback supplying a value.
use super::*;
use crate::launch::TargetArch;
use crate::satisfaction::{self, grouped};
use crate::warp::rounds::words;

verus! {

spec fn example(c: ThreadContext, n: nat, op: KernelInst) -> Cta {
    Cta {
        lines: seq![
            FlatPtxLine::Inst { inst: op },
            FlatPtxLine::Inst { inst: KernelInst::WgmmaFence },
        ],
        contexts: Seq::new(
            32 * n,
            |t: int|
                ThreadContext {
                    target_arch: TargetArch::Sm90a,
                    coords: ThreadCoords {
                        tid_x: t as u32,
                        lane_id: (t % 32) as u32,
                        ..satisfaction::single_thread_coords()
                    },
                    ..c
                },
        ),
        init: spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty()),
        warps: n,
        work: |_: int, _: Local| None,
    }
}

spec fn start_live(b: Cta) -> Live {
    Live {
        xs: Seq::new(b.warps, |_: int| start(b.init)),
        views: Seq::new(b.warps, |_: int| words::start()),
        seen: Map::empty(),
    }
}

proof fn geometry(c: ThreadContext, n: nat, op: KernelInst)
    requires
        1 <= n <= 8,
        warpgroup::collective(op) || op is FenceProxyAsyncSharedCta,
    ensures
        ({
            let b = example(c, n, op);
            let z = start_live(b);
            &&& fixed(b)
            &&& forall|g: int|
                0 <= g < n ==> {
                    let x = #[trigger] z.xs[g];
                    &&& eligible(b, z.xs, g) && handles(b, g, x) && fetched(b, x) == op
                    &&& warpgroup::together(b, g, x) == warpgroup::collective(op)
                }
        }),
{
    let b = example(c, n, op);
    assert forall|g: int| 0 <= g < n implies rounds::participants(
        #[trigger] grouped::members(b.contexts, g),
    ) by {
        let m = grouped::members(b.contexts, g);
        assert forall|a: int| 0 <= a < 32 implies {
            &&& (#[trigger] m[a]).coords.tid_x == 32 * g + a
            &&& m[a].coords.lane_id == a
        } by {
            assert(m[a] == b.contexts[32 * g + a]);
        }
    }
    assert(fixed(b));
    assert(crate::warp::warp_ready(b.lines, start(b.init).group.warp.threads));
}

proof fn membership(l: &CoreLaunch, p: Placement, c: ThreadContext, q: Requests)
    requires
        placement::admissible(l, p),
        l.target_arch == TargetArch::Sm90a,
{
    hide(placement::admissible);
    hide(at_work);
    hide(handles);
    hide(fixed);
    hide(warpgroup::together);
    hide(issue::response);
    hide(operands::addressable);
    hide(advance);
    hide(clear);
    hide(control);
    let op = KernelInst::WgmmaCommitGroup;
    geometry(c, 3, op);
    let short = example(c, 3, op);
    let a = start_live(short);
    assert(warpgroup::together(short, 0, a.xs[0]));
    assert(!warpgroup::ready(short, a.xs, 0));
    assert(service(l, p, short, q, a, 0) is None);
    geometry(c, 8, op);
    let b = example(c, 8, op);
    let z = start_live(b);
    assert(warpgroup::ready(b, z.xs, 0));
    lemma_control(l, p, b, q, z, 0);
    assert(service(l, p, b, q, z, 0) is Some);
    assert(warpgroup::together(b, 1, z.xs[1]));
    assert(!warpgroup::ready(b, z.xs, 1));
    assert(service(l, p, b, q, z, 1) is None);
    let other = start(spec_with_pc(b.init, 1));
    let wrong = Live { xs: z.xs.update(3, other), ..z };
    assert(warpgroup::site(wrong.xs[3]) != warpgroup::site(wrong.xs[0]));
    assert(!warpgroup::ready(b, wrong.xs, 0));
    assert(service(l, p, b, q, wrong, 0) is None);
}

proof fn waits(l: &CoreLaunch, p: Placement, c: ThreadContext, q: Requests)
    requires
        placement::admissible(l, p),
        l.target_arch == TargetArch::Sm90a,
{
    hide(placement::admissible);
    hide(at_work);
    hide(handles);
    hide(fixed);
    hide(warpgroup::together);
    hide(issue::response);
    hide(advance);
    hide(control);
    let op = KernelInst::WgmmaWaitGroup { max_pending: 8 };
    geometry(c, 4, op);
    let b = example(c, 4, op);
    let z = start_live(b);
    assert(warpgroup::ready(b, z.xs, 0) && handles(b, 0, z.xs[0]));
    assert(bound(l, p, b, z, 0));
    assert(service(l, p, b, q, z, 0) is None);
    let good = KernelInst::WgmmaWaitGroup { max_pending: 7 };
    geometry(c, 4, good);
    let d = example(c, 4, good);
    let y = start_live(d);
    assert(warpgroup::ready(d, y.xs, 0));
    lemma_control(l, p, d, q, y, 0);
    frame::lemma_frame(l, p, d, q, y, 0, control(d, y, 0), 3, 31);
    assert(control(d, y, 0).xs[3].group.warp.threads[31].pc == 1);
}

proof fn proxy(l: &CoreLaunch, p: Placement, c: ThreadContext, q: Requests)
    requires
        placement::admissible(l, p),
        l.target_arch == TargetArch::Sm90a,
{
    hide(placement::admissible);
    hide(at_work);
    hide(handles);
    hide(fixed);
    hide(warpgroup::together);
    hide(service);
    hide(control);
    let op = KernelInst::FenceProxyAsyncSharedCta;
    geometry(c, 3, op);
    let b = example(c, 3, op);
    let z = start_live(b);
    assert(warpgroup::ready(b, z.xs, 1));
    lemma_control(l, p, b, q, z, 1);
    let u = control(b, z, 1);
    frame::lemma_frame(l, p, b, q, z, 1, u, 1, 0);
    frame::lemma_frame(l, p, b, q, z, 1, u, 2, 0);
    assert(u.xs[1].group.round == 1 && u.xs[2] == z.xs[2]);
}

/// An equal-bit overwrite of an actual operand in the current generation
/// leaves the older image and legal descriptor response unchanged. That
/// stale success cannot authorize either this read or a duplicate issue.
proof fn stale(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    a: int,
    j: Issue,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
        retirement::issue(fetched(b, z.xs[g])),
        u.seen[(g, z.xs[g].group.round)].reads.contains(a),
        separated(z.seen),
        !z.seen.dom().contains(j) && j != (g, z.xs[g].group.round),
        clear(z.seen, z.xs[g].visits.len(), Set::empty(), Set::empty().insert(a)),
{
    hide(warpgroup::ready);
    hide(handles);
    hide(bound);
    hide(operands::writes);
    hide(operands::addressable);
    hide(operands::footprint);
    hide(issue::defined);
    hide(issue::post);
    hide(issue::response);
    hide(advance);
    hide(banks::row);
    hide(bits);
    hide(ideals);
    hide(separated);
    let i = frame::lemma_read(l, p, b, q, z, g, u, a);
    frame::lemma_event(l, p, b, q, z, g, u);
    let op = fetched(b, z.xs[g]);
    let k = z.xs[g].visits.len();
    let old = z.seen[i].writes[a];
    let e = Access { generation: k, reads: Set::empty(), writes: Map::empty().insert(a, old) };
    assert(e.writes.dom() =~= Set::empty().insert(a));
    lemma_add(z.seen, j, e);
    let r = Live { seen: z.seen.insert(j, e), ..z };
    lemma_images(z.seen, r.seen, k);
    assert(image(r, g) == image(z, g));
    assert(banks::request(r, g, op, q) =~= banks::request(z, g, op, q));
    assert(issue::response(l, p, image(r, g), op, banks::request(r, g, op, q)) is Some);
    let reads = access(l, p, r, g, op).reads;
    assert(reads.contains(a) && r.seen[j].writes.dom().contains(a));
    assert(!compatible(reads, Set::empty(), r.seen[j]));
    assert(!clear(r.seen, k, reads, Set::empty()));
    assert(service(l, p, b, q, r, g) is None);
    assert(service(l, p, b, q, Live { seen: u.seen, ..z }, g) is None);
}

} // verus!
