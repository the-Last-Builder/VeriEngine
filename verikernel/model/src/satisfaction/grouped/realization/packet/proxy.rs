//! A reached proxy fence advances one warp. This does not establish visibility.
use super::super::dispatch;
use super::*;
use crate::satisfaction::{self, grouped};
use crate::warp::rounds::words;

verus! {

pub proof fn lemma_proxy(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    pc: nat,
)
    requires
        fixed(b),
        eligible(b, z.xs, g),
        dispatch::coherent(z),
        z.views.len() == z.xs.len(),
        z.views[g].len() == 32,
        placement::admissible(l, p),
        b.contexts[0].target_arch == l.target_arch,
        rounds::full(z.xs[g].group.warp),
        forall|a: int|
            0 <= a < 32 ==> {
                let s = #[trigger] z.xs[g].group.warp.threads[a];
                &&& s.pc == pc
                &&& spec_state_well_formed(s)
            },
        pc < b.lines.len(),
        b.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta }),
    ensures
        fetched(b, z.xs[g]) == KernelInst::FenceProxyAsyncSharedCta,
        warpgroup::width(b, z.xs, g) == 1,
        service(l, p, b, q, z, g) == Some(control(b, z, g)),
        dispatch::apply(l, p, b, q, z, g) == Some(control(b, z, g)),
        ({
            let u = control(b, z, g);
            let x = z.xs[g];
            let y = u.xs[g];
            &&& eligible(b, u.xs, g) && dispatch::coherent(u)
            &&& u.seen == z.seen && u.views == z.views && u.xs.len() == z.xs.len()
            &&& y.visits == x.visits && y.group.round == x.group.round + 1
            &&& rounds::full(y.group.warp)
            &&& y.group.warp.ideals == x.group.warp.ideals && y.group.warp.traces
                == x.group.warp.traces
            &&& forall|a: int|
                0 <= a < 32 ==> {
                    let t = #[trigger] y.group.warp.threads[a];
                    &&& t == spec_with_pc(x.group.warp.threads[a], pc + 1)
                    &&& t.pc == pc + 1 && spec_state_well_formed(t)
                }
            &&& forall|h: int| 0 <= h < z.xs.len() && h != g ==> #[trigger] u.xs[h] == z.xs[h]
        }),
{
    hide(fixed);
    hide(placement::admissible);
    hide(dispatch::coherent);
    hide(dispatch::member);
    hide(service);
    hide(super::super::service);
    hide(crate::satisfaction::work_instruction);
    hide(spec_opt_seq_bounded);
    hide(spec_mem_well_formed);
    let x = z.xs[g];
    assert(x.group.warp.threads[0].pc == pc);
    assert(crate::warp::warp_ready(b.lines, x.group.warp.threads));
    assert(at_work(b, g, x));
    assert(!warpgroup::together(b, g, x));
    lemma_control(l, p, b, q, z, g);
    let u = control(b, z, g);
    dispatch::lemma_frame(l, p, b, q, z, g, u);
    assert forall|k: int| 0 <= k < x.visits.len() implies #[trigger] released(
        b,
        u.xs,
        k,
        x.visits[k],
    ) by {
        assert(released(b, z.xs, k, x.visits[k]));
        assert forall|h: int| 0 <= h < u.xs.len() implies {
            let v = (#[trigger] u.xs[h]).visits;
            &&& k < v.len() && v[k] == x.visits[k]
        } by {
            assert(u.xs[h].visits == z.xs[h].visits);
        }
    }
}

/// No target feature or additional warp is needed, even at the last line.
proof fn single_warp(l: &CoreLaunch, p: Placement, c: ThreadContext, q: Requests)
    requires
        placement::admissible(l, p),
{
    hide(placement::admissible);
    hide(service);
    hide(control);
    hide(separated);
    let b = Cta {
        lines: seq![FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta }],
        contexts: Seq::new(
            32,
            |a: int|
                ThreadContext {
                    target_arch: l.target_arch,
                    coords: ThreadCoords {
                        tid_x: a as u32,
                        lane_id: a as u32,
                        ..satisfaction::single_thread_coords()
                    },
                    ..c
                },
        ),
        init: spec_initial_state_for_counts(0, 0, 0, 0, 0, Map::empty()),
        warps: 1,
        work: |_: int, _: Local| None,
    };
    let z = Live { xs: seq![start(b.init)], views: seq![words::start()], seen: Map::empty() };
    let m = grouped::members(b.contexts, 0);
    assert forall|a: int| 0 <= a < 32 implies {
        &&& (#[trigger] m[a]).coords.tid_x == a
        &&& m[a].coords.lane_id == a
    } by {
        assert(m[a] == b.contexts[a]);
    }
    assert(rounds::participants(m));
    assert(fixed(b));
    reveal(separated);
    lemma_proxy(l, p, b, q, z, 0, 0);
    assert(service(l, p, b, q, z, 0) is Some);
}

} // verus!
