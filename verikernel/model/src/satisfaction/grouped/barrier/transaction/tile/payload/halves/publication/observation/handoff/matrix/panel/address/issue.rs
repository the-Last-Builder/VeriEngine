//! Construct the four reader selections at a live dispatch cursor. The
//! matrix load itself still needs the publication and conflict proofs.
use super::*;
use crate::launch::CoreLaunch;
use crate::satisfaction::grouped::barrier::warpgroup;
use crate::warp::rounds::words;

verus! {

/// An arithmetic definition forgets both packed halves, even if the new
/// bits equal the old bits. No other packed provenance is consumed.
pub open spec fn erase(v: Seq<words::Packed>, d: Reg32) -> Seq<words::Packed> {
    Seq::new(32, |k: int| v[k].remove((d.id, 0)).remove((d.id, 1)))
}

proof fn select(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    z: Live,
    h: int,
    d: Reg32,
    value: spec_fn(int) -> int,
    y: barrier::Local,
) -> (u: Live)
    requires
        dispatch::coherent(z),
        barrier::eligible(b, z.xs, h),
        z.views[h].len() == 32,
        y == barrier::step(b, h, z.xs[h]),
        committed(b, h, z.xs[h], y),
        warp::warp_ready(b.lines, z.xs[h].group.warp.threads),
        forall|k: int|
            0 <= k < 32 ==> {
                let s = #[trigger] z.xs[h].group.warp.threads[k];
                round::writes(b.lines[s.pc as int], s, d, value(k))
            },
    ensures
        dispatch::apply(l, p, b, q, z, h) == Some(u),
        warpgroup::width(b, z.xs, h) == 1,
        dispatch::coherent(u),
        barrier::eligible(b, u.xs, h),
        u.xs == z.xs.update(h, y),
        u.seen == z.seen,
        u.views == z.views.update(h, erase(z.views[h], d)),
{
    hide(barrier::fixed);
    hide(barrier::step);
    hide(rounds::ordinary);
    hide(realization::response);
    hide(grouped::publication::footprint_at);
    hide(dispatch::apply);
    hide(dispatch::member);
    hide(grouped::publication::separated);
    hide(spec_eval_and_b32);
    hide(spec_eval_mad_lo_u32);
    hide(spec_eval_add_u32);
    let x = z.xs[h];
    let w = x.group.warp;
    let v = z.views[h];
    assert(round::writes(b.lines[w.threads[0].pc as int], w.threads[0], d, value(0)));
    assert(!barrier::at_work(b, h, x));
    assert(words::advance(b.lines, w, v) =~= erase(v, d)) by {
        assert forall|k: int| 0 <= k < 32 implies #[trigger] words::advance(b.lines, w, v)[k]
            == erase(v, d)[k] by {
            let s = w.threads[k];
            assert(round::writes(b.lines[s.pc as int], s, d, value(k)));
        }
    }
    let u = Live { xs: z.xs.update(h, y), views: z.views.update(h, erase(v, d)), ..z };
    dispatch::lemma_ordinary(l, p, b, q, z, h, u);
    dispatch::lemma_frame(l, p, b, q, z, h, u);
    assert forall|k: int| 0 <= k < y.visits.len() implies #[trigger] barrier::released(
        b,
        u.xs,
        k,
        y.visits[k],
    ) by {
        assert(barrier::released(b, z.xs, k, x.visits[k]));
        assert forall|j: int| 0 <= j < u.xs.len() implies {
            let visits = (#[trigger] u.xs[j]).visits;
            &&& k < visits.len() && visits[k] == y.visits[k]
        } by {
            assert(u.xs[j].visits == z.xs[j].visits);
        }
    }
    u
}

proof fn push(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    c: run::Trace,
    s: Seq<int>,
    t: run::Trace,
    h: int,
    d: Reg32,
    value: spec_fn(int) -> int,
) -> (u: run::Trace)
    requires
        run::steps(l, p, b, q, c, s) == Some(t),
        t.paths.len() == t.live.xs.len(),
        dispatch::coherent(t.live),
        barrier::eligible(b, t.live.xs, h),
        t.live.views[h].len() == 32,
        rounds::participants(grouped::members(b.contexts, h)),
        ({
            let w = t.live.xs[h].group.warp;
            &&& rounds::full(w) && warp::warp_ready(b.lines, w.threads)
            &&& w.threads[0].pc + 1 < b.lines.len()
            &&& forall|k: int|
                0 <= k < 32 ==> {
                    let a = #[trigger] w.threads[k];
                    &&& d.id < a.r.len()
                    &&& round::writes(b.lines[a.pc as int], a, d, value(k))
                }
        }),
    ensures
        run::steps(l, p, b, q, c, s.push(h)) == Some(u),
        dispatch::coherent(u.live),
        barrier::eligible(b, u.live.xs, h),
        ({
            let x = t.live.xs[h];
            let y = u.live.xs[h];
            &&& u.paths == t.paths.update(h, t.paths[h].push(x))
            &&& u.live.xs == t.live.xs.update(h, y)
            &&& u.live.views == t.live.views.update(h, erase(t.live.views[h], d))
            &&& u.live.seen == t.live.seen
            &&& y == barrier::step(b, h, x) && committed(b, h, x, y)
            &&& rounds::full(y.group.warp) && warp::warp_ready(b.lines, y.group.warp.threads)
            &&& forall|k: int|
                0 <= k < 32 ==> {
                    let a = x.group.warp.threads[k];
                    let e = #[trigger] y.group.warp.threads[k];
                    &&& e == spec_with_pc(spec_set_r(a, d.id, value(k)), a.pc + 1)
                    &&& spec_current_r(e, d) == Ok(value(k))
                }
        }),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(barrier::released);
    hide(barrier::step);
    hide(committed);
    hide(round::writes);
    hide(warpgroup::width);
    hide(erase);
    let x = t.live.xs[h];
    let y = barrier::step(b, h, x);
    round::lemma_write(b, h, x, y, d, value);
    let live = select(l, p, b, q, t.live, h, d, value, y);
    let u = run::record(b, t, h, live);
    assert(u.paths =~= t.paths.update(h, t.paths[h].push(x)));
    assert(s.push(h).drop_last() =~= s);
    u
}

/// With `c = run::empty(z)` this produces the whole suffix. For a cursor
/// reached by a prior schedule, `run::lemma_join` prefixes that schedule to
/// `plan.suffix`; setup depends only on the last four logged locals.
pub proof fn lemma_setup(
    l: &CoreLaunch,
    p: placement::Placement,
    b: barrier::Cta,
    q: realization::Requests,
    c: run::Trace,
    h: int,
    d: Reg32,
    dst: [Reg32; 4],
    base: int,
    r: Registers,
) -> (plan: Load)
    requires
        c.paths.len() == c.live.xs.len(),
        dispatch::coherent(c.live),
        barrier::eligible(b, c.live.xs, h),
        c.live.views[h].len() == 32,
        entry(b, h, c.live.xs[h], d, dst, base, r, 15, 16),
    ensures
        plan.warp == h && plan.addr == d && plan.dst == dst,
        plan.suffix == seq![h, h, h, h],
        run::steps(l, p, b, q, c, plan.suffix) == Some(plan.trace),
        setup(b, plan, base, r, 15, 16),
        slice(b, plan, base, r, 15, 16),
        executed(b, plan),
        providers(plan, base),
        ({
            let z = c.live;
            let x = z.xs[h];
            let t = plan.trace;
            let u = t.live;
            let y = u.xs[h];
            &&& before(plan, 4) == x
            &&& t.paths == c.paths.update(
                h,
                c.paths[h] + seq![x, before(plan, 3), before(plan, 2), before(plan, 1)],
            )
            &&& dispatch::coherent(u) && barrier::eligible(b, u.xs, h)
            &&& u.xs == z.xs.update(h, y) && u.seen == z.seen
            &&& u.views == z.views.update(h, erase(erase(z.views[h], d), r.half))
            &&& y.visits == x.visits && y.group.round == x.group.round + 4
                && y.group.status is Ready
            &&& barrier::at_work(b, h, y)
            &&& y.group.warp.threads[0].pc == x.group.warp.threads[0].pc + 4
            &&& b.lines[y.group.warp.threads[0].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { addr_r: d, dst_r4: dst, trans: false },
            })
            &&& x4::destinations(x.group.warp, dst) ==> x4::destinations(y.group.warp, dst)
        }),
{
    hide(run::steps);
    hide(dispatch::coherent);
    hide(barrier::fixed);
    hide(barrier::released);
    hide(barrier::step);
    hide(rounds::ordinary);
    hide(spec_state_well_formed);
    hide(spec_and_b32);
    hide(spec_wrap32);
    let z = c.live;
    let x = z.xs[h];
    assert(z.views.len() == z.xs.len()) by {
        reveal(dispatch::coherent);
    }
    let s = Seq::<int>::empty();
    assert(run::steps(l, p, b, q, c, s) == Some(c)) by {
        reveal(run::steps);
    }
    let row = |k: int| spec_and_b32(k, 15);
    let addr = |k: int| spec_wrap32(base + 32 * row(k));
    let half = |k: int| spec_and_b32(k, 16);
    let sum = |k: int| spec_wrap32(addr(k) + half(k));
    let a = push(l, p, b, q, c, s, c, h, d, row);
    let m = push(l, p, b, q, c, s.push(h), a, h, d, addr);
    let f = push(l, p, b, q, c, s.push(h).push(h), m, h, r.half, half);
    let t = push(l, p, b, q, c, s.push(h).push(h).push(h), f, h, d, sum);
    let u = t.live;
    let y = u.xs[h];
    let plan = Load { suffix: seq![h, h, h, h], trace: t, warp: h, next: u, addr: d, dst };
    assert(plan.suffix =~= s.push(h).push(h).push(h).push(h));
    assert(t.paths[h] =~= c.paths[h] + seq![x, a.live.xs[h], m.live.xs[h], f.live.xs[h]]);
    assert(t.paths =~= c.paths.update(h, t.paths[h]));
    assert(u.xs =~= z.xs.update(h, y));
    assert forall|n: int| 1 <= n <= 4 implies #[trigger] barrier::step(b, h, before(plan, n))
        == before(plan, n - 1) by {
        assert(n == 1 || n == 2 || n == 3 || n == 4);
    }
    let v = erase(erase(z.views[h], d), r.half);
    assert(u.views[h] =~= v) by {
        assert forall|k: int| 0 <= k < 32 implies #[trigger] u.views[h][k] == v[k] by {
            assert(u.views[h][k] =~= v[k]);
        }
    }
    assert(u.views =~= z.views.update(h, v));
    assert forall|k: int| 0 <= k < 32 implies #[trigger] spec_current_r(y.group.warp.threads[k], d)
        == Ok(start(base, k)) by {
        masks(k);
        reveal(spec_wrap32);
        assert(addr(k) == base + 32 * (k % 16));
        assert(spec_wrap32(start(base, k)) == start(base, k));
    }
    plan
}

} // verus!
