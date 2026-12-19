//! Extend a reached suffix by one selected x4 load. Initialization concerns
//! the visible image, not the identity or generation of its producers.
use super::*;
use crate::warp::rounds;

verus! {

/// No old destination halves are needed. The live packed bank supplies one
/// view per lane; the released log supplies both halves of each new word.
pub proof fn lemma_issue(
    g: Projection,
    a: Fetch,
    z: Live,
    suffix: Seq<int>,
    trace: run::Trace,
    warp: int,
    addr: Reg32,
    dst: [Reg32; 4],
    id: u32,
    range: SharedRange,
) -> (load: Load)
    requires
        ({
            let p = a.publication;
            let b = p.cta;
            let u = trace.live;
            let x = u.xs[warp];
            let pre = x.group.warp;
            let k = x.visits.len();
            let bits = shared_log::bits(u.seen, k);
            let reads = x4::footprint(x4::rows(pre, addr));
            &&& run::steps(&g.launch, g.placement, b, p.choices, run::empty(z), suffix) == Some(
                trace,
            )
            &&& init_log::reserved(u.seen, g.initial.address)
            &&& barrier::eligible(b, u.xs, warp)
            &&& k == epoch(a) + 1
            &&& barrier::at_work(b, warp, x)
            &&& b.lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: dst, trans: false },
            })
            &&& b.contexts[0].target_arch == g.launch.target_arch
            &&& placement::binding(&g.launch, g.placement, id) == Some(range)
            &&& x4::valid_rows(range, pre, addr)
            &&& x4::destinations(pre, dst)
            &&& u.views.len() == u.xs.len() && u.views[warp].len() == 32
            &&& shared_log::clear(u.seen, k, reads, Set::empty())
            &&& x4::valid_shared(bits)
            &&& reads.subset_of(bits.dom())
        }),
    ensures
        load.suffix == suffix && load.trace == trace && load.warp == warp,
        load.addr == addr && load.dst == dst,
        load.issued(g, a, z),
        ({
            let p = a.publication;
            &&& dispatch::apply(&g.launch, g.placement, p.cta, p.choices, trace.live, warp) == Some(
                load.next,
            )
            &&& run::steps(
                &g.launch,
                g.placement,
                p.cta,
                p.choices,
                run::empty(z),
                suffix.push(warp),
            ) == Some(run::record(p.cta, trace, warp, load.next))
        }),
{
    hide(run::steps);
    hide(run::record);
    hide(init_log::reserved);
    hide(barrier::released);
    hide(barrier::step);
    hide(dispatch::apply);
    hide(rounds::full);
    hide(rounds::participants);
    hide(crate::warp::warp_ready);
    hide(rounds::words::advance);
    hide(placement::admissible);
    hide(placement::binding);
    hide(placement::matrix::step);
    hide(values::matrix_value_step);
    hide(x4::valid_rows);
    hide(x4::destinations);
    hide(x4::rows);
    hide(x4::footprint);
    hide(x4::valid_shared);
    hide(shared_log::bits);
    hide(shared_log::clear);
    hide(shared_log::record);
    let l = &g.launch;
    let p = a.publication;
    let b = p.cta;
    let u = trace.live;
    let x = u.xs[warp];
    let pre = x.group.warp;
    let c = grouped::members(b.contexts, warp);
    let bits = shared_log::bits(u.seen, x.visits.len());
    let v = origin::values(u, warp);
    assert(rounds::participants(c) && c[0].target_arch == l.target_arch);
    assert(v.shared.dom() == bits.dom());
    values::lemma_load_defined(b.lines, c, range, pre, bits, v, addr, dst, false);
    let t = values::matrix_value_step(b.lines, c, range, pre, bits, v)->Some_0;
    placement::matrix::lemma_dispatch(l, g.placement, b.lines, c, pre, bits, v, id, range, t);
    placement::lemma_bound_region(l, g.placement, id, range);
    assert(realization::safe_issue(b, warp, x, u.seen));
    let next = realization::service(l, g.placement, b, p.choices, u, warp)->Some_0;
    dispatch::lemma_ordinary(l, g.placement, b, p.choices, u, warp, next);
    assert(suffix.push(warp).drop_last() =~= suffix);
    assert(suffix.push(warp).last() == warp);
    reveal(run::steps);
    Load { suffix, trace, warp, next, addr, dst }
}

} // verus!
