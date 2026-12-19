//! Value effect of one reached proxy fence or warpgroup selection. The
//! scheduler owns readiness; a failed response is not a blocked selection.
//! The caller supplies the ordered prefix and must justify proxy visibility,
//! register hazards and completion before consuming a result.
use super::super::{barrier::*, publication::*, work::choices, Group};
use super::{Live, Requests};
use crate::ir::*;
use crate::launch::{
    placement::{self, Placement},
    CoreLaunch,
};
use crate::operational::*;
use crate::warp::{
    descriptor::{issue, operands},
    retirement,
    rounds::{self, WarpState},
};
use vstd::prelude::*;

pub mod banks;
mod controls;
pub mod frame;
pub mod proxy;

verus! {

pub open spec fn fetched(b: Cta, x: Local) -> KernelInst {
    b.lines[x.group.warp.threads[0].pc as int]->Inst_inst
}

pub open spec fn handles(b: Cta, g: int, x: Local) -> bool {
    warpgroup::together(b, g, x) || (at_work(b, g, x) && fetched(b, x) is FenceProxyAsyncSharedCta)
}

/// Physical binding of a selected response, not an eligibility predicate.
pub open spec fn bound(l: &CoreLaunch, p: Placement, b: Cta, z: Live, g: int) -> bool {
    &&& placement::admissible(l, p) && b.contexts[0].target_arch == l.target_arch
    &&& warpgroup::together(b, g, z.xs[g]) ==> l.target_arch.spec_supports_wgmma()
    &&& z.views.len() == z.xs.len()
    &&& forall|h: int|
        g <= h < g + warpgroup::width(b, z.xs, g) ==> #[trigger] z.views[h].len() == 32
}

pub open spec fn image(z: Live, g: int) -> issue::Image {
    let k = z.xs[g].visits.len();
    issue::Image {
        warps: Seq::new(4, |j: int| z.xs[g + j].group.warp),
        packed: z.views.subrange(g, g + 4),
        shared: bits(z.seen, k),
        values: ideals(z.seen, k),
    }
}

pub open spec fn access(l: &CoreLaunch, p: Placement, z: Live, g: int, op: KernelInst) -> Access {
    Access {
        generation: z.xs[g].visits.len(),
        reads: operands::footprint(l, p, issue::snapshot(image(z, g)), op),
        writes: Map::empty(),
    }
}

/// All member updates close over the same prestate. A single record, if
/// present, belongs to the leader's old round, not the common PC.
pub open spec fn advance(z: Live, g: int, warps: Seq<WarpState>, event: Option<Access>) -> Live {
    Live {
        xs: Seq::new(
            z.xs.len(),
            |h: int|
                {
                    let x = z.xs[h];
                    if g <= h < g + warps.len() {
                        Local {
                            group: Group {
                                round: x.group.round + 1,
                                warp: warps[h - g],
                                ..x.group
                            },
                            ..x
                        }
                    } else {
                        x
                    }
                },
        ),
        seen: super::publish(z.seen, (g, z.xs[g].group.round), event),
        ..z
    }
}

pub open spec fn control(b: Cta, z: Live, g: int) -> Live {
    let warps = Seq::new(
        warpgroup::width(b, z.xs, g),
        |j: int|
            {
                let w = z.xs[g + j].group.warp;
                let threads = Seq::new(
                    32,
                    |a: int| spec_with_pc(w.threads[a], w.threads[a].pc + 1),
                );
                WarpState { threads, ..w }
            },
    );
    advance(z, g, warps, None)
}

pub open spec fn service(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
) -> Option<Live> {
    if !warpgroup::ready(b, z.xs, g) || !handles(b, g, z.xs[g]) || !bound(l, p, b, z, g) {
        None
    } else {
        let op = fetched(b, z.xs[g]);
        if retirement::issue(op) {
            let x = image(z, g);
            if z.seen.dom().contains((g, z.xs[g].group.round)) || !operands::addressable(
                l,
                p,
                issue::snapshot(x),
                op,
            ) {
                None
            } else {
                let e = access(l, p, z, g, op);
                if !clear(z.seen, e.generation, e.reads, Set::empty()) {
                    None
                } else {
                    match issue::response(l, p, x, op, banks::request(z, g, op, q)) {
                        Some(y) => Some(advance(z, g, y.warps, Some(e))),
                        None => None,
                    }
                }
            }
        } else if retirement::valid_wait(op) {
            Some(control(b, z, g))
        } else {
            None
        }
    }
}

pub proof fn lemma_control(l: &CoreLaunch, p: Placement, b: Cta, q: Requests, z: Live, g: int)
    requires
        warpgroup::ready(b, z.xs, g),
        handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        !retirement::issue(fetched(b, z.xs[g])),
        retirement::valid_wait(fetched(b, z.xs[g])),
    ensures
        service(l, p, b, q, z, g) == Some(control(b, z, g)),
{
    hide(warpgroup::ready);
    hide(bound);
    hide(handles);
    hide(control);
    hide(issue::response);
}

/// Any successful descriptor response, including a replacement for a
/// malformed preference, determines the entire successor.
pub proof fn lemma_issue(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: issue::Image,
)
    requires
        warpgroup::ready(b, z.xs, g),
        handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        retirement::issue(fetched(b, z.xs[g])),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
        clear(
            z.seen,
            z.xs[g].visits.len(),
            access(l, p, z, g, fetched(b, z.xs[g])).reads,
            Set::empty(),
        ),
        ({
            let op = fetched(b, z.xs[g]);
            issue::response(l, p, image(z, g), op, banks::request(z, g, op, q)) == Some(y)
        }),
    ensures
        service(l, p, b, q, z, g) == Some(
            advance(z, g, y.warps, Some(access(l, p, z, g, fetched(b, z.xs[g])))),
        ),
{
    hide(warpgroup::ready);
    hide(bound);
    hide(handles);
    hide(image);
    hide(clear);
    hide(advance);
    hide(banks::request);
    hide(operands::addressable);
    hide(operands::footprint);
    hide(operands::writes);
    hide(issue::response);
    hide(issue::post);
    let op = fetched(b, z.xs[g]);
    issue::lemma_response(l, p, image(z, g), op, banks::request(z, g, op, q), y);
}

/// Recover a joint legal write from the actual successful selection. No
/// assumption that the member preferences matched an allowed result.
pub proof fn lemma_extract(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
) -> (v: issue::Request)
    requires
        service(l, p, b, q, z, g) == Some(u),
        retirement::issue(fetched(b, z.xs[g])),
    ensures
        warpgroup::ready(b, z.xs, g) && warpgroup::together(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
        ({
            let op = fetched(b, z.xs[g]);
            let x = image(z, g);
            let e = access(l, p, z, g, op);
            let w = banks::request(z, g, op, q);
            let y = issue::post(l, p, x, op, v);
            &&& clear(z.seen, e.generation, e.reads, Set::empty())
            &&& issue::defined(l, p, x, op) && operands::writes(l, p, issue::snapshot(x), op, v)
            &&& operands::writes(l, p, issue::snapshot(x), op, w) ==> v == w
            &&& issue::response(l, p, x, op, w) == Some(y)
            &&& u == advance(z, g, y.warps, Some(e))
        }),
{
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(bound);
    hide(image);
    hide(access);
    hide(clear);
    hide(advance);
    hide(banks::request);
    hide(operands::addressable);
    hide(operands::writes);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    let op = fetched(b, z.xs[g]);
    let w = banks::request(z, g, op, q);
    let y = issue::response(l, p, image(z, g), op, w)->Some_0;
    issue::lemma_response(l, p, image(z, g), op, w, y)
}

/// Preferences cannot create a success or suppress one.
pub proof fn lemma_available(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Requests,
    z: Live,
    g: int,
)
    ensures
        service(l, p, b, q, z, g) is Some <==> service(l, p, b, r, z, g) is Some,
{
    hide(warpgroup::ready);
    hide(handles);
    hide(bound);
    hide(image);
    hide(access);
    hide(clear);
    hide(advance);
    hide(control);
    hide(banks::request);
    hide(operands::addressable);
    hide(operands::writes);
    hide(issue::defined);
    hide(issue::response);
    if warpgroup::ready(b, z.xs, g) && handles(b, g, z.xs[g]) && retirement::issue(
        fetched(b, z.xs[g]),
    ) {
        let op = fetched(b, z.xs[g]);
        issue::lemma_available(l, p, image(z, g), op, banks::request(z, g, op, q));
        issue::lemma_available(l, p, image(z, g), op, banks::request(z, g, op, r));
    }
}

} // verus!
