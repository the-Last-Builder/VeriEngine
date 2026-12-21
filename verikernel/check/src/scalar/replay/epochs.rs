//! Canonical CTA sweep. A stop describes the already serviced prefix only:
//! no stop yet, retirement, or arrival at a common lowered PC. The shared
//! past is a witness over model locals, not another runtime log.
use verikernel_model::satisfaction::grouped::{self, barrier::*};
use vstd::prelude::*;

verus! {

spec fn position(x: Local, past: Seq<nat>, stop: Option<Option<nat>>) -> bool {
    match stop {
        None => x.group.status is Ready && x.visits == past,
        Some(None) => x.group.status is Retired && x.visits == past,
        Some(Some(pc)) => x.group.status is Ready && x.visits == past.push(pc),
    }
}

spec fn sweep(xs: Seq<Local>, past: Seq<nat>, g: int, end: Option<Option<nat>>) -> bool {
    forall|h: int|
        0 <= h < xs.len() ==> position(
            #[trigger] xs[h],
            past,
            if h < g {
                end
            } else {
                None
            },
        )
}

pub closed spec fn frontier(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
) -> bool {
    &&& fixed(b) && xs.len() == b.warps
    &&& 0 <= g <= b.warps && (end is None <==> g == 0)
    &&& exists|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end)
}

pub proof fn lemma_start(b: Cta)
    requires
        fixed(b),
    ensures
        frontier(b, run(b, Seq::empty()), 0, 0, None),
{
    let xs = run(b, Seq::empty());
    assert(sweep(xs, Seq::empty(), 0, None));
}

/// Every warp outside the stopped prefix has exactly the released history.
pub proof fn lemma_peer(b: Cta, xs: Seq<Local>, k: nat, g: int, end: Option<Option<nat>>, h: int)
    requires
        frontier(b, xs, k, g, end),
        g <= h < b.warps,
    ensures
        eligible(b, xs, h),
        xs[h].visits.len() == k,
{
    let past = choose|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end);
    assert(xs[h].visits == past);
    assert forall|i: int| 0 <= i < k implies #[trigger] released(b, xs, i, xs[h].visits[i]) by {
        assert forall|j: int| 0 <= j < xs.len() implies {
            let v = (#[trigger] xs[j]).visits;
            &&& i < v.len() && v[i] == past[i]
        } by {
            if let Some(Some(pc)) = end {
                assert(past.push(pc)[i] == past[i]);
            }
        }
    }
}

/// Instructions that preserve visits and status leave the entire sweep in place.
pub proof fn lemma_preserved(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    ys: Seq<Local>,
)
    requires
        frontier(b, xs, k, g, end),
        ys.len() == xs.len(),
        forall|h: int|
            0 <= h < xs.len() ==> (#[trigger] ys[h]).visits == xs[h].visits && ys[h].group.status
                == xs[h].group.status,
    ensures
        frontier(b, ys, k, g, end),
{
    let past = choose|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end);
    assert(sweep(ys, past, g, end));
}

/// Only the first unstopped warp may extend the stopped prefix.
proof fn lemma_stop(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    y: Local,
    stop: Option<Option<nat>>,
)
    requires
        frontier(b, xs, k, g, end),
        g < b.warps,
        position(y, xs[g].visits, stop),
        stop is Some,
        end is None || stop == end,
    ensures
        frontier(b, xs.update(g, y), k, g + 1, stop),
{
    let past = choose|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end);
    assert(xs[g].visits == past);
    let ys = xs.update(g, y);
    assert forall|h: int| 0 <= h < ys.len() implies position(
        #[trigger] ys[h],
        past,
        if h < g + 1 {
            stop
        } else {
            None
        },
    ) by {
        if h != g {
            assert(ys[h] == xs[h]);
        }
    }
    assert(sweep(ys, past, g + 1, stop));
}

pub proof fn lemma_arrive(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    y: Local,
    pc: nat,
)
    requires
        frontier(b, xs, k, g, end),
        g < b.warps,
        y.group.status is Ready,
        y.visits == xs[g].visits.push(pc),
        end is None || end == Some(Some(pc)),
    ensures
        frontier(b, xs.update(g, y), k, g + 1, Some(Some(pc))),
{
    lemma_stop(b, xs, k, g, end, y, Some(Some(pc)));
}

pub proof fn lemma_retire(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    g: int,
    end: Option<Option<nat>>,
    y: Local,
)
    requires
        frontier(b, xs, k, g, end),
        g < b.warps,
        y.group.status is Retired,
        y.visits == xs[g].visits,
        end is None || end == Some(None),
    ensures
        frontier(b, xs.update(g, y), k, g + 1, Some(None)),
{
    lemma_stop(b, xs, k, g, end, y, Some(None));
}

pub proof fn lemma_next(b: Cta, xs: Seq<Local>, k: nat, pc: nat)
    requires
        frontier(b, xs, k, b.warps as int, Some(Some(pc))),
    ensures
        frontier(b, xs, k + 1, 0, None),
        released(b, xs, k as int, pc),
{
    let past = choose|past: Seq<nat>|
        past.len() == k && #[trigger] sweep(xs, past, b.warps as int, Some(Some(pc)));
    assert(sweep(xs, past.push(pc), 0, None));
    assert(past.push(pc)[k as int] == pc);
}

pub proof fn lemma_finished(b: Cta, xs: Seq<Local>, k: nat)
    requires
        frontier(b, xs, k, b.warps as int, Some(None)),
    ensures
        grouped::finished(service::groups(xs)),
{
    let gs = service::groups(xs);
    assert forall|h: int| 0 <= h < gs.len() implies (#[trigger] gs[h]).status is Retired by {
        assert(gs[h] == xs[h].group);
    }
}

/// A mixed retirement/arrival or any difference in ordered history rules
/// out completion, even if the last PC and visit counts agree.
pub proof fn lemma_agreement(
    b: Cta,
    xs: Seq<Local>,
    k: nat,
    end: Option<Option<nat>>,
    i: int,
    j: int,
)
    requires
        frontier(b, xs, k, b.warps as int, end),
        0 <= i < b.warps,
        0 <= j < b.warps,
    ensures
        xs[i].group.status == xs[j].group.status,
        xs[i].visits == xs[j].visits,
{
}

} // verus!
