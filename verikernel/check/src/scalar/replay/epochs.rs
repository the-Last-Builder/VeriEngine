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

pub proof fn lemma_selected(b: Cta, xs: Seq<Local>, k: nat, g: int, end: Option<Option<nat>>)
    requires
        frontier(b, xs, k, g, end),
        g < b.warps,
    ensures
        eligible(b, xs, g),
        xs[g].visits.len() == k,
{
    let past = choose|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end);
    assert(xs[g].visits == past);
    assert forall|i: int| 0 <= i < k implies #[trigger] released(b, xs, i, xs[g].visits[i]) by {
        assert forall|h: int| 0 <= h < xs.len() implies {
            let v = (#[trigger] xs[h]).visits;
            &&& i < v.len() && v[i] == past[i]
        } by {
            if let Some(Some(pc)) = end {
                assert(past.push(pc)[i] == past[i]);
            }
        }
    }
}

/// A non-stopping update keeps the cursor. The first stop sets the
/// comparison for the sweep; subsequent stops must match it exactly.
proof fn lemma_update(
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
        stop is None || end is None || stop == end,
    ensures
        if stop is None {
            frontier(b, xs.update(g, y), k, g, end)
        } else {
            frontier(b, xs.update(g, y), k, g + 1, stop)
        },
{
    let past = choose|past: Seq<nat>| past.len() == k && #[trigger] sweep(xs, past, g, end);
    assert(xs[g].visits == past);
    let next = if stop is None {
        g
    } else {
        g + 1
    };
    let result = if stop is None {
        end
    } else {
        stop
    };
    let ys = xs.update(g, y);
    assert forall|h: int| 0 <= h < ys.len() implies position(
        #[trigger] ys[h],
        past,
        if h < next {
            result
        } else {
            None
        },
    ) by {
        if h != g {
            assert(ys[h] == xs[h]);
        }
    }
    assert(sweep(ys, past, next, result));
}

pub proof fn lemma_regular(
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
        y.group.status is Ready,
        y.visits == xs[g].visits,
    ensures
        frontier(b, xs.update(g, y), k, g, end),
{
    lemma_update(b, xs, k, g, end, y, None);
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
    lemma_update(b, xs, k, g, end, y, Some(Some(pc)));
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
    lemma_update(b, xs, k, g, end, y, Some(None));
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
