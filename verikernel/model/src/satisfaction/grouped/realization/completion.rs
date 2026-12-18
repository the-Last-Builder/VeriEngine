//! Transfer the reference service theorems to physical execution. Only the
//! checked family needs a local response table; the launch need not have one.
use super::super::{self as grouped, barrier};
use super::*;
use crate::dispatch::*;

verus! {

pub open spec fn same_launch(b: Cta, c: Cta) -> bool {
    &&& b.contexts == c.contexts && b.init == c.init
    &&& b.lines == c.lines && b.warps == c.warps
}

proof fn lemma_eligible(b: Cta, c: Cta, xs: Seq<Local>, g: int)
    requires
        same_launch(b, c),
    ensures
        eligible(b, xs, g) == eligible(c, xs, g),
{
    assert forall|k: int, pc: nat|
        #![trigger released(b, xs, k, pc)]
        #![trigger released(c, xs, k, pc)]
        released(b, xs, k, pc) == released(c, xs, k, pc) by {}
}

proof fn lemma_dispatch(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    c: Cta,
    q: Requests,
    z: Live,
    g: int,
)
    requires
        same_launch(b, c),
    ensures
        service(l, p, b, q, z, g) == service(l, p, c, q, z, g),
{
    hide(eligible);
    hide(grouped::attempt);
    hide(at_barrier);
    hide(footprint_at);
    hide(clear);
    hide(bits);
    hide(ideals);
    hide(words::advance);
    hide(placement::admissible);
    hide(placement::smem_base_step);
    hide(placement::matrix::step);
    hide(work::choices::resolve);
    lemma_eligible(b, c, z.xs, g);
    if eligible(b, z.xs, g) && z.views.len() == z.xs.len() {
        let x = z.xs[g];
        assert(at_work(b, g, x) == at_work(c, g, x));
        assert(safe_issue(b, g, x, z.seen) == safe_issue(c, g, x, z.seen));
        if at_work(b, g, x) {
            assert(response(l, p, b, g, x, z.views[g], z.seen, q) == response(
                l,
                p,
                c,
                g,
                x,
                z.views[g],
                z.seen,
                q,
            ));
        } else {
            assert(step(b, g, x) == step(c, g, x));
        }
    }
}

/// Even a malformed launch or invalid pick has the same outcome. This
/// makes no claim about `run`, which really does consult the callback.
pub proof fn lemma_work_irrelevant(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    c: Cta,
    q: Requests,
    s: Seq<int>,
)
    requires
        same_launch(b, c),
    ensures
        execute(l, p, b, q, s) == execute(l, p, c, q, s),
    decreases s.len(),
{
    hide(service);
    hide(placement::admissible);
    if s.len() > 0 {
        let u = s.drop_last();
        lemma_work_irrelevant(l, p, b, c, q, u);
        if let Some(z) = execute(l, p, b, q, u) {
            lemma_dispatch(l, p, b, c, q, z, s.last());
        }
    }
}

/// Ret changes only status. The complete issue log includes stores after
/// the last release; membership here does not mean visibility to a reader.
pub open spec fn final_image(f: Family) -> Live {
    Live {
        xs: Seq::new(
            f.cta.warps,
            |g: int|
                {
                    let x = f.paths[g].last();
                    Local {
                        group: grouped::Group { status: grouped::Status::Retired, ..x.group },
                        ..x
                    }
                },
        ),
        views: Seq::new(f.cta.warps, |g: int| f.views[g].last()),
        seen: f.events,
    }
}

proof fn lemma_final(l: &CoreLaunch, p: placement::Placement, f: Family, q: Requests, s: Seq<int>)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        grouped::finished(groups(run(f.cta, s))),
    ensures
        image(f, s) == final_image(f),
{
    hide(checked);
    hide(separated);
    hide(run);
    hide(step);
    hide(grouped::terminal);
    hide(placement::admissible);
    let b = f.cta;
    let z = image(f, s);
    let end = final_image(f);
    lemma_services(b, f.paths, s);
    assert forall|g: int| 0 <= g < b.warps implies {
        &&& (#[trigger] z.xs[g]) == end.xs[g]
        &&& z.xs[g].group.round == f.paths[g].len() - 1
        &&& z.views[g] == end.views[g]
    } by {
        assert(groups(z.xs)[g].status is Retired);
        assert(tracks(f.paths[g], z.xs[g]));
        assert(f.paths[g][f.paths[g].len() - 1].group.round == f.paths[g].len() - 1);
        assert(f.views[g].len() == f.paths[g].len());
    }
    assert(z.xs =~= end.xs);
    assert(z.views =~= end.views);
    assert(z.seen =~= f.events) by {
        assert forall|i: Issue| #[trigger] f.events.dom().contains(i) implies z.seen.dom().contains(
            i,
        ) by {
            assert(inside(f, i.0, i.1 as int));
            assert(i.1 < z.xs[i.0].group.round);
        }
    }
}

/// Exact domain, cost and endpoints for arbitrary physical prefixes. Every
/// eligible choice can be taken, not just the one used to prove existence.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    f: Family,
    q: Requests,
    s: Seq<int>,
)
    requires
        realized(l, p, f, q),
        same_launch(b, f.cta),
    ensures
        execute(l, p, b, q, s) == if admissible(f.cta, s) {
            Some(image(f, s))
        } else {
            None
        },
        execute(l, p, b, q, s) matches Some(z) ==> {
            let bound = spec_service_bound(lengths(f.paths));
            let returned = grouped::finished(groups(z.xs));
            &&& s.len() <= bound && returned == (s.len() == bound)
            &&& returned ==> z == final_image(f)
            &&& !returned ==> exists|g: int| eligible(b, z.xs, g)
            &&& forall|g: int| #[trigger]
                eligible(b, z.xs, g) <==> execute(l, p, b, q, s.push(g)) is Some
        },
{
    hide(checked);
    hide(separated);
    hide(run);
    hide(service);
    hide(execute);
    hide(eligible);
    hide(final_image);
    hide(spec_service_bound);
    hide(grouped::finished);
    lemma_work_irrelevant(l, p, b, f.cta, q, s);
    lemma_execution(l, p, f, q, s);
    if admissible(f.cta, s) {
        let xs = run(f.cta, s);
        lemma_services(f.cta, f.paths, s);
        if grouped::finished(groups(xs)) {
            lemma_final(l, p, f, q, s);
        } else {
            let g = choose|g: int| eligible(f.cta, xs, g);
            lemma_eligible(b, f.cta, xs, g);
        }
        assert forall|g: int| #[trigger]
            eligible(b, xs, g) <==> execute(l, p, b, q, s.push(g)) is Some by {
            lemma_eligible(b, f.cta, xs, g);
            lemma_work_irrelevant(l, p, b, f.cta, q, s.push(g));
            lemma_execution(l, p, f, q, s.push(g));
            assert(s.push(g).drop_last() =~= s);
        }
    }
}

/// The prefix need only be admissible: `lemma_prefix` proves this is
/// equivalent to execution. No successful physical run is an input.
pub proof fn lemma_continuation(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    f: Family,
    q: Requests,
    s: Seq<int>,
) -> (done: Seq<int>)
    requires
        realized(l, p, f, q),
        same_launch(b, f.cta),
        admissible(f.cta, s),
    ensures
        s.len() <= done.len() && done.take(s.len() as int) == s,
        done.len() == spec_service_bound(lengths(f.paths)),
        execute(l, p, b, q, done) == Some(final_image(f)),
        grouped::finished(groups(final_image(f).xs)),
        forall|i: int|
            0 <= i < done.len() ==> {
                execute(l, p, b, q, #[trigger] done.take(i)) matches Some(z) && eligible(
                    b,
                    z.xs,
                    done[i],
                )
            },
{
    hide(execute);
    hide(eligible);
    hide(run);
    hide(final_image);
    hide(spec_service_bound);
    hide(grouped::finished);
    let done = barrier::service::lemma_continuation(f.cta, f.paths, s);
    lemma_prefix(l, p, b, f, q, done);
    assert forall|i: int| 0 <= i < done.len() implies {
        execute(l, p, b, q, #[trigger] done.take(i)) matches Some(z) && eligible(b, z.xs, done[i])
    } by {
        lemma_before(f.cta, done, i);
        lemma_execution(l, p, f, q, done.take(i));
        lemma_work_irrelevant(l, p, b, f.cta, q, done.take(i));
        lemma_eligible(b, f.cta, run(f.cta, done.take(i)), done[i]);
    }
    done
}

pub proof fn lemma_completion(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    f: Family,
    q: Requests,
) -> (done: Seq<int>)
    requires
        realized(l, p, f, q),
        same_launch(b, f.cta),
    ensures
        done.len() == spec_service_bound(lengths(f.paths)),
        execute(l, p, b, q, done) == Some(final_image(f)),
        grouped::finished(groups(final_image(f).xs)),
{
    lemma_continuation(l, p, b, f, q, Seq::empty())
}

/// Observations extend one physical service log. While any warp is
/// eligible the log must eventually grow, not necessarily by that warp.
pub open spec fn serviced(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    history: spec_fn(nat) -> Seq<int>,
) -> bool {
    &&& forall|i: nat| execute(l, p, b, q, #[trigger] history(i)) is Some
    &&& forall|i: nat, g: int| #[trigger]
        eligible(b, execute(l, p, b, q, history(i))->Some_0.xs, g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
}

proof fn lemma_history(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    f: Family,
    q: Requests,
    history: spec_fn(nat) -> Seq<int>,
)
    requires
        realized(l, p, f, q),
        same_launch(b, f.cta),
        serviced(l, p, b, q, history),
    ensures
        barrier::service::serviced(f.cta, history),
        forall|i: nat| execute(l, p, b, q, #[trigger] history(i)) == Some(image(f, history(i))),
{
    hide(realized);
    hide(committed);
    hide(execute);
    hide(eligible);
    hide(admissible);
    hide(run);
    assert forall|i: nat|
        {
            &&& admissible(f.cta, #[trigger] history(i))
            &&& execute(l, p, b, q, history(i)) == Some(image(f, history(i)))
        } by {
        lemma_execution(l, p, f, q, history(i));
        lemma_work_irrelevant(l, p, b, f.cta, q, history(i));
    }
    assert forall|i: nat, g: int| #[trigger]
        eligible(f.cta, run(f.cta, history(i)), g) implies exists|j: nat|
        j > i && (#[trigger] history(j)).len() > history(i).len() by {
        let z = image(f, history(i));
        assert(execute(l, p, b, q, history(i)) == Some(z));
        lemma_eligible(b, f.cta, z.xs, g);
        assert(eligible(b, execute(l, p, b, q, history(i))->Some_0.xs, g));
    }
}

/// No bound on elapsed time: only the number of services is fixed.
pub proof fn lemma_eventual_return(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    f: Family,
    q: Requests,
    history: spec_fn(nat) -> Seq<int>,
    now: nat,
) -> (k: nat)
    requires
        realized(l, p, f, q),
        same_launch(b, f.cta),
        serviced(l, p, b, q, history),
    ensures
        k >= now,
        grouped::finished(groups(final_image(f).xs)),
        forall|j: nat|
            j >= k ==> {
                &&& execute(l, p, b, q, #[trigger] history(j)) == Some(final_image(f))
                &&& history(j).len() == spec_service_bound(lengths(f.paths))
            },
{
    hide(serviced);
    hide(balanced);
    hide(checked);
    hide(separated);
    hide(committed);
    hide(execute);
    hide(eligible);
    hide(admissible);
    hide(run);
    hide(final_image);
    hide(spec_service_bound);
    hide(grouped::finished);
    lemma_history(l, p, b, f, q, history);
    let k = barrier::service::lemma_eventual_return(f.cta, f.paths, history, now);
    assert forall|j: nat| j >= k implies execute(l, p, b, q, #[trigger] history(j)) == Some(
        final_image(f),
    ) by {
        lemma_final(l, p, f, q, history(j));
    }
    assert(image(f, history(k)) == final_image(f));
    k
}

} // verus!
