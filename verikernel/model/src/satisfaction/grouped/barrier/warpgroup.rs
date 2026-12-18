//! Lockstep issue is one selection of four consecutive, aligned warps. Reduce
//! it to the existing CTA transitions; no partial bundle is a service boundary.
//! Eligibility reads reached locals only. Operand, response and completion
//! legality are separate from this scheduler.
use super::service::*;
use super::*;

pub mod agenda;
mod controls;
pub mod progress;
pub mod selection;

verus! {

pub open spec fn collective(inst: KernelInst) -> bool {
    crate::warp::retirement::issue(inst) || inst is WgmmaFence || inst is WgmmaCommitGroup
        || inst is WgmmaWaitGroup
}

pub open spec fn together(b: Cta, g: int, x: Local) -> bool {
    &&& at_work(b, g, x)
    &&& collective(b.lines[x.group.warp.threads[0].pc as int]->Inst_inst)
}

pub type Site = (nat, nat);

pub open spec fn site(x: Local) -> Site {
    (x.visits.len(), x.group.warp.threads[0].pc)
}

pub open spec fn leader(g: int) -> int {
    g - g % 4
}

pub open spec fn ready(b: Cta, xs: Seq<Local>, g: int) -> bool {
    &&& eligible(b, xs, g)
    &&& if together(b, g, xs[g]) {
        &&& leader(g) == g && g + 4 <= xs.len()
        &&& forall|h: int|
            g <= h < g + 4 ==> {
                let x = #[trigger] xs[h];
                &&& eligible(b, xs, h) && together(b, h, x) && site(x) == site(xs[g])
            }
    } else {
        true
    }
}

pub open spec fn width(b: Cta, xs: Seq<Local>, g: int) -> nat {
    if together(b, g, xs[g]) {
        4
    } else {
        1
    }
}

/// Linearization of an atomic dispatch, not additional scheduler choices.
pub open spec fn append(s: Seq<int>, g: int, n: nat) -> Seq<int>
    decreases n,
{
    if n == 0 {
        s
    } else {
        append(s, g, (n - 1) as nat).push(g + n - 1)
    }
}

pub open spec fn expand(b: Cta, picks: Seq<int>) -> Seq<int>
    decreases picks.len(),
{
    if picks.len() == 0 {
        Seq::empty()
    } else {
        let s = expand(b, picks.drop_last());
        append(s, picks.last(), width(b, run(b, s), picks.last()))
    }
}

pub open spec fn scheduled(b: Cta, picks: Seq<int>) -> bool
    decreases picks.len(),
{
    if picks.len() == 0 {
        fixed(b)
    } else {
        let prior = picks.drop_last();
        scheduled(b, prior) && ready(b, run(b, expand(b, prior)), picks.last())
    }
}

/// A group's fetches leave all release histories untouched. Consequently
/// none can become ineligible while linearizing an already enabled bundle.
pub proof fn lemma_bundle(b: Cta, s: Seq<int>, g: int, n: nat)
    requires
        admissible(b, s),
        ready(b, run(b, s), g),
        n <= width(b, run(b, s), g),
    ensures
        ({
            let xs = run(b, s);
            let t = append(s, g, n);
            let ys = run(b, t);
            &&& admissible(b, t) && t.len() == s.len() + n && ys.len() == xs.len()
            &&& forall|h: int|
                0 <= h < xs.len() ==> {
                    let y = #[trigger] ys[h];
                    &&& y == (if g <= h < g + n {
                        step(b, h, xs[h])
                    } else {
                        xs[h]
                    })
                    &&& together(b, g, xs[g]) ==> y.visits == xs[h].visits
                }
        }),
    decreases n,
{
    hide(step);
    hide(at_work);
    hide(together);
    hide(fixed);
    let xs = run(b, s);
    if n > 0 {
        let k = (n - 1) as nat;
        let h = g + k;
        let prior = append(s, g, k);
        let before = run(b, prior);
        lemma_bundle(b, s, g, k);
        assert(0 <= h < xs.len());
        assert(before[h] == xs[h]);
        assert(eligible(b, xs, h));
        if together(b, g, xs[g]) {
            assert(together(b, h, xs[h]));
            reveal(together);
            lemma_external(b, h, xs[h]);
            assert forall|i: int| 0 <= i < before[h].visits.len() implies #[trigger] released(
                b,
                before,
                i,
                before[h].visits[i],
            ) by {
                assert(released(b, xs, i, xs[h].visits[i]));
                assert forall|a: int| 0 <= a < before.len() implies {
                    let v = (#[trigger] before[a]).visits;
                    &&& i < v.len() && v[i] == before[h].visits[i]
                } by {
                    assert(before[a].visits == xs[a].visits);
                }
            }
        } else {
            assert(k == 0 && prior == s);
        }
        lemma_extend(b, prior, h);
        let ys = run(b, append(s, g, n));
        assert forall|a: int| 0 <= a < xs.len() implies {
            let y = #[trigger] ys[a];
            &&& y == (if g <= a < g + n {
                step(b, a, xs[a])
            } else {
                xs[a]
            })
            &&& together(b, g, xs[g]) ==> y.visits == xs[a].visits
        } by {
            if a != h {
                assert(ys[a] == before[a]);
            }
        }
    }
}

} // verus!
