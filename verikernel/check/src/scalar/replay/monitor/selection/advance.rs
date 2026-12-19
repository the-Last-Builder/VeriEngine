//! One dispatch, one advance per selected register stream, one leader event.
use super::*;
use crate::model_proofs::satisfaction_realization::timeline_extension::*;
use crate::scalar::replay::{
    fragments::shared::addresses,
    operand_rows::projection,
    retirement::proxy::Attempt,
    witness::{observation, Selection},
};
use verikernel_model::satisfaction::grouped::{
    barrier::warpgroup, publication::*, realization::Requests,
};
use verikernel_model::warp::rounds;

verus! {

impl Selection {
    pub(in crate::scalar::replay) open spec fn issued_at(
        self,
        l: &CoreLaunch,
        p: Placement,
        q: Requests,
    ) -> bool {
        let z = self.pre.live;
        let g = self.g as int;
        &&& dispatch::apply(l, p, self.b, q, z, g) == Some(self.y)
        &&& warpgroup::width(self.b, z.xs, g) == self.n
        &&& 0 < self.n && g + self.n <= self.rounds.len() == z.xs.len()
        &&& self.pc < self.b.lines.len()
        &&& forall|h: int|
            g <= h < g + self.n ==> {
                let a = #[trigger] z.xs[h];
                &&& stampable(self.b, h, a) && rounds::full(a.group.warp)
                &&& a.group.round == self.rounds[h] && a.group.warp.threads[0].pc == self.pc
            }
    }

    spec fn post(self) -> run::Trace {
        run::record(self.b, self.pre, self.g as int, self.y)
    }

    spec fn before(self) -> Seq<History> {
        histories(self.b, self.pre)
    }

    spec fn after(self) -> Seq<History> {
        histories(self.b, self.post())
    }

    spec fn leader(self) -> Site {
        site(self.b, self.pre, self.g as int)
    }

    spec fn access(self) -> Option<Access> {
        event(self.pre, self.g as int, self.y)
    }

    spec fn line(self) -> FlatPtxLine {
        self.b.lines[self.pc as int]
    }

    spec fn advanced(self) -> bool {
        let r = self.pre;
        let z = r.live;
        let g = self.g as int;
        &&& 0 < self.n && g + self.n <= z.xs.len() == self.y.xs.len() == self.before().len()
        &&& z.xs.len() == self.rounds.len() && self.pc < self.b.lines.len()
        &&& warpgroup::width(self.b, z.xs, g) == self.n
        &&& forall|h: int| 0 <= h < z.xs.len() ==> #[trigger] grew(self.b, r, g, self.y, h)
        &&& extends(self.before(), self.after())
        &&& forall|h: int|
            g <= h < g + self.n ==> {
                let a = #[trigger] z.xs[h];
                &&& a.group.round == self.rounds[h] && a.group.warp.threads[0].pc == self.pc
            }
        &&& forall|a: u32, s: Site| #[trigger]
            attempted(self.after(), a, s) ==> attempted(self.before(), a, s) || (s == self.leader()
                && row_starts(self.access()).contains(a))
    }
}

proof fn lemma_positions(s: Selection, prior: &Monitor, new: &Monitor, a: Option<Attempt>)
    requires
        s.advanced(),
        aligned_positions(&prior.streams, s.b, s.pre),
        observed(prior, new, s.rounds, s.g, s.n, s.pc, s.line(), a),
    ensures
        aligned_positions(&new.streams, s.b, s.post()),
        forall|h: int|
            s.g <= h < s.g + s.n ==> #[trigger] site(s.b, s.pre, h) == prior.streams.view()[h].next(
                s.rounds[h],
                s.pc,
            ),
{
    hide(stream);
    hide(warpgroup::width);
    hide(stampable);
    reveal(observed);
    let g = s.g as int;
    assert forall|h: int| g <= h < g + s.n implies #[trigger] site(s.b, s.pre, h)
        == prior.streams.view()[h].next(s.rounds[h], s.pc) by {
        let x = s.pre.live.xs[h];
        let (warp, index, generation) = prior.streams.position(h);
        assert(warp == h && index == s.before()[h].ops.len() && generation == x.visits.len());
        assert(x.group.round == s.rounds[h] && x.group.warp.threads[0].pc == s.pc);
    }
    assert forall|h: int| 0 <= h < s.y.xs.len() implies {
        let (w, i, e) = #[trigger] new.streams.position(h);
        &&& w == h && i == s.after()[h].ops.len() && e == s.y.xs[h].visits.len()
    } by {
        let (warp, index, generation) = prior.streams.position(h);
        assert(warp == h && index == s.before()[h].ops.len() && generation
            == s.pre.live.xs[h].visits.len());
        assert(grew(s.b, s.pre, g, s.y, h));
        if g <= h < g + s.n {
            assert(fetch(s.b, s.pre, h) == s.line());
        }
    }
}

proof fn lemma_streams(
    s: Selection,
    prior: &Monitor,
    new: &Monitor,
    a: Option<Attempt>,
    hs: Seq<History>,
)
    requires
        s.advanced(),
        observed(prior, new, s.rounds, s.g, s.n, s.pc, s.line(), a),
        prior.streams.represents(hs),
        extends(s.after(), hs),
        forall|h: int|
            s.g <= h < s.g + s.n ==> #[trigger] site(s.b, s.pre, h) == prior.streams.view()[h].next(
                s.rounds[h],
                s.pc,
            ),
    ensures
        new.streams.represents(hs),
        a is Some ==> {
            let v = a->Some_0;
            &&& v.id() == s.leader() && v.describes(hs[s.g as int])
            &&& s.leader().warp == s.g
            &&& forall|addr: u32| #[trigger]
                attempted(hs, addr, s.leader()) <==> row_starts(s.access()).contains(addr)
        },
{
    hide(stream);
    hide(warpgroup::width);
    hide(row_starts);
    hide(Streams::represents);
    reveal(observed);
    let g = s.g as int;
    if let FlatPtxLine::Inst { inst } = s.line() {
        assert forall|h: int| g <= h < g + s.n implies {
            let pos = prior.streams.view()[h].next(s.rounds[h], s.pc);
            &&& at(#[trigger] hs[h], pos)
            &&& hs[h].ops[pos.index as int] == inst
        } by {
            assert(grew(s.b, s.pre, g, s.y, h));
            assert(fetch(s.b, s.pre, h) == s.line());
            lemma_lookup(s.b, s.pre, g, s.y, h, hs, inst);
        }
        assert(grew(s.b, s.pre, g, s.y, g));
        assert(fetch(s.b, s.pre, g) == s.line());
        lemma_lookup(s.b, s.pre, g, s.y, g, hs, inst);
    }
}

proof fn lemma_table(
    l: &CoreLaunch,
    p: Placement,
    s: Selection,
    pre: &Table,
    post: &Table,
    hs: Seq<History>,
    event: &Attempt,
    keys: Seq<Key>,
)
    requires
        s.advanced(),
        rows::covered(l, p, pre, hs, s.before()),
        observation::exact(l, p, keys, s.access()),
        event.id() == s.leader(),
        s.leader().warp == s.g,
        event.describes(hs[s.g as int]),
        forall|a: u32| #[trigger]
            attempted(hs, a, s.leader()) <==> row_starts(s.access()).contains(a),
        rows::step(l, p, pre, hs, s.before(), s.after(), event, keys) ==> rows::covered(
            l,
            p,
            post,
            hs,
            s.after(),
        ),
    ensures
        rows::covered(l, p, post, hs, s.after()),
{
    hide(stream);
    hide(row_starts);
    hide(warpgroup::width);
    assert forall|i: int| 0 <= i < keys.len() implies {
        let k = #[trigger] keys[i];
        &&& addresses::valid(l, p, k)
        &&& attempted(hs, projection::physical(l, p, k), s.leader())
    } by {
        assert(keys.contains(keys[i]));
        assert(row_starts(s.access()).contains(projection::physical(l, p, keys[i])));
    }
    assert(rows::step(l, p, pre, hs, s.before(), s.after(), event, keys));
}

/// Consume the *actual* typed provider result; `exact` is discharged by the
/// ordinary and packet publication theorems, never by monitor inputs.
pub(in crate::scalar::replay) proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    q: Requests,
    s: Selection,
    before: &Monitor,
    mid: &Monitor,
    after: &Monitor,
    a: Option<Attempt>,
    keys: Seq<Key>,
)
    requires
        before.memory(l, p, s.b, s.pre),
        s.issued_at(l, p, q),
        observed(before, mid, s.rounds, s.g, s.n, s.pc, s.b.lines[s.pc as int], a),
        applied(mid, after, a, keys),
        observation::exact(l, p, keys, event(s.pre, s.g as int, s.y)),
        event(s.pre, s.g as int, s.y) is Some ==> {
            let line = s.b.lines[s.pc as int];
            let op = line->Inst_inst;
            &&& line is Inst && (op is StMatrixX4B16 || op is LdMatrixX4B16 || issue(op))
        },
    ensures
        after.memory(l, p, s.b, run::record(s.b, s.pre, s.g as int, s.y)),
{
    hide(stamped);
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(stampable);
    hide(rounds::full);
    hide(grew);
    hide(stream);
    hide(Streams::represents);
    hide(warpgroup::width);
    hide(row_starts);
    reveal(observed);
    reveal(applied);
    let g = s.g as int;
    lemma_growth(l, p, s.b, q, s.pre, g, s.y);
    assert(s.advanced());
    assert(a is None ==> s.access() is None);
    lemma_positions(s, before, mid, a);
    let ps = s.before();
    let ns = s.after();
    assert forall|hs: Seq<History>| #[trigger] extends(ns, hs) implies after.streams.represents(hs)
        && rows::covered(l, p, &after.table, hs, ns) by {
        lemma_transitive(ps, ns, hs);
        lemma_streams(s, before, mid, a, hs);
        if let Some(v) = a {
            assert(rows::step(l, p, &mid.table, hs, ps, ns, &v, keys) ==> rows::covered(
                l,
                p,
                &after.table,
                hs,
                ns,
            ));
            lemma_table(l, p, s, &mid.table, &after.table, hs, &v, keys);
        } else {
            assert(row_starts(s.access()) == Set::<u32>::empty()) by {
                reveal(row_starts);
            }
            rows::lemma_subset(l, p, &after.table, hs, ps, ns);
        }
    }
}

} // verus!
