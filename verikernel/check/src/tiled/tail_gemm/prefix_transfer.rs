//! Match every reachable scheduled prefix with a reachable reference
//! prefix, including prefixes ending between commit and the inserted wait.
use super::inflight::*;
use super::prefix::*;
use super::progress::*;
use super::safety::*;
use super::simulation::*;
use super::step_relation::*;
use crate::tiled::pipeline::cta_wf::*;

verus! {

impl Runs {
    pub open spec fn matched(self, x: CtaState, s: Seq<CtaState>, e: Epoch, i: nat) -> bool {
        &&& self.prefix(self.q, s)
        &&& self.d.synced(Sync { e, x, y: s.last() }, i)
        &&& cta_threads_well_formed(x)
    }

    pub proof fn initial(self, s: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.p, s),
            s.len() == 1,
        ensures
            self.matched(s.last(), s, Epoch { a: 0, b: 0 }, 0),
    {
        let b = self.b;
        let d = self.d;
        let e = Epoch { a: 0, b: 0 };
        reveal(cta_prefix);
        let x = s.last();
        assert(x == s[0]);
        assert(x.threads =~= cta_initial(&self.q, self.mem, 128).threads);
        assert(x == cta_initial(&self.q, self.mem, 128));
        assert(d.a.outside(x));
        assert forall|t: int| 0 <= t < 128 implies #[trigger] e.current(
            x.vclock[t],
            x.vclock[t],
        ) by {}
        let z = Sync { e, x, y: x };
        assert forall|t: int| 0 <= t < 128 implies #[trigger] z.period().snapshot(
            x.vclock[t],
            x.vclock[t],
        ) by {
            assert(e.current(x.vclock[t], x.vclock[t]));
        }
        assert(z.valid());
        assert(self.prefix(self.q, s));
        assert(b.safe(d.b, x));
        reveal(cta_state_safe);
        assert(spec_state_well_formed(x.threads[0]));
        assert(cta_threads_well_formed(x));
    }

    proof fn extra(self, x: CtaState, s: Seq<CtaState>, e: Epoch, i: nat, u: CtaState)
        requires
            self.valid(),
            self.matched(x, s, e, i),
            self.d.a.extra(i),
            u == self.d.a.early(x, i),
            cta_threads_well_formed(u),
        ensures
            exists|t: Seq<CtaState>, f: Epoch| #[trigger] self.matched(u, t, f, i + 1),
    {
        let y = s.last();
        let z = Sync { e, x, y };
        let d = self.d;
        let r = d.a;
        d.extra_step(self.b, z, i, u);
        let t = self.increment(s, i, 128);
        let v = t.last();
        let w = z.pair(u, y).renewed();
        assert(w.y == y);
        assert(poised(v, i + 1));
        assert(d.b.active(v, i + 1));
        let ids = r.ids();
        assert forall|k: int| 0 <= k < 128 implies {
            &&& lane_agrees(#[trigger] u.threads[k], v.threads[k], ids)
            &&& outside_ids(u.ideal_regs[k], v.ideal_regs[k], ids)
        } by {
            assert(lane_agrees(u.threads[k], y.threads[k], ids));
            assert(outside_ids(u.ideal_regs[k], y.ideal_regs[k], ids));
            assert(v.threads[k] == advance(y.threads[k]));
        }
        assert(d.preserved(w.pair(u, v)));
        assert(self.matched(u, t, w.e, i + 1));
    }

    pub proof fn match_prefix(self, s: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.p, s),
        ensures
            exists|t: Seq<CtaState>, e: Epoch, i: nat| #[trigger] self.matched(s.last(), t, e, i),
        decreases s.len(),
    {
        reveal(cta_prefix);
        if s.len() == 1 {
            self.initial(s);
            return;
        }
        let a = s.drop_last();
        let x = a.last();
        let u = s.last();
        self.drop(s);
        self.match_prefix(a);
        let (t, e, i) = choose|t: Seq<CtaState>, e: Epoch, i: nat| #[trigger]
            self.matched(x, t, e, i);
        let y = t.last();
        let z = Sync { e, x, y };
        let d = self.d;
        let b = self.b;
        lemma_cta_step_preserves_well_formed(
            &b.s,
            &b.l,
            &b.inp,
            b.svc,
            b.c,
            b.place(),
            d.a.lines,
            b.ctx,
            x,
            u,
        );
        let m = Move { b, d, z, u, i };
        m.simulate();
        if exists|p: (CtaState, Epoch, nat)| #[trigger] m.follows(p) {
            let p = choose|p: (CtaState, Epoch, nat)| #[trigger] m.follows(p);
            let (v, f, k) = p;
            self.push(t, v);
            assert(self.matched(u, t.push(v), f, k));
        } else {
            self.extra(x, t, e, i, u);
            let (s2, f) = choose|s2: Seq<CtaState>, f: Epoch| #[trigger]
                self.matched(u, s2, f, i + 1);
        }
    }

    pub proof fn all_prefixes(self, s: Seq<CtaState>)
        requires
            self.valid(),
            self.prefix(self.p, s),
        ensures
            self.b.safe(self.d.a, s.last()),
            live(self.b, self.d.a, s.last()),
    {
        self.match_prefix(s);
        let x = s.last();
        let (t, e, i) = choose|t: Seq<CtaState>, e: Epoch, i: nat| #[trigger]
            self.matched(x, t, e, i);
        let y = t.last();
        let z = Sync { e, x, y };
        let d = self.d;
        let b = self.b;
        z.reverse(d, i);
        d.reverse();
        assert(b.safe(d.b, y));
        safety(b, d.flip(), z.flip(), i);
        let ext = choose|ext: Seq<CtaState>| #[trigger] b.extension(d.b, y, ext);
        self.safe_path(t, ext);
        reveal(cta_state_safe);
        continuation(b, d.flip(), z.flip(), i, ext);
    }
}

} // verus!
