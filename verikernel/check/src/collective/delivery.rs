//! Realize the peer contract using the releases and polls in the logs.
use super::cell::*;
use super::history::*;
use super::image::*;
use super::journal::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::satisfaction::peer::*;
use vstd::prelude::*;

verus! {

impl Scene {
    pub open spec fn flags(self) -> spec_fn(nat, nat) -> int {
        |c: nat, q: nat| self.flag(c as int, q as int).addr(&self.layout)
    }

    pub open spec fn releases(self) -> spec_fn(nat, nat) -> SysLoc {
        |c: nat, q: nat| at(c as int, self.plan.release(c as int, q as int))
    }

    pub open spec fn polls(self) -> spec_fn(nat, nat) -> Seq<SysLoc> {
        |q: nat, c: nat| Seq::new(4, |t: int| at(q as int, self.plan.probe(q as int, c as int, t)))
    }

    pub open spec fn clean(self) -> bool {
        forall|c: nat, q: nat|
            c < self.n() && q < self.n() && c != q ==> epoch_mailbox_clean(
                self.init(),
                #[trigger] self.flags()(c, q),
                self.plan.epoch.word as int,
            )
    }

    pub open spec fn delivered(self, h: SysHistory) -> bool {
        let n = self.n() as nat;
        let word = self.plan.epoch.word as int;
        &&& self.clean()
        &&& fair_poll_delivery(h, n, self.flags(), word, self.releases(), self.polls(), self.delay)
        &&& forall|q: nat| q < n ==> #[trigger] round(self.delay, q, n) < 4
        &&& exchange_completes(h, n, word, self.releases(), self.polls(), self.delay)
    }
}

pub(super) proof fn clean(a: Scene)
    requires
        a.valid(),
    ensures
        a.clean(),
{
    assert forall|c: nat, q: nat| c < a.n() && q < a.n() && c != q implies epoch_mailbox_clean(
        a.init(),
        #[trigger] a.flags()(c, q),
        a.plan.epoch.word as int,
    ) by {
        let cell = a.flag(c as int, q as int);
        lemma_cell(&a.layout, cell);
        lemma_image(a, cell);
        assert(a.initial(cell) == a.prior);
    }
}

proof fn unique(s: History, c: int, q: int)
    requires
        s.valid(),
        pair(s.a.plan, c, q),
    ensures
        unique_epoch_release(
            s.h(),
            c,
            s.a.flags()(c as nat, q as nat),
            s.a.plan.epoch.word as int,
            s.rel(c, q),
        ),
{
    positions(s, c, q, 3);
    let h = s.h();
    let r = s.rel(c, q);
    lookup(s, r);
    assert forall|x: SysLoc|
        present(h, x) && x != r && (#[trigger] access(h, x)).event.is_write implies !byte_overlaps(
        access(h, x).event,
        access(h, r).event,
    ) by {
        if byte_overlaps(access(h, x).event, access(h, r).event) {
            one_writer(s, x, r);
        }
    }
}

proof fn bound(a: Scene, q: nat, count: nat)
    requires
        a.valid(),
        q < a.n(),
        count <= a.n(),
    ensures
        round(a.delay, q, count) < 4,
    decreases count,
{
    if count > 0 {
        bound(a, q, (count - 1) as nat);
        assert((a.delay)(q, (count - 1) as nat) < 4);
    }
}

pub proof fn delivery(s: History, run: SysExecution)
    requires
        s.valid(),
        run.h == s.h(),
        run.init == s.a.init(),
        execution_consistent(run),
    ensures
        s.a.delivered(run.h),
{
    let a = s.a;
    let n = a.n() as nat;
    let h = run.h;
    let f = a.flags();
    let w = a.plan.epoch.word as int;
    let r = a.releases();
    let z = a.polls();
    clean(a);
    assert forall|c: nat, q: nat| c < n && q < n && c != q implies unique_epoch_release(
        h,
        c as int,
        f(c, q),
        w,
        #[trigger] r(c, q),
    ) by {
        unique(s, c as int, q as int);
    }
    assert(all_ranks_released(h, n, f, w, r));
    assert forall|q: nat, c: nat, t: nat| q < n && c < n && q != c && t < z(q, c).len() implies {
        let x = #[trigger] z(q, c)[t as int];
        &&& x.rank == q && is_acquire_u32(h, x, f(c, q))
        &&& t >= (a.delay)(q, c) ==> access(h, x).stamp >= access(h, r(c, q)).stamp
    } by {
        positions(s, c as int, q as int, t as int);
        lookup(s, z(q, c)[t as int]);
    }
    assert forall|q: nat| q < n implies #[trigger] round(a.delay, q, n) < 4 by {
        bound(a, q, n);
    }
    assert forall|q: nat, c: nat| #![trigger z(q,c)] q < n && c < n && q != c implies round(
        a.delay,
        q,
        n,
    ) < z(q, c).len() by {}
    assert(fair_poll_delivery(h, n, f, w, r, z, a.delay));
    crate::model_proofs::peer::lemma_exchange_completes(run, f, w, r, z, a.delay);
}

} // verus!
