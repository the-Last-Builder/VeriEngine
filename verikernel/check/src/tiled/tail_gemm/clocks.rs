//! The leader's own clock bounds every saved component zero, so a new
//! common epoch can start whenever the whole warpgroup has just committed.
use super::timeline::*;
use super::timestamps::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub ghost struct Sync {
    pub e: Epoch,
    pub x: CtaState,
    pub y: CtaState,
}

impl Sync {
    pub open spec fn period(self) -> Interval {
        Interval { e: self.e, x: self.x.vclock[0][0], y: self.y.vclock[0][0] }
    }

    pub open spec fn control(self) -> bool {
        &&& self.x.barriers.dom() == self.y.barriers.dom()
        &&& self.x.barrier_init_owner == self.y.barrier_init_owner
        &&& self.x.barrier_released == self.y.barrier_released
        &&& self.x.barrier_init_owner.dom() == self.x.barriers.dom()
        &&& self.x.barrier_release_clock.dom().subset_of(self.x.barriers.dom())
    }

    pub open spec fn current(self) -> bool {
        let x = self.x.vclock;
        let y = self.y.vclock;
        &&& self.e.rows(x, y)
        &&& forall|t: int| 0 <= t < 128 ==> #[trigger] self.period().snapshot(x[t], y[t])
    }

    pub open spec fn saved(self) -> bool {
        let s = self.period();
        &&& s.phases(self.x.barrier_phase_vclock, self.y.barrier_phase_vclock)
        &&& s.reads(self.x.smem_last_reads, self.y.smem_last_reads)
        &&& s.releases(
            self.x.barrier_init_owner,
            self.x.barrier_release_clock,
            self.y.barrier_release_clock,
        )
    }

    pub open spec fn valid(self) -> bool {
        self.current() && self.control() && self.saved()
    }

    pub open spec fn with_rows(self, x: Seq<Seq<nat>>, y: Seq<Seq<nat>>) -> Self {
        Sync { x: CtaState { vclock: x, ..self.x }, y: CtaState { vclock: y, ..self.y }, ..self }
    }

    pub open spec fn updated(self, t: int, x: Seq<nat>, y: Seq<nat>) -> Self {
        self.with_rows(
            self.x.vclock.update(t, vclock_tick(x, t)),
            self.y.vclock.update(t, vclock_tick(y, t)),
        )
    }

    pub proof fn update(self, t: int, x: Seq<nat>, y: Seq<nat>)
        requires
            self.valid(),
            0 <= t < 128,
            self.e.current(x, y),
            self.period().snapshot(x, y),
            t == 0 ==> x[0] == self.period().x && y[0] == self.period().y,
        ensures
            self.updated(t, x, y).valid(),
            self.updated(t, x, y).period().contains(self.period()),
    {
        let z = self.updated(t, x, y);
        self.e.tick(x, y, t);
        assert(z.period().contains(self.period()));
        z.period().keep(self.period(), self.x, self.y);
        assert forall|i: int| 0 <= i < 128 implies #[trigger] self.e.current(
            z.x.vclock[i],
            z.y.vclock[i],
        ) by {
            if i != t {
                assert(self.e.current(self.x.vclock[i], self.y.vclock[i]));
            }
        }
        assert forall|i: int| 0 <= i < 128 implies #[trigger] z.period().snapshot(
            z.x.vclock[i],
            z.y.vclock[i],
        ) by {
            if i != t {
                assert(self.period().snapshot(self.x.vclock[i], self.y.vclock[i]));
            }
        }
    }

    pub proof fn visible(self, t: int, a: int)
        requires
            self.valid(),
            0 <= t < 128,
            barrier_visible_to(self.x, t, a),
        ensures
            barrier_visible_to(self.y, t, a),
    {
        let r = self.x.barrier_init_owner[a] as int;
        assert(self.e.current(self.x.vclock[t], self.y.vclock[t]));
        self.e.visible(
            self.x.vclock[t],
            self.y.vclock[t],
            r,
            self.x.barrier_release_clock[a],
            self.y.barrier_release_clock[a],
        );
    }

    pub proof fn writable(self, t: int, a: int)
        requires
            self.valid(),
            0 <= t < 128,
            smem_byte_writable(self.x.vclock[t], self.x.tma_acquired[t], self.x, a, true),
            self.x.tma_acquired == self.y.tma_acquired,
            self.y.smem_last_write.dom().is_empty(),
            self.x.smem_tma_sync == self.y.smem_tma_sync,
            self.x.smem_unpublished_generic == self.y.smem_unpublished_generic,
        ensures
            smem_byte_writable(self.y.vclock[t], self.y.tma_acquired[t], self.y, a, true),
    {
        let x = self.x;
        let y = self.y;
        assert(self.e.current(x.vclock[t], y.vclock[t]));
        if y.smem_last_reads.dom().contains(a) {
            assert forall|r: nat| #[trigger] y.smem_last_reads[a].dom().contains(r) implies (
            r as int) < y.vclock[t].len() && y.vclock[t][r as int] >= y.smem_last_reads[a][r] by {
                assert(r == 0 && y.smem_last_reads[a][r] <= self.e.b);
            }
        }
    }
}

} // verus!
