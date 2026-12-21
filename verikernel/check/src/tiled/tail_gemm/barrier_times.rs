//! Barrier initialization, release fences and phase-specific clock joins.
use super::clocks::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

pub open spec fn init(x: CtaState, t: int, a: int, b: phase::Phase) -> CtaState {
    CtaState {
        barriers: x.barriers.insert(a, b),
        barrier_init_owner: x.barrier_init_owner.insert(a, t as nat),
        barrier_released: x.barrier_released.insert(a, false),
        ..x
    }
}

pub open spec fn fence(x: CtaState, t: int) -> CtaState {
    CtaState {
        barrier_released: next_barrier_released(x, t),
        barrier_release_clock: next_barrier_release_clock(x, t, x.vclock[t][t] + 1),
        vclock: x.vclock.update(t, vclock_tick(x.vclock[t], t)),
        ..x
    }
}

pub open spec fn previous(x: CtaState, k: (int, nat)) -> Seq<nat> {
    if x.barrier_phase_vclock.dom().contains(k) {
        x.barrier_phase_vclock[k]
    } else {
        Seq::new(128, |_: int| 0nat)
    }
}

pub open spec fn receive(x: CtaState, t: int, k: (int, nat)) -> Seq<nat> {
    if x.barrier_phase_vclock.dom().contains(k) {
        vclock_max_two(x.vclock[t], x.barrier_phase_vclock[k])
    } else {
        x.vclock[t]
    }
}

pub open spec fn arrive(x: CtaState, t: int, k: (int, nat)) -> CtaState {
    CtaState {
        barrier_phase_vclock: x.barrier_phase_vclock.insert(
            k,
            vclock_max_two(previous(x, k), x.vclock[t]),
        ),
        vclock: x.vclock.update(t, vclock_tick(x.vclock[t], t)),
        ..x
    }
}

impl Sync {
    pub proof fn init(self, t: int, a: int, b: phase::Phase)
        requires
            self.valid(),
            0 <= t < 128,
            !self.x.barriers.dom().contains(a),
        ensures
            (Sync { x: init(self.x, t, a, b), y: init(self.y, t, a, b), ..self }).valid(),
    {
        let u = self.period();
        let o = self.x.barrier_init_owner.insert(a, t as nat);
        let c = self.x.barrier_release_clock;
        let d = self.y.barrier_release_clock;
        assert forall|i: int| #[trigger] c.dom().contains(i) implies o.dom().contains(i) && u.stamp(
            o[i] as int,
            c[i],
            d[i],
        ) by {
            assert(i != a);
        }
    }

    pub proof fn fence(self, t: int)
        requires
            self.valid(),
            0 <= t < 128,
        ensures
            (Sync { x: fence(self.x, t), y: fence(self.y, t), ..self }).valid(),
    {
        let x = self.x;
        let y = self.y;
        let z = Sync { x: fence(x, t), y: fence(y, t), ..self };
        assert(self.e.current(x.vclock[t], y.vclock[t]));
        assert(self.period().snapshot(x.vclock[t], y.vclock[t]));
        self.update(t, x.vclock[t], y.vclock[t]);
        self.e.tick(x.vclock[t], y.vclock[t], t);
        let o = x.barrier_init_owner;
        let c = z.x.barrier_release_clock;
        let d = z.y.barrier_release_clock;
        assert forall|i: int| #[trigger] c.dom().contains(i) implies o.dom().contains(i)
            && z.period().stamp(o[i] as int, c[i], d[i]) by {
            if x.barrier_release_clock.dom().contains(i) {
                assert(z.period().stamp(
                    o[i] as int,
                    x.barrier_release_clock[i],
                    y.barrier_release_clock[i],
                ));
            }
        }
    }

    pub proof fn merge_phase(self, t: int, k: (int, nat))
        requires
            self.valid(),
            0 <= t < 128,
        ensures
            self.updated(t, receive(self.x, t, k), receive(self.y, t, k)).valid(),
            (Sync { x: arrive(self.x, t, k), y: arrive(self.y, t, k), ..self }).valid(),
    {
        let x = self.x;
        let y = self.y;
        let u = previous(x, k);
        let v = previous(y, k);
        assert(self.e.current(x.vclock[t], y.vclock[t]));
        assert(self.period().snapshot(x.vclock[t], y.vclock[t]));
        if x.barrier_phase_vclock.dom().contains(k) {
            assert(self.period().snapshot(x.barrier_phase_vclock[k], y.barrier_phase_vclock[k]));
        } else {
            assert forall|r: int| 0 <= r < 128 implies #[trigger] self.e.stamp(r, u[r], v[r]) by {}
        }
        self.e.merge(x.vclock[t], y.vclock[t], u, v);
        self.update(t, receive(x, t, k), receive(y, t, k));
        self.update(t, x.vclock[t], y.vclock[t]);
        let z = Sync { x: arrive(x, t, k), y: arrive(y, t, k), ..self };
        let c = z.x.barrier_phase_vclock;
        let d = z.y.barrier_phase_vclock;
        assert forall|i: (int, nat)| c.dom().contains(i) implies #[trigger] z.period().snapshot(
            c[i],
            d[i],
        ) by {
            if i != k {
                assert(z.period().snapshot(x.barrier_phase_vclock[i], y.barrier_phase_vclock[i]));
            }
        }
    }
}

} // verus!
