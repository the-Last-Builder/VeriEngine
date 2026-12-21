//! Full-CTA and warpgroup joins, including the extra tick by the leader.
use super::clocks::*;
use super::timeline::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn joined(x: CtaState) -> Seq<nat> {
    vclock_join_range(x.vclock, 0, 128, 128)
}

pub open spec fn collective_clock(x: CtaState, group: bool) -> Seq<Seq<nat>> {
    Seq::new(
        128,
        |t: int|
            vclock_tick(
                joined(x),
                if group {
                    0
                } else {
                    t
                },
            ),
    )
}

pub proof fn leader_max(x: Seq<Seq<nat>>, n: int)
    requires
        x.len() == 128,
        0 < n <= 128,
        forall|i: int| 0 <= i < 128 ==> (#[trigger] x[i]).len() == 128 && x[i][0] <= x[0][0],
    ensures
        vclock_join_range(x, 0, n, 128).len() == 128,
        vclock_join_range(x, 0, n, 128)[0] == x[0][0],
    decreases n,
{
    if n > 1 {
        assert(x[n - 1][0] <= x[0][0]);
        leader_max(x, n - 1);
    }
}

impl Sync {
    pub open spec fn collective_clock(self, group: bool) -> Self {
        self.with_rows(collective_clock(self.x, group), collective_clock(self.y, group))
    }

    pub proof fn collective(self, group: bool)
        requires
            self.valid(),
        ensures
            self.collective_clock(group).valid(),
            self.collective_clock(group).period().x == joined(self.x)[0] + 1,
            self.collective_clock(group).period().y == joined(self.y)[0] + 1,
            self.e.live(joined(self.x)[0] + 1, joined(self.y)[0] + 1),
    {
        let x = self.x;
        let y = self.y;
        let z = self.collective_clock(group);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.vclock[t]).len() == 128
            && x.vclock[t][0] <= x.vclock[0][0] by {
            assert(self.period().snapshot(x.vclock[t], y.vclock[t]));
        }
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] y.vclock[t]).len() == 128
            && y.vclock[t][0] <= y.vclock[0][0] by {
            assert(self.period().snapshot(x.vclock[t], y.vclock[t]));
        }
        leader_max(x.vclock, 128);
        leader_max(y.vclock, 128);
        self.e.join(x.vclock, y.vclock, 128);
        z.period().keep(self.period(), x, y);
        assert forall|i: int| 0 <= i < 128 implies #[trigger] self.e.current(
            z.x.vclock[i],
            z.y.vclock[i],
        ) by {
            self.e.tick(
                joined(x),
                joined(y),
                if group {
                    0
                } else {
                    i
                },
            );
        }
        assert forall|i: int| 0 <= i < 128 implies #[trigger] z.period().snapshot(
            z.x.vclock[i],
            z.y.vclock[i],
        ) by {
            assert(self.e.current(z.x.vclock[i], z.y.vclock[i]));
        }
    }

    /// The extra warpgroup wait observes no new information after commit.
    /// The reference and scheduled clocks may progress in either order.
    pub open spec fn renewed(self) -> Self {
        Sync { e: Epoch { a: self.x.vclock[0][0], b: self.y.vclock[0][0] }, ..self }
    }

    // One or both executions synchronize the entire CTA. All previously
    // visible reads remain visible at the new common boundary.
    pub proof fn renew(self, a: bool, b: bool)
        requires
            self.valid(),
            forall|t: int| 0 <= t < 128 ==> #[trigger] self.x.vclock[t] == self.x.vclock[0],
            forall|t: int| 0 <= t < 128 ==> #[trigger] self.y.vclock[t] == self.y.vclock[0],
        ensures
            self.with_rows(
                if a {
                    collective_clock(self.x, true)
                } else {
                    self.x.vclock
                },
                if b {
                    collective_clock(self.y, true)
                } else {
                    self.y.vclock
                },
            ).renewed().valid(),
    {
        let x = self.x;
        let y = self.y;
        let u = if a {
            collective_clock(x, true)
        } else {
            x.vclock
        };
        let v = if b {
            collective_clock(y, true)
        } else {
            y.vclock
        };
        let z = self.with_rows(u, v).renewed();
        let a = Seq::new(128, |_: int| Map::<int, nat>::empty());
        assert(self.e.current(x.vclock[0], y.vclock[0]));
        uniform_join(x.vclock, a, 128);
        uniform_join(y.vclock, a, 128);
        z.period().keep(self.period(), x, y);
        assert forall|t: int| 0 <= t < 128 implies #[trigger] z.e.current(
            z.x.vclock[t],
            z.y.vclock[t],
        ) by {
            assert forall|i: int| 0 <= i < 128 implies #[trigger] z.e.stamp(
                i,
                z.x.vclock[t][i],
                z.y.vclock[t][i],
            ) by {
                assert(self.e.stamp(i, x.vclock[0][i], y.vclock[0][i]));
            }
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] z.period().snapshot(
            z.x.vclock[t],
            z.y.vclock[t],
        ) by {
            assert(z.e.current(z.x.vclock[t], z.y.vclock[t]));
        }
    }
}

} // verus!
