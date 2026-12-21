//! Match two CTA clocks across extra commits and a partial wait.
//! Only component zero changes at a warpgroup collective. Saved timestamps
//! before the last rendezvous are visible to every thread in both executions.
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub ghost struct Epoch {
    pub a: nat,
    pub b: nat,
}

impl Epoch {
    pub open spec fn live(self, x: nat, y: nat) -> bool {
        x >= self.a && y >= self.b && x - self.a == y - self.b
    }

    pub open spec fn stamp(self, r: int, x: nat, y: nat) -> bool {
        if r == 0 {
            (x <= self.a && y <= self.b) || self.live(x, y)
        } else {
            x == y
        }
    }

    pub open spec fn saved(self, x: Seq<nat>, y: Seq<nat>) -> bool {
        &&& x.len() == 128 && y.len() == 128
        &&& forall|i: int| 0 <= i < 128 ==> #[trigger] self.stamp(i, x[i], y[i])
    }

    pub open spec fn current(self, x: Seq<nat>, y: Seq<nat>) -> bool {
        self.saved(x, y) && self.live(x[0], y[0])
    }

    pub open spec fn rows(self, x: Seq<Seq<nat>>, y: Seq<Seq<nat>>) -> bool {
        &&& x.len() == 128 && y.len() == 128
        &&& forall|t: int| 0 <= t < 128 ==> #[trigger] self.current(x[t], y[t])
    }

    pub proof fn visible(self, x: Seq<nat>, y: Seq<nat>, r: int, a: nat, b: nat)
        requires
            self.current(x, y),
            0 <= r < 128,
            self.stamp(r, a, b),
        ensures
            x[r] >= a <==> y[r] >= b,
    {
        assert(self.stamp(r, x[r], y[r]));
    }

    pub proof fn tick(self, x: Seq<nat>, y: Seq<nat>, t: int)
        requires
            self.current(x, y),
            0 <= t < 128,
        ensures
            self.current(vclock_tick(x, t), vclock_tick(y, t)),
            self.stamp(t, x[t] + 1, y[t] + 1),
    {
        assert(self.stamp(t, x[t], y[t]));
        assert forall|i: int| 0 <= i < 128 implies #[trigger] self.stamp(
            i,
            vclock_tick(x, t)[i],
            vclock_tick(y, t)[i],
        ) by {
            assert(self.stamp(i, x[i], y[i]));
        }
    }

    pub proof fn merge(self, x: Seq<nat>, y: Seq<nat>, u: Seq<nat>, v: Seq<nat>)
        requires
            self.current(x, y),
            self.saved(u, v),
        ensures
            self.current(vclock_max_two(x, u), vclock_max_two(y, v)),
            self.current(vclock_max_two(u, x), vclock_max_two(v, y)),
    {
        assert(self.stamp(0, u[0], v[0]));
        assert forall|i: int| 0 <= i < 128 implies #[trigger] self.stamp(
            i,
            vclock_max_two(x, u)[i],
            vclock_max_two(y, v)[i],
        ) by {
            assert(self.stamp(i, x[i], y[i]));
            assert(self.stamp(i, u[i], v[i]));
        }
        assert(vclock_max_two(x, u) =~= vclock_max_two(u, x));
        assert(vclock_max_two(y, v) =~= vclock_max_two(v, y));
    }

    pub proof fn join(self, x: Seq<Seq<nat>>, y: Seq<Seq<nat>>, n: int)
        requires
            self.rows(x, y),
            0 < n <= 128,
        ensures
            self.current(vclock_join_range(x, 0, n, 128), vclock_join_range(y, 0, n, 128)),
        decreases n,
    {
        assert(self.current(x[n - 1], y[n - 1]));
        if n > 1 {
            self.join(x, y, n - 1);
            self.merge(
                x[n - 1],
                y[n - 1],
                vclock_join_range(x, 0, n - 1, 128),
                vclock_join_range(y, 0, n - 1, 128),
            );
        }
    }
}

pub proof fn uniform_join(x: Seq<Seq<nat>>, y: Seq<Map<int, nat>>, n: int)
    requires
        x.len() == 128,
        y.len() == 128,
        0 < n <= 128,
        x[0].len() == 128,
        forall|i: int| 0 <= i < 128 ==> #[trigger] x[i] == x[0],
        forall|i: int| 0 <= i < 128 ==> #[trigger] y[i] == y[0],
    ensures
        vclock_join_range(x, 0, n, 128) == x[0],
        tma_acq_join_range(y, 0, n) == y[0],
    decreases n,
{
    if n > 1 {
        uniform_join(x, y, n - 1);
        assert(x[n - 1] == x[0] && y[n - 1] == y[0]);
        assert(vclock_max_two(x[0], x[0]) =~= x[0]);
        assert(map_max_nat(y[0], y[0]) =~= y[0]);
    }
}

} // verus!
