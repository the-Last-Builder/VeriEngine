//! Synchronization metadata retained by barriers and shared-memory reads.
use super::timeline::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

// A warpgroup retirement records its leader's tick. Every member observes
// that tick after convergence, even if the two executions retire different
// subsets of rows at this instruction.
pub open spec fn visible_reads(a: Map<int, Map<nat, nat>>, clock: nat) -> bool {
    forall|i: int, r: nat|
        a.dom().contains(i) && #[trigger] a[i].dom().contains(r) ==> r == 0 && a[i][r] <= clock
}

pub proof fn record(a: Map<int, Map<nat, nat>>, clock: nat, s: Set<int>)
    requires
        visible_reads(a, clock),
    ensures
        visible_reads(record_smem_reads_rows(a, s, 0, clock), clock),
{
    let b = record_smem_reads_rows(a, s, 0, clock);
    assert forall|i: int, r: nat| b.dom().contains(i) && #[trigger] b[i].dom().contains(r) implies r
        == 0 && b[i][r] <= clock by {
        if !byte_in_rows16(s, i) || r != 0 {
            assert(a[i].dom().contains(r));
        }
    }
}

pub proof fn enlarge(a: Map<int, Map<nat, nat>>, old: nat, new: nat)
    requires
        visible_reads(a, old),
        old <= new,
    ensures
        visible_reads(a, new),
{
}

pub ghost struct Interval {
    pub e: Epoch,
    pub x: nat,
    pub y: nat,
}

impl Interval {
    pub open spec fn stamp(self, r: int, a: nat, b: nat) -> bool {
        self.e.stamp(r, a, b) && (r == 0 ==> a <= self.x && b <= self.y)
    }

    pub open spec fn snapshot(self, a: Seq<nat>, b: Seq<nat>) -> bool {
        self.e.saved(a, b) && a[0] <= self.x && b[0] <= self.y
    }

    pub open spec fn phases(
        self,
        a: Map<(int, nat), Seq<nat>>,
        b: Map<(int, nat), Seq<nat>>,
    ) -> bool {
        &&& a.dom() == b.dom()
        &&& forall|i: (int, nat)| a.dom().contains(i) ==> #[trigger] self.snapshot(a[i], b[i])
    }

    pub open spec fn releases(self, o: Map<int, nat>, a: Map<int, nat>, b: Map<int, nat>) -> bool {
        &&& a.dom() == b.dom()
        &&& forall|i: int| #[trigger]
            a.dom().contains(i) ==> o.dom().contains(i) && self.stamp(o[i] as int, a[i], b[i])
    }

    pub open spec fn reads(self, a: Map<int, Map<nat, nat>>, b: Map<int, Map<nat, nat>>) -> bool {
        &&& visible_reads(a, self.e.a) && visible_reads(a, self.x)
        &&& visible_reads(b, self.e.b) && visible_reads(b, self.y)
    }

    pub open spec fn contains(self, u: Interval) -> bool {
        &&& u.x <= self.x && u.y <= self.y
        &&& u.e == self.e || (u.x <= self.e.a && u.y <= self.e.b)
    }

    pub proof fn keep(self, u: Interval, x: CtaState, y: CtaState)
        requires
            self.contains(u),
            u.phases(x.barrier_phase_vclock, y.barrier_phase_vclock),
            u.reads(x.smem_last_reads, y.smem_last_reads),
            u.releases(x.barrier_init_owner, x.barrier_release_clock, y.barrier_release_clock),
        ensures
            self.phases(x.barrier_phase_vclock, y.barrier_phase_vclock),
            self.reads(x.smem_last_reads, y.smem_last_reads),
            self.releases(x.barrier_init_owner, x.barrier_release_clock, y.barrier_release_clock),
    {
        let a = x.barrier_phase_vclock;
        let b = y.barrier_phase_vclock;
        assert forall|i: (int, nat)| a.dom().contains(i) implies #[trigger] self.snapshot(
            a[i],
            b[i],
        ) by {
            assert(u.snapshot(a[i], b[i]));
            assert forall|r: int| 0 <= r < 128 implies #[trigger] self.e.stamp(
                r,
                a[i][r],
                b[i][r],
            ) by {
                assert(u.e.stamp(r, a[i][r], b[i][r]));
            }
        }
        let o = x.barrier_init_owner;
        let a = x.barrier_release_clock;
        let b = y.barrier_release_clock;
        assert forall|i: int| #[trigger] a.dom().contains(i) implies o.dom().contains(i)
            && self.stamp(o[i] as int, a[i], b[i]) by {
            assert(u.stamp(o[i] as int, a[i], b[i]));
        }
        let a = x.smem_last_reads;
        let b = y.smem_last_reads;
        enlarge(a, u.x, self.x);
        enlarge(b, u.y, self.y);
        if self.e != u.e {
            enlarge(a, u.x, self.e.a);
            enlarge(b, u.y, self.e.b);
        }
    }
}

} // verus!
