//! Reverse a clock correspondence to lift safety and termination witnesses.
use super::simulation::*;

verus! {

impl Sync {
    pub proof fn reverse_clock(self)
        requires
            self.valid(),
        ensures
            self.flip().valid(),
            self.flip().flip() == self,
    {
        let u = self.period();
        let z = self.flip();
        let v = z.period();
        let x = self.x;
        let y = self.y;
        assert forall|t: int| 0 <= t < 128 implies #[trigger] z.e.current(
            y.vclock[t],
            x.vclock[t],
        ) by {
            assert(self.e.current(x.vclock[t], y.vclock[t]));
            assert forall|i: int| 0 <= i < 128 implies #[trigger] z.e.stamp(
                i,
                y.vclock[t][i],
                x.vclock[t][i],
            ) by {
                assert(self.e.stamp(i, x.vclock[t][i], y.vclock[t][i]));
            }
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] v.snapshot(
            y.vclock[t],
            x.vclock[t],
        ) by {
            assert(u.snapshot(x.vclock[t], y.vclock[t]));
            assert(z.e.current(y.vclock[t], x.vclock[t]));
        }
        let a = x.barrier_phase_vclock;
        let b = y.barrier_phase_vclock;
        assert forall|k: (int, nat)| b.dom().contains(k) implies #[trigger] v.snapshot(
            b[k],
            a[k],
        ) by {
            assert(u.snapshot(a[k], b[k]));
            assert forall|i: int| 0 <= i < 128 implies #[trigger] z.e.stamp(
                i,
                b[k][i],
                a[k][i],
            ) by {
                assert(self.e.stamp(i, a[k][i], b[k][i]));
            }
        }
        let o = y.barrier_init_owner;
        let a = x.barrier_release_clock;
        let b = y.barrier_release_clock;
        assert forall|i: int| #[trigger] b.dom().contains(i) implies o.dom().contains(i) && v.stamp(
            o[i] as int,
            b[i],
            a[i],
        ) by {
            assert(a.dom().contains(i));
        }

    }

    pub proof fn reverse(self, d: Change, i: nat)
        requires
            d.valid(),
            d.related(self, i),
        ensures
            d.flip().valid(),
            d.flip().related(self.flip(), i),
            self.flip().flip() == self,
            d.synced(self, i) ==> d.flip().synced(self.flip(), i),
    {
        self.reverse_clock();
        d.reverse();
        d.constants();
        if i != 0 {
            let x = self.x;
            let y = self.y;
            let s = if i == d.a.entry() {
                Set::empty()
            } else {
                d.a.ids()
            };
            assert forall|t: int| 0 <= t < 128 implies {
                &&& super::inflight::lane_agrees(#[trigger] y.threads[t], x.threads[t], s)
                &&& super::inflight::outside_ids(y.ideal_regs[t], x.ideal_regs[t], s)
            } by {
                assert(super::inflight::lane_agrees(x.threads[t], y.threads[t], s));
                assert(super::inflight::outside_ids(x.ideal_regs[t], y.ideal_regs[t], s));
            }
        }
    }

    pub proof fn terminal(self, d: Change, i: nat)
        requires
            d.valid(),
            d.related(self, i),
            cta_terminal(d.a.lines, self.x),
        ensures
            i == 0,
            cta_terminal(d.b.lines, self.y),
    {
        let pc = self.x.threads[0].pc;
        d.a.classify(pc);
        if i != 0 {
            assert(d.a.follows(pc, i));
            assert(false);
        }
        assert forall|t: int| 0 <= t < 128 implies {
            let th = #[trigger] self.y.threads[t];
            th.pc < d.b.lines.len() && d.b.lines[th.pc as int] is Ret
        } by {
            let pc = self.x.threads[t].pc;
            d.a.classify(pc);
            assert(d.a.at(pc) == d.b.at(pc));
        }
    }
}

} // verus!
