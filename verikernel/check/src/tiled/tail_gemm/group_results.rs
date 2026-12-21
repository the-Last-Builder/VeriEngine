//! Preservation of the shared accumulator contract on both issue paths.
use super::group_frame::*;
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

pub open spec fn issued_tile(r: Ring, q: PendingWgmma) -> bool {
    &&& q.warpgroup == 0 && q.group_id is None && q.n_dim == r.width() as u32
    &&& q.d_reg_ids == r.ids()
    &&& q.result_words.len() == 128 && q.result_ideals.len() == 128
    &&& forall|t: int|
        0 <= t < 128 ==> (#[trigger] q.result_words[t]).dom() == r.ids() && q.result_ideals[t].dom()
            == r.ids()
}

impl Ring {
    pub proof fn append(self, x: CtaState, i: nat, q: PendingWgmma)
        requires
            self.valid(),
            self.active(x, i),
            self.issue(i),
            issued_tile(self, q),
            cta_state_shapes(x, 128),
        ensures
            self.active(issued(x, i, q), i + 1),
            poised(issued(x, i, q), i + 1),
            cta_state_shapes(issued(x, i, q), 128),
    {
        synchronize(x, i);
        let w = issued(x, i, q);
        let n = x.next_wgmma_group[0];
        let old = x.pending_wgmmas;
        let a = w.pending_wgmmas;
        assert(a.last() == q);
        assert forall|h: int| 0 <= h < a.len() implies self.item(#[trigger] a[h], n) by {
            if h < old.len() {
                assert(a[h] == old[h]);
            } else {
                assert(a[h] == q);
            }
        }
        if old.len() > 0 {
            assert(a[0] == old[0]);
        }
        assert(self.queue(a, n, i + 1));
        assert(poised(w, i + 1));
    }
}

pub proof fn advance_registers(x: CtaState, y: CtaState, i: nat, d: Set<u32>, first: bool)
    requires
        registers_agree(
            x,
            y,
            if first {
                Set::empty()
            } else {
                d
            },
        ),
        cta_state_shapes(x, 128),
        cta_state_shapes(y, 128),
    ensures
        registers_agree(advance_all(x, i), advance_all(y, i), d),
{
    let u = advance_all(x, i);
    let v = advance_all(y, i);
    let a = if first {
        Set::empty()
    } else {
        d
    };
    assert forall|t: int| 0 <= t < 128 implies {
        &&& lane_agrees(#[trigger] u.threads[t], v.threads[t], d)
        &&& outside_ids(u.ideal_regs[t], v.ideal_regs[t], d)
    } by {
        assert(lane_agrees(x.threads[t], y.threads[t], a));
        assert(outside_ids(x.ideal_regs[t], y.ideal_regs[t], a));
    }
}

impl Group {
    pub proof fn transfer(self)
        requires
            self.valid(),
        ensures
            self.b.warpgroup(self.d.b, self.z.y, self.result(), self.pc),
            self.d.synced(self.z.pair(self.u, self.result()), self.pc + 1),
    {
        self.frame();
        self.product();
        self.witness_transfer();
        self.d.constants();
        let i = self.pc;
        let x = self.z.x;
        let y = self.z.y;
        let r = self.d.a;
        let q = self.u.pending_wgmmas.last();
        assert(issued_tile(r, q));
        r.append(x, i, q);
        self.d.b.append(y, i, q);
        self.z.collective(true);
        synchronize(x, i);
        synchronize(y, i);
        advance_registers(x, y, i, r.ids(), i == r.entry());
        let v = self.result();
        assert(v.pending_wgmmas.last() == q);
        assert(self.d.preserved(self.z.pair(self.u, v)));
    }
}

} // verus!
