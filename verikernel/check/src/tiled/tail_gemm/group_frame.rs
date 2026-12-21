//! Match each asynchronous issue at its physical program counter. The
//! peer state may have retired a proper prefix of the source queue.
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

pub ghost struct Group {
    pub b: Block,
    pub d: Change,
    pub z: Sync,
    pub u: CtaState,
    pub pc: nat,
}

impl Group {
    pub open spec fn valid(self) -> bool {
        &&& self.d.valid() && self.d.synced(self.z, self.pc)
        &&& self.d.a.issue(self.pc)
        &&& self.b.warpgroup(self.d.a, self.z.x, self.u, self.pc)
    }

    pub open spec fn result(self) -> CtaState {
        issued(self.z.y, self.pc, self.u.pending_wgmmas.last())
    }

    pub open spec fn framed(self) -> bool {
        let x = self.z.x;
        let y = self.z.y;
        let i = self.pc;
        let r = self.d.a;
        let op = r.at(i)->Inst_inst;
        &&& r.inside(i) && i < r.lines.len()
        &&& self.d.b.at(i) == r.at(i) && update(r.at(i), r.first())
        &&& self.d.pending(self.z, i) && poised(x, i) && poised(y, i)
        &&& (forall|t: int|
            0 <= t < 128 ==> {
                &&& (#[trigger] x.threads[t]).rd == y.threads[t].rd
                &&& x.threads[t].f.len() == y.threads[t].f.len()
            })
        &&& i == r.entry() ==> x.threads == y.threads && x.ideal_regs == y.ideal_regs
        &&& wgmma_d_regs(op).len() == wgmma_n_dim(op) / 2 && wgmma_n_dim(op) % 8 == 0
        &&& self.u == issued(x, i, self.u.pending_wgmmas.last())
    }
}

// The first issue of a tile starts after a drain. Every subsequent issue
// can obtain its accumulator directly from the latest pending result.
pub proof fn complete(x: CtaState, y: CtaState, pc: nat)
    requires
        cta_state_shapes(x, 128),
        cta_state_shapes(y, 128),
        registers_agree(x, y, Set::empty()),
        poised(x, pc),
        poised(y, pc),
    ensures
        x.threads == y.threads,
        x.ideal_regs == y.ideal_regs,
{
    let d = Set::<u32>::empty();
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[t]) == y.threads[t]
        && x.ideal_regs[t] == y.ideal_regs[t] by {
        assert(lane_agrees(x.threads[t], y.threads[t], d));
        assert(outside_ids(x.ideal_regs[t], y.ideal_regs[t], d));
        assert(x.threads[t].f =~= y.threads[t].f);
        let a = x.ideal_regs[t];
        let b = y.ideal_regs[t];
        assert forall|j: u32| #[trigger] a.dom().contains(j) == b.dom().contains(j) by {
            assert(a.get(j) == b.get(j));
        }
        assert forall|j: u32| a.dom().contains(j) implies #[trigger] a[j] == b[j] by {
            assert(a.get(j) == b.get(j));
        }
        assert(a =~= b);
    }
    assert(x.threads =~= y.threads);
    assert forall|t: int| 0 <= t < 128 implies #[trigger] x.ideal_regs[t] == y.ideal_regs[t] by {
        assert(x.threads[t] == y.threads[t]);
    }
    assert(x.ideal_regs =~= y.ideal_regs);
}

impl Group {
    #[verifier::rlimit(28)]
    pub proof fn frame(self)
        requires
            self.valid(),
        ensures
            self.framed(),
    {
        let i = self.pc;
        let x = self.z.x;
        let y = self.z.y;
        let r = self.d.a;
        assert(r.site(i));
        let ids = if i == r.entry() {
            Set::empty()
        } else {
            r.ids()
        };
        if i == r.entry() {
            complete(x, y, i);
        }
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[t]).rd == y.threads[t].rd
            && x.threads[t].f.len() == y.threads[t].f.len() by {
            assert(lane_agrees(x.threads[t], y.threads[t], ids));
        }
        reveal(cta_step_warpgroup);
        let u = self.u;
        assert(u.pending_wgmmas == x.pending_wgmmas.push(u.pending_wgmmas.last()));
        assert(u.threads =~= registers(x, i));
        assert(u.vclock =~= clocks(x));
        assert(u.tma_acquired =~= acquired(x));
    }

    pub proof fn descriptors(self, r: Reg64)
        requires
            self.valid(),
            self.framed(),
        ensures
            forall|t: int|
                0 <= t < 128 ==> #[trigger] spec_current_rd(self.z.y.threads[t], r)
                    == spec_current_rd(self.z.x.threads[t], r),
    {
        assert forall|t: int| 0 <= t < 128 implies #[trigger] spec_current_rd(
            self.z.y.threads[t],
            r,
        ) == spec_current_rd(self.z.x.threads[t], r) by {
            assert(self.z.x.threads[t].rd == self.z.y.threads[t].rd);
        }
    }
}

} // verus!
