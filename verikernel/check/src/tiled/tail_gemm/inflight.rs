//! Schedule invariants for a single consumer warpgroup. Control can enter
//! the collective interval only through the fence, and leave only at drain.
use super::simulation::*;
use verimath_model::analysis::Cut;
verus! {

pub open spec fn uniform(x: CtaState) -> bool {
    &&& forall|i: int| 0 <= i < 128 ==> #[trigger] x.vclock[i] == x.vclock[0]
    &&& forall|i: int| 0 <= i < 128 ==> #[trigger] x.tma_acquired[i] == x.tma_acquired[0]
    &&& forall|i: int| 0 <= i < 128 ==> #[trigger] x.wg_branch_history[i] == x.wg_branch_history[0]
}

impl Ring {
    pub open spec fn outside(self, x: CtaState) -> bool {
        forall|i: int| 0 <= i < 128 ==> !self.inside((#[trigger] x.threads[i]).pc)
    }

    pub open spec fn legal(self, x: CtaState) -> bool {
        &&& x.pending_stores.len() == 0 && x.smem_last_write.dom().is_empty()
        &&& forall|k: int|
            0 <= k < x.pending_loads.len() ==> (#[trigger] x.pending_loads[k]).issuer < 128
    }

    pub open spec fn item(self, p: PendingWgmma, n: nat) -> bool {
        &&& p.warpgroup == 0 && p.n_dim == self.width() as u32
        &&& p.d_reg_ids == self.ids()
        &&& p.result_words.len() == 128 && p.result_ideals.len() == 128
        &&& forall|t: int|
            0 <= t < 128 ==> (#[trigger] p.result_words[t]).dom() == self.ids()
                && p.result_ideals[t].dom() == self.ids()
        &&& p.group_id is Some ==> p.group_id->Some_0 < n
    }

    // The early wait retires exactly one of two groups.
    pub open spec fn occupancy(self, q: Seq<PendingWgmma>, n: nat, i: nat) -> bool {
        let at = i - self.entry();
        let issued = if at == 0 {
            0int
        } else if at <= 2 {
            1int
        } else if at <= 5 {
            2int
        } else if at == 6 {
            3int
        } else {
            4int
        };
        &&& q.len() == issued - (if self.scheduled() && i > self.j {
            1int
        } else {
            0int
        })
        &&& self.scheduled() && (at == 2 || at == 3) ==> n > 0 && q[0].group_id == Some(
            (n - 1) as nat,
        )
        &&& self.scheduled() && at == 4 ==> n >= 2 && q[0].group_id == Some((n - 2) as nat)
        &&& at == 1 ==> q.last().group_id is None
    }

    /// Every pending record belongs to the same tile. At a wait, all
    /// records are committed and the newest belongs to the last commit.
    pub open spec fn queue(self, q: Seq<PendingWgmma>, n: nat, i: nat) -> bool {
        &&& q.len() == 0 <==> i == self.entry()
        &&& self.occupancy(q, n, i)
        &&& forall|h: int| 0 <= h < q.len() ==> self.item(#[trigger] q[h], n)
        &&& (i == self.k || self.scheduled() && i == self.j) ==> {
            &&& n > 0 && q.last().group_id == Some((n - 1) as nat)
            &&& forall|h: int| 0 <= h < q.len() ==> (#[trigger] q[h]).group_id is Some
        }
        &&& (i + 1 == self.j || i + 1 == self.k) ==> q.last().group_id is None
    }

    // While lifting a reference suffix, identities may lag behind the
    // corresponding scheduled commit or wait. They never cross an issue.
    pub open spec fn follows(self, k: nat, i: nat) -> bool {
        k == i || (!self.scheduled() && k < i && self.extra(k) && (k + 1 == i || (k + 1 == self.j
            && i == self.j + 1)))
    }

    pub open spec fn active(self, x: CtaState, i: nat) -> bool {
        &&& self.inside(i)
        &&& self.queue(x.pending_wgmmas, x.next_wgmma_group[0], i)
        &&& uniform(x)
        &&& forall|t: int| 0 <= t < 128 ==> self.follows((#[trigger] x.threads[t]).pc, i)
    }
}

pub open spec fn lane_agrees(x: ThreadState, y: ThreadState, ids: Set<u32>) -> bool {
    &&& y == ThreadState { pc: y.pc, f: y.f, ..x }
    &&& x.f.len() == y.f.len()
    &&& forall|j: int| 0 <= j < x.f.len() && !ids.contains(j as u32) ==> #[trigger] x.f[j] == y.f[j]
}

pub open spec fn outside_ids(x: Map<u32, Cut>, y: Map<u32, Cut>, ids: Set<u32>) -> bool {
    forall|j: u32| !ids.contains(j) ==> #[trigger] x.get(j) == y.get(j)
}

pub open spec fn registers_agree(x: CtaState, y: CtaState, d: Set<u32>) -> bool {
    forall|t: int|
        0 <= t < 128 ==> {
            &&& lane_agrees(#[trigger] x.threads[t], y.threads[t], d)
            &&& outside_ids(x.ideal_regs[t], y.ideal_regs[t], d)
        }
}

pub open spec fn forward(x: Seq<PendingWgmma>, y: Seq<PendingWgmma>) -> bool {
    &&& x.len() == 0 <==> y.len() == 0
    &&& x.len() > 0 ==> {
        &&& x.last().result_words == y.last().result_words
        &&& x.last().result_ideals == y.last().result_ideals
    }
}

impl Change {
    pub open spec fn preserved(self, z: Sync) -> bool {
        &&& z.valid() && common(z.x, z.y)
        &&& self.a.legal(z.x) && self.b.legal(z.y)
        &&& cta_state_shapes(z.x, 128) && cta_state_shapes(z.y, 128)
    }

    pub open spec fn exterior(self, z: Sync) -> bool {
        &&& self.preserved(z)
        &&& z.aligned()
        &&& self.a.outside(z.x) && self.b.outside(z.y)
    }

    pub open spec fn pending(self, z: Sync, i: nat) -> bool {
        &&& self.preserved(z)
        &&& self.a.active(z.x, i) && self.b.active(z.y, i)
        &&& forward(z.x.pending_wgmmas, z.y.pending_wgmmas)
        &&& registers_agree(
            z.x,
            z.y,
            if i == self.a.entry() {
                Set::empty()
            } else {
                self.a.ids()
            },
        )
    }

    pub open spec fn related(self, z: Sync, i: nat) -> bool {
        if i == 0 {
            self.exterior(z)
        } else {
            self.pending(z, i)
        }
    }

    pub open spec fn synced(self, z: Sync, i: nat) -> bool {
        self.related(z, i) && (i != 0 ==> poised(z.x, i) && poised(z.y, i))
    }

    pub proof fn constants(self)
        requires
            self.valid(),
        ensures
            self.a.first() == self.b.first(),
            self.a.width() == self.b.width(),
            self.a.ids() == self.b.ids(),
    {
        let i = self.a.entry();
        assert(self.a.at(i) == self.b.at(i));
    }

    pub proof fn poised(self, z: Sync, i: nat)
        requires
            self.valid(),
            self.related(z, i),
            self.a.scheduled(),
            i != 0,
        ensures
            poised(z.x, i),
            self.a.inside(i),
    {
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] z.x.threads[t]).pc == i by {
            assert(self.a.follows(z.x.threads[t].pc, i));
        }
    }
}

} // verus!
