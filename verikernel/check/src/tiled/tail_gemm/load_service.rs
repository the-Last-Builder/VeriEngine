//! TMA byte-credit service can interleave arbitrarily with both schedules.
//! Completion clears the same span of read timestamps in both executions.
use super::simulation::*;
use vstd::set_lib::*;

verus! {

pub ghost struct Chunk {
    pub idx: int,
    pub bytes: u32,
    pub reads: Seq<MemoryEvent>,
}

impl Chunk {
    pub open spec fn step(self, b: Block, x: CtaState, u: CtaState) -> bool {
        cta_step_tma_service(&b.s, &b.l, &b.inp, b.ctx, x, u, self.idx, self.bytes, self.reads)
    }
}

pub open spec fn cleared(y: CtaState, span: Set<int>) -> Map<int, Map<nat, nat>> {
    Map::new(y.smem_last_reads.dom().difference(span), |a: int| y.smem_last_reads[a])
}

proof fn clear(x: CtaState, span: Set<int>, n: nat)
    requires
        super::timestamps::visible_reads(x.smem_last_reads, n),
    ensures
        super::timestamps::visible_reads(cleared(x, span), n),
{
    let m = cleared(x, span);
    assert forall|a: int, r: nat| m.dom().contains(a) && #[trigger] m[a].dom().contains(r) implies r
        == 0 && m[a][r] <= n by {
        assert(x.smem_last_reads[a].dom().contains(r));
    }
}

impl Sync {
    pub proof fn clear(self, span: Set<int>)
        requires
            self.valid(),
        ensures
            self.period().reads(cleared(self.x, span), cleared(self.y, span)),
    {
        clear(self.x, span, self.e.a);
        clear(self.x, span, self.period().x);
        clear(self.y, span, self.e.b);
        clear(self.y, span, self.period().y);
    }
}

impl Chunk {
    pub open spec fn stable(self, x: CtaState, u: CtaState) -> bool {
        &&& x.threads == u.threads && x.vclock == u.vclock && x.tma_acquired == u.tma_acquired
        &&& x.wg_branch_history == u.wg_branch_history && x.ideal_regs == u.ideal_regs
        &&& x.pending_wgmmas == u.pending_wgmmas && x.next_wgmma_group == u.next_wgmma_group
    }

    #[verifier::rlimit(55)]
    proof fn service(self, b: Block, d: Change, z: Sync, u: CtaState) -> (v: CtaState)
        requires
            d.preserved(z),
            cta_state_shapes(u, 128),
            self.step(b, z.x, u),
            forall|t: int| 0 <= t < 128 ==> (#[trigger] z.x.threads[t]).mem == z.y.threads[t].mem,
        ensures
            self.step(b, z.y, v),
            self.stable(z.x, u),
            self.stable(z.y, v),
            d.preserved(z.pair(u, v)),
    {
        hide(super::timestamps::visible_reads);
        hide(super::timestamps::Interval::reads);
        let x = z.x;
        let y = z.y;
        reveal(cta_step_tma_service);
        let ld = x.pending_loads[self.idx];
        let t = ld.issuer as int;
        assert(0 <= t < 128);
        assert(y.threads[t].mem == x.threads[t].mem);
        let span = set_int_range(ld.smem_addr, ld.smem_addr + ld.total_bytes);
        let done = self.bytes == ld.remaining_bytes;
        let reads = if done {
            cleared(y, span)
        } else {
            y.smem_last_reads
        };
        let v = CtaState {
            threads: y.threads,
            pending_wgmmas: y.pending_wgmmas,
            next_wgmma_group: y.next_wgmma_group,
            ideal_regs: y.ideal_regs,
            vclock: y.vclock,
            barrier_phase_vclock: y.barrier_phase_vclock,
            barrier_release_clock: y.barrier_release_clock,
            smem_last_reads: reads,
            ..u
        };
        assert(u.barriers.dom() =~= x.barriers.dom());
        if done {
            assert(u.smem_last_write.dom().is_empty());
            assert(u.smem_last_reads == cleared(x, span));
            z.clear(span);
        }
        assert forall|i: int| 0 <= i < u.pending_loads.len() implies (
        #[trigger] u.pending_loads[i]).issuer < 128 by {
            if done && i >= self.idx {
                assert(u.pending_loads[i] == x.pending_loads[i + 1]);
            } else if i == self.idx {
                assert(u.pending_loads[i].issuer == ld.issuer);
            } else {
                assert(u.pending_loads[i] == x.pending_loads[i]);
            }
        }
        assert(z.pair(u, v).valid());
        z.pair(u, v).shapes();
        assert(self.step(b, y, v));
        v
    }

    pub proof fn transfer(self, b: Block, d: Change, z: Sync, u: CtaState, i: nat)
        requires
            d.related(z, i),
            cta_state_shapes(u, 128),
            self.step(b, z.x, u),
        ensures
            exists|v: CtaState| #[trigger]
                self.step(b, z.y, v) && d.related(z.pair(u, v), i) && (d.synced(z, i) ==> d.synced(
                    z.pair(u, v),
                    i,
                )),
    {
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] z.x.threads[t]).mem
            == z.y.threads[t].mem by {
            if i != 0 {
                let ids = if i == d.a.entry() {
                    Set::empty()
                } else {
                    d.a.ids()
                };
                assert(super::inflight::lane_agrees(z.x.threads[t], z.y.threads[t], ids));
            }
        }
        let v = self.service(b, d, z, u);
        assert(d.related(z.pair(u, v), i));
    }
}

} // verus!
