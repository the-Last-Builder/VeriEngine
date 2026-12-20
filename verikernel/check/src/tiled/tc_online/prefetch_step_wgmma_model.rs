//! Concrete fence, commit and wait states and the common warpgroup frame.
use super::prefetch_inv::*;
use super::prefetch_step_wgmma_input::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn rows(self) -> Set<int> {
        retired_wgmma_rows(self.pre.pending_wgmmas, 0, self.pre.next_wgmma_group[0])
    }

    pub(super) open spec fn wait(self) -> bool {
        self.pc() == pf_comp_bounds(&self.plan).1
    }

    pub(super) open spec fn fence(self) -> bool {
        self.pc() == pf_comp_bounds(&self.plan).0
    }

    pub(super) open spec fn commit(self) -> bool {
        self.pc() == self.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc
    }

    /// Advance all participants and join their clocks before recording the operation.
    pub(super) open spec fn sync_post(self) -> CtaState {
        let pre = self.pre;
        let n = pre.threads.len();
        let pc = self.pc();
        let vc = vclock_join_range(pre.vclock, 0, 128, n);
        let acq = tma_acq_join_range(pre.tma_acquired, 0, 128);
        let clk = vc[0] + 1;
        let vc_after = vc.update(0, clk);
        let next = CtaState {
            threads: Seq::new(
                n,
                |t: int|
                    if 0 <= t < 128 {
                        spec_with_pc(pre.threads[t], pc + 1)
                    } else {
                        pre.threads[t]
                    },
            ),
            vclock: Seq::new(
                n,
                |t: int|
                    if 0 <= t < 128 {
                        vc_after
                    } else {
                        pre.vclock[t]
                    },
            ),
            tma_acquired: Seq::new(
                n,
                |t: int|
                    if 0 <= t < 128 {
                        acq
                    } else {
                        pre.tma_acquired[t]
                    },
            ),
            ..pre
        };
        let gid = pre.next_wgmma_group[0];
        let pending = pre.pending_wgmmas;
        if self.fence() {
            CtaState {
                wgmma_seen_fence: pre.wgmma_seen_fence.update(0, true),
                wgmma_unfenced_f: pre.wgmma_unfenced_f.update(0, Set::empty()),
                wgmma_unfenced_r: pre.wgmma_unfenced_r.update(0, Set::empty()),
                ..next
            }
        } else if self.commit() {
            CtaState {
                pending_wgmmas: Seq::new(
                    pending.len(),
                    |i: int|
                        if pending[i].warpgroup == 0nat && pending[i].group_id is None {
                            PendingWgmma { group_id: Some(gid), ..pending[i] }
                        } else {
                            pending[i]
                        },
                ),
                next_wgmma_group: pre.next_wgmma_group.update(0, gid + 1),
                ..next
            }
        } else {
            let rt = wgmma_retire_threads(pending, 0, gid, pre.threads);
            CtaState {
                threads: Seq::new(
                    n,
                    |t: int|
                        if 0 <= t < 128 {
                            spec_with_pc(rt[t], pc + 1)
                        } else {
                            rt[t]
                        },
                ),
                ideal_regs: wgmma_retire_ideals(pending, 0, gid, pre.ideal_regs),
                smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, self.rows(), 0, clk),
                pending_wgmmas: pending.filter(|pw: PendingWgmma| !wgmma_is_retired(pw, 0, gid)),
                ..next
            }
        }
    }

    pub(super) open spec fn frame(self, post: CtaState) -> bool {
        let pre = self.pre;
        &&& cta_state_shapes(post, 128)
        &&& post.events == pre.events && post.global_ideal == pre.global_ideal
        &&& post.packed_regs == pre.packed_regs
        &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
        &&& post.smem_last_write == pre.smem_last_write
        &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
        &&& post.smem_tma_sync == pre.smem_tma_sync
        &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
        &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock
        &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma
        &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
        &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
        &&& post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history
        &&& post.wg_branch_history == pre.wg_branch_history
        &&& (forall|u: int, r: int|
            0 <= u < 128 && 0 <= r < 128 ==> post.vclock[u][r] >= pre.vclock[u][r])
        &&& (forall|u: int, mb: int, ep: nat|
            0 <= u < 128 && #[trigger] tma_has_acquired(pre.tma_acquired[u], mb, ep)
                ==> tma_has_acquired(post.tma_acquired[u], mb, ep))
        &&& if self.wait() {
            post.smem_last_reads == record_smem_reads_rows(
                pre.smem_last_reads,
                self.rows(),
                0,
                post.vclock[0][0],
            )
        } else {
            &&& post.smem_last_reads == pre.smem_last_reads
            &&& post.ideal_regs == pre.ideal_regs
            &&& (forall|u: int|
                0 <= u < 128 ==> (#[trigger] post.threads[u]) == spec_with_pc(
                    pre.threads[u],
                    self.pc() + 1,
                ))
        }
    }
}

proof fn lemma_sync_line(x: PfWg)
    requires
        x.input(),
    ensures
        pf_comp_bounds(&x.plan).0 < x.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc < pf_comp_bounds(
            &x.plan,
        ).1,
        x.fence() ==> x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaFence,
        }),
        x.commit() ==> x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaCommitGroup,
        }),
        x.wait() ==> x.se.lines[x.pc() as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
        }),
{
    reveal(super::prefetch_plan_body::pf_compute_valid);
}

proof fn lemma_retire_len(
    pending: Seq<PendingWgmma>,
    gid: nat,
    iv: Seq<Map<u32, verimath_model::analysis::Cut>>,
)
    ensures
        wgmma_retire_ideals(pending, 0, gid, iv).len() == iv.len(),
    decreases pending.len(),
{
    reveal_with_fuel(wgmma_retire_ideals, 2);
    if pending.len() > 0 {
        lemma_retire_len(pending.drop_last(), gid, iv);
    }
}

pub(super) proof fn lemma_wg_sync(x: PfWg)
    requires
        x.input(),
        x.fence() || x.commit() || x.wait(),
    ensures
        x.step(x.sync_post()),
        forall|post: CtaState| #[trigger] x.step(post) ==> post == x.sync_post(),
        x.frame(x.sync_post()),
{
    lemma_sync_line(x);
    let pre = x.pre;
    let post = x.sync_post();
    let gid = pre.next_wgmma_group[0];
    assert((if gid > 0 {
        (gid - 0) as nat
    } else {
        0nat
    }) == gid);
    assert forall|t: int| 0 <= t < 128 implies {
        let th = #[trigger] pre.threads.subrange(0, 128)[t];
        th.pc == x.pc() && pre.wg_branch_history[t] == pre.wg_branch_history[0]
    } by {
        assert(pre.threads.subrange(0, 128)[t] == pre.threads[t]);
    }
    assert(pre.threads.len() == 128 && x.pc() < x.se.lines.len());
    assert(post.threads.len() == 128);
    assert(post.vclock.len() == 128);
    assert(post.tma_acquired.len() == 128);
    assert(post.ideal_regs.len() == 128) by {
        if x.wait() {
            lemma_retire_len(pre.pending_wgmmas, gid, pre.ideal_regs);
        }
    }
    assert forall|p2: CtaState| #[trigger] x.step(p2) implies p2 == post by {
        reveal(cta_step_warpgroup);
    }
    if x.fence() {
        assert(x.step(post)) by {
            reveal(cta_step_warpgroup);
        }
    } else if x.commit() {
        assert(x.step(post)) by {
            reveal(cta_step_warpgroup);
        }
    } else {
        assert(x.step(post)) by {
            reveal(cta_step_warpgroup);
        }
    }
    lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.vclock[u]).len() == 128 by {}
    assert(cta_state_shapes(post, 128));
    assert(x.wait() ==> post.smem_last_reads == record_smem_reads_rows(
        pre.smem_last_reads,
        x.rows(),
        0,
        post.vclock[0][0],
    ));
    assert forall|u: int, r: int| 0 <= u < 128 && 0 <= r < 128 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, u, r);
    }
    assert forall|u: int, mb: int, ep: nat|
        0 <= u < 128 && #[trigger] tma_has_acquired(
            pre.tma_acquired[u],
            mb,
            ep,
        ) implies tma_has_acquired(post.tma_acquired[u], mb, ep) by {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, 128, u, mb);
    }
}

pub(super) proof fn lemma_wg_wf(x: PfWg, post: CtaState)
    requires
        x.input(),
        x.step(post),
        x.frame(post),
    ensures
        x.cta(post),
        cta_threads_well_formed(post),
{
    let se = x.se;
    let rc = se.rc;
    assert(x.cta(post)) by {
        reveal(cta_step);
    }
    lemma_cta_step_preserves_well_formed(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        x.pre,
        post,
    );
}

} // verus!
