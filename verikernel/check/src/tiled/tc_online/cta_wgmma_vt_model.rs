//! Pure model-level unpack and constructive pack lemmas for Hopper `V -> V_T`,
//! `BarSync`, `FenceProxyAsyncSharedCta`, and `MbarrierArrive` steps, isolated
//! from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving.
use super::cta_exec_ctrl::*;
pub use super::cta_wgmma_vt_load_model::*;
pub use super::cta_wgmma_vt_store_model::*;
pub use super::cta_wgmma_vt_sync_model::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use vstd::prelude::*;

verus! {

/// Bundled immutable environment for pure warp-collective model lemmas (`<= 6` args).
pub ghost struct VtWarpEnv {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
}

impl VtWarpEnv {
    pub open spec fn n(self) -> nat {
        self.contexts.len()
    }

    pub open spec fn step_warp(self, pre: CtaState, post: CtaState, gw: int, pc: nat) -> bool {
        cta_step_warp(
            &self.l,
            self.svc,
            self.c,
            self.place,
            self.lines,
            self.contexts,
            pre,
            post,
            gw,
            pc,
        )
    }

    pub open spec fn warp_state(self, st: CtaState, gw: int) -> rounds::WarpState {
        let leader = 32 * gw;
        rounds::WarpState {
            threads: st.threads.subrange(leader, leader + 32),
            ideals: Seq::new(
                32,
                |l: int|
                    verikernel_model::ideal::IdealValues {
                        regs: st.ideal_regs[leader + l],
                        words: st.global_ideal,
                    },
            ),
            traces: st.events.subrange(leader, leader + 32),
        }
    }
}

pub(super) proof fn lemma_warp_mark_lengths(pre: CtaState, leader: int, inst: KernelInst)
    ensures
        mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst).len() == pre.wgmma_unfenced_f.len(),
        mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst).len() == pre.wgmma_unfenced_r.len(),
{
}

proof fn lemma_loaded_wf(
    s: ThreadState,
    shared: Map<int, u16>,
    r: Seq<int>,
    dst_r4: [Reg32; 4],
    l: int,
)
    requires
        dst_r4[0].id < s.r.len() && dst_r4[1].id < s.r.len() && dst_r4[2].id < s.r.len()
            && dst_r4[3].id < s.r.len(),
    ensures
        ({
            let s1 = warp_mat::loaded(s, shared, r, dst_r4, false, l);
            &&& s1.pc == s.pc + 1 && s1.mem == s.mem && s1.rd == s.rd && s1.f == s.f && s1.h == s.h
                && s1.p == s.p
            &&& s1.r.len() == s.r.len()
            &&& (spec_state_well_formed(s) ==> spec_state_well_formed(s1))
            &&& (forall|id: u32|
                (id as int) < s.r.len() && id != dst_r4[0].id && id != dst_r4[1].id && id
                    != dst_r4[2].id && id != dst_r4[3].id ==> s1.r[id as int] == s.r[id as int])
        }),
{
    let w0 = warp_mat::packed(shared, r, false, l, 0);
    let w1 = warp_mat::packed(shared, r, false, l, 1);
    let w2 = warp_mat::packed(shared, r, false, l, 2);
    let w3 = warp_mat::packed(shared, r, false, l, 3);
    assert(0 <= w0 <= u32::MAX as int && 0 <= w1 <= u32::MAX as int && 0 <= w2 <= u32::MAX as int
        && 0 <= w3 <= u32::MAX as int);
}

/// Pure model unpack of `LdMatrixX4B16 { trans: false }` on warp `gw_pc.0` at `gw_pc.1`.
pub proof fn lemma_model_ldmatrix_unpack(
    env: VtWarpEnv,
    pre: CtaState,
    post: CtaState,
    gw_pc: (int, nat),
    args: ([Reg32; 4], Reg32, Seq<int>),
)
    requires
        cta_state_shapes(pre, env.n()),
        0 <= gw_pc.0 && 32 * gw_pc.0 + 32 <= env.n() && gw_pc.1 < env.lines.len(),
        args.2.len() == 32,
        env.lines[gw_pc.1 as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { dst_r4: args.0, addr_r: args.1, trans: false },
        }),
        forall|p: int|
            0 <= p < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw_pc.0 + p], args.1) == Ok(
                args.2[p],
            ),
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
    ensures
        ({
            let leader = 32 * gw_pc.0;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
            let clk_w = vc_w[leader] + 1;
            &&& (forall|t: int|
                0 <= t < env.n() && !(leader <= t < leader + 32) ==> (#[trigger] post.threads[t])
                    == pre.threads[t] && post.packed_regs[t] == pre.packed_regs[t])
            &&& (forall|l: int|
                #![trigger post.threads[leader + l]]
                0 <= l < 32 ==> {
                    let t = leader + l;
                    let th = post.threads[t];
                    &&& pre.threads[t].pc == gw_pc.1 && th.pc == gw_pc.1 + 1
                    &&& th.mem == pre.threads[t].mem && th.rd == pre.threads[t].rd && th.f
                        == pre.threads[t].f
                    &&& th.h == pre.threads[t].h && th.p == pre.threads[t].p && th.r.len()
                        == pre.threads[t].r.len()
                    &&& (spec_state_well_formed(pre.threads[t]) ==> spec_state_well_formed(th))
                    &&& (forall|id: u32|
                        (id as int) < pre.threads[t].r.len() && id != args.0[0].id && id
                            != args.0[1].id && id != args.0[2].id && id != args.0[3].id ==> (
                        #[trigger] th.r[id as int]) == pre.threads[t].r[id as int])
                    &&& (forall|k: (u32, int)|
                        k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0
                            != args.0[3].id ==> (#[trigger] post.packed_regs[t].get(k))
                            == pre.packed_regs[t].get(k))
                    &&& post.vclock[t][leader] == clk_w
                })
            &&& post.smem_last_reads == record_smem_reads_rows(
                pre.smem_last_reads,
                int_seq_set(args.2),
                leader as nat,
                clk_w,
            )
            &&& (forall|t: int, u: int|
                0 <= t < env.n() && 0 <= u < env.n() ==> post.vclock[t][u] >= pre.vclock[t][u])
            &&& (forall|t: int, mb: int|
                0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                    ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                    >= pre.tma_acquired[t][mb])
            &&& post.ideal_regs == pre.ideal_regs && post.events == pre.events && post.global_ideal
                == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads
                == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas
            &&& post.next_bulk_group == pre.next_bulk_group && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f
            &&& post.wg_reg_cap == pre.wg_reg_cap
        }),
{
    hide(wgmma_reg_hazard_free);
    hide(smem_free_of_pending_loads);
    hide(smem_ideal_typed);
    hide(smem_byte_readable);
    hide(warp_mat::loaded);
    hide(record_smem_reads_rows);
    reveal(cta_step_warp);
    let leader = 32 * gw_pc.0;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, leader, env.lines[gw_pc.1 as int]->Inst_inst);
    let w_ws = env.warp_state(pre, gw_pc.0);
    let r = warp_mat::rows(w_ws, args.1);
    assert(r =~= args.2) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.2[p] by {
            assert(w_pre[p] == pre.threads[leader + p]);
        }
    }
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), leader, leader);
    assert forall|l: int| #![trigger post.threads[leader + l]] 0 <= l < 32 implies {
        let t = leader + l;
        let th = post.threads[t];
        &&& pre.threads[t].pc == gw_pc.1 && th.pc == gw_pc.1 + 1
        &&& th.mem == pre.threads[t].mem && th.rd == pre.threads[t].rd && th.f == pre.threads[t].f
        &&& th.h == pre.threads[t].h && th.p == pre.threads[t].p && th.r.len()
            == pre.threads[t].r.len()
        &&& (spec_state_well_formed(pre.threads[t]) ==> spec_state_well_formed(th))
        &&& (forall|id: u32|
            (id as int) < pre.threads[t].r.len() && id != args.0[0].id && id != args.0[1].id && id
                != args.0[2].id && id != args.0[3].id ==> (#[trigger] th.r[id as int])
                == pre.threads[t].r[id as int])
    } by {
        assert(w_pre[l] == pre.threads[leader + l] && w_post[l] == post.threads[leader + l]);
        assert(w_post[l] == warp_mat::loaded(w_pre[l], smem_halves(pre.smem), r, args.0, false, l));
        lemma_loaded_wf(w_pre[l], smem_halves(pre.smem), r, args.0, l);
    }
    assert(post.ideal_regs =~= pre.ideal_regs) by {
        assert forall|t: int| 0 <= t < env.n() implies #[trigger] post.ideal_regs[t]
            == pre.ideal_regs[t] by {
            if leader <= t < leader + 32 {
                assert(w_post[t - leader] == post.threads[t]);
            } else {
                assert(post.threads[t] == pre.threads[t]);
            }
        }
    }
    assert forall|l: int| 0 <= l < 32 implies (forall|k: (u32, int)|
        k.0 != args.0[0].id && k.0 != args.0[1].id && k.0 != args.0[2].id && k.0 != args.0[3].id
            ==> (#[trigger] post.packed_regs[leader + l].get(k)) == pre.packed_regs[leader + l].get(
            k,
        )) && (#[trigger] post.threads[leader + l]).pc == gw_pc.1 + 1 by {
        assert(w_post[l] == post.threads[leader + l]);
    }
    assert forall|t: int, u: int| 0 <= t < env.n() && 0 <= u < env.n() implies post.vclock[t][u]
        >= pre.vclock[t][u] by {
        if leader <= t < leader + 32 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), t, u);
        }
    }
    assert forall|t: int, mb: int|
        0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 32 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 32, t, mb);
        }
    }
}

} // verus!
