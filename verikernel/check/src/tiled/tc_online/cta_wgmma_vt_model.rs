//! Pure model-level unpack and constructive pack lemmas for Hopper `V -> V_T`,
//! `BarSync`, `FenceProxyAsyncSharedCta`, and `MbarrierArrive` steps, isolated
//! from `TcOnlinePlan` and `tc_inv_*` for fast SMT solving.
pub use super::cta_wgmma_vt_store_model::*;
pub use super::cta_wgmma_vt_sync_model::*;
use super::cta_exec_ctrl::*;
use crate::model_proofs::warp_matrix::matrix as wm_proofs;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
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
    pub open spec fn n(self) -> nat { self.contexts.len() }

    pub open spec fn step_warp(self, pre: CtaState, post: CtaState, gw: int, pc: nat) -> bool {
        cta_step_warp(&self.l, self.svc, self.c, self.place, self.lines, self.contexts, pre, post, gw, pc)
    }

    pub open spec fn warp_state(self, st: CtaState, gw: int) -> rounds::WarpState {
        let leader = 32 * gw;
        rounds::WarpState {
            threads: st.threads.subrange(leader, leader + 32),
            ideals: Seq::new(32, |l: int| verikernel_model::ideal::IdealValues {
                regs: st.ideal_regs[leader + l],
                words: st.global_ideal,
            }),
            traces: st.events.subrange(leader, leader + 32),
        }
    }
}

pub(super) proof fn lemma_warp_mark_lengths(pre: CtaState, leader: int, inst: KernelInst)
    ensures
        mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst).len() == pre.wgmma_unfenced_f.len(),
        mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst).len() == pre.wgmma_unfenced_r.len(),
{}

proof fn lemma_loaded_wf(s: ThreadState, shared: Map<int, u16>, r: Seq<int>, dst_r4: [Reg32; 4], l: int)
    requires
        dst_r4[0].id < s.r.len() && dst_r4[1].id < s.r.len() && dst_r4[2].id < s.r.len() && dst_r4[3].id < s.r.len(),
    ensures
        ({
            let s1 = warp_mat::loaded(s, shared, r, dst_r4, false, l);
            &&& s1.pc == s.pc + 1 && s1.mem == s.mem && s1.rd == s.rd && s1.f == s.f && s1.h == s.h && s1.p == s.p
            &&& s1.r.len() == s.r.len()
            &&& (spec_state_well_formed(s) ==> spec_state_well_formed(s1))
            &&& (forall|id: u32| (id as int) < s.r.len() && id != dst_r4[0].id && id != dst_r4[1].id
                && id != dst_r4[2].id && id != dst_r4[3].id ==> s1.r[id as int] == s.r[id as int])
        }),
{
    let w0 = warp_mat::packed(shared, r, false, l, 0);
    let w1 = warp_mat::packed(shared, r, false, l, 1);
    let w2 = warp_mat::packed(shared, r, false, l, 2);
    let w3 = warp_mat::packed(shared, r, false, l, 3);
    assert(0 <= w0 <= u32::MAX as int && 0 <= w1 <= u32::MAX as int
        && 0 <= w2 <= u32::MAX as int && 0 <= w3 <= u32::MAX as int);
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
        forall|p: int| 0 <= p < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw_pc.0 + p], args.1) == Ok(args.2[p]),
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
    ensures
        ({
            let leader = 32 * gw_pc.0;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
            let clk_w = vc_w[leader] + 1;
            &&& (forall|t: int| 0 <= t < env.n() && !(leader <= t < leader + 32) ==>
                (#[trigger] post.threads[t]) == pre.threads[t] && post.packed_regs[t] == pre.packed_regs[t])
            &&& (forall|l: int|
                #![trigger post.threads[leader + l]]
                0 <= l < 32 ==> {
                let t = leader + l;
                let th = post.threads[t];
                &&& pre.threads[t].pc == gw_pc.1 && th.pc == gw_pc.1 + 1
                &&& th.mem == pre.threads[t].mem && th.rd == pre.threads[t].rd && th.f == pre.threads[t].f
                &&& th.h == pre.threads[t].h && th.p == pre.threads[t].p && th.r.len() == pre.threads[t].r.len()
                &&& (spec_state_well_formed(pre.threads[t]) ==> spec_state_well_formed(th))
                &&& (forall|id: u32| (id as int) < pre.threads[t].r.len() && id != args.0[0].id && id != args.0[1].id
                    && id != args.0[2].id && id != args.0[3].id ==> th.r[id as int] == pre.threads[t].r[id as int])
                &&& (forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
                    && k.0 != args.0[2].id && k.0 != args.0[3].id ==>
                    (#[trigger] post.packed_regs[t].get(k)) == pre.packed_regs[t].get(k))
                &&& post.vclock[t][leader] == clk_w
            })
            &&& post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, int_seq_set(args.2), leader as nat, clk_w)
            &&& (forall|t: int, u: int| 0 <= t < env.n() && 0 <= u < env.n() ==> post.vclock[t][u] >= pre.vclock[t][u])
            &&& (forall|t: int, mb: int| 0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
                post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb])
            &&& post.ideal_regs == pre.ideal_regs && post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas
            &&& post.next_bulk_group == pre.next_bulk_group && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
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
    assert forall|l: int|
        #![trigger post.threads[leader + l]]
        0 <= l < 32 implies {
        let t = leader + l;
        let th = post.threads[t];
        &&& pre.threads[t].pc == gw_pc.1 && th.pc == gw_pc.1 + 1
        &&& th.mem == pre.threads[t].mem && th.rd == pre.threads[t].rd && th.f == pre.threads[t].f
        &&& th.h == pre.threads[t].h && th.p == pre.threads[t].p && th.r.len() == pre.threads[t].r.len()
        &&& (spec_state_well_formed(pre.threads[t]) ==> spec_state_well_formed(th))
        &&& (forall|id: u32| (id as int) < pre.threads[t].r.len() && id != args.0[0].id && id != args.0[1].id
            && id != args.0[2].id && id != args.0[3].id ==> th.r[id as int] == pre.threads[t].r[id as int])
    } by {
        assert(w_pre[l] == pre.threads[leader + l] && w_post[l] == post.threads[leader + l]);
        assert(w_post[l] == warp_mat::loaded(w_pre[l], smem_halves(pre.smem), r, args.0, false, l));
        lemma_loaded_wf(w_pre[l], smem_halves(pre.smem), r, args.0, l);
    }
    assert(post.ideal_regs =~= pre.ideal_regs) by {
        assert forall|t: int| 0 <= t < env.n() implies #[trigger] post.ideal_regs[t] == pre.ideal_regs[t] by {
            if leader <= t < leader + 32 {
                assert(w_post[t - leader] == post.threads[t]);
            } else {
                assert(post.threads[t] == pre.threads[t]);
            }
        }
    }
    assert forall|l: int| 0 <= l < 32 implies
        (forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
            && k.0 != args.0[2].id && k.0 != args.0[3].id ==>
            (#[trigger] post.packed_regs[leader + l].get(k)) == pre.packed_regs[leader + l].get(k))
        && (#[trigger] post.threads[leader + l]).pc == gw_pc.1 + 1 by {
        assert(w_post[l] == post.threads[leader + l]);
    }
    assert forall|t: int, u: int| 0 <= t < env.n() && 0 <= u < env.n() implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 32 { lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), t, u); }
    }
    assert forall|t: int, mb: int| 0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 32 { lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 32, t, mb); }
    }
}

/// Construct the per-lane ideal overrides for the four packed load results.
proof fn lemma_ld_ideals(pre: CtaState, leader: int, args: ([Reg32; 4], Reg32, Seq<int>))
    -> (packed: Seq<Map<(u32, int), Cut>>)
    requires
        0 <= leader && leader + 32 <= pre.packed_regs.len(), args.2.len() == 32,
        args.0[0].id != args.0[1].id && args.0[0].id != args.0[2].id && args.0[0].id != args.0[3].id
            && args.0[1].id != args.0[2].id && args.0[1].id != args.0[3].id && args.0[2].id != args.0[3].id,
        forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 ==>
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, #[trigger] (args.2[p] + 2 * c)) is Some,
    ensures
        packed.len() == pre.packed_regs.len(),
        forall|t: int| 0 <= t < packed.len() && !(leader <= t < leader + 32) ==> (#[trigger] packed[t]) == pre.packed_regs[t],
        forall|l: int| #![trigger packed[leader + l]] 0 <= l < 32 ==> {
            let r = args.2;
            &&& (forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
            && k.0 != args.0[2].id && k.0 != args.0[3].id ==>
            (#[trigger] packed[leader + l].get(k)) == pre.packed_regs[leader + l].get(k))
            &&& (forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==> {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
                && packed[leader + l].get((args.0[i].id, h)) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        })
        },
{
    hide(smem_ideal_typed);
    let r = args.2;
    let pk_lane = |l: int| -> Map<(u32, int), Cut> {
        let m0 = pre.packed_regs[leader + l];
        let d0 = args.0[0].id;
        let d1 = args.0[1].id;
        let d2 = args.0[2].id;
        let d3 = args.0[3].id;
        m0.insert((d0, 0int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 0, 0))->Some_0)
          .insert((d0, 1int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 0, 1))->Some_0)
          .insert((d1, 0int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 1, 0))->Some_0)
          .insert((d1, 1int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 1, 1))->Some_0)
          .insert((d2, 0int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 2, 0))->Some_0)
          .insert((d2, 1int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 2, 1))->Some_0)
          .insert((d3, 0int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 3, 0))->Some_0)
          .insert((d3, 1int), smem_ideal_typed(Storage::Bf16, pre.smem_ideal, warp_mat::matrix_addr(r, false, l, 3, 1))->Some_0)
    };
    let packed = Seq::new(pre.packed_regs.len(), |t: int| if leader <= t < leader + 32 { pk_lane(t - leader) } else { pre.packed_regs[t] });
    assert forall|l: int| #![trigger packed[leader + l]] 0 <= l < 32 implies {
        &&& (forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
            && k.0 != args.0[2].id && k.0 != args.0[3].id ==>
            (#[trigger] packed[leader + l].get(k)) == pre.packed_regs[leader + l].get(k))
        &&& (forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==> {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
                && packed[leader + l].get((args.0[i].id, h)) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        })
    } by {
        assert(packed[leader + l] == pk_lane(l));
        assert forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
            && k.0 != args.0[2].id && k.0 != args.0[3].id implies
            (#[trigger] packed[leader + l].get(k)) == pre.packed_regs[leader + l].get(k) by {}
        assert forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 implies {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
                && packed[leader + l].get((args.0[i].id, h)) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        } by {
            let (p, c) = warp_mat::matrix_coord(false, l, i, h);
            assert(0 <= p < 32 && 0 <= c < 8 && args.2[p] + 2 * c == warp_mat::matrix_addr(r, false, l, i, h));
        }
    }
    packed
}

proof fn lemma_ld_footprint(rows: Seq<int>, halves: Map<int, u16>)
    requires
        rows.len() == 32,
        forall|p: int| 0 <= p < 32 ==> (#[trigger] rows[p]) % 16 == 0,
        forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 ==> halves.dom().contains(#[trigger] (rows[p] + 2 * c)),
    ensures warp_mat::footprint(rows).subset_of(halves.dom()),
{
    assert forall|a: int| warp_mat::footprint(rows).contains(a) implies halves.dom().contains(a) by {
        let p = choose|p: int| 0 <= p < 32 && warp_mat::in_row(rows, p, a);
        let c = (a - rows[p]) / 2;
        assert(0 <= c < 8 && rows[p] + 2 * c == a);
    }
}

/// Pure model constructive pack of `LdMatrixX4B16 { trans: false }` on warp `gw_pc.0`.
pub proof fn lemma_model_ldmatrix_pack(
    env: VtWarpEnv,
    pre: CtaState,
    gw_pc: (int, nat),
    rid: u32,
    args: ([Reg32; 4], Reg32, Seq<int>),
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.n()),
        0 <= gw_pc.0 && 32 * gw_pc.0 + 32 <= env.n() && gw_pc.1 < env.lines.len(),
        args.2.len() == 32,
        env.lines[gw_pc.1 as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { dst_r4: args.0, addr_r: args.1, trans: false },
        }),
        placement::general_binding(&env.l, env.place, rid) is Some,
        warp_mat::valid_rows(placement::general_binding(&env.l, env.place, rid)->Some_0, env.warp_state(pre, gw_pc.0), args.1),
        warp_mat::destinations(env.warp_state(pre, gw_pc.0), args.0),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_pc.0 + l]).pc == gw_pc.1
            && spec_current_r(pre.threads[32 * gw_pc.0 + l], args.1) == Ok(args.2[l])
            && pre.warp_branch_history[32 * gw_pc.0 + l] == pre.warp_branch_history[32 * gw_pc.0]
            && wgmma_reg_hazard_free(pre.pending_wgmmas, 32 * gw_pc.0 + l, env.lines[gw_pc.1 as int]->Inst_inst),
        forall|p: int| 0 <= p < 32 ==> {
            let leader = 32 * gw_pc.0;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            &&& smem_free_of_pending_loads(pre.pending_loads, #[trigger] args.2[p], 16)
            &&& forall|a: int| args.2[p] <= a < args.2[p] + 16 ==> #[trigger] smem_byte_readable(vc_w, acq_w, pre, a, false)
        },
        forall|p: int, c: int| 0 <= p < 32 && 0 <= c < 8 ==> {
            let ma = #[trigger] (args.2[p] + 2 * c);
            smem_halves(pre.smem).dom().contains(ma) && smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
        },
    ensures
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
{
    hide(warp_mat::footprint);
    hide(warp_mat::matrix_addr);
    hide(smem_ideal_typed);
    hide(smem_halves);
    hide(mark_unfenced_f);
    hide(mark_unfenced_r);
    hide(wgmma_reg_hazard_free);
    hide(smem_free_of_pending_loads);
    hide(smem_byte_readable);
    hide(warp_mat::loaded);
    hide(record_smem_reads_rows);
    reveal(cta_step_warp);
    let leader = 32 * gw_pc.0;
    let inst = env.lines[gw_pc.1 as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = env.warp_state(pre, gw_pc.0);
    let r = warp_mat::rows(w_ws, args.1);
    let halves = smem_halves(pre.smem);
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), leader, leader);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    assert(r =~= args.2) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.2[p] by { assert(w_pre[p] == pre.threads[leader + p]); }
    }
    let packed = lemma_ld_ideals(pre, leader, args);
    let post = CtaState {
        threads: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { warp_mat::loaded(pre.threads[t], halves, r, args.0, false, t - leader) } else { pre.threads[t] }),
        packed_regs: packed,
        smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, int_seq_set(r), leader as nat, clk_w),
        vclock: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { acq_w } else { pre.tma_acquired[t] }),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst),
        ..pre
    };
    lemma_ld_footprint(r, halves);
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == gw_pc.1
        && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader] by {
        assert(w_pre[lane] == pre.threads[leader + lane]);
    }
    assert forall|t: int| leader <= t < leader + 32 implies
        #[trigger] wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst) by {
        assert(w_pre[t - leader] == pre.threads[leader + (t - leader)]);
    }
    lemma_warp_mark_lengths(pre, leader, inst);
    assert(cta_state_shapes(post, env.n()));
    let range = placement::general_binding(&env.l, env.place, rid)->Some_0;
    assert(placement::general_binding(&env.l, env.place, rid) == Some(range));
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.threads.subrange(leader, leader + 32)[l])
        == warp_mat::loaded(w_pre[l], halves, r, args.0, false, l)
        && w_pre[l].pc == gw_pc.1 && pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader]
        && (forall|k: (u32, int)| k.0 != args.0[0].id && k.0 != args.0[1].id
            && k.0 != args.0[2].id && k.0 != args.0[3].id ==>
            (#[trigger] post.packed_regs[leader + l].get(k)) == pre.packed_regs[leader + l].get(k))
        && (forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==> {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, l, i, h);
            smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
                && post.packed_regs[leader + l].get((args.0[i].id, h)) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma)
        }) by {
        assert(w_pre[l] == pre.threads[leader + l] && post.threads.subrange(leader, leader + 32)[l] == post.threads[leader + l]);
        super::cta_wgmma_seq::touch(packed[leader + l]);
    }
    post
}

} // verus!
