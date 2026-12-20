//! Warp store model and updates to shared memory.
use super::cta_exec_ctrl::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_vt_model::*;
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

/// Pure model unpack of `StMatrixX4B16 { trans: true }` on warp `gw_pc.0` at `gw_pc.1`.
pub proof fn lemma_model_stmatrix_unpack(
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
            inst: KernelInst::StMatrixX4B16 { addr_r: args.1, vals_r4: args.0, trans: true },
        }),
        forall|p: int| 0 <= p < 32 ==> spec_current_r(#[trigger] pre.threads[32 * gw_pc.0 + p], args.1) == Ok(args.2[p]),
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
    ensures
        ({
            let leader = 32 * gw_pc.0;
            let fp = warp_mat::footprint(args.2);
            let wb = fp.union(fp.map(|a: int| a + 1));
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
            let clk_w = vc_w[leader] + 1;
            &&& (forall|t: int| 0 <= t < env.n() ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
                spec_with_pc(pre.threads[t], gw_pc.1 + 1)
            } else { pre.threads[t] }))
            &&& (forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[leader + l]).pc == gw_pc.1 && post.vclock[leader + l][leader] == clk_w)
            &&& (forall|t: int, u: int| 0 <= t < env.n() && 0 <= u < env.n() ==> post.vclock[t][u] >= pre.vclock[t][u])
            &&& (forall|t: int, mb: int| 0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
                post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb])
            &&& (forall|a: int| #[trigger] wb.contains(a) ==> post.smem_last_write.get(a) == Some((leader as nat, clk_w))
                && !post.smem_last_reads.dom().contains(a) && !post.smem_tma_sync.dom().contains(a))
            &&& (forall|a: int| !wb.contains(a) ==> (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                && post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                && post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                && post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a))
            &&& (forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] warp_mat::matrix_addr(args.2, true, lane, i, h);
                &&& post.smem_unpublished_generic.get(ma) == Some((leader + lane) as nat)
                &&& post.smem_unpublished_generic.get(ma + 1) == Some((leader + lane) as nat)
            })
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.events == pre.events
            &&& post.global_ideal == pre.global_ideal && post.barriers == pre.barriers
            &&& post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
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
    hide(smem_byte_writable);
    hide(smem_free_of_pending_wgmma);
    hide(smem_free_of_unread_stores);
    hide(warp_mat::stored);
    reveal(cta_step_warp);
    let leader = 32 * gw_pc.0;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
    lemma_mark_unfenced_f_noop(pre.wgmma_unfenced_f, leader, env.lines[gw_pc.1 as int]->Inst_inst);
    let r = warp_mat::rows(env.warp_state(pre, gw_pc.0), args.1);
    assert(r =~= args.2) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.2[p] by { assert(w_pre[p] == pre.threads[leader + p]); }
    }
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), leader, leader);
    assert forall|t: int| 0 <= t < env.n() implies (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
        spec_with_pc(pre.threads[t], gw_pc.1 + 1)
    } else { pre.threads[t] }) by {
        if leader <= t < leader + 32 {
            assert(w_pre[t - leader] == pre.threads[t] && w_post[t - leader] == post.threads[t]);
        }
    }
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] pre.threads[leader + l]).pc == gw_pc.1 by {
        assert(w_pre[l] == pre.threads[leader + l]);
    }
    assert forall|t: int, u: int| 0 <= t < env.n() && 0 <= u < env.n() implies post.vclock[t][u] >= pre.vclock[t][u] by {
        if leader <= t < leader + 32 { lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), t, u); }
    }
    assert forall|t: int, mb: int| 0 <= t < env.n() && #[trigger] pre.tma_acquired[t].dom().contains(mb) implies
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb] by {
        if leader <= t < leader + 32 { lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 32, t, mb); }
    }
    let fp = warp_mat::footprint(args.2);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|a: int| !wb.contains(a) implies !fp.contains(a) && !fp.contains(a - 1) by {
        if fp.contains(a - 1) { assert(fp.map(|x: int| x + 1).contains(a)); }
    }
}

proof fn lemma_store_maps(
    env: VtWarpEnv,
    pre: CtaState,
    gw: int,
    rid: u32,
    args: ([Reg32; 4], Reg32, Seq<int>),
) -> (out: (Map<int, int>, Map<int, (Storage, Cut)>, Map<int, nat>))
    requires
        placement::general_binding(&env.l, env.place, rid) is Some,
        warp_mat::valid_rows(placement::general_binding(&env.l, env.place, rid)->Some_0, env.warp_state(pre, gw), args.1),
        warp_mat::disjoint_rows(args.2), args.2 == warp_mat::rows(env.warp_state(pre, gw), args.1),
        forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==>
            #[trigger] pre.packed_regs[32 * gw + l].dom().contains((args.0[i].id, h)),
    ensures
        ({
            let r = args.2;
            let fp = warp_mat::footprint(r);
            let next_halves = warp_mat::stored(env.warp_state(pre, gw), smem_halves(pre.smem), r, args.0, true);
            &&& (forall|a: int| #[trigger] fp.contains(a) ==> out.0.get(a) == Some((next_halves[a] % 256) as int)
                && out.0.get(a + 1) == Some((next_halves[a] / 256) as int))
            &&& (forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let ma = #[trigger] warp_mat::matrix_addr(r, true, lane, i, h);
                &&& out.1.get(ma) == Some((Storage::Bf16, pre.packed_regs[32 * gw + lane][(args.0[i].id, h)]))
                &&& out.1.get(ma + 1) is None
                &&& out.2.get(ma) == Some((32 * gw + lane) as nat)
                &&& out.2.get(ma + 1) == Some((32 * gw + lane) as nat)
            })
            &&& (forall|a: int| #![trigger out.0.get(a)] #![trigger out.1.get(a)] !fp.contains(a) && !fp.contains(a - 1) ==>
                out.0.get(a) == pre.smem.get(a) && out.1.get(a) == pre.smem_ideal.get(a)
                && out.2.get(a) == pre.smem_unpublished_generic.get(a))
        }),
{
    hide(warp_mat::stored);
    let range = placement::general_binding(&env.l, env.place, rid)->Some_0;
    let leader = 32 * gw;
    let w_ws = env.warp_state(pre, gw);
    let r = args.2;
    let fp = warp_mat::footprint(r);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r, args.0, true);
    let prov = |a: int| choose|p: int| 0 <= p < 32 && warp_mat::in_row(r, p, a);
    let slot_at = |a: int| warp_mat::matrix_slot(true, prov(a), (a - r[prov(a)]) / 2);
    let next_smem = Map::new(
        pre.smem.dom().union(wb),
        |a: int| if fp.contains(a) { (next_halves[a] % 256) as int }
            else if fp.contains(a - 1) { (next_halves[a - 1] / 256) as int }
            else { pre.smem[a] },
    );
    let next_ideal = Map::new(
        pre.smem_ideal.dom().difference(fp.map(|a: int| a + 1)).union(fp),
        |a: int| if fp.contains(a) {
            let (lane, i, h) = slot_at(a);
            (Storage::Bf16, pre.packed_regs[leader + lane][(args.0[i].id, h)])
        } else { pre.smem_ideal[a] },
    );
    let next_unpub = Map::new(
        pre.smem_unpublished_generic.dom().union(wb),
        |a: int| if fp.contains(a) { (leader + slot_at(a).0) as nat }
            else if fp.contains(a - 1) { (leader + slot_at(a - 1).0) as nat }
            else { pre.smem_unpublished_generic[a] },
    );
    assert forall|a: int| #[trigger] fp.contains(a) implies a % 2 == 0 && !fp.contains(a + 1) && !fp.contains(a - 1) by {
        let p = prov(a);
        assert(r[p] % 16 == 0 && (a - r[p]) % 2 == 0);
        if fp.contains(a + 1) { let q = prov(a + 1); assert(r[q] % 16 == 0 && ((a + 1) - r[q]) % 2 == 0); }
        if fp.contains(a - 1) { let q = prov(a - 1); assert(r[q] % 16 == 0 && ((a - 1) - r[q]) % 2 == 0); }
    }
    assert forall|a: int| #[trigger] fp.contains(a) implies next_smem.get(a) == Some((next_halves[a] % 256) as int)
        && next_smem.get(a + 1) == Some((next_halves[a] / 256) as int) by {
        assert(wb.contains(a) && fp.map(|x: int| x + 1).contains(a + 1) && wb.contains(a + 1));
    }
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(r, true, lane, i, h);
        &&& pre.packed_regs[leader + lane].dom().contains((args.0[i].id, h))
        &&& next_ideal.get(ma) == Some((Storage::Bf16, pre.packed_regs[leader + lane][(args.0[i].id, h)]))
        &&& next_ideal.get(ma + 1) is None
        &&& next_unpub.get(ma) == Some((leader + lane) as nat)
        &&& next_unpub.get(ma + 1) == Some((leader + lane) as nat)
    } by {
        wm_proofs::lemma_matrix_coord(range, w_ws, args.1, true, lane, i, h);
        let (p, col) = warp_mat::matrix_coord(true, lane, i, h);
        let ma = warp_mat::matrix_addr(r, true, lane, i, h);
        wm_proofs::unique_provider(r, p, ma);
        assert(prov(ma) == p && (ma - r[p]) / 2 == col && slot_at(ma) == (lane, i, h));
        assert(fp.contains(ma) && fp.map(|x: int| x + 1).contains(ma + 1) && wb.contains(ma) && wb.contains(ma + 1));
    }
    assert forall|a: int| !fp.contains(a) && !fp.contains(a - 1) implies
        (#[trigger] next_smem.get(a)) == pre.smem.get(a)
        && next_ideal.get(a) == pre.smem_ideal.get(a)
        && next_unpub.get(a) == pre.smem_unpublished_generic.get(a) by {
        assert(!wb.contains(a) && !fp.map(|x: int| x + 1).contains(a));
    }
    (next_smem, next_ideal, next_unpub)
}

/// Pure model constructive pack of `StMatrixX4B16 { trans: true }` on warp `gw_pc.0`.
pub proof fn lemma_model_stmatrix_pack(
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
            inst: KernelInst::StMatrixX4B16 { addr_r: args.1, vals_r4: args.0, trans: true },
        }),
        placement::general_binding(&env.l, env.place, rid) is Some,
        warp_mat::valid_rows(placement::general_binding(&env.l, env.place, rid)->Some_0, env.warp_state(pre, gw_pc.0), args.1),
        warp_mat::disjoint_rows(args.2) && warp_mat::sources(env.warp_state(pre, gw_pc.0), args.0),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * gw_pc.0 + l]).pc == gw_pc.1
            && spec_current_r(pre.threads[32 * gw_pc.0 + l], args.1) == Ok(args.2[l])
            && pre.warp_branch_history[32 * gw_pc.0 + l] == pre.warp_branch_history[32 * gw_pc.0]
            && wgmma_reg_hazard_free(pre.pending_wgmmas, 32 * gw_pc.0 + l, env.lines[gw_pc.1 as int]->Inst_inst)
            && (forall|i: int, h: int| 0 <= i < 4 && 0 <= h < 2 ==>
                #[trigger] pre.packed_regs[32 * gw_pc.0 + l].dom().contains((args.0[i].id, h))),
        forall|p: int| 0 <= p < 32 ==> {
            let leader = 32 * gw_pc.0;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            &&& smem_free_of_pending_loads(pre.pending_loads, #[trigger] args.2[p], 16)
            &&& smem_free_of_unread_stores(pre.pending_stores, args.2[p], 16)
            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, args.2[p], 16)
            &&& forall|a: int| args.2[p] <= a < args.2[p] + 16 ==> #[trigger] smem_byte_writable(vc_w, acq_w, pre, a, false)
        },
    ensures
        env.step_warp(pre, post, gw_pc.0, gw_pc.1),
        cta_state_shapes(post, env.n()),
{
    hide(mark_unfenced_f);
    hide(mark_unfenced_r);
    hide(wgmma_reg_hazard_free);
    hide(smem_free_of_pending_loads);
    hide(smem_byte_writable);
    hide(smem_free_of_pending_wgmma);
    hide(smem_free_of_unread_stores);
    hide(warp_mat::stored);
    reveal(cta_step_warp);
    let leader = 32 * gw_pc.0;
    let inst = env.lines[gw_pc.1 as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_ws = env.warp_state(pre, gw_pc.0);
    let r = warp_mat::rows(w_ws, args.1);
    assert(r =~= args.2) by {
        assert forall|p: int| 0 <= p < 32 implies #[trigger] r[p] == args.2[p] by { assert(w_pre[p] == pre.threads[leader + p]); }
    }
    let fp = warp_mat::footprint(r);
    let wb = fp.union(fp.map(|a: int| a + 1));
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, env.n());
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, env.n(), leader, leader);
    let clk_w = vc_w[leader] + 1;
    let vc_after = vc_w.update(leader, clk_w);
    assert forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies
        #[trigger] pre.packed_regs[leader + l].dom().contains((args.0[i].id, h)) by {
        assert(w_pre[l] == pre.threads[leader + l]);
    }
    let (next_smem, next_ideal, next_unpub) = lemma_store_maps(env, pre, gw_pc.0, rid, args);
    let post = CtaState {
        threads: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { spec_with_pc(pre.threads[t], gw_pc.1 + 1) } else { pre.threads[t] }),
        smem: next_smem, smem_ideal: next_ideal, smem_unpublished_generic: next_unpub,
        smem_last_write: Map::new(pre.smem_last_write.dom().union(wb), |a: int| if wb.contains(a) { (leader as nat, clk_w) } else { pre.smem_last_write[a] }),
        smem_last_reads: Map::new(pre.smem_last_reads.dom().difference(wb), |a: int| pre.smem_last_reads[a]),
        smem_tma_sync: Map::new(pre.smem_tma_sync.dom().difference(wb), |a: int| pre.smem_tma_sync[a]),
        vclock: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { vc_after } else { pre.vclock[t] }),
        tma_acquired: Seq::new(env.n(), |t: int| if leader <= t < leader + 32 { acq_w } else { pre.tma_acquired[t] }),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst),
        ..pre
    };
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
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.threads.subrange(leader, leader + 32)[l]) == spec_with_pc(w_pre[l], gw_pc.1 + 1)
        && w_pre[l].pc == gw_pc.1 && pre.warp_branch_history[leader + l] == pre.warp_branch_history[leader] by {
        assert(w_pre[l] == pre.threads[leader + l] && post.threads.subrange(leader, leader + 32)[l] == post.threads[leader + l]);
    }
    post
}

/// Each stored byte is owned by the source lane and observed by the whole warp.
pub(super) proof fn lemma_store_owners(rows: Seq<int>, post: CtaState, leader: int, clk: nat)
    requires
        0 <= leader && leader + 32 <= post.vclock.len() && rows.len() == 32,
        forall|p: int| 0 <= p < 32 ==> 0 <= (#[trigger] rows[p]) && rows[p] + 16 <= 4294967296 && rows[p] % 16 == 0,
        forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
            let a = #[trigger] warp_mat::matrix_addr(rows, true, l, i, h);
            post.smem_unpublished_generic.get(a) == Some((leader + l) as nat)
                && post.smem_unpublished_generic.get(a + 1) == Some((leader + l) as nat)
        },
        forall|l: int| 0 <= l < 32 ==> (#[trigger] post.vclock[leader + l])[leader] == clk
            && leader < post.vclock[leader + l].len(),
        ({
            let fp = warp_mat::footprint(rows);
            let wb = fp.union(fp.map(|a: int| a + 1));
            forall|a: int| #[trigger] wb.contains(a) ==> post.smem_last_write.get(a) == Some((leader as nat, clk))
        }),
    ensures
        ({
            let fp = warp_mat::footprint(rows);
            let wb = fp.union(fp.map(|a: int| a + 1));
            &&& (forall|a: int| #[trigger] wb.contains(a) ==> {
                let o = post.smem_unpublished_generic[a] as int;
                &&& leader <= o < leader + 32
                &&& post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
                &&& (forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(post, leader + l, a))
            })
            &&& (forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                let a = #[trigger] warp_mat::matrix_addr(rows, true, l, i, h);
                wb.contains(a) && wb.contains(a + 1)
            })
        }),
{
    reveal(spec_smem_write_observed);
    let fp = warp_mat::footprint(rows);
    let wb = fp.union(fp.map(|a: int| a + 1));
    assert forall|a: int| #[trigger] wb.contains(a) implies leader <= post.smem_unpublished_generic[a] < leader + 32 by {
        let a0 = if fp.contains(a) { a } else { a - 1 };
        assert(fp.contains(a0));
        let p = choose|p: int| 0 <= p < 32 && warp_mat::in_row(rows, p, a0);
        let c = (a0 - rows[p]) / 2;
        touch(rows[p]);
        crate::model_proofs::warp_matrix::matrix::lemma_matrix_slot(true, p, c);
        let (l, i, h) = warp_mat::matrix_slot(true, p, c);
        assert(warp_mat::matrix_addr(rows, true, l, i, h) == a0);
        assert(post.smem_unpublished_generic.get(a) == Some((leader + l) as nat));
        touch(post.vclock[leader + l]);
    }
    assert forall|a: int| #[trigger] wb.contains(a) implies {
        let owner = post.smem_unpublished_generic[a] as int;
        &&& post.smem_last_write.dom().contains(a)
        &&& spec_smem_write_observed(post, owner, a)
        &&& (forall|l: int| 0 <= l < 32 ==> #[trigger] spec_smem_write_observed(post, leader + l, a))
    } by {
        let owner = post.smem_unpublished_generic[a] as int;
        touch(post.vclock[leader + (owner - leader)]);
        assert(post.smem_last_write[a] == (leader as nat, clk));
        assert forall|l: int| 0 <= l < 32 implies #[trigger] spec_smem_write_observed(post, leader + l, a) by {
            touch(post.vclock[leader + l]);
        }
    }
    assert forall|l: int, i: int, h: int| 0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let a = #[trigger] warp_mat::matrix_addr(rows, true, l, i, h);
        wb.contains(a) && wb.contains(a + 1)
    } by {
        let (p, c) = warp_mat::matrix_coord(true, l, i, h);
        let a = warp_mat::matrix_addr(rows, true, l, i, h);
        touch(rows[p]);
        assert(0 <= p < 32 && warp_mat::in_row(rows, p, a));
        assert(fp.contains(a));
        assert(fp.map(|x: int| x + 1).contains(a + 1));
    }
}

} // verus!
