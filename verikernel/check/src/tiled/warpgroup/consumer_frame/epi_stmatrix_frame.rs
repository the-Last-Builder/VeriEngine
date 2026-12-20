//! Pure post-state frame summary (`lemma_stmatrix_post_frame`) for `StMatrixX4B16`,
//! isolated from `cta_step_warp` so step packing and uniqueness stay fast in SMT.
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds::WarpState;
use vstd::prelude::*;

verus! {

/// Pure frame summary of `stmatrix_post_state` (isolated from `cta_step_warp`).
pub proof fn lemma_stmatrix_post_frame(
    sc: WgStMatStepCtx,
    pre: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
    ensures
        ({
            let (post, clk_w) = stmatrix_post_state(sc, pre, addr_r, vals_r4);
            let n = sc.members.len();
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let w_pre = pre.threads.subrange(leader, leader + 32);
            let w_iv = Seq::new(
                32,
                |l2: int|
                    IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
            );
            let w_ws = WarpState {
                threads: w_pre,
                ideals: w_iv,
                traces: pre.events.subrange(leader, leader + 32),
            };
            let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
            let fp = warp_mat::footprint(r_seq);
            let wb = fp.union(fp.map(|a: int| a + 1));
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, n);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            let inst = KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false };
            let next_halves = warp_mat::stored(w_ws, smem_halves(pre.smem), r_seq, vals_r4, false);
            &&& cta_state_shapes(pre, n) && cta_state_shapes(post, n)
            &&& 0 <= w && 32 * w + 32 <= n && sc.pc < sc.lines.len()
            &&& sc.lines[sc.pc as int] == (FlatPtxLine::Inst { inst })
            &&& clk_w == vc_w[leader] + 1
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.barriers == pre.barriers && post.events == pre.events
            &&& post.global_ideal == pre.global_ideal && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.wgmma_unfenced_f == mark_unfenced_f(pre.wgmma_unfenced_f, leader, inst)
            &&& post.wgmma_unfenced_r == mark_unfenced_r(pre.wgmma_unfenced_r, leader, inst)
            &&& post == (CtaState {
                threads: post.threads,
                smem: post.smem,
                smem_ideal: post.smem_ideal,
                smem_last_write: post.smem_last_write,
                smem_last_reads: post.smem_last_reads,
                smem_tma_sync: post.smem_tma_sync,
                smem_unpublished_generic: post.smem_unpublished_generic,
                vclock: post.vclock,
                tma_acquired: post.tma_acquired,
                wgmma_unfenced_f: post.wgmma_unfenced_f,
                wgmma_unfenced_r: post.wgmma_unfenced_r,
                ..pre
            })
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], sc.pc + 1)
                } else {
                    pre.threads[t]
                }) && post.vclock[t] == (if leader <= t < leader + 32 {
                    vc_w.update(leader, clk_w)
                } else {
                    pre.vclock[t]
                }) && post.tma_acquired[t] == (if leader <= t < leader + 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                }))
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) <==> (pre.smem_last_write.dom().contains(a)
                    || wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) ==> post.smem_last_write[a] == (
                if wb.contains(a) {
                    (leader as nat, clk_w)
                } else {
                    pre.smem_last_write[a]
                }))
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) <==> (pre.smem_last_reads.dom().contains(a)
                    && !wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) ==> post.smem_last_reads[a]
                    == pre.smem_last_reads[a])
            &&& (forall|a: int| #[trigger]
                post.smem_tma_sync.dom().contains(a) <==> (pre.smem_tma_sync.dom().contains(a)
                    && !wb.contains(a)))
            &&& (forall|a: int| #[trigger]
                post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a]
                    == pre.smem_tma_sync[a])
            &&& (forall|a: int| #[trigger]
                fp.contains(a) ==> post.smem.get(a) == Some((next_halves[a] % 256) as int)
                    && post.smem.get(a + 1) == Some((next_halves[a] / 256) as int))
            &&& (forall|a: int|
                !fp.contains(a) && !fp.contains(a - 1) ==> post.smem.get(a) == pre.smem.get(a)
                    && post.smem_ideal.get(a) == pre.smem_ideal.get(a) && post.smem_last_write.get(
                    a,
                ) == pre.smem_last_write.get(a) && post.smem_unpublished_generic.get(a)
                    == pre.smem_unpublished_generic.get(a) && post.smem_tma_sync.get(a)
                    == pre.smem_tma_sync.get(a))
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] w_pre[lane]).pc == sc.pc
                    && pre.warp_branch_history[leader + lane] == pre.warp_branch_history[leader])
            &&& (forall|t: int|
                leader <= t < leader + 32 ==> #[trigger] wgmma_reg_hazard_free(
                    pre.pending_wgmmas,
                    t,
                    inst,
                ))
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] pre.packed_regs[leader
                    + lane].dom().contains((vals_r4[i].id, h)))
            &&& (forall|p: int|
                0 <= p < 32 ==> {
                    &&& smem_free_of_pending_loads(pre.pending_loads, #[trigger] r_seq[p], 16)
                    &&& smem_free_of_unread_stores(pre.pending_stores, r_seq[p], 16)
                    &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, r_seq[p], 16)
                    &&& (forall|a: int|
                        r_seq[p] <= a < r_seq[p] + 16 ==> #[trigger] smem_byte_writable(
                            vc_w,
                            acq_w,
                            pre,
                            a,
                            false,
                        ))
                })
        }),
{
    lemma_stmatrix_rows_ok(sc, pre, addr_r, vals_r4);
    reveal(stmatrix_step_pre);
    reveal(stmatrix_post_state);
    let n = sc.members.len();
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, n, leader, leader);
    let (post, _) = stmatrix_post_state(sc, pre, addr_r, vals_r4);
    assert forall|u: int| 0 <= u < n implies (#[trigger] post.vclock[u]).len() == n by {
        if leader <= u < leader + 32 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, n, leader, 0);
        }
    }
    assert forall|a: int| #[trigger] fp.contains(a) implies fp.map(|x: int| x + 1).contains(
        a + 1,
    ) by {}
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads.subrange(
        leader,
        leader + 32,
    )[lane]).pc == sc.pc && pre.warp_branch_history[leader + lane]
        == pre.warp_branch_history[leader] by {
        let _ = sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane);
    }
    assert forall|t: int| leader <= t < leader + 32 implies #[trigger] wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        t,
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false },
    ) by {
        let _ = sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, t - leader);
    }
    assert forall|lane: int, i: int, h: int|
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] pre.packed_regs[leader
        + lane].dom().contains((vals_r4[i].id, h)) by {
        let _ = sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, lane);
        let _ = vals_r4[i];
    }
}

} // verus!
