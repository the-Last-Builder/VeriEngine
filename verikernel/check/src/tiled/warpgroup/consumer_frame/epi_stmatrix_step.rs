//! Model-level `cta_step_warp` existence and pointwise unpack lemmas for `StMatrixX4B16`
//! at consumer warp `w = 4 + 4*cwg + warp`, avoiding `Map::new`/`Set::map` closure matching.
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_frame::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Unpacks one concrete `(lane, i, h)` cell from ANY `post` satisfying `cta_step_warp`.
pub(super) proof fn lemma_stmatrix_unpack_one_cell(
    sc: WgStMatStepCtx,
    pre: CtaState,
    post: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
    lane: int,
    i: int,
    h: int,
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
        cta_state_shapes(post, sc.members.len()),
        cta_step_warp(
            &sc.l,
            sc.svc,
            sc.c,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            4 + 4 * sc.cwg + sc.warp,
            sc.pc,
        ),
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let n = sc.members.len();
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1;
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            let ai = 8 * sc.chunk + 2 * i + h;
            let (wg_row, col) = wg::d_coord(32 * sc.warp + lane, ai);
            let phys = sc.geom.elem_phys(64 * sc.cwg + wg_row, col);
            let hbits = bf16_half(
                spec_current_r(pre.threads[leader + lane], vals_r4[i])->Ok_0 as u32,
                h,
            ) as int;
            &&& sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p) + 2 * col8 == phys
            &&& post.smem.get(phys) == Some(hbits % 256)
            &&& post.smem.get(phys + 1) == Some(hbits / 256)
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
            )
            &&& post.smem_last_write.get(phys) == Some((leader as nat, clk_w))
            &&& post.smem_last_write.get(phys + 1) == Some((leader as nat, clk_w))
            &&& !post.smem_tma_sync.dom().contains(phys)
            &&& !post.smem_tma_sync.dom().contains(phys + 1)
            &&& post.smem_unpublished_generic.get(phys) == Some((leader + lane) as nat)
            &&& post.smem_unpublished_generic.get(phys + 1) == Some((leader + lane) as nat)
        }),
{
    lemma_stmatrix_rows_ok(sc, pre, addr_r, vals_r4);
    lemma_stmatrix_post_frame(sc, pre, addr_r, vals_r4);
    lemma_stmatrix_one_cell(sc, pre, addr_r, vals_r4, lane, i, h);
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
    let fp = warp_mat::footprint(r_seq);
    let w_iv = Seq::new(
        32,
        |l2: int| IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
    );
    let (p, _) = warp_mat::matrix_coord(false, lane, i, h);
    let ma = warp_mat::matrix_addr(r_seq, false, lane, i, h);
    reveal(cta_step_warp);
    assert forall|f: spec_fn(int) -> IdealValues|
        (forall|k: int| 0 <= k < 32 ==> #[trigger] f(k) == w_iv[k]) implies (#[trigger] Seq::new(
        32,
        f,
    )) == w_iv by {
        assert(Seq::new(32, f) =~= w_iv);
    }
    assert(fp.contains(ma) && !fp.contains(ma + 1));
    assert(fp.map(|a: int| a + 1).contains(ma + 1));
    assert(post.smem_ideal.get(ma + 1) is None);
}

/// Isolated frame unpack of `cta_step_warp` for `StMatrixX4B16` (zero per-cell quantifier load).
proof fn lemma_stmatrix_unpack_frame(
    sc: WgStMatStepCtx,
    pre: CtaState,
    post: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
        cta_state_shapes(post, sc.members.len()),
        cta_step_warp(
            &sc.l,
            sc.svc,
            sc.c,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            4 + 4 * sc.cwg + sc.warp,
            sc.pc,
        ),
    ensures
        ({
            let n = sc.members.len();
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1;
            let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
            let fp = warp_mat::footprint(r_seq);
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.barriers == pre.barriers && post.events == pre.events
            &&& post.global_ideal == pre.global_ideal && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.next_bulk_group == pre.next_bulk_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
                && post.wg_branch_history == pre.wg_branch_history
            &&& post.consumer_cursor == pre.consumer_cursor
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f.len() == pre.wgmma_unfenced_f.len()
            &&& (forall|wg: int|
                0 <= wg < pre.wgmma_unfenced_f.len() && wg != 1 + sc.cwg
                    ==> post.wgmma_unfenced_f[wg] == pre.wgmma_unfenced_f[wg])
            &&& post.next_wgmma_group == pre.next_wgmma_group
            &&& (forall|u: int|
                0 <= u < n && !(leader <= u < leader + 32) ==> post.vclock[u] == pre.vclock[u]
                    && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], sc.pc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|t: int|
                leader <= t < leader + 32 ==> (#[trigger] post.vclock[t])[leader] == clk_w)
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) ==> pre.smem_last_reads.dom().contains(a))
            &&& (forall|a: int|
                !fp.contains(a) && !fp.contains(a - 1) ==> post.smem.get(a) == pre.smem.get(a)
                    && post.smem_ideal.get(a) == pre.smem_ideal.get(a) && post.smem_last_write.get(
                    a,
                ) == pre.smem_last_write.get(a) && post.smem_last_reads.get(a)
                    == pre.smem_last_reads.get(a) && post.smem_unpublished_generic.get(a)
                    == pre.smem_unpublished_generic.get(a) && post.smem_tma_sync.get(a)
                    == pre.smem_tma_sync.get(a))
        }),
{
    lemma_stmatrix_rows_ok(sc, pre, addr_r, vals_r4);
    lemma_stmatrix_post_frame(sc, pre, addr_r, vals_r4);
    let n = sc.members.len();
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    let w_iv = Seq::new(
        32,
        |l2: int| IdealValues { regs: pre.ideal_regs[leader + l2], words: pre.global_ideal },
    );
    reveal(cta_step_warp);
    assert forall|f: spec_fn(int) -> IdealValues|
        (forall|k: int| 0 <= k < 32 ==> #[trigger] f(k) == w_iv[k]) implies (#[trigger] Seq::new(
        32,
        f,
    )) == w_iv by {
        assert(Seq::new(32, f) =~= w_iv);
    }
    assert forall|t: int| 0 <= t < n implies (#[trigger] post.threads[t]) == (if leader <= t
        < leader + 32 {
        spec_with_pc(pre.threads[t], sc.pc + 1)
    } else {
        pre.threads[t]
    }) by {
        if leader <= t < leader + 32 {
            assert(post.threads.subrange(leader, leader + 32)[t - leader] == post.threads[t]);
        }
    }
    lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, n, leader, leader);
    assert forall|u: int, r: int| 0 <= u < n && 0 <= r < n implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        if leader <= u < leader + 32 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 32, n, u, r);
        }
    }
    assert forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        if leader <= u < leader + 32 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 32, u, mb);
        }
    }
}

/// Pointwise unpack of ANY `post` satisfying `cta_step_warp` for `StMatrixX4B16`.
pub proof fn lemma_epi_stmatrix_unpack(
    sc: WgStMatStepCtx,
    pre: CtaState,
    post: CtaState,
    addr_r: Reg32,
    vals_r4: [Reg32; 4],
)
    requires
        stmatrix_step_pre(sc, pre, addr_r, vals_r4),
        cta_state_shapes(post, sc.members.len()),
        cta_step_warp(
            &sc.l,
            sc.svc,
            sc.c,
            sc.place,
            sc.lines,
            sc.members,
            pre,
            post,
            4 + 4 * sc.cwg + sc.warp,
            sc.pc,
        ),
    ensures
        ({
            let n = sc.members.len();
            let w = 4 + 4 * sc.cwg + sc.warp;
            let leader = 32 * w;
            let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1;
            let r_seq = Seq::new(32, |p: int| sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p));
            let fp = warp_mat::footprint(r_seq);
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.barriers == pre.barriers && post.events == pre.events
            &&& post.global_ideal == pre.global_ideal && post.pending_loads == pre.pending_loads
            &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas
                == pre.pending_wgmmas && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.next_bulk_group == pre.next_bulk_group
            &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history
                == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
                && post.wg_branch_history == pre.wg_branch_history
            &&& post.consumer_cursor == pre.consumer_cursor
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f.len() == pre.wgmma_unfenced_f.len()
            &&& (forall|wg: int|
                0 <= wg < pre.wgmma_unfenced_f.len() && wg != 1 + sc.cwg
                    ==> post.wgmma_unfenced_f[wg] == pre.wgmma_unfenced_f[wg])
            &&& post.next_wgmma_group == pre.next_wgmma_group
            &&& (forall|u: int|
                0 <= u < n && !(leader <= u < leader + 32) ==> post.vclock[u] == pre.vclock[u]
                    && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 32 {
                    spec_with_pc(pre.threads[t], sc.pc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|t: int|
                leader <= t < leader + 32 ==> (#[trigger] post.vclock[t])[leader] == clk_w)
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& (forall|lane: int, i: int, h: int|
                0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                    let (p, col8) = #[trigger] warp_mat::matrix_coord(false, lane, i, h);
                    let ai = 8 * sc.chunk + 2 * i + h;
                    let (wg_row, col) = wg::d_coord(32 * sc.warp + lane, ai);
                    let phys = sc.geom.elem_phys(64 * sc.cwg + wg_row, col);
                    let hbits = bf16_half(
                        spec_current_r(pre.threads[leader + lane], vals_r4[i])->Ok_0 as u32,
                        h,
                    ) as int;
                    &&& sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p) + 2 * col8 == phys
                    &&& post.smem.get(phys) == Some(hbits % 256)
                    &&& post.smem.get(phys + 1) == Some(hbits / 256)
                    &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                        pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
                    )
                    &&& post.smem_last_write.get(phys) == Some((leader as nat, clk_w))
                    &&& post.smem_last_write.get(phys + 1) == Some((leader as nat, clk_w))
                    &&& !post.smem_tma_sync.dom().contains(phys)
                    &&& !post.smem_tma_sync.dom().contains(phys + 1)
                    &&& post.smem_unpublished_generic.get(phys) == Some((leader + lane) as nat)
                    &&& post.smem_unpublished_generic.get(phys + 1) == Some((leader + lane) as nat)
                })
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) ==> pre.smem_last_reads.dom().contains(a))
            &&& (forall|a: int|
                !fp.contains(a) && !fp.contains(a - 1) ==> post.smem.get(a) == pre.smem.get(a)
                    && post.smem_ideal.get(a) == pre.smem_ideal.get(a) && post.smem_last_write.get(
                    a,
                ) == pre.smem_last_write.get(a) && post.smem_last_reads.get(a)
                    == pre.smem_last_reads.get(a) && post.smem_unpublished_generic.get(a)
                    == pre.smem_unpublished_generic.get(a) && post.smem_tma_sync.get(a)
                    == pre.smem_tma_sync.get(a))
        }),
{
    lemma_stmatrix_unpack_frame(sc, pre, post, addr_r, vals_r4);
    let n = sc.members.len();
    let w = 4 + 4 * sc.cwg + sc.warp;
    let leader = 32 * w;
    assert forall|lane: int, i: int, h: int| 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        let clk_w = vclock_join_range(pre.vclock, leader, leader + 32, n)[leader] + 1;
        let (p, col8) = #[trigger] warp_mat::matrix_coord(false, lane, i, h);
        let ai = 8 * sc.chunk + 2 * i + h;
        let (wg_row, col) = wg::d_coord(32 * sc.warp + lane, ai);
        let phys = sc.geom.elem_phys(64 * sc.cwg + wg_row, col);
        let hbits = bf16_half(
            spec_current_r(pre.threads[leader + lane], vals_r4[i])->Ok_0 as u32,
            h,
        ) as int;
        &&& sc.geom.stmatrix_row(sc.cwg, sc.warp, sc.chunk, p) + 2 * col8 == phys
        &&& post.smem.get(phys) == Some(hbits % 256)
        &&& post.smem.get(phys + 1) == Some(hbits / 256)
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
            pre.packed_regs[leader + lane][(vals_r4[i].id, h)],
        )
        &&& post.smem_last_write.get(phys) == Some((leader as nat, clk_w))
        &&& post.smem_last_write.get(phys + 1) == Some((leader as nat, clk_w))
        &&& !post.smem_tma_sync.dom().contains(phys)
        &&& !post.smem_tma_sync.dom().contains(phys + 1)
        &&& post.smem_unpublished_generic.get(phys) == Some((leader + lane) as nat)
        &&& post.smem_unpublished_generic.get(phys + 1) == Some((leader + lane) as nat)
    } by {
        lemma_stmatrix_unpack_one_cell(sc, pre, post, addr_r, vals_r4, lane, i, h);
    }
}

} // verus!
