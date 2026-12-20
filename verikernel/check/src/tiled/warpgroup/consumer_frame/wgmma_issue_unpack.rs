//! General-warpgroup (`g >= 1`, `n = 128 * W`) `WgmmaMmaAsyncSsBf16` step unpack lemmas.
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::quantity;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Unpacks CTA state frame fields of `cta_step_warpgroup` for `WgmmaMmaAsyncSsBf16`.
proof fn lemma_wg_unpack_state_frame(d: WgWgmmaDesc, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        wg_issue_inst_matches(d),
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
    ensures
        ({
            let n = pre.threads.len();
            let leader = 128 * d.g;
            &&& cta_state_shapes(post, n)
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.consumer_cursor == pre.consumer_cursor && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            &&& post.next_bulk_group == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch
            &&& post.block_branch_history == pre.block_branch_history && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
                && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.pending_wgmmas == pre.pending_wgmmas.push(post.pending_wgmmas.last())
            &&& (forall|t: int|
                0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|u: int|
                0 <= u < n && !(leader <= u < leader + 128)
                    ==> post.vclock[u] == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
        }),
{
    let n = pre.threads.len();
    let leader = 128 * d.g;
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    assert(post.threads.len() == n && post.ideal_regs == pre.ideal_regs && post.packed_regs
        == pre.packed_regs && post.events == pre.events && post.global_ideal == pre.global_ideal
        && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
        == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads && post.smem_tma_sync
        == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
        && post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
        && post.barrier_released == pre.barrier_released && post.barrier_release_clock
        == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
        && post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor
        == pre.consumer_cursor && post.wg_reg_cap == pre.wg_reg_cap && post.pending_loads
        == pre.pending_loads && post.pending_stores == pre.pending_stores && post.next_bulk_group
        == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch && post.block_branch_history
        == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
        && post.wg_branch_history == pre.wg_branch_history && post.wgmma_seen_fence
        == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
        && post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group
        == pre.next_wgmma_group && post.wgmma_ordinal.len() == pre.wgmma_ordinal.len()
        && post.mma_ordinal == pre.mma_ordinal && post.vclock.len() == n && post.tma_acquired.len()
        == n && post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1 && (forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() ==> post.pending_wgmmas[pi] == pre.pending_wgmmas[pi])
        && (forall|t: int|
        0 <= t < n ==> (#[trigger] post.threads[t]) == (if leader <= t < leader + 128 {
            spec_with_pc(pre.threads[t], d.spc + 1)
        } else {
            pre.threads[t]
        }) && post.vclock[t] == (if leader <= t < leader + 128 {
            vc_after
        } else {
            pre.vclock[t]
        }) && post.tma_acquired[t] == (if leader <= t < leader + 128 {
            acq_wg
        } else {
            pre.tma_acquired[t]
        }))) by {
        reveal(cta_step_warpgroup);
    }
    assert(post.pending_wgmmas =~= pre.pending_wgmmas.push(post.pending_wgmmas.last()));
    assert forall|u: int| 0 <= u < n && !(leader <= u < leader + 128) implies
        post.vclock[u] == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u] by {
        let _ = post.threads[u];
    }
    assert forall|u: int, r: int| 0 <= u < n && 0 <= r < n implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        let _ = post.threads[u];
        if leader <= u < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, u, r);
        }
    }
    assert forall|u: int| 0 <= u < n implies (#[trigger] post.vclock[u]).len() == n by {
        let _ = post.threads[u];
        if leader <= u < leader + 128 {
            lemma_vclock_join_ge_wf(pre.vclock, leader, leader + 128, n, leader, 0);
        }
    }
    assert forall|u: int, mb: int|
        0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        let _ = post.threads[u];
        if leader <= u < leader + 128 {
            lemma_tma_acq_join_dom_ge(pre.tma_acquired, leader, leader + 128, u, mb);
        }
    }
}

/// Unpacks `PendingWgmma` entry metadata and `smem_rows` of `cta_step_warpgroup`.
proof fn lemma_wg_unpack_pw_frame(d: WgWgmmaDesc, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        wg_issue_inst_matches(d),
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
    ensures
        ({
            let leader = 128 * d.g;
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(d.d_regs);
            let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
            &&& post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1
            &&& pw.warpgroup == d.g as nat && pw.n_dim == d.n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wb,
                        d.n_dim as int,
                        col,
                        k,
                    ) == Some(r)))
        }),
{
    let leader = 128 * d.g;
    let pw = post.pending_wgmmas.last();
    let d_id_set = regf32_seq_set(d.d_regs);
    assert(post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1 && pw.warpgroup == d.g as nat
        && pw.n_dim == d.n_dim && pw.group_id is None && pw.d_reg_ids == d_id_set && pw.a_reg_ids
        == Set::<u32>::empty() && pw.result_words.len() == 128 && pw.result_ideals.len() == 128)
        by {
        reveal(cta_step_warpgroup);
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom()
        == d_id_set by {
        reveal(cta_step_warpgroup);
        let _ = pw.result_words[lt];
        let _ = pw.result_ideals[lt];
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_ideals[lt]).dom()
        == d_id_set by {
        reveal(cta_step_warpgroup);
        let _ = pw.result_words[lt];
        let _ = pw.result_ideals[lt];
    }
    assert(forall|r: int| #[trigger]
        pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
            wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                &d.l,
                d.place,
                spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0,
                64,
                row,
                k,
            ) == Some(r)) || (exists|col: int, k: int|
            wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                &d.l,
                d.place,
                spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0,
                d.n_dim as int,
                col,
                k,
            ) == Some(r))) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(leader, leader + 128);
        assert(wg_pre[0] == pre.threads[leader]);
        assert(wgmma_n_dim(d.lines[d.spc as int]->Inst_inst) == d.n_dim as int);
        assert(wgmma_desc_b(d.lines[d.spc as int]->Inst_inst) == d.desc_b);
    }
}

/// Single-cell unpack of `cta_step_warpgroup` for one `(row, col)` on warpgroup `d.g`.
proof fn lemma_wg_issue_unpack_cell(
    d: WgWgmmaDesc,
    pre: CtaState,
    post: CtaState,
    row: int,
    col: int,
)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        0 <= row < 64 && 0 <= col < d.n_dim as int,
        wg_issue_inst_matches(d),
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
    ensures
        wg_cell_dot_ok(d, pre, post.pending_wgmmas.last(), row, col),
{
    reveal(cta_step_warpgroup);
    reveal(wg_cell_dot_ok);
    lemma_d_slot_bounds(row, col, d.n_dim);
    let leader = 128 * d.g;
    let inst = d.lines[d.spc as int]->Inst_inst;
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    let (lt, ai) = wg::d_slot(row, col);
    assert(wg_pre[0] == pre.threads[leader] && wg_pre[lt] == pre.threads[leader + lt]);
    assert forall|f1: spec_fn(int) -> u16, f2: spec_fn(int) -> u16|
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies (
    #[trigger] Seq::new(16, f1)) == (#[trigger] Seq::new(16, f2)) by {
        assert(Seq::new(16, f1) =~= Seq::new(16, f2));
    }
    assert forall|f1: spec_fn(int) -> Cut, f2: spec_fn(int) -> Cut|
        (forall|k: int| 0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies (
    #[trigger] quantity::sum_cuts(16, f1)) == (#[trigger] quantity::sum_cuts(16, f2)) by {
        lemma_sum_cuts_ext(16, f1, f2);
    }
    let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let a_spec = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k)],
    );
    let a_mod = Seq::new(
        16,
        |k: int|
            match inst {
                KernelInst::WgmmaMmaAsyncSsBf16 { desc_a: da, .. } => {
                    let wa0 = spec_current_rd(wg_pre[0], da)->Ok_0;
                    halves[general_wgmma_half_addr(&d.l, d.place, wa0, 64, row, k)]
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (u, j, h) = wg::a_slot(row, k);
                    verikernel_model::fragments::bf16_half(
                        spec_current_r(wg_pre[u], a_r4[j])->Ok_0 as u32,
                        h,
                    )
                },
                _ => 0u16,
            },
    );
    assert(a_spec =~= a_mod);
    let t_spec = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
            )->Some_0,
        );
    let t_mod = |k: int|
        {
            let ak = match inst {
                KernelInst::WgmmaMmaAsyncSsBf16 { desc_a: da, .. } => {
                    let wa0 = spec_current_rd(wg_pre[0], da)->Ok_0;
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&d.l, d.place, wa0, 64, row, k),
                    )->Some_0
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (u, j, h) = wg::a_slot(row, k);
                    pre.packed_regs[leader + u][(a_r4[j].id, h)]
                },
                _ => Cut::point(0real),
            };
            let bk = smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
            )->Some_0;
            ak.mul(bk)
        };
    assert(quantity::sum_cuts(16, t_spec) == quantity::sum_cuts(16, t_mod));
}

/// Complete unpack of `WgmmaMmaAsyncSsBf16` on warpgroup `d.g` into structural frame facts
/// and opaque per-cell `wg_cell_dot_ok`.
pub proof fn lemma_wg_issue_unpack(d: WgWgmmaDesc, pre: CtaState, post: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        wg_issue_inst_matches(d),
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc),
    ensures
        ({
            let n = pre.threads.len();
            let leader = 128 * d.g;
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(d.d_regs);
            let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
            &&& cta_state_shapes(post, n)
            &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            &&& post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.consumer_cursor == pre.consumer_cursor && post.wg_reg_cap == pre.wg_reg_cap
            &&& post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            &&& post.next_bulk_group == pre.next_bulk_group && post.bar_epoch == pre.bar_epoch
            &&& post.block_branch_history == pre.block_branch_history && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
                == pre.wgmma_unfenced_f && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
                && post.next_wgmma_group == pre.next_wgmma_group
            &&& (forall|t: int|
                0 <= t < n ==> post.threads[t] == (if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                }))
            &&& (forall|u: int|
                0 <= u < n && !(leader <= u < leader + 128)
                    ==> post.vclock[u] == pre.vclock[u] && post.tma_acquired[u] == pre.tma_acquired[u])
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& post.pending_wgmmas == pre.pending_wgmmas.push(pw)
            &&& pw.warpgroup == d.g as nat && pw.n_dim == d.n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wb,
                        d.n_dim as int,
                        col,
                        k,
                    ) == Some(r)))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < d.n_dim as int ==> #[trigger] wg_cell_dot_ok(
                    d,
                    pre,
                    pw,
                    row,
                    col,
                ))
        }),
{
    lemma_wg_unpack_state_frame(d, pre, post);
    lemma_wg_unpack_pw_frame(d, pre, post);
    let pw = post.pending_wgmmas.last();
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < d.n_dim as int implies #[trigger] wg_cell_dot_ok(
        d,
        pre,
        pw,
        row,
        col,
    ) by {
        lemma_wg_issue_unpack_cell(d, pre, post, row, col);
    }
}

} // verus!
