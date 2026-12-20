//! Pure model-level unpack/pack and retirement lemmas for warpgroup (`WgmmaSs`)
//! collective steps (`WgmmaMmaAsyncSsBf16` and `WgmmaWaitGroup`), isolated from
//! `PipelinePlan` and `OpSpec` axioms for fast SMT solving.
use super::cta_wf::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Membership helper for `regf32_seq_set`.
pub proof fn lemma_regf32_seq_set_contains(regs: Seq<RegF32>, i: int)
    requires
        0 <= i < regs.len(),
    ensures
        regf32_seq_set(regs).contains(regs[i].id),
    decreases regs.len(),
{
    if i < regs.len() - 1 {
        lemma_regf32_seq_set_contains(regs.drop_last(), i);
    }
}

/// Extensionality for `quantity::sum_cuts`.
pub proof fn lemma_sum_cuts_ext(n: nat, f: spec_fn(int) -> Cut, g: spec_fn(int) -> Cut)
    requires
        forall|k: int| 0 <= k < n ==> #[trigger] f(k) == g(k),
    ensures
        quantity::sum_cuts(n, f) == quantity::sum_cuts(n, g),
    decreases n,
{
    if n > 0 {
        lemma_sum_cuts_ext((n - 1) as nat, f, g);
    }
}

/// Filtering a sequence with an everywhere-false predicate produces `Seq::empty()`.
pub proof fn lemma_pending_filter_empty(
    pending: Seq<PendingWgmma>,
    pred: spec_fn(PendingWgmma) -> bool,
)
    requires
        forall|pi: int| 0 <= pi < pending.len() ==> !pred(#[trigger] pending[pi]),
    ensures
        pending.filter(pred) =~= Seq::<PendingWgmma>::empty(),
    decreases pending.len(),
{
    reveal(Seq::filter);
    if pending.len() > 0 {
        let prev = pending.drop_last();
        assert forall|pi: int| 0 <= pi < prev.len() implies !pred(#[trigger] prev[pi]) by {
            assert(prev[pi] == pending[pi]);
        }
        lemma_pending_filter_empty(prev, pred);
        assert(!pred(pending[pending.len() - 1]));
    }
}

/// Opaque per-cell postcondition of a `WgmmaMmaAsyncSsBf16` issue step at `(row, col)`.
#[verifier::opaque]
pub open spec fn wgmma_cell_dot_ok(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    pre: CtaState,
    pw: PendingWgmma,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
    row: int,
    col: int,
) -> bool {
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[0];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = d_regs[ai];
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]);
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
    );
    let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
    let (c_bits, c_ideal) = match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
        Some(prev_pw) => (
            prev_pw.result_words[lt][d_reg.id] as u32,
            prev_pw.result_ideals[lt][d_reg.id],
        ),
        None => (
            spec_current_f(pre.threads[lt], d_reg)->Ok_0 as u32,
            ideal_reg(pre.threads[lt], pre_iv, d_reg)->Some_0,
        ),
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let resolved = resolve_bf16_dot(dot, l.target_arch, (svc.wgmma_choices)(c, 0, ord, row, col));
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(l, place, wa, 64, row, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
            )->Some_0,
        );
    &&& resolved is Some
    &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
    &&& pw.result_ideals[lt][d_reg.id] == c_ideal.add(quantity::sum_cuts(16, terms))
}

/// Opaque per-cell readiness precondition of a `WgmmaMmaAsyncSsBf16` issue step at `(row, col)`.
#[verifier::opaque]
pub open spec fn wgmma_cell_ready(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    pre: CtaState,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
    row: int,
    col: int,
) -> bool {
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[0];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = d_regs[ai];
    let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]);
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
    );
    let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
        Some(prev_pw) => (
            prev_pw.result_words[lt].dom().contains(d_reg.id)
                && prev_pw.result_ideals[lt].dom().contains(d_reg.id),
            if prev_pw.result_words[lt].dom().contains(d_reg.id) {
                prev_pw.result_words[lt][d_reg.id] as u32
            } else {
                0u32
            },
            prev_pw.result_ideals[lt].get(d_reg.id),
        ),
        None => (
            spec_current_f(pre.threads[lt], d_reg) is Ok,
            match spec_current_f(pre.threads[lt], d_reg) {
                Ok(v) => v as u32,
                Err(_) => 0u32,
            },
            ideal_reg(pre.threads[lt], pre_iv, d_reg),
        ),
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    &&& c_ok
    &&& c_ideal_opt is Some
    &&& resolve_bf16_dot(dot, l.target_arch, (svc.wgmma_choices)(c, 0, ord, row, col)) is Some
}

/// Bounds and inverse identity of `wg::d_slot(row, col)` (helper so callers can `hide(wg::d_slot)`).
pub proof fn lemma_d_slot_bounds(row: int, col: int, n_dim: u32)
    requires
        spec_wgmma_bf16_width(n_dim as int),
        0 <= row < 64 && 0 <= col < n_dim as int,
    ensures
        0 <= wg::d_slot(row, col).0 < 128,
        0 <= wg::d_slot(row, col).1 < (n_dim as int) / 2,
        wg::d_coord(wg::d_slot(row, col).0, wg::d_slot(row, col).1) == (row, col),
{
}

/// Structural frame unpack of `cta_step_warpgroup` for `WgmmaMmaAsyncSsBf16` (no per-cell dots).
proof fn lemma_wgmma_issue_unpack_frame(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    spc: nat,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
)
    requires
        cta_state_shapes(pre, 128),
        spc < lines.len(),
        match lines[spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs: dr,
                    desc_a: da,
                    desc_b: db,
                    n_dim: nd,
                    scale_d,
                    trans_a,
                    trans_b,
                },
            } => dr@ == d_regs && da == desc_a && db == desc_b && nd == n_dim && scale_d && !trans_a
                && !trans_b,
            _ => false,
        },
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc),
    ensures
        cta_state_shapes(post, 128),
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f && post.next_wgmma_group == pre.next_wgmma_group,
        forall|t: int| 0 <= t < 128 ==> post.threads[t] == spec_with_pc(pre.threads[t], spc + 1),
        forall|u: int, r: int|
            0 <= u < 128 && 0 <= r < 128 ==> post.vclock[u][r] >= pre.vclock[u][r],
        forall|u: int, mb: int|
            0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                >= pre.tma_acquired[u][mb],
        post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> post.pending_wgmmas[pi]
                == pre.pending_wgmmas[pi],
        ({
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(d_regs);
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wb,
                        n_dim as int,
                        col,
                        k,
                    ) == Some(r)))
        }),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(wgmma_desc::coordinate);
    hide(wg::d_slot);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    let clk_wg = vc_wg[0] + 1;
    let vc_after = vc_wg.update(0, clk_wg);
    let pw = post.pending_wgmmas.last();
    let d_id_set = regf32_seq_set(d_regs);
    assert(post.threads.len() == 128 && post.ideal_regs == pre.ideal_regs && post.packed_regs
        == pre.packed_regs && post.events == pre.events && post.global_ideal == pre.global_ideal
        && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
        == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads && post.smem_tma_sync
        == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
        && post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
        && post.barrier_released == pre.barrier_released && post.barrier_release_clock
        == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
        && post.barrier_phase_tma == pre.barrier_phase_tma && post.consumer_cursor
        == pre.consumer_cursor && post.pending_loads == pre.pending_loads && post.pending_stores
        == pre.pending_stores && post.bar_epoch == pre.bar_epoch && post.block_branch_history
        == pre.block_branch_history && post.warp_branch_history == pre.warp_branch_history
        && post.wg_branch_history == pre.wg_branch_history && post.wgmma_seen_fence
        == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
        && post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.next_wgmma_group
        == pre.next_wgmma_group && post.wgmma_ordinal.len() == pre.wgmma_ordinal.len()
        && post.mma_ordinal == pre.mma_ordinal && post.vclock.len() == 128
        && post.tma_acquired.len() == 128 && (forall|t: int|
        0 <= t < 128 ==> post.threads[t] == spec_with_pc(pre.threads[t], spc + 1) && post.vclock[t]
            == vc_after && post.tma_acquired[t] == acq_wg) && post.pending_wgmmas.len()
        == pre.pending_wgmmas.len() + 1 && (forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() ==> post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]))
        by {
        reveal(cta_step_warpgroup);
    }
    assert(pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None && pw.d_reg_ids
        == d_id_set && pw.a_reg_ids == Set::<u32>::empty() && pw.result_words.len() == 128
        && pw.result_ideals.len() == 128) by {
        reveal(cta_step_warpgroup);
    }
    assert(forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
        by {
        reveal(cta_step_warpgroup);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom()
            == d_id_set by {
            let _ = pw.result_words[lt];
            let _ = pw.result_ideals[lt];
        }
    }
    assert(forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
        by {
        reveal(cta_step_warpgroup);
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_ideals[lt]).dom()
            == d_id_set by {
            let _ = pw.result_words[lt];
            let _ = pw.result_ideals[lt];
        }
    }
    assert(forall|r: int| #[trigger]
        pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
            wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                l,
                place,
                spec_current_rd(pre.threads[0], desc_a)->Ok_0,
                64,
                row,
                k,
            ) == Some(r)) || (exists|col: int, k: int|
            wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                l,
                place,
                spec_current_rd(pre.threads[0], desc_b)->Ok_0,
                n_dim as int,
                col,
                k,
            ) == Some(r))) by {
        reveal(cta_step_warpgroup);
        let wg_pre = pre.threads.subrange(0, 128);
        assert(wg_pre[0] == pre.threads[0]);
        assert(spec_current_rd(wg_pre[0], desc_a) == spec_current_rd(pre.threads[0], desc_a));
        assert(spec_current_rd(wg_pre[0], desc_b) == spec_current_rd(pre.threads[0], desc_b));
        assert(wgmma_n_dim(lines[spc as int]->Inst_inst) == n_dim as int);
        assert(wgmma_desc_b(lines[spc as int]->Inst_inst) == desc_b);
    }
    assert forall|u: int, r: int| 0 <= u < 128 && 0 <= r < 128 implies post.vclock[u][r]
        >= pre.vclock[u][r] by {
        lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, u, r);
    }
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.vclock[u]).len() == 128 by {
        lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    }
    assert forall|u: int, mb: int|
        0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
        >= pre.tma_acquired[u][mb] by {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, 128, u, mb);
    }
}

/// Single-cell unpack of `cta_step_warpgroup` for one concrete `(row, col)` (no nested `forall`).
proof fn lemma_wgmma_issue_unpack_cell(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    spc: nat,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
    row: int,
    col: int,
)
    requires
        cta_state_shapes(pre, 128),
        spc < lines.len(),
        0 <= row < 64 && 0 <= col < n_dim as int,
        match lines[spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs: dr,
                    desc_a: da,
                    desc_b: db,
                    n_dim: nd,
                    scale_d,
                    trans_a,
                    trans_b,
                },
            } => dr@ == d_regs && da == desc_a && db == desc_b && nd == n_dim && scale_d && !trans_a
                && !trans_b,
            _ => false,
        },
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc),
    ensures
        wgmma_cell_dot_ok(
            l,
            svc,
            c,
            place,
            pre,
            post.pending_wgmmas.last(),
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            row,
            col,
        ),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(wgmma_desc::coordinate);
    hide(wg::d_slot);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    reveal(cta_step_warpgroup);
    reveal(wgmma_cell_dot_ok);
    lemma_d_slot_bounds(row, col, n_dim);
    let inst = lines[spc as int]->Inst_inst;
    let wg_pre = pre.threads.subrange(0, 128);
    let (lt, ai) = wg::d_slot(row, col);
    assert(0 <= lt < 128 && 0 <= ai < d_regs.len() && wg_pre[0] == pre.threads[0] && wg_pre[lt]
        == pre.threads[lt]);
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
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let a_spec = Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]);
    let a_mod = Seq::new(
        16,
        |k: int|
            match inst {
                KernelInst::WgmmaMmaAsyncSsBf16 { desc_a: da, .. } => {
                    let wa0 = spec_current_rd(wg_pre[0], da)->Ok_0;
                    halves[general_wgmma_half_addr(l, place, wa0, 64, row, k)]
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
    let b_spec = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
    );
    let b_mod = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
    );
    assert(b_spec =~= b_mod);
    let t_spec = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(l, place, wa, 64, row, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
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
                        general_wgmma_half_addr(l, place, wa0, 64, row, k),
                    )->Some_0
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                    let (u, j, h) = wg::a_slot(row, k);
                    pre.packed_regs[u][(a_r4[j].id, h)]
                },
                _ => Cut::point(0real),
            };
            let bk = smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
            )->Some_0;
            ak.mul(bk)
        };
    let pw = post.pending_wgmmas.last();
    let d_reg = d_regs[ai];
    assert(wgmma_n_dim(inst) == n_dim as int && wgmma_d_regs(inst) == d_regs && wgmma_scale_d(inst)
        && wgmma_desc_b(inst) == desc_b);
    let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
    let (c_bits, c_ideal) = match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
        Some(prev_pw) => (
            prev_pw.result_words[lt][d_reg.id] as u32,
            prev_pw.result_ideals[lt][d_reg.id],
        ),
        None => (
            spec_current_f(pre.threads[lt], d_reg)->Ok_0 as u32,
            ideal_reg(pre.threads[lt], pre_iv, d_reg)->Some_0,
        ),
    };
    let dot_spec = Bf16Dot { a: a_spec, b: b_spec, c: c_bits };
    let ord = pre.wgmma_ordinal[0];
    let resolved = resolve_bf16_dot(
        dot_spec,
        l.target_arch,
        (svc.wgmma_choices)(c, 0, ord, row, col),
    );
    assert(resolved is Some);
    assert(pw.result_words[lt][d_reg.id] == resolved->Some_0 as int);
    assert(pw.result_ideals[lt][d_reg.id] == c_ideal.add(quantity::sum_cuts(16, t_spec)));
}

/// Unpack `cta_step_warpgroup` for `WgmmaMmaAsyncSsBf16` into structural frame facts and
/// opaque per-cell `wgmma_cell_dot_ok`.
pub proof fn lemma_wgmma_issue_unpack(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    post: CtaState,
    spc: nat,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
)
    requires
        cta_state_shapes(pre, 128),
        spc < lines.len(),
        match lines[spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs: dr,
                    desc_a: da,
                    desc_b: db,
                    n_dim: nd,
                    scale_d,
                    trans_a,
                    trans_b,
                },
            } => dr@ == d_regs && da == desc_a && db == desc_b && nd == n_dim && scale_d && !trans_a
                && !trans_b,
            _ => false,
        },
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc),
    ensures
        cta_state_shapes(post, 128),
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
            == pre.barrier_phase_tma,
        post.consumer_cursor == pre.consumer_cursor,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f
            == pre.wgmma_unfenced_f && post.next_wgmma_group == pre.next_wgmma_group,
        forall|t: int| 0 <= t < 128 ==> post.threads[t] == spec_with_pc(pre.threads[t], spc + 1),
        forall|u: int, r: int|
            0 <= u < 128 && 0 <= r < 128 ==> post.vclock[u][r] >= pre.vclock[u][r],
        forall|u: int, mb: int|
            0 <= u < 128 && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                >= pre.tma_acquired[u][mb],
        post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1,
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() ==> post.pending_wgmmas[pi]
                == pre.pending_wgmmas[pi],
        ({
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(d_regs);
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wb,
                        n_dim as int,
                        col,
                        k,
                    ) == Some(r)))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_dot_ok(
                    l,
                    svc,
                    c,
                    place,
                    pre,
                    pw,
                    d_regs,
                    desc_a,
                    desc_b,
                    n_dim,
                    row,
                    col,
                ))
        }),
{
    lemma_wgmma_issue_unpack_frame(
        l,
        svc,
        c,
        place,
        lines,
        pre,
        post,
        spc,
        d_regs,
        desc_a,
        desc_b,
        n_dim,
    );
    let pw = post.pending_wgmmas.last();
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < n_dim as int implies #[trigger] wgmma_cell_dot_ok(
        l,
        svc,
        c,
        place,
        pre,
        pw,
        d_regs,
        desc_a,
        desc_b,
        n_dim,
        row,
        col,
    ) by {
        lemma_wgmma_issue_unpack_cell(
            l,
            svc,
            c,
            place,
            lines,
            pre,
            post,
            spc,
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            row,
            col,
        );
    }
}

/// Opaque witness `PendingWgmma` constructor for `WgmmaMmaAsyncSsBf16` pack proofs.
#[verifier::opaque]
spec fn wgmma_pack_pw(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    pre: CtaState,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
) -> PendingWgmma {
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[0];
    let d_id_set = regf32_seq_set(d_regs);
    let b_rows = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wb,
                    n_dim as int,
                    col,
                    k,
                ) == Some(a),
    );
    let a_rows = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(a),
    );
    let smem_rows = a_rows.union(b_rows);
    let slot_of_id = |id: u32| choose|i: int| 0 <= i < d_regs.len() && d_regs[i].id == id;
    let cell_word = |lt: int, ai: int| -> int
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = d_regs[ai];
            let a_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)],
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
            );
            let c_bits = match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
                Some(prev_pw) => prev_pw.result_words[lt][d_reg.id] as u32,
                None => spec_current_f(pre.threads[lt], d_reg)->Ok_0 as u32,
            };
            let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
            resolve_bf16_dot(
                dot,
                l.target_arch,
                (svc.wgmma_choices)(c, 0, ord, row, col),
            )->Some_0 as int
        };
    let cell_ideal = |lt: int, ai: int| -> Cut
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
            let acc_ideal = match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
                Some(prev_pw) => prev_pw.result_ideals[lt][d_reg.id],
                None => ideal_reg(pre.threads[lt], pre_iv, d_reg)->Some_0,
            };
            acc_ideal.add(
                quantity::sum_cuts(
                    16,
                    |k: int|
                        smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(l, place, wa, 64, row, k),
                        )->Some_0.mul(
                            smem_ideal_typed(
                                Storage::Bf16,
                                pre.smem_ideal,
                                general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
                            )->Some_0,
                        ),
                ),
            )
        };
    PendingWgmma {
        warpgroup: 0nat,
        n_dim,
        group_id: None,
        smem_rows,
        d_reg_ids: d_id_set,
        a_reg_ids: Set::empty(),
        result_words: Seq::new(
            128,
            |lt: int| Map::new(d_id_set, |id: u32| cell_word(lt, slot_of_id(id))),
        ),
        result_ideals: Seq::new(
            128,
            |lt: int| Map::new(d_id_set, |id: u32| cell_ideal(lt, slot_of_id(id))),
        ),
    }
}

/// Structural and per-cell properties of `wgmma_pack_pw` (without revealing `cta_step_warpgroup`).
proof fn lemma_wgmma_pack_pw_props(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    pre: CtaState,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
)
    requires
        cta_state_shapes(pre, 128),
        spec_wgmma_bf16_width(n_dim as int),
        d_regs.len() == (n_dim as int) / 2,
        forall|i: int, j: int|
            0 <= i < j < d_regs.len() ==> (#[trigger] d_regs[i]).id != (#[trigger] d_regs[j]).id,
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_ready(
                l,
                svc,
                c,
                place,
                pre,
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                row,
                col,
            ),
    ensures
        ({
            let pw = wgmma_pack_pw(l, svc, c, place, pre, d_regs, desc_a, desc_b, n_dim);
            let d_id_set = regf32_seq_set(d_regs);
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|a: int|
                pw.smem_rows.contains(a) <==> (0 <= a < 4294967296 && ((exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(a)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wb,
                        n_dim as int,
                        col,
                        k,
                    ) == Some(a)))))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_dot_ok(
                    l,
                    svc,
                    c,
                    place,
                    pre,
                    pw,
                    d_regs,
                    desc_a,
                    desc_b,
                    n_dim,
                    row,
                    col,
                ))
        }),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(wgmma_desc::coordinate);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    hide(wg::d_slot);
    hide(wg::d_coord);
    reveal(wgmma_pack_pw);
    let pw = wgmma_pack_pw(l, svc, c, place, pre, d_regs, desc_a, desc_b, n_dim);
    let d_id_set = regf32_seq_set(d_regs);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom() == d_id_set
        && (#[trigger] pw.result_ideals[lt]).dom() == d_id_set by {}
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < n_dim as int implies #[trigger] wgmma_cell_dot_ok(
        l,
        svc,
        c,
        place,
        pre,
        pw,
        d_regs,
        desc_a,
        desc_b,
        n_dim,
        row,
        col,
    ) by {
        assert(wgmma_cell_ready(l, svc, c, place, pre, d_regs, desc_a, desc_b, n_dim, row, col));
        reveal(wgmma_cell_ready);
        reveal(wgmma_cell_dot_ok);
        lemma_d_slot_bounds(row, col, n_dim);
        let (lt, ai) = wg::d_slot(row, col);
        assert(0 <= lt < 128 && 0 <= ai < d_regs.len() && wg::d_coord(lt, ai) == (row, col));
        lemma_regf32_seq_set_contains(d_regs, ai);
        let slot_of_id = |id: u32| choose|i: int| 0 <= i < d_regs.len() && d_regs[i].id == id;
        assert(slot_of_id(d_regs[ai].id) == ai);
    }
}

/// Opaque named A/B half-word sequences and ideal dot-term sum for zero-loop closure
/// bridging inside `lemma_wgmma_issue_pack`.
#[verifier::opaque]
spec fn wgmma_pack_a_seq(
    l: &CoreLaunch,
    place: Placement,
    halves: Map<int, u16>,
    wa: int,
    row: int,
) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)])
}

#[verifier::opaque]
spec fn wgmma_pack_b_seq(
    l: &CoreLaunch,
    place: Placement,
    halves: Map<int, u16>,
    wb: int,
    n_dim: u32,
    col: int,
) -> Seq<u16> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)])
}

#[verifier::opaque]
spec fn wgmma_pack_sum_cuts(
    l: &CoreLaunch,
    place: Placement,
    smem_ideal: Map<int, (Storage, Cut)>,
    wa: int,
    wb: int,
    n_dim: u32,
    row: int,
    col: int,
) -> Cut {
    quantity::sum_cuts(
        16,
        |k: int|
            smem_ideal_typed(
                Storage::Bf16,
                smem_ideal,
                general_wgmma_half_addr(l, place, wa, 64, row, k),
            )->Some_0.mul(
                smem_ideal_typed(
                    Storage::Bf16,
                    smem_ideal,
                    general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
                )->Some_0,
            ),
    )
}

/// Constructive pack of `cta_step_warpgroup` for `WgmmaMmaAsyncSsBf16` from opaque
/// `wgmma_cell_ready` preconditions (keeps `wgmma_pack_pw` opaque inside `cta_step_warpgroup`).
pub proof fn lemma_wgmma_issue_pack(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    pre: CtaState,
    spc: nat,
    d_regs: Seq<RegF32>,
    desc_a: Reg64,
    desc_b: Reg64,
    n_dim: u32,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, 128),
        spc < lines.len(),
        match lines[spc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                    d_regs: dr,
                    desc_a: da,
                    desc_b: db,
                    n_dim: nd,
                    scale_d,
                    trans_a,
                    trans_b,
                },
            } => dr@ == d_regs && da == desc_a && db == desc_b && nd == n_dim && scale_d && !trans_a
                && !trans_b,
            _ => false,
        },
        l.target_arch.spec_supports_wgmma(),
        spec_wgmma_bf16_width(n_dim as int),
        d_regs.len() == (n_dim as int) / 2,
        pre.wgmma_seen_fence[0],
        pre.wgmma_unfenced_f[0] == Set::<u32>::empty(),
        forall|i: int, j: int|
            0 <= i < j < d_regs.len() ==> (#[trigger] d_regs[i]).id != (#[trigger] d_regs[j]).id,
        forall|t: int|
            0 <= t < 128 ==> pre.threads[t].pc == spc && pre.wg_branch_history[t]
                == pre.wg_branch_history[0],
        forall|t: int, i: int|
            0 <= t < 128 && 0 <= i < d_regs.len() ==> d_regs[i].id < pre.threads[t].f.len(),
        forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                == 0nat ==> pre.pending_wgmmas[pi].n_dim == n_dim,
        ({
            let wg_pre = pre.threads.subrange(0, 128);
            let halves = smem_halves(pre.smem);
            let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
            &&& general_wgmma_tile_readable(
                l,
                place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                desc_a,
                64,
            )
            &&& general_wgmma_tile_readable(
                l,
                place,
                wg_pre,
                vc_wg,
                acq_wg,
                pre,
                halves,
                desc_b,
                n_dim as int,
            )
        }),
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_ready(
                l,
                svc,
                c,
                place,
                pre,
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                row,
                col,
            ),
    ensures
        cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(wgmma_desc::coordinate);
    hide(wg::d_slot);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    lemma_wgmma_pack_pw_props(l, svc, c, place, pre, d_regs, desc_a, desc_b, n_dim);
    let inst = lines[spc as int]->Inst_inst;
    let wg_pre = pre.threads.subrange(0, 128);
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[0];
    let pw = wgmma_pack_pw(l, svc, c, place, pre, d_regs, desc_a, desc_b, n_dim);
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    lemma_vclock_join_ge_wf(pre.vclock, 0, 128, 128, 0, 0);
    let clk_wg = vc_wg[0] + 1;
    let vc_after = vc_wg.update(0, clk_wg);
    let post = CtaState {
        threads: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    spec_with_pc(pre.threads[t], spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        vclock: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ),
        tma_acquired: Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    acq_wg
                } else {
                    pre.tma_acquired[t]
                },
        ),
        pending_wgmmas: pre.pending_wgmmas.push(pw),
        wgmma_ordinal: pre.wgmma_ordinal.update(0, ord + 1),
        ..pre
    };
    assert(wg_pre[0] == pre.threads[0]);
    let a_rows_c = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(a),
    );
    let b_rows_c = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wb,
                    n_dim as int,
                    col,
                    k,
                ) == Some(a),
    );
    assert(pw.smem_rows =~= a_rows_c.union(b_rows_c));
    assert(cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc)) by {
        reveal(cta_step_warpgroup);
        assert(wgmma_qualified(inst));
        assert(verikernel_model::warp::retirement::issue(inst));
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] wg_pre[t]) == pre.threads[t] by {}
        assert forall|f: spec_fn(int) -> bool|
            (forall|a: int|
                0 <= a < 4294967296 ==> #[trigger] f(a) == a_rows_c.contains(a)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == a_rows_c by {
            assert(set_int_range(0, 4294967296).filter(f) =~= a_rows_c);
        }
        assert forall|f: spec_fn(int) -> bool|
            (forall|a: int|
                0 <= a < 4294967296 ==> #[trigger] f(a) == b_rows_c.contains(a)) implies (
        #[trigger] set_int_range(0, 4294967296).filter(f)) == b_rows_c by {
            assert(set_int_range(0, 4294967296).filter(f) =~= b_rows_c);
        }
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] pw.result_words[t]).dom()
            == regf32_seq_set(d_regs) && (#[trigger] pw.result_ideals[t]).dom() == regf32_seq_set(
            d_regs,
        ) by {
            assert(pw.result_words[t].dom() == regf32_seq_set(d_regs));
            assert(pw.result_ideals[t].dom() == regf32_seq_set(d_regs));
        }
        assert forall|f: spec_fn(int) -> ThreadState|
            (forall|k: int| 0 <= k < 128 ==> #[trigger] f(k) == post.threads[k]) implies (
        #[trigger] Seq::new(128, f)) == post.threads by {
            assert(Seq::new(128, f) =~= post.threads);
        }
        assert forall|f: spec_fn(int) -> Seq<nat>|
            (forall|k: int| 0 <= k < 128 ==> #[trigger] f(k) == post.vclock[k]) implies (
        #[trigger] Seq::new(128, f)) == post.vclock by {
            assert(Seq::new(128, f) =~= post.vclock);
        }
        assert forall|f: spec_fn(int) -> Map<int, nat>|
            (forall|k: int| 0 <= k < 128 ==> #[trigger] f(k) == post.tma_acquired[k]) implies (
        #[trigger] Seq::new(128, f)) == post.tma_acquired by {
            assert(Seq::new(128, f) =~= post.tma_acquired);
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    l,
                    place,
                    wa,
                    64,
                    row,
                    k,
                )]) implies Seq::new(16, f) == wgmma_pack_a_seq(l, place, halves, wa, row) by {
            reveal(wgmma_pack_a_seq);
            assert(Seq::new(16, f) =~= wgmma_pack_a_seq(l, place, halves, wa, row));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> u16|
            #![trigger wg::d_slot(row, col), Seq::new(16, f)]
            0 <= row < 64 && 0 <= col < n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == halves[general_wgmma_half_addr(
                    l,
                    place,
                    wb,
                    n_dim as int,
                    col,
                    k,
                )]) implies Seq::new(16, f) == wgmma_pack_b_seq(
            l,
            place,
            halves,
            wb,
            n_dim,
            col,
        ) by {
            reveal(wgmma_pack_b_seq);
            assert(Seq::new(16, f) =~= wgmma_pack_b_seq(l, place, halves, wb, n_dim, col));
        }
        assert forall|row: int, col: int, f: spec_fn(int) -> Cut|
            #![trigger wg::d_slot(row, col), quantity::sum_cuts(16, f)]
            0 <= row < 64 && 0 <= col < n_dim as int && (forall|k: int|
                0 <= k < 16 ==> #[trigger] f(k) == smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(l, place, wa, 64, row, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
                    )->Some_0,
                )) implies quantity::sum_cuts(16, f) == wgmma_pack_sum_cuts(
            l,
            place,
            pre.smem_ideal,
            wa,
            wb,
            n_dim,
            row,
            col,
        ) by {
            reveal(wgmma_pack_sum_cuts);
            let t0 = |k: int|
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(l, place, wa, 64, row, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
                    )->Some_0,
                );
            lemma_sum_cuts_ext(16, f, t0);
        }
        assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < n_dim as int implies {
            let (lt, ai) = #[trigger] wg::d_slot(row, col);
            let d_reg = d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
            let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
                pre.pending_wgmmas,
                0,
                d_reg.id,
            ) {
                Some(prev_pw) => (
                    prev_pw.result_words[lt].dom().contains(d_reg.id)
                        && prev_pw.result_ideals[lt].dom().contains(d_reg.id),
                    if prev_pw.result_words[lt].dom().contains(d_reg.id) {
                        prev_pw.result_words[lt][d_reg.id] as u32
                    } else {
                        0u32
                    },
                    prev_pw.result_ideals[lt].get(d_reg.id),
                ),
                None => (
                    spec_current_f(wg_pre[lt], d_reg) is Ok,
                    match spec_current_f(wg_pre[lt], d_reg) {
                        Ok(v) => v as u32,
                        Err(_) => 0u32,
                    },
                    ideal_reg(wg_pre[lt], pre_iv, d_reg),
                ),
            };
            let dot = Bf16Dot {
                a: wgmma_pack_a_seq(l, place, halves, wa, row),
                b: wgmma_pack_b_seq(l, place, halves, wb, n_dim, col),
                c: c_bits,
            };
            let resolved = resolve_bf16_dot(
                dot,
                l.target_arch,
                (svc.wgmma_choices)(c, 0, ord, row, col),
            );
            let dot_ideal = c_ideal_opt->Some_0.add(
                wgmma_pack_sum_cuts(l, place, pre.smem_ideal, wa, wb, n_dim, row, col),
            );
            &&& c_ok && c_ideal_opt is Some && resolved is Some
            &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
            &&& pw.result_ideals[lt][d_reg.id] == dot_ideal
        } by {
            assert(wgmma_cell_ready(
                l,
                svc,
                c,
                place,
                pre,
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                row,
                col,
            ));
            assert(wgmma_cell_dot_ok(
                l,
                svc,
                c,
                place,
                pre,
                pw,
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                row,
                col,
            ));
            reveal(wgmma_cell_ready);
            reveal(wgmma_cell_dot_ok);
            lemma_d_slot_bounds(row, col, n_dim);
            let (lt, _) = wg::d_slot(row, col);
            assert(0 <= lt < 128 && wg_pre[lt] == pre.threads[lt]);
        }
        assert(post.pending_wgmmas == pre.pending_wgmmas.push(pw));
        assert(wgmma_n_dim(inst) == n_dim as int && wgmma_d_regs(inst) == d_regs && wgmma_scale_d(
            inst,
        ) && wgmma_desc_b(inst) == desc_b);
        assert(l.target_arch.spec_supports_wgmma() && spec_wgmma_bf16_width(n_dim as int)
            && d_regs.len() == (n_dim as int) / 2 && pre.wgmma_seen_fence[0]);
        assert(forall|i: int|
            0 <= i < d_regs.len() ==> !pre.wgmma_unfenced_f[0].contains((#[trigger] d_regs[i]).id));
        assert(forall|t: int, i: int|
            #![trigger wg_pre[t], d_regs[i]]
            0 <= t < 128 && 0 <= i < d_regs.len() ==> d_regs[i].id < wg_pre[t].f.len());
        assert(forall|pi: int|
            0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
                == 0nat ==> (forall|di: int|
                0 <= di < d_regs.len() && pre.pending_wgmmas[pi].d_reg_ids.contains(
                    (#[trigger] d_regs[di]).id,
                ) ==> pre.pending_wgmmas[pi].n_dim == n_dim));
        assert(pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None && pw.d_reg_ids
            == regf32_seq_set(d_regs) && pw.a_reg_ids == Set::<u32>::empty()
            && pw.result_words.len() == 128 && pw.result_ideals.len() == 128);
        assert(pw.smem_rows =~= set_int_range(0, 4294967296).filter(
            |a: int|
                exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        spec_current_rd(wg_pre[0], desc_a)->Ok_0,
                        64,
                        row,
                        k,
                    ) == Some(a),
        ).union(
            set_int_range(0, 4294967296).filter(
                |a: int|
                    exists|col: int, k: int|
                        wgmma_desc::coordinate(n_dim as int, col, k)
                            && #[trigger] general_wgmma_row(
                            l,
                            place,
                            spec_current_rd(wg_pre[0], desc_b)->Ok_0,
                            n_dim as int,
                            col,
                            k,
                        ) == Some(a),
            ),
        ));
    }
    post
}

/// Induction over a fully-retiring pending WGMMA sequence with uniform `d_reg_ids`:
/// `wgmma_retire_threads` and `wgmma_retire_ideals` take the last record's values on `d_reg_ids`,
/// preserve all other registers, and `retired_wgmma_rows` stays in `slot_a U slot_b`.
pub proof fn lemma_wgmma_retire_all_facts(
    pending: Seq<PendingWgmma>,
    cutoff: nat,
    d_id_set: Set<u32>,
    sa: int,
    a_bytes: int,
    sb: int,
    b_bytes: int,
    threads: Seq<ThreadState>,
    ideals: Seq<Map<u32, Cut>>,
)
    requires
        pending.len() >= 1,
        threads.len() == 128 && ideals.len() == 128,
        forall|pi: int|
            0 <= pi < pending.len() ==> {
                let pw = #[trigger] pending[pi];
                &&& wgmma_is_retired(pw, 0, cutoff)
                &&& pw.d_reg_ids == d_id_set
                &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
                &&& (forall|r: int| #[trigger]
                    pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + a_bytes) || (sb <= r
                        && r + 16 <= sb + b_bytes))
            },
    ensures
        wgmma_retire_threads(pending, 0, cutoff, threads).len() == 128,
        wgmma_retire_ideals(pending, 0, cutoff, ideals).len() == 128,
        forall|lt: int|
            0 <= lt < 128 ==> {
                &&& (#[trigger] wgmma_retire_threads(pending, 0, cutoff, threads)[lt]).pc
                    == threads[lt].pc
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].mem == threads[lt].mem
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].r == threads[lt].r
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].rd == threads[lt].rd
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].p == threads[lt].p
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].h == threads[lt].h
                &&& wgmma_retire_threads(pending, 0, cutoff, threads)[lt].f.len()
                    == threads[lt].f.len()
            },
        forall|lt: int, id: int|
            0 <= lt < 128 && 0 <= id < threads[lt].f.len() ==> (#[trigger] wgmma_retire_threads(
                pending,
                0,
                cutoff,
                threads,
            )[lt].f[id]) == (if d_id_set.contains(id as u32) {
                Some(pending.last().result_words[lt][id as u32])
            } else {
                threads[lt].f[id]
            }),
        forall|lt: int, id: u32|
            0 <= lt < 128 ==> #[trigger] wgmma_retire_ideals(pending, 0, cutoff, ideals)[lt].get(id)
                == (if d_id_set.contains(id) {
                Some(pending.last().result_ideals[lt][id])
            } else {
                ideals[lt].get(id)
            }),
        forall|r: int| #[trigger]
            retired_wgmma_rows(pending, 0, cutoff).contains(r) ==> (sa <= r && r + 16 <= sa
                + a_bytes) || (sb <= r && r + 16 <= sb + b_bytes),
    decreases pending.len(),
{
    reveal_with_fuel(wgmma_retire_threads, 2);
    reveal_with_fuel(wgmma_retire_ideals, 2);
    reveal_with_fuel(retired_wgmma_rows, 2);
    let last = pending.last();
    let prev = pending.drop_last();
    assert(last == pending[pending.len() - 1] && wgmma_is_retired(last, 0, cutoff));
    if pending.len() > 1 {
        assert forall|pi: int| 0 <= pi < prev.len() implies {
            let pw = #[trigger] prev[pi];
            &&& wgmma_is_retired(pw, 0, cutoff)
            &&& pw.d_reg_ids == d_id_set
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + a_bytes) || (sb <= r && r
                    + 16 <= sb + b_bytes))
        } by {
            let _ = pending[pi];
            assert(prev[pi] == pending[pi]);
        }
        lemma_wgmma_retire_all_facts(
            prev,
            cutoff,
            d_id_set,
            sa,
            a_bytes,
            sb,
            b_bytes,
            threads,
            ideals,
        );
    }
    assert(last == pending[pending.len() - 1]);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] last.result_words[lt]).dom()
        == d_id_set by {
        assert(last == pending[pending.len() - 1]);
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] last.result_ideals[lt]).dom()
        == d_id_set by {
        assert(last == pending[pending.len() - 1]);
    }
    let rt = wgmma_retire_threads(pending, 0, cutoff, threads);
    let ri = wgmma_retire_ideals(pending, 0, cutoff, ideals);
    assert forall|lt: int| 0 <= lt < 128 implies {
        &&& (#[trigger] rt[lt]).pc == threads[lt].pc
        &&& rt[lt].mem == threads[lt].mem
        &&& rt[lt].r == threads[lt].r
        &&& rt[lt].rd == threads[lt].rd
        &&& rt[lt].p == threads[lt].p
        &&& rt[lt].h == threads[lt].h
        &&& rt[lt].f.len() == threads[lt].f.len()
    } by {
        let cur_t = wgmma_retire_threads(prev, 0, cutoff, threads);
        let _ = cur_t[lt];
        assert(rt[lt] == apply_one_wgmma_thread(cur_t[lt], last.result_words[lt], d_id_set));
    }
    assert forall|lt: int, id: int| 0 <= lt < 128 && 0 <= id < threads[lt].f.len() implies (
    #[trigger] rt[lt].f[id]) == (if d_id_set.contains(id as u32) {
        Some(last.result_words[lt][id as u32])
    } else {
        threads[lt].f[id]
    }) by {
        let cur_t = wgmma_retire_threads(prev, 0, cutoff, threads);
        let _ = cur_t[lt];
        assert(rt[lt] == apply_one_wgmma_thread(cur_t[lt], last.result_words[lt], d_id_set));
        assert(cur_t[lt].f.len() == threads[lt].f.len());
        if pending.len() == 1 {
            assert(cur_t[lt] == threads[lt]);
        } else {
            assert(cur_t[lt].f[id] == (if d_id_set.contains(id as u32) {
                Some(prev.last().result_words[lt][id as u32])
            } else {
                threads[lt].f[id]
            }));
        }
        assert(last.result_words[lt].dom() == d_id_set);
    }
    let rows = retired_wgmma_rows(pending, 0, cutoff);
    assert forall|r: int| #[trigger] rows.contains(r) implies (sa <= r && r + 16 <= sa + a_bytes)
        || (sb <= r && r + 16 <= sb + b_bytes) by {
        if last.smem_rows.contains(r) {
            assert(pending[pending.len() - 1].smem_rows.contains(r));
        } else {
            assert(retired_wgmma_rows(prev, 0, cutoff).contains(r));
        }
    }
    assert forall|lt: int, id: u32| 0 <= lt < 128 implies #[trigger] ri[lt].get(id) == (
    if d_id_set.contains(id) {
        Some(last.result_ideals[lt][id])
    } else {
        ideals[lt].get(id)
    }) by {
        assert(last.result_ideals[lt].dom() == d_id_set);
        let cur_i = wgmma_retire_ideals(prev, 0, cutoff, ideals);
        if pending.len() == 1 {
            assert(cur_i[lt] == ideals[lt]);
        } else {
            assert(cur_i[lt].get(id) == (if d_id_set.contains(id) {
                Some(prev.last().result_ideals[lt][id])
            } else {
                ideals[lt].get(id)
            }));
        }
        if d_id_set.contains(id) {
            assert(ri[lt].dom().contains(id) && ri[lt][id] == last.result_ideals[lt][id]);
        } else {
            assert(ri[lt].dom().contains(id) == cur_i[lt].dom().contains(id));
            if cur_i[lt].dom().contains(id) {
                assert(ri[lt][id] == cur_i[lt][id]);
            }
        }
    }
}

} // verus!
