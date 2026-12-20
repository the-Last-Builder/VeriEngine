//! Consumer `TmaStoreS2g` epilogue pure-ALU (`cons_exit..fence`, `wait_bra..leader_bra`)
//! and `CvtRnBf16x2F32` step preservation & existence (`<= 6` args/fn).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgLayout, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::lemma_cons_wg_pc_order;
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::fragments::bf16_half;
use verikernel_model::hardware::scalar::cvt_rn_bf16_f32;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::input_valid;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: any `wg_step_sym_inst` never introduces a `PackedBf16` symbol, and preserves
/// `r[rid]` whenever `post_sym.r[rid] is PackedBf16`.
proof fn lemma_wg_pure_preserves_packed(
    lay: WgLayout,
    epi_off: u32,
    c_pid: Option<u32>,
    pre_s: WgSymFile,
    inst: KernelInst,
    post_s: WgSymFile,
)
    requires
        wg_step_sym_inst(lay, epi_off, c_pid, pre_s, inst, post_s),
    ensures
        post_s.r.len() == pre_s.r.len(),
        forall|rid: int| 0 <= rid < post_s.r.len() && (#[trigger] post_s.r[rid] is PackedBf16) ==> {
            &&& pre_s.r[rid] == post_s.r[rid]
            &&& match inst {
                KernelInst::ReadSpecial { dst_r, .. }
                | KernelInst::MovU32 { dst_r, .. }
                | KernelInst::SmemBase { dst_r, .. }
                | KernelInst::AddU32 { dst_r, .. }
                | KernelInst::SubU32 { dst_r, .. }
                | KernelInst::MulLoU32 { dst_r, .. }
                | KernelInst::MadLoU32 { dst_r, .. }
                | KernelInst::ShlB32 { dst_r, .. }
                | KernelInst::ShrU32 { dst_r, .. }
                | KernelInst::AndB32 { dst_r, .. }
                | KernelInst::XorB32 { dst_r, .. }
                | KernelInst::SelpU32 { dst_r, .. } => dst_r.id as int != rid,
                _ => true,
            }
        },
{
    reveal(wg_step_sym_u32_alu);
}

/// Helper: extract 16-bit BF16 halves of a packed 32-bit word into 2-byte LE sequences.
pub proof fn lemma_u32_bf16_halves_bytes(word: int)
    requires 0 <= word < 4294967296,
    ensures ({
        let w = word as u32;
        let lo = bf16_half(w, 0) as int;
        let hi = bf16_half(w, 1) as int;
        &&& 0 <= lo < 65536 && 0 <= hi < 65536
        &&& lo == (word % 256) + 256 * ((word / 256) % 256)
        &&& hi == ((word / 65536) % 256) + 256 * ((word / 16777216) % 256)
    }),
{
    let w = word as u32;
    assert(bf16_half(w, 0) as u32 == w % 65536u32 && bf16_half(w, 1) as u32 == w / 65536u32) by (bit_vector);
    let lo = word % 65536;
    let hi = word / 65536;
    lemma_div_denominator(word, 256, 256);
    lemma_div_denominator(word, 65536, 256);
    lemma_fundamental_div_mod(word, 256);
    lemma_fundamental_div_mod(word / 256, 256);
    lemma_fundamental_div_mod(word, 65536);
    lemma_fundamental_div_mod(hi, 256);
    lemma_small_mod((word / 16777216) as nat, 256nat);
    assert(lo == (word % 256) + 256 * ((word / 256) % 256)) by (nonlinear_arith)
        requires word == 256 * (word / 256) + word % 256,
            word / 256 == 256 * (word / 65536) + (word / 256) % 256,
            word == 65536 * (word / 65536) + lo;
    assert(hi == (hi % 256) + 256 * ((word / 16777216) % 256)) by (nonlinear_arith)
        requires hi == 256 * (hi / 256) + hi % 256, hi / 256 == word / 16777216,
            (word / 16777216) % 256 == word / 16777216;
}

/// Shared `wg_epi_inv` re-introduction for single-thread `TmaStoreS2g` steps that leave
/// `smem`, `epi_bar`, `pending_stores`, `events`, `global_ideal`, `vclock`, `cursor`, and `g.epi` unchanged.
proof fn lemma_cons_epi_tma_reg_epi_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_epi_inv(ctx, plan, pre, g), g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g {
            stmatrix_sites, fence_pc, wait_bra_pc, leader_bra_pc, ..
        } && (
            (plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc
                && forall|ch: int| 0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc)
            || (wait_bra_pc < pre.threads[t].pc < leader_bra_pc)
        ),
        128 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()), cta_state_shapes(post, ctx.n_threads()),
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u] && post.packed_regs[u] == pre.packed_regs[u],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.barriers == pre.barriers && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.events == pre.events && post.global_ideal == pre.global_ideal
            && post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
            && post.vclock == pre.vclock && post.consumer_cursor == pre.consumer_cursor,
        wg_epi_tma_thread_ok(ctx, plan, post, g, t - 128),
    ensures
        wg_epi_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let ct0 = t - 128;
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region, epi_off, epi_bytes, stmatrix_sites,
            fence_pc, arr_pc, wait_pc, wait_bra_pc, leader_bra_pc, s2g_pc, commit_pc, bulk_wait_pc, ..
        } => {
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
            reveal(wg_epi_inv);
            assert(post.threads[128].pc > s2g_pc <==> pre.threads[128].pc > s2g_pc);
            assert(post.threads[128].pc > commit_pc <==> pre.threads[128].pc > commit_pc);
            assert(post.threads[128].pc > bulk_wait_pc <==> pre.threads[128].pc > bulk_wait_pc);
            assert(wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, post.threads[128])
                == wg_passed_wait(ctx.lines(), wait_pc, wait_bra_pc, plan.pcs.ret_pc, pre.threads[128]));
            assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies {
                let wd = #[trigger] g.epi.warps_done[cw];
                &&& wd <= stmatrix_sites@.len()
                &&& (forall|lane: int, ch: int| 0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len()
                    ==> (ch < wd <==> (#[trigger] post.threads[128 + 32 * cw + lane]).pc > (#[trigger] stmatrix_sites@[ch]).pc))
            } by {
                assert forall|lane: int, ch: int| 0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() implies
                    (ch < g.epi.warps_done[cw] <==> (#[trigger] post.threads[128 + 32 * cw + lane]).pc > (#[trigger] stmatrix_sites@[ch]).pc) by {
                    if 128 + 32 * cw + lane == t { assert(stmatrix_sites@[ch].pc as nat != pre.threads[t].pc); }
                }
            }
            assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
                wg_epi_tma_thread_ok(ctx, plan, post, g, ct) by {
                if ct != ct0 { let _ = pre.threads[128 + ct]; }
            }
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies !#[trigger] post.smem_tma_sync.dom().contains(a) by {}
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by { assert(!pre.smem_tma_sync.dom().contains(a)); }
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(a) implies {
                let (w, clk) = post.smem_last_write[a];
                128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int]
                    && (g.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat))
                        && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
            } by { assert(!pre.smem_tma_sync.dom().contains(a)); }
            assert forall|a: int| eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
                let o = post.smem_unpublished_generic[a];
                128 <= (o as int) < ctx.n_threads() && !g.epi.fenced[(o as int) - 128]
                    && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
            } by { reveal(spec_smem_write_observed); assert(!pre.smem_tma_sync.dom().contains(a)); }
            if g.epi.s2g_issued && !g.epi.s2g_retired && g.epi.s2g_read_done {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.pending_stores[0].snapshot_bytes[k]]
                    #![trigger post.pending_stores[0].snapshot_ideals[k]]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                    &&& wg_out_bytes_ok(ctx, plan, row, col, post.pending_stores[0].snapshot_bytes[k])
                    &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat)
                } by { assert(wg_keep_bytes(pre.pending_stores[0].snapshot_bytes[k])) by { reveal(wg_keep_bytes); } }
            }
            if g.epi.s2g_retired {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.events[128][k]]
                    #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = ((ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc, (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc);
                    let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
                    let ev = post.events[128][k];
                    &&& ev.is_write && ev.addr == addr && ev.width == 2
                    &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                    &&& post.global_ideal.get(addr) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat))
                } by { assert(wg_keep_bytes(pre.events[128][k].bytes)) by { reveal(wg_keep_bytes); } }
            }
            lemma_wg_epi_tma_intro(ctx, plan, post, g);
        },
        _ => {},
    }
}

/// Prepare & verify `CvtRnBf16x2F32` step witness and BF16 output-bound facts at `pc`.
proof fn lemma_cons_epi_cvt_prep(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (res: (CtaState, int, Reg32, int))
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, fence_pc, .. }
            && plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc
            && (forall|ch: int| 0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc),
        ctx.lines()[pre.threads[t].pc as int] matches FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { .. } },
    ensures ({
        let (post, word, dst_r, k) = res;
        let lay = plan.layout;
        let ct = t - 128;
        let pc = pre.threads[t].pc as int;
        let (lr, lc) = wg_cell_coord(ctx, plan, ct, 2 * k);
        let (hr, hc) = wg_cell_coord(ctx, plan, ct, 2 * k + 1);
        &&& 0 <= 2 * k + 1 < lay.num_acc() && (dst_r.id as int) < plan.sym_at@[pc].r.len()
        &&& plan.sym_at@[pc + 1] == WgSymFile {
            r: plan.sym_at@[pc].r.update(dst_r.id as int, WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 }),
            ..plan.sym_at@[pc]
        }
        &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t)
        &&& (forall|p2: CtaState| #[trigger] cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t) ==> p2 == post)
        &&& cta_state_shapes(post, ctx.n_threads()) && cta_threads_well_formed(post)
        &&& post.threads[t] == (ThreadState {
            scalar_ordinal: pre.threads[t].scalar_ordinal + 1,
            ..spec_with_pc(spec_set_r(pre.threads[t], dst_r.id, word), pre.threads[t].pc + 1)
        })
        &&& 0 <= word < 4294967296
        &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![word % 256, (word / 256) % 256])
        &&& wg_out_bytes_ok(ctx, plan, hr, hc, seq![(word / 65536) % 256, (word / 16777216) % 256])
        &&& post.packed_regs[t] == pre.packed_regs[t]
            .insert((dst_r.id, 0int), contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat))
            .insert((dst_r.id, 1int), contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat))
        &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u] && post.packed_regs[u] == pre.packed_regs[u])
        &&& post.ideal_regs == pre.ideal_regs && post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
        &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
        &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic
        &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
        &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
        &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma == pre.barrier_phase_tma
        &&& post.events == pre.events && post.global_ideal == pre.global_ideal
        &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
        &&& post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
        &&& post.pending_stores == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas
        &&& post.wg_reg_cap == pre.wg_reg_cap && post.next_bulk_group == pre.next_bulk_group
        &&& post.bar_epoch == pre.bar_epoch && post.block_branch_history == pre.block_branch_history
        &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
        &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.next_wgmma_group == pre.next_wgmma_group
        &&& (forall|wg: int| 0 <= wg < pre.wgmma_unfenced_f.len() && wg != t / 128 ==> post.wgmma_unfenced_f[wg] == pre.wgmma_unfenced_f[wg])
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    let pc = pre.threads[t].pc as int;
    let (dst_r, hi_f, lo_f) = match ctx.lines()[pc] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => (dst_r, hi_f, lo_f),
        _ => (Reg32 { id: 0 }, RegF32 { id: 0 }, RegF32 { id: 0 }),
    };
    assert((dst_r.id as int) < plan.sym_at@[pc].r.len() && exists|k: int| #![trigger pcs.cons_acc_regs@[2 * k]]
        0 <= 2 * k + 1 < pcs.cons_acc_regs@.len() && pcs.cons_acc_regs@[2 * k] == lo_f
        && pcs.cons_acc_regs@[2 * k + 1] == hi_f
        && plan.sym_at@[pc + 1] == WgSymFile {
            r: plan.sym_at@[pc].r.update(dst_r.id as int, WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 }),
            ..plan.sym_at@[pc]
        }) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    let k = choose|k: int| #![trigger pcs.cons_acc_regs@[2 * k]]
        0 <= 2 * k + 1 < pcs.cons_acc_regs@.len() && pcs.cons_acc_regs@[2 * k] == lo_f
        && pcs.cons_acc_regs@[2 * k + 1] == hi_f
        && plan.sym_at@[pc + 1] == WgSymFile {
            r: plan.sym_at@[pc].r.update(dst_r.id as int, WgSymU32::PackedBf16 { lo_acc: (2 * k) as u32, hi_acc: (2 * k + 1) as u32 }),
            ..plan.sym_at@[pc]
        };
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && pre.threads[t].r.len() == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat
        && ctx.members[t].target_arch == ctx.l.target_arch) by {
        reveal(WgCtx::wf); reveal(wg_cta_inv); reveal(wg_prologue_inv); let _ = pre.threads[t];
    }
    let lo_b = g.acc_words[ct][2 * k];
    let hi_b = g.acc_words[ct][2 * k + 1];
    let (lr, lc) = wg_cell_coord(ctx, plan, ct, 2 * k);
    let (hr, hc) = wg_cell_coord(ctx, plan, ct, 2 * k + 1);
    let steps = lay.trips() * (lay.k_steps as nat);
    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    assert(spec_current_f(pre.threads[t], lo_f) == Ok(lo_b) && spec_current_f(pre.threads[t], hi_f) == Ok(hi_b)
        && ideal_reg(pre.threads[t], pre_iv, lo_f) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat))
        && ideal_reg(pre.threads[t], pre_iv, hi_f) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat))
        && wg_acc_word_ok(ctx, plan, ct, 2 * k, lo_b, contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat), steps)
        && wg_acc_word_ok(ctx, plan, ct, 2 * k + 1, hi_b, contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat), steps)
        && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0
        && (dst_r.id as int) < pre.threads[t].r.len()) by {
        reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
        let _ = pre.threads[128 + ct]; let _ = g.wgmma_k[cwg];
        let _ = pcs.cons_acc_regs@[2 * k]; let _ = pcs.cons_acc_regs@[2 * k + 1];
        if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc {
            assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
        }
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        super::wgmma_queue::lemma_wg_latest_pending(pre.pending_wgmmas, wg as int, lo_f.id);
        super::wgmma_queue::lemma_wg_latest_pending(pre.pending_wgmmas, wg as int, hi_f.id);
        reveal(super::wgmma_queue::wg_pending_of);
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16nat * steps == lay.k_val as nat) by (nonlinear_arith)
            requires lay.tile_k == 16 * lay.k_steps, lay.k_val == lay.tile_k * lay.trips();
        reveal(wg_acc_word_ok);
    }
    lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f })) by { assert((t / 128) as nat == wg); }
    assert(lay.out_dtype is Bf16 && plan.cs.valid(&ctx.s) && input_valid(&ctx.s, &ctx.inp)
        && plan.cs.batch_dims@.len() == 0 && plan.cs.epilogue is Identity
        && plan.cs.out_dtype == lay.out_dtype && plan.cs.lhs_buf == lay.lhs_buf
        && plan.cs.rhs_buf == lay.rhs_buf && plan.cs.out_buf == lay.out_buf
        && plan.cs.m_dim == DimSource::Const(lay.m_val) && plan.cs.n_dim == DimSource::Const(lay.n_val)
        && plan.cs.k_dim == DimSource::Const(lay.k_val) && steps <= plan.err.steps_max
        && plan.err.sound(ctx.l.target_arch, plan.cs.bound_lhs, plan.cs.bound_rhs, lay.out_dtype,
            plan.cs.k_dim.max_val(), plan.cs.abs_tol, false, verimath_model::CoreDy { m: 1, e: 0 })
        && 0 <= lr < (lay.m_val as int) && 0 <= lc < (lay.n_val as int)
        && 0 <= hr < (lay.m_val as int) && 0 <= hc < (lay.n_val as int)) by {
        reveal(WgCtx::wf); reveal(binding); reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_layout_valid);
        reveal(crate::tiled::dot_error::DotLoopErrorPlan::sound);
        lemma_wg_plan_env_valid(ctx, plan, t, lay.trips()); reveal(WgEvalEnv::valid);
        super::epi_global_store::lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (cwg, ct % 128, 2 * k), (cwg, ct % 128, 2 * k));
        super::epi_global_store::lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (cwg, ct % 128, 2 * k + 1), (cwg, ct % 128, 2 * k + 1));
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16nat * steps == lay.k_val as nat) by (nonlinear_arith)
            requires lay.tile_k == 16 * lay.k_steps, lay.k_val == lay.tile_k * lay.trips();
        let cy = ctx.ctx0().coords.cta_y as int; let cx = ctx.ctx0().coords.cta_x as int;
        assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int)
            && (cx + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int)) by (nonlinear_arith);
    }
    lemma_wg_dot_output_ok(&ctx.s, &ctx.inp, WgOutAccArgs { arch: ctx.l.target_arch, cs: plan.cs, err: plan.err, row: lr, col: lc, k_full: lay.k_val as nat, steps, f32_bits: lo_b });
    lemma_wg_dot_output_ok(&ctx.s, &ctx.inp, WgOutAccArgs { arch: ctx.l.target_arch, cs: plan.cs, err: plan.err, row: hr, col: hc, k_full: lay.k_val as nat, steps, f32_bits: hi_b });
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    let (post, word) = lemma_epi_cvt_bf16x2_step(cc, pre, t, dst_r, hi_f, lo_f);
    lemma_u32_bf16_halves_bytes(word);
    assert(cta_threads_well_formed(post)) by {
        assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] spec_state_well_formed(post.threads[u]) by {
            assert(spec_state_well_formed(pre.threads[u]));
        }
    }
    (post, word, dst_r, k)
}

/// Existence & preservation of `TmaStoreS2g` pure ALU and `CvtRnBf16x2F32` steps.
pub proof fn lemma_cons_epi_tma_pure_or_cvt(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (post: CtaState)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g {
            stmatrix_sites, fence_pc, wait_bra_pc, leader_bra_pc, ..
        } && (
            (plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc
                && forall|ch: int| 0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc)
            || (wait_bra_pc < pre.threads[t].pc < leader_bra_pc)
        ),
    ensures
        cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t)
            ==> p2 == post,
        wg_cta_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    match ctx.lines()[pc] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { .. } } => {
            let (post, word, dst_r, k) = lemma_cons_epi_cvt_prep(ctx, plan, pre, g, t);
            assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
                reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
                assert(128 + ct == t); let _ = pre.threads[128 + ct];
                assert forall|cwg: int| 0 <= cwg < lay.cons_wgs as int
                    && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc implies
                    #[trigger] post.wgmma_unfenced_f[1 + cwg] == pre.wgmma_unfenced_f[1 + cwg] by {
                    if 1 + cwg == t / 128 {
                        super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
                        if g.wgmma_k[cwg] < lay.k_steps as nat { let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]; }
                        assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
                    }
                }
            }
            lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
            assert(wg_epi_tma_thread_ok(ctx, plan, post, g, ct)) by {
                reveal(wg_epi_inv);
                assert(128 + ct == t); let _ = pre.threads[128 + ct];
                assert forall|rid: int| 0 <= rid < plan.sym_at@[pc + 1].r.len() implies
                    match #[trigger] plan.sym_at@[pc + 1].r[rid] {
                        WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                            let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                            let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
                            &&& post.threads[t].r[rid] is Some
                            &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![post.threads[t].r[rid]->Some_0 % 256, (post.threads[t].r[rid]->Some_0 / 256) % 256])
                            &&& wg_out_bytes_ok(ctx, plan, hr, hc, seq![(post.threads[t].r[rid]->Some_0 / 65536) % 256, (post.threads[t].r[rid]->Some_0 / 16777216) % 256])
                            &&& post.packed_regs[t].get((rid as u32, 0)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat))
                            &&& post.packed_regs[t].get((rid as u32, 1)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat))
                        },
                        _ => true,
                    } by {
                    if rid != dst_r.id as int {
                        assert(plan.sym_at@[pc + 1].r[rid] == plan.sym_at@[pc].r[rid]);
                        let _ = plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid];
                    }
                }
            }
            lemma_cons_epi_tma_reg_epi_inv(ctx, plan, pre, post, g, t);
            reveal(wg_cta_inv);
            post
        },
        _ => {
            let epi_off = wg_plan_epi_off(plan);
            let c_pid = wg_plan_c_param_id(plan);
            let cwg = ct / 128;
            let wg = (1 + cwg) as nat;
            lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
            lemma_wg_c_param_in_dom(ctx, plan, t);
            assert(wg_sym_file_wf(lay, epi_off, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(ctx.lines()[pc]->Inst_inst is MovF32)
                && wg_step_sym_inst(lay, epi_off, c_pid, plan.sym_at@[pc], ctx.lines()[pc]->Inst_inst, plan.sym_at@[pc + 1])) by {
                reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
            }
            assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
                && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t])
                && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
                reveal(wg_prologue_inv); reveal(wg_cons_inv);
                assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
                let _ = pre.threads[128 + ct]; let _ = g.wgmma_k[cwg];
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                    assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
            lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
            let sc = WgSymStepCtx {
                s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(),
                contexts: ctx.members, env: wg_eval_env(ctx, plan, t, lay.trips()), c_param_id: c_pid, t,
            };
            let post = lemma_wg_pure_step_cta(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1]);
            lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], post);
            assert forall|p2: CtaState| #[trigger]
                cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, p2, t)
                implies p2 == post by {
                lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], p2);
                assert(p2.threads =~= post.threads);
            }
            lemma_wg_pure_preserves_packed(lay, epi_off, c_pid, plan.sym_at@[pc], ctx.lines()[pc]->Inst_inst, plan.sym_at@[pc + 1]);
            assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
                reveal(wg_cons_inv); assert(128 + ct == t && post.threads[t].f == pre.threads[t].f);
            }
            lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
            assert(wg_epi_tma_thread_ok(ctx, plan, post, g, ct)) by {
                reveal(wg_epi_inv);
                assert(128 + ct == t); let _ = pre.threads[128 + ct];
                assert forall|rid: int| 0 <= rid < plan.sym_at@[pc + 1].r.len() implies
                    match #[trigger] plan.sym_at@[pc + 1].r[rid] {
                        WgSymU32::PackedBf16 { lo_acc, hi_acc } => {
                            let (lr, lc) = wg_cell_coord(ctx, plan, ct, lo_acc as int);
                            let (hr, hc) = wg_cell_coord(ctx, plan, ct, hi_acc as int);
                            &&& post.threads[t].r[rid] is Some
                            &&& wg_out_bytes_ok(ctx, plan, lr, lc, seq![post.threads[t].r[rid]->Some_0 % 256, (post.threads[t].r[rid]->Some_0 / 256) % 256])
                            &&& wg_out_bytes_ok(ctx, plan, hr, hc, seq![(post.threads[t].r[rid]->Some_0 / 65536) % 256, (post.threads[t].r[rid]->Some_0 / 16777216) % 256])
                            &&& post.packed_regs[t].get((rid as u32, 0)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), lr, lc, lay.k_val as nat))
                            &&& post.packed_regs[t].get((rid as u32, 1)) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), hr, hc, lay.k_val as nat))
                        },
                        _ => true,
                    } by {
                    if plan.sym_at@[pc + 1].r[rid] is PackedBf16 {
                        assert(plan.sym_at@[pc].r[rid] == plan.sym_at@[pc + 1].r[rid] && post.threads[t].r[rid] == pre.threads[t].r[rid]);
                        let _ = plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid];
                    }
                }
            }
            lemma_cons_epi_tma_reg_epi_inv(ctx, plan, pre, post, g, t);
            reveal(wg_cta_inv);
            post
        },
    }
}

} // verus!
