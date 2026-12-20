//! Packed BF16 values across conversions and scalar operations.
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
use super::cons_wgmma_sync::*;
use super::epi_cvt_fence::*;
use super::epi_geom::WgCvtCtx;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: any `wg_step_sym_inst` never introduces a `PackedBf16` symbol, and preserves
/// `r[rid]` whenever `post_sym.r[rid] is PackedBf16`.
pub(super) proof fn lemma_wg_pure_preserves_packed(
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
        forall|rid: int|
            0 <= rid < post_s.r.len() && (#[trigger] post_s.r[rid] is PackedBf16) ==> {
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
    requires
        0 <= word < 4294967296,
    ensures
        ({
            let w = word as u32;
            let lo = bf16_half(w, 0) as int;
            let hi = bf16_half(w, 1) as int;
            &&& 0 <= lo < 65536 && 0 <= hi < 65536
            &&& lo == (word % 256) + 256 * ((word / 256) % 256)
            &&& hi == ((word / 65536) % 256) + 256 * ((word / 16777216) % 256)
        }),
{
    let w = word as u32;
    assert(bf16_half(w, 0) as u32 == w % 65536u32 && bf16_half(w, 1) as u32 == w / 65536u32)
        by (bit_vector);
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
        requires
            word == 256 * (word / 256) + word % 256,
            word / 256 == 256 * (word / 65536) + (word / 256) % 256,
            word == 65536 * (word / 65536) + lo,
    ;
    assert(hi == (hi % 256) + 256 * ((word / 16777216) % 256)) by (nonlinear_arith)
        requires
            hi == 256 * (hi / 256) + hi % 256,
            hi / 256 == word / 16777216,
            (word / 16777216) % 256 == word / 16777216,
    ;
}

/// Shared `wg_epi_inv` re-introduction for single-thread `TmaStoreS2g` steps that leave
/// `smem`, `epi_bar`, `pending_stores`, `events`, `global_ideal`, `vclock`, `cursor`, and `g.epi` unchanged.
pub(super) proof fn lemma_cons_epi_tma_reg_epi_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_epi_inv(ctx, plan, pre, g),
        g.bar_done,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g {
            stmatrix_sites,
            fence_pc,
            wait_bra_pc,
            leader_bra_pc,
            ..
        } && ((plan.pcs.cons_exit_label_pc < pre.threads[t].pc < fence_pc && forall|ch: int|
            0 <= ch < stmatrix_sites@.len() ==> stmatrix_sites@[ch].pc as nat != pre.threads[t].pc)
            || (wait_bra_pc < pre.threads[t].pc < leader_bra_pc)),
        128 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_state_shapes(post, ctx.n_threads()),
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                && post.packed_regs[u] == pre.packed_regs[u],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.events == pre.events
            && post.global_ideal == pre.global_ideal && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group && post.vclock == pre.vclock
            && post.consumer_cursor == pre.consumer_cursor,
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
            epi_bar_region,
            epi_off,
            epi_bytes,
            stmatrix_sites,
            fence_pc,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            leader_bra_pc,
            s2g_pc,
            commit_pc,
            bulk_wait_pc,
            ..
        } => {
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            reveal(wg_epi_inv);
            assert(post.threads[128].pc > s2g_pc <==> pre.threads[128].pc > s2g_pc);
            assert(post.threads[128].pc > commit_pc <==> pre.threads[128].pc > commit_pc);
            assert(post.threads[128].pc > bulk_wait_pc <==> pre.threads[128].pc > bulk_wait_pc);
            assert(wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                post.threads[128],
            ) == wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                pre.threads[128],
            ));
            assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies {
                let wd = #[trigger] g.epi.warps_done[cw];
                &&& wd <= stmatrix_sites@.len()
                &&& (forall|lane: int, ch: int|
                    0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() ==> (ch < wd <==> (
                    #[trigger] post.threads[128 + 32 * cw + lane]).pc > (
                    #[trigger] stmatrix_sites@[ch]).pc))
            } by {
                assert forall|lane: int, ch: int|
                    0 <= lane < 32 && 0 <= ch < stmatrix_sites@.len() implies (ch
                    < g.epi.warps_done[cw] <==> (#[trigger] post.threads[128 + 32 * cw + lane]).pc
                    > (#[trigger] stmatrix_sites@[ch]).pc) by {
                    if 128 + 32 * cw + lane == t {
                        assert(stmatrix_sites@[ch].pc as nat != pre.threads[t].pc);
                    }
                }
            }
            assert forall|ct: int|
                #![trigger post.threads[128 + ct]]
                0 <= ct < lay.cons_threads() implies wg_epi_tma_thread_ok(
                ctx,
                plan,
                post,
                g,
                ct,
            ) by {
                if ct != ct0 {
                    let _ = pre.threads[128 + ct];
                }
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (
                epi_bytes as int) implies !#[trigger] post.smem_tma_sync.dom().contains(a) by {}
            assert forall|a: int|
                eaddr <= a < eaddr + (
                epi_bytes as int) implies !#[trigger] post.smem_last_reads.dom().contains(a) by {
                assert(!pre.smem_tma_sync.dom().contains(a));
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (epi_bytes as int)
                    && #[trigger] post.smem_last_write.dom().contains(a) implies {
                let (w, clk) = post.smem_last_write[a];
                128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int] && (
                g.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains(
                    (eb, 0nat),
                ) && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
            } by {
                assert(!pre.smem_tma_sync.dom().contains(a));
            }
            assert forall|a: int|
                eaddr <= a < eaddr + (epi_bytes as int)
                    && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
                let o = post.smem_unpublished_generic[a];
                128 <= (o as int) < ctx.n_threads() && !g.epi.fenced[(o as int) - 128]
                    && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                    post,
                    o as int,
                    a,
                )
            } by {
                reveal(spec_smem_write_observed);
                assert(!pre.smem_tma_sync.dom().contains(a));
            }
            if g.epi.s2g_issued && !g.epi.s2g_retired && g.epi.s2g_read_done {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.pending_stores[0].snapshot_bytes[k]]
                    #![trigger post.pending_stores[0].snapshot_ideals[k]]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = (
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                    );
                    &&& wg_out_bytes_ok(
                        ctx,
                        plan,
                        row,
                        col,
                        post.pending_stores[0].snapshot_bytes[k],
                    )
                    &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    )
                } by {
                    assert(wg_keep_bytes(pre.pending_stores[0].snapshot_bytes[k])) by {
                        reveal(wg_keep_bytes);
                    }
                }
            }
            if g.epi.s2g_retired {
                let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
                assert forall|k: int|
                    #![trigger post.events[128][k]]
                    #![trigger contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + k / (lay.tile_n as int), (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + k % (lay.tile_n as int), lay.k_val as nat)]
                    0 <= k < elems implies {
                    let (r_loc, c_loc) = (k / (lay.tile_n as int), k % (lay.tile_n as int));
                    let (row, col) = (
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + c_loc,
                    );
                    let addr = cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.ctx0(),
                        lay.out_buf,
                        seq![row, col],
                    );
                    let ev = post.events[128][k];
                    &&& ev.is_write && ev.addr == addr && ev.width == 2
                    &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
                    &&& post.global_ideal.get(addr) == Some(
                        contraction_exact_cut(
                            &ctx.inp,
                            lay.lhs_buf as int,
                            lay.rhs_buf as int,
                            Seq::empty(),
                            row,
                            col,
                            lay.k_val as nat,
                        ),
                    )
                } by {
                    assert(wg_keep_bytes(pre.events[128][k].bytes)) by {
                        reveal(wg_keep_bytes);
                    }
                }
            }
            lemma_wg_epi_tma_intro(ctx, plan, post, g);
        },
        _ => {},
    }
}

} // verus!
