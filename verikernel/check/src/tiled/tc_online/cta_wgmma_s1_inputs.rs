//! Readability and exact values of the two Stage-1 input tiles.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_reads::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use crate::tiled::tc_step::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `Q` tile readability proof (zero `tc_inv_{barriers,threads,events}` / `tc_wgmma_local_inv`).
pub(super) proof fn lemma_s1_q_tile_readable(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        cta_state_shapes(st, ctx.n_threads()),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        g.q_phase is Ready,
        tma_has_acquired(
            tma_acq_join_range(st.tma_acquired, 128 * wg, 128 * wg + 128),
            ctx.q_bar_addr(),
            0nat,
        ),
        ({
            let a = s1_step_args(ctx, wg, step);
            let wa = encode_general_wgmma_desc(
                ctx.q_tile_addr(wg, step / 4) + 32 * (step % 4),
                16,
                1024,
                SwizzleKind::Xor128B,
            );
            let wg_pre = st.threads.subrange(128 * wg, 128 * wg + 128);
            forall|lt: int|
                0 <= lt < 128 ==> #[trigger] spec_current_rd(wg_pre[lt], a.desc_a) == Ok(wa)
        }),
    ensures
        ({
            let a = s1_step_args(ctx, wg, step);
            let leader = 128 * wg;
            let wg_pre = st.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
            let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
            let halves = smem_halves(st.smem);
            let wa = spec_current_rd(st.threads[leader], a.desc_a)->Ok_0;
            let q0 = ctx.q_wg_smem_base(wg);
            &&& general_wgmma_tile_readable(
                &ctx.l,
                ctx.place(),
                wg_pre,
                vc_wg,
                acq_wg,
                st,
                halves,
                a.desc_a,
                64,
            )
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(64, line, k) ==> {
                    let ra = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k);
                    let ha = general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, line, k);
                    let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + line, 16 * step + k);
                    &&& ra is Some && q0 <= ra->Some_0 && ra->Some_0 + 16 <= q0 + (
                    ctx.geo().q_wg_bytes as int)
                    &&& halves.dom().contains(ha) && halves[ha] == qh
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, ha) == Some(
                        Cut::point(Storage::Bf16.decode(qh as int)),
                    )
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(general_wgmma_row);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(tc_kv_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(tc_vt_spw);
    hide(smem_byte_writable);
    hide(tc_pending_wgmma_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_binding(ctx);
    lemma_hopper_arena_disjoint(ctx);
    reveal(tc_inv_smem);
    reveal(tc_inv_pending);
    let a = s1_step_args(ctx, wg, step);
    let dh = step / 4;
    let ks = step % 4;
    let leader = 128 * wg;
    let qa = ctx.q_tile_addr(wg, dh);
    let wa = encode_general_wgmma_desc(qa + 32 * ks, 16, 1024, SwizzleKind::Xor128B);
    let wg_pre = st.threads.subrange(leader, leader + 128);
    let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
    let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
    assert(wg_pre[0] == st.threads[leader]);
    let rar = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    assert(tc_q_tile_ok(ctx, st, wg, dh));
    assert(ctx.q_wg_smem_base(wg) <= qa && qa + 8192 <= ctx.q_wg_smem_base(wg)
        + ctx.geo().q_wg_bytes as int);
    assert forall|line: int, k: int| wgmma_desc::coordinate(64, line, k) implies {
        let ra = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k);
        let ha = general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, line, k);
        let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + line, 16 * step + k);
        &&& ra is Some && ctx.q_wg_smem_base(wg) <= ra->Some_0 && ra->Some_0 + 16
            <= ctx.q_wg_smem_base(wg) + (ctx.geo().q_wg_bytes as int)
        &&& smem_free_of_pending_loads(st.pending_loads, ra->Some_0, 16)
        &&& smem_halves(st.smem).dom().contains(ha) && smem_halves(st.smem)[ha] == qh
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, ha) == Some(
            Cut::point(Storage::Bf16.decode(qh as int)),
        )
        &&& (forall|x: int|
            ra->Some_0 <= x < ra->Some_0 + 16 ==> #[trigger] smem_byte_readable(
                vc_wg,
                acq_wg,
                st,
                x,
                true,
            ))
    } by {
        lemma_general_wgmma_row_swizzled(
            &ctx.l,
            ctx.place(),
            ctx.geo().arena_region,
            rar,
            qa,
            32 * ks,
            SwizzleKind::Xor128B,
            64,
            line,
            k,
        );
        let ra = general_wgmma_row(&ctx.l, ctx.place(), wa, 64, line, k)->Some_0;
        assert(16 * ks + k == 16 * ks + 8 * (k / 8) + (k % 8) && 64 * dh + 16 * ks + k == 16 * step
            + k);
        assert(general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, line, k) == tc_swz_half_addr(
            qa,
            line,
            16 * ks + k,
        ));
        assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
            (#[trigger] st.pending_loads[i]).smem_addr,
            st.pending_loads[i].total_bytes,
            ra,
            16,
        ) by {
            assert(tc_pending_load_ok(ctx, g, st.pending_loads[i]));
        }
        assert forall|x: int| ra <= x < ra + 16 implies #[trigger] smem_byte_readable(
            vc_wg,
            acq_wg,
            st,
            x,
            true,
        ) by {
            assert(st.smem.dom().contains(x));
        }
    }
}

/// Isolated `K[cs]` tile readability proof (zero `tc_inv_{barriers,threads,events}` / `tc_wgmma_local_inv`).
pub(super) proof fn lemma_s1_k_tile_readable(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        cta_state_shapes(st, ctx.n_threads()),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        ({
            let leader = 128 * wg;
            let iter = g.th[leader].iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let ep = iter / (ctx.geo().stages as nat);
            let a = s1_step_args(ctx, wg, step);
            let wb = encode_general_wgmma_desc(
                ctx.k_slot_addr(cs, step / 4) + 32 * (step % 4),
                16,
                1024,
                SwizzleKind::Xor128B,
            );
            let wg_pre = st.threads.subrange(leader, leader + 128);
            &&& (match g.slots[cs as int] {
                TcSlotPhase::Readable { ep: e, iter: i, .. } => e == ep && i == iter,
                _ => false,
            })
            &&& tma_has_acquired(
                tma_acq_join_range(st.tma_acquired, leader, leader + 128),
                ctx.full_bar_addr(cs),
                ep,
            )
            &&& (forall|lt: int|
                0 <= lt < 128 ==> #[trigger] spec_current_rd(wg_pre[lt], a.desc_b) == Ok(wb))
        }),
    ensures
        ({
            let a = s1_step_args(ctx, wg, step);
            let leader = 128 * wg;
            let wg_pre = st.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
            let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
            let halves = smem_halves(st.smem);
            let iter = g.th[leader].iter;
            let cs = tc_c_slot(ctx.geo().stages as nat, iter);
            let wb = spec_current_rd(st.threads[leader], a.desc_b)->Ok_0;
            let k0 = ctx.k_slot_addr(cs, 0);
            &&& general_wgmma_tile_readable(
                &ctx.l,
                ctx.place(),
                wg_pre,
                vc_wg,
                acq_wg,
                st,
                halves,
                a.desc_b,
                64,
            )
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(64, line, k) ==> {
                    let rb = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, 64, line, k);
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, line, k);
                    let kh = ctx.k_half((iter as int) * 64 + line, 16 * step + k);
                    &&& rb is Some && k0 <= rb->Some_0 && rb->Some_0 + 16 <= k0 + (
                    ctx.geo().kv_tile_bytes as int)
                    &&& halves.dom().contains(hb) && halves[hb] == kh
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(kh as int)),
                    )
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(general_wgmma_row);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(tc_q_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(tc_vt_spw);
    hide(smem_byte_writable);
    hide(tc_pending_wgmma_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_binding(ctx);
    lemma_hopper_arena_disjoint(ctx);
    reveal(tc_inv_smem);
    reveal(tc_inv_pending);
    let a = s1_step_args(ctx, wg, step);
    let dh = step / 4;
    let ks = step % 4;
    let leader = 128 * wg;
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let ep = iter / (ctx.geo().stages as nat);
    let ka = ctx.k_slot_addr(cs, dh);
    let wb = encode_general_wgmma_desc(ka + 32 * ks, 16, 1024, SwizzleKind::Xor128B);
    let wg_pre = st.threads.subrange(leader, leader + 128);
    let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
    let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
    assert(wg_pre[0] == st.threads[leader]);
    let rar = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    touch(g.slots[cs as int]);
    assert(tc_kv_tile_ok(ctx, st, cs, dh, false, iter, ep));
    assert forall|line: int, k: int| wgmma_desc::coordinate(64, line, k) implies {
        let rb = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, 64, line, k);
        let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, line, k);
        let kh = ctx.k_half((iter as int) * 64 + line, 16 * step + k);
        &&& rb is Some && ctx.k_slot_addr(cs, 0) <= rb->Some_0 && rb->Some_0 + 16
            <= ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int)
        &&& smem_free_of_pending_loads(st.pending_loads, rb->Some_0, 16)
        &&& smem_halves(st.smem).dom().contains(hb) && smem_halves(st.smem)[hb] == kh
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
            Cut::point(Storage::Bf16.decode(kh as int)),
        )
        &&& (forall|x: int|
            rb->Some_0 <= x < rb->Some_0 + 16 ==> #[trigger] smem_byte_readable(
                vc_wg,
                acq_wg,
                st,
                x,
                true,
            ))
    } by {
        lemma_general_wgmma_row_swizzled(
            &ctx.l,
            ctx.place(),
            ctx.geo().arena_region,
            rar,
            ka,
            32 * ks,
            SwizzleKind::Xor128B,
            64,
            line,
            k,
        );
        let rb = general_wgmma_row(&ctx.l, ctx.place(), wb, 64, line, k)->Some_0;
        assert(16 * ks + k == 16 * ks + 8 * (k / 8) + (k % 8) && 64 * dh + 16 * ks + k == 16 * step
            + k);
        assert(general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, line, k) == tc_swz_half_addr(
            ka,
            line,
            16 * ks + k,
        ));
        assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
            (#[trigger] st.pending_loads[i]).smem_addr,
            st.pending_loads[i].total_bytes,
            rb,
            16,
        ) by {
            assert(tc_pending_load_ok(ctx, g, st.pending_loads[i]));
        }
        assert forall|x: int| rb <= x < rb + 16 implies #[trigger] smem_byte_readable(
            vc_wg,
            acq_wg,
            st,
            x,
            true,
        ) by {
            assert(st.smem.dom().contains(x));
        }
    }
}

} // verus!
