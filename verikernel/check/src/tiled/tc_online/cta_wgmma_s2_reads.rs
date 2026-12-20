//! Shared-memory rows, swizzled addresses and joined clocks for Stage 2.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_vt_fence::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Proves `general_wgmma_tile_readable` on `V_T` and exact BF16 half/ideal lookup at `kb in 0..4`.
pub(super) proof fn lemma_s2_rows(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, wg: int, kb: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= kb < 4,
        cta_state_shapes(st, ctx.n_threads()),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        g.vt.ready,
        g.vt.iter == g.th[128 * wg].iter,
        g.q_phase is Ready,
        g.vt.iter < ctx.num_iters(),
        st.threads[128 * wg].pc == s2_issue_pc(ctx, kb) as nat,
        forall|lt: int|
            0 <= lt < 128 ==> #[trigger] spec_current_rd(
                st.threads.subrange(128 * wg, 128 * wg + 128)[lt],
                s2_step_args(ctx, wg, kb).desc_b,
            ) == Ok(
                encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B),
            ),
    ensures
        ({
            let a = s2_step_args(ctx, wg, kb);
            let leader = 128 * wg;
            let wg_pre = st.threads.subrange(leader, leader + 128);
            let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
            let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
            let halves = smem_halves(st.smem);
            let iter = g.th[leader].iter;
            let n_dim = ctx.geo().feat_dim as int;
            let wb = spec_current_rd(st.threads[leader], a.desc_b)->Ok_0;
            &&& iter < ctx.num_iters() && g.vt.ready && g.vt.iter == iter
            &&& general_wgmma_tile_readable(
                &ctx.l,
                ctx.place(),
                wg_pre,
                vc_wg,
                acq_wg,
                st,
                halves,
                a.desc_b,
                n_dim,
            )
            &&& (forall|col: int, k: int|
                wgmma_desc::coordinate(n_dim, col, k) ==> {
                    let rb = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k);
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k);
                    let vh = ctx.v_half((iter as int) * 64 + 16 * kb + k, col);
                    &&& rb is Some && ctx.vt_base() <= rb->Some_0 && rb->Some_0 + 16
                        <= ctx.vt_base() + n_dim * 128
                    &&& halves.dom().contains(hb) && halves[hb] == vh
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(vh as int)),
                    )
                })
        }),
{
    hide(general_wgmma_row);
    hide(Storage::decode);
    hide(Cut::point);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(smem_byte_readable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let a = s2_step_args(ctx, wg, kb);
    let leader = 128 * wg;
    let iter = g.th[leader].iter;
    let n_dim = ctx.geo().feat_dim as int;
    let wb = encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B);
    let wg_pre = st.threads.subrange(leader, leader + 128);

    let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
    let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(st.vclock, leader, leader + 128, ctx.n_threads(), leader, leader);
    assert(vc_wg.len() == ctx.n_threads());
    let rar = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    assert(wg_pre[0] == st.threads[leader]);
    assert(spec_current_rd(wg_pre[0], a.desc_b) == Ok(wb));
    assert(spec_current_rd(st.threads[leader], a.desc_b) == Ok(wb));
    lemma_vt_loads_disjoint(ctx, st, g);
    assert forall|col: int, k: int| wgmma_desc::coordinate(n_dim, col, k) implies {
        let rb = #[trigger] general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k);
        let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k);
        let vh = ctx.v_half((iter as int) * 64 + 16 * kb + k, col);
        &&& rb is Some && ctx.vt_base() <= rb->Some_0 && rb->Some_0 + 16 <= ctx.vt_base() + n_dim
            * 128
        &&& smem_free_of_pending_loads(st.pending_loads, rb->Some_0, 16)
        &&& smem_halves(st.smem).dom().contains(hb) && smem_halves(st.smem)[hb] == vh
        &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
            Cut::point(Storage::Bf16.decode(vh as int)),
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
        lemma_s2_half(ctx, st, g, kb, col, k);
        let rb = general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k)->Some_0;
        assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
            (#[trigger] st.pending_loads[i]).smem_addr,
            st.pending_loads[i].total_bytes,
            rb,
            16,
        ) by {
            touch(st.pending_loads[i]);
        }
        assert forall|x: int| rb <= x < rb + 16 implies #[trigger] smem_byte_readable(
            vc_wg,
            acq_wg,
            st,
            x,
            true,
        ) by {
            lemma_vt_join_read(ctx, st, g, leader, x);
        }
    }
}

proof fn lemma_s2_half(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, kb: int, col: int, k: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_smem(ctx, st, g),
        g.vt.ready,
        0 <= kb < 4,
        wgmma_desc::coordinate(ctx.geo().feat_dim as int, col, k),
    ensures
        ({
            let n_dim = ctx.geo().feat_dim as int;
            let wb = encode_general_wgmma_desc(
                ctx.vt_base() + 32 * kb,
                16,
                1024,
                SwizzleKind::Xor128B,
            );
            let rb = general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k);
            let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k);
            let vh = ctx.v_half((g.vt.iter as int) * 64 + 16 * kb + k, col);
            &&& rb is Some && ctx.vt_base() <= rb->Some_0 && rb->Some_0 + 16 <= ctx.vt_base()
                + n_dim * 128
            &&& smem_halves(st.smem).dom().contains(hb) && smem_halves(st.smem)[hb] == vh
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, hb) == Some(
                Cut::point(Storage::Bf16.decode(vh as int)),
            )
        }),
{
    hide(tma_swizzle_addr);
    hide(general_wgmma_row);
    hide(Storage::decode);
    hide(Cut::point);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_arena_binding(ctx);
    lemma_hopper_arena_disjoint(ctx);
    let n_dim = ctx.geo().feat_dim as int;
    let wb = encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B);
    let rar = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
    lemma_smem_parts(ctx, st, g);
    lemma_general_wgmma_row_swizzled(
        &ctx.l,
        ctx.place(),
        ctx.geo().arena_region,
        rar,
        ctx.vt_base(),
        32 * kb,
        SwizzleKind::Xor128B,
        n_dim,
        col,
        k,
    );
    let rb = general_wgmma_row(&ctx.l, ctx.place(), wb, n_dim, col, k)->Some_0;
    assert(general_wgmma_half_addr(&ctx.l, ctx.place(), wb, n_dim, col, k) == tc_swz_half_addr(
        ctx.vt_base(),
        col,
        16 * kb + k,
    ));
    touch(tc_swz_half_addr(ctx.vt_base(), col, 16 * kb + k));
}

proof fn lemma_vt_loads_disjoint(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_pending(ctx, st, g),
        g.q_phase is Ready,
    ensures
        forall|i: int|
            0 <= i < st.pending_loads.len() ==> (#[trigger] st.pending_loads[i]).smem_addr
                + st.pending_loads[i].total_bytes <= ctx.vt_base(),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_arena_disjoint(ctx);
    reveal(tc_inv_pending);
    assert forall|i: int| 0 <= i < st.pending_loads.len() implies (
    #[trigger] st.pending_loads[i]).smem_addr + st.pending_loads[i].total_bytes
        <= ctx.vt_base() by {
        assert(tc_pending_load_ok(ctx, g, st.pending_loads[i]));
    }
}

proof fn lemma_vt_join_read(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, leader: int, x: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_smem(ctx, st, g),
        cta_state_shapes(st, ctx.n_threads()),
        0 <= leader,
        leader + 128 <= ctx.n_threads(),
        g.vt.ready,
        g.vt.iter == g.th[leader].iter,
        st.threads[leader].pc > ctx.plan.lp.vt_bar_post_pc as nat,
        ctx.vt_base() <= x < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128,
    ensures
        smem_byte_readable(
            vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads()),
            tma_acq_join_range(st.tma_acquired, leader, leader + 128),
            st,
            x,
            true,
        ),
{
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(tc_swz_half_addr);
    hide(smem_byte_writable);
    lemma_smem_parts(ctx, st, g);
    let (d, j) = lemma_vt_byte_to_cell(ctx, x);
    touch(tc_swz_half_addr(ctx.vt_base(), d, j));
    touch(st.threads[leader]);
    assert(smem_byte_readable(st.vclock[leader], st.tma_acquired[leader], st, x, true));
    let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
    let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
    lemma_vclock_join_ge_wf(st.vclock, leader, leader + 128, ctx.n_threads(), leader, leader);
    assert(vc_wg.len() == ctx.n_threads());
    let mid = CtaState {
        vclock: st.vclock.update(leader, vc_wg),
        tma_acquired: st.tma_acquired.update(leader, acq_wg),
        ..st
    };
    assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] vc_wg[u])
        >= st.vclock[leader][u] by {
        lemma_vclock_join_ge_wf(st.vclock, leader, leader + 128, ctx.n_threads(), leader, u);
    }
    assert forall|mb: int| #[trigger]
        st.tma_acquired[leader].dom().contains(mb) implies acq_wg.dom().contains(mb) && acq_wg[mb]
        >= st.tma_acquired[leader][mb] by {
        lemma_tma_acq_join_dom_ge(st.tma_acquired, leader, leader + 128, leader, mb);
    }
    lemma_smem_byte_rw_mono(st, mid, leader, x, true);
}

} // verus!
