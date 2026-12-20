//! Blackwell Stage-2 LdV row-address and V-fragment helpers.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_ld::*;
use super::cta_mma_wframe::*;
use super::cta_pat_sound::*;
use super::plan_types::*;
use super::types::*;
use super::v_transpose::*;
use super::v_transpose_addr::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Build the `TransposeTileSpec` for Stage-2 V panel `(cs, dh, k_blk, dp)`.
pub open spec fn mma_s2_v_spec(
    ctx: TcCtaCtx,
    cs: nat,
    dh: int,
    k_blk: int,
    dp: int,
) -> TransposeTileSpec {
    TransposeTileSpec {
        v_base: ctx.v_slot_addr(cs, dh),
        vt_base: 0,
        v_stride: 64,
        vt_stride: 64,
        v_rows: 32,
        vt_rows: 64,
        j0: 16 * k_blk,
        d0: 16 * dp,
        sw_v: SwizzleKind::Xor128B,
        sw_vt: SwizzleKind::Xor128B,
        col_major_quads: false,
    }
}

/// At the load instruction the lane has completed all six address steps.
pub proof fn lemma_s2_ld_addr(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    u: int,
    info: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= u < 128,
        mma_in_s2(ctx.plan.pcs, pre.threads[u].pc),
        mma_classify_s2(
            ctx.plan.pcs.stage2_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[u].pc as int,
        ) == (MmaS2Kind::LdV { dh: info.0, k_blk: info.1, dp: info.2 }),
    ensures
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[u].iter);
            let lane = ctx.t_lane(u);
            spec_current_r(pre.threads[u], ctx.plan.lp.lsc@[8]) == Ok(
                tc_swz_half_addr(
                    ctx.v_slot_addr(cs, info.0),
                    16 * info.1 + (lane % 16),
                    16 * info.2 + 8 * (lane / 16),
                ),
            )
        }),
{
    hide(tma_swizzle_addr);
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    reveal(mma_th_s2_inv);
    let (dh, k_blk, dp) = info;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let pc = pre.threads[u].pc as int;
    let lsc = ctx.plan.lp.lsc@;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[u].iter);
    let lane = ctx.t_lane(u);
    assert(pc == mma_s2_swz_pc(s2_pc, dh, k_blk, dp) + 6);
    assert(pc >= mma_s2_dp_base(s2_pc, dh, k_blk));
    assert(mma_th_s2_inv(ctx, pre, g, u));
    assert(swz_step_ok(
        pre.threads[u],
        lsc[8],
        lsc[9],
        lsc[10],
        ctx.v_slot_addr(cs, dh),
        16 * k_blk + (lane % 16),
        32 * dp + (lane / 16) * 16,
        6,
    ));
    reveal(tc_swz_half_addr);
}

/// Isolated per-lane preparation for Stage-2 `LdV` row address and SMEM readability.
#[verifier::rlimit(70)]
pub proof fn lemma_s2_ld_row_ok(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int, p: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_smem(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4 && 0 <= p < 32 && g.q_phase is Ready,
        mma_in_s2(ctx.plan.pcs, pre.threads[32 * gw].pc),
        pre.threads[32 * gw + p].pc == pre.threads[32 * gw].pc,
        g.th[32 * gw + p].iter == g.th[32 * gw].iter,
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[32 * gw].iter);
            &&& mma_classify_s2(
                ctx.plan.pcs.stage2_pc as int,
                ctx.geo().d_halves as int,
                pre.threads[32 * gw].pc as int,
            ) is LdV
            &&& g.slots[cs as int] is Readable
            &&& g.slots[cs as int]->Readable_iter == g.th[32 * gw].iter
            &&& tma_has_acquired(
                pre.tma_acquired[32 * gw],
                ctx.full_bar_addr(cs),
                g.slots[cs as int]->Readable_ep,
            )
        }),
    ensures
        ({
            let leader = 32 * gw;
            let u = leader + p;
            let pc = pre.threads[leader].pc;
            let lsc = ctx.plan.lp.lsc@;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            let range = placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0;
            match mma_classify_s2(
                ctx.plan.pcs.stage2_pc as int,
                ctx.geo().d_halves as int,
                pc as int,
            ) {
                MmaS2Kind::LdV { dh, k_blk, dp } => {
                    let v_h = ctx.v_slot_addr(cs, dh);
                    let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
                    let a = tc_swz_half_addr(v_h, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16));
                    &&& spec_state_well_formed(pre.threads[u])
                    &&& spec_current_r(pre.threads[u], lsc[8]) == Ok(a)
                    &&& a == spec.blackwell_ld_row(p, true)
                    &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
                    &&& ctx.k_slot_addr(cs, 0) <= a && a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
                    ctx.geo().kv_tile_bytes as int)
                    &&& mma_ld_row_ok(pre, gw, a)
                },
                _ => false,
            }
        }),
{
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    let u = leader + p;
    let pc = pre.threads[leader].pc as int;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let iter = g.th[leader].iter;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    assert(spec_state_well_formed(pre.threads[u]) && pre.threads.len() == 128 && pre.vclock.len()
        == 128 && pre.tma_acquired.len() == 128 && g.slots.len() == ctx.geo().stages as nat) by {
        reveal(tc_inv_shapes);
        assert(pre.threads[u].pc == pc as nat);
    }
    lemma_mma_slot_disjoint(ctx, cs, cs);
    lemma_mma_s2_inst(ctx, pc);
    let ep = g.slots[cs as int]->Readable_ep;
    match mma_classify_s2(s2_pc, dh_n, pc) {
        MmaS2Kind::LdV { dh, k_blk, dp } => {
            let v_h = ctx.v_slot_addr(cs, dh);
            let a = tc_swz_half_addr(v_h, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16));
            lemma_s2_ld_addr(ctx, pre, g, u, (dh, k_blk, dp));
            assert(ctx.t_lane(u) == p);
            assert(spec_current_r(pre.threads[u], ctx.plan.lp.lsc@[8]) == Ok(a));
            assert(a == mma_s2_v_spec(ctx, cs, dh, k_blk, dp).blackwell_ld_row(p, true)) by {
                reveal(TransposeTileSpec::blackwell_ld_row);
                reveal(TransposeTileSpec::v_addr);
                reveal(tc_swz_half_addr);
                if p < 16 {
                    assert(p % 16 == p && p / 16 == 0);
                } else {
                    assert(p % 16 == p - 16 && p / 16 == 1);
                }
            }
            lemma_mma_tile_row_swz(v_h, 32, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16));
            assert(placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base <= a && a + 16 <= placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.base + placement::general_binding(
                &ctx.l,
                ctx.place(),
                ctx.geo().arena_region,
            )->Some_0.bytes) by {
                lemma_mma_arena_range(ctx);
            }
            lemma_mma_row_free_of_pending(ctx, pre, g, cs, false, a);
            lemma_mma_kv_row_readable(ctx, pre, g, gw, cs, a);
            assert(tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, ep)) by {
                reveal(tc_inv_smem);
                assert(g.slots[cs as int] is Readable);
                assert(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep));
            }
            assert forall|c: int| 0 <= c < 8 implies #[trigger] mma_row_bf16_ok(pre, a, c) by {
                let hc = tc_swz_half_addr(v_h, 16 * k_blk + (p % 16), 16 * dp + 8 * (p / 16) + c);
                assert(hc == a + 2 * c);
            }
        },
        _ => {},
    }
}

/// Map the two transposed panels back to the stored halves for one data lane.
#[verifier::rlimit(40)]
pub proof fn lemma_s2_ld_vfrag(
    ctx: TcCtaCtx,
    tr: BlackwellLoadStep,
    gw_lane: (int, int),
    iter_ep: (nat, nat),
    info: (int, int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= gw_lane.0 < 4 && 0 <= gw_lane.1 < 32,
        0 <= info.0 < ctx.geo().d_halves && 0 <= info.1 < 2 && 0 <= info.2 < 4,
        tr.panel2,
        tr.dst_r4 == [
            ctx.plan.lp.lsc@[8],
            ctx.plan.lp.lsc@[9],
            ctx.plan.lp.lsc@[10],
            ctx.plan.lp.lsc@[11],
        ],
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, iter_ep.0);
            let spec = mma_s2_v_spec(ctx, cs, info.0, info.1, info.2);
            &&& tc_kv_tile_ok(ctx, tr.pre, cs, info.0, true, iter_ep.0, iter_ep.1)
            &&& (forall|k: int, col: int|
                0 <= k < 16 && 0 <= col < 8 ==> #[trigger] blackwell_bfrag_cell_ok(
                    spec,
                    tr,
                    gw_lane.0,
                    k,
                    col,
                ))
        }),
    ensures
        mma_s2_vfrag_ok(
            ctx,
            tr.post,
            iter_ep.0,
            32 * gw_lane.0 + gw_lane.1,
            info.0,
            info.1,
            info.2,
        ),
{
    hide(Storage::decode);
    hide(Cut::point);
    hide(TcCtaCtx::v_half);
    hide(bf16_half);
    hide(tc_swz_half_addr);
    lemma_mma_ctx_facts(ctx);
    let (gw, lane) = gw_lane;
    let (dh, k_blk, dp) = info;
    let iter = iter_ep.0;
    let u = 32 * gw + lane;
    let cs = tc_c_slot(ctx.geo().stages as nat, iter);
    let spec = mma_s2_v_spec(ctx, cs, dh, k_blk, dp);
    let v_h = tc_kv_tile_base(ctx, cs, dh, true);
    reveal(TransposeTileSpec::v_addr);
    reveal(mma_s2_vfrag_ok);
    assert forall|ib: int, panel: int, hb: int|
        0 <= ib < 2 && 0 <= panel < 2 && 0 <= hb < 2 implies #[trigger] mma_s2_vfrag_cell(
        ctx,
        tr.post,
        iter,
        u,
        dh,
        k_blk,
        dp,
        ib,
        panel,
        hb,
    ) by {
        lemma_lane_coverage(lane, ib, hb);
        assert(ctx.t_lane(u) == lane);
        let (k_loc, c_loc) = b_coord(lane, ib, hb);
        assert(blackwell_bfrag_cell_ok(spec, tr, gw, k_loc, c_loc));
        let ha = tc_swz_half_addr(v_h, 16 * k_blk + k_loc, 16 * dp + 8 * panel + c_loc);
        if panel == 0 {
            assert(spec.v_addr(k_loc, c_loc) == ha) by {
                reveal(tc_swz_half_addr);
            }
        } else {
            assert(spec.v_addr(k_loc, 8 + c_loc) == ha) by {
                reveal(tc_swz_half_addr);
            }
        }
        assert(smem_halves(tr.pre.smem).dom().contains(ha));
    }
}

} // verus!
