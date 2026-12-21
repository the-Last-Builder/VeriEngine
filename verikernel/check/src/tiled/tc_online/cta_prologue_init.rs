//! Initial CTA state invariant establishment (`lemma_tc_initial_inv`) for
//! two-stage tensor-core online rescaling.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_th::*;
use super::plan_extract::*;
use super::plan_prologue::*;
use super::plan_sym::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Construct initial valid `row_scores` witness for all `(r_loc, j)`.
proof fn lemma_initial_row_scores(ctx: TcCtaCtx) -> (rs: Seq<Seq<int>>)
    requires
        ctx.wf(),
    ensures
        rs.len() == ctx.geo().br as nat,
        forall|r_loc: int|
            0 <= r_loc < ctx.geo().br as int ==> {
                &&& (#[trigger] rs[r_loc]).len() == ctx.kv_limit()
                &&& (forall|j: int|
                    0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                        ctx.geo().feat_dim,
                        ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
                        rs[r_loc][j],
                    ))
            },
{
    lemma_cta_ctx_coords(ctx);
    assert(ctx.geo().seq_len == ctx.sp().seq_len) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    let geo = ctx.geo();
    let rs = Seq::new(
        geo.br as nat,
        |r_loc: int|
            Seq::new(
                ctx.kv_limit() as nat,
                |j: int|
                    choose|w: int| #[trigger]
                        tc_scaled_score(geo.feat_dim, ctx.row_dot(ctx.q_cta_row0() + r_loc, j), w),
            ),
    );
    assert forall|r_loc: int| 0 <= r_loc < geo.br as int implies {
        &&& (#[trigger] rs[r_loc]).len() == ctx.kv_limit()
        &&& (forall|j: int|
            0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                geo.feat_dim,
                ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
                rs[r_loc][j],
            ))
    } by {
        assert forall|j: int| 0 <= j < ctx.kv_limit() implies #[trigger] tc_scaled_score(
            geo.feat_dim,
            ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
            rs[r_loc][j],
        ) by {
            let _w = lemma_exists_scaled_score(ctx, ctx.q_cta_row0() + r_loc, j);
        }
    }
    rs
}

/// Construct the canonical initial `TcCtaGhost` given valid `row_scores`.
pub open spec fn tc_initial_ghost(ctx: TcCtaCtx, row_scores: Seq<Seq<int>>) -> TcCtaGhost {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    let dummy_dot = TcStage1DotChain {
        q: Seq::empty(),
        k: Seq::empty(),
        dots: Seq::empty(),
        words: Seq::empty(),
        choices: Seq::empty(),
    };
    let dummy_acc = TcOnlineAccState {
        t: 0,
        k_done: 0,
        m_word: 0xc180_0000,
        m_ideal: Cut::point(-16real),
        num_word: 0,
        mass_word: 0,
        mass_ge_one: false,
    };
    let dummy_tile = TcBf16TileStep {
        lo: 0,
        hi: 0,
        m_new: 0,
        m_new_ideal: Cut::point(0real),
        alpha: 0,
        num_rescaled: 0,
        mass_rescaled: 0,
        p_bf16: Seq::empty(),
        mass_w: Seq::empty(),
        mass_next: 0,
        dots: Seq::empty(),
        num_words: Seq::empty(),
        choices: Seq::empty(),
    };
    let th0 = TcThreadGhost {
        iter: 0,
        q_waited: false,
        slot_laps: Seq::new(geo.stages as nat, |_: int| 0nat),
        empty_laps: Seq::new(geo.stages as nat, |_: int| 0nat),
        s1_step: 0,
        s2_step: 0,
        s1_dots: Seq::new(geo.s_reg_count(), |_: int| dummy_dot),
        s_scaled: Seq::new(geo.s_reg_count(), |_: int| 0int),
        p_f32: Seq::new(geo.s_reg_count(), |_: int| 0int),
        p_bf16: Seq::new(geo.s_reg_count(), |_: int| 0u16),
        o_acc: Seq::new(geo.o_reg_count(), |_: int| dummy_acc),
        o_tile: Seq::new(geo.o_reg_count(), |_: int| dummy_tile),
        m_prev: (0, 0),
        m_prev_ideal: (Cut::point(0real), Cut::point(0real)),
        alpha: (0, 0),
        mass_tile: (0, 0),
        o_norm_f32: Seq::new(geo.o_reg_count(), |_: int| 0int),
        o_out_bf16: Seq::new(geo.o_reg_count(), |_: int| 0u16),
    };
    TcCtaGhost {
        q_phase: TcQPhase::Uninit,
        slots: Seq::new(geo.stages as nat, |_: int| TcSlotPhase::Uninit),
        vt: TcVtGhost {
            iter: 0,
            warps_done: Seq::new(n / 32, |_: int| 0nat),
            fenced: Seq::new(n, |_: int| false),
            ready: false,
        },
        epi: TcEpiGhost {
            warps_done: Seq::new(n / 32, |_: int| 0nat),
            fenced: Seq::new(n, |_: int| false),
            bar1_done: false,
            stores_issued: 0,
            stores_committed: false,
            store_read: Seq::new(n_tiles, |_: int| false),
            store_retired: Seq::new(n_tiles, |_: int| false),
            store_ev_base: Seq::new(n_tiles, |_: int| 0int),
        },
        row_scores,
        th: Seq::new(n, |_: int| th0),
    }
}

/// Prologue PC ordering facts needed at initial state `pc == 0`.
proof fn lemma_init_pc_order(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        0 < ctx.pm.init_if_pc && ctx.pm.init_if_pc < ctx.pm.bar0_pc,
        ctx.pm.bar0_pc < ctx.pm.load_if_pc && ctx.pm.load_if_pc < ctx.pm.q_wait_pc,
        ctx.pm.q_wait_pc + 3 <= ctx.pm.loop_hdr_pc < ctx.lines().len(),
        ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc,
        ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc,
        ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.loop_exit_pc,
        ctx.geo().backend == TcBackend::Wgmma ==> ctx.plan.lp.vt_start_pc > 0,
{
    assert(0 < ctx.pm.init_if_pc && ctx.pm.init_if_pc < ctx.pm.bar0_pc && ctx.pm.bar0_pc
        < ctx.pm.load_if_pc && ctx.pm.load_if_pc < ctx.pm.q_wait_pc && ctx.pm.q_wait_pc + 3
        <= ctx.pm.loop_hdr_pc < ctx.lines().len() && ctx.plan.pcs.loop_hdr_pc == ctx.pm.loop_hdr_pc
        && ctx.plan.pcs.bar0_pc == ctx.pm.bar0_pc) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(tc_prologue_valid);
    }
    assert(ctx.plan.pcs.loop_hdr_pc < ctx.plan.pcs.loop_exit_pc && (ctx.geo().backend
        == TcBackend::Wgmma ==> ctx.plan.lp.vt_start_pc > 0)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        if ctx.geo().backend == TcBackend::Wgmma {
            reveal(tc_wgmma_loop_valid);
            reveal(wgmma_vt_block_valid);
        } else {
            reveal(super::plan_mma::tc_mma_loop_valid);
        }
    }
}

/// Initial `tc_inv_shapes` proof.
proof fn lemma_init_shapes(ctx: TcCtaCtx, row_scores: Seq<Seq<int>>)
    requires
        ctx.wf(),
        row_scores.len() == ctx.geo().br as nat,
        forall|r_loc: int|
            0 <= r_loc < ctx.geo().br as int ==> {
                &&& (#[trigger] row_scores[r_loc]).len() == ctx.kv_limit()
                &&& (forall|j: int|
                    0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                        ctx.geo().feat_dim,
                        ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
                        row_scores[r_loc][j],
                    ))
            },
    ensures
        tc_inv_shapes(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_init_pc_order(ctx);
    let th0 = spec_initial_state_for_program(&ctx.p, ctx.mem);
    assert(spec_state_well_formed(th0) && spec_state_reg_counts_match(th0, &ctx.p)) by {
        reveal(TcCtaCtx::wf);
        reveal(binding);
    }
    let bpc = (ctx.plan.pcs.loop_hdr_pc + 2) as nat;
    assert(Seq::new(0nat, |_: int| (bpc, false)) =~= Seq::<(nat, bool)>::empty());
    reveal(tc_inv_shapes);
}

/// Initial `tc_inv_barriers`, `tc_inv_smem`, `tc_inv_pending`, and `tc_inv_events` proof.
proof fn lemma_init_mem_bar_pending_events(ctx: TcCtaCtx, row_scores: Seq<Seq<int>>)
    requires
        ctx.wf(),
    ensures
        tc_inv_barriers(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
        tc_inv_smem(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
        tc_inv_pending(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
        tc_inv_events(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_init_pc_order(ctx);
    let st = cta_initial(&ctx.p, ctx.mem, ctx.n_threads());
    let g0 = tc_initial_ghost(ctx, row_scores);
    let geo = ctx.geo();
    assert((geo.n_wgs == 1 || geo.n_wgs == 2) && (geo.d_halves == 1 || geo.d_halves == 2) && (
    geo.feat_dim == 64 || geo.feat_dim == 128) && ctx.n_threads() >= 128 && (geo.backend
        == TcBackend::Wgmma ==> ctx.n_threads() == 128 * (geo.n_wgs as nat))) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    assert(tc_inv_barriers(ctx, st, g0)) by {
        reveal(tc_inv_barriers);
    }
    assert(tc_inv_smem(ctx, st, g0)) by {
        reveal(tc_inv_smem);
        if geo.backend == TcBackend::Wgmma {
            let spw = tc_vt_spw(geo);
            assert(ctx.n_threads() / 32 == 4 * (geo.n_wgs as int));
            assert forall|d: int, j: int|
                #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
                0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
                let gw = (d / 16) / spw;
                0 <= gw < (ctx.n_threads() / 32) as int && g0.vt.warps_done[gw] == 0
            } by {
                assert(0 <= d / 16 < (geo.feat_dim as int) / 16);
                if spw == 2 {
                    assert(0 <= (d / 16) / 2 < 4);
                } else {
                    assert(spw == 1 && (d / 16) / 1 == d / 16);
                }
            }
        }
    }
    assert(tc_inv_pending(ctx, st, g0)) by {
        reveal(tc_inv_pending);
    }
    assert(tc_inv_events(ctx, st, g0)) by {
        reveal(tc_inv_events);
        let n_tiles = (geo.n_wgs * geo.d_halves) as int;
        assert(n_tiles == (geo.n_wgs as int) * (geo.d_halves as int));
        assert forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh
                < geo.d_halves as int implies !#[trigger] g0.epi.store_retired[w * (
        geo.d_halves as int) + dh] by {
            assert(0 <= w * (geo.d_halves as int) + dh < n_tiles);
        }
    }
}

/// Initial `tc_inv_threads` proof (`pc == 0 < loop_hdr_pc` -> `tc_th_prologue_ok` with all-`Unknown` `sf0`).
proof fn lemma_init_threads(ctx: TcCtaCtx, row_scores: Seq<Seq<int>>)
    requires
        ctx.wf(),
    ensures
        tc_inv_threads(
            ctx,
            cta_initial(&ctx.p, ctx.mem, ctx.n_threads()),
            tc_initial_ghost(ctx, row_scores),
        ),
{
    lemma_cta_ctx_coords(ctx);
    lemma_init_pc_order(ctx);
    let st = cta_initial(&ctx.p, ctx.mem, ctx.n_threads());
    let g0 = tc_initial_ghost(ctx, row_scores);
    reveal(tc_inv_threads);
    reveal(tc_sym_agrees);
    reveal(tc_prologue_sf_at);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies tc_th_prologue_ok(ctx, st, g0, t) by {
        assert(st.threads[t].pc == 0);
        assert(tc_prologue_sf_at(ctx, 0) is Some);
    }
}

/// Establish `tc_cta_inv(ctx, cta_initial(...), g0)` at the start of every CTA run.
pub proof fn lemma_tc_initial_inv(ctx: TcCtaCtx) -> (g0: TcCtaGhost)
    requires
        ctx.wf(),
    ensures
        tc_cta_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
        g0 == tc_initial_ghost(ctx, g0.row_scores),
{
    let rs = lemma_initial_row_scores(ctx);
    lemma_init_shapes(ctx, rs);
    lemma_init_mem_bar_pending_events(ctx, rs);
    lemma_init_threads(ctx, rs);
    tc_initial_ghost(ctx, rs)
}

} // verus!
