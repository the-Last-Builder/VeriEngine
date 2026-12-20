//! Blackwell Stage-2 tile-step, fold-Cut, and cell-coordinate helpers.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_p_bf16::*;
use super::error_p_hw::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Update `TcBf16TileStep` after executing Stage-2 width-16 dot `k_blk in {0, 1}`.
pub open spec fn mma_update_s2_tile(
    tile: TcBf16TileStep,
    k_blk: int,
    ch: u32,
    out_w: u32,
    arch: TargetArch,
) -> TcBf16TileStep {
    if k_blk == 0 {
        let dot1 = Bf16Dot { c: out_w, ..tile.dots[1] };
        let w2 = resolve_bf16_dot(dot1, arch, 0u32)->Some_0;
        TcBf16TileStep {
            dots: seq![tile.dots[0], dot1],
            num_words: seq![tile.num_words[0], out_w, w2],
            choices: seq![ch, 0u32],
            ..tile
        }
    } else {
        TcBf16TileStep {
            num_words: seq![tile.num_words[0], tile.num_words[1], out_w],
            choices: seq![tile.choices[0], ch],
            ..tile
        }
    }
}

/// Exact algebraic `Samples::fold` numerator step for `m` keys via `quantity::sum_cuts`.
pub proof fn lemma_s2_fold_step_sum_cuts(
    ctx: TcCtaCtx,
    rv: TcStage1RowVecs,
    coords: (int, int, int),  // (row, col, lo)
    mi: Cut,
    m: nat,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= coords.0 < ctx.kv_limit() <= ctx.geo().seq_len as int,
        0 <= coords.1 < ctx.geo().feat_dim as int,
        0 <= coords.2 && coords.2 + (m as int) <= ctx.kv_limit(),
        mi.wf() && rv.valid(),
        rv.base.seq_len == ctx.kv_limit() && rv.d_head == ctx.geo().feat_dim,
        forall|j: int|
            0 <= j < ctx.kv_limit() ==> {
                &&& (#[trigger] rv.base.active[j]) == (j <= coords.0)
                &&& rv.base.dots[j] == ctx.row_dot(coords.0, j)
                &&& rv.v_halves[j] == ctx.v_half(j, coords.1)
            },
    ensures
        rv.samples().fold(0, coords.2 + (m as int), mi).numerator == rv.samples().fold(
            0,
            coords.2,
            mi,
        ).numerator.add(
            quantity::sum_cuts(
                m,
                |k: int|
                    tc_weight_ideal(ctx, coords.0, coords.2 + k, mi).mul(
                        Cut::point(Storage::Bf16.decode(ctx.v_half(coords.2 + k, coords.1) as int)),
                    ),
            ),
        ),
    decreases m,
{
    reveal(TcStage1RowVecs::valid);
    let (row, col, lo) = coords;
    let xs = rv.samples();
    let f = |k: int|
        tc_weight_ideal(ctx, row, lo + k, mi).mul(
            Cut::point(Storage::Bf16.decode(ctx.v_half(lo + k, col) as int)),
        );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < xs.scores.len() implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
            lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        }
    }
    lemma_fold(xs, 0, lo, mi);
    if m == 0 {
        verimath_check::model_proofs::analysis::addition::lemma_add_zero(
            xs.fold(0, lo, mi).numerator,
        );
    } else {
        let mm1 = (m - 1) as nat;
        let j = lo + (mm1 as int);
        lemma_s2_fold_step_sum_cuts(ctx, rv, coords, mi, mm1);
        assert forall|k: int| 0 <= k < m as int implies (#[trigger] f(k)).wf() by {
            let jk = lo + k;
            let _ = rv.base.active[jk];
            lemma_point(Storage::Bf16.decode(ctx.v_half(jk, col) as int));
            if jk <= row {
                assert(xs.scores[jk].wf());
                verimath_check::model_proofs::analysis::addition::lemma_sub(xs.scores[jk], mi);
                verimath_check::model_proofs::analysis::exponential::lemma_exp(
                    xs.scores[jk].sub(mi),
                );
                verimath_check::model_proofs::analysis::ring::lemma_mul(
                    xs.scores[jk].sub(mi).exp(),
                    Cut::point(Storage::Bf16.decode(ctx.v_half(jk, col) as int)),
                );
            } else {
                lemma_point(0real);
                verimath_check::model_proofs::analysis::ring::lemma_mul(
                    Cut::point(0real),
                    Cut::point(Storage::Bf16.decode(ctx.v_half(jk, col) as int)),
                );
            }
        }
        lemma_sum_cuts_wf(mm1, f);
        let _ = rv.base.active[j];
        if j <= row {
            assert(xs.term(j, mi).numerator == f(mm1 as int));
        } else {
            verimath_check::model_proofs::analysis::ring::lemma_mul_points(
                0real,
                Storage::Bf16.decode(ctx.v_half(j, col) as int),
            );
            assert(xs.term(j, mi).numerator == f(mm1 as int));
        }
        verimath_check::model_proofs::analysis::addition::lemma_add_assoc(
            xs.fold(0, lo, mi).numerator,
            quantity::sum_cuts(mm1, f),
            f(mm1 as int),
        );
    }
}

/// Preserve `tc_bf16_tile_valid` when updating `tile` with hardware output at `k_blk in {0, 1}`.
pub proof fn lemma_s2_tile_step_ok(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    k_blk: int,
    ch_out: (u32, u32),
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        tc_bf16_tile_valid(rv, acc, tile),
        tile.hi - tile.lo == 32,
        k_blk == 0 || k_blk == 1,
        resolve_bf16_dot(tile.dots[k_blk], rv.base.arch, ch_out.0) == Some(ch_out.1),
    ensures
        ({
            let tile2 = mma_update_s2_tile(tile, k_blk, ch_out.0, ch_out.1, rv.base.arch);
            &&& tc_bf16_tile_valid(rv, acc, tile2)
            &&& tile2.num_words[k_blk + 1] == ch_out.1
            &&& tile2.lo == tile.lo && tile2.hi == tile.hi
            &&& tile2.m_new == tile.m_new && tile2.m_new_ideal == tile.m_new_ideal
            &&& tile2.mass_next == tile.mass_next && tile2.p_bf16 == tile.p_bf16
            &&& tile2.num_rescaled == tile.num_rescaled
        }),
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    reveal(tc_bf16_tile_valid);
    let arch = rv.base.arch;
    let (ch, out_w) = ch_out;
    let tile2 = mma_update_s2_tile(tile, k_blk, ch, out_w, arch);
    if k_blk == 0 {
        lemma_tc_hw_bounds(arch);
        lemma_tc_online_rescale_step(rv, acc, tile.m_new, tile.m_new_ideal, tile.alpha);
        let nv0 = Storage::F32.decode(tile.num_rescaled);
        let mv0 = Storage::F32.decode(tile.mass_rescaled);
        assert(0real <= mv0 <= 8192real && abs(nv0) <= 10000real) by (nonlinear_arith)
            requires
                0 <= acc.t < 128 && 0 <= tile.lo <= 4096,
                0real <= mv0 <= (3real / 2real + ((acc.t + 1) as real) / 1024real + (
                tile.lo as real) / 1048576real) * (tile.lo as real),
                abs(nv0) <= (33real / 32real + ((acc.t + 1) as real) / 1048576real + (
                tile.lo as real) / 524288real) * mv0 + ((acc.t + 1 + tile.lo) as real)
                    / 4194304real,
        ;
        let dot0 = tile.dots[0];
        assert forall|j: int| #![trigger dot0.a[j]] #![trigger dot0.b[j]] 0 <= j < 16 implies {
            let av = Storage::Bf16.decode(dot0.a[j] as int);
            let bv = Storage::Bf16.decode(dot0.b[j] as int);
            &&& Storage::Bf16.finite(dot0.a[j] as int) && 0real <= av <= 129real / 128real
            &&& Storage::Bf16.finite(dot0.b[j] as int) && abs(bv) <= 1real
        } by {
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + j,
                tile.m_new,
                tile.p_bf16[j],
                tile.mass_w[j],
            ));
        }
        assert(dot0.permits(arch, out_w));
        lemma_tc_bf16_dot_step_err(arch, dot0, out_w);
        let w1_v = Storage::F32.decode(out_w as int);
        assert(abs(w1_v) <= 20000real) by (nonlinear_arith)
            requires
                abs(nv0) <= 10000real,
                0real <= sum_bf16_prefix(dot0.a, 16) <= 16real * (129real / 128real),
                abs(sum_bf16_prod_prefix(dot0.a, dot0.b, 16)) <= sum_bf16_prefix(dot0.a, 16),
                abs(w1_v - (nv0 + sum_bf16_prod_prefix(dot0.a, dot0.b, 16))) <= (11real
                    / 16777216real) * (abs(nv0) + sum_bf16_prefix(dot0.a, 16)) + 3real
                    / 16777216real,
        ;
        let dot1 = Bf16Dot { c: out_w, ..tile.dots[1] };
        assert forall|j: int| #![trigger dot1.a[j]] #![trigger dot1.b[j]] 0 <= j < 16 implies {
            &&& Storage::Bf16.finite(dot1.a[j] as int) && abs(
                Storage::Bf16.decode(dot1.a[j] as int),
            ) <= 2real
            &&& Storage::Bf16.finite(dot1.b[j] as int) && abs(
                Storage::Bf16.decode(dot1.b[j] as int),
            ) <= 1real
        } by {
            let _ = tile.dots[1];
            let i = 16 + j;
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + i,
                tile.m_new,
                tile.p_bf16[i],
                tile.mass_w[i],
            ));
        }
        let _w2 = lemma_bf16_dot_feasible(dot1, arch, 0u32);
        assert(tc_bf16_tile_valid(rv, acc, tile2)) by {
            assert forall|s: int| 0 <= s < 2 implies {
                let d = #[trigger] tile2.dots[s];
                &&& d.a.len() == 16 && d.b.len() == 16 && d.c == tile2.num_words[s]
                &&& (forall|j: int|
                    #![trigger d.a[j]]
                    #![trigger d.b[j]]
                    0 <= j < 16 ==> d.a[j] == tile2.p_bf16[16 * s + j] && d.b[j]
                        == rv.v_halves[tile2.lo + 16 * s + j])
                &&& resolve_bf16_dot(d, arch, tile2.choices[s]) == Some(tile2.num_words[s + 1])
            } by {
                let _ = tile.dots[s];
            }
        }
        lemma_tc_stage2_dot_chain(rv, acc, tile2, 1nat);
    } else {
        assert forall|s: int| 0 <= s < 2 implies {
            let d = #[trigger] tile2.dots[s];
            &&& d.a.len() == 16 && d.b.len() == 16 && d.c == tile2.num_words[s]
            &&& (forall|j: int|
                #![trigger d.a[j]]
                #![trigger d.b[j]]
                0 <= j < 16 ==> d.a[j] == tile2.p_bf16[16 * s + j] && d.b[j] == rv.v_halves[tile2.lo
                    + 16 * s + j])
            &&& resolve_bf16_dot(d, arch, tile2.choices[s]) == Some(tile2.num_words[s + 1])
        } by {
            let _ = tile.dots[s];
        }
        lemma_tc_stage2_dot_chain(rv, acc, tile2, 2nat);
    }
}

/// Pure integer div/mod coordinate helper for Stage-2 cell `(row_loc, col_loc, k)` (ZERO `CtaState`/`mma_dot`).
#[verifier::rlimit(40)]
pub proof fn lemma_s2_cell_coords(
    ctx: TcCtaCtx,
    gw: int,
    info: (int, int, int, int),
    rc: (int, int),
    k: int,
)
    requires
        0 <= gw < 4 && (info.0 == 0 || info.0 == 1) && (info.1 == 0 || info.1 == 1) && 0 <= info.2
            < 4 && (info.3 == 0 || info.3 == 1),
        0 <= rc.0 < 16 && 0 <= rc.1 < 8 && 0 <= k < 16,
    ensures
        ({
            let (dh, k_blk, dp, panel) = info;
            let (row_loc, col_loc) = rc;
            let leader = 32 * gw;
            let (lc, ic) = cd_slot(row_loc, col_loc);
            let (la, ia, ha) = a_slot(row_loc, k);
            let (lb, ib, hb) = b_slot(k, col_loc);
            let u = leader + lc;
            let ua = leader + la;
            let ub = leader + lb;
            let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
            let pr_idx = 4 * k_blk + ia;
            let si = 2 * pr_idx + ha;
            &&& 0 <= lc < 32 && 0 <= ic < 4
            &&& 0 <= la < 32 && 0 <= ia < 4 && 0 <= ha < 2
            &&& 0 <= lb < 32 && 0 <= ib < 2 && 0 <= hb < 2
            &&& 0 <= pr_idx < 8 && 0 <= si < 16 && 0 <= la % 4 < 4
            &&& ua == 4 * (u / 4) + (la % 4)
            &&& ((oi % 4) < 2 <==> (si % 4) < 2) && ((2 * pr_idx) % 4 < 2 <==> (oi % 4) < 2)
            &&& b_coord(lb, ib, hb) == (k, col_loc) && ctx.t_lane(ub) == lb
            &&& tc_o_row(ctx, u, oi) == ctx.q_cta_row0() + 16 * gw + row_loc
            &&& tc_o_row(ctx, ua, 2 * pr_idx) == tc_o_row(ctx, u, oi)
            &&& tc_o_col(ctx, u, oi) == 64 * dh + 16 * dp + 8 * panel + col_loc
            &&& tc_s_col(ctx, ua, si) == 16 * k_blk + k
        }),
{
    hide(TcCtaCtx::q_cta_row0);
    let (dh, k_blk, dp, panel) = info;
    let (row_loc, col_loc) = rc;
    lemma_fragment_coverage(row_loc, col_loc, k);
    let leader = 32 * gw;
    let (lc, ic) = cd_slot(row_loc, col_loc);
    let (la, ia, ha) = a_slot(row_loc, k);
    let (lb, ib, hb) = b_slot(k, col_loc);
    let u = leader + lc;
    let ua = leader + la;
    let ub = leader + lb;
    let r8 = row_loc % 8;
    let rhi = row_loc / 8;
    assert(lc == 4 * r8 + col_loc / 2 && la == 4 * r8 + (k % 8) / 2);
    assert(lc / 4 == r8 && la / 4 == r8 && u / 4 == 8 * gw + r8 && ua == 4 * (u / 4) + (la % 4));
    assert(ctx.t_gwarp(u) == gw && ctx.t_gwarp(ua) == gw);
    assert(ctx.t_lane(u) == lc && ctx.t_lane(ua) == la && ctx.t_lane(ub) == lb);
    assert(la % 4 == (k % 8) / 2 && lc % 4 == col_loc / 2 && col_loc == 2 * (col_loc / 2) + (col_loc
        % 2) && k == 8 * (k / 8) + 2 * ((k % 8) / 2) + (k % 2));
    let oi = 4 * (dh * 8 + dp * 2 + panel) + ic;
    let pr_idx = 4 * k_blk + ia;
    let si = 2 * pr_idx + ha;
    assert(oi / 4 == dh * 8 + dp * 2 + panel && oi % 4 == ic && ((oi % 4) < 2 <==> rhi == 0));
    assert(ia % 2 == rhi && ia / 2 == k / 8 && (2 * pr_idx) % 4 == 2 * rhi && si / 4 == 2 * k_blk
        + k / 8 && si % 4 == 2 * rhi + ha);
    assert(tc_o_row(ctx, u, oi) == ctx.q_cta_row0() + 16 * gw + row_loc);
    assert(tc_o_row(ctx, ua, 2 * pr_idx) == ctx.q_cta_row0() + 16 * gw + row_loc);
    assert(tc_o_col(ctx, u, oi) == 64 * dh + 16 * dp + 8 * panel + col_loc);
    assert(tc_s_col(ctx, ua, si) == 16 * k_blk + k);
}

} // verus!
