//! Collective counts and closed-form warp and warpgroup epochs.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_spec::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Number of `Wgmma*` warpgroup collectives per KV loop iteration (`14` or `18`).
pub open spec fn tc_wgmma_ops_per_iter(geo: TcGeo) -> nat {
    (4 * geo.d_halves + 10) as nat
}

/// Count of Stage-1 `WgmmaMmaAsyncSsBf16` PCs strictly `< pc`.
pub open spec fn s1_issued_before(ctx: TcCtaCtx, pc: int) -> nat {
    let n_s = (4 * ctx.geo().d_halves) as int;
    if pc <= s1_issue_pc(ctx, 0) {
        0nat
    } else if pc <= s1_issue_pc(ctx, 1) {
        1nat
    } else if pc <= s1_issue_pc(ctx, 2) {
        2nat
    } else if pc <= s1_issue_pc(ctx, 3) {
        3nat
    } else if n_s == 4 || pc <= s1_issue_pc(ctx, 4) {
        4nat
    } else if pc <= s1_issue_pc(ctx, 5) {
        5nat
    } else if pc <= s1_issue_pc(ctx, 6) {
        6nat
    } else if pc <= s1_issue_pc(ctx, 7) {
        7nat
    } else {
        8nat
    }
}

/// Count of Stage-2 `WgmmaMmaAsyncRsBf16` PCs strictly `< pc`.
pub open spec fn s2_issued_before(ctx: TcCtaCtx, pc: int) -> nat {
    if pc <= s2_issue_pc(ctx, 0) {
        0nat
    } else if pc <= s2_issue_pc(ctx, 1) {
        1nat
    } else if pc <= s2_issue_pc(ctx, 2) {
        2nat
    } else if pc <= s2_issue_pc(ctx, 3) {
        3nat
    } else {
        4nat
    }
}

/// Closed-form count of `Wgmma*` collectives crossed within the current loop iteration.
pub open spec fn tc_wg_sub_epoch(ctx: TcCtaCtx, pc: nat) -> nat {
    let p = pc as int;
    let ns = (4 * ctx.geo().d_halves) as nat;
    let s2 = ctx.plan.pcs.stage2_pc as int;
    if p <= s1_fence_pc(ctx) {
        0nat
    } else if p <= s1_commit_pc(ctx) {
        1nat + s1_issued_before(ctx, p)
    } else if p <= ctx.plan.lp.wgmma_wait_s1_pc as int {
        ns + 2nat
    } else if p <= s2 {
        ns + 3nat
    } else if p <= s2 + 8 {
        ns + 4nat + s2_issued_before(ctx, p)
    } else if p <= ctx.plan.lp.wgmma_wait_s2_pc as int {
        ns + 9nat
    } else {
        ns + 10nat
    }
}

/// Closed-form total `Wgmma*` warpgroup collective epoch of `(iter, pc)`.
pub open spec fn tc_wg_epoch_of(ctx: TcCtaCtx, iter: nat, pc: nat) -> nat {
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    if pc < ctx.plan.pcs.loop_hdr_pc as nat {
        0nat
    } else if pc < ctx.plan.pcs.loop_exit_pc as nat {
        iter * wgc + tc_wg_sub_epoch(ctx, pc)
    } else {
        ctx.num_iters() * wgc
    }
}

/// Count of `LdMatrix`/`StMatrix` warp collectives crossed inside one `vt_strip_valid`.
pub open spec fn vt_strip_warp_ops(ctx: TcCtaCtx, s_loc: int, pc: int) -> nat {
    if pc <= vt_ld_pc(ctx, s_loc, 0) {
        0nat
    } else if pc <= vt_st_pc(ctx, s_loc, 0) {
        1nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 1) {
        2nat
    } else if pc <= vt_st_pc(ctx, s_loc, 1) {
        3nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 2) {
        4nat
    } else if pc <= vt_st_pc(ctx, s_loc, 2) {
        5nat
    } else if pc <= vt_ld_pc(ctx, s_loc, 3) {
        6nat
    } else if pc <= vt_st_pc(ctx, s_loc, 3) {
        7nat
    } else {
        8nat
    }
}

/// Closed-form `LdMatrix`/`StMatrix` warp collective epoch inside `[vt_start_pc ..= vt_bar_post_pc]`.
pub open spec fn tc_vt_warp_epoch_of(ctx: TcCtaCtx, pc: nat) -> nat {
    let p = pc as int;
    if tc_vt_spw(ctx.geo()) == 1 {
        vt_strip_warp_ops(ctx, 0, p)
    } else if p <= vt_st_pc(ctx, 0, 3) {
        vt_strip_warp_ops(ctx, 0, p)
    } else {
        8nat + vt_strip_warp_ops(ctx, 1, p)
    }
}

} // verus!
