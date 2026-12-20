//! Hopper instruction ranges and their collective scopes.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s2_tile::*;
use super::cta_wgmma_vt_addr::*;
use super::plan_pat::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn hopper_pc_class(ctx: TcCtaCtx, pc: nat) -> bool {
    let p = pc as int;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let spw = tc_vt_spw(ctx.geo());
    let s2 = pcs.stage2_pc as int;
    if hopper_s1_desc_pc(ctx, pc) || hopper_vt_alu_pc(ctx, pc) || pc == lp.vt_fence_pc as nat || pc
        == pcs.arrive_ce_pc as nat || (p == s2 + 2 || p == s2 + 4 || p == s2 + 6) {
        !line_in_scope(ctx.lines()[p], CollectiveScope::Block) && !line_in_scope(
            ctx.lines()[p],
            CollectiveScope::Warp,
        ) && !line_in_scope(ctx.lines()[p], CollectiveScope::Warpgroup)
    } else if exists|sl: int, j: int|
        #![trigger vt_ld_pc(ctx, sl, j)]
        #![trigger vt_st_pc(ctx, sl, j)]
        0 <= sl < spw && 0 <= j < 4 && (p == vt_ld_pc(ctx, sl, j) || p == vt_st_pc(ctx, sl, j)) {
        line_in_scope(ctx.lines()[p], CollectiveScope::Warp) && !line_in_scope(
            ctx.lines()[p],
            CollectiveScope::Block,
        ) && !line_in_scope(ctx.lines()[p], CollectiveScope::Warpgroup)
    } else if p == s1_fence_pc(ctx) || p == s1_commit_pc(ctx) || pc == lp.wgmma_wait_s1_pc as nat
        || (exists|s: int|
        0 <= s < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, s)) || p == s2
        || p == s2 + 8 || pc == lp.wgmma_wait_s2_pc as nat || (exists|kb: int|
        0 <= kb < 4 && p == #[trigger] s2_issue_pc(ctx, kb)) {
        line_in_scope(ctx.lines()[p], CollectiveScope::Warpgroup) && !line_in_scope(
            ctx.lines()[p],
            CollectiveScope::Block,
        ) && !line_in_scope(ctx.lines()[p], CollectiveScope::Warp)
    } else {
        ((ctx.geo().n_wgs == 2 && pc == pcs.after_s1_pc as nat) || pc == lp.vt_bar_post_pc as nat)
            && ctx.lines()[p] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) && line_in_scope(
            ctx.lines()[p],
            CollectiveScope::Block,
        ) && !line_in_scope(ctx.lines()[p], CollectiveScope::Warp) && !line_in_scope(
            ctx.lines()[p],
            CollectiveScope::Warpgroup,
        )
    }
}

/// Complete classification of every `hopper_pc` into single-thread, warp, warpgroup, or `BarSync`.
pub proof fn lemma_hopper_pc_classify(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_pc(ctx, pc),
    ensures
        pc < ctx.lines().len(),
        hopper_pc_class(ctx, pc),
{
    lemma_hopper_pcs_order(ctx);
    if pc <= s1_commit_pc(ctx) {
        lemma_class_s1(ctx, pc);
    } else if pc <= ctx.plan.pcs.arrive_ce_pc {
        lemma_class_vt(ctx, pc);
    } else {
        lemma_class_s2(ctx, pc);
    }
}

proof fn lemma_class_s1(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_pc(ctx, pc),
        pc <= s1_commit_pc(ctx),
    ensures
        hopper_pc_class(ctx, pc),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);

    let p = pc as int;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let pf = s1_fence_pc(ctx);
    let s2 = pcs.stage2_pc as int;
    let spw = tc_vt_spw(ctx.geo());
    lemma_extract_s1_valid(ctx);
    let p0 = pcs.stage1_pc as int;
    if p < pf {
        if p == p0 {
        } else if p == p0 + 1 {
        } else if p == p0 + 2 {
        } else if p == p0 + 3 {
        } else if p == p0 + 4 {
        } else if p == p0 + 5 {
        } else if p == p0 + 6 {
        } else if p == p0 + 7 {
        } else {
        }
    }
    if !hopper_s1_desc_pc(ctx, pc) && p != pf && p != s1_commit_pc(ctx) {
        let s = s1_issued_before(ctx, p) as int;
        assert(0 <= s < (4 * ctx.geo().d_halves) as int && p == s1_issue_pc(ctx, s));
        assert(exists|i: int|
            0 <= i < (4 * ctx.geo().d_halves) as int && p == #[trigger] s1_issue_pc(ctx, i));
    }
    if p == pf + 2 || p == pf + 3 || p == pf + 4 {
        touch(ctx.lines()[pf + 2 + 3 * (1 - 1)]);
    }
    if p == pf + 5 || p == pf + 6 || p == pf + 7 {
        touch(ctx.lines()[pf + 2 + 3 * (2 - 1)]);
    }
    if p == pf + 8 || p == pf + 9 || p == pf + 10 {
        touch(ctx.lines()[pf + 2 + 3 * (3 - 1)]);
    }
    if ctx.geo().d_halves == 2 {
        if p == pf + 12 || p == pf + 13 || p == pf + 14 {
            touch(ctx.lines()[pf + 12 + 3 * (1 - 1)]);
        }
        if p == pf + 15 || p == pf + 16 || p == pf + 17 {
            touch(ctx.lines()[pf + 12 + 3 * (2 - 1)]);
        }
        if p == pf + 18 || p == pf + 19 || p == pf + 20 {
            touch(ctx.lines()[pf + 12 + 3 * (3 - 1)]);
        }
    }
}

proof fn lemma_class_s2(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_pc(ctx, pc),
        hopper_s2_pc(ctx, pc),
    ensures
        hopper_pc_class(ctx, pc),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);

    let p = pc as int;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let pf = s1_fence_pc(ctx);
    let s2 = pcs.stage2_pc as int;
    let spw = tc_vt_spw(ctx.geo());
    lemma_extract_s2_valid(ctx);
    if p < s2 + 8 && (p - s2) % 2 == 1 {
        let kb = (p - s2) / 2;
        assert(0 <= kb < 4 && p == s2_issue_pc(ctx, kb));
        assert(exists|k: int| 0 <= k < 4 && p == #[trigger] s2_issue_pc(ctx, k));
    }
    if p == s2 + 2 || p == s2 + 3 {
        touch(ctx.lines()[s2 + 2 + 2 * (1 - 1)]);
    }
    if p == s2 + 4 || p == s2 + 5 {
        touch(ctx.lines()[s2 + 2 + 2 * (2 - 1)]);
    }
    if p == s2 + 6 || p == s2 + 7 {
        touch(ctx.lines()[s2 + 2 + 2 * (3 - 1)]);
    }
}

proof fn lemma_class_vt(ctx: TcCtaCtx, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_pc(ctx, pc),
        s1_commit_pc(ctx) < pc <= ctx.plan.pcs.arrive_ce_pc,
    ensures
        hopper_pc_class(ctx, pc),
{
    hide(vt_strip_valid);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);

    let p = pc as int;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let pf = s1_fence_pc(ctx);
    let s2 = pcs.stage2_pc as int;
    let spw = tc_vt_spw(ctx.geo());

    lemma_extract_vt_valid(ctx);
    if lp.vt_start_pc as int <= p < lp.vt_fence_pc as int {
        if exists|sl: int, j: int|
            #![trigger vt_ld_pc(ctx, sl, j)]
            #![trigger vt_st_pc(ctx, sl, j)]
            0 <= sl < spw && 0 <= j < 4 && (p == vt_ld_pc(ctx, sl, j) || p == vt_st_pc(
                ctx,
                sl,
                j,
            )) {
            let (sl, j) = choose|sl: int, j: int|
                #![trigger vt_ld_pc(ctx, sl, j)]
                #![trigger vt_st_pc(ctx, sl, j)]
                0 <= sl < spw && 0 <= j < 4 && (p == vt_ld_pc(ctx, sl, j) || p == vt_st_pc(
                    ctx,
                    sl,
                    j,
                ));
            lemma_vt_matrix_lines(ctx, sl, j);
            assert(!hopper_vt_alu_pc(ctx, pc));
        } else {
            assert(hopper_vt_alu_pc(ctx, pc));
            let sl: int = if spw == 1 || p < lp.vt_start_pc as int + 71 {
                0
            } else {
                1
            };
            let p0 = vt_strip_pc(ctx, sl);
            if p0 <= p < p0 + 69 {
                lemma_class_strip(ctx, pc, sl);
            } else if p == lp.vt_start_pc as int {
            } else if p == lp.vt_start_pc as int + 1 {
            } else if p == lp.vt_start_pc as int + 71 {
            } else {
            }
        }
    } else if pc == lp.vt_fence_pc {
    } else if pc == pcs.arrive_ce_pc {
    } else if pc == lp.wgmma_wait_s1_pc {
    } else if pc == lp.vt_bar_post_pc {
    } else {
    }
}

proof fn lemma_class_strip(ctx: TcCtaCtx, pc: nat, sl: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        hopper_vt_alu_pc(ctx, pc),
        0 <= sl < tc_vt_spw(ctx.geo()),
        vt_strip_pc(ctx, sl) <= pc < vt_strip_pc(ctx, sl) + 69,
    ensures
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        !line_in_scope(ctx.lines()[pc as int], CollectiveScope::Block),
{
    hide(ldm4_at);
    hide(stm4_at);
    lemma_vt_strip_plan(ctx, sl);
    let p0 = vt_strip_pc(ctx, sl);
    if pc < p0 + 7 {
        if pc == p0 {
        } else if pc == p0 + 1 {
        } else if pc == p0 + 2 {
        } else if pc == p0 + 3 {
        } else if pc == p0 + 4 {
        } else if pc == p0 + 5 {
        } else {
        }
    } else {
        let j: int = if pc < p0 + 21 {
            0
        } else if pc < p0 + 37 {
            1
        } else if pc < p0 + 53 {
            2
        } else {
            3
        };
        touch(vt_jtile_off(j));
        assert(pc != vt_ld_pc(ctx, sl, j) && pc != vt_st_pc(ctx, sl, j));
        let pj = vt_jtile_pc(ctx, sl, j);
        let p = pc as int;
        let start = if p < vt_ld_pc(ctx, sl, j) {
            vt_ld_pc(ctx, sl, j) - 6
        } else {
            vt_st_pc(ctx, sl, j) - 6
        };
        if p < start {
            assert(j > 0 && (p == pj || p == vt_ld_pc(ctx, sl, j) + 1));
        } else if p == start {
        } else if p == start + 1 {
        } else if p == start + 2 {
        } else if p == start + 3 {
        } else if p == start + 4 {
        } else {
        }
    }
}

} // verus!
