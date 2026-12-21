//! Register hazards in the transpose address calculations.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_vt_addr::*;
use super::plan_pat::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

proof fn lemma_vt_swizzle_hazard(lines: Seq<FlatPtxLine>, p: int, regs: [Reg32; 6], pc: int)
    requires
        swizzled_xor128b_at(lines, p, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]),
        p <= pc < p + 6,
    ensures
        forall|id: u32| !#[trigger] inst_touches_f(lines[pc]->Inst_inst, id),
{
    if pc == p {
    } else if pc == p + 1 {
    } else if pc == p + 2 {
    } else if pc == p + 3 {
    } else if pc == p + 4 {
    } else {
    }
}

/// Address arithmetic accesses no pending floating-point register.
pub(super) proof fn lemma_vt_strip_hazard(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    s_loc: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        0 <= s_loc < tc_vt_spw(ctx.geo()),
        tc_inv_shapes(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        hopper_vt_alu_pc(ctx, pre.threads[t].pc),
        vt_strip_pc(ctx, s_loc) <= pre.threads[t].pc < vt_strip_pc(ctx, s_loc) + 69,
    ensures
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    hide(swizzled_xor128b_at);
    hide(ldm4_at);
    hide(stm4_at);
    lemma_hopper_pcs_order(ctx);
    lemma_vt_strip_plan(ctx, s_loc);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc as int;
    let p0 = vt_strip_pc(ctx, s_loc);
    let inst = ctx.lines()[pc]->Inst_inst;
    let lsc = ctx.plan.lp.lsc@;
    let regs = &ctx.plan.regs;
    if pc < p0 + 7 {
        assert forall|id: u32| !#[trigger] inst_touches_f(inst, id) by {
            if pc == p0 {
            } else if pc == p0 + 1 {
            } else if pc == p0 + 2 {
            } else if pc == p0 + 3 {
            } else if pc == p0 + 4 {
            } else if pc == p0 + 5 {
            } else {
            }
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
        let pj = vt_jtile_pc(ctx, s_loc, j);
        let swz0 = if j == 0 {
            pj
        } else {
            pj + 1
        };
        let swz1 = if j == 0 {
            swz0 + 7
        } else {
            swz0 + 8
        };
        touch(vt_jtile_off(j));
        assert(pc != vt_ld_pc(ctx, s_loc, j) && pc != vt_st_pc(ctx, s_loc, j));
        if swz0 <= pc < swz0 + 6 {
            let sr = if j == 0 {
                regs.lane_lo16
            } else {
                lsc[8]
            };
            lemma_vt_swizzle_hazard(
                ctx.lines(),
                swz0,
                [lsc[7], lsc[9], lsc[10], lsc[4], sr, lsc[5]],
                pc,
            );
        } else if swz1 <= pc < swz1 + 6 {
            let dc = if j == 0 {
                regs.dst_col_lane->Some_0
            } else {
                lsc[8]
            };
            lemma_vt_swizzle_hazard(
                ctx.lines(),
                swz1,
                [lsc[7], lsc[9], lsc[10], lsc[13], lsc[6], dc],
                pc,
            );
        } else {
            assert(j > 0 && (pc == pj || pc == swz0 + 7));
            assert forall|id: u32| !#[trigger] inst_touches_f(inst, id) by {}
        }
    }
    lemma_hopper_hazard_free_u32_u64(ctx, pre, g, t, inst);
}

} // verus!
