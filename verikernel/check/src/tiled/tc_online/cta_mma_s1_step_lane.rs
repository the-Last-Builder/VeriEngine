//! Blackwell Stage-1 MmaS1 single-lane accumulator extension proof.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_warp::*;
use super::cta_mma_warp_mma::*;
use super::cta_mma_wframe::*;
use super::error_s1::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::fragments::core::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Isolated single-`(lane, si)` accumulator extension for Stage-1 `MmaS1`.
#[verifier::rlimit(60)]
pub proof fn lemma_s1_mma_lane_si_ok(
    ctx: TcCtaCtx,
    f: MmaWarpFrame,
    info: (int, int, int),  // (dh, ks, panel)
    lane_si: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, f.pre, f.g),
        tc_inv_threads(ctx, f.pre, f.g),
        tc_mma_local_inv(ctx, f.pre, f.g),
        0 <= f.gw < 4 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && 0 <= info.1
            < 4 && 0 <= info.2 < 4,
        0 <= lane_si.0 < 32 && 4 * info.2 <= lane_si.1 < 4 * info.2 + 4,
        f.pc as int == mma_s1_mma_pc(ctx.plan.pcs.stage1_pc as int, info.0, info.1, info.2),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] f.pre.threads[32 * f.gw + l]).pc == f.pc,
        ({
            let (dh, ks, panel) = info;
            let (lane, si) = lane_si;
            let leader = 32 * f.gw;
            let u = leader + lane;
            let p0 = 4 * panel;
            let ic = si - p0;
            let nd = (4 * dh + ks) as nat;
            let (row_loc, col_loc) = cd_coord(lane, ic);
            let s = ctx.plan.lp.s_regs@;
            let inst = ctx.lines()[f.pc as int]->Inst_inst;
            let w_pre = f.pre.threads.subrange(leader, leader + 32);
            let w_ws = mma_warp_ws(f.pre, f.gw);
            let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
            let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
            let arch = ctx.members()[leader].target_arch;
            let ch_val = (ctx.svc.mma_choices)(
                ctx.c,
                f.gw,
                f.pre.mma_ordinal[f.gw],
                row_loc,
                col_loc,
            );
            let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
            let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
            &&& f.post.threads.len() == 128 && f.post.ideal_regs.len() == 128 && f.g2.th.len()
                == 128
            &&& f.g2.th[u].s1_dots.len() == 16 && f.g2.th[u].iter == f.g.th[u].iter
            &&& f.post.global_ideal == f.pre.global_ideal
            &&& spec_current_f(f.post.threads[u], s[si]) == Ok(out_w as int)
            &&& ideal_reg(f.post.threads[u], iv1, s[si]) == Some(
                product::ideal_dot(inst, w_ws, w_packed, row_loc, col_loc),
            )
            &&& f.g2.th[u].s1_dots[si] == mma_extend_s1_chain(
                f.g.th[u].s1_dots[si],
                nd,
                dot,
                ch_val,
                out_w,
            )
        }),
    ensures
        ({
            let (dh, ks, _) = info;
            let (lane, si) = lane_si;
            let u = 32 * f.gw + lane;
            let nd2 = (4 * dh + ks + 1) as nat;
            let row = tc_o_row(ctx, u, si);
            let j = (f.g2.th[u].iter as int) * 32 + tc_s_col(ctx, u, si);
            let ch2 = f.g2.th[u].s1_dots[si];
            let iv1 = IdealValues { regs: f.post.ideal_regs[u], words: f.post.global_ideal };
            &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, nd2)
            &&& (forall|d: int|
                0 <= d < (16 * nd2) as int ==> ch2.q[d] == ctx.q_half(row, d) && ch2.k[d]
                    == ctx.k_half(j, d))
            &&& spec_current_f(f.post.threads[u], ctx.plan.lp.s_regs@[si]) == Ok(
                ch2.words[nd2 as int] as int,
            )
            &&& ideal_reg(f.post.threads[u], iv1, ctx.plan.lp.s_regs@[si]) == Some(
                quantity::sum_cuts(16 * nd2, s1_prod_cut(ch2.q, ch2.k)),
            )
        }),
{
    hide(mma_dot);
    hide(product::ideal_product);
    hide(Bf16Dot::permits);
    hide(ideal_reg);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(cd_slot);
    hide(cd_coord);
    hide(tc_o_row);
    hide(tc_s_col);
    hide(mma_s1_si_done);
    hide(mma_extend_s1_chain);
    let (dh, ks, panel) = info;
    let (lane, si) = lane_si;
    let leader = 32 * f.gw;
    let u = leader + lane;
    let ic = si - 4 * panel;
    let nd = (4 * dh + ks) as nat;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_s1_mma_inst(ctx, dh, ks, panel);
    lemma_mma_s1_done_step(s1_pc, dh_n, f.pc as int, si);
    assert(f.pre.threads[32 * f.gw].pc == f.pc) by {
        assert(f.pre.threads[32 * f.gw + 0].pc == f.pc);
    }
    lemma_mma_warp_converged_iter(ctx, f.pre, f.g, f.gw);
    lemma_lane_coverage(lane, ic, 0);
    let (row_loc, col_loc) = cd_coord(lane, ic);
    assert(cd_slot(row_loc, col_loc) == (lane, ic));
    assert(cta_state_shapes(f.pre, 128) && f.g.th.len() == 128) by {
        reveal(tc_inv_shapes);
    }
    assert(f.g.th[u].iter == f.g.th[leader].iter);
    lemma_s1_cell_dot_ok(ctx, f.pre, f.g, f.gw, info, (row_loc, col_loc));
    let arch = ctx.members()[leader].target_arch;
    lemma_mma_member_arch(ctx, leader);
    assert(mma_th_s1_inv(ctx, f.pre, f.g, u)) by {
        reveal(tc_mma_local_inv);
        assert(f.pre.threads[u].pc == f.pc);
    }
    reveal(mma_th_s1_inv);
    assert(ctx.plan.lp.s_regs@[si].id < ctx.p.reg_f_count) by {
        lemma_mma_fregs_distinct(ctx);
    }
    let inst = ctx.lines()[f.pc as int]->Inst_inst;
    let w_pre = f.pre.threads.subrange(leader, leader + 32);
    let w_packed = f.pre.packed_regs.subrange(leader, leader + 32);
    let dot = mma_dot(inst, r_bank(w_pre), f_bank(w_pre), row_loc, col_loc);
    let w_ws = mma_warp_ws(f.pre, f.gw);
    let dest = ctx.plan.lp.s_regs@[si];
    assert(inst is MmaSyncBf16M16N8K16 && inst->MmaSyncBf16M16N8K16_c_f4[ic] == dest);
    assert(w_ws.threads[lane] == f.pre.threads[u]);
    assert(w_ws.ideals[lane] == (IdealValues {
        regs: f.pre.ideal_regs[u],
        words: f.pre.global_ideal,
    }));
    let ch_val = (ctx.svc.mma_choices)(ctx.c, f.gw, f.pre.mma_ordinal[f.gw], row_loc, col_loc);
    let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
    let ch1 = f.g.th[u].s1_dots[si];
    assert(mma_s1_si_done(s1_pc, dh_n, f.pc as int, si) == nd);
    assert(s1_chain_valid(arch, ctx.geo().feat_dim, ch1, nd));
    assert(ideal_reg(w_ws.threads[lane], w_ws.ideals[lane], dest) == Some(
        quantity::sum_cuts(16 * nd, s1_prod_cut(ch1.q, ch1.k)),
    ));
    lemma_s1_chain_extend(arch, ctx.geo().feat_dim, ch1, nd, dot, (ch_val, out_w));
    let ch2 = f.g2.th[u].s1_dots[si];
    let row = tc_o_row(ctx, u, si);
    let j = (f.g.th[u].iter as int) * 32 + tc_s_col(ctx, u, si);
    assert forall|d: int| 0 <= d < (16 * (nd + 1)) as int implies ch2.q[d] == ctx.q_half(row, d)
        && ch2.k[d] == ctx.k_half(j, d) by {
        if d < (16 * nd) as int {
            assert(ch2.q[d] == ch1.q[d] && ch2.k[d] == ch1.k[d]);
        } else {
            let k = d - (16 * nd) as int;
            assert(ch2.q[d] == dot.a[k] && ch2.k[d] == dot.b[k]);
        }
    }
    let pf1 = s1_prod_cut(ch1.q, ch1.k);
    let pf2 = s1_prod_cut(ch2.q, ch2.k);
    lemma_mma_sum_cuts_ext(16 * nd, pf1, pf2);
    assert forall|k: int| 0 <= k < 16 implies #[trigger] product::ideal_product(
        inst,
        w_packed,
        row_loc,
        col_loc,
        k,
    ) == pf2((16 * nd) as int + k) by {
        assert(dot.a[k] == ch2.q[(16 * nd) as int + k] && dot.b[k] == ch2.k[(16 * nd) as int + k]);
    }
    lemma_mma_sum_cuts_ext(
        16,
        |k: int| product::ideal_product(inst, w_packed, row_loc, col_loc, k),
        |k: int| pf2((16 * nd) as int + k),
    );
    assert forall|d: int| 0 <= d < (16 * (nd + 1)) as int implies (#[trigger] pf2(d)).wf() by {
        lemma_point(Storage::Bf16.decode(ch2.q[d] as int));
        lemma_point(Storage::Bf16.decode(ch2.k[d] as int));
        verimath_check::model_proofs::analysis::ring::lemma_mul(
            Cut::point(Storage::Bf16.decode(ch2.q[d] as int)),
            Cut::point(Storage::Bf16.decode(ch2.k[d] as int)),
        );
    }
    lemma_sum_cuts_split(16 * nd, 16, pf2);
    assert(product::ideal_dot(inst, w_ws, w_packed, row_loc, col_loc) == quantity::sum_cuts(
        16 * (nd + 1),
        pf2,
    ));
}

} // verus!
