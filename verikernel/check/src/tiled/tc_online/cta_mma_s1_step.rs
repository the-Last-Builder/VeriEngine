//! Blackwell (`TcBackend::MmaSync`) Stage-1 warp `MmaSyncBf16M16N8K16` step
//! building `gt.s1_dots[0..16]` with `s1_chain_valid` and exact `Cut::point(row_dot)`.
use super::cta_ctx::*;
use super::cta_drain_matrix_effect::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_mma_s1_dot::*;
use super::cta_mma_s1_step_post::*;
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

/// Execute one Stage-1 `MmaSyncBf16M16N8K16` (`MmaS1`) warp step.
#[verifier::rlimit(60)]
pub proof fn lemma_mma_s1_mma_step(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc),
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[32 * gw + lane]).pc == pre.threads[32
                * gw].pc,
        mma_classify_s1(
            ctx.plan.pcs.stage1_pc as int,
            ctx.geo().d_halves as int,
            pre.threads[32 * gw].pc as int,
        ) is MmaS1,
    ensures
        tc_product(ctx, g, res.1, (32 * gw, 32), false),
        res.1.vt == g.vt && res.1.slots == g.slots,
        ({
            let (post, g2) = res;
            let pc = pre.threads[32 * gw].pc;
            &&& cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members(),
                pre,
                post,
                gw,
                pc,
            )
            &&& (forall|p2: CtaState|
                cta_state_shapes(p2, 128) && #[trigger] cta_step_warp(
                    &ctx.l,
                    ctx.svc,
                    ctx.c,
                    ctx.place(),
                    ctx.lines(),
                    ctx.members(),
                    pre,
                    p2,
                    gw,
                    pc,
                ) ==> p2 == post)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[32 * gw + lane]).pc == pc + 1)
            &&& (forall|u: int|
                0 <= u < 128 && !(32 * gw <= u < 32 * gw + 32) ==> (#[trigger] post.threads[u]).pc
                    == pre.threads[u].pc)
            &&& tc_cta_inv(ctx, post, g2)
            &&& tc_mma_local_inv(ctx, post, g2)
        }),
{
    hide(mma_sync_f_frame);
    hide(mma_dot);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Cut::point);
    hide(TcCtaCtx::q_half);
    hide(TcCtaCtx::k_half);
    hide(TcCtaCtx::q_cta_row0);
    hide(bf16_half);
    hide(product::ideal_dot);
    hide(mma_extend_s1_chain);
    hide(cd_coord);
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    let leader = 32 * gw;
    lemma_mma_warp_converged_iter(ctx, pre, g, gw);
    let pc = pre.threads[leader].pc;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let (dh, ks, panel) = match mma_classify_s1(s1_pc, dh_n, pc as int) {
        MmaS1Kind::MmaS1 { dh, ks, panel } => (dh, ks, panel),
        _ => {
            assert(false);
            (0int, 0int, 0int)
        },
    };
    lemma_mma_s1_mma_inst(ctx, dh, ks, panel);
    let nd = (4 * dh + ks) as nat;
    let lsc = ctx.plan.lp.lsc@;
    let s = ctx.plan.lp.s_regs@;
    let p0 = 4 * panel;
    let d_f4 = [s[p0], s[p0 + 1], s[p0 + 2], s[p0 + 3]];
    let a_r4 = [lsc[0], lsc[1], lsc[2], lsc[3]];
    let b_r2 = if panel % 2 == 0 {
        [lsc[4], lsc[6]]
    } else {
        [lsc[5], lsc[7]]
    };
    let args = MmaSyncArgs { d_f4, a_r4, b_r2 };
    let inst = ctx.lines()[pc as int]->Inst_inst;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let r = r_bank(w_pre);
    let f = f_bank(w_pre);
    let arch = ctx.members()[leader].target_arch;
    let ord = pre.mma_ordinal[gw];
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    assert(d_f4@.no_duplicates());
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th = #[trigger] pre.threads[leader + lane];
        let u = leader + lane;
        let iv = IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal };
        &&& th.pc == pc && spec_state_well_formed(th) && th.f.len() <= u32::MAX
        &&& (forall|i: int|
            #![trigger a_r4[i]]
            #![trigger b_r2[i]]
            #![trigger d_f4[i]]
            0 <= i < 4 ==> {
                &&& spec_current_r(th, a_r4[i]) is Ok && product::packed_pair(
                    pre.packed_regs[u],
                    a_r4[i].id,
                )
                &&& (i < 2 ==> spec_current_r(th, b_r2[i]) is Ok && product::packed_pair(
                    pre.packed_regs[u],
                    b_r2[i].id,
                ))
                &&& spec_current_f(th, d_f4[i]) is Ok && ideal_reg(th, iv, d_f4[i]) is Some
            })
    } by {
        reveal(tc_inv_shapes);
        reveal(tc_mma_local_inv);
        reveal(mma_th_s1_inv);
        reveal(mma_s1_afrag_ok);
        reveal(mma_s1_bfrag_ok);
        let u = leader + lane;
        assert(mma_th_s1_inv(ctx, pre, g, u));
        assert forall|i: int|
            #![trigger a_r4[i]]
            #![trigger b_r2[i]]
            #![trigger d_f4[i]]
            0 <= i < 4 implies {
            &&& spec_current_r(pre.threads[u], a_r4[i]) is Ok && product::packed_pair(
                pre.packed_regs[u],
                a_r4[i].id,
            )
            &&& (i < 2 ==> spec_current_r(pre.threads[u], b_r2[i]) is Ok && product::packed_pair(
                pre.packed_regs[u],
                b_r2[i].id,
            ))
            &&& spec_current_f(pre.threads[u], d_f4[i]) is Ok
            &&& ideal_reg(
                pre.threads[u],
                IdealValues { regs: pre.ideal_regs[u], words: pre.global_ideal },
                d_f4[i],
            ) is Some
        } by {
            assert(mma_s1_afrag_cell(ctx, pre, u, dh, ks, i, 0) && mma_s1_afrag_cell(
                ctx,
                pre,
                u,
                dh,
                ks,
                i,
                1,
            ));
            assert(s[p0 + i] == d_f4[i]);
            if i < 2 {
                assert(mma_s1_bfrag_cell(
                    ctx,
                    pre,
                    g.th[leader].iter,
                    u,
                    dh,
                    ks,
                    panel / 2,
                    i,
                    panel % 2,
                    0,
                ));
                assert(mma_s1_bfrag_cell(
                    ctx,
                    pre,
                    g.th[leader].iter,
                    u,
                    dh,
                    ks,
                    panel / 2,
                    i,
                    panel % 2,
                    1,
                ));
            }
        }
    }
    assert forall|row_loc: int, col_loc: int|
        0 <= row_loc < 16 && 0 <= col_loc < 8 implies #[trigger] resolve_bf16_dot(
        mma_dot(inst, r, f, row_loc, col_loc),
        arch,
        (ctx.svc.mma_choices)(ctx.c, gw, ord, row_loc, col_loc),
    ) is Some by {
        lemma_s1_cell_dot_ok(ctx, pre, g, gw, (dh, ks, panel), (row_loc, col_loc));
    }
    let post = lemma_exec_mma_sync(mma_warp_env(ctx), args, pre, gw, pc);
    let g2 = TcCtaGhost {
        th: Seq::new(
            128,
            |u: int|
                if leader <= u < leader + 32 {
                    let lane = u - leader;
                    let gt = g.th[u];
                    TcThreadGhost {
                        s1_dots: Seq::new(
                            16,
                            |si: int|
                                if p0 <= si < p0 + 4 {
                                    let ic = si - p0;
                                    let (row_loc, col_loc) = cd_coord(lane, ic);
                                    let dot = mma_dot(inst, r, f, row_loc, col_loc);
                                    let ch_val = (ctx.svc.mma_choices)(
                                        ctx.c,
                                        gw,
                                        ord,
                                        row_loc,
                                        col_loc,
                                    );
                                    let out_w = resolve_bf16_dot(dot, arch, ch_val)->Some_0;
                                    mma_extend_s1_chain(gt.s1_dots[si], nd, dot, ch_val, out_w)
                                } else {
                                    gt.s1_dots[si]
                                },
                        ),
                        ..gt
                    }
                } else {
                    g.th[u]
                },
        ),
        ..g
    };
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.th[leader + lane]).o_tile.len()
        == ctx.geo().o_reg_count() by {
        reveal(tc_inv_shapes);
        assert(pre.threads[leader + lane].pc == pc);
    }
    let wf = MmaWarpFrame { pre, post, g, g2, gw, pc, read_rows: None, read_in_q: false };
    assert forall|u: int| 0 <= u < 128 && !(32 * wf.gw <= u < 32 * wf.gw + 32) implies (
    #[trigger] wf.post.threads[u]) == wf.pre.threads[u] && wf.post.ideal_regs[u]
        == wf.pre.ideal_regs[u] && wf.post.packed_regs[u] == wf.pre.packed_regs[u] && wf.g2.th[u]
        == wf.g.th[u] by {
        assert(post.threads[u] == pre.threads[u]);
        assert(g2.th[u] == g.th[u]);
    }
    assert(mma_warp_others_unchanged(wf));
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th0 = wf.pre.threads[32 * wf.gw + lane];
        let th1 = #[trigger] wf.post.threads[32 * wf.gw + lane];
        let gt0 = wf.g.th[32 * wf.gw + lane];
        let gt1 = wf.g2.th[32 * wf.gw + lane];
        &&& th0.pc == wf.pc && th1.pc == wf.pc + 1
        &&& spec_state_well_formed(th1) && spec_same_register_shape(th0, th1) && th1.mem == th0.mem
        &&& gt1.iter == gt0.iter && gt1.q_waited == gt0.q_waited
        &&& gt1.slot_laps == gt0.slot_laps && gt1.empty_laps == gt0.empty_laps
        &&& gt1.s1_dots.len() == 16 && gt1.s_scaled == gt0.s_scaled
        &&& gt1.p_f32 == gt0.p_f32 && gt1.p_bf16 == gt0.p_bf16
        &&& gt1.o_acc == gt0.o_acc && gt1.o_tile.len() == ctx.geo().o_reg_count()
        &&& gt1.o_norm_f32 == gt0.o_norm_f32 && gt1.o_out_bf16 == gt0.o_out_bf16
    } by {
        let u = leader + lane;
        assert(pre.threads[u].pc == pc && post.threads[u].pc == pc + 1);
        assert(g2.th[u].iter == g.th[u].iter);
    }
    lemma_mma_warp_base_and_global(ctx, wf);
    assert forall|lane: int| #![trigger wf.post.threads[32 * wf.gw + lane]] 0 <= lane < 32 implies {
        let u = leader + lane;
        let th0 = pre.threads[u];
        let th1 = post.threads[u];
        &&& th0.pc == pc && th1.pc == pc + 1 && spec_same_register_shape(th0, th1)
        &&& th1.mem == th0.mem && th1.r == th0.r && th1.rd == th0.rd && th1.p == th0.p
        &&& g2.th[u].iter == g.th[u].iter && g2.th[u].q_waited == g.th[u].q_waited
        &&& g2.th[u].slot_laps == g.th[u].slot_laps && g2.th[u].o_acc == g.th[u].o_acc
        &&& mma_sync_f_frame(pre, post, u, d_f4)
    } by {
        assert(post.threads[leader + lane].pc == pc + 1);
        assert(g2.th[leader + lane].o_acc == g.th[leader + lane].o_acc);
    }
    assert forall|lane: int| #![trigger post.threads[leader + lane]] 0 <= lane < 32 implies {
        let u = leader + lane;
        let th = post.threads[u];
        let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
        forall|i: int|
            0 <= i < 4 ==> {
                let (row, col) = #[trigger] cd_coord(lane, i);
                let dot = mma_dot(inst, r, f, row, col);
                let word = resolve_bf16_dot(
                    dot,
                    arch,
                    (ctx.svc.mma_choices)(ctx.c, gw, ord, row, col),
                )->Some_0;
                &&& spec_current_f(th, s[p0 + i]) == Ok(word as int)
                &&& ideal_reg(th, iv, s[p0 + i]) == Some(
                    product::ideal_dot(
                        inst,
                        mma_warp_ws(pre, gw),
                        pre.packed_regs.subrange(leader, leader + 32),
                        row,
                        col,
                    ),
                )
            }
    } by {
        assert(post.threads[leader + lane].pc == pc + 1);
        assert forall|i: int| 0 <= i < 4 implies #[trigger] d_f4[i] == s[p0 + i] by {}
    }
    lemma_s1_mma_post_local(ctx, wf, (dh, ks, panel));
    lemma_s1_mma_post_threads(ctx, wf, p0);
    (post, g2)
}

} // verus!
