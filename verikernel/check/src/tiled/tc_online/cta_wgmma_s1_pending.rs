//! Pending register and accumulator values after a Stage-1 issue.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_ss::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_s1_tile::*;
use super::error_s1::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_s1_mma_one_dot(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    pw: PendingWgmma,
    ws: (int, int),
    ls: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= ws.0 < ctx.geo().n_wgs as int && 0 <= ws.1 < (4 * ctx.geo().d_halves) as int,
        0 <= ls.0 < 128 && 0 <= ls.1 < 32,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        g.th[128 * ws.0].iter < ctx.num_iters(),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * ws.0 + lt]).pc == s1_issue_pc(
                ctx,
                ws.1,
            ) as nat,
        ({
            let (wg, step) = ws;
            let leader = 128 * wg;
            let a = s1_step_args(ctx, wg, step);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let iter = g.th[leader].iter;
            let (row_loc, col_loc) = wg::d_coord(ls.0, ls.1);
            &&& wgmma_ss_cell_ok(hopper_wg_env(ctx), a, pre, pw, row_loc, col_loc)
            &&& (forall|k: int|
                0 <= k < 16 ==> {
                    let ha = #[trigger] general_wgmma_half_addr(
                        &ctx.l,
                        ctx.place(),
                        wa,
                        64,
                        row_loc,
                        k,
                    );
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, col_loc, k);
                    let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + row_loc, 16 * step + k);
                    let kh = ctx.k_half((iter as int) * 64 + col_loc, 16 * step + k);
                    &&& halves.dom().contains(ha) && halves[ha] == qh
                    &&& halves.dom().contains(hb) && halves[hb] == kh
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
                        Cut::point(Storage::Bf16.decode(qh as int)),
                    )
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(kh as int)),
                    )
                })
        }),
    ensures
        ({
            let (wg, step) = ws;
            let (lt, si) = ls;
            let t = 128 * wg + lt;
            let row = tc_o_row(ctx, t, si);
            let j = (g.th[128 * wg].iter as int) * 64 + tc_s_col(ctx, t, si);
            let ch2 = s1_next_chain(ctx, pre, g, wg, step, lt, si);
            let sid = ctx.plan.lp.s_regs@[si].id;
            let wgp0 = wg_pending(pre.pending_wgmmas, wg as nat);
            &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, (step + 1) as nat)
            &&& (forall|d: int|
                0 <= d < (16 * (step + 1)) as int ==> ch2.q[d] == ctx.q_half(row, d) && ch2.k[d]
                    == ctx.k_half(j, d))
            &&& pw.result_words[lt][sid] == ch2.words[step + 1] as int
            &&& pw.result_ideals[lt][sid] == quantity::sum_cuts(
                (16 * (step + 1)) as nat,
                s1_prod_cut(ch2.q, ch2.k),
            )
            &&& (forall|pi: int|
                0 <= pi < step ==> (#[trigger] wgp0[pi]).result_words[lt][sid] == ch2.words[pi
                    + 1] as int && wgp0[pi].result_ideals[lt][sid] == quantity::sum_cuts(
                    (16 * (pi + 1)) as nat,
                    s1_prod_cut(ch2.q, ch2.k),
                ))
        }),
{
    hide(s1_next_chain);
    hide(resolve_bf16_dot);
    hide(wgmma_latest_pending);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(s1_prod_cut);
    hide(quantity::sum_cuts);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    let (wg, step) = ws;
    let (lt, si) = ls;
    let (row_loc, col_loc) = wg::d_coord(lt, si);
    assert(0 <= row_loc < 64 && 0 <= col_loc < 64 && wg::d_slot(row_loc, col_loc) == (lt, si));
    lemma_hopper_s1_step_cell(ctx, pre, g, wg, step, (row_loc, col_loc));
    reveal(wgmma_ss_cell_ok);
}

/// Isolated `tc_hopper_wg_ok(..., wg)` preservation for Stage-1 `WgmmaMmaAsyncSsBf16`.
pub(super) proof fn lemma_s1_mma_wg_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    ws: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= ws.0 < ctx.geo().n_wgs as int && 0 <= ws.1 < (4 * ctx.geo().d_halves) as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        g.th[128 * ws.0].iter < ctx.num_iters(),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * ws.0 + lt]).pc == s1_issue_pc(
                ctx,
                ws.1,
            ) as nat,
        ({
            let wg = ws.0;
            let step = ws.1;
            let spc = s1_issue_pc(ctx, step) as nat;
            let leader = 128 * wg;
            let a = s1_step_args(ctx, wg, step);
            let env = hopper_wg_env(ctx);
            let pw = post.pending_wgmmas.last();
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let iter = g.th[leader].iter;
            &&& wg_issue_frame(pre, post, env.n, wg, spc)
            &&& post.pending_wgmmas =~= pre.pending_wgmmas.push(pw)
            &&& pw.warpgroup == wg as nat && pw.n_dim == 64 && pw.group_id is None
            &&& pw.d_reg_ids == regf32_seq_set(a.d_regs) && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(wg) <= r && r + 16
                    <= ctx.q_wg_smem_base(wg) + (ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(
                    tc_c_slot(ctx.geo().stages as nat, iter),
                    0,
                ) <= r && r + 16 <= ctx.k_slot_addr(tc_c_slot(ctx.geo().stages as nat, iter), 0) + (
                ctx.geo().kv_tile_bytes as int)))
            &&& (forall|line: int, k: int|
                0 <= line < 64 && 0 <= k < 16 ==> {
                    let ha = #[trigger] general_wgmma_half_addr(
                        &ctx.l,
                        ctx.place(),
                        wa,
                        64,
                        line,
                        k,
                    );
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, line, k);
                    let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + line, 16 * step + k);
                    let kh = ctx.k_half((iter as int) * 64 + line, 16 * step + k);
                    &&& halves.dom().contains(ha) && halves[ha] == qh
                    &&& halves.dom().contains(hb) && halves[hb] == kh
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
                        Cut::point(Storage::Bf16.decode(qh as int)),
                    )
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(kh as int)),
                    )
                })
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ok(
                    env,
                    a,
                    pre,
                    pw,
                    row,
                    col,
                ))
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] g2.th[leader + lt]).iter == g.th[leader + lt].iter
                    && g2.th[leader + lt].s1_dots == Seq::new(
                    32nat,
                    |si: int| s1_next_chain(ctx, pre, g, wg, step, lt, si),
                ))
        }),
    ensures
        tc_hopper_wg_ok(ctx, post, g2, ws.0),
{
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    hide(tc_hopper_global_ok);
    hide(tc_hopper_vt_ok);
    hide(tc_hopper_s2_pending_ok);
    hide(tc_s1_desc_regs_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    reveal(tc_wgmma_local_inv);
    let (wg, step) = ws;
    let spc = s1_issue_pc(ctx, step) as nat;
    let leader = 128 * wg;
    touch(pre.threads[leader + 0]);
    let a = s1_step_args(ctx, wg, step);
    let pw = post.pending_wgmmas.last();
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let iter = g.th[leader].iter;
    lemma_wg_pending_push(pre.pending_wgmmas, pw, wg as nat);
    let sub0 = tc_wg_sub_epoch(ctx, spc);
    let sub1 = tc_wg_sub_epoch(ctx, spc + 1);
    assert(sub0 == (1 + step) as nat && sub1 == (2 + step) as nat && sub1 < wgc);
    assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
    lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
    lemma_mod_multiples_vanish(iter as int, sub1 as int, wgc as int);
    lemma_small_mod(sub0, wgc);
    lemma_small_mod(sub1, wgc);
    assert(tc_hopper_wg_ok(ctx, pre, g, wg));
    touch(post.threads[leader + 0]);
    assert forall|lt: int|
        #![trigger post.threads[leader + lt]]
        0 <= lt < 128 implies tc_s1_desc_regs_ok(ctx, post, g2, leader + lt) by {
        touch(pre.threads[leader + lt]);
        touch(g2.th[leader + lt]);
        lemma_s1_desc_regs_wg_adv(ctx, pre, post, g, g2, leader + lt);
    }
    let wgp1 = wg_pending(post.pending_wgmmas, wg as nat);
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    assert forall|lt: int, si: int|
        #![trigger g2.th[leader + lt].s1_dots[si]]
        0 <= lt < 128 && 0 <= si < 32 implies {
        let t = leader + lt;
        let row = tc_o_row(ctx, t, si);
        let j = (iter as int) * 64 + tc_s_col(ctx, t, si);
        let ch2 = g2.th[t].s1_dots[si];
        let sid = ctx.plan.lp.s_regs@[si].id;
        &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, (step + 1) as nat)
        &&& (forall|d: int|
            0 <= d < (16 * (step + 1)) as int ==> ch2.q[d] == ctx.q_half(row, d) && ch2.k[d]
                == ctx.k_half(j, d))
        &&& (forall|pi: int|
            0 <= pi < step + 1 ==> {
                let pwi = #[trigger] wgp1[pi];
                pwi.result_words[lt][sid] == ch2.words[pi + 1] as int && pwi.result_ideals[lt][sid]
                    == quantity::sum_cuts((16 * (pi + 1)) as nat, s1_prod_cut(ch2.q, ch2.k))
            })
    } by {
        touch(g2.th[leader + lt]);
        let (row_loc, col_loc) = wg::d_coord(lt, si);
        let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
        let halves = smem_halves(pre.smem);
        assert forall|k: int| 0 <= k < 16 implies {
            let ha = #[trigger] general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, row_loc, k);
            let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, col_loc, k);
            let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + row_loc, 16 * step + k);
            let kh = ctx.k_half((iter as int) * 64 + col_loc, 16 * step + k);
            &&& halves.dom().contains(ha) && halves[ha] == qh
            &&& halves.dom().contains(hb) && halves[hb] == kh
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
                Cut::point(Storage::Bf16.decode(qh as int)),
            )
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                Cut::point(Storage::Bf16.decode(kh as int)),
            )
        } by {
            touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, row_loc, k));
            touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, col_loc, k));
        }
        lemma_s1_mma_one_dot(ctx, pre, g, pw, (wg, step), (lt, si));
        assert forall|pi: int| 0 <= pi < step + 1 implies {
            let pwi = #[trigger] wgp1[pi];
            pwi.result_words[lt][ctx.plan.lp.s_regs@[si].id] == g2.th[leader
                + lt].s1_dots[si].words[pi + 1] as int
                && pwi.result_ideals[lt][ctx.plan.lp.s_regs@[si].id] == quantity::sum_cuts(
                (16 * (pi + 1)) as nat,
                s1_prod_cut(g2.th[leader + lt].s1_dots[si].q, g2.th[leader + lt].s1_dots[si].k),
            )
        } by {
            if pi < step {
                touch(wg_pending(pre.pending_wgmmas, wg as nat)[pi]);
            }
        }
    }
}

/// Isolated `tc_inv_pending` preservation for Stage-1 `WgmmaMmaAsyncSsBf16`.
pub(super) proof fn lemma_s1_mma_pending_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg_spc: (int, nat),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg_spc.0 < ctx.geo().n_wgs as int && (s1_fence_pc(ctx) as nat) < wg_spc.1 && wg_spc.1
            < (s1_commit_pc(ctx) as nat),
        tc_inv_pending(ctx, pre, g),
        g.q_phase is Ready,
        g.slots[tc_c_slot(ctx.geo().stages as nat, g.th[128 * wg_spc.0].iter) as int] is Readable,
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group,
        post.pending_wgmmas.len() == pre.pending_wgmmas.len() + 1 && post.pending_wgmmas.drop_last()
            =~= pre.pending_wgmmas,
        ({
            let wg = wg_spc.0;
            let leader = 128 * wg;
            let pw = post.pending_wgmmas.last();
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            &&& pw.warpgroup == wg as nat && pw.n_dim == 64 && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@)
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == pw.d_reg_ids
                    && pw.result_ideals[lt].dom() == pw.d_reg_ids)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(wg) <= r && r + 16
                    <= ctx.q_wg_smem_base(wg) + (ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(
                    cs,
                    0,
                ) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int)))
        }),
    ensures
        tc_inv_pending(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    reveal(tc_inv_pending);
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
        ctx,
        g2,
        #[trigger] post.pending_loads[i],
    ) by {
        assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
    }
    let pw = post.pending_wgmmas.last();
    assert(pw.d_reg_ids != regf32_seq_set(ctx.plan.regs.o_regs@)) by {
        reveal(tc_regs_disjoint);
        lemma_regf32_seq_set_contains(ctx.plan.lp.s_regs@, 0);
        if pw.d_reg_ids == regf32_seq_set(ctx.plan.regs.o_regs@) {
            let oi = lemma_regf32_seq_set_in(ctx.plan.regs.o_regs@, ctx.plan.lp.s_regs@[0].id);
            touch(ctx.plan.regs.o_regs@[oi]);
            touch(ctx.plan.lp.s_regs@[0]);
        }
    }
    assert(tc_pending_wgmma_ok(ctx, g2, pw)) by {
        let geo = ctx.geo();
        let cs = tc_c_slot(geo.stages as nat, g.th[128 * wg_spc.0].iter);
        let q = ctx.q_wg_smem_base(wg_spc.0);
        assert(cs < geo.stages && g2.slots[cs as int] is Readable);
        assert(exists|s: nat|
            s < geo.stages && g2.slots[s as int] is Readable && (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (q <= r && r + 16 <= q + (geo.q_wg_bytes as int)) || (
                ctx.k_slot_addr(s, 0) <= r && r + 16 <= ctx.k_slot_addr(s, 0) + (
                geo.kv_tile_bytes as int)))) by {
            touch(ctx.k_slot_addr(cs, 0));
        }
        assert forall|lt: int|
            #![trigger pw.result_words[lt]]
            #![trigger pw.result_ideals[lt]]
            0 <= lt < 128 implies pw.result_words[lt].dom() == pw.d_reg_ids
            && pw.result_ideals[lt].dom() == pw.d_reg_ids by {
            touch(pw.result_words[lt]);
        }
    }
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
        ctx,
        g2,
        #[trigger] post.pending_wgmmas[pi],
    ) by {
        if pi < pre.pending_wgmmas.len() {
            assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[pi]));
        } else {
            assert(post.pending_wgmmas[pi] == pw);
        }
    }
}

} // verus!
