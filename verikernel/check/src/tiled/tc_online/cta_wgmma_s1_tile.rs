//! Hopper (`TcBackend::Wgmma`) Stage-1 WGMMA tile readability and per-cell
//! dot-chain step proofs.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model_ss::*;
use super::cta_wgmma_s1_acc::*;
pub use super::cta_wgmma_s1_reads::*;
pub use super::cta_wgmma_wg_util::*;
use super::error_s1::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use crate::tiled::tc_step::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Deterministic next `TcStage1DotChain` for `(wg, step, lt, si)`.
pub open spec fn s1_next_chain(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
    lt: int,
    si: int,
) -> TcStage1DotChain {
    let leader = 128 * wg;
    let t = leader + lt;
    let iter = g.th[leader].iter;
    let (row_loc, col_loc) = wg::d_coord(lt, si);
    let row = ctx.q_cta_row0() + 64 * wg + row_loc;
    let j = (iter as int) * 64 + col_loc;
    let d_len = ctx.geo().feat_dim as nat;
    let q_seq = Seq::new(d_len, |d: int| ctx.q_half(row, d));
    let k_seq = Seq::new(d_len, |d: int| ctx.k_half(j, d));
    let prev = g.th[t].s1_dots[si];
    let c_bits: u32 = if step == 0 {
        0u32
    } else {
        prev.words[step]
    };
    let a_seq = Seq::new(16nat, |k: int| ctx.q_half(row, 16 * step + k));
    let b_seq = Seq::new(16nat, |k: int| ctx.k_half(j, 16 * step + k));
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], row_loc, col_loc);
    let out_w = resolve_bf16_dot(dot, ctx.l.target_arch, ch)->Some_0;
    if step == 0 {
        TcStage1DotChain {
            q: q_seq,
            k: k_seq,
            dots: seq![dot],
            words: seq![0u32, out_w],
            choices: seq![ch],
        }
    } else {
        TcStage1DotChain {
            q: q_seq,
            k: k_seq,
            dots: prev.dots.subrange(0, step).push(dot),
            words: prev.words.subrange(0, step + 1).push(out_w),
            choices: prev.choices.subrange(0, step).push(ch),
        }
    }
}

proof fn lemma_s1_cell_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
    slot: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 < step < (4 * ctx.geo().d_halves) as int,
        0 <= slot.0 < 128 && 0 <= slot.1 < 32,
        tc_inv_pending(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        pre.threads[128 * wg].pc == s1_issue_pc(ctx, step) as nat,
    ensures
        tc_hopper_s1_pending_ok(ctx, pre, g, wg, step as nat, false),
        ({
            let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
            let sid = ctx.plan.lp.s_regs@[slot.1].id;
            &&& wgmma_latest_pending(pre.pending_wgmmas, wg, sid) == Some(wgp.last())
            &&& wgp.last().result_words[slot.0].dom().contains(sid)
            &&& wgp.last().result_ideals[slot.0].dom().contains(sid)
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let leader = 128 * wg;
    let iter = g.th[leader].iter;
    let (lt, si) = slot;
    let sid = ctx.plan.lp.s_regs@[si].id;
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let sub_l = tc_wg_sub_epoch(ctx, s1_issue_pc(ctx, step) as nat);
    assert(sub_l == (1 + step) as nat && sub_l < wgc);
    assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int)) by (nonlinear_arith);
    lemma_mod_multiples_vanish(iter as int, sub_l as int, wgc as int);
    lemma_small_mod(sub_l, wgc);
    if step > 0 {
        assert(tc_hopper_s1_pending_ok(ctx, pre, g, wg, step as nat, false)) by {
            reveal(tc_wgmma_local_inv);
            touch(pre.threads[leader + 0]);
            assert(tc_hopper_wg_ok(ctx, pre, g, wg));
        }
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        lemma_regf32_seq_set_contains(ctx.plan.lp.s_regs@, si);
        touch(wgp[(step - 1) as int]);
        touch(g.th[leader + lt].s1_dots[si]);
        lemma_wg_latest_pending(pre.pending_wgmmas, wg, sid);
        assert(wgp.last().result_words[lt].dom().contains(sid)
            && wgp.last().result_ideals[lt].dom().contains(sid)) by {
            reveal(tc_inv_pending);
            let last_i = lemma_filter_elem_orig(pre.pending_wgmmas, wg as nat, step - 1);
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[last_i]));
            touch(pre.pending_wgmmas[last_i].result_words[lt]);
        }
    }
}

/// Per-cell Stage-1 dot-chain readiness and exact word/ideal extension for `(row_loc, col_loc)`.
pub proof fn lemma_hopper_s1_step_cell(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    wg: int,
    step: int,
    rc: (int, int),
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int && 0 <= step < (4 * ctx.geo().d_halves) as int,
        0 <= rc.0 < 64 && 0 <= rc.1 < 64,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        g.th[128 * wg].iter < ctx.num_iters(),
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_issue_pc(
                ctx,
                step,
            ) as nat,
        ({
            let a = s1_step_args(ctx, wg, step);
            let leader = 128 * wg;
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let iter = g.th[leader].iter;
            forall|k: int|
                0 <= k < 16 ==> {
                    let ha = #[trigger] general_wgmma_half_addr(
                        &ctx.l,
                        ctx.place(),
                        wa,
                        64,
                        rc.0,
                        k,
                    );
                    let hb = general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, rc.1, k);
                    let qh = ctx.q_half(ctx.q_cta_row0() + 64 * wg + rc.0, 16 * step + k);
                    let kh = ctx.k_half((iter as int) * 64 + rc.1, 16 * step + k);
                    &&& halves.dom().contains(ha) && halves[ha] == qh
                    &&& halves.dom().contains(hb) && halves[hb] == kh
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ha) == Some(
                        Cut::point(Storage::Bf16.decode(qh as int)),
                    )
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, hb) == Some(
                        Cut::point(Storage::Bf16.decode(kh as int)),
                    )
                }
        }),
    ensures
        ({
            let a = s1_step_args(ctx, wg, step);
            let env = hopper_wg_env(ctx);
            let leader = 128 * wg;
            let (lt, si) = wg::d_slot(rc.0, rc.1);
            let t = leader + lt;
            let row = ctx.q_cta_row0() + 64 * wg + rc.0;
            let j = (g.th[leader].iter as int) * 64 + rc.1;
            let ch2 = s1_next_chain(ctx, pre, g, wg, step, lt, si);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let halves = smem_halves(pre.smem);
            let a_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k)],
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, rc.1, k)],
            );
            let dot = Bf16Dot {
                a: a_seq,
                b: b_seq,
                c: if step == 0 {
                    0u32
                } else {
                    g.th[t].s1_dots[si].words[step]
                },
            };
            let choice = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], rc.0, rc.1);
            let terms = |k: int|
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k),
                )->Some_0.mul(
                    smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, rc.1, k),
                    )->Some_0,
                );
            let prev_id = if step == 0 {
                Cut::point(0real)
            } else {
                quantity::sum_cuts(
                    (16 * step) as nat,
                    s1_prod_cut(g.th[t].s1_dots[si].q, g.th[t].s1_dots[si].k),
                )
            };
            &&& 0 <= lt < 128 && 0 <= si < 32
            &&& tc_o_row(ctx, t, si) == row && tc_s_col(ctx, t, si) == rc.1
            &&& wgmma_ss_cell_ready(env, a, pre, rc.0, rc.1)
            &&& resolve_bf16_dot(dot, ctx.l.target_arch, choice) == Some(ch2.words[step + 1])
            &&& prev_id.add(quantity::sum_cuts(16, terms)) == quantity::sum_cuts(
                (16 * (step + 1)) as nat,
                s1_prod_cut(ch2.q, ch2.k),
            )
            &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, (step + 1) as nat)
            &&& (forall|d: int|
                0 <= d < (16 * (step + 1)) as int ==> ch2.q[d] == ctx.q_half(row, d) && ch2.k[d]
                    == ctx.k_half(j, d))
            &&& (step > 0 ==> {
                let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
                let sid = ctx.plan.lp.s_regs@[si].id;
                &&& wgp.len() == step as nat
                &&& wgmma_latest_pending(pre.pending_wgmmas, wg, sid) == Some(wgp.last())
                &&& wgp.last().result_words[lt][sid] == g.th[t].s1_dots[si].words[step] as int
                &&& wgp.last().result_ideals[lt][sid] == prev_id
                &&& (forall|pi: int|
                    0 <= pi < step ==> (#[trigger] wgp[pi]).result_words[lt][sid] == ch2.words[pi
                        + 1] as int && wgp[pi].result_ideals[lt][sid] == quantity::sum_cuts(
                        (16 * (pi + 1)) as nat,
                        s1_prod_cut(ch2.q, ch2.k),
                    ))
            })
        }),
{
    hide(resolve_bf16_dot);
    hide(wgmma_latest_pending);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(s1_prod_cut);
    hide(quantity::sum_cuts);
    hide(general_wgmma_half_addr);
    hide(Storage::decode);
    hide(Cut::point);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_d_slot_bounds(rc.0, rc.1, 64);
    let leader = 128 * wg;
    let (lt, si) = wg::d_slot(rc.0, rc.1);
    let t = leader + lt;
    let iter = g.th[leader].iter;
    let row = ctx.q_cta_row0() + 64 * wg + rc.0;
    let j = (iter as int) * 64 + rc.1;
    let a = s1_step_args(ctx, wg, step);
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let sid = ctx.plan.lp.s_regs@[si].id;
    let prev = g.th[t].s1_dots[si];
    assert(tc_o_row(ctx, t, si) == row && tc_s_col(ctx, t, si) == rc.1);
    if step > 0 {
        touch(pre.threads[leader + 0]);
        lemma_s1_cell_pending(ctx, pre, g, wg, step, (lt, si));
        touch(g.th[leader + lt].s1_dots[si]);
        touch(wg_pending(pre.pending_wgmmas, wg as nat)[step - 1]);
    }
    let choice = (ctx.svc.wgmma_choices)(ctx.c, wg, pre.wgmma_ordinal[wg], rc.0, rc.1);
    let ch2 = lemma_s1_cell_accum_core(ctx, (row, j), step, prev, choice);
    let a_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k)],
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, rc.1, k)],
    );
    assert(a_seq =~= Seq::new(16nat, |k: int| ctx.q_half(row, 16 * step + k)) && b_seq =~= Seq::new(
        16nat,
        |k: int| ctx.k_half(j, 16 * step + k),
    )) by {
        assert forall|k: int| 0 <= k < 16 implies a_seq[k] == ctx.q_half(row, 16 * step + k)
            && b_seq[k] == ctx.k_half(j, 16 * step + k) by {
            touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k));
        }
    }
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&ctx.l, ctx.place(), wb, 64, rc.1, k),
            )->Some_0,
        );
    assert(ch2 == s1_next_chain(ctx, pre, g, wg, step, lt, si));
    assert(wgmma_ss_cell_ready(hopper_wg_env(ctx), a, pre, rc.0, rc.1)) by {
        reveal(wgmma_ss_cell_ready);
    }
    let qa = Seq::new(16nat, |k: int| ctx.q_half(row, 16 * step + k));
    let kb = Seq::new(16nat, |k: int| ctx.k_half(j, 16 * step + k));
    let step_pf = |k: int|
        Cut::point(Storage::Bf16.decode(qa[k] as int)).mul(
            Cut::point(Storage::Bf16.decode(kb[k] as int)),
        );
    assert forall|k: int| 0 <= k < 16 implies #[trigger] terms(k) == step_pf(k) by {
        touch(general_wgmma_half_addr(&ctx.l, ctx.place(), wa, 64, rc.0, k));
    }
    lemma_sum_cuts_ext(16, terms, step_pf);
    if step > 0 {
        let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
        assert forall|pi: int| 0 <= pi < step implies (#[trigger] wgp[pi]).result_words[lt][sid]
            == ch2.words[pi + 1] as int && wgp[pi].result_ideals[lt][sid] == quantity::sum_cuts(
            (16 * (pi + 1)) as nat,
            s1_prod_cut(ch2.q, ch2.k),
        ) by {
            touch(wgp[pi]);
            touch(g.th[leader + lt].s1_dots[si]);
            reveal(s1_chain_valid);
            assert(prev.words.len() >= step + 1);
            assert(ch2.words[pi + 1] == prev.words[pi + 1]);
            assert(wgp[pi].result_words[lt][sid] == prev.words[pi + 1] as int);
        }
    }
}

} // verus!
