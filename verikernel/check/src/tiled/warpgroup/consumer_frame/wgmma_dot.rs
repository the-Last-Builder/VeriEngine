//! Compute one accumulator cell using the latest outstanding value.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_inv_intro::*;
use super::cons_wgmma_cell::*;
use super::cons_wgmma_sync::*;
use super::epi_global_store::*;
use super::wgmma_issue_pack::*;
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use super::wgmma_step_acc::*;
use super::wgmma_tile_addr::*;
use super::wgmma_tile_geom::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Any `Some(pw)` returned by `wgmma_latest_pending` is an element of `pending`.
proof fn lemma_wg_latest_pending_mem(pending: Seq<PendingWgmma>, wg: int, id: u32)
    ensures
        match wgmma_latest_pending(pending, wg, id) {
            Some(pw) => exists|i: int| 0 <= i < pending.len() && (#[trigger] pending[i]) == pw,
            None => true,
        },
    decreases pending.len(),
{
    if pending.len() > 0 {
        let last = pending.last();
        if last.warpgroup == wg as nat && last.d_reg_ids.contains(id) {
            assert(pending[pending.len() - 1] == last);
        } else {
            let prev = pending.drop_last();
            lemma_wg_latest_pending_mem(prev, wg, id);
            if let Some(pw) = wgmma_latest_pending(prev, wg, id) {
                let i = choose|i: int| 0 <= i < prev.len() && (#[trigger] prev[i]) == pw;
                assert(pending[i] == pw);
            }
        }
    }
}

/// Isolated single-cell `(coord.0, coord.1)` WGMMA readiness and `wg_acc_word_ok` bridge.
pub(super) proof fn lemma_cons_wgmma_one_cell_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    qa_qb: (WgTileQuery, WgTileQuery),
    coord: (int, int),
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= qa_qb.0.cwg < plan.layout.cons_wgs as int && qa_qb.1.cwg == qa_qb.0.cwg,
        !qa_qb.0.is_b && qa_qb.1.is_b && qa_qb.0.k_iter == g.cons_iter[128 * qa_qb.0.cwg]
            && qa_qb.1.k_iter == qa_qb.0.k_iter,
        qa_qb.0.k_iter < plan.layout.trips(),
        qa_qb.0.ks == g.wgmma_k[qa_qb.0.cwg] as int && qa_qb.1.ks == qa_qb.0.ks && qa_qb.0.ks
            < plan.layout.k_steps as int,
        0 <= coord.0 < 64 && 0 <= coord.1 < plan.layout.tile_n as int,
        ({
            let wg = 1 + qa_qb.0.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa_qb.0.ks);
            let leader = 128 * wg;
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == d.spc)
            &&& spec_current_rd(pre.threads[leader], d.desc_a) == Ok(qa_qb.0.word)
            &&& spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qa_qb.1.word)
            &&& (forall|kk: int|
                0 <= kk < 16 ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa_qb.0, coord.0, kk))
            &&& (forall|kk: int|
                0 <= kk < 16 ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa_qb.1, coord.1, kk))
        }),
    ensures
        ({
            let wg = 1 + qa_qb.0.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa_qb.0.ks);
            let steps = qa_qb.0.k_iter * (plan.layout.k_steps as nat) + (qa_qb.0.ks as nat);
            &&& wg_cell_ready(d, pre, coord.0, coord.1)
            &&& (forall|pw: PendingWgmma| #[trigger]
                wg_cell_dot_ok(d, pre, pw, coord.0, coord.1) ==> {
                    let (lt, ai) = wg::d_slot(coord.0, coord.1);
                    let reg = plan.pcs.cons_acc_regs@[ai];
                    wg_acc_word_ok(
                        ctx,
                        plan,
                        128 * qa_qb.0.cwg + lt,
                        ai,
                        pw.result_words[lt][reg.id],
                        pw.result_ideals[lt][reg.id],
                        steps + 1,
                    )
                })
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(Cut::point);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let (qa, qb) = qa_qb;
    let (row, col) = coord;
    let cwg = qa.cwg;
    let wg = 1 + cwg;
    let leader = 128 * wg;
    let d = wg_issue_desc(ctx, plan, wg, qa.ks);
    let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
    let halves = smem_halves(pre.smem);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g)) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_prologue_inv);
    }
    assert(plan.err.sound(
        ctx.l.target_arch,
        plan.cs.bound_lhs,
        plan.cs.bound_rhs,
        lay.out_dtype,
        plan.cs.k_dim.max_val(),
        plan.cs.abs_tol,
        false,
        verimath_model::CoreDy { m: 1, e: 0 },
    ) && plan.cs.out_dtype == lay.out_dtype && plan.cs.lhs_buf == lay.lhs_buf && plan.cs.rhs_buf
        == lay.rhs_buf && plan.cs.k_dim == DimSource::Const(lay.k_val) && plan.cs.k_dim.max_val()
        == lay.k_val && spec_wgmma_bf16_width(lay.tile_n as int) && steps < plan.err.steps_max) by {
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        reveal(wg_layout_valid);
        reveal(crate::tiled::dot_error::DotLoopErrorPlan::sound);
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16 * ((steps as int) + 1) <= (lay.k_val as int)) by (nonlinear_arith)
            requires
                (steps as int) == (qa.k_iter as int) * (lay.k_steps as int) + qa.ks,
                (qa.k_iter as int) + 1 <= (lay.trips() as int),
                0 <= qa.ks < (lay.k_steps as int),
                (lay.tile_k as int) == 16 * (lay.k_steps as int),
                (lay.k_val as int) == (lay.tile_k as int) * (lay.trips() as int),
        ;
    }
    lemma_d_slot_bounds(row, col, lay.tile_n);
    let (lt, ai) = wg::d_slot(row, col);
    let ct = 128 * cwg + lt;
    let t = leader + lt;
    let reg = pcs.cons_acc_regs@[ai];
    lemma_fundamental_div_mod_converse(ct, 128, cwg, lt);
    assert(128 + ct == t && wg::d_coord(lt, ai) == (row, col));
    let grow = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + 64 * cwg + row;
    let gcol = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + col;
    assert(wg_cell_coord(ctx, plan, ct, ai) == (grow, gcol));
    assert(wg_cons_steps(plan, pre, g, ct) == steps && g.cons_iter[ct] == qa.k_iter) by {
        reveal(wg_cons_inv);
        let _ = pre.threads[t];
        let _ = g.wgmma_k[cwg];
    }
    let pre_iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    let (c_word, c_ideal) = match wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) {
        Some(prev_pw) => (prev_pw.result_words[lt][reg.id], prev_pw.result_ideals[lt][reg.id]),
        None => (
            pre.threads[t].f[reg.id as int]->Some_0,
            ideal_reg(pre.threads[t], pre_iv, reg)->Some_0,
        ),
    };
    assert(wg_acc_word_ok(ctx, plan, ct, ai, c_word, c_ideal, steps) && 0 <= c_word < 4294967296
        && match wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) {
        Some(prev_pw) => prev_pw.result_words.len() == 128 && prev_pw.result_ideals.len() == 128
            && prev_pw.result_words[lt].dom().contains(reg.id)
            && prev_pw.result_ideals[lt].dom().contains(reg.id),
        None => spec_current_f(pre.threads[t], reg) == Ok(c_word) && ideal_reg(
            pre.threads[t],
            pre_iv,
            reg,
        ) == Some(c_ideal),
    }) by {
        assert((reg.id as int) < pre.threads[t].f.len()) by {
            reveal(wg_plan_valid);
            reveal(wg_cons_epi_valid);
            reveal(wg_prologue_inv);
            let _ = pcs.cons_acc_regs@[ai];
            let _ = pre.threads[t];
        }
        reveal(wg_cons_inv);
        let _ = pre.threads[t];
        let _ = pcs.cons_acc_regs@[ai];
        lemma_wg_latest_pending_mem(pre.pending_wgmmas, wg, reg.id);
        match wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) {
            Some(prev_pw) => {
                let pi = choose|i: int|
                    0 <= i < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[i])
                        == prev_pw;
                assert(pre.pending_wgmmas[pi].result_words[lt].dom().contains(reg.id));
            },
            None => {
                assert(spec_state_well_formed(pre.threads[t]));
                assert(pre.threads[t].f[reg.id as int] == Some(c_word));
            },
        }
    }
    let a_seq = Seq::new(
        16,
        |kk: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), qa.word, 64, row, kk)],
    );
    let b_seq = Seq::new(
        16,
        |kk: int|
            halves[general_wgmma_half_addr(
                &ctx.l,
                ctx.place(),
                qb.word,
                lay.tile_n as int,
                col,
                kk,
            )],
    );
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_word as u32 };
    let prod_fn = |kk: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(&ctx.l, ctx.place(), qa.word, 64, row, kk),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&ctx.l, ctx.place(), qb.word, lay.tile_n as int, col, kk),
            )->Some_0,
        );
    assert(Storage::F32.finite(c_word) && c_ideal == Cut::point(
        contraction_exact_real(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            grow,
            gcol,
            16nat * steps,
        ),
    ) && abs(
        contraction_exact_real(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            grow,
            gcol,
            16nat * steps,
        ),
    ) <= (steps as real) * real_dy(plan.err.block_mag) && abs(
        Storage::F32.decode(c_word) - contraction_exact_real(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            grow,
            gcol,
            16nat * steps,
        ),
    ) <= (steps as real) * real_dy(plan.err.eps_step)) by {
        reveal(wg_acc_word_ok);
        lemma_contraction_cut_is_point(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            grow,
            gcol,
            16nat * steps,
        );
    }
    assert forall|kk: int|
        #![trigger prod_fn(kk)]
        #![trigger dot.a[kk]]
        #![trigger dot.b[kk]]
        0 <= kk < 16 implies {
        let k_g = 16 * (steps as int) + kk;
        let av = Storage::Bf16.decode(dot.a[kk] as int);
        let bv = Storage::Bf16.decode(dot.b[kk] as int);
        &&& (dot.a[kk] as int) == old_bits(&ctx.inp, lay.lhs_buf as int, seq![grow, k_g])
        &&& (dot.b[kk] as int) == old_bits(&ctx.inp, lay.rhs_buf as int, seq![gcol, k_g])
        &&& Storage::Bf16.finite(dot.a[kk] as int) && abs(av) <= real_dy(plan.cs.bound_lhs)
        &&& Storage::Bf16.finite(dot.b[kk] as int) && abs(bv) <= real_dy(plan.cs.bound_rhs)
        &&& prod_fn(kk) == Cut::point(av).mul(Cut::point(bv))
    } by {
        assert(wg_wgmma_half_ok(ctx, plan, pre, qa, row, kk) && wg_wgmma_half_ok(
            ctx,
            plan,
            pre,
            qb,
            col,
            kk,
        ));
        reveal(wg_wgmma_half_ok);
        assert(16 * (steps as int) + kk == (qa.k_iter as int) * (lay.tile_k as int) + 16 * qa.ks
            + kk) by (nonlinear_arith)
            requires
                (steps as int) == (qa.k_iter as int) * (lay.k_steps as int) + qa.ks,
                (lay.tile_k as int) == 16 * (lay.k_steps as int),
        ;
    }
    let ord = pre.wgmma_ordinal[wg];
    let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, ord, row, col);
    let a_args = WgAccStepArgs {
        arch: ctx.l.target_arch,
        cs: plan.cs,
        err: plan.err,
        row: grow,
        col: gcol,
        step_idx: steps,
        choice: ch,
    };
    let nw = lemma_wg_cell_dot_step(&ctx.inp, a_args, dot, prod_fn);
    assert(wg_cell_ready(d, pre, row, col)) by {
        reveal(wg_cell_ready);
        assert(resolve_bf16_dot(dot, ctx.l.target_arch, ch) == Some(nw));
    }
    assert forall|pw: PendingWgmma| #[trigger]
        wg_cell_dot_ok(d, pre, pw, row, col) implies wg_acc_word_ok(
        ctx,
        plan,
        ct,
        ai,
        pw.result_words[lt][reg.id],
        pw.result_ideals[lt][reg.id],
        steps + 1,
    ) by {
        reveal(wg_cell_dot_ok);
        reveal(wg_acc_word_ok);
        lemma_contraction_cut_is_point(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            grow,
            gcol,
            16nat * (steps + 1),
        );
        assert(pw.result_words[lt][reg.id] == nw as int);
    }
}

} // verus!
