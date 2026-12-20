//! Isolated consumer WGMMA issue cell-readiness, precondition projection, and pending-entry
//! property lemmas (`<= 6` args/fn, separated from `cons_wgmma_issue` to eliminate Z3 rlimits).
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::*;
use super::epi_global_store::lemma_wg_d_coord_injective;
use super::wgmma_issue_pack::*;
use super::wgmma_pack_pw::*;
use super::wgmma_queue::*;
use super::wgmma_step_acc::*;
use super::wgmma_tile_addr::*;
use super::wgmma_tile_geom::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::expected_branch_hist;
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
use verimath_model::opspec::semantics::old_bits;
use verimath_model::opspec::value::{abs, real_dy};
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Build `WgWgmmaDesc` for `WgmmaMmaAsyncSsBf16` at Consumer WG `wg = 1 + cwg`, step `ks`.
pub open spec fn wg_issue_desc(ctx: WgCtx, plan: WgPlan, wg: int, ks: int) -> WgWgmmaDesc {
    let spc = plan.pcs.cons_wgmma_pcs@[ks];
    let (desc_a, desc_b) = match ctx.lines()[spc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (desc_a, desc_b),
        _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
    };
    WgWgmmaDesc {
        l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(), lines: ctx.lines(),
        g: wg, spc: spc as nat, d_regs: plan.pcs.cons_acc_regs@, desc_a, desc_b, n_dim: plan.layout.tile_n,
    }
}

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
proof fn lemma_cons_wgmma_one_cell_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    qa_qb: (WgTileQuery, WgTileQuery),
    coord: (int, int),
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 0 <= qa_qb.0.cwg < plan.layout.cons_wgs as int && qa_qb.1.cwg == qa_qb.0.cwg,
        !qa_qb.0.is_b && qa_qb.1.is_b && qa_qb.0.k_iter == g.cons_iter[128 * qa_qb.0.cwg] && qa_qb.1.k_iter == qa_qb.0.k_iter,
        qa_qb.0.k_iter < plan.layout.trips(),
        qa_qb.0.ks == g.wgmma_k[qa_qb.0.cwg] as int && qa_qb.1.ks == qa_qb.0.ks && qa_qb.0.ks < plan.layout.k_steps as int,
        0 <= coord.0 < 64 && 0 <= coord.1 < plan.layout.tile_n as int,
        ({
            let wg = 1 + qa_qb.0.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa_qb.0.ks);
            let leader = 128 * wg;
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == d.spc)
            &&& spec_current_rd(pre.threads[leader], d.desc_a) == Ok(qa_qb.0.word)
            &&& spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qa_qb.1.word)
            &&& (forall|kk: int| 0 <= kk < 16 ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa_qb.0, coord.0, kk))
            &&& (forall|kk: int| 0 <= kk < 16 ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa_qb.1, coord.1, kk))
        }),
    ensures ({
        let wg = 1 + qa_qb.0.cwg;
        let d = wg_issue_desc(ctx, plan, wg, qa_qb.0.ks);
        let steps = qa_qb.0.k_iter * (plan.layout.k_steps as nat) + (qa_qb.0.ks as nat);
        &&& wg_cell_ready(d, pre, coord.0, coord.1)
        &&& (forall|pw: PendingWgmma| #[trigger] wg_cell_dot_ok(d, pre, pw, coord.0, coord.1) ==> {
            let (lt, ai) = wg::d_slot(coord.0, coord.1);
            let reg = plan.pcs.cons_acc_regs@[ai];
            wg_acc_word_ok(ctx, plan, 128 * qa_qb.0.cwg + lt, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1)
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
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by { reveal(wg_prologue_inv); }
    assert(plan.err.sound(ctx.l.target_arch, plan.cs.bound_lhs, plan.cs.bound_rhs, lay.out_dtype,
        plan.cs.k_dim.max_val(), plan.cs.abs_tol, false, verimath_model::CoreDy { m: 1, e: 0 })
        && plan.cs.out_dtype == lay.out_dtype && plan.cs.lhs_buf == lay.lhs_buf && plan.cs.rhs_buf == lay.rhs_buf
        && plan.cs.k_dim == DimSource::Const(lay.k_val) && plan.cs.k_dim.max_val() == lay.k_val
        && spec_wgmma_bf16_width(lay.tile_n as int) && steps < plan.err.steps_max) by {
        reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_layout_valid);
        reveal(crate::tiled::dot_error::DotLoopErrorPlan::sound);
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16 * ((steps as int) + 1) <= (lay.k_val as int)) by (nonlinear_arith)
            requires (steps as int) == (qa.k_iter as int) * (lay.k_steps as int) + qa.ks,
                (qa.k_iter as int) + 1 <= (lay.trips() as int), 0 <= qa.ks < (lay.k_steps as int),
                (lay.tile_k as int) == 16 * (lay.k_steps as int),
                (lay.k_val as int) == (lay.tile_k as int) * (lay.trips() as int);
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
        None => (pre.threads[t].f[reg.id as int]->Some_0, ideal_reg(pre.threads[t], pre_iv, reg)->Some_0),
    };
    assert(wg_acc_word_ok(ctx, plan, ct, ai, c_word, c_ideal, steps) && 0 <= c_word < 4294967296
        && match wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) {
            Some(prev_pw) => prev_pw.result_words.len() == 128 && prev_pw.result_ideals.len() == 128
                && prev_pw.result_words[lt].dom().contains(reg.id) && prev_pw.result_ideals[lt].dom().contains(reg.id),
            None => spec_current_f(pre.threads[t], reg) == Ok(c_word) && ideal_reg(pre.threads[t], pre_iv, reg) == Some(c_ideal),
        }) by {
        assert((reg.id as int) < pre.threads[t].f.len()) by {
            reveal(wg_plan_valid); reveal(wg_cons_epi_valid); reveal(wg_prologue_inv);
            let _ = pcs.cons_acc_regs@[ai]; let _ = pre.threads[t];
        }
        reveal(wg_cons_inv);
        let _ = pre.threads[t];
        let _ = pcs.cons_acc_regs@[ai];
        lemma_wg_latest_pending_mem(pre.pending_wgmmas, wg, reg.id);
        match wgmma_latest_pending(pre.pending_wgmmas, wg, reg.id) {
            Some(prev_pw) => {
                let pi = choose|i: int| 0 <= i < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[i]) == prev_pw;
                assert(pre.pending_wgmmas[pi].result_words[lt].dom().contains(reg.id));
            },
            None => {
                assert(spec_state_well_formed(pre.threads[t]));
                assert(pre.threads[t].f[reg.id as int] == Some(c_word));
            },
        }
    }
    let a_seq = Seq::new(16, |kk: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), qa.word, 64, row, kk)]);
    let b_seq = Seq::new(16, |kk: int| halves[general_wgmma_half_addr(&ctx.l, ctx.place(), qb.word, lay.tile_n as int, col, kk)]);
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_word as u32 };
    let prod_fn = |kk: int| smem_ideal_typed(Storage::Bf16, pre.smem_ideal,
        general_wgmma_half_addr(&ctx.l, ctx.place(), qa.word, 64, row, kk))->Some_0.mul(
        smem_ideal_typed(Storage::Bf16, pre.smem_ideal,
            general_wgmma_half_addr(&ctx.l, ctx.place(), qb.word, lay.tile_n as int, col, kk))->Some_0);
    assert(Storage::F32.finite(c_word)
        && c_ideal == Cut::point(contraction_exact_real(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), grow, gcol, 16nat * steps))
        && abs(contraction_exact_real(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), grow, gcol, 16nat * steps)) <= (steps as real) * real_dy(plan.err.block_mag)
        && abs(Storage::F32.decode(c_word) - contraction_exact_real(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), grow, gcol, 16nat * steps)) <= (steps as real) * real_dy(plan.err.eps_step)) by {
        reveal(wg_acc_word_ok);
        lemma_contraction_cut_is_point(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), grow, gcol, 16nat * steps);
    }
    assert forall|kk: int| #![trigger prod_fn(kk)] #![trigger dot.a[kk]] #![trigger dot.b[kk]] 0 <= kk < 16 implies {
        let k_g = 16 * (steps as int) + kk;
        let av = Storage::Bf16.decode(dot.a[kk] as int);
        let bv = Storage::Bf16.decode(dot.b[kk] as int);
        &&& (dot.a[kk] as int) == old_bits(&ctx.inp, lay.lhs_buf as int, seq![grow, k_g])
        &&& (dot.b[kk] as int) == old_bits(&ctx.inp, lay.rhs_buf as int, seq![gcol, k_g])
        &&& Storage::Bf16.finite(dot.a[kk] as int) && abs(av) <= real_dy(plan.cs.bound_lhs)
        &&& Storage::Bf16.finite(dot.b[kk] as int) && abs(bv) <= real_dy(plan.cs.bound_rhs)
        &&& prod_fn(kk) == Cut::point(av).mul(Cut::point(bv))
    } by {
        assert(wg_wgmma_half_ok(ctx, plan, pre, qa, row, kk) && wg_wgmma_half_ok(ctx, plan, pre, qb, col, kk));
        reveal(wg_wgmma_half_ok);
        assert(16 * (steps as int) + kk == (qa.k_iter as int) * (lay.tile_k as int) + 16 * qa.ks + kk) by (nonlinear_arith)
            requires (steps as int) == (qa.k_iter as int) * (lay.k_steps as int) + qa.ks,
                (lay.tile_k as int) == 16 * (lay.k_steps as int);
    }
    let ord = pre.wgmma_ordinal[wg];
    let ch = (ctx.svc.wgmma_choices)(ctx.c, wg, ord, row, col);
    let a_args = WgAccStepArgs { arch: ctx.l.target_arch, cs: plan.cs, err: plan.err, row: grow, col: gcol, step_idx: steps, choice: ch };
    let nw = lemma_wg_cell_dot_step(&ctx.inp, a_args, dot, prod_fn);
    assert(wg_cell_ready(d, pre, row, col)) by { reveal(wg_cell_ready); assert(resolve_bf16_dot(dot, ctx.l.target_arch, ch) == Some(nw)); }
    assert forall|pw: PendingWgmma| #[trigger] wg_cell_dot_ok(d, pre, pw, row, col) implies
        wg_acc_word_ok(ctx, plan, ct, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1) by {
        reveal(wg_cell_dot_ok); reveal(wg_acc_word_ok);
        lemma_contraction_cut_is_point(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), grow, gcol, 16nat * (steps + 1));
        assert(pw.result_words[lt][reg.id] == nw as int);
    }
}

/// All-cell `(row, col)` readiness (`wg_cell_ready`) and post-step `wg_acc_word_ok` bridge.
pub proof fn lemma_cons_wgmma_cell_ok(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, qa: WgTileQuery, qb: WgTileQuery)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 0 <= qa.cwg < plan.layout.cons_wgs as int && qb.cwg == qa.cwg,
        !qa.is_b && qb.is_b && qa.k_iter == g.cons_iter[128 * qa.cwg] && qb.k_iter == qa.k_iter,
        qa.k_iter < plan.layout.trips(),
        qa.ks == g.wgmma_k[qa.cwg] as int && qb.ks == qa.ks && qa.ks < plan.layout.k_steps as int,
        ({
            let wg = 1 + qa.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa.ks);
            let leader = 128 * wg;
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[leader + lt]).pc == d.spc)
            &&& spec_current_rd(pre.threads[leader], d.desc_a) == Ok(qa.word)
            &&& spec_current_rd(pre.threads[leader], d.desc_b) == Ok(qb.word)
            &&& (forall|line: int, kk: int| wgmma_desc::coordinate(64, line, kk)
                ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa, line, kk))
            &&& (forall|line: int, kk: int| wgmma_desc::coordinate(plan.layout.tile_n as int, line, kk)
                ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qb, line, kk))
        }),
    ensures ({
        let wg = 1 + qa.cwg;
        let d = wg_issue_desc(ctx, plan, wg, qa.ks);
        let steps = qa.k_iter * (plan.layout.k_steps as nat) + (qa.ks as nat);
        &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < plan.layout.tile_n as int
            ==> #[trigger] wg_cell_ready(d, pre, row, col))
        &&& (forall|pw: PendingWgmma, row: int, col: int|
            0 <= row < 64 && 0 <= col < plan.layout.tile_n as int && #[trigger] wg_cell_dot_ok(d, pre, pw, row, col) ==> {
                let (lt, ai) = wg::d_slot(row, col);
                let reg = plan.pcs.cons_acc_regs@[ai];
                wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1)
            })
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let wg = 1 + qa.cwg;
    let d = wg_issue_desc(ctx, plan, wg, qa.ks);
    let steps = qa.k_iter * (plan.layout.k_steps as nat) + (qa.ks as nat);
    assert forall|row: int, col: int| 0 <= row < 64 && 0 <= col < plan.layout.tile_n as int implies
        #[trigger] wg_cell_ready(d, pre, row, col)
        && (forall|pw: PendingWgmma| #[trigger] wg_cell_dot_ok(d, pre, pw, row, col) ==> {
            let (lt, ai) = wg::d_slot(row, col);
            let reg = plan.pcs.cons_acc_regs@[ai];
            wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1)
        }) by {
        assert forall|kk: int| 0 <= kk < 16 implies #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa, row, kk)
            && wg_wgmma_half_ok(ctx, plan, pre, qb, col, kk) by {
            assert(wgmma_desc::coordinate(64, row, kk) && wgmma_desc::coordinate(plan.layout.tile_n as int, col, kk));
        }
        lemma_cons_wgmma_one_cell_ok(ctx, plan, pre, g, (qa, qb), (row, col));
    }
    assert forall|pw: PendingWgmma, row: int, col: int|
        0 <= row < 64 && 0 <= col < plan.layout.tile_n as int && #[trigger] wg_cell_dot_ok(d, pre, pw, row, col) implies {
        let (lt, ai) = wg::d_slot(row, col);
        let reg = plan.pcs.cons_acc_regs@[ai];
        wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1)
    } by {
        assert(wg_cell_ready(d, pre, row, col));
    }
}

/// Isolated `lemma_wg_issue_pack` precondition projection (each opaque revealed separately!).
pub proof fn lemma_cons_wgmma_issue_pack_pre(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(), (g.wgmma_k[wg - 1] as int) < plan.layout.k_steps as int,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int],
    ensures ({
        let lay = plan.layout;
        let pcs = plan.pcs;
        let ks = g.wgmma_k[wg - 1] as int;
        let spc = pcs.cons_wgmma_pcs@[ks];
        let leader = 128 * wg;
        let d = wg_issue_desc(ctx, plan, wg, ks);
        &&& cta_state_shapes(pre, ctx.n_threads()) && wg_issue_inst_matches(d)
        &&& ctx.l.target_arch.spec_supports_wgmma() && spec_wgmma_bf16_width(lay.tile_n as int)
        &&& pcs.cons_acc_regs@.len() == (lay.tile_n as int) / 2
        &&& spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), pre.wg_reg_cap, wg as nat, lay.tile_n as int)
        &&& pre.wgmma_seen_fence[wg] && pre.wgmma_unfenced_f[wg] == Set::<u32>::empty()
        &&& (forall|i: int, j: int| 0 <= i < j < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id != (#[trigger] pcs.cons_acc_regs@[j]).id)
        &&& (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc && pre.wg_branch_history[t] == pre.wg_branch_history[leader])
        &&& (forall|t: int, i: int| leader <= t < leader + 128 && 0 <= i < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id < (#[trigger] pre.threads[t]).f.len())
        &&& (forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg as nat ==> pre.pending_wgmmas[pi].n_dim == lay.tile_n)
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg = wg - 1;
    let ks = g.wgmma_k[cwg] as int;
    let spc = pcs.cons_wgmma_pcs@[ks];
    let leader = 128 * wg;
    let d = wg_issue_desc(ctx, plan, wg, ks);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(wg_issue_inst_matches(d) && spec_wgmma_bf16_width(lay.tile_n as int)
        && (forall|i: int, j: int| 0 <= i < j < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id != (#[trigger] pcs.cons_acc_regs@[j]).id)
        && (forall|i: int| 0 <= i < pcs.cons_acc_regs@.len() ==> (#[trigger] pcs.cons_acc_regs@[i]).id < ctx.p.reg_f_count)) by {
        reveal(wg_plan_valid); reveal(wg_layout_valid); reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[ks];
    }
    assert(cta_state_shapes(pre, ctx.n_threads())
        && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).f.len() == ctx.p.reg_f_count as nat)) by {
        reveal(wg_prologue_inv);
    }
    assert(pre.threads[leader].pc == spc) by { assert(pre.threads[leader + 0].pc == spc); }
    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
    assert(g.wg_reg_done[wg] && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
        && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_cons_inv);
        assert(128 + 128 * cwg == leader);
        let _ = pre.threads[128 + 128 * cwg];
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            let lt = t - leader;
            assert(pre.threads[leader + lt] == pre.threads[t] && 128 + (128 * cwg + lt) == t);
            assert(g.cons_iter[128 * cwg + lt] == g.cons_iter[128 * cwg]);
            reveal(expected_branch_hist);
        }
    }
    assert(spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), pre.wg_reg_cap, wg as nat, lay.tile_n as int)) by {
        reveal(wg_reg_inv);
        let _ = pre.wg_reg_cap[wg as nat];
    }
    assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg as nat
        implies pre.pending_wgmmas[pi].n_dim == lay.tile_n by {
        assert((|p: PendingWgmma| p.warpgroup == wg as nat) =~= wg_is_wg(wg as nat));
        lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg as nat), pi);
    }
}

/// Isolated `pw.smem_rows` slot-bounds projection (ZERO `wg::d_coord` / `wg_acc_word_ok` in scope).
pub proof fn lemma_cons_wgmma_issue_smem_rows(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    pw: PendingWgmma,
    qa: WgTileQuery,
    qb: WgTileQuery,
)
    requires
        0 <= qa.cwg < plan.layout.cons_wgs as int && qb.cwg == qa.cwg,
        !qa.is_b && qb.is_b && qa.k_iter == qb.k_iter && qa.ks == qb.ks,
        forall|r: int| #[trigger] pw.smem_rows.contains(r) ==>
            (exists|row: int, kk: int| wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), qa.word, 64, row, kk) == Some(r))
            || (exists|col: int, kk: int| wgmma_desc::coordinate(plan.layout.tile_n as int, col, kk) && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), qb.word, plan.layout.tile_n as int, col, kk) == Some(r)),
        forall|line: int, kk: int| wgmma_desc::coordinate(64, line, kk)
            ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qa, line, kk),
        forall|line: int, kk: int| wgmma_desc::coordinate(plan.layout.tile_n as int, line, kk)
            ==> #[trigger] wg_wgmma_half_ok(ctx, plan, pre, qb, line, kk),
    ensures ({
        let lay = plan.layout;
        let si = qa.slot(plan);
        let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
        let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
        forall|r: int| #[trigger] pw.smem_rows.contains(r)
            ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (lay.b_bytes as int))
    }),
{
    let lay = plan.layout;
    let si = qa.slot(plan);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies
        (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)) by {
        if exists|row: int, kk: int| wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), qa.word, 64, row, kk) == Some(r) {
            let (row, kk) = choose|row: int, kk: int| wgmma_desc::coordinate(64, row, kk) && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), qa.word, 64, row, kk) == Some(r);
            assert(wg_wgmma_half_ok(ctx, plan, pre, qa, row, kk));
            reveal(wg_wgmma_half_ok);
        } else {
            let (col, kk) = choose|col: int, kk: int| wgmma_desc::coordinate(lay.tile_n as int, col, kk) && #[trigger] general_wgmma_row(&ctx.l, ctx.place(), qb.word, lay.tile_n as int, col, kk) == Some(r);
            assert(wg_wgmma_half_ok(ctx, plan, pre, qb, col, kk));
            reveal(wg_wgmma_half_ok);
        }
    }
}

/// Isolated post-issue `pw` accumulator-word projection (`wg_acc_word_ok` + `pending_wgmmas_words_bounded`).
pub proof fn lemma_cons_wgmma_issue_pw_props(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    qa: WgTileQuery,
)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        pending_wgmmas_words_bounded(pre.pending_wgmmas),
        0 <= qa.cwg < plan.layout.cons_wgs as int && !qa.is_b && 0 <= qa.ks < plan.layout.k_steps as int,
        post.pending_wgmmas.len() > 0 && post.pending_wgmmas == pre.pending_wgmmas.push(post.pending_wgmmas.last()),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let wg = 1 + qa.cwg;
            let d = wg_issue_desc(ctx, plan, wg, qa.ks);
            let pw = post.pending_wgmmas.last();
            let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
            &&& pw.result_words.len() == 128 && pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == pw.d_reg_ids)
            &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < lay.tile_n as int
                ==> #[trigger] wg_cell_dot_ok(d, pre, pw, row, col))
            &&& (forall|row: int, col: int| 0 <= row < 64 && 0 <= col < lay.tile_n as int
                && #[trigger] wg_cell_dot_ok(d, pre, pw, row, col) ==> {
                    let (lt, ai) = wg::d_slot(row, col);
                    let reg = pcs.cons_acc_regs@[ai];
                    wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, ai, pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id], steps + 1)
                })
        }),
    ensures ({
        let lay = plan.layout;
        let pcs = plan.pcs;
        let pw = post.pending_wgmmas.last();
        let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
        &&& pending_wgmmas_words_bounded(post.pending_wgmmas)
        &&& (forall|lt: int, a: int|
            #![trigger wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1)]
            0 <= lt < 128 && 0 <= a < lay.num_acc() ==>
            wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1))
    }),
{
    hide(wg_acc_word_ok);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let wg = 1 + qa.cwg;
    let d = wg_issue_desc(ctx, plan, wg, qa.ks);
    let pw = post.pending_wgmmas.last();
    let steps = qa.k_iter * (lay.k_steps as nat) + (qa.ks as nat);
    assert(spec_wgmma_bf16_width(lay.tile_n as int)) by { reveal(wg_plan_valid); reveal(wg_layout_valid); }
    assert forall|lt: int, a: int|
        #![trigger wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1)]
        #![trigger pw.result_words[lt][pcs.cons_acc_regs@[a].id]]
        0 <= lt < 128 && 0 <= a < lay.num_acc() implies
        wg_acc_word_ok(ctx, plan, 128 * qa.cwg + lt, a, pw.result_words[lt][pcs.cons_acc_regs@[a].id], pw.result_ideals[lt][pcs.cons_acc_regs@[a].id], steps + 1)
        && 0 <= pw.result_words[lt][pcs.cons_acc_regs@[a].id] < 4294967296 by {
        let (row, col) = wg::d_coord(lt, a);
        lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (0, lt, a), (0, lt, a));
        lemma_d_slot_bounds(row, col, lay.tile_n);
        let (lt2, a2) = wg::d_slot(row, col);
        lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (0, lt, a), (0, lt2, a2));
        assert(0 <= row < 64 && 0 <= col < lay.tile_n as int && wg::d_slot(row, col) == (lt, a));
        assert(wg_cell_dot_ok(d, pre, pw, row, col));
        assert(0 <= pw.result_words[lt][pcs.cons_acc_regs@[a].id] < 4294967296) by { reveal(wg_cell_dot_ok); }
    }
    assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
        assert forall|i: int, lt: int, id: u32|
            #![trigger post.pending_wgmmas[i].result_words[lt][id]]
            #![trigger post.pending_wgmmas[i].result_words[lt].dom().contains(id)]
            0 <= i < post.pending_wgmmas.len() && 0 <= lt < post.pending_wgmmas[i].result_words.len()
            && post.pending_wgmmas[i].result_words[lt].dom().contains(id)
            implies 0 <= post.pending_wgmmas[i].result_words[lt][id] < 4294967296 by {
            if i < pre.pending_wgmmas.len() {
                assert(post.pending_wgmmas[i] == pre.pending_wgmmas[i] && pre.pending_wgmmas[i].result_words[lt].dom().contains(id));
            } else {
                assert(post.pending_wgmmas[i] == pw && pw.d_reg_ids.contains(id));
                lemma_regf32_seq_set_index(pcs.cons_acc_regs@, id);
                let a = choose|a: int| 0 <= a < pcs.cons_acc_regs@.len() && (#[trigger] pcs.cons_acc_regs@[a]).id == id;
                assert(pw.result_words[lt][pcs.cons_acc_regs@[a].id] == pw.result_words[lt][id]);
            }
        }
    }
}

} // verus!
