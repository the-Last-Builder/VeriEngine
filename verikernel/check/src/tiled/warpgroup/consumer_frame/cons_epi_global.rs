//! Consumer `GlobalStore` epilogue (`cons_exit_label_pc < pc < done_label_pc`) step
//! preservation & existence for both pure ALU and `StGlobalF32`/`StGlobalF32AsBf16` (`<= 6` args/fn).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::lemma_cons_wg_pc_order;
use super::epi_geom::WgCvtCtx;
use super::epi_global_store::*;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::scalar::cvt_rn_bf16_f32;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::{buffer_shape, input_valid};
use verimath_model::opspec::tensor::{inside, offset, size};
use verimath_model::opspec::value::{abs, real_dy};
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: `WgSymU64::OutAddr` evaluates to `cell_address(..., out_buf, [row, col])` with alignment & 64-bit bounds.
proof fn lemma_wg_out_addr_eq(ctx: WgCtx, plan: WgPlan, ct: int, k: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= ct < plan.layout.cons_threads() && 0 <= k < plan.layout.num_acc(),
    ensures ({
        let lay = plan.layout;
        let t = 128 + ct;
        let env = wg_eval_env(ctx, plan, t, lay.trips());
        let (row, col) = wg_cell_coord(ctx, plan, ct, k);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
        let eb = lay.elem_bytes() as int;
        let sym_a = WgSymU64::OutAddr {
            row_off: (8 * ((k % 4) / 2)) as u32,
            col_off: (8 * (k / 4) + (k % 2)) as u32,
            elem_bytes: lay.elem_bytes(),
        };
        &&& 0 <= row < (lay.m_val as int) && 0 <= col < (lay.n_val as int)
        &&& sym_a.eval(env) == Some(ga)
        &&& eb == element::width(lay.out_dtype) as int
        &&& 0 <= ga && ga + eb <= 18446744073709551616 && ga % eb == 0
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 128 + ct, plan.layout.trips());
    let lay = plan.layout;
    let t = 128 + ct;
    let cwg = ct / 128;
    let lt = ct % 128;
    let env = wg_eval_env(ctx, plan, t, lay.trips());
    let (row, col) = wg_cell_coord(ctx, plan, ct, k);
    let (dr, dc) = wg::d_coord(lt, k);
    lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (cwg, lt, k), (cwg, lt, k));
    assert(0 <= dr < 64 && 0 <= dc < (lay.tile_n as int));
    assert(env.cons_wg() == cwg && env.wg_warp() == lt / 32 && env.lane() == lt % 32) by {
        lemma_fundamental_div_mod(ct, 128);
        lemma_fundamental_div_mod(t, 128);
        lemma_fundamental_div_mod(t, 32);
        lemma_fundamental_div_mod(lt, 32);
        assert(t / 128 == 1 + cwg && t % 128 == lt && lt / 32 == (t % 128) / 32 && t % 32 == lt % 32);
    }
    let ro = 8 * ((k % 4) / 2);
    let co = 8 * (k / 4) + (k % 2);
    assert(row == env.wg_m_base() + env.wg_warp() * 16 + (env.lane() / 4) + ro
        && col == env.n_base() + 2 * (env.lane() % 4) + co) by {
        assert(dr == 16 * (lt / 32) + ((lt % 32) / 4) + ro && dc == 8 * (k / 4) + 2 * ((lt % 32) % 4) + (k % 2));
        assert(env.wg_m_base() == (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + cwg * 64);
        assert(env.n_base() == (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int));
    }
    assert(0 <= row < (lay.m_val as int) && 0 <= col < (lay.n_val as int)) by {
        reveal(WgEvalEnv::valid); reveal(wg_plan_valid); reveal(wg_layout_valid);
        let cy = ctx.ctx0().coords.cta_y as int;
        let cx = ctx.ctx0().coords.cta_x as int;
        assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int)
            && (cx + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int)) by (nonlinear_arith);
    }
    let sh = seq![lay.m_val as int, lay.n_val as int];
    let pos = seq![row, col];
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= sh
        && buffer_dtype_at(&ctx.s, lay.out_buf as int) == lay.out_dtype
        && (lay.out_dtype is F32 || lay.out_dtype is Bf16)
        && lay.out_param_id == lay.out_buf
        && (lay.out_buf as int) < ctx.s.domain.buffers@.len()
        && buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.ctx0(), lay.out_buf)) by {
        reveal(WgCtx::wf); reveal(wg_plan_valid); reveal(wg_prelude_valid);
        reveal(wg_layout_valid); reveal(binding); reveal(ContractionSpec::valid);
        assert(eval_dims(plan.cs.batch_dims@, &ctx.inp) =~= Seq::<int>::empty());
    }
    let eb = lay.elem_bytes() as int;
    assert(offset(sh, pos) == row * (lay.n_val as int) + col && size(sh) == (lay.m_val as nat) * (lay.n_val as nat)) by {
        reveal_with_fuel(offset, 3);
        reveal_with_fuel(size, 3);
        assert(sh.skip(1) =~= seq![lay.n_val as int] && sh.skip(1).skip(1) =~= Seq::<int>::empty());
        assert(pos.skip(1) =~= seq![col] && pos.skip(1).skip(1) =~= Seq::<int>::empty());
        assert((row * (lay.n_val as int) + col) * 1 == row * (lay.n_val as int) + col);
    }
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, pos);
    let base = ctx.ctx0().params_u64[lay.out_buf] as int;
    assert(0 <= row * (lay.n_val as int) + col && row * (lay.n_val as int) + col + 1 <= (lay.m_val as int) * (lay.n_val as int)) by (nonlinear_arith)
        requires 0 <= row < (lay.m_val as int), 0 <= col < (lay.n_val as int);
    assert(base % eb == 0 && 0 <= ga && ga + eb <= 18446744073709551616) by {
        assert(ga == base + (row * (lay.n_val as int) + col) * eb);
        assert(buffer_end(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf) == base + ((lay.m_val as int) * (lay.n_val as int)) * eb);
        assert(ga + eb <= base + ((lay.m_val as int) * (lay.n_val as int)) * eb) by (nonlinear_arith)
            requires ga == base + (row * (lay.n_val as int) + col) * eb,
                row * (lay.n_val as int) + col + 1 <= (lay.m_val as int) * (lay.n_val as int), eb > 0;
    }
    lemma_fundamental_div_mod(base, eb);
    assert(ga == (base / eb + (row * (lay.n_val as int) + col)) * eb) by (nonlinear_arith)
        requires ga == base + (row * (lay.n_val as int) + col) * eb, base == eb * (base / eb);
    lemma_mod_multiples_basic(base / eb + (row * (lay.n_val as int) + col), eb);
}

/// Extract `WgGlobalStoreArgs` and output-accuracy proof at `GlobalStore` site `k`.
proof fn lemma_cons_epi_global_store_args(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
    k: int,
) -> (a: WgGlobalStoreArgs)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::GlobalStore { stores }
            && 0 <= k < stores@.len() && pre.threads[t].pc == stores@[k].pc as nat,
    ensures ({
        let lay = plan.layout;
        let ct = t - 128;
        let (row, col) = wg_cell_coord(ctx, plan, ct, k);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
        let exact_r = contraction_exact_real(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
        let exact_c = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
        &&& cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre) && pre.pending_stores.len() == 0
        &&& g.epi.stores_done[ct] == k as nat && pre.events[t].len() == k as nat
        &&& a.t == t && a.out_dtype == lay.out_dtype && a.ga == ga && a.ideal_c == exact_c
        &&& (a.out_dtype is F32 || a.out_dtype is Bf16) && ctx.members[t].target_arch == ctx.l.target_arch
        &&& spec_current_rd(pre.threads[t], a.addr_rd) == Ok(a.ga)
        &&& spec_current_f(pre.threads[t], a.val_f) == Ok(a.f_bits)
        &&& 0 <= a.f_bits < 4294967296 && Storage::F32.finite(a.f_bits)
        &&& pre.ideal_regs[t].get(a.val_f.id) == Some(a.ideal_c)
        &&& ideal_reg(pre.threads[t], IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal }, a.val_f) == Some(a.ideal_c)
        &&& 0 <= a.ga && a.ga + (element::width(a.out_dtype) as int) <= 18446744073709551616
        &&& a.ga % (element::width(a.out_dtype) as int) == 0
        &&& wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pre.threads[t].pc as int]->Inst_inst)
        &&& match a.out_dtype {
            Storage::F32 => ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { addr_rd: a.addr_rd, val_f: a.val_f },
            }) && abs(Storage::F32.decode(a.f_bits) - exact_r) <= real_dy(plan.err.total_err),
            Storage::Bf16 => match ctx.lines()[pre.threads[t].pc as int] {
                FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h } } =>
                    addr_rd == a.addr_rd && val_f == a.val_f && (tmp_h.id as int) < pre.threads[t].h.len()
                    && (exists|b16: int| #[trigger] cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(b16))
                    && (forall|b16: int| #[trigger] cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(b16)
                        ==> Storage::Bf16.finite(b16) && abs(Storage::Bf16.decode(b16) - exact_r) <= real_dy(plan.err.total_err)),
                _ => false,
            },
            _ => false,
        }
    }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    let stores = match plan.epilogue { WgEpiloguePlan::GlobalStore { stores } => stores@, _ => Seq::empty() };
    let st_site = stores[k];
    lemma_wg_out_addr_eq(ctx, plan, ct, k);
    let (row, col) = wg_cell_coord(ctx, plan, ct, k);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
    let exact_c = contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), row, col, lay.k_val as nat);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && pre.threads[t].f.len() == ctx.p.reg_f_count as nat && pre.threads[t].h.len() == ctx.p.reg_h_count as nat
        && ctx.members[t].target_arch == ctx.l.target_arch) by {
        reveal(WgCtx::wf); reveal(wg_prologue_inv); let _ = pre.threads[t];
    }
    assert(stores.len() == lay.num_acc() && st_site.val_f == pcs.cons_acc_regs@[k]
        && (st_site.val_f.id as int) < ctx.p.reg_f_count as int
        && (st_site.addr_rd.id as int) < plan.sym_at@[st_site.pc as int].rd.len()
        && plan.sym_at@[st_site.pc as int].rd[st_site.addr_rd.id as int] == WgSymU64::OutAddr {
            row_off: (8 * ((k % 4) / 2)) as u32, col_off: (8 * (k / 4) + (k % 2)) as u32, elem_bytes: lay.elem_bytes(),
        }
        && match ctx.lines()[st_site.pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } } => lay.out_dtype is F32 && addr_rd == st_site.addr_rd && val_f == st_site.val_f,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h } } => lay.out_dtype is Bf16 && addr_rd == st_site.addr_rd && val_f == st_site.val_f && (tmp_h.id as int) < ctx.p.reg_h_count as int,
            _ => false,
        }) by {
        reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_cons_epi_valid); reveal(WgCtx::wf);
        let _ = stores[k];
        assert(program_valid(&ctx.p, &ctx.l));
    }
    assert(pre.pending_stores.len() == 0 && g.epi.stores_done[ct] == k as nat && pre.events[t].len() == k as nat) by {
        reveal(wg_epi_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        let sd = g.epi.stores_done[ct];
        assert(128 + ct == t);
        let _ = stores[k];
        if k > 0 { let _ = stores[k - 1]; assert(stores[k - 1].pc < st_site.pc); }
        assert(k >= sd as int && (k > 0 ==> k - 1 < sd as int));
    }
    let f_bits = g.acc_words[ct][k];
    assert(spec_current_rd(pre.threads[t], st_site.addr_rd) == Ok(ga)
        && spec_current_f(pre.threads[t], st_site.val_f) == Ok(f_bits)
        && 0 <= f_bits < 4294967296
        && pre.ideal_regs[t].get(st_site.val_f.id) == Some(exact_c)
        && ideal_reg(pre.threads[t], IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal }, st_site.val_f) == Some(exact_c)
        && wg_acc_word_ok(ctx, plan, ct, k, f_bits, exact_c, lay.trips() * (lay.k_steps as nat))
        && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
        assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
        let _ = pre.threads[128 + ct];
        let _ = g.wgmma_k[cwg];
        let _ = pcs.cons_acc_regs@[k];
        if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc {
            assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
        }
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        super::wgmma_queue::lemma_wg_latest_pending(pre.pending_wgmmas, wg as int, st_site.val_f.id);
        reveal(super::wgmma_queue::wg_pending_of);
        assert(spec_state_well_formed(pre.threads[t]));
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16nat * (lay.trips() * (lay.k_steps as nat)) == lay.k_val as nat) by (nonlinear_arith)
            requires lay.tile_k == 16 * lay.k_steps, lay.k_val == lay.tile_k * lay.trips();
        reveal(wg_acc_word_ok);
        assert(pre.ideal_regs[t].dom().contains(st_site.val_f.id));
    }
    lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[st_site.pc as int]->Inst_inst)) by {
        assert((t / 128) as nat == wg);
    }
    assert(plan.cs.valid(&ctx.s) && input_valid(&ctx.s, &ctx.inp)
        && plan.cs.batch_dims@.len() == 0 && plan.cs.epilogue is Identity
        && plan.cs.out_dtype == lay.out_dtype && plan.cs.lhs_buf == lay.lhs_buf
        && plan.cs.rhs_buf == lay.rhs_buf && plan.cs.out_buf == lay.out_buf
        && plan.cs.m_dim == DimSource::Const(lay.m_val) && plan.cs.n_dim == DimSource::Const(lay.n_val)
        && plan.cs.k_dim == DimSource::Const(lay.k_val) && lay.trips() * (lay.k_steps as nat) <= plan.err.steps_max
        && plan.err.sound(ctx.l.target_arch, plan.cs.bound_lhs, plan.cs.bound_rhs, lay.out_dtype,
            plan.cs.k_dim.max_val(), plan.cs.abs_tol, false, verimath_model::CoreDy { m: 1, e: 0 })) by {
        reveal(WgCtx::wf); reveal(binding); reveal(wg_plan_valid); reveal(wg_prelude_valid); reveal(wg_layout_valid);
        reveal(crate::tiled::dot_error::DotLoopErrorPlan::sound);
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(16nat * (lay.trips() * (lay.k_steps as nat)) == lay.k_val as nat) by (nonlinear_arith)
            requires lay.tile_k == 16 * lay.k_steps, lay.k_val == lay.tile_k * lay.trips();
    }
    let out_a = WgOutAccArgs {
        arch: ctx.l.target_arch, cs: plan.cs, err: plan.err, row, col,
        k_full: lay.k_val as nat, steps: lay.trips() * (lay.k_steps as nat), f32_bits: f_bits,
    };
    lemma_wg_dot_output_ok(&ctx.s, &ctx.inp, out_a);
    WgGlobalStoreArgs { t, out_dtype: lay.out_dtype, addr_rd: st_site.addr_rd, val_f: st_site.val_f, ga, f_bits, ideal_c: exact_c }
}

/// Existence of `cta_step_single_thread` for any `GlobalStore` epilogue PC (`cons_exit_label_pc < pc < done_label_pc`).
pub proof fn lemma_cons_epi_global_exists(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(), plan.epilogue is GlobalStore,
        plan.pcs.cons_exit_label_pc < pre.threads[t].pc < plan.pcs.done_label_pc,
    ensures
        exists|post: CtaState| #[trigger]
            cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let stores = match plan.epilogue { WgEpiloguePlan::GlobalStore { stores } => stores@, _ => Seq::empty() };
    let pc = pre.threads[t].pc as int;
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    if exists|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc {
        let k = choose|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc;
        let a = lemma_cons_epi_global_store_args(ctx, plan, pre, g, t, k);
        let _ = lemma_wg_global_store_model(cc, pre, a);
    } else {
        let lay = plan.layout;
        let ct = t - 128;
        let cwg = ct / 128;
        let wg = (1 + cwg) as nat;
        lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
        lemma_wg_c_param_in_dom(ctx, plan, t);
        assert(wg_sym_file_wf(lay, 0, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(ctx.lines()[pc]->Inst_inst is MovF32)
            && wg_step_sym_inst(lay, 0, None, plan.sym_at@[pc], ctx.lines()[pc]->Inst_inst, plan.sym_at@[pc + 1])) by {
            reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        }
        assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t])
            && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
            reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(wg_cons_inv);
            assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
            let _ = pre.threads[128 + ct];
            let _ = g.wgmma_k[cwg];
            if plan.pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc
                && pre.threads[128 * (1 + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
                assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= plan.pcs.cons_wgmma_wait_pc);
            }
        }
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        let sc = WgSymStepCtx {
            s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(),
            contexts: ctx.members, env: wg_eval_env(ctx, plan, t, lay.trips()), c_param_id: None, t,
        };
        let _ = lemma_wg_pure_step_cta(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1]);
    }
}

/// Preservation of `wg_cta_inv` across any `GlobalStore` epilogue step (`cons_exit_label_pc < pc < done_label_pc`).
pub proof fn lemma_cons_epi_global_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 128 <= t < ctx.n_threads(), plan.epilogue is GlobalStore,
        plan.pcs.cons_exit_label_pc < pre.threads[t].pc < plan.pcs.done_label_pc,
        cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let stores = match plan.epilogue { WgEpiloguePlan::GlobalStore { stores } => stores@, _ => Seq::empty() };
    let cc = WgCvtCtx { s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(), members: ctx.members };
    if exists|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc {
        let k = choose|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc;
        let a = lemma_cons_epi_global_store_args(ctx, plan, pre, g, t, k);
        let (p_det, ev, stored_bits) = lemma_wg_global_store_model(cc, pre, a);
        assert(post == p_det);
        assert(plan.sym_at@[pc + 1] == plan.sym_at@[pc]) by {
            reveal(wg_plan_valid); reveal(wg_cons_epi_valid); let _ = stores[k];
        }
        let epi2 = EpiGhost {
            stores_done: g.epi.stores_done.update(ct, (k + 1) as nat),
            store_ev_idx: g.epi.store_ev_idx.update(ct, g.epi.store_ev_idx[ct].insert(k as nat, k)),
            ..g.epi
        };
        let g2 = WgGhost { epi: epi2, ..g };
        assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
            reveal(wg_cta_inv); reveal(wg_cons_inv); reveal(WgSymFile::matches_thread);
            assert(128 + ct == t);
            let _ = pre.threads[128 + ct];
            assert forall|cwg: int| 0 <= cwg < lay.cons_wgs as int
                && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_wait_pc implies
                #[trigger] post.wgmma_unfenced_f[1 + cwg] == pre.wgmma_unfenced_f[1 + cwg] by {
                if 1 + cwg == t / 128 {
                    assert(128 * (1 + cwg) + (ct % 128) == t && pre.threads[t].pc > pcs.cons_wgmma_wait_pc);
                    super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
                    if g.wgmma_k[cwg] < lay.k_steps as nat { let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]; }
                    assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
        }
        lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
        assert(wg_epi_inv(ctx, plan, post, g2)) by {
            reveal(wg_cta_inv); reveal(wg_epi_inv); reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
            let (row, col) = wg_cell_coord(ctx, plan, ct, k);
            assert(wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)) by {
                reveal_with_fuel(crate::tiled::cta_family::le_bytes_to_bits, 5);
                if lay.out_dtype is Bf16 {
                    assert(ev.bytes.len() == 2 && ev.bytes.skip(1) =~= seq![ev.bytes[1]] && ev.bytes.skip(1).skip(1) =~= Seq::<int>::empty());
                    assert(ev.bytes[0] + 256 * ev.bytes[1] == stored_bits);
                } else {
                    assert(ev.bytes.len() == 4 && ev.bytes.skip(1) =~= seq![ev.bytes[1], ev.bytes[2], ev.bytes[3]]
                        && ev.bytes.skip(1).skip(1) =~= seq![ev.bytes[2], ev.bytes[3]]
                        && ev.bytes.skip(1).skip(1).skip(1) =~= seq![ev.bytes[3]]
                        && ev.bytes.skip(1).skip(1).skip(1).skip(1) =~= Seq::<int>::empty());
                    assert(ev.bytes[0] + 256 * ev.bytes[1] + 65536 * ev.bytes[2] + 16777216 * ev.bytes[3] == stored_bits) by (nonlinear_arith)
                        requires stored_bits == ev.bytes[0] + 256 * (ev.bytes[1] + 256 * (ev.bytes[2] + 256 * ev.bytes[3]));
                }
            }
            assert forall|a2: int| #[trigger] post.global_ideal.dom().contains(a2) implies exists|ct2: int, k2: nat|
                #![trigger wg_cell_coord(ctx, plan, ct2, k2 as int)]
                0 <= ct2 < lay.cons_threads() && k2 < g2.epi.stores_done[ct2] && a2 == cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf,
                    seq![wg_cell_coord(ctx, plan, ct2, k2 as int).0, wg_cell_coord(ctx, plan, ct2, k2 as int).1]) by {
                if a2 == a.ga {
                    let _ = wg_cell_coord(ctx, plan, ct, k);
                    assert(0 <= ct < lay.cons_threads() && (k as nat) < g2.epi.stores_done[ct]);
                } else {
                    assert(pre.global_ideal.dom().contains(a2));
                    let (ct2, k2) = choose|ct2: int, k2: nat| #![trigger wg_cell_coord(ctx, plan, ct2, k2 as int)]
                        0 <= ct2 < lay.cons_threads() && k2 < g.epi.stores_done[ct2] && a2 == cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf,
                            seq![wg_cell_coord(ctx, plan, ct2, k2 as int).0, wg_cell_coord(ctx, plan, ct2, k2 as int).1]);
                    assert(k2 < g2.epi.stores_done[ct2]);
                }
            }
            assert forall|ct2: int| 0 <= ct2 < lay.cons_threads() implies {
                let t2 = 128 + ct2;
                let sd = #[trigger] g2.epi.stores_done[ct2];
                &&& sd <= lay.num_acc() && post.events[t2].len() == sd
                &&& (forall|j: int| 0 <= j < stores.len() ==> (j < sd <==> post.threads[t2].pc > (#[trigger] stores[j]).pc))
                &&& (forall|j: nat| j < sd ==> {
                    let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                    let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
                    &&& #[trigger] g2.epi.store_ev_idx[ct2].dom().contains(j)
                    &&& g2.epi.store_ev_idx[ct2][j] == j as int
                    &&& post.events[t2][j as int].is_write && post.events[t2][j as int].addr == addr2
                    &&& post.events[t2][j as int].width == lay.elem_bytes() as nat
                    &&& wg_out_bytes_ok(ctx, plan, r2, c2, post.events[t2][j as int].bytes)
                    &&& post.global_ideal.get(addr2) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), r2, c2, lay.k_val as nat))
                })
            } by {
                let t2 = 128 + ct2;
                let sd = g2.epi.stores_done[ct2];
                if ct2 == ct {
                    assert forall|j: int| 0 <= j < stores.len() implies (j < sd <==> post.threads[t2].pc > (#[trigger] stores[j]).pc) by {
                        if j < k { assert(stores[j].pc < stores[k].pc) by { lemma_stores_strict(stores, j, k); } }
                        else if j > k { assert(stores[k].pc < stores[j].pc) by { lemma_stores_strict(stores, k, j); } }
                    }
                }
                assert forall|j: nat| j < sd implies {
                    let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                    let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
                    &&& #[trigger] g2.epi.store_ev_idx[ct2].dom().contains(j)
                    &&& g2.epi.store_ev_idx[ct2][j] == j as int
                    &&& post.events[t2][j as int].is_write && post.events[t2][j as int].addr == addr2
                    &&& post.events[t2][j as int].width == lay.elem_bytes() as nat
                    &&& wg_out_bytes_ok(ctx, plan, r2, c2, post.events[t2][j as int].bytes)
                    &&& post.global_ideal.get(addr2) == Some(contraction_exact_cut(&ctx.inp, lay.lhs_buf as int, lay.rhs_buf as int, Seq::empty(), r2, c2, lay.k_val as nat))
                } by {
                    if ct2 == ct && j == k as nat {
                        assert(post.events[t][k] == ev);
                    } else {
                        let (r2, c2) = wg_cell_coord(ctx, plan, ct2, j as int);
                        let addr2 = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![r2, c2]);
                        assert(g.epi.store_ev_idx[ct2].dom().contains(j) && post.events[t2][j as int] == pre.events[t2][j as int]);
                        if addr2 == a.ga {
                            lemma_wg_d_coord_injective(lay.cons_wgs as int, lay.tile_n as int, (ct / 128, ct % 128, k), (ct2 / 128, ct2 % 128, j as int));
                            assert(r2 == row && c2 == col);
                        }
                    }
                }
            }
        }
        reveal(wg_cta_inv);
        g2
    } else {
        lemma_wg_plan_env_valid(ctx, plan, t, lay.trips());
        assert(wg_sym_file_wf(lay, 0, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(ctx.lines()[pc]->Inst_inst is MovF32)
            && wg_step_sym_inst(lay, 0, None, plan.sym_at@[pc], ctx.lines()[pc]->Inst_inst, plan.sym_at@[pc + 1])) by {
            reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        }
        assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            && plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, lay.trips()), pre.threads[t])
            && wgmma_reg_hazard_free(pre.pending_wgmmas, t, ctx.lines()[pc]->Inst_inst)) by {
            reveal(wg_cta_inv); reveal(wg_prologue_inv); reveal(wg_cons_inv); reveal(cta_step_single_thread);
            assert(128 + ct == t); let _ = pre.threads[128 + ct];
        }
        let sc = WgSymStepCtx {
            s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(), lines: ctx.lines(),
            contexts: ctx.members, env: wg_eval_env(ctx, plan, t, lay.trips()), c_param_id: None, t,
        };
        lemma_wg_pure_step_uniq(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1], post);
        assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g)) by {
            reveal(wg_cta_inv); reveal(wg_cons_inv);
            assert(128 + ct == t && post.threads[t].pc == (pc + 1) as nat && post.threads[t].f == pre.threads[t].f);
        }
        lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g);
        assert(wg_epi_inv(ctx, plan, post, g)) by {
            reveal(wg_cta_inv); reveal(wg_epi_inv);
            assert forall|j: int| 0 <= j < stores.len() implies
                (post.threads[t].pc > (#[trigger] stores[j]).pc <==> pre.threads[t].pc > stores[j].pc) by {
                assert(stores[j].pc as int != pc);
            }
        }
        reveal(wg_cta_inv);
        g
    }
}

/// Strictly increasing store PCs (`stores[i].pc < stores[j].pc` for `i < j`).
proof fn lemma_stores_strict(stores: Seq<super::super::WgStoreSite>, i: int, j: int)
    requires
        0 <= i < j < stores.len(),
        forall|k: int| 0 < k < stores.len() ==> stores[k - 1].pc < (#[trigger] stores[k]).pc,
    ensures
        stores[i].pc < stores[j].pc,
    decreases j - i,
{
    if i + 1 < j {
        lemma_stores_strict(stores, i, j - 1);
        let _ = stores[j];
    } else {
        let _ = stores[j];
    }
}

} // verus!
