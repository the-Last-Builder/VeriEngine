//! Scalar output store transition and existence.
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
use super::cons_wgmma_sync::*;
use super::epi_geom::WgCvtCtx;
use super::epi_global_store::*;
use super::epi_output_ok::*;
use super::pure_step_uniq::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::global_address::*;
pub use super::global_frame::*;

verus! {

#[verifier::rlimit(40)]
proof fn lemma_cons_epi_global_store_args(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
    k: int,
) -> (a: WgGlobalStoreArgs)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue matches WgEpiloguePlan::GlobalStore { stores } && 0 <= k < stores@.len()
            && pre.threads[t].pc == stores@[k].pc as nat,
    ensures
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let (row, col) = wg_cell_coord(ctx, plan, ct, k);
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
            let exact_r = contraction_exact_real(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            let exact_c = contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            &&& cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
                && pre.pending_stores.len() == 0
            &&& g.epi.stores_done[ct] == k as nat && pre.events[t].len() == k as nat
            &&& a.t == t && a.out_dtype == lay.out_dtype && a.ga == ga && a.ideal_c == exact_c
            &&& (a.out_dtype is F32 || a.out_dtype is Bf16) && ctx.members[t].target_arch
                == ctx.l.target_arch
            &&& spec_current_rd(pre.threads[t], a.addr_rd) == Ok(a.ga)
            &&& spec_current_f(pre.threads[t], a.val_f) == Ok(a.f_bits)
            &&& 0 <= a.f_bits < 4294967296 && Storage::F32.finite(a.f_bits)
            &&& pre.ideal_regs[t].get(a.val_f.id) == Some(a.ideal_c)
            &&& ideal_reg(
                pre.threads[t],
                IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
                a.val_f,
            ) == Some(a.ideal_c)
            &&& 0 <= a.ga && a.ga + (element::width(a.out_dtype) as int) <= 18446744073709551616
            &&& a.ga % (element::width(a.out_dtype) as int) == 0
            &&& wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
            )
            &&& match a.out_dtype {
                Storage::F32 => ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32 { addr_rd: a.addr_rd, val_f: a.val_f },
                }) && abs(Storage::F32.decode(a.f_bits) - exact_r) <= real_dy(plan.err.total_err),
                Storage::Bf16 => match ctx.lines()[pre.threads[t].pc as int] {
                    FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
                    } => addr_rd == a.addr_rd && val_f == a.val_f && (tmp_h.id as int)
                        < pre.threads[t].h.len() && (exists|b16: int| #[trigger]
                        cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(b16)) && (forall|
                        b16: int,
                    | #[trigger]
                        cvt_rn_bf16_f32(ctx.l.target_arch, a.f_bits).allows(b16)
                            ==> Storage::Bf16.finite(b16) && abs(
                            Storage::Bf16.decode(b16) - exact_r,
                        ) <= real_dy(plan.err.total_err)),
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
    let stores = match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => stores@,
        _ => Seq::empty(),
    };
    let st_site = stores[k];
    assert(stores.len() == lay.num_acc()) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    lemma_wg_out_addr_eq(ctx, plan, ct, k);
    let (row, col) = wg_cell_coord(ctx, plan, ct, k);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
    let exact_c = contraction_exact_cut(
        &ctx.inp,
        lay.lhs_buf as int,
        lay.rhs_buf as int,
        Seq::empty(),
        row,
        col,
        lay.k_val as nat,
    );
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    lemma_member_target(ctx, t);
    lemma_complete_steps(ctx, plan);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && pre.threads[t].f.len() == ctx.p.reg_f_count as nat && pre.threads[t].h.len()
        == ctx.p.reg_h_count as nat && ctx.members[t].target_arch == ctx.l.target_arch) by {
        reveal(WgCtx::wf);
        reveal(wg_prologue_inv);
        let _ = pre.threads[t];
    }
    assert(st_site.pc < ctx.lines().len()) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    super::operands::lemma_scalar_bounds(ctx, st_site.pc as int);
    assert(stores.len() == lay.num_acc() && st_site.val_f == pcs.cons_acc_regs@[k] && (
    st_site.val_f.id as int) < ctx.p.reg_f_count as int && (st_site.addr_rd.id as int)
        < plan.sym_at@[st_site.pc as int].rd.len()
        && plan.sym_at@[st_site.pc as int].rd[st_site.addr_rd.id as int] == WgSymU64::OutAddr {
        row_off: (8 * ((k % 4) / 2)) as u32,
        col_off: (8 * (k / 4) + (k % 2)) as u32,
        elem_bytes: lay.elem_bytes(),
    } && match ctx.lines()[st_site.pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f },
        } => lay.out_dtype is F32 && addr_rd == st_site.addr_rd && val_f == st_site.val_f,
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h },
        } => lay.out_dtype is Bf16 && addr_rd == st_site.addr_rd && val_f == st_site.val_f && (
        tmp_h.id as int) < ctx.p.reg_h_count as int,
        _ => false,
    }) by {
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        reveal(wg_cons_epi_valid);
        reveal(WgCtx::wf);
        let _ = stores[k];
        assert(program_valid(&ctx.p, &ctx.l));
    }
    assert(pre.pending_stores.len() == 0 && g.epi.stores_done[ct] == k as nat && pre.events[t].len()
        == k as nat) by {
        reveal(wg_epi_inv);
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        reveal(wg_cons_epi_valid);
        let sd = g.epi.stores_done[ct];
        assert(128 + ct == t);
        let _ = stores[k];
        if k > 0 {
            let _ = stores[k - 1];
            assert(stores[k - 1].pc < st_site.pc);
        }
        assert(k >= sd as int && (k > 0 ==> k - 1 < sd as int));
    }
    let f_bits = g.acc_words[ct][k];
    assert(plan.pcs.cons_exit_label_pc < st_site.pc < plan.pcs.done_label_pc) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(spec_current_rd(pre.threads[t], st_site.addr_rd) == Ok(ga)) by {
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(pre.threads[128 + ct] == pre.threads[t]);
    }
    super::result::lemma_final_acc(ctx, plan, pre, g, t, k);
    super::result::lemma_output_bits(ctx, plan, pre, g, t, k);
    super::cons_epi_tma_sync::lemma_epi_no_pending_wgmma(
        ctx,
        plan,
        pre,
        g,
        t,
        ctx.lines()[st_site.pc as int]->Inst_inst,
    );
    WgGlobalStoreArgs {
        t,
        out_dtype: lay.out_dtype,
        addr_rd: st_site.addr_rd,
        val_f: st_site.val_f,
        ga,
        f_bits,
        ideal_c: exact_c,
    }
}

/// Existence of `cta_step_single_thread` for any `GlobalStore` epilogue PC (`cons_exit_label_pc < pc < done_label_pc`).
#[verifier::rlimit(40)]
pub proof fn lemma_cons_epi_global_exists(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue is GlobalStore,
        plan.pcs.cons_exit_label_pc < pre.threads[t].pc < plan.pcs.done_label_pc,
    ensures
        exists|post: CtaState| #[trigger]
            cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                t,
            ),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let stores = match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => stores@,
        _ => Seq::empty(),
    };
    let pc = pre.threads[t].pc as int;
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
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
        assert(wg_sym_file_wf(lay, 0, plan.sym_at@[pc]) && ctx.lines()[pc] is Inst && !(
        ctx.lines()[pc]->Inst_inst is MovF32) && wg_step_sym_inst(
            lay,
            0,
            None,
            plan.sym_at@[pc],
            ctx.lines()[pc]->Inst_inst,
            plan.sym_at@[pc + 1],
        )) by {
            reveal(wg_plan_valid);
            reveal(wg_pcs_valid);
            reveal(wg_cons_epi_valid);
        }
        assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            && plan.sym_at@[pc].matches_thread(
            wg_eval_env(ctx, plan, t, lay.trips()),
            pre.threads[t],
        ) && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
            reveal(wg_cta_inv);
            reveal(wg_prologue_inv);
            reveal(wg_cons_inv);
            assert(128 + ct == t && 128 * (1 + cwg) + (ct % 128) == t);
            let _ = pre.threads[128 + ct];
            let _ = g.wgmma_k[cwg];
            if plan.pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (
            1 + cwg)].pc <= plan.pcs.cons_wgmma_wait_pc {
                assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= plan.pcs.cons_wgmma_wait_pc);
            }
        }
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        let sc = WgSymStepCtx {
            s: ctx.s,
            l: ctx.l,
            inp: ctx.inp,
            place: ctx.place(),
            lines: ctx.lines(),
            contexts: ctx.members,
            env: wg_eval_env(ctx, plan, t, lay.trips()),
            c_param_id: None,
            t,
        };
        let _ = lemma_wg_pure_step_cta(sc, pre, plan.sym_at@[pc], plan.sym_at@[pc + 1]);
    }
}

#[verifier::rlimit(80)]
pub proof fn lemma_cons_epi_global_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        plan.epilogue is GlobalStore,
        plan.pcs.cons_exit_label_pc < pre.threads[t].pc < plan.pcs.done_label_pc,
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    hide(wg_out_bytes_ok);
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let stores = match plan.epilogue {
        WgEpiloguePlan::GlobalStore { stores } => stores@,
        _ => Seq::empty(),
    };
    let cc = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    if exists|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc {
        let k = choose|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).pc as int == pc;
        let a = lemma_cons_epi_global_store_args(ctx, plan, pre, g, t, k);
        let (p_det, ev, stored_bits) = lemma_wg_global_store_model(cc, pre, a);
        assert(post == p_det);
        assert(plan.sym_at@[pc + 1] == plan.sym_at@[pc]) by {
            reveal(wg_plan_valid);
            reveal(wg_pcs_valid);
            reveal(wg_cons_epi_valid);
            let _ = stores[k];
        }
        let epi2 = EpiGhost {
            stores_done: g.epi.stores_done.update(ct, (k + 1) as nat),
            store_ev_idx: g.epi.store_ev_idx.update(ct, g.epi.store_ev_idx[ct].insert(k as nat, k)),
            ..g.epi
        };
        let g2 = WgGhost { epi: epi2, ..g };
        assert(cons_epi_frame_ok(ctx, plan, pre, post, g, g2)) by {
            reveal(wg_cta_inv);
            reveal(wg_cons_inv);
            reveal(WgSymFile::matches_thread);
            assert(128 + ct == t);
            let _ = pre.threads[128 + ct];
            assert forall|cwg: int|
                0 <= cwg < lay.cons_wgs as int && pcs.cons_wgmma_fence_pc < pre.threads[128 * (1
                    + cwg)].pc <= pcs.cons_wgmma_wait_pc implies #[trigger] post.wgmma_unfenced_f[1
                + cwg] == pre.wgmma_unfenced_f[1 + cwg] by {
                if 1 + cwg == t / 128 {
                    assert(128 * (1 + cwg) + (ct % 128) == t && pre.threads[t].pc
                        > pcs.cons_wgmma_wait_pc);
                    super::cons_inv_intro::lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
                    if g.wgmma_k[cwg] < lay.k_steps as nat {
                        let _ = pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int];
                    }
                    assert(pre.threads[128 * (1 + cwg) + (ct % 128)].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
        }
        lemma_cons_epi_frame_base(ctx, plan, pre, post, g, g2);
        assert(wg_epi_inv(ctx, plan, post, g2)) by {
            reveal(wg_cta_inv);
            reveal(wg_epi_inv);
            assert(stores.len() == lay.num_acc() && (forall|i: int|
                0 < i < stores.len() ==> stores[i - 1].pc < (#[trigger] stores[i]).pc)) by {
                reveal(wg_plan_valid);
                reveal(wg_cons_epi_valid);
            }
            let (row, col) = wg_cell_coord(ctx, plan, ct, k);
            assert(wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)) by {
                reveal(wg_out_bytes_ok);
                reveal_with_fuel(crate::tiled::cta_family::le_bytes_to_bits, 5);
                if lay.out_dtype is Bf16 {
                    assert(ev.bytes.len() == 2 && ev.bytes.skip(1) =~= seq![ev.bytes[1]]
                        && ev.bytes.skip(1).skip(1) =~= Seq::<int>::empty());
                    assert(ev.bytes[0] + 256 * ev.bytes[1] == stored_bits);
                } else {
                    assert(ev.bytes.len() == 4 && ev.bytes.skip(1) =~= seq![
                        ev.bytes[1],
                        ev.bytes[2],
                        ev.bytes[3],
                    ] && ev.bytes.skip(1).skip(1) =~= seq![ev.bytes[2], ev.bytes[3]]
                        && ev.bytes.skip(1).skip(1).skip(1) =~= seq![ev.bytes[3]] && ev.bytes.skip(
                        1,
                    ).skip(1).skip(1).skip(1) =~= Seq::<int>::empty());
                    assert(ev.bytes[0] + 256 * ev.bytes[1] + 65536 * ev.bytes[2] + 16777216
                        * ev.bytes[3] == stored_bits) by (nonlinear_arith)
                        requires
                            stored_bits == ev.bytes[0] + 256 * (ev.bytes[1] + 256 * (ev.bytes[2]
                                + 256 * ev.bytes[3])),
                    ;
                }
            }
            assert(post.events[t][k] == ev);
            super::store_event::lemma_store_event(ctx, plan, pre, post, g, t);
        }
        reveal(wg_cta_inv);
        g2
    } else {
        lemma_global_alu(ctx, plan, pre, post, g, t);
        g
    }
}

/// Strictly increasing store PCs (`stores[i].pc < stores[j].pc` for `i < j`).
pub proof fn lemma_stores_strict(stores: Seq<super::super::WgStoreSite>, i: int, j: int)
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
