//! Top-level verified `PrefetchPlan` extractor (`extract_prefetch_plan`)
//! assembling layout, init, prologue, K-loop, compute body, epilogue, and
//! numerical error budget into a `pf_plan_valid` witness.
use super::prefetch_extract_ctrl::*;
use super::prefetch_extract_epi_scalar::*;
use super::prefetch_extract_epi_tma::*;
use super::prefetch_extract_finish::*;
use super::prefetch_extract_init::*;
use super::prefetch_extract_loop::*;
use super::prefetch_extract_loop_prod::*;
use super::prefetch_extract_prefix::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use crate::tiled::contraction::match_contraction_spec;
use crate::tiled::contraction_eval::ContractionSpec;
use crate::tiled::dot_error::{check_dot_error_plan, DotLoopErrorPlan};
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Executable scan proving `!has_setmaxnreg(lines@)`.
fn pf_check_no_setmaxnreg(lines: &Vec<FlatPtxLine>) -> (ok: bool)
    ensures
        ok ==> !has_setmaxnreg(lines@),
{
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            0 <= i <= lines@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } } => false,
                    _ => true,
                },
        decreases lines@.len() - i,
    {
        if matches!(lines[i], FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { .. } }) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(has_setmaxnreg_site);
    }
    true
}

/// Executable scan proving no `FlatPtxLine::Ret` occurs before `ret_pc`.
fn pf_check_no_early_ret(lines: &Vec<FlatPtxLine>, ret_pc: usize) -> (ok: bool)
    requires
        ret_pc < lines@.len(),
    ensures
        ok == (forall|k: int|
            0 <= k < ret_pc ==> match #[trigger] lines@[k] {
                FlatPtxLine::Ret => false,
                _ => true,
            }),
{
    let mut i: usize = 0;
    while i < ret_pc
        invariant
            0 <= i <= ret_pc < lines@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Ret => false,
                    _ => true,
                },
        decreases ret_pc - i,
    {
        if matches!(lines[i], FlatPtxLine::Ret) {
            return false;
        }
        i += 1;
    }
    true
}

/// Executable scan proving no `MovF32` occurs in `[lo, hi)`.
fn pf_check_no_mov_f32_range(lines: &Vec<FlatPtxLine>, lo: usize, hi: usize) -> (ok: bool)
    requires
        lo <= hi <= lines@.len(),
    ensures
        ok == (forall|k: int|
            lo <= k < hi ==> match #[trigger] lines@[k] {
                FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                _ => true,
            }),
{
    let mut i: usize = lo;
    while i < hi
        invariant
            lo <= i <= hi <= lines@.len(),
            forall|k: int|
                lo <= k < i ==> match #[trigger] lines@[k] {
                    FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                    _ => true,
                },
        decreases hi - i,
    {
        if matches!(lines[i], FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } }) {
            return false;
        }
        i += 1;
    }
    true
}

/// Extract epilogue (TMA or scalar), assemble `PrefetchPlan`, and close `pf_plan_valid`.
fn pf_extract_epi_and_pack(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
    cs: ContractionSpec,
    lay: PrefetchLayout,
    env: PfSymEnv,
    err: DotLoopErrorPlan,
    init_out: PfInitOut,
    pro_out: PfProOut,
    loop_out: PfLoopOut,
    mut sym_at: Vec<PfSymFile>,
    Ghost(sa_init): Ghost<Seq<PfSymFile>>,
    Ghost(sa_pro): Ghost<Seq<PfSymFile>>,
) -> (out: Option<PrefetchPlan>)
    requires
        lines@.len() <= usize::MAX,
        cs.valid(s),
        lay.valid(s, l, &cs),
        pf_env_matches_lay(env, lay),
        err.sound(
            l.target_arch,
            cs.bound_lhs,
            cs.bound_rhs,
            Storage::Bf16,
            lay.k_val as u64,
            cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        ),
        lay.epi_bar_region is Some ==> (l.target_arch is Sm90a && !has_setmaxnreg(lines@)),
        2 <= lay.stages <= 16,
        lay.is_tma_epi() ==> (1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576),
        init_out.init_br_pc < init_out.init_fence_pc < init_out.init_join_pc,
        init_out.barsync_pc == init_out.init_join_pc + 1,
        init_out.barsync_pc < pro_out.pro_br_pc < pro_out.pro_join_pc < pro_out.loop_hdr_pc,
        loop_out.loop_br_pc == pro_out.loop_hdr_pc + 2,
        pro_out.loop_hdr_pc < loop_out.loop_exit_pc,
        loop_out.loop_br_pc < loop_out.prod.outer_br_pc && loop_out.prod.inner_br_pc
            == loop_out.prod.outer_br_pc + 1,
        loop_out.prod.outer_join_pc < loop_out.wait_full_lbl_pc && loop_out.wait_full_pc
            == loop_out.wait_full_lbl_pc + 1,
        loop_out.wait_full_pc + 1 < loop_out.arrive_empty_pc < loop_out.loop_back_pc,
        loop_out.loop_exit_pc == loop_out.loop_back_pc + 1 && loop_out.loop_exit_pc < lines@.len(),
        sa_init.len() == init_out.barsync_pc + 1,
        sa_pro.len() == pro_out.loop_hdr_pc,
        sym_at@.len() == loop_out.loop_exit_pc,
        pf_sym_dims_ok(loop_out.cur_at_exit, p),
        forall|k: int| 0 <= k <= init_out.barsync_pc ==> pf_sym_dims_ok(#[trigger] sa_init[k], p),
        forall|i: int| 0 <= i < p.reg_r_count ==> sa_init[0].r@[i] == PfSymU32::Unknown,
        forall|i: int| 0 <= i < p.reg_rd_count ==> sa_init[0].rd@[i] == PfSymU64::Unknown,
        forall|i: int| 0 <= i < p.reg_p_count ==> sa_init[0].p@[i] == PfSymPred::Unknown,
        forall|i: int| 0 <= i < p.reg_f_count ==> sa_init[0].f@[i] == PfSymF32::Unknown,
        forall|k: int| 0 <= k <= init_out.barsync_pc ==> sa_pro[k] == sa_init[k],
        forall|k: int|
            init_out.barsync_pc < k < pro_out.loop_hdr_pc ==> pf_sym_dims_ok(
                #[trigger] sa_pro[k],
                p,
            ),
        forall|k: int| 0 <= k < pro_out.loop_hdr_pc ==> sym_at@[k] == sa_pro[k],
        forall|k: int|
            pro_out.loop_hdr_pc <= k < loop_out.loop_exit_pc ==> pf_sym_dims_ok(
                #[trigger] sym_at@[k],
                p,
            ),
        pf_init_pro_prefix_ok(l, lay, env, lines@, sa_init, sa_pro, init_out, pro_out),
        pf_loop_out_ok(l, lay, env, lines@, sym_at@, pro_out.loop_hdr_pc, loop_out),
        loop_out.acc_regs@.len() == lay.num_acc(),
        forall|i: int|
            0 <= i < loop_out.acc_regs@.len() ==> (loop_out.acc_regs@[i].id as int) < p.reg_f_count,
        forall|i: int, j: int|
            0 <= i < loop_out.acc_regs@.len() && 0 <= j < loop_out.acc_regs@.len() && i != j
                ==> loop_out.acc_regs@[i].id != loop_out.acc_regs@[j].id,
        pf_sym_loop_entry_ok(
            lay.stages,
            loop_out.acc_regs@,
            pro_out.mid_at_hdr,
            sym_at@[pro_out.loop_hdr_pc as int],
        ),
        pf_sym_loop_back_ok(
            loop_out.acc_regs@,
            sym_at@[loop_out.loop_back_pc as int],
            sym_at@[pro_out.loop_hdr_pc as int],
        ),
        (loop_out.body is Wgmma) == lay.is_tma_epi(),
        p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> pf_plan_valid(&out->Some_0, s, p, l, lines@),
{
    let ghost sa_loop = sym_at@;
    let ghost loop_g = loop_out;
    let ghost mut epi_tma_g: Option<PfEpiTmaOut> = None;
    let (flavor, ret_pc) = match loop_out.body {
        PfBodyKind::Wgmma(w) => {
            if lay.epi_bar_region.is_none() {
                return None;
            }
            proof {
                assert(lay.n_blks == lay.tile_n / 64 && lay.tile_n % 64 == 0) by {
                    reveal(PrefetchLayout::valid);
                }
            }
            let epi = pf_extract_epi_tma(
                p,
                l,
                &lay,
                &env,
                lines,
                &mut sym_at,
                &loop_out.acc_regs,
                loop_out.loop_exit_pc,
                loop_out.cur_at_exit,
            )?;
            proof {
                epi_tma_g = Some(epi);
            }
            let rpc = epi.ret_pc;
            let fl = PrefetchFlavor::WgmmaTmaEpi {
                acc_regs: loop_out.acc_regs,
                wgmma_fence_pc: w.wgmma_fence_pc,
                issue_pcs: w.issue_pcs,
                desc_a_regs: w.desc_a_regs,
                desc_b_regs: w.desc_b_regs,
                wgmma_commit_pc: w.wgmma_commit_pc,
                wgmma_wait_pc: w.wgmma_wait_pc,
                epi_cvt_sites: epi.cvt_sites,
                epi_st_sites: epi.st_sites,
                epi_fence_pc: epi.epi_fence_pc,
                epi_arrive_pc: epi.epi_arrive_pc,
                epi_arrive_target: epi.epi_arrive_target,
                epi_wait_lbl_pc: epi.epi_wait_lbl_pc,
                epi_wait_pc: epi.epi_wait_pc,
                epi_wait_target: epi.epi_wait_target,
                epi_wait_pred: epi.epi_wait_pred,
                epi_br_pc: epi.epi_br_pc,
                epi_br_pred: epi.epi_br_pred,
                epi_store_sites: epi.epi_store_sites,
                epi_commit_pc: epi.epi_commit_pc,
                epi_bulk_wait_pc: epi.epi_bulk_wait_pc,
                epi_join_pc: epi.epi_join_pc,
            };
            (fl, rpc)
        },
        PfBodyKind::Mma(m) => {
            if lay.epi_bar_region.is_some() {
                return None;
            }
            let (stores, rpc) = pf_extract_epi_scalar(
                p,
                l,
                &lay,
                &env,
                lines,
                &mut sym_at,
                &loop_out.acc_regs,
                loop_out.loop_exit_pc,
                loop_out.cur_at_exit,
            )?;
            let fl = PrefetchFlavor::MmaScalarEpi {
                acc_regs: loop_out.acc_regs,
                ld_sites: m.ld_sites,
                mma_sites: m.mma_sites,
                store_sites: stores,
            };
            (fl, rpc)
        },
    };
    if !pf_check_no_early_ret(lines, ret_pc) || !pf_check_no_mov_f32_range(
        lines,
        pro_out.loop_hdr_pc,
        ret_pc,
    ) {
        return None;
    }
    let ghost init_g = init_out;
    let ghost pro_g = pro_out;
    let plan = PrefetchPlan {
        cs,
        lay,
        env,
        err,
        init_br_pc: init_out.init_br_pc,
        init_br_pred: init_out.init_br_pred,
        init_sites: init_out.init_sites,
        init_fence_pc: init_out.init_fence_pc,
        init_join_pc: init_out.init_join_pc,
        barsync_pc: init_out.barsync_pc,
        pro_br_pc: pro_out.pro_br_pc,
        pro_br_pred: pro_out.pro_br_pred,
        pro_slots: pro_out.pro_slots,
        pro_join_pc: pro_out.pro_join_pc,
        loop_hdr_pc: pro_out.loop_hdr_pc,
        loop_br_pc: loop_out.loop_br_pc,
        loop_br_pred: loop_out.loop_br_pred,
        prod: loop_out.prod,
        wait_full_lbl_pc: loop_out.wait_full_lbl_pc,
        wait_full_pc: loop_out.wait_full_pc,
        wait_full_target: loop_out.wait_full_target,
        wait_full_par: loop_out.wait_full_par,
        wait_full_pred: loop_out.wait_full_pred,
        arrive_empty_pc: loop_out.arrive_empty_pc,
        arrive_empty_target: loop_out.arrive_empty_target,
        loop_back_pc: loop_out.loop_back_pc,
        loop_exit_pc: loop_out.loop_exit_pc,
        ret_pc,
        flavor,
        sym_at,
    };
    proof {
        lemma_pf_chain_sym_prefixes(&plan, p, sa_init, sa_pro, sa_loop);
        assert(plan.sym_at@[loop_g.loop_exit_pc as int] == loop_g.cur_at_exit);
        assert(plan.sym_at@[pro_out.loop_hdr_pc as int] == sa_loop[pro_out.loop_hdr_pc as int]);
        assert(plan.sym_at@[loop_g.loop_back_pc as int] == sa_loop[loop_g.loop_back_pc as int]);
        assert(lines@[ret_pc as int] == FlatPtxLine::Ret) by {
            match epi_tma_g {
                Some(_) => {
                    reveal(pf_epi_tma_ok);
                },
                None => {},
            }
        }
        lemma_pf_finish_geo(&plan, s, p, l, lines@);
        lemma_pf_finish_init(&plan, l, lines@, sa_init, init_g);
        lemma_pf_finish_pro(&plan, l, lines@, sa_pro, pro_g);
        lemma_pf_finish_loop_ctrl(&plan, l, lines@, sa_loop, loop_g);
        match epi_tma_g {
            Some(o) => {
                lemma_pf_finish_compute_wgmma(&plan, l, lines@, sa_loop, loop_g);
                lemma_pf_finish_epi_tma(&plan, l, lines@, o);
            },
            None => {
                lemma_pf_finish_compute_mma(&plan, l, lines@, sa_loop, loop_g);
                lemma_pf_finish_epi_scalar(&plan, l, lines@);
            },
        }
    }
    Some(plan)
}

/// Extract a fully validated `PrefetchPlan` for single-WG prefetched contraction.
pub(super) fn extract_prefetch_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<PrefetchPlan>)
    requires
        lines@.len() <= usize::MAX,
    ensures
        out is Some ==> pf_plan_valid(&out->Some_0, s, p, l, lines@),
{
    if lines.len() < 16 {
        return None;
    }
    let cs = match_contraction_spec(s)?;
    let lay = pf_extract_layout(s, l, &cs, lines)?;
    proof {
        assert(2 <= lay.stages <= 16 && (lay.num_threads == 128 || lay.num_threads == 32) && (
        lay.stages as int) * (lay.slot_stride as int) <= 1048576 && lay.b_off < lay.slot_stride && (
        lay.is_tma_epi() ==> (1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576 && (lay.tile_n == 64
            || lay.tile_n == 128 || lay.tile_n == 256))) && (!lay.is_tma_epi() ==> (lay.tile_m == 32
            && lay.tile_n == 32))) by {
            reveal(PrefetchLayout::valid);
        }
    }
    if lay.epi_bar_region.is_some() {
        if !pf_check_no_setmaxnreg(lines) || !matches!(l.target_arch, TargetArch::Sm90a) {
            return None;
        }
    }
    let err = check_dot_error_plan(
        l.target_arch,
        cs.bound_lhs,
        cs.bound_rhs,
        Storage::Bf16,
        lay.k_val as u64,
        cs.abs_tol,
        None,
    )?;
    let env = pf_make_env(&lay);
    let mut sym_at: Vec<PfSymFile> = Vec::with_capacity(lines.len());
    let (init_out, pro_out, sa_init_g, sa_pro_g) = pf_extract_init_pro(
        p,
        l,
        &lay,
        &env,
        lines,
        &mut sym_at,
    )?;
    let loop_out = pf_extract_loop(
        p,
        l,
        &lay,
        &env,
        lines,
        &mut sym_at,
        pro_out.loop_hdr_pc,
        &pro_out.mid_at_hdr,
    )?;
    proof {
        assert(pro_out.loop_hdr_pc < loop_out.loop_exit_pc) by {
            reveal(pf_loop_ctrl_out_ok);
            reveal(pf_loop_prod_ok);
        }
    }
    pf_extract_epi_and_pack(
        s,
        p,
        l,
        lines,
        cs,
        lay,
        env,
        err,
        init_out,
        pro_out,
        loop_out,
        sym_at,
        sa_init_g,
        sa_pro_g,
    )
}

} // verus!
