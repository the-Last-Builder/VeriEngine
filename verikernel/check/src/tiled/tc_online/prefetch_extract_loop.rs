//! Verified executable extractor for the main K-loop (`pf_loop_ctrl_valid` +
//! compute-body dispatch to Hopper WGMMA or Blackwell MMA).
use super::prefetch_extract_body::*;
use super::prefetch_extract_loop_hdr::*;
pub(super) use super::prefetch_extract_loop_out::*;
use super::prefetch_extract_loop_pack::*;
use super::prefetch_extract_loop_prod::*;
use super::prefetch_extract_mma::*;
use super::prefetch_extract_scan::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract and verify the complete K-loop from `loop_hdr_pc` through `loop_back_pc`.
pub(super) fn pf_extract_loop(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    loop_hdr_pc: usize,
    mid_at_hdr: &PfSymFile,
) -> (out: Option<PfLoopOut>)
    requires
        loop_hdr_pc < lines@.len() <= usize::MAX,
        old(sym_at)@.len() == loop_hdr_pc,
        pf_sym_dims_ok(*mid_at_hdr, p),
        2 <= lay.stages <= 16,
        lay.is_tma_epi() ==> (lay.tile_n == 64 || lay.tile_n == 128 || lay.tile_n == 256),
        !lay.is_tma_epi() ==> (lay.tile_m == 32 && lay.tile_n == 32),
        p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            &&& o.loop_br_pc == loop_hdr_pc + 2
            &&& o.loop_br_pc < o.prod.outer_br_pc && o.prod.inner_br_pc == o.prod.outer_br_pc + 1
            &&& o.prod.outer_join_pc < o.wait_full_lbl_pc && o.wait_full_pc == o.wait_full_lbl_pc
                + 1
            &&& o.wait_full_pc + 1 < o.arrive_empty_pc < o.loop_back_pc
            &&& o.loop_exit_pc == o.loop_back_pc + 1 && o.loop_exit_pc < lines@.len()
            &&& sa.len() == o.loop_exit_pc
            &&& pf_sym_dims_ok(o.cur_at_exit, p)
            &&& (forall|k: int| 0 <= k < loop_hdr_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                loop_hdr_pc <= k < o.loop_exit_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& o.acc_regs@.len() == lay.num_acc()
            &&& (forall|i: int|
                0 <= i < o.acc_regs@.len() ==> (o.acc_regs@[i].id as int) < p.reg_f_count)
            &&& (forall|i: int, j: int|
                0 <= i < o.acc_regs@.len() && 0 <= j < o.acc_regs@.len() && i != j
                    ==> o.acc_regs@[i].id != o.acc_regs@[j].id)
            &&& pf_sym_loop_entry_ok(lay.stages, o.acc_regs@, *mid_at_hdr, sa[loop_hdr_pc as int])
            &&& pf_sym_loop_back_ok(o.acc_regs@, sa[o.loop_back_pc as int], sa[loop_hdr_pc as int])
            &&& (o.body is Wgmma) == lay.is_tma_epi()
            &&& pf_loop_out_ok(l, *lay, *env, lines@, sa, loop_hdr_pc, o)
        },
{
    let hdr_out = pf_discover_loop_hdr(p, lay, lines, loop_hdr_pc, mid_at_hdr)?;
    let hdr_saved = hdr_out.hdr_sym.clone_file();
    let cur_br = pf_step_pure_range_exec(
        p,
        l,
        env,
        lines,
        sym_at,
        hdr_out.hdr_sym,
        loop_hdr_pc,
        hdr_out.loop_br_pc,
    )?;
    if (hdr_out.loop_br_pred.id as usize) >= cur_br.p.len() || !eq_pf_pred(
        cur_br.p[hdr_out.loop_br_pred.id as usize],
        PfSymPred::LoopCond,
    ) {
        return None;
    }
    if hdr_out.loop_br_pc + 1 >= hdr_out.loop_back_pc {
        return None;
    }
    let exit_sym = cur_br.clone_file();
    let after_br = cur_br.clone_file();
    sym_at.push(cur_br);
    let ghost sa_after_br = sym_at@;
    let (prod, cur_after_prod) = pf_extract_loop_prod(
        p,
        l,
        lay,
        env,
        lines,
        sym_at,
        after_br,
        hdr_out.loop_br_pc + 1,
        hdr_out.loop_back_pc,
    )?;
    let ghost sa_after_prod = sym_at@;
    let (wf_lbl_pc, wf_tgt, wf_par, wf_pred, cur_body) = pf_step_until_wait_triple(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_prod,
        prod.outer_join_pc + 1,
        hdr_out.loop_back_pc,
    )?;
    let wf_pc = wf_lbl_pc + 1;
    if !pf_check_mbar(&sym_at[wf_pc], wf_tgt, lay.full_region, 1, 8, 0) || wf_pc + 2
        >= hdr_out.loop_back_pc {
        return None;
    }
    match wf_par {
        ParityOperand::Reg { reg } => {
            if (reg.id as usize) >= sym_at[wf_pc].r.len() || !eq_pf_u32(
                sym_at[wf_pc].r[reg.id as usize],
                PfSymU32::CPar,
            ) {
                return None;
            }
        },
        _ => return None,
    }
    let ghost sa_after_wf = sym_at@;
    let (arrive_empty_pc, arrive_empty_target, cur_arr, body) = if lay.epi_bar_region.is_some() {
        let w = pf_extract_wgmma_body(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            &hdr_out.acc_regs,
            wf_pc + 2,
            hdr_out.loop_back_pc,
            cur_body,
        )?;
        let apc = w.arrive_empty_pc;
        let atgt = w.arrive_empty_target;
        let ws = PfWgmmaSites {
            wgmma_fence_pc: w.wgmma_fence_pc,
            issue_pcs: w.issue_pcs,
            desc_a_regs: w.desc_a_regs,
            desc_b_regs: w.desc_b_regs,
            wgmma_commit_pc: w.wgmma_commit_pc,
            wgmma_wait_pc: w.wgmma_wait_pc,
        };
        (apc, atgt, w.cur_at_arrive, PfBodyKind::Wgmma(ws))
    } else {
        let m = pf_extract_mma_body(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            &hdr_out.acc_regs,
            wf_pc + 2,
            hdr_out.loop_back_pc,
            cur_body,
        )?;
        let apc = m.arrive_empty_pc;
        let atgt = m.arrive_empty_target;
        let ms = PfMmaSites { ld_sites: m.ld_sites, mma_sites: m.mma_sites };
        (apc, atgt, m.cur_at_arrive, PfBodyKind::Mma(ms))
    };
    if !pf_check_mbar(&cur_arr, arrive_empty_target, lay.empty_region, 1, 8, 0) || arrive_empty_pc
        + 1 >= hdr_out.loop_back_pc {
        return None;
    }
    let ghost m_cur_arr = cur_arr;
    let ghost sa_pre_arr = sym_at@;
    let after_arr = cur_arr.clone_file();
    sym_at.push(cur_arr);
    let cur_back = pf_step_pure_range_exec(
        p,
        l,
        env,
        lines,
        sym_at,
        after_arr,
        arrive_empty_pc + 1,
        hdr_out.loop_back_pc,
    )?;
    if !pf_check_loop_back(&hdr_out.acc_regs, &cur_back, &hdr_saved) {
        return None;
    }
    sym_at.push(cur_back);
    let res = PfLoopOut {
        loop_br_pc: hdr_out.loop_br_pc,
        loop_br_pred: hdr_out.loop_br_pred,
        prod,
        wait_full_lbl_pc: wf_lbl_pc,
        wait_full_pc: wf_pc,
        wait_full_target: wf_tgt,
        wait_full_par: wf_par,
        wait_full_pred: wf_pred,
        arrive_empty_pc,
        arrive_empty_target,
        loop_back_pc: hdr_out.loop_back_pc,
        loop_exit_pc: hdr_out.loop_exit_pc,
        acc_regs: hdr_out.acc_regs,
        body,
        cur_at_exit: exit_sym,
    };
    proof {
        assert(forall|k: int| 0 <= k < arrive_empty_pc ==> sym_at@[k] == sa_pre_arr[k]);
        assert forall|k: int| 0 <= k < wf_pc + 2 implies sym_at@[k] == sa_after_wf[k] by {
            assert(sym_at@[k] == sa_pre_arr[k]);
        }
        assert forall|k: int| 0 <= k <= prod.outer_join_pc implies sym_at@[k]
            == sa_after_prod[k] by {
            assert(sym_at@[k] == sa_after_wf[k]);
        }
        assert forall|k: int| 0 <= k <= hdr_out.loop_br_pc implies sym_at@[k] == sa_after_br[k] by {
            assert(sym_at@[k] == sa_after_prod[k]);
        }
        assert forall|k: int| 0 <= k < loop_hdr_pc implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == sa_after_br[k]);
        }
        assert forall|k: int| loop_hdr_pc < k < hdr_out.loop_exit_pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k <= hdr_out.loop_br_pc {
                assert(sym_at@[k] == sa_after_br[k]);
            } else if k <= prod.outer_join_pc {
                assert(sym_at@[k] == sa_after_prod[k]);
            } else if k < wf_pc + 2 {
                assert(sym_at@[k] == sa_after_wf[k]);
            } else if k < arrive_empty_pc {
                assert(sym_at@[k] == sa_pre_arr[k]);
            }
        }
        assert(pf_sym_subsumes(cur_after_prod, sym_at@[prod.outer_join_pc as int + 1])) by {
            assert(sym_at@[prod.outer_join_pc as int + 1] == sa_after_wf[prod.outer_join_pc as int
                + 1]);
        }
        assert forall|pc: int| loop_hdr_pc <= pc < res.loop_br_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[pc],
            sym_at@[pc],
            sym_at@[pc + 1],
        ) by {
            assert(sym_at@[pc] == sa_after_br[pc] && sym_at@[pc + 1] == sa_after_br[pc + 1]);
        }
        assert forall|pc: int|
            res.prod.outer_join_pc < pc < res.wait_full_lbl_pc implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[pc],
            sym_at@[pc],
            sym_at@[pc + 1],
        ) by {
            assert(sym_at@[pc] == sa_after_wf[pc] && sym_at@[pc + 1] == sa_after_wf[pc + 1]);
        }
        match &res.body {
            PfBodyKind::Wgmma(w) => {
                assert(wf_pc + 2 <= w.wgmma_fence_pc < arrive_empty_pc);
            },
            PfBodyKind::Mma(m) => {
                assert(wf_pc + 2 <= m.ld_sites@[0].pc < arrive_empty_pc);
            },
        }
        assert(sym_at@[res.loop_br_pc as int] == sa_after_br[res.loop_br_pc as int]
            && sym_at@[res.wait_full_lbl_pc as int] == sa_after_wf[res.wait_full_lbl_pc as int]
            && sym_at@[res.wait_full_pc as int] == sa_after_wf[res.wait_full_pc as int]
            && sym_at@[res.wait_full_pc as int + 1] == sa_after_wf[res.wait_full_pc as int + 1]
            && sym_at@[res.wait_full_pc as int + 2] == sa_pre_arr[res.wait_full_pc as int + 2]);
        let trace = PfLoopTrace { lay: *lay, env: *env, lines: lines@, sa: sym_at@ };
        lemma_pf_loop_pack_ctrl(l, trace, sa_after_prod, loop_hdr_pc, cur_after_prod, res);
        match res.body {
            PfBodyKind::Wgmma(_) => {
                lemma_pf_loop_pack_wgmma(l, trace, sa_pre_arr, m_cur_arr, res);
            },
            PfBodyKind::Mma(_) => {
                lemma_pf_loop_pack_mma(l, trace, sa_pre_arr, m_cur_arr, res);
            },
        }
    }
    Some(res)
}

} // verus!
