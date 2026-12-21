//! Extract the conversion, synchronization and leader-store stages of the TMA epilogue.
use super::prefetch_extract_epi_cvt::*;
use super::prefetch_extract_epi_cvt_step::*;
use super::prefetch_extract_epi_tma_store::*;
use super::prefetch_extract_init::*;
use super::prefetch_extract_scan::*;
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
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

/// Complete Hopper TMA epilogue extraction result.
pub(super) struct PfEpiTmaOut {
    pub cvt_sites: Vec<PfCvtSite>,
    pub st_sites: Vec<PfStSite>,
    pub epi_fence_pc: usize,
    pub epi_arrive_pc: usize,
    pub epi_arrive_target: MbarTarget,
    pub epi_wait_lbl_pc: usize,
    pub epi_wait_pc: usize,
    pub epi_wait_target: MbarTarget,
    pub epi_wait_pred: Pred,
    pub epi_br_pc: usize,
    pub epi_br_pred: Pred,
    pub epi_store_sites: Vec<PfTmaStoreSite>,
    pub epi_commit_pc: usize,
    pub epi_bulk_wait_pc: usize,
    pub epi_join_pc: usize,
    pub ret_pc: usize,
}

/// Opaque postcondition bundle for `pf_extract_epi_tma` matching `pf_epi_valid` (`WgmmaTmaEpi`).
#[verifier::opaque]
pub(super) open spec fn pf_epi_tma_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    epi_lo: usize,
    o: PfEpiTmaOut,
) -> bool {
    &&& pf_cvt_prefix_ok(l, lay, env, lines, sa, acc_regs, epi_lo, o)
    &&& pf_epi_wait_ok(l, lay, env, lines, sa, o)
    &&& pf_epi_bulk_ok(l, lay, env, lines, sa, o)
}

pub(super) open spec fn pf_cvt_prefix_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    epi_lo: usize,
    o: PfEpiTmaOut,
) -> bool {
    let nb = lay.n_blks as int;
    let hi = o.epi_fence_pc;
    &&& epi_lo < o.epi_fence_pc < o.epi_arrive_pc < o.epi_wait_lbl_pc
    &&& o.epi_wait_pc == o.epi_wait_lbl_pc + 1 && o.epi_wait_pc + 1 < o.epi_br_pc
    &&& o.epi_br_pc < o.epi_commit_pc < o.epi_bulk_wait_pc < o.epi_join_pc < o.ret_pc
    &&& o.cvt_sites@.len() == 16 * nb && o.st_sites@.len() == 4 * nb && o.epi_store_sites@.len()
        == nb
    &&& (forall|sc: int|
        0 <= sc < 4 * nb ==> {
            let st = #[trigger] o.st_sites@[sc];
            &&& (sc > 0 ==> o.st_sites@[sc - 1].pc < st.pc)
            &&& pf_st_site_ok(lay, lines, sa, st, sc, epi_lo, o.epi_fence_pc, sa[st.pc as int + 1])
            &&& (forall|ri: int|
                0 <= ri < 4 ==> {
                    let cv = #[trigger] o.cvt_sites@[4 * sc + ri];
                    let next = sa[cv.pc as int + 1];
                    &&& (sc > 0 ==> o.st_sites@[sc - 1].pc < cv.pc)
                    &&& cv.pc < st.pc
                    &&& (ri > 0 ==> o.cvt_sites@[4 * sc + ri - 1].pc < cv.pc)
                    &&& cv.dst_r == st.vals_r4[ri]
                    &&& pf_cvt_site_ok(lines, sa, acc_regs, cv, sc, ri, epi_lo, hi, next)
                    &&& (forall|pc2: int|
                        cv.pc < pc2 < st.pc ==> match #[trigger] lines[pc2] {
                            FlatPtxLine::Inst { inst } => !inst_writes_r(inst, cv.dst_r.id),
                            _ => true,
                        })
                })
        })
    &&& (forall|pc: int|
        epi_lo <= pc < o.epi_fence_pc && !(exists|i: int|
            0 <= i < 16 * nb && #[trigger] o.cvt_sites@[i].pc == pc) && !(exists|i: int|
            0 <= i < 4 * nb && #[trigger] o.st_sites@[i].pc == pc) ==> pf_pure_line_ok(
            l,
            env,
            lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
}

pub(super) open spec fn pf_epi_wait_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    o: PfEpiTmaOut,
) -> bool {
    let (br, f, a) = (o.epi_br_pc, o.epi_fence_pc, o.epi_arrive_pc);
    let (w, wl) = (o.epi_wait_pc, o.epi_wait_lbl_pc);
    &&& lines[f as int] == (FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta })
    &&& pf_sym_subsumes(sa[f as int], sa[f as int + 1])
    &&& (forall|pc: int|
        f < pc < a ==> pf_pure_line_ok(l, env, #[trigger] lines[pc], sa[pc], sa[pc + 1]))
    &&& lines[a as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierArrive { target: o.epi_arrive_target },
    })
    &&& pf_mbar_matches(sa[a as int], o.epi_arrive_target, lay.epi_bar_region->Some_0, 0, 0, 0)
    &&& pf_sym_subsumes(sa[a as int], sa[a as int + 1])
    &&& (forall|pc: int|
        a < pc < wl ==> pf_pure_line_ok(l, env, #[trigger] lines[pc], sa[pc], sa[pc + 1]))
    &&& (exists|lbl: u32|
        lines[wl as int] == (FlatPtxLine::Label { id: lbl }) && spec_find_label(lines, lbl) == Some(
            wl as nat,
        ) && lines[wl as int + 2] == (FlatPtxLine::BranchIf {
            pred: o.epi_wait_pred,
            negated: true,
            target_label: lbl,
        }))
    &&& lines[w as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierWaitParity {
            target: o.epi_wait_target,
            parity: ParityOperand::Imm { val: 0 },
            pred: o.epi_wait_pred,
        },
    })
    &&& (o.epi_wait_pred.id as int) < sa[w as int].p@.len()
    &&& pf_sym_subsumes(sa[wl as int], sa[w as int])
    &&& (forall|i: int|
        0 <= i < sa[w as int].r@.len() ==> (#[trigger] sa[w as int + 1].r@[i])
            == sa[w as int].r@[i])
    &&& (forall|i: int|
        0 <= i < sa[w as int].rd@.len() ==> (#[trigger] sa[w as int + 1].rd@[i])
            == sa[w as int].rd@[i])
    &&& (forall|i: int|
        0 <= i < sa[w as int].f@.len() ==> (#[trigger] sa[w as int + 1].f@[i])
            == sa[w as int].f@[i])
    &&& (forall|i: int|
        0 <= i < sa[w as int].p@.len() ==> (#[trigger] sa[w as int + 1].p@[i]) == if i
            == o.epi_wait_pred.id as int {
            PfSymPred::Unknown
        } else {
            sa[w as int].p@[i]
        })
    &&& pf_sym_subsumes(sa[w as int + 1], sa[wl as int])
    &&& pf_sym_subsumes(sa[w as int + 1], sa[w as int + 2])
    &&& pf_mbar_matches(sa[w as int], o.epi_wait_target, lay.epi_bar_region->Some_0, 0, 0, 0)
    &&& (forall|pc: int|
        w + 1 < pc < br ==> pf_pure_line_ok(l, env, #[trigger] lines[pc], sa[pc], sa[pc + 1]))
    &&& (o.epi_br_pred.id as int) < sa[br as int].p@.len()
    &&& sa[br as int].p@[o.epi_br_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, br as int, o.epi_br_pred, o.epi_join_pc as int)
}

pub(super) open spec fn pf_epi_bulk_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    o: PfEpiTmaOut,
) -> bool {
    let nb = lay.n_blks as int;
    let (br, bulk, commit) = (o.epi_br_pc, o.epi_bulk_wait_pc, o.epi_commit_pc);
    &&& pf_sym_subsumes(sa[br as int], sa[br as int + 1])
    &&& pf_sym_subsumes(sa[br as int], sa[o.epi_join_pc as int])
    &&& (forall|blk: int|
        0 <= blk < nb ==> {
            let ts = #[trigger] o.epi_store_sites@[blk];
            &&& (blk > 0 ==> o.epi_store_sites@[blk - 1].pc < ts.pc)
            &&& pf_tma_store_site_ok(lay, lines, sa, ts, blk, br, commit, sa[ts.pc as int + 1])
        })
    &&& (forall|pc: int|
        br < pc < commit && !(exists|blk: int|
            0 <= blk < nb && #[trigger] o.epi_store_sites@[blk].pc == pc) ==> pf_pure_line_ok(
            l,
            env,
            lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& lines[commit as int] == (FlatPtxLine::Inst { inst: KernelInst::BulkCommitGroup })
    &&& pf_sym_subsumes(sa[commit as int], sa[commit as int + 1])
    &&& (forall|pc: int|
        commit < pc < bulk ==> pf_pure_line_ok(l, env, #[trigger] lines[pc], sa[pc], sa[pc + 1]))
    &&& lines[bulk as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
    })
    &&& pf_sym_subsumes(sa[bulk as int], sa[bulk as int + 1])
    &&& (forall|pc: int|
        bulk < pc < o.ret_pc ==> pf_pure_line_ok(l, env, #[trigger] lines[pc], sa[pc], sa[pc + 1]))
    &&& lines[o.ret_pc as int] == (FlatPtxLine::Ret)
}

/// Extract the complete Hopper TMA epilogue from `epi_lo` through `ret_pc`.
pub(super) fn pf_extract_epi_tma(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    epi_lo: usize,
    cur_in: PfSymFile,
) -> (out: Option<PfEpiTmaOut>)
    requires
        epi_lo < lines@.len(),
        old(sym_at)@.len() == epi_lo,
        pf_sym_dims_ok(cur_in, p),
        lay.epi_bar_region is Some && 1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576,
        acc_regs@.len() == 32 * (lay.n_blks as int) && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            &&& epi_lo < o.ret_pc < lines@.len()
            &&& sa.len() == o.ret_pc + 1
            &&& (forall|k: int| 0 <= k < epi_lo ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| epi_lo <= k <= o.ret_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[epi_lo as int] == cur_in
            &&& pf_epi_tma_ok(l, *lay, *env, lines@, sa, acc_regs@, epi_lo, o)
        },
{
    hide(pf_sym_subsumes);
    hide(pf_cvt_prefix_ok);
    hide(pf_epi_wait_ok);
    hide(pf_epi_bulk_ok);
    let epi_bar_reg = match lay.epi_bar_region {
        Some(r) => r,
        None => return None,
    };
    let cvt_out = pf_extract_epi_cvt_st(p, l, lay, env, lines, sym_at, acc_regs, epi_lo, cur_in)?;
    let epi_fence_pc = cvt_out.epi_fence_pc;
    if epi_fence_pc >= lines.len() - 1 {
        return None;
    }
    let ghost sa_pre_fence = sym_at@;
    let cur_after_fence = cvt_out.cur_at_fence.clone_file();
    proof {
        assert(pf_sym_subsumes(cvt_out.cur_at_fence, cur_after_fence)) by {
            reveal(pf_sym_subsumes);
        }
    }
    sym_at.push(cvt_out.cur_at_fence);
    let mut pc = epi_fence_pc + 1;
    let mut cur = cur_after_fence;
    while pc < lines.len()
        invariant
            epi_lo < epi_fence_pc < pc <= lines@.len(),
            sa_pre_fence.len() == epi_fence_pc,
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < epi_fence_pc ==> sym_at@[k] == sa_pre_fence[k],
            sym_at@[epi_fence_pc as int] == cvt_out.cur_at_fence,
            forall|k: int| epi_fence_pc <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == epi_fence_pc + 1 ==> pf_sym_subsumes(sym_at@[epi_fence_pc as int], cur),
            pc > epi_fence_pc + 1 ==> pf_sym_subsumes(
                sym_at@[epi_fence_pc as int],
                sym_at@[epi_fence_pc as int + 1],
            ),
            forall|q: int|
                epi_fence_pc < q < pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    if q + 1 == pc {
                        cur
                    } else {
                        sym_at@[q + 1]
                    },
                ),
        decreases lines@.len() - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { .. } }) {
            break;
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    if pc >= lines.len() - 1 {
        return None;
    }
    let epi_arrive_pc = pc;
    let epi_arrive_target = match lines[epi_arrive_pc] {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierArrive { target } } => target,
        _ => return None,
    };
    if !pf_check_mbar(&cur, epi_arrive_target, epi_bar_reg, 0, 0, 0) {
        return None;
    }
    let after_arr = cur.clone_file();
    sym_at.push(cur);
    let ghost sa_after_arr = sym_at@;
    let (ew_lbl_pc, ew_tgt, ew_par, ew_pred, cur_after_ew) = pf_step_until_wait_triple(
        p,
        l,
        env,
        lines,
        sym_at,
        after_arr,
        epi_arrive_pc + 1,
        lines.len(),
    )?;
    let ew_pc = ew_lbl_pc + 1;
    if !matches!(ew_par, ParityOperand::Imm { val: 0 }) || !pf_check_mbar(
        &sym_at[ew_pc],
        ew_tgt,
        epi_bar_reg,
        0,
        0,
        0,
    ) || ew_pc + 2 >= lines.len() {
        return None;
    }
    let ghost sa_after_ew = sym_at@;
    let (epi_br_pc, epi_br_pred, epi_join_pc, cur_br) = pf_step_until_branch_if(
        p,
        l,
        env,
        lines,
        sym_at,
        cur_after_ew,
        ew_pc + 2,
    )?;
    if (epi_br_pred.id as usize) >= cur_br.p.len() || !eq_pf_pred(
        cur_br.p[epi_br_pred.id as usize],
        PfSymPred::IsLeader,
    ) || epi_join_pc + 1 >= lines.len() || epi_join_pc - epi_br_pc < 3
        || !matches!(lines[epi_join_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    let br_saved = cur_br.clone_file();
    let cur_s = cur_br.clone_file();
    proof {
        assert(pf_sym_subsumes(cur_br, br_saved) && pf_sym_subsumes(cur_br, cur_s)) by {
            reveal(pf_sym_subsumes);
        }
    }
    sym_at.push(cur_br);
    let ghost sa_after_br = sym_at@;
    let st_out = pf_extract_epi_tma_stores(
        p,
        l,
        lay,
        env,
        lines,
        sym_at,
        &br_saved,
        cur_s,
        epi_br_pc,
        epi_join_pc,
    )?;
    let nb = lay.n_blks as usize;
    let res = PfEpiTmaOut {
        cvt_sites: cvt_out.cvt_sites,
        st_sites: cvt_out.st_sites,
        epi_fence_pc,
        epi_arrive_pc,
        epi_arrive_target,
        epi_wait_lbl_pc: ew_lbl_pc,
        epi_wait_pc: ew_pc,
        epi_wait_target: ew_tgt,
        epi_wait_pred: ew_pred,
        epi_br_pc,
        epi_br_pred,
        epi_store_sites: st_out.store_sites,
        epi_commit_pc: st_out.epi_commit_pc,
        epi_bulk_wait_pc: st_out.epi_bulk_wait_pc,
        epi_join_pc,
        ret_pc: st_out.ret_pc,
    };
    proof {
        assert(forall|k: int| 0 <= k <= epi_br_pc ==> sym_at@[k] == sa_after_br[k]);
        assert forall|k: int| 0 <= k < ew_pc + 2 implies sym_at@[k] == sa_after_ew[k] by {
            assert(sym_at@[k] == sa_after_br[k]);
        }
        assert forall|k: int| 0 <= k <= epi_arrive_pc implies sym_at@[k] == sa_after_arr[k] by {
            assert(sym_at@[k] == sa_after_ew[k]);
        }
        assert forall|k: int| 0 <= k < epi_fence_pc implies sym_at@[k] == sa_pre_fence[k] by {
            assert(sym_at@[k] == sa_after_arr[k]);
        }
        assert forall|k: int| 0 <= k < epi_lo implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == sa_pre_fence[k]);
        }
        assert forall|k: int| epi_lo <= k <= res.ret_pc implies pf_sym_dims_ok(
            #[trigger] sym_at@[k],
            p,
        ) by {
            if k < epi_fence_pc {
                assert(sym_at@[k] == sa_pre_fence[k]);
            } else if k <= epi_arrive_pc {
                assert(sym_at@[k] == sa_after_arr[k]);
            } else if k < ew_pc + 2 {
                assert(sym_at@[k] == sa_after_ew[k]);
            } else if k <= epi_br_pc {
                assert(sym_at@[k] == sa_after_br[k]);
            }
        }
        assert(sym_at@[epi_lo as int] == sa_pre_fence[epi_lo as int]);
        assert(sym_at@[epi_fence_pc as int] == cvt_out.cur_at_fence) by {
            assert(sym_at@[epi_fence_pc as int] == sa_after_arr[epi_fence_pc as int]);
        }
        let (ls, sa, sf, ar) = (lines@, sym_at@, sa_pre_fence, acc_regs@);
        let (lo, hi) = (epi_lo, epi_fence_pc);
        let ext = PfSiteExtension { lines: ls, before: sf, after: sa, lo, old_hi: hi, hi };
        assert forall|s0: int| 0 <= s0 < 4 * nb implies {
            let st = #[trigger] res.st_sites@[s0];
            pf_st_site_ok(*lay, ls, sa, st, s0, lo, hi, sa[st.pc as int + 1])
        } by {
            let st0 = res.st_sites@[s0];
            let nxt = sa[st0.pc as int + 1];
            lemma_st_site_extend(*lay, ext, st0, s0, nxt);
        }
        assert forall|s0: int, r0: int| 0 <= s0 < 4 * nb && 0 <= r0 < 4 implies {
            let cv = #[trigger] res.cvt_sites@[4 * s0 + r0];
            pf_cvt_site_ok(ls, sa, ar, cv, s0, r0, lo, hi, sa[cv.pc as int + 1])
        } by {
            let st0 = res.st_sites@[s0];
            let cv0 = res.cvt_sites@[4 * s0 + r0];
            assert(cv0.pc < st0.pc && st0.pc < epi_fence_pc);
            lemma_cvt_site_extend(ext, ar, cv0, s0, r0, sf[cv0.pc as int + 1]);
        }
        let a = epi_arrive_pc as int;
        assert(pf_sym_subsumes(after_arr, sym_at@[a + 1]));
        assert(pf_sym_subsumes(sym_at@[a], sym_at@[a + 1])) by {
            reveal(pf_sym_subsumes);
        }
        assert(pf_sym_subsumes(sym_at@[epi_fence_pc as int], sym_at@[epi_fence_pc as int + 1]));
        assert(pf_sym_subsumes(sym_at@[ew_pc as int + 1], sym_at@[ew_pc as int + 2]));
        assert(sym_at@[ew_pc as int + 2] == cur_after_ew);
        assert(sym_at@[epi_br_pc as int] == cur_br);
        assert(pf_branch_if_neg(lines@, epi_br_pc as int, epi_br_pred, epi_join_pc as int));
        assert forall|q: int|
            epi_lo <= q < epi_fence_pc && !(exists|i: int|
                0 <= i < 16 * nb && #[trigger] res.cvt_sites@[i].pc == q) && !(exists|i: int|
                0 <= i < 4 * nb && #[trigger] res.st_sites@[i].pc == q) implies pf_pure_line_ok(
            l,
            *env,
            #[trigger] lines@[q],
            sym_at@[q],
            sym_at@[q + 1],
        ) by {
            assert(pf_pure_line_ok(l, *env, ls[q], sf[q], sa[q + 1]));
        }
        assert(pf_cvt_prefix_ok(l, *lay, *env, ls, sa, ar, lo, res)) by {
            reveal(pf_cvt_prefix_ok);
        }
        assert(pf_epi_wait_ok(l, *lay, *env, ls, sa, res)) by {
            reveal(pf_epi_wait_ok);
        }
        assert forall|q: int|
            epi_br_pc < q < st_out.epi_commit_pc && !(exists|b: int|
                0 <= b < nb && (#[trigger] res.epi_store_sites@[b]).pc
                    == q) implies pf_pure_line_ok(l, *env, #[trigger] ls[q], sa[q], sa[q + 1]) by {
            if !pf_pure_line_ok(l, *env, ls[q], sa[q], sa[q + 1]) {
                let b = choose|b: int| 0 <= b < nb && (#[trigger] st_out.store_sites@[b]).pc == q;
                assert(res.epi_store_sites@[b].pc == q);
            }
        }
        assert(pf_epi_bulk_ok(l, *lay, *env, ls, sa, res)) by {
            reveal(pf_epi_bulk_ok);
        }
        reveal(pf_epi_tma_ok);
    }
    Some(res)
}

} // verus!
