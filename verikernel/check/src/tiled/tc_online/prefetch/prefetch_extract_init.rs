//! Verified executable extractors for the init block (`pf_init_valid`) and
//! `stages - 1` prologue TMA prefetch (`pf_pro_valid`).
pub(super) use super::prefetch_extract_init_step::*;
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
use vstd::prelude::*;

verus! {

/// Output of `pf_extract_init`.
pub(super) struct PfInitOut {
    pub init_br_pc: usize,
    pub init_br_pred: Pred,
    pub init_sites: Vec<PfInitSite>,
    pub init_fence_pc: usize,
    pub init_join_pc: usize,
    pub barsync_pc: usize,
    pub cur_after_bar: PfSymFile,
}

/// Opaque init control-flow summary produced by `pf_extract_init`.
#[verifier::opaque]
pub(super) open spec fn pf_init_prefix_ctrl(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    io: PfInitOut,
) -> bool {
    &&& io.init_br_pc < io.init_fence_pc < io.init_join_pc
    &&& io.barsync_pc == io.init_join_pc + 1 && io.barsync_pc < lines.len()
    &&& sa.len() == io.barsync_pc + 1
    &&& (forall|pc: int|
        0 <= pc < io.init_br_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (io.init_br_pred.id as int) < sa[io.init_br_pc as int].p@.len()
    &&& sa[io.init_br_pc as int].p@[io.init_br_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, io.init_br_pc as int, io.init_br_pred, io.init_join_pc as int)
    &&& pf_sym_subsumes(sa[io.init_br_pc as int], sa[io.init_br_pc as int + 1])
    &&& pf_sym_subsumes(sa[io.init_br_pc as int], sa[io.init_join_pc as int])
    &&& lines[io.init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& pf_sym_subsumes(sa[io.init_fence_pc as int], sa[io.init_fence_pc as int + 1])
    &&& (forall|pc: int|
        io.init_fence_pc < pc < io.barsync_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& lines[io.barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& pf_sym_subsumes(sa[io.barsync_pc as int], io.cur_after_bar)
}

/// Opaque init barrier-sites summary produced by `pf_extract_init`.
#[verifier::opaque]
pub(super) open spec fn pf_init_prefix_sites(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    io: PfInitOut,
) -> bool {
    &&& io.init_sites@.len() == 2 * (lay.stages as nat) + (if lay.is_tma_epi() {
        1nat
    } else {
        0nat
    })
    &&& (forall|i: int, j: int|
        0 <= i < j < io.init_sites@.len() ==> (#[trigger] io.init_sites@[i]).pc < (
        #[trigger] io.init_sites@[j]).pc)
    &&& (forall|i: int|
        #![trigger io.init_sites@[i]]
        0 <= i < io.init_sites@.len() ==> {
            let st = io.init_sites@[i];
            let (reg, off, exp) = if st.is_epi {
                (lay.epi_bar_region->Some_0, 0u32, lay.num_threads)
            } else if st.is_full {
                (lay.full_region, (st.slot * 8) as u32, 1u32)
            } else {
                (lay.empty_region, (st.slot * 8) as u32, lay.num_threads)
            };
            &&& io.init_br_pc < st.pc < io.init_fence_pc
            &&& (st.is_epi ==> lay.is_tma_epi())
            &&& (!st.is_epi ==> (st.slot as nat) < lay.stages as nat)
            &&& lines[st.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: exp },
            })
            &&& pf_mbar_matches(sa[st.pc as int], st.target, reg, 0, 0, off)
            &&& pf_sym_subsumes(sa[st.pc as int], sa[st.pc as int + 1])
        })
    &&& (forall|si: u32|
        (si as nat) < lay.stages as nat ==> #[trigger] pf_init_slot_present(
            io.init_sites@,
            true,
            si,
        ) && pf_init_slot_present(io.init_sites@, false, si))
    &&& (lay.is_tma_epi() ==> exists|i: int|
        0 <= i < io.init_sites@.len() && io.init_sites@[i].is_epi)
    &&& (forall|i: int, j: int|
        #![trigger io.init_sites@[i], io.init_sites@[j]]
        0 <= i < j < io.init_sites@.len() ==> !(io.init_sites@[i].is_epi
            && io.init_sites@[j].is_epi) && (io.init_sites@[i].is_epi != io.init_sites@[j].is_epi
            || io.init_sites@[i].is_full != io.init_sites@[j].is_full || io.init_sites@[i].slot
            != io.init_sites@[j].slot))
    &&& (forall|pc: int|
        io.init_br_pc < pc < io.init_fence_pc && !(exists|i: int|
            0 <= i < io.init_sites@.len() && #[trigger] io.init_sites@[i].pc == pc)
            ==> pf_pure_line_ok(l, env, lines[pc], sa[pc], sa[pc + 1]))
}

/// Output of `pf_extract_pro`.
pub(super) struct PfProOut {
    pub pro_br_pc: usize,
    pub pro_br_pred: Pred,
    pub pro_slots: Vec<PfProSlot>,
    pub pro_join_pc: usize,
    pub loop_hdr_pc: usize,
    pub mid_at_hdr: PfSymFile,
}

/// Extract and verify leader-guarded barrier init + fence + `BarSync`.
pub(super) fn pf_extract_init(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
) -> (out: Option<PfInitOut>)
    requires
        old(sym_at)@.len() == 0,
        lines@.len() > 0,
        2 <= lay.stages <= 16,
        lay.num_threads == 128 || lay.num_threads == 32,
        pf_env_matches_lay(*env, *lay),
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            &&& o.init_br_pc < o.init_fence_pc < o.init_join_pc
            &&& o.barsync_pc == o.init_join_pc + 1
            &&& o.barsync_pc + 1 < lines@.len()
            &&& sa.len() == o.barsync_pc + 1
            &&& pf_sym_dims_ok(o.cur_after_bar, p)
            &&& (forall|k: int| 0 <= k <= o.barsync_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (forall|i: int| 0 <= i < p.reg_r_count ==> sa[0].r@[i] == PfSymU32::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_rd_count ==> sa[0].rd@[i] == PfSymU64::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_p_count ==> sa[0].p@[i] == PfSymPred::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_f_count ==> sa[0].f@[i] == PfSymF32::Unknown)
            &&& pf_init_prefix_ctrl(l, *lay, *env, lines@, sa, o)
            &&& pf_init_prefix_sites(l, *lay, *env, lines@, sa, o)
        },
{
    let init0 = PfSymFile::empty(
        p.reg_r_count as usize,
        p.reg_rd_count as usize,
        p.reg_p_count as usize,
        p.reg_f_count as usize,
    );
    let (init_br_pc, init_br_pred, init_join_pc, cur_br) = pf_step_until_branch_if(
        p,
        l,
        env,
        lines,
        sym_at,
        init0,
        0,
    )?;
    if init_br_pc == 0 || (init_br_pred.id as usize) >= cur_br.p.len() || !eq_pf_pred(
        cur_br.p[init_br_pred.id as usize],
        PfSymPred::IsLeader,
    ) || init_join_pc - init_br_pc < 2 || lines.len() - init_join_pc <= 2 {
        return None;
    }
    let init_fence_pc = init_join_pc - 1;
    let barsync_pc = init_join_pc + 1;
    if !matches!(
        lines[init_fence_pc],
        FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster }
    )
        || !matches!(lines[init_join_pc], FlatPtxLine::Label { .. })
        || !matches!(
        lines[barsync_pc],
        FlatPtxLine::Inst { inst: KernelInst::BarSync }
    ) {
        return None;
    }
    let br_saved = cur_br.clone_file();
    sym_at.push(cur_br);
    let mut cur = br_saved.clone_file();
    let mut init_sites: Vec<PfInitSite> = Vec::new();
    let stgs = lay.stages as usize;
    let mut seen_full: Vec<bool> = Vec::new();
    let mut seen_empty: Vec<bool> = Vec::new();
    let mut s0: usize = 0;
    while s0 < stgs
        invariant
            0 <= s0 <= stgs,
            seen_full@.len() == s0 && seen_empty@.len() == s0,
            forall|k: int| 0 <= k < s0 ==> !seen_full@[k] && !seen_empty@[k],
        decreases stgs - s0,
    {
        seen_full.push(false);
        seen_empty.push(false);
        s0 += 1;
    }
    let mut seen_epi: bool = false;
    let mut pc: usize = init_br_pc + 1;
    proof {
        reveal(pf_init_pure_except);
    }
    while pc < init_fence_pc
        invariant
            init_br_pc < pc <= init_fence_pc < init_join_pc < barsync_pc < lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            pf_sym_dims_ok(br_saved, p),
            br_saved.r@ == sym_at@[init_br_pc as int].r@ && br_saved.rd@
                == sym_at@[init_br_pc as int].rd@ && br_saved.p@ == sym_at@[init_br_pc as int].p@
                && br_saved.f@ == sym_at@[init_br_pc as int].f@,
            pc == init_br_pc + 1 ==> pf_sym_subsumes(sym_at@[init_br_pc as int], cur),
            pc > init_br_pc + 1 ==> pf_sym_subsumes(
                sym_at@[init_br_pc as int],
                sym_at@[init_br_pc as int + 1],
            ),
            forall|k: int| 0 <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            forall|i: int| 0 <= i < p.reg_r_count ==> sym_at@[0].r@[i] == PfSymU32::Unknown,
            forall|i: int| 0 <= i < p.reg_rd_count ==> sym_at@[0].rd@[i] == PfSymU64::Unknown,
            forall|i: int| 0 <= i < p.reg_p_count ==> sym_at@[0].p@[i] == PfSymPred::Unknown,
            forall|i: int| 0 <= i < p.reg_f_count ==> sym_at@[0].f@[i] == PfSymF32::Unknown,
            forall|q: int|
                0 <= q < init_br_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sym_at@[q],
                    sym_at@[q + 1],
                ),
            (init_br_pred.id as int) < sym_at@[init_br_pc as int].p@.len(),
            sym_at@[init_br_pc as int].p@[init_br_pred.id as int] == PfSymPred::IsLeader,
            seen_full@.len() == stgs && seen_empty@.len() == stgs && stgs == lay.stages as usize
                && 2 <= lay.stages <= 16,
            forall|i: int, j: int|
                0 <= i < j < init_sites@.len() ==> init_sites@[i].pc < init_sites@[j].pc,
            forall|i: int|
                0 <= i < init_sites@.len() ==> {
                    let st = #[trigger] init_sites@[i];
                    let (reg, off, exp) = if st.is_epi {
                        (lay.epi_bar_region->Some_0, 0u32, lay.num_threads)
                    } else if st.is_full {
                        (lay.full_region, (st.slot * 8) as u32, 1u32)
                    } else {
                        (lay.empty_region, (st.slot * 8) as u32, lay.num_threads)
                    };
                    &&& init_br_pc < st.pc < pc
                    &&& (st.is_epi ==> lay.is_tma_epi() && seen_epi)
                    &&& (!st.is_epi ==> st.slot < lay.stages && (if st.is_full {
                        seen_full@[st.slot as int]
                    } else {
                        seen_empty@[st.slot as int]
                    }))
                    &&& lines@[st.pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierInit {
                            target: st.target,
                            expected_arrivals: exp,
                        },
                    })
                    &&& pf_mbar_matches(sym_at@[st.pc as int], st.target, reg, 0, 0, off)
                    &&& pf_sym_subsumes(
                        sym_at@[st.pc as int],
                        if st.pc + 1 == pc {
                            cur
                        } else {
                            sym_at@[st.pc as int + 1]
                        },
                    )
                },
            seen_epi ==> lay.is_tma_epi() && (exists|i: int|
                0 <= i < init_sites@.len() && init_sites@[i].is_epi),
            forall|si: u32|
                #![trigger pf_init_slot_present(init_sites@, true, si)]
                #![trigger pf_init_slot_present(init_sites@, false, si)]
                #![trigger seen_full@[si as int]]
                #![trigger seen_empty@[si as int]]
                (si as nat) < stgs ==> (seen_full@[si as int] ==> pf_init_slot_present(
                    init_sites@,
                    true,
                    si,
                )) && (seen_empty@[si as int] ==> pf_init_slot_present(init_sites@, false, si)),
            forall|i: int, j: int|
                0 <= i < j < init_sites@.len() ==> !(init_sites@[i].is_epi && init_sites@[j].is_epi)
                    && (init_sites@[i].is_epi != init_sites@[j].is_epi || init_sites@[i].is_full
                    != init_sites@[j].is_full || init_sites@[i].slot != init_sites@[j].slot),
            pf_init_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                init_sites@,
                init_br_pc as int,
                pc as int,
                cur,
            ),
        decreases init_fence_pc - pc,
    {
        if let FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { target, expected_arrivals } } =
            lines[pc] {
            let ghost old_sites = init_sites@;
            let ghost old_epi = seen_epi;
            let ghost old_full = seen_full@;
            let ghost old_empty = seen_empty@;
            let site = pf_match_init_site(
                lay,
                &cur,
                pc,
                target,
                expected_arrivals,
                &mut seen_epi,
                &mut seen_full,
                &mut seen_empty,
            )?;
            let next = cur.clone_file();
            proof {
                lemma_init_pure_push_site(
                    l,
                    *env,
                    PfScanPrefix { lines: lines@, sa: sym_at@, lo: init_br_pc, pc, cur },
                    init_sites@,
                    site,
                    next,
                );
            }
            init_sites.push(site);
            proof {
                if site.is_epi {
                    assert(init_sites@[init_sites@.len() - 1].is_epi);
                } else if old_epi {
                    let wi = choose|i: int| 0 <= i < old_sites.len() && old_sites[i].is_epi;
                    assert(init_sites@[wi] == old_sites[wi]);
                }
                assert forall|si: u32|
                    #![trigger pf_init_slot_present(init_sites@, true, si)]
                    #![trigger pf_init_slot_present(init_sites@, false, si)]
                    #![trigger seen_full@[si as int]]
                    #![trigger seen_empty@[si as int]]
                    (si as nat) < stgs implies (seen_full@[si as int] ==> pf_init_slot_present(
                    init_sites@,
                    true,
                    si,
                )) && (seen_empty@[si as int] ==> pf_init_slot_present(init_sites@, false, si)) by {
                    if seen_full@[si as int] {
                        if !site.is_epi && site.is_full && site.slot == si {
                            assert(init_sites@[old_sites.len() as int] == site);
                        } else {
                            assert(old_full[si as int]);
                            assert(pf_init_slot_present(old_sites, true, si));
                            let wi = choose|i: int|
                                0 <= i < old_sites.len() && !old_sites[i].is_epi
                                    && old_sites[i].is_full && old_sites[i].slot == si;
                            assert(init_sites@[wi] == old_sites[wi]);
                        }
                    }
                    if seen_empty@[si as int] {
                        if !site.is_epi && !site.is_full && site.slot == si {
                            assert(init_sites@[old_sites.len() as int] == site);
                        } else {
                            assert(old_empty[si as int]);
                            assert(pf_init_slot_present(old_sites, false, si));
                            let wi = choose|i: int|
                                0 <= i < old_sites.len() && !old_sites[i].is_epi
                                    && !old_sites[i].is_full && old_sites[i].slot == si;
                            assert(init_sites@[wi] == old_sites[wi]);
                        }
                    }
                }
            }
            sym_at.push(cur);
            cur = next;
        } else {
            let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
            proof {
                reveal(pf_pure_line_ok);
                lemma_init_pure_push_pure(
                    l,
                    *env,
                    PfScanPrefix { lines: lines@, sa: sym_at@, lo: init_br_pc, pc, cur },
                    init_sites@,
                    next,
                );
            }
            sym_at.push(cur);
            cur = next;
        }
        pc += 1;
    }
    let expected_n: usize = 2 * stgs + if lay.epi_bar_region.is_some() {
        1
    } else {
        0
    };
    if init_sites.len() != expected_n || (lay.epi_bar_region.is_some() && !seen_epi) {
        return None;
    }
    let mut si: usize = 0;
    while si < stgs
        invariant
            0 <= si <= stgs,
            seen_full@.len() == stgs && seen_empty@.len() == stgs,
            forall|k: int| 0 <= k < si ==> seen_full@[k] && seen_empty@[k],
        decreases stgs - si,
    {
        if !seen_full[si] || !seen_empty[si] {
            return None;
        }
        si += 1;
    }
    let join_sym = pf_sym_meet(&br_saved, &cur);
    let bar_sym = join_sym.clone_file();
    let after_bar = join_sym.clone_file();
    sym_at.push(cur);
    sym_at.push(join_sym);
    sym_at.push(bar_sym);
    let out = PfInitOut {
        init_br_pc,
        init_br_pred,
        init_sites,
        init_fence_pc,
        init_join_pc,
        barsync_pc,
        cur_after_bar: after_bar,
    };
    proof {
        reveal(pf_pure_line_ok);
        reveal(pf_init_pure_except);
        reveal(pf_init_prefix_ctrl);
        reveal(pf_init_prefix_sites);
        assert(pf_sym_subsumes(sym_at@[init_br_pc as int], sym_at@[init_join_pc as int]));
        assert(pf_pure_line_ok(
            l,
            *env,
            lines@[init_join_pc as int],
            sym_at@[init_join_pc as int],
            sym_at@[barsync_pc as int],
        ));
    }
    Some(out)
}

} // verus!
