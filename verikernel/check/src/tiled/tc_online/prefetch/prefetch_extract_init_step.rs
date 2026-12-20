//! Scan to the leader branch and extend the initialization sites and pure lines.
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Helper: step pure lines from `start` until the first `BranchIf { negated: true, .. }`.
pub(super) fn pf_step_until_branch_if(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
) -> (out: Option<(usize, Pred, usize, PfSymFile)>)
    requires
        start < lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let (br_pc, pred, join_pc, cur_br) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= br_pc < join_pc < lines@.len()
            &&& sa.len() == br_pc
            &&& pf_sym_dims_ok(cur_br, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < br_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (start < br_pc ==> sa[start as int] == cur_in)
            &&& (start == br_pc ==> cur_br == cur_in)
            &&& (forall|pc: int|
                start <= pc < br_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    if pc + 1 == br_pc {
                        cur_br
                    } else {
                        sa[pc + 1]
                    },
                ))
            &&& pf_branch_if_neg(lines@, br_pc as int, pred, join_pc as int)
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lines.len()
        invariant
            start <= pc <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            start < pc ==> sym_at@[start as int] == cur_in,
            start == pc ==> cur == cur_in,
            forall|q: int|
                start <= q < pc ==> pf_pure_line_ok(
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
        if let FlatPtxLine::BranchIf { pred, negated: true, target_label } = lines[pc] {
            let join_pc = pf_find_label(lines, target_label)?;
            if join_pc <= pc {
                return None;
            }
            return Some((pc, pred, join_pc, cur));
        }
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    None
}

#[verifier::opaque]
pub(super) open spec fn pf_init_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    sites: Seq<PfInitSite>,
    lo: int,
    hi: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo < q < hi && !(exists|i: int| 0 <= i < sites.len() && #[trigger] sites[i].pc == q)
            ==> pf_pure_line_ok(
            l,
            env,
            lines[q],
            sa[q],
            if q + 1 == hi {
                cur
            } else {
                sa[q + 1]
            },
        )
}

pub(super) proof fn lemma_init_pure_push_site(
    l: &CoreLaunch,
    env: PfSymEnv,
    pre: PfScanPrefix,
    sites: Seq<PfInitSite>,
    site: PfInitSite,
    next: PfSymFile,
)
    requires
        pre.lo < pre.pc && pre.sa.len() == pre.pc && site.pc == pre.pc,
        pf_init_pure_except(
            l,
            env,
            pre.lines,
            pre.sa,
            sites,
            pre.lo as int,
            pre.pc as int,
            pre.cur,
        ),
    ensures
        pf_init_pure_except(
            l,
            env,
            pre.lines,
            pre.sa.push(pre.cur),
            sites.push(site),
            pre.lo as int,
            pre.pc + 1,
            next,
        ),
{
    reveal(pf_init_pure_except);
    let sa2 = pre.sa.push(pre.cur);
    let sites2 = sites.push(site);
    assert forall|q: int|
        pre.lo < q < pre.pc + 1 && !(exists|i: int|
            0 <= i < sites2.len() && #[trigger] sites2[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        pre.lines[q],
        sa2[q],
        if q + 1 == pre.pc + 1 {
            next
        } else {
            sa2[q + 1]
        },
    ) by {
        if q == pre.pc {
            assert(sites2[sites.len() as int].pc == pre.pc);
        } else {
            assert(!(exists|i: int| 0 <= i < sites.len() && #[trigger] sites[i].pc == q)) by {
                if exists|i: int| 0 <= i < sites.len() && #[trigger] sites[i].pc == q {
                    let i = choose|i: int| 0 <= i < sites.len() && #[trigger] sites[i].pc == q;
                    assert(sites2[i].pc == q);
                }
            }
            assert(sa2[q] == pre.sa[q]);
            if q + 1 == pre.pc {
                assert(sa2[q + 1] == pre.cur);
            } else {
                assert(sa2[q + 1] == pre.sa[q + 1]);
            }
        }
    }
}

pub(super) proof fn lemma_init_pure_push_pure(
    l: &CoreLaunch,
    env: PfSymEnv,
    pre: PfScanPrefix,
    sites: Seq<PfInitSite>,
    next: PfSymFile,
)
    requires
        pre.lo < pre.pc && pre.sa.len() == pre.pc,
        pf_init_pure_except(
            l,
            env,
            pre.lines,
            pre.sa,
            sites,
            pre.lo as int,
            pre.pc as int,
            pre.cur,
        ),
        pf_pure_line_ok(l, env, pre.lines[pre.pc as int], pre.cur, next),
    ensures
        pf_init_pure_except(
            l,
            env,
            pre.lines,
            pre.sa.push(pre.cur),
            sites,
            pre.lo as int,
            pre.pc + 1,
            next,
        ),
{
    reveal(pf_init_pure_except);
    let sa2 = pre.sa.push(pre.cur);
    assert forall|q: int|
        pre.lo < q < pre.pc + 1 && !(exists|i: int|
            0 <= i < sites.len() && #[trigger] sites[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        pre.lines[q],
        sa2[q],
        if q + 1 == pre.pc + 1 {
            next
        } else {
            sa2[q + 1]
        },
    ) by {
        if q < pre.pc {
            assert(sa2[q] == pre.sa[q]);
            if q + 1 == pre.pc {
                assert(sa2[q + 1] == pre.cur);
            } else {
                assert(sa2[q + 1] == pre.sa[q + 1]);
            }
        }
    }
}

/// Classify and claim one `MbarrierInit` instruction against unseen `(epi, full[s], empty[s])`.
pub(super) fn pf_match_init_site(
    lay: &PrefetchLayout,
    cur: &PfSymFile,
    pc: usize,
    target: MbarTarget,
    expected_arrivals: u32,
    seen_epi: &mut bool,
    seen_full: &mut Vec<bool>,
    seen_empty: &mut Vec<bool>,
) -> (out: Option<PfInitSite>)
    requires
        2 <= lay.stages <= 16,
        old(seen_full)@.len() == lay.stages as usize,
        old(seen_empty)@.len() == lay.stages as usize,
    ensures
        final(seen_full)@.len() == lay.stages as usize,
        final(seen_empty)@.len() == lay.stages as usize,
        out is Some ==> {
            let st = out->Some_0;
            let (reg, off, exp) = if st.is_epi {
                (lay.epi_bar_region->Some_0, 0u32, lay.num_threads)
            } else if st.is_full {
                (lay.full_region, (st.slot * 8) as u32, 1u32)
            } else {
                (lay.empty_region, (st.slot * 8) as u32, lay.num_threads)
            };
            &&& st.pc == pc && st.target == target && expected_arrivals == exp
            &&& (st.is_epi ==> lay.is_tma_epi() && !*old(seen_epi) && *final(seen_epi))
            &&& (!st.is_epi ==> *final(seen_epi) == *old(seen_epi) && st.slot < lay.stages)
            &&& (!st.is_epi && st.is_full ==> !old(seen_full)@[st.slot as int]
                && final(seen_full)@[st.slot as int])
            &&& (!st.is_epi && !st.is_full ==> !old(seen_empty)@[st.slot as int]
                && final(seen_empty)@[st.slot as int])
            &&& (forall|k: int|
                0 <= k < lay.stages ==> (st.is_epi || !st.is_full || k != st.slot as int)
                    ==> final(seen_full)@[k] == old(seen_full)@[k])
            &&& (forall|k: int|
                0 <= k < lay.stages ==> (st.is_epi || st.is_full || k != st.slot as int)
                    ==> final(seen_empty)@[k] == old(seen_empty)@[k])
            &&& pf_mbar_matches(*cur, st.target, reg, 0, 0, off)
        },
{
    if let Some(eb) = lay.epi_bar_region {
        if !*seen_epi && expected_arrivals == lay.num_threads && pf_check_mbar(
            cur,
            target,
            eb,
            0,
            0,
            0,
        ) {
            *seen_epi = true;
            return Some(PfInitSite { pc, is_epi: true, is_full: false, slot: 0, target });
        }
    }
    let mut si: u32 = 0;
    while si < lay.stages
        invariant
            0 <= si <= lay.stages <= 16,
            seen_full@.len() == lay.stages as usize && seen_empty@.len() == lay.stages as usize,
            seen_full@ == old(seen_full)@ && seen_empty@ == old(seen_empty)@ && *seen_epi == *old(
                seen_epi,
            ),
        decreases lay.stages - si,
    {
        if expected_arrivals == 1 && !seen_full[si as usize] && pf_check_mbar(
            cur,
            target,
            lay.full_region,
            0,
            0,
            si * 8,
        ) {
            seen_full.set(si as usize, true);
            return Some(PfInitSite { pc, is_epi: false, is_full: true, slot: si, target });
        }
        if expected_arrivals == lay.num_threads && !seen_empty[si as usize] && pf_check_mbar(
            cur,
            target,
            lay.empty_region,
            0,
            0,
            si * 8,
        ) {
            seen_empty.set(si as usize, true);
            return Some(PfInitSite { pc, is_epi: false, is_full: false, slot: si, target });
        }
        si += 1;
    }
    None
}

} // verus!
