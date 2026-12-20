//! Verified executable single-K-step (`ks in 0..4`) Blackwell MMA extractor:
//! 4 `LdMatrixX4B16`, 8 `MmaSyncBf16M16N8K16`, and 4 non-clobber register scans,
//! with separated opaque site/pure preservation helpers for fast SMT.
pub use super::prefetch_extract_mma_inv::*;
use super::prefetch_extract_mma_sites::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

fn pf_extract_mma_kstep_lds(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    ld_sites: &mut Vec<PfLdSite>,
    mma_sites: &Vec<PfMmaSite>,
    acc_regs: &Vec<RegF32>,
    ks: u32,
    body_lo: usize,
    pc_in: usize,
    lim: usize,
    cur_in: PfSymFile,
) -> (out: Option<(usize, PfSymFile)>)
    requires
        ks < 4 && body_lo <= pc_in <= lim <= lines@.len() <= usize::MAX,
        old(sym_at)@.len() == pc_in,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
        old(ld_sites)@.len() == 4 * (ks as int) && mma_sites@.len() == 8 * (ks as int),
        pf_mma_sites_inv(
            *lay,
            lines@,
            old(sym_at)@,
            acc_regs@,
            old(ld_sites)@,
            mma_sites@,
            body_lo,
            pc_in,
            cur_in,
        ),
        pf_mma_pure_except(
            l,
            *env,
            lines@,
            old(sym_at)@,
            old(ld_sites)@,
            mma_sites@,
            body_lo as int,
            pc_in as int,
            cur_in,
        ),
    ensures
        out is Some ==> {
            let (pc_out, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            let lds = final(ld_sites)@;
            &&& body_lo <= pc_in < pc_out <= lim && sa.len() == pc_out
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < pc_in ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| pc_in <= k < pc_out ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[pc_in as int] == cur_in && lds.len() == 4 * (ks as int) + 4
            &&& (forall|i: int| 0 <= i < 4 * (ks as int) ==> lds[i] == old(ld_sites)@[i])
            &&& pf_mma_sites_inv(
                *lay,
                lines@,
                sa,
                acc_regs@,
                lds,
                mma_sites@,
                body_lo,
                pc_out,
                cur_out,
            )
            &&& pf_mma_pure_except(
                l,
                *env,
                lines@,
                sa,
                lds,
                mma_sites@,
                body_lo as int,
                pc_out as int,
                cur_out,
            )
        },
{
    let mut pc = pc_in;
    let mut cur = cur_in;
    let mut p_idx: u32 = 0;
    while p_idx < 4
        invariant
            0 <= p_idx <= 4 && ks < 4,
            body_lo <= pc_in <= pc <= lim <= lines@.len() <= usize::MAX,
            old(sym_at)@.len() == pc_in && sym_at@.len() == pc,
            old(ld_sites)@.len() == 4 * (ks as int) && mma_sites@.len() == 8 * (ks as int),
            pf_sym_dims_ok(cur, p),
            acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
            forall|k: int| 0 <= k < pc_in ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| pc_in <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            p_idx == 0 ==> pc == pc_in && cur == cur_in,
            p_idx > 0 ==> pc_in < pc && sym_at@[pc_in as int] == cur_in,
            ld_sites@.len() == 4 * (ks as int) + (p_idx as int),
            forall|i: int| 0 <= i < 4 * (ks as int) ==> ld_sites@[i] == old(ld_sites)@[i],
            pf_mma_sites_inv(
                *lay,
                lines@,
                sym_at@,
                acc_regs@,
                ld_sites@,
                mma_sites@,
                body_lo,
                pc,
                cur,
            ),
            pf_mma_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                ld_sites@,
                mma_sites@,
                body_lo as int,
                pc as int,
                cur,
            ),
        decreases 4 - p_idx,
    {
        if pc >= lim {
            return None;
        }
        let ghost sa_b = sym_at@;
        let ghost cur_b = cur;
        let (ld, next_c) = pf_extract_one_ld(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            cur,
            ks,
            p_idx,
            pc,
            lim,
        )?;
        proof {
            let step = PfScanStep {
                lines: lines@,
                before: sa_b,
                after: sym_at@,
                lo: body_lo,
                pc,
                cur: cur_b,
                next: next_c,
            };
            lemma_mma_sites_push_ld(*lay, step, acc_regs@, ld_sites@, mma_sites@, ld);
            lemma_mma_pure_push_ld(l, *env, step, ld_sites@, mma_sites@, ld);
        }
        ld_sites.push(ld);
        cur = next_c;
        pc = ld.pc + 1;
        p_idx += 1;
    }
    Some((pc, cur))
}

/// Extract one K-step (`ks in 0..4`): 4 `LdMatrixX4B16`, 8 `MmaSyncBf16M16N8K16`, and 4 non-clobber scans.
pub(super) fn pf_extract_mma_kstep(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    ld_sites: &mut Vec<PfLdSite>,
    mma_sites: &mut Vec<PfMmaSite>,
    acc_regs: &Vec<RegF32>,
    ks: u32,
    body_lo: usize,
    pc_in: usize,
    lim: usize,
    cur_in: PfSymFile,
) -> (out: Option<(usize, PfSymFile)>)
    requires
        ks < 4 && body_lo <= pc_in <= lim <= lines@.len() <= usize::MAX,
        old(sym_at)@.len() == pc_in,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
        old(ld_sites)@.len() == 4 * (ks as int) && old(mma_sites)@.len() == 8 * (ks as int),
        pf_mma_sites_inv(
            *lay,
            lines@,
            old(sym_at)@,
            acc_regs@,
            old(ld_sites)@,
            old(mma_sites)@,
            body_lo,
            pc_in,
            cur_in,
        ),
        pf_mma_pure_except(
            l,
            *env,
            lines@,
            old(sym_at)@,
            old(ld_sites)@,
            old(mma_sites)@,
            body_lo as int,
            pc_in as int,
            cur_in,
        ),
    ensures
        out is Some ==> {
            let (pc_out, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            let lds = final(ld_sites)@;
            let mmas = final(mma_sites)@;
            &&& body_lo <= pc_in < pc_out <= lim && sa.len() == pc_out
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < pc_in ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| pc_in <= k < pc_out ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[pc_in as int] == cur_in
            &&& lds.len() == 4 * (ks as int) + 4 && mmas.len() == 8 * (ks as int) + 8
            &&& (forall|i: int| 0 <= i < 4 * (ks as int) ==> lds[i] == old(ld_sites)@[i])
            &&& (forall|i: int| 0 <= i < 8 * (ks as int) ==> mmas[i] == old(mma_sites)@[i])
            &&& mmas[8 * (ks as int) + 7].pc + 1 == pc_out
            &&& pf_mma_sites_inv(*lay, lines@, sa, acc_regs@, lds, mmas, body_lo, pc_out, cur_out)
            &&& pf_mma_pure_except(
                l,
                *env,
                lines@,
                sa,
                lds,
                mmas,
                body_lo as int,
                pc_out as int,
                cur_out,
            )
            &&& (forall|pi: int, q: int, j: int|
                #![trigger lds[4 * (ks as int) + pi].dst_r4[j], lines@[q]]
                0 <= pi < 4 && 0 <= j < 4 && lds[4 * (ks as int) + pi].pc < q < mmas[8 * (ks as int)
                    + 7].pc ==> {
                    let rid = lds[4 * (ks as int) + pi].dst_r4[j].id;
                    match lines@[q] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                })
        },
{
    let (pc_lds, cur_lds) = pf_extract_mma_kstep_lds(
        p,
        l,
        lay,
        env,
        lines,
        sym_at,
        ld_sites,
        mma_sites,
        acc_regs,
        ks,
        body_lo,
        pc_in,
        lim,
        cur_in,
    )?;
    let ghost sa_after_lds = sym_at@;
    let mut pc = pc_lds;
    let mut cur = cur_lds;
    let mut sub: u32 = 0;
    while sub < 8
        invariant
            0 <= sub <= 8 && ks < 4,
            body_lo <= pc_in < pc_lds <= pc <= lim <= lines@.len() <= usize::MAX,
            old(sym_at)@.len() == pc_in && sa_after_lds.len() == pc_lds && sym_at@.len() == pc,
            old(mma_sites)@.len() == 8 * (ks as int),
            pf_sym_dims_ok(cur, p),
            acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
            forall|k: int| 0 <= k < pc_in ==> sa_after_lds[k] == old(sym_at)@[k],
            forall|k: int| pc_in <= k < pc_lds ==> pf_sym_dims_ok(#[trigger] sa_after_lds[k], p),
            sa_after_lds[pc_in as int] == cur_in,
            forall|k: int| 0 <= k < pc_lds ==> sym_at@[k] == sa_after_lds[k],
            forall|k: int| pc_lds <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            ld_sites@.len() == 4 * (ks as int) + 4 && mma_sites@.len() == 8 * (ks as int) + (
            sub as int),
            forall|i: int| 0 <= i < 8 * (ks as int) ==> mma_sites@[i] == old(mma_sites)@[i],
            sub > 0 ==> mma_sites@[8 * (ks as int) + (sub as int) - 1].pc + 1 == pc,
            pf_mma_sites_inv(
                *lay,
                lines@,
                sym_at@,
                acc_regs@,
                ld_sites@,
                mma_sites@,
                body_lo,
                pc,
                cur,
            ),
            pf_mma_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                ld_sites@,
                mma_sites@,
                body_lo as int,
                pc as int,
                cur,
            ),
        decreases 8 - sub,
    {
        if pc >= lim {
            return None;
        }
        let mp = (sub / 4) as usize;
        let np = (sub % 4) as usize;
        let a_ld = ld_sites[(4 * ks) as usize + mp];
        let b_ld = ld_sites[(4 * ks) as usize + 2 + (np / 2)];
        let ghost sa_b = sym_at@;
        let ghost cur_b = cur;
        let (mm, next_c) = pf_extract_one_mma(
            p,
            l,
            env,
            lines,
            sym_at,
            acc_regs,
            a_ld,
            b_ld,
            cur,
            ks,
            sub,
            pc,
            lim,
        )?;
        proof {
            assert(pf_mma_a_idx(mma_sites@.len() as int) == 4 * (ks as int) + (mp as int)
                && pf_mma_b_idx(mma_sites@.len() as int) == 4 * (ks as int) + 2 + ((np as int) / 2))
                by {
                reveal(pf_mma_a_idx);
                reveal(pf_mma_b_idx);
            }
            let step = PfScanStep {
                lines: lines@,
                before: sa_b,
                after: sym_at@,
                lo: body_lo,
                pc,
                cur: cur_b,
                next: next_c,
            };
            lemma_mma_sites_push_mma(*lay, step, acc_regs@, ld_sites@, mma_sites@, mm);
            lemma_mma_pure_push_mma(l, *env, step, ld_sites@, mma_sites@, mm);
        }
        mma_sites.push(mm);
        cur = next_c;
        pc = mm.pc + 1;
        sub += 1;
    }
    let hi_mm = mma_sites[(8 * ks + 7) as usize].pc;
    proof {
        assert forall|k: int| 0 <= k < pc_in implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == sa_after_lds[k]);
        }
        assert forall|k: int| pc_in <= k < pc implies pf_sym_dims_ok(#[trigger] sym_at@[k], p) by {
            if k < pc_lds {
                assert(sym_at@[k] == sa_after_lds[k]);
            }
        }
        assert(sym_at@[pc_in as int] == sa_after_lds[pc_in as int]);
        lemma_mma_kstep_lds_before_hi(
            *lay,
            PfScanPrefix { lines: lines@, sa: sym_at@, lo: body_lo, pc, cur },
            acc_regs@,
            ld_sites@,
            mma_sites@,
            ks,
        );
    }
    let mut pi: usize = 0;
    while pi < 4
        invariant
            0 <= pi <= 4 && ks < 4,
            ld_sites@.len() == 4 * (ks as int) + 4 && mma_sites@.len() == 8 * (ks as int) + 8,
            hi_mm == mma_sites@[8 * (ks as int) + 7].pc < lines@.len(),
            forall|j: int| 0 <= j < 4 ==> (#[trigger] ld_sites@[4 * (ks as int) + j]).pc < hi_mm,
            forall|pi0: int, q: int, j: int|
                #![trigger ld_sites@[4 * (ks as int) + pi0].dst_r4[j], lines@[q]]
                0 <= pi0 < pi && 0 <= j < 4 && ld_sites@[4 * (ks as int) + pi0].pc < q < hi_mm ==> {
                    let rid = ld_sites@[4 * (ks as int) + pi0].dst_r4[j].id;
                    match lines@[q] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                        _ => true,
                    }
                },
        decreases 4 - pi,
    {
        let ld = ld_sites[(4 * ks) as usize + pi];
        if !pf_check_no_write_r_range(lines, ld.pc, hi_mm, ld.dst_r4[0].id)
            || !pf_check_no_write_r_range(lines, ld.pc, hi_mm, ld.dst_r4[1].id)
            || !pf_check_no_write_r_range(lines, ld.pc, hi_mm, ld.dst_r4[2].id)
            || !pf_check_no_write_r_range(lines, ld.pc, hi_mm, ld.dst_r4[3].id) {
            return None;
        }
        pi += 1;
    }
    Some((pc, cur))
}

} // verus!
