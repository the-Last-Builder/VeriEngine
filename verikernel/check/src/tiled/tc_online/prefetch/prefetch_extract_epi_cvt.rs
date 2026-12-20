//! Verified executable Hopper TMA epilogue `CvtRnBf16x2F32` + `StMatrixX4B16`
//! loop driver (`pf_extract_epi_cvt_st`), using an opaque site-bundle invariant
//! (`pf_epi_cvt_sites_inv`) to keep SMT fast across all `4 * n_blks` chunks.
pub use super::prefetch_extract_epi_cvt_inv::*;
use super::prefetch_extract_epi_cvt_step::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Output of `pf_extract_epi_cvt_st`.
pub(super) struct PfEpiCvtOut {
    pub cvt_sites: Vec<PfCvtSite>,
    pub st_sites: Vec<PfStSite>,
    pub epi_fence_pc: usize,
    pub cur_at_fence: PfSymFile,
}

/// Extract `4 * n_blks` `Cvt`x4 + `StMatrix` chunks and scan to `FenceProxyAsyncSharedCta`.
pub(super) fn pf_extract_epi_cvt_st(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    epi_lo: usize,
    cur_in: PfSymFile,
) -> (out: Option<PfEpiCvtOut>)
    requires
        epi_lo < lines@.len(),
        old(sym_at)@.len() == epi_lo,
        pf_sym_dims_ok(cur_in, p),
        1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576,
        acc_regs@.len() == 32 * (lay.n_blks as int) && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let o = out->Some_0;
            let sa = final(sym_at)@;
            let nb = lay.n_blks as int;
            &&& epi_lo < o.epi_fence_pc < lines@.len()
            &&& sa.len() == o.epi_fence_pc
            &&& pf_sym_dims_ok(o.cur_at_fence, p)
            &&& (forall|k: int| 0 <= k < epi_lo ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                epi_lo <= k < o.epi_fence_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[epi_lo as int] == cur_in
            &&& o.cvt_sites@.len() == 16 * nb && o.st_sites@.len() == 4 * nb
            &&& (forall|sc: int|
                0 <= sc < 4 * nb ==> {
                    let st = #[trigger] o.st_sites@[sc];
                    &&& epi_lo <= st.pc < o.epi_fence_pc
                    &&& (sc > 0 ==> o.st_sites@[sc - 1].pc < st.pc)
                    &&& pf_st_site_ok(
                        *lay,
                        lines@,
                        sa,
                        st,
                        sc,
                        epi_lo,
                        o.epi_fence_pc,
                        if st.pc + 1 == o.epi_fence_pc {
                            o.cur_at_fence
                        } else {
                            sa[st.pc as int + 1]
                        },
                    )
                    &&& (forall|ri: int|
                        0 <= ri < 4 ==> {
                            let cv = #[trigger] o.cvt_sites@[4 * sc + ri];
                            &&& (sc > 0 ==> o.st_sites@[sc - 1].pc < cv.pc)
                            &&& cv.pc < st.pc
                            &&& (ri > 0 ==> o.cvt_sites@[4 * sc + ri - 1].pc < cv.pc)
                            &&& cv.dst_r == st.vals_r4[ri]
                            &&& pf_cvt_site_ok(
                                lines@,
                                sa,
                                acc_regs@,
                                cv,
                                sc,
                                ri,
                                epi_lo,
                                o.epi_fence_pc,
                                sa[cv.pc as int + 1],
                            )
                            &&& (forall|pc2: int|
                                cv.pc < pc2 < st.pc ==> match #[trigger] lines@[pc2] {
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
                    *env,
                    lines@[pc],
                    sa[pc],
                    if pc + 1 == o.epi_fence_pc {
                        o.cur_at_fence
                    } else {
                        sa[pc + 1]
                    },
                ))
            &&& lines@[o.epi_fence_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::FenceProxyAsyncSharedCta,
            })
        },
{
    let n_chunks = (4 * lay.n_blks) as usize;
    let mut cvt_sites: Vec<PfCvtSite> = Vec::with_capacity(4 * n_chunks);
    let mut st_sites: Vec<PfStSite> = Vec::with_capacity(n_chunks);
    let mut pc = epi_lo;
    let mut cur = cur_in;
    let mut sc: usize = 0;
    proof {
        assert(pf_epi_cvt_sites_inv(
            *lay,
            lines@,
            sym_at@,
            acc_regs@,
            cvt_sites@,
            st_sites@,
            epi_lo,
            pc,
            cur,
        )) by {
            reveal(pf_epi_cvt_sites_inv);
        }
        assert(pf_epi_cvt_pure_except(
            l,
            *env,
            lines@,
            sym_at@,
            cvt_sites@,
            st_sites@,
            epi_lo as int,
            pc as int,
            cur,
        )) by {
            reveal(pf_epi_cvt_pure_except);
        }
    }
    while sc < n_chunks
        invariant
            0 <= sc <= n_chunks == 4 * (lay.n_blks as usize) <= 16,
            1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576,
            acc_regs@.len() == 32 * (lay.n_blks as int) && p.reg_f_count <= u32::MAX,
            epi_lo <= pc <= lines@.len(),
            old(sym_at)@.len() == epi_lo && sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < epi_lo ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| epi_lo <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            sc == 0 ==> pc == epi_lo && cur == cur_in,
            sc > 0 ==> epi_lo < pc && sym_at@[epi_lo as int] == cur_in,
            cvt_sites@.len() == 4 * sc && st_sites@.len() == sc,
            pf_epi_cvt_sites_inv(
                *lay,
                lines@,
                sym_at@,
                acc_regs@,
                cvt_sites@,
                st_sites@,
                epi_lo,
                pc,
                cur,
            ),
            pf_epi_cvt_pure_except(
                l,
                *env,
                lines@,
                sym_at@,
                cvt_sites@,
                st_sites@,
                epi_lo as int,
                pc as int,
                cur,
            ),
        decreases n_chunks - sc,
    {
        let mut ri: usize = 0;
        while ri < 4
            invariant
                0 <= ri <= 4 && sc < n_chunks == 4 * (lay.n_blks as usize) <= 16,
                1 <= lay.n_blks <= 4 && lay.epi_off <= 1048576,
                acc_regs@.len() == 32 * (lay.n_blks as int) && p.reg_f_count <= u32::MAX,
                epi_lo <= pc <= lines@.len(),
                old(sym_at)@.len() == epi_lo && sym_at@.len() == pc,
                pf_sym_dims_ok(cur, p),
                forall|k: int| 0 <= k < epi_lo ==> sym_at@[k] == old(sym_at)@[k],
                forall|k: int| epi_lo <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
                (sc == 0 && ri == 0) ==> pc == epi_lo && cur == cur_in,
                (sc > 0 || ri > 0) ==> epi_lo < pc && sym_at@[epi_lo as int] == cur_in,
                cvt_sites@.len() == 4 * sc + ri && st_sites@.len() == sc,
                pf_epi_cvt_sites_inv(
                    *lay,
                    lines@,
                    sym_at@,
                    acc_regs@,
                    cvt_sites@,
                    st_sites@,
                    epi_lo,
                    pc,
                    cur,
                ),
                pf_epi_cvt_pure_except(
                    l,
                    *env,
                    lines@,
                    sym_at@,
                    cvt_sites@,
                    st_sites@,
                    epi_lo as int,
                    pc as int,
                    cur,
                ),
            decreases 4 - ri,
        {
            if pc >= lines.len() {
                return None;
            }
            let ghost sa_b = sym_at@;
            let ghost cur_b = cur;
            let (cv, next_c) = pf_extract_one_cvt(
                p,
                l,
                env,
                lines,
                sym_at,
                acc_regs,
                cur,
                sc,
                ri,
                epi_lo,
                pc,
            )?;
            proof {
                let step = PfScanStep {
                    lines: lines@,
                    before: sa_b,
                    after: sym_at@,
                    lo: epi_lo,
                    pc,
                    cur: cur_b,
                    next: next_c,
                };
                lemma_epi_push_cvt(*lay, step, acc_regs@, cvt_sites@, st_sites@, cv);
                lemma_epi_cvt_pure_extend_cvt(l, *env, step, cvt_sites@, st_sites@, cv);
            }
            cvt_sites.push(cv);
            cur = next_c;
            pc = cv.pc + 1;
            ri += 1;
        }
        if pc >= lines.len() {
            return None;
        }
        let ghost sa_b = sym_at@;
        let ghost cur_b = cur;
        let (st, next_c) = pf_extract_one_stmatrix(
            p,
            l,
            lay,
            env,
            lines,
            sym_at,
            cur,
            sc,
            epi_lo,
            pc,
        )?;
        let c0 = cvt_sites[4 * sc];
        let c1 = cvt_sites[4 * sc + 1];
        let c2 = cvt_sites[4 * sc + 2];
        let c3 = cvt_sites[4 * sc + 3];
        proof {
            reveal(pf_epi_cvt_sites_inv);
            assert(c0.pc < pc && c1.pc < pc && c2.pc < pc && c3.pc < pc);
        }
        if c0.dst_r.id != st.vals_r4[0].id || c1.dst_r.id != st.vals_r4[1].id || c2.dst_r.id
            != st.vals_r4[2].id || c3.dst_r.id != st.vals_r4[3].id || !pf_check_no_write_r_range(
            lines,
            c0.pc,
            st.pc,
            c0.dst_r.id,
        ) || !pf_check_no_write_r_range(lines, c1.pc, st.pc, c1.dst_r.id)
            || !pf_check_no_write_r_range(lines, c2.pc, st.pc, c2.dst_r.id)
            || !pf_check_no_write_r_range(lines, c3.pc, st.pc, c3.dst_r.id) {
            return None;
        }
        proof {
            let step = PfScanStep {
                lines: lines@,
                before: sa_b,
                after: sym_at@,
                lo: epi_lo,
                pc,
                cur: cur_b,
                next: next_c,
            };
            lemma_epi_push_st(*lay, step, acc_regs@, cvt_sites@, st_sites@, st);
            lemma_epi_cvt_pure_extend_st(l, *env, step, cvt_sites@, st_sites@, st);
        }
        st_sites.push(st);
        cur = next_c;
        pc = st.pc + 1;
        sc += 1;
    }
    let ghost snap_end = sym_at@;
    let ghost pc_end = pc;
    let ghost cur_end = cur;
    while pc < lines.len()
        invariant
            epi_lo < pc_end <= pc <= lines@.len(),
            old(sym_at)@.len() == epi_lo && sym_at@.len() == pc && snap_end.len() == pc_end,
            pf_sym_dims_ok(cur, p),
            forall|k: int| 0 <= k < epi_lo ==> snap_end[k] == old(sym_at)@[k],
            forall|k: int| epi_lo <= k < pc_end ==> pf_sym_dims_ok(#[trigger] snap_end[k], p),
            snap_end[epi_lo as int] == cur_in,
            forall|k: int| 0 <= k < pc_end ==> sym_at@[k] == snap_end[k],
            forall|k: int| pc_end <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
            pc == pc_end ==> cur == cur_end,
            pc > pc_end ==> sym_at@[pc_end as int] == cur_end,
            forall|q: int|
                pc_end <= q < pc ==> pf_pure_line_ok(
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta }) {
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
    if pc >= lines.len()
        || !matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::FenceProxyAsyncSharedCta }) {
        return None;
    }
    proof {
        assert forall|k: int| 0 <= k < epi_lo implies sym_at@[k] == old(sym_at)@[k] by {
            assert(sym_at@[k] == snap_end[k]);
        }
        assert forall|k: int| epi_lo <= k < pc implies pf_sym_dims_ok(#[trigger] sym_at@[k], p) by {
            if k < pc_end {
                assert(sym_at@[k] == snap_end[k]);
            }
        }
        assert(sym_at@[epi_lo as int] == snap_end[epi_lo as int]);
        let step = PfScanStep {
            lines: lines@,
            before: snap_end,
            after: sym_at@,
            lo: epi_lo,
            pc: pc_end,
            cur: cur_end,
            next: cur,
        };
        let sites = PfCvtSites { acc_regs: acc_regs@, cvts: cvt_sites@, sts: st_sites@ };
        lemma_epi_cvt_finish(l, *lay, *env, step, sites, pc);
    }
    Some(PfEpiCvtOut { cvt_sites, st_sites, epi_fence_pc: pc, cur_at_fence: cur })
}

} // verus!
