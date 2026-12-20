//! Scan individual conversion and matrix-store sites and validate the tail up to the fence.
use super::prefetch_extract_epi_cvt_inv::*;
use super::prefetch_extract_epi_cvt_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_extract_util::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Extract one `CvtRnBf16x2F32` site for `(sc, ri)`.
pub(super) fn pf_extract_one_cvt(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    cur_in: PfSymFile,
    sc: usize,
    ri: usize,
    epi_lo: usize,
    start: usize,
) -> (out: Option<(PfCvtSite, PfSymFile)>)
    requires
        epi_lo <= start < lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        sc < 16 && ri < 4 && 8 * sc + 8 <= acc_regs@.len(),
        acc_regs@.len() <= u32::MAX as usize && p.reg_f_count <= u32::MAX,
    ensures
        out is Some ==> {
            let (cv, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= cv.pc < lines@.len() && epi_lo < cv.pc
            &&& sa.len() == cv.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= cv.pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_cvt_site_ok(
                lines@,
                sa,
                acc_regs@,
                cv,
                sc as int,
                ri as int,
                epi_lo,
                (cv.pc + 1) as usize,
                cur_out,
            )
            &&& (forall|q: int|
                start <= q < cv.pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    sa[q + 1],
                ))
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lines.len()
        invariant
            epi_lo <= start <= pc <= lines@.len(),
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { .. } }) {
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
    if pc >= lines.len() || pc <= epi_lo {
        return None;
    }
    let (dst_r, hi_f, lo_f) = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } => {
            (dst_r, hi_f, lo_f)
        },
        _ => return None,
    };
    let bi = 8 * sc;
    if (dst_r.id as usize) >= cur.r.len() || lo_f.id != acc_regs[bi + 2 * ri].id || hi_f.id
        != acc_regs[bi + 2 * ri + 1].id || !pf_check_f_exact_acc(&cur, acc_regs) {
        return None;
    }
    let mut next = cur.clone_file();
    next.r.set(dst_r.id as usize, PfSymU32::Unknown);
    sym_at.push(cur);
    let cv = PfCvtSite {
        pc,
        blk: (sc / 4) as u32,
        chunk: (sc % 4) as u32,
        reg_i: ri as u32,
        dst_r,
        hi_f,
        lo_f,
    };
    proof {
        reveal(pf_cvt_site_ok);
    }
    Some((cv, next))
}

/// Extract one `StMatrixX4B16` site for chunk `sc`.
pub(super) fn pf_extract_one_stmatrix(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    sc: usize,
    epi_lo: usize,
    start: usize,
) -> (out: Option<(PfStSite, PfSymFile)>)
    requires
        epi_lo < start < lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        sc < 16 && lay.epi_off <= 1048576,
    ensures
        out is Some ==> {
            let (st, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= st.pc < lines@.len() && epi_lo < st.pc
            &&& sa.len() == st.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= st.pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_st_site_ok(
                *lay,
                lines@,
                sa,
                st,
                sc as int,
                epi_lo,
                (st.pc + 1) as usize,
                cur_out,
            )
            &&& (forall|q: int|
                start <= q < st.pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    sa[q + 1],
                ))
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lines.len()
        invariant
            epi_lo < start <= pc <= lines@.len(),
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { .. } }) {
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
    if pc >= lines.len() {
        return None;
    }
    let (addr_r, vals_r4) = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: false } } => {
            (addr_r, vals_r4)
        },
        _ => return None,
    };
    let blk = (sc / 4) as u32;
    let chunk = (sc % 4) as u32;
    if (addr_r.id as usize) >= cur.r.len() || !eq_pf_u32(
        cur.r[addr_r.id as usize],
        PfSymU32::SwzAddr {
            region: lay.arena_region,
            slot_kind: 0,
            stride: 0,
            off: lay.epi_off + blk * 8192,
            row_mode: 1,
            row_extra: 0,
            col_off: 32 * chunk,
        },
    ) {
        return None;
    }
    let next = cur.clone_file();
    sym_at.push(cur);
    let st = PfStSite { pc, blk, chunk, addr_r, vals_r4 };
    proof {
        reveal(pf_st_site_ok);
    }
    Some((st, next))
}

pub(super) proof fn lemma_epi_cvt_finish(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    step: PfScanStep,
    sites: PfCvtSites,
    pc: usize,
)
    requires
        1 <= lay.n_blks <= 4,
        step.lo < step.pc <= pc < step.lines.len(),
        sites.cvts.len() == 16 * (lay.n_blks as int) && sites.sts.len() == 4 * (lay.n_blks as int),
        step.before.len() == step.pc && step.after.len() == pc,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        pc == step.pc ==> step.next == step.cur,
        pc > step.pc ==> step.after[step.pc as int] == step.cur,
        pf_epi_cvt_sites_inv(
            lay,
            step.lines,
            step.before,
            sites.acc_regs,
            sites.cvts,
            sites.sts,
            step.lo,
            step.pc,
            step.cur,
        ),
        pf_epi_cvt_pure_except(
            l,
            env,
            step.lines,
            step.before,
            sites.cvts,
            sites.sts,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                if q + 1 == pc {
                    step.next
                } else {
                    step.after[q + 1]
                },
            ),
    ensures
        forall|sc: int|
            0 <= sc < 4 * (lay.n_blks as int) ==> {
                let st = #[trigger] sites.sts[sc];
                &&& step.lo <= st.pc < pc
                &&& (sc > 0 ==> sites.sts[sc - 1].pc < st.pc)
                &&& pf_st_site_ok(
                    lay,
                    step.lines,
                    step.after,
                    st,
                    sc,
                    step.lo,
                    pc,
                    if st.pc + 1 == pc {
                        step.next
                    } else {
                        step.after[st.pc as int + 1]
                    },
                )
                &&& (forall|ri: int|
                    0 <= ri < 4 ==> {
                        let cv = #[trigger] sites.cvts[4 * sc + ri];
                        &&& (sc > 0 ==> sites.sts[sc - 1].pc < cv.pc)
                        &&& cv.pc < st.pc
                        &&& (ri > 0 ==> sites.cvts[4 * sc + ri - 1].pc < cv.pc)
                        &&& cv.dst_r == st.vals_r4[ri]
                        &&& pf_cvt_site_ok(
                            step.lines,
                            step.after,
                            sites.acc_regs,
                            cv,
                            sc,
                            ri,
                            step.lo,
                            pc,
                            step.after[cv.pc as int + 1],
                        )
                        &&& (forall|pc2: int|
                            cv.pc < pc2 < st.pc ==> match #[trigger] step.lines[pc2] {
                                FlatPtxLine::Inst { inst } => !inst_writes_r(inst, cv.dst_r.id),
                                _ => true,
                            })
                    })
            },
        forall|q: int|
            step.lo <= q < pc && !(exists|i: int|
                0 <= i < 16 * (lay.n_blks as int) && #[trigger] sites.cvts[i].pc == q) && !(exists|
                i: int,
            |
                0 <= i < 4 * (lay.n_blks as int) && #[trigger] sites.sts[i].pc == q)
                ==> pf_pure_line_ok(
                l,
                env,
                step.lines[q],
                step.after[q],
                if q + 1 == pc {
                    step.next
                } else {
                    step.after[q + 1]
                },
            ),
{
    reveal(pf_epi_cvt_sites_inv);
    reveal(pf_epi_cvt_pure_except);
    let nb = lay.n_blks as int;
    let ext = PfSiteExtension {
        lines: step.lines,
        before: step.before,
        after: step.after,
        lo: step.lo,
        old_hi: step.pc,
        hi: pc,
    };
    assert forall|s0: int| 0 <= s0 < 4 * nb implies pf_st_site_ok(
        lay,
        step.lines,
        step.after,
        #[trigger] sites.sts[s0],
        s0,
        step.lo,
        pc,
        if sites.sts[s0].pc + 1 == pc {
            step.next
        } else {
            step.after[sites.sts[s0].pc as int + 1]
        },
    ) by {
        let st0 = sites.sts[s0];
        let nxt = if st0.pc + 1 == step.pc {
            step.cur
        } else {
            step.before[st0.pc as int + 1]
        };
        assert(nxt == if st0.pc + 1 == pc {
            step.next
        } else {
            step.after[st0.pc as int + 1]
        });
        lemma_st_site_extend(lay, ext, st0, s0, nxt);
    }
    assert forall|s0: int, r0: int| 0 <= s0 < 4 * nb && 0 <= r0 < 4 implies pf_cvt_site_ok(
        step.lines,
        step.after,
        sites.acc_regs,
        #[trigger] sites.cvts[4 * s0 + r0],
        s0,
        r0,
        step.lo,
        pc,
        step.after[sites.cvts[4 * s0 + r0].pc as int + 1],
    ) by {
        let cv0 = sites.cvts[4 * s0 + r0];
        assert(cv0.pc < sites.sts[s0].pc);
        lemma_cvt_site_extend(ext, sites.acc_regs, cv0, s0, r0, step.before[cv0.pc as int + 1]);
    }
    assert forall|q: int|
        step.lo <= q < pc && !(exists|i: int| 0 <= i < 16 * nb && #[trigger] sites.cvts[i].pc == q)
            && !(exists|i: int|
            0 <= i < 4 * nb && #[trigger] sites.sts[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == pc {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(step.after[q] == step.before[q]);
            if q + 1 < step.pc {
                assert(step.after[q + 1] == step.before[q + 1]);
            }
        }
    }
}

} // verus!
