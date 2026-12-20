//! Conversion and matrix-store site predicates and pure-line coverage.
pub(super) use super::prefetch_extract_epi_cvt_scan::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Opaque validity of one `CvtRnBf16x2F32` site.
#[verifier::opaque]
pub open spec fn pf_cvt_site_ok(
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    cv: PfCvtSite,
    sc: int,
    ri: int,
    lo: usize,
    hi: usize,
    next_sym: PfSymFile,
) -> bool {
    let blk = (sc / 4) as u32;
    let chunk = (sc % 4) as u32;
    let bi = 8 * sc;
    &&& lo < cv.pc < hi
    &&& cv.blk == blk && cv.chunk == chunk && cv.reg_i == ri as u32
    &&& cv.lo_f == acc_regs[bi + 2 * ri]
    &&& cv.hi_f == acc_regs[bi + 2 * ri + 1]
    &&& lines[cv.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::CvtRnBf16x2F32 { dst_r: cv.dst_r, hi_f: cv.hi_f, lo_f: cv.lo_f },
    })
    &&& (cv.dst_r.id as int) < sa[cv.pc as int].r@.len()
    &&& pf_f_exact_acc(sa[cv.pc as int], acc_regs)
    &&& (forall|r: int|
        0 <= r < sa[cv.pc as int].r@.len() ==> next_sym.r@[r] == PfSymU32::Unknown || (r
            != cv.dst_r.id as int && next_sym.r@[r] == sa[cv.pc as int].r@[r]))
    &&& next_sym.rd@ == sa[cv.pc as int].rd@
    &&& next_sym.p@ == sa[cv.pc as int].p@
    &&& next_sym.f@ == sa[cv.pc as int].f@
}

/// Opaque validity of one `StMatrixX4B16` site.
#[verifier::opaque]
pub open spec fn pf_st_site_ok(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    st: PfStSite,
    sc: int,
    lo: usize,
    hi: usize,
    next_sym: PfSymFile,
) -> bool {
    let blk = (sc / 4) as u32;
    let chunk = (sc % 4) as u32;
    &&& lo < st.pc < hi
    &&& st.blk == blk && st.chunk == chunk
    &&& lines[st.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::StMatrixX4B16 { addr_r: st.addr_r, vals_r4: st.vals_r4, trans: false },
    })
    &&& (st.addr_r.id as int) < sa[st.pc as int].r@.len()
    &&& sa[st.pc as int].r@[st.addr_r.id as int] == (PfSymU32::SwzAddr {
        region: lay.arena_region,
        slot_kind: 0,
        stride: 0,
        off: ((lay.epi_off as int) + (blk as int) * 8192) as u32,
        row_mode: 1,
        row_extra: 0,
        col_off: (32 * (chunk as int)) as u32,
    })
    &&& pf_sym_subsumes(sa[st.pc as int], next_sym)
}

#[verifier::opaque]
pub open spec fn pf_epi_cvt_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    lo: int,
    hi: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo <= q < hi && !(exists|i: int| 0 <= i < cvts.len() && #[trigger] cvts[i].pc == q) && !(
        exists|i: int| 0 <= i < sts.len() && #[trigger] sts[i].pc == q) ==> pf_pure_line_ok(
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

pub proof fn lemma_cvt_site_extend(
    ext: PfSiteExtension,
    acc_regs: Seq<RegF32>,
    cv: PfCvtSite,
    sc: int,
    ri: int,
    next_sym: PfSymFile,
)
    requires
        ext.old_hi <= ext.hi && cv.pc < ext.before.len() <= ext.after.len(),
        forall|k: int| 0 <= k < ext.before.len() ==> ext.after[k] == ext.before[k],
        pf_cvt_site_ok(ext.lines, ext.before, acc_regs, cv, sc, ri, ext.lo, ext.old_hi, next_sym),
    ensures
        pf_cvt_site_ok(ext.lines, ext.after, acc_regs, cv, sc, ri, ext.lo, ext.hi, next_sym),
{
    reveal(pf_cvt_site_ok);
}

pub proof fn lemma_st_site_extend(
    lay: PrefetchLayout,
    ext: PfSiteExtension,
    st: PfStSite,
    sc: int,
    next_sym: PfSymFile,
)
    requires
        ext.old_hi <= ext.hi && st.pc < ext.before.len() <= ext.after.len(),
        forall|k: int| 0 <= k < ext.before.len() ==> ext.after[k] == ext.before[k],
        pf_st_site_ok(lay, ext.lines, ext.before, st, sc, ext.lo, ext.old_hi, next_sym),
    ensures
        pf_st_site_ok(lay, ext.lines, ext.after, st, sc, ext.lo, ext.hi, next_sym),
{
    reveal(pf_st_site_ok);
}

pub proof fn lemma_epi_cvt_pure_extend_cvt(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    cv: PfCvtSite,
)
    requires
        step.lo <= step.pc <= cv.pc,
        step.before.len() == step.pc && step.after.len() == cv.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        pf_epi_cvt_pure_except(
            l,
            env,
            step.lines,
            step.before,
            cvts,
            sts,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < cv.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_epi_cvt_pure_except(
            l,
            env,
            step.lines,
            step.after,
            cvts.push(cv),
            sts,
            step.lo as int,
            cv.pc + 1,
            step.next,
        ),
{
    reveal(pf_epi_cvt_pure_except);
    let c2 = cvts.push(cv);
    assert forall|q: int|
        step.lo <= q < cv.pc + 1 && !(exists|i: int| 0 <= i < c2.len() && #[trigger] c2[i].pc == q)
            && !(exists|i: int|
            0 <= i < sts.len() && #[trigger] sts[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == cv.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|i: int| 0 <= i < cvts.len() && #[trigger] cvts[i].pc == q)) by {
                if exists|i: int| 0 <= i < cvts.len() && #[trigger] cvts[i].pc == q {
                    let i = choose|i: int| 0 <= i < cvts.len() && #[trigger] cvts[i].pc == q;
                    assert(c2[i] == cvts[i]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == cv.pc {
            assert(c2[cvts.len() as int] == cv);
        }
    }
}

pub proof fn lemma_epi_cvt_pure_extend_st(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    st: PfStSite,
)
    requires
        step.lo <= step.pc <= st.pc,
        step.before.len() == step.pc && step.after.len() == st.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        pf_epi_cvt_pure_except(
            l,
            env,
            step.lines,
            step.before,
            cvts,
            sts,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < st.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_epi_cvt_pure_except(
            l,
            env,
            step.lines,
            step.after,
            cvts,
            sts.push(st),
            step.lo as int,
            st.pc + 1,
            step.next,
        ),
{
    reveal(pf_epi_cvt_pure_except);
    let s2 = sts.push(st);
    assert forall|q: int|
        step.lo <= q < st.pc + 1 && !(exists|i: int|
            0 <= i < cvts.len() && #[trigger] cvts[i].pc == q) && !(exists|i: int|
            0 <= i < s2.len() && #[trigger] s2[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == st.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|i: int| 0 <= i < sts.len() && #[trigger] sts[i].pc == q)) by {
                if exists|i: int| 0 <= i < sts.len() && #[trigger] sts[i].pc == q {
                    let i = choose|i: int| 0 <= i < sts.len() && #[trigger] sts[i].pc == q;
                    assert(s2[i] == sts[i]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == st.pc {
            assert(s2[sts.len() as int] == st);
        }
    }
}

} // verus!
