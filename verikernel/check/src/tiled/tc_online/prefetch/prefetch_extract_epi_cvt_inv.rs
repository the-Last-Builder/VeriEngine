//! Preserve conversion and matrix-store ordering while appending sites.
use super::prefetch_extract_epi_cvt_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_sym_file::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Opaque bundle of all collected `cvt_sites` and `st_sites` invariants up to `pc`.
#[verifier::opaque]
pub open spec fn pf_epi_cvt_sites_inv(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    epi_lo: usize,
    pc: usize,
    cur: PfSymFile,
) -> bool {
    let sc = sts.len();
    &&& sa.len() == pc
    &&& 4 * sc <= cvts.len() <= 4 * sc + 4
    &&& (forall|s0: int|
        0 <= s0 < sc ==> {
            let st = #[trigger] sts[s0];
            &&& epi_lo <= st.pc < pc
            &&& (s0 > 0 ==> sts[s0 - 1].pc < st.pc)
            &&& pf_st_site_ok(
                lay,
                lines,
                sa,
                st,
                s0,
                epi_lo,
                pc,
                if st.pc + 1 == pc {
                    cur
                } else {
                    sa[st.pc as int + 1]
                },
            )
            &&& (forall|r0: int|
                0 <= r0 < 4 ==> {
                    let cv = #[trigger] cvts[4 * s0 + r0];
                    &&& (s0 > 0 ==> sts[s0 - 1].pc < cv.pc)
                    &&& epi_lo <= cv.pc < st.pc
                    &&& (r0 > 0 ==> cvts[4 * s0 + r0 - 1].pc < cv.pc)
                    &&& cv.dst_r == st.vals_r4[r0]
                    &&& pf_cvt_site_ok(
                        lines,
                        sa,
                        acc_regs,
                        cv,
                        s0,
                        r0,
                        epi_lo,
                        pc,
                        sa[cv.pc as int + 1],
                    )
                    &&& (forall|pc2: int|
                        cv.pc < pc2 < st.pc ==> match #[trigger] lines[pc2] {
                            FlatPtxLine::Inst { inst } => !inst_writes_r(inst, cv.dst_r.id),
                            _ => true,
                        })
                })
        })
    &&& (forall|r0: int|
        0 <= r0 < cvts.len() - 4 * sc ==> {
            let cv = #[trigger] cvts[4 * sc + r0];
            &&& epi_lo <= cv.pc < pc
            &&& (sc > 0 ==> sts[sc - 1].pc < cv.pc)
            &&& (r0 > 0 ==> cvts[4 * sc + r0 - 1].pc < cv.pc)
            &&& pf_cvt_site_ok(
                lines,
                sa,
                acc_regs,
                cv,
                sc as int,
                r0,
                epi_lo,
                pc,
                if cv.pc + 1 == pc {
                    cur
                } else {
                    sa[cv.pc as int + 1]
                },
            )
        })
}

/// The accumulator registers and their conversion and matrix-store sites.
pub ghost struct PfCvtSites {
    pub acc_regs: Seq<RegF32>,
    pub cvts: Seq<PfCvtSite>,
    pub sts: Seq<PfStSite>,
}

pub(super) proof fn lemma_epi_push_cvt(
    lay: PrefetchLayout,
    step: PfScanStep,
    acc_regs: Seq<RegF32>,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    cv: PfCvtSite,
)
    requires
        step.lo <= step.pc <= cv.pc < step.lines.len() <= usize::MAX,
        step.before.len() == step.pc && step.after.len() == cv.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        4 * sts.len() <= cvts.len() < 4 * sts.len() + 4,
        pf_epi_cvt_sites_inv(
            lay,
            step.lines,
            step.before,
            acc_regs,
            cvts,
            sts,
            step.lo,
            step.pc,
            step.cur,
        ),
        pf_cvt_site_ok(
            step.lines,
            step.after,
            acc_regs,
            cv,
            sts.len() as int,
            cvts.len() - 4 * sts.len(),
            step.lo,
            (cv.pc + 1) as usize,
            step.next,
        ),
    ensures
        pf_epi_cvt_sites_inv(
            lay,
            step.lines,
            step.after,
            acc_regs,
            cvts.push(cv),
            sts,
            step.lo,
            (cv.pc + 1) as usize,
            step.next,
        ),
{
    reveal(pf_epi_cvt_sites_inv);
    let npc = (cv.pc + 1) as usize;
    let ext = PfSiteExtension {
        lines: step.lines,
        before: step.before,
        after: step.after,
        lo: step.lo,
        old_hi: step.pc,
        hi: npc,
    };
    let sc = sts.len();
    let ri = cvts.len() - 4 * sc;
    let c2 = cvts.push(cv);
    assert forall|s0: int| 0 <= s0 < sc implies {
        let st = #[trigger] sts[s0];
        &&& step.lo <= st.pc < npc
        &&& (s0 > 0 ==> sts[s0 - 1].pc < st.pc)
        &&& pf_st_site_ok(
            lay,
            step.lines,
            step.after,
            st,
            s0,
            step.lo,
            npc,
            step.after[st.pc as int + 1],
        )
        &&& (forall|r0: int|
            0 <= r0 < 4 ==> {
                let c0 = #[trigger] c2[4 * s0 + r0];
                &&& (s0 > 0 ==> sts[s0 - 1].pc < c0.pc)
                &&& step.lo <= c0.pc < st.pc
                &&& (r0 > 0 ==> c2[4 * s0 + r0 - 1].pc < c0.pc)
                &&& c0.dst_r == st.vals_r4[r0]
                &&& pf_cvt_site_ok(
                    step.lines,
                    step.after,
                    acc_regs,
                    c0,
                    s0,
                    r0,
                    step.lo,
                    npc,
                    step.after[c0.pc as int + 1],
                )
                &&& (forall|pc2: int|
                    c0.pc < pc2 < st.pc ==> match #[trigger] step.lines[pc2] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, c0.dst_r.id),
                        _ => true,
                    })
            })
    } by {
        let st = sts[s0];
        let nxt = if st.pc + 1 == step.pc {
            step.cur
        } else {
            step.before[st.pc as int + 1]
        };
        assert(nxt == step.after[st.pc as int + 1]);
        lemma_st_site_extend(lay, ext, st, s0, nxt);
        assert forall|r0: int| 0 <= r0 < 4 implies pf_cvt_site_ok(
            step.lines,
            step.after,
            acc_regs,
            #[trigger] c2[4 * s0 + r0],
            s0,
            r0,
            step.lo,
            npc,
            step.after[c2[4 * s0 + r0].pc as int + 1],
        ) by {
            let c0 = cvts[4 * s0 + r0];
            assert(c2[4 * s0 + r0] == c0 && c0.pc < st.pc);
            lemma_cvt_site_extend(ext, acc_regs, c0, s0, r0, step.before[c0.pc as int + 1]);
        }
    }
    assert forall|r0: int| 0 <= r0 < ri + 1 implies {
        let c0 = #[trigger] c2[4 * sc + r0];
        &&& step.lo <= c0.pc < npc
        &&& (sc > 0 ==> sts[sc - 1].pc < c0.pc)
        &&& (r0 > 0 ==> c2[4 * sc + r0 - 1].pc < c0.pc)
        &&& pf_cvt_site_ok(
            step.lines,
            step.after,
            acc_regs,
            c0,
            sc as int,
            r0,
            step.lo,
            npc,
            if c0.pc + 1 == npc {
                step.next
            } else {
                step.after[c0.pc as int + 1]
            },
        )
    } by {
        if r0 < ri {
            let c0 = cvts[4 * sc + r0];
            assert(c2[4 * sc + r0] == c0);
            let nxt = if c0.pc + 1 == step.pc {
                step.cur
            } else {
                step.before[c0.pc as int + 1]
            };
            assert(nxt == step.after[c0.pc as int + 1]);
            lemma_cvt_site_extend(ext, acc_regs, c0, sc as int, r0, nxt);
        } else {
            assert(c2[4 * sc + ri] == cv);
            if sc > 0 {
                assert(sts[sc - 1].pc < step.pc);
            }
            if ri > 0 {
                let prev_r = ri - 1;
                assert(cvts[4 * sc + prev_r].pc < step.pc);
                assert(c2[4 * sc + prev_r] == cvts[4 * sc + prev_r]);
            }
        }
    }
}

pub(super) proof fn lemma_epi_push_st(
    lay: PrefetchLayout,
    step: PfScanStep,
    acc_regs: Seq<RegF32>,
    cvts: Seq<PfCvtSite>,
    sts: Seq<PfStSite>,
    st: PfStSite,
)
    requires
        step.lo <= step.pc <= st.pc < step.lines.len() <= usize::MAX,
        step.before.len() == step.pc && step.after.len() == st.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        cvts.len() == 4 * sts.len() + 4,
        pf_epi_cvt_sites_inv(
            lay,
            step.lines,
            step.before,
            acc_regs,
            cvts,
            sts,
            step.lo,
            step.pc,
            step.cur,
        ),
        pf_st_site_ok(
            lay,
            step.lines,
            step.after,
            st,
            sts.len() as int,
            step.lo,
            (st.pc + 1) as usize,
            step.next,
        ),
        forall|r0: int|
            0 <= r0 < 4 ==> {
                let c0 = #[trigger] cvts[4 * sts.len() + r0];
                &&& c0.dst_r == st.vals_r4[r0]
                &&& (forall|pc2: int|
                    c0.pc < pc2 < st.pc ==> match #[trigger] step.lines[pc2] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, c0.dst_r.id),
                        _ => true,
                    })
            },
    ensures
        pf_epi_cvt_sites_inv(
            lay,
            step.lines,
            step.after,
            acc_regs,
            cvts,
            sts.push(st),
            step.lo,
            (st.pc + 1) as usize,
            step.next,
        ),
{
    reveal(pf_epi_cvt_sites_inv);
    let npc = (st.pc + 1) as usize;
    let ext = PfSiteExtension {
        lines: step.lines,
        before: step.before,
        after: step.after,
        lo: step.lo,
        old_hi: step.pc,
        hi: npc,
    };
    let sc = sts.len();
    let s2 = sts.push(st);
    assert forall|s0: int| 0 <= s0 < sc + 1 implies {
        let st0 = #[trigger] s2[s0];
        &&& step.lo <= st0.pc < npc
        &&& (s0 > 0 ==> s2[s0 - 1].pc < st0.pc)
        &&& pf_st_site_ok(
            lay,
            step.lines,
            step.after,
            st0,
            s0,
            step.lo,
            npc,
            if st0.pc + 1 == npc {
                step.next
            } else {
                step.after[st0.pc as int + 1]
            },
        )
        &&& (forall|r0: int|
            0 <= r0 < 4 ==> {
                let c0 = #[trigger] cvts[4 * s0 + r0];
                &&& (s0 > 0 ==> s2[s0 - 1].pc < c0.pc)
                &&& step.lo <= c0.pc < st0.pc
                &&& (r0 > 0 ==> cvts[4 * s0 + r0 - 1].pc < c0.pc)
                &&& c0.dst_r == st0.vals_r4[r0]
                &&& pf_cvt_site_ok(
                    step.lines,
                    step.after,
                    acc_regs,
                    c0,
                    s0,
                    r0,
                    step.lo,
                    npc,
                    step.after[c0.pc as int + 1],
                )
                &&& (forall|pc2: int|
                    c0.pc < pc2 < st0.pc ==> match #[trigger] step.lines[pc2] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(inst, c0.dst_r.id),
                        _ => true,
                    })
            })
    } by {
        if s0 < sc {
            let st0 = sts[s0];
            let nxt = if st0.pc + 1 == step.pc {
                step.cur
            } else {
                step.before[st0.pc as int + 1]
            };
            assert(nxt == step.after[st0.pc as int + 1]);
            lemma_st_site_extend(lay, ext, st0, s0, nxt);
            assert forall|r0: int| 0 <= r0 < 4 implies pf_cvt_site_ok(
                step.lines,
                step.after,
                acc_regs,
                #[trigger] cvts[4 * s0 + r0],
                s0,
                r0,
                step.lo,
                npc,
                step.after[cvts[4 * s0 + r0].pc as int + 1],
            ) by {
                let c0 = cvts[4 * s0 + r0];
                assert(c0.pc < st0.pc);
                lemma_cvt_site_extend(ext, acc_regs, c0, s0, r0, step.before[c0.pc as int + 1]);
            }
        } else {
            assert forall|r0: int| 0 <= r0 < 4 implies pf_cvt_site_ok(
                step.lines,
                step.after,
                acc_regs,
                #[trigger] cvts[4 * sc + r0],
                sc as int,
                r0,
                step.lo,
                npc,
                step.after[cvts[4 * sc + r0].pc as int + 1],
            ) by {
                let c0 = cvts[4 * sc + r0];
                let nxt = if c0.pc + 1 == step.pc {
                    step.cur
                } else {
                    step.before[c0.pc as int + 1]
                };
                assert(nxt == step.after[c0.pc as int + 1]);
                lemma_cvt_site_extend(ext, acc_regs, c0, sc as int, r0, nxt);
            }
        }
    }
}

} // verus!
