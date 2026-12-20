//! MMA scan invariants and pure-line coverage across loads, issues, and the tail.
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Opaque pure-line coverage over `[lo .. pc)` excluding collected `lds` and `mmas`.
#[verifier::opaque]
pub open spec fn pf_mma_pure_except(
    l: &CoreLaunch,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    lo: int,
    pc: int,
    cur: PfSymFile,
) -> bool {
    forall|q: int|
        lo <= q < pc && !(exists|i: int| 0 <= i < lds.len() && #[trigger] lds[i].pc == q) && !(
        exists|i: int| 0 <= i < mmas.len() && #[trigger] mmas[i].pc == q) ==> pf_pure_line_ok(
            l,
            env,
            lines[q],
            sa[q],
            if q + 1 == pc {
                cur
            } else {
                sa[q + 1]
            },
        )
}

/// Opaque bundle of all collected `ld_sites` and `mma_sites` invariants up to `pc`.
#[verifier::opaque]
pub open spec fn pf_mma_sites_inv(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    acc_regs: Seq<RegF32>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    body_lo: usize,
    pc: usize,
    cur: PfSymFile,
) -> bool {
    &&& sa.len() == pc
    &&& (forall|i: int, j: int|
        0 <= i < j < lds.len() ==> (#[trigger] lds[i]).pc < (#[trigger] lds[j]).pc)
    &&& (forall|i: int, j: int|
        0 <= i < j < mmas.len() ==> (#[trigger] mmas[i]).pc < (#[trigger] mmas[j]).pc)
    &&& (forall|i: int|
        #![trigger lds[i]]
        0 <= i < lds.len() ==> {
            let ld = lds[i];
            &&& body_lo <= ld.pc < pc
            &&& pf_ld_site_ok(
                lay,
                lines,
                sa[ld.pc as int],
                if ld.pc + 1 == pc {
                    cur
                } else {
                    sa[ld.pc as int + 1]
                },
                ld,
                i,
            )
        })
    &&& (forall|i: int|
        #![trigger mmas[i]]
        #![trigger pf_mma_k0(i)]
        #![trigger pf_mma_a_idx(i)]
        #![trigger pf_mma_b_idx(i)]
        0 <= i < mmas.len() ==> {
            let mm = mmas[i];
            let k0 = pf_mma_k0(i);
            &&& 0 <= k0 && 4 * k0 + 3 < lds.len()
            &&& 0 <= pf_mma_a_idx(i) < lds.len() && 0 <= pf_mma_b_idx(i) < lds.len()
            &&& lds[4 * k0 + 3].pc < mm.pc < pc
            &&& (4 * k0 + 4 < lds.len() ==> mm.pc < lds[4 * k0 + 4].pc)
            &&& pf_mma_site_ok(
                lines,
                sa[mm.pc as int],
                if mm.pc + 1 == pc {
                    cur
                } else {
                    sa[mm.pc as int + 1]
                },
                acc_regs,
                lds[pf_mma_a_idx(i)],
                lds[pf_mma_b_idx(i)],
                mm,
                i,
            )
        })
}

/// Opaque non-clobber bundle across completed K-steps `0..k_done`.
#[verifier::opaque]
pub open spec fn pf_mma_noclobs_inv(
    lines: Seq<FlatPtxLine>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    k_done: int,
) -> bool {
    forall|k0: int, pi: int, q: int, j: int|
        #![trigger lds[4 * k0 + pi].dst_r4[j], lines[q]]
        0 <= k0 < k_done && 0 <= pi < 4 && 0 <= j < 4 && lds[4 * k0 + pi].pc < q < mmas[8 * k0
            + 7].pc ==> {
            let rid = lds[4 * k0 + pi].dst_r4[j].id;
            match lines[q] {
                FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                _ => true,
            }
        }
}

pub(super) proof fn lemma_mma_pure_push_ld(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    ld: PfLdSite,
)
    requires
        step.lo <= step.pc <= ld.pc,
        step.before.len() == step.pc && step.after.len() == ld.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        pf_mma_pure_except(
            l,
            env,
            step.lines,
            step.before,
            lds,
            mmas,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < ld.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_mma_pure_except(
            l,
            env,
            step.lines,
            step.after,
            lds.push(ld),
            mmas,
            step.lo as int,
            ld.pc + 1,
            step.next,
        ),
{
    reveal(pf_mma_pure_except);
    let lds2 = lds.push(ld);
    assert forall|q: int|
        step.lo <= q < ld.pc + 1 && !(exists|i: int|
            0 <= i < lds2.len() && #[trigger] lds2[i].pc == q) && !(exists|i: int|
            0 <= i < mmas.len() && #[trigger] mmas[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == ld.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|i: int| 0 <= i < lds.len() && #[trigger] lds[i].pc == q)) by {
                if exists|i: int| 0 <= i < lds.len() && #[trigger] lds[i].pc == q {
                    let i = choose|i: int| 0 <= i < lds.len() && #[trigger] lds[i].pc == q;
                    assert(lds2[i] == lds[i]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == ld.pc {
            assert(lds2[lds.len() as int] == ld);
        }
    }
}

pub(super) proof fn lemma_mma_kstep_lds_before_hi(
    lay: PrefetchLayout,
    pre: PfScanPrefix,
    acc_regs: Seq<RegF32>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    ks: u32,
)
    requires
        ks < 4 && lds.len() == 4 * (ks as int) + 4 && mmas.len() == 8 * (ks as int) + 8,
        pf_mma_sites_inv(lay, pre.lines, pre.sa, acc_regs, lds, mmas, pre.lo, pre.pc, pre.cur),
    ensures
        forall|j: int|
            0 <= j < 4 ==> (#[trigger] lds[4 * (ks as int) + j]).pc < mmas[8 * (ks as int) + 7].pc,
{
    reveal(pf_mma_sites_inv);
    assert(pf_mma_k0(8 * (ks as int) + 7) == ks as int) by {
        reveal(pf_mma_k0);
    }
    let hi_mm = mmas[8 * (ks as int) + 7].pc;
    assert(lds[4 * (ks as int) + 3].pc < hi_mm);
    assert(lds[4 * (ks as int) + 2].pc < lds[4 * (ks as int) + 3].pc);
    assert(lds[4 * (ks as int) + 1].pc < lds[4 * (ks as int) + 2].pc);
    assert(lds[4 * (ks as int) + 0].pc < lds[4 * (ks as int) + 1].pc);
}

pub(super) proof fn lemma_mma_pure_push_mma(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    mm: PfMmaSite,
)
    requires
        step.lo <= step.pc <= mm.pc,
        step.before.len() == step.pc && step.after.len() == mm.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        pf_mma_pure_except(
            l,
            env,
            step.lines,
            step.before,
            lds,
            mmas,
            step.lo as int,
            step.pc as int,
            step.cur,
        ),
        forall|q: int|
            step.pc <= q < mm.pc ==> pf_pure_line_ok(
                l,
                env,
                #[trigger] step.lines[q],
                step.after[q],
                step.after[q + 1],
            ),
    ensures
        pf_mma_pure_except(
            l,
            env,
            step.lines,
            step.after,
            lds,
            mmas.push(mm),
            step.lo as int,
            mm.pc + 1,
            step.next,
        ),
{
    reveal(pf_mma_pure_except);
    let mmas2 = mmas.push(mm);
    assert forall|q: int|
        step.lo <= q < mm.pc + 1 && !(exists|i: int|
            0 <= i < lds.len() && #[trigger] lds[i].pc == q) && !(exists|i: int|
            0 <= i < mmas2.len() && #[trigger] mmas2[i].pc == q) implies pf_pure_line_ok(
        l,
        env,
        step.lines[q],
        step.after[q],
        if q + 1 == mm.pc + 1 {
            step.next
        } else {
            step.after[q + 1]
        },
    ) by {
        if q < step.pc {
            assert(!(exists|i: int| 0 <= i < mmas.len() && #[trigger] mmas[i].pc == q)) by {
                if exists|i: int| 0 <= i < mmas.len() && #[trigger] mmas[i].pc == q {
                    let i = choose|i: int| 0 <= i < mmas.len() && #[trigger] mmas[i].pc == q;
                    assert(mmas2[i] == mmas[i]);
                }
            }
            assert(step.after[q] == step.before[q]);
            assert(step.after[q + 1] == if q + 1 == step.pc {
                step.cur
            } else {
                step.before[q + 1]
            });
        } else if q == mm.pc {
            assert(mmas2[mmas.len() as int] == mm);
        }
    }
}

/// Unpack `pf_mma_pure_except` across the tail `[pc_end .. pc)`.
pub(super) proof fn lemma_mma_finish_pure(
    l: &CoreLaunch,
    env: PfSymEnv,
    step: PfScanStep,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    pc: usize,
)
    requires
        step.lo < step.pc <= pc < step.lines.len(),
        lds.len() == 16 && mmas.len() == 32,
        step.before.len() == step.pc && step.after.len() == pc,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        pc == step.pc ==> step.next == step.cur,
        pc > step.pc ==> step.after[step.pc as int] == step.cur,
        pf_mma_pure_except(
            l,
            env,
            step.lines,
            step.before,
            lds,
            mmas,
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
        forall|q: int|
            step.lo <= q < pc && !(exists|i: int| 0 <= i < 16 && #[trigger] lds[i].pc == q) && !(
            exists|i: int| 0 <= i < 32 && #[trigger] mmas[i].pc == q) ==> pf_pure_line_ok(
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
    reveal(pf_mma_pure_except);
    assert forall|q: int|
        step.lo <= q < pc && !(exists|i: int| 0 <= i < 16 && #[trigger] lds[i].pc == q) && !(exists|
            i: int,
        |
            0 <= i < 32 && #[trigger] mmas[i].pc == q) implies pf_pure_line_ok(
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
