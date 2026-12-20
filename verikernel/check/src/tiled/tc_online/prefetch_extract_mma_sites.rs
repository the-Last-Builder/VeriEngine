//! Preserve load and MMA sites as the symbolic table grows.
use super::prefetch_extract_mma_inv::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_extract_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_mma_sites_push_ld(
    lay: PrefetchLayout,
    step: PfScanStep,
    acc_regs: Seq<RegF32>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    ld: PfLdSite,
)
    requires
        step.lo <= step.pc <= ld.pc < step.lines.len() <= usize::MAX,
        step.before.len() == step.pc && step.after.len() == ld.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        lds.len() % 4 == 0 ==> mmas.len() == 2 * lds.len(),
        lds.len() % 4 != 0 ==> mmas.len() == 8 * (lds.len() / 4),
        pf_mma_sites_inv(
            lay,
            step.lines,
            step.before,
            acc_regs,
            lds,
            mmas,
            step.lo,
            step.pc,
            step.cur,
        ),
        pf_ld_site_ok(lay, step.lines, step.after[ld.pc as int], step.next, ld, lds.len() as int),
    ensures
        pf_mma_sites_inv(
            lay,
            step.lines,
            step.after,
            acc_regs,
            lds.push(ld),
            mmas,
            step.lo,
            (ld.pc + 1) as usize,
            step.next,
        ),
{
    reveal(pf_mma_sites_inv);
    let npc = (ld.pc + 1) as usize;
    let lds2 = lds.push(ld);
    assert forall|i: int, j: int| 0 <= i < j < lds2.len() implies (#[trigger] lds2[i]).pc < (
    #[trigger] lds2[j]).pc by {
        if j < lds.len() {
            assert(lds2[i] == lds[i] && lds2[j] == lds[j]);
        } else {
            assert(lds2[i] == lds[i] && lds[i].pc < step.pc <= ld.pc);
        }
    }
    assert forall|i: int| #![trigger lds2[i]] 0 <= i < lds2.len() implies {
        let ldi = lds2[i];
        &&& step.lo <= ldi.pc < npc
        &&& pf_ld_site_ok(
            lay,
            step.lines,
            step.after[ldi.pc as int],
            if ldi.pc + 1 == npc {
                step.next
            } else {
                step.after[ldi.pc as int + 1]
            },
            ldi,
            i,
        )
    } by {
        if i < lds.len() {
            let ldi = lds[i];
            assert(step.after[ldi.pc as int] == step.before[ldi.pc as int]);
            assert(step.after[ldi.pc as int + 1] == if ldi.pc + 1 == step.pc {
                step.cur
            } else {
                step.before[ldi.pc as int + 1]
            });
        }
    }
    assert forall|i: int|
        #![trigger mmas[i]]
        #![trigger pf_mma_k0(i)]
        #![trigger pf_mma_a_idx(i)]
        #![trigger pf_mma_b_idx(i)]
        0 <= i < mmas.len() implies {
        let mm = mmas[i];
        let k0 = pf_mma_k0(i);
        &&& 0 <= k0 && 4 * k0 + 3 < lds2.len()
        &&& 0 <= pf_mma_a_idx(i) < lds2.len() && 0 <= pf_mma_b_idx(i) < lds2.len()
        &&& lds2[4 * k0 + 3].pc < mm.pc < npc
        &&& (4 * k0 + 4 < lds2.len() ==> mm.pc < lds2[4 * k0 + 4].pc)
        &&& pf_mma_site_ok(
            step.lines,
            step.after[mm.pc as int],
            if mm.pc + 1 == npc {
                step.next
            } else {
                step.after[mm.pc as int + 1]
            },
            acc_regs,
            lds2[pf_mma_a_idx(i)],
            lds2[pf_mma_b_idx(i)],
            mm,
            i,
        )
    } by {
        let mm = mmas[i];
        let k0 = pf_mma_k0(i);
        assert(mm.pc < step.pc <= ld.pc && mm.pc + 1 < npc);
        assert(lds2[4 * k0 + 3] == lds[4 * k0 + 3] && lds2[pf_mma_a_idx(i)] == lds[pf_mma_a_idx(i)]
            && lds2[pf_mma_b_idx(i)] == lds[pf_mma_b_idx(i)]);
        if 4 * k0 + 4 == lds.len() {
            assert(lds2[4 * k0 + 4] == ld && mm.pc < step.pc <= ld.pc);
        } else if 4 * k0 + 4 < lds.len() {
            assert(lds2[4 * k0 + 4] == lds[4 * k0 + 4]);
        }
        assert(step.after[mm.pc as int] == step.before[mm.pc as int]);
        assert(step.after[mm.pc as int + 1] == if mm.pc + 1 == step.pc {
            step.cur
        } else {
            step.before[mm.pc as int + 1]
        });
    }
    assert(lds2 == lds.push(ld) && npc == (ld.pc + 1) as usize && step.after.len() == npc);
    assert(forall|i: int, j: int|
        0 <= i < j < mmas.len() ==> (#[trigger] mmas[i]).pc < (#[trigger] mmas[j]).pc);
}

pub(super) proof fn lemma_mma_sites_push_mma(
    lay: PrefetchLayout,
    step: PfScanStep,
    acc_regs: Seq<RegF32>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    mm: PfMmaSite,
)
    requires
        step.lo <= step.pc <= mm.pc < step.lines.len() <= usize::MAX,
        step.before.len() == step.pc && step.after.len() == mm.pc + 1,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        step.after[step.pc as int] == step.cur,
        lds.len() % 4 == 0 && lds.len() >= 4,
        8 * (lds.len() / 4 - 1) <= mmas.len() < 8 * (lds.len() / 4),
        pf_mma_sites_inv(
            lay,
            step.lines,
            step.before,
            acc_regs,
            lds,
            mmas,
            step.lo,
            step.pc,
            step.cur,
        ),
        pf_mma_site_ok(
            step.lines,
            step.after[mm.pc as int],
            step.next,
            acc_regs,
            lds[pf_mma_a_idx(mmas.len() as int)],
            lds[pf_mma_b_idx(mmas.len() as int)],
            mm,
            mmas.len() as int,
        ),
    ensures
        pf_mma_sites_inv(
            lay,
            step.lines,
            step.after,
            acc_regs,
            lds,
            mmas.push(mm),
            step.lo,
            (mm.pc + 1) as usize,
            step.next,
        ),
{
    reveal(pf_mma_sites_inv);
    let npc = (mm.pc + 1) as usize;
    let mmas2 = mmas.push(mm);
    let k_cur = pf_mma_k0(mmas.len() as int);
    assert(k_cur == (mmas.len() as int) / 8 && 0 <= k_cur && 4 * k_cur + 3 < lds.len() && 4 * k_cur
        + 4 == lds.len() && 0 <= pf_mma_a_idx(mmas.len() as int) < lds.len() && 0 <= pf_mma_b_idx(
        mmas.len() as int,
    ) < lds.len()) by {
        reveal(pf_mma_k0);
        reveal(pf_mma_a_idx);
        reveal(pf_mma_b_idx);
    }
    assert(step.lo <= lds[4 * k_cur + 3].pc < step.pc);
    assert forall|i: int, j: int| 0 <= i < j < mmas2.len() implies (#[trigger] mmas2[i]).pc < (
    #[trigger] mmas2[j]).pc by {
        if j < mmas.len() {
            assert(mmas2[i] == mmas[i] && mmas2[j] == mmas[j]);
        } else {
            assert(mmas2[i] == mmas[i] && mmas[i].pc < step.pc <= mm.pc);
        }
    }
    assert forall|i: int| #![trigger lds[i]] 0 <= i < lds.len() implies {
        let ldi = lds[i];
        &&& step.lo <= ldi.pc < npc
        &&& pf_ld_site_ok(
            lay,
            step.lines,
            step.after[ldi.pc as int],
            if ldi.pc + 1 == npc {
                step.next
            } else {
                step.after[ldi.pc as int + 1]
            },
            ldi,
            i,
        )
    } by {
        let ldi = lds[i];
        assert(ldi.pc < step.pc <= mm.pc && ldi.pc + 1 < npc);
        assert(step.after[ldi.pc as int] == step.before[ldi.pc as int]);
        assert(step.after[ldi.pc as int + 1] == if ldi.pc + 1 == step.pc {
            step.cur
        } else {
            step.before[ldi.pc as int + 1]
        });
    }
    assert forall|i: int|
        #![trigger mmas2[i]]
        #![trigger pf_mma_k0(i)]
        #![trigger pf_mma_a_idx(i)]
        #![trigger pf_mma_b_idx(i)]
        0 <= i < mmas2.len() implies {
        let mmi = mmas2[i];
        let k0 = pf_mma_k0(i);
        &&& 0 <= k0 && 4 * k0 + 3 < lds.len()
        &&& 0 <= pf_mma_a_idx(i) < lds.len() && 0 <= pf_mma_b_idx(i) < lds.len()
        &&& lds[4 * k0 + 3].pc < mmi.pc < npc
        &&& (4 * k0 + 4 < lds.len() ==> mmi.pc < lds[4 * k0 + 4].pc)
        &&& pf_mma_site_ok(
            step.lines,
            step.after[mmi.pc as int],
            if mmi.pc + 1 == npc {
                step.next
            } else {
                step.after[mmi.pc as int + 1]
            },
            acc_regs,
            lds[pf_mma_a_idx(i)],
            lds[pf_mma_b_idx(i)],
            mmi,
            i,
        )
    } by {
        if i < mmas.len() {
            let mmi = mmas[i];
            assert(mmas2[i] == mmi && mmi.pc < step.pc <= mm.pc && mmi.pc + 1 < npc);
            assert(step.after[mmi.pc as int] == step.before[mmi.pc as int]);
            assert(step.after[mmi.pc as int + 1] == if mmi.pc + 1 == step.pc {
                step.cur
            } else {
                step.before[mmi.pc as int + 1]
            });
        } else {
            assert(mmas2[i] == mm && pf_mma_k0(i) == k_cur && mm.pc + 1 == npc);
        }
    }
    assert(mmas2 == mmas.push(mm) && npc == (mm.pc + 1) as usize && step.after.len() == npc);
    assert(forall|i: int, j: int|
        0 <= i < j < lds.len() ==> (#[trigger] lds[i]).pc < (#[trigger] lds[j]).pc);
}

/// Unpack `pf_mma_sites_inv` across the tail `[pc_end .. pc)`.
pub(super) proof fn lemma_mma_finish_sites(
    lay: PrefetchLayout,
    step: PfScanStep,
    acc_regs: Seq<RegF32>,
    lds: Seq<PfLdSite>,
    mmas: Seq<PfMmaSite>,
    pc: usize,
)
    requires
        step.lo < step.pc <= pc < step.lines.len(),
        lds.len() == 16 && mmas.len() == 32,
        step.before.len() == step.pc && step.after.len() == pc,
        mmas[31].pc + 1 == step.pc,
        forall|k: int| 0 <= k < step.pc ==> step.after[k] == step.before[k],
        pc == step.pc ==> step.next == step.cur,
        pc > step.pc ==> step.after[step.pc as int] == step.cur,
        pf_mma_sites_inv(
            lay,
            step.lines,
            step.before,
            acc_regs,
            lds,
            mmas,
            step.lo,
            step.pc,
            step.cur,
        ),
    ensures
        forall|i: int|
            0 <= i < 16 ==> {
                let ld = #[trigger] lds[i];
                &&& step.lo <= ld.pc && ld.pc + 1 < pc
                &&& (i > 0 ==> lds[i - 1].pc < ld.pc)
                &&& pf_ld_site_ok(
                    lay,
                    step.lines,
                    step.after[ld.pc as int],
                    step.after[ld.pc as int + 1],
                    ld,
                    i,
                )
            },
        forall|i: int|
            0 <= i < 32 ==> {
                let mm = #[trigger] mmas[i];
                let k0 = pf_mma_k0(i);
                &&& step.lo <= mm.pc < pc
                &&& lds[4 * k0 + 3].pc < mm.pc
                &&& (k0 < 3 ==> mm.pc < lds[4 * (k0 + 1)].pc)
                &&& (i > 0 ==> mmas[i - 1].pc < mm.pc)
                &&& pf_mma_site_ok(
                    step.lines,
                    step.after[mm.pc as int],
                    if mm.pc + 1 == pc {
                        step.next
                    } else {
                        step.after[mm.pc as int + 1]
                    },
                    acc_regs,
                    lds[pf_mma_a_idx(i)],
                    lds[pf_mma_b_idx(i)],
                    mm,
                    i,
                )
            },
{
    reveal(pf_mma_sites_inv);
    assert(pf_mma_k0(31) == 3) by {
        reveal(pf_mma_k0);
    }
    assert forall|i: int| 0 <= i < 16 implies {
        let ldi = #[trigger] lds[i];
        step.lo <= ldi.pc && ldi.pc + 1 < pc && (i > 0 ==> lds[i - 1].pc < ldi.pc) && pf_ld_site_ok(
            lay,
            step.lines,
            step.after[ldi.pc as int],
            step.after[ldi.pc as int + 1],
            ldi,
            i,
        )
    } by {
        let ldi = lds[i];
        if i > 0 {
            assert(lds[i - 1].pc < ldi.pc);
        }
        assert(ldi.pc < mmas[31].pc);
        assert(step.after[ldi.pc as int] == step.before[ldi.pc as int]);
        assert(step.after[ldi.pc as int + 1] == step.before[ldi.pc as int + 1]);
    }
    assert forall|i: int| 0 <= i < 32 implies {
        let mmi = #[trigger] mmas[i];
        let k0 = pf_mma_k0(i);
        &&& step.lo <= mmi.pc < pc
        &&& lds[4 * k0 + 3].pc < mmi.pc
        &&& (k0 < 3 ==> mmi.pc < lds[4 * (k0 + 1)].pc)
        &&& (i > 0 ==> mmas[i - 1].pc < mmi.pc)
        &&& pf_mma_site_ok(
            step.lines,
            step.after[mmi.pc as int],
            if mmi.pc + 1 == pc {
                step.next
            } else {
                step.after[mmi.pc as int + 1]
            },
            acc_regs,
            lds[pf_mma_a_idx(i)],
            lds[pf_mma_b_idx(i)],
            mmi,
            i,
        )
    } by {
        let mmi = mmas[i];
        let k0 = pf_mma_k0(i);
        if i > 0 {
            assert(mmas[i - 1].pc < mmi.pc);
        }
        assert(step.lo <= lds[4 * k0 + 3].pc);
        assert(step.after[mmi.pc as int] == step.before[mmi.pc as int]);
        assert((if mmi.pc + 1 == pc {
            step.next
        } else {
            step.after[mmi.pc as int + 1]
        }) == (if mmi.pc + 1 == step.pc {
            step.cur
        } else {
            step.before[mmi.pc as int + 1]
        }));
    }
}

} // verus!
