//! Iteration-invariance predicates and symbolic loop-entry (`iter == 0`) /
//! loop-backedge (`iter -> iter + 1`) agreement transfer lemmas.
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Whether `PfSymU32` evaluates identically for all `ec.iter`.
pub open spec fn pf_sym_u32_iter_inv(v: PfSymU32) -> bool {
    match v {
        PfSymU32::LoopK
        | PfSymU32::LoopKNext
        | PfSymU32::LoopKProd
        | PfSymU32::LoopKProdNext
        | PfSymU32::CSlot
        | PfSymU32::CSlotOff8
        | PfSymU32::CSlotPlus1
        | PfSymU32::CSlotAdv
        | PfSymU32::CPar
        | PfSymU32::CParFlip
        | PfSymU32::CParAdv
        | PfSymU32::PSlot
        | PfSymU32::PSlotOff8
        | PfSymU32::PSlotPlus1
        | PfSymU32::PSlotAdv
        | PfSymU32::PPar
        | PfSymU32::PParFlip
        | PfSymU32::PParAdv => false,
        PfSymU32::SmemAddr { slot_kind, .. }
        | PfSymU32::SwzAddr { slot_kind, .. }
        | PfSymU32::GmmaShr4 { slot_kind, .. }
        | PfSymU32::GmmaLo14 { slot_kind, .. } => slot_kind == 0,
        _ => true,
    }
}

/// Whether `PfSymU64` evaluates identically for all `ec.iter`.
pub open spec fn pf_sym_u64_iter_inv(v: PfSymU64) -> bool {
    match v {
        PfSymU64::GmmaWide { slot_kind, .. } | PfSymU64::GmmaDesc { slot_kind, .. } => {
            slot_kind == 0
        },
        _ => true,
    }
}

/// Whether `PfSymPred` evaluates identically for all `ec.iter`.
pub open spec fn pf_sym_pred_iter_inv(v: PfSymPred) -> bool {
    matches!(v, PfSymPred::Unknown | PfSymPred::IsLeader)
}

pub fn pf_exec_u32_iter_inv(v: PfSymU32) -> (ok: bool)
    ensures
        ok == pf_sym_u32_iter_inv(v),
{
    match v {
        PfSymU32::LoopK
        | PfSymU32::LoopKNext
        | PfSymU32::LoopKProd
        | PfSymU32::LoopKProdNext
        | PfSymU32::CSlot
        | PfSymU32::CSlotOff8
        | PfSymU32::CSlotPlus1
        | PfSymU32::CSlotAdv
        | PfSymU32::CPar
        | PfSymU32::CParFlip
        | PfSymU32::CParAdv
        | PfSymU32::PSlot
        | PfSymU32::PSlotOff8
        | PfSymU32::PSlotPlus1
        | PfSymU32::PSlotAdv
        | PfSymU32::PPar
        | PfSymU32::PParFlip
        | PfSymU32::PParAdv => false,
        PfSymU32::SmemAddr { slot_kind, .. }
        | PfSymU32::SwzAddr { slot_kind, .. }
        | PfSymU32::GmmaShr4 { slot_kind, .. }
        | PfSymU32::GmmaLo14 { slot_kind, .. } => slot_kind == 0,
        _ => true,
    }
}

pub fn pf_exec_u64_iter_inv(v: PfSymU64) -> (ok: bool)
    ensures
        ok == pf_sym_u64_iter_inv(v),
{
    match v {
        PfSymU64::GmmaWide { slot_kind, .. } | PfSymU64::GmmaDesc { slot_kind, .. } => {
            slot_kind == 0
        },
        _ => true,
    }
}

pub fn pf_exec_pred_iter_inv(v: PfSymPred) -> (ok: bool)
    ensures
        ok == pf_sym_pred_iter_inv(v),
{
    matches!(v, PfSymPred::Unknown | PfSymPred::IsLeader)
}

/// Loop-entry symbolic transfer at `iter == 0` (`pre` -> `hdr`), also extracting zeroed accumulators.
pub proof fn lemma_pf_loop_entry_agrees(
    pre: PfSymFile,
    hdr: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    acc_regs: Seq<RegF32>,
)
    requires
        2 <= ac.ec.stages <= 16 && ac.ec.iter == 0,
        hdr.f@.len() <= u32::MAX,
        ac.ec.acc_words.len() == acc_regs.len() && ac.ec.acc_ideals.len() == acc_regs.len()
            && ac.ec.acc_has_override.len() == acc_regs.len(),
        forall|ai: int|
            0 <= ai < acc_regs.len() ==> ac.ec.acc_words[ai] == 0int && ac.ec.acc_ideals[ai]
                == Cut::point(0real) && !ac.ec.acc_has_override[ai],
        pf_sym_loop_entry_ok(ac.ec.stages as u32, acc_regs, pre, hdr),
        pre.agrees(ac, th, iv),
    ensures
        hdr.agrees(ac, th, iv),
        forall|ai: int|
            0 <= ai < acc_regs.len() ==> spec_current_f(th, #[trigger] acc_regs[ai]) == Ok(0int)
                && ideal_reg(th, iv, acc_regs[ai]) == Some(Cut::point(0real)),
{
    reveal(PfSymFile::agrees);
    let st = ac.ec.stages;
    let pref = (st - 1) as nat;
    lemma_small_mod(0nat, st);
    lemma_small_mod(pref, st);
    assert(0nat / st == 0nat && pref / st == 0nat) by {
        lemma_fundamental_div_mod_converse(0, st as int, 0, 0);
        lemma_fundamental_div_mod_converse(pref as int, st as int, 0, pref as int);
    }
    assert forall|i: int| 0 <= i < hdr.r@.len() implies match pf_eval_u32(
        &ac.l,
        ac.place,
        ac.ctx,
        ac.ec,
        #[trigger] hdr.r@[i],
    ) {
        Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
        None => true,
    } by {
        assert(pf_sym_loop_entry_u32(st as u32, pre.r@[i], hdr.r@[i]));
    }
    assert forall|i: int| 0 <= i < hdr.rd@.len() implies match pf_eval_u64(
        &ac.l,
        ac.place,
        ac.ctx,
        ac.ec,
        #[trigger] hdr.rd@[i],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
        None => true,
    } by {
        if hdr.rd@[i] != PfSymU64::Unknown {
            assert(pre.rd@[i] == hdr.rd@[i]);
        }
    }
    assert forall|i: int| 0 <= i < hdr.p@.len() implies match pf_eval_pred(
        ac.ctx,
        ac.ec,
        #[trigger] hdr.p@[i],
    ) {
        Some(b) => th.p[i] == Some(b),
        None => true,
    } by {
        if hdr.p@[i] != PfSymPred::Unknown {
            assert(pre.p@[i] == hdr.p@[i]);
        }
    }
    assert forall|i: int| 0 <= i < hdr.f@.len() implies match pf_eval_f32(
        ac.ec,
        #[trigger] hdr.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i] == Some(
            bits,
        ) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        hdr.f@[i] matches PfSymF32::Acc(k) && (k as int) < ac.ec.acc_has_override.len()
            && ac.ec.acc_has_override[k as int] ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        if let PfSymF32::Acc(k) = hdr.f@[i] {
            let ki = k as int;
            assert(ki < acc_regs.len() && acc_regs[ki].id == i as u32);
            assert(pre.f@[acc_regs[ki].id as int] == PfSymF32::Zero);
            assert(pre.f@[i] == PfSymF32::Zero);
        }
    }
    assert forall|ai: int| 0 <= ai < acc_regs.len() implies spec_current_f(
        th,
        #[trigger] acc_regs[ai],
    ) == Ok(0int) && ideal_reg(th, iv, acc_regs[ai]) == Some(Cut::point(0real)) by {
        let rid = acc_regs[ai].id as int;
        assert(pre.f@[rid] == PfSymF32::Zero);
    }
}

/// Loop-backedge symbolic transfer (`iter -> iter + 1`).
pub proof fn lemma_pf_loop_back_agrees(
    end: PfSymFile,
    hdr: PfSymFile,
    ac1: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    acc_regs: Seq<RegF32>,
)
    requires
        2 <= ac1.ec.stages <= 16,
        pf_sym_loop_back_ok(acc_regs, end, hdr),
        end.agrees(ac1, th, iv),
    ensures
        hdr.agrees(PfAgreeCtx { ec: PfEvalCtx { iter: ac1.ec.iter + 1, ..ac1.ec }, ..ac1 }, th, iv),
{
    reveal(PfSymFile::agrees);
    let ac2 = PfAgreeCtx { ec: PfEvalCtx { iter: ac1.ec.iter + 1, ..ac1.ec }, ..ac1 };
    assert forall|i: int| 0 <= i < hdr.r@.len() implies match pf_eval_u32(
        &ac2.l,
        ac2.place,
        ac2.ctx,
        ac2.ec,
        #[trigger] hdr.r@[i],
    ) {
        Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
        None => true,
    } by {
        assert(pf_sym_loop_back_u32(end.r@[i], hdr.r@[i]));
    }
    assert forall|i: int| 0 <= i < hdr.rd@.len() implies match pf_eval_u64(
        &ac2.l,
        ac2.place,
        ac2.ctx,
        ac2.ec,
        #[trigger] hdr.rd@[i],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
        None => true,
    } by {
        if hdr.rd@[i] != PfSymU64::Unknown {
            assert(end.rd@[i] == hdr.rd@[i] && pf_sym_u64_iter_inv(hdr.rd@[i]));
        }
    }
    assert forall|i: int| 0 <= i < hdr.p@.len() implies match pf_eval_pred(
        ac2.ctx,
        ac2.ec,
        #[trigger] hdr.p@[i],
    ) {
        Some(b) => th.p[i] == Some(b),
        None => true,
    } by {
        if hdr.p@[i] != PfSymPred::Unknown {
            assert(end.p@[i] == hdr.p@[i] && pf_sym_pred_iter_inv(hdr.p@[i]));
        }
    }
    assert forall|i: int| 0 <= i < hdr.f@.len() implies match pf_eval_f32(
        ac2.ec,
        #[trigger] hdr.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i] == Some(
            bits,
        ) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        hdr.f@[i] matches PfSymF32::Acc(k) && (k as int) < ac2.ec.acc_has_override.len()
            && ac2.ec.acc_has_override[k as int] ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        if hdr.f@[i] != PfSymF32::Unknown {
            assert(end.f@[i] == hdr.f@[i]);
        }
    }
}

} // verus!
