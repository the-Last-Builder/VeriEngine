//! Shared verified scanning and checking helpers for `prefetch_extract_loop`,
//! `prefetch_extract_body`, and `prefetch_extract`: pure-line weakening,
//! `inst_writes_r` exec checker, `MbarrierWaitParity` triple extraction, and
//! loop-entry / loop-backedge symbolic subsumption checkers.
use super::prefetch_extract_util::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_loop::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Weakening `pf_pure_line_ok` post-state via `pf_sym_subsumes`.
pub(super) proof fn lemma_pf_pure_line_weaken(
    l: &CoreLaunch,
    env: PfSymEnv,
    line: FlatPtxLine,
    st: PfSymFile,
    next: PfSymFile,
    weak: PfSymFile,
)
    requires
        pf_pure_line_ok(l, env, line, st, next),
        pf_sym_subsumes(next, weak),
    ensures
        pf_pure_line_ok(l, env, line, st, weak),
{
    reveal(pf_pure_line_ok);
    match line {
        FlatPtxLine::Label { .. } => {},
        FlatPtxLine::Inst { inst } => {
            assert forall|
                s: OpSpec,
                inp: InputState,
                place: Placement,
                ctx: ThreadContext,
                ec: PfEvalCtx,
                th: ThreadState,
                iv: IdealValues,
            |
                env.valid_at(&s, l, &inp, place, ctx, ec) && st.agrees(
                    PfAgreeCtx { l: *l, place, ctx, ec },
                    th,
                    iv,
                ) implies pf_inst_step_ok(l, place, ctx, ec, inst, weak, th, iv) by {
                let ac = PfAgreeCtx { l: *l, place, ctx, ec };
                assert(pf_inst_step_ok(l, place, ctx, ec, inst, next, th, iv));
                match inst {
                    KernelInst::SmemBase { dst_r, region_id } => {
                        let rg = verikernel_model::launch::placement::general_binding(
                            l,
                            place,
                            region_id,
                        )->Some_0;
                        lemma_pf_agrees_subsumes(
                            next,
                            weak,
                            ac,
                            spec_with_pc(spec_set_r(th, dst_r.id, rg.base as int), th.pc + 1),
                            iv,
                        );
                    },
                    KernelInst::LoadParamTensorMap { dst_rd, param_id } => {
                        lemma_pf_agrees_subsumes(
                            next,
                            weak,
                            ac,
                            spec_with_pc(
                                spec_set_rd(th, dst_rd.id, ctx.params_u64[param_id] as int),
                                th.pc + 1,
                            ),
                            iv,
                        );
                    },
                    _ => {
                        let th2 = spec_exec_inst(inst, ctx, th)->Ok_0;
                        let iv2 = ideal_transfer(inst, th, iv)->Some_0;
                        lemma_pf_agrees_subsumes(next, weak, ac, spec_with_pc(th2, th.pc + 1), iv2);
                    },
                }
            }
        },
        _ => {},
    }
}

/// Verified executable check for `inst_writes_r(inst, id)`.
pub(super) fn pf_exec_inst_writes_r(inst: &KernelInst, id: u32) -> (w: bool)
    ensures
        w == inst_writes_r(*inst, id),
{
    match *inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::MovU32 { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::SelpU32 { dst_r, .. }
        | KernelInst::LdGlobalU32 { dst_r, .. }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. }
        | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => dst_r.id == id,
        KernelInst::LdMatrixX4B16 { dst_r4, .. } => dst_r4[0].id == id || dst_r4[1].id == id
            || dst_r4[2].id == id || dst_r4[3].id == id,
        _ => false,
    }
}

/// Verified executable check for `pf_sym_loop_entry_u32`.
fn pf_check_loop_entry_u32(stages: u32, pre: PfSymU32, hdr: PfSymU32) -> (ok: bool)
    requires
        2 <= stages <= 16,
    ensures
        ok == pf_sym_loop_entry_u32(stages, pre, hdr),
{
    if matches!(hdr, PfSymU32::Unknown) || eq_pf_u32(pre, hdr) {
        return true;
    }
    match hdr {
        PfSymU32::LoopK | PfSymU32::CSlot | PfSymU32::CPar => eq_pf_u32(pre, PfSymU32::Const(0)),
        PfSymU32::PSlot => eq_pf_u32(pre, PfSymU32::Const(stages - 1)),
        PfSymU32::PPar => eq_pf_u32(pre, PfSymU32::Const(1)),
        PfSymU32::LoopKProd => eq_pf_u32(pre, PfSymU32::Const((stages - 1) * 64)),
        _ => false,
    }
}

/// Verified executable check for `pf_sym_loop_entry_ok`.
pub(super) fn pf_check_loop_entry(
    stages: u32,
    acc_regs: &Vec<RegF32>,
    pre: &PfSymFile,
    hdr: &PfSymFile,
) -> (ok: bool)
    requires
        2 <= stages <= 16,
        acc_regs@.len() <= u32::MAX as usize,
        hdr.f@.len() <= u32::MAX as usize,
    ensures
        ok == pf_sym_loop_entry_ok(stages, acc_regs@, *pre, *hdr),
{
    if pre.r.len() != hdr.r.len() || pre.rd.len() != hdr.rd.len() || pre.p.len() != hdr.p.len()
        || pre.f.len() != hdr.f.len() || !pf_check_f_exact_acc(hdr, acc_regs) {
        return false;
    }
    let mut i: usize = 0;
    while i < pre.r.len()
        invariant
            2 <= stages <= 16,
            0 <= i <= pre.r@.len() == hdr.r@.len(),
            forall|k: int| 0 <= k < i ==> pf_sym_loop_entry_u32(stages, pre.r@[k], hdr.r@[k]),
        decreases pre.r@.len() - i,
    {
        if !pf_check_loop_entry_u32(stages, pre.r[i], hdr.r[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < pre.rd.len()
        invariant
            0 <= i <= pre.rd@.len() == hdr.rd@.len(),
            forall|k: int|
                0 <= k < i ==> hdr.rd@[k] == PfSymU64::Unknown || pre.rd@[k] == hdr.rd@[k],
        decreases pre.rd@.len() - i,
    {
        if !matches!(hdr.rd[i], PfSymU64::Unknown) && !eq_pf_u64(pre.rd[i], hdr.rd[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < pre.p.len()
        invariant
            0 <= i <= pre.p@.len() == hdr.p@.len(),
            forall|k: int| 0 <= k < i ==> hdr.p@[k] == PfSymPred::Unknown || pre.p@[k] == hdr.p@[k],
        decreases pre.p@.len() - i,
    {
        if !matches!(hdr.p[i], PfSymPred::Unknown) && !eq_pf_pred(pre.p[i], hdr.p[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            pf_f_exact_acc(*hdr, acc_regs@),
            pre.f@.len() == hdr.f@.len(),
            forall|k: int| 0 <= k < i ==> pre.f@[acc_regs@[k].id as int] == PfSymF32::Zero,
        decreases acc_regs@.len() - i,
    {
        if !eq_pf_f32(pre.f[acc_regs[i].id as usize], PfSymF32::Zero) {
            return false;
        }
        i += 1;
    }
    true
}

/// Verified executable check for `pf_sym_loop_back_u32`.
fn pf_check_loop_back_u32(end: PfSymU32, hdr: PfSymU32) -> (ok: bool)
    ensures
        ok == pf_sym_loop_back_u32(end, hdr),
{
    if matches!(hdr, PfSymU32::Unknown) || (eq_pf_u32(end, hdr) && pf_exec_u32_iter_inv(hdr)) {
        return true;
    }
    match hdr {
        PfSymU32::LoopK => eq_pf_u32(end, PfSymU32::LoopKNext),
        PfSymU32::LoopKProd => eq_pf_u32(end, PfSymU32::LoopKProdNext),
        PfSymU32::CSlot => eq_pf_u32(end, PfSymU32::CSlotAdv),
        PfSymU32::CPar => eq_pf_u32(end, PfSymU32::CParAdv),
        PfSymU32::PSlot => eq_pf_u32(end, PfSymU32::PSlotAdv),
        PfSymU32::PPar => eq_pf_u32(end, PfSymU32::PParAdv),
        _ => false,
    }
}

/// Verified executable check for `pf_sym_loop_back_ok`.
pub(super) fn pf_check_loop_back(acc_regs: &Vec<RegF32>, end: &PfSymFile, hdr: &PfSymFile) -> (ok:
    bool)
    requires
        acc_regs@.len() <= u32::MAX as usize,
        hdr.f@.len() <= u32::MAX as usize,
    ensures
        ok == pf_sym_loop_back_ok(acc_regs@, *end, *hdr),
{
    if end.r.len() != hdr.r.len() || end.rd.len() != hdr.rd.len() || end.p.len() != hdr.p.len()
        || end.f.len() != hdr.f.len() || !pf_check_f_exact_acc(hdr, acc_regs) {
        return false;
    }
    let mut i: usize = 0;
    while i < end.r.len()
        invariant
            0 <= i <= end.r@.len() == hdr.r@.len(),
            forall|k: int| 0 <= k < i ==> pf_sym_loop_back_u32(end.r@[k], hdr.r@[k]),
        decreases end.r@.len() - i,
    {
        if !pf_check_loop_back_u32(end.r[i], hdr.r[i]) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < end.rd.len()
        invariant
            0 <= i <= end.rd@.len() == hdr.rd@.len(),
            forall|k: int|
                0 <= k < i ==> hdr.rd@[k] == PfSymU64::Unknown || (end.rd@[k] == hdr.rd@[k]
                    && pf_sym_u64_iter_inv(hdr.rd@[k])),
        decreases end.rd@.len() - i,
    {
        if !matches!(hdr.rd[i], PfSymU64::Unknown) && !(eq_pf_u64(end.rd[i], hdr.rd[i])
            && pf_exec_u64_iter_inv(hdr.rd[i])) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < end.p.len()
        invariant
            0 <= i <= end.p@.len() == hdr.p@.len(),
            forall|k: int|
                0 <= k < i ==> hdr.p@[k] == PfSymPred::Unknown || (end.p@[k] == hdr.p@[k]
                    && pf_sym_pred_iter_inv(hdr.p@[k])),
        decreases end.p@.len() - i,
    {
        if !matches!(hdr.p[i], PfSymPred::Unknown) && !(eq_pf_pred(end.p[i], hdr.p[i])
            && pf_exec_pred_iter_inv(hdr.p[i])) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < end.f.len()
        invariant
            0 <= i <= end.f@.len() == hdr.f@.len(),
            forall|k: int| 0 <= k < i ==> hdr.f@[k] == PfSymF32::Unknown || end.f@[k] == hdr.f@[k],
        decreases end.f@.len() - i,
    {
        if !matches!(hdr.f[i], PfSymF32::Unknown) && !eq_pf_f32(end.f[i], hdr.f[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Step pure lines inside `[start, lim)` until a `MbarrierWaitParity` retry triple
/// `(Label(lbl), MbarrierWaitParity(tgt, par, pred), BranchIf(pred, neg=true, lbl))`,
/// weakening `pred` to `Unknown` at `lbl_pc` so `pf_wait_triple_ok` holds.
pub(super) fn pf_step_until_wait_triple(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
    lim: usize,
) -> (out: Option<(usize, MbarTarget, ParityOperand, Pred, PfSymFile)>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let (lbl_pc, tgt, par, pred, cur_after) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= lbl_pc && lbl_pc + 3 <= lim
            &&& sa.len() == lbl_pc + 3
            &&& pf_sym_dims_ok(cur_after, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < lbl_pc + 3 ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& pf_sym_subsumes(cur_in, sa[start as int])
            &&& (start < lbl_pc ==> sa[start as int] == cur_in)
            &&& (forall|q: int|
                start <= q < lbl_pc ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[q],
                    sa[q],
                    sa[q + 1],
                ))
            &&& (exists|lbl: u32|
                lines@[lbl_pc as int] == (FlatPtxLine::Label { id: lbl }) && spec_find_label(
                    lines@,
                    lbl,
                ) == Some(lbl_pc as nat) && lines@[lbl_pc as int + 2] == (FlatPtxLine::BranchIf {
                    pred,
                    negated: true,
                    target_label: lbl,
                }))
            &&& lines@[lbl_pc as int + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity { target: tgt, parity: par, pred },
            })
            &&& (pred.id as int) < sa[lbl_pc as int + 1].p@.len()
            &&& pf_sym_subsumes(sa[lbl_pc as int], sa[lbl_pc as int + 1])
            &&& (forall|i: int|
                0 <= i < sa[lbl_pc as int + 1].r@.len() ==> (#[trigger] sa[lbl_pc as int + 2].r@[i])
                    == sa[lbl_pc as int + 1].r@[i])
            &&& (forall|i: int|
                0 <= i < sa[lbl_pc as int + 1].rd@.len() ==> (#[trigger] sa[lbl_pc as int
                    + 2].rd@[i]) == sa[lbl_pc as int + 1].rd@[i])
            &&& (forall|i: int|
                0 <= i < sa[lbl_pc as int + 1].f@.len() ==> (#[trigger] sa[lbl_pc as int + 2].f@[i])
                    == sa[lbl_pc as int + 1].f@[i])
            &&& (forall|i: int|
                0 <= i < sa[lbl_pc as int + 1].p@.len() ==> (#[trigger] sa[lbl_pc as int + 2].p@[i])
                    == if i == pred.id as int {
                    PfSymPred::Unknown
                } else {
                    sa[lbl_pc as int + 1].p@[i]
                })
            &&& pf_sym_subsumes(sa[lbl_pc as int + 2], sa[lbl_pc as int])
            &&& pf_sym_subsumes(sa[lbl_pc as int + 2], cur_after)
        },
{
    let mut pc = start;
    let mut cur = cur_in;
    while pc < lim
        invariant
            start <= pc <= lim <= lines@.len(),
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
        decreases lim - pc,
    {
        if lim - pc >= 3 {
            if let FlatPtxLine::Label { id: lbl } = lines[pc] {
                if let FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                } = lines[pc + 1] {
                    if let FlatPtxLine::BranchIf { pred: bp, negated: true, target_label } =
                        lines[pc + 2] {
                        if bp.id == pred.id && target_label == lbl && (pred.id as usize)
                            < cur.p.len() {
                            let found = pf_find_label(lines, lbl)?;
                            if found != pc {
                                return None;
                            }
                            let mut weak = cur.clone_file();
                            weak.p.set(pred.id as usize, PfSymPred::Unknown);
                            let wait_sym = weak.clone_file();
                            let br_sym = weak.clone_file();
                            let after_sym = weak.clone_file();
                            proof {
                                assert(pf_sym_subsumes(cur, weak));
                                if pc > start {
                                    lemma_pf_pure_line_weaken(
                                        l,
                                        *env,
                                        lines@[pc as int - 1],
                                        sym_at@[pc as int - 1],
                                        cur,
                                        weak,
                                    );
                                }
                            }
                            sym_at.push(weak);
                            sym_at.push(wait_sym);
                            sym_at.push(br_sym);
                            return Some((pc, target, parity, pred, after_sym));
                        }
                    }
                }
            }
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

} // verus!
