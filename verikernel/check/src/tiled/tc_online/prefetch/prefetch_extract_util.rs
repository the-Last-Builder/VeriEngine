//! Shared verified executable helpers for `prefetch_extract_*`: label lookup,
//! symbolic file intersection, pure-range stepping, and `MbarrierWaitParity`
//! retry-triple extraction.
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use super::prefetch_sym_step_u64::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// Linear-time verified lookup of the first `FlatPtxLine::Label { id == lbl }`.
pub(super) fn pf_find_label(lines: &Vec<FlatPtxLine>, lbl: u32) -> (out: Option<usize>)
    ensures
        out is Some ==> {
            let pc = out->Some_0;
            pc < lines@.len() && spec_find_label(lines@, lbl) == Some(pc as nat)
        },
{
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            0 <= i <= lines@.len(),
            forall|k: int| 0 <= k < i ==> lines@[k] != (FlatPtxLine::Label { id: lbl }),
        decreases lines@.len() - i,
    {
        if matches!(lines[i], FlatPtxLine::Label { id } if id == lbl) {
            proof {
                lemma_find_label_at(lines@, lbl, i as nat);
            }
            return Some(i);
        }
        i += 1;
    }
    None
}

proof fn lemma_find_label_at(lines: Seq<FlatPtxLine>, lbl: u32, idx: nat)
    requires
        idx < lines.len(),
        lines[idx as int] == (FlatPtxLine::Label { id: lbl }),
        forall|k: int| 0 <= k < idx ==> lines[k] != (FlatPtxLine::Label { id: lbl }),
    ensures
        spec_find_label(lines, lbl) == Some(idx),
{
    lemma_find_label_from(lines, lbl, 0, idx);
}

proof fn lemma_find_label_from(lines: Seq<FlatPtxLine>, lbl: u32, start: nat, idx: nat)
    requires
        start <= idx < lines.len(),
        lines[idx as int] == (FlatPtxLine::Label { id: lbl }),
        forall|k: int| start <= k < idx ==> lines[k] != (FlatPtxLine::Label { id: lbl }),
    ensures
        spec_find_label_from(lines, lbl, start) == Some(idx),
    decreases idx - start,
{
    if start < idx {
        lemma_find_label_from(lines, lbl, start + 1, idx);
    }
}

/// Executable check for `pf_mbar_matches`.
pub(super) fn pf_check_mbar(
    sym: &PfSymFile,
    target: MbarTarget,
    region: u32,
    slot_kind: u8,
    stride: u32,
    off: u32,
) -> (ok: bool)
    ensures
        ok == pf_mbar_matches(*sym, target, region, slot_kind, stride, off),
{
    match target {
        MbarTarget::StaticRegion { region_id } => region_id == region && slot_kind == 0 && off == 0,
        MbarTarget::AddrReg { addr } => {
            (addr.id as usize) < sym.r.len() && eq_pf_u32(
                sym.r[addr.id as usize],
                PfSymU32::SmemAddr { region, slot_kind, stride, off },
            )
        },
    }
}

/// Meet (intersection) of two symbolic files of equal shape: keeps identical entries, drops mismatches to `Unknown`.
pub(super) fn pf_sym_meet(a: &PfSymFile, b: &PfSymFile) -> (out: PfSymFile)
    requires
        a.r@.len() == b.r@.len() && a.rd@.len() == b.rd@.len() && a.p@.len() == b.p@.len()
            && a.f@.len() == b.f@.len(),
    ensures
        pf_sym_subsumes(*a, out),
        pf_sym_subsumes(*b, out),
{
    let mut r: Vec<PfSymU32> = Vec::with_capacity(a.r.len());
    let mut i: usize = 0;
    while i < a.r.len()
        invariant
            0 <= i <= a.r@.len() && a.r@.len() == b.r@.len() && r@.len() == i,
            forall|k: int|
                0 <= k < i ==> (r@[k] == PfSymU32::Unknown || (a.r@[k] == r@[k] && b.r@[k]
                    == r@[k])),
        decreases a.r@.len() - i,
    {
        r.push(
            if eq_pf_u32(a.r[i], b.r[i]) {
                a.r[i]
            } else {
                PfSymU32::Unknown
            },
        );
        i += 1;
    }
    let mut rd: Vec<PfSymU64> = Vec::with_capacity(a.rd.len());
    let mut i: usize = 0;
    while i < a.rd.len()
        invariant
            0 <= i <= a.rd@.len() && a.rd@.len() == b.rd@.len() && rd@.len() == i,
            forall|k: int|
                0 <= k < i ==> (rd@[k] == PfSymU64::Unknown || (a.rd@[k] == rd@[k] && b.rd@[k]
                    == rd@[k])),
        decreases a.rd@.len() - i,
    {
        rd.push(
            if eq_pf_u64(a.rd[i], b.rd[i]) {
                a.rd[i]
            } else {
                PfSymU64::Unknown
            },
        );
        i += 1;
    }
    let mut p: Vec<PfSymPred> = Vec::with_capacity(a.p.len());
    let mut i: usize = 0;
    while i < a.p.len()
        invariant
            0 <= i <= a.p@.len() && a.p@.len() == b.p@.len() && p@.len() == i,
            forall|k: int|
                0 <= k < i ==> (p@[k] == PfSymPred::Unknown || (a.p@[k] == p@[k] && b.p@[k]
                    == p@[k])),
        decreases a.p@.len() - i,
    {
        p.push(
            if eq_pf_pred(a.p[i], b.p[i]) {
                a.p[i]
            } else {
                PfSymPred::Unknown
            },
        );
        i += 1;
    }
    let mut f: Vec<PfSymF32> = Vec::with_capacity(a.f.len());
    let mut i: usize = 0;
    while i < a.f.len()
        invariant
            0 <= i <= a.f@.len() && a.f@.len() == b.f@.len() && f@.len() == i,
            forall|k: int|
                0 <= k < i ==> (f@[k] == PfSymF32::Unknown || (a.f@[k] == f@[k] && b.f@[k]
                    == f@[k])),
        decreases a.f@.len() - i,
    {
        f.push(
            if eq_pf_f32(a.f[i], b.f[i]) {
                a.f[i]
            } else {
                PfSymF32::Unknown
            },
        );
        i += 1;
    }
    PfSymFile { r, rd, p, f }
}

/// Executable check for `pf_f_exact_acc`.
pub(super) fn pf_check_f_exact_acc(sym: &PfSymFile, acc_regs: &Vec<RegF32>) -> (ok: bool)
    requires
        acc_regs@.len() <= u32::MAX as usize,
        sym.f@.len() <= u32::MAX as usize,
    ensures
        ok == pf_f_exact_acc(*sym, acc_regs@),
{
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len() <= u32::MAX as usize,
            forall|k: int|
                0 <= k < i ==> (acc_regs@[k].id as int) < sym.f@.len()
                    && sym.f@[acc_regs@[k].id as int] == PfSymF32::Acc(k as u32),
        decreases acc_regs@.len() - i,
    {
        let id = acc_regs[i].id as usize;
        if id >= sym.f.len() || !eq_pf_f32(sym.f[id], PfSymF32::Acc(i as u32)) {
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < sym.f.len()
        invariant
            0 <= r <= sym.f@.len() <= u32::MAX as usize,
            forall|k: int|
                0 <= k < r ==> match #[trigger] sym.f@[k] {
                    PfSymF32::Acc(idx) => (idx as int) < acc_regs@.len() && acc_regs@[idx as int].id
                        == k as u32,
                    PfSymF32::Unknown => true,
                    PfSymF32::Zero => false,
                },
        decreases sym.f@.len() - r,
    {
        match sym.f[r] {
            PfSymF32::Unknown => {},
            PfSymF32::Zero => return false,
            PfSymF32::Acc(idx) => {
                if (idx as usize) >= acc_regs.len() || acc_regs[idx as usize].id != r as u32 {
                    return false;
                }
            },
        }
        r += 1;
    }
    true
}

/// Step pure straight-line instructions over `[start .. end)`, appending `sym_at[start..end]`.
pub(super) fn pf_step_pure_range_exec(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    start: usize,
    end: usize,
) -> (out: Option<PfSymFile>)
    requires
        start <= end <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
    ensures
        out is Some ==> {
            let cur_out = out->Some_0;
            let sa = final(sym_at)@;
            &&& sa.len() == end
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (start == end ==> cur_out == cur_in)
            &&& (start < end ==> sa[start as int] == cur_in)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k < end ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& (forall|pc: int|
                start <= pc < end ==> pf_pure_line_ok(
                    l,
                    *env,
                    #[trigger] lines@[pc],
                    sa[pc],
                    if pc + 1 == end {
                        cur_out
                    } else {
                        sa[pc + 1]
                    },
                ))
        },
{
    let mut cur = cur_in;
    let mut pc = start;
    while pc < end
        invariant
            start <= pc <= end <= lines@.len(),
            sym_at@.len() == pc,
            pf_sym_dims_ok(cur, p),
            pc == start ==> cur == cur_in,
            pc > start ==> sym_at@[start as int] == cur_in,
            forall|k: int| 0 <= k < start ==> sym_at@[k] == old(sym_at)@[k],
            forall|k: int| start <= k < pc ==> pf_sym_dims_ok(#[trigger] sym_at@[k], p),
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
        decreases end - pc,
    {
        let next = pf_step_pure_line(&cur, &lines[pc], l, env)?;
        proof {
            reveal(pf_pure_line_ok);
        }
        sym_at.push(cur);
        cur = next;
        pc += 1;
    }
    Some(cur)
}

} // verus!
