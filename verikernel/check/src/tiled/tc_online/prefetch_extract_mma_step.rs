//! Per-site verified extractors (`pf_extract_one_ld`, `pf_extract_one_mma`,
//! `pf_check_no_write_r_range`) for the Blackwell `MmaScalarEpi` compute body.
use super::prefetch_extract_scan::*;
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

/// Opaque K-step index `i / 8` for MMA site `i` (avoids nonlinear div/mod inside quantifiers).
#[verifier::opaque]
pub open spec fn pf_mma_k0(i: int) -> int {
    i / 8
}

/// Opaque A-panel `ld_sites` index for MMA site `i`.
#[verifier::opaque]
pub open spec fn pf_mma_a_idx(i: int) -> int {
    4 * (i / 8) + ((i % 8) / 4)
}

/// Opaque B-panel `ld_sites` index for MMA site `i`.
#[verifier::opaque]
pub open spec fn pf_mma_b_idx(i: int) -> int {
    4 * (i / 8) + 2 + (((i % 8) % 4) / 2)
}

/// Single `LdMatrixX4B16` site check.
#[verifier::opaque]
pub open spec fn pf_ld_site_ok(
    lay: PrefetchLayout,
    lines: Seq<FlatPtxLine>,
    pre_sym: PfSymFile,
    next_sym: PfSymFile,
    ld: PfLdSite,
    idx: int,
) -> bool {
    let ks = (idx / 4) as u32;
    let is_b = (idx % 4) >= 2;
    let panel = ((idx % 4) % 2) as u32;
    let off = if is_b {
        lay.b_off
    } else {
        0u32
    };
    &&& ld.ks == ks && ld.is_b == is_b && ld.panel == panel
    &&& lines[ld.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: ld.dst_r4, addr_r: ld.addr_r, trans: false },
    })
    &&& (ld.addr_r.id as int) < pre_sym.r@.len()
    &&& pre_sym.r@[ld.addr_r.id as int] == (PfSymU32::SwzAddr {
        region: lay.arena_region,
        slot_kind: 1,
        stride: lay.slot_stride,
        off,
        row_mode: 0,
        row_extra: (16 * (panel as int)) as u32,
        col_off: (32 * (ks as int)) as u32,
    })
    &&& (forall|k: int| 0 <= k < 4 ==> (ld.dst_r4[k].id as int) < pre_sym.r@.len())
    &&& ld.dst_r4[0].id != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id && ld.dst_r4[0].id
        != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id && ld.dst_r4[1].id
        != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id
    &&& (forall|r: int|
        0 <= r < pre_sym.r@.len() ==> next_sym.r@[r] == PfSymU32::Unknown || (r
            != ld.dst_r4[0].id as int && r != ld.dst_r4[1].id as int && r != ld.dst_r4[2].id as int
            && r != ld.dst_r4[3].id as int && next_sym.r@[r] == pre_sym.r@[r]))
    &&& next_sym.rd@ == pre_sym.rd@
    &&& next_sym.p@ == pre_sym.p@
    &&& next_sym.f@ == pre_sym.f@
}

/// Single `MmaSyncBf16M16N8K16` site check.
#[verifier::opaque]
pub open spec fn pf_mma_site_ok(
    lines: Seq<FlatPtxLine>,
    pre_sym: PfSymFile,
    next_sym: PfSymFile,
    acc_regs: Seq<RegF32>,
    a_ld: PfLdSite,
    b_ld: PfLdSite,
    mm: PfMmaSite,
    idx: int,
) -> bool {
    let ks = (idx / 8) as u32;
    let sub = idx % 8;
    let mp = (sub / 4) as u32;
    let np = (sub % 4) as u32;
    let base = 4 * sub;
    &&& mm.ks == ks && mm.mp == mp && mm.np == np
    &&& lines[mm.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::MmaSyncBf16M16N8K16 {
            d_f4: mm.d_f4,
            a_r4: mm.a_r4,
            b_r2: mm.b_r2,
            c_f4: mm.d_f4,
        },
    })
    &&& mm.d_f4 == [acc_regs[base], acc_regs[base + 1], acc_regs[base + 2], acc_regs[base + 3]]
    &&& mm.a_r4 == a_ld.dst_r4
    &&& mm.b_r2 == if np % 2 == 0 {
        [b_ld.dst_r4[0], b_ld.dst_r4[2]]
    } else {
        [b_ld.dst_r4[1], b_ld.dst_r4[3]]
    }
    &&& pf_f_exact_acc(pre_sym, acc_regs)
    &&& pf_sym_subsumes(pre_sym, next_sym)
}

/// Extract one `LdMatrixX4B16` site for `(ks, p_idx)`.
pub(super) fn pf_extract_one_ld(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    cur_in: PfSymFile,
    ks: u32,
    p_idx: u32,
    start: usize,
    lim: usize,
) -> (out: Option<(PfLdSite, PfSymFile)>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        ks < 4 && p_idx < 4,
    ensures
        out is Some ==> {
            let (ld, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= ld.pc < lim
            &&& sa.len() == ld.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= ld.pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_ld_site_ok(
                *lay,
                lines@,
                sa[ld.pc as int],
                cur_out,
                ld,
                4 * (ks as int) + (p_idx as int),
            )
            &&& (forall|q: int|
                start <= q < ld.pc ==> pf_pure_line_ok(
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { .. } }) {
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
    if pc >= lim {
        return None;
    }
    let (dst_r4, addr_r) = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: false } } => {
            (dst_r4, addr_r)
        },
        _ => return None,
    };
    let is_b = p_idx >= 2;
    let panel = p_idx % 2;
    let off = if is_b {
        lay.b_off
    } else {
        0u32
    };
    if (addr_r.id as usize) >= cur.r.len() || !eq_pf_u32(
        cur.r[addr_r.id as usize],
        PfSymU32::SwzAddr {
            region: lay.arena_region,
            slot_kind: 1,
            stride: lay.slot_stride,
            off,
            row_mode: 0,
            row_extra: 16 * panel,
            col_off: 32 * ks,
        },
    ) {
        return None;
    }
    if (dst_r4[0].id as usize) >= cur.r.len() || (dst_r4[1].id as usize) >= cur.r.len() || (
    dst_r4[2].id as usize) >= cur.r.len() || (dst_r4[3].id as usize) >= cur.r.len() || dst_r4[0].id
        == dst_r4[1].id || dst_r4[0].id == dst_r4[2].id || dst_r4[0].id == dst_r4[3].id
        || dst_r4[1].id == dst_r4[2].id || dst_r4[1].id == dst_r4[3].id || dst_r4[2].id
        == dst_r4[3].id {
        return None;
    }
    let mut next = cur.clone_file();
    next.r.set(dst_r4[0].id as usize, PfSymU32::Unknown);
    next.r.set(dst_r4[1].id as usize, PfSymU32::Unknown);
    next.r.set(dst_r4[2].id as usize, PfSymU32::Unknown);
    next.r.set(dst_r4[3].id as usize, PfSymU32::Unknown);
    sym_at.push(cur);
    let ld = PfLdSite { pc, is_b, ks, panel, dst_r4, addr_r };
    proof {
        reveal(pf_ld_site_ok);
    }
    Some((ld, next))
}

/// Extract one `MmaSyncBf16M16N8K16` site for `(ks, sub)`.
pub(super) fn pf_extract_one_mma(
    p: &KernelProgram,
    l: &CoreLaunch,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    acc_regs: &Vec<RegF32>,
    a_ld: PfLdSite,
    b_ld: PfLdSite,
    cur_in: PfSymFile,
    ks: u32,
    sub: u32,
    start: usize,
    lim: usize,
) -> (out: Option<(PfMmaSite, PfSymFile)>)
    requires
        start < lim <= lines@.len(),
        old(sym_at)@.len() == start,
        pf_sym_dims_ok(cur_in, p),
        acc_regs@.len() == 32 && p.reg_f_count <= u32::MAX,
        ks < 4 && sub < 8,
    ensures
        out is Some ==> {
            let (mm, cur_out) = out->Some_0;
            let sa = final(sym_at)@;
            &&& start <= mm.pc < lim
            &&& sa.len() == mm.pc + 1
            &&& pf_sym_dims_ok(cur_out, p)
            &&& (forall|k: int| 0 <= k < start ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int| start <= k <= mm.pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[start as int] == cur_in
            &&& pf_mma_site_ok(
                lines@,
                sa[mm.pc as int],
                cur_out,
                acc_regs@,
                a_ld,
                b_ld,
                mm,
                8 * (ks as int) + (sub as int),
            )
            &&& (forall|q: int|
                start <= q < mm.pc ==> pf_pure_line_ok(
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
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { .. } }) {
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
    if pc >= lim {
        return None;
    }
    let (d_f4, a_r4, b_r2, c_f4) = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } } => (
            d_f4,
            a_r4,
            b_r2,
            c_f4,
        ),
        _ => return None,
    };
    let mp = sub / 4;
    let np = sub % 4;
    let base = (4 * sub) as usize;
    let exp_b = if np % 2 == 0 {
        [b_ld.dst_r4[0], b_ld.dst_r4[2]]
    } else {
        [b_ld.dst_r4[1], b_ld.dst_r4[3]]
    };
    if d_f4[0].id != c_f4[0].id || d_f4[1].id != c_f4[1].id || d_f4[2].id != c_f4[2].id
        || d_f4[3].id != c_f4[3].id || d_f4[0].id != acc_regs[base].id || d_f4[1].id
        != acc_regs[base + 1].id || d_f4[2].id != acc_regs[base + 2].id || d_f4[3].id
        != acc_regs[base + 3].id || a_r4[0].id != a_ld.dst_r4[0].id || a_r4[1].id
        != a_ld.dst_r4[1].id || a_r4[2].id != a_ld.dst_r4[2].id || a_r4[3].id != a_ld.dst_r4[3].id
        || b_r2[0].id != exp_b[0].id || b_r2[1].id != exp_b[1].id || !pf_check_f_exact_acc(
        &cur,
        acc_regs,
    ) {
        return None;
    }
    let next = cur.clone_file();
    sym_at.push(cur);
    let mm = PfMmaSite { pc, ks, mp, np, d_f4, a_r4, b_r2 };
    proof {
        assert(d_f4 == c_f4);
        assert(d_f4 == [
            acc_regs@[base as int],
            acc_regs@[base as int + 1],
            acc_regs@[base as int + 2],
            acc_regs@[base as int + 3],
        ]);
        assert(a_r4 == a_ld.dst_r4);
        assert(b_r2 == exp_b);
        reveal(pf_mma_site_ok);
    }
    Some((mm, next))
}

/// Verified check that no instruction in `(lo_pc, hi_pc)` writes register `rid`.
pub(super) fn pf_check_no_write_r_range(
    lines: &Vec<FlatPtxLine>,
    lo_pc: usize,
    hi_pc: usize,
    rid: u32,
) -> (ok: bool)
    requires
        lo_pc <= hi_pc <= lines@.len(),
    ensures
        ok == (forall|pc: int|
            lo_pc < pc < hi_pc ==> match #[trigger] lines@[pc] {
                FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                _ => true,
            }),
{
    let mut pc = if lo_pc < hi_pc {
        lo_pc + 1
    } else {
        hi_pc
    };
    while pc < hi_pc
        invariant
            lo_pc <= pc <= hi_pc <= lines@.len(),
            pc < hi_pc ==> lo_pc < pc,
            forall|q: int|
                lo_pc < q < pc ==> match #[trigger] lines@[q] {
                    FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
                    _ => true,
                },
        decreases hi_pc - pc,
    {
        if let FlatPtxLine::Inst { ref inst } = lines[pc] {
            if pf_exec_inst_writes_r(inst, rid) {
                proof {
                    assert(lo_pc < pc < hi_pc);
                }
                return false;
            }
        }
        pc += 1;
    }
    true
}

} // verus!
