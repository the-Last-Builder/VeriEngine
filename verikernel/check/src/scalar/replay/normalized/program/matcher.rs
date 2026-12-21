//! Executable structural matcher for two-pass normalized counted-loop kernels.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
use super::spec::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::ideal::sfu::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::scalar::guidance::Guide;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::hardware::scalar::envelope::shift::{drift, *};
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, CoreLaunch, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::{addition, ring, *};
use verimath_model::opspec::expr::weighted::application::grouped::{score, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

fn sym_u32_eq(a: SymU32, b: SymU32) -> (out: bool)
    ensures
        out == (a == b),
{
    match (a, b) {
        (SymU32::Const(x), SymU32::Const(y)) => x == y,
        (SymU32::Cta, SymU32::Cta)
        | (SymU32::Tid, SymU32::Tid)
        | (SymU32::Head, SymU32::Head)
        | (SymU32::I, SymU32::I)
        | (SymU32::Group, SymU32::Group)
        | (SymU32::Query, SymU32::Query) => true,
        _ => false,
    }
}

fn sym_u64_eq(a: SymU64, b: SymU64) -> (out: bool)
    ensures
        out == (a == b),
{
    match (a, b) {
        (SymU64::Param(x), SymU64::Param(y)) => x == y,
        (SymU64::QueryRowBytes, SymU64::QueryRowBytes)
        | (SymU64::CompBytes, SymU64::CompBytes)
        | (SymU64::QRow, SymU64::QRow)
        | (SymU64::ORow, SymU64::ORow)
        | (SymU64::OAddr, SymU64::OAddr) => true,
        _ => false,
    }
}

fn find_sym_u32(v: &Vec<Option<SymU32>>, target: SymU32) -> (out: Option<Reg32>)
    ensures
        out is Some ==> (out->Some_0.id as int) < v@.len() && v@[out->Some_0.id as int] == Some(
            target,
        ),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v.len(),
        decreases v.len() - i,
    {
        if i <= u32::MAX as usize {
            if let Some(x) = v[i] {
                if sym_u32_eq(x, target) {
                    return Some(Reg32 { id: i as u32 });
                }
            }
        }
        i += 1;
    }
    None
}

fn find_sym_u64(v: &Vec<Option<SymU64>>, target: SymU64) -> (out: Option<Reg64>)
    ensures
        out is Some ==> (out->Some_0.id as int) < v@.len() && v@[out->Some_0.id as int] == Some(
            target,
        ),
{
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v.len(),
        decreases v.len() - i,
    {
        if i <= u32::MAX as usize {
            if let Some(x) = v[i] {
                if sym_u64_eq(x, target) {
                    return Some(Reg64 { id: i as u32 });
                }
            }
        }
        i += 1;
    }
    None
}

type PrologueState = (usize, Vec<Option<SymU32>>, Vec<Option<SymU64>>, Vec<Option<u32>>);

fn run_prologue(
    ms: &MatchedSpec,
    n_bufs: usize,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
) -> (out: Option<PrologueState>)
    ensures
        out is Some ==> {
            let (pc, pr, prd, pf) = out->Some_0;
            &&& pc < lines@.len()
            &&& lines@[pc as int] is Label
            &&& pr@.len() == p.reg_r_count
            &&& prd@.len() == p.reg_rd_count
            &&& pf@.len() == p.reg_f_count
            &&& prologue_exec_spec(ms, n_bufs as nat, p, lines@, pc as nat) == Some(
                (pr@, prd@, pf@),
            )
        },
{
    let mut r_sym: Vec<Option<SymU32>> = Vec::new();
    let mut i: u32 = 0;
    while i < p.reg_r_count
        invariant
            i <= p.reg_r_count,
            r_sym@ == Seq::<Option<SymU32>>::new(i as nat, |_j| None),
        decreases p.reg_r_count - i,
    {
        r_sym.push(None);
        i += 1;
    }
    let mut rd_sym: Vec<Option<SymU64>> = Vec::new();
    let mut j: u32 = 0;
    while j < p.reg_rd_count
        invariant
            j <= p.reg_rd_count,
            rd_sym@ == Seq::<Option<SymU64>>::new(j as nat, |_j| None),
        decreases p.reg_rd_count - j,
    {
        rd_sym.push(None);
        j += 1;
    }
    let mut f_sym: Vec<Option<u32>> = Vec::new();
    let mut k: u32 = 0;
    while k < p.reg_f_count
        invariant
            k <= p.reg_f_count,
            f_sym@ == Seq::<Option<u32>>::new(k as nat, |_j| None),
        decreases p.reg_f_count - k,
    {
        f_sym.push(None);
        k += 1;
    }

    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            pc <= lines.len(),
            r_sym@.len() == p.reg_r_count,
            rd_sym@.len() == p.reg_rd_count,
            f_sym@.len() == p.reg_f_count,
            prologue_exec_spec(ms, n_bufs as nat, p, lines@, pc as nat) == Some(
                (r_sym@, rd_sym@, f_sym@),
            ),
        decreases lines.len() - pc,
    {
        match &lines[pc] {
            FlatPtxLine::Label { .. } => return Some((pc, r_sym, rd_sym, f_sym)),
            FlatPtxLine::Inst { inst } => {
                match *inst {
                    KernelInst::LoadParamU64 { dst_rd, param_id } => {
                        if (dst_rd.id as usize) >= rd_sym.len() || (param_id as usize) >= n_bufs {
                            return None;
                        }
                        rd_sym.set(dst_rd.id as usize, Some(SymU64::Param(param_id)));
                    },
                    KernelInst::ReadSpecial { dst_r, reg } => {
                        if (dst_r.id as usize) >= r_sym.len() {
                            return None;
                        }
                        match reg {
                            SpecialReg::CtaIdX => r_sym.set(dst_r.id as usize, Some(SymU32::Cta)),
                            SpecialReg::TidX => r_sym.set(dst_r.id as usize, Some(SymU32::Tid)),
                            _ => return None,
                        }
                    },
                    KernelInst::AndB32 { dst_r, src_r, mask } => {
                        if (dst_r.id as usize) >= r_sym.len() || (src_r.id as usize)
                            >= r_sym.len() {
                            return None;
                        }
                        let Some(SymU32::Cta) = r_sym[src_r.id as usize] else { return None };
                        if (mask as u64) + 1 != ms.geom.heads as u64 {
                            return None;
                        }
                        r_sym.set(dst_r.id as usize, Some(SymU32::Head));
                    },
                    KernelInst::ShrU32 { dst_r, src_r, shift } => {
                        if (dst_r.id as usize) >= r_sym.len() || (src_r.id as usize)
                            >= r_sym.len() {
                            return None;
                        }
                        match r_sym[src_r.id as usize] {
                            Some(SymU32::Cta) if shift == ms.geom.h_bits => {
                                r_sym.set(dst_r.id as usize, Some(SymU32::I));
                            },
                            Some(SymU32::Head) if shift == ms.geom.g_shift => {
                                r_sym.set(dst_r.id as usize, Some(SymU32::Group));
                            },
                            _ => return None,
                        }
                    },
                    KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
                        if (dst_r.id as usize) >= r_sym.len() || (a_r.id as usize) >= r_sym.len()
                            || (c_r.id as usize) >= r_sym.len() {
                            return None;
                        }
                        let Some(SymU32::Head) = r_sym[a_r.id as usize] else { return None };
                        let Some(SymU32::I) = r_sym[c_r.id as usize] else { return None };
                        if val != ms.geom.time {
                            return None;
                        }
                        r_sym.set(dst_r.id as usize, Some(SymU32::Query));
                    },
                    KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
                        if (dst_rd.id as usize) >= rd_sym.len() || (lhs_r.id as usize)
                            >= r_sym.len() {
                            return None;
                        }
                        match r_sym[lhs_r.id as usize] {
                            Some(SymU32::Query) if val == 256 => {
                                rd_sym.set(dst_rd.id as usize, Some(SymU64::QueryRowBytes));
                            },
                            Some(SymU32::Tid) if val == 2 => {
                                rd_sym.set(dst_rd.id as usize, Some(SymU64::CompBytes));
                            },
                            _ => return None,
                        }
                    },
                    KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
                        if (dst_rd.id as usize) >= rd_sym.len() || (lhs_rd.id as usize)
                            >= rd_sym.len() || (rhs_rd.id as usize) >= rd_sym.len() {
                            return None;
                        }
                        let next_v = match (
                            rd_sym[lhs_rd.id as usize],
                            rd_sym[rhs_rd.id as usize],
                        ) {
                            (Some(SymU64::Param(b)), Some(SymU64::QueryRowBytes))
                            | (Some(SymU64::QueryRowBytes), Some(SymU64::Param(b))) => {
                                if b == ms.q_buf {
                                    Some(SymU64::QRow)
                                } else if b == ms.o_buf {
                                    Some(SymU64::ORow)
                                } else {
                                    None
                                }
                            },
                            (Some(SymU64::ORow), Some(SymU64::CompBytes))
                            | (Some(SymU64::CompBytes), Some(SymU64::ORow)) => Some(SymU64::OAddr),
                            _ => None,
                        };
                        let Some(nv) = next_v else { return None };
                        rd_sym.set(dst_rd.id as usize, Some(nv));
                    },
                    KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
                        if (dst_r.id as usize) >= r_sym.len() {
                            return None;
                        }
                        r_sym.set(dst_r.id as usize, Some(SymU32::Const(val)));
                    },
                    KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
                        if (dst_f.id as usize) >= f_sym.len() || (bits != 0 && bits
                            != 0xc180_0000) {
                            return None;
                        }
                        f_sym.set(dst_f.id as usize, Some(bits));
                    },
                    _ => return None,
                }
            },
            _ => return None,
        }
        pc += 1;
    }
    None
}

type BetweenState = (usize, Vec<Option<u32>>, Vec<Option<u32>>);

fn run_between(
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    start: usize,
    i_r: Reg32,
    group_r: Reg32,
    width_r: Reg32,
    end_r: Reg32,
    max_f: RegF32,
) -> (out: Option<BetweenState>)
    requires
        start <= lines.len(),
    ensures
        out is Some ==> {
            let (pc, br, bf) = out->Some_0;
            &&& start <= pc < lines@.len()
            &&& lines@[pc as int] is Label
            &&& br@.len() == p.reg_r_count
            &&& bf@.len() == p.reg_f_count
            &&& between_exec_spec(
                p,
                lines@,
                start as nat,
                (pc - start) as nat,
                i_r,
                group_r,
                width_r,
                end_r,
                max_f,
            ) == Some((br@, bf@))
        },
{
    let mut r_vals: Vec<Option<u32>> = Vec::new();
    let mut i: u32 = 0;
    while i < p.reg_r_count
        invariant
            i <= p.reg_r_count,
            r_vals@ == Seq::<Option<u32>>::new(i as nat, |_j| None),
        decreases p.reg_r_count - i,
    {
        r_vals.push(None);
        i += 1;
    }
    let mut f_vals: Vec<Option<u32>> = Vec::new();
    let mut k: u32 = 0;
    while k < p.reg_f_count
        invariant
            k <= p.reg_f_count,
            f_vals@ == Seq::<Option<u32>>::new(k as nat, |_j| None),
        decreases p.reg_f_count - k,
    {
        f_vals.push(None);
        k += 1;
    }

    let mut pc = start;
    while pc < lines.len()
        invariant
            start <= pc <= lines.len(),
            r_vals@.len() == p.reg_r_count,
            f_vals@.len() == p.reg_f_count,
            between_exec_spec(
                p,
                lines@,
                start as nat,
                (pc - start) as nat,
                i_r,
                group_r,
                width_r,
                end_r,
                max_f,
            ) == Some((r_vals@, f_vals@)),
        decreases lines.len() - pc,
    {
        match &lines[pc] {
            FlatPtxLine::Label { .. } => return Some((pc, r_vals, f_vals)),
            FlatPtxLine::Inst { inst } => match *inst {
                KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
                    if (dst_r.id as usize) >= r_vals.len() || dst_r.id == i_r.id || dst_r.id
                        == group_r.id || dst_r.id == width_r.id || dst_r.id == end_r.id {
                        return None;
                    }
                    r_vals.set(dst_r.id as usize, Some(val));
                },
                KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
                    if (dst_f.id as usize) >= f_vals.len() || bits != 0 || dst_f.id == max_f.id {
                        return None;
                    }
                    f_vals.set(dst_f.id as usize, Some(bits));
                },
                _ => return None,
            },
            _ => return None,
        }
        pc += 1;
    }
    None
}

fn is_dot_rd(d: &DotBlock, id: u32) -> (out: bool)
    ensures
        out == d.writes_rd(id),
{
    id == d.koff_rd.id || id == d.krow_rd.id || id == d.doff_rd.id || id == d.qaddr_rd.id || id
        == d.kaddr_rd.id
}

fn is_dot_f(d: &DotBlock, id: u32) -> (out: bool)
    ensures
        out == d.writes_f(id),
{
    id == d.q_f.id || id == d.k_f.id || id == d.dot_f.id || id == d.score_f.id
}

fn is_live_rd_id(
    k_ptr: Reg64,
    v_ptr: Reg64,
    q_row: Reg64,
    o_addr: Reg64,
    comp: Reg64,
    id: u32,
) -> (out: bool)
    ensures
        out == (id == k_ptr.id || id == v_ptr.id || id == q_row.id || id == o_addr.id || id
            == comp.id),
{
    id == k_ptr.id || id == v_ptr.id || id == q_row.id || id == o_addr.id || id == comp.id
}

fn is_p2_live_f(max_f: RegF32, num_f: RegF32, mass_f: RegF32, id: u32) -> (out: bool)
    ensures
        out == (id == max_f.id || id == num_f.id || id == mass_f.id),
{
    id == max_f.id || id == num_f.id || id == mass_f.id
}

fn is_p2_live_fv(max_f: RegF32, num_f: RegF32, mass_f: RegF32, v_f: RegF32, id: u32) -> (out: bool)
    ensures
        out == (id == max_f.id || id == num_f.id || id == mass_f.id || id == v_f.id),
{
    id == max_f.id || id == num_f.id || id == mass_f.id || id == v_f.id
}

/// Match a lowered `FlatPtxLine` sequence against the two-pass normalized kernel schema in O(|P|).
pub(in super::super) fn match_program(
    s: &OpSpec,
    p: &KernelProgram,
    ms: &MatchedSpec,
    lines: &Vec<FlatPtxLine>,
    guide: &mut Guide,
) -> (out: Option<MatchedProgram>)
    requires
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        out is Some ==> out->Some_0.valid(s, p, ms, lines@),
{
    let n_bufs = s.domain.buffers.len();
    let (p1_hdr, pr, prd, pf) = run_prologue(ms, n_bufs, p, lines)?;
    if lines.len() - p1_hdr < 27 {
        return None;
    }
    let k_ptr = find_sym_u64(&prd, SymU64::Param(ms.k_buf))?;
    let v_ptr = find_sym_u64(&prd, SymU64::Param(ms.v_buf))?;
    let q_row = find_sym_u64(&prd, SymU64::QRow)?;
    let o_addr = find_sym_u64(&prd, SymU64::OAddr)?;
    let comp = find_sym_u64(&prd, SymU64::CompBytes)?;
    let i_r = find_sym_u32(&pr, SymU32::I)?;
    let group_r = find_sym_u32(&pr, SymU32::Group)?;
    let width_r = find_sym_u32(&pr, SymU32::Const(128))?;

    // Match Pass 1 header & latch
    let FlatPtxLine::Label { id: p1_lbl } = lines[p1_hdr] else { return None };
    if p1_lbl == u32::MAX {
        return None;
    }
    let p1_exit = p1_lbl + 1;
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: p1_cond,
            op: CmpOp::Lt,
            lhs_r: j1_r,
            rhs_u32: U32Operand::Reg { reg: end_r },
        },
    } = lines[p1_hdr + 1] else {
        return None;
    };
    let FlatPtxLine::BranchIf { pred: br1_p, negated: true, target_label: br1_t } = lines[p1_hdr
        + 2] else {
        return None;
    };
    if br1_p.id != p1_cond.id || br1_t != p1_exit || p1_cond.id >= p.reg_p_count {
        return None;
    }
    if (j1_r.id as usize) >= pr.len() || (end_r.id as usize) >= pr.len() {
        return None;
    }
    let Some(SymU32::Const(j1_c)) = pr[j1_r.id as usize] else { return None };
    let Some(SymU32::Const(end_c)) = pr[end_r.id as usize] else { return None };
    if j1_c != 0 || end_c != ms.geom.time {
        return None;
    }
    if j1_r.id == i_r.id || j1_r.id == group_r.id || j1_r.id == width_r.id || j1_r.id == end_r.id {
        return None;
    }
    let dot1 = match_dot(
        lines,
        p,
        p1_hdr + 3,
        ms.geom.time,
        group_r,
        j1_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    )?;
    let FlatPtxLine::Inst {
        inst: KernelInst::SelpF32 {
            dst_f: pres1_f,
            a_f32: F32Operand::Reg { reg: max_f },
            b_f: s1_b,
            pred: s1_p,
        },
    } = lines[p1_hdr + 22] else {
        return None;
    };
    if s1_b.id != dot1.score_f.id || s1_p.id != dot1.mask_p.id || (max_f.id as usize) >= pf.len()
        || pres1_f.id >= p.reg_f_count || pres1_f.id == max_f.id {
        return None;
    }
    let Some(max_init_bits) = pf[max_f.id as usize] else { return None };
    if max_init_bits != 0xc180_0000u32 {
        return None;
    }
    let FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f: m1_d, lhs_f: m1_l, rhs_f: m1_r } } =
        lines[p1_hdr + 23] else {
        return None;
    };
    if m1_d.id != max_f.id {
        return None;
    }
    let p1_max_comm = if m1_l.id == max_f.id && m1_r.id == pres1_f.id {
        false
    } else if m1_l.id == pres1_f.id && m1_r.id == max_f.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: a1_d,
            lhs_r: a1_l,
            rhs_u32: U32Operand::Imm { val: a1_s },
        },
    } = lines[p1_hdr + 24] else {
        return None;
    };
    let FlatPtxLine::Branch { target_label: b1_t } = lines[p1_hdr + 25] else { return None };
    let FlatPtxLine::Label { id: l1_ex } = lines[p1_hdr + 26] else { return None };
    if a1_d.id != j1_r.id || a1_l.id != j1_r.id || a1_s != 1 || b1_t != p1_lbl || l1_ex != p1_exit {
        return None;
    }
    if dot1.key_r.id == end_r.id || dot1.d_r.id == end_r.id {
        return None;
    }
    if v_ptr.id == dot1.koff_rd.id || v_ptr.id == dot1.krow_rd.id || v_ptr.id == dot1.doff_rd.id
        || v_ptr.id == dot1.qaddr_rd.id || v_ptr.id == dot1.kaddr_rd.id || o_addr.id
        == dot1.koff_rd.id || o_addr.id == dot1.krow_rd.id || o_addr.id == dot1.doff_rd.id
        || o_addr.id == dot1.qaddr_rd.id || o_addr.id == dot1.kaddr_rd.id || comp.id
        == dot1.koff_rd.id || comp.id == dot1.krow_rd.id || comp.id == dot1.doff_rd.id || comp.id
        == dot1.qaddr_rd.id || comp.id == dot1.kaddr_rd.id || dot1.q_f.id == max_f.id || dot1.k_f.id
        == max_f.id || dot1.dot_f.id == max_f.id || dot1.score_f.id == max_f.id {
        return None;
    }
    // Between Pass 1 and Pass 2

    let (p2_hdr, br, bf) = run_between(p, lines, p1_hdr + 27, i_r, group_r, width_r, end_r, max_f)?;
    if lines.len() - p2_hdr < 40 {
        return None;
    }
    // Match Pass 2 header, dot, V-load, exp/weight, fma/add, latch

    let FlatPtxLine::Label { id: p2_lbl } = lines[p2_hdr] else { return None };
    if p2_lbl == u32::MAX {
        return None;
    }
    let p2_exit = p2_lbl + 1;
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: p2_cond,
            op: CmpOp::Lt,
            lhs_r: j2_r,
            rhs_u32: U32Operand::Reg { reg: end2_r },
        },
    } = lines[p2_hdr + 1] else {
        return None;
    };
    let FlatPtxLine::BranchIf { pred: br2_p, negated: true, target_label: br2_t } = lines[p2_hdr
        + 2] else {
        return None;
    };
    if br2_p.id != p2_cond.id || br2_t != p2_exit || end2_r.id != end_r.id || p2_cond.id
        >= p.reg_p_count || (j2_r.id as usize) >= br.len() {
        return None;
    }
    let Some(j2_init) = br[j2_r.id as usize] else { return None };
    if j2_init != 0u32 {
        return None;
    }
    if j2_r.id == i_r.id || j2_r.id == group_r.id || j2_r.id == width_r.id || j2_r.id == end_r.id {
        return None;
    }
    let dot2 = match_dot(
        lines,
        p,
        p2_hdr + 3,
        ms.geom.time,
        group_r,
        j2_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    )?;
    let FlatPtxLine::Inst {
        inst: KernelInst::MulWideU32 {
            dst_rd: voff_rd,
            lhs_r: vo_l,
            rhs_u32: U32Operand::Imm { val: vo_s },
        },
    } = lines[p2_hdr + 22] else {
        return None;
    };
    if vo_l.id != dot2.key_r.id || vo_s != 256 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: vrow_rd, lhs_rd: vr_l, rhs_rd: vr_r },
    } = lines[p2_hdr + 23] else {
        return None;
    };
    let vrow_comm = if vr_l.id == v_ptr.id && vr_r.id == voff_rd.id {
        false
    } else if vr_l.id == voff_rd.id && vr_r.id == v_ptr.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: vaddr_rd, lhs_rd: va_l, rhs_rd: va_r },
    } = lines[p2_hdr + 24] else {
        return None;
    };
    let vaddr_comm = if va_l.id == vrow_rd.id && va_r.id == comp.id {
        false
    } else if va_l.id == comp.id && va_r.id == vrow_rd.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 { dst_f: v_f, tmp_h: v_h, addr_rd: vl_a },
    } = lines[p2_hdr + 25] else {
        return None;
    };
    if vl_a.id != vaddr_rd.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::SelpF32 {
            dst_f: pres2_f,
            a_f32: F32Operand::Reg { reg: p2_m },
            b_f: p2_sc,
            pred: p2_mp,
        },
    } = lines[p2_hdr + 26] else {
        return None;
    };
    if p2_m.id != max_f.id || p2_sc.id != dot2.score_f.id || p2_mp.id != dot2.mask_p.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::SubRnF32 { dst_f: cent_f, lhs_f: sub_l, rhs_f: sub_r },
    } = lines[p2_hdr + 27] else {
        return None;
    };
    if sub_l.id != pres2_f.id || sub_r.id != max_f.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            dst_f: b2_f,
            lhs_f: b2_l,
            rhs_f32: F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits: 0x3fb8_aa3b },
        },
    } = lines[p2_hdr + 28] else {
        return None;
    };
    if b2_l.id != cent_f.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::Ex2ApproxF32 { dst_f: exp_f, src_f: ex_s, ftz: true },
    } = lines[p2_hdr + 29] else {
        return None;
    };
    if ex_s.id != b2_f.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::SelpF32 {
            dst_f: w_f,
            a_f32: F32Operand::Bits { bits: 0 },
            b_f: w_b,
            pred: w_p,
        },
    } = lines[p2_hdr + 30] else {
        return None;
    };
    if w_b.id != exp_f.id || w_p.id != dot2.mask_p.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::FmaRnF32 { dst_f: num_f, a_f: fm_a, b_f: fm_b, c_f: fm_c },
    } = lines[p2_hdr + 31] else {
        return None;
    };
    if fm_c.id != num_f.id {
        return None;
    }
    let fma_comm = if fm_a.id == w_f.id && fm_b.id == v_f.id {
        false
    } else if fm_a.id == v_f.id && fm_b.id == w_f.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::AddRnF32 {
            dst_f: mass_f,
            lhs_f: ad_l,
            rhs_f32: F32Operand::Reg { reg: ad_r },
        },
    } = lines[p2_hdr + 32] else {
        return None;
    };
    let add_comm = if ad_l.id == mass_f.id && ad_r.id == w_f.id {
        false
    } else if ad_l.id == w_f.id && ad_r.id == mass_f.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: a2_d,
            lhs_r: a2_l,
            rhs_u32: U32Operand::Imm { val: a2_s },
        },
    } = lines[p2_hdr + 33] else {
        return None;
    };
    let FlatPtxLine::Branch { target_label: b2_t } = lines[p2_hdr + 34] else { return None };
    let FlatPtxLine::Label { id: l2_ex } = lines[p2_hdr + 35] else { return None };
    if a2_d.id != j2_r.id || a2_l.id != j2_r.id || a2_s != 1 || b2_t != p2_lbl || l2_ex != p2_exit {
        return None;
    }
    // Epilogue

    let FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f: inv_f, src_f: rcp_s } } =
        lines[p2_hdr + 36] else {
        return None;
    };
    if rcp_s.id != mass_f.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            dst_f: res_f,
            lhs_f: ep_l,
            rhs_f32: F32Operand::Reg { reg: ep_r },
        },
    } = lines[p2_hdr + 37] else {
        return None;
    };
    let ep_mul_comm = if ep_l.id == num_f.id && ep_r.id == inv_f.id {
        false
    } else if ep_l.id == inv_f.id && ep_r.id == num_f.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32AsBf16 { addr_rd: st_a, tmp_h: st_h, val_f: st_v },
    } = lines[p2_hdr + 38] else {
        return None;
    };
    let FlatPtxLine::Ret = lines[p2_hdr + 39] else {
        return None;
    };
    if st_a.id != o_addr.id || st_v.id != res_f.id {
        return None;
    }
    // Final Pass 2 & Epilogue register bounds & non-aliasing checks

    if (num_f.id as usize) >= bf.len() || (mass_f.id as usize) >= bf.len() {
        return None;
    }
    let Some(num_init) = bf[num_f.id as usize] else { return None };
    let Some(mass_init) = bf[mass_f.id as usize] else { return None };
    if num_init != 0u32 || mass_init != 0u32 {
        return None;
    }
    if voff_rd.id >= p.reg_rd_count || vrow_rd.id >= p.reg_rd_count || vaddr_rd.id >= p.reg_rd_count
        || v_f.id >= p.reg_f_count || v_h.id >= p.reg_h_count || pres2_f.id >= p.reg_f_count
        || cent_f.id >= p.reg_f_count || b2_f.id >= p.reg_f_count || exp_f.id >= p.reg_f_count
        || w_f.id >= p.reg_f_count || inv_f.id >= p.reg_f_count || res_f.id >= p.reg_f_count
        || st_h.id >= p.reg_h_count {
        return None;
    }
    if num_f.id == mass_f.id || num_f.id == max_f.id || mass_f.id == max_f.id || inv_f.id
        == num_f.id || dot2.key_r.id == end_r.id || dot2.d_r.id == end_r.id {
        return None;
    }
    if is_dot_rd(&dot2, v_ptr.id) || is_dot_rd(&dot2, o_addr.id) || is_dot_rd(&dot2, comp.id)
        || is_dot_f(&dot2, max_f.id) || is_dot_f(&dot2, num_f.id) || is_dot_f(&dot2, mass_f.id)
        || is_live_rd_id(k_ptr, v_ptr, q_row, o_addr, comp, voff_rd.id) || is_live_rd_id(
        k_ptr,
        v_ptr,
        q_row,
        o_addr,
        comp,
        vrow_rd.id,
    ) || is_live_rd_id(k_ptr, v_ptr, q_row, o_addr, comp, vaddr_rd.id) || is_p2_live_f(
        max_f,
        num_f,
        mass_f,
        v_f.id,
    ) || v_f.id == dot2.score_f.id || is_p2_live_fv(max_f, num_f, mass_f, v_f, pres2_f.id)
        || is_p2_live_fv(max_f, num_f, mass_f, v_f, cent_f.id) || is_p2_live_fv(
        max_f,
        num_f,
        mass_f,
        v_f,
        b2_f.id,
    ) || is_p2_live_fv(max_f, num_f, mass_f, v_f, exp_f.id) || is_p2_live_fv(
        max_f,
        num_f,
        mass_f,
        v_f,
        w_f.id,
    ) {
        return None;
    }
    let _ = guide.record_track_hint(s, num_f, Some(mass_f));

    let mp = MatchedProgram {
        p1_hdr,
        p1_lbl,
        k_ptr,
        v_ptr,
        q_row,
        o_addr,
        comp,
        i_r,
        group_r,
        width_r,
        end_r,
        j1_r,
        p1_cond,
        max_f,
        dot1,
        pres1_f,
        p1_max_comm,
        p2_hdr,
        p2_lbl,
        j2_r,
        p2_cond,
        num_f,
        mass_f,
        dot2,
        voff_rd,
        vrow_rd,
        vaddr_rd,
        vrow_comm,
        vaddr_comm,
        v_f,
        v_h,
        pres2_f,
        cent_f,
        b2_f,
        exp_f,
        w_f,
        fma_comm,
        add_comm,
        inv_f,
        res_f,
        ep_mul_comm,
        st_h,
    };
    proof {
        reveal(MatchedProgram::valid_prologue);
        reveal(MatchedProgram::valid_pass1);
        reveal(MatchedProgram::valid_between);
        reveal(MatchedProgram::valid_pass2);
        reveal(MatchedProgram::valid_epilogue);
        assert(mp.valid_regs(p));
        assert(mp.valid_prologue(s, p, ms, lines@));
        assert(mp.valid_pass1(p, ms.geom.time, lines@));
        assert(mp.valid_between(p, lines@));
        assert(mp.valid_pass2(p, ms.geom.time, lines@));
        assert(mp.valid_epilogue(p, lines@));
    }
    Some(mp)
}

} // verus!
