//! Executable pattern matcher for two-pass rescaled-monoid kernels.
use super::dot_match::*;
use super::loop_acc_match::*;
use super::loop_epilogue::*;
use super::loop_max_match::*;
use super::prologue_sym::*;
use super::spec_types::*;
use super::two_pass::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

pub(super) fn find_first_mov_f32(lines: &Vec<FlatPtxLine>) -> (out: Option<usize>)
    ensures
        out is Some ==> out->Some_0 < lines@.len()
            && lines@[out->Some_0 as int] matches FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { .. },
        },
{
    let mut pc: usize = 0;
    while pc < lines.len()
        invariant
            pc <= lines@.len(),
        decreases lines.len() - pc,
    {
        if matches!(lines[pc], FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } }) {
            return Some(pc);
        }
        pc += 1;
    }
    None
}

pub(super) fn find_sym_r(r: &Vec<SymU32>, pred: SymU32) -> (out: Option<Reg32>)
    ensures
        out is Some ==> (out->Some_0.id as int) < r@.len() && r@[out->Some_0.id as int] == pred,
{
    let mut i: usize = 0;
    while i < r.len()
        invariant
            i <= r@.len(),
        decreases r.len() - i,
    {
        if sym_u32_eq(r[i], pred) && i <= u32::MAX as usize {
            return Some(Reg32 { id: i as u32 });
        }
        i += 1;
    }
    None
}

pub(super) fn find_sym_rd(rd: &Vec<SymU64>, pred: SymU64) -> (out: Option<Reg64>)
    ensures
        out is Some ==> (out->Some_0.id as int) < rd@.len() && rd@[out->Some_0.id as int] == pred,
{
    let mut i: usize = 0;
    while i < rd.len()
        invariant
            i <= rd@.len(),
        decreases rd.len() - i,
    {
        if sym_u64_eq(rd[i], pred) && i <= u32::MAX as usize {
            return Some(Reg64 { id: i as u32 });
        }
        i += 1;
    }
    None
}

pub(super) fn match_key_row_mad(
    env: &PrologueEnv,
    sr: &Vec<SymU32>,
    lines: &Vec<FlatPtxLine>,
    pc: usize,
) -> (out: Option<KeyRowCalc>)
    ensures
        out is Some ==> match out->Some_0 {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& (kv_head_r.id as int) < sr@.len() && sym_is_kv_head(
                    *env,
                    sr@[kv_head_r.id as int],
                )
                &&& match seq_op {
                    SeqOperand::Imm(v) => env.seq_const == Some(v),
                    SeqOperand::Reg(r) => (r.id as int) < sr@.len() && sym_is_seq_len(
                        *env,
                        sr@[r.id as int],
                    ),
                }
            },
            KeyRowCalc::Add { .. } => false,
        },
{
    if pc >= lines.len() {
        return None;
    }
    let FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { a_r, b_u32, .. } } = lines[pc] else {
        return None;
    };
    if (a_r.id as usize) >= sr.len() || !check_sym_is_kv_head(env, sr[a_r.id as usize]) {
        return None;
    }
    let seq_op = match b_u32 {
        U32Operand::Imm { val } => {
            if env.seq_const == Some(val) {
                SeqOperand::Imm(val)
            } else {
                return None;
            }
        },
        U32Operand::Reg { reg } => {
            if (reg.id as usize) < sr.len() && check_sym_is_seq_len(env, sr[reg.id as usize]) {
                SeqOperand::Reg(reg)
            } else {
                return None;
            }
        },
    };
    Some(KeyRowCalc::Mad { kv_head_r: a_r, seq_op })
}

pub(super) fn check_dot_regs_in_bounds(
    dot: &DotBlock,
    r_len: usize,
    rd_len: usize,
    f_len: usize,
    h_len: usize,
    p_len: usize,
) -> (ok: bool)
    ensures
        ok ==> {
            &&& dot.row_r.id < r_len && dot.d_r.id < r_len && dot.width_r.id < r_len && dot.i_r.id
                < r_len
            &&& dot.k_ptr_rd.id < rd_len && dot.q_row_rd.id < rd_len && dot.k_bytes_rd.id < rd_len
                && dot.k_row_rd.id < rd_len && dot.off_rd.id < rd_len && dot.q_addr_rd.id < rd_len
                && dot.k_addr_rd.id < rd_len
            &&& dot.dot_f.id < f_len && dot.q_f.id < f_len && dot.k_f.id < f_len && dot.score_f.id
                < f_len
            &&& dot.q_tmp_h.id < h_len && dot.k_tmp_h.id < h_len
            &&& dot.loop_p.id < p_len
            &&& match dot.mask {
                MaskProg::Full => true,
                MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < p_len,
                MaskProg::WindowGe { tmp_r, mask_p, .. }
                | MaskProg::WindowGt { tmp_r, mask_p, .. } => tmp_r.id < r_len && mask_p.id < p_len,
            }
        },
{
    if (dot.row_r.id as usize) >= r_len || (dot.d_r.id as usize) >= r_len || (
    dot.width_r.id as usize) >= r_len || (dot.i_r.id as usize) >= r_len || (
    dot.k_ptr_rd.id as usize) >= rd_len || (dot.q_row_rd.id as usize) >= rd_len || (
    dot.k_bytes_rd.id as usize) >= rd_len || (dot.k_row_rd.id as usize) >= rd_len || (
    dot.off_rd.id as usize) >= rd_len || (dot.q_addr_rd.id as usize) >= rd_len || (
    dot.k_addr_rd.id as usize) >= rd_len || (dot.dot_f.id as usize) >= f_len || (
    dot.q_f.id as usize) >= f_len || (dot.k_f.id as usize) >= f_len || (dot.score_f.id as usize)
        >= f_len || (dot.q_tmp_h.id as usize) >= h_len || (dot.k_tmp_h.id as usize) >= h_len || (
    dot.loop_p.id as usize) >= p_len {
        return false;
    }
    match dot.mask {
        MaskProg::Full => true,
        MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => (mask_p.id as usize)
            < p_len,
        MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
            (tmp_r.id as usize) < r_len && (mask_p.id as usize) < p_len
        },
    }
}

/// Runtime matcher for `TwoPassProg`.
pub(super) fn match_two_pass(
    env: PrologueEnv,
    lines: &Vec<FlatPtxLine>,
    mask_kind: MaskKind,
    r_len: usize,
    rd_len: usize,
    f_len: usize,
    h_len: usize,
    p_len: usize,
) -> (out: Option<TwoPassProg>)
    ensures
        out is Some ==> {
            let tp = out->Some_0;
            tp.env == env && tp.valid_in(
                lines@,
                mask_kind,
                r_len as nat,
                rd_len as nat,
                f_len as nat,
                h_len as nat,
                p_len as nat,
            )
        },
{
    let p_end = find_first_mov_f32(lines)?;
    if p_end > lines.len() || lines.len() - p_end < 2 {
        return None;
    }
    let sr = run_prologue_exec(&env, lines, p_end, r_len, rd_len)?;
    let m_f = match lines[p_end] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0xc180_0000 } },
        } => dst_f,
        _ => return None,
    };
    let (init_j1_after_m, max_pc, j1_hint) = match lines[p_end + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val: 0 } },
        } => (true, p_end + 2, Some(dst_r)),
        _ => (false, p_end + 1, None),
    };
    if max_pc > lines.len() || lines.len() - max_pc < 3 {
        return None;
    }
    let (j1_r, end1_r) = match lines[max_pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                op: CmpOp::Lt,
                lhs_r,
                rhs_u32: U32Operand::Reg { reg },
                ..
            },
        } => (lhs_r, reg),
        _ => return None,
    };
    if let Some(jh) = j1_hint {
        if j1_r.id != jh.id {
            return None;
        }
    } else if (j1_r.id as usize) >= r_len || !sym_u32_eq(sr.r[j1_r.id as usize], SymU32::Const(0)) {
        return None;
    }
    if (end1_r.id as usize) >= r_len || !check_sym_is_seq_len(&env, sr.r[end1_r.id as usize]) {
        return None;
    }
    let k_ptr_rd = find_sym_rd(&sr.rd, SymU64::KPtr)?;
    let v_ptr_rd = find_sym_rd(&sr.rd, SymU64::VPtr)?;
    let q_row_rd = find_sym_rd(&sr.rd, SymU64::QRowPtr)?;
    let comp_rd = find_sym_rd(&sr.rd, SymU64::CompBytes2)?;
    let out_rd = find_sym_rd(&sr.rd, SymU64::OutElemPtr)?;
    let width_r = find_sym_r(&sr.r, SymU32::Const(128))?;
    let i_r = find_sym_r(&sr.r, SymU32::QueryI)?;
    let key_calc1 = match_key_row_mad(&env, &sr.r, lines, max_pc + 3)?;
    let max_loop = match_max_loop(
        lines,
        max_pc,
        mask_kind,
        key_calc1,
        k_ptr_rd,
        q_row_rd,
        width_r,
        i_r,
        j1_r,
        end1_r,
        m_f,
    )?;
    proof {
        reveal(MaxLoopProg::valid_in);
        reveal(DotBlock::valid_in);
    }
    let mid_pc = max_loop.end_pc_exec();
    if mid_pc > lines.len() || lines.len() - mid_pc < 6 {
        return None;
    }
    let (j2_before_nf, j2_r, num_f, mass_f) = match (
        &lines[mid_pc],
        &lines[mid_pc + 1],
        &lines[mid_pc + 2],
    ) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MovU32 { dst_r: jr, src_u32: U32Operand::Imm { val: 0 } },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: nf, src_f32: F32Operand::Bits { bits: 0 } },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: mf, src_f32: F32Operand::Bits { bits: 0 } },
            },
        ) => (true, *jr, *nf, *mf),
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: nf, src_f32: F32Operand::Bits { bits: 0 } },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: mf, src_f32: F32Operand::Bits { bits: 0 } },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovU32 { dst_r: jr, src_u32: U32Operand::Imm { val: 0 } },
            },
        ) => (false, *jr, *nf, *mf),
        _ => return None,
    };
    let acc_pc = mid_pc + 3;
    let end2_r = match lines[acc_pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                op: CmpOp::Lt,
                lhs_r,
                rhs_u32: U32Operand::Reg { reg },
                ..
            },
        } if lhs_r.id == j2_r.id => reg,
        _ => return None,
    };
    if (end2_r.id as usize) >= r_len || !check_sym_is_seq_len(&env, sr.r[end2_r.id as usize]) {
        return None;
    }
    let key_calc2 = match_key_row_mad(&env, &sr.r, lines, acc_pc + 3)?;
    let acc_loop = match_acc_loop(
        lines,
        acc_pc,
        mask_kind,
        key_calc2,
        k_ptr_rd,
        v_ptr_rd,
        q_row_rd,
        comp_rd,
        width_r,
        i_r,
        j2_r,
        end2_r,
        m_f,
        num_f,
        mass_f,
    )?;
    proof {
        reveal(AccLoopProg::valid_in);
    }
    let ep_pc = acc_loop.end_pc_exec();
    let epilogue = match_epilogue(lines, ep_pc, num_f, mass_f, out_rd, env.out_dtype)?;
    // Verify register bounds & preservation across max_loop / acc_loop
    if (m_f.id as usize) >= f_len || (num_f.id as usize) >= f_len || (mass_f.id as usize) >= f_len
        || (j1_r.id as usize) >= r_len || (j2_r.id as usize) >= r_len || (
    max_loop.loop_p.id as usize) >= p_len || (acc_loop.loop_p.id as usize) >= p_len || (
    acc_loop.v_bytes_rd.id as usize) >= rd_len || (acc_loop.v_row_rd.id as usize) >= rd_len || (
    acc_loop.v_addr_rd.id as usize) >= rd_len || (acc_loop.v_f.id as usize) >= f_len || (
    acc_loop.diff_f.id as usize) >= f_len || (acc_loop.arg_f.id as usize) >= f_len || (
    acc_loop.exp_f.id as usize) >= f_len || (acc_loop.v_tmp_h.id as usize) >= h_len || (
    epilogue.inv_f.id as usize) >= f_len || (epilogue.res_f.id as usize) >= f_len
        || !check_dot_regs_in_bounds(&max_loop.dot, r_len, rd_len, f_len, h_len, p_len)
        || !check_dot_regs_in_bounds(&acc_loop.dot, r_len, rd_len, f_len, h_len, p_len) {
        return None;
    }
    if let Some(sf) = max_loop.selp_dst {
        if (sf.id as usize) >= f_len {
            return None;
        }
    }
    if let Some(sf) = acc_loop.selp_present {
        if (sf.id as usize) >= f_len {
            return None;
        }
    }
    if let Some(sf) = acc_loop.selp_zero {
        if (sf.id as usize) >= f_len {
            return None;
        }
    }
    if let Some(th) = epilogue.st_tmp_h {
        if (th.id as usize) >= h_len {
            return None;
        }
    }
    if num_f.id == m_f.id || mass_f.id == m_f.id || num_f.id == mass_f.id || end2_r.id == j1_r.id
        || !r_not_clobbered_by_dot(&max_loop.dot, end2_r) || width_r.id == j1_r.id
        || !r_not_clobbered_by_dot(&max_loop.dot, width_r) || i_r.id == j1_r.id
        || !r_not_clobbered_by_dot(&max_loop.dot, i_r) || !rd_not_clobbered_by_dot(
        &max_loop.dot,
        k_ptr_rd,
    ) || !rd_not_clobbered_by_dot(&max_loop.dot, q_row_rd) || !rd_not_clobbered_by_dot(
        &max_loop.dot,
        v_ptr_rd,
    ) || !rd_not_clobbered_by_dot(&max_loop.dot, comp_rd) || !rd_not_clobbered_by_dot(
        &max_loop.dot,
        out_rd,
    ) || !rd_not_clobbered_by_dot(&acc_loop.dot, out_rd) || out_rd.id == acc_loop.v_bytes_rd.id
        || out_rd.id == acc_loop.v_row_rd.id || out_rd.id == acc_loop.v_addr_rd.id {
        return None;
    }
    match key_calc2 {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            if kv_head_r.id == j1_r.id || !r_not_clobbered_by_dot(&max_loop.dot, kv_head_r) {
                return None;
            }
            if let SeqOperand::Reg(r) = seq_op {
                if r.id == j1_r.id || !r_not_clobbered_by_dot(&max_loop.dot, r) {
                    return None;
                }
            }
        },
        KeyRowCalc::Add { .. } => return None,
    }
    Some(
        TwoPassProg {
            env,
            p_end,
            sym_r: Ghost(sr.r@),
            sym_rd: Ghost(sr.rd@),
            init_j1_after_m,
            m_f,
            max_loop,
            j2_before_nf,
            num_f,
            mass_f,
            acc_loop,
            epilogue,
        },
    )
}

} // verus!
