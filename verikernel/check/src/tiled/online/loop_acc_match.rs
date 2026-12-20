//! Structural matcher for `AccLoopProg` (weighted accumulation loop over `lo..hi`
//! against a fixed running maximum `m_f`, shared by single-pass and two-pass).
use super::dot_match::*;
use super::loop_max_match::*;
use super::spec_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

/// Matched weighted-accumulation loop `WhileLtU32(j_r, end_r, 1)` updating
/// `(num_f, mass_f)` over `j in lo..hi` against fixed running max `m_f`.
#[derive(Clone, Copy)]
pub struct AccLoopProg {
    pub start_pc: usize,
    pub l_head: u32,
    pub l_exit: u32,
    pub loop_p: Pred,
    pub j_r: Reg32,
    pub end_r: Reg32,
    pub m_f: RegF32,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub v_ptr_rd: Reg64,
    pub comp_rd: Reg64,
    pub dot: DotBlock,
    pub v_bytes_rd: Reg64,
    pub v_row_rd: Reg64,
    pub v_add_comm: bool,
    pub v_addr_rd: Reg64,
    pub v_add2_comm: bool,
    pub v_tmp_h: Reg16,
    pub v_f: RegF32,
    pub selp_present: Option<RegF32>,
    pub diff_f: RegF32,
    pub arg_f: RegF32,
    pub exp_f: RegF32,
    pub selp_zero: Option<RegF32>,
    pub fma_comm: bool,
    pub add_comm: bool,
}

impl AccLoopProg {
    pub(super) open spec fn masked(self) -> bool {
        self.selp_present is Some
    }

    pub(super) open spec fn w_pc(self) -> nat {
        self.dot.end_pc() + 4 + (if self.masked() {
            5nat
        } else {
            3nat
        })
    }

    pub(super) open spec fn end_pc(self) -> nat {
        self.w_pc() + 5
    }

    pub(super) fn end_pc_exec(&self) -> (out: usize)
        requires
            self.end_pc() <= usize::MAX,
        ensures
            out as nat == self.end_pc(),
    {
        let extra = if self.selp_present.is_some() {
            5usize
        } else {
            3usize
        };
        self.dot.end_pc_exec() + 4 + extra + 5
    }

    pub(super) open spec fn clobbers_r(self, id: u32) -> bool {
        id == self.j_r.id || self.dot.clobbers_r(id)
    }

    pub(super) open spec fn clobbers_rd(self, id: u32) -> bool {
        self.dot.clobbers_rd(id) || id == self.v_bytes_rd.id || id == self.v_row_rd.id || id
            == self.v_addr_rd.id
    }

    pub(super) open spec fn clobbers_f(self, id: u32) -> bool {
        self.dot.clobbers_f(id) || id == self.v_f.id || id == self.diff_f.id || id == self.arg_f.id
            || id == self.exp_f.id || id == self.num_f.id || id == self.mass_f.id
            || match self.selp_present {
            Some(sf) => id == sf.id,
            None => false,
        } || match self.selp_zero {
            Some(sf) => id == sf.id,
            None => false,
        }
    }

    pub(super) open spec fn clobbers_p(self, id: u32) -> bool {
        id == self.loop_p.id || self.dot.clobbers_p(id)
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_in(self, lines: Seq<FlatPtxLine>, mask_kind: MaskKind) -> bool {
        let pc = self.start_pc as nat;
        let d_end = self.dot.end_pc();
        let p_pc = d_end + 4;
        let sub_pc = p_pc + (if self.masked() {
            1nat
        } else {
            0nat
        });
        let w_pc = self.w_pc();
        let present_f = match self.selp_present {
            Some(sf) => sf,
            None => self.dot.score_f,
        };
        let w_f = match self.selp_zero {
            Some(sf) => sf,
            None => self.exp_f,
        };
        &&& w_pc + 5 <= lines.len()
        &&& self.dot.start_pc as nat == pc + 3
        &&& self.dot.j_r == self.j_r
        &&& self.dot.valid_in(lines, mask_kind)
        &&& self.j_r.id != self.end_r.id
        &&& self.j_r.id != self.dot.width_r.id && self.j_r.id != self.dot.i_r.id
        &&& !self.dot.clobbers_r(self.end_r.id) && !self.dot.clobbers_r(self.j_r.id)
        &&& !self.dot.clobbers_r(self.dot.width_r.id) && !self.dot.clobbers_r(self.dot.i_r.id)
        &&& match self.dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& !self.dot.clobbers_r(kv_head_r.id) && kv_head_r.id != self.j_r.id
                &&& match seq_op {
                    SeqOperand::Imm(_) => true,
                    SeqOperand::Reg(sr) => !self.dot.clobbers_r(sr.id) && sr.id != self.j_r.id,
                }
            },
            KeyRowCalc::Add { kv_base_r } => !self.dot.clobbers_r(kv_base_r.id) && kv_base_r.id
                != self.j_r.id,
        }
        &&& !self.clobbers_rd(self.v_ptr_rd.id) && !self.clobbers_rd(self.comp_rd.id)
        &&& !self.clobbers_rd(self.dot.k_ptr_rd.id) && !self.clobbers_rd(self.dot.q_row_rd.id)
        &&& self.m_f.id != self.num_f.id && self.m_f.id != self.mass_f.id && self.num_f.id
            != self.mass_f.id
        &&& !self.dot.clobbers_f(self.m_f.id) && !self.dot.clobbers_f(self.num_f.id)
            && !self.dot.clobbers_f(self.mass_f.id)
        &&& self.v_f.id != self.m_f.id && self.v_f.id != self.num_f.id && self.v_f.id
            != self.mass_f.id && self.v_f.id != self.dot.score_f.id
        &&& self.diff_f.id != self.m_f.id && self.diff_f.id != self.num_f.id && self.diff_f.id
            != self.mass_f.id && self.diff_f.id != self.v_f.id
        &&& self.arg_f.id != self.m_f.id && self.arg_f.id != self.num_f.id && self.arg_f.id
            != self.mass_f.id && self.arg_f.id != self.v_f.id
        &&& self.exp_f.id != self.m_f.id && self.exp_f.id != self.num_f.id && self.exp_f.id
            != self.mass_f.id && self.exp_f.id != self.v_f.id
        &&& w_f.id != self.m_f.id && w_f.id != self.num_f.id && w_f.id != self.mass_f.id && w_f.id
            != self.v_f.id
        &&& match (self.dot.mask.mask_pred(), self.selp_present, self.selp_zero) {
            (Some(mp), Some(sp), Some(sz)) => {
                &&& sp.id != self.m_f.id && sp.id != self.num_f.id && sp.id != self.mass_f.id
                    && sp.id != self.v_f.id
                &&& lines[p_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 {
                        dst_f: sp,
                        a_f32: F32Operand::Reg { reg: self.m_f },
                        b_f: self.dot.score_f,
                        pred: mp,
                    },
                })
                &&& lines[sub_pc as int + 3] == (FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 {
                        dst_f: sz,
                        a_f32: F32Operand::Bits { bits: 0 },
                        b_f: self.exp_f,
                        pred: mp,
                    },
                })
            },
            (None, None, None) => true,
            _ => false,
        }
        &&& self.l_head < u32::MAX && self.l_exit == (self.l_head + 1) as u32
        &&& lines[pc as int] == (FlatPtxLine::Label { id: self.l_head })
        &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: self.loop_p,
                op: CmpOp::Lt,
                lhs_r: self.j_r,
                rhs_u32: U32Operand::Reg { reg: self.end_r },
            },
        })
        &&& lines[pc as int + 2] == (FlatPtxLine::BranchIf {
            pred: self.loop_p,
            negated: true,
            target_label: self.l_exit,
        })
        &&& lines[d_end as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.v_bytes_rd,
                lhs_r: self.dot.row_r,
                rhs_u32: U32Operand::Imm { val: 256 },
            },
        })
        &&& lines[d_end as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.v_row_rd,
                lhs_rd: if self.v_add_comm {
                    self.v_bytes_rd
                } else {
                    self.v_ptr_rd
                },
                rhs_rd: if self.v_add_comm {
                    self.v_ptr_rd
                } else {
                    self.v_bytes_rd
                },
            },
        })
        &&& lines[d_end as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.v_addr_rd,
                lhs_rd: if self.v_add2_comm {
                    self.comp_rd
                } else {
                    self.v_row_rd
                },
                rhs_rd: if self.v_add2_comm {
                    self.v_row_rd
                } else {
                    self.comp_rd
                },
            },
        })
        &&& lines[d_end as int + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.v_f,
                tmp_h: self.v_tmp_h,
                addr_rd: self.v_addr_rd,
            },
        })
        &&& lines[sub_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SubRnF32 { dst_f: self.diff_f, lhs_f: present_f, rhs_f: self.m_f },
        })
        &&& lines[sub_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.arg_f,
                lhs_f: self.diff_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: 0x3fb8_aa3b,
                },
            },
        })
        &&& lines[sub_pc as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::Ex2ApproxF32 { dst_f: self.exp_f, src_f: self.arg_f, ftz: true },
        })
        &&& lines[w_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FmaRnF32 {
                dst_f: self.num_f,
                a_f: if self.fma_comm {
                    self.v_f
                } else {
                    w_f
                },
                b_f: if self.fma_comm {
                    w_f
                } else {
                    self.v_f
                },
                c_f: self.num_f,
            },
        })
        &&& lines[w_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 {
                dst_f: self.mass_f,
                lhs_f: if self.add_comm {
                    w_f
                } else {
                    self.mass_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.add_comm {
                        self.mass_f
                    } else {
                        w_f
                    },
                },
            },
        })
        &&& lines[w_pc as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: self.j_r,
                lhs_r: self.j_r,
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        })
        &&& lines[w_pc as int + 3] == (FlatPtxLine::Branch { target_label: self.l_head })
        &&& lines[w_pc as int + 4] == (FlatPtxLine::Label { id: self.l_exit })
    }
}

/// Match `AccLoopProg` starting at `pc`.
pub(super) fn match_acc_loop(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    mask_kind: MaskKind,
    key_row_calc: KeyRowCalc,
    k_ptr_rd: Reg64,
    v_ptr_rd: Reg64,
    q_row_rd: Reg64,
    comp_rd: Reg64,
    width_r: Reg32,
    i_r: Reg32,
    j_r: Reg32,
    end_r: Reg32,
    m_f: RegF32,
    num_f: RegF32,
    mass_f: RegF32,
) -> (out: Option<AccLoopProg>)
    ensures
        out is Some ==> {
            let al = out->Some_0;
            &&& al.start_pc == pc && al.j_r == j_r && al.end_r == end_r
            &&& al.m_f == m_f && al.num_f == num_f && al.mass_f == mass_f
            &&& al.v_ptr_rd == v_ptr_rd && al.comp_rd == comp_rd
            &&& al.dot.key_row_calc == key_row_calc
            &&& al.dot.k_ptr_rd == k_ptr_rd && al.dot.q_row_rd == q_row_rd
            &&& al.dot.width_r == width_r && al.dot.i_r == i_r
            &&& al.valid_in(lines@, mask_kind)
        },
{
    if pc > lines.len() || lines.len() - pc < 3 || j_r.id == end_r.id || m_f.id == num_f.id
        || m_f.id == mass_f.id || num_f.id == mass_f.id {
        return None;
    }
    let l_head = match lines[pc] {
        FlatPtxLine::Label { id } => id,
        _ => return None,
    };
    if l_head == u32::MAX {
        return None;
    }
    let loop_p = match lines[pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p,
                op: CmpOp::Lt,
                lhs_r,
                rhs_u32: U32Operand::Reg { reg },
            },
        } if lhs_r.id == j_r.id && reg.id == end_r.id => dst_p,
        _ => return None,
    };
    let l_exit = match lines[pc + 2] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } if pred.id == loop_p.id
            && target_label == l_head + 1 => target_label,
        _ => return None,
    };
    let dot = match_dot_block(
        lines,
        pc + 3,
        mask_kind,
        key_row_calc,
        k_ptr_rd,
        q_row_rd,
        width_r,
        i_r,
        j_r,
    )?;
    if !r_not_clobbered_by_dot(&dot, end_r) || !r_not_clobbered_by_dot(&dot, j_r)
        || !r_not_clobbered_by_dot(&dot, width_r) || !r_not_clobbered_by_dot(&dot, i_r)
        || !key_row_preserved_by_dot(&dot, j_r) || !f_not_clobbered_by_dot(&dot, m_f)
        || !f_not_clobbered_by_dot(&dot, num_f) || !f_not_clobbered_by_dot(&dot, mass_f) || j_r.id
        == width_r.id || j_r.id == i_r.id {
        return None;
    }
    proof {
        reveal(DotBlock::valid_in);
    }
    let d_end = dot.end_pc_exec();
    if d_end > lines.len() || lines.len() - d_end < 4 {
        return None;
    }
    let v_bytes_rd = match lines[d_end] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val: 256 } },
        } if lhs_r.id == dot.row_r.id => dst_rd,
        _ => return None,
    };
    let (v_row_rd, v_add_comm) = match_add_u64_comm(lines, d_end + 1, v_ptr_rd, v_bytes_rd)?;
    let (v_addr_rd, v_add2_comm) = match_add_u64_comm(lines, d_end + 2, v_row_rd, comp_rd)?;
    let (v_f, v_tmp_h) = match lines[d_end + 3] {
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd },
        } if addr_rd.id == v_addr_rd.id => (dst_f, tmp_h),
        _ => return None,
    };
    if !rd_not_clobbered_by_dot(&dot, v_ptr_rd) || !rd_not_clobbered_by_dot(&dot, comp_rd)
        || !rd_not_clobbered_by_dot(&dot, k_ptr_rd) || !rd_not_clobbered_by_dot(&dot, q_row_rd)
        || v_bytes_rd.id == v_ptr_rd.id || v_row_rd.id == v_ptr_rd.id || v_addr_rd.id == v_ptr_rd.id
        || v_bytes_rd.id == comp_rd.id || v_row_rd.id == comp_rd.id || v_addr_rd.id == comp_rd.id
        || v_bytes_rd.id == k_ptr_rd.id || v_row_rd.id == k_ptr_rd.id || v_addr_rd.id == k_ptr_rd.id
        || v_bytes_rd.id == q_row_rd.id || v_row_rd.id == q_row_rd.id || v_addr_rd.id == q_row_rd.id
        || v_f.id == m_f.id || v_f.id == num_f.id || v_f.id == mass_f.id || v_f.id
        == dot.score_f.id {
        return None;
    }
    let p_pc = d_end + 4;
    let (selp_present, present_f, sub_pc) = match dot.mask {
        MaskProg::Full => (None, dot.score_f, p_pc),
        MaskProg::CausalGt { mask_p }
        | MaskProg::CausalLt { mask_p }
        | MaskProg::WindowGe { mask_p, .. }
        | MaskProg::WindowGt { mask_p, .. } => {
            if p_pc >= lines.len() {
                return None;
            }
            let sp = match lines[p_pc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Reg { reg }, b_f, pred },
                } if reg.id == m_f.id && b_f.id == dot.score_f.id && pred.id == mask_p.id => { dst_f
                },
                _ => return None,
            };
            if sp.id == m_f.id || sp.id == num_f.id || sp.id == mass_f.id || sp.id == v_f.id {
                return None;
            }
            (Some(sp), sp, p_pc + 1)
        },
    };
    if sub_pc > lines.len() || lines.len() - sub_pc < 3 {
        return None;
    }
    let diff_f = match lines[sub_pc] {
        FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } } if lhs_f.id
            == present_f.id && rhs_f.id == m_f.id => dst_f,
        _ => return None,
    };
    let arg_f = match lines[sub_pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f,
                lhs_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: 0x3fb8_aa3b,
                },
            },
        } if lhs_f.id == diff_f.id => dst_f,
        _ => return None,
    };
    let exp_f = match lines[sub_pc + 2] {
        FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } } if src_f.id
            == arg_f.id => dst_f,
        _ => return None,
    };
    let (selp_zero, w_f, w_pc) = match dot.mask {
        MaskProg::Full => (None, exp_f, sub_pc + 3),
        MaskProg::CausalGt { mask_p }
        | MaskProg::CausalLt { mask_p }
        | MaskProg::WindowGe { mask_p, .. }
        | MaskProg::WindowGt { mask_p, .. } => {
            if sub_pc + 3 >= lines.len() {
                return None;
            }
            let sz = match lines[sub_pc + 3] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 {
                        dst_f,
                        a_f32: F32Operand::Bits { bits: 0 },
                        b_f,
                        pred,
                    },
                } if b_f.id == exp_f.id && pred.id == mask_p.id => dst_f,
                _ => return None,
            };
            (Some(sz), sz, sub_pc + 4)
        },
    };
    if diff_f.id == m_f.id || diff_f.id == num_f.id || diff_f.id == mass_f.id || diff_f.id == v_f.id
        || arg_f.id == m_f.id || arg_f.id == num_f.id || arg_f.id == mass_f.id || arg_f.id == v_f.id
        || exp_f.id == m_f.id || exp_f.id == num_f.id || exp_f.id == mass_f.id || exp_f.id == v_f.id
        || w_f.id == m_f.id || w_f.id == num_f.id || w_f.id == mass_f.id || w_f.id == v_f.id {
        return None;
    }
    if w_pc > lines.len() || lines.len() - w_pc < 5 {
        return None;
    }
    let fma_comm = match lines[w_pc] {
        FlatPtxLine::Inst { inst: KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } } if dst_f.id
            == num_f.id && c_f.id == num_f.id => {
            if a_f.id == w_f.id && b_f.id == v_f.id {
                false
            } else if a_f.id == v_f.id && b_f.id == w_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    let add_comm = match lines[w_pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } },
        } if dst_f.id == mass_f.id => {
            if lhs_f.id == mass_f.id && reg.id == w_f.id {
                false
            } else if lhs_f.id == w_f.id && reg.id == mass_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    match lines[w_pc + 2] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } },
        } if dst_r.id == j_r.id && lhs_r.id == j_r.id => {},
        _ => return None,
    }
    match lines[w_pc + 3] {
        FlatPtxLine::Branch { target_label } if target_label == l_head => {},
        _ => return None,
    }
    match lines[w_pc + 4] {
        FlatPtxLine::Label { id } if id == l_exit => {},
        _ => return None,
    }
    let al = AccLoopProg {
        start_pc: pc,
        l_head,
        l_exit,
        loop_p,
        j_r,
        end_r,
        m_f,
        num_f,
        mass_f,
        v_ptr_rd,
        comp_rd,
        dot,
        v_bytes_rd,
        v_row_rd,
        v_add_comm,
        v_addr_rd,
        v_add2_comm,
        v_tmp_h,
        v_f,
        selp_present,
        diff_f,
        arg_f,
        exp_f,
        selp_zero,
        fma_comm,
        add_comm,
    };
    proof {
        reveal(AccLoopProg::valid_in);
    }
    Some(al)
}

} // verus!
