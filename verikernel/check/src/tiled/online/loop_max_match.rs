//! Structural matchers for `MaxLoopProg`, `RescaleProg`, and `EpilogueProg`,
//! plus shared register-disjointness helpers against `DotBlock`.
use super::dot_match::*;
use super::spec_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Matched max-reduction loop `WhileLtU32(j_r, end_r, 1)` computing
/// `m_f = max(m_f, active ? score(j) : m_f)` over `j in lo..hi`.
#[derive(Clone, Copy)]
pub struct MaxLoopProg {
    pub start_pc: usize,
    pub l_head: u32,
    pub l_exit: u32,
    pub loop_p: Pred,
    pub j_r: Reg32,
    pub end_r: Reg32,
    pub m_f: RegF32,
    pub dot: DotBlock,
    pub selp_dst: Option<RegF32>,
    pub max_comm: bool,
}

impl MaxLoopProg {
    pub(super) open spec fn selp_len(self) -> nat {
        if self.selp_dst is Some {
            1
        } else {
            0
        }
    }

    pub(super) open spec fn end_pc(self) -> nat {
        self.dot.end_pc() + self.selp_len() + 4
    }

    pub(super) fn end_pc_exec(&self) -> (out: usize)
        requires
            self.dot.end_pc() + self.selp_len() + 4 <= usize::MAX,
        ensures
            out as nat == self.end_pc(),
    {
        let s = if self.selp_dst.is_some() {
            1usize
        } else {
            0usize
        };
        self.dot.end_pc_exec() + s + 4
    }

    pub(super) open spec fn clobbers_r(self, id: u32) -> bool {
        id == self.j_r.id || self.dot.clobbers_r(id)
    }

    pub(super) open spec fn clobbers_rd(self, id: u32) -> bool {
        self.dot.clobbers_rd(id)
    }

    pub(super) open spec fn clobbers_f(self, id: u32) -> bool {
        id == self.m_f.id || self.dot.clobbers_f(id) || match self.selp_dst {
            Some(s) => id == s.id,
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
        let max_pc = d_end + self.selp_len();
        let val_f = match self.selp_dst {
            Some(sf) => sf,
            None => self.dot.score_f,
        };
        &&& max_pc + 4 <= lines.len()
        &&& self.dot.start_pc as nat == pc + 3
        &&& self.dot.j_r == self.j_r
        &&& self.dot.valid_in(lines, mask_kind)
        &&& !self.dot.clobbers_f(self.m_f.id)
        &&& self.j_r.id != self.end_r.id
        &&& self.j_r.id != self.dot.width_r.id && self.j_r.id != self.dot.i_r.id
        &&& !self.dot.clobbers_r(self.end_r.id)
        &&& !self.dot.clobbers_r(self.j_r.id)
        &&& !self.dot.clobbers_r(self.dot.width_r.id)
        &&& !self.dot.clobbers_r(self.dot.i_r.id)
        &&& !self.dot.clobbers_rd(self.dot.k_ptr_rd.id)
        &&& !self.dot.clobbers_rd(self.dot.q_row_rd.id)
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
        &&& match (self.dot.mask.mask_pred(), self.selp_dst) {
            (Some(mp), Some(sf)) => {
                &&& sf.id != self.m_f.id
                &&& lines[d_end as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 {
                        dst_f: sf,
                        a_f32: F32Operand::Reg { reg: self.m_f },
                        b_f: self.dot.score_f,
                        pred: mp,
                    },
                })
            },
            (None, None) => true,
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
        &&& lines[max_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MaxF32 {
                dst_f: self.m_f,
                lhs_f: if self.max_comm {
                    val_f
                } else {
                    self.m_f
                },
                rhs_f: if self.max_comm {
                    self.m_f
                } else {
                    val_f
                },
            },
        })
        &&& lines[max_pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: self.j_r,
                lhs_r: self.j_r,
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        })
        &&& lines[max_pc as int + 2] == (FlatPtxLine::Branch { target_label: self.l_head })
        &&& lines[max_pc as int + 3] == (FlatPtxLine::Label { id: self.l_exit })
    }
}

/// Matched once-per-tile rescale block:
/// `alpha = ex2.approx.ftz(mul.rn(sub.rn(m_prev, m_f), log2_e));`
/// `num_f = mul.rn(num_f, alpha); mass_f = mul.rn(mass_f, alpha);`
#[derive(Clone, Copy)]
pub struct RescaleProg {
    pub start_pc: usize,
    pub m_prev_f: RegF32,
    pub m_f: RegF32,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub diff_f: RegF32,
    pub arg_f: RegF32,
    pub alpha_f: RegF32,
    pub num_comm: bool,
    pub mass_comm: bool,
}

impl RescaleProg {
    #[verifier::opaque]
    pub(super) open spec fn valid_in(self, lines: Seq<FlatPtxLine>) -> bool {
        let pc = self.start_pc as nat;
        &&& pc + 5 <= lines.len()
        &&& self.m_f.id != self.num_f.id && self.m_f.id != self.mass_f.id && self.num_f.id
            != self.mass_f.id
        &&& self.diff_f.id != self.m_f.id && self.diff_f.id != self.num_f.id && self.diff_f.id
            != self.mass_f.id
        &&& self.arg_f.id != self.m_f.id && self.arg_f.id != self.num_f.id && self.arg_f.id
            != self.mass_f.id
        &&& self.alpha_f.id != self.m_f.id && self.alpha_f.id != self.num_f.id && self.alpha_f.id
            != self.mass_f.id
        &&& lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SubRnF32 {
                dst_f: self.diff_f,
                lhs_f: self.m_prev_f,
                rhs_f: self.m_f,
            },
        })
        &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.arg_f,
                lhs_f: self.diff_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: 0x3fb8_aa3b,
                },
            },
        })
        &&& lines[pc as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::Ex2ApproxF32 { dst_f: self.alpha_f, src_f: self.arg_f, ftz: true },
        })
        &&& lines[pc as int + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.num_f,
                lhs_f: if self.num_comm {
                    self.alpha_f
                } else {
                    self.num_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.num_comm {
                        self.num_f
                    } else {
                        self.alpha_f
                    },
                },
            },
        })
        &&& lines[pc as int + 4] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.mass_f,
                lhs_f: if self.mass_comm {
                    self.alpha_f
                } else {
                    self.mass_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.mass_comm {
                        self.mass_f
                    } else {
                        self.alpha_f
                    },
                },
            },
        })
    }
}

/// Matched epilogue (`rcp.approx.ftz` -> `mul.rn` -> `st.global` (`Bf16` or `F32`) -> `ret`).
#[derive(Clone, Copy)]
pub struct EpilogueProg {
    pub start_pc: usize,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub out_rd: Reg64,
    pub inv_f: RegF32,
    pub res_f: RegF32,
    pub mul_comm: bool,
    pub st_tmp_h: Option<Reg16>,
    pub out_dtype: Storage,
}

impl EpilogueProg {
    #[verifier::opaque]
    pub(super) open spec fn valid_in(self, lines: Seq<FlatPtxLine>) -> bool {
        let pc = self.start_pc as nat;
        &&& pc + 4 == lines.len()
        &&& (self.out_dtype is Bf16 || self.out_dtype is F32)
        &&& self.inv_f.id != self.num_f.id
        &&& lines[pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::RcpApproxFtzF32 { dst_f: self.inv_f, src_f: self.mass_f },
        })
        &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.res_f,
                lhs_f: if self.mul_comm {
                    self.inv_f
                } else {
                    self.num_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.mul_comm {
                        self.num_f
                    } else {
                        self.inv_f
                    },
                },
            },
        })
        &&& match (self.out_dtype, self.st_tmp_h) {
            (Storage::Bf16, Some(tmp_h)) => lines[pc as int + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32AsBf16 {
                    addr_rd: self.out_rd,
                    tmp_h,
                    val_f: self.res_f,
                },
            }),
            (Storage::F32, None) => lines[pc as int + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::StGlobalF32 { addr_rd: self.out_rd, val_f: self.res_f },
            }),
            _ => false,
        }
        &&& lines[pc as int + 3] == FlatPtxLine::Ret
    }
}

pub(super) fn r_not_clobbered_by_dot(dot: &DotBlock, r: Reg32) -> (ok: bool)
    ensures
        ok == !dot.clobbers_r(r.id),
{
    if r.id == dot.row_r.id || r.id == dot.d_r.id {
        return false;
    }
    match dot.mask {
        MaskProg::WindowGe { tmp_r, .. } | MaskProg::WindowGt { tmp_r, .. } => r.id != tmp_r.id,
        _ => true,
    }
}

pub(super) fn rd_not_clobbered_by_dot(dot: &DotBlock, rd: Reg64) -> (ok: bool)
    ensures
        ok == !dot.clobbers_rd(rd.id),
{
    rd.id != dot.k_bytes_rd.id && rd.id != dot.k_row_rd.id && rd.id != dot.off_rd.id && rd.id
        != dot.q_addr_rd.id && rd.id != dot.k_addr_rd.id
}

pub(super) fn f_not_clobbered_by_dot(dot: &DotBlock, f: RegF32) -> (ok: bool)
    ensures
        ok == !dot.clobbers_f(f.id),
{
    f.id != dot.dot_f.id && f.id != dot.q_f.id && f.id != dot.k_f.id && f.id != dot.score_f.id
}

pub(super) fn key_row_preserved_by_dot(dot: &DotBlock, j_r: Reg32) -> (ok: bool)
    ensures
        ok == match dot.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => !dot.clobbers_r(kv_head_r.id) && kv_head_r.id
                != j_r.id && match seq_op {
                SeqOperand::Imm(_) => true,
                SeqOperand::Reg(sr) => !dot.clobbers_r(sr.id) && sr.id != j_r.id,
            },
            KeyRowCalc::Add { kv_base_r } => !dot.clobbers_r(kv_base_r.id) && kv_base_r.id
                != j_r.id,
        },
{
    match dot.key_row_calc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            if !r_not_clobbered_by_dot(dot, kv_head_r) || kv_head_r.id == j_r.id {
                return false;
            }
            match seq_op {
                SeqOperand::Imm(_) => true,
                SeqOperand::Reg(sr) => r_not_clobbered_by_dot(dot, sr) && sr.id != j_r.id,
            }
        },
        KeyRowCalc::Add { kv_base_r } => r_not_clobbered_by_dot(dot, kv_base_r) && kv_base_r.id
            != j_r.id,
    }
}

/// Match `MaxLoopProg` starting at `pc`.
pub(super) fn match_max_loop(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    mask_kind: MaskKind,
    key_row_calc: KeyRowCalc,
    k_ptr_rd: Reg64,
    q_row_rd: Reg64,
    width_r: Reg32,
    i_r: Reg32,
    j_r: Reg32,
    end_r: Reg32,
    m_f: RegF32,
) -> (out: Option<MaxLoopProg>)
    ensures
        out is Some ==> {
            let ml = out->Some_0;
            &&& ml.start_pc == pc && ml.j_r == j_r && ml.end_r == end_r && ml.m_f == m_f
            &&& ml.dot.key_row_calc == key_row_calc
            &&& ml.dot.k_ptr_rd == k_ptr_rd && ml.dot.q_row_rd == q_row_rd
            &&& ml.dot.width_r == width_r && ml.dot.i_r == i_r
            &&& ml.valid_in(lines@, mask_kind)
        },
{
    if pc > lines.len() || lines.len() - pc < 3 || j_r.id == end_r.id {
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
    if !f_not_clobbered_by_dot(&dot, m_f) || !r_not_clobbered_by_dot(&dot, end_r)
        || !r_not_clobbered_by_dot(&dot, j_r) || !r_not_clobbered_by_dot(&dot, width_r)
        || !r_not_clobbered_by_dot(&dot, i_r) || !key_row_preserved_by_dot(&dot, j_r) || j_r.id
        == width_r.id || j_r.id == i_r.id || !rd_not_clobbered_by_dot(&dot, k_ptr_rd)
        || !rd_not_clobbered_by_dot(&dot, q_row_rd) {
        return None;
    }
    proof {
        reveal(DotBlock::valid_in);
    }
    let d_end = dot.end_pc_exec();
    let (selp_dst, val_f, max_pc) = match dot.mask {
        MaskProg::Full => (None, dot.score_f, d_end),
        MaskProg::CausalGt { mask_p }
        | MaskProg::CausalLt { mask_p }
        | MaskProg::WindowGe { mask_p, .. }
        | MaskProg::WindowGt { mask_p, .. } => {
            if d_end >= lines.len() {
                return None;
            }
            let sf = match lines[d_end] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SelpF32 { dst_f, a_f32: F32Operand::Reg { reg }, b_f, pred },
                } if reg.id == m_f.id && b_f.id == dot.score_f.id && pred.id == mask_p.id => { dst_f
                },
                _ => return None,
            };
            if sf.id == m_f.id {
                return None;
            }
            (Some(sf), sf, d_end + 1)
        },
    };
    if max_pc > lines.len() || lines.len() - max_pc < 4 {
        return None;
    }
    let max_comm = match lines[max_pc] {
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } } if dst_f.id
            == m_f.id => {
            if lhs_f.id == m_f.id && rhs_f.id == val_f.id {
                false
            } else if lhs_f.id == val_f.id && rhs_f.id == m_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    match lines[max_pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } },
        } if dst_r.id == j_r.id && lhs_r.id == j_r.id => {},
        _ => return None,
    }
    match lines[max_pc + 2] {
        FlatPtxLine::Branch { target_label } if target_label == l_head => {},
        _ => return None,
    }
    match lines[max_pc + 3] {
        FlatPtxLine::Label { id } if id == l_exit => {},
        _ => return None,
    }
    let ml = MaxLoopProg {
        start_pc: pc,
        l_head,
        l_exit,
        loop_p,
        j_r,
        end_r,
        m_f,
        dot,
        selp_dst,
        max_comm,
    };
    proof {
        reveal(MaxLoopProg::valid_in);
    }
    Some(ml)
}

/// Match `RescaleProg` starting at `pc`.
pub(super) fn match_rescale_prog(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    m_prev_f: RegF32,
    m_f: RegF32,
    num_f: RegF32,
    mass_f: RegF32,
) -> (out: Option<RescaleProg>)
    ensures
        out is Some ==> {
            let rp = out->Some_0;
            &&& rp.start_pc == pc && rp.m_prev_f == m_prev_f && rp.m_f == m_f
            &&& rp.num_f == num_f && rp.mass_f == mass_f
            &&& rp.valid_in(lines@)
        },
{
    if pc > lines.len() || lines.len() - pc < 5 || m_f.id == num_f.id || m_f.id == mass_f.id
        || num_f.id == mass_f.id {
        return None;
    }
    let diff_f = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f } } if lhs_f.id
            == m_prev_f.id && rhs_f.id == m_f.id => dst_f,
        _ => return None,
    };
    let arg_f = match lines[pc + 1] {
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
    let alpha_f = match lines[pc + 2] {
        FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f, src_f, ftz: true } } if src_f.id
            == arg_f.id => dst_f,
        _ => return None,
    };
    if diff_f.id == m_f.id || diff_f.id == num_f.id || diff_f.id == mass_f.id || arg_f.id == m_f.id
        || arg_f.id == num_f.id || arg_f.id == mass_f.id || alpha_f.id == m_f.id || alpha_f.id
        == num_f.id || alpha_f.id == mass_f.id {
        return None;
    }
    let num_comm = match lines[pc + 3] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } },
        } if dst_f.id == num_f.id => {
            if lhs_f.id == num_f.id && reg.id == alpha_f.id {
                false
            } else if lhs_f.id == alpha_f.id && reg.id == num_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    let mass_comm = match lines[pc + 4] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } },
        } if dst_f.id == mass_f.id => {
            if lhs_f.id == mass_f.id && reg.id == alpha_f.id {
                false
            } else if lhs_f.id == alpha_f.id && reg.id == mass_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    let rp = RescaleProg {
        start_pc: pc,
        m_prev_f,
        m_f,
        num_f,
        mass_f,
        diff_f,
        arg_f,
        alpha_f,
        num_comm,
        mass_comm,
    };
    proof {
        reveal(RescaleProg::valid_in);
    }
    Some(rp)
}

/// Match `EpilogueProg` starting at `pc`.
pub(super) fn match_epilogue(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    num_f: RegF32,
    mass_f: RegF32,
    out_rd: Reg64,
    out_dtype: Storage,
) -> (out: Option<EpilogueProg>)
    ensures
        out is Some ==> {
            let ep = out->Some_0;
            &&& ep.start_pc == pc && ep.num_f == num_f && ep.mass_f == mass_f
            &&& ep.out_rd == out_rd && ep.out_dtype == out_dtype
            &&& ep.valid_in(lines@)
        },
{
    if pc > lines.len() || lines.len() - pc != 4
        || !matches!(out_dtype, Storage::Bf16 | Storage::F32) {
        return None;
    }
    let inv_f = match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::RcpApproxFtzF32 { dst_f, src_f } } if src_f.id
            == mass_f.id => dst_f,
        _ => return None,
    };
    if inv_f.id == num_f.id {
        return None;
    }
    let (res_f, mul_comm) = match lines[pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } },
        } => {
            if lhs_f.id == num_f.id && reg.id == inv_f.id {
                (dst_f, false)
            } else if lhs_f.id == inv_f.id && reg.id == num_f.id {
                (dst_f, true)
            } else {
                return None;
            }
        },
        _ => return None,
    };
    let st_tmp_h = match (out_dtype, &lines[pc + 2]) {
        (
            Storage::Bf16,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } },
        ) if addr_rd.id == out_rd.id && val_f.id == res_f.id => Some(*tmp_h),
        (
            Storage::F32,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } },
        ) if addr_rd.id == out_rd.id && val_f.id == res_f.id => None,
        _ => return None,
    };
    if !matches!(lines[pc + 3], FlatPtxLine::Ret) {
        return None;
    }
    let ep = EpilogueProg {
        start_pc: pc,
        num_f,
        mass_f,
        out_rd,
        inv_f,
        res_f,
        mul_comm,
        st_tmp_h,
        out_dtype,
    };
    proof {
        reveal(EpilogueProg::valid_in);
    }
    Some(ep)
}

} // verus!
