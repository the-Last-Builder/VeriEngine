//! Structural matcher for single-pass tiled online rescaled-monoid kernels
//! (`WhileLtU32(tile_j, S, Bc)` with `Bc in {16, 32, 64}`, once-per-tile `ex2`
//! rescaling of `(num, mass)`, optional `MinU32` tail clamp, symbolic or
//! concrete `S`, `G = 2^g >= 1`, `Bf16 | F32`, `Causal | Full | SlidingWindow`).
use super::dot_match::*;
use super::loop_acc_match::*;
use super::loop_max_match::*;
use super::prologue_sym::*;
use super::spec_types::*;
use super::two_pass::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

/// Matched single-pass tiled online rescaled-monoid kernel program.
pub struct SinglePassProg {
    pub env: PrologueEnv,
    pub p_end: usize,
    pub sym_r: Ghost<Seq<SymU32>>,
    pub sym_rd: Ghost<Seq<SymU64>>,
    pub bc: u32,
    pub t_max: u32,
    pub init_tj_after_f: bool,
    pub m_f: RegF32,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub tile_j_r: Reg32,
    pub end_r: Reg32,
    pub l_outer_head: u32,
    pub l_outer_exit: u32,
    pub outer_p: Pred,
    pub tile_end_r: Reg32,
    pub has_min: bool,
    pub min_comm: bool,
    pub m_prev_f: RegF32,
    pub max_loop: MaxLoopProg,
    pub rescale: RescaleProg,
    pub acc_loop: AccLoopProg,
    pub epilogue: EpilogueProg,
}

impl SinglePassProg {
    pub(super) open spec fn outer_pc(&self) -> nat {
        self.p_end as nat + (if self.init_tj_after_f {
            4nat
        } else {
            3nat
        })
    }

    pub(super) open spec fn save_pc(&self) -> nat {
        self.outer_pc() + 4 + (if self.has_min {
            1nat
        } else {
            0nat
        })
    }

    pub(super) open spec fn valid_in(
        &self,
        lines: Seq<FlatPtxLine>,
        mask_kind: MaskKind,
        seq_mult: u64,
        r_len: nat,
        rd_len: nat,
        f_len: nat,
        h_len: nat,
        p_len: nat,
    ) -> bool {
        let pe = self.p_end as nat;
        let opc = self.outer_pc();
        let spc = self.save_pc();
        let rs_pc = self.max_loop.end_pc();
        let acc_pc = rs_pc + 6;
        let latch_pc = self.acc_loop.end_pc();
        let ep_pc = latch_pc + 3;
        let sr = self.sym_r@;
        let srd = self.sym_rd@;
        &&& (self.bc == 16 || self.bc == 32 || self.bc == 64)
        &&& 0 < self.t_max <= 64
        &&& (!self.has_min ==> (seq_mult as int) % (self.bc as int) == 0)
        &&& opc + 5 <= lines.len() && latch_pc + 3 <= lines.len()
        &&& sym_run_spec(self.env, lines, pe, r_len, rd_len) == Some((sr, srd))
        &&& sr.len() == r_len && srd.len() == rd_len
        // Register bounds
        &&& self.m_f.id < f_len && self.num_f.id < f_len && self.mass_f.id < f_len
            && self.m_prev_f.id < f_len
        &&& self.tile_j_r.id < r_len && self.end_r.id < r_len && self.tile_end_r.id < r_len
        &&& self.outer_p.id < p_len
        &&& self.max_loop.j_r.id < r_len && self.max_loop.dot.row_r.id < r_len
            && self.max_loop.dot.d_r.id < r_len && self.max_loop.dot.width_r.id < r_len
            && self.max_loop.dot.i_r.id < r_len
        &&& self.max_loop.dot.k_ptr_rd.id < rd_len && self.max_loop.dot.q_row_rd.id < rd_len
            && self.max_loop.dot.k_bytes_rd.id < rd_len && self.max_loop.dot.k_row_rd.id < rd_len
            && self.max_loop.dot.off_rd.id < rd_len && self.max_loop.dot.q_addr_rd.id < rd_len
            && self.max_loop.dot.k_addr_rd.id < rd_len
        &&& self.max_loop.dot.dot_f.id < f_len && self.max_loop.dot.q_f.id < f_len
            && self.max_loop.dot.k_f.id < f_len && self.max_loop.dot.score_f.id < f_len
        &&& self.max_loop.dot.q_tmp_h.id < h_len && self.max_loop.dot.k_tmp_h.id < h_len
        &&& self.max_loop.loop_p.id < p_len && self.max_loop.dot.loop_p.id < p_len
        &&& match self.max_loop.selp_dst {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.max_loop.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < p_len,
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < r_len && mask_p.id < p_len
            },
        }
        &&& self.rescale.diff_f.id < f_len && self.rescale.arg_f.id < f_len
            && self.rescale.alpha_f.id < f_len
        &&& self.acc_loop.j_r.id < r_len && self.acc_loop.dot.row_r.id < r_len
            && self.acc_loop.dot.d_r.id < r_len && self.acc_loop.dot.width_r.id < r_len
            && self.acc_loop.dot.i_r.id < r_len
        &&& self.acc_loop.v_ptr_rd.id < rd_len && self.acc_loop.comp_rd.id < rd_len
            && self.acc_loop.v_bytes_rd.id < rd_len && self.acc_loop.v_row_rd.id < rd_len
            && self.acc_loop.v_addr_rd.id < rd_len && self.acc_loop.dot.k_ptr_rd.id < rd_len
            && self.acc_loop.dot.q_row_rd.id < rd_len && self.acc_loop.dot.k_bytes_rd.id < rd_len
            && self.acc_loop.dot.k_row_rd.id < rd_len && self.acc_loop.dot.off_rd.id < rd_len
            && self.acc_loop.dot.q_addr_rd.id < rd_len && self.acc_loop.dot.k_addr_rd.id < rd_len
        &&& self.acc_loop.v_f.id < f_len && self.acc_loop.diff_f.id < f_len
            && self.acc_loop.arg_f.id < f_len && self.acc_loop.exp_f.id < f_len
            && self.acc_loop.dot.dot_f.id < f_len && self.acc_loop.dot.q_f.id < f_len
            && self.acc_loop.dot.k_f.id < f_len && self.acc_loop.dot.score_f.id < f_len
        &&& self.acc_loop.v_tmp_h.id < h_len && self.acc_loop.dot.q_tmp_h.id < h_len
            && self.acc_loop.dot.k_tmp_h.id < h_len
        &&& self.acc_loop.loop_p.id < p_len && self.acc_loop.dot.loop_p.id < p_len
        &&& match self.acc_loop.selp_present {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.acc_loop.selp_zero {
            Some(sf) => sf.id < f_len,
            None => true,
        }
        &&& match self.acc_loop.dot.mask {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } | MaskProg::CausalLt { mask_p } => mask_p.id < p_len,
            MaskProg::WindowGe { tmp_r, mask_p, .. } | MaskProg::WindowGt { tmp_r, mask_p, .. } => {
                tmp_r.id < r_len && mask_p.id < p_len
            },
        }
        &&& self.epilogue.out_rd.id < rd_len && self.epilogue.inv_f.id < f_len
            && self.epilogue.res_f.id < f_len
        &&& match self.epilogue.st_tmp_h {
            Some(th) => th.id < h_len,
            None => true,
        }
        // Prologue symbolic register bindings
        &&& (!self.init_tj_after_f ==> sr[self.tile_j_r.id as int] == SymU32::Const(0))
        &&& sym_is_seq_len(self.env, sr[self.end_r.id as int])
        &&& sr[self.max_loop.dot.width_r.id as int] == SymU32::Const(128)
        &&& sr[self.max_loop.dot.i_r.id as int] == SymU32::QueryI
        &&& srd[self.max_loop.dot.k_ptr_rd.id as int] == SymU64::KPtr
        &&& srd[self.max_loop.dot.q_row_rd.id as int] == SymU64::QRowPtr
        &&& sr[self.acc_loop.dot.width_r.id as int] == SymU32::Const(128)
        &&& sr[self.acc_loop.dot.i_r.id as int] == SymU32::QueryI
        &&& srd[self.acc_loop.dot.k_ptr_rd.id as int] == SymU64::KPtr
        &&& srd[self.acc_loop.dot.q_row_rd.id as int] == SymU64::QRowPtr
        &&& srd[self.acc_loop.v_ptr_rd.id as int] == SymU64::VPtr
        &&& srd[self.acc_loop.comp_rd.id as int] == SymU64::CompBytes2
        &&& srd[self.epilogue.out_rd.id as int] == SymU64::OutElemPtr
        &&& self.key_calc_ok(self.max_loop.dot.key_row_calc, sr, r_len)
        &&& self.key_calc_ok(
            self.acc_loop.dot.key_row_calc,
            sr,
            r_len,
        )
        // Outer loop register preservation
        &&& self.tile_j_r.id != self.end_r.id && self.tile_j_r.id != self.tile_end_r.id
            && self.tile_end_r.id != self.end_r.id
        &&& self.tile_j_r.id != self.max_loop.dot.width_r.id && self.tile_j_r.id
            != self.max_loop.dot.i_r.id
        &&& self.tile_j_r.id != self.acc_loop.dot.width_r.id && self.tile_j_r.id
            != self.acc_loop.dot.i_r.id
        &&& self.outer_r_preserved(self.tile_j_r.id) && self.outer_r_preserved(self.end_r.id)
        &&& self.outer_r_preserved(self.max_loop.dot.width_r.id) && self.outer_r_preserved(
            self.max_loop.dot.i_r.id,
        )
        &&& self.outer_r_preserved(self.acc_loop.dot.width_r.id) && self.outer_r_preserved(
            self.acc_loop.dot.i_r.id,
        )
        &&& !self.max_loop.clobbers_r(self.tile_end_r.id) && !self.acc_loop.clobbers_r(
            self.tile_end_r.id,
        )
        &&& !self.max_loop.clobbers_rd(self.max_loop.dot.k_ptr_rd.id) && !self.acc_loop.clobbers_rd(
            self.max_loop.dot.k_ptr_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.max_loop.dot.q_row_rd.id) && !self.acc_loop.clobbers_rd(
            self.max_loop.dot.q_row_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.acc_loop.dot.k_ptr_rd.id) && !self.acc_loop.clobbers_rd(
            self.acc_loop.dot.k_ptr_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.acc_loop.dot.q_row_rd.id) && !self.acc_loop.clobbers_rd(
            self.acc_loop.dot.q_row_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.acc_loop.v_ptr_rd.id) && !self.acc_loop.clobbers_rd(
            self.acc_loop.v_ptr_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.acc_loop.comp_rd.id) && !self.acc_loop.clobbers_rd(
            self.acc_loop.comp_rd.id,
        )
        &&& !self.max_loop.clobbers_rd(self.epilogue.out_rd.id) && !self.acc_loop.clobbers_rd(
            self.epilogue.out_rd.id,
        )
        &&& self.m_f.id != self.num_f.id && self.m_f.id != self.mass_f.id && self.num_f.id
            != self.mass_f.id
        &&& !self.max_loop.clobbers_f(self.m_prev_f.id) && !self.max_loop.clobbers_f(self.num_f.id)
            && !self.max_loop.clobbers_f(self.mass_f.id)
        &&& self.m_prev_f.id != self.m_f.id && self.m_prev_f.id != self.num_f.id && self.m_prev_f.id
            != self.mass_f.id
        // Init instructions at pe
        &&& lines[pe as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: self.m_f,
                src_f32: F32Operand::Bits { bits: 0xc180_0000 },
            },
        })
        &&& lines[pe as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: self.num_f, src_f32: F32Operand::Bits { bits: 0 } },
        })
        &&& lines[pe as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: self.mass_f, src_f32: F32Operand::Bits { bits: 0 } },
        })
        &&& (self.init_tj_after_f ==> lines[pe as int + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: self.tile_j_r, src_u32: U32Operand::Imm { val: 0 } },
        }))
        // Outer loop header + tile_end
        &&& self.l_outer_head < u32::MAX && self.l_outer_exit == (self.l_outer_head + 1) as u32
        &&& lines[opc as int] == (FlatPtxLine::Label { id: self.l_outer_head })
        &&& lines[opc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: self.outer_p,
                op: CmpOp::Lt,
                lhs_r: self.tile_j_r,
                rhs_u32: U32Operand::Reg { reg: self.end_r },
            },
        })
        &&& lines[opc as int + 2] == (FlatPtxLine::BranchIf {
            pred: self.outer_p,
            negated: true,
            target_label: self.l_outer_exit,
        })
        &&& lines[opc as int + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: self.tile_end_r,
                lhs_r: self.tile_j_r,
                rhs_u32: U32Operand::Imm { val: self.bc },
            },
        })
        &&& (self.has_min ==> lines[opc as int + 4] == (FlatPtxLine::Inst {
            inst: KernelInst::MinU32 {
                dst_r: self.tile_end_r,
                lhs_r: if self.min_comm {
                    self.end_r
                } else {
                    self.tile_end_r
                },
                rhs_r: if self.min_comm {
                    self.tile_end_r
                } else {
                    self.end_r
                },
            },
        }))
        // Save m_prev & init j1 -> MaxLoop -> Rescale -> init j2 -> AccLoop -> Latch -> Epilogue
        &&& lines[spc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: self.m_prev_f,
                src_f32: F32Operand::Reg { reg: self.m_f },
            },
        })
        &&& lines[spc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 {
                dst_r: self.max_loop.j_r,
                src_u32: U32Operand::Reg { reg: self.tile_j_r },
            },
        })
        &&& self.max_loop.start_pc as nat == spc + 2 && self.max_loop.end_r == self.tile_end_r
            && self.max_loop.m_f == self.m_f
        &&& self.max_loop.valid_in(lines, mask_kind)
        &&& self.rescale.start_pc as nat == rs_pc && self.rescale.m_prev_f == self.m_prev_f
            && self.rescale.m_f == self.m_f && self.rescale.num_f == self.num_f
            && self.rescale.mass_f == self.mass_f
        &&& self.rescale.valid_in(lines)
        &&& lines[rs_pc as int + 5] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 {
                dst_r: self.acc_loop.j_r,
                src_u32: U32Operand::Reg { reg: self.tile_j_r },
            },
        })
        &&& self.acc_loop.start_pc as nat == acc_pc && self.acc_loop.end_r == self.tile_end_r
            && self.acc_loop.m_f == self.m_f && self.acc_loop.num_f == self.num_f
            && self.acc_loop.mass_f == self.mass_f
        &&& self.acc_loop.valid_in(lines, mask_kind)
        &&& lines[latch_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: self.tile_j_r,
                lhs_r: self.tile_j_r,
                rhs_u32: U32Operand::Imm { val: self.bc },
            },
        })
        &&& lines[latch_pc as int + 1] == (FlatPtxLine::Branch { target_label: self.l_outer_head })
        &&& lines[latch_pc as int + 2] == (FlatPtxLine::Label { id: self.l_outer_exit })
        &&& self.epilogue.start_pc as nat == ep_pc && self.epilogue.num_f == self.num_f
            && self.epilogue.mass_f == self.mass_f && self.epilogue.out_dtype == self.env.out_dtype
        &&& self.epilogue.valid_in(lines)
    }

    pub(super) open spec fn outer_r_preserved(&self, id: u32) -> bool {
        id != self.tile_end_r.id && !self.max_loop.clobbers_r(id) && !self.acc_loop.clobbers_r(id)
    }

    pub(super) open spec fn key_calc_ok(
        &self,
        kc: KeyRowCalc,
        sr: Seq<SymU32>,
        r_len: nat,
    ) -> bool {
        match kc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& kv_head_r.id < r_len && sym_is_kv_head(self.env, sr[kv_head_r.id as int])
                &&& self.outer_r_preserved(kv_head_r.id) && kv_head_r.id != self.tile_j_r.id
                &&& match seq_op {
                    SeqOperand::Imm(v) => self.env.seq_const == Some(v),
                    SeqOperand::Reg(r) => r.id < r_len && sym_is_seq_len(self.env, sr[r.id as int])
                        && self.outer_r_preserved(r.id) && r.id != self.tile_j_r.id,
                }
            },
            KeyRowCalc::Add { .. } => false,
        }
    }
}

fn check_outer_r_preserved(tile_end_r: Reg32, ml: &MaxLoopProg, al: &AccLoopProg, r: Reg32) -> (ok:
    bool)
    ensures
        ok == (r.id != tile_end_r.id && !ml.clobbers_r(r.id) && !al.clobbers_r(r.id)),
{
    r.id != tile_end_r.id && r.id != ml.j_r.id && r_not_clobbered_by_dot(&ml.dot, r) && r.id
        != al.j_r.id && r_not_clobbered_by_dot(&al.dot, r)
}

fn check_outer_rd_preserved(ml: &MaxLoopProg, al: &AccLoopProg, rd: Reg64) -> (ok: bool)
    ensures
        ok == (!ml.clobbers_rd(rd.id) && !al.clobbers_rd(rd.id)),
{
    rd_not_clobbered_by_dot(&ml.dot, rd) && rd_not_clobbered_by_dot(&al.dot, rd) && rd.id
        != al.v_bytes_rd.id && rd.id != al.v_row_rd.id && rd.id != al.v_addr_rd.id
}

fn check_max_f_preserved(ml: &MaxLoopProg, f: RegF32) -> (ok: bool)
    ensures
        ok == !ml.clobbers_f(f.id),
{
    if f.id == ml.m_f.id || !f_not_clobbered_by_dot(&ml.dot, f) {
        return false;
    }
    match ml.selp_dst {
        Some(sf) => f.id != sf.id,
        None => true,
    }
}

fn check_outer_kc_preserved(
    env: &PrologueEnv,
    sr: &Vec<SymU32>,
    tile_j_r: Reg32,
    tile_end_r: Reg32,
    ml: &MaxLoopProg,
    al: &AccLoopProg,
    kc: KeyRowCalc,
) -> (ok: bool)
    ensures
        ok ==> match kc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => {
                &&& (kv_head_r.id as int) < sr@.len() && sym_is_kv_head(
                    *env,
                    sr@[kv_head_r.id as int],
                )
                &&& kv_head_r.id != tile_end_r.id && !ml.clobbers_r(kv_head_r.id) && !al.clobbers_r(
                    kv_head_r.id,
                ) && kv_head_r.id != tile_j_r.id
                &&& match seq_op {
                    SeqOperand::Imm(v) => env.seq_const == Some(v),
                    SeqOperand::Reg(r) => (r.id as int) < sr@.len() && sym_is_seq_len(
                        *env,
                        sr@[r.id as int],
                    ) && r.id != tile_end_r.id && !ml.clobbers_r(r.id) && !al.clobbers_r(r.id)
                        && r.id != tile_j_r.id,
                }
            },
            KeyRowCalc::Add { .. } => false,
        },
{
    match kc {
        KeyRowCalc::Mad { kv_head_r, seq_op } => {
            if (kv_head_r.id as usize) >= sr.len() || !check_sym_is_kv_head(
                env,
                sr[kv_head_r.id as usize],
            ) || !check_outer_r_preserved(tile_end_r, ml, al, kv_head_r) || kv_head_r.id
                == tile_j_r.id {
                return false;
            }
            match seq_op {
                SeqOperand::Imm(v) => env.seq_const == Some(v),
                SeqOperand::Reg(r) => (r.id as usize) < sr.len() && check_sym_is_seq_len(
                    env,
                    sr[r.id as usize],
                ) && check_outer_r_preserved(tile_end_r, ml, al, r) && r.id != tile_j_r.id,
            }
        },
        KeyRowCalc::Add { .. } => false,
    }
}

/// Runtime matcher for `SinglePassProg`.
pub(super) fn match_single_pass(
    env: PrologueEnv,
    lines: &Vec<FlatPtxLine>,
    mask_kind: MaskKind,
    s_max: u32,
    seq_mult: u64,
    r_len: usize,
    rd_len: usize,
    f_len: usize,
    h_len: usize,
    p_len: usize,
) -> (out: Option<SinglePassProg>)
    requires
        0 < s_max <= 65536,
        seq_mult > 0,
    ensures
        out is Some ==> {
            let sp = out->Some_0;
            &&& sp.env == env
            &&& (s_max as int + sp.bc as int - 1) / (sp.bc as int) <= sp.t_max as int
            &&& sp.valid_in(
                lines@,
                mask_kind,
                seq_mult,
                r_len as nat,
                rd_len as nat,
                f_len as nat,
                h_len as nat,
                p_len as nat,
            )
        },
{
    let p_end = find_first_mov_f32(lines)?;
    if p_end > lines.len() || lines.len() - p_end < 8 {
        return None;
    }
    let sr = run_prologue_exec(&env, lines, p_end, r_len, rd_len)?;
    let (m_f, num_f, mass_f) = match (&lines[p_end], &lines[p_end + 1], &lines[p_end + 2]) {
        (
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 {
                    dst_f: mf,
                    src_f32: F32Operand::Bits { bits: 0xc180_0000 },
                },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: nf, src_f32: F32Operand::Bits { bits: 0 } },
            },
            FlatPtxLine::Inst {
                inst: KernelInst::MovF32 { dst_f: df, src_f32: F32Operand::Bits { bits: 0 } },
            },
        ) => (*mf, *nf, *df),
        _ => return None,
    };
    let (init_tj_after_f, opc, tj_hint) = match lines[p_end + 3] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val: 0 } },
        } => (true, p_end + 4, Some(dst_r)),
        _ => (false, p_end + 3, None),
    };
    if opc > lines.len() || lines.len() - opc < 7 {
        return None;
    }
    let l_outer_head = match lines[opc] {
        FlatPtxLine::Label { id } => id,
        _ => return None,
    };
    if l_outer_head == u32::MAX {
        return None;
    }
    let (outer_p, tile_j_r, end_r) = match lines[opc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p,
                op: CmpOp::Lt,
                lhs_r,
                rhs_u32: U32Operand::Reg { reg },
            },
        } => (dst_p, lhs_r, reg),
        _ => return None,
    };
    if let Some(th) = tj_hint {
        if tile_j_r.id != th.id {
            return None;
        }
    } else if (tile_j_r.id as usize) >= r_len || !sym_u32_eq(
        sr.r[tile_j_r.id as usize],
        SymU32::Const(0),
    ) {
        return None;
    }
    if (end_r.id as usize) >= r_len || !check_sym_is_seq_len(&env, sr.r[end_r.id as usize]) {
        return None;
    }
    let l_outer_exit = match lines[opc + 2] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } if pred.id == outer_p.id
            && target_label == l_outer_head + 1 => target_label,
        _ => return None,
    };
    let (tile_end_r, bc) = match lines[opc + 3] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } },
        } if lhs_r.id == tile_j_r.id && (val == 16 || val == 32 || val == 64) => (dst_r, val),
        _ => return None,
    };
    let t_max = (s_max + bc - 1) / bc;
    if t_max == 0 || t_max > 64 {
        return None;
    }
    let (has_min, min_comm, spc) = match lines[opc + 4] {
        FlatPtxLine::Inst { inst: KernelInst::MinU32 { dst_r, lhs_r, rhs_r } } if dst_r.id
            == tile_end_r.id => {
            if lhs_r.id == tile_end_r.id && rhs_r.id == end_r.id {
                (true, false, opc + 5)
            } else if lhs_r.id == end_r.id && rhs_r.id == tile_end_r.id {
                (true, true, opc + 5)
            } else {
                return None;
            }
        },
        _ => {
            if seq_mult % (bc as u64) != 0 {
                return None;
            }
            (false, false, opc + 4)
        },
    };
    if spc > lines.len() || lines.len() - spc < 5 {
        return None;
    }
    let m_prev_f = match lines[spc] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Reg { reg } },
        } if reg.id == m_f.id => dst_f,
        _ => return None,
    };
    let j1_r = match lines[spc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Reg { reg } },
        } if reg.id == tile_j_r.id => dst_r,
        _ => return None,
    };
    let k_ptr_rd = find_sym_rd(&sr.rd, SymU64::KPtr)?;
    let v_ptr_rd = find_sym_rd(&sr.rd, SymU64::VPtr)?;
    let q_row_rd = find_sym_rd(&sr.rd, SymU64::QRowPtr)?;
    let comp_rd = find_sym_rd(&sr.rd, SymU64::CompBytes2)?;
    let out_rd = find_sym_rd(&sr.rd, SymU64::OutElemPtr)?;
    let width_r = find_sym_r(&sr.r, SymU32::Const(128))?;
    let i_r = find_sym_r(&sr.r, SymU32::QueryI)?;
    let kc1 = match_key_row_mad(&env, &sr.r, lines, spc + 5)?;
    let max_loop = match_max_loop(
        lines,
        spc + 2,
        mask_kind,
        kc1,
        k_ptr_rd,
        q_row_rd,
        width_r,
        i_r,
        j1_r,
        tile_end_r,
        m_f,
    )?;
    assert(max_loop.end_pc() <= lines@.len()) by {
        reveal(MaxLoopProg::valid_in);
    }
    let rs_pc = max_loop.end_pc_exec();
    let rescale = match_rescale_prog(lines, rs_pc, m_prev_f, m_f, num_f, mass_f)?;
    if rs_pc > lines.len() || lines.len() - rs_pc < 9 {
        return None;
    }
    let j2_r = match lines[rs_pc + 5] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Reg { reg } },
        } if reg.id == tile_j_r.id => dst_r,
        _ => return None,
    };
    let acc_pc = rs_pc + 6;
    let kc2 = match_key_row_mad(&env, &sr.r, lines, acc_pc + 3)?;
    let acc_loop = match_acc_loop(
        lines,
        acc_pc,
        mask_kind,
        kc2,
        k_ptr_rd,
        v_ptr_rd,
        q_row_rd,
        comp_rd,
        width_r,
        i_r,
        j2_r,
        tile_end_r,
        m_f,
        num_f,
        mass_f,
    )?;
    assert(acc_loop.end_pc() <= lines@.len()) by {
        reveal(AccLoopProg::valid_in);
    }
    let latch_pc = acc_loop.end_pc_exec();
    if latch_pc > lines.len() || lines.len() - latch_pc < 3 {
        return None;
    }
    match lines[latch_pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } },
        } if dst_r.id == tile_j_r.id && lhs_r.id == tile_j_r.id && val == bc => {},
        _ => return None,
    }
    match lines[latch_pc + 1] {
        FlatPtxLine::Branch { target_label } if target_label == l_outer_head => {},
        _ => return None,
    }
    match lines[latch_pc + 2] {
        FlatPtxLine::Label { id } if id == l_outer_exit => {},
        _ => return None,
    }
    let epilogue = match_epilogue(lines, latch_pc + 3, num_f, mass_f, out_rd, env.out_dtype)?;
    // Bounds & disjointness checks
    if (m_f.id as usize) >= f_len || (num_f.id as usize) >= f_len || (mass_f.id as usize) >= f_len
        || (m_prev_f.id as usize) >= f_len || (tile_j_r.id as usize) >= r_len || (
    tile_end_r.id as usize) >= r_len || (outer_p.id as usize) >= p_len || (j1_r.id as usize)
        >= r_len || (j2_r.id as usize) >= r_len || (max_loop.loop_p.id as usize) >= p_len || (
    acc_loop.loop_p.id as usize) >= p_len || (rescale.diff_f.id as usize) >= f_len || (
    rescale.arg_f.id as usize) >= f_len || (rescale.alpha_f.id as usize) >= f_len || (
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
    if tile_j_r.id == end_r.id || tile_j_r.id == tile_end_r.id || tile_end_r.id == end_r.id
        || tile_j_r.id == width_r.id || tile_j_r.id == i_r.id || !check_outer_r_preserved(
        tile_end_r,
        &max_loop,
        &acc_loop,
        tile_j_r,
    ) || !check_outer_r_preserved(tile_end_r, &max_loop, &acc_loop, end_r)
        || !check_outer_r_preserved(tile_end_r, &max_loop, &acc_loop, width_r)
        || !check_outer_r_preserved(tile_end_r, &max_loop, &acc_loop, i_r) || tile_end_r.id
        == j1_r.id || !r_not_clobbered_by_dot(&max_loop.dot, tile_end_r) || tile_end_r.id == j2_r.id
        || !r_not_clobbered_by_dot(&acc_loop.dot, tile_end_r) || !check_outer_rd_preserved(
        &max_loop,
        &acc_loop,
        k_ptr_rd,
    ) || !check_outer_rd_preserved(&max_loop, &acc_loop, q_row_rd) || !check_outer_rd_preserved(
        &max_loop,
        &acc_loop,
        v_ptr_rd,
    ) || !check_outer_rd_preserved(&max_loop, &acc_loop, comp_rd) || !check_outer_rd_preserved(
        &max_loop,
        &acc_loop,
        out_rd,
    ) || m_f.id == num_f.id || m_f.id == mass_f.id || num_f.id == mass_f.id || m_prev_f.id == m_f.id
        || m_prev_f.id == num_f.id || m_prev_f.id == mass_f.id || !check_max_f_preserved(
        &max_loop,
        m_prev_f,
    ) || !check_max_f_preserved(&max_loop, num_f) || !check_max_f_preserved(&max_loop, mass_f) {
        return None;
    }
    if !check_outer_kc_preserved(&env, &sr.r, tile_j_r, tile_end_r, &max_loop, &acc_loop, kc1)
        || !check_outer_kc_preserved(&env, &sr.r, tile_j_r, tile_end_r, &max_loop, &acc_loop, kc2) {
        return None;
    }
    Some(
        SinglePassProg {
            env,
            p_end,
            sym_r: Ghost(sr.r@),
            sym_rd: Ghost(sr.rd@),
            bc,
            t_max,
            init_tj_after_f,
            m_f,
            num_f,
            mass_f,
            tile_j_r,
            end_r,
            l_outer_head,
            l_outer_exit,
            outer_p,
            tile_end_r,
            has_min,
            min_comm,
            m_prev_f,
            max_loop,
            rescale,
            acc_loop,
            epilogue,
        },
    )
}

} // verus!
