//! Symbolic structural matcher and O(1) inductive thread-trace verifier for
//! two-pass shifted-exponential normalized weighted-sum counted-loop kernels.
use super::dot::*;
use super::error::*;
use super::geometry::*;
use super::spec::*;
use super::steps::*;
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum SymU32 {
    Const(u32),
    Cta,
    Tid,
    Head,
    I,
    Group,
    Query,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum SymU64 {
    Param(u32),
    QueryRowBytes,
    CompBytes,
    QRow,
    ORow,
    OAddr,
}

pub(super) open spec fn eval_sym_u32(v: SymU32, g: Geometry, c: ThreadCoords) -> int {
    let head = c.cta_x as int % g.heads as int;
    let i = c.cta_x as int / g.heads as int;
    match v {
        SymU32::Const(n) => n as int,
        SymU32::Cta => c.cta_x as int,
        SymU32::Tid => c.tid_x as int,
        SymU32::Head => head,
        SymU32::I => i,
        SymU32::Group => head / g.per_group as int,
        SymU32::Query => head * g.time as int + i,
    }
}

pub(super) open spec fn eval_sym_u64(
    v: SymU64,
    ms: &MatchedSpec,
    s: &OpSpec,
    ctx: ThreadContext,
    r: Row,
) -> int {
    match v {
        SymU64::Param(b) => ctx.params_u64[b] as int,
        SymU64::QueryRowBytes => r.query() * 256,
        SymU64::CompBytes => r.component() * 2,
        SymU64::QRow => element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
        SymU64::ORow => element::at(s, ctx, ms.o_buf, seq![r.query() * 128]),
        SymU64::OAddr => element::at(s, ctx, ms.o_buf, seq![r.output]),
    }
}

pub(super) open spec fn sym_u64_valid(v: SymU64, n_bufs: nat) -> bool {
    match v {
        SymU64::Param(b) => (b as nat) < n_bufs,
        _ => true,
    }
}

pub(super) open spec fn prologue_step_spec(
    ms: &MatchedSpec,
    n_bufs: nat,
    r_in: Seq<Option<SymU32>>,
    rd_in: Seq<Option<SymU64>>,
    f_in: Seq<Option<u32>>,
    inst: KernelInst,
) -> Option<(Seq<Option<SymU32>>, Seq<Option<SymU64>>, Seq<Option<u32>>)> {
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            if dst_rd.id < rd_in.len() && (param_id as nat) < n_bufs {
                Some((r_in, rd_in.update(dst_rd.id as int, Some(SymU64::Param(param_id))), f_in))
            } else {
                None
            }
        },
        KernelInst::ReadSpecial { dst_r, reg } => {
            if dst_r.id < r_in.len() {
                match reg {
                    SpecialReg::CtaIdX => Some(
                        (r_in.update(dst_r.id as int, Some(SymU32::Cta)), rd_in, f_in),
                    ),
                    SpecialReg::TidX => Some(
                        (r_in.update(dst_r.id as int, Some(SymU32::Tid)), rd_in, f_in),
                    ),
                    _ => None,
                }
            } else {
                None
            }
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            if dst_r.id < r_in.len() && src_r.id < r_in.len() && r_in[src_r.id as int] == Some(
                SymU32::Cta,
            ) && mask as int == ms.geom.heads as int - 1 {
                Some((r_in.update(dst_r.id as int, Some(SymU32::Head)), rd_in, f_in))
            } else {
                None
            }
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            if dst_r.id < r_in.len() && src_r.id < r_in.len() {
                if r_in[src_r.id as int] == Some(SymU32::Cta) && shift == ms.geom.h_bits {
                    Some((r_in.update(dst_r.id as int, Some(SymU32::I)), rd_in, f_in))
                } else if r_in[src_r.id as int] == Some(SymU32::Head) && shift == ms.geom.g_shift {
                    Some((r_in.update(dst_r.id as int, Some(SymU32::Group)), rd_in, f_in))
                } else {
                    None
                }
            } else {
                None
            }
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            if dst_r.id < r_in.len() && a_r.id < r_in.len() && c_r.id < r_in.len()
                && r_in[a_r.id as int] == Some(SymU32::Head) && val == ms.geom.time
                && r_in[c_r.id as int] == Some(SymU32::I) {
                Some((r_in.update(dst_r.id as int, Some(SymU32::Query)), rd_in, f_in))
            } else {
                None
            }
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            if dst_rd.id < rd_in.len() && lhs_r.id < r_in.len() {
                if r_in[lhs_r.id as int] == Some(SymU32::Query) && val == 256 {
                    Some((r_in, rd_in.update(dst_rd.id as int, Some(SymU64::QueryRowBytes)), f_in))
                } else if r_in[lhs_r.id as int] == Some(SymU32::Tid) && val == 2 {
                    Some((r_in, rd_in.update(dst_rd.id as int, Some(SymU64::CompBytes)), f_in))
                } else {
                    None
                }
            } else {
                None
            }
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            if dst_rd.id < rd_in.len() && lhs_rd.id < rd_in.len() && rhs_rd.id < rd_in.len() {
                let lv = rd_in[lhs_rd.id as int];
                let rv = rd_in[rhs_rd.id as int];
                let out = match (lv, rv) {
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
                match out {
                    Some(v) => Some((r_in, rd_in.update(dst_rd.id as int, Some(v)), f_in)),
                    None => None,
                }
            } else {
                None
            }
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            if dst_r.id < r_in.len() {
                Some((r_in.update(dst_r.id as int, Some(SymU32::Const(val))), rd_in, f_in))
            } else {
                None
            }
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            if dst_f.id < f_in.len() && (bits == 0 || bits == 0xc180_0000) {
                Some((r_in, rd_in, f_in.update(dst_f.id as int, Some(bits))))
            } else {
                None
            }
        },
        _ => None,
    }
}

pub(super) open spec fn prologue_exec_spec(
    ms: &MatchedSpec,
    n_bufs: nat,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    end: nat,
) -> Option<(Seq<Option<SymU32>>, Seq<Option<SymU64>>, Seq<Option<u32>>)>
    decreases end,
{
    if end == 0 {
        Some(
            (
                Seq::new(p.reg_r_count as nat, |_i| None),
                Seq::new(p.reg_rd_count as nat, |_i| None),
                Seq::new(p.reg_f_count as nat, |_i| None),
            ),
        )
    } else if end > lines.len() {
        None
    } else {
        match prologue_exec_spec(ms, n_bufs, p, lines, (end - 1) as nat) {
            None => None,
            Some((r_in, rd_in, f_in)) => match lines[(end - 1) as int] {
                FlatPtxLine::Inst { inst } => prologue_step_spec(
                    ms,
                    n_bufs,
                    r_in,
                    rd_in,
                    f_in,
                    inst,
                ),
                _ => None,
            },
        }
    }
}

pub(super) open spec fn between_step_spec(
    r_in: Seq<Option<u32>>,
    f_in: Seq<Option<u32>>,
    inst: KernelInst,
) -> Option<(Seq<Option<u32>>, Seq<Option<u32>>)> {
    match inst {
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            if dst_r.id < r_in.len() {
                Some((r_in.update(dst_r.id as int, Some(val)), f_in))
            } else {
                None
            }
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            if dst_f.id < f_in.len() && bits == 0 {
                Some((r_in, f_in.update(dst_f.id as int, Some(bits))))
            } else {
                None
            }
        },
        _ => None,
    }
}

pub(super) open spec fn between_exec_spec(
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    start: nat,
    len: nat,
    i_r: Reg32,
    group_r: Reg32,
    width_r: Reg32,
    end_r: Reg32,
    max_f: RegF32,
) -> Option<(Seq<Option<u32>>, Seq<Option<u32>>)>
    decreases len,
{
    if len == 0 {
        Some((Seq::new(p.reg_r_count as nat, |_i| None), Seq::new(p.reg_f_count as nat, |_i| None)))
    } else if start + len > lines.len() {
        None
    } else {
        match between_exec_spec(
            p,
            lines,
            start,
            (len - 1) as nat,
            i_r,
            group_r,
            width_r,
            end_r,
            max_f,
        ) {
            None => None,
            Some((r_in, f_in)) => match lines[(start + len - 1) as int] {
                FlatPtxLine::Inst { inst } => {
                    let ok_live = match inst {
                        KernelInst::MovU32 { dst_r, .. } => {
                            dst_r.id != i_r.id && dst_r.id != group_r.id && dst_r.id != width_r.id
                                && dst_r.id != end_r.id
                        },
                        KernelInst::MovF32 { dst_f, .. } => dst_f.id != max_f.id,
                        _ => false,
                    };
                    if ok_live {
                        between_step_spec(r_in, f_in, inst)
                    } else {
                        None
                    }
                },
                _ => None,
            },
        }
    }
}

/// Complete verified structural description of a two-pass normalized kernel.
#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub(super) struct MatchedProgram {
    pub p1_hdr: usize,
    pub p1_lbl: u32,
    pub k_ptr: Reg64,
    pub v_ptr: Reg64,
    pub q_row: Reg64,
    pub o_addr: Reg64,
    pub comp: Reg64,
    pub i_r: Reg32,
    pub group_r: Reg32,
    pub width_r: Reg32,
    pub end_r: Reg32,
    pub j1_r: Reg32,
    pub p1_cond: Pred,
    pub max_f: RegF32,
    pub dot1: DotBlock,
    pub pres1_f: RegF32,
    pub p1_max_comm: bool,
    pub p2_hdr: usize,
    pub p2_lbl: u32,
    pub j2_r: Reg32,
    pub p2_cond: Pred,
    pub num_f: RegF32,
    pub mass_f: RegF32,
    pub dot2: DotBlock,
    pub voff_rd: Reg64,
    pub vrow_rd: Reg64,
    pub vaddr_rd: Reg64,
    pub vrow_comm: bool,
    pub vaddr_comm: bool,
    pub v_f: RegF32,
    pub v_h: Reg16,
    pub pres2_f: RegF32,
    pub cent_f: RegF32,
    pub b2_f: RegF32,
    pub exp_f: RegF32,
    pub w_f: RegF32,
    pub fma_comm: bool,
    pub add_comm: bool,
    pub inv_f: RegF32,
    pub res_f: RegF32,
    pub ep_mul_comm: bool,
    pub st_h: Reg16,
}

impl MatchedProgram {
    pub(super) open spec fn p1_loop(&self) -> CountedLoop {
        CountedLoop {
            header: self.p1_hdr as nat,
            latch: (self.p1_hdr + 24) as nat,
            label: self.p1_lbl,
            iv: self.j1_r,
            limit: self.end_r,
            cond_pred: self.p1_cond,
            step: 1,
        }
    }

    pub(super) open spec fn p2_loop(&self) -> CountedLoop {
        CountedLoop {
            header: self.p2_hdr as nat,
            latch: (self.p2_hdr + 33) as nat,
            label: self.p2_lbl,
            iv: self.j2_r,
            limit: self.end_r,
            cond_pred: self.p2_cond,
            step: 1,
        }
    }

    pub(super) open spec fn total_steps(&self, time: u32) -> nat {
        let p1_steps = 1426nat * (time as nat) + 4nat;
        let between_steps = (self.p2_hdr - (self.p1_hdr + 27)) as nat;
        let p2_steps = 1435nat * (time as nat) + 4nat;
        (self.p1_hdr as nat) + p1_steps + between_steps + p2_steps + 3nat
    }

    pub(super) open spec fn live_r_between(&self, id: u32) -> bool {
        id == self.i_r.id || id == self.group_r.id || id == self.width_r.id || id == self.end_r.id
    }

    pub(super) open spec fn live_rd(&self, id: u32) -> bool {
        id == self.k_ptr.id || id == self.v_ptr.id || id == self.q_row.id || id == self.o_addr.id
            || id == self.comp.id
    }

    pub(super) open spec fn valid_regs(&self, p: &KernelProgram) -> bool {
        &&& self.k_ptr.id < p.reg_rd_count && self.v_ptr.id < p.reg_rd_count
        &&& self.q_row.id < p.reg_rd_count && self.o_addr.id < p.reg_rd_count
        &&& self.comp.id < p.reg_rd_count
        &&& self.i_r.id < p.reg_r_count && self.group_r.id < p.reg_r_count
        &&& self.width_r.id < p.reg_r_count && self.end_r.id < p.reg_r_count
        &&& self.j1_r.id < p.reg_r_count && self.j2_r.id < p.reg_r_count
        &&& self.max_f.id < p.reg_f_count && self.num_f.id < p.reg_f_count
        &&& self.mass_f.id < p.reg_f_count
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_prologue(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        ms: &MatchedSpec,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        let n_bufs = s.domain.buffers@.len();
        &&& self.p1_hdr + 27 <= self.p2_hdr
        &&& self.p2_hdr + 40 <= lines.len()
        &&& match prologue_exec_spec(ms, n_bufs, p, lines, self.p1_hdr as nat) {
            None => false,
            Some((pr, prd, pf)) => {
                &&& self.k_ptr.id < prd.len() && prd[self.k_ptr.id as int] == Some(
                    SymU64::Param(ms.k_buf),
                )
                &&& self.v_ptr.id < prd.len() && prd[self.v_ptr.id as int] == Some(
                    SymU64::Param(ms.v_buf),
                )
                &&& self.q_row.id < prd.len() && prd[self.q_row.id as int] == Some(SymU64::QRow)
                &&& self.o_addr.id < prd.len() && prd[self.o_addr.id as int] == Some(SymU64::OAddr)
                &&& self.comp.id < prd.len() && prd[self.comp.id as int] == Some(SymU64::CompBytes)
                &&& self.i_r.id < pr.len() && pr[self.i_r.id as int] == Some(SymU32::I)
                &&& self.group_r.id < pr.len() && pr[self.group_r.id as int] == Some(SymU32::Group)
                &&& self.width_r.id < pr.len() && pr[self.width_r.id as int] == Some(
                    SymU32::Const(128),
                )
                &&& self.end_r.id < pr.len() && pr[self.end_r.id as int] == Some(
                    SymU32::Const(ms.geom.time),
                )
                &&& self.j1_r.id < pr.len() && pr[self.j1_r.id as int] == Some(SymU32::Const(0))
                &&& self.max_f.id < pf.len() && pf[self.max_f.id as int] == Some(0xc180_0000u32)
            },
        }
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_pass1(
        &self,
        p: &KernelProgram,
        time: u32,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        let p1 = self.p1_hdr as int;
        &&& self.p1_hdr + 27 <= lines.len()
        &&& self.p1_cond.id < p.reg_p_count
        &&& self.pres1_f.id < p.reg_f_count
        &&& !self.live_r_between(self.j1_r.id)
        &&& loop_layout(lines, self.p1_loop())
        &&& self.dot1.start_pc == self.p1_hdr + 3
        &&& self.dot1.valid(
            lines,
            p,
            time,
            self.group_r,
            self.j1_r,
            self.i_r,
            self.width_r,
            self.k_ptr,
            self.q_row,
        )
        &&& !self.dot1.writes_r(self.end_r.id)
        &&& !self.dot1.writes_rd(self.v_ptr.id) && !self.dot1.writes_rd(self.o_addr.id)
            && !self.dot1.writes_rd(self.comp.id)
        &&& !self.dot1.writes_f(self.max_f.id)
        &&& self.pres1_f.id != self.max_f.id
        &&& lines[p1 + 22] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: self.pres1_f,
                a_f32: F32Operand::Reg { reg: self.max_f },
                b_f: self.dot1.score_f,
                pred: self.dot1.mask_p,
            },
        })
        &&& lines[p1 + 23] == (FlatPtxLine::Inst {
            inst: KernelInst::MaxF32 {
                dst_f: self.max_f,
                lhs_f: if self.p1_max_comm {
                    self.pres1_f
                } else {
                    self.max_f
                },
                rhs_f: if self.p1_max_comm {
                    self.max_f
                } else {
                    self.pres1_f
                },
            },
        })
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_between(
        &self,
        p: &KernelProgram,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        &&& self.p1_hdr + 27 <= self.p2_hdr
        &&& self.p2_hdr <= lines.len()
        &&& match between_exec_spec(
            p,
            lines,
            (self.p1_hdr + 27) as nat,
            (self.p2_hdr - (self.p1_hdr + 27)) as nat,
            self.i_r,
            self.group_r,
            self.width_r,
            self.end_r,
            self.max_f,
        ) {
            None => false,
            Some((br, bf)) => {
                &&& self.j2_r.id < br.len() && br[self.j2_r.id as int] == Some(0u32)
                &&& self.num_f.id < bf.len() && bf[self.num_f.id as int] == Some(0u32)
                &&& self.mass_f.id < bf.len() && bf[self.mass_f.id as int] == Some(0u32)
            },
        }
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_pass2(
        &self,
        p: &KernelProgram,
        time: u32,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        let p2 = self.p2_hdr as int;
        &&& self.p2_hdr + 36 <= lines.len()
        &&& self.p2_cond.id < p.reg_p_count
        &&& self.voff_rd.id < p.reg_rd_count && self.vrow_rd.id < p.reg_rd_count && self.vaddr_rd.id
            < p.reg_rd_count
        &&& self.v_f.id < p.reg_f_count && self.v_h.id < p.reg_h_count
        &&& self.pres2_f.id < p.reg_f_count && self.cent_f.id < p.reg_f_count
        &&& self.b2_f.id < p.reg_f_count && self.exp_f.id < p.reg_f_count && self.w_f.id
            < p.reg_f_count
        &&& !self.live_r_between(self.j2_r.id)
        &&& self.num_f.id != self.mass_f.id && self.num_f.id != self.max_f.id && self.mass_f.id
            != self.max_f.id
        &&& loop_layout(lines, self.p2_loop())
        &&& self.dot2.start_pc == self.p2_hdr + 3
        &&& self.dot2.valid(
            lines,
            p,
            time,
            self.group_r,
            self.j2_r,
            self.i_r,
            self.width_r,
            self.k_ptr,
            self.q_row,
        )
        &&& !self.dot2.writes_r(self.end_r.id)
        &&& !self.dot2.writes_rd(self.v_ptr.id) && !self.dot2.writes_rd(self.o_addr.id)
            && !self.dot2.writes_rd(self.comp.id)
        &&& !self.dot2.writes_f(self.max_f.id) && !self.dot2.writes_f(self.num_f.id)
            && !self.dot2.writes_f(self.mass_f.id)
        &&& !self.live_rd(self.voff_rd.id) && !self.live_rd(self.vrow_rd.id) && !self.live_rd(
            self.vaddr_rd.id,
        )
        &&& self.v_f.id != self.max_f.id && self.v_f.id != self.num_f.id && self.v_f.id
            != self.mass_f.id
        &&& self.v_f.id != self.dot2.score_f.id
        &&& self.pres2_f.id != self.max_f.id && self.pres2_f.id != self.num_f.id && self.pres2_f.id
            != self.mass_f.id && self.pres2_f.id != self.v_f.id
        &&& self.cent_f.id != self.max_f.id && self.cent_f.id != self.num_f.id && self.cent_f.id
            != self.mass_f.id && self.cent_f.id != self.v_f.id
        &&& self.b2_f.id != self.max_f.id && self.b2_f.id != self.num_f.id && self.b2_f.id
            != self.mass_f.id && self.b2_f.id != self.v_f.id
        &&& self.exp_f.id != self.max_f.id && self.exp_f.id != self.num_f.id && self.exp_f.id
            != self.mass_f.id && self.exp_f.id != self.v_f.id
        &&& self.w_f.id != self.max_f.id && self.w_f.id != self.num_f.id && self.w_f.id
            != self.mass_f.id && self.w_f.id != self.v_f.id
        &&& lines[p2 + 22] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.voff_rd,
                lhs_r: self.dot2.key_r,
                rhs_u32: U32Operand::Imm { val: 256 },
            },
        })
        &&& lines[p2 + 23] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.vrow_rd,
                lhs_rd: if self.vrow_comm {
                    self.voff_rd
                } else {
                    self.v_ptr
                },
                rhs_rd: if self.vrow_comm {
                    self.v_ptr
                } else {
                    self.voff_rd
                },
            },
        })
        &&& lines[p2 + 24] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.vaddr_rd,
                lhs_rd: if self.vaddr_comm {
                    self.comp
                } else {
                    self.vrow_rd
                },
                rhs_rd: if self.vaddr_comm {
                    self.vrow_rd
                } else {
                    self.comp
                },
            },
        })
        &&& lines[p2 + 25] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.v_f,
                tmp_h: self.v_h,
                addr_rd: self.vaddr_rd,
            },
        })
        &&& lines[p2 + 26] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: self.pres2_f,
                a_f32: F32Operand::Reg { reg: self.max_f },
                b_f: self.dot2.score_f,
                pred: self.dot2.mask_p,
            },
        })
        &&& lines[p2 + 27] == (FlatPtxLine::Inst {
            inst: KernelInst::SubRnF32 {
                dst_f: self.cent_f,
                lhs_f: self.pres2_f,
                rhs_f: self.max_f,
            },
        })
        &&& lines[p2 + 28] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.b2_f,
                lhs_f: self.cent_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvLog { n: 2 },
                    bits: 0x3fb8_aa3b,
                },
            },
        })
        &&& lines[p2 + 29] == (FlatPtxLine::Inst {
            inst: KernelInst::Ex2ApproxF32 { dst_f: self.exp_f, src_f: self.b2_f, ftz: true },
        })
        &&& lines[p2 + 30] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: self.w_f,
                a_f32: F32Operand::Bits { bits: 0 },
                b_f: self.exp_f,
                pred: self.dot2.mask_p,
            },
        })
        &&& lines[p2 + 31] == (FlatPtxLine::Inst {
            inst: KernelInst::FmaRnF32 {
                dst_f: self.num_f,
                a_f: if self.fma_comm {
                    self.v_f
                } else {
                    self.w_f
                },
                b_f: if self.fma_comm {
                    self.w_f
                } else {
                    self.v_f
                },
                c_f: self.num_f,
            },
        })
        &&& lines[p2 + 32] == (FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 {
                dst_f: self.mass_f,
                lhs_f: if self.add_comm {
                    self.w_f
                } else {
                    self.mass_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.add_comm {
                        self.mass_f
                    } else {
                        self.w_f
                    },
                },
            },
        })
    }

    #[verifier::opaque]
    pub(super) open spec fn valid_epilogue(
        &self,
        p: &KernelProgram,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        let p2 = self.p2_hdr as int;
        &&& self.p2_hdr + 40 <= lines.len()
        &&& self.inv_f.id < p.reg_f_count && self.res_f.id < p.reg_f_count
        &&& self.st_h.id < p.reg_h_count
        &&& self.inv_f.id != self.num_f.id
        &&& lines[p2 + 36] == (FlatPtxLine::Inst {
            inst: KernelInst::RcpApproxFtzF32 { dst_f: self.inv_f, src_f: self.mass_f },
        })
        &&& lines[p2 + 37] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.res_f,
                lhs_f: if self.ep_mul_comm {
                    self.inv_f
                } else {
                    self.num_f
                },
                rhs_f32: F32Operand::Reg {
                    reg: if self.ep_mul_comm {
                        self.num_f
                    } else {
                        self.inv_f
                    },
                },
            },
        })
        &&& lines[p2 + 38] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 {
                addr_rd: self.o_addr,
                tmp_h: self.st_h,
                val_f: self.res_f,
            },
        })
        &&& lines[p2 + 39] is Ret
    }

    pub(super) open spec fn valid(
        &self,
        s: &OpSpec,
        p: &KernelProgram,
        ms: &MatchedSpec,
        lines: Seq<FlatPtxLine>,
    ) -> bool {
        &&& self.p1_hdr + 27 <= self.p2_hdr
        &&& self.p2_hdr + 40 <= lines.len()
        &&& self.valid_regs(p)
        &&& self.valid_prologue(s, p, ms, lines)
        &&& self.valid_pass1(p, ms.geom.time, lines)
        &&& self.valid_between(p, lines)
        &&& self.valid_pass2(p, ms.geom.time, lines)
        &&& self.valid_epilogue(p, lines)
    }
}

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
pub(super) fn match_program(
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

/// Representation of the prologue symbolic state in a concrete `ThreadState`.
spec fn prologue_models(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    ctx: ThreadContext,
    t: nat,
    st: ThreadState,
    v: IdealValues,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
) -> bool {
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    &&& st.r.len() == pr.len()
    &&& st.rd.len() == prd.len()
    &&& st.f.len() == pf.len()
    &&& v.words == Map::<int, Cut>::empty()
    &&& forall|i: int|
        0 <= i < pr.len() ==> match #[trigger] pr[i] {
            None => true,
            Some(sym) => st.r[i] == Some(eval_sym_u32(sym, ms.geom, c)),
        }
    &&& forall|i: int|
        0 <= i < prd.len() ==> match #[trigger] prd[i] {
            None => true,
            Some(sym) => sym_u64_valid(sym, s.domain.buffers@.len()) && st.rd[i] == Some(
                eval_sym_u64(sym, ms, s, ctx, r),
            ),
        }
    &&& forall|i: int|
        0 <= i < pf.len() ==> match #[trigger] pf[i] {
            None => true,
            Some(bits) => Storage::F32.finite(bits as int) && st.f[i] == Some(bits as int)
                && ideal_reg(st, v, RegF32 { id: i as u32 }) == Some(
                Cut::point(Storage::F32.decode(bits as int)),
            ),
        }
}

/// Isolated geometry & address facts for one prologue step.
proof fn lemma_prologue_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
    ensures
        ({
            let c = thread_coords(l, t);
            let r = ms.geom.row_at(l, t);
            let q_base = ctx.params_u64[ms.q_buf] as int;
            let o_base = ctx.params_u64[ms.o_buf] as int;
            let q_row_addr = element::at(s, ctx, ms.q_buf, seq![r.query() * 128]);
            let o_row_addr = element::at(s, ctx, ms.o_buf, seq![r.query() * 128]);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& c.cta_x as int == r.i() * (ms.geom.heads as int) + r.head()
            &&& r.head() == c.cta_x as int % ms.geom.heads as int
            &&& r.i() == c.cta_x as int / ms.geom.heads as int
            &&& 0 <= r.head() < ms.geom.heads as int
            &&& 0 <= r.i() < ms.geom.time as int
            &&& 0 <= r.group() < ms.geom.groups as int
            &&& 0 <= r.component() < 128
            &&& r.component() == c.tid_x as int
            &&& r.group() == r.head() / (ms.geom.per_group as int)
            &&& r.query() == r.head() * (ms.geom.time as int) + r.i()
            &&& 0 <= r.query() < 0x1_0000_0000
            &&& r.output == r.query() * 128 + r.component()
            &&& spec_and_b32(c.cta_x as int, (ms.geom.heads - 1) as u32) == r.head()
            &&& spec_shr_u32(c.cta_x as int, ms.geom.h_bits) == r.i()
            &&& spec_shr_u32(r.head(), ms.geom.g_shift) == r.group()
            &&& ms.geom.h_bits < 31 && ms.geom.g_shift < 31
            &&& 0 <= q_base && q_base + r.query() * 256 == q_row_addr && q_row_addr
                < 18446744073709551616
            &&& 0 <= o_base && o_base + r.query() * 256 == o_row_addr && o_row_addr
                < 18446744073709551616
            &&& o_row_addr + r.component() * 2 == o_addr && o_addr < 18446744073709551616
            &&& (forall|b: u32|
                (b as nat) < s.domain.buffers@.len() ==> ctx.params_u64.dom().contains(b))
        }),
{
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    lemma_thread_row(ms.geom, l, t);
    assert(r.head() == c.cta_x as int % ms.geom.heads as int);
    assert(r.i() == c.cta_x as int / ms.geom.heads as int);
    lemma_fundamental_div_mod(c.cta_x as int, ms.geom.heads as int);
    lemma_mul_is_commutative(ms.geom.heads as int, r.i());
    assert(c.cta_x as int == r.i() * (ms.geom.heads as int) + r.head());
    lemma_and_b32_pow2_mask(c.cta_x as int, ms.geom.h_bits);
    assert(((vstd::arithmetic::power2::pow2(ms.geom.h_bits as nat) - 1) as u32) == ((ms.geom.heads
        - 1) as u32));
    assert(spec_and_b32(c.cta_x as int, (ms.geom.heads - 1) as u32) == r.head());
    lemma_shr_u32_pow2(c.cta_x as int, ms.geom.h_bits);
    assert(spec_shr_u32(c.cta_x as int, ms.geom.h_bits) == r.i());
    lemma_shr_u32_pow2(r.head(), ms.geom.g_shift);
    assert(spec_shr_u32(r.head(), ms.geom.g_shift) == r.group());
    lemma_domains(r, 0, 0);
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.q_buf as int, r.query() * 128);
    lemma_vector_index(s, inp, ms.o_buf as int, r.query() * 128);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.q_buf,
        seq![r.query() * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.query() * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(r.output == r.query() * 128 + r.component());
    assert(ctx.params_u64[ms.q_buf] as int + r.query() * 256 == element::at(
        s,
        ctx,
        ms.q_buf,
        seq![r.query() * 128],
    ));
    assert(ctx.params_u64[ms.o_buf] as int + r.query() * 256 == element::at(
        s,
        ctx,
        ms.o_buf,
        seq![r.query() * 128],
    ));
    assert(element::at(s, ctx, ms.o_buf, seq![r.query() * 128]) + r.component() * 2 == element::at(
        s,
        ctx,
        ms.o_buf,
        seq![r.output],
    ));
    assert forall|b: u32|
        (b as nat) < s.domain.buffers@.len() implies ctx.params_u64.dom().contains(b) by {
        assert(b < l.params@.len());
    }
}

proof fn lemma_prologue_step_r(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        inst is ReadSpecial || inst is AndB32 || inst is ShrU32 || inst is MadLoU32
            || inst is MovU32,
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
    let c = thread_coords(l, t);
    let r = ms.geom.row_at(l, t);
    match inst {
        KernelInst::ReadSpecial { dst_r, reg } => {
            let val = match reg {
                SpecialReg::CtaIdX => c.cta_x as int,
                SpecialReg::TidX => c.tid_x as int,
                _ => 0,
            };
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, val), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::AndB32 { dst_r, src_r, mask } => {
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, r.head()), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::ShrU32 { dst_r, src_r, shift } => {
            let res = if pr[src_r.id as int] == Some(SymU32::Cta) {
                r.i()
            } else {
                r.group()
            };
            let post = spec_with_pc(spec_set_r(pre, dst_r.id, res), pc + 1);
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val }, c_r } => {
            assert(pre.r[a_r.id as int] == Some(r.head()));
            assert(pre.r[c_r.id as int] == Some(r.i()));
            lemma_step_mad_lo_u32(
                lines,
                ctx,
                init,
                pc,
                pre,
                v,
                Seq::empty(),
                dst_r,
                a_r,
                val,
                c_r,
                r.head(),
                r.i(),
            );
        },
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            lemma_step_mov_u32(lines, ctx, init, pc, pre, v, Seq::empty(), dst_r, val);
        },
        _ => {},
    }
}

proof fn lemma_prologue_step_rd_f(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        inst is LoadParamU64 || inst is MulWideU32 || inst is AddU64 || inst is MovF32,
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
    let r = ms.geom.row_at(l, t);
    match inst {
        KernelInst::LoadParamU64 { dst_rd, param_id } => {
            let post = spec_with_pc(
                spec_set_rd(pre, dst_rd.id, ctx.params_u64[param_id] as int),
                pc + 1,
            );
            assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
                reveal(spec_step);
            }
            assert(spec_step_mem_event(lines, ctx, pre, pc) == None) by {
                reveal(spec_step_mem_event);
            }
            assert(ideal_step(lines, ctx, pre, v) == Some(v)) by {
                reveal(ideal_step);
            }
            lemma_silent_inst_step(lines, ctx, init, pc, pre, v, Seq::empty(), post);
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } } => {
            let lv = if pr[lhs_r.id as int] == Some(SymU32::Query) {
                r.query()
            } else {
                r.component()
            };
            lemma_step_mul_wide(lines, ctx, init, pc, pre, v, Seq::empty(), dst_rd, lhs_r, val, lv);
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            let lv = eval_sym_u64(prd[lhs_rd.id as int]->Some_0, ms, s, ctx, r);
            let rv = eval_sym_u64(prd[rhs_rd.id as int]->Some_0, ms, s, ctx, r);
            lemma_step_add_u64(
                lines,
                ctx,
                init,
                pc,
                pre,
                v,
                Seq::empty(),
                dst_rd,
                lhs_rd,
                rhs_rd,
                lv,
                rv,
            );
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            assert(lv + rv == eval_sym_u64(prd2[dst_rd.id as int]->Some_0, ms, s, ctx, r));
            assert(post.rd[dst_rd.id as int] == Some(
                eval_sym_u64(prd2[dst_rd.id as int]->Some_0, ms, s, ctx, r),
            ));
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            assert(Storage::F32.finite(bits as int)) by {
                reveal(vstd::arithmetic::power::pow);
                assert(Storage::F32.finite(0) && Storage::F32.finite(0xc180_0000)) by (compute);
            }
            lemma_step_mov_f32_bits(lines, ctx, init, pc, pre, v, Seq::empty(), dst_f, bits);
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1)->Some_0;
            assert forall|i: int| 0 <= i < pf2.len() implies match #[trigger] pf2[i] {
                None => true,
                Some(b) => Storage::F32.finite(b as int) && post.f[i] == Some(b as int)
                    && ideal_reg(post, u, RegF32 { id: i as u32 }) == Some(
                    Cut::point(Storage::F32.decode(b as int)),
                ),
            } by {
                if i != dst_f.id as int {
                    assert(pf[i] == pf2[i]);
                    assert((i as u32) != dst_f.id);
                    assert(u.regs.get(i as u32) == v.regs.get(i as u32));
                }
            }
        },
        _ => {},
    }
}

proof fn lemma_prologue_step(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    lines: Seq<FlatPtxLine>,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    pc: nat,
    pre: ThreadState,
    v: IdealValues,
    t: nat,
    pr: Seq<Option<SymU32>>,
    prd: Seq<Option<SymU64>>,
    pf: Seq<Option<u32>>,
    inst: KernelInst,
    pr2: Seq<Option<SymU32>>,
    prd2: Seq<Option<SymU64>>,
    pf2: Seq<Option<u32>>,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst }),
        prologue_step_spec(ms, s.domain.buffers@.len(), pr, prd, pf, inst) == Some(
            (pr2, prd2, pf2),
        ),
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.mem == mem,
        pf.len() <= u32::MAX,
        next_prefix(lines, ctx, init, pc, pre),
        ideal_after(lines, ctx, init, pc) == Some(v),
        spec_collect_trace_events(lines, ctx, init, pc) == Seq::<MemoryEvent>::empty(),
        prologue_models(s, l, ms, ctx, t, pre, v, pr, prd, pf),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, pc + 1);
            let u = ideal_after(lines, ctx, init, pc + 1);
            &&& next_prefix(lines, ctx, init, pc + 1, post)
            &&& post.pc == pc + 1
            &&& post.mem == mem
            &&& post.h.len() == pre.h.len() && post.p.len() == pre.p.len()
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, pc + 1) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr2, prd2, pf2)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    match inst {
        KernelInst::ReadSpecial { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::MovU32 { .. } => {
            lemma_prologue_step_r(
                s,
                l,
                ms,
                lines,
                inp,
                ctx,
                mem,
                init,
                pc,
                pre,
                v,
                t,
                pr,
                prd,
                pf,
                inst,
                pr2,
                prd2,
                pf2,
            );
        },
        _ => {
            lemma_prologue_step_rd_f(
                s,
                l,
                ms,
                lines,
                inp,
                ctx,
                mem,
                init,
                pc,
                pre,
                v,
                t,
                pr,
                prd,
                pf,
                inst,
                pr2,
                prd2,
                pf2,
            );
        },
    }
}

proof fn lemma_prologue(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    end: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        prologue_exec_spec(ms, s.domain.buffers@.len(), p, kernel_lines(p), end) is Some,
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let post = spec_trace_state_after(lines, ctx, init, end);
            let u = ideal_after(lines, ctx, init, end);
            let (pr, prd, pf) = prologue_exec_spec(
                ms,
                s.domain.buffers@.len(),
                p,
                lines,
                end,
            )->Some_0;
            &&& next_prefix(lines, ctx, init, end, post)
            &&& post.pc == end
            &&& post.mem == mem
            &&& post.r.len() == p.reg_r_count && post.rd.len() == p.reg_rd_count
            &&& post.f.len() == p.reg_f_count && post.h.len() == p.reg_h_count && post.p.len()
                == p.reg_p_count
            &&& spec_state_well_formed(post)
            &&& u is Some
            &&& spec_collect_trace_events(lines, ctx, init, end) == Seq::<MemoryEvent>::empty()
            &&& prologue_models(s, l, ms, ctx, t, post, u->Some_0, pr, prd, pf)
        }),
    decreases end,
{
    hide(cells::binding);
    hide(next_prefix);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    if end == 0 {
        reveal(next_prefix);
        assert(spec_mem_well_formed(mem)) by {
            reveal(cells::binding);
        }
        lemma_initial_state_well_formed(p, mem);
    } else {
        let prev = (end - 1) as nat;
        lemma_prologue(s, l, ms, p, inp, ctx, mem, t, prev);
        let pre = spec_trace_state_after(lines, ctx, init, prev);
        let v = ideal_after(lines, ctx, init, prev)->Some_0;
        let (pr, prd, pf) = prologue_exec_spec(ms, s.domain.buffers@.len(), p, lines, prev)->Some_0;
        let (pr2, prd2, pf2) = prologue_exec_spec(
            ms,
            s.domain.buffers@.len(),
            p,
            lines,
            end,
        )->Some_0;
        let inst = lines[prev as int]->Inst_inst;
        lemma_prologue_step(
            s,
            l,
            ms,
            lines,
            inp,
            ctx,
            mem,
            init,
            prev,
            pre,
            v,
            t,
            pr,
            prd,
            pf,
            inst,
            pr2,
            prd2,
            pf2,
        );
    }
}

/// Canonical per-row `Shift` and `Samples` driven by `canonical_score` and input `V`.
pub(super) open spec fn row_dots(s: &OpSpec, inp: &InputState, ms: &MatchedSpec, r: Row) -> Seq<
    real,
> {
    let e = score::environment(s, inp, r);
    Seq::new(ms.geom.time as nat, |j: int| ms.inputs().dot(e, r, j).x)
}

pub(super) open spec fn row_scores(
    inp: &InputState,
    ms: &MatchedSpec,
    arch: TargetArch,
    r: Row,
) -> Seq<int> {
    Seq::new(ms.geom.time as nat, |j: int| canonical_score(inp, ms, arch, r, j))
}

pub(super) open spec fn row_active(ms: &MatchedSpec, r: Row) -> Seq<bool> {
    Seq::new(ms.geom.time as nat, |j: int| j <= r.i())
}

pub(super) open spec fn row_v_words(inp: &InputState, ms: &MatchedSpec, r: Row) -> Seq<int> {
    Seq::new(
        ms.geom.time as nat,
        |j: int| old_bits(inp, ms.v_buf as int, seq![r.position(j)]) * 65536,
    )
}

proof fn lemma_row_samples_eq(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        input_valid(s, inp),
        t < grid_threads(l),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            &&& make_samples(dots, active, vw) == ms.inputs().samples(e, r)
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> #[trigger] scale::scaled(dots[j], scores[j])
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> Storage::F32.finite(#[trigger] vw[j]) && abs(
                    Storage::F32.decode(vw[j]),
                ) <= 1real
            &&& active[0]
        }),
{
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    lemma_vector_shape(s, inp, ms.v_buf as int);
    assert forall|j: int| 0 <= j < ms.geom.time implies #[trigger] scale::scaled(
        dots[j],
        scores[j],
    ) by {
        lemma_canonical_score(s, l, ms, inp, t, j);
    }
    assert forall|j: int| 0 <= j < ms.geom.time implies Storage::F32.finite(#[trigger] vw[j])
        && abs(Storage::F32.decode(vw[j])) <= 1real by {
        lemma_domains(r, j, 0);
        let pos = r.position(j);
        lemma_vector_index(s, inp, ms.v_buf as int, pos);
        lemma_vector_range(s, inp, ms.v_buf as int, pos);
        lemma_widen_value(old_bits(inp, ms.v_buf as int, seq![pos]));
    }
    let xs1 = make_samples(dots, active, vw);
    let xs2 = ms.inputs().samples(e, r);
    assert(xs1.scores =~= xs2.scores) by {
        reveal(Cut::div);
    }
    assert(xs1.active =~= xs2.active);
    assert(xs1.values =~= xs2.values) by {
        assert forall|j: int| 0 <= j < ms.geom.time implies xs1.values[j] == xs2.values[j] by {
            lemma_domains(r, j, 0);
            lemma_vector_index(s, inp, ms.v_buf as int, r.position(j));
            lemma_widen_value(old_bits(inp, ms.v_buf as int, seq![r.position(j)]));
        }
    }
}

proof fn lemma_max_f32_comm(arch: TargetArch, a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == max_f32(arch, b, a),
{
    let y1 = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(arch, a, b);
    let y2 = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(arch, b, a);
    if y1 != y2 {
        let sb = Storage::F32.sign_bit();
        verimath_check::model_proofs::rounding::lemma_layout(y1);
        verimath_check::model_proofs::rounding::lemma_layout(y2);
        verimath_check::model_proofs::rounding::lemma_significand(y1);
        verimath_check::model_proofs::rounding::lemma_significand(y2);
        verimath_check::model_proofs::rounding::lemma_zero(false);
        verimath_check::model_proofs::rounding::lemma_zero(true);
        if (y1 >= sb) == (y2 >= sb) {
            if y1 < y2 {
                verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(y1, y2);
            } else {
                verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(y2, y1);
            }
        } else {
            if y1 < sb {
                assert(Storage::F32.decode(y1) == 0real && Storage::F32.decode(y2) == 0real);
                if y1 > 0 {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(0, y1);
                }
                if y2 > sb {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(sb, y2);
                }
                assert(y1 == 0 && y2 == sb);
            } else {
                assert(Storage::F32.decode(y1) == 0real && Storage::F32.decode(y2) == 0real);
                if y2 > 0 {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(0, y2);
                }
                if y1 > sb {
                    verimath_check::model_proofs::rounding::lemma_f32_magnitude_order(sb, y1);
                }
                assert(y2 == 0 && y1 == sb);
            }
        }
        assert(y1 == y2);
    }
}

/// Isolated Pass 1 shift facts for iteration `k`.
proof fn lemma_pass1_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let prev_m = sh.prefix(k as nat);
            let next_m = sh.prefix((k + 1) as nat);
            let pres_w = sh.present(k, prev_m);
            &&& sh.finite()
            &&& Storage::F32.finite(prev_m)
            &&& Storage::F32.finite(pres_w)
            &&& scale::scaled(dots[k], scores[k])
            &&& max_f32(l.target_arch, prev_m, pres_w) == ScalarResult::Finite(set![next_m])
        }),
{
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    crate::model_proofs::hardware_envelope::shift::lemma_prefix(sh, k as nat);
    crate::model_proofs::hardware_envelope::shift::lemma_prefix(sh, (k + 1) as nat);
}

/// One trip (`k -> k + 1`, 1426 steps) of Pass 1.
proof fn lemma_pass1_trip(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal_in: Cut,
) -> (m_ideal_next: Cut)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        spec_state_well_formed(cur),
        cur.pc == mp.p1_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& cur.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& cur.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& cur.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& cur.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& cur.r[mp.i_r.id as int] == Some(r.i())
            &&& cur.r[mp.group_r.id as int] == Some(r.group())
            &&& cur.r[mp.width_r.id as int] == Some(128)
            &&& cur.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& cur.r[mp.j1_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.prefix(k as nat))
            &&& m_ideal_in.wf()
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal_in)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let end = spec_trace_state_after(lines, ctx, init, k_step + 1426);
            let u = ideal_after(lines, ctx, init, k_step + 1426);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1426);
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& next_prefix(lines, ctx, init, k_step + 1426, end)
            &&& end.pc == mp.p1_hdr
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& end.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& end.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& end.r[mp.i_r.id as int] == Some(r.i())
            &&& end.r[mp.group_r.id as int] == Some(r.group())
            &&& end.r[mp.width_r.id as int] == Some(128)
            &&& end.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& end.r[mp.j1_r.id as int] == Some(k + 1)
            &&& end.f[mp.max_f.id as int] == Some(sh.prefix((k + 1) as nat))
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& m_ideal_next.wf()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal_next)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    reveal(MatchedProgram::valid_pass1);
    lemma_pass1_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let cl = mp.p1_loop();
    let time = ms.geom.time as int;
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);

    // Header (3 steps)
    lemma_header_enter(lines, ctx, cl, init, k_step, cur, v, events, k, time);
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    // Dot (1419 steps -> k_step + 1422)
    lemma_dot_block(
        s,
        l,
        ms,
        p,
        &mp.dot1,
        inp,
        ctx,
        mem,
        init,
        k_step + 3,
        s1,
        v,
        events,
        t,
        k,
        mp.group_r,
        mp.j1_r,
        mp.i_r,
        mp.width_r,
        mp.k_ptr,
        mp.q_row,
    );
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 1422);
    let v2 = ideal_after(lines, ctx, init, k_step + 1422)->Some_0;
    let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1422);

    // SelpF32 pres1_f = selp(max_f, score_f, mask_p)
    let sc_ideal = scale::ideal(dots[k]);
    let prev_m = sh.prefix(k as nat);
    let pres_w = sh.present(k, prev_m);
    let pres_ideal = if k > r.i() {
        m_ideal_in
    } else {
        sc_ideal
    };
    lemma_step_selp_reg(
        lines,
        ctx,
        init,
        k_step + 1422,
        s2,
        v2,
        ev2,
        mp.pres1_f,
        mp.max_f,
        mp.dot1.score_f,
        mp.dot1.mask_p,
        k > r.i(),
        prev_m,
        scores[k],
        m_ideal_in,
        sc_ideal,
    );
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 1423);
    let v3 = ideal_after(lines, ctx, init, k_step + 1423)->Some_0;

    // MaxF32 max_f = max(max_f, pres1_f)
    let max_inst = lines[mp.p1_hdr as int + 23]->Inst_inst;
    let next_m = sh.prefix((k + 1) as nat);
    let res_m = max_f32(l.target_arch, prev_m, pres_w);
    assert(res_m.allows(next_m));
    assert(spec_scalar_result(max_inst, l.target_arch, s3) == Ok(res_m)) by {
        reveal(spec_scalar_result);
        if mp.p1_max_comm {
            lemma_max_f32_comm(l.target_arch, pres_w, prev_m);
        }
    }
    let next_m_ideal = if !mp.p1_max_comm {
        if m_ideal_in.le(pres_ideal) {
            pres_ideal
        } else {
            m_ideal_in
        }
    } else {
        if pres_ideal.le(m_ideal_in) {
            m_ideal_in
        } else {
            pres_ideal
        }
    };
    assert(next_m_ideal.wf());
    assert(ideal_transfer(max_inst, s3, v3) == Some(
        write_ideal_reg(v3, mp.max_f, Some(next_m_ideal)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1423,
        s3,
        v3,
        ev2,
        max_inst,
        mp.max_f,
        res_m,
        next_m_ideal,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 1424);
    let v4 = ideal_after(lines, ctx, init, k_step + 1424)->Some_0;

    // Latch (2 steps -> k_step + 1426)
    lemma_latch_back(lines, ctx, cl, init, k_step + 1424, s4, v4, ev2, k, time);
    next_m_ideal
}

/// Pass 1 induction (`k = 0..=time`): maintains `max_f == sh.prefix(k)` and `m_ideal.wf()`.
proof fn lemma_pass1_induct(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal_in: Cut,
) -> (m_ideal_out: Cut)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k <= ms.geom.time,
        spec_state_well_formed(cur),
        cur.pc == mp.p1_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& cur.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& cur.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& cur.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& cur.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& cur.r[mp.i_r.id as int] == Some(r.i())
            &&& cur.r[mp.group_r.id as int] == Some(r.group())
            &&& cur.r[mp.width_r.id as int] == Some(128)
            &&& cur.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& cur.r[mp.j1_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.prefix(k as nat))
            &&& m_ideal_in.wf()
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal_in)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let rem = (ms.geom.time as int - k) as nat;
            let more = 1426nat * rem + 4nat;
            let end = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let sh = make_shift(
                l.target_arch,
                row_scores(inp, ms, l.target_arch, r),
                row_active(ms, r),
            );
            &&& next_prefix(lines, ctx, init, k_step + more, end)
            &&& end.pc == mp.p1_hdr + 27
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& end.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& end.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& end.r[mp.i_r.id as int] == Some(r.i())
            &&& end.r[mp.group_r.id as int] == Some(r.group())
            &&& end.r[mp.width_r.id as int] == Some(128)
            &&& end.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& end.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& m_ideal_out.wf()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal_out)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
    decreases ms.geom.time as int - k,
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    let lines = kernel_lines(p);
    let cl = mp.p1_loop();
    let time = ms.geom.time as int;
    if k == time {
        reveal(MatchedProgram::valid_pass1);
        lemma_header_exit(lines, ctx, cl, init, k_step, cur, v, events, time, time);
        return m_ideal_in;
    }
    let next_m_ideal = lemma_pass1_trip(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step,
        cur,
        v,
        events,
        t,
        k,
        m_ideal_in,
    );
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 1426);
    let v5 = ideal_after(lines, ctx, init, k_step + 1426)->Some_0;
    let ev5 = spec_collect_trace_events(lines, ctx, init, k_step + 1426);

    let out = lemma_pass1_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1426,
        s5,
        v5,
        ev5,
        t,
        k + 1,
        next_m_ideal,
    );
    assert(1426nat + (1426nat * ((time - (k + 1)) as nat) + 4nat) == 1426nat * ((time - k) as nat)
        + 4nat);
    out
}

/// Between Pass 1 and Pass 2 straight-line initialization (`j2 = 0, num = 0, mass = 0`).
proof fn lemma_between(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    len: nat,
)
    requires
        spec_state_well_formed(pre),
        pre.pc == mp.p1_hdr + 27,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        between_exec_spec(
            p,
            kernel_lines(p),
            (mp.p1_hdr + 27) as nat,
            len,
            mp.i_r,
            mp.group_r,
            mp.width_r,
            mp.end_r,
            mp.max_f,
        ) is Some,
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + len);
            let u = ideal_after(lines, ctx, init, k_step + len);
            let (br, bf) = between_exec_spec(
                p,
                lines,
                (mp.p1_hdr + 27) as nat,
                len,
                mp.i_r,
                mp.group_r,
                mp.width_r,
                mp.end_r,
                mp.max_f,
            )->Some_0;
            &&& next_prefix(lines, ctx, init, k_step + len, post)
            &&& post.pc == mp.p1_hdr + 27 + len
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.rd == pre.rd && post.h == pre.h && post.p == pre.p
            &&& post.r.len() == pre.r.len() && post.f.len() == pre.f.len()
            &&& (forall|id: int|
                0 <= id < pre.r.len() && mp.live_r_between(id as u32) ==> post.r[id] == pre.r[id])
            &&& post.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int]
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(post, u->Some_0, mp.max_f) == ideal_reg(pre, v, mp.max_f)
            &&& br.len() == p.reg_r_count && bf.len() == p.reg_f_count
            &&& (forall|id: int|
                0 <= id < br.len() && (#[trigger] br[id]) is Some ==> post.r[id] == Some(
                    br[id]->Some_0 as int,
                ))
            &&& (forall|id: int|
                0 <= id < bf.len() && (#[trigger] bf[id]) is Some ==> {
                    &&& post.f[id] == Some(0int)
                    &&& ideal_reg(post, u->Some_0, RegF32 { id: id as u32 }) == Some(
                        Cut::point(0real),
                    )
                })
            &&& spec_collect_trace_events(lines, ctx, init, k_step + len) == events
        }),
    decreases len,
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(prologue_exec_spec);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    if len == 0 {
        lemma_prefix_state(lines, ctx, init, k_step, pre);
        return;
    }
    let prev_len = (len - 1) as nat;
    lemma_between(s, l, ms, p, mp, ctx, mem, init, k_step, pre, v, events, prev_len);
    let st = spec_trace_state_after(lines, ctx, init, k_step + prev_len);
    let vt = ideal_after(lines, ctx, init, k_step + prev_len)->Some_0;
    let inst = lines[(mp.p1_hdr + 27 + prev_len) as int]->Inst_inst;
    match inst {
        KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val } } => {
            lemma_step_mov_u32(lines, ctx, init, k_step + prev_len, st, vt, events, dst_r, val);
        },
        KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } } => {
            assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
                reveal(vstd::arithmetic::power::pow);
                assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
            }
            lemma_step_mov_f32_bits(
                lines,
                ctx,
                init,
                k_step + prev_len,
                st,
                vt,
                events,
                dst_f,
                bits,
            );
        },
        _ => {},
    }
}

/// Isolated V-buffer cell & address facts for Pass 2 iteration `k`.
proof fn lemma_pass2_v_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let v_base = ctx.params_u64[ms.v_buf] as int;
            let v_off = r.key(k) * 256;
            let v_row_addr = element::at(s, ctx, ms.v_buf, seq![r.key(k) * 128]);
            let v_addr = element::at(s, ctx, ms.v_buf, seq![r.position(k)]);
            &&& sh.shifted(k)
            &&& sh.ready(32real)
            &&& 0 < ms.geom.time <= 65536
            &&& 0 <= r.key(k) < 0x1_0000_0000
            &&& 0 <= r.component() < 128
            &&& 0 <= v_base && v_base + v_off == v_row_addr && v_row_addr + r.component() * 2
                == v_addr
            &&& 0 <= v_addr && v_addr + 2 <= 18446744073709551616 && v_addr % 2 == 0
            &&& spec_bytes_initialized(mem, v_addr, 2)
            &&& element::load(Storage::Bf16, mem, v_addr) == old_bits(
                inp,
                ms.v_buf as int,
                seq![r.position(k)],
            )
            &&& Storage::Bf16.finite(old_bits(inp, ms.v_buf as int, seq![r.position(k)]))
            &&& Storage::F32.finite(vw[k]) && abs(Storage::F32.decode(vw[k])) <= 1real
            &&& verikernel_model::effects::f32_cell(s, inp, ms.v_buf, seq![r.position(k)])
            &&& verimath_model::opspec::expr::readable_buffer(s, ms.v_buf as int)
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.v_buf as int) == Storage::Bf16
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> #[trigger] scale::scaled(dots[j], scores[j])
            &&& forall|j: int|
                0 <= j < ms.geom.time ==> Storage::F32.finite(#[trigger] vw[j]) && abs(
                    Storage::F32.decode(vw[j]),
                ) <= 1real
            &&& active[0]
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    let _ks = crate::model_proofs::hardware_envelope::shift::lemma_shift(sh, 32real);
    lemma_domains(r, k, 0);
    lemma_vector_shape(s, inp, ms.v_buf as int);
    lemma_vector_index(s, inp, ms.v_buf as int, r.key(k) * 128);
    lemma_vector_index(s, inp, ms.v_buf as int, r.position(k));
    lemma_vector_range(s, inp, ms.v_buf as int, r.position(k));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.v_buf,
        seq![r.key(k) * 128],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.v_buf,
        seq![r.position(k)],
    );
    assert(verikernel_model::effects::f32_cell(s, inp, ms.v_buf, seq![r.position(k)]));
    assert(verimath_model::opspec::expr::readable_buffer(s, ms.v_buf as int));
    assert(spec_bytes_initialized(mem, element::at(s, ctx, ms.v_buf, seq![r.position(k)]), 2));
}

/// Pass 2 body part 1 (4 steps): V address calculation + BF16 widening load.
proof fn lemma_pass2_v_load(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        spec_state_well_formed(pre),
        pre.pc == mp.p2_hdr + 22,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            &&& pre.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& pre.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& pre.r[mp.dot2.key_r.id as int] == Some(r.key(k))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
            let u4 = ideal_after(lines, ctx, init, k_step + 4);
            let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let xs = make_samples(dots, active, vw);
            &&& next_prefix(lines, ctx, init, k_step + 4, s4)
            &&& s4.pc == mp.p2_hdr + 26
            &&& spec_state_well_formed(s4)
            &&& s4.mem == mem && s4.r == pre.r && s4.p == pre.p
            &&& s4.rd.len() == pre.rd.len() && s4.f.len() == pre.f.len() && s4.h.len()
                == pre.h.len()
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && mp.live_rd(id as u32) ==> s4.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && id != mp.v_f.id as int ==> s4.f[id] == pre.f[id])
            &&& s4.f[mp.v_f.id as int] == Some(vw[k])
            &&& u4 is Some && u4->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != mp.v_f.id ==> #[trigger] u4->Some_0.regs.get(id) == v.regs.get(id))
            &&& ideal_reg(s4, u4->Some_0, mp.v_f) == Some(xs.values[k])
            &&& cells::accesses_allowed(s, inp, ctx, ev4)
            &&& (forall|ei: int| 0 <= ei < ev4.len() ==> !(#[trigger] ev4[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let v_base = ctx.params_u64[ms.v_buf] as int;
    let v_off = r.key(k) * 256;
    let v_row_addr = element::at(s, ctx, ms.v_buf, seq![r.key(k) * 128]);
    let v_addr = element::at(s, ctx, ms.v_buf, seq![r.position(k)]);

    lemma_step_mul_wide(
        lines,
        ctx,
        init,
        k_step,
        pre,
        v,
        events,
        mp.voff_rd,
        mp.dot2.key_r,
        256,
        r.key(k),
    );
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    if !mp.vrow_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 1,
            s1,
            v,
            events,
            mp.vrow_rd,
            mp.v_ptr,
            mp.voff_rd,
            v_base,
            v_off,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 1,
            s1,
            v,
            events,
            mp.vrow_rd,
            mp.voff_rd,
            mp.v_ptr,
            v_off,
            v_base,
        );
    }
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    if !mp.vaddr_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 2,
            s2,
            v,
            events,
            mp.vaddr_rd,
            mp.vrow_rd,
            mp.comp,
            v_row_addr,
            r.component() * 2,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 2,
            s2,
            v,
            events,
            mp.vaddr_rd,
            mp.comp,
            mp.vrow_rd,
            r.component() * 2,
            v_row_addr,
        );
    }
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k_step + 3,
        s3,
        v,
        events,
        mp.v_f,
        mp.v_h,
        mp.vaddr_rd,
        v_addr,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
    assert(cells::accesses_allowed(s, inp, ctx, ev4)) by {
        reveal(cells::accesses_allowed);
        assert(cells::permitted_at(s, inp, ctx, ev4.last(), ms.v_buf, seq![r.position(k)]));
    }
}

#[verifier::opaque]
pub(super) open spec fn weight_word_ok(
    arch: TargetArch,
    active: Seq<bool>,
    sh: Shift,
    k: int,
    w_w: int,
) -> bool {
    if active[k] {
        ex2_approx_ftz_f32(arch, sh.argument(k)).allows(w_w)
    } else {
        w_w == 0int
    }
}

#[verifier::opaque]
pub(super) open spec fn bf16_rounding_ok(
    arch: TargetArch,
    q_w: int,
    y: Cut,
    tol: verimath_model::CoreDy,
) -> bool {
    &&& exists|b_w: int| cvt_rn_bf16_f32(arch, q_w).allows(b_w)
    &&& forall|b_w: int| #[trigger]
        cvt_rn_bf16_f32(arch, q_w).allows(b_w) ==> {
            &&& Storage::Bf16.finite(b_w)
            &&& Cut::point(Storage::Bf16.decode(b_w)).sub(y).abs().le(Cut::point(real_dy(tol)))
        }
}

/// Isolated minimal shift facts for Pass 2 `selp` + `sub` (no `forall` quantifiers!).
proof fn lemma_pass2_center_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            &&& sh.shifted(k)
            &&& scale::scaled(dots[k], scores[k])
            &&& sub_rn_f32(l.target_arch, sh.source(k), sh.maximum()) == ScalarResult::Finite(
                set![sh.delta(k)],
            )
            &&& sh.source(k) == (if k > r.i() {
                sh.maximum()
            } else {
                scores[k]
            })
        }),
{
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
}

/// Pass 2 body part 2a (2 steps): causal mask selp + sub.
proof fn lemma_pass2_center(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s4: ThreadState,
    v4: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s4),
        s4.pc == mp.p2_hdr + 26,
        s4.r.len() == p.reg_r_count && s4.rd.len() == p.reg_rd_count && s4.f.len() == p.reg_f_count
            && s4.h.len() == p.reg_h_count && s4.p.len() == p.reg_p_count,
        s4.mem == mem,
        v4.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            &&& s4.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(s4, v4, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& s4.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s4.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(s4, v4, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s4),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v4),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
            let u6 = ideal_after(lines, ctx, init, k_step + 2);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let pres_ideal = if k > r.i() {
                m_ideal
            } else {
                scale::ideal(dots[k])
            };
            &&& next_prefix(lines, ctx, init, k_step + 2, s6)
            &&& s6.pc == mp.p2_hdr + 28
            &&& spec_state_well_formed(s6)
            &&& s6.mem == mem && s6.r == s4.r && s6.rd == s4.rd && s6.h == s4.h && s6.p == s4.p
            &&& s6.f.len() == s4.f.len()
            &&& s6.f[mp.max_f.id as int] == s4.f[mp.max_f.id as int]
            &&& s6.f[mp.num_f.id as int] == s4.f[mp.num_f.id as int]
            &&& s6.f[mp.mass_f.id as int] == s4.f[mp.mass_f.id as int]
            &&& s6.f[mp.v_f.id as int] == s4.f[mp.v_f.id as int]
            &&& s6.f[mp.cent_f.id as int] == Some(sh.delta(k))
            &&& u6 is Some && u6->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s6, u6->Some_0, mp.max_f) == ideal_reg(s4, v4, mp.max_f)
            &&& ideal_reg(s6, u6->Some_0, mp.num_f) == ideal_reg(s4, v4, mp.num_f)
            &&& ideal_reg(s6, u6->Some_0, mp.mass_f) == ideal_reg(s4, v4, mp.mass_f)
            &&& ideal_reg(s6, u6->Some_0, mp.v_f) == ideal_reg(s4, v4, mp.v_f)
            &&& ideal_reg(s6, u6->Some_0, mp.cent_f) == Some(pres_ideal.sub(m_ideal))
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 2) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_samples);
    hide(row_v_words);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_center_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);

    let sc_ideal = scale::ideal(dots[k]);
    let pres_ideal = if k > r.i() {
        m_ideal
    } else {
        sc_ideal
    };
    lemma_step_selp_reg(
        lines,
        ctx,
        init,
        k_step,
        s4,
        v4,
        ev4,
        mp.pres2_f,
        mp.max_f,
        mp.dot2.score_f,
        mp.dot2.mask_p,
        k > r.i(),
        sh.maximum(),
        scores[k],
        m_ideal,
        sc_ideal,
    );
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v5 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;
    assert(v5.regs.get(mp.max_f.id) == v4.regs.get(mp.max_f.id));
    assert(v5.regs.get(mp.num_f.id) == v4.regs.get(mp.num_f.id));
    assert(v5.regs.get(mp.mass_f.id) == v4.regs.get(mp.mass_f.id));
    assert(v5.regs.get(mp.v_f.id) == v4.regs.get(mp.v_f.id));

    let sub_inst = lines[mp.p2_hdr as int + 27]->Inst_inst;
    let res_sub = sub_rn_f32(l.target_arch, sh.source(k), sh.maximum());
    assert(res_sub.allows(sh.delta(k)));
    assert(spec_scalar_result(sub_inst, l.target_arch, s5) == Ok(res_sub)) by {
        reveal(spec_scalar_result);
    }
    let cent_ideal = pres_ideal.sub(m_ideal);
    assert(ideal_transfer(sub_inst, s5, v5) == Some(
        write_ideal_reg(v5, mp.cent_f, Some(cent_ideal)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s5,
        v5,
        ev4,
        sub_inst,
        mp.cent_f,
        res_sub,
        cent_ideal,
    );
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let u6 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    assert(res_sub.allows(s6.f[mp.cent_f.id as int]->Some_0));
    assert(s6.f[mp.cent_f.id as int] == Some(sh.delta(k)));
    assert(u6.regs.get(mp.max_f.id) == v4.regs.get(mp.max_f.id));
    assert(u6.regs.get(mp.num_f.id) == v4.regs.get(mp.num_f.id));
    assert(u6.regs.get(mp.mass_f.id) == v4.regs.get(mp.mass_f.id));
    assert(u6.regs.get(mp.v_f.id) == v4.regs.get(mp.v_f.id));
}

/// Pass 2 body part 2b (3 steps): mul(inv_log2) + ex2 + zero selp.
proof fn lemma_pass2_ex2(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s6: ThreadState,
    v6: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s6),
        s6.pc == mp.p2_hdr + 28,
        s6.r.len() == p.reg_r_count && s6.rd.len() == p.reg_rd_count && s6.f.len() == p.reg_f_count
            && s6.h.len() == p.reg_h_count && s6.p.len() == p.reg_p_count,
        s6.mem == mem,
        v6.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let pres_ideal = if k > r.i() {
                m_ideal
            } else {
                scale::ideal(dots[k])
            };
            &&& s6.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s6.f[mp.cent_f.id as int] == Some(sh.delta(k))
            &&& ideal_reg(s6, v6, mp.cent_f) == Some(pres_ideal.sub(m_ideal))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s6),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v6),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s9 = spec_trace_state_after(lines, ctx, init, k_step + 3);
            let u9 = ideal_after(lines, ctx, init, k_step + 3);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let term_k = xs.term(k, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 3, s9)
            &&& s9.pc == mp.p2_hdr + 31
            &&& spec_state_well_formed(s9)
            &&& s9.mem == mem && s9.r == s6.r && s9.rd == s6.rd && s9.h == s6.h && s9.p == s6.p
            &&& s9.f.len() == s6.f.len()
            &&& s9.f[mp.max_f.id as int] == s6.f[mp.max_f.id as int]
            &&& s9.f[mp.num_f.id as int] == s6.f[mp.num_f.id as int]
            &&& s9.f[mp.mass_f.id as int] == s6.f[mp.mass_f.id as int]
            &&& s9.f[mp.v_f.id as int] == s6.f[mp.v_f.id as int]
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& u9 is Some && u9->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s9, u9->Some_0, mp.max_f) == ideal_reg(s6, v6, mp.max_f)
            &&& ideal_reg(s9, u9->Some_0, mp.num_f) == ideal_reg(s6, v6, mp.num_f)
            &&& ideal_reg(s9, u9->Some_0, mp.mass_f) == ideal_reg(s6, v6, mp.mass_f)
            &&& ideal_reg(s9, u9->Some_0, mp.v_f) == ideal_reg(s6, v6, mp.v_f)
            &&& ideal_reg(s9, u9->Some_0, mp.w_f) == Some(term_k.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 3) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    reveal(MatchedProgram::valid_pass2);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    let pres_ideal = if k > r.i() {
        m_ideal
    } else {
        scale::ideal(dots[k])
    };
    let cent_ideal = pres_ideal.sub(m_ideal);

    let mul_inst = lines[mp.p2_hdr as int + 28]->Inst_inst;
    let res_mul = mul_rn_f32(l.target_arch, sh.delta(k), drift::log2_e_word());
    assert(res_mul == ScalarResult::Finite(set![sh.argument(k)]) && res_mul.allows(sh.argument(k)));
    assert(spec_scalar_result(mul_inst, l.target_arch, s6) == Ok(res_mul)) by {
        reveal(spec_scalar_result);
    }
    let s7_pre = spec_with_pc(
        ThreadState {
            scalar_ordinal: s6.scalar_ordinal + 1,
            ..spec_set_f(s6, mp.b2_f.id, sh.argument(k))
        },
        s6.pc + 1,
    );
    assert(pres_ideal.wf()) by {
        assert(scale::scaled(dots[k], scores[k]));
    }
    assert(Storage::F32.finite(0x3fb8_aa3b)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3fb8_aa3b)) by (compute);
    }
    lemma_scaled_exponent(
        s6,
        s7_pre,
        v6,
        mp.cent_f,
        mp.b2_f,
        mp.exp_f,
        0x3fb8_aa3bu32,
        pres_ideal,
        m_ideal,
    );
    let b2_ideal = cent_ideal.mul(Constant::InvLog { n: 2 }.exact());
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step,
        s6,
        v6,
        ev4,
        mul_inst,
        mp.b2_f,
        res_mul,
        b2_ideal,
    );
    let s7 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v7 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;
    assert(s7 == s7_pre);

    let ex2_inst = lines[mp.p2_hdr as int + 29]->Inst_inst;
    let res_ex2 = ex2_approx_ftz_f32(l.target_arch, sh.argument(k));
    assert(spec_scalar_result(ex2_inst, l.target_arch, s7) == Ok(res_ex2)) by {
        reveal(spec_scalar_result);
    }
    let exp_ideal = cent_ideal.exp();
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s7,
        v7,
        ev4,
        ex2_inst,
        mp.exp_f,
        res_ex2,
        exp_ideal,
    );
    let s8 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let v8 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    let exp_w = s8.f[mp.exp_f.id as int]->Some_0;
    assert(res_ex2.allows(exp_w));

    lemma_step_selp_zero(
        lines,
        ctx,
        init,
        k_step + 2,
        s8,
        v8,
        ev4,
        mp.w_f,
        mp.exp_f,
        mp.dot2.mask_p,
        k > r.i(),
        exp_w,
        exp_ideal,
    );
    let s9 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    assert(weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)) by {
        reveal(weight_word_ok);
    }
}

/// Pass 2 body part 2 (5 steps): causal mask selp + sub + mul(inv_log2) + ex2 + zero selp.
proof fn lemma_pass2_weight(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s4: ThreadState,
    v4: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s4),
        s4.pc == mp.p2_hdr + 26,
        s4.r.len() == p.reg_r_count && s4.rd.len() == p.reg_rd_count && s4.f.len() == p.reg_f_count
            && s4.h.len() == p.reg_h_count && s4.p.len() == p.reg_p_count,
        s4.mem == mem,
        v4.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            &&& s4.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(s4, v4, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& s4.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& s4.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(s4, v4, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s4),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v4),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let s9 = spec_trace_state_after(lines, ctx, init, k_step + 5);
            let u9 = ideal_after(lines, ctx, init, k_step + 5);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let term_k = xs.term(k, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 5, s9)
            &&& s9.pc == mp.p2_hdr + 31
            &&& spec_state_well_formed(s9)
            &&& s9.mem == mem && s9.r == s4.r && s9.rd == s4.rd && s9.h == s4.h && s9.p == s4.p
            &&& s9.f.len() == s4.f.len()
            &&& s9.f[mp.max_f.id as int] == s4.f[mp.max_f.id as int]
            &&& s9.f[mp.num_f.id as int] == s4.f[mp.num_f.id as int]
            &&& s9.f[mp.mass_f.id as int] == s4.f[mp.mass_f.id as int]
            &&& s9.f[mp.v_f.id as int] == s4.f[mp.v_f.id as int]
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& u9 is Some && u9->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s9, u9->Some_0, mp.max_f) == ideal_reg(s4, v4, mp.max_f)
            &&& ideal_reg(s9, u9->Some_0, mp.num_f) == ideal_reg(s4, v4, mp.num_f)
            &&& ideal_reg(s9, u9->Some_0, mp.mass_f) == ideal_reg(s4, v4, mp.mass_f)
            &&& ideal_reg(s9, u9->Some_0, mp.v_f) == ideal_reg(s4, v4, mp.v_f)
            &&& ideal_reg(s9, u9->Some_0, mp.w_f) == Some(term_k.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 5) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    lemma_pass2_center(s, l, ms, p, mp, inp, ctx, mem, init, k_step, s4, v4, ev4, t, k, m_ideal);
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    let v6 = ideal_after(lines, ctx, init, k_step + 2)->Some_0;
    lemma_pass2_ex2(s, l, ms, p, mp, inp, ctx, mem, init, k_step + 2, s6, v6, ev4, t, k, m_ideal);
}

/// Isolated arithmetic & ideal accumulation facts for Pass 2 `fma` + `add`.
proof fn lemma_pass2_acc_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
    num_w: int,
    mass_w: int,
    w_w: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& weight_word_ok(l.target_arch, active, sh, k, w_w)
            &&& acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, k, num_w, mass_w)
        }),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            let term_k = xs.term(k, m_ideal);
            &&& term_k.mass.mul(xs.values[k]).add(pk.numerator) == pk1.numerator
            &&& xs.values[k].mul(term_k.mass).add(pk.numerator) == pk1.numerator
            &&& pk.mass.add(term_k.mass) == pk1.mass
            &&& term_k.mass.add(pk.mass) == pk1.mass
            &&& exists|nw: int| fma_rn_f32(l.target_arch, w_w, vw[k], num_w).allows(nw)
            &&& exists|mw: int| add_rn_f32(l.target_arch, mass_w, w_w).allows(mw)
            &&& forall|nw: int, mw: int| #[trigger]
                fma_rn_f32(l.target_arch, w_w, vw[k], num_w).allows(nw) && #[trigger] add_rn_f32(
                    l.target_arch,
                    mass_w,
                    w_w,
                ).allows(mw) ==> acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, k + 1, nw, mw)
            &&& fma_rn_f32(l.target_arch, vw[k], w_w, num_w) == fma_rn_f32(
                l.target_arch,
                w_w,
                vw[k],
                num_w,
            )
            &&& add_rn_f32(l.target_arch, w_w, mass_w) == add_rn_f32(l.target_arch, mass_w, w_w)
        }),
{
    reveal(weight_word_ok);
    lemma_pass2_v_facts(s, l, ms, inp, ctx, mem, t, k);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let term_k = xs.term(k, m_ideal);
    let pk = xs.fold(0, k, m_ideal);
    lemma_acc_step(
        l.target_arch,
        ms.geom.time,
        dots,
        scores,
        active,
        vw,
        k_star,
        k,
        num_w,
        mass_w,
        w_w,
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < ms.geom.time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(vw[j]));
        }
    }
    lemma_fold(xs, 0, k, m_ideal);
    lemma_term(xs, k, m_ideal);
    lemma_point(Storage::F32.decode(vw[k]));
    verimath_check::model_proofs::analysis::ring::lemma_mul(term_k.mass, xs.values[k]);
    if !active[k] {
        verimath_check::model_proofs::analysis::ring::lemma_mul_zero(xs.values[k]);
    }
    verimath_check::model_proofs::analysis::addition::lemma_add(pk.numerator, term_k.numerator);
    verimath_check::model_proofs::analysis::addition::lemma_add(pk.mass, term_k.mass);
    assert(fma_rn_f32(l.target_arch, vw[k], w_w, num_w) == fma_rn_f32(
        l.target_arch,
        w_w,
        vw[k],
        num_w,
    )) by {
        let xa = verimath_model::rounding::binary_value(Storage::F32, w_w);
        let xb = verimath_model::rounding::binary_value(Storage::F32, vw[k]);
        reveal(verimath_model::number::rat_mul);
        lemma_mul_is_commutative(xb.num, xa.num);
        lemma_mul_is_commutative(xb.den as int, xa.den as int);
        assert(verimath_model::number::rat_mul(xb, xa) == verimath_model::number::rat_mul(xa, xb));
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    }
    assert(add_rn_f32(l.target_arch, w_w, mass_w) == add_rn_f32(l.target_arch, mass_w, w_w)) by {
        let xa = verimath_model::rounding::binary_value(Storage::F32, mass_w);
        let xb = verimath_model::rounding::binary_value(Storage::F32, w_w);
        reveal(verimath_model::number::rat_add);
        lemma_mul_is_commutative(xb.den as int, xa.den as int);
        assert(verimath_model::number::rat_add(xb, xa) == verimath_model::number::rat_add(xa, xb));
        broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    }
}

/// Pass 2 body part 3 (2 steps): FMA numerator + Add mass.
proof fn lemma_pass2_acc(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s9: ThreadState,
    v9: IdealValues,
    ev4: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s9),
        s9.pc == mp.p2_hdr + 31,
        s9.r.len() == p.reg_r_count && s9.rd.len() == p.reg_rd_count && s9.f.len() == p.reg_f_count
            && s9.h.len() == p.reg_h_count && s9.p.len() == p.reg_p_count,
        s9.mem == mem,
        v9.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            let term_k = xs.term(k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& s9.f[mp.v_f.id as int] == Some(vw[k])
            &&& ideal_reg(s9, v9, mp.v_f) == Some(xs.values[k])
            &&& s9.f[mp.w_f.id as int] is Some
            &&& weight_word_ok(l.target_arch, active, sh, k, s9.f[mp.w_f.id as int]->Some_0)
            &&& ideal_reg(s9, v9, mp.w_f) == Some(term_k.mass)
            &&& s9.f[mp.num_f.id as int] is Some
            &&& s9.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                s9.f[mp.num_f.id as int]->Some_0,
                s9.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(s9, v9, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(s9, v9, mp.mass_f) == Some(pk.mass)
            &&& ideal_reg(s9, v9, mp.max_f) == Some(m_ideal)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s9),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v9),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev4,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + 2);
            let u = ideal_after(lines, ctx, init, k_step + 2);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 2, post)
            &&& post.pc == mp.p2_hdr + 33
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.r == s9.r && post.rd == s9.rd && post.h == s9.h && post.p
                == s9.p
            &&& post.f.len() == s9.f.len()
            &&& post.f[mp.max_f.id as int] == s9.f[mp.max_f.id as int]
            &&& post.f[mp.num_f.id as int] is Some
            &&& post.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k + 1,
                post.f[mp.num_f.id as int]->Some_0,
                post.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(post, u->Some_0, mp.max_f) == Some(m_ideal)
            &&& ideal_reg(post, u->Some_0, mp.num_f) == Some(pk1.numerator)
            &&& ideal_reg(post, u->Some_0, mp.mass_f) == Some(pk1.mass)
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 2) == ev4
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    reveal(MatchedProgram::valid_pass2);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let pk1 = xs.fold(0, k + 1, m_ideal);
    let w_w = s9.f[mp.w_f.id as int]->Some_0;
    let num_w = s9.f[mp.num_f.id as int]->Some_0;
    let mass_w = s9.f[mp.mass_f.id as int]->Some_0;
    lemma_pass2_acc_facts(s, l, ms, inp, ctx, mem, t, k, k_star, m_ideal, num_w, mass_w, w_w);

    let fma_inst = lines[mp.p2_hdr as int + 31]->Inst_inst;
    let res_fma = fma_rn_f32(l.target_arch, w_w, vw[k], num_w);
    assert(spec_scalar_result(fma_inst, l.target_arch, s9) == Ok(res_fma)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(fma_inst, s9, v9) == Some(
        write_ideal_reg(v9, mp.num_f, Some(pk1.numerator)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step,
        s9,
        v9,
        ev4,
        fma_inst,
        mp.num_f,
        res_fma,
        pk1.numerator,
    );
    let s10 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v10 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;

    let add_inst = lines[mp.p2_hdr as int + 32]->Inst_inst;
    let res_add = add_rn_f32(l.target_arch, mass_w, w_w);
    assert(spec_scalar_result(add_inst, l.target_arch, s10) == Ok(res_add)) by {
        reveal(spec_scalar_result);
    }
    assert(ideal_transfer(add_inst, s10, v10) == Some(
        write_ideal_reg(v10, mp.mass_f, Some(pk1.mass)),
    ));
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1,
        s10,
        v10,
        ev4,
        add_inst,
        mp.mass_f,
        res_add,
        pk1.mass,
    );
}

/// Pass 2 body tail (11 steps after `dot2`: V load + shifted exp + masked zero + fma/add).
proof fn lemma_pass2_body_tail(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        spec_state_well_formed(pre),
        pre.pc == mp.p2_hdr + 22,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        m_ideal.wf(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& pre.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& pre.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& pre.r[mp.dot2.key_r.id as int] == Some(r.key(k))
            &&& pre.f[mp.dot2.score_f.id as int] == Some(scores[k])
            &&& ideal_reg(pre, v, mp.dot2.score_f) == Some(scale::ideal(dots[k]))
            &&& pre.p[mp.dot2.mask_p.id as int] == Some(k > r.i())
            &&& pre.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(pre, v, mp.max_f) == Some(m_ideal)
            &&& pre.f[mp.num_f.id as int] is Some
            &&& pre.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                pre.f[mp.num_f.id as int]->Some_0,
                pre.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(pre, v, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(pre, v, mp.mass_f) == Some(pk.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let post = spec_trace_state_after(lines, ctx, init, k_step + 11);
            let u = ideal_after(lines, ctx, init, k_step + 11);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 11);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 11, post)
            &&& post.pc == mp.p2_hdr + 33
            &&& spec_state_well_formed(post)
            &&& post.mem == mem && post.r == pre.r && post.p == pre.p
            &&& post.rd.len() == pre.rd.len() && post.f.len() == pre.f.len() && post.h.len()
                == pre.h.len()
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && mp.live_rd(id as u32) ==> post.rd[id] == pre.rd[id])
            &&& post.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int]
            &&& post.f[mp.num_f.id as int] is Some
            &&& post.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k + 1,
                post.f[mp.num_f.id as int]->Some_0,
                post.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(post, u->Some_0, mp.max_f) == Some(m_ideal)
            &&& ideal_reg(post, u->Some_0, mp.num_f) == Some(pk1.numerator)
            &&& ideal_reg(post, u->Some_0, mp.mass_f) == Some(pk1.mass)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(spec_trace_state_after);
    hide(ideal_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(spec_trace_events);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    hide(spec_state_well_formed);
    let lines = kernel_lines(p);
    lemma_pass2_v_load(s, l, ms, p, mp, inp, ctx, mem, init, k_step, pre, v, events, t, k);
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    let v4 = ideal_after(lines, ctx, init, k_step + 4)->Some_0;
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 4);
    assert(s4.f[mp.dot2.score_f.id as int] == pre.f[mp.dot2.score_f.id as int]
        && s4.f[mp.max_f.id as int] == pre.f[mp.max_f.id as int] && s4.f[mp.num_f.id as int]
        == pre.f[mp.num_f.id as int] && s4.f[mp.mass_f.id as int] == pre.f[mp.mass_f.id as int]
        && v4.regs.get(mp.dot2.score_f.id) == v.regs.get(mp.dot2.score_f.id) && v4.regs.get(
        mp.max_f.id,
    ) == v.regs.get(mp.max_f.id) && v4.regs.get(mp.num_f.id) == v.regs.get(mp.num_f.id)
        && v4.regs.get(mp.mass_f.id) == v.regs.get(mp.mass_f.id)) by {
        reveal(MatchedProgram::valid_pass2);
    }
    lemma_pass2_weight(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 4,
        s4,
        v4,
        ev4,
        t,
        k,
        m_ideal,
    );
    let s9 = spec_trace_state_after(lines, ctx, init, k_step + 9);
    let v9 = ideal_after(lines, ctx, init, k_step + 9)->Some_0;
    lemma_pass2_acc(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 9,
        s9,
        v9,
        ev4,
        t,
        k,
        k_star,
        m_ideal,
    );
}

pub(super) open spec fn flushed_zero_at(sh: Shift, k_star: int) -> bool {
    verikernel_model::hardware::scalar::envelope::flushed(sh.argument(k_star)).num == 0
}

/// One trip (`k -> k + 1`, 1435 steps) of Pass 2.
proof fn lemma_pass2_trip(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k < ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(cur),
        cur.pc == mp.p2_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& cur.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& cur.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& cur.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& cur.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& cur.r[mp.i_r.id as int] == Some(r.i())
            &&& cur.r[mp.group_r.id as int] == Some(r.group())
            &&& cur.r[mp.width_r.id as int] == Some(128)
            &&& cur.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& cur.r[mp.j2_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal)
            &&& cur.f[mp.num_f.id as int] is Some
            &&& cur.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                cur.f[mp.num_f.id as int]->Some_0,
                cur.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(cur, v, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(cur, v, mp.mass_f) == Some(pk.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let end = spec_trace_state_after(lines, ctx, init, k_step + 1435);
            let u = ideal_after(lines, ctx, init, k_step + 1435);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1435);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk1 = xs.fold(0, k + 1, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + 1435, end)
            &&& end.pc == mp.p2_hdr
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& end.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& end.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& end.r[mp.i_r.id as int] == Some(r.i())
            &&& end.r[mp.group_r.id as int] == Some(r.group())
            &&& end.r[mp.width_r.id as int] == Some(128)
            &&& end.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& end.r[mp.j2_r.id as int] == Some(k + 1)
            &&& end.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& end.f[mp.num_f.id as int] is Some
            &&& end.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k + 1,
                end.f[mp.num_f.id as int]->Some_0,
                end.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(end, u->Some_0, mp.max_f) == Some(m_ideal)
            &&& ideal_reg(end, u->Some_0, mp.num_f) == Some(pk1.numerator)
            &&& ideal_reg(end, u->Some_0, mp.mass_f) == Some(pk1.mass)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    reveal(MatchedProgram::valid_pass2);
    let lines = kernel_lines(p);
    let cl = mp.p2_loop();
    let time = ms.geom.time as int;

    lemma_header_enter(lines, ctx, cl, init, k_step, cur, v, events, k, time);
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    lemma_dot_block(
        s,
        l,
        ms,
        p,
        &mp.dot2,
        inp,
        ctx,
        mem,
        init,
        k_step + 3,
        s1,
        v,
        events,
        t,
        k,
        mp.group_r,
        mp.j2_r,
        mp.i_r,
        mp.width_r,
        mp.k_ptr,
        mp.q_row,
    );
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 1422);
    let v2 = ideal_after(lines, ctx, init, k_step + 1422)->Some_0;
    let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 1422);
    assert(s2.f[mp.dot2.score_f.id as int] == Some(
        row_scores(inp, ms, l.target_arch, ms.geom.row_at(l, t))[k],
    ) && ideal_reg(s2, v2, mp.dot2.score_f) == Some(
        scale::ideal(row_dots(s, inp, ms, ms.geom.row_at(l, t))[k]),
    ) && v2.regs.get(mp.max_f.id) == v.regs.get(mp.max_f.id) && v2.regs.get(mp.num_f.id)
        == v.regs.get(mp.num_f.id) && v2.regs.get(mp.mass_f.id) == v.regs.get(mp.mass_f.id)) by {
        reveal(row_scores);
        reveal(row_dots);
    }
    lemma_pass2_body_tail(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1422,
        s2,
        v2,
        ev2,
        t,
        k,
        k_star,
        m_ideal,
    );
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 1433);
    let v3 = ideal_after(lines, ctx, init, k_step + 1433)->Some_0;
    let ev3 = spec_collect_trace_events(lines, ctx, init, k_step + 1433);
    lemma_latch_back(lines, ctx, cl, init, k_step + 1433, s3, v3, ev3, k, time);
}

/// Pass 2 induction (`k = 0..=time`).
proof fn lemma_pass2_induct(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    k: int,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k <= ms.geom.time,
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(cur),
        cur.pc == mp.p2_hdr,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let pk = xs.fold(0, k, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& cur.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& cur.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
            &&& cur.rd[mp.q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& cur.rd[mp.comp.id as int] == Some(r.component() * 2)
            &&& cur.r[mp.i_r.id as int] == Some(r.i())
            &&& cur.r[mp.group_r.id as int] == Some(r.group())
            &&& cur.r[mp.width_r.id as int] == Some(128)
            &&& cur.r[mp.end_r.id as int] == Some(ms.geom.time as int)
            &&& cur.r[mp.j2_r.id as int] == Some(k)
            &&& cur.f[mp.max_f.id as int] == Some(sh.maximum())
            &&& ideal_reg(cur, v, mp.max_f) == Some(m_ideal)
            &&& cur.f[mp.num_f.id as int] is Some
            &&& cur.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                k,
                cur.f[mp.num_f.id as int]->Some_0,
                cur.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(cur, v, mp.num_f) == Some(pk.numerator)
            &&& ideal_reg(cur, v, mp.mass_f) == Some(pk.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let rem = (ms.geom.time as int - k) as nat;
            let more = 1435nat * rem + 4nat;
            let end = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            &&& next_prefix(lines, ctx, init, k_step + more, end)
            &&& end.pc == mp.p2_hdr + 36
            &&& spec_state_well_formed(end)
            &&& end.mem == mem
            &&& end.rd.len() == cur.rd.len() && end.f.len() == cur.f.len() && end.h.len()
                == cur.h.len()
            &&& end.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& end.f[mp.num_f.id as int] is Some
            &&& end.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                end.f[mp.num_f.id as int]->Some_0,
                end.f[mp.mass_f.id as int]->Some_0,
            )
            &&& u is Some && u->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(end, u->Some_0, mp.num_f) == Some(exact_m.numerator)
            &&& ideal_reg(end, u->Some_0, mp.mass_f) == Some(exact_m.mass)
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
    decreases ms.geom.time as int - k,
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    hide(make_shift);
    hide(make_samples);
    hide(row_dots);
    hide(row_scores);
    hide(row_active);
    hide(row_v_words);
    hide(flushed_zero_at);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    let cl = mp.p2_loop();
    let time = ms.geom.time as int;
    if k == time {
        reveal(MatchedProgram::valid_pass2);
        lemma_header_exit(lines, ctx, cl, init, k_step, cur, v, events, time, time);
        return;
    }
    lemma_pass2_trip(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step,
        cur,
        v,
        events,
        t,
        k,
        k_star,
        m_ideal,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 1435);
    let v4 = ideal_after(lines, ctx, init, k_step + 1435)->Some_0;
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 1435);

    lemma_pass2_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k_step + 1435,
        s4,
        v4,
        ev4,
        t,
        k + 1,
        k_star,
        m_ideal,
    );
    assert(1435nat + (1435nat * ((time - (k + 1)) as nat) + 4nat) == 1435nat * ((time - k) as nat)
        + 4nat);
}

/// Isolated output cell bounds and normalization facts for the epilogue.
proof fn lemma_epilogue_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    k_star: int,
    m_ideal: Cut,
    num_w: int,
    mass_w: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                num_w,
                mass_w,
            )
        }),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let xs = make_samples(dots, active, vw);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            let y = exact0.numerator.div(exact0.mass);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& xs == ms.inputs().samples(e, r)
            &&& exact_m.numerator.wf() && exact_m.mass.wf() && exact_m.mass.above(0real)
            &&& exact_m.numerator.div(exact_m.mass) == y
            &&& 0 <= o_addr && o_addr + 2 <= 18446744073709551616 && o_addr % 2 == 0
            &&& verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output])
            &&& !verimath_model::opspec::semantics::protected_location(
                s,
                ms.o_buf as int,
                seq![r.output],
            )
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16
            &&& exists|r_w: int| rcp_approx_ftz_f32(l.target_arch, mass_w).allows(r_w)
            &&& forall|r_w: int| #[trigger]
                rcp_approx_ftz_f32(l.target_arch, mass_w).allows(r_w) ==> {
                    &&& exists|q_w: int| mul_rn_f32(l.target_arch, num_w, r_w).allows(q_w)
                    &&& forall|q_w: int| #[trigger]
                        mul_rn_f32(l.target_arch, num_w, r_w).allows(q_w) ==> {
                            &&& exists|b_w: int| cvt_rn_bf16_f32(l.target_arch, q_w).allows(b_w)
                            &&& forall|b_w: int| #[trigger]
                                cvt_rn_bf16_f32(l.target_arch, q_w).allows(b_w) ==> {
                                    &&& Storage::Bf16.finite(b_w)
                                    &&& Cut::point(Storage::Bf16.decode(b_w)).sub(y).abs().le(
                                        Cut::point(real_dy(ms.abs_tol)),
                                    )
                                }
                        }
                }
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    lemma_epilogue(
        l.target_arch,
        ms.geom.time,
        dots,
        scores,
        active,
        vw,
        k_star,
        num_w,
        mass_w,
        ms.abs_tol,
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < ms.geom.time implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(vw[j]));
        }
    }
    lemma_point(0real);
    assert(xs.active[0]);
    lemma_fold(xs, 0, ms.geom.time as int, m_ideal);
    lemma_normalized(xs, 0, ms.geom.time as int, Cut::point(0real));
    lemma_normalized(xs, 0, ms.geom.time as int, m_ideal);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output]));
    assert(!verimath_model::opspec::semantics::protected_location(
        s,
        ms.o_buf as int,
        seq![r.output],
    ));
    assert(verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16);
}

/// Epilogue part 1 (2 steps): `rcp.approx.ftz` + `mul.rn`.
proof fn lemma_epilogue_div(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k4: nat,
    s_ep: ThreadState,
    v_ep: IdealValues,
    ev_ep: Seq<MemoryEvent>,
    t: nat,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s_ep),
        s_ep.pc == mp.p2_hdr + 36,
        s_ep.rd.len() == p.reg_rd_count && s_ep.f.len() == p.reg_f_count && s_ep.h.len()
            == p.reg_h_count,
        s_ep.mem == mem,
        v_ep.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& s_ep.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& s_ep.f[mp.num_f.id as int] is Some
            &&& s_ep.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                s_ep.f[mp.num_f.id as int]->Some_0,
                s_ep.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(s_ep, v_ep, mp.num_f) == Some(exact_m.numerator)
            &&& ideal_reg(s_ep, v_ep, mp.mass_f) == Some(exact_m.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k4, s_ep),
        ideal_after(kernel_lines(p), ctx, init, k4) == Some(v_ep),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k4) == ev_ep,
    ensures
        ({
            let lines = kernel_lines(p);
            let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
            let u_e2 = ideal_after(lines, ctx, init, k4 + 2);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& next_prefix(lines, ctx, init, k4 + 2, s_e2)
            &&& s_e2.pc == mp.p2_hdr + 38
            &&& spec_state_well_formed(s_e2)
            &&& s_e2.rd == s_ep.rd && s_e2.h == s_ep.h && s_e2.mem == mem
            &&& s_e2.f.len() == s_ep.f.len()
            &&& s_e2.f[mp.res_f.id as int] is Some
            &&& u_e2 is Some && u_e2->Some_0.words == Map::<int, Cut>::empty()
            &&& ideal_reg(s_e2, u_e2->Some_0, mp.res_f) == Some(y)
            &&& spec_collect_trace_events(lines, ctx, init, k4 + 2) == ev_ep
            &&& bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    reveal(MatchedProgram::valid_epilogue);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let xs = make_samples(dots, active, vw);
    let num_w = s_ep.f[mp.num_f.id as int]->Some_0;
    let mass_w = s_ep.f[mp.mass_f.id as int]->Some_0;
    lemma_epilogue_facts(s, l, ms, inp, ctx, mem, t, k_star, m_ideal, num_w, mass_w);
    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
    let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
    let y = exact0.numerator.div(exact0.mass);

    let rcp_inst = lines[mp.p2_hdr as int + 36]->Inst_inst;
    let res_rcp = rcp_approx_ftz_f32(l.target_arch, mass_w);
    assert(spec_scalar_result(rcp_inst, l.target_arch, s_ep) == Ok(res_rcp)) by {
        reveal(spec_scalar_result);
    }
    lemma_reciprocal(s_ep, v_ep, mp.mass_f, mp.inv_f, exact_m.mass);
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k4,
        s_ep,
        v_ep,
        ev_ep,
        rcp_inst,
        mp.inv_f,
        res_rcp,
        exact_m.mass.reciprocal(),
    );
    let s_e1 = spec_trace_state_after(lines, ctx, init, k4 + 1);
    let v_e1 = ideal_after(lines, ctx, init, k4 + 1)->Some_0;
    let rcp_w = s_e1.f[mp.inv_f.id as int]->Some_0;
    assert(res_rcp.allows(rcp_w));

    let mul_inst = lines[mp.p2_hdr as int + 37]->Inst_inst;
    let res_mul = mul_rn_f32(l.target_arch, num_w, rcp_w);
    assert(spec_scalar_result(mul_inst, l.target_arch, s_e1) == Ok(res_mul)) by {
        reveal(spec_scalar_result);
        if mp.ep_mul_comm {
            let xa = verimath_model::rounding::binary_value(Storage::F32, num_w);
            let xb = verimath_model::rounding::binary_value(Storage::F32, rcp_w);
            reveal(verimath_model::number::rat_mul);
            lemma_mul_is_commutative(xb.num, xa.num);
            lemma_mul_is_commutative(xb.den as int, xa.den as int);
            assert(verimath_model::number::rat_mul(xb, xa) == verimath_model::number::rat_mul(
                xa,
                xb,
            ));
            broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

        }
    }
    assert(ideal_transfer(mul_inst, s_e1, v_e1) == Some(write_ideal_reg(v_e1, mp.res_f, Some(y))))
        by {
        reveal(Cut::div);
        verimath_check::model_proofs::analysis::ring::lemma_mul(
            exact_m.numerator,
            exact_m.mass.reciprocal(),
        );
        assert(exact_m.numerator.div(exact_m.mass) == y);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k4 + 1,
        s_e1,
        v_e1,
        ev_ep,
        mul_inst,
        mp.res_f,
        res_mul,
        y,
    );
    let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
    assert(bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)) by {
        reveal(bf16_rounding_ok);
    }
}

/// Isolated output-cell bounds for the epilogue BF16 store.
proof fn lemma_epilogue_cell_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            &&& verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output])
            &&& 0 <= o_addr && o_addr + 2 <= 18446744073709551616 && o_addr % 2 == 0
            &&& !verimath_model::opspec::semantics::protected_location(
                s,
                ms.o_buf as int,
                seq![r.output],
            )
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16
        }),
{
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    lemma_vector_shape(s, inp, ms.o_buf as int);
    lemma_vector_index(s, inp, ms.o_buf as int, r.output);
    assert(verikernel_model::effects::f32_cell(s, inp, ms.o_buf, seq![r.output]));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.o_buf,
        seq![r.output],
    );
    assert(!verimath_model::opspec::semantics::protected_location(
        s,
        ms.o_buf as int,
        seq![r.output],
    ));
    assert(verimath_model::opspec::expr::buffer_dtype_at(s, ms.o_buf as int) == Storage::Bf16);
}

/// Epilogue part 2 (2 steps): `st.global.bf16` + `ret`.
proof fn lemma_epilogue_store(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k4: nat,
    s_e2: ThreadState,
    v_e2: IdealValues,
    ev_ep: Seq<MemoryEvent>,
    t: nat,
    y: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        spec_state_well_formed(s_e2),
        s_e2.pc == mp.p2_hdr + 38,
        s_e2.rd.len() == p.reg_rd_count && s_e2.f.len() == p.reg_f_count && s_e2.h.len()
            == p.reg_h_count,
        s_e2.mem == mem,
        v_e2.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            &&& s_e2.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& s_e2.f[mp.res_f.id as int] is Some
            &&& ideal_reg(s_e2, v_e2, mp.res_f) == Some(y)
            &&& bf16_rounding_ok(l.target_arch, s_e2.f[mp.res_f.id as int]->Some_0, y, ms.abs_tol)
        }),
        next_prefix(kernel_lines(p), ctx, init, k4 + 2, s_e2),
        ideal_after(kernel_lines(p), ctx, init, k4 + 2) == Some(v_e2),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k4 + 2) == ev_ep,
        cells::accesses_allowed(s, inp, ctx, ev_ep),
        forall|ei: int| 0 <= ei < ev_ep.len() ==> !(#[trigger] ev_ep[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let n = k4 + 3;
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let evs = spec_collect_trace_events(lines, ctx, init, n);
            let r = ms.geom.row_at(l, t);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            let b_word = element::load(Storage::Bf16, end.mem, o_addr);
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
            &&& spec_trace_events(lines, ctx, init, n, evs)
            &&& cells::accesses_allowed(s, inp, ctx, evs)
            &&& evs.len() > 0
            &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
            &&& evs.last().is_write
            &&& evs.last().addr == o_addr
            &&& evs.last().width == 2
            &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
            &&& u == Some(
                IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
            )
            &&& Storage::Bf16.finite(b_word)
            &&& 0 <= b_word < 65536
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    hide(acc_inv);
    reveal(MatchedProgram::valid_epilogue);
    reveal(bf16_rounding_ok);
    lemma_epilogue_cell_facts(s, l, ms, inp, ctx, mem, t);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let q_w = s_e2.f[mp.res_f.id as int]->Some_0;
    let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
    lemma_step_st_bf16(
        lines,
        ctx,
        init,
        k4 + 2,
        s_e2,
        v_e2,
        ev_ep,
        mp.o_addr,
        mp.res_f,
        mp.st_h,
        o_addr,
        q_w,
        y,
    );
    let s_e3 = spec_trace_state_after(lines, ctx, init, k4 + 3);
    let ev_e3 = spec_collect_trace_events(lines, ctx, init, k4 + 3);
    assert(cells::accesses_allowed(s, inp, ctx, ev_e3)) by {
        reveal(cells::accesses_allowed);
        assert(cells::permitted_at(s, inp, ctx, ev_e3.last(), ms.o_buf, seq![r.output]));
    }
    lemma_step_ret(lines, ctx, init, k4 + 3, s_e3);
}

/// Execute the 4-step epilogue (`rcp` + `mul` + `st.bf16` + `ret`).
proof fn lemma_epilogue_run(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k4: nat,
    s_ep: ThreadState,
    v_ep: IdealValues,
    ev_ep: Seq<MemoryEvent>,
    t: nat,
    k_star: int,
    m_ideal: Cut,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
        0 <= k_star < ms.geom.time,
        m_ideal.wf(),
        spec_state_well_formed(s_ep),
        s_ep.pc == mp.p2_hdr + 36,
        s_ep.rd.len() == p.reg_rd_count && s_ep.f.len() == p.reg_f_count && s_ep.h.len()
            == p.reg_h_count,
        s_ep.mem == mem,
        v_ep.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            let exact_m = xs.fold(0, ms.geom.time as int, m_ideal);
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& s_ep.rd[mp.o_addr.id as int] == Some(element::at(s, ctx, ms.o_buf, seq![r.output]))
            &&& s_ep.f[mp.num_f.id as int] is Some
            &&& s_ep.f[mp.mass_f.id as int] is Some
            &&& acc_inv(
                l.target_arch,
                ms.geom.time,
                xs,
                sh,
                k_star,
                ms.geom.time as int,
                s_ep.f[mp.num_f.id as int]->Some_0,
                s_ep.f[mp.mass_f.id as int]->Some_0,
            )
            &&& ideal_reg(s_ep, v_ep, mp.num_f) == Some(exact_m.numerator)
            &&& ideal_reg(s_ep, v_ep, mp.mass_f) == Some(exact_m.mass)
        }),
        next_prefix(kernel_lines(p), ctx, init, k4, s_ep),
        ideal_after(kernel_lines(p), ctx, init, k4) == Some(v_ep),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k4) == ev_ep,
        cells::accesses_allowed(s, inp, ctx, ev_ep),
        forall|ei: int| 0 <= ei < ev_ep.len() ==> !(#[trigger] ev_ep[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let n = k4 + 3;
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let evs = spec_collect_trace_events(lines, ctx, init, n);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            let b_word = element::load(Storage::Bf16, end.mem, o_addr);
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
            &&& spec_trace_events(lines, ctx, init, n, evs)
            &&& cells::accesses_allowed(s, inp, ctx, evs)
            &&& evs.len() > 0
            &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
            &&& evs.last().is_write
            &&& evs.last().addr == o_addr
            &&& evs.last().width == 2
            &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
            &&& u == Some(
                IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
            )
            &&& Storage::Bf16.finite(b_word)
            &&& 0 <= b_word < 65536
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs_spec = ms.inputs().samples(e, r);
    let exact0 = xs_spec.fold(0, ms.geom.time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    lemma_epilogue_div(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k4,
        s_ep,
        v_ep,
        ev_ep,
        t,
        k_star,
        m_ideal,
    );
    let s_e2 = spec_trace_state_after(lines, ctx, init, k4 + 2);
    let v_e2 = ideal_after(lines, ctx, init, k4 + 2)->Some_0;
    lemma_epilogue_store(s, l, ms, p, mp, inp, ctx, mem, init, k4, s_e2, v_e2, ev_ep, t, y);
}

/// Isolated setup facts for `lemma_thread_run`.
proof fn lemma_thread_run_setup(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
) -> (k_star: int)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let dots = row_dots(s, inp, ms, r);
            let scores = row_scores(inp, ms, l.target_arch, r);
            let active = row_active(ms, r);
            let vw = row_v_words(inp, ms, r);
            let sh = make_shift(l.target_arch, scores, active);
            let xs = make_samples(dots, active, vw);
            &&& 0 <= k_star < ms.geom.time
            &&& active[k_star] && flushed_zero_at(sh, k_star)
            &&& acc_inv(l.target_arch, ms.geom.time, xs, sh, k_star, 0, 0int, 0int)
            &&& Cut::point(Storage::F32.decode(0xc180_0000)).wf()
            &&& sh.prefix(0) == 0xc180_0000int
        }),
{
    lemma_thread_row(ms.geom, l, t);
    lemma_row_samples_eq(s, l, ms, inp, t);
    let r = ms.geom.row_at(l, t);
    let dots = row_dots(s, inp, ms, r);
    let scores = row_scores(inp, ms, l.target_arch, r);
    let active = row_active(ms, r);
    let vw = row_v_words(inp, ms, r);
    let sh = make_shift(l.target_arch, scores, active);
    lemma_shift_ready(l.target_arch, active, dots, scores);
    let k_star = crate::model_proofs::hardware_envelope::shift::lemma_shift(sh, 32real);
    lemma_acc_init(l.target_arch, ms.geom.time, dots, scores, active, vw, k_star);
    lemma_point(Storage::F32.decode(0xc180_0000));
    k_star
}

/// Complete single-thread execution proof for any thread `t < grid_threads(l)`.
pub(super) proof fn lemma_thread_run(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    mp: &MatchedProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        mp.valid(s, p, ms, kernel_lines(p)),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let n = mp.total_steps(ms.geom.time);
            let end = spec_trace_state_after(lines, ctx, init, n);
            let u = ideal_after(lines, ctx, init, n);
            let evs = spec_collect_trace_events(lines, ctx, init, n);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = ms.inputs().samples(e, r);
            let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let o_addr = element::at(s, ctx, ms.o_buf, seq![r.output]);
            let b_word = element::load(Storage::Bf16, end.mem, o_addr);
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end))
            &&& spec_trace_events(lines, ctx, init, n, evs)
            &&& cells::accesses_allowed(s, inp, ctx, evs)
            &&& evs.len() > 0
            &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
            &&& evs.last().is_write
            &&& evs.last().addr == o_addr
            &&& evs.last().width == 2
            &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
            &&& u == Some(
                IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
            )
            &&& Storage::Bf16.finite(b_word)
            &&& 0 <= b_word < 65536
            &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                Cut::point(real_dy(ms.abs_tol)),
            )
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(prologue_exec_spec);
    hide(between_exec_spec);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let k_star = lemma_thread_run_setup(s, l, ms, inp, ctx, mem, t);

    // 1. Prologue (0 .. p1_hdr)
    assert(prologue_exec_spec(ms, s.domain.buffers@.len(), p, lines, mp.p1_hdr as nat) is Some) by {
        reveal(MatchedProgram::valid_prologue);
    }
    lemma_prologue(s, l, ms, p, inp, ctx, mem, t, mp.p1_hdr as nat);
    let s_p1 = spec_trace_state_after(lines, ctx, init, mp.p1_hdr as nat);
    let v_p1 = ideal_after(lines, ctx, init, mp.p1_hdr as nat)->Some_0;
    assert(cells::accesses_allowed(s, inp, ctx, Seq::<MemoryEvent>::empty())) by {
        reveal(cells::accesses_allowed);
    }
    let m0 = Cut::point(Storage::F32.decode(0xc180_0000));
    assert(s_p1.rd[mp.k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
        && s_p1.rd[mp.v_ptr.id as int] == Some(ctx.params_u64[ms.v_buf] as int)
        && s_p1.rd[mp.q_row.id as int] == Some(
        element::at(s, ctx, ms.q_buf, seq![ms.geom.row_at(l, t).query() * 128]),
    ) && s_p1.rd[mp.o_addr.id as int] == Some(
        element::at(s, ctx, ms.o_buf, seq![ms.geom.row_at(l, t).output]),
    ) && s_p1.rd[mp.comp.id as int] == Some(ms.geom.row_at(l, t).component() * 2)
        && s_p1.r[mp.i_r.id as int] == Some(ms.geom.row_at(l, t).i())
        && s_p1.r[mp.group_r.id as int] == Some(ms.geom.row_at(l, t).group())
        && s_p1.r[mp.width_r.id as int] == Some(128) && s_p1.r[mp.end_r.id as int] == Some(
        ms.geom.time as int,
    ) && s_p1.r[mp.j1_r.id as int] == Some(0) && s_p1.f[mp.max_f.id as int] == Some(0xc180_0000int)
        && ideal_reg(s_p1, v_p1, mp.max_f) == Some(m0)) by {
        reveal(MatchedProgram::valid_prologue);
        lemma_prologue_facts(s, l, ms, inp, ctx, mem, t);
        let (pr, prd, pf) = prologue_exec_spec(
            ms,
            s.domain.buffers@.len(),
            p,
            lines,
            mp.p1_hdr as nat,
        )->Some_0;
        assert(prd[mp.k_ptr.id as int] == Some(SymU64::Param(ms.k_buf)));
        assert(prd[mp.v_ptr.id as int] == Some(SymU64::Param(ms.v_buf)));
        assert(prd[mp.q_row.id as int] == Some(SymU64::QRow));
        assert(prd[mp.o_addr.id as int] == Some(SymU64::OAddr));
        assert(prd[mp.comp.id as int] == Some(SymU64::CompBytes));
        assert(pr[mp.i_r.id as int] == Some(SymU32::I));
        assert(pr[mp.group_r.id as int] == Some(SymU32::Group));
        assert(pr[mp.width_r.id as int] == Some(SymU32::Const(128)));
        assert(pr[mp.end_r.id as int] == Some(SymU32::Const(ms.geom.time)));
        assert(pr[mp.j1_r.id as int] == Some(SymU32::Const(0)));
        assert(pf[mp.max_f.id as int] == Some(0xc180_0000u32));
    }

    // 2. Pass 1 (1426 * time + 4 steps)
    let k1 = mp.p1_hdr as nat;
    let m_ideal = lemma_pass1_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k1,
        s_p1,
        v_p1,
        Seq::empty(),
        t,
        0,
        m0,
    );
    let k2 = k1 + (1426nat * (ms.geom.time as nat) + 4nat);
    let s_b = spec_trace_state_after(lines, ctx, init, k2);
    let v_b = ideal_after(lines, ctx, init, k2)->Some_0;
    let ev_b = spec_collect_trace_events(lines, ctx, init, k2);

    // 3. Between Pass 1 & Pass 2
    let b_len = (mp.p2_hdr - (mp.p1_hdr + 27)) as nat;
    assert(between_exec_spec(
        p,
        lines,
        (mp.p1_hdr + 27) as nat,
        b_len,
        mp.i_r,
        mp.group_r,
        mp.width_r,
        mp.end_r,
        mp.max_f,
    ) is Some) by {
        reveal(MatchedProgram::valid_between);
    }
    lemma_between(s, l, ms, p, mp, ctx, mem, init, k2, s_b, v_b, ev_b, b_len);
    let k3 = k2 + b_len;
    let s_p2 = spec_trace_state_after(lines, ctx, init, k3);
    let v_p2 = ideal_after(lines, ctx, init, k3)->Some_0;
    assert(s_p2.r[mp.j2_r.id as int] == Some(0) && s_p2.f[mp.num_f.id as int] == Some(0int)
        && s_p2.f[mp.mass_f.id as int] == Some(0int) && ideal_reg(s_p2, v_p2, mp.num_f) == Some(
        Cut::point(0real),
    ) && ideal_reg(s_p2, v_p2, mp.mass_f) == Some(Cut::point(0real))) by {
        reveal(MatchedProgram::valid_between);
    }

    // 4. Pass 2 (1435 * time + 4 steps)
    lemma_pass2_induct(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k3,
        s_p2,
        v_p2,
        ev_b,
        t,
        0,
        k_star,
        m_ideal,
    );
    let k4 = k3 + (1435nat * (ms.geom.time as nat) + 4nat);
    let s_ep = spec_trace_state_after(lines, ctx, init, k4);
    let v_ep = ideal_after(lines, ctx, init, k4)->Some_0;
    let ev_ep = spec_collect_trace_events(lines, ctx, init, k4);

    // 5. Epilogue (3 steps + Ret)
    lemma_epilogue_run(
        s,
        l,
        ms,
        p,
        mp,
        inp,
        ctx,
        mem,
        init,
        k4,
        s_ep,
        v_ep,
        ev_ep,
        t,
        k_star,
        m_ideal,
    );
}

} // verus!
