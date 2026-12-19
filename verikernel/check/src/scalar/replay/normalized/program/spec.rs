//! Symbolic register values, matched-program specification, and row invariants.
use super::super::dot::*;
use super::super::error::*;
use super::super::geometry::*;
use super::super::spec::*;
use super::super::steps::*;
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
pub(in super::super) enum SymU32 {
    Const(u32),
    Cta,
    Tid,
    Head,
    I,
    Group,
    Query,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in super::super) enum SymU64 {
    Param(u32),
    QueryRowBytes,
    CompBytes,
    QRow,
    ORow,
    OAddr,
}

pub(in super::super) open spec fn eval_sym_u32(v: SymU32, g: Geometry, c: ThreadCoords) -> int {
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

pub(in super::super) open spec fn eval_sym_u64(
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

pub(in super::super) open spec fn sym_u64_valid(v: SymU64, n_bufs: nat) -> bool {
    match v {
        SymU64::Param(b) => (b as nat) < n_bufs,
        _ => true,
    }
}

pub(in super::super) open spec fn prologue_step_spec(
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

pub(in super::super) open spec fn prologue_exec_spec(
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

pub(in super::super) open spec fn between_step_spec(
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

pub(in super::super) open spec fn between_exec_spec(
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
pub(in super::super) struct MatchedProgram {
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
    pub(in super::super) open spec fn p1_loop(&self) -> CountedLoop {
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

    pub(in super::super) open spec fn p2_loop(&self) -> CountedLoop {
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

    pub(in super::super) open spec fn total_steps(&self, time: u32) -> nat {
        let p1_steps = 1426nat * (time as nat) + 4nat;
        let between_steps = (self.p2_hdr - (self.p1_hdr + 27)) as nat;
        let p2_steps = 1435nat * (time as nat) + 4nat;
        (self.p1_hdr as nat) + p1_steps + between_steps + p2_steps + 3nat
    }

    pub(in super::super) open spec fn live_r_between(&self, id: u32) -> bool {
        id == self.i_r.id || id == self.group_r.id || id == self.width_r.id || id == self.end_r.id
    }

    pub(in super::super) open spec fn live_rd(&self, id: u32) -> bool {
        id == self.k_ptr.id || id == self.v_ptr.id || id == self.q_row.id || id == self.o_addr.id
            || id == self.comp.id
    }

    pub(in super::super) open spec fn valid_regs(&self, p: &KernelProgram) -> bool {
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
    pub(in super::super) open spec fn valid_prologue(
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
    pub(in super::super) open spec fn valid_pass1(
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
    pub(in super::super) open spec fn valid_between(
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
    pub(in super::super) open spec fn valid_pass2(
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
    pub(in super::super) open spec fn valid_epilogue(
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

    pub(in super::super) open spec fn valid(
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

/// Canonical per-row `Shift` and `Samples` driven by `canonical_score` and input `V`.
pub(in super::super) open spec fn row_dots(
    s: &OpSpec,
    inp: &InputState,
    ms: &MatchedSpec,
    r: Row,
) -> Seq<real> {
    let e = score::environment(s, inp, r);
    Seq::new(ms.geom.time as nat, |j: int| ms.inputs().dot(e, r, j).x)
}

pub(in super::super) open spec fn row_scores(
    inp: &InputState,
    ms: &MatchedSpec,
    arch: TargetArch,
    r: Row,
) -> Seq<int> {
    Seq::new(ms.geom.time as nat, |j: int| canonical_score(inp, ms, arch, r, j))
}

pub(in super::super) open spec fn row_active(ms: &MatchedSpec, r: Row) -> Seq<bool> {
    Seq::new(ms.geom.time as nat, |j: int| j <= r.i())
}

pub(in super::super) open spec fn row_v_words(inp: &InputState, ms: &MatchedSpec, r: Row) -> Seq<
    int,
> {
    Seq::new(
        ms.geom.time as nat,
        |j: int| old_bits(inp, ms.v_buf as int, seq![r.position(j)]) * 65536,
    )
}

pub(super) proof fn lemma_row_samples_eq(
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

#[verifier::opaque]
pub(in super::super) open spec fn weight_word_ok(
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
pub(in super::super) open spec fn bf16_rounding_ok(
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

pub(in super::super) open spec fn flushed_zero_at(sh: Shift, k_star: int) -> bool {
    verikernel_model::hardware::scalar::envelope::flushed(sh.argument(k_star)).num == 0
}

} // verus!
