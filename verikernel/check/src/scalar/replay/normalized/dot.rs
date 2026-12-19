//! O(1) inductive verification of the 128-element BF16 scaled inner product +
//! causal mask predicate (`DotBlock`) shared by Pass 1 and Pass 2.
use super::geometry::*;
use super::spec::*;
use super::steps::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::hardware::scalar::inner_product::{self as hw_ip, scale, *};
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, CoreLaunch, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::model_proofs::opspec::grouped::*;
use verimath_model::analysis::{addition, ring, *};
use verimath_model::opspec::expr::inner_product::indexed;
use verimath_model::opspec::expr::weighted::application::grouped::{score, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Fixed dynamic step count of one `DotBlock` execution:
/// 5 setup + (128 * 11 + 4) inner loop + 2 post = 1419 steps.
pub(super) open spec fn dot_steps() -> nat {
    1419nat
}

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub(super) struct DotBlock {
    pub start_pc: usize,
    pub inner_lbl: u32,
    pub key_r: Reg32,
    pub d_r: Reg32,
    pub koff_rd: Reg64,
    pub krow_rd: Reg64,
    pub doff_rd: Reg64,
    pub qaddr_rd: Reg64,
    pub kaddr_rd: Reg64,
    pub krow_comm: bool,
    pub qaddr_comm: bool,
    pub kaddr_comm: bool,
    pub q_f: RegF32,
    pub k_f: RegF32,
    pub dot_f: RegF32,
    pub score_f: RegF32,
    pub q_h: Reg16,
    pub k_h: Reg16,
    pub inner_cond: Pred,
    pub mask_p: Pred,
    pub fma_comm: bool,
}

impl DotBlock {
    pub(super) open spec fn inner_loop(&self) -> CountedLoop {
        CountedLoop {
            header: (self.start_pc + 5) as nat,
            latch: (self.start_pc + 14) as nat,
            label: self.inner_lbl,
            iv: self.d_r,
            limit: Reg32 { id: 0 },  // placeholder; caller supplies `width_r`
            cond_pred: self.inner_cond,
            step: 1,
        }
    }

    pub(super) open spec fn inner_loop_with(&self, width_r: Reg32) -> CountedLoop {
        CountedLoop {
            header: (self.start_pc + 5) as nat,
            latch: (self.start_pc + 14) as nat,
            label: self.inner_lbl,
            iv: self.d_r,
            limit: width_r,
            cond_pred: self.inner_cond,
            step: 1,
        }
    }

    pub(super) open spec fn writes_r(&self, id: u32) -> bool {
        id == self.key_r.id || id == self.d_r.id
    }

    pub(super) open spec fn writes_rd(&self, id: u32) -> bool {
        id == self.koff_rd.id || id == self.krow_rd.id || id == self.doff_rd.id || id
            == self.qaddr_rd.id || id == self.kaddr_rd.id
    }

    pub(super) open spec fn writes_f(&self, id: u32) -> bool {
        id == self.q_f.id || id == self.k_f.id || id == self.dot_f.id || id == self.score_f.id
    }

    pub(super) open spec fn valid(
        &self,
        lines: Seq<FlatPtxLine>,
        p: &KernelProgram,
        time: u32,
        group_r: Reg32,
        j_r: Reg32,
        i_r: Reg32,
        width_r: Reg32,
        k_ptr: Reg64,
        q_row: Reg64,
    ) -> bool {
        let pc = self.start_pc as int;
        &&& self.start_pc + 19 <= lines.len()
        &&& self.inner_lbl < u32::MAX
        &&& group_r.id < p.reg_r_count && j_r.id < p.reg_r_count
        &&& i_r.id < p.reg_r_count && width_r.id < p.reg_r_count
        &&& k_ptr.id < p.reg_rd_count && q_row.id < p.reg_rd_count
        &&& self.key_r.id < p.reg_r_count && self.d_r.id < p.reg_r_count
        &&& self.koff_rd.id < p.reg_rd_count && self.krow_rd.id < p.reg_rd_count
        &&& self.doff_rd.id < p.reg_rd_count && self.qaddr_rd.id < p.reg_rd_count
        &&& self.kaddr_rd.id < p.reg_rd_count
        &&& self.q_f.id < p.reg_f_count && self.k_f.id < p.reg_f_count
        &&& self.dot_f.id < p.reg_f_count && self.score_f.id < p.reg_f_count
        &&& self.q_h.id < p.reg_h_count && self.k_h.id < p.reg_h_count
        &&& self.inner_cond.id < p.reg_p_count && self.mask_p.id
            < p.reg_p_count
        // Non-aliasing invariants within the dot block
        &&& !self.writes_r(group_r.id) && !self.writes_r(j_r.id)
        &&& !self.writes_r(i_r.id) && !self.writes_r(width_r.id)
        &&& self.d_r.id != self.key_r.id
        &&& !self.writes_rd(k_ptr.id) && !self.writes_rd(q_row.id)
        &&& self.doff_rd.id != self.krow_rd.id
        &&& self.qaddr_rd.id != self.doff_rd.id && self.qaddr_rd.id != self.krow_rd.id
        &&& self.kaddr_rd.id != self.krow_rd.id
        &&& self.q_f.id != self.dot_f.id && self.k_f.id != self.dot_f.id && self.q_f.id
            != self.k_f.id
        // Exact 19-line structure
        &&& lines[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 {
                dst_r: self.key_r,
                a_r: group_r,
                b_u32: U32Operand::Imm { val: time },
                c_r: j_r,
            },
        })
        &&& lines[pc + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.koff_rd,
                lhs_r: self.key_r,
                rhs_u32: U32Operand::Imm { val: 256 },
            },
        })
        &&& lines[pc + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.krow_rd,
                lhs_rd: if self.krow_comm {
                    self.koff_rd
                } else {
                    k_ptr
                },
                rhs_rd: if self.krow_comm {
                    k_ptr
                } else {
                    self.koff_rd
                },
            },
        })
        &&& lines[pc + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: self.d_r, src_u32: U32Operand::Imm { val: 0 } },
        })
        &&& lines[pc + 4] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: self.dot_f, src_f32: F32Operand::Bits { bits: 0 } },
        })
        &&& loop_layout(lines, self.inner_loop_with(width_r))
        &&& lines[pc + 8] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.doff_rd,
                lhs_r: self.d_r,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& lines[pc + 9] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.qaddr_rd,
                lhs_rd: if self.qaddr_comm {
                    self.doff_rd
                } else {
                    q_row
                },
                rhs_rd: if self.qaddr_comm {
                    q_row
                } else {
                    self.doff_rd
                },
            },
        })
        &&& lines[pc + 10] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.q_f,
                tmp_h: self.q_h,
                addr_rd: self.qaddr_rd,
            },
        })
        &&& lines[pc + 11] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.kaddr_rd,
                lhs_rd: if self.kaddr_comm {
                    self.doff_rd
                } else {
                    self.krow_rd
                },
                rhs_rd: if self.kaddr_comm {
                    self.krow_rd
                } else {
                    self.doff_rd
                },
            },
        })
        &&& lines[pc + 12] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.k_f,
                tmp_h: self.k_h,
                addr_rd: self.kaddr_rd,
            },
        })
        &&& lines[pc + 13] == (FlatPtxLine::Inst {
            inst: KernelInst::FmaRnF32 {
                dst_f: self.dot_f,
                a_f: if self.fma_comm {
                    self.k_f
                } else {
                    self.q_f
                },
                b_f: if self.fma_comm {
                    self.q_f
                } else {
                    self.k_f
                },
                c_f: self.dot_f,
            },
        })
        &&& lines[pc + 17] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.score_f,
                lhs_f: self.dot_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvSqrt { n: 128 },
                    bits: 0x3db5_04f3,
                },
            },
        })
        &&& lines[pc + 18] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: self.mask_p,
                op: CmpOp::Gt,
                lhs_r: j_r,
                rhs_u32: U32Operand::Reg { reg: i_r },
            },
        })
    }
}

pub(super) fn match_dot(
    lines: &Vec<FlatPtxLine>,
    p: &KernelProgram,
    pc: usize,
    time: u32,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
) -> (out: Option<DotBlock>)
    ensures
        out is Some ==> out->Some_0.start_pc == pc && out->Some_0.valid(
            lines@,
            p,
            time,
            group_r,
            j_r,
            i_r,
            width_r,
            k_ptr,
            q_row,
        ),
{
    if pc > lines.len() || lines.len() - pc < 19 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: key_r,
            a_r,
            b_u32: U32Operand::Imm { val: b_time },
            c_r,
        },
    } = lines[pc] else {
        return None;
    };
    if a_r.id != group_r.id || b_time != time || c_r.id != j_r.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MulWideU32 {
            dst_rd: koff_rd,
            lhs_r: mw_lhs,
            rhs_u32: U32Operand::Imm { val: stride },
        },
    } = lines[pc + 1] else {
        return None;
    };
    if mw_lhs.id != key_r.id || stride != 256 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: krow_rd, lhs_rd: kr_l, rhs_rd: kr_r },
    } = lines[pc + 2] else {
        return None;
    };
    let krow_comm = if kr_l.id == k_ptr.id && kr_r.id == koff_rd.id {
        false
    } else if kr_l.id == koff_rd.id && kr_r.id == k_ptr.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: d_r, src_u32: U32Operand::Imm { val: d0 } },
    } = lines[pc + 3] else {
        return None;
    };
    if d0 != 0 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: dot_f, src_f32: F32Operand::Bits { bits: b0 } },
    } = lines[pc + 4] else {
        return None;
    };
    if b0 != 0 {
        return None;
    }
    let FlatPtxLine::Label { id: inner_lbl } = lines[pc + 5] else { return None };
    if inner_lbl == u32::MAX {
        return None;
    }
    let inner_exit = inner_lbl + 1;
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: inner_cond,
            op: CmpOp::Lt,
            lhs_r: cmp_l,
            rhs_u32: U32Operand::Reg { reg: cmp_r },
        },
    } = lines[pc + 6] else {
        return None;
    };
    if cmp_l.id != d_r.id || cmp_r.id != width_r.id {
        return None;
    }
    let FlatPtxLine::BranchIf { pred: br_p, negated: true, target_label: br_t } = lines[pc
        + 7] else {
        return None;
    };
    if br_p.id != inner_cond.id || br_t != inner_exit {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MulWideU32 {
            dst_rd: doff_rd,
            lhs_r: do_l,
            rhs_u32: U32Operand::Imm { val: do_s },
        },
    } = lines[pc + 8] else {
        return None;
    };
    if do_l.id != d_r.id || do_s != 2 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: qaddr_rd, lhs_rd: qa_l, rhs_rd: qa_r },
    } = lines[pc + 9] else {
        return None;
    };
    let qaddr_comm = if qa_l.id == q_row.id && qa_r.id == doff_rd.id {
        false
    } else if qa_l.id == doff_rd.id && qa_r.id == q_row.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 { dst_f: q_f, tmp_h: q_h, addr_rd: ql_a },
    } = lines[pc + 10] else {
        return None;
    };
    if ql_a.id != qaddr_rd.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64 { dst_rd: kaddr_rd, lhs_rd: ka_l, rhs_rd: ka_r },
    } = lines[pc + 11] else {
        return None;
    };
    let kaddr_comm = if ka_l.id == krow_rd.id && ka_r.id == doff_rd.id {
        false
    } else if ka_l.id == doff_rd.id && ka_r.id == krow_rd.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 { dst_f: k_f, tmp_h: k_h, addr_rd: kl_a },
    } = lines[pc + 12] else {
        return None;
    };
    if kl_a.id != kaddr_rd.id {
        return None;
    }
    let FlatPtxLine::Inst { inst: KernelInst::FmaRnF32 { dst_f: fma_d, a_f, b_f, c_f } } = lines[pc
        + 13] else {
        return None;
    };
    if fma_d.id != dot_f.id || c_f.id != dot_f.id {
        return None;
    }
    let fma_comm = if a_f.id == q_f.id && b_f.id == k_f.id {
        false
    } else if a_f.id == k_f.id && b_f.id == q_f.id {
        true
    } else {
        return None;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: inc_d,
            lhs_r: inc_l,
            rhs_u32: U32Operand::Imm { val: inc_s },
        },
    } = lines[pc + 14] else {
        return None;
    };
    if inc_d.id != d_r.id || inc_l.id != d_r.id || inc_s != 1 {
        return None;
    }
    let FlatPtxLine::Branch { target_label: back } = lines[pc + 15] else { return None };
    let FlatPtxLine::Label { id: ex_lbl } = lines[pc + 16] else { return None };
    if back != inner_lbl || ex_lbl != inner_exit {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MulRnF32 {
            dst_f: score_f,
            lhs_f: sc_l,
            rhs_f32: F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, bits: 0x3db5_04f3 },
        },
    } = lines[pc + 17] else {
        return None;
    };
    if sc_l.id != dot_f.id {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: mask_p,
            op: CmpOp::Gt,
            lhs_r: m_l,
            rhs_u32: U32Operand::Reg { reg: m_r },
        },
    } = lines[pc + 18] else {
        return None;
    };
    if m_l.id != j_r.id || m_r.id != i_r.id {
        return None;
    }
    // Bounds & non-aliasing checks

    if group_r.id >= p.reg_r_count || j_r.id >= p.reg_r_count || i_r.id >= p.reg_r_count
        || width_r.id >= p.reg_r_count || k_ptr.id >= p.reg_rd_count || q_row.id >= p.reg_rd_count
        || key_r.id >= p.reg_r_count || d_r.id >= p.reg_r_count || koff_rd.id >= p.reg_rd_count
        || krow_rd.id >= p.reg_rd_count || doff_rd.id >= p.reg_rd_count || qaddr_rd.id
        >= p.reg_rd_count || kaddr_rd.id >= p.reg_rd_count || q_f.id >= p.reg_f_count || k_f.id
        >= p.reg_f_count || dot_f.id >= p.reg_f_count || score_f.id >= p.reg_f_count || q_h.id
        >= p.reg_h_count || k_h.id >= p.reg_h_count || inner_cond.id >= p.reg_p_count || mask_p.id
        >= p.reg_p_count {
        return None;
    }
    if group_r.id == key_r.id || group_r.id == d_r.id || j_r.id == key_r.id || j_r.id == d_r.id
        || i_r.id == key_r.id || i_r.id == d_r.id || width_r.id == key_r.id || width_r.id == d_r.id
        || d_r.id == key_r.id || k_ptr.id == koff_rd.id || k_ptr.id == krow_rd.id || k_ptr.id
        == doff_rd.id || k_ptr.id == qaddr_rd.id || k_ptr.id == kaddr_rd.id || q_row.id
        == koff_rd.id || q_row.id == krow_rd.id || q_row.id == doff_rd.id || q_row.id == qaddr_rd.id
        || q_row.id == kaddr_rd.id || doff_rd.id == krow_rd.id || qaddr_rd.id == doff_rd.id
        || qaddr_rd.id == krow_rd.id || kaddr_rd.id == krow_rd.id || q_f.id == dot_f.id || k_f.id
        == dot_f.id || q_f.id == k_f.id {
        return None;
    }
    Some(
        DotBlock {
            start_pc: pc,
            inner_lbl,
            key_r,
            d_r,
            koff_rd,
            krow_rd,
            doff_rd,
            qaddr_rd,
            kaddr_rd,
            krow_comm,
            qaddr_comm,
            kaddr_comm,
            q_f,
            k_f,
            dot_f,
            score_f,
            q_h,
            k_h,
            inner_cond,
            mask_p,
            fma_comm,
        },
    )
}

/// Pure mathematical F32 operands for row `r`, key `j`, widened from BF16 inputs.
pub(super) open spec fn dot_operands(
    inp: &InputState,
    ms: &MatchedSpec,
    r: Row,
    j: int,
) -> Operands {
    Operands {
        left: |d: int| old_bits(inp, ms.q_buf as int, seq![r.query() * 128 + d]) * 65536,
        right: |d: int| old_bits(inp, ms.k_buf as int, seq![r.key(j) * 128 + d]) * 65536,
    }
}

/// Canonical deterministic 128-element FMA accumulator history (choice-independent!).
pub(super) open spec fn dot_history(
    inp: &InputState,
    ms: &MatchedSpec,
    arch: TargetArch,
    r: Row,
    j: int,
) -> Seq<int> {
    let w = dot_operands(inp, ms, r, j);
    choose|h: Seq<int>| w.history(arch, 0, 128, h)
}

/// Canonical deterministic scaled F32 score word (shared between Pass 1 and Pass 2!).
pub(super) open spec fn canonical_score(
    inp: &InputState,
    ms: &MatchedSpec,
    arch: TargetArch,
    r: Row,
    j: int,
) -> int {
    let h = dot_history(inp, ms, arch, r, j);
    choose|y: int| mul_rn_f32(arch, h.last(), 0x3db5_04f3).allows(y)
}

/// Prove that `dot_operands` is `bounded` by `indexed::factors` and that
/// `dot_history` and `canonical_score` exist, are unique, and satisfy `scale::scaled`.
pub(super) proof fn lemma_canonical_score(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    t: nat,
    j: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        input_valid(s, inp),
        t < grid_threads(l),
        0 <= j < ms.geom.time,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let w = dot_operands(inp, ms, r, j);
            let h = dot_history(inp, ms, l.target_arch, r, j);
            let y = canonical_score(inp, ms, l.target_arch, r, j);
            &&& w.bounded(xs, 0, 128)
            &&& w.history(l.target_arch, 0, 128, h)
            &&& h.len() == 129
            &&& mul_rn_f32(l.target_arch, h.last(), 0x3db5_04f3).allows(y)
            &&& forall|z: int| #[trigger]
                mul_rn_f32(l.target_arch, h.last(), 0x3db5_04f3).allows(z) ==> z == y
            &&& scale::scaled(ms.inputs().dot(e, r, j).x, y)
            &&& abs(ms.inputs().dot(e, r, j).x) <= 128real
        }),
{
    lemma_thread_row(ms.geom, l, t);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
    let w = dot_operands(inp, ms, r, j);
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.k_buf as int);
    assert(w.bounded(xs, 0, 128)) by {
        assert forall|d: int| 0 <= d < 128 implies #[trigger] w.paired(xs, d) by {
            lemma_domains(r, j, d);
            let qi = r.query() * 128 + d;
            let ki = r.key(j) * 128 + d;
            lemma_vector_index(s, inp, ms.q_buf as int, qi);
            lemma_vector_index(s, inp, ms.k_buf as int, ki);
            lemma_vector_range(s, inp, ms.q_buf as int, qi);
            lemma_vector_range(s, inp, ms.k_buf as int, ki);
            lemma_widen_value(old_bits(inp, ms.q_buf as int, seq![qi]));
            lemma_widen_value(old_bits(inp, ms.k_buf as int, seq![ki]));
        }
    }
    let h0 = lemma_exists(l.target_arch, w, xs, 0, 128);
    assert(w.history(l.target_arch, 0, 128, h0));
    let h = dot_history(inp, ms, l.target_arch, r, j);
    assert(w.history(l.target_arch, 0, 128, h));
    let y0 = crate::model_proofs::hardware_inner_product::scale::lemma_scale(
        l.target_arch,
        w,
        xs,
        0,
        h,
    );
    let y = canonical_score(inp, ms, l.target_arch, r, j);
    assert(y == y0);
    crate::model_proofs::hardware_inner_product::inner_product::lemma_prefix(
        l.target_arch,
        w,
        xs,
        0,
        128,
        h,
    );
}

/// Isolated cell & address facts for one inner dot iteration `(j, d)`.
proof fn lemma_inner_dot_cell_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: nat,
    j: int,
    d: int,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        0 <= d < 128,
    ensures
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let w = dot_operands(inp, ms, r, j);
            let qi = r.query() * 128 + d;
            let ki = r.key(j) * 128 + d;
            let q_addr = element::at(s, ctx, ms.q_buf, seq![qi]);
            let k_addr = element::at(s, ctx, ms.k_buf, seq![ki]);
            let q_base = element::at(s, ctx, ms.q_buf, seq![r.query() * 128]);
            let k_base = element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]);
            &&& w.paired(xs, d)
            &&& 0 <= q_base && q_base + 2 * d == q_addr && q_addr + 2 <= 18446744073709551616
                && q_addr % 2 == 0
            &&& 0 <= k_base && k_base + 2 * d == k_addr && k_addr + 2 <= 18446744073709551616
                && k_addr % 2 == 0
            &&& spec_bytes_initialized(mem, q_addr, 2)
            &&& element::load(Storage::Bf16, mem, q_addr) == old_bits(
                inp,
                ms.q_buf as int,
                seq![qi],
            )
            &&& Storage::Bf16.finite(old_bits(inp, ms.q_buf as int, seq![qi]))
            &&& spec_bytes_initialized(mem, k_addr, 2)
            &&& element::load(Storage::Bf16, mem, k_addr) == old_bits(
                inp,
                ms.k_buf as int,
                seq![ki],
            )
            &&& Storage::Bf16.finite(old_bits(inp, ms.k_buf as int, seq![ki]))
            &&& verikernel_model::effects::f32_cell(s, inp, ms.q_buf, seq![qi])
            &&& verikernel_model::effects::f32_cell(s, inp, ms.k_buf, seq![ki])
            &&& verimath_model::opspec::expr::readable_buffer(s, ms.q_buf as int)
            &&& verimath_model::opspec::expr::readable_buffer(s, ms.k_buf as int)
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.q_buf as int) == Storage::Bf16
            &&& verimath_model::opspec::expr::buffer_dtype_at(s, ms.k_buf as int) == Storage::Bf16
        }),
{
    let r = ms.geom.row_at(l, t);
    let qi = r.query() * 128 + d;
    let ki = r.key(j) * 128 + d;
    lemma_thread_row(ms.geom, l, t);
    lemma_canonical_score(s, l, ms, inp, t, j);
    lemma_domains(r, j, d);
    lemma_domains(r, j, 0);
    lemma_vector_shape(s, inp, ms.q_buf as int);
    lemma_vector_shape(s, inp, ms.k_buf as int);
    lemma_vector_index(s, inp, ms.q_buf as int, qi);
    lemma_vector_index(s, inp, ms.k_buf as int, ki);
    lemma_vector_index(s, inp, ms.q_buf as int, r.query() * 128);
    lemma_vector_index(s, inp, ms.k_buf as int, r.key(j) * 128);
    lemma_vector_range(s, inp, ms.q_buf as int, qi);
    lemma_vector_range(s, inp, ms.k_buf as int, ki);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.q_buf,
        seq![qi],
    );
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        ms.k_buf,
        seq![ki],
    );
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
        ms.k_buf,
        seq![r.key(j) * 128],
    );
    assert(verikernel_model::effects::f32_cell(s, inp, ms.q_buf, seq![qi]));
    assert(verikernel_model::effects::f32_cell(s, inp, ms.k_buf, seq![ki]));
    assert(verimath_model::opspec::expr::readable_buffer(s, ms.q_buf as int));
    assert(verimath_model::opspec::expr::readable_buffer(s, ms.k_buf as int));
    assert(spec_bytes_initialized(mem, element::at(s, ctx, ms.q_buf, seq![qi]), 2));
    assert(spec_bytes_initialized(mem, element::at(s, ctx, ms.k_buf, seq![ki]), 2));
}

/// First 8 steps of one inner dot trip (`d -> d + 1`): header + Q load + K load.
proof fn lemma_inner_dot_loads(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    dot: &DotBlock,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    j: int,
    d: int,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        0 <= d < 128,
        dot.valid(kernel_lines(p), p, ms.geom.time, group_r, j_r, i_r, width_r, k_ptr, q_row),
        spec_state_well_formed(cur),
        cur.pc == dot.start_pc + 5,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        cur.r[dot.d_r.id as int] == Some(d),
        cur.r[width_r.id as int] == Some(128),
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& cur.rd[q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[dot.krow_rd.id as int] == Some(
                element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]),
            )
            &&& cur.f[dot.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(cur, v, dot.dot_f) == Some(Cut::point(xs.prefix(0, d).x))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let s6 = spec_trace_state_after(lines, ctx, init, k_step + 8);
            let u6 = ideal_after(lines, ctx, init, k_step + 8);
            let ev6 = spec_collect_trace_events(lines, ctx, init, k_step + 8);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let w = dot_operands(inp, ms, r, j);
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& next_prefix(lines, ctx, init, k_step + 8, s6)
            &&& s6.pc == dot.start_pc + 13
            &&& spec_state_well_formed(s6)
            &&& s6.r == cur.r && s6.mem == mem
            &&& s6.rd.len() == cur.rd.len() && s6.f.len() == cur.f.len()
            &&& s6.h.len() == cur.h.len() && s6.p.len() == cur.p.len()
            &&& (forall|id: int|
                0 <= id < cur.rd.len() && id != dot.doff_rd.id as int && id
                    != dot.qaddr_rd.id as int && id != dot.kaddr_rd.id as int ==> s6.rd[id]
                    == cur.rd[id])
            &&& (forall|id: int|
                0 <= id < cur.f.len() && id != dot.q_f.id as int && id != dot.k_f.id as int
                    ==> s6.f[id] == cur.f[id])
            &&& u6 is Some
            &&& u6->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != dot.q_f.id && id != dot.k_f.id ==> #[trigger] u6->Some_0.regs.get(id)
                    == v.regs.get(id))
            &&& s6.f[dot.q_f.id as int] == Some((w.left)(d))
            &&& s6.f[dot.k_f.id as int] == Some((w.right)(d))
            &&& s6.f[dot.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(s6, u6->Some_0, dot.q_f) == Some(Cut::point((xs.left)(d)))
            &&& ideal_reg(s6, u6->Some_0, dot.k_f) == Some(Cut::point((xs.right)(d)))
            &&& ideal_reg(s6, u6->Some_0, dot.dot_f) == Some(Cut::point(xs.prefix(0, d).x))
            &&& cells::accesses_allowed(s, inp, ctx, ev6)
            &&& (forall|ei: int| 0 <= ei < ev6.len() ==> !(#[trigger] ev6[ei]).is_write)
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
    let lines = kernel_lines(p);
    let cl = dot.inner_loop_with(width_r);

    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
    let w = dot_operands(inp, ms, r, j);
    let qi = r.query() * 128 + d;
    let ki = r.key(j) * 128 + d;
    let q_addr = element::at(s, ctx, ms.q_buf, seq![qi]);
    let k_addr = element::at(s, ctx, ms.k_buf, seq![ki]);
    let q_base = element::at(s, ctx, ms.q_buf, seq![r.query() * 128]);
    let k_base = element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]);

    lemma_inner_dot_cell_facts(s, l, ms, inp, ctx, mem, t, j, d);

    // Header (3 steps)
    lemma_header_enter(lines, ctx, cl, init, k_step, cur, v, events, d, 128);
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    // MulWideU32 doff = d * 2
    lemma_step_mul_wide(lines, ctx, init, k_step + 3, s1, v, events, dot.doff_rd, dot.d_r, 2, d);
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    // AddU64 qaddr = q_row + doff
    if !dot.qaddr_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 4,
            s2,
            v,
            events,
            dot.qaddr_rd,
            q_row,
            dot.doff_rd,
            q_base,
            2 * d,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 4,
            s2,
            v,
            events,
            dot.qaddr_rd,
            dot.doff_rd,
            q_row,
            2 * d,
            q_base,
        );
    }
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 5);
    // LdGlobalBf16ToF32 q_f
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k_step + 5,
        s3,
        v,
        events,
        dot.q_f,
        dot.q_h,
        dot.qaddr_rd,
        q_addr,
    );
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 6);
    let v4 = ideal_after(lines, ctx, init, k_step + 6)->Some_0;
    let ev4 = spec_collect_trace_events(lines, ctx, init, k_step + 6);
    assert(cells::accesses_allowed(s, inp, ctx, ev4)) by {
        reveal(cells::accesses_allowed);
        let e_q = ev4.last();
        assert(cells::permitted_at(s, inp, ctx, e_q, ms.q_buf, seq![qi]));
    }

    // AddU64 kaddr = krow + doff
    if !dot.kaddr_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 6,
            s4,
            v4,
            ev4,
            dot.kaddr_rd,
            dot.krow_rd,
            dot.doff_rd,
            k_base,
            2 * d,
        );
    } else {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 6,
            s4,
            v4,
            ev4,
            dot.kaddr_rd,
            dot.doff_rd,
            dot.krow_rd,
            2 * d,
            k_base,
        );
    }
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 7);
    // LdGlobalBf16ToF32 k_f
    lemma_step_ld_bf16(
        lines,
        ctx,
        init,
        k_step + 7,
        s5,
        v4,
        ev4,
        dot.k_f,
        dot.k_h,
        dot.kaddr_rd,
        k_addr,
    );
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 8);
    let v6 = ideal_after(lines, ctx, init, k_step + 8)->Some_0;
    let ev6 = spec_collect_trace_events(lines, ctx, init, k_step + 8);
    assert(cells::accesses_allowed(s, inp, ctx, ev6)) by {
        reveal(cells::accesses_allowed);
        let e_k = ev6.last();
        assert(cells::permitted_at(s, inp, ctx, e_k, ms.k_buf, seq![ki]));
    }
}

/// Last 3 steps of one inner dot trip: FMA + latch back to header.
proof fn lemma_inner_dot_fma_latch(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    dot: &DotBlock,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    s6: ThreadState,
    v6: IdealValues,
    ev6: Seq<MemoryEvent>,
    t: nat,
    j: int,
    d: int,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        0 <= d < 128,
        dot.valid(kernel_lines(p), p, ms.geom.time, group_r, j_r, i_r, width_r, k_ptr, q_row),
        spec_state_well_formed(s6),
        s6.pc == dot.start_pc + 13,
        s6.r.len() == p.reg_r_count && s6.rd.len() == p.reg_rd_count && s6.f.len() == p.reg_f_count
            && s6.h.len() == p.reg_h_count && s6.p.len() == p.reg_p_count,
        s6.mem == mem,
        v6.words == Map::<int, Cut>::empty(),
        s6.r[dot.d_r.id as int] == Some(d),
        s6.r[width_r.id as int] == Some(128),
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let w = dot_operands(inp, ms, r, j);
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& s6.f[dot.q_f.id as int] == Some((w.left)(d))
            &&& s6.f[dot.k_f.id as int] == Some((w.right)(d))
            &&& s6.f[dot.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(s6, v6, dot.q_f) == Some(Cut::point((xs.left)(d)))
            &&& ideal_reg(s6, v6, dot.k_f) == Some(Cut::point((xs.right)(d)))
            &&& ideal_reg(s6, v6, dot.dot_f) == Some(Cut::point(xs.prefix(0, d).x))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, s6),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v6),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == ev6,
    ensures
        ({
            let lines = kernel_lines(p);
            let end = spec_trace_state_after(lines, ctx, init, k_step + 3);
            let u = ideal_after(lines, ctx, init, k_step + 3);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& next_prefix(lines, ctx, init, k_step + 3, end)
            &&& end.pc == dot.start_pc + 5
            &&& spec_state_well_formed(end)
            &&& end.rd == s6.rd && end.h == s6.h && end.p == s6.p && end.mem == mem
            &&& end.r.len() == s6.r.len() && end.f.len() == s6.f.len()
            &&& end.r[dot.d_r.id as int] == Some(d + 1)
            &&& (forall|id: int|
                0 <= id < s6.r.len() && id != dot.d_r.id as int ==> end.r[id] == s6.r[id])
            &&& (forall|id: int|
                0 <= id < s6.f.len() && id != dot.dot_f.id as int ==> end.f[id] == s6.f[id])
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != dot.dot_f.id ==> #[trigger] u->Some_0.regs.get(id) == v6.regs.get(id))
            &&& end.f[dot.dot_f.id as int] == Some(h[d + 1])
            &&& ideal_reg(end, u->Some_0, dot.dot_f) == Some(Cut::point(xs.prefix(0, d + 1).x))
            &&& spec_collect_trace_events(lines, ctx, init, k_step + 3) == ev6
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    let cl = dot.inner_loop_with(width_r);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
    let w = dot_operands(inp, ms, r, j);
    let h = dot_history(inp, ms, l.target_arch, r, j);
    assert(w.bounded(xs, 0, 128) && w.history(l.target_arch, 0, 128, h) && h.len() == 129) by {
        reveal(spec_valid);
        reveal(MatchedSpec::valid);
        reveal(cells::binding);
        lemma_canonical_score(s, l, ms, inp, t, j);
    }

    let h_pre = h.take(d + 1);
    assert(w.history(l.target_arch, 0, d, h_pre)) by {
        lemma_history_take(w, l.target_arch, 0, 128, h, d);
    }
    crate::model_proofs::hardware_inner_product::inner_product::lemma_prefix(
        l.target_arch,
        w,
        xs,
        0,
        d,
        h_pre,
    );
    let next_w = lemma_next(l.target_arch, w, xs, 0, d, h[d]);
    assert(h[d + 1] == next_w) by {
        lemma_history_step(w, l.target_arch, 0, 128, h, d);
    }
    let fma_inst = lines[dot.start_pc as int + 13]->Inst_inst;
    let res = fma_rn_f32(l.target_arch, (w.left)(d), (w.right)(d), h[d]);
    assert(spec_scalar_result(fma_inst, l.target_arch, s6) == Ok(res)) by {
        reveal(spec_scalar_result);
        if dot.fma_comm {
            let xa = verimath_model::rounding::binary_value(Storage::F32, (w.left)(d));
            let xb = verimath_model::rounding::binary_value(Storage::F32, (w.right)(d));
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
    let next_cut = Cut::point(xs.prefix(0, d + 1).x);
    assert(ideal_transfer(fma_inst, s6, v6) == Some(write_ideal_reg(v6, dot.dot_f, Some(next_cut))))
        by {
        let ql = (xs.left)(d);
        let kr = (xs.right)(d);
        assert(xs.prefix(0, d + 1).x == xs.prefix(0, d).x + ql * kr);
        verimath_check::model_proofs::analysis::ring::lemma_mul_points(ql, kr);
        verimath_check::model_proofs::analysis::ring::lemma_mul_points(kr, ql);
        verimath_check::model_proofs::analysis::addition::lemma_add_points(
            ql * kr,
            xs.prefix(0, d).x,
        );
        verimath_check::model_proofs::analysis::addition::lemma_add_points(
            kr * ql,
            xs.prefix(0, d).x,
        );
        assert(kr * ql + xs.prefix(0, d).x == xs.prefix(0, d).x + ql * kr) by (nonlinear_arith);
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step,
        s6,
        v6,
        ev6,
        fma_inst,
        dot.dot_f,
        res,
        next_cut,
    );
    let s7 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    let v7 = ideal_after(lines, ctx, init, k_step + 1)->Some_0;
    assert(s7.f[dot.dot_f.id as int] == Some(h[d + 1]));

    lemma_latch_back(lines, ctx, cl, init, k_step + 1, s7, v7, ev6, d, 128);
}

/// One trip (`d -> d + 1`, 11 steps) of the inner 128-element dot loop.
proof fn lemma_inner_dot_trip(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    dot: &DotBlock,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    j: int,
    d: int,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        0 <= d < 128,
        dot.valid(kernel_lines(p), p, ms.geom.time, group_r, j_r, i_r, width_r, k_ptr, q_row),
        spec_state_well_formed(cur),
        cur.pc == dot.start_pc + 5,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        cur.r[dot.d_r.id as int] == Some(d),
        cur.r[width_r.id as int] == Some(128),
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& cur.rd[q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[dot.krow_rd.id as int] == Some(
                element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]),
            )
            &&& cur.f[dot.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(cur, v, dot.dot_f) == Some(Cut::point(xs.prefix(0, d).x))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let end = spec_trace_state_after(lines, ctx, init, k_step + 11);
            let u = ideal_after(lines, ctx, init, k_step + 11);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + 11);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& next_prefix(lines, ctx, init, k_step + 11, end)
            &&& end.pc == dot.start_pc + 5
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& end.r[dot.d_r.id as int] == Some(d + 1)
            &&& (forall|id: int|
                0 <= id < cur.r.len() && id != dot.d_r.id as int ==> end.r[id] == cur.r[id])
            &&& (forall|id: int|
                0 <= id < cur.rd.len() && id != dot.doff_rd.id as int && id
                    != dot.qaddr_rd.id as int && id != dot.kaddr_rd.id as int ==> end.rd[id]
                    == cur.rd[id])
            &&& (forall|id: int|
                0 <= id < cur.f.len() && id != dot.q_f.id as int && id != dot.k_f.id as int && id
                    != dot.dot_f.id as int ==> end.f[id] == cur.f[id])
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != dot.q_f.id && id != dot.k_f.id && id != dot.dot_f.id
                    ==> #[trigger] u->Some_0.regs.get(id) == v.regs.get(id))
            &&& end.f[dot.dot_f.id as int] == Some(h[d + 1])
            &&& ideal_reg(end, u->Some_0, dot.dot_f) == Some(Cut::point(xs.prefix(0, d + 1).x))
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(next_prefix);
    let lines = kernel_lines(p);
    lemma_inner_dot_loads(
        s,
        l,
        ms,
        p,
        dot,
        inp,
        ctx,
        mem,
        init,
        k_step,
        cur,
        v,
        events,
        t,
        j,
        d,
        group_r,
        j_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    );
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 8);
    let v6 = ideal_after(lines, ctx, init, k_step + 8)->Some_0;
    let ev6 = spec_collect_trace_events(lines, ctx, init, k_step + 8);
    lemma_inner_dot_fma_latch(
        s,
        l,
        ms,
        p,
        dot,
        inp,
        ctx,
        mem,
        init,
        k_step + 8,
        s6,
        v6,
        ev6,
        t,
        j,
        d,
        group_r,
        j_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    );
}

/// Inner 128-element loop induction (`d = 0..=128`).
proof fn lemma_inner_dot_induct(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    dot: &DotBlock,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    j: int,
    d: int,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        0 <= d <= 128,
        dot.valid(kernel_lines(p), p, ms.geom.time, group_r, j_r, i_r, width_r, k_ptr, q_row),
        spec_state_well_formed(cur),
        cur.pc == dot.start_pc + 5,
        cur.r.len() == p.reg_r_count && cur.rd.len() == p.reg_rd_count && cur.f.len()
            == p.reg_f_count && cur.h.len() == p.reg_h_count && cur.p.len() == p.reg_p_count,
        cur.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        cur.r[dot.d_r.id as int] == Some(d),
        cur.r[width_r.id as int] == Some(128),
        ({
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& cur.rd[q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
            &&& cur.rd[dot.krow_rd.id as int] == Some(
                element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]),
            )
            &&& cur.f[dot.dot_f.id as int] == Some(h[d])
            &&& ideal_reg(cur, v, dot.dot_f) == Some(Cut::point(xs.prefix(0, d).x))
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, cur),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let rem = (128 - d) as nat;
            let more = 11 * rem + 4;
            let end = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
            let h = dot_history(inp, ms, l.target_arch, r, j);
            &&& next_prefix(lines, ctx, init, k_step + more, end)
            &&& end.pc == dot.start_pc + 17
            &&& spec_state_well_formed(end)
            &&& end.r.len() == cur.r.len() && end.rd.len() == cur.rd.len()
            &&& end.f.len() == cur.f.len() && end.h.len() == cur.h.len() && end.p.len()
                == cur.p.len()
            &&& end.mem == mem
            &&& (forall|id: int|
                0 <= id < cur.r.len() && id != dot.d_r.id as int ==> end.r[id] == cur.r[id])
            &&& (forall|id: int|
                0 <= id < cur.rd.len() && id != dot.doff_rd.id as int && id
                    != dot.qaddr_rd.id as int && id != dot.kaddr_rd.id as int ==> end.rd[id]
                    == cur.rd[id])
            &&& (forall|id: int|
                0 <= id < cur.f.len() && id != dot.q_f.id as int && id != dot.k_f.id as int && id
                    != dot.dot_f.id as int ==> end.f[id] == cur.f[id])
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                id != dot.q_f.id && id != dot.k_f.id && id != dot.dot_f.id
                    ==> #[trigger] u->Some_0.regs.get(id) == v.regs.get(id))
            &&& end.f[dot.dot_f.id as int] == Some(h.last())
            &&& ideal_reg(end, u->Some_0, dot.dot_f) == Some(Cut::point(xs.prefix(0, 128).x))
            &&& cells::accesses_allowed(s, inp, ctx, ev2)
            &&& (forall|ei: int| 0 <= ei < ev2.len() ==> !(#[trigger] ev2[ei]).is_write)
        }),
    decreases 128 - d,
{
    hide(spec_valid);
    hide(MatchedSpec::valid);
    hide(cells::binding);
    hide(cells::accesses_allowed);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    let lines = kernel_lines(p);
    let cl = dot.inner_loop_with(width_r);
    if d == 128 {
        assert(dot_history(inp, ms, l.target_arch, ms.geom.row_at(l, t), j).len() == 129) by {
            reveal(spec_valid);
            reveal(MatchedSpec::valid);
            reveal(cells::binding);
            lemma_canonical_score(s, l, ms, inp, t, j);
        }
        lemma_header_exit(lines, ctx, cl, init, k_step, cur, v, events, 128, 128);
        return;
    }
    lemma_inner_dot_trip(
        s,
        l,
        ms,
        p,
        dot,
        inp,
        ctx,
        mem,
        init,
        k_step,
        cur,
        v,
        events,
        t,
        j,
        d,
        group_r,
        j_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    );
    let s8 = spec_trace_state_after(lines, ctx, init, k_step + 11);
    let v8 = ideal_after(lines, ctx, init, k_step + 11)->Some_0;
    let ev8 = spec_collect_trace_events(lines, ctx, init, k_step + 11);
    lemma_inner_dot_induct(
        s,
        l,
        ms,
        p,
        dot,
        inp,
        ctx,
        mem,
        init,
        k_step + 11,
        s8,
        v8,
        ev8,
        t,
        j,
        d + 1,
        group_r,
        j_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    );
    assert(11 + (11 * ((128 - (d + 1)) as nat) + 4) == 11 * ((128 - d) as nat) + 4);
}

proof fn lemma_history_take(w: Operands, arch: TargetArch, lo: int, end: int, h: Seq<int>, k: int)
    requires
        w.history(arch, lo, end, h),
        lo <= k <= end,
    ensures
        w.history(arch, lo, k, h.take(k - lo + 1)),
    decreases end - k,
{
    if k == end {
        assert(h.take(end - lo + 1) =~= h);
    } else {
        lemma_history_take(w, arch, lo, end - 1, h.drop_last(), k);
        assert(h.drop_last().take(k - lo + 1) =~= h.take(k - lo + 1));
    }
}

proof fn lemma_history_step(w: Operands, arch: TargetArch, lo: int, end: int, h: Seq<int>, d: int)
    requires
        w.history(arch, lo, end, h),
        lo <= d < end,
    ensures
        w.step(arch, d, h[d - lo]).allows(h[d - lo + 1]),
{
    lemma_history_take(w, arch, lo, end, h, d + 1);
    let pre = h.take(d - lo + 2);
    assert(pre[pre.len() - 2] == h[d - lo]);
    assert(pre.last() == h[d - lo + 1]);
}

/// Full 1419-step execution of a `DotBlock` for key `j < time`.
pub(super) proof fn lemma_dot_block(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    p: &KernelProgram,
    dot: &DotBlock,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    k_step: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: nat,
    j: int,
    group_r: Reg32,
    j_r: Reg32,
    i_r: Reg32,
    width_r: Reg32,
    k_ptr: Reg64,
    q_row: Reg64,
)
    requires
        ms.valid(s, l),
        spec_valid(s),
        spec_labels_unique(kernel_lines(p)),
        t < grid_threads(l),
        ctx.target_arch == l.target_arch,
        ctx.coords == thread_coords(l, t),
        cells::binding(s, inp, l.params@, ctx, mem),
        0 <= j < ms.geom.time,
        dot.valid(kernel_lines(p), p, ms.geom.time, group_r, j_r, i_r, width_r, k_ptr, q_row),
        spec_state_well_formed(pre),
        pre.pc == dot.start_pc,
        pre.r.len() == p.reg_r_count && pre.rd.len() == p.reg_rd_count && pre.f.len()
            == p.reg_f_count && pre.h.len() == p.reg_h_count && pre.p.len() == p.reg_p_count,
        pre.mem == mem,
        v.words == Map::<int, Cut>::empty(),
        ({
            let r = ms.geom.row_at(l, t);
            &&& pre.r[group_r.id as int] == Some(r.group())
            &&& pre.r[j_r.id as int] == Some(j)
            &&& pre.r[i_r.id as int] == Some(r.i())
            &&& pre.r[width_r.id as int] == Some(128)
            &&& pre.rd[k_ptr.id as int] == Some(ctx.params_u64[ms.k_buf] as int)
            &&& pre.rd[q_row.id as int] == Some(
                element::at(s, ctx, ms.q_buf, seq![r.query() * 128]),
            )
        }),
        next_prefix(kernel_lines(p), ctx, init, k_step, pre),
        ideal_after(kernel_lines(p), ctx, init, k_step) == Some(v),
        spec_collect_trace_events(kernel_lines(p), ctx, init, k_step) == events,
        cells::accesses_allowed(s, inp, ctx, events),
        forall|ei: int| 0 <= ei < events.len() ==> !(#[trigger] events[ei]).is_write,
    ensures
        ({
            let lines = kernel_lines(p);
            let more = dot_steps();
            let post = spec_trace_state_after(lines, ctx, init, k_step + more);
            let u = ideal_after(lines, ctx, init, k_step + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, k_step + more);
            let r = ms.geom.row_at(l, t);
            let e = score::environment(s, inp, r);
            let dot_real = ms.inputs().dot(e, r, j).x;
            let sc_word = canonical_score(inp, ms, l.target_arch, r, j);
            &&& next_prefix(lines, ctx, init, k_step + more, post)
            &&& post.pc == dot.start_pc + 19
            &&& spec_state_well_formed(post)
            &&& post.r.len() == pre.r.len() && post.rd.len() == pre.rd.len()
            &&& post.f.len() == pre.f.len() && post.h.len() == pre.h.len() && post.p.len()
                == pre.p.len()
            &&& post.mem == mem
            &&& (forall|id: int|
                0 <= id < pre.r.len() && !dot.writes_r(id as u32) ==> post.r[id] == pre.r[id])
            &&& (forall|id: int|
                0 <= id < pre.rd.len() && !dot.writes_rd(id as u32) ==> post.rd[id] == pre.rd[id])
            &&& (forall|id: int|
                0 <= id < pre.f.len() && !dot.writes_f(id as u32) ==> post.f[id] == pre.f[id])
            &&& post.r[dot.key_r.id as int] == Some(r.key(j))
            &&& post.f[dot.score_f.id as int] == Some(sc_word)
            &&& post.p[dot.mask_p.id as int] == Some(j > r.i())
            &&& u is Some
            &&& u->Some_0.words == Map::<int, Cut>::empty()
            &&& (forall|id: u32|
                !dot.writes_f(id) ==> #[trigger] u->Some_0.regs.get(id) == v.regs.get(id))
            &&& ideal_reg(post, u->Some_0, dot.score_f) == Some(scale::ideal(dot_real))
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
    let lines = kernel_lines(p);
    let r = ms.geom.row_at(l, t);
    let e = score::environment(s, inp, r);
    let xs = indexed::factors(e, ms.inputs().query(r), ms.inputs().key(r, j));
    let h = dot_history(inp, ms, l.target_arch, r, j);
    let k_base = ctx.params_u64[ms.k_buf] as int;
    let k_off = r.key(j) * 256;
    let k_row_addr = element::at(s, ctx, ms.k_buf, seq![r.key(j) * 128]);
    let sc_word = canonical_score(inp, ms, l.target_arch, r, j);
    assert(r.width == 128 && ctx.params_u64.dom().contains(ms.k_buf) && 0 <= r.group()
        < 0x1_0000_0000 && 0 <= r.i() < 0x1_0000_0000 && 0 <= r.key(j) < 0x1_0000_0000 && r.group()
        * (ms.geom.time as int) + j == r.key(j) && 0 <= k_base && k_base + k_off
        < 18446744073709551616 && k_base + k_off == k_row_addr && dot_operands(
        inp,
        ms,
        r,
        j,
    ).history(l.target_arch, 0, 128, h) && h.len() == 129 && mul_rn_f32(
        l.target_arch,
        h.last(),
        0x3db5_04f3,
    ).allows(sc_word) && (forall|z: int| #[trigger]
        mul_rn_f32(l.target_arch, h.last(), 0x3db5_04f3).allows(z) ==> z == sc_word)) by {
        reveal(spec_valid);
        reveal(MatchedSpec::valid);
        reveal(cells::binding);
        lemma_thread_row(ms.geom, l, t);
        lemma_canonical_score(s, l, ms, inp, t, j);
        lemma_domains(r, j, 0);
        lemma_vector_shape(s, inp, ms.k_buf as int);
        lemma_vector_index(s, inp, ms.k_buf as int, r.key(j) * 128);
        crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
            s,
            inp,
            l.params@,
            ctx,
            mem,
            ms.k_buf,
            seq![r.key(j) * 128],
        );
    }

    // 5 setup steps
    lemma_step_mad_lo_u32(
        lines,
        ctx,
        init,
        k_step,
        pre,
        v,
        events,
        dot.key_r,
        group_r,
        ms.geom.time,
        j_r,
        r.group(),
        j,
    );
    let s1 = spec_trace_state_after(lines, ctx, init, k_step + 1);
    lemma_step_mul_wide(
        lines,
        ctx,
        init,
        k_step + 1,
        s1,
        v,
        events,
        dot.koff_rd,
        dot.key_r,
        256,
        r.key(j),
    );
    let s2 = spec_trace_state_after(lines, ctx, init, k_step + 2);
    if !dot.krow_comm {
        lemma_step_add_u64(
            lines,
            ctx,
            init,
            k_step + 2,
            s2,
            v,
            events,
            dot.krow_rd,
            k_ptr,
            dot.koff_rd,
            k_base,
            k_off,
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
            dot.krow_rd,
            dot.koff_rd,
            k_ptr,
            k_off,
            k_base,
        );
    }
    let s3 = spec_trace_state_after(lines, ctx, init, k_step + 3);
    lemma_step_mov_u32(lines, ctx, init, k_step + 3, s3, v, events, dot.d_r, 0);
    let s4 = spec_trace_state_after(lines, ctx, init, k_step + 4);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
    lemma_step_mov_f32_bits(lines, ctx, init, k_step + 4, s4, v, events, dot.dot_f, 0);
    let s5 = spec_trace_state_after(lines, ctx, init, k_step + 5);
    let v5 = ideal_after(lines, ctx, init, k_step + 5)->Some_0;
    assert(h[0] == 0) by {
        lemma_history_take(dot_operands(inp, ms, r, j), l.target_arch, 0, 128, h, 0);
    }

    // Inner loop: 128 * 11 + 4 = 1412 steps -> k_step + 1417
    lemma_inner_dot_induct(
        s,
        l,
        ms,
        p,
        dot,
        inp,
        ctx,
        mem,
        init,
        k_step + 5,
        s5,
        v5,
        events,
        t,
        j,
        0,
        group_r,
        j_r,
        i_r,
        width_r,
        k_ptr,
        q_row,
    );
    let s6 = spec_trace_state_after(lines, ctx, init, k_step + 1417);
    let v6 = ideal_after(lines, ctx, init, k_step + 1417)->Some_0;
    let ev6 = spec_collect_trace_events(lines, ctx, init, k_step + 1417);

    // MulRnF32 score_f = dot_f * Rounded(InvSqrt(128), 0x3db5_04f3)
    let mul_inst = lines[dot.start_pc as int + 17]->Inst_inst;
    let res = mul_rn_f32(l.target_arch, h.last(), 0x3db5_04f3);
    assert(spec_scalar_result(mul_inst, l.target_arch, s6) == Ok(res)) by {
        reveal(spec_scalar_result);
    }
    let dot_real = ms.inputs().dot(e, r, j).x;
    assert(xs.prefix(0, 128).x == dot_real);
    assert(ideal_transfer(mul_inst, s6, v6) == Some(
        write_ideal_reg(v6, dot.score_f, Some(scale::ideal(dot_real))),
    )) by {
        assert(Storage::F32.finite(0x3db5_04f3)) by {
            reveal(vstd::arithmetic::power::pow);
            assert(Storage::F32.finite(0x3db5_04f3)) by (compute);
        }
        assert(ideal_reg(s6, v6, dot.dot_f) == Some(Cut::point(dot_real)));
        assert(Constant::InvSqrt { n: 128 }.exact() == Cut::point(128real).sqrt().reciprocal());
    }
    lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        k_step + 1417,
        s6,
        v6,
        ev6,
        mul_inst,
        dot.score_f,
        res,
        scale::ideal(dot_real),
    );
    let s7 = spec_trace_state_after(lines, ctx, init, k_step + 1418);
    let v7 = ideal_after(lines, ctx, init, k_step + 1418)->Some_0;
    assert(s7.f[dot.score_f.id as int] == Some(sc_word));

    // SetpU32 mask_p = j_r > i_r
    lemma_step_setp_gt_u32(
        lines,
        ctx,
        init,
        k_step + 1418,
        s7,
        v7,
        ev6,
        dot.mask_p,
        j_r,
        i_r,
        j,
        r.i(),
    );
    let post = spec_trace_state_after(lines, ctx, init, k_step + dot_steps());
    assert(post.r[dot.key_r.id as int] == Some(r.key(j)));
    assert(post.f[dot.score_f.id as int] == Some(sc_word));
    assert(post.p[dot.mask_p.id as int] == Some(j > r.i()));
    assert(ideal_reg(post, v7, dot.score_f) == Some(scale::ideal(dot_real)));
    assert forall|id: u32| !dot.writes_f(id) implies #[trigger] v7.regs.get(id) == v.regs.get(
        id,
    ) by {
        assert(v6.regs.get(id) == v5.regs.get(id));
        assert(v5.regs.get(id) == v.regs.get(id));
    }
}

} // verus!
