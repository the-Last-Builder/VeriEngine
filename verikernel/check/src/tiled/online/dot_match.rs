//! Binding-agnostic `ThreadMemView`, `SeqOperand`, `KeyRowCalc`, `MaskProg`,
//! and `DotBlock` structural matcher for 128-wide BF16 inner products scaled
//! by `1/sqrt(128)`.
use super::spec_types::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::scalar::inner_product as hw_ip;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verimath_model::opspec::expr::inner_product::Factors;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Binding-agnostic view of the four contiguous global buffers (`Q, K, V, Out`)
/// for a single execution memory image, shared by both `general::binding` and
/// `cells::binding`.
pub ghost struct ThreadMemView {
    pub q_base: int,
    pub k_base: int,
    pub v_base: int,
    pub out_base: int,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub out_buf: u32,
    pub out_dtype: Storage,
    pub batch_prod: nat,
    pub heads: nat,
    pub kv_heads: nat,
    pub per_group: nat,
    pub seq_len: nat,
    pub mem: Map<int, int>,
    pub q_bits: spec_fn(int) -> int,
    pub k_bits: spec_fn(int) -> int,
    pub v_bits: spec_fn(int) -> int,
}

impl ThreadMemView {
    pub(super) open spec fn q_elems(&self) -> nat {
        self.batch_prod * self.heads * self.seq_len * 128
    }

    pub(super) open spec fn kv_elems(&self) -> nat {
        self.batch_prod * self.kv_heads * self.seq_len * 128
    }

    pub(super) open spec fn valid(&self) -> bool {
        let out_w = element::width(self.out_dtype) as int;
        &&& (self.out_dtype is Bf16 || self.out_dtype is F32)
        &&& self.batch_prod > 0 && self.heads > 0 && self.kv_heads > 0 && self.per_group > 0
        &&& self.heads == self.kv_heads * self.per_group
        &&& 0 < self.seq_len <= 65536
        &&& self.batch_prod * self.heads * self.seq_len <= 16_777_216
        &&& 0 <= self.q_base && self.q_base % 2 == 0 && self.q_base + 2 * (self.q_elems() as int)
            <= 18446744073709551616
        &&& 0 <= self.k_base && self.k_base % 2 == 0 && self.k_base + 2 * (self.kv_elems() as int)
            <= 18446744073709551616
        &&& 0 <= self.v_base && self.v_base % 2 == 0 && self.v_base + 2 * (self.kv_elems() as int)
            <= 18446744073709551616
        &&& 0 <= self.out_base && self.out_base % out_w == 0 && self.out_base + out_w * (
        self.q_elems() as int) <= 18446744073709551616
        &&& spec_mem_well_formed(self.mem)
        &&& (forall|idx: int|
            0 <= idx < self.q_elems() as int ==> {
                let a = self.q_base + 2 * idx;
                let b = #[trigger] (self.q_bits)(idx);
                &&& spec_bytes_initialized(self.mem, a, 2)
                &&& element::load(Storage::Bf16, self.mem, a) == b
                &&& Storage::Bf16.finite(b)
                &&& abs(Storage::Bf16.decode(b)) <= 1real
            })
        &&& (forall|idx: int|
            0 <= idx < self.kv_elems() as int ==> {
                let a = self.k_base + 2 * idx;
                let b = #[trigger] (self.k_bits)(idx);
                &&& spec_bytes_initialized(self.mem, a, 2)
                &&& element::load(Storage::Bf16, self.mem, a) == b
                &&& Storage::Bf16.finite(b)
                &&& abs(Storage::Bf16.decode(b)) <= 1real
            })
        &&& (forall|idx: int|
            0 <= idx < self.kv_elems() as int ==> {
                let a = self.v_base + 2 * idx;
                let b = #[trigger] (self.v_bits)(idx);
                &&& spec_bytes_initialized(self.mem, a, 2)
                &&& element::load(Storage::Bf16, self.mem, a) == b
                &&& Storage::Bf16.finite(b)
                &&& abs(Storage::Bf16.decode(b)) <= 1real
            })
    }

    pub(super) open spec fn read_event_valid(&self, e: MemoryEvent) -> bool {
        &&& !e.is_write
        &&& e.width == 2
        &&& ((self.q_base <= e.addr < self.q_base + 2 * (self.q_elems() as int) && (e.addr
            - self.q_base) % 2 == 0) || (self.k_base <= e.addr < self.k_base + 2 * (
        self.kv_elems() as int) && (e.addr - self.k_base) % 2 == 0) || (self.v_base <= e.addr
            < self.v_base + 2 * (self.kv_elems() as int) && (e.addr - self.v_base) % 2 == 0))
    }

    pub(super) open spec fn all_reads_valid(&self, events: Seq<MemoryEvent>) -> bool {
        forall|m: int| 0 <= m < events.len() ==> self.read_event_valid(#[trigger] events[m])
    }

    pub(super) open spec fn factors(&self, q_row: int, k_row: int) -> Factors {
        Factors {
            left: |d: int| Storage::Bf16.decode((self.q_bits)(q_row * 128 + d)),
            right: |d: int| Storage::Bf16.decode((self.k_bits)(k_row * 128 + d)),
        }
    }

    pub(super) open spec fn operands(&self, q_row: int, k_row: int) -> hw_ip::Operands {
        hw_ip::Operands {
            left: |d: int| (self.q_bits)(q_row * 128 + d) * 65536,
            right: |d: int| (self.k_bits)(k_row * 128 + d) * 65536,
        }
    }

    pub(super) open spec fn dot_real(&self, q_row: int, k_row: int) -> real {
        self.factors(q_row, k_row).prefix(0, 128).x
    }

    pub(super) open spec fn dot_history(&self, arch: TargetArch, q_row: int, k_row: int) -> Seq<
        int,
    > {
        choose|h: Seq<int>| self.operands(q_row, k_row).history(arch, 0, 128, h)
    }

    pub(super) open spec fn score_word(&self, arch: TargetArch, q_row: int, k_row: int) -> int {
        let h = self.dot_history(arch, q_row, k_row);
        choose|y: int| mul_rn_f32(arch, h.last(), 0x3db5_04f3).allows(y)
    }
}

/// Sequence length operand: immediate constant or live `.u32` register.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SeqOperand {
    Imm(u32),
    Reg(Reg32),
}

impl SeqOperand {
    pub(super) open spec fn to_u32_op(self) -> U32Operand {
        match self {
            SeqOperand::Imm(v) => U32Operand::Imm { val: v },
            SeqOperand::Reg(r) => U32Operand::Reg { reg: r },
        }
    }

    pub(super) open spec fn holds(self, st: ThreadState, seq_len: int) -> bool {
        match self {
            SeqOperand::Imm(v) => v as int == seq_len,
            SeqOperand::Reg(r) => r.id < st.r.len() && st.r[r.id as int] == Some(seq_len),
        }
    }
}

/// Key-row linear index calculation (`kv_head * S + j` or `kv_base + j`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KeyRowCalc {
    Mad { kv_head_r: Reg32, seq_op: SeqOperand },
    Add { kv_base_r: Reg32 },
}

/// Mask predicate instruction sequence emitted immediately after `scaled_dot`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MaskProg {
    Full,
    CausalGt { mask_p: Pred },
    CausalLt { mask_p: Pred },
    WindowGe { tmp_r: Reg32, mask_p: Pred, window: u32 },
    WindowGt { tmp_r: Reg32, mask_p: Pred, window: u32 },
}

impl MaskProg {
    pub(super) open spec fn len(self) -> nat {
        match self {
            MaskProg::Full => 0,
            MaskProg::CausalGt { .. } | MaskProg::CausalLt { .. } => 1,
            MaskProg::WindowGe { .. } | MaskProg::WindowGt { .. } => 2,
        }
    }

    pub(super) fn len_exec(&self) -> (out: usize)
        ensures
            out as nat == self.len(),
    {
        match self {
            MaskProg::Full => 0,
            MaskProg::CausalGt { .. } | MaskProg::CausalLt { .. } => 1,
            MaskProg::WindowGe { .. } | MaskProg::WindowGt { .. } => 2,
        }
    }

    pub(super) open spec fn mask_pred(self) -> Option<Pred> {
        match self {
            MaskProg::Full => None,
            MaskProg::CausalGt { mask_p }
            | MaskProg::CausalLt { mask_p }
            | MaskProg::WindowGe { mask_p, .. }
            | MaskProg::WindowGt { mask_p, .. } => Some(mask_p),
        }
    }

    pub(super) open spec fn matches_mask_kind(self, kind: MaskKind) -> bool {
        match (self, kind) {
            (MaskProg::Full, MaskKind::Full) => true,
            (MaskProg::CausalGt { .. }, MaskKind::Causal)
            | (MaskProg::CausalLt { .. }, MaskKind::Causal) => true,
            (MaskProg::WindowGe { window, .. }, MaskKind::SlidingWindow { window: w }) => window
                == w && 0 < w && w <= 65536,
            (MaskProg::WindowGt { window, .. }, MaskKind::SlidingWindow { window: w }) => window
                == w && 0 < w && w <= 65536,
            _ => false,
        }
    }

    pub(super) open spec fn clobbers_r(self, id: u32) -> bool {
        match self {
            MaskProg::WindowGe { tmp_r, .. } | MaskProg::WindowGt { tmp_r, .. } => tmp_r.id == id,
            _ => false,
        }
    }

    pub(super) open spec fn clobbers_p(self, id: u32) -> bool {
        match self.mask_pred() {
            Some(p) => p.id == id,
            None => false,
        }
    }

    pub(super) open spec fn lines_match(
        self,
        lines: Seq<FlatPtxLine>,
        pc: nat,
        i_r: Reg32,
        j_r: Reg32,
    ) -> bool {
        match self {
            MaskProg::Full => true,
            MaskProg::CausalGt { mask_p } => pc < lines.len() && lines[pc as int] == (
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: mask_p,
                    op: CmpOp::Gt,
                    lhs_r: j_r,
                    rhs_u32: U32Operand::Reg { reg: i_r },
                },
            }),
            MaskProg::CausalLt { mask_p } => pc < lines.len() && lines[pc as int] == (
            FlatPtxLine::Inst {
                inst: KernelInst::SetpU32 {
                    dst_p: mask_p,
                    op: CmpOp::Lt,
                    lhs_r: i_r,
                    rhs_u32: U32Operand::Reg { reg: j_r },
                },
            }),
            MaskProg::WindowGe { tmp_r, mask_p, window } => {
                &&& pc + 1 < lines.len()
                &&& window > 0
                &&& lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::SubU32 {
                        dst_r: tmp_r,
                        lhs_r: i_r,
                        rhs_u32: U32Operand::Reg { reg: j_r },
                    },
                })
                &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: mask_p,
                        op: CmpOp::Ge,
                        lhs_r: tmp_r,
                        rhs_u32: U32Operand::Imm { val: window },
                    },
                })
            },
            MaskProg::WindowGt { tmp_r, mask_p, window } => {
                &&& pc + 1 < lines.len()
                &&& window > 0
                &&& lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::SubU32 {
                        dst_r: tmp_r,
                        lhs_r: i_r,
                        rhs_u32: U32Operand::Reg { reg: j_r },
                    },
                })
                &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: mask_p,
                        op: CmpOp::Gt,
                        lhs_r: tmp_r,
                        rhs_u32: U32Operand::Imm { val: (window - 1) as u32 },
                    },
                })
            },
        }
    }
}

/// Matched 128-wide BF16 inner product + `1/sqrt(128)` scale + optional mask
/// block emitted at `start_pc`.
#[derive(Clone, Copy)]
pub struct DotBlock {
    pub start_pc: usize,
    pub key_row_calc: KeyRowCalc,
    pub row_r: Reg32,
    pub k_ptr_rd: Reg64,
    pub q_row_rd: Reg64,
    pub width_r: Reg32,
    pub i_r: Reg32,
    pub j_r: Reg32,
    pub k_bytes_rd: Reg64,
    pub k_row_rd: Reg64,
    pub k_add_comm: bool,
    pub d_r: Reg32,
    pub dot_f: RegF32,
    pub loop_p: Pred,
    pub l_head: u32,
    pub l_exit: u32,
    pub off_rd: Reg64,
    pub q_addr_rd: Reg64,
    pub q_add_comm: bool,
    pub q_tmp_h: Reg16,
    pub q_f: RegF32,
    pub k_addr_rd: Reg64,
    pub k_add2_comm: bool,
    pub k_tmp_h: Reg16,
    pub k_f: RegF32,
    pub fma_comm: bool,
    pub score_f: RegF32,
    pub mask: MaskProg,
}

impl DotBlock {
    pub(super) open spec fn end_pc(self) -> nat {
        self.start_pc as nat + 18 + self.mask.len()
    }

    pub(super) fn end_pc_exec(&self) -> (out: usize)
        requires
            self.start_pc as nat + 18 + self.mask.len() <= usize::MAX,
        ensures
            out as nat == self.end_pc(),
    {
        self.start_pc + 18 + self.mask.len_exec()
    }

    pub(super) open spec fn clobbers_r(self, id: u32) -> bool {
        id == self.row_r.id || id == self.d_r.id || self.mask.clobbers_r(id)
    }

    pub(super) open spec fn clobbers_rd(self, id: u32) -> bool {
        id == self.k_bytes_rd.id || id == self.k_row_rd.id || id == self.off_rd.id || id
            == self.q_addr_rd.id || id == self.k_addr_rd.id
    }

    pub(super) open spec fn clobbers_f(self, id: u32) -> bool {
        id == self.dot_f.id || id == self.q_f.id || id == self.k_f.id || id == self.score_f.id
    }

    pub(super) open spec fn clobbers_p(self, id: u32) -> bool {
        id == self.loop_p.id || self.mask.clobbers_p(id)
    }

    pub(super) open spec fn valid_in(self, lines: Seq<FlatPtxLine>, mask_kind: MaskKind) -> bool {
        let pc = self.start_pc as nat;
        &&& pc + 18 + self.mask.len() <= lines.len()
        &&& self.mask.matches_mask_kind(mask_kind)
        &&& self.d_r.id != self.width_r.id && self.row_r.id != self.width_r.id
        &&& self.row_r.id != self.j_r.id && self.row_r.id != self.i_r.id
        &&& self.d_r.id != self.row_r.id && self.d_r.id != self.i_r.id && self.d_r.id != self.j_r.id
        &&& !self.mask.clobbers_r(self.row_r.id)
        &&& self.k_bytes_rd.id != self.k_ptr_rd.id && self.k_bytes_rd.id != self.q_row_rd.id
        &&& self.k_row_rd.id != self.k_ptr_rd.id && self.k_row_rd.id != self.q_row_rd.id
        &&& self.off_rd.id != self.q_row_rd.id && self.off_rd.id != self.k_row_rd.id
        &&& self.q_addr_rd.id != self.q_row_rd.id && self.q_addr_rd.id != self.k_row_rd.id
            && self.q_addr_rd.id != self.off_rd.id
        &&& self.k_addr_rd.id != self.q_row_rd.id && self.k_addr_rd.id != self.k_row_rd.id
            && self.k_addr_rd.id != self.off_rd.id
        &&& self.q_f.id != self.dot_f.id && self.k_f.id != self.dot_f.id && self.q_f.id
            != self.k_f.id
        &&& match self.key_row_calc {
            KeyRowCalc::Mad { kv_head_r, seq_op } => lines[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MadLoU32 {
                    dst_r: self.row_r,
                    a_r: kv_head_r,
                    b_u32: seq_op.to_u32_op(),
                    c_r: self.j_r,
                },
            }),
            KeyRowCalc::Add { kv_base_r } => lines[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: self.row_r,
                    lhs_r: kv_base_r,
                    rhs_u32: U32Operand::Reg { reg: self.j_r },
                },
            }),
        }
        &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.k_bytes_rd,
                lhs_r: self.row_r,
                rhs_u32: U32Operand::Imm { val: 256 },
            },
        })
        &&& lines[pc as int + 2] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.k_row_rd,
                lhs_rd: if self.k_add_comm {
                    self.k_bytes_rd
                } else {
                    self.k_ptr_rd
                },
                rhs_rd: if self.k_add_comm {
                    self.k_ptr_rd
                } else {
                    self.k_bytes_rd
                },
            },
        })
        &&& lines[pc as int + 3] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: self.d_r, src_u32: U32Operand::Imm { val: 0 } },
        })
        &&& lines[pc as int + 4] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: self.dot_f, src_f32: F32Operand::Bits { bits: 0 } },
        })
        &&& self.l_head < u32::MAX && self.l_exit == (self.l_head + 1) as u32
        &&& lines[pc as int + 5] == (FlatPtxLine::Label { id: self.l_head })
        &&& lines[pc as int + 6] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: self.loop_p,
                op: CmpOp::Lt,
                lhs_r: self.d_r,
                rhs_u32: U32Operand::Reg { reg: self.width_r },
            },
        })
        &&& lines[pc as int + 7] == (FlatPtxLine::BranchIf {
            pred: self.loop_p,
            negated: true,
            target_label: self.l_exit,
        })
        &&& lines[pc as int + 8] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: self.off_rd,
                lhs_r: self.d_r,
                rhs_u32: U32Operand::Imm { val: 2 },
            },
        })
        &&& lines[pc as int + 9] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.q_addr_rd,
                lhs_rd: if self.q_add_comm {
                    self.off_rd
                } else {
                    self.q_row_rd
                },
                rhs_rd: if self.q_add_comm {
                    self.q_row_rd
                } else {
                    self.off_rd
                },
            },
        })
        &&& lines[pc as int + 10] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.q_f,
                tmp_h: self.q_tmp_h,
                addr_rd: self.q_addr_rd,
            },
        })
        &&& lines[pc as int + 11] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 {
                dst_rd: self.k_addr_rd,
                lhs_rd: if self.k_add2_comm {
                    self.off_rd
                } else {
                    self.k_row_rd
                },
                rhs_rd: if self.k_add2_comm {
                    self.k_row_rd
                } else {
                    self.off_rd
                },
            },
        })
        &&& lines[pc as int + 12] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 {
                dst_f: self.k_f,
                tmp_h: self.k_tmp_h,
                addr_rd: self.k_addr_rd,
            },
        })
        &&& lines[pc as int + 13] == (FlatPtxLine::Inst {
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
        &&& lines[pc as int + 14] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: self.d_r,
                lhs_r: self.d_r,
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        })
        &&& lines[pc as int + 15] == (FlatPtxLine::Branch { target_label: self.l_head })
        &&& lines[pc as int + 16] == (FlatPtxLine::Label { id: self.l_exit })
        &&& lines[pc as int + 17] == (FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f: self.score_f,
                lhs_f: self.dot_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvSqrt { n: 128 },
                    bits: 0x3db5_04f3,
                },
            },
        })
        &&& self.mask.lines_match(lines, pc + 18, self.i_r, self.j_r)
    }
}

/// Match `AddU64` with either `(a, b)` or `(b, a)`.
pub(super) fn match_add_u64_comm(lines: &Vec<FlatPtxLine>, pc: usize, a: Reg64, b: Reg64) -> (out:
    Option<(Reg64, bool)>)
    ensures
        out is Some ==> {
            let (dst, comm) = out->Some_0;
            pc < lines@.len() && lines@[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU64 {
                    dst_rd: dst,
                    lhs_rd: if comm {
                        b
                    } else {
                        a
                    },
                    rhs_rd: if comm {
                        a
                    } else {
                        b
                    },
                },
            })
        },
{
    if pc >= lines.len() {
        return None;
    }
    match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } } => {
            if lhs_rd.id == a.id && rhs_rd.id == b.id {
                Some((dst_rd, false))
            } else if lhs_rd.id == b.id && rhs_rd.id == a.id {
                Some((dst_rd, true))
            } else {
                None
            }
        },
        _ => None,
    }
}

fn match_mask_prog(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    mask_kind: MaskKind,
    i_r: Reg32,
    j_r: Reg32,
) -> (out: Option<MaskProg>)
    ensures
        out is Some ==> {
            let m = out->Some_0;
            &&& pc as nat + m.len() <= lines@.len()
            &&& m.matches_mask_kind(mask_kind)
            &&& m.lines_match(lines@, pc as nat, i_r, j_r)
        },
{
    match mask_kind {
        MaskKind::Full => {
            if pc <= lines.len() {
                Some(MaskProg::Full)
            } else {
                None
            }
        },
        MaskKind::Causal => {
            if pc >= lines.len() {
                return None;
            }
            match lines[pc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p,
                        op: CmpOp::Gt,
                        lhs_r,
                        rhs_u32: U32Operand::Reg { reg },
                    },
                } if lhs_r.id == j_r.id && reg.id == i_r.id => {
                    Some(MaskProg::CausalGt { mask_p: dst_p })
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p,
                        op: CmpOp::Lt,
                        lhs_r,
                        rhs_u32: U32Operand::Reg { reg },
                    },
                } if lhs_r.id == i_r.id && reg.id == j_r.id => {
                    Some(MaskProg::CausalLt { mask_p: dst_p })
                },
                _ => None,
            }
        },
        MaskKind::SlidingWindow { window } => {
            if window == 0 || window > 65536 || pc >= lines.len() || lines.len() - pc < 2 {
                return None;
            }
            let tmp_r = match lines[pc] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SubU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } },
                } if lhs_r.id == i_r.id && reg.id == j_r.id => dst_r,
                _ => return None,
            };
            match lines[pc + 1] {
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p,
                        op: CmpOp::Ge,
                        lhs_r,
                        rhs_u32: U32Operand::Imm { val },
                    },
                } if lhs_r.id == tmp_r.id && val == window => {
                    Some(MaskProg::WindowGe { tmp_r, mask_p: dst_p, window })
                },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p,
                        op: CmpOp::Gt,
                        lhs_r,
                        rhs_u32: U32Operand::Imm { val },
                    },
                } if lhs_r.id == tmp_r.id && val == window - 1 => {
                    Some(MaskProg::WindowGt { tmp_r, mask_p: dst_p, window })
                },
                _ => None,
            }
        },
    }
}

/// Runtime recognizer for `DotBlock` starting at `pc`.
pub(super) fn match_dot_block(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    mask_kind: MaskKind,
    key_row_calc: KeyRowCalc,
    k_ptr_rd: Reg64,
    q_row_rd: Reg64,
    width_r: Reg32,
    i_r: Reg32,
    j_r: Reg32,
) -> (out: Option<DotBlock>)
    ensures
        out is Some ==> {
            let db = out->Some_0;
            &&& db.start_pc == pc
            &&& db.key_row_calc == key_row_calc
            &&& db.k_ptr_rd == k_ptr_rd && db.q_row_rd == q_row_rd
            &&& db.width_r == width_r && db.i_r == i_r && db.j_r == j_r
            &&& db.valid_in(lines@, mask_kind)
        },
{
    if pc > lines.len() || lines.len() - pc < 18 {
        return None;
    }
    let row_r = match (key_row_calc, &lines[pc]) {
        (
            KeyRowCalc::Mad { kv_head_r, seq_op },
            FlatPtxLine::Inst { inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } },
        ) => {
            let op_ok = match (seq_op, *b_u32) {
                (SeqOperand::Imm(v1), U32Operand::Imm { val: v2 }) => v1 == v2,
                (SeqOperand::Reg(r1), U32Operand::Reg { reg: r2 }) => r1.id == r2.id,
                _ => false,
            };
            if a_r.id == kv_head_r.id && op_ok && c_r.id == j_r.id {
                *dst_r
            } else {
                return None;
            }
        },
        (
            KeyRowCalc::Add { kv_base_r },
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } },
            },
        ) if lhs_r.id == kv_base_r.id && reg.id == j_r.id => *dst_r,
        _ => return None,
    };
    let k_bytes_rd = match lines[pc + 1] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val: 256 } },
        } if lhs_r.id == row_r.id => dst_rd,
        _ => return None,
    };
    let (k_row_rd, k_add_comm) = match_add_u64_comm(lines, pc + 2, k_ptr_rd, k_bytes_rd)?;
    let d_r = match lines[pc + 3] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r, src_u32: U32Operand::Imm { val: 0 } },
        } => dst_r,
        _ => return None,
    };
    let dot_f = match lines[pc + 4] {
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits: 0 } },
        } => dst_f,
        _ => return None,
    };
    let l_head = match lines[pc + 5] {
        FlatPtxLine::Label { id } => id,
        _ => return None,
    };
    if l_head == u32::MAX {
        return None;
    }
    let loop_p = match lines[pc + 6] {
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p,
                op: CmpOp::Lt,
                lhs_r,
                rhs_u32: U32Operand::Reg { reg },
            },
        } if lhs_r.id == d_r.id && reg.id == width_r.id => dst_p,
        _ => return None,
    };
    let l_exit = match lines[pc + 7] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } if pred.id == loop_p.id
            && target_label == l_head + 1 => target_label,
        _ => return None,
    };
    let off_rd = match lines[pc + 8] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val: 2 } },
        } if lhs_r.id == d_r.id => dst_rd,
        _ => return None,
    };
    let (q_addr_rd, q_add_comm) = match_add_u64_comm(lines, pc + 9, q_row_rd, off_rd)?;
    let (q_f, q_tmp_h) = match lines[pc + 10] {
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd },
        } if addr_rd.id == q_addr_rd.id => (dst_f, tmp_h),
        _ => return None,
    };
    let (k_addr_rd, k_add2_comm) = match_add_u64_comm(lines, pc + 11, k_row_rd, off_rd)?;
    let (k_f, k_tmp_h) = match lines[pc + 12] {
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd },
        } if addr_rd.id == k_addr_rd.id => (dst_f, tmp_h),
        _ => return None,
    };
    let fma_comm = match lines[pc + 13] {
        FlatPtxLine::Inst { inst: KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } } if dst_f.id
            == dot_f.id && c_f.id == dot_f.id => {
            if a_f.id == q_f.id && b_f.id == k_f.id {
                false
            } else if a_f.id == k_f.id && b_f.id == q_f.id {
                true
            } else {
                return None;
            }
        },
        _ => return None,
    };
    match lines[pc + 14] {
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } },
        } if dst_r.id == d_r.id && lhs_r.id == d_r.id => {},
        _ => return None,
    }
    match lines[pc + 15] {
        FlatPtxLine::Branch { target_label } if target_label == l_head => {},
        _ => return None,
    }
    match lines[pc + 16] {
        FlatPtxLine::Label { id } if id == l_exit => {},
        _ => return None,
    }
    let score_f = match lines[pc + 17] {
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 {
                dst_f,
                lhs_f,
                rhs_f32: F32Operand::Rounded {
                    value: Constant::InvSqrt { n: 128 },
                    bits: 0x3db5_04f3,
                },
            },
        } if lhs_f.id == dot_f.id => dst_f,
        _ => return None,
    };
    let mask = match_mask_prog(lines, pc + 18, mask_kind, i_r, j_r)?;
    if d_r.id == width_r.id || row_r.id == width_r.id || row_r.id == j_r.id || row_r.id == i_r.id
        || d_r.id == row_r.id || d_r.id == i_r.id || d_r.id == j_r.id || k_bytes_rd.id
        == k_ptr_rd.id || k_bytes_rd.id == q_row_rd.id || k_row_rd.id == k_ptr_rd.id || k_row_rd.id
        == q_row_rd.id || off_rd.id == q_row_rd.id || off_rd.id == k_row_rd.id || q_addr_rd.id
        == q_row_rd.id || q_addr_rd.id == k_row_rd.id || q_addr_rd.id == off_rd.id || k_addr_rd.id
        == q_row_rd.id || k_addr_rd.id == k_row_rd.id || k_addr_rd.id == off_rd.id || q_f.id
        == dot_f.id || k_f.id == dot_f.id || q_f.id == k_f.id {
        return None;
    }
    match mask {
        MaskProg::WindowGe { tmp_r, .. } if tmp_r.id == row_r.id => {
            return None;
        },
        MaskProg::WindowGt { tmp_r, .. } if tmp_r.id == row_r.id => {
            return None;
        },
        _ => {},
    }
    Some(
        DotBlock {
            start_pc: pc,
            key_row_calc,
            row_r,
            k_ptr_rd,
            q_row_rd,
            width_r,
            i_r,
            j_r,
            k_bytes_rd,
            k_row_rd,
            k_add_comm,
            d_r,
            dot_f,
            loop_p,
            l_head,
            l_exit,
            off_rd,
            q_addr_rd,
            q_add_comm,
            q_tmp_h,
            q_f,
            k_addr_rd,
            k_add2_comm,
            k_tmp_h,
            k_f,
            fma_comm,
            score_f,
            mask,
        },
    )
}

} // verus!
