//! O(1) inductive verifier for `WhileLtU32` counted accumulation loops
//! (1-array F32/BF16 sums and 2-array F32/BF16 FMA dot products) across
//! an entire symbolic thread grid without unrolling.
use super::*;
use crate::model_proofs::counted_loop::core::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational::core::*;
use crate::scalar::float;
use crate::scalar::float::symbolic::*;
use crate::scalar::guidance::Guide;
use crate::scalar::replay::normalized::steps;
use crate::scalar::symbolic_domain::checked_loop_trips;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::operational::scalar::*;
use verimath_check::numerics::affine;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Extent, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

verus! {

#[derive(Copy, Clone, Debug)]
struct LoadExec {
    shared_off: Reg64,
    base_rd: Reg64,
    ptr_rd: Reg64,
    dst_f: RegF32,
    elem_stride: u32,
    byte_stride: u32,
    start_cell: SymCell,
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub(super) ghost struct LoadPlan {
    pub(super) off_rd: Option<Reg64>,
    pub(super) shared_off: Reg64,
    pub(super) base_rd: Reg64,
    pub(super) ptr_rd: Reg64,
    pub(super) dst_f: RegF32,
    pub(super) tmp_h: Option<Reg16>,
    pub(super) dtype: Storage,
    pub(super) elem_stride: u32,
    pub(super) byte_stride: u32,
    pub(super) base_cell: SymCell,
    pub(super) start_cell: SymCell,
    pub(super) commuted_add_ptr: bool,
}

impl LoadPlan {
    pub(super) open spec fn steps(self) -> nat {
        if self.off_rd is Some {
            3nat
        } else {
            2nat
        }
    }
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub(super) ghost struct AccumLoop {
    pub(super) header: usize,
    pub(super) latch: usize,
    pub(super) label: u32,
    pub(super) iv: Reg32,
    pub(super) limit: Reg32,
    pub(super) cond_pred: Pred,
    pub(super) step: u32,
    pub(super) start: u32,
    pub(super) bound: u32,
    pub(super) trips: u32,
    pub(super) final_iv: u32,
    pub(super) acc: RegF32,
    pub(super) acc0: SymFloat,
    pub(super) load_a: LoadPlan,
    pub(super) load_b: Option<LoadPlan>,
    pub(super) commuted_arith: bool,
    pub(super) summary: LoopAccumSummary,
}

impl AccumLoop {
    pub(super) open spec fn counted(&self) -> CountedLoop {
        CountedLoop {
            header: self.header as nat,
            latch: self.latch as nat,
            label: self.label,
            iv: self.iv,
            limit: self.limit,
            cond_pred: self.cond_pred,
            step: self.step,
        }
    }

    pub(super) open spec fn body_len(&self) -> nat {
        (self.latch - (self.header + 3)) as nat
    }

    pub(super) open spec fn extra_steps(&self) -> nat {
        (5 + self.body_len()) * (self.trips as nat) + 4
    }

    spec fn step_stride_a(&self) -> u32 {
        (self.step as int * self.load_a.elem_stride as int) as u32
    }

    spec fn pair_for(&self, s: &OpSpec) -> Option<
        (SymCell, u32, Option<verimath_model::CoreValueRange>),
    > {
        match self.load_b {
            None => None,
            Some(lb) => Some(
                (
                    lb.start_cell,
                    (self.step as int * lb.elem_stride as int) as u32,
                    s.domain.buffers@[lb.start_cell.buffer as int].value_range,
                ),
            ),
        }
    }

    spec fn raw_pair(&self) -> Option<(SymCell, u32)> {
        match self.load_b {
            None => None,
            Some(lb) => Some((lb.start_cell, (self.step as int * lb.elem_stride as int) as u32)),
        }
    }

    spec fn load_ok(
        &self,
        s: &OpSpec,
        l: &CoreLaunch,
        bank: &pointers::Bank,
        stores: Seq<SymStore>,
        lp: LoadPlan,
        h_count: u32,
        regs_len: nat,
        lines: Seq<FlatPtxLine>,
        pc: nat,
    ) -> bool {
        let b = lp.base_cell.buffer as int;
        let stride_k = self.step as int * lp.elem_stride as int;
        &&& (lp.dtype == Storage::F32 || lp.dtype == Storage::Bf16)
        &&& lp.byte_stride as int == lp.elem_stride as int * element::width(lp.dtype)
        &&& pointers::resolved_sym(s, l, bank, lp.base_rd, lp.dtype, lp.base_cell)
        &&& b < s.domain.buffers@.len()
        &&& verimath_model::opspec::expr::access_at(s, b) == Some(Access::In)
        &&& forall|j: int|
            0 <= j < stores.len() ==> (#[trigger] stores[j]).target != lp.base_cell.buffer
        &&& lp.start_cell.buffer == lp.base_cell.buffer
        &&& lp.start_cell.scale == lp.base_cell.scale
        &&& lp.start_cell.bias as int == lp.base_cell.bias as int + self.start as int
            * lp.elem_stride as int
        &&& stride_k <= u32::MAX
        &&& lp.dst_f.id < regs_len
        &&& lp.dst_f.id != self.acc.id
        &&& lp.base_rd.id < pointers::rd_len(bank)
        &&& lp.shared_off.id < pointers::rd_len(bank)
        &&& lp.ptr_rd.id < pointers::rd_len(bank)
        &&& lp.ptr_rd.id != lp.base_rd.id
        &&& match lp.tmp_h {
            Some(h) => lp.dtype == Storage::Bf16 && h.id < h_count,
            None => lp.dtype == Storage::F32,
        }
        &&& match lp.off_rd {
            Some(off) => {
                &&& off == lp.shared_off
                &&& off.id != lp.base_rd.id
                &&& pc + 2 < lines.len()
                &&& lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::MulWideU32 {
                        dst_rd: off,
                        lhs_r: self.iv,
                        rhs_u32: U32Operand::Imm { val: lp.byte_stride },
                    },
                })
                &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU64 {
                        dst_rd: lp.ptr_rd,
                        lhs_rd: if lp.commuted_add_ptr {
                            off
                        } else {
                            lp.base_rd
                        },
                        rhs_rd: if lp.commuted_add_ptr {
                            lp.base_rd
                        } else {
                            off
                        },
                    },
                })
                &&& lines[pc as int + 2] == (FlatPtxLine::Inst {
                    inst: match lp.tmp_h {
                        Some(tmp_h) => KernelInst::LdGlobalBf16ToF32 {
                            dst_f: lp.dst_f,
                            tmp_h,
                            addr_rd: lp.ptr_rd,
                        },
                        None => KernelInst::LdGlobalF32 { dst_f: lp.dst_f, addr_rd: lp.ptr_rd },
                    },
                })
            },
            None => {
                &&& lp.shared_off.id != lp.base_rd.id
                &&& pc + 1 < lines.len()
                &&& lines[pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddU64 {
                        dst_rd: lp.ptr_rd,
                        lhs_rd: if lp.commuted_add_ptr {
                            lp.shared_off
                        } else {
                            lp.base_rd
                        },
                        rhs_rd: if lp.commuted_add_ptr {
                            lp.base_rd
                        } else {
                            lp.shared_off
                        },
                    },
                })
                &&& lines[pc as int + 1] == (FlatPtxLine::Inst {
                    inst: match lp.tmp_h {
                        Some(tmp_h) => KernelInst::LdGlobalBf16ToF32 {
                            dst_f: lp.dst_f,
                            tmp_h,
                            addr_rd: lp.ptr_rd,
                        },
                        None => KernelInst::LdGlobalF32 { dst_f: lp.dst_f, addr_rd: lp.ptr_rd },
                    },
                })
            },
        }
        &&& (self.trips > 0 ==> {
            let max_i = lp.start_cell.scale as int * (grid_threads(l) - 1)
                + lp.start_cell.bias as int + (self.trips - 1) as int * stride_k;
            &&& max_i < vector_len(s, b)
            &&& max_i <= u32::MAX
            &&& (self.start as int + (self.trips - 1) as int * self.step as int)
                * lp.byte_stride as int <= u64::MAX
        })
    }

    pub(super) closed spec fn valid(
        &self,
        s: &OpSpec,
        l: &CoreLaunch,
        lines: Seq<FlatPtxLine>,
        before: &Family,
        after: &Family,
    ) -> bool {
        let c = self.counted();
        &&& loop_layout(lines, c)
        &&& self.step > 0
        &&& self.iv.id != self.limit.id
        &&& pointers::resolved_const_u32(&before.addr, self.iv, self.start)
        &&& pointers::resolved_const_u32(&before.addr, self.limit, self.bound)
        &&& self.trips as nat == trips(self.start as int, self.bound as int, self.step as int)
        &&& self.final_iv as int == final_iv(self.start as int, self.bound as int, self.step as int)
        &&& self.cond_pred.id < before.preds@.len()
        &&& self.acc.id < before.regs@.len()
        &&& before.regs@[self.acc.id as int] == Some(self.acc0)
        &&& self.load_a.off_rd is Some
        &&& self.load_ok(
            s,
            l,
            &before.addr,
            before.stores@,
            self.load_a,
            before.h_count,
            before.regs@.len(),
            lines,
            (self.header + 3) as nat,
        )
        &&& match self.load_b {
            None => {
                &&& self.latch == self.header + 7
                &&& lines[self.header as int + 6] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddRnF32 {
                        dst_f: self.acc,
                        lhs_f: if self.commuted_arith {
                            self.load_a.dst_f
                        } else {
                            self.acc
                        },
                        rhs_f32: F32Operand::Reg {
                            reg: if self.commuted_arith {
                                self.acc
                            } else {
                                self.load_a.dst_f
                            },
                        },
                    },
                })
            },
            Some(lb) => {
                let b_pc: nat = (self.header + 6) as nat;
                let arith_pc: nat = if lb.off_rd is Some {
                    (self.header + 9) as nat
                } else {
                    (self.header + 8) as nat
                };
                &&& self.latch == arith_pc + 1
                &&& lb.base_rd.id != self.load_a.ptr_rd.id
                &&& lb.base_rd.id != self.load_a.shared_off.id
                &&& lb.ptr_rd.id != self.load_a.base_rd.id
                &&& lb.shared_off.id != self.load_a.base_rd.id
                &&& lb.dst_f.id != self.load_a.dst_f.id
                &&& (lb.off_rd is None ==> {
                    &&& lb.shared_off == self.load_a.shared_off
                    &&& lb.byte_stride == self.load_a.byte_stride
                    &&& self.load_a.ptr_rd.id != self.load_a.shared_off.id
                })
                &&& self.load_ok(
                    s,
                    l,
                    &before.addr,
                    before.stores@,
                    lb,
                    before.h_count,
                    before.regs@.len(),
                    lines,
                    b_pc,
                )
                &&& lines[arith_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::FmaRnF32 {
                        dst_f: self.acc,
                        a_f: if self.commuted_arith {
                            lb.dst_f
                        } else {
                            self.load_a.dst_f
                        },
                        b_f: if self.commuted_arith {
                            self.load_a.dst_f
                        } else {
                            lb.dst_f
                        },
                        c_f: self.acc,
                    },
                })
            },
        }
        &&& self.summary.well_formed(
            self.acc0,
            self.trips,
            self.load_a.start_cell,
            self.step_stride_a(),
            s.domain.buffers@[self.load_a.start_cell.buffer as int].value_range,
            self.pair_for(s),
        )
        &&& after.h_count == before.h_count
        &&& after.stores@ == before.stores@
        &&& after.preds@ == before.preds@.update(self.cond_pred.id as int, Some(false))
        &&& after.regs@.len() == before.regs@.len()
        &&& (forall|i: int|
            0 <= i < before.regs@.len() && i != self.acc.id as int && i
                != self.load_a.dst_f.id as int && (self.load_b is Some ==> i
                != self.load_b->Some_0.dst_f.id as int) ==> after.regs@[i] == before.regs@[i])
        &&& after.regs@[self.acc.id as int] == Some(self.summary.result)
        &&& (self.trips == 0 ==> after.regs@[self.load_a.dst_f.id as int]
            == before.regs@[self.load_a.dst_f.id as int] && (self.load_b is Some
            ==> after.regs@[self.load_b->Some_0.dst_f.id as int]
            == before.regs@[self.load_b->Some_0.dst_f.id as int]))
        &&& (self.trips > 0 ==> {
            let last_a = SymCell {
                buffer: self.load_a.start_cell.buffer,
                scale: self.load_a.start_cell.scale,
                bias: (self.load_a.start_cell.bias as int + (self.trips - 1) as int
                    * self.step_stride_a() as int) as u32,
            };
            &&& after.regs@[self.load_a.dst_f.id as int] is Some
            &&& forall|t: u32, at: spec_fn(Cell) -> real, bits: int|
                Storage::F32.finite(bits) && Storage::F32.decode(bits) == at(last_a.at(t))
                    && float::in_range(
                    s.domain.buffers@[last_a.buffer as int].value_range,
                    at(last_a.at(t)),
                ) ==> #[trigger] float::models(
                    after.regs@[self.load_a.dst_f.id as int]->Some_0.at(t),
                    at,
                    bits,
                    Some(Cut::point(at(last_a.at(t)))),
                )
            &&& match self.load_b {
                None => true,
                Some(lb) => {
                    let stride_b = (self.step as int * lb.elem_stride as int) as u32;
                    let last_b = SymCell {
                        buffer: lb.start_cell.buffer,
                        scale: lb.start_cell.scale,
                        bias: (lb.start_cell.bias as int + (self.trips - 1) as int
                            * stride_b as int) as u32,
                    };
                    &&& after.regs@[lb.dst_f.id as int] is Some
                    &&& forall|t: u32, at: spec_fn(Cell) -> real, bits: int|
                        Storage::F32.finite(bits) && Storage::F32.decode(bits) == at(last_b.at(t))
                            && float::in_range(
                            s.domain.buffers@[last_b.buffer as int].value_range,
                            at(last_b.at(t)),
                        ) ==> #[trigger] float::models(
                            after.regs@[lb.dst_f.id as int]->Some_0.at(t),
                            at,
                            bits,
                            Some(Cut::point(at(last_b.at(t)))),
                        )
                },
            }
        })
        &&& addr_post_ok(
            &before.addr,
            &after.addr,
            self.iv,
            self.final_iv,
            self.load_a,
            self.load_b,
        )
    }
}

#[verifier::opaque]
spec fn addr_post_ok(
    before: &pointers::Bank,
    after: &pointers::Bank,
    iv: Reg32,
    final_iv: u32,
    la: LoadPlan,
    lb: Option<LoadPlan>,
) -> bool {
    forall|s: &OpSpec, ctx: ThreadContext, pre: ThreadState, post: ThreadState| #[trigger]
        pointers::represented(s, before, ctx, pre) && post.r == pre.r.update(
            iv.id as int,
            Some(final_iv as int),
        ) && post.rd.len() == pre.rd.len() && (forall|i: int|
            0 <= i < pre.rd.len() && i != la.shared_off.id as int && i != la.ptr_rd.id as int && (
            lb is Some ==> i != lb->Some_0.shared_off.id as int && i != lb->Some_0.ptr_rd.id as int)
                ==> post.rd[i] == pre.rd[i]) ==> #[trigger] pointers::represented(
            s,
            after,
            ctx,
            post,
        )
}

fn match_load_plan(
    s: &OpSpec,
    l: &CoreLaunch,
    n: u64,
    addr: &pointers::Bank,
    stores: &Vec<SymStore>,
    h_count: u32,
    regs_len: usize,
    acc: RegF32,
    iv: Reg32,
    start: u32,
    step: u32,
    trips: u32,
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    reuse_off: Option<(Reg64, u32)>,
) -> (out: Option<(LoadExec, usize, Ghost<LoadPlan>)>)
    requires
        static_vectors(s),
        grid_geometry(l),
        1 <= n <= 4294967296,
        n == grid_threads(l),
    ensures
        out is Some ==> {
            let (le, next_pc, lp_g) = out->Some_0;
            let lp = lp_g@;
            &&& le.shared_off == lp.shared_off
            &&& le.base_rd == lp.base_rd
            &&& le.ptr_rd == lp.ptr_rd
            &&& le.dst_f == lp.dst_f
            &&& le.elem_stride == lp.elem_stride
            &&& le.byte_stride == lp.byte_stride
            &&& le.start_cell == lp.start_cell
            &&& next_pc == pc + (if lp.off_rd is Some {
                3usize
            } else {
                2usize
            })
            &&& (reuse_off is None ==> lp.off_rd is Some)
            &&& (reuse_off is Some ==> lp.off_rd is None && lp.shared_off == reuse_off->Some_0.0
                && lp.byte_stride == reuse_off->Some_0.1)
            &&& lp.base_cell.buffer < s.domain.buffers@.len()
            &&& lp.start_cell.buffer == lp.base_cell.buffer
            &&& lp.start_cell.scale == lp.base_cell.scale
            &&& lp.start_cell.bias as int == lp.base_cell.bias as int + start as int
                * lp.elem_stride as int
            &&& step as int * lp.elem_stride as int <= u32::MAX
            &&& (lp.dtype == Storage::F32 || lp.dtype == Storage::Bf16)
            &&& lp.byte_stride as int == lp.elem_stride as int * element::width(lp.dtype)
            &&& pointers::resolved_sym(s, l, addr, lp.base_rd, lp.dtype, lp.base_cell)
            &&& verimath_model::opspec::expr::access_at(s, lp.base_cell.buffer as int) == Some(
                Access::In,
            )
            &&& (forall|j: int|
                0 <= j < stores@.len() ==> (#[trigger] stores@[j]).target != lp.base_cell.buffer)
            &&& lp.dst_f.id < regs_len
            &&& lp.dst_f.id != acc.id
            &&& lp.base_rd.id < pointers::rd_len(addr)
            &&& lp.shared_off.id < pointers::rd_len(addr)
            &&& lp.ptr_rd.id < pointers::rd_len(addr)
            &&& lp.ptr_rd.id != lp.base_rd.id
            &&& lp.shared_off.id != lp.base_rd.id
            &&& match lp.tmp_h {
                Some(h) => lp.dtype == Storage::Bf16 && h.id < h_count,
                None => lp.dtype == Storage::F32,
            }
            &&& match lp.off_rd {
                Some(off) => {
                    &&& off == lp.shared_off
                    &&& pc + 2 < lines@.len()
                    &&& lines@[pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::MulWideU32 {
                            dst_rd: off,
                            lhs_r: iv,
                            rhs_u32: U32Operand::Imm { val: lp.byte_stride },
                        },
                    })
                    &&& lines@[pc as int + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU64 {
                            dst_rd: lp.ptr_rd,
                            lhs_rd: if lp.commuted_add_ptr {
                                off
                            } else {
                                lp.base_rd
                            },
                            rhs_rd: if lp.commuted_add_ptr {
                                lp.base_rd
                            } else {
                                off
                            },
                        },
                    })
                    &&& lines@[pc as int + 2] == (FlatPtxLine::Inst {
                        inst: match lp.tmp_h {
                            Some(tmp_h) => KernelInst::LdGlobalBf16ToF32 {
                                dst_f: lp.dst_f,
                                tmp_h,
                                addr_rd: lp.ptr_rd,
                            },
                            None => KernelInst::LdGlobalF32 { dst_f: lp.dst_f, addr_rd: lp.ptr_rd },
                        },
                    })
                },
                None => {
                    &&& pc + 1 < lines@.len()
                    &&& lines@[pc as int] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU64 {
                            dst_rd: lp.ptr_rd,
                            lhs_rd: if lp.commuted_add_ptr {
                                lp.shared_off
                            } else {
                                lp.base_rd
                            },
                            rhs_rd: if lp.commuted_add_ptr {
                                lp.base_rd
                            } else {
                                lp.shared_off
                            },
                        },
                    })
                    &&& lines@[pc as int + 1] == (FlatPtxLine::Inst {
                        inst: match lp.tmp_h {
                            Some(tmp_h) => KernelInst::LdGlobalBf16ToF32 {
                                dst_f: lp.dst_f,
                                tmp_h,
                                addr_rd: lp.ptr_rd,
                            },
                            None => KernelInst::LdGlobalF32 { dst_f: lp.dst_f, addr_rd: lp.ptr_rd },
                        },
                    })
                },
            }
            &&& (trips > 0 ==> {
                let stride_k = step as int * lp.elem_stride as int;
                let max_i = lp.start_cell.scale as int * (grid_threads(l) - 1)
                    + lp.start_cell.bias as int + (trips - 1) as int * stride_k;
                &&& max_i < vector_len(s, lp.base_cell.buffer as int)
                &&& max_i <= u32::MAX
                &&& (start as int + (trips - 1) as int * step as int) * lp.byte_stride as int
                    <= u64::MAX
            })
        },
{
    let (off_rd, shared_off, byte_stride, add_pc) = match reuse_off {
        None => {
            if pc >= lines.len() || lines.len() - pc <= 2 {
                return None;
            }
            let FlatPtxLine::Inst {
                inst: KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32: U32Operand::Imm { val } },
            } = lines[pc] else {
                return None;
            };
            if lhs_r.id != iv.id {
                return None;
            }
            (Some(dst_rd), dst_rd, val, pc + 1)
        },
        Some((off, val)) => {
            if pc >= lines.len() || lines.len() - pc <= 1 {
                return None;
            }
            (None, off, val, pc)
        },
    };
    let FlatPtxLine::Inst { inst: KernelInst::AddU64 { dst_rd: ptr_rd, lhs_rd, rhs_rd } } =
        lines[add_pc] else {
        return None;
    };
    let (base_rd, commuted_add_ptr) = if rhs_rd.id == shared_off.id && lhs_rd.id != shared_off.id {
        (lhs_rd, false)
    } else if lhs_rd.id == shared_off.id && rhs_rd.id != shared_off.id {
        (rhs_rd, true)
    } else {
        return None;
    };
    if ptr_rd.id == base_rd.id || (base_rd.id as usize) >= pointers::rd_count(addr) || (
    shared_off.id as usize) >= pointers::rd_count(addr) || (ptr_rd.id as usize)
        >= pointers::rd_count(addr) {
        return None;
    }
    let (dst_f, tmp_h, dtype, elem_bytes) = match lines[add_pc + 1] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { dst_f, addr_rd } } => {
            if addr_rd.id != ptr_rd.id {
                return None;
            }
            (dst_f, None, Storage::F32, 4u32)
        },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } } => {
            if addr_rd.id != ptr_rd.id || tmp_h.id >= h_count {
                return None;
            }
            (dst_f, Some(tmp_h), Storage::Bf16, 2u32)
        },
        _ => return None,
    };
    if dst_f.id as usize >= regs_len || dst_f.id == acc.id {
        return None;
    }
    if byte_stride % elem_bytes != 0 {
        return None;
    }
    let elem_stride = byte_stride / elem_bytes;
    let base_cell = pointers::resolve_sym(s, l, addr, base_rd, dtype)?;
    let b = base_cell.buffer as usize;
    if b >= s.domain.buffers.len() || b >= s.effects.access.len()
        || !matches!(
        s.effects.access[b],
        Access::In
    ) {
        return None;
    }
    let mut j = 0;
    while j < stores.len()
        invariant
            j <= stores.len(),
            forall|m: int| 0 <= m < j ==> (#[trigger] stores@[m]).target != base_cell.buffer,
        decreases stores.len() - j,
    {
        if stores[j].target == base_cell.buffer {
            return None;
        }
        j += 1;
    }
    let Extent::Const { val: len } = s.domain.buffers[b].shape[0] else { return None };
    let stride_k = step.checked_mul(elem_stride)?;
    let start_bias = (start as u64).checked_mul(elem_stride as u64)?.checked_add(
        base_cell.bias as u64,
    )?;
    if start_bias > u32::MAX as u64 {
        return None;
    }
    let start_cell = SymCell {
        buffer: base_cell.buffer,
        scale: base_cell.scale,
        bias: start_bias as u32,
    };
    if trips > 0 {
        let last_t = (n - 1).checked_mul(start_cell.scale as u64)?;
        let last_k = ((trips - 1) as u64).checked_mul(stride_k as u64)?;
        let max_i = last_t.checked_add(start_cell.bias as u64)?.checked_add(last_k)?;
        if max_i >= len || max_i > u32::MAX as u64 {
            return None;
        }
        let max_iv = ((trips - 1) as u64).checked_mul(step as u64)?.checked_add(start as u64)?;
        let _ = max_iv.checked_mul(byte_stride as u64)?;
    }
    proof {
        assert(vector_buffer(&s.domain.buffers@[b as int]));
        assert(vector_len(s, b as int) == len);
        lemma_fundamental_div_mod(byte_stride as int, elem_bytes as int);
        lemma_mul_is_commutative(elem_bytes as int, elem_stride as int);
        assert(element::width(dtype) == elem_bytes as int) by {
            match dtype {
                Storage::F32 | Storage::Bf16 => {},
                _ => {},
            }
        }
        if trips > 0 {
            lemma_mul_is_commutative((n - 1) as int, start_cell.scale as int);
        }
    }
    let le = LoadExec { shared_off, base_rd, ptr_rd, dst_f, elem_stride, byte_stride, start_cell };
    let ghost lp = LoadPlan {
        off_rd,
        shared_off,
        base_rd,
        ptr_rd,
        dst_f,
        tmp_h,
        dtype,
        elem_stride,
        byte_stride,
        base_cell,
        start_cell,
        commuted_add_ptr,
    };
    Some((le, add_pc + 2, Ghost(lp)))
}

fn match_latch(
    lines: &Vec<FlatPtxLine>,
    pos: usize,
    iv: Reg32,
    label: u32,
    exit_label: u32,
) -> (out: Option<u32>)
    ensures
        out is Some ==> {
            let step = out->Some_0;
            &&& step > 0
            &&& pos + 2 < lines@.len()
            &&& lines@[pos as int] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: iv,
                    lhs_r: iv,
                    rhs_u32: U32Operand::Imm { val: step },
                },
            })
            &&& lines@[pos as int + 1] == (FlatPtxLine::Branch { target_label: label })
            &&& lines@[pos as int + 2] == (FlatPtxLine::Label { id: exit_label })
        },
{
    if pos >= lines.len() || lines.len() - pos <= 2 {
        return None;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } },
    } = lines[pos] else {
        return None;
    };
    if dst_r.id != iv.id || lhs_r.id != iv.id || val == 0 {
        return None;
    }
    let FlatPtxLine::Branch { target_label: back } = lines[pos + 1] else {
        return None;
    };
    let FlatPtxLine::Label { id: ex } = lines[pos + 2] else {
        return None;
    };
    if back != label || ex != exit_label {
        return None;
    }
    Some(val)
}

/// Match and summarize a `WhileLtU32` counted accumulation loop at `lines[pc]` in O(1) time.
pub(super) fn try_step(
    s: &OpSpec,
    l: &CoreLaunch,
    n: u64,
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    fam: &mut Family,
    guide: &mut Guide,
) -> (out: Option<(usize, Ghost<AccumLoop>)>)
    requires
        static_vectors(s),
        grid_geometry(l),
        1 <= n <= 4294967296,
        n == grid_threads(l),
        pc < lines.len(),
        old(guide).sound(s),
    ensures
        final(guide).sound(s),
        out is Some ==> {
            let (latch, info) = out->Some_0;
            &&& info@.valid(s, l, lines@, old(fam), final(fam))
            &&& info@.header == pc
            &&& info@.latch == latch
            &&& info@.header + 3 <= latch
            &&& latch + 2 < lines.len()
        },
{
    if lines.len() - pc <= 9 {
        return None;
    }
    let FlatPtxLine::Label { id: label } = lines[pc] else { return None };
    if label == u32::MAX {
        return None;
    }
    let exit_label = label + 1;
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: cond_pred,
            op: CmpOp::Lt,
            lhs_r: iv,
            rhs_u32: U32Operand::Reg { reg: limit },
        },
    } = lines[pc + 1] else {
        return None;
    };
    let FlatPtxLine::BranchIf { pred: br_pred, negated: true, target_label } = lines[pc + 2] else {
        return None;
    };
    if br_pred.id != cond_pred.id || target_label != exit_label || iv.id == limit.id || (
    cond_pred.id as usize) >= fam.preds.len() {
        return None;
    }
    let start = pointers::const_u32(&fam.addr, iv)?;
    let bound = pointers::const_u32(&fam.addr, limit)?;

    // Determine latch candidate: body_len in {4, 6, 7} -> latch in {pc+7, pc+9, pc+10}.
    let (latch, step) = if let Some(val) = match_latch(lines, pc + 7, iv, label, exit_label) {
        (pc + 7, val)
    } else if let Some(val) = match_latch(lines, pc + 9, iv, label, exit_label) {
        (pc + 9, val)
    } else if let Some(val) = match_latch(lines, pc + 10, iv, label, exit_label) {
        (pc + 10, val)
    } else {
        return None;
    };

    let (trips, final_iv) = checked_loop_trips(start, bound, step)?;
    let (acc, commuted_arith, is_dot) = if latch == pc + 7 {
        let FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } },
        } = lines[pc + 6] else {
            return None;
        };
        if lhs_f.id == dst_f.id && reg.id != dst_f.id {
            (dst_f, false, false)
        } else if reg.id == dst_f.id && lhs_f.id != dst_f.id {
            (dst_f, true, false)
        } else {
            return None;
        }
    } else {
        let arith_pc = latch - 1;
        let FlatPtxLine::Inst { inst: KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } } =
            lines[arith_pc] else {
            return None;
        };
        if c_f.id != dst_f.id || a_f.id == dst_f.id || b_f.id == dst_f.id || a_f.id == b_f.id {
            return None;
        }
        (dst_f, false, true)
    };
    if acc.id as usize >= fam.regs.len() {
        return None;
    }
    let Some(acc0) = fam.regs[acc.id as usize] else { return None };
    if acc0.variable.is_some() {
        return None;
    }
    let (load_a, after_a, load_a_g) = match_load_plan(
        s,
        l,
        n,
        &fam.addr,
        &fam.stores,
        fam.h_count,
        fam.regs.len(),
        acc,
        iv,
        start,
        step,
        trips,
        lines,
        pc + 3,
        None,
    )?;
    let (load_b, load_b_g, commuted_final) = if !is_dot {
        let FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 { lhs_f, rhs_f32: F32Operand::Reg { reg }, .. },
        } = lines[pc + 6] else {
            return None;
        };
        let fa = if commuted_arith {
            lhs_f
        } else {
            reg
        };
        if fa.id != load_a.dst_f.id {
            return None;
        }
        (None, Ghost(None), commuted_arith)
    } else {
        let reuse = if latch == pc + 9 {
            if load_a.ptr_rd.id == load_a.shared_off.id {
                return None;
            }
            Some((load_a.shared_off, load_a.byte_stride))
        } else {
            None
        };
        let (lb, after_b, lb_g) = match_load_plan(
            s,
            l,
            n,
            &fam.addr,
            &fam.stores,
            fam.h_count,
            fam.regs.len(),
            acc,
            iv,
            start,
            step,
            trips,
            lines,
            after_a,
            reuse,
        )?;
        if after_b + 1 != latch || lb.base_rd.id == load_a.ptr_rd.id || lb.base_rd.id
            == load_a.shared_off.id || lb.ptr_rd.id == load_a.base_rd.id || lb.shared_off.id
            == load_a.base_rd.id || lb.dst_f.id == load_a.dst_f.id {
            return None;
        }
        let FlatPtxLine::Inst { inst: KernelInst::FmaRnF32 { a_f, b_f, .. } } =
            lines[after_b] else {
            return None;
        };
        let comm = if a_f.id == load_a.dst_f.id && b_f.id == lb.dst_f.id {
            false
        } else if a_f.id == lb.dst_f.id && b_f.id == load_a.dst_f.id {
            true
        } else {
            return None;
        };
        (Some(lb), Ghost(Some(lb_g@)), comm)
    };

    let step_sa = step * load_a.elem_stride;
    let range_a = s.domain.buffers[load_a.start_cell.buffer as usize].value_range;
    let pair = match load_b {
        None => None,
        Some(lb) => {
            let step_sb = step * lb.elem_stride;
            let range_b = s.domain.buffers[lb.start_cell.buffer as usize].value_range;
            Some((lb.start_cell, step_sb, range_b))
        },
    };
    let summary = sym_loop_accumulate(acc0, trips, load_a.start_cell, step_sa, range_a, pair)?;

    // Update `fam.addr` cleanly (caller discards `fam` on `None`).
    let ghost orig_fam = *fam;
    if !pointers::set_const_u32(&mut fam.addr, iv, final_iv) {
        return None;
    }
    let ghost b1 = fam.addr;
    if !pointers::clear_rd(&mut fam.addr, load_a.shared_off) {
        return None;
    }
    let ghost b2 = fam.addr;
    if !pointers::clear_rd(&mut fam.addr, load_a.ptr_rd) {
        return None;
    }
    let ghost b3 = fam.addr;
    let ghost mut b4 = fam.addr;
    let ghost mut b5 = fam.addr;
    if let Some(lb) = load_b {
        if !pointers::clear_rd(&mut fam.addr, lb.shared_off) {
            return None;
        }
        proof {
            b4 = fam.addr;
        }
        if !pointers::clear_rd(&mut fam.addr, lb.ptr_rd) {
            return None;
        }
        proof {
            b5 = fam.addr;
        }
    }
    let _ = guide.record_track_hint(s, acc, None);
    fam.preds.set(cond_pred.id as usize, Some(false));
    fam.regs.set(acc.id as usize, Some(summary.result));
    if trips > 0 {
        let last_a = SymCell {
            buffer: load_a.start_cell.buffer,
            scale: load_a.start_cell.scale,
            bias: load_a.start_cell.bias + (trips - 1) * step_sa,
        };
        let fa_val = sym_input(last_a, range_a);
        fam.regs.set(load_a.dst_f.id as usize, Some(fa_val));
        if let Some(lb) = load_b {
            let step_sb = step * lb.elem_stride;
            let last_b = SymCell {
                buffer: lb.start_cell.buffer,
                scale: lb.start_cell.scale,
                bias: lb.start_cell.bias + (trips - 1) * step_sb,
            };
            let range_b = s.domain.buffers[lb.start_cell.buffer as usize].value_range;
            let fb_val = sym_input(last_b, range_b);
            fam.regs.set(lb.dst_f.id as usize, Some(fb_val));
        }
    }
    let ghost info = AccumLoop {
        header: pc,
        latch,
        label,
        iv,
        limit,
        cond_pred,
        step,
        start,
        bound,
        trips,
        final_iv,
        acc,
        acc0,
        load_a: load_a_g@,
        load_b: load_b_g@,
        commuted_arith: commuted_final,
        summary,
    };
    proof {
        assert(addr_post_ok(&orig_fam.addr, &fam.addr, iv, final_iv, load_a_g@, load_b_g@)) by {
            reveal(addr_post_ok);
            assert forall|sp: &OpSpec, ctx: ThreadContext, pre: ThreadState, post: ThreadState|
             #[trigger]
                pointers::represented(sp, &orig_fam.addr, ctx, pre) && post.r == pre.r.update(
                    iv.id as int,
                    Some(final_iv as int),
                ) && post.rd.len() == pre.rd.len() && (forall|i: int|
                    0 <= i < pre.rd.len() && i != load_a_g@.shared_off.id as int && i
                        != load_a_g@.ptr_rd.id as int && (load_b_g@ is Some ==> i
                        != load_b_g@->Some_0.shared_off.id as int && i
                        != load_b_g@->Some_0.ptr_rd.id as int) ==> post.rd[i]
                        == pre.rd[i]) implies #[trigger] pointers::represented(
                sp,
                &fam.addr,
                ctx,
                post,
            ) by {
                let s1 = ThreadState { r: post.r, ..pre };
                pointers::lemma_set_const_u32_state(
                    sp,
                    &orig_fam.addr,
                    &b1,
                    ctx,
                    pre,
                    s1,
                    iv,
                    final_iv,
                );
                let s2 = ThreadState {
                    rd: s1.rd.update(
                        load_a.shared_off.id as int,
                        post.rd[load_a.shared_off.id as int],
                    ),
                    ..s1
                };
                pointers::lemma_clear_rd_state(sp, &b1, &b2, ctx, s1, s2, load_a.shared_off);
                let s3 = ThreadState {
                    rd: s2.rd.update(load_a.ptr_rd.id as int, post.rd[load_a.ptr_rd.id as int]),
                    ..s2
                };
                pointers::lemma_clear_rd_state(sp, &b2, &b3, ctx, s2, s3, load_a.ptr_rd);
                match load_b {
                    None => {
                        assert(s3.rd =~= post.rd);
                        pointers::lemma_frame(sp, &b3, ctx, s3, post);
                    },
                    Some(lb) => {
                        let s4 = ThreadState {
                            rd: s3.rd.update(
                                lb.shared_off.id as int,
                                post.rd[lb.shared_off.id as int],
                            ),
                            ..s3
                        };
                        pointers::lemma_clear_rd_state(sp, &b3, &b4, ctx, s3, s4, lb.shared_off);
                        let s5 = ThreadState {
                            rd: s4.rd.update(lb.ptr_rd.id as int, post.rd[lb.ptr_rd.id as int]),
                            ..s4
                        };
                        pointers::lemma_clear_rd_state(sp, &b4, &b5, ctx, s4, s5, lb.ptr_rd);
                        assert(s5.rd =~= post.rd);
                        pointers::lemma_frame(sp, &b5, ctx, s5, post);
                    },
                }
            }
        }
        assert(info.valid(s, l, lines@, &orig_fam, fam));
    }
    Some((latch, Ghost(info)))
}

/// Isolated address & cell-bounds facts for one loop-body element load.
proof fn lemma_load_cell_facts(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    info: &AccumLoop,
    lp: LoadPlan,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    t: u32,
    k: nat,
    pc: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        (t as nat) < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        info.load_ok(
            s,
            l,
            &before_fam.addr,
            before_fam.stores@,
            lp,
            before_fam.h_count,
            before_fam.regs@.len(),
            lines,
            pc,
        ),
        k < info.trips,
    ensures
        ({
            let iv_val = info.start as int + k as int * info.step as int;
            let byte_off = iv_val * lp.byte_stride as int;
            let stride_k = info.step as int * lp.elem_stride as int;
            let cell = affine::offset(lp.start_cell.at(t), stride_k as u32, k);
            let base_addr = element::at(
                s,
                ctx,
                lp.base_cell.buffer,
                seq![lp.base_cell.at(t).index as int],
            );
            let target_addr = element::at(s, ctx, lp.base_cell.buffer, seq![cell.index as int]);
            let w = cells_at::sym_writes(before_fam.stores@, t);
            &&& 0 <= byte_off <= u64::MAX
            &&& cell.buffer == lp.base_cell.buffer
            &&& (cell.index as int) < vector_len(s, lp.base_cell.buffer as int)
            &&& base_addr + byte_off == target_addr
            &&& 0 <= target_addr <= u64::MAX
            &&& !w.contains(cell)
            &&& coverage::declared(s, cell)
            &&& float::in_range(
                s.domain.buffers@[lp.base_cell.buffer as int].value_range,
                formula::old_at(s, inp)(cell),
            )
        }),
{
    hide(cells::binding);
    let iv_val = info.start as int + k as int * info.step as int;
    let byte_off = iv_val * lp.byte_stride as int;
    let b = lp.base_cell.buffer as int;
    let w = cells_at::sym_writes(before_fam.stores@, t);
    let stride_k = info.step as int * lp.elem_stride as int;
    let cell = affine::offset(lp.start_cell.at(t), stride_k as u32, k);
    assert(0 <= iv_val <= info.start as int + (info.trips - 1) as int * info.step as int) by {
        lemma_mul_inequality(0, k as int, info.step as int);
        lemma_mul_inequality(k as int, (info.trips - 1) as int, info.step as int);
    }
    assert(0 <= byte_off <= u64::MAX) by {
        lemma_mul_inequality(0, iv_val, lp.byte_stride as int);
        lemma_mul_inequality(
            iv_val,
            info.start as int + (info.trips - 1) as int * info.step as int,
            lp.byte_stride as int,
        );
    }
    let idx = lp.base_cell.scale as int * t as int + lp.base_cell.bias as int + iv_val
        * lp.elem_stride as int;
    assert(idx == lp.start_cell.scale as int * t as int + lp.start_cell.bias as int + k as int
        * stride_k) by (nonlinear_arith)
        requires
            idx == lp.base_cell.scale as int * t as int + lp.base_cell.bias as int + iv_val
                * lp.elem_stride as int,
            iv_val == info.start as int + k as int * info.step as int,
            lp.start_cell.scale == lp.base_cell.scale,
            lp.start_cell.bias as int == lp.base_cell.bias as int + info.start as int
                * lp.elem_stride as int,
            stride_k == info.step as int * lp.elem_stride as int,
    ;
    assert(0 <= idx < vector_len(s, b) && idx <= u32::MAX) by {
        lemma_mul_inequality(0, t as int, lp.start_cell.scale as int);
        lemma_mul_inequality(t as int, grid_threads(l) - 1, lp.start_cell.scale as int);
        lemma_mul_is_commutative(t as int, lp.start_cell.scale as int);
        lemma_mul_is_commutative(grid_threads(l) - 1, lp.start_cell.scale as int);
        lemma_mul_inequality(0, k as int, stride_k);
        lemma_mul_inequality(k as int, (info.trips - 1) as int, stride_k);
    }
    assert(cell == Cell { buffer: lp.base_cell.buffer, index: idx as u32 });
    assert(input_valid(s, inp)) by {
        reveal(cells::binding);
    }
    pointers::lemma_resolved_sym_dtype(s, l, &before_fam.addr, lp.base_rd, lp.dtype, lp.base_cell);
    lemma_vector_shape(s, inp, b);
    lemma_vector_index(s, inp, b, idx);
    lemma_vector_range(s, inp, b, idx);
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        lp.base_cell.buffer,
        seq![idx],
    );
    assert(lp.base_cell.scale as int * t as int + lp.base_cell.bias as int <= u32::MAX) by {
        lemma_mul_inequality(0, iv_val, lp.elem_stride as int);
    }
    let base_idx = lp.base_cell.at(t).index as int;
    let base_addr = element::at(s, ctx, lp.base_cell.buffer, seq![base_idx]);
    let target_addr = element::at(s, ctx, lp.base_cell.buffer, seq![idx]);
    assert(base_addr == ctx.params_u64[lp.base_cell.buffer] as int + base_idx * element::width(
        lp.dtype,
    ) && target_addr == ctx.params_u64[lp.base_cell.buffer] as int + idx * element::width(lp.dtype))
        by {
        assert(verimath_model::opspec::expr::buffer_dtype_at(s, lp.base_cell.buffer as int)
            == lp.dtype);
        assert(seq![base_idx][0] == base_idx);
        assert(seq![idx][0] == idx);
        if lp.dtype is Bf16 {
            assert(element::width(Storage::Bf16) == 2);
            assert(2 * base_idx == base_idx * 2 && 2 * idx == idx * 2);
        } else {
            assert(lp.dtype is F32);
            assert(element::width(Storage::F32) == 4);
            assert(4 * base_idx == base_idx * 4 && 4 * idx == idx * 4);
        }
    }
    assert(base_addr + byte_off == target_addr) by (nonlinear_arith)
        requires
            base_addr == ctx.params_u64[lp.base_cell.buffer] as int + lp.base_cell.at(
                t,
            ).index as int * element::width(lp.dtype),
            target_addr == ctx.params_u64[lp.base_cell.buffer] as int + idx * element::width(
                lp.dtype,
            ),
            lp.base_cell.at(t).index as int == lp.base_cell.scale as int * t as int
                + lp.base_cell.bias as int,
            idx == lp.base_cell.scale as int * t as int + lp.base_cell.bias as int + iv_val
                * lp.elem_stride as int,
            byte_off == iv_val * lp.byte_stride as int,
            lp.byte_stride as int == lp.elem_stride as int * element::width(lp.dtype),
    ;
    assert(!w.contains(cell)) by {
        assert forall|j: int| 0 <= j < w.len() implies #[trigger] w[j] != cell by {
            assert(before_fam.stores@[j].target != lp.base_cell.buffer);
        }
    }
}

/// Isolated 1-step `LdGlobalF32` or `LdGlobalBf16ToF32` transition.
#[verifier::rlimit(40)]
proof fn lemma_step_load_elem(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    lp: LoadPlan,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    step_idx: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: u32,
    cell: Cell,
    ld_pc: nat,
)
    requires
        static_vectors(s),
        cells::binding(s, inp, l.params@, ctx, mem),
        lp.dtype == Storage::F32 || lp.dtype == Storage::Bf16,
        cell.buffer == lp.base_cell.buffer,
        (cell.buffer as int) < s.domain.buffers@.len(),
        verimath_model::opspec::expr::access_at(s, cell.buffer as int) == Some(Access::In),
        verimath_model::opspec::expr::buffer_dtype_at(s, cell.buffer as int) == lp.dtype,
        (cell.index as int) < vector_len(s, cell.buffer as int),
        !cells_at::sym_writes(before_fam.stores@, t).contains(cell),
        coverage::declared(s, cell),
        lp.dst_f.id < pre.f.len(),
        lp.ptr_rd.id < pre.rd.len(),
        match lp.tmp_h {
            Some(h) => lp.dtype == Storage::Bf16 && h.id < pre.h.len(),
            None => lp.dtype == Storage::F32,
        },
        ld_pc < lines.len(),
        lines[ld_pc as int] == (FlatPtxLine::Inst {
            inst: match lp.tmp_h {
                Some(tmp_h) => KernelInst::LdGlobalBf16ToF32 {
                    dst_f: lp.dst_f,
                    tmp_h,
                    addr_rd: lp.ptr_rd,
                },
                None => KernelInst::LdGlobalF32 { dst_f: lp.dst_f, addr_rd: lp.ptr_rd },
            },
        }),
        spec_state_well_formed(pre),
        pre.pc == ld_pc,
        spec_current_rd(pre, lp.ptr_rd) == Ok(
            element::at(s, ctx, cell.buffer, seq![cell.index as int]),
        ),
        next_prefix(lines, ctx, init, step_idx, pre),
        ideal_after(lines, ctx, init, step_idx) == Some(v),
        spec_collect_trace_events(lines, ctx, init, step_idx) == events,
        image::represented(
            s,
            inp,
            ctx,
            pre,
            v,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        ),
        coverage::tracking(s, inp, ctx, events, cells_at::sym_writes(before_fam.stores@, t)),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, step_idx + 1);
            let u = ideal_after(lines, ctx, init, step_idx + 1);
            let ev2 = spec_collect_trace_events(lines, ctx, init, step_idx + 1);
            let expected = formula::old_at(s, inp)(cell);
            &&& next_prefix(lines, ctx, init, step_idx + 1, post)
            &&& spec_state_well_formed(post)
            &&& post.pc == ld_pc + 1
            &&& post.h.len() == pre.h.len()
            &&& post.r == pre.r
            &&& post.rd == pre.rd
            &&& post.p == pre.p
            &&& post.mem == pre.mem
            &&& u is Some
            &&& u->Some_0.words == v.words
            &&& post.f.len() == pre.f.len()
            &&& (forall|j: int|
                0 <= j < pre.f.len() && j != lp.dst_f.id as int ==> post.f[j] == pre.f[j])
            &&& (forall|id: u32|
                id != lp.dst_f.id ==> #[trigger] u->Some_0.regs.get(id) == v.regs.get(id))
            &&& spec_current_f(post, lp.dst_f) is Ok
            &&& Storage::F32.finite(spec_current_f(post, lp.dst_f)->Ok_0)
            &&& Storage::F32.decode(spec_current_f(post, lp.dst_f)->Ok_0) == expected
            &&& ideal_reg(post, u->Some_0, lp.dst_f) == Some(Cut::point(expected))
            &&& image::represented(
                s,
                inp,
                ctx,
                post,
                u->Some_0,
                cells_at::sym_writes(before_fam.stores@, t),
                cells_at::sym_values(before_fam.stores@, t),
            )
            &&& coverage::tracking(s, inp, ctx, ev2, cells_at::sym_writes(before_fam.stores@, t))
        }),
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let w = cells_at::sym_writes(before_fam.stores@, t);
    let f = cells_at::sym_values(before_fam.stores@, t);
    let target_addr = element::at(s, ctx, cell.buffer, seq![cell.index as int]);
    let loaded_f = cells_at::sample(cell);
    cells_at::lemma_value(s, w, f, cell);
    image::lemma_value(s, inp, l.params@, ctx, mem, pre, v, w, f, cell, loaded_f);
    lemma_first_uninit_byte_none_iff_initialized(pre.mem, target_addr, element::width(lp.dtype));
    let raw_bits = element::load(lp.dtype, pre.mem, target_addr);
    let ideal_c = ideal_cell(pre, v, lp.dtype, target_addr);
    let expected = formula::old_at(s, inp)(cell);
    assert(lp.dtype.finite(raw_bits) && lp.dtype.decode(raw_bits) == expected);
    assert(ideal_c == Some(Cut::point(expected)));
    let u3 = write_ideal_reg(v, lp.dst_f, v.words.get(target_addr));
    let (wide, s3, e3) = if let Some(tmp_h) = lp.tmp_h {
        let wword = float::lemma_widen(
            ctx.target_arch,
            loaded_f,
            formula::old_at(s, inp),
            raw_bits,
            ideal_c,
        );
        lemma_widen_value(raw_bits);
        let inner = ThreadState {
            h: pre.h.update(tmp_h.id as int, Some(raw_bits)),
            f: pre.f.update(lp.dst_f.id as int, Some(wword)),
            ..pre
        };
        let ev = MemoryEvent {
            step_index: step_idx,
            pc: pre.pc,
            is_write: false,
            addr: target_addr,
            width: 2,
            bytes: seq![pre.mem[target_addr] % 256, pre.mem[target_addr + 1] % 256],
        };
        assert(bf16::spec_load(ctx, pre, lp.dst_f, tmp_h, lp.ptr_rd, step_idx) == Ok((inner, ev)))
            by {
            reveal_with_fuel(spec_bytes_initialized, 3);
        }
        (wword, spec_with_pc(inner, pre.pc + 1), ev)
    } else {
        let ev = MemoryEvent {
            step_index: step_idx,
            pc: pre.pc,
            is_write: false,
            addr: target_addr,
            width: 4,
            bytes: seq![
                pre.mem[target_addr] % 256,
                pre.mem[target_addr + 1] % 256,
                pre.mem[target_addr + 2] % 256,
                pre.mem[target_addr + 3] % 256,
            ],
        };
        assert(spec_load_global_f32(pre, lp.ptr_rd) == Ok(raw_bits)) by {
            reveal_with_fuel(spec_bytes_initialized, 5);
        }
        (raw_bits, spec_with_pc(spec_set_f(pre, lp.dst_f.id, raw_bits), pre.pc + 1), ev)
    };
    assert(spec_step(lines, ctx, pre) == StepOutcome::Next(s3)) by {
        reveal(spec_step);
    }
    assert(ideal_step(lines, ctx, pre, v) == Some(u3)) by {
        reveal(ideal_step);
    }
    assert(spec_step_mem_event(lines, ctx, pre, step_idx) == Some(e3)) by {
        reveal(spec_step_mem_event);
    }
    assert(ideal_reg(s3, u3, lp.dst_f) == Some(Cut::point(expected)));
    lemma_prefix_state(lines, ctx, init, step_idx, pre);
    lemma_extend_prefix(lines, ctx, init, step_idx, pre, s3);
    assert(ideal_after(lines, ctx, init, step_idx + 1) == ideal_step(lines, ctx, pre, v));
    assert(spec_collect_trace_events(lines, ctx, init, step_idx + 1) == events.push(e3));
    vstd::arithmetic::power2::lemma2_to64();
    assert(0 <= wide < 4294967296);
    assert(spec_state_well_formed(s3));
    image::lemma_frame(s, inp, ctx, pre, v, s3, u3, w, f);
    assert(coverage::recorded(s, w, cell, false, w));
    coverage::lemma_extend(s, inp, l.params@, ctx, mem, events, w, cell, e3, w);
}

proof fn lemma_load_element_step(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    info: &AccumLoop,
    lp: LoadPlan,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    step_idx: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: u32,
    k: nat,
    pc: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        (t as nat) < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        info.load_ok(
            s,
            l,
            &before_fam.addr,
            before_fam.stores@,
            lp,
            before_fam.h_count,
            before_fam.regs@.len(),
            lines,
            pc,
        ),
        k < info.trips,
        spec_state_well_formed(pre),
        pre.pc == pc,
        pre.h.len() == before_fam.h_count,
        pre.r.len() == before_fam.addr_r_len(),
        pre.rd.len() == before_fam.addr_rd_len(),
        info.iv.id < pre.r.len(),
        pre.r[info.iv.id as int] == Some(info.start as int + k as int * info.step as int),
        pre.f.len() == before_fam.regs@.len(),
        spec_current_rd(pre, lp.base_rd) == Ok(
            element::at(s, ctx, lp.base_cell.buffer, seq![lp.base_cell.at(t).index as int]),
        ),
        lp.off_rd is None ==> spec_current_rd(pre, lp.shared_off) == Ok(
            (info.start as int + k as int * info.step as int) * lp.byte_stride as int,
        ),
        next_prefix(lines, ctx, init, step_idx, pre),
        ideal_after(lines, ctx, init, step_idx) == Some(v),
        spec_collect_trace_events(lines, ctx, init, step_idx) == events,
        image::represented(
            s,
            inp,
            ctx,
            pre,
            v,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        ),
        coverage::tracking(s, inp, ctx, events, cells_at::sym_writes(before_fam.stores@, t)),
    ensures
        ({
            let m: nat = lp.steps();
            let post = spec_trace_state_after(lines, ctx, init, step_idx + m);
            let u = ideal_after(lines, ctx, init, step_idx + m);
            let ev2 = spec_collect_trace_events(lines, ctx, init, step_idx + m);
            let cell = affine::offset(
                lp.start_cell.at(t),
                (info.step as int * lp.elem_stride as int) as u32,
                k,
            );
            let expected = formula::old_at(s, inp)(cell);
            &&& next_prefix(lines, ctx, init, step_idx + m, post)
            &&& spec_state_well_formed(post)
            &&& post.pc == pc + m
            &&& post.h.len() == pre.h.len()
            &&& post.r == pre.r
            &&& post.p == pre.p
            &&& post.mem == pre.mem
            &&& post.rd.len() == pre.rd.len()
            &&& (forall|j: int|
                0 <= j < pre.rd.len() && j != lp.ptr_rd.id as int && (lp.off_rd is Some ==> j
                    != lp.shared_off.id as int) ==> post.rd[j] == pre.rd[j])
            &&& (lp.off_rd is Some && lp.ptr_rd.id != lp.shared_off.id ==> spec_current_rd(
                post,
                lp.shared_off,
            ) == Ok((info.start as int + k as int * info.step as int) * lp.byte_stride as int))
            &&& u is Some
            &&& u->Some_0.words == v.words
            &&& post.f.len() == pre.f.len()
            &&& (forall|j: int|
                0 <= j < pre.f.len() && j != lp.dst_f.id as int ==> post.f[j] == pre.f[j])
            &&& (forall|id: u32|
                #![trigger u->Some_0.regs.get(id)]
                #![trigger v.regs.get(id)]
                id != lp.dst_f.id ==> u->Some_0.regs.get(id) == v.regs.get(id))
            &&& spec_current_f(post, lp.dst_f) is Ok
            &&& Storage::F32.finite(spec_current_f(post, lp.dst_f)->Ok_0)
            &&& Storage::F32.decode(spec_current_f(post, lp.dst_f)->Ok_0) == expected
            &&& float::in_range(s.domain.buffers@[lp.base_cell.buffer as int].value_range, expected)
            &&& ideal_reg(post, u->Some_0, lp.dst_f) == Some(Cut::point(expected))
            &&& image::represented(
                s,
                inp,
                ctx,
                post,
                u->Some_0,
                cells_at::sym_writes(before_fam.stores@, t),
                cells_at::sym_values(before_fam.stores@, t),
            )
            &&& coverage::tracking(s, inp, ctx, ev2, cells_at::sym_writes(before_fam.stores@, t))
        }),
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    lemma_load_cell_facts(s, l, lines, before_fam, info, lp, inp, ctx, mem, t, k, pc);
    let iv_val = info.start as int + k as int * info.step as int;
    let byte_off = iv_val * lp.byte_stride as int;
    let w = cells_at::sym_writes(before_fam.stores@, t);
    let f = cells_at::sym_values(before_fam.stores@, t);
    let stride_k = info.step as int * lp.elem_stride as int;
    let cell = affine::offset(lp.start_cell.at(t), stride_k as u32, k);
    let base_addr = element::at(s, ctx, lp.base_cell.buffer, seq![lp.base_cell.at(t).index as int]);

    let (s1, idx1, add_pc) = if let Some(off) = lp.off_rd {
        steps::lemma_step_mul_wide(
            lines,
            ctx,
            init,
            step_idx,
            pre,
            v,
            events,
            off,
            info.iv,
            lp.byte_stride,
            iv_val,
        );
        (spec_trace_state_after(lines, ctx, init, step_idx + 1), step_idx + 1, pc + 1)
    } else {
        (pre, step_idx, pc)
    };
    let (lhs_rd, rhs_rd, lv, rv) = if lp.commuted_add_ptr {
        (lp.shared_off, lp.base_rd, byte_off, base_addr)
    } else {
        (lp.base_rd, lp.shared_off, base_addr, byte_off)
    };
    steps::lemma_step_add_u64(
        lines,
        ctx,
        init,
        idx1,
        s1,
        v,
        events,
        lp.ptr_rd,
        lhs_rd,
        rhs_rd,
        lv,
        rv,
    );
    let s2 = spec_trace_state_after(lines, ctx, init, idx1 + 1);
    image::lemma_frame(s, inp, ctx, pre, v, s2, v, w, f);
    pointers::lemma_resolved_sym_dtype(s, l, &before_fam.addr, lp.base_rd, lp.dtype, lp.base_cell);
    lemma_step_load_elem(
        s,
        l,
        lines,
        before_fam,
        lp,
        inp,
        ctx,
        mem,
        init,
        idx1 + 1,
        s2,
        v,
        events,
        t,
        cell,
        add_pc + 1,
    );
}

/// Isolated 1-step `AddRnF32` / `FmaRnF32` accumulation transition inside one loop trip.
proof fn lemma_loop_arith_step(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    info: &AccumLoop,
    inp: &InputState,
    ctx: ThreadContext,
    init: ThreadState,
    sb_step: nat,
    sb_state: ThreadState,
    vb: IdealValues,
    evb: Seq<MemoryEvent>,
    t: u32,
    k: nat,
    arith_pc: nat,
)
    requires
        static_vectors(s),
        k < info.trips,
        info.acc.id < before_fam.regs@.len(),
        info.load_a.dst_f.id < before_fam.regs@.len(),
        info.load_a.dst_f.id != info.acc.id,
        (info.load_a.start_cell.buffer as int) < s.domain.buffers@.len(),
        match info.load_b {
            None => {
                &&& arith_pc < lines.len()
                &&& info.latch == arith_pc + 1
                &&& lines[arith_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddRnF32 {
                        dst_f: info.acc,
                        lhs_f: if info.commuted_arith {
                            info.load_a.dst_f
                        } else {
                            info.acc
                        },
                        rhs_f32: F32Operand::Reg {
                            reg: if info.commuted_arith {
                                info.acc
                            } else {
                                info.load_a.dst_f
                            },
                        },
                    },
                })
            },
            Some(lb) => {
                &&& arith_pc < lines.len()
                &&& info.latch == arith_pc + 1
                &&& lb.dst_f.id < before_fam.regs@.len()
                &&& lb.dst_f.id != info.acc.id && lb.dst_f.id != info.load_a.dst_f.id
                &&& (lb.start_cell.buffer as int) < s.domain.buffers@.len()
                &&& lines[arith_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::FmaRnF32 {
                        dst_f: info.acc,
                        a_f: if info.commuted_arith {
                            lb.dst_f
                        } else {
                            info.load_a.dst_f
                        },
                        b_f: if info.commuted_arith {
                            info.load_a.dst_f
                        } else {
                            lb.dst_f
                        },
                        c_f: info.acc,
                    },
                })
            },
        },
        info.summary.well_formed(
            info.acc0,
            info.trips,
            info.load_a.start_cell,
            info.step_stride_a(),
            s.domain.buffers@[info.load_a.start_cell.buffer as int].value_range,
            info.pair_for(s),
        ),
        spec_state_well_formed(sb_state),
        sb_state.pc == arith_pc,
        sb_state.f.len() == before_fam.regs@.len(),
        spec_current_f(sb_state, info.acc) is Ok,
        info.summary.invariant_at(
            t,
            info.load_a.start_cell,
            info.step_stride_a(),
            info.raw_pair(),
            k,
            formula::old_at(s, inp),
            spec_current_f(sb_state, info.acc)->Ok_0,
            ideal_reg(sb_state, vb, info.acc),
        ),
        ({
            let ca = affine::offset(info.load_a.start_cell.at(t), info.step_stride_a(), k);
            let ea = formula::old_at(s, inp)(ca);
            &&& spec_current_f(sb_state, info.load_a.dst_f) is Ok
            &&& Storage::F32.finite(spec_current_f(sb_state, info.load_a.dst_f)->Ok_0)
            &&& Storage::F32.decode(spec_current_f(sb_state, info.load_a.dst_f)->Ok_0) == ea
            &&& float::in_range(
                s.domain.buffers@[info.load_a.start_cell.buffer as int].value_range,
                ea,
            )
            &&& ideal_reg(sb_state, vb, info.load_a.dst_f) == Some(Cut::point(ea))
        }),
        info.load_b is Some ==> {
            let lb = info.load_b->Some_0;
            let cb = affine::offset(
                lb.start_cell.at(t),
                (info.step as int * lb.elem_stride as int) as u32,
                k,
            );
            let eb = formula::old_at(s, inp)(cb);
            &&& spec_current_f(sb_state, lb.dst_f) is Ok
            &&& Storage::F32.finite(spec_current_f(sb_state, lb.dst_f)->Ok_0)
            &&& Storage::F32.decode(spec_current_f(sb_state, lb.dst_f)->Ok_0) == eb
            &&& float::in_range(s.domain.buffers@[lb.start_cell.buffer as int].value_range, eb)
            &&& ideal_reg(sb_state, vb, lb.dst_f) == Some(Cut::point(eb))
        },
        next_prefix(lines, ctx, init, sb_step, sb_state),
        ideal_after(lines, ctx, init, sb_step) == Some(vb),
        spec_collect_trace_events(lines, ctx, init, sb_step) == evb,
        image::represented(
            s,
            inp,
            ctx,
            sb_state,
            vb,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        ),
    ensures
        ({
            let post = spec_trace_state_after(lines, ctx, init, sb_step + 1);
            let u = ideal_after(lines, ctx, init, sb_step + 1);
            &&& next_prefix(lines, ctx, init, sb_step + 1, post)
            &&& spec_state_well_formed(post)
            &&& post.pc == info.latch
            &&& post.h == sb_state.h && post.r == sb_state.r && post.rd == sb_state.rd && post.p
                == sb_state.p && post.mem == sb_state.mem
            &&& post.f.len() == sb_state.f.len()
            &&& (forall|j: int|
                0 <= j < sb_state.f.len() && j != info.acc.id as int ==> post.f[j] == sb_state.f[j])
            &&& u is Some && u->Some_0.words == vb.words
            &&& (forall|id: u32|
                #![trigger u->Some_0.regs.get(id)]
                #![trigger vb.regs.get(id)]
                id != info.acc.id ==> u->Some_0.regs.get(id) == vb.regs.get(id))
            &&& spec_current_f(post, info.acc) is Ok
            &&& info.summary.invariant_at(
                t,
                info.load_a.start_cell,
                info.step_stride_a(),
                info.raw_pair(),
                k + 1,
                formula::old_at(s, inp),
                spec_current_f(post, info.acc)->Ok_0,
                ideal_reg(post, u->Some_0, info.acc),
            )
            &&& spec_collect_trace_events(lines, ctx, init, sb_step + 1) == evb
            &&& image::represented(
                s,
                inp,
                ctx,
                post,
                u->Some_0,
                cells_at::sym_writes(before_fam.stores@, t),
                cells_at::sym_values(before_fam.stores@, t),
            )
        }),
{
    hide(image::represented);
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let arith_inst = lines[arith_pc as int]->Inst_inst;
    let word_acc = spec_current_f(sb_state, info.acc)->Ok_0;
    let ideal_acc = ideal_reg(sb_state, vb, info.acc);
    let word_a = spec_current_f(sb_state, info.load_a.dst_f)->Ok_0;
    let word_b = match info.load_b {
        None => 0x3f80_0000int,
        Some(lb) => spec_current_f(sb_state, lb.dst_f)->Ok_0,
    };
    lemma_loop_accum_step(
        info.summary,
        info.acc0,
        info.trips,
        info.load_a.start_cell,
        info.step_stride_a(),
        s.domain.buffers@[info.load_a.start_cell.buffer as int].value_range,
        info.pair_for(s),
        t,
        k,
        formula::old_at(s, inp),
        ctx.target_arch,
        word_acc,
        ideal_acc,
        word_a,
        word_b,
    );
    let res = fma_rn_f32(ctx.target_arch, word_a, word_b, word_acc);
    match info.load_b {
        None => {
            crate::model_proofs::hardware_rounding::fused::lemma_results(
                ctx.target_arch,
                word_a,
                word_acc,
            );
            if !info.commuted_arith {
                let xa = verimath_model::rounding::binary_value(Storage::F32, word_acc);
                let xb = verimath_model::rounding::binary_value(Storage::F32, word_a);
                reveal(verimath_model::number::rat_add);
                lemma_mul_is_commutative(xa.den as int, xb.den as int);
                assert(verimath_model::number::rat_add(xa, xb) == verimath_model::number::rat_add(
                    xb,
                    xa,
                ));
                assert(add_rn_f32(ctx.target_arch, word_acc, word_a) == add_rn_f32(
                    ctx.target_arch,
                    word_a,
                    word_acc,
                )) by {
                    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

                }
            }
            assert(spec_scalar_result(arith_inst, ctx.target_arch, sb_state) == Ok(res)) by {
                reveal(spec_scalar_result);
            }
        },
        Some(_) => {
            if info.commuted_arith {
                let xa = verimath_model::rounding::binary_value(Storage::F32, word_a);
                let xb = verimath_model::rounding::binary_value(Storage::F32, word_b);
                reveal(verimath_model::number::rat_mul);
                lemma_mul_is_commutative(xb.num, xa.num);
                lemma_mul_is_commutative(xb.den as int, xa.den as int);
                assert(verimath_model::number::rat_mul(xb, xa) == verimath_model::number::rat_mul(
                    xa,
                    xb,
                ));
                assert(fma_rn_f32(ctx.target_arch, word_b, word_a, word_acc) == res) by {
                    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

                }
            }
            assert(spec_scalar_result(arith_inst, ctx.target_arch, sb_state) == Ok(res)) by {
                reveal(spec_scalar_result);
            }
        },
    }
    let raw_pair = info.raw_pair();
    let run_next = affine::Run {
        last: k as u32,
        stride: info.step_stride_a(),
        pair: match raw_pair {
            Some((b, sb)) => Some((b.at(t), sb)),
            None => None,
        },
    };
    let next_exact = affine::series(
        info.load_a.start_cell.at(t),
        run_next,
        k,
        formula::old_at(s, inp),
    ) + real_dy(info.summary.seed);
    assert(ideal_transfer(arith_inst, sb_state, vb) == Some(
        write_ideal_reg(vb, info.acc, Some(Cut::point(next_exact))),
    )) by {
        reveal(affine::series);
        let at = formula::old_at(s, inp);
        let exact_prev = if k == 0 {
            real_dy(info.summary.seed)
        } else {
            let run_prev = affine::Run { last: (k - 1) as u32, ..run_next };
            affine::series(info.load_a.start_cell.at(t), run_prev, (k - 1) as nat, at) + real_dy(
                info.summary.seed,
            )
        };
        let da = Storage::F32.decode(word_a);
        match info.load_b {
            None => {
                verimath_check::model_proofs::analysis::addition::lemma_add_points(exact_prev, da);
                verimath_check::model_proofs::analysis::addition::lemma_add_points(da, exact_prev);
            },
            Some(_) => {
                let db = Storage::F32.decode(word_b);
                verimath_check::model_proofs::analysis::ring::lemma_mul_points(da, db);
                verimath_check::model_proofs::analysis::ring::lemma_mul_points(db, da);
                verimath_check::model_proofs::analysis::addition::lemma_add_points(
                    da * db,
                    exact_prev,
                );
                verimath_check::model_proofs::analysis::addition::lemma_add_points(
                    db * da,
                    exact_prev,
                );
                assert(db * da == da * db) by (nonlinear_arith);
            },
        }
        assert(next_exact == (match info.load_b {
            None => da + exact_prev,
            Some(_) => da * Storage::F32.decode(word_b) + exact_prev,
        })) by {
            if k > 0 {
                let run_prev = affine::Run { last: (k - 1) as u32, ..run_next };
                lemma_series_last_eq(
                    info.load_a.start_cell.at(t),
                    run_prev,
                    run_next,
                    (k - 1) as nat,
                    at,
                );
            }
        }
    }
    steps::lemma_step_scalar_arith(
        lines,
        ctx,
        init,
        sb_step,
        sb_state,
        vb,
        evb,
        arith_inst,
        info.acc,
        res,
        Cut::point(next_exact),
    );
    let post = spec_trace_state_after(lines, ctx, init, sb_step + 1);
    let u = ideal_after(lines, ctx, init, sb_step + 1)->Some_0;
    image::lemma_frame(
        s,
        inp,
        ctx,
        sb_state,
        vb,
        post,
        u,
        cells_at::sym_writes(before_fam.stores@, t),
        cells_at::sym_values(before_fam.stores@, t),
    );
}

proof fn lemma_loop_trip(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    info: &AccumLoop,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    step_idx: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: u32,
    k: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        spec_labels_unique(lines),
        (t as nat) < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        k < info.trips,
        info.load_a.off_rd is Some,
        loop_layout(lines, info.counted()),
        info.step > 0,
        info.iv.id != info.limit.id,
        info.final_iv as int == final_iv(info.start as int, info.bound as int, info.step as int),
        info.trips as nat == trips(info.start as int, info.bound as int, info.step as int),
        info.cond_pred.id < pre.p.len(),
        info.acc.id < before_fam.regs@.len(),
        info.load_ok(
            s,
            l,
            &before_fam.addr,
            before_fam.stores@,
            info.load_a,
            before_fam.h_count,
            before_fam.regs@.len(),
            lines,
            (info.header + 3) as nat,
        ),
        match info.load_b {
            None => {
                &&& info.latch == info.header + 7
                &&& lines[info.header as int + 6] == (FlatPtxLine::Inst {
                    inst: KernelInst::AddRnF32 {
                        dst_f: info.acc,
                        lhs_f: if info.commuted_arith {
                            info.load_a.dst_f
                        } else {
                            info.acc
                        },
                        rhs_f32: F32Operand::Reg {
                            reg: if info.commuted_arith {
                                info.acc
                            } else {
                                info.load_a.dst_f
                            },
                        },
                    },
                })
            },
            Some(lb) => {
                let b_pc: nat = (info.header + 6) as nat;
                let arith_pc: nat = if lb.off_rd is Some {
                    (info.header + 9) as nat
                } else {
                    (info.header + 8) as nat
                };
                &&& info.latch == arith_pc + 1
                &&& lb.base_rd.id != info.load_a.ptr_rd.id
                &&& lb.base_rd.id != info.load_a.shared_off.id
                &&& lb.dst_f.id != info.load_a.dst_f.id
                &&& (lb.off_rd is None ==> lb.shared_off == info.load_a.shared_off && lb.byte_stride
                    == info.load_a.byte_stride && info.load_a.ptr_rd.id
                    != info.load_a.shared_off.id)
                &&& info.load_ok(
                    s,
                    l,
                    &before_fam.addr,
                    before_fam.stores@,
                    lb,
                    before_fam.h_count,
                    before_fam.regs@.len(),
                    lines,
                    b_pc,
                )
                &&& lines[arith_pc as int] == (FlatPtxLine::Inst {
                    inst: KernelInst::FmaRnF32 {
                        dst_f: info.acc,
                        a_f: if info.commuted_arith {
                            lb.dst_f
                        } else {
                            info.load_a.dst_f
                        },
                        b_f: if info.commuted_arith {
                            info.load_a.dst_f
                        } else {
                            lb.dst_f
                        },
                        c_f: info.acc,
                    },
                })
            },
        },
        info.summary.well_formed(
            info.acc0,
            info.trips,
            info.load_a.start_cell,
            info.step_stride_a(),
            s.domain.buffers@[info.load_a.start_cell.buffer as int].value_range,
            info.pair_for(s),
        ),
        spec_state_well_formed(pre),
        pre.pc == info.header,
        pre.h.len() == before_fam.h_count,
        pre.r.len() == before_fam.addr_r_len(),
        pre.rd.len() == before_fam.addr_rd_len(),
        info.iv.id < pre.r.len(),
        info.limit.id < pre.r.len(),
        pre.r[info.iv.id as int] == Some(info.start as int + k as int * info.step as int),
        pre.r[info.limit.id as int] == Some(info.bound as int),
        pre.f.len() == before_fam.regs@.len(),
        spec_current_rd(pre, info.load_a.base_rd) == Ok(
            element::at(
                s,
                ctx,
                info.load_a.base_cell.buffer,
                seq![info.load_a.base_cell.at(t).index as int],
            ),
        ),
        info.load_b is Some ==> spec_current_rd(pre, info.load_b->Some_0.base_rd) == Ok(
            element::at(
                s,
                ctx,
                info.load_b->Some_0.base_cell.buffer,
                seq![info.load_b->Some_0.base_cell.at(t).index as int],
            ),
        ),
        spec_current_f(pre, info.acc) is Ok,
        info.summary.invariant_at(
            t,
            info.load_a.start_cell,
            info.step_stride_a(),
            info.raw_pair(),
            k,
            formula::old_at(s, inp),
            spec_current_f(pre, info.acc)->Ok_0,
            ideal_reg(pre, v, info.acc),
        ),
        next_prefix(lines, ctx, init, step_idx, pre),
        ideal_after(lines, ctx, init, step_idx) == Some(v),
        spec_collect_trace_events(lines, ctx, init, step_idx) == events,
        image::represented(
            s,
            inp,
            ctx,
            pre,
            v,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        ),
        coverage::tracking(s, inp, ctx, events, cells_at::sym_writes(before_fam.stores@, t)),
    ensures
        ({
            let trip_steps: nat = 5 + info.body_len();
            let post = spec_trace_state_after(lines, ctx, init, step_idx + trip_steps);
            let u = ideal_after(lines, ctx, init, step_idx + trip_steps);
            let ev2 = spec_collect_trace_events(lines, ctx, init, step_idx + trip_steps);
            &&& next_prefix(lines, ctx, init, step_idx + trip_steps, post)
            &&& spec_state_well_formed(post)
            &&& post.pc == info.header
            &&& post.h.len() == pre.h.len()
            &&& post.r == pre.r.update(
                info.iv.id as int,
                Some(info.start as int + (k + 1) as int * info.step as int),
            )
            &&& post.p == pre.p.update(info.cond_pred.id as int, Some(true))
            &&& post.mem == pre.mem
            &&& post.rd.len() == pre.rd.len()
            &&& (forall|j: int|
                0 <= j < pre.rd.len() && j != info.load_a.shared_off.id as int && j
                    != info.load_a.ptr_rd.id as int && (info.load_b is Some ==> j
                    != info.load_b->Some_0.shared_off.id as int && j
                    != info.load_b->Some_0.ptr_rd.id as int) ==> post.rd[j] == pre.rd[j])
            &&& u is Some
            &&& u->Some_0.words == v.words
            &&& post.f.len() == pre.f.len()
            &&& (forall|j: int|
                0 <= j < pre.f.len() && j != info.acc.id as int && j != info.load_a.dst_f.id as int
                    && (info.load_b is Some ==> j != info.load_b->Some_0.dst_f.id as int)
                    ==> post.f[j] == pre.f[j])
            &&& (forall|id: u32|
                #![trigger u->Some_0.regs.get(id)]
                #![trigger v.regs.get(id)]
                id != info.acc.id && id != info.load_a.dst_f.id && (info.load_b is Some ==> id
                    != info.load_b->Some_0.dst_f.id) ==> u->Some_0.regs.get(id) == v.regs.get(id))
            &&& spec_current_f(post, info.acc) is Ok
            &&& info.summary.invariant_at(
                t,
                info.load_a.start_cell,
                info.step_stride_a(),
                info.raw_pair(),
                k + 1,
                formula::old_at(s, inp),
                spec_current_f(post, info.acc)->Ok_0,
                ideal_reg(post, u->Some_0, info.acc),
            )
            &&& ({
                let ca = affine::offset(info.load_a.start_cell.at(t), info.step_stride_a(), k);
                &&& spec_current_f(post, info.load_a.dst_f) is Ok
                &&& Storage::F32.finite(spec_current_f(post, info.load_a.dst_f)->Ok_0)
                &&& Storage::F32.decode(spec_current_f(post, info.load_a.dst_f)->Ok_0)
                    == formula::old_at(s, inp)(ca)
                &&& ideal_reg(post, u->Some_0, info.load_a.dst_f) == Some(
                    Cut::point(formula::old_at(s, inp)(ca)),
                )
            })
            &&& (info.load_b is Some ==> {
                let lb = info.load_b->Some_0;
                let cb = affine::offset(
                    lb.start_cell.at(t),
                    (info.step as int * lb.elem_stride as int) as u32,
                    k,
                );
                &&& spec_current_f(post, lb.dst_f) is Ok
                &&& Storage::F32.finite(spec_current_f(post, lb.dst_f)->Ok_0)
                &&& Storage::F32.decode(spec_current_f(post, lb.dst_f)->Ok_0) == formula::old_at(
                    s,
                    inp,
                )(cb)
                &&& ideal_reg(post, u->Some_0, lb.dst_f) == Some(
                    Cut::point(formula::old_at(s, inp)(cb)),
                )
            })
            &&& image::represented(
                s,
                inp,
                ctx,
                post,
                u->Some_0,
                cells_at::sym_writes(before_fam.stores@, t),
                cells_at::sym_values(before_fam.stores@, t),
            )
            &&& coverage::tracking(s, inp, ctx, ev2, cells_at::sym_writes(before_fam.stores@, t))
        }),
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(registers::represented);
    hide(Family::represents);
    let c = info.counted();
    let iv_val = info.start as int + k as int * info.step as int;
    assert(iv_val < info.bound as int) by {
        assert((info.start as int + (info.trips - 1) as int * info.step as int) < info.bound as int)
            by {
            // From trips definition: trips = 1 + (bound - start - 1) / step
            lemma_fundamental_div_mod(info.bound as int - info.start as int - 1, info.step as int);
            lemma_mod_bound(info.bound as int - info.start as int - 1, info.step as int);
            lemma_mul_is_commutative(info.step as int, (info.trips - 1) as int);
        }
        lemma_mul_inequality(k as int, (info.trips - 1) as int, info.step as int);
    }
    steps::lemma_header_enter(
        lines,
        ctx,
        c,
        init,
        step_idx,
        pre,
        v,
        events,
        iv_val,
        info.bound as int,
    );
    let entry = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 3);
    image::lemma_frame(
        s,
        inp,
        ctx,
        pre,
        v,
        entry,
        v,
        cells_at::sym_writes(before_fam.stores@, t),
        cells_at::sym_values(before_fam.stores@, t),
    );
    // Load A (3 steps)
    lemma_load_element_step(
        s,
        l,
        lines,
        before_fam,
        info,
        info.load_a,
        inp,
        ctx,
        mem,
        init,
        step_idx + 3,
        entry,
        v,
        events,
        t,
        k,
        (info.header + 3) as nat,
    );
    let sa_step = step_idx + 6;
    let sa_state = spec_trace_state_after(lines, ctx, init, sa_step);
    let va = ideal_after(lines, ctx, init, sa_step)->Some_0;
    let eva = spec_collect_trace_events(lines, ctx, init, sa_step);

    // Optional Load B (2 or 3 steps)
    let (sb_step, sb_state, vb, evb, arith_pc) = match info.load_b {
        None => (sa_step, sa_state, va, eva, (info.header + 6) as nat),
        Some(lb) => {
            let m_b: nat = if lb.off_rd is Some {
                3nat
            } else {
                2nat
            };
            lemma_load_element_step(
                s,
                l,
                lines,
                before_fam,
                info,
                lb,
                inp,
                ctx,
                mem,
                init,
                sa_step,
                sa_state,
                va,
                eva,
                t,
                k,
                (info.header + 6) as nat,
            );
            (
                sa_step + m_b,
                spec_trace_state_after(lines, ctx, init, sa_step + m_b),
                ideal_after(lines, ctx, init, sa_step + m_b)->Some_0,
                spec_collect_trace_events(lines, ctx, init, sa_step + m_b),
                (info.header + 6 + m_b) as nat,
            )
        },
    };

    // Arith step (AddRnF32 or FmaRnF32)
    lemma_loop_arith_step(
        s,
        l,
        lines,
        before_fam,
        info,
        inp,
        ctx,
        init,
        sb_step,
        sb_state,
        vb,
        evb,
        t,
        k,
        arith_pc,
    );
    let latch_state = spec_trace_state_after(lines, ctx, init, sb_step + 1);
    let u_latch = ideal_after(lines, ctx, init, sb_step + 1)->Some_0;
    // Latch (2 silent steps)
    assert(0 <= iv_val + info.step as int <= info.final_iv as int <= u32::MAX) by {
        lemma_mul_inequality((k + 1) as int, info.trips as int, info.step as int);
        lemma_mul_is_commutative(info.step as int, info.trips as int);
        lemma_mul_is_distributive_add_other_way(info.step as int, k as int, 1);
    }
    let next_hdr = spec_with_pc(
        spec_set_r(latch_state, c.iv.id, iv_val + info.step as int),
        c.header,
    );
    steps::lemma_latch_back(
        lines,
        ctx,
        c,
        init,
        sb_step + 1,
        latch_state,
        u_latch,
        evb,
        iv_val,
        info.bound as int,
    );
    image::lemma_frame(
        s,
        inp,
        ctx,
        latch_state,
        u_latch,
        next_hdr,
        u_latch,
        cells_at::sym_writes(before_fam.stores@, t),
        cells_at::sym_values(before_fam.stores@, t),
    );
    assert(iv_val + info.step as int == info.start as int + (k + 1) as int * info.step as int)
        by (nonlinear_arith)
        requires
            iv_val == info.start as int + k as int * info.step as int,
    ;
}

proof fn lemma_series_last_eq(
    c: Cell,
    r1: affine::Run,
    r2: affine::Run,
    n: nat,
    at: spec_fn(Cell) -> real,
)
    requires
        r1.stride == r2.stride,
        r1.pair == r2.pair,
    ensures
        affine::series(c, r1, n, at) == affine::series(c, r2, n, at),
    decreases n,
{
    reveal(affine::series);
    if n > 0 {
        lemma_series_last_eq(c, r1, r2, (n - 1) as nat, at);
    }
}

proof fn lemma_loop_induct(
    s: &OpSpec,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    before_fam: &Family,
    after_fam: &Family,
    info: &AccumLoop,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    init: ThreadState,
    step_idx: nat,
    cur: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    t: u32,
    k: nat,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        spec_labels_unique(lines),
        (t as nat) < grid_threads(l) <= 4294967296,
        ctx.coords == thread_coords(l, t as nat),
        cells::binding(s, inp, l.params@, ctx, mem),
        info.valid(s, l, lines, before_fam, after_fam),
        k <= info.trips,
        spec_state_well_formed(cur),
        cur.pc == info.header,
        cur.h.len() == before_fam.h_count,
        cur.r.len() == before_fam.addr_r_len(),
        cur.rd.len() == before_fam.addr_rd_len(),
        info.iv.id < cur.r.len(),
        info.limit.id < cur.r.len(),
        cur.r[info.iv.id as int] == Some(info.start as int + k as int * info.step as int),
        cur.r[info.limit.id as int] == Some(info.bound as int),
        cur.f.len() == before_fam.regs@.len(),
        cur.p.len() == before_fam.preds@.len(),
        spec_current_rd(cur, info.load_a.base_rd) == Ok(
            element::at(
                s,
                ctx,
                info.load_a.base_cell.buffer,
                seq![info.load_a.base_cell.at(t).index as int],
            ),
        ),
        info.load_b is Some ==> spec_current_rd(cur, info.load_b->Some_0.base_rd) == Ok(
            element::at(
                s,
                ctx,
                info.load_b->Some_0.base_cell.buffer,
                seq![info.load_b->Some_0.base_cell.at(t).index as int],
            ),
        ),
        spec_current_f(cur, info.acc) is Ok,
        info.summary.invariant_at(
            t,
            info.load_a.start_cell,
            info.step_stride_a(),
            info.raw_pair(),
            k,
            formula::old_at(s, inp),
            spec_current_f(cur, info.acc)->Ok_0,
            ideal_reg(cur, v, info.acc),
        ),
        next_prefix(lines, ctx, init, step_idx, cur),
        ideal_after(lines, ctx, init, step_idx) == Some(v),
        spec_collect_trace_events(lines, ctx, init, step_idx) == events,
        image::represented(
            s,
            inp,
            ctx,
            cur,
            v,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        ),
        coverage::tracking(s, inp, ctx, events, cells_at::sym_writes(before_fam.stores@, t)),
    ensures
        ({
            let rem: nat = (info.trips - k) as nat;
            let more: nat = (5 + info.body_len()) * rem + 4;
            let end = spec_trace_state_after(lines, ctx, init, step_idx + more);
            let u = ideal_after(lines, ctx, init, step_idx + more);
            let ev2 = spec_collect_trace_events(lines, ctx, init, step_idx + more);
            &&& next_prefix(lines, ctx, init, step_idx + more, end)
            &&& end.pc == info.latch + 3
            &&& end.h.len() == cur.h.len()
            &&& end.r == cur.r.update(info.iv.id as int, Some(info.final_iv as int))
            &&& end.p == cur.p.update(info.cond_pred.id as int, Some(false))
            &&& end.mem == cur.mem
            &&& end.rd.len() == cur.rd.len()
            &&& (forall|j: int|
                0 <= j < cur.rd.len() && j != info.load_a.shared_off.id as int && j
                    != info.load_a.ptr_rd.id as int && (info.load_b is Some ==> j
                    != info.load_b->Some_0.shared_off.id as int && j
                    != info.load_b->Some_0.ptr_rd.id as int) ==> end.rd[j] == cur.rd[j])
            &&& u is Some
            &&& end.f.len() == cur.f.len()
            &&& (forall|j: int|
                0 <= j < cur.f.len() && j != info.acc.id as int && j != info.load_a.dst_f.id as int
                    && (info.load_b is Some ==> j != info.load_b->Some_0.dst_f.id as int)
                    ==> end.f[j] == cur.f[j])
            &&& (forall|id: u32|
                #![trigger u->Some_0.regs.get(id)]
                #![trigger v.regs.get(id)]
                id != info.acc.id && id != info.load_a.dst_f.id && (info.load_b is Some ==> id
                    != info.load_b->Some_0.dst_f.id) ==> u->Some_0.regs.get(id) == v.regs.get(id))
            &&& (k == info.trips ==> end.f == cur.f && u->Some_0 == v)
            &&& spec_current_f(end, info.acc) is Ok
            &&& float::models(
                info.summary.result.at(t),
                formula::old_at(s, inp),
                spec_current_f(end, info.acc)->Ok_0,
                ideal_reg(end, u->Some_0, info.acc),
            )
            &&& (k < info.trips ==> {
                let ca = affine::offset(
                    info.load_a.start_cell.at(t),
                    info.step_stride_a(),
                    (info.trips - 1) as nat,
                );
                &&& spec_current_f(end, info.load_a.dst_f) is Ok
                &&& Storage::F32.finite(spec_current_f(end, info.load_a.dst_f)->Ok_0)
                &&& Storage::F32.decode(spec_current_f(end, info.load_a.dst_f)->Ok_0)
                    == formula::old_at(s, inp)(ca)
                &&& ideal_reg(end, u->Some_0, info.load_a.dst_f) == Some(
                    Cut::point(formula::old_at(s, inp)(ca)),
                )
            })
            &&& (k < info.trips && info.load_b is Some ==> {
                let lb = info.load_b->Some_0;
                let cb = affine::offset(
                    lb.start_cell.at(t),
                    (info.step as int * lb.elem_stride as int) as u32,
                    (info.trips - 1) as nat,
                );
                &&& spec_current_f(end, lb.dst_f) is Ok
                &&& Storage::F32.finite(spec_current_f(end, lb.dst_f)->Ok_0)
                &&& Storage::F32.decode(spec_current_f(end, lb.dst_f)->Ok_0) == formula::old_at(
                    s,
                    inp,
                )(cb)
                &&& ideal_reg(end, u->Some_0, lb.dst_f) == Some(
                    Cut::point(formula::old_at(s, inp)(cb)),
                )
            })
            &&& image::represented(
                s,
                inp,
                ctx,
                end,
                u->Some_0,
                cells_at::sym_writes(before_fam.stores@, t),
                cells_at::sym_values(before_fam.stores@, t),
            )
            &&& coverage::tracking(s, inp, ctx, ev2, cells_at::sym_writes(before_fam.stores@, t))
        }),
    decreases info.trips - k,
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(registers::represented);
    hide(Family::represents);
    let c = info.counted();
    if k == info.trips {
        lemma_mul_basics((5 + info.body_len()) as int);
        let iv_val = info.start as int + k as int * info.step as int;
        assert(iv_val == info.final_iv as int) by {
            lemma_mul_is_commutative(info.step as int, info.trips as int);
        }
        assert(iv_val >= info.bound as int) by {
            if info.start < info.bound {
                lemma_trip_progress(info.start as int, info.bound as int, info.step as int);
            }
        }
        steps::lemma_header_exit(
            lines,
            ctx,
            c,
            init,
            step_idx,
            cur,
            v,
            events,
            iv_val,
            info.bound as int,
        );
        let end = spec_with_pc(spec_set_p(cur, c.cond_pred.id, false), c.latch + 3);
        assert(end.r =~= cur.r.update(info.iv.id as int, Some(info.final_iv as int)));
        lemma_loop_accum_finish(
            info.summary,
            info.acc0,
            info.trips,
            info.load_a.start_cell,
            info.step_stride_a(),
            s.domain.buffers@[info.load_a.start_cell.buffer as int].value_range,
            info.pair_for(s),
            t,
            formula::old_at(s, inp),
            spec_current_f(end, info.acc)->Ok_0,
            ideal_reg(end, v, info.acc),
        );
        image::lemma_frame(
            s,
            inp,
            ctx,
            cur,
            v,
            end,
            v,
            cells_at::sym_writes(before_fam.stores@, t),
            cells_at::sym_values(before_fam.stores@, t),
        );
    } else {
        lemma_loop_trip(
            s,
            l,
            lines,
            before_fam,
            info,
            inp,
            ctx,
            mem,
            init,
            step_idx,
            cur,
            v,
            events,
            t,
            k,
        );
        let trip_steps: nat = 5 + info.body_len();
        let next = spec_trace_state_after(lines, ctx, init, step_idx + trip_steps);
        let vn = ideal_after(lines, ctx, init, step_idx + trip_steps)->Some_0;
        let evn = spec_collect_trace_events(lines, ctx, init, step_idx + trip_steps);
        lemma_loop_induct(
            s,
            l,
            lines,
            before_fam,
            after_fam,
            info,
            inp,
            ctx,
            mem,
            init,
            step_idx + trip_steps,
            next,
            vn,
            evn,
            t,
            k + 1,
        );
        let rem_next: nat = (info.trips - (k + 1)) as nat;
        assert(trip_steps + (trip_steps * rem_next + 4) == trip_steps * (info.trips - k) as nat + 4)
            by (nonlinear_arith)
            requires
                rem_next == (info.trips - (k + 1)) as nat,
                k < info.trips,
        ;
        let end = spec_trace_state_after(
            lines,
            ctx,
            init,
            step_idx + (trip_steps * (info.trips - k) as nat + 4),
        );
        assert(end.r =~= cur.r.update(info.iv.id as int, Some(info.final_iv as int)));
        assert(end.p =~= cur.p.update(info.cond_pred.id as int, Some(false)));
    }
}

/// Lift the O(1) inductive summary of `WhileLtU32` to `Family::prefix` for any thread `t`.
pub(super) proof fn lemma_advance_loop(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    before: &Family,
    after: &Family,
    info: &AccumLoop,
    pc: nat,
    steps: nat,
    t: u32,
)
    requires
        static_vectors(s),
        grid_geometry(l),
        spec_labels_unique(kernel_lines(p)),
        (t as nat) < grid_threads(l) <= 4294967296,
        before.prefix(s, p, l, t, pc, steps),
        info.header == pc,
        info.valid(s, l, kernel_lines(p), before, after),
    ensures
        after.prefix(s, p, l, t, (info.latch + 3) as nat, steps + info.extra_steps()),
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(image::represented);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    hide(registers::represented);
    hide(Family::represents);
    let lines = kernel_lines(p);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        cells::binding(s, &inp, l.params@, ctx, mem) && ctx.target_arch == l.target_arch
            && ctx.coords == thread_coords(l, t as nat) implies {
        let init = spec_initial_state_for_program(p, mem);
        let total = steps + info.extra_steps();
        let post = spec_trace_state_after(lines, ctx, init, total);
        let u = ideal_after(lines, ctx, init, total);
        &&& next_prefix(lines, ctx, init, total, post)
        &&& post.pc == info.latch + 3
        &&& u is Some
        &&& after.represents(
            s,
            &inp,
            ctx,
            post,
            u->Some_0,
            spec_collect_trace_events(lines, ctx, init, total),
            t,
        )
    } by {
        let init = spec_initial_state_for_program(p, mem);
        let pre = spec_trace_state_after(lines, ctx, init, steps);
        let v = ideal_after(lines, ctx, init, steps)->Some_0;
        let events = spec_collect_trace_events(lines, ctx, init, steps);
        assert(before.represents(s, &inp, ctx, pre, v, events, t));
        reveal(Family::represents);
        assert(spec_mem_well_formed(mem)) by {
            reveal(cells::binding);
        }
        lemma_initial_state_well_formed(p, mem);
        lemma_prefix_properties(lines, ctx, info.counted(), init, steps, pre);
        pointers::lemma_lengths(s, &before.addr, ctx, pre);
        assert(pre.f.len() == before.regs@.len()) by {
            reveal(registers::represented);
        }
        pointers::lemma_const_u32(s, &before.addr, ctx, pre, info.iv, info.start);
        pointers::lemma_const_u32(s, &before.addr, ctx, pre, info.limit, info.bound);
        pointers::lemma_sym_cell(
            s,
            l,
            &before.addr,
            ctx,
            pre,
            info.load_a.base_rd,
            info.load_a.dtype,
            info.load_a.base_cell,
            t,
        );
        if let Some(lb) = info.load_b {
            pointers::lemma_sym_cell(
                s,
                l,
                &before.addr,
                ctx,
                pre,
                lb.base_rd,
                lb.dtype,
                lb.base_cell,
                t,
            );
        }
        registers::lemma_read(
            cells_at::sym_bank(before.regs@, t),
            formula::old_at(s, &inp),
            pre,
            v,
            info.acc,
            info.acc0.at(t),
        );
        assert(info.summary.invariant_at(
            t,
            info.load_a.start_cell,
            info.step_stride_a(),
            info.raw_pair(),
            0,
            formula::old_at(s, &inp),
            spec_current_f(pre, info.acc)->Ok_0,
            ideal_reg(pre, v, info.acc),
        )) by {
            assert((0nat as real) * real_dy(info.summary.step_eps) == 0real) by (nonlinear_arith);
            assert((0nat as real) * (real_dy(info.summary.step_mag) + real_dy(
                info.summary.step_eps,
            )) == 0real) by (nonlinear_arith);
        }
        lemma_loop_induct(
            s,
            l,
            lines,
            before,
            after,
            info,
            &inp,
            ctx,
            mem,
            init,
            steps,
            pre,
            v,
            events,
            t,
            0,
        );
        let total = steps + info.extra_steps();
        let post = spec_trace_state_after(lines, ctx, init, total);
        let u = ideal_after(lines, ctx, init, total)->Some_0;
        assert(pointers::represented(s, &after.addr, ctx, post)) by {
            reveal(addr_post_ok);
        }
        assert(preds_represented(after.preds@, post));
        assert(registers::represented(
            cells_at::sym_bank(after.regs@, t),
            formula::old_at(s, &inp),
            post,
            u,
        )) by {
            reveal(registers::represented);
            assert forall|id: u32|
                id < after.regs@.len() implies match #[trigger] cells_at::sym_bank(
                after.regs@,
                t,
            )[id as int] {
                None => post.f[id as int] == None,
                Some(f) => {
                    let reg = RegF32 { id };
                    &&& spec_current_f(post, reg) is Ok
                    &&& float::models(
                        f,
                        formula::old_at(s, &inp),
                        spec_current_f(post, reg)->Ok_0,
                        ideal_reg(post, u, reg),
                    )
                },
            } by {
                if id == info.acc.id {
                    assert(cells_at::sym_bank(after.regs@, t)[id as int] == Some(
                        info.summary.result.at(t),
                    ));
                } else if id == info.load_a.dst_f.id && info.trips > 0 {
                    let ca = affine::offset(
                        info.load_a.start_cell.at(t),
                        info.step_stride_a(),
                        (info.trips - 1) as nat,
                    );
                    let last_a = SymCell {
                        buffer: info.load_a.start_cell.buffer,
                        scale: info.load_a.start_cell.scale,
                        bias: (info.load_a.start_cell.bias as int + (info.trips - 1) as int
                            * info.step_stride_a() as int) as u32,
                    };
                    lemma_load_cell_facts(
                        s,
                        l,
                        lines,
                        before,
                        info,
                        info.load_a,
                        &inp,
                        ctx,
                        mem,
                        t,
                        (info.trips - 1) as nat,
                        (info.header + 3) as nat,
                    );
                    assert(ca == last_a.at(t)) by {
                        lemma_mul_inequality(0, t as int, info.load_a.start_cell.scale as int);
                        lemma_mul_inequality(
                            t as int,
                            grid_threads(l) - 1,
                            info.load_a.start_cell.scale as int,
                        );
                        lemma_mul_is_commutative(t as int, info.load_a.start_cell.scale as int);
                        lemma_mul_is_commutative(
                            grid_threads(l) - 1,
                            info.load_a.start_cell.scale as int,
                        );
                        lemma_mul_inequality(
                            0,
                            (info.trips - 1) as int,
                            info.step_stride_a() as int,
                        );
                    }
                } else if info.load_b is Some && id == info.load_b->Some_0.dst_f.id && info.trips
                    > 0 {
                    let lb = info.load_b->Some_0;
                    let sb = (info.step as int * lb.elem_stride as int) as u32;
                    let cb = affine::offset(lb.start_cell.at(t), sb, (info.trips - 1) as nat);
                    let last_b = SymCell {
                        buffer: lb.start_cell.buffer,
                        scale: lb.start_cell.scale,
                        bias: (lb.start_cell.bias as int + (info.trips - 1) as int
                            * sb as int) as u32,
                    };
                    lemma_load_cell_facts(
                        s,
                        l,
                        lines,
                        before,
                        info,
                        lb,
                        &inp,
                        ctx,
                        mem,
                        t,
                        (info.trips - 1) as nat,
                        (info.header + 6) as nat,
                    );
                    assert(cb == last_b.at(t)) by {
                        lemma_mul_inequality(0, t as int, lb.start_cell.scale as int);
                        lemma_mul_inequality(
                            t as int,
                            grid_threads(l) - 1,
                            lb.start_cell.scale as int,
                        );
                        lemma_mul_is_commutative(t as int, lb.start_cell.scale as int);
                        lemma_mul_is_commutative(grid_threads(l) - 1, lb.start_cell.scale as int);
                        lemma_mul_inequality(0, (info.trips - 1) as int, sb as int);
                    }
                } else {
                    assert(cells_at::sym_bank(after.regs@, t)[id as int] == cells_at::sym_bank(
                        before.regs@,
                        t,
                    )[id as int]);
                    assert(post.f[id as int] == pre.f[id as int]);
                    assert(u.regs.get(id) == v.regs.get(id));
                }
            }
        }
    }
}

} // verus!
