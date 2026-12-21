//! Program counters in the lowered, rank-specialized collective. Every access
//! uses a table lookup, then a byte displacement into the selected copy.
use super::layout::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

pub open spec fn inst(i: KernelInst) -> FlatPtxLine {
    FlatPtxLine::Inst { inst: i }
}

pub open spec fn rd(i: int) -> Reg64 {
    Reg64 { id: i as u32 }
}

pub open spec fn r(i: int) -> Reg32 {
    Reg32 { id: i as u32 }
}

pub open spec fn f(i: int) -> RegF32 {
    RegF32 { id: i as u32 }
}

pub open spec fn imm(i: int) -> U32Operand {
    U32Operand::Imm { val: i as u32 }
}

pub open spec fn header(ln: Seq<FlatPtxLine>, p: Plan) -> bool {
    &&& ln.len() >= 5
    &&& forall|b: int|
        0 <= b < 3 ==> #[trigger] ln[b] == inst(
            KernelInst::LoadParamU64 { dst_rd: rd(b), param_id: (3 + b) as u32 },
        )
    &&& ln[3] == inst(KernelInst::MovU32 { dst_r: r(0), src_u32: imm(p.epoch.word as int) })
    &&& ln[4] == inst(KernelInst::MovU32 { dst_r: r(1), src_u32: imm(1) })
}

pub open spec fn address(ln: Seq<FlatPtxLine>, pc: int, b: int, k: int, off: int) -> bool {
    &&& 0 <= pc && pc + 3 <= ln.len()
    &&& ln[pc] == inst(
        KernelInst::AddU64Imm { dst_rd: rd(3), lhs_rd: rd(b), imm64: (8 * k) as u64 },
    )
    &&& ln[pc + 1] == inst(KernelInst::LdGlobalU64 { dst_rd: rd(3), addr_rd: rd(3) })
    &&& ln[pc + 2] == inst(
        KernelInst::AddU64Imm { dst_rd: rd(3), lhs_rd: rd(3), imm64: off as u64 },
    )
}

pub open spec fn load(ln: Seq<FlatPtxLine>, pc: int, b: int, k: int, j: int, dst: int) -> bool {
    &&& address(ln, pc, b, k, 16 * j)
    &&& pc + 4 <= ln.len()
    &&& ln[pc + 3] == inst(
        KernelInst::LdGlobalBf16ToF32 { dst_f: f(dst), tmp_h: Reg16 { id: 0 }, addr_rd: rd(3) },
    )
}

pub open spec fn store(ln: Seq<FlatPtxLine>, pc: int, rank: int, j: int) -> bool {
    &&& address(ln, pc, 2, rank, 16 * j)
    &&& pc + 4 <= ln.len()
    &&& ln[pc + 3] == inst(
        KernelInst::StGlobalF32AsBf16 { addr_rd: rd(3), tmp_h: Reg16 { id: 0 }, val_f: f(0) },
    )
}

pub open spec fn addition(ln: Seq<FlatPtxLine>, pc: int, lo: int, hi: int) -> bool {
    &&& 0 <= pc < ln.len()
    &&& ln[pc] == inst(
        KernelInst::AddRnF32 {
            dst_f: f(lo),
            lhs_f: f(lo),
            rhs_f32: F32Operand::Reg { reg: f(hi) },
        },
    )
}

/// A subtree with n leaves has n four-instruction loads and n-1 additions.
#[verifier::opaque]
pub open spec fn reduction(ln: Seq<FlatPtxLine>, pc: int, j: int, first: int, n: nat) -> bool
    decreases n,
{
    if n <= 1 {
        load(ln, pc, 0, first, j, first)
    } else {
        let m = n / 2;
        &&& reduction(ln, pc, j, first, m)
        &&& reduction(ln, pc + 5 * m - 1, j, first + m, (n - m) as nat)
        &&& addition(ln, pc + 5 * n - 2, first, first + m)
    }
}

pub open spec fn reduce_store(ln: Seq<FlatPtxLine>, pc: int, rank: int, j: int, n: nat) -> bool {
    &&& reduction(ln, pc, j, 0, n)
    &&& store(ln, pc + 5 * n - 1, rank, j)
}

pub open spec fn publish(ln: Seq<FlatPtxLine>, pc: int, p: Plan, c: int, q: int) -> bool {
    &&& address(ln, pc, 1, q, p.flag_offset(c))
    &&& pc + 4 <= ln.len()
    &&& ln[pc + 3] == inst(KernelInst::StReleaseSysGlobalU32 { addr_rd: rd(3), val_r: r(0) })
}

/// Keep each observation live through the guard. For each peer, select
/// the running all-peers bit on a match and retain earlier matches on a
/// miss. The last select commits this peer's result into the running bit.
pub open spec fn observation(ln: Seq<FlatPtxLine>, pc: int, k: int) -> bool {
    &&& 0 <= pc && pc + 3 <= ln.len()
    &&& ln[pc] == inst(KernelInst::LdAcquireSysGlobalU32 { dst_r: r(2), addr_rd: rd(3) })
    &&& ln[pc + 1] == inst(
        KernelInst::SetpU32 {
            dst_p: Pred { id: 0 },
            op: CmpOp::Eq,
            lhs_r: r(2),
            rhs_u32: U32Operand::Reg { reg: r(0) },
        },
    )
    &&& ln[pc + 2] == inst(
        KernelInst::SelpU32 {
            dst_r: r(
                if k == 3 {
                    1
                } else {
                    3
                },
            ),
            a_u32: U32Operand::Reg { reg: r(1) },
            b_u32: if k == 0 {
                imm(0)
            } else {
                U32Operand::Reg { reg: r(3) }
            },
            pred: Pred { id: 0 },
        },
    )
}

pub open spec fn poll(ln: Seq<FlatPtxLine>, pc: int, p: Plan, q: int, c: int) -> bool {
    &&& address(ln, pc, 1, q, p.flag_offset(c))
    &&& pc + 15 <= ln.len()
    &&& forall|k: int| 0 <= k < 4 ==> #[trigger] observation(ln, pc + 3 + 3 * k, k)
}

pub open spec fn guard(ln: Seq<FlatPtxLine>, pc: int) -> bool {
    &&& 0 <= pc && pc + 2 <= ln.len()
    &&& ln[pc] == inst(
        KernelInst::SetpU32 { dst_p: Pred { id: 0 }, op: CmpOp::Eq, lhs_r: r(1), rhs_u32: imm(1) },
    )
    &&& ln[pc + 1] == (FlatPtxLine::BranchIf {
        pred: Pred { id: 0 },
        negated: true,
        target_label: 1,
    })
}

pub open spec fn partner(rank: int, i: int) -> int {
    if i < rank {
        i
    } else {
        i + 1
    }
}

pub open spec fn ordinal(rank: int, peer: int) -> int {
    if peer < rank {
        peer
    } else {
        peer - 1
    }
}

impl Plan {
    pub open spec fn releases(self) -> int {
        if self.family is TwoShotAllReduce {
            8 + 5 * self.world_size as int
        } else {
            5
        }
    }

    pub open spec fn acquires(self) -> int {
        self.releases() + 4 * (self.world_size - 1)
    }

    pub open spec fn payload(self) -> int {
        self.acquires() + 15 * (self.world_size - 1) + 2
    }

    pub open spec fn count(self) -> int {
        match self.family {
            Family::ReduceScatter => 1,
            Family::TwoShotAllReduce => self.world_size - 1,
            _ => self.world_size as int,
        }
    }

    pub open spec fn stride(self) -> int {
        if self.family is AllReduce || self.family is ReduceScatter {
            5 * self.world_size as int + 3
        } else {
            8
        }
    }

    pub open spec fn output(self, ln: Seq<FlatPtxLine>, rank: int, i: int) -> bool {
        let pc = self.payload() + i * self.stride();
        let n = self.world_size as nat;
        match self.family {
            Family::AllReduce => reduce_store(ln, pc, rank, i, n),
            Family::ReduceScatter => reduce_store(ln, pc, rank, rank, n),
            Family::AllGather => load(ln, pc, 0, i, i, 0) && store(ln, pc + 4, rank, i),
            Family::TwoShotAllReduce => {
                let j = partner(rank, i);
                load(ln, pc, 2, j, j, 0) && store(ln, pc + 4, rank, j)
            },
        }
    }

    pub open spec fn code(self, ln: Seq<FlatPtxLine>, rank: int) -> bool {
        let n = self.world_size as int;
        let end = self.payload() + self.count() * self.stride();
        &&& header(ln, self)
        &&& self.family is TwoShotAllReduce ==> reduce_store(ln, 5, rank, rank, n as nat)
        &&& forall|i: int|
            0 <= i < n - 1 ==> {
                let k = #[trigger] partner(rank, i);
                &&& publish(ln, self.releases() + 4 * i, self, rank, k)
                &&& poll(ln, self.acquires() + 15 * i, self, rank, k)
            }
        &&& guard(ln, self.payload() - 2)
        &&& forall|i: int| 0 <= i < self.count() ==> #[trigger] self.output(ln, rank, i)
        &&& end + 2 == ln.len() && ln[end] == (FlatPtxLine::Label { id: 1 })
        &&& ln[end + 1] == FlatPtxLine::Ret
    }
}

} // verus!
