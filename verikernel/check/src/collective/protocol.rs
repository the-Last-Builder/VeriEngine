//! Accept one complete lowered program. No gaps, extra instructions or
//! unexamined branches may occur, including inside the guarded phase.
use super::layout::*;
use super::matching::*;
use super::program::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use vstd::prelude::*;

verus! {

fn setup(ln: &[FlatPtxLine], p: Plan) -> (ok: bool)
    ensures
        ok ==> header(ln@, p),
{
    if ln.len() < 5 {
        return false;
    }
    let mut i = 0usize;
    while i < 3
        invariant
            i <= 3,
            ln.len() >= 5,
            forall|b: int|
                0 <= b < i ==> #[trigger] ln@[b] == inst(
                    KernelInst::LoadParamU64 { dst_rd: rd(b), param_id: (3 + b) as u32 },
                ),
        decreases 3 - i,
    {
        let FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd, param_id } } =
            &ln[i] else {
            return false;
        };
        if dst_rd.id as usize != i || *param_id as usize != 3 + i {
            return false;
        }
        i += 1;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: Reg32 { id: 0 }, src_u32: U32Operand::Imm { val } },
    } = &ln[3] else {
        return false;
    };
    *val == p.epoch.word
        && matches!(&ln[4],FlatPtxLine::Inst {
        inst: KernelInst::MovU32 { dst_r: Reg32 {id:1}, src_u32: U32Operand::Imm {val:1} }
    })
}

fn send(ln: &[FlatPtxLine], pc: usize, p: Plan, c: u32, q: u32) -> (ok: bool)
    requires
        p.valid(),
        c < p.world_size,
    ensures
        ok ==> publish(ln@, pc as int, p, c as int, q as int),
{
    let off = 16 * (p.epoch.slot * p.world_size + c);
    pc < ln.len() && ln.len() - pc >= 4 && pointer(ln, pc, 1, q, off as u64)
        && matches!(&ln[pc+3], FlatPtxLine::Inst {
        inst: KernelInst::StReleaseSysGlobalU32 { addr_rd:Reg64 {id:3}, val_r:Reg32 {id:0} }
    })
}

fn probe(ln: &[FlatPtxLine], pc: usize, k: usize) -> (ok: bool)
    requires
        pc + 3 <= ln.len(),
    ensures
        ok ==> observation(ln@, pc as int, k as int),
{
    let FlatPtxLine::Inst {
        inst: KernelInst::LdAcquireSysGlobalU32 {
            dst_r: Reg32 { id: 2 },
            addr_rd: Reg64 { id: 3 },
        },
    } = &ln[pc] else {
        return false;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: Pred { id: 0 },
            op: CmpOp::Eq,
            lhs_r: Reg32 { id: 2 },
            rhs_u32: U32Operand::Reg { reg: Reg32 { id: 0 } },
        },
    } = &ln[pc + 1] else {
        return false;
    };
    let FlatPtxLine::Inst {
        inst: KernelInst::SelpU32 {
            dst_r,
            pred: Pred { id: 0 },
            a_u32: U32Operand::Reg { reg: Reg32 { id: 1 } },
            b_u32,
        },
    } = &ln[pc + 2] else {
        return false;
    };
    let dst = if k == 3 {
        1
    } else {
        3
    };
    dst_r.id == dst && ((k == 0 && matches!(b_u32,U32Operand::Imm {val:0})) || (k != 0
        && matches!(b_u32,U32Operand::Reg {reg:Reg32 {id:3}})))
}

fn receive(ln: &[FlatPtxLine], pc: usize, p: Plan, q: u32, c: u32) -> (ok: bool)
    requires
        p.valid(),
        c < p.world_size,
    ensures
        ok ==> poll(ln@, pc as int, p, q as int, c as int),
{
    let off = 16 * (p.epoch.slot * p.world_size + c);
    if pc >= ln.len() || ln.len() - pc < 15 || !pointer(ln, pc, 1, q, off as u64) {
        return false;
    }
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4,
            pc + 15 <= ln.len(),
            forall|k: int| 0 <= k < i ==> #[trigger] observation(ln@, pc + 3 + 3 * k, k),
        decreases 4 - i,
    {
        if !probe(ln, pc + 3 + 3 * i, i) {
            return false;
        }
        i += 1;
    }
    true
}

fn ready(ln: &[FlatPtxLine], pc: usize) -> (ok: bool)
    ensures
        ok ==> guard(ln@, pc as int),
{
    pc <= ln.len() && ln.len() - pc >= 2
        && matches!(&ln[pc],FlatPtxLine::Inst {
        inst:KernelInst::SetpU32 {dst_p:Pred {id:0}, op:CmpOp::Eq, lhs_r:Reg32 {id:1},
            rhs_u32:U32Operand::Imm { val:1 }}
    })
        && matches!(&ln[pc+1],FlatPtxLine::BranchIf {
        pred:Pred {id:0}, negated:true, target_label:1
    })
}

fn exchanges(ln: &[FlatPtxLine], p: Plan, rank: u32, pc: usize) -> (ok: bool)
    requires
        p.valid(),
        rank < p.world_size,
        pc == p.releases(),
    ensures
        ok ==> {
            &&& forall|i: int|
                0 <= i < p.world_size - 1 ==> {
                    let k = #[trigger] partner(rank as int, i);
                    &&& publish(ln@, p.releases() + 4 * i, p, rank as int, k)
                    &&& poll(ln@, p.acquires() + 15 * i, p, rank as int, k)
                }
            &&& guard(ln@, p.payload() - 2)
        },
{
    let n = p.world_size - 1;
    let start = pc + 4 * n as usize;
    let mut j = 0u32;
    while j < n
        invariant
            p.valid(),
            rank < p.world_size,
            n == p.world_size - 1,
            pc == p.releases(),
            start == p.acquires(),
            j <= n,
            forall|i: int|
                0 <= i < j ==> {
                    let k = #[trigger] partner(rank as int, i);
                    &&& publish(ln@, p.releases() + 4 * i, p, rank as int, k)
                    &&& poll(ln@, p.acquires() + 15 * i, p, rank as int, k)
                },
        decreases n - j,
    {
        let peer = if j < rank {
            j
        } else {
            j + 1
        };
        assert(peer == partner(rank as int, j as int));
        if !send(ln, pc + 4 * j as usize, p, rank, peer) || !receive(
            ln,
            start + 15 * j as usize,
            p,
            rank,
            peer,
        ) {
            return false;
        }
        j += 1;
    }
    ready(ln, start + 15 * n as usize)
}

fn payload(ln: &[FlatPtxLine], p: Plan, rank: u32, pc: usize) -> (ok: bool)
    requires
        p.valid(),
        rank < p.world_size,
        pc == p.payload(),
    ensures
        ok ==> {
            let end = p.payload() + p.count() * p.stride();
            &&& forall|i: int| 0 <= i < p.count() ==> #[trigger] p.output(ln@, rank as int, i)
            &&& end + 2 == ln.len() && ln@[end] == (FlatPtxLine::Label { id: 1 })
            &&& ln@[end + 1] == FlatPtxLine::Ret
        },
{
    let n = p.world_size;
    let (count, step) = match p.family {
        Family::AllReduce => (n, 5 * n + 3),
        Family::TwoShotAllReduce => (n - 1, 8),
        Family::AllGather => (n, 8),
        Family::ReduceScatter => (1, 5 * n + 3),
    };
    let mut j = 0u32;
    while j < count
        invariant
            p.valid(),
            n == p.world_size,
            rank < n,
            j <= count <= 8,
            count == p.count(),
            step == p.stride(),
            step <= 43,
            pc == p.payload(),
            pc <= 192,
            forall|i: int| 0 <= i < j ==> #[trigger] p.output(ln@, rank as int, i),
        decreases count - j,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_upper_bound(j as int, 8, step as int, 43);
        }
        let pos = pc + j as usize * step as usize;
        assert(pos == p.payload() + j * p.stride());
        let ok = match p.family {
            Family::AllReduce => reduce(ln, pos, rank, j, n),
            Family::TwoShotAllReduce => gather(
                ln,
                pos,
                rank,
                2,
                if j < rank {
                    j
                } else {
                    j + 1
                },
            ),
            Family::AllGather => gather(ln, pos, rank, 0, j),
            Family::ReduceScatter => reduce(ln, pos, rank, rank, n),
        };
        if !ok {
            return false;
        }
        assert(p.output(ln@, rank as int, j as int));
        j += 1;
    }
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(count as int, 8, step as int, 43);
    }
    let pos = pc + count as usize * step as usize;
    pos + 2 == ln.len() && matches!(&ln[pos],FlatPtxLine::Label {id:1})
        && matches!(&ln[pos+1],FlatPtxLine::Ret)
}

pub(super) fn check(ln: &[FlatPtxLine], p: Plan, rank: u32) -> (ok: bool)
    requires
        p.valid(),
        rank < p.world_size,
    ensures
        ok ==> p.code(ln@, rank as int),
{
    if !setup(ln, p) {
        return false;
    }
    let n = p.world_size;
    let pc = if matches!(p.family,Family::TwoShotAllReduce) {
        if !reduce(ln, 5, rank, rank, n) {
            return false;
        }
        8 + 5 * n as usize
    } else {
        5
    };
    exchanges(ln, p, rank, pc) && payload(ln, p, rank, pc + 19 * (n - 1) as usize + 2)
}

} // verus!
