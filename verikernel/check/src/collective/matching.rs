//! Operand-exact matching of address construction, loads and the reduction tree.
use super::program::*;
use verikernel_model::ir::{F32Operand, FlatPtxLine, KernelInst, Reg16, Reg64};
use vstd::prelude::*;

verus! {

pub(super) fn pointer(ln: &[FlatPtxLine], pc: usize, b: u32, peer: u32, off: u64) -> (ok: bool)
    ensures
        ok ==> address(ln@, pc as int, b as int, peer as int, off as int),
{
    if pc > ln.len() || ln.len() - pc < 3 {
        return false;
    }
    let FlatPtxLine::Inst { inst: KernelInst::AddU64Imm { dst_rd, lhs_rd, imm64 } } = &ln[pc] else {
        return false;
    };
    if dst_rd.id != 3 || lhs_rd.id != b || *imm64 != 8 * peer as u64 {
        return false;
    }
    if !matches!(&ln[pc+1],FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalU64 { dst_rd: Reg64 {id:3}, addr_rd: Reg64 {id:3} },
    }) {
        return false;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::AddU64Imm { dst_rd: Reg64 { id: 3 }, lhs_rd: Reg64 { id: 3 }, imm64 },
    } = &ln[pc + 2] else {
        return false;
    };
    *imm64 == off
}

fn read(ln: &[FlatPtxLine], pc: usize, b: u32, k: u32, j: u32, dst: u32) -> (ok: bool)
    ensures
        ok ==> load(ln@, pc as int, b as int, k as int, j as int, dst as int),
{
    if pc >= ln.len() || ln.len() - pc < 4 || !pointer(ln, pc, b, k, 16 * j as u64) {
        return false;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 {
            dst_f,
            tmp_h: Reg16 { id: 0 },
            addr_rd: Reg64 { id: 3 },
        },
    } = &ln[pc + 3] else {
        return false;
    };
    dst_f.id == dst
}

fn write(ln: &[FlatPtxLine], pc: usize, rank: u32, j: u32) -> (ok: bool)
    ensures
        ok ==> store(ln@, pc as int, rank as int, j as int),
{
    if pc >= ln.len() || ln.len() - pc < 4 || !pointer(ln, pc, 2, rank, 16 * j as u64) {
        return false;
    }
    let FlatPtxLine::Inst {
        inst: KernelInst::StGlobalF32AsBf16 {
            addr_rd: Reg64 { id: 3 },
            tmp_h: Reg16 { id: 0 },
            val_f,
        },
    } = &ln[pc + 3] else {
        return false;
    };
    val_f.id == 0
}

fn combine(ln: &[FlatPtxLine], pc: usize, lo: u32, hi: u32) -> (ok: bool)
    ensures
        ok ==> addition(ln@, pc as int, lo as int, hi as int),
{
    pc < ln.len()
        && matches!(&ln[pc], FlatPtxLine::Inst {
        inst: KernelInst::AddRnF32 {
            dst_f, lhs_f, rhs_f32: F32Operand::Reg {reg},
        },
    } if dst_f.id == lo && lhs_f.id == lo && reg.id == hi)
}

fn subtree(ln: &[FlatPtxLine], pc: usize, j: u32, first: u32, n: u32) -> (ok: bool)
    requires
        1 <= n,
        first + n <= 8,
        pc + 5 * n <= 1024,
    ensures
        ok ==> reduction(ln@, pc as int, j as int, first as int, n as nat),
    decreases n,
{
    proof {
        reveal(reduction);
    }
    if n == 1 {
        read(ln, pc, 0, first, j, first)
    } else {
        let m = n / 2;
        subtree(ln, pc, j, first, m) && subtree(ln, pc + 5 * m as usize - 1, j, first + m, n - m)
            && combine(ln, pc + 5 * n as usize - 2, first, first + m)
    }
}

pub(super) fn reduce(ln: &[FlatPtxLine], pc: usize, rank: u32, j: u32, n: u32) -> (ok: bool)
    requires
        1 <= n <= 8,
        pc <= 900,
    ensures
        ok ==> reduce_store(ln@, pc as int, rank as int, j as int, n as nat),
{
    subtree(ln, pc, j, 0, n) && write(ln, pc + 5 * n as usize - 1, rank, j)
}

pub(super) fn gather(ln: &[FlatPtxLine], pc: usize, rank: u32, b: u32, j: u32) -> (ok: bool)
    requires
        pc <= 900,
    ensures
        ok ==> load(ln@, pc as int, b as int, j as int, j as int, 0) && store(
            ln@,
            pc + 4,
            rank as int,
            j as int,
        ),
{
    read(ln, pc, b, j, j, 0) && write(ln, pc + 4, rank, j)
}

} // verus!
