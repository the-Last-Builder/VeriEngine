//! Reusable flat-PTX micro-sequence specifications for two-stage tensor-core
//! online-rescaling plan extraction and CTA proofs.
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Packed 64-bit `Xor128B` WGMMA descriptor upper bits: `(1<<16) | (64<<32) | (1<<62)`.
pub const WGMMA_XOR128B_UPPER: u64 = 0x4000_0040_0001_0000u64;

/// Exact 6-line `Xor128B` (`row_bytes = 128`) swizzled SMEM address pattern.
pub open spec fn swizzled_xor128b_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    dst: Reg32,
    lin: Reg32,
    swz: Reg32,
    base: Reg32,
    row: Reg32,
    col: Reg32,
) -> bool {
    &&& 0 <= pc && pc + 6 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 {
            dst_r: lin,
            a_r: row,
            b_u32: U32Operand::Imm { val: 128 },
            c_r: col,
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::ShrU32 { dst_r: swz, src_r: lin, shift: 7 },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: swz, src_r: swz, mask: 7 },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: swz, src_r: swz, shift: 4 },
    })
    &&& lines[pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::XorB32 { dst_r: lin, lhs_r: lin, rhs_u32: U32Operand::Reg { reg: swz } },
    })
    &&& lines[pc + 5] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 { dst_r: dst, lhs_r: base, rhs_u32: U32Operand::Reg { reg: lin } },
    })
}

/// Exact 3-line `(full[slot], empty[slot])` barrier address computation.
pub open spec fn slot_bars_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    f_reg: Reg32,
    e_reg: Reg32,
    full_base: Reg32,
    empty_base: Reg32,
    slot: Reg32,
) -> bool {
    &&& 0 <= pc && pc + 3 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r: f_reg, src_r: slot, shift: 3 },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: e_reg,
            lhs_r: empty_base,
            rhs_u32: U32Operand::Reg { reg: f_reg },
        },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: f_reg,
            lhs_r: full_base,
            rhs_u32: U32Operand::Reg { reg: f_reg },
        },
    })
}

/// Exact 5-line in-place `(slot, parity)` wrap-around step for `stages`.
pub open spec fn advance_slot_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    stages: u32,
    next_r: Reg32,
    flip_r: Reg32,
    wrap_p: Pred,
    slot: Reg32,
    par: Reg32,
) -> bool {
    &&& 0 <= pc && pc + 5 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::AddU32 {
            dst_r: next_r,
            lhs_r: slot,
            rhs_u32: U32Operand::Imm { val: 1 },
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: wrap_p,
            op: CmpOp::Eq,
            lhs_r: next_r,
            rhs_u32: U32Operand::Imm { val: stages },
        },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::XorB32 { dst_r: flip_r, lhs_r: par, rhs_u32: U32Operand::Imm { val: 1 } },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::SelpU32 {
            dst_r: par,
            a_u32: U32Operand::Reg { reg: flip_r },
            b_u32: U32Operand::Reg { reg: par },
            pred: wrap_p,
        },
    })
    &&& lines[pc + 4] == (FlatPtxLine::Inst {
        inst: KernelInst::SelpU32 {
            dst_r: slot,
            a_u32: U32Operand::Imm { val: 0 },
            b_u32: U32Operand::Reg { reg: next_r },
            pred: wrap_p,
        },
    })
}

/// Exact 4-line `Xor128B` WGMMA descriptor encoding.
pub open spec fn gmma_desc_xor128b_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    dst: Reg64,
    tmp_r: Reg32,
    smem_addr: Reg32,
) -> bool {
    &&& 0 <= pc && pc + 4 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::ShrU32 { dst_r: tmp_r, src_r: smem_addr, shift: 4 },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r: tmp_r, src_r: tmp_r, mask: 0x3fff },
    })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::CvtU64U32 { dst_rd: dst, src_r: tmp_r },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst {
        inst: KernelInst::OrB64Imm { dst_rd: dst, src_rd: dst, imm64: WGMMA_XOR128B_UPPER },
    })
}

/// Exact 4-line 4-lane warp butterfly reduction (`offset = 1, 2`) for `max` or `add`.
pub open spec fn shfl4_reduce_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    is_max: bool,
    acc_f: RegF32,
    peer_f: RegF32,
) -> bool {
    let comb = if is_max {
        KernelInst::MaxF32 { dst_f: acc_f, lhs_f: acc_f, rhs_f: peer_f }
    } else {
        KernelInst::AddRnF32 {
            dst_f: acc_f,
            lhs_f: acc_f,
            rhs_f32: F32Operand::Reg { reg: peer_f },
        }
    };
    &&& 0 <= pc && pc + 4 <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::ShflSyncBflyF32 {
            dst_f: peer_f,
            src_f: acc_f,
            offset: 1,
            clamp: 31,
            membermask: u32::MAX,
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst { inst: comb })
    &&& lines[pc + 2] == (FlatPtxLine::Inst {
        inst: KernelInst::ShflSyncBflyF32 {
            dst_f: peer_f,
            src_f: acc_f,
            offset: 2,
            clamp: 31,
            membermask: u32::MAX,
        },
    })
    &&& lines[pc + 3] == (FlatPtxLine::Inst { inst: comb })
}

/// Length of `init_ring_bars_at` for `stages` slots.
pub open spec fn init_ring_bars_len(stages: u32) -> int {
    if stages == 0 {
        1
    } else {
        3 + 4 * ((stages as int) - 1)
    }
}

/// Exact `stages`-pair barrier ring initialization ending in `FenceMbarrierInitReleaseCluster`.
#[verifier::opaque]
pub open spec fn init_ring_bars_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    stages: u32,
    addr_r: Reg32,
    full_base: Reg32,
    empty_base: Reg32,
    full_arr: u32,
    empty_arr: u32,
) -> bool {
    &&& stages >= 2
    &&& 0 <= pc && pc + init_ring_bars_len(stages) <= lines.len()
    &&& lines[pc] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: full_base },
            expected_arrivals: full_arr,
        },
    })
    &&& lines[pc + 1] == (FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit {
            target: MbarTarget::AddrReg { addr: empty_base },
            expected_arrivals: empty_arr,
        },
    })
    &&& (forall|s: int|
        #![trigger lines[pc + 2 + 4 * (s - 1)]]
        1 <= s < stages as int ==> {
            let p = pc + 2 + 4 * (s - 1);
            &&& lines[p] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: addr_r,
                    lhs_r: full_base,
                    rhs_u32: U32Operand::Imm { val: (s * 8) as u32 },
                },
            })
            &&& lines[p + 1] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::AddrReg { addr: addr_r },
                    expected_arrivals: full_arr,
                },
            })
            &&& lines[p + 2] == (FlatPtxLine::Inst {
                inst: KernelInst::AddU32 {
                    dst_r: addr_r,
                    lhs_r: empty_base,
                    rhs_u32: U32Operand::Imm { val: (s * 8) as u32 },
                },
            })
            &&& lines[p + 3] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::AddrReg { addr: addr_r },
                    expected_arrivals: empty_arr,
                },
            })
        })
    &&& lines[pc + init_ring_bars_len(stages) - 1] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
}

/// Exact 4D `TmaLoadG2S` instruction match.
pub open spec fn tma_load_4d_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    map_id: u32,
    desc_rd: Reg64,
    dst_smem: Reg32,
    c0: Reg32,
    c1: Reg32,
    c2: Reg32,
    c3: Reg32,
    mbar: MbarTarget,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S { map_id: m, desc_rd: d, dst_smem: dst, coords, mbar: mb },
        } => m == map_id && d == desc_rd && dst == dst_smem && mb == mbar && coords@ == seq![
            c0,
            c1,
            c2,
            c3,
        ],
        _ => false,
    }
}

/// Exact 4D `TmaStoreS2G` instruction match.
pub open spec fn tma_store_4d_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    map_id: u32,
    desc_rd: Reg64,
    c0: Reg32,
    c1: Reg32,
    c2: Reg32,
    c3: Reg32,
    src_smem: Reg32,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id: m, desc_rd: d, coords, src_smem: src },
        } => m == map_id && d == desc_rd && src == src_smem && coords@ == seq![c0, c1, c2, c3],
        _ => false,
    }
}

/// Exact `LdMatrixX4B16` instruction match via view equality on `dst_r4`.
pub open spec fn ldm4_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    dst: [Reg32; 4],
    addr: Reg32,
    trans: bool,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans: tr } } => {
            tr == trans && addr_r == addr && dst_r4@ == dst@
        },
        _ => false,
    }
}

/// Exact `StMatrixX4B16` instruction match via view equality on `vals_r4`.
pub open spec fn stm4_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    addr: Reg32,
    vals: [Reg32; 4],
    trans: bool,
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans: tr } } => {
            tr == trans && addr_r == addr && vals_r4@ == vals@
        },
        _ => false,
    }
}

/// Exact in-place `MmaSyncBf16M16N8K16` (`c == d`) match via view equality.
pub open spec fn mma_sync_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    d: [RegF32; 4],
    a: [Reg32; 4],
    b: [Reg32; 2],
) -> bool {
    0 <= pc < lines.len() && match lines[pc] {
        FlatPtxLine::Inst { inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } } => {
            d_f4@ == d@ && c_f4@ == d@ && a_r4@ == a@ && b_r2@ == b@
        },
        _ => false,
    }
}

/// Exact `if_then` branch header (`@!cond bra end_lbl; ... end_lbl:`).
pub open spec fn if_block_bounds(
    lines: Seq<FlatPtxLine>,
    if_pc: int,
    end_pc: int,
    pred: Pred,
) -> bool {
    &&& 0 <= if_pc < end_pc < lines.len()
    &&& match (lines[if_pc], lines[end_pc]) {
        (
            FlatPtxLine::BranchIf { pred: p, negated: true, target_label: lbl },
            FlatPtxLine::Label { id: lbl2 },
        ) => p == pred && lbl == lbl2,
        _ => false,
    }
}

/// Exact 3-line mbarrier spin-wait loop (`L: mbarrier.try_wait.parity; @!p bra L;`).
pub open spec fn mbar_wait_loop_at(
    lines: Seq<FlatPtxLine>,
    pc: int,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
) -> bool {
    &&& 0 <= pc && pc + 3 <= lines.len()
    &&& match (lines[pc], lines[pc + 1], lines[pc + 2]) {
        (
            FlatPtxLine::Label { id: lbl },
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity { target: t, parity: par, pred: p },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label: lbl2 },
        ) => t == target && par == parity && p == pred && bp == pred && lbl2 == lbl,
        _ => false,
    }
}

/// Exec matcher for `mbar_wait_loop_at`.
pub fn match_mbar_wait_loop(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    target: MbarTarget,
    parity: ParityOperand,
    pred: Pred,
) -> (ok: bool)
    ensures
        ok ==> mbar_wait_loop_at(lines@, pc as int, target, parity, pred),
{
    if pc > lines.len() || lines.len() - pc < 3 {
        return false;
    }
    match (&lines[pc], &lines[pc + 1], &lines[pc + 2]) {
        (
            FlatPtxLine::Label { id: l1 },
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity { target: t, parity: par, pred: p },
            },
            FlatPtxLine::BranchIf { pred: bp, negated: true, target_label: l2 },
        ) => {
            let t_ok = match (t, &target) {
                (
                    MbarTarget::StaticRegion { region_id: a },
                    MbarTarget::StaticRegion { region_id: b },
                ) => *a == *b,
                (MbarTarget::AddrReg { addr: a }, MbarTarget::AddrReg { addr: b }) => a.id == b.id,
                _ => false,
            };
            let p_ok = match (par, &parity) {
                (ParityOperand::Imm { val: a }, ParityOperand::Imm { val: b }) => *a == *b,
                (ParityOperand::Reg { reg: a }, ParityOperand::Reg { reg: b }) => a.id == b.id,
                _ => false,
            };
            t_ok && p_ok && p.id == pred.id && bp.id == pred.id && *l1 == *l2
        },
        _ => false,
    }
}

} // verus!
