//! Executable O(1) flat-PTX micro-sequence matchers certifying `plan_pat` specs.
use super::plan_pat::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Exec matcher for `swizzled_xor128b_at`.
pub fn match_swizzled_xor128b(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    dst: Reg32,
    lin: Reg32,
    swz: Reg32,
    base: Reg32,
    row: Reg32,
    col: Reg32,
) -> (ok: bool)
    ensures
        ok ==> swizzled_xor128b_at(lines@, pc as int, dst, lin, swz, base, row, col),
{
    if pc > lines.len() || lines.len() - pc < 6 {
        return false;
    }
    let ok0 =
        matches!(&lines[pc], FlatPtxLine::Inst {
        inst: KernelInst::MadLoU32 { dst_r, a_r, b_u32: U32Operand::Imm { val: 128 }, c_r }
    } if dst_r.id == lin.id && a_r.id == row.id && c_r.id == col.id);
    let ok1 =
        matches!(&lines[pc + 1], FlatPtxLine::Inst {
        inst: KernelInst::ShrU32 { dst_r, src_r, shift: 7 }
    } if dst_r.id == swz.id && src_r.id == lin.id);
    let ok2 =
        matches!(&lines[pc + 2], FlatPtxLine::Inst {
        inst: KernelInst::AndB32 { dst_r, src_r, mask: 7 }
    } if dst_r.id == swz.id && src_r.id == swz.id);
    let ok3 =
        matches!(&lines[pc + 3], FlatPtxLine::Inst {
        inst: KernelInst::ShlB32 { dst_r, src_r, shift: 4 }
    } if dst_r.id == swz.id && src_r.id == swz.id);
    let ok4 =
        matches!(&lines[pc + 4], FlatPtxLine::Inst {
        inst: KernelInst::XorB32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } }
    } if dst_r.id == lin.id && lhs_r.id == lin.id && reg.id == swz.id);
    let ok5 =
        matches!(&lines[pc + 5], FlatPtxLine::Inst {
        inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } }
    } if dst_r.id == dst.id && lhs_r.id == base.id && reg.id == lin.id);
    ok0 && ok1 && ok2 && ok3 && ok4 && ok5
}

/// Exec matcher for `slot_bars_at`.
pub fn match_slot_bars(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    f_reg: Reg32,
    e_reg: Reg32,
    full_base: Reg32,
    empty_base: Reg32,
    slot: Reg32,
) -> (ok: bool)
    ensures
        ok ==> slot_bars_at(lines@, pc as int, f_reg, e_reg, full_base, empty_base, slot),
{
    if pc > lines.len() || lines.len() - pc < 3 {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst {
            inst: KernelInst::ShlB32 { dst_r, src_r, shift: 3 }
        } if dst_r.id == f_reg.id && src_r.id == slot.id
    );
    let ok1 =
        matches!(
        &lines[pc + 1],
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } }
        } if dst_r.id == e_reg.id && lhs_r.id == empty_base.id && reg.id == f_reg.id
    );
    let ok2 =
        matches!(
        &lines[pc + 2],
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Reg { reg } }
        } if dst_r.id == f_reg.id && lhs_r.id == full_base.id && reg.id == f_reg.id
    );
    ok0 && ok1 && ok2
}

/// Exec matcher for `advance_slot_at`.
pub fn match_advance_slot(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    stages: u32,
    next_r: Reg32,
    flip_r: Reg32,
    wrap_p: Pred,
    slot: Reg32,
    par: Reg32,
) -> (ok: bool)
    ensures
        ok ==> advance_slot_at(lines@, pc as int, stages, next_r, flip_r, wrap_p, slot, par),
{
    if pc > lines.len() || lines.len() - pc < 5 {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } }
        } if dst_r.id == next_r.id && lhs_r.id == slot.id
    );
    let ok1 =
        matches!(
        &lines[pc + 1],
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 { dst_p, op: CmpOp::Eq, lhs_r, rhs_u32: U32Operand::Imm { val } }
        } if dst_p.id == wrap_p.id && lhs_r.id == next_r.id && *val == stages
    );
    let ok2 =
        matches!(
        &lines[pc + 2],
        FlatPtxLine::Inst {
            inst: KernelInst::XorB32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val: 1 } }
        } if dst_r.id == flip_r.id && lhs_r.id == par.id
    );
    let ok3 =
        matches!(
        &lines[pc + 3],
        FlatPtxLine::Inst {
            inst: KernelInst::SelpU32 {
                dst_r,
                a_u32: U32Operand::Reg { reg: a },
                b_u32: U32Operand::Reg { reg: b },
                pred,
            }
        } if dst_r.id == par.id && a.id == flip_r.id && b.id == par.id && pred.id == wrap_p.id
    );
    let ok4 =
        matches!(
        &lines[pc + 4],
        FlatPtxLine::Inst {
            inst: KernelInst::SelpU32 {
                dst_r,
                a_u32: U32Operand::Imm { val: 0 },
                b_u32: U32Operand::Reg { reg: b },
                pred,
            }
        } if dst_r.id == slot.id && b.id == next_r.id && pred.id == wrap_p.id
    );
    ok0 && ok1 && ok2 && ok3 && ok4
}

/// Exec matcher for `gmma_desc_xor128b_at`.
pub fn match_gmma_desc_xor128b(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    dst: Reg64,
    tmp_r: Reg32,
    smem_addr: Reg32,
) -> (ok: bool)
    ensures
        ok ==> gmma_desc_xor128b_at(lines@, pc as int, dst, tmp_r, smem_addr),
{
    if pc > lines.len() || lines.len() - pc < 4 {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst {
            inst: KernelInst::ShrU32 { dst_r, src_r, shift: 4 }
        } if dst_r.id == tmp_r.id && src_r.id == smem_addr.id
    );
    let ok1 =
        matches!(
        &lines[pc + 1],
        FlatPtxLine::Inst {
            inst: KernelInst::AndB32 { dst_r, src_r, mask: 0x3fff }
        } if dst_r.id == tmp_r.id && src_r.id == tmp_r.id
    );
    let ok2 =
        matches!(
        &lines[pc + 2],
        FlatPtxLine::Inst {
            inst: KernelInst::CvtU64U32 { dst_rd, src_r }
        } if dst_rd.id == dst.id && src_r.id == tmp_r.id
    );
    let ok3 =
        matches!(
        &lines[pc + 3],
        FlatPtxLine::Inst {
            inst: KernelInst::OrB64Imm { dst_rd, src_rd, imm64 }
        } if dst_rd.id == dst.id && src_rd.id == dst.id && *imm64 == WGMMA_XOR128B_UPPER
    );
    ok0 && ok1 && ok2 && ok3
}

fn match_shfl4_comb(line: &FlatPtxLine, is_max: bool, acc_f: RegF32, peer_f: RegF32) -> (ok: bool)
    ensures
        ok ==> *line == (FlatPtxLine::Inst {
            inst: if is_max {
                KernelInst::MaxF32 { dst_f: acc_f, lhs_f: acc_f, rhs_f: peer_f }
            } else {
                KernelInst::AddRnF32 {
                    dst_f: acc_f,
                    lhs_f: acc_f,
                    rhs_f32: F32Operand::Reg { reg: peer_f },
                }
            },
        }),
{
    if is_max {
        matches!(
            line,
            FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } }
                if dst_f.id == acc_f.id && lhs_f.id == acc_f.id && rhs_f.id == peer_f.id
        )
    } else {
        matches!(
            line,
            FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32: F32Operand::Reg { reg } }
            } if dst_f.id == acc_f.id && lhs_f.id == acc_f.id && reg.id == peer_f.id
        )
    }
}

/// Exec matcher for `shfl4_reduce_at`.
pub fn match_shfl4_reduce(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    is_max: bool,
    acc_f: RegF32,
    peer_f: RegF32,
) -> (ok: bool)
    ensures
        ok ==> shfl4_reduce_at(lines@, pc as int, is_max, acc_f, peer_f),
{
    if pc > lines.len() || lines.len() - pc < 4 {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst {
            inst: KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset: 1, clamp: 31, membermask }
        } if dst_f.id == peer_f.id && src_f.id == acc_f.id && *membermask == u32::MAX
    );
    let ok2 =
        matches!(
        &lines[pc + 2],
        FlatPtxLine::Inst {
            inst: KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset: 2, clamp: 31, membermask }
        } if dst_f.id == peer_f.id && src_f.id == acc_f.id && *membermask == u32::MAX
    );
    ok0 && match_shfl4_comb(&lines[pc + 1], is_max, acc_f, peer_f) && ok2 && match_shfl4_comb(
        &lines[pc + 3],
        is_max,
        acc_f,
        peer_f,
    )
}

/// Exec matcher for `init_ring_bars_at`.
pub fn match_init_ring_bars(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    stages: u32,
    addr_r: Reg32,
    full_base: Reg32,
    empty_base: Reg32,
    full_arr: u32,
    empty_arr: u32,
) -> (ok: bool)
    ensures
        ok ==> init_ring_bars_at(
            lines@,
            pc as int,
            stages,
            addr_r,
            full_base,
            empty_base,
            full_arr,
            empty_arr,
        ),
{
    if stages < 2 || stages > 8 {
        return false;
    }
    let need = 3usize + 4usize * ((stages - 1) as usize);
    if pc > lines.len() || lines.len() - pc < need {
        return false;
    }
    let ok0 =
        matches!(
        &lines[pc],
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::AddrReg { addr },
                expected_arrivals,
            }
        } if addr.id == full_base.id && *expected_arrivals == full_arr
    );
    let ok1 =
        matches!(
        &lines[pc + 1],
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::AddrReg { addr },
                expected_arrivals,
            }
        } if addr.id == empty_base.id && *expected_arrivals == empty_arr
    );
    if !ok0 || !ok1 {
        return false;
    }
    let mut s: u32 = 1;
    while s < stages
        invariant
            1 <= s <= stages <= 8,
            need as int == init_ring_bars_len(stages),
            pc as int + need as int <= lines@.len(),
            lines@.len() <= usize::MAX,
            forall|k: int|
                1 <= k < s as int ==> {
                    &&& #[trigger] lines@[pc as int + 2 + 4 * (k - 1)] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: addr_r,
                            lhs_r: full_base,
                            rhs_u32: U32Operand::Imm { val: (k * 8) as u32 },
                        },
                    })
                    &&& lines@[pc as int + 2 + 4 * (k - 1) + 1] == (FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierInit {
                            target: MbarTarget::AddrReg { addr: addr_r },
                            expected_arrivals: full_arr,
                        },
                    })
                    &&& lines@[pc as int + 2 + 4 * (k - 1) + 2] == (FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: addr_r,
                            lhs_r: empty_base,
                            rhs_u32: U32Operand::Imm { val: (k * 8) as u32 },
                        },
                    })
                    &&& lines@[pc as int + 2 + 4 * (k - 1) + 3] == (FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierInit {
                            target: MbarTarget::AddrReg { addr: addr_r },
                            expected_arrivals: empty_arr,
                        },
                    })
                },
        decreases stages - s,
    {
        let p = pc + 2 + 4 * ((s - 1) as usize);
        let off = s * 8;
        let a =
            matches!(
            &lines[p],
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } }
            } if dst_r.id == addr_r.id && lhs_r.id == full_base.id && *val == off
        );
        let b =
            matches!(
            &lines[p + 1],
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::AddrReg { addr },
                    expected_arrivals,
                }
            } if addr.id == addr_r.id && *expected_arrivals == full_arr
        );
        let c =
            matches!(
            &lines[p + 2],
            FlatPtxLine::Inst {
                inst: KernelInst::AddU32 { dst_r, lhs_r, rhs_u32: U32Operand::Imm { val } }
            } if dst_r.id == addr_r.id && lhs_r.id == empty_base.id && *val == off
        );
        let d =
            matches!(
            &lines[p + 3],
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::AddrReg { addr },
                    expected_arrivals,
                }
            } if addr.id == addr_r.id && *expected_arrivals == empty_arr
        );
        if !a || !b || !c || !d {
            return false;
        }
        s += 1;
    }
    let ok_f =
        matches!(
        &lines[pc + need - 1],
        FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster }
    );
    if ok_f {
        proof {
            reveal(init_ring_bars_at);
        }
    }
    ok_f
}

/// Exec matcher for `tma_load_4d_at`.
pub fn match_tma_load_4d(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    map_id: u32,
    desc_rd: Reg64,
    dst_smem: Reg32,
    c0: Reg32,
    c1: Reg32,
    c2: Reg32,
    c3: Reg32,
    mbar: MbarTarget,
) -> (ok: bool)
    ensures
        ok ==> tma_load_4d_at(lines@, pc as int, map_id, desc_rd, dst_smem, c0, c1, c2, c3, mbar),
{
    if pc >= lines.len() {
        return false;
    }
    match &lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaLoadG2S { map_id: m, desc_rd: d, dst_smem: dst, coords, mbar: mb },
        } => {
            let mb_ok = match (mb, mbar) {
                (
                    MbarTarget::StaticRegion { region_id: a },
                    MbarTarget::StaticRegion { region_id: b },
                ) => *a == b,
                (MbarTarget::AddrReg { addr: a }, MbarTarget::AddrReg { addr: b }) => a.id == b.id,
                _ => false,
            };
            if *m == map_id && d.id == desc_rd.id && dst.id == dst_smem.id && mb_ok && coords.len()
                == 4 && coords[0].id == c0.id && coords[1].id == c1.id && coords[2].id == c2.id
                && coords[3].id == c3.id {
                proof {
                    assert(coords@ =~= seq![c0, c1, c2, c3]);
                }
                true
            } else {
                false
            }
        },
        _ => false,
    }
}

/// Exec matcher for `tma_store_4d_at`.
pub fn match_tma_store_4d(
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    map_id: u32,
    desc_rd: Reg64,
    c0: Reg32,
    c1: Reg32,
    c2: Reg32,
    c3: Reg32,
    src_smem: Reg32,
) -> (ok: bool)
    ensures
        ok ==> tma_store_4d_at(lines@, pc as int, map_id, desc_rd, c0, c1, c2, c3, src_smem),
{
    if pc >= lines.len() {
        return false;
    }
    match &lines[pc] {
        FlatPtxLine::Inst {
            inst: KernelInst::TmaStoreS2G { map_id: m, desc_rd: d, coords, src_smem: src },
        } => {
            if *m == map_id && d.id == desc_rd.id && src.id == src_smem.id && coords.len() == 4
                && coords[0].id == c0.id && coords[1].id == c1.id && coords[2].id == c2.id
                && coords[3].id == c3.id {
                proof {
                    assert(coords@ =~= seq![c0, c1, c2, c3]);
                }
                true
            } else {
                false
            }
        },
        _ => false,
    }
}

/// Exec matcher for `if_block_bounds`.
pub fn match_if_block(lines: &Vec<FlatPtxLine>, if_pc: usize, end_pc: usize, pred: Pred) -> (ok:
    bool)
    ensures
        ok ==> if_block_bounds(lines@, if_pc as int, end_pc as int, pred),
{
    if if_pc >= end_pc || end_pc >= lines.len() {
        return false;
    }
    match (&lines[if_pc], &lines[end_pc]) {
        (
            FlatPtxLine::BranchIf { pred: p, negated: true, target_label: l1 },
            FlatPtxLine::Label { id: l2 },
        ) => p.id == pred.id && *l1 == *l2,
        _ => false,
    }
}

} // verus!
