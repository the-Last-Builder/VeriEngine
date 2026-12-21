//! Flat PTX matchers for barrier initialization, slot addresses, and ring advancement.
use super::plan_pat::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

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

/// Exec matcher for `init_ring_bars_at`.
#[allow(clippy::manual_range_contains)]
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

} // verus!
