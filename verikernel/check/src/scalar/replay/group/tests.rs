use super::*;
use crate::scalar::{
    float,
    tests::{inputs, program},
};
use verikernel_format::emit::lower_and_encode_ptx;
use verikernel_model::ir::KernelInst::*;
use verikernel_model::launch::{CmpOp, TargetArch};
use verimath_check::numerics::affine;
use verimath_model::opspec::Extent;

const R: Reg32 = Reg32 { id: 0 };
const LIMIT: Reg32 = Reg32 { id: 1 };
const P: Pred = Pred { id: 0 };
const PTR: Reg64 = Reg64 { id: 0 };
const OFFSET: Reg64 = Reg64 { id: 1 };
const F: RegF32 = RegF32 { id: 0 };

// Exercise replay independently of admission, using the emitter's physical
// program and the jump table built from exactly those lines.
fn lowered(program: KernelProgram) -> Prepared {
    let (mut contract, mut launch) = inputs(TargetArch::Sm90a);
    launch.block[0] = 64;
    for b in &mut contract.domain.buffers {
        b.shape[0] = Extent::Const { val: 64 };
    }
    let (module, ptx) = lower_and_encode_ptx(&launch, &program).unwrap();
    let jumps = control::build(&module.lines).unwrap();
    Prepared {
        threads: 64,
        fetch_limit: 64 * 64,
        max_cells: 64,
        jumps,
        shifts: Vec::new(),
        contract,
        program,
        launch,
        outputs: vec![None, Some(0)],
        module,
        ptx,
    }
}

fn butterfly(offset: u32, trips: u32) -> KernelProgram {
    let mut p = program(vec![
        ReadSpecial {
            dst_r: R,
            reg: SpecialReg::TidX,
        },
        MulWideU32 {
            dst_rd: OFFSET,
            lhs_r: R,
            rhs_u32: U32Operand::Imm { val: 4 },
        },
        LoadParamU64 {
            dst_rd: PTR,
            param_id: 0,
        },
        AddU64 {
            dst_rd: PTR,
            lhs_rd: PTR,
            rhs_rd: OFFSET,
        },
        LdGlobalF32 {
            dst_f: F,
            addr_rd: PTR,
        },
        MovU32 {
            dst_r: R,
            src_u32: U32Operand::Imm { val: 0 },
        },
        MovU32 {
            dst_r: LIMIT,
            src_u32: U32Operand::Imm { val: trips },
        },
        ReadSpecial {
            dst_r: R,
            reg: SpecialReg::LaneId,
        },
        MulWideU32 {
            dst_rd: OFFSET,
            lhs_r: R,
            rhs_u32: U32Operand::Imm { val: 4 },
        },
        LoadParamU64 {
            dst_rd: PTR,
            param_id: 1,
        },
        AddU64 {
            dst_rd: PTR,
            lhs_rd: PTR,
            rhs_rd: OFFSET,
        },
        StGlobalF32 {
            addr_rd: PTR,
            val_f: F,
        },
    ]);
    p.reg_r_count = 2;
    p.reg_p_count = 1;
    p.body.insert(
        7,
        KernelStmt::WhileLtU32 {
            site_id: 80,
            iv: R,
            limit: LIMIT,
            step: 1,
            cond_pred: P,
            loop_state_u32: vec![],
            loop_state_f32: vec![],
            body: vec![KernelStmt::Inst {
                site_id: 81,
                inst: ShflSyncBflyF32 {
                    dst_f: F,
                    src_f: F,
                    offset,
                    clamp: 31,
                    membermask: u32::MAX,
                },
            }],
        },
    );
    p
}

#[test]
fn in_place_exchanges_use_current_peers_and_global_warp_coordinates() {
    for (offset, trips) in [(0, 1), (1, 1), (31, 2), (31, 3)] {
        let k = lowered(butterfly(offset, trips));
        let steps = 16 + 6 * trips as usize;
        for g in [0, 1] {
            let rows = replay(&mut Guide::empty(), &k, g, steps + 1).unwrap();
            assert_eq!(rows.len(), 32);
            for (i, r) in rows.iter().enumerate() {
                let lane = i as u32;
                let peer = if trips % 2 == 0 { lane } else { lane ^ offset };
                let source = Cell {
                    buffer: 0,
                    index: g as u32 * 32 + peer,
                };
                assert_eq!(r.steps, steps);
                assert_eq!(
                    r.writes,
                    [Cell {
                        buffer: 1,
                        index: lane
                    }]
                );
                assert_eq!(r.values.len(), 1);
                assert!(affine::equivalent(
                    r.values[0].ideal,
                    float::input(source).ideal
                ));
            }
        }
        assert_eq!(
            replay(&mut Guide::empty(), &k, 1, steps).err(),
            Some(Stop::Budget {
                pc: k.module.lines.len() - 1,
                steps
            })
        );
        assert_eq!(
            super::super::replay(
                &mut Guide::empty(),
                &k,
                coordinates(&k.launch, 32).unwrap(),
                steps + 1
            )
            .err(),
            Some(Stop::Unsupported { pc: 10 })
        );
    }
}

#[test]
fn last_lane_taking_another_edge_stops_the_entire_warp() {
    let mut p = program(vec![
        ReadSpecial {
            dst_r: R,
            reg: SpecialReg::LaneId,
        },
        SetpU32 {
            dst_p: P,
            op: CmpOp::Lt,
            lhs_r: R,
            rhs_u32: U32Operand::Imm { val: 31 },
        },
    ]);
    p.reg_p_count = 1;
    p.body.push(KernelStmt::If {
        site_id: 70,
        cond: P,
        then_body: vec![KernelStmt::Inst {
            site_id: 71,
            inst: MovU32 {
                dst_r: R,
                src_u32: U32Operand::Imm { val: 0 },
            },
        }],
        else_body: vec![],
    });
    let k = lowered(p);
    assert_eq!(
        replay(&mut Guide::empty(), &k, 1, 32).err(),
        Some(Stop::Control { pc: 2 })
    );
}
