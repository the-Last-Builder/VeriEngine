#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    CmpOp, Def, Error, Kernel, Launch, Reg32, Reg64, RegF32, Result, SpecialReg, TargetArch, build,
};
use verikernel_format::{encode_ptx, read_launch, read_program};
use verikernel_model::ir::{
    KernelInst, KernelStmt,
    U32Operand::{Imm, Reg},
};
use verikernel_model::launch::DimExpr;
use verimath::{Contract, Real, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn byte_offset<'k>(k: &mut Kernel<'k>, stride: u32) -> Result<Def<'k, Reg64>> {
    let (block, thread) = (k.r()?, k.r()?);
    let block = k.read_special(block, SpecialReg::CtaIdX)?;
    let thread = k.read_special(thread, SpecialReg::TidX)?;
    let index = k.mad_lo_u32(thread.reg(), block, stride, thread)?;
    let offset = k.rd()?;
    k.mul_wide_u32(offset, index, 4)
}

fn assert_body<const N: usize>(body: &[KernelStmt], expected: [KernelInst; N]) {
    assert_eq!(body.len(), expected.len());
    for (site_id, inst) in expected.into_iter().enumerate() {
        assert_eq!(
            body[site_id],
            KernelStmt::Inst {
                site_id: site_id as u32,
                inst
            }
        );
    }
}

#[test]
fn changing_the_grid_stride_only_changes_the_mad_multiplier() {
    use KernelInst::{
        AddU64, LdGlobalF32, LoadParamU64, MadLoU32, MulWideU32, ReadSpecial, StGlobalF32,
    };
    let v = Tensor::f32([66]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    let candidate = |target, stride| {
        let launch = Launch {
            entry: "grid_copy",
            target,
            grid: [2, 1, 1],
            block: [33, 1, 1],
        };
        build(&op, launch, |k, op| {
            let (x, y) = (k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let offset = byte_offset(k, stride)?;
            let src = k.add_u64(x.reg(), x, offset)?;
            let dst = k.add_u64(y.reg(), y, offset)?;
            let word = k.f32()?;
            let value = k.ld_global_f32(word, src)?;
            k.st_global_f32(dst, value)
        })
        .unwrap()
    };
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let contiguous = candidate(target, 33);
        // CTA 1 starts at 32 instead of 33: overlap at 32, no writer at 65.
        let overlapping = candidate(target, 32);
        let (s, p, l) = contiguous.frames();
        let (other_s, other_p, other_l) = overlapping.frames();
        assert_eq!(s, other_s);
        assert_eq!(l, other_l);
        let launch = read_launch(l).unwrap();
        assert_eq!(launch.target_arch, target);
        assert_eq!(launch.grid, [2, 1, 1].map(|val| DimExpr::Const { val }));
        assert_eq!(launch.block, [33, 1, 1]);
        for (frame, stride) in [(p, 33), (other_p, 32)] {
            let program = read_program(frame).unwrap();
            let (block, thread) = (Reg32 { id: 0 }, Reg32 { id: 1 });
            let (x, y, offset) = (Reg64 { id: 0 }, Reg64 { id: 1 }, Reg64 { id: 2 });
            let value = RegF32 { id: 0 };
            assert_body(
                &program.body,
                [
                    LoadParamU64 {
                        dst_rd: x,
                        param_id: 0,
                    },
                    LoadParamU64 {
                        dst_rd: y,
                        param_id: 1,
                    },
                    ReadSpecial {
                        dst_r: block,
                        reg: SpecialReg::CtaIdX,
                    },
                    ReadSpecial {
                        dst_r: thread,
                        reg: SpecialReg::TidX,
                    },
                    MadLoU32 {
                        dst_r: thread,
                        a_r: block,
                        b_u32: Imm { val: stride },
                        c_r: thread,
                    },
                    MulWideU32 {
                        dst_rd: offset,
                        lhs_r: thread,
                        rhs_u32: Imm { val: 4 },
                    },
                    AddU64 {
                        dst_rd: x,
                        lhs_rd: x,
                        rhs_rd: offset,
                    },
                    AddU64 {
                        dst_rd: y,
                        lhs_rd: y,
                        rhs_rd: offset,
                    },
                    LdGlobalF32 {
                        dst_f: value,
                        addr_rd: x,
                    },
                    StGlobalF32 {
                        addr_rd: y,
                        val_f: value,
                    },
                ],
            );
            let text = String::from_utf8(encode_ptx(&launch, &program).unwrap()).unwrap();
            assert!(text.contains("mad.lo.u32"));
        }
    }
}

#[test]
fn swizzled_lane_offset_drives_both_global_addresses() {
    use KernelInst::{
        AddU32, AddU64, AndB32, LdGlobalF32, LoadParamU64, MulWideU32, ReadSpecial, ShlB32, ShrU32,
        StGlobalF32, XorB32,
    };
    let v = Tensor::f32([32]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let launch = Launch {
            block: [32, 1, 1],
            ..Launch::scalar("lane_copy", target)
        };
        let submission = build(&op, launch, |k, op| {
            // Four rows of eight words; permute columns within each row.
            let (lane, row) = (k.r()?, k.r()?);
            let tid = k.read_special(lane, SpecialReg::TidX)?;
            let group = k.shr_u32(row, tid, 3)?;
            let col = k.and_b32(lane, tid, 7)?;
            let col = k.xor_b32(lane, group, col)?;
            let col = k.xor_b32(lane, col, 1)?;
            let base = k.shl_b32(row, group, 3)?;
            let index = k.add_u32(lane, base, col)?;
            let (offset, x, y) = (k.rd()?, k.rd()?, k.rd()?);
            let offset = k.mul_wide_u32(offset, index, 4)?;
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let src = k.add_u64(x.reg(), x, offset)?;
            let dst = k.add_u64(y.reg(), y, offset)?;
            let word = k.f32()?;
            let value = k.ld_global_f32(word, src)?;
            k.st_global_f32(dst, value)
        })
        .unwrap();
        let (_, p, l) = submission.frames();
        let program = read_program(p).unwrap();
        let (lane, row) = (Reg32 { id: 0 }, Reg32 { id: 1 });
        let (offset, x, y) = (Reg64 { id: 0 }, Reg64 { id: 1 }, Reg64 { id: 2 });
        let value = RegF32 { id: 0 };
        assert_body(
            &program.body,
            [
                ReadSpecial {
                    dst_r: lane,
                    reg: SpecialReg::TidX,
                },
                ShrU32 {
                    dst_r: row,
                    src_r: lane,
                    shift: 3,
                },
                AndB32 {
                    dst_r: lane,
                    src_r: lane,
                    mask: 7,
                },
                XorB32 {
                    dst_r: lane,
                    lhs_r: row,
                    rhs_u32: Reg { reg: lane },
                },
                XorB32 {
                    dst_r: lane,
                    lhs_r: lane,
                    rhs_u32: Imm { val: 1 },
                },
                ShlB32 {
                    dst_r: row,
                    src_r: row,
                    shift: 3,
                },
                AddU32 {
                    dst_r: lane,
                    lhs_r: row,
                    rhs_u32: Reg { reg: lane },
                },
                MulWideU32 {
                    dst_rd: offset,
                    lhs_r: lane,
                    rhs_u32: Imm { val: 4 },
                },
                LoadParamU64 {
                    dst_rd: x,
                    param_id: 0,
                },
                LoadParamU64 {
                    dst_rd: y,
                    param_id: 1,
                },
                AddU64 {
                    dst_rd: x,
                    lhs_rd: x,
                    rhs_rd: offset,
                },
                AddU64 {
                    dst_rd: y,
                    lhs_rd: y,
                    rhs_rd: offset,
                },
                LdGlobalF32 {
                    dst_f: value,
                    addr_rd: x,
                },
                StGlobalF32 {
                    addr_rd: y,
                    val_f: value,
                },
            ],
        );
        let launch = read_launch(l).unwrap();
        let text = String::from_utf8(encode_ptx(&launch, &program).unwrap()).unwrap();
        assert!(text.contains(concat!(
            "    shr.u32 %r1, %r0, 3;\n",
            "    and.b32 %r0, %r0, 7;\n",
            "    xor.b32 %r0, %r1, %r0;\n",
            "    xor.b32 %r0, %r0, 1;\n",
            "    shl.b32 %r1, %r1, 3;\n",
            "    add.u32 %r0, %r1, %r0;\n",
            "    mul.wide.u32 %rd0, %r0, 4;\n",
        )));
    }
}

#[test]
fn shifts_preserve_full_counts_instead_of_wrapping_modulo_32() {
    use KernelInst::{MovU32, ShlB32, ShrU32};
    let v = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    for shift in [0, 31, 32, u32::MAX] {
        let launch = Launch::scalar("shifts", TargetArch::Sm90a);
        let submission = build(&op, launch, |k, _| {
            let (src, dst) = (k.r()?, k.r()?);
            let bits = k.mov_u32(src, u32::MAX)?;
            k.shl_b32(dst, bits, shift)?;
            k.shr_u32(dst, bits, shift)?;
            Ok(())
        })
        .unwrap();
        let (_, p, l) = submission.frames();
        let program = read_program(p).unwrap();
        let (src_r, dst_r) = (Reg32 { id: 0 }, Reg32 { id: 1 });
        assert_body(
            &program.body,
            [
                MovU32 {
                    dst_r: src_r,
                    src_u32: Imm { val: u32::MAX },
                },
                ShlB32 {
                    dst_r,
                    src_r,
                    shift,
                },
                ShrU32 {
                    dst_r,
                    src_r,
                    shift,
                },
            ],
        );
        let launch = read_launch(l).unwrap();
        let text = String::from_utf8(encode_ptx(&launch, &program).unwrap()).unwrap();
        assert!(text.contains(&format!("shl.b32 %r1, %r0, {shift};")));
        assert!(text.contains(&format!("shr.u32 %r1, %r0, {shift};")));
    }
}

#[test]
fn bit_operations_reject_escaped_operands_without_overwriting_live_values() {
    let v = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    let launch = Launch::scalar("escaped", TargetArch::Sm90a);
    let submission = build(&op, launch, |k, _| {
        let dst = k.r()?;
        let live = k.mov_u32(dst, 7)?;
        let p = k.pred()?;
        let cond = k.setp_u32(p, CmpOp::Eq, live, 7)?;
        let mut escaped = None;
        k.if_else(
            cond,
            |k| {
                let local = k.r()?;
                escaped = Some(k.and_b32(local, live, 3)?);
                Ok(())
            },
            |_| Ok(()),
        )?;
        let bad = escaped.unwrap();
        for failed in [
            k.shl_b32(dst, bad, 0),
            k.shr_u32(dst, bad, 32),
            k.and_b32(dst, bad, 0),
            k.xor_b32(dst, bad, 1),
            k.xor_b32(dst, bad, live),
            k.xor_b32(dst, live, bad),
            k.shl_b32(bad.reg(), live, 1),
            k.shr_u32(bad.reg(), live, 1),
            k.and_b32(bad.reg(), live, 3),
            k.xor_b32(bad.reg(), live, 1),
            k.xor_b32(bad.reg(), live, live),
        ] {
            assert_eq!(failed.unwrap_err(), Error::OutOfScope);
        }
        k.xor_b32(dst, live, live)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(submission.frames().1).unwrap();
    assert!(matches!(
        program.body.as_slice(),
        [
            _,
            _,
            KernelStmt::If { .. },
            KernelStmt::Inst {
                site_id: 4,
                inst: KernelInst::XorB32 { .. }
            }
        ]
    ));
}

#[test]
fn aliased_word_operations_validate_every_source_before_writing() {
    use KernelInst::{AddU32, MadLoU32, MovU32, MulLoU32, SubU32};
    let v = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let submission = build(&op, Launch::scalar("words", target), |k, _| {
            let (a, b, c) = (k.r()?, k.r()?, k.r()?);
            let old = k.mov_u32(a, 7)?;
            let factor = k.mov_u32(b, 9)?;
            let bias = k.mov_u32(c, 1)?;
            let product = k.mad_lo_u32(a, old, factor, bias)?;
            for failed in [
                k.add_u32(a, old, factor),
                k.add_u32(a, product, old),
                k.sub_u32(a, old, factor),
                k.sub_u32(a, product, old),
                k.mul_lo_u32(a, old, factor),
                k.mul_lo_u32(a, product, old),
                k.mad_lo_u32(a, old, factor, bias),
                k.mad_lo_u32(a, product, old, bias),
                k.mad_lo_u32(a, product, factor, old),
                k.shl_b32(a, old, 0),
                k.shr_u32(a, old, 32),
                k.and_b32(a, old, 0),
                k.xor_b32(a, old, 1),
                k.xor_b32(a, old, factor),
                k.xor_b32(a, product, old),
            ] {
                assert_eq!(
                    failed.unwrap_err(),
                    Error::Superseded {
                        definition: 0,
                        replacement: 3
                    }
                );
            }
            let sum = k.add_u32(b, product, factor)?;
            let sum = k.add_u32(b, sum, 5)?;
            let diff = k.sub_u32(a, sum, product)?;
            let diff = k.sub_u32(a, diff, 2)?;
            let scaled = k.mul_lo_u32(b, diff, sum)?;
            k.mul_lo_u32(b, scaled, u32::MAX)?;
            Ok(())
        })
        .unwrap();
        let program = read_program(submission.frames().1).unwrap();
        let (a, b, c) = (Reg32 { id: 0 }, Reg32 { id: 1 }, Reg32 { id: 2 });
        assert_body(
            &program.body,
            [
                MovU32 {
                    dst_r: a,
                    src_u32: Imm { val: 7 },
                },
                MovU32 {
                    dst_r: b,
                    src_u32: Imm { val: 9 },
                },
                MovU32 {
                    dst_r: c,
                    src_u32: Imm { val: 1 },
                },
                MadLoU32 {
                    dst_r: a,
                    a_r: a,
                    b_u32: Reg { reg: b },
                    c_r: c,
                },
                AddU32 {
                    dst_r: b,
                    lhs_r: a,
                    rhs_u32: Reg { reg: b },
                },
                AddU32 {
                    dst_r: b,
                    lhs_r: b,
                    rhs_u32: Imm { val: 5 },
                },
                SubU32 {
                    dst_r: a,
                    lhs_r: b,
                    rhs_u32: Reg { reg: a },
                },
                SubU32 {
                    dst_r: a,
                    lhs_r: a,
                    rhs_u32: Imm { val: 2 },
                },
                MulLoU32 {
                    dst_r: b,
                    lhs_r: a,
                    rhs_u32: Reg { reg: b },
                },
                MulLoU32 {
                    dst_r: b,
                    lhs_r: b,
                    rhs_u32: Imm { val: u32::MAX },
                },
            ],
        );
    }
}
