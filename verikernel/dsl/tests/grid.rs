#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    Def, Error, Kernel, Launch, Reg32, Reg64, RegF32, Result, SpecialReg, TargetArch, build,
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
