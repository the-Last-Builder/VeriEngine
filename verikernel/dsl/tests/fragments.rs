#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    CmpOp, Error, Kernel, Launch, Reg32, RegF32, Result, SpecialReg, Submission, TargetArch, build,
};
use verikernel_format::{read_launch, read_program};
use verikernel_model::ir::{F32Operand, KernelInst, KernelProgram, KernelStmt, U32Operand};
use verikernel_model::launch::{
    CoreLaunch, CoreParamDecl, CoreParamKind, CoreSharedDecl, DimExpr, SharedElemKind,
};
use verimath::{Contract, Real, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn r(id: u32) -> Reg32 {
    Reg32 { id }
}
fn f(id: u32) -> RegF32 {
    RegF32 { id }
}

fn region(region_id: u32, name: &[u8], count: u32) -> CoreSharedDecl {
    CoreSharedDecl {
        region_id,
        name: name.to_vec(),
        align_bytes: 16,
        elem_bytes: 1,
        count,
        is_extern: false,
        elem_kind: SharedElemKind::B8,
    }
}

#[test]
fn packed_warp_chain_freezes_exact_operands_sites_and_launch() {
    let t = Tensor::f32([32]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let launch = Launch {
            entry: "smem_0",
            target,
            grid: [1; 3],
            block: [32, 1, 1],
        };
        let submission = build(&op, launch, |k, op| {
            let tile = k.shared_b8(512)?;
            let (base, row, packed, other) = (k.r()?, k.r()?, k.r()?, k.r()?);
            let base = k.smem_base(base, tile)?;
            let lane = k.read_special(row, SpecialReg::LaneId)?;
            let addr = k.mad_lo_u32(row, lane, 16, base)?;
            let [x, y, z, w] = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
            let hi = k.mov_f32(x, 1f32.to_bits())?;
            let lo = k.mov_f32(y, 2f32.to_bits())?;
            let p = k.cvt_rn_bf16x2_f32(packed, hi, lo)?;
            let q = k.cvt_rn_bf16x2_f32(other, lo, hi)?;
            k.stmatrix_x4_b16(addr, [q, p, p, q], true)?;
            k.bar_sync()?;
            let a = k.ldmatrix_x4_b16([row, other, packed, base.reg()], addr, false)?;
            assert_eq!(
                k.stmatrix_x4_b16(addr, a, false).unwrap_err(),
                Error::Superseded {
                    definition: 2,
                    replacement: 9
                }
            );
            let c2 = k.mov_f32(z, 0)?;
            let c3 = k.mov_f32(w, 0)?;
            let d = k.mma_sync_bf16_m16n8k16([w, x, z, y], a, [a[3], a[1]], [lo, c2, hi, c3])?;
            for (i, result) in d.into_iter().enumerate() {
                k.hint(result).represents(op.math().y, [i as u32]);
            }
            assert_eq!(
                k.cvt_rn_bf16x2_f32(packed, d[2], hi).unwrap_err(),
                Error::Superseded {
                    definition: 3,
                    replacement: 12
                }
            );
            k.cvt_rn_bf16x2_f32(packed, d[3], d[0])?;
            Ok(())
        })
        .unwrap();
        let h = submission.hints();
        let results = h
            .observations
            .iter()
            .map(|o| (o.statement, o.result))
            .collect::<Vec<_>>();
        assert_eq!(results, [(12, f(3)), (12, f(0)), (12, f(2)), (12, f(1))]);
        use KernelInst::*;
        let body = [
            SmemBase {
                dst_r: r(0),
                region_id: 0,
            },
            ReadSpecial {
                dst_r: r(1),
                reg: SpecialReg::LaneId,
            },
            MadLoU32 {
                dst_r: r(1),
                a_r: r(1),
                b_u32: U32Operand::Imm { val: 16 },
                c_r: r(0),
            },
            MovF32 {
                dst_f: f(0),
                src_f32: F32Operand::Bits { bits: 0x3f800000 },
            },
            MovF32 {
                dst_f: f(1),
                src_f32: F32Operand::Bits { bits: 0x40000000 },
            },
            CvtRnBf16x2F32 {
                dst_r: r(2),
                hi_f: f(0),
                lo_f: f(1),
            },
            CvtRnBf16x2F32 {
                dst_r: r(3),
                hi_f: f(1),
                lo_f: f(0),
            },
            StMatrixX4B16 {
                addr_r: r(1),
                vals_r4: [3, 2, 2, 3].map(r),
                trans: true,
            },
            BarSync,
            LdMatrixX4B16 {
                dst_r4: [1, 3, 2, 0].map(r),
                addr_r: r(1),
                trans: false,
            },
            MovF32 {
                dst_f: f(2),
                src_f32: F32Operand::Bits { bits: 0 },
            },
            MovF32 {
                dst_f: f(3),
                src_f32: F32Operand::Bits { bits: 0 },
            },
            MmaSyncBf16M16N8K16 {
                d_f4: [3, 0, 2, 1].map(f),
                a_r4: [1, 3, 2, 0].map(r),
                b_r2: [0, 3].map(r),
                c_f4: [1, 2, 0, 3].map(f),
            },
            CvtRnBf16x2F32 {
                dst_r: r(2),
                hi_f: f(1),
                lo_f: f(3),
            },
        ]
        .into_iter()
        .enumerate()
        .map(|(i, inst)| KernelStmt::Inst {
            site_id: i as u32,
            inst,
        })
        .collect();
        assert_eq!(
            read_program(h.program).unwrap(),
            KernelProgram {
                reg_p_count: 0,
                reg_h_count: 0,
                reg_r_count: 4,
                reg_rd_count: 0,
                reg_f_count: 4,
                body,
            }
        );
        assert_eq!(
            read_launch(h.launch).unwrap(),
            CoreLaunch {
                entry_name: b"smem_0".to_vec(),
                target_arch: target,
                grid: [DimExpr::Const { val: 1 }; 3],
                block: [32, 1, 1],
                static_smem_bytes: 512,
                dynamic_smem_bytes: 0,
                max_smem_limit: 512,
                maxnreg: None,
                params: (0..2)
                    .map(|param_id| CoreParamDecl {
                        param_id,
                        name: format!("arg_{param_id}").into_bytes(),
                        kind: CoreParamKind::Ptr { buf_id: param_id }
                    })
                    .collect(),
                tensor_maps: vec![],
                shared_regions: vec![region(0, b"smem_0_", 512)],
            }
        );
    }
}

fn author(body: impl for<'k> FnOnce(&mut Kernel<'k>) -> Result<()>) -> Submission {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    build(&op, Launch::scalar("fragment", TargetArch::Sm90), |k, _| {
        body(k)
    })
    .unwrap()
}

#[test]
fn rejected_fragments_leave_all_destinations_and_sites_untouched() {
    let submission = author(|k| {
        let [x, y, z, w] = [k.r()?, k.r()?, k.r()?, k.r()?];
        let addr = k.mov_u32(x, 0)?;
        assert_eq!(
            k.ldmatrix_x4_b16([x, y, z, y], addr, false).unwrap_err(),
            Error::DuplicateDestination
        );
        let a = k.ldmatrix_x4_b16([x, y, z, w], addr, true)?;
        let [p, q, s, t] = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let c = k.mov_f32(p, 0)?;
        let b = [a[1], a[0]];
        assert_eq!(
            k.mma_sync_bf16_m16n8k16([p, q, s, p], a, b, [c; 4])
                .unwrap_err(),
            Error::DuplicateDestination
        );
        let dst = [p, q, s, t];
        let d = k.mma_sync_bf16_m16n8k16(dst, a, b, [c; 4])?;
        assert_eq!(
            k.mma_sync_bf16_m16n8k16(dst, a, b, [d[0], d[1], d[2], c])
                .unwrap_err(),
            Error::Superseded {
                definition: 2,
                replacement: 3
            }
        );
        let late = [a[0], a[1], a[2], addr];
        let stale = Error::Superseded {
            definition: 0,
            replacement: 1,
        };
        assert_eq!(
            k.mma_sync_bf16_m16n8k16(dst, late, b, d).unwrap_err(),
            stale
        );
        assert_eq!(
            k.mma_sync_bf16_m16n8k16(dst, a, [a[0], addr], d)
                .unwrap_err(),
            stale
        );
        assert_eq!(k.stmatrix_x4_b16(a[0], late, false).unwrap_err(), stale);
        k.mma_sync_bf16_m16n8k16(dst, a, b, d)?;
        Ok(())
    });
    let program = read_program(submission.frames().1).unwrap();
    assert!(matches!(
        program.body.as_slice(),
        [
            _,
            KernelStmt::Inst {
                inst: KernelInst::LdMatrixX4B16 { trans: true, .. },
                ..
            },
            _,
            _,
            KernelStmt::Inst {
                site_id: 4,
                inst: KernelInst::MmaSyncBf16M16N8K16 { .. }
            }
        ]
    ));
}

#[test]
fn shared_declarations_are_global_and_aligned_even_after_errors() {
    let submission = author(|k| {
        assert_eq!(k.shared_b8(0).unwrap_err(), Error::EmptySharedRegion);
        let first = k.shared_b8(17)?;
        let r = k.r()?;
        let base = k.smem_base(r, first)?;
        let pred = k.pred()?;
        let cond = k.setp_u32(pred, CmpOp::Eq, base, base)?;
        assert_eq!(
            k.if_else(cond, |k| k.shared_b8(4).map(drop), |_| Ok(()))
                .unwrap_err(),
            Error::NestedSharedDeclaration
        );
        let limit = k.r()?;
        let limit = k.mov_u32(limit, 1)?;
        assert_eq!(
            k.while_lt_u32(base, limit, 1, ([], []), |k, _, state| {
                k.shared_b8(4)?;
                Ok(state)
            })
            .unwrap_err(),
            Error::NestedSharedDeclaration
        );
        for n in [u32::MAX, 48 * 1024 - 31] {
            assert_eq!(k.shared_b8(n).unwrap_err(), Error::Capacity);
        }
        let second = k.shared_b8(48 * 1024 - 32)?;
        assert_eq!(k.shared_b8(1).unwrap_err(), Error::Capacity);
        k.smem_base(r, second)?;
        Ok(())
    });
    let l = read_launch(submission.frames().2).unwrap();
    assert_eq!(
        l.shared_regions,
        [
            region(0, b"smem_0", 17),
            region(1, b"smem_1", 48 * 1024 - 32)
        ]
    );
    assert_eq!(
        (l.static_smem_bytes, l.max_smem_limit),
        (48 * 1024, 48 * 1024)
    );
    assert_eq!(
        read_program(submission.frames().1).unwrap().body.last(),
        Some(&KernelStmt::Inst {
            site_id: 3,
            inst: KernelInst::SmemBase {
                dst_r: r(0),
                region_id: 1
            }
        })
    );
}

#[test]
fn invariant_last_destination_cannot_partially_overwrite_loop_carries() {
    author(|k| {
        let tile = k.shared_b8(512)?;
        let [i, n, x, w] = [k.r()?, k.r()?, k.r()?, k.r()?];
        let iv = k.mov_u32(i, 0)?;
        let limit = k.mov_u32(n, 1)?;
        let addr = k.smem_base(x, tile)?;
        let (a, d) = (k.f32()?, k.f32()?);
        let acc = k.mov_f32(a, 0)?;
        k.while_lt_u32(iv, limit, 1, ([addr], [acc]), |k, _, ([ptr], [head])| {
            let (y_local, z_local) = (k.r()?, k.r()?);
            assert_eq!(
                k.ldmatrix_x4_b16([x, y_local, z_local, w], ptr, false)
                    .unwrap_err(),
                Error::LoopInvariant
            );
            let (f, g) = (k.f32()?, k.f32()?);
            assert_eq!(
                k.mma_sync_bf16_m16n8k16([a, f, g, d], [ptr; 4], [ptr; 2], [head; 4])
                    .unwrap_err(),
                Error::LoopInvariant
            );
            Ok(([ptr], [head]))
        })?;
        Ok(())
    });
}

#[test]
fn arm_fragments_cannot_escape_or_leave_incoming_definitions_live() {
    author(|k| {
        let tile = k.shared_b8(512)?;
        let regs = [k.r()?, k.r()?, k.r()?, k.r()?];
        let addr = k.smem_base(regs[0], tile)?;
        let p = k.pred()?;
        let cond = k.setp_u32(p, CmpOp::Eq, addr, addr)?;
        let floats = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let c = k.mov_f32(floats[3], 0)?;
        let mut escaped = None;
        k.if_else(
            cond,
            |k| {
                let a = k.ldmatrix_x4_b16(regs, addr, false)?;
                let d = k.mma_sync_bf16_m16n8k16(floats, a, [a[1], a[2]], [c; 4])?;
                escaped = Some((a, d));
                Ok(())
            },
            |k| {
                let local = k.r()?;
                k.smem_base(local, tile)?;
                k.stmatrix_x4_b16(addr, [addr; 4], false)?;
                k.cvt_rn_bf16x2_f32(local, c, c)?;
                Ok(())
            },
        )?;
        let (a, d) = escaped.unwrap();
        assert_eq!(
            k.ldmatrix_x4_b16(regs, addr, true).unwrap_err(),
            Error::OutOfScope
        );
        assert_eq!(
            k.cvt_rn_bf16x2_f32(regs[0], c, c).unwrap_err(),
            Error::OutOfScope
        );
        let new_addr = k.smem_base(regs[0], tile)?;
        for v in a {
            assert_eq!(
                k.stmatrix_x4_b16(new_addr, [v; 4], false).unwrap_err(),
                Error::OutOfScope
            );
        }
        for v in d {
            assert_eq!(
                k.cvt_rn_bf16x2_f32(regs[1], v, v).unwrap_err(),
                Error::OutOfScope
            );
        }
        Ok(())
    });
}
