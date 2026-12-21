#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::cell::Cell;
use verikernel::{
    CmpOp, Def, Error, Kernel, Launch, Pred, Reg32, Reg64, RegF32, Result, SpecialReg, Submission,
    TargetArch, build,
};
use verikernel_format::{read_launch, read_program};
use verikernel_model::ir::{KernelInst, KernelStmt, U32Operand::Imm};
use verikernel_model::launch::DimExpr;
use verimath::{Contract, Real, Reference, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn copy_lane<'k>(
    k: &mut Kernel<'k>,
    x: Def<'k, Reg64>,
    y: Def<'k, Reg64>,
    i: Def<'k, Reg32>,
) -> Result<()> {
    let offset = k.rd()?;
    let offset = k.mul_wide_u32(offset, i, 4)?;
    let src = k.add_u64(x.reg(), x, offset)?;
    let dst = k.add_u64(y.reg(), y, offset)?;
    let f = k.f32()?;
    let value = k.ld_global_f32(f, src)?;
    k.st_global_f32(dst, value)
}

#[test]
fn tail_copy_guards_both_memory_operations() {
    use KernelInst::{
        AddU64, LdGlobalF32, LoadParamU64, MadLoU32, MulWideU32, ReadSpecial, SetpU32, StGlobalF32,
    };
    let t = Tensor::f32([17]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for target in [TargetArch::Sm90a, TargetArch::Sm120a] {
        let launch = Launch {
            entry: "tail_copy",
            target,
            grid: [2, 1, 1],
            block: [16, 1, 1],
        };
        let candidate = build(&op, launch, |k, op| {
            let (x, y) = (k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let (b, t) = (k.r()?, k.r()?);
            let b = k.read_special(b, SpecialReg::CtaIdX)?;
            let t = k.read_special(t, SpecialReg::TidX)?;
            let i = k.mad_lo_u32(t.reg(), b, 16, t)?;
            let p = k.pred()?;
            let active = k.setp_u32(p, CmpOp::Lt, i, 17)?;
            k.if_else(active, |k| copy_lane(k, x, y, i), |_| Ok(()))
        })
        .unwrap();
        let (_, p, l) = candidate.frames();
        let l = read_launch(l).unwrap();
        assert_eq!(l.target_arch, target);
        assert_eq!(l.grid, launch.grid.map(|val| DimExpr::Const { val }));
        assert_eq!(l.block, launch.block);
        let p = read_program(p).unwrap();
        assert_eq!(p.reg_p_count, 1);
        let (x, y, offset) = (Reg64 { id: 0 }, Reg64 { id: 1 }, Reg64 { id: 2 });
        let (b, t) = (Reg32 { id: 0 }, Reg32 { id: 1 });
        let cond = Pred { id: 0 };
        let f = RegF32 { id: 0 };
        let at = |site_id, inst| KernelStmt::Inst { site_id, inst };
        assert_eq!(
            p.body,
            vec![
                at(
                    0,
                    LoadParamU64 {
                        dst_rd: x,
                        param_id: 0
                    }
                ),
                at(
                    1,
                    LoadParamU64 {
                        dst_rd: y,
                        param_id: 1
                    }
                ),
                at(
                    2,
                    ReadSpecial {
                        dst_r: b,
                        reg: SpecialReg::CtaIdX
                    }
                ),
                at(
                    3,
                    ReadSpecial {
                        dst_r: t,
                        reg: SpecialReg::TidX
                    }
                ),
                at(
                    4,
                    MadLoU32 {
                        dst_r: t,
                        a_r: b,
                        b_u32: Imm { val: 16 },
                        c_r: t
                    }
                ),
                at(
                    5,
                    SetpU32 {
                        dst_p: cond,
                        op: CmpOp::Lt,
                        lhs_r: t,
                        rhs_u32: Imm { val: 17 }
                    }
                ),
                KernelStmt::If {
                    site_id: 6,
                    cond,
                    then_body: vec![
                        at(
                            7,
                            MulWideU32 {
                                dst_rd: offset,
                                lhs_r: t,
                                rhs_u32: Imm { val: 4 }
                            }
                        ),
                        at(
                            8,
                            AddU64 {
                                dst_rd: x,
                                lhs_rd: x,
                                rhs_rd: offset
                            }
                        ),
                        at(
                            9,
                            AddU64 {
                                dst_rd: y,
                                lhs_rd: y,
                                rhs_rd: offset
                            }
                        ),
                        at(
                            10,
                            LdGlobalF32 {
                                dst_f: f,
                                addr_rd: x
                            }
                        ),
                        at(
                            11,
                            StGlobalF32 {
                                addr_rd: y,
                                val_f: f
                            }
                        ),
                    ],
                    else_body: vec![]
                }
            ]
        );
    }
}

fn guarded(
    author: impl for<'k> FnOnce(
        &mut Kernel<'k>,
        Def<'k, Pred>,
        Def<'k, Reg32>,
        Reference<'k, Real, 1>,
    ) -> Result<()>,
) -> Result<Submission> {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    build(&op, Launch::scalar("guard", TargetArch::Sm90a), |k, op| {
        let r = k.r()?;
        let x = k.mov_u32(r, 1)?;
        let p = k.pred()?;
        let cond = k.setp_u32(p, CmpOp::Eq, x, x)?;
        author(k, cond, x, op.math().y)
    })
}

#[test]
fn butterfly_shuffle_preserves_sites_and_reads_before_writing() {
    let t = Tensor::f32([32]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let launch = Launch {
        entry: "shuffle",
        target: TargetArch::Sm90a,
        grid: [1; 3],
        block: [32, 1, 1],
    };
    let candidate = build(&op, launch, |k, op| {
        let f = k.f32()?;
        let g = k.f32()?;
        let input = k.mov_f32(f, 0)?;
        for offset in [32, u32::MAX] {
            assert_eq!(
                k.shfl_bfly_f32(f, input, offset).unwrap_err(),
                Error::InvalidShuffleOffset(offset)
            );
        }
        let same = k.shfl_bfly_f32(f, input, 0)?;
        assert_eq!(
            k.shfl_bfly_f32(f, input, 1).unwrap_err(),
            Error::Superseded {
                definition: 0,
                replacement: 1
            }
        );
        let reverse = k.shfl_bfly_f32(f, same, 31)?;
        let result = k.shfl_bfly_f32(g, reverse, 7)?;
        for value in [input, same, reverse, result] {
            k.hint(value).represents(op.math().y, [0]);
        }
        Ok(())
    })
    .unwrap();
    let h = candidate.hints();
    let body = read_program(h.program).unwrap().body;
    assert_eq!(body.len(), 4);
    let f = RegF32 { id: 0 };
    let g = RegF32 { id: 1 };
    let [input, same, reverse, result] = h.observations else {
        panic!("expected the input and three shuffle definitions");
    };
    assert_eq!((input.statement, input.result), (0, f));
    for (site_id, observation, dst_f, offset) in
        [(1, same, f, 0), (2, reverse, f, 31), (3, result, g, 7)]
    {
        assert_eq!(
            (observation.statement, observation.result),
            (site_id, dst_f)
        );
        assert_eq!(
            body[site_id as usize],
            KernelStmt::Inst {
                site_id,
                inst: KernelInst::ShflSyncBflyF32 {
                    dst_f,
                    src_f: f,
                    offset,
                    clamp: 31,
                    membermask: 0xffff_ffff,
                },
            }
        );
    }
}

#[test]
fn butterfly_shuffle_rejects_escaped_arm_definitions_and_destinations() {
    guarded(|k, p, _, _| {
        let f = k.f32()?;
        let input = k.mov_f32(f, 0)?;
        let mut escaped = None;
        k.if_else(
            p,
            |k| {
                let local = k.f32()?;
                escaped = Some(k.shfl_bfly_f32(local, input, 1)?);
                Ok(())
            },
            |_| Ok(()),
        )?;
        let escaped = escaped.unwrap();
        assert_eq!(
            k.shfl_bfly_f32(f, escaped, 1).unwrap_err(),
            Error::OutOfScope
        );
        assert_eq!(
            k.shfl_bfly_f32(escaped.reg(), input, 1).unwrap_err(),
            Error::OutOfScope
        );
        k.shfl_bfly_f32(f, input, 1)?;
        Ok(())
    })
    .unwrap();
}

#[test]
fn nested_arms_preserve_only_dominating_writes_and_top_level_ordinals() {
    let candidate = guarded(|k, p, x, y| {
        let f = k.f32()?;
        let before = k.mov_f32(f, 1)?;
        let local = Cell::new(None);
        let overwritten = Cell::new(None);
        k.if_else(
            p,
            |k| {
                let r = k.r()?;
                local.set(Some(k.mov_u32(r, x)?));
                k.if_else(
                    p,
                    |k| {
                        overwritten.set(Some(k.mov_f32(f, 2)?));
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                assert_eq!(k.mov_f32(f, before).unwrap_err(), Error::OutOfScope);
                Ok(())
            },
            |k| {
                let escaped = local.get().unwrap();
                assert_eq!(k.mov_u32(x.reg(), escaped).unwrap_err(), Error::OutOfScope);
                assert_eq!(k.mov_u32(escaped.reg(), x).unwrap_err(), Error::OutOfScope);
                assert_eq!(
                    k.mov_f32(f, overwritten.get().unwrap()).unwrap_err(),
                    Error::OutOfScope
                );
                k.mov_f32(f, before)?;
                Ok(())
            },
        )?;
        assert_eq!(
            k.mov_u32(local.get().unwrap().reg(), x).unwrap_err(),
            Error::OutOfScope
        );
        for stale in [before, overwritten.get().unwrap()] {
            assert_eq!(k.mov_f32(f, stale).unwrap_err(), Error::OutOfScope);
        }
        let after = k.mov_f32(f, 3)?;
        k.hint(before).represents(y, [0]);
        k.hint(after).represents(y, [0]);
        let fresh = k.setp_u32(p.reg(), CmpOp::Ne, x, 0)?;
        assert!(matches!(
            k.selp_f32(f, 0, after, p),
            Err(Error::Superseded { .. })
        ));
        assert!(matches!(
            k.selp_f32(f, after, before, fresh),
            Err(Error::Superseded { .. })
        ));
        assert!(matches!(
            k.selp_f32(f, before, after, fresh),
            Err(Error::Superseded { .. })
        ));
        assert!(matches!(
            k.if_else(p, |_| Ok(()), |_| Ok(())),
            Err(Error::Superseded { .. })
        ));
        k.if_else(fresh, |_| Ok(()), |_| Ok(()))
    })
    .unwrap();
    let h = candidate.hints();
    assert_eq!(
        h.observations
            .iter()
            .map(|o| o.statement)
            .collect::<Vec<_>>(),
        [2, 4]
    );
    let program = read_program(candidate.frames().1).unwrap();
    let KernelStmt::If {
        site_id: 3,
        then_body,
        else_body,
        ..
    } = &program.body[3]
    else {
        panic!()
    };
    assert!(matches!(
        then_body.as_slice(),
        [
            KernelStmt::Inst { site_id: 4, .. },
            KernelStmt::If { site_id: 5, .. }
        ]
    ));
    assert!(matches!(
        else_body.as_slice(),
        [KernelStmt::Inst { site_id: 7, .. }]
    ));
    assert!(matches!(
        program.body[4],
        KernelStmt::Inst { site_id: 8, .. }
    ));
}

#[test]
fn nested_results_never_become_top_level_hints() {
    for inside in [true, false] {
        let result = guarded(|k, p, _, y| {
            let f = k.f32()?;
            let mut escaped = None;
            k.if_else(
                p,
                |k| {
                    let value = k.mov_f32(f, 1)?;
                    escaped = Some(value);
                    if inside {
                        k.hint(value).represents(y, [0]);
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;
            k.mov_f32(f, 2)?;
            if !inside {
                k.hint(escaped.unwrap()).represents(y, [0]);
            }
            Ok(())
        });
        assert_eq!(result.err(), Some(Error::NestedObservation));
    }
}

#[test]
fn catching_a_guard_error_cannot_silently_erase_a_hinted_store() {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let candidate = |incoming_hint: bool, nested_hint: bool| {
        build(&op, Launch::scalar("write", TargetArch::Sm90a), |k, op| {
            let (src, dst) = (k.rd()?, k.rd()?);
            let src = k.ld_param_u64(src, op.ports().x)?;
            let dst = k.ld_param_u64(dst, op.ports().y)?;
            let f = k.f32()?;
            let input = k.ld_global_f32(f, src)?;
            let tid = k.r()?;
            let tid = k.read_special(tid, SpecialReg::TidX)?;
            let p = k.pred()?;
            let p = k.setp_u32(p, CmpOp::Eq, tid, 0)?;
            let attempt = k.if_else(
                p,
                |k| {
                    if incoming_hint {
                        k.hint(input).represents(op.math().y, [0]);
                    }
                    let value = k.mov_f32(f, input)?;
                    if nested_hint {
                        k.hint(value).represents(op.math().y, [0]);
                    }
                    k.st_global_f32(dst, value)
                },
                |_| Ok(()),
            );
            // An author can catch a construction error and continue.
            if attempt.is_err() {
                return Ok(());
            }
            assert_eq!(k.st_global_f32(dst, input), Err(Error::OutOfScope));
            Ok(())
        })
    };
    assert_eq!(candidate(false, true).err(), Some(Error::NestedObservation));
    let erased = candidate(false, false).unwrap();
    let hinted = candidate(true, false).unwrap();
    assert_eq!(hinted.frames(), erased.frames());
    assert_eq!(hinted.hints().observations[0].statement, 2);
    let program = read_program(erased.frames().1).unwrap();
    let KernelStmt::If { then_body, .. } = &program.body[5] else {
        panic!()
    };
    assert!(matches!(
        then_body.last(),
        Some(KernelStmt::Inst {
            inst: KernelInst::StGlobalF32 { .. },
            ..
        })
    ));
}

#[test]
fn successive_arm_locals_exhaust_only_the_physical_bank() {
    let candidate = guarded(|k, p, x, _| {
        let mut first = None;
        for _ in 1..4096 {
            k.if_else(
                p,
                |k| {
                    let local = k.r()?;
                    first.get_or_insert(k.mov_u32(local, x)?);
                    Ok(())
                },
                |_| Ok(()),
            )?;
        }
        assert_eq!(k.r().unwrap_err(), Error::Capacity);
        assert_eq!(
            k.mov_u32(x.reg(), first.unwrap()).unwrap_err(),
            Error::OutOfScope
        );
        k.mov_u32(x.reg(), x)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!(program.reg_r_count, 4096);
    assert!(matches!(
        program.body.last(),
        Some(KernelStmt::Inst { site_id: 8192, .. })
    ));
}

#[test]
fn failed_else_rolls_back_both_arms_without_revalidating_escaped_handles() {
    let candidate = guarded(|k, p, x, y| {
        let f = k.f32()?;
        let before = k.mov_f32(f, 0)?;
        let mut local = None;
        let mut changed = None;
        let failure = k.if_else(
            p,
            |k| {
                k.hint(before).represents(y, [0]);
                let r = k.r()?;
                local = Some(k.mov_u32(r, x)?);
                changed = Some(k.mov_f32(f, before)?);
                k.hint(changed.unwrap()).represents(y, [0]);
                Ok(())
            },
            |_| Err(Error::Capacity),
        );
        assert_eq!(failure, Err(Error::Capacity));
        k.if_else(
            p,
            |k| {
                let r = k.r()?;
                k.mov_u32(r, x)?;
                k.mov_f32(f, before)?;
                assert_eq!(k.mov_u32(r, local.unwrap()).unwrap_err(), Error::OutOfScope);
                assert_eq!(
                    k.mov_u32(local.unwrap().reg(), 1).unwrap_err(),
                    Error::OutOfScope
                );
                assert_eq!(
                    k.mov_f32(f, changed.unwrap()).unwrap_err(),
                    Error::OutOfScope
                );
                Ok(())
            },
            |_| Ok(()),
        )?;
        assert_eq!(k.mov_f32(f, before).unwrap_err(), Error::OutOfScope);
        Ok(())
    })
    .unwrap();
    assert!(candidate.hints().observations.is_empty());
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!(program.reg_r_count, 2);
    assert_eq!(program.body.len(), 4);
    assert!(matches!(program.body[3], KernelStmt::If { site_id: 3, .. }));
}

#[test]
fn caught_unwind_does_not_publish_the_arm_or_recycle_its_definitions() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let candidate = guarded(|k, p, x, _| {
        let mut escaped = None;
        let panic = catch_unwind(AssertUnwindSafe(|| {
            k.if_else(
                p,
                |k| {
                    escaped = Some(k.mov_u32(x.reg(), x)?);
                    panic!("aborted helper");
                },
                |_| Ok(()),
            )
        }));
        assert!(panic.is_err());
        k.if_else(
            p,
            |k| {
                let fresh = k.mov_u32(x.reg(), x)?;
                for (lhs, rhs) in [(fresh, escaped.unwrap()), (escaped.unwrap(), fresh)] {
                    assert_eq!(
                        k.setp_u32(p.reg(), CmpOp::Eq, lhs, rhs).unwrap_err(),
                        Error::OutOfScope
                    );
                }
                k.setp_u32(p.reg(), CmpOp::Eq, fresh, fresh)?;
                Ok(())
            },
            |_| Ok(()),
        )?;
        assert_eq!(k.if_else(p, |_| Ok(()), |_| Ok(())), Err(Error::OutOfScope));
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!(program.body.len(), 3);
    assert!(matches!(program.body[2], KernelStmt::If { site_id: 2, .. }));
}

#[test]
fn runaway_guard_recursion_returns_capacity() {
    fn recurse<'k>(k: &mut Kernel<'k>, p: Def<'k, Pred>) -> Result<()> {
        k.if_else(p, |k| recurse(k, p), |_| Ok(()))
    }
    assert_eq!(
        guarded(|k, p, _, _| recurse(k, p)).err(),
        Some(Error::Capacity)
    );
}

#[test]
fn stateful_branches_join_carries_and_enforce_ssa_invariants() {
    let sub = guarded(|k, p, x, _| {
        let f = k.f32()?;
        let f0 = k.mov_f32(f, 0x3f80_0000)?;
        let y_r = k.r()?;
        let y0 = k.mov_u32(y_r, 7)?;
        let ([x1], [f1]) = k.if_else_state(
            p,
            ([x], [f0]),
            |k, ([x], [f])| {
                let x = k.add_u32(x.reg(), x, 1)?;
                let f = k.add_rn_f32(f.reg(), f, 0x4000_0000)?;
                Ok(([x], [f]))
            },
            |k, ([x], [f])| {
                let x = k.add_u32(x.reg(), x, 2)?;
                Ok(([x], [f]))
            },
        )?;
        // Pre-branch definitions are superseded by the join site.
        assert!(matches!(
            k.mov_u32(x.reg(), x),
            Err(Error::Superseded { .. })
        ));
        assert!(matches!(k.mov_f32(f, f0), Err(Error::Superseded { .. })));

        // Single-arm stateful branch preserves untouched carries and updates written ones.
        let ([x2], [f2]) = k.if_then_state(p, ([x1], [f1]), |k, ([x], [f])| {
            let f = k.mul_rn_f32(f.reg(), f, 0x4000_0000)?;
            Ok(([x], [f]))
        })?;
        assert!(matches!(
            k.mov_u32(x1.reg(), x1),
            Err(Error::Superseded { .. })
        ));
        assert!(matches!(
            k.mov_f32(f1.reg(), f1),
            Err(Error::Superseded { .. })
        ));

        // Duplicate incoming carry rejected.
        assert_eq!(
            k.if_else_state(p, ([x2, x2], []), |_, s| Ok(s), |_, s| Ok(s))
                .unwrap_err(),
            Error::InvalidBranchState
        );

        // Returning wrong register from arm rejected with full rollback.
        assert_eq!(
            k.if_else_state(p, ([x2], []), |_, _| Ok(([y0], [])), |_, s| Ok(s))
                .unwrap_err(),
            Error::InvalidBranchState
        );
        // Rollback preserves x2 and f2 live.
        let x3 = k.add_u32(x2.reg(), x2, y0)?;

        // Nested rollback restores outer branch state even when inner branch did not write it.
        assert_eq!(
            k.if_else(
                p,
                |k| {
                    let ([_], [_]) = k.if_then_state(p, ([x3], [f2]), |_, s| Ok(s))?;
                    Err(Error::Capacity)
                },
                |_| Ok(()),
            ),
            Err(Error::Capacity)
        );
        let _ = k.add_u32(x3.reg(), x3, 1)?;
        let _ = k.add_rn_f32(f2.reg(), f2, 0x3f80_0000)?;
        Ok(())
    })
    .unwrap();
    let ptx = String::from_utf8(sub.ptx_bytes().unwrap()).unwrap();
    assert!(ptx.contains("add.rn.f32"));
    assert!(ptx.contains("mul.rn.f32"));
}
