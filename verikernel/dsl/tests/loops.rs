#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use verikernel::{
    CmpOp, Def, Error, Kernel, Launch, Pred, Reg32, RegF32, Result, SpecialReg, Submission,
    TargetArch, build,
};
use verikernel_format::{encode_ptx, freeze_program, read_launch, read_program};
use verikernel_model::ir::{KernelInst, KernelStmt, U32Operand};
use verimath::{Contract, Real, Reference, Tensor, Value, function};

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn word<'k>(k: &mut Kernel<'k>, n: u32) -> Result<Def<'k, Reg32>> {
    let r = k.r()?;
    k.mov_u32(r, n)
}

fn float<'k>(k: &mut Kernel<'k>, bits: u32) -> Result<Def<'k, RegF32>> {
    let f = k.f32()?;
    k.mov_f32(f, bits)
}

#[test]
fn guarded_tail_uses_the_loop_head_and_guards_both_memory_operations() {
    let t = Tensor::f32([17]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for target in [TargetArch::Sm90, TargetArch::Sm90a, TargetArch::Sm120a] {
        let launch = Launch {
            block: [16, 1, 1],
            ..Launch::scalar("loop_copy", target)
        };
        let candidate = build(&op, launch, |k, op| {
            let (x, y) = (k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let t = k.r()?;
            let lane = k.read_special(t, SpecialReg::TidX)?;
            let base = word(k, 0)?;
            let limit = word(k, 17)?;
            k.while_lt_u32(base, limit, 16, ([], []), |k, base, state| {
                let i = k.r()?;
                let i = k.add_u32(i, base, lane)?;
                let p = k.pred()?;
                let p = k.setp_u32(p, CmpOp::Lt, i, limit)?;
                k.if_else(
                    p,
                    |k| {
                        let (offset, src, dst) = (k.rd()?, k.rd()?, k.rd()?);
                        let offset = k.mul_wide_u32(offset, i, 4)?;
                        let src = k.add_u64(src, x, offset)?;
                        let dst = k.add_u64(dst, y, offset)?;
                        let f = k.f32()?;
                        let value = k.ld_global_f32(f, src)?;
                        k.st_global_f32(dst, value)
                    },
                    |_| Ok(()),
                )?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();
        let (_, p, l) = candidate.frames();
        let program = read_program(p).unwrap();
        assert_eq!(freeze_program(&program).unwrap(), p);
        assert_eq!(program.reg_p_count, 2);
        let KernelStmt::WhileLtU32 {
            site_id: 5,
            iv: Reg32 { id: 1 },
            limit: Reg32 { id: 2 },
            step: 16,
            cond_pred: Pred { id: 0 },
            loop_state_u32,
            loop_state_f32,
            body,
        } = &program.body[5]
        else {
            panic!("missing counted loop")
        };
        assert!(loop_state_u32.is_empty() && loop_state_f32.is_empty());
        let [
            KernelStmt::Inst {
                site_id: 6,
                inst:
                    KernelInst::AddU32 {
                        dst_r,
                        lhs_r,
                        rhs_u32,
                    },
            },
            KernelStmt::Inst {
                site_id: 7,
                inst:
                    KernelInst::SetpU32 {
                        dst_p,
                        op: CmpOp::Lt,
                        lhs_r: index,
                        rhs_u32: bound,
                    },
            },
            KernelStmt::If {
                site_id: 8,
                cond,
                then_body,
                else_body,
            },
        ] = body.as_slice()
        else {
            panic!("missing guarded index")
        };
        assert_eq!(lhs_r.id, 1);
        assert_eq!(
            *rhs_u32,
            U32Operand::Reg {
                reg: Reg32 { id: 0 }
            }
        );
        assert_eq!(dst_r, index);
        assert_eq!(
            *bound,
            U32Operand::Reg {
                reg: Reg32 { id: 2 }
            }
        );
        assert_eq!(dst_p, cond);
        assert_eq!(cond.id, 1);
        assert!(else_body.is_empty());
        assert!(matches!(
            then_body.as_slice(),
            [KernelStmt::Inst { inst: KernelInst::MulWideU32 { lhs_r, .. }, .. }, _, _, KernelStmt::Inst { inst: KernelInst::LdGlobalF32 { dst_f, .. }, .. }, KernelStmt::Inst { site_id: 13, inst: KernelInst::StGlobalF32 { val_f, .. } }] if lhs_r == index && dst_f == val_f
        ));
        let text =
            String::from_utf8(encode_ptx(&read_launch(l).unwrap(), &program).unwrap()).unwrap();
        assert!(text.contains("setp.lt.u32 %p0, %r1, %r2;"));
        assert_eq!(text.matches("add.u32 %r1, %r1, 16;").count(), 1);
    }
}

#[function(outputs(y))]
fn update(x: Value<Real, 1>) -> Value<Real, 1> {
    let square = x * x;
    square + (square + x)
}

fn accumulate(suggest: bool) -> Result<Submission> {
    let t = Tensor::f32([1]);
    let op = update::freeze(update::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    build(
        &op,
        Launch::scalar("accumulate", TargetArch::Sm90a),
        |k, op| {
            let (x, y) = (k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let f = k.f32()?;
            let x = k.ld_global_f32(f, x)?;
            let sum = k.f32()?;
            let mut sum = k.mov_f32(sum, x)?;
            let mut i = word(k, 0)?;
            let limit = word(k, 2)?;
            // The second loop starts at the first loop's exit and takes zero trips.
            for _ in 0..2 {
                let (end, ([], [result])) =
                    k.while_lt_u32(i, limit, 1, ([], [sum]), |k, _, ([], [acc])| {
                        let next = k.fma_rn_f32(acc.reg(), x, x, acc)?;
                        Ok(([], [next]))
                    })?;
                assert!(matches!(
                    k.st_global_f32(y, sum),
                    Err(Error::Superseded { .. })
                ));
                if suggest {
                    k.hint(result).represents(op.math().y, [0]);
                }
                i = end;
                sum = result;
            }
            k.st_global_f32(y, sum)?;
            let final_copy = k.mov_f32(sum.reg(), sum)?;
            if suggest {
                k.hint(final_copy).represents(op.math().y, [0]);
            }
            Ok(())
        },
    )
}

#[test]
fn initialized_and_zero_trip_fma_feed_the_same_physical_store_without_copies() {
    let hinted = accumulate(true).unwrap();
    let erased = accumulate(false).unwrap();
    assert_eq!(hinted.frames(), erased.frames());
    let [first, second, copy] = hinted.hints().observations else {
        panic!("expected both carry exits and the final move");
    };
    assert_eq!(
        (first.statement, second.statement, copy.statement),
        (6, 7, 9)
    );
    assert_eq!(first.result, second.result);
    assert_eq!(second.result, copy.result);
    let (_, p, l) = hinted.frames();
    let launch = read_launch(l).unwrap();
    let mut program = read_program(p).unwrap();
    assert_eq!(freeze_program(&program).unwrap(), p);
    let [
        KernelStmt::Inst {
            inst: KernelInst::LdGlobalF32 { dst_f: input, .. },
            ..
        },
        KernelStmt::Inst {
            inst: KernelInst::MovF32 { dst_f: sum, .. },
            ..
        },
        _,
        _,
        first,
        second,
        KernelStmt::Inst {
            site_id: 10,
            inst: KernelInst::StGlobalF32 { val_f, .. },
        },
        _,
    ] = &program.body[2..]
    else {
        panic!("missing initialization or post-loop store")
    };
    assert_eq!(sum, val_f);
    for (stmt, site, pred) in [(first, 6, 0), (second, 8, 1)] {
        let KernelStmt::WhileLtU32 {
            site_id,
            iv: Reg32 { id: 0 },
            limit: Reg32 { id: 1 },
            step: 1,
            cond_pred,
            loop_state_u32,
            loop_state_f32,
            body,
        } = stmt
        else {
            panic!("expected counted loop")
        };
        assert_eq!((*site_id, cond_pred.id), (site, pred));
        assert!(loop_state_u32.is_empty());
        assert_eq!(loop_state_f32.as_slice(), &[*sum]);
        assert!(
            matches!(body.as_slice(), [KernelStmt::Inst { site_id, inst: KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } }] if *site_id == site + 1 && dst_f == sum && c_f == sum && a_f == input && b_f == input)
        );
    }
    let bytes = encode_ptx(&launch, &program).unwrap();
    // Metadata is part of the program identity, not an executable copy or
    // evidence of initialization. A changed frame cannot reuse these hints.
    let KernelStmt::WhileLtU32 { loop_state_f32, .. } = &mut program.body[6] else {
        unreachable!()
    };
    loop_state_f32[0].id = program.reg_f_count;
    let mutated = freeze_program(&program).unwrap();
    assert_ne!(mutated, hinted.hints().program);
    assert_eq!(read_program(&mutated).unwrap(), program);
    assert_eq!(encode_ptx(&launch, &program).unwrap(), bytes);
}

fn author(
    f: impl for<'k> FnOnce(
        &mut Kernel<'k>,
        Def<'k, Reg32>,
        Def<'k, Reg32>,
        Def<'k, RegF32>,
        Reference<'k, Real, 1>,
    ) -> Result<()>,
) -> Result<Submission> {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    build(&op, Launch::scalar("loops", TargetArch::Sm90), |k, op| {
        let i = word(k, 0)?;
        let n = word(k, 1)?;
        let acc = float(k, 0)?;
        f(k, i, n, acc, op.math().y)
    })
}

#[test]
fn multiple_carries_preserve_declared_order_and_reject_swaps_or_partial_writes() {
    let candidate = author(|k, i, n, a, out| {
        let b = float(k, 1)?;
        let x = word(k, 2)?;
        let y = word(k, 3)?;
        let p = k.pred()?;
        let p = k.setp_u32(p, CmpOp::Eq, i, 0)?;
        let state = ([y, x], [b, a]);
        for swap_words in [true, false] {
            let result = k.while_lt_u32(i, n, 1, state, |_, _, (mut words, mut floats)| {
                if swap_words {
                    words.swap(0, 1);
                } else {
                    floats.swap(0, 1);
                }
                Ok((words, floats))
            });
            assert_eq!(result.unwrap_err(), Error::InvalidLoopState);
        }
        let partial = k.while_lt_u32(i, n, 1, ([], [a]), |k, _, ([], [head])| {
            let mut next = head;
            k.if_else(
                p,
                |k| {
                    next = k.mov_f32(a.reg(), head)?;
                    Ok(())
                },
                |_| Ok(()),
            )?;
            Ok(([], [next]))
        });
        assert_eq!(partial.unwrap_err(), Error::OutOfScope);
        let (_, ([y, x], [b, a])) = k.while_lt_u32(i, n, 1, state, |k, iv, ([y, x], [b, a])| {
            let y = k.add_u32(y.reg(), y, iv)?;
            let x = k.add_u32(x.reg(), x, y)?;
            let b = k.add_rn_f32(b.reg(), b, a)?;
            let a = k.add_rn_f32(a.reg(), b, a)?;
            Ok(([y, x], [b, a]))
        })?;
        k.hint(b).represents(out, [0]);
        k.hint(a).represents(out, [0]);
        k.add_u32(x.reg(), x, y)?;
        k.add_rn_f32(a.reg(), a, b)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    let KernelStmt::WhileLtU32 {
        loop_state_u32,
        loop_state_f32,
        ..
    } = &program.body[7]
    else {
        panic!()
    };
    assert_eq!(loop_state_u32, &[Reg32 { id: 3 }, Reg32 { id: 2 }]);
    assert_eq!(loop_state_f32, &[RegF32 { id: 1 }, RegF32 { id: 0 }]);
    let rows = candidate.hints().observations;
    assert_eq!(rows.len(), loop_state_f32.len());
    for (row, dest) in rows.iter().zip(loop_state_f32) {
        assert_eq!((row.statement, row.result), (7, *dest));
    }
}

#[test]
fn invalid_entry_or_backedge_never_publishes_a_loop() {
    let candidate = author(|k, i, n, a, _| {
        let stale = word(k, 4)?;
        let x = k.mov_u32(stale.reg(), 5)?;
        let stale_f = float(k, 1)?;
        k.mov_f32(stale_f.reg(), 2)?;
        let empty = ([], []);
        assert_eq!(
            k.while_lt_u32(i, n, 0, empty, |_, _, s| Ok(s)).unwrap_err(),
            Error::ZeroStep
        );
        for (iv, limit) in [(i, i), (stale, n), (i, stale)] {
            assert!(
                k.while_lt_u32(iv, limit, 1, empty, |_, _, _| panic!())
                    .is_err()
            );
        }
        for carry in [i, n, stale] {
            assert!(
                k.while_lt_u32(i, n, 1, ([carry], []), |_, _, _| panic!())
                    .is_err()
            );
        }
        assert!(
            k.while_lt_u32(i, n, 1, ([x, x], [a]), |_, _, _| panic!())
                .is_err()
        );
        assert!(
            k.while_lt_u32(i, n, 1, ([], [a, a]), |_, _, _| panic!())
                .is_err()
        );
        assert!(
            k.while_lt_u32(i, n, 1, ([], [stale_f]), |_, _, _| panic!())
                .is_err()
        );
        let local = k.while_lt_u32(i, n, 1, ([], [a]), |k, _, _| Ok(([], [float(k, 1)?])));
        assert_eq!(local.unwrap_err(), Error::InvalidLoopState);
        let stale = k.while_lt_u32(i, n, 1, ([], [a]), |k, _, state| {
            k.mov_f32(a.reg(), 2)?;
            Ok(state)
        });
        assert!(matches!(stale, Err(Error::Superseded { .. })));
        k.add_u32(x.reg(), i, n)?;
        k.mov_f32(a.reg(), a)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!((program.reg_p_count, program.reg_f_count), (0, 2));
    assert!(matches!(
        program.body[8],
        KernelStmt::Inst { site_id: 8, .. }
    ));
}

#[test]
fn nested_loops_and_branches_cannot_mutate_an_invariant_in_any_bank() {
    let candidate = author(|k, i, n, a, _| {
        let x = word(k, 3)?;
        let p = k.pred()?;
        let p = k.setp_u32(p, CmpOp::Eq, i, 0)?;
        let addr = k.rd()?;
        let addr = k.mul_wide_u32(addr, x, 4)?;
        let (end, _) = k.while_lt_u32(i, n, 1, ([], []), |k, iv, state| {
            k.if_else(
                p,
                |k| {
                    for r in [iv, n, x] {
                        assert_eq!(k.mov_u32(r.reg(), 0).unwrap_err(), Error::LoopInvariant);
                    }
                    assert_eq!(k.mov_f32(a.reg(), 1).unwrap_err(), Error::LoopInvariant);
                    assert_eq!(
                        k.add_u64_imm(addr.reg(), addr, 4).unwrap_err(),
                        Error::LoopInvariant
                    );
                    assert_eq!(
                        k.setp_u32(p.reg(), CmpOp::Eq, iv, n).unwrap_err(),
                        Error::LoopInvariant
                    );
                    Ok(())
                },
                |_| Ok(()),
            )?;
            let j = word(k, 0)?;
            for inner in [iv, x] {
                assert_eq!(
                    k.while_lt_u32(inner, n, 1, state, |_, _, s| Ok(s))
                        .unwrap_err(),
                    Error::LoopInvariant
                );
            }
            for carry in [iv, n] {
                assert_eq!(
                    k.while_lt_u32(j, x, 1, ([carry], []), |_, _, s| Ok(s))
                        .unwrap_err(),
                    Error::LoopInvariant
                );
            }
            assert_eq!(
                k.while_lt_u32(j, n, 1, ([], [a]), |_, _, s| Ok(s))
                    .unwrap_err(),
                Error::LoopInvariant
            );
            Ok(state)
        })?;
        k.add_u32(x.reg(), end, n)?;
        k.add_u64_imm(addr.reg(), addr, 4)?;
        k.mov_f32(a.reg(), a)?;
        k.if_else(p, |_| Ok(()), |_| Ok(()))
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!(program.reg_p_count, 2);
}

#[test]
fn rolled_back_nested_exits_and_locals_never_revive_when_ids_are_reused() {
    let candidate = author(|k, i, n, a, y| {
        let mut escaped = None;
        for unwind in [false, true] {
            let result = catch_unwind(AssertUnwindSafe(|| {
                k.while_lt_u32(i, n, 1, ([], [a]), |k, _, ([], [head])| {
                    let j = word(k, 0)?;
                    let (end, ([], [out])) =
                        k.while_lt_u32(j, n, 1, ([], [head]), |k, _, ([], [sum])| {
                            Ok(([], [k.add_rn_f32(sum.reg(), sum, 1)?]))
                        })?;
                    escaped = Some((end, out));
                    k.hint(a).represents(y, [0]);
                    k.hint(out).represents(y, [0]);
                    if unwind {
                        panic!("aborted loop helper")
                    }
                    Err(Error::Capacity)
                })
            }));
            if unwind {
                assert!(result.is_err());
            } else {
                assert_eq!(result.unwrap().unwrap_err(), Error::Capacity);
            }
        }
        let (stale_j, stale_sum) = escaped.unwrap();
        let mut locals = None;
        let (end, ([], [sum])) = k.while_lt_u32(i, n, 1, ([], [a]), |k, iv, ([], [head])| {
            assert_eq!(k.mov_f32(a.reg(), a).unwrap_err(), Error::OutOfScope);
            let j = word(k, 0)?;
            assert_eq!(k.add_u32(j.reg(), i, 1).unwrap_err(), Error::OutOfScope);
            let (j, ([], [out])) = k.while_lt_u32(j, n, 1, ([], [head]), |k, _, ([], [sum])| {
                Ok(([], [k.add_rn_f32(sum.reg(), sum, 1)?]))
            })?;
            assert_eq!(k.mov_u32(j.reg(), stale_j).unwrap_err(), Error::OutOfScope);
            assert_eq!(k.mov_u32(stale_j.reg(), j).unwrap_err(), Error::OutOfScope);
            assert_eq!(
                k.mov_f32(a.reg(), stale_sum).unwrap_err(),
                Error::OutOfScope
            );
            let next = k.mov_f32(out.reg(), out)?;
            locals = Some((iv, j, head, next));
            Ok(([], [next]))
        })?;
        let (iv, j, head, next) = locals.unwrap();
        assert_eq!(k.mov_u32(j.reg(), end).unwrap_err(), Error::OutOfScope);
        assert_eq!(k.mov_u32(end.reg(), iv).unwrap_err(), Error::OutOfScope);
        for stale in [head, next] {
            assert_eq!(k.mov_f32(a.reg(), stale).unwrap_err(), Error::OutOfScope);
        }
        k.mov_f32(a.reg(), sum)?;
        Ok(())
    })
    .unwrap();
    assert!(candidate.hints().observations.is_empty());
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!((program.reg_p_count, program.reg_r_count), (2, 3));
    assert!(matches!(
        program.body[4],
        KernelStmt::Inst { site_id: 8, .. }
    ));
}

#[test]
fn a_caught_inner_error_restores_outer_carries_and_does_not_prove_progress() {
    let candidate = author(|k, i, n, a, y| {
        // This even-valued sequence wraps and never reaches MAX. Authoring
        // preserves the requested increment; it does not verify termination.
        let start = k.mov_u32(i.reg(), u32::MAX - 1)?;
        let limit = k.mov_u32(n.reg(), u32::MAX)?;
        let (_, ([], [sum])) =
            k.while_lt_u32(start, limit, 2, ([], [a]), |k, iv, ([], [head])| {
                let j = word(k, 0)?;
                let inner = k.while_lt_u32(j, iv, 1, ([], [head]), |k, _, ([], [sum])| {
                    let next = k.add_rn_f32(sum.reg(), sum, 1)?;
                    k.hint(next).represents(y, [0]);
                    Err(Error::Capacity)
                });
                assert_eq!(inner.unwrap_err(), Error::Capacity);
                k.add_u32(j.reg(), j, iv)?;
                Ok(([], [k.mov_f32(head.reg(), head)?]))
            })?;
        k.mov_f32(a.reg(), sum)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert_eq!(program.reg_p_count, 1);
    assert!(matches!(
        &program.body[5],
        KernelStmt::WhileLtU32 { step: 2, body, .. }
            if matches!(body.as_slice(), [_, KernelStmt::Inst { site_id: 7, inst: KernelInst::AddU32 { .. } }, _])
    ));
}

#[test]
fn a_loop_in_one_arm_cannot_publish_a_definition_at_the_join() {
    let candidate = author(|k, i, n, a, _| {
        let p = k.pred()?;
        let p = k.setp_u32(p, CmpOp::Eq, n, 0)?;
        let mut exit = None;
        k.if_else(
            p,
            |k| {
                exit = Some(k.while_lt_u32(i, n, 1, ([], [a]), |_, _, s| Ok(s))?);
                Ok(())
            },
            |k| {
                let local = k.f32()?;
                k.mov_f32(local, a)?;
                Ok(())
            },
        )?;
        let (end, ([], [sum])) = exit.unwrap();
        for stale in [end, i] {
            assert_eq!(k.mov_u32(i.reg(), stale).unwrap_err(), Error::OutOfScope);
        }
        for stale in [sum, a] {
            assert_eq!(k.mov_f32(a.reg(), stale).unwrap_err(), Error::OutOfScope);
        }
        k.mov_f32(a.reg(), 0)?;
        Ok(())
    })
    .unwrap();
    let program = read_program(candidate.frames().1).unwrap();
    assert!(matches!(program.body[4], KernelStmt::If { .. }));
}

#[test]
fn caught_failures_cannot_turn_loop_observations_into_a_program_switch() {
    let candidate = |hint| {
        author(|k, i, n, a, y| {
            let attempt = k.while_lt_u32(i, n, 1, ([], [a]), |k, _, ([], [head])| {
                if hint == 1 {
                    k.hint(a).represents(y, [0]);
                }
                if hint == 2 {
                    k.hint(head).represents(y, [0]);
                }
                let next = k.add_rn_f32(head.reg(), head, 1)?;
                if hint == 3 {
                    k.hint(next).represents(y, [0]);
                }
                Ok(([], [next]))
            });
            if let Ok((_, ([], [sum]))) = attempt {
                if hint == 4 {
                    k.hint(sum).represents(y, [0]);
                }
                k.mov_f32(sum.reg(), sum)?;
            }
            Ok(())
        })
    };
    let plain = candidate(0).unwrap();
    let hinted = candidate(1).unwrap();
    assert_eq!(plain.frames(), hinted.frames());
    assert_eq!(hinted.hints().observations[0].statement, 2);
    let exited = candidate(4).unwrap();
    assert_eq!(plain.frames(), exited.frames());
    assert_eq!(exited.hints().observations[0].statement, 3);
    for hint in [2, 3] {
        assert_eq!(candidate(hint).err(), Some(Error::NestedObservation));
    }
}

#[test]
fn multi_slot_mbarrier_ring_producer_consumer_loop_carries_and_controls() {
    use verikernel::MbarrierRing;

    for stages in [2u32, 3, 4] {
        let candidate = author(|k, i, n, acc, y| {
            // Negative controls: stages < 2 is rejected without mutating shared regions.
            assert_eq!(
                MbarrierRing::declare(k, 0).err(),
                Some(Error::InvalidRingStages(0))
            );
            assert_eq!(
                MbarrierRing::declare(k, 1).err(),
                Some(Error::InvalidRingStages(1))
            );

            let ring = MbarrierRing::declare(k, stages)?;
            assert_eq!(ring.stages(), stages);
            let p = k.pred()?;
            let leader = k.setp_u32(p, CmpOp::Eq, i, 0)?;
            assert_eq!(ring.init(k, 0, 128), Err(Error::InvalidArrivalCount(0)));
            assert_eq!(
                ring.init(k, 1, 1 << 20),
                Err(Error::InvalidArrivalCount(1 << 20))
            );
            k.if_then(leader, |k| ring.init(k, 1, 128))?;
            k.bar_sync()?;

            // Zero step, aliased iv/limit, and aliased advance_slot fail cleanly.
            assert_eq!(
                ring.advance_slot(k, i, i).err(),
                Some(Error::DuplicateDestination)
            );
            assert_eq!(
                ring.producer_loop(k, i, n, 0, [], |_, _, _, _, f| Ok(f))
                    .err(),
                Some(Error::ZeroStep)
            );
            assert_eq!(
                ring.consumer_loop(k, i, i, 1, [acc], |_, _, _, _, f| Ok(f))
                    .err(),
                Some(Error::InvalidLoopState)
            );

            // Consumer loop carries F32 accumulator across wraparound slots and signals empty.
            let (exit_iv, [out_acc]) =
                ring.consumer_loop(k, i, n, 1, [acc], |k, _, _, empty_mb, [sum]| {
                    let next = k.add_rn_f32(sum.reg(), sum, 0x3f80_0000)?;
                    k.mbarrier_arrive(empty_mb)?;
                    Ok([next])
                })?;
            k.hint(out_acc).represents(y, [0]);

            // Producer loop with empty F32 carries starts from a fresh iv.
            let iv2 = k.mov_u32(exit_iv.reg(), 0)?;
            ring.producer_loop(k, iv2, n, 1, [], |k, _, _, full_mb, []| {
                k.mbarrier_arrive_expect_tx(full_mb, 512)?;
                Ok([])
            })?;
            Ok(())
        })
        .unwrap();

        let (_, p, l) = candidate.frames();
        let launch = read_launch(l).unwrap();
        let program = read_program(p).unwrap();
        assert_eq!(launch.shared_regions.len(), 2);
        assert_eq!(launch.shared_regions[0].count, stages * 8);
        assert_eq!(launch.shared_regions[1].count, stages * 8);
        let text = String::from_utf8(encode_ptx(&launch, &program).unwrap()).unwrap();
        assert!(text.contains("setp.eq.u32"));
        assert!(text.contains(&format!(", {stages};")), "{text}");
        assert!(text.contains("xor.b32"), "{text}");
        assert!(text.contains("selp.u32"), "{text}");
        assert!(
            text.contains("mbarrier.try_wait.parity.shared::cta.b64"),
            "{text}"
        );
        assert!(text.contains("mbarrier.arrive.shared::cta.b64"), "{text}");
        assert!(
            text.contains("mbarrier.arrive.expect_tx.shared::cta.b64"),
            "{text}"
        );
    }
}

#[test]
fn scoped_three_primitive_hints_work_across_loops_and_warpgroup_specialize_and_erase_identically() {
    use verikernel::{HintScope, Projection, SpecialReg, TargetSlice};
    use verikernel_format::read_hints;

    let build_one = |emit_hints: bool| {
        author(|k, i, n, acc, y| {
            let tid_r = k.r()?;
            let tid = k.read_special(tid_r, SpecialReg::TidX)?;
            let mut wg_prod_site = None;
            let mut wg_cons_site = None;
            k.warpgroup_specialize(
                tid,
                |k| {
                    let r = k.r()?;
                    let _ = k.mov_u32(r, 1)?;
                    if emit_hints {
                        wg_prod_site = Some(k.hint_site()?);
                    }
                    Ok(())
                },
                |k, wg| {
                    let r = k.r()?;
                    let _ = k.add_u32(r, wg, 1)?;
                    if emit_hints {
                        wg_cons_site = Some(k.hint_site()?);
                    }
                    Ok(())
                },
            )?;
            if emit_hints && let (Some(c), Some(p)) = (wg_cons_site, wg_prod_site) {
                k.hint_reads_from(c, p, 1, 0);
            }

            let (_, ([], [out_acc])) =
                k.while_lt_u32(i, n, 1, ([], [acc]), |k, iv, ([], [h])| {
                    if emit_hints {
                        k.hint(h).represents_prefix(y, iv);
                        k.hint_track(|t| {
                            let reg = t.reg(h, Projection::Decoded);
                            let spec = t.spec_value(y);
                            let zero = t.dyadic(0, 0);
                            let rhs = t.add(spec, zero);
                            t.sub(reg, rhs)
                        })?;
                    }
                    let prod_f = k.f32()?;
                    let prod_val = k.mov_f32(prod_f, 0x3f80_0000)?;
                    let prod_site = k.hint_site()?;
                    let next = k.add_rn_f32(h.reg(), h, prod_val)?;
                    let cons_site = k.hint_site()?;
                    if emit_hints {
                        k.hint(next).represents_symbolic(y);
                        k.hint_reads_from(cons_site, prod_site, 1, -1);
                    }
                    Ok(([], [next]))
                })?;
            let loop_site = k.hint_site()?;
            if emit_hints {
                k.hint(out_acc).represents(y, [0]);
                k.hint(out_acc).represents_point(y, 0);
                k.hint_track_at(loop_site, |t| {
                    let reg = t.reg(out_acc, Projection::Ideal);
                    let zero = t.dyadic(0, 0);
                    t.ge(reg, zero)
                })?;
            }
            let _ = k.mov_f32(out_acc.reg(), out_acc)?;
            Ok(())
        })
        .unwrap()
    };

    let plain = build_one(false);
    let hinted = build_one(true);
    // Strict hint erasability: identical (S, P, L) frames and identical PTX bytes.
    assert_eq!(plain.frames(), hinted.frames());
    assert_eq!(plain.ptx_bytes().unwrap(), hinted.ptx_bytes().unwrap());

    let h = hinted.hints();
    assert_eq!(h.observations.len(), 1);
    assert_eq!(h.scoped.len(), 3);
    assert_eq!(h.reads_from.len(), 2);
    assert!(matches!(h.scoped[0].scope, HintScope::LoopHeader { .. }));
    assert!(matches!(
        h.scoped[0].slice,
        TargetSlice::RecurrencePrefix { .. }
    ));
    assert!(matches!(h.scoped[1].scope, HintScope::LoopBody { .. }));
    assert_eq!(h.scoped[1].slice, TargetSlice::SymbolicCoord);
    assert_eq!(h.scoped[2].scope, HintScope::TopLevel);
    assert_eq!(h.scoped[2].slice, TargetSlice::Point { index: 0 });
    assert_eq!(h.reads_from[0].generation_stride, 1);
    assert_eq!(h.reads_from[0].generation_offset, 0);
    assert_eq!(h.reads_from[1].generation_stride, 1);
    assert_eq!(h.reads_from[1].generation_offset, -1);

    hinted.with_hints(|full| {
        assert_eq!(full.tracks.len(), 2);
        assert_eq!(full.tracks[0].bindings.len(), 2);
        assert_eq!(full.tracks[1].bindings.len(), 1);
    });

    // Canonical wire round-trip via Submission::hints_bytes -> read_hints.
    let wire = hinted.hints_bytes().unwrap();
    let decoded = read_hints(&wire).unwrap();
    assert_eq!(decoded, hinted.owned_hints());
    assert_eq!(decoded.tracks.len(), 2);
}
