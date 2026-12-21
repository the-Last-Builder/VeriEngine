#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    CmpOp, Constant, Def, Error, Kernel, Launch, Reg32, Reg64, RegF32, Result, Source, SpecialReg,
    Submission, TargetArch, build,
};
use verikernel_format::{encode_ptx, read_launch, read_program, read_spec};
use verikernel_model::ir::{KernelInst, KernelStmt, Reg16};
use verikernel_model::launch::CoreParamKind;
use verimath::{Contract, CoreDy, Port, Real, Tensor, Value, function};

#[function(outputs(y, next = state))]
fn pair(x: Value<Real, 1>, state: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    (state, x + CoreDy { m: 1, e: -24 })
}

fn pointer<'k, A>(k: &mut Kernel<'k>, port: Port<'k, A, Real, 1>) -> Result<Def<'k, Reg64>> {
    let dst = k.rd()?;
    k.ld_param_u64(dst, port)
}

fn produce(target: TargetArch, suggest: bool) -> Result<Submission> {
    let v = Tensor::f32([1]);
    let op = pair::freeze(
        pair::Tensors {
            x: v,
            state: v,
            y: v,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    build(&op, Launch::scalar("arg_1", target), |k, op| {
        let ports = op.ports();
        let state = pointer(k, ports.state)?;
        let input = pointer(k, ports.x)?;
        let output = pointer(k, ports.y)?;
        let reg = k.f32()?;
        let old = k.ld_global_f32(reg, state)?;
        k.st_global_f32(output, old)?;
        let x = k.ld_global_f32(reg, input)?;
        let scale = k.f32()?;
        let bias = k.f32()?;
        let one = k.mov_f32(scale, 0x3f80_0000)?;
        let eps = k.mov_f32(bias, 0x3380_0000)?;
        let next = k.fma_rn_f32(x.reg(), x, one, eps)?;
        if suggest {
            k.hint(old).represents(op.math().y, [0]);
            k.hint(next).represents(op.math().next, [0]);
        }
        k.st_global_f32(state, next)
    })
}

fn ptx(submission: &Submission) -> Vec<u8> {
    let (_, p, l) = submission.frames();
    encode_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap()
}

#[test]
fn erasing_suggestions_preserves_the_abi_program_and_emitted_bytes() {
    for target in [TargetArch::Sm90, TargetArch::Sm90a, TargetArch::Sm120a] {
        let a = produce(target, true).unwrap();
        let b = produce(target, false).unwrap();
        assert_eq!(a.frames(), b.frames());
        assert_eq!(ptx(&a), ptx(&b));
        assert!(b.hints().observations.is_empty());
        assert!(b.hints().scoped.is_empty());
        assert!(b.hints().reads_from.is_empty());
        assert!(b.hints().tracks.is_empty());
        let h = a.hints();
        assert_eq!((h.contract, h.program, h.launch), a.frames());
        assert!(h.scoped.is_empty() && h.reads_from.is_empty() && h.tracks.is_empty());
        let s = read_spec(h.contract).unwrap();
        let launch = read_launch(h.launch).unwrap();
        assert_eq!(launch.target_arch, target);
        assert_eq!(launch.params.len(), 3);
        assert_ne!(launch.params[1].name, launch.entry_name);
        assert_eq!(launch.params[1].kind, CoreParamKind::Ptr { buf_id: 1 });
        let [old, next] = h.observations else {
            panic!("two observed definitions");
        };
        assert_eq!(old.result, next.result);
        assert_eq!(old.value, s.math.outputs[0].body);
        assert_eq!(next.value, s.math.outputs[1].body);
        assert_ne!(old.value, next.value);
        let program = read_program(h.program).unwrap();
        assert_eq!(program.reg_f_count, 3);
        assert!(
            matches!(program.body[old.statement as usize], KernelStmt::Inst {inst:KernelInst::LdGlobalF32{dst_f,..}, ..} if dst_f==old.result)
        );
        assert!(
            matches!(program.body[next.statement as usize], KernelStmt::Inst {inst:KernelInst::FmaRnF32{dst_f,a_f,..}, ..} if dst_f==next.result && dst_f==a_f)
        );
    }
}

#[function(outputs(y))]
fn copy(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

#[test]
fn reused_address_and_f32_registers_never_read_an_old_definition() {
    let v = Tensor::f32([2]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    let candidate = build(
        &op,
        Launch::scalar("indexed", TargetArch::Sm120a),
        |k, op| {
            let x = pointer(k, op.ports().x)?;
            let y = pointer(k, op.ports().y)?;
            let r = k.r()?;
            let tid = k.read_special(r, SpecialReg::TidX)?;
            let delta = k.rd()?;
            let off = k.mul_wide_u32(delta, tid, 4)?;
            let at = k.add_u64(x.reg(), x, off)?;
            let reg = k.f32()?;
            assert!(matches!(
                k.ld_global_f32(reg, x),
                Err(Error::Superseded {
                    definition: 0,
                    replacement: 4
                })
            ));
            let first = k.ld_global_f32(reg, at)?;
            k.st_global_f32(y, first)?;
            let at = k.add_u64_imm(at.reg(), at, 4)?;
            let y = k.add_u64_imm(y.reg(), y, 4)?;
            let second = k.ld_global_f32(reg, at)?;
            assert_eq!(
                k.st_global_f32(y, first),
                Err(Error::Superseded {
                    definition: 5,
                    replacement: 9
                })
            );
            k.hint(second).represents(op.math().y, [1]);
            k.st_global_f32(y, second)
        },
    )
    .unwrap();
    let body = read_program(candidate.hints().program).unwrap().body;
    assert_eq!(candidate.hints().observations[0].index, 1);
    assert_eq!(body.len(), 11);
    assert!(matches!(
        body[3],
        KernelStmt::Inst {
            inst: KernelInst::MulWideU32 { .. },
            ..
        }
    ));
    assert!(matches!(
        body[10],
        KernelStmt::Inst {
            inst: KernelInst::StGlobalF32 { .. },
            site_id: 10
        }
    ));
    let text = String::from_utf8(ptx(&candidate)).unwrap();
    assert!(text.contains("mul.wide.u32"));
    assert_eq!(text.matches("st.global.f32").count(), 2);
}

#[test]
fn explicit_source_helpers_keep_mathematical_immediates_out_of_the_ptx_text() {
    fn apply<'k>(
        k: &mut Kernel<'k>,
        word: Source<'k, Reg32>,
        value: Source<'k, RegF32>,
    ) -> Result<Def<'k, RegF32>> {
        let r = k.r()?;
        let p = k.pred()?;
        let a = k.f32()?;
        let n = k.mov_u32(r, word)?;
        let cond = k.setp_u32(p, CmpOp::Eq, n, word)?;
        let x = k.mov_f32(a, value)?;
        let x = k.add_rn_f32(a, x, value)?;
        let x = k.mul_rn_f32(a, x, value)?;
        k.selp_f32(a, value, x, cond)
    }

    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let author = |rounded| {
        build(
            &op,
            Launch::scalar("constants", TargetArch::Sm90),
            |k, op| {
                let dst = pointer(k, op.ports().y)?;
                let bits = 0x3db5_04f3;
                let src = if rounded {
                    Source::Rounded {
                        value: Constant::InvSqrt { n: 128 },
                        bits,
                    }
                } else {
                    Source::Bits(bits)
                };
                let a = apply(k, 0.into(), src)?;
                let b = apply(k, 1.into(), a.into())?;
                k.st_global_f32(dst, b)
            },
        )
        .unwrap()
    };
    let raw = author(false);
    let rounded = author(true);
    assert_ne!(raw.frames().1, rounded.frames().1);
    assert_eq!(ptx(&raw), ptx(&rounded));
}

#[test]
fn bf16_pairs_and_approximate_operations_keep_exact_operands_and_observations() {
    // Authoring does not establish the copy contract or prove the suggestions.
    let t = Tensor::bf16([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for target in [TargetArch::Sm90, TargetArch::Sm90a, TargetArch::Sm120a] {
        let author = |suggest: bool| {
            build(&op, Launch::scalar("numeric", target), |k, op| {
                let src = pointer(k, op.ports().x)?;
                let dst = pointer(k, op.ports().y)?;
                let (a, b) = (k.f32()?, k.f32()?);
                let zero = k.mov_f32(a, 0)?;
                let x = k.ld_global_bf16_to_f32(b, src)?;
                let max = k.max_f32(a, x, zero)?;
                let exp = k.ex2_approx_ftz_f32(b, max)?;
                let inv = k.rcp_approx_ftz_f32(a, exp)?;
                k.st_global_f32_as_bf16(dst, inv)?;
                if suggest {
                    for value in [x, max, exp, inv] {
                        k.hint(value).represents(op.math().y, [0]);
                    }
                }
                Ok(())
            })
            .unwrap()
        };
        let hinted = author(true);
        let erased = author(false);
        assert_eq!(hinted.frames(), erased.frames());
        let bytes = ptx(&hinted);
        assert_eq!(bytes, ptx(&erased));
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains(".reg .b16 %h<1>;"));
        assert!(text.contains(concat!(
            "ld.global.b16 %h0, [%rd0];\n    cvt.f32.bf16 %f1, %h0;\n",
            "    max.f32 %f0, %f1, %f0;\n",
            "    ex2.approx.ftz.f32 %f1, %f0;\n",
            "    rcp.approx.ftz.f32 %f0, %f1;\n",
            "    cvt.rn.bf16.f32 %h0, %f0;\n    st.global.b16 [%rd1], %h0;"
        )));
        let h = hinted.hints();
        assert!(erased.hints().observations.is_empty());
        let observed = h.observations.iter().map(|o| (o.statement, o.result.id));
        assert!(observed.eq([(3, 1), (4, 0), (5, 1), (6, 0)]));
        let program = read_program(h.program).unwrap();
        assert_eq!((program.reg_h_count, program.reg_f_count), (1, 2));
        let (a, b) = (RegF32 { id: 0 }, RegF32 { id: 1 });
        let tmp_h = Reg16 { id: 0 };
        let inst = |site_id, inst| KernelStmt::Inst { site_id, inst };
        assert_eq!(
            program.body[3..],
            [
                inst(
                    3,
                    KernelInst::LdGlobalBf16ToF32 {
                        dst_f: b,
                        tmp_h,
                        addr_rd: Reg64 { id: 0 },
                    }
                ),
                inst(
                    4,
                    KernelInst::MaxF32 {
                        dst_f: a,
                        lhs_f: b,
                        rhs_f: a,
                    }
                ),
                inst(
                    5,
                    KernelInst::Ex2ApproxF32 {
                        dst_f: b,
                        src_f: a,
                        ftz: true,
                    }
                ),
                inst(6, KernelInst::RcpApproxFtzF32 { dst_f: a, src_f: b }),
                inst(
                    7,
                    KernelInst::StGlobalF32AsBf16 {
                        addr_rd: Reg64 { id: 1 },
                        tmp_h,
                        val_f: a,
                    }
                ),
            ]
        );
    }
}

#[test]
fn rejected_operands_preserve_the_body_live_definitions_and_scratch_count() {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let author = |try_stale: bool| {
        build(&op, Launch::scalar("live", TargetArch::Sm90a), |k, op| {
            let old_addr = pointer(k, op.ports().x)?;
            let addr = k.ld_param_u64(old_addr.reg(), op.ports().y)?;
            let (a, b) = (k.f32()?, k.f32()?);
            let old = k.mov_f32(a, 0)?;
            let x = k.mov_f32(a, 0x3f80_0000)?;
            let y = k.mov_f32(b, 0)?;
            if try_stale {
                let stale_addr = Error::Superseded {
                    definition: 0,
                    replacement: 1,
                };
                let stale = Error::Superseded {
                    definition: 2,
                    replacement: 3,
                };
                assert_eq!(k.ld_global_bf16_to_f32(a, old_addr).err(), Some(stale_addr));
                assert_eq!(k.st_global_f32_as_bf16(old_addr, x), Err(stale_addr));
                assert_eq!(k.st_global_f32_as_bf16(addr, old), Err(stale));
                assert_eq!(k.max_f32(b, old, y).err(), Some(stale));
                assert_eq!(k.max_f32(b, y, old).err(), Some(stale));
                assert_eq!(k.ex2_approx_ftz_f32(a, old).err(), Some(stale));
                assert_eq!(k.rcp_approx_ftz_f32(b, old).err(), Some(stale));
            }
            let max = k.max_f32(a, x, y)?;
            let exp = k.ex2_approx_ftz_f32(a, max)?;
            let inv = k.rcp_approx_ftz_f32(a, exp)?;
            k.hint(inv).represents(op.math().y, [0]);
            k.st_global_f32(addr, inv)
        })
        .unwrap()
    };
    let candidate = author(true);
    assert_eq!(candidate.frames(), author(false).frames());
    assert_eq!(candidate.hints().observations[0].statement, 7);
    assert_eq!(read_program(candidate.frames().1).unwrap().reg_h_count, 0);
    assert!(!String::from_utf8(ptx(&candidate)).unwrap().contains("%h"));
}

#[test]
fn either_nested_transfer_requires_scratch_and_preserves_outer_ordinals() {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    for load in [true, false] {
        let candidate = build(&op, Launch::scalar("nested", TargetArch::Sm90), |k, op| {
            let addr = pointer(k, op.ports().x)?;
            let f = k.f32()?;
            let invariant = k.mov_f32(f, 0)?;
            let (i, n) = (k.r()?, k.r()?);
            let i = k.mov_u32(i, 0)?;
            let n = k.mov_u32(n, 2)?;
            let mut local = None;
            k.while_lt_u32(i, n, 1, ([], []), |k, i, state| {
                let p = k.pred()?;
                let p = k.setp_u32(p, CmpOp::Eq, i, 0)?;
                k.if_else(
                    p,
                    |k| {
                        assert_eq!(
                            k.ld_global_bf16_to_f32(f, addr).err(),
                            Some(Error::LoopInvariant)
                        );
                        let reg = k.f32()?;
                        let v = if load {
                            k.ld_global_bf16_to_f32(reg, addr)?
                        } else {
                            k.st_global_f32_as_bf16(addr, invariant)?;
                            k.mov_f32(reg, invariant)?
                        };
                        let max = k.max_f32(reg, v, invariant)?;
                        let exp = k.ex2_approx_ftz_f32(reg, max)?;
                        local = Some(k.rcp_approx_ftz_f32(reg, exp)?);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                Ok(state)
            })?;
            let local = local.unwrap();
            assert_eq!(
                k.ld_global_bf16_to_f32(local.reg(), addr).err(),
                Some(Error::OutOfScope)
            );
            assert_eq!(k.st_global_f32_as_bf16(addr, local), Err(Error::OutOfScope));
            assert_eq!(
                k.max_f32(f, invariant, local).err(),
                Some(Error::OutOfScope)
            );
            let result = k.rcp_approx_ftz_f32(f, invariant)?;
            k.hint(result).represents(op.math().y, [0]);
            Ok(())
        })
        .unwrap();
        let program = read_program(candidate.frames().1).unwrap();
        assert_eq!(program.reg_h_count, 1);
        assert_eq!(candidate.hints().observations[0].statement, 5);
        assert!(matches!(
            program.body[5],
            KernelStmt::Inst { site_id, inst: KernelInst::RcpApproxFtzF32 { .. } }
                if site_id == if load { 11 } else { 12 }
        ));
        let text = String::from_utf8(ptx(&candidate)).unwrap();
        assert!(text.contains(".reg .b16 %h<1>;"));
        assert_eq!(text.contains("ld.global.b16 %h0"), load);
        assert_eq!(text.contains("st.global.b16 [%rd0], %h0"), !load);
    }
}

#[test]
fn failed_sibling_discards_inner_pairs_writes_and_observations() {
    let t = Tensor::f32([1]);
    let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let candidate = build(
        &op,
        Launch::scalar("rollback", TargetArch::Sm120a),
        |k, op| {
            let addr = pointer(k, op.ports().x)?;
            let f = k.f32()?;
            let x = k.mov_f32(f, 0)?;
            let r = k.r()?;
            let i = k.mov_u32(r, 0)?;
            let p = k.pred()?;
            let cond = k.setp_u32(p, CmpOp::Eq, i, 0)?;
            let mut escaped = None;
            let result = k.if_else(
                cond,
                |k| {
                    k.if_else(
                        cond,
                        |k| {
                            let loaded = k.ld_global_bf16_to_f32(f, addr)?;
                            k.hint(loaded).represents(op.math().y, [0]);
                            escaped = Some(loaded);
                            k.st_global_f32_as_bf16(addr, loaded)
                        },
                        |_| Ok(()),
                    )
                },
                |k| {
                    let exp = k.ex2_approx_ftz_f32(f, x)?;
                    k.st_global_f32_as_bf16(addr, exp)?;
                    k.st_global_f32_as_bf16(addr, x)
                },
            );
            assert_eq!(result, Err(Error::OutOfScope));
            assert_eq!(
                k.ex2_approx_ftz_f32(f, escaped.unwrap()).err(),
                Some(Error::OutOfScope)
            );
            let inv = k.rcp_approx_ftz_f32(f, x)?;
            k.hint(inv).represents(op.math().y, [0]);
            k.st_global_f32(addr, inv)
        },
    )
    .unwrap();
    let h = candidate.hints();
    let program = read_program(h.program).unwrap();
    assert_eq!(program.reg_h_count, 0);
    assert_eq!(program.body.len(), 6);
    assert_eq!(h.observations.len(), 1);
    assert_eq!(h.observations[0].statement, 4);
    assert!(matches!(
        program.body[4],
        KernelStmt::Inst {
            site_id: 4,
            inst: KernelInst::RcpApproxFtzF32 { .. }
        }
    ));
}

#[test]
fn mixed_pointers_keep_buffer_order_and_explicit_byte_offsets() {
    let narrow = Tensor::bf16([2]);
    let op = pair::freeze(
        pair::Tensors {
            x: Tensor::f32([2]),
            state: narrow,
            y: narrow,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let candidate = build(&op, Launch::scalar("mixed", TargetArch::Sm90a), |k, op| {
        let ports = op.ports();
        let y = pointer(k, ports.y)?;
        let state = pointer(k, ports.state)?;
        let x = pointer(k, ports.x)?;
        let y = k.add_u64_imm(y.reg(), y, 2)?;
        let at = k.add_u64_imm(state.reg(), state, 2)?;
        let x = k.add_u64_imm(x.reg(), x, 4)?;
        let f = k.f32()?;
        assert!(matches!(
            k.ld_global_bf16_to_f32(f, state),
            Err(Error::Superseded {
                definition: 1,
                replacement: 4
            })
        ));
        let old = k.ld_global_bf16_to_f32(f, at)?;
        k.st_global_f32_as_bf16(y, old)?;
        let input = k.ld_global_f32(f, x)?;
        k.st_global_f32_as_bf16(at, input)
    })
    .unwrap();
    let (s, p, l) = candidate.frames();
    let spec = read_spec(s).unwrap();
    use verimath::Storage::{Bf16, F32};
    assert!(
        spec.domain
            .buffers
            .iter()
            .map(|b| b.dtype)
            .eq([F32, Bf16, Bf16])
    );
    let launch = read_launch(l).unwrap();
    assert!(
        launch
            .params
            .iter()
            .map(|p| (p.param_id, p.kind))
            .eq((0..3).map(|id| (id, CoreParamKind::Ptr { buf_id: id })))
    );
    assert_eq!(read_program(p).unwrap().reg_h_count, 1);
    let text = String::from_utf8(ptx(&candidate)).unwrap();
    assert!(text.contains(".entry mixed(.param .u64 arg_0, .param .u64 arg_1, .param .u64 arg_2)"));
    assert!(text.contains(".reg .b16 %h<1>;"));
    assert!(
        text.contains(concat!(
            "ld.param.u64 %rd0, [arg_2];\n",
            "    ld.param.u64 %rd1, [arg_1];\n",
            "    ld.param.u64 %rd2, [arg_0];\n",
            "    add.u64 %rd0, %rd0, 2;\n",
            "    add.u64 %rd1, %rd1, 2;\n",
            "    add.u64 %rd2, %rd2, 4;\n",
            "    ld.global.b16 %h0, [%rd1];\n",
            "    cvt.f32.bf16 %f0, %h0;\n",
            "    cvt.rn.bf16.f32 %h0, %f0;\n",
            "    st.global.b16 [%rd0], %h0;\n",
            "    ld.global.f32 %f0, [%rd2];\n",
            "    cvt.rn.bf16.f32 %h0, %f0;\n",
            "    st.global.b16 [%rd1], %h0;"
        )),
        "{text}"
    );
}

// Expansion support is public so generated code can use it from another crate.
// Even a hand-written projection cannot relabel or import another graph's field.
#[test]
fn projections_read_only_the_open_graph() {
    use verimath::definition::{self, Function, Scope};
    use verimath::{Input, Port, Storage};
    struct Select<const I: usize>;
    impl<const I: usize> Function for Select<I> {
        type Op<'id> = Port<'id, Input, Real, 1>;
        fn project<'id>(scope: Scope<'id>) -> verimath::Result<Self::Op<'id>> {
            scope.input(I)
        }
    }
    fn new<const I: usize>(t: Tensor<Real, 1>) -> verimath::Frozen<Select<I>> {
        definition::define(Contract::exact_bits(), |m| {
            let x = m.input(t)?;
            m.output(t, x)
        })
        .unwrap()
    }
    let launch = Launch::scalar("identity", TargetArch::Sm90a);
    let x = new::<0>(Tensor::f32([1]));
    let y = new::<0>(Tensor::bf16([1]));
    let storage = x.with(|p| p.storage()).unwrap();
    assert_eq!(storage, Storage::F32);
    assert_eq!(y.with(|p| p.storage()).unwrap(), Storage::Bf16);
    for (graph, dtype) in [(&y, Storage::Bf16), (&x, Storage::F32)] {
        let candidate = build(graph, launch, |k, p| pointer(k, p).map(drop)).unwrap();
        let spec = read_spec(candidate.frames().0).unwrap();
        assert_eq!(spec.domain.buffers[0].dtype, dtype);
    }
    for storage in [Storage::F16, Storage::E4m3, Storage::E2m1x2] {
        let graph = new::<0>(Tensor::new(storage, [1]));
        let result = build(&graph, launch, |k, p| pointer(k, p).map(drop));
        assert_eq!(
            result.err(),
            Some(Error::UnsupportedPointerStorage(storage))
        );
    }
    let scalar = definition::define::<Select<0>>(Contract::exact_bits(), |m| {
        let x = m.input(Tensor::bf16([1]))?;
        let bias = m.input(Tensor::bf16([]))?;
        m.output(Tensor::bf16([1]), x + bias.broadcast_like(x))
    })
    .unwrap();
    assert_eq!(
        build(&scalar, launch, |k, p| pointer(k, p).map(drop)).err(),
        Some(Error::ScalarParameters)
    );
    for (slot, result) in [
        (
            1,
            build(&new::<1>(Tensor::f32([1])), launch, |k, p| {
                pointer(k, p).map(|_| ())
            }),
        ),
        (
            2,
            build(&new::<2>(Tensor::f32([1])), launch, |k, p| {
                pointer(k, p).map(|_| ())
            }),
        ),
    ] {
        assert_eq!(
            result.err(),
            Some(Error::Projection(verimath::Error::InvalidPosition { slot }))
        );
    }
    let wrong_rank = definition::define::<Select<0>>(Contract::exact_bits(), |m| {
        let x = m.input(Tensor::f32([1, 1]))?;
        m.output(Tensor::f32([1, 1]), x)
    })
    .unwrap();
    assert_eq!(
        wrong_rank.with(|p| p.storage()).err(),
        Some(verimath::Error::InvalidPosition { slot: 0 })
    );
}
