#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel::{
    Def, Error, Kernel, Launch, Reg64, Result, SpecialReg, Submission, TargetArch, build,
};
use verikernel_format::{encode_ptx, read_launch, read_program, read_spec};
use verikernel_model::ir::{KernelInst, KernelStmt};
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
        let h = a.hints();
        assert_eq!((h.contract, h.program, h.launch), a.frames());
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
fn real_element_type_is_not_a_storage_width() {
    let v = Tensor::bf16([1]);
    let op = copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    let result = build(&op, Launch::scalar("narrow", TargetArch::Sm90a), |k, op| {
        pointer(k, op.ports().x).map(|_| ())
    });
    assert!(matches!(
        result,
        Err(Error::NotF32(verimath::Storage::Bf16))
    ));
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
    let result = build(&y, launch, |k, p| pointer(k, p).map(|_| ()));
    assert!(matches!(result, Err(Error::NotF32(Storage::Bf16))));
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
