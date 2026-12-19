//! Downstream crate root for scripts/portable-rust.sh. No workspace features.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod causal;
mod transfer;
mod warpgroup;
use verikernel::{Launch, SpecialReg, Submission, build};
use verikernel_check::{Verdict, Violation, Work, bind_ptx, verify};
use verikernel_format::encode_ptx;
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
use verikernel_model::{KernelInst, KernelProgram, KernelStmt, Reg64, RegF32};
use verimath::{Contract, Real, Storage, Tensor, TolerancePolicy, ToleranceScale, Value, function};
use verimath_check::numerics::rounding::{inverse_log_rounds_to, inverse_sqrt_rounds_to};
use verimath_model::{CoreDy, CoreValueRange};

fn budget(exponent: i64) -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: exponent },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

#[function(outputs(copy, shifted))]
fn pair(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    (x, x + CoreDy { m: 1, e: -24 })
}

#[derive(Clone, Copy)]
enum Shift {
    Fused,
    Add,
    Subtract,
    Split,
}

fn submit(
    arch: TargetArch,
    schedule: Shift,
    indexed: bool,
    suggest: bool,
    addend: u32,
    policy: Contract,
) -> Submission {
    let t = Tensor::f32([1]);
    let spec = pair::freeze(
        pair::Tensors {
            x: t,
            copy: t,
            shifted: t,
        },
        policy,
    )
    .unwrap();
    let entry = if indexed { "arg_1" } else { "affine_pair" };
    build(&spec, Launch::scalar(entry, arch), |k, op| {
        let (source, copy, out) = (k.rd()?, k.rd()?, k.rd()?);
        let output = k.ld_param_u64(out, op.ports().shifted)?;
        let src = k.ld_param_u64(source, op.ports().x)?;
        let src = if indexed {
            let (r, tmp) = (k.r()?, k.rd()?);
            let tid = k.read_special(r, SpecialReg::TidX)?;
            let off = k.mul_wide_u32(tmp, tid, 4)?;
            k.add_u64(source, src, off)?
        } else {
            src
        };
        let input = k.f32()?;
        let dst = k.ld_param_u64(copy, op.ports().copy)?;
        let x = k.ld_global_f32(input, src)?;
        if indexed {
            k.st_global_f32(dst, x)?;
        }
        let reg = if indexed { input } else { k.f32()? };
        let shifted = match schedule {
            Shift::Fused => {
                let (scale, bias) = (k.f32()?, k.f32()?);
                let one = k.mov_f32(scale, 0x3f80_0000)?;
                let eps = k.mov_f32(bias, addend)?;
                k.fma_rn_f32(reg, x, one, eps)?
            }
            Shift::Add => k.add_rn_f32(reg, x, addend)?,
            Shift::Subtract => {
                let bias = k.f32()?;
                let neg = k.mov_f32(bias, addend ^ 0x8000_0000)?;
                k.sub_rn_f32(reg, x, neg)?
            }
            Shift::Split => {
                let product = k.mul_rn_f32(reg, x, 0x3f80_0000)?;
                k.add_rn_f32(reg, product, addend)?
            }
        };
        if suggest {
            k.hint(shifted).represents(op.math().shifted, [0]);
            k.hint(x).represents(op.math().copy, [0]);
        }
        k.st_global_f32(output, shifted)?;
        if !indexed {
            k.st_global_f32(dst, x)?;
        }
        Ok(())
    })
    .unwrap()
}

fn accepted(candidate: &Submission, guided: bool) -> (verikernel_check::CheckedKernel<'_>, Work) {
    let (s, p, l) = candidate.frames();
    let h = guided.then(|| candidate.hints());
    let report = verify(s, p, l, h.as_ref());
    let kernel = match report.verdict {
        Verdict::Pass(k) => k,
        Verdict::Fail(v) => panic!("violated: {v:?}"),
        Verdict::Invalid(e) => panic!("invalid: {e:?}"),
        Verdict::Inconclusive(r) => panic!("pending: {r:?}"),
    };
    assert_eq!(kernel.frames(), (s, p, l));
    (kernel, report.work)
}

#[function(outputs(y))]
fn half_shift(x: Value<Real, 1>) -> Value<Real, 1> {
    x + CoreDy { m: 1, e: -1 }
}

// Two independent FTZ programs implement x + 1/2. The input to each SFU
// aliases its result; the final add must consume the new definition.
fn special_functions() {
    use verikernel_check::{Pending, scalar::replay::Stop};
    for arch in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let t = Tensor::f32([1]);
        let freeze = |tol| {
            half_shift::freeze(
                half_shift::Tensors {
                    x: t.range(CoreValueRange {
                        lo: CoreDy { m: -1, e: 0 },
                        hi: CoreDy { m: 1, e: 0 },
                    }),
                    y: t,
                },
                tol,
            )
            .unwrap()
        };
        let spec = freeze(budget(-20));
        let tight = verikernel_format::freeze_spec(freeze(exact_reals()).data()).unwrap();
        let submit = |inverse: bool, bits: u32| {
            build(&spec, Launch::scalar("half_shift", arch), |k, op| {
                let (x, y, f, g) = (k.rd()?, k.rd()?, k.f32()?, k.f32()?);
                let x = k.ld_param_u64(x, op.ports().x)?;
                let y = k.ld_param_u64(y, op.ports().y)?;
                let x = k.ld_global_f32(f, x)?;
                let v = k.mov_f32(g, bits)?;
                let half = if inverse {
                    k.rcp_approx_ftz_f32(g, v)?
                } else {
                    k.ex2_approx_ftz_f32(g, v)?
                };
                let sum = k.add_rn_f32(f, x, half)?;
                k.hint(sum).represents(op.math().y, [0]);
                k.st_global_f32(y, sum)
            })
            .unwrap()
        };
        for (inverse, bits, opcode) in [
            (false, 0xbf80_0000, "ex2.approx.ftz.f32"),
            (true, 0x4000_0000, "rcp.approx.ftz.f32"),
        ] {
            let case = submit(inverse, bits);
            let (plain, _) = accepted(&case, false);
            let (guided, work) = accepted(&case, true);
            assert_eq!(plain.emit(), guided.emit());
            assert!(std::str::from_utf8(plain.emit()).unwrap().contains(opcode));
            assert_eq!(work.reused, 1);
            let (_, p, l) = case.frames();
            assert!(matches!(
                verify(&tight, p, l, None).verdict,
                Verdict::Inconclusive(Pending::Output(_))
            ));
            let nearby = submit(inverse, bits + 1);
            let (s, p, l) = nearby.frames();
            assert!(matches!(
                verify(s, p, l, Some(&nearby.hints())).verdict,
                Verdict::Inconclusive(Pending::Execution(Stop::Float { pc: 4 }))
            ));
        }
        for bits in [0, 0x8000_0000] {
            let zero = submit(false, bits);
            let (s, p, l) = zero.frames();
            assert!(matches!(
                verify(s, p, l, Some(&zero.hints())).verdict,
                Verdict::Fail(Violation::IdealAtZero { output: 0, .. })
            ));
            let invalid = submit(true, bits);
            let (s, p, l) = invalid.frames();
            assert!(matches!(
                verify(s, p, l, None).verdict,
                Verdict::Inconclusive(Pending::Execution(Stop::Float { pc: 4 }))
            ));
        }
    }
}

fn decisions() {
    for arch in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        for indexed in [false, true] {
            for schedule in [Shift::Fused, Shift::Add, Shift::Subtract, Shift::Split] {
                let candidate =
                    |advice, bias, policy| submit(arch, schedule, indexed, advice, bias, policy);
                let a = candidate(true, 0x3380_0000, budget(-24));
                let b = candidate(false, 0x3380_0000, budget(-24));
                assert_eq!(a.frames(), b.frames());
                let (plain, _) = accepted(&b, false);
                let (guided, work) = accepted(&a, true);
                assert_eq!(guided.emit(), plain.emit());
                assert_eq!(work.reused, 2);
                let text = std::str::from_utf8(guided.emit()).unwrap();
                let expected: &[&str] = match schedule {
                    Shift::Fused => &["fma.rn.f32"],
                    Shift::Add => &["add.rn.f32"],
                    Shift::Subtract => &["sub.rn.f32"],
                    Shift::Split => &["mul.rn.f32", "add.rn.f32"],
                };
                let ops = text
                    .split_ascii_whitespace()
                    .filter(|word| word.ends_with(".rn.f32"));
                assert!(ops.eq(expected.iter().copied()));
                let bad = candidate(true, 0, budget(-24));
                let (s, p, l) = bad.frames();
                assert_eq!(s, a.frames().0);
                assert!(matches!(
                    verify(s, p, l, Some(&bad.hints())).verdict,
                    Verdict::Fail(Violation::IdealAtZero { output: 1, .. })
                ));
                let tight = candidate(true, 0x3380_0000, budget(-25));
                let (s, p, l) = tight.frames();
                assert_eq!((p, l), (a.frames().1, a.frames().2));
                assert!(matches!(
                    verify(s, p, l, Some(&tight.hints())).verdict,
                    Verdict::Fail(Violation::NoWordAtOne { output: 1, .. })
                ));
                let exact = candidate(true, 0x3380_0000, Contract::exact_bits());
                let (s, p, l) = exact.frames();
                assert_eq!((p, l), (a.frames().1, a.frames().2));
                assert!(matches!(
                    verify(s, p, l, Some(&exact.hints())).verdict,
                    Verdict::Inconclusive(_)
                ));
            }
        }
    }
}

// Two live outputs. The first adds 256 equal dyadics at one coordinate;
// the second has a short derivation at every coordinate of a longer vector.
// Both are rounded once in the program. No dead math or dummy instructions.
#[function(outputs(summary, y))]
fn offsets(bias: Value<Real, 1>, x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let mut sum = bias;
    for _ in 0..256 {
        sum = sum + CoreDy { m: 1, e: -32 };
    }
    (sum, x + CoreDy { m: 1, e: -24 })
}

fn sample() -> Submission {
    const N: u32 = 32;
    let t = Tensor::f32([1]);
    let v = Tensor::f32([N as u64]);
    let spec = offsets::freeze(
        offsets::Tensors {
            bias: t,
            x: v,
            summary: t,
            y: v,
        },
        budget(-24),
    )
    .unwrap();
    build(
        &spec,
        Launch::scalar("offset_each", TargetArch::Sm120a),
        |k, op| {
            let (src, dst) = (k.rd()?, k.rd()?);
            let (input, scale, bias) = (k.f32()?, k.f32()?, k.f32()?);
            let one = k.mov_f32(scale, 0x3f80_0000)?;
            let eps = k.mov_f32(bias, 0x3380_0000)?;
            let at = k.ld_param_u64(src, op.ports().bias)?;
            let out = k.ld_param_u64(dst, op.ports().summary)?;
            let b = k.ld_global_f32(input, at)?;
            let sum = k.fma_rn_f32(input, b, one, eps)?;
            k.st_global_f32(out, sum)?;
            let mut at = k.ld_param_u64(src, op.ports().x)?;
            let mut out = k.ld_param_u64(dst, op.ports().y)?;
            for i in 0..N {
                if i != 0 {
                    at = k.add_u64_imm(src, at, 4)?;
                    out = k.add_u64_imm(dst, out, 4)?;
                }
                let x = k.ld_global_f32(input, at)?;
                let y = k.fma_rn_f32(input, x, one, eps)?;
                k.hint(y).represents(op.math().y, [i]);
                k.st_global_f32(out, y)?;
            }
            Ok(())
        },
    )
    .unwrap()
}

fn compare_work(measure: bool) {
    let candidate = sample();
    let (plain, base) = accepted(&candidate, false);
    let (guided, used) = accepted(&candidate, true);
    assert_eq!(plain.emit(), guided.emit());
    assert!(used.sparse_nodes + used.dense_nodes < base.dense_nodes);
    assert_eq!(used.reused, 32);
    println!("projection work: without={base:?} with={used:?}");
    if measure {
        time_verification("scalar", &candidate);
    }
}

fn time_verification(example: &str, candidate: &Submission) {
    // Time the same frozen submission, from optional advice through byte emission.
    // Alternate order to avoid always putting one path first. No timing gate.
    const BATCH: u128 = 40;
    let mut ns = [[0; 15]; 2];
    for round in 0..15 {
        for slot in 0..2 {
            let guided = (slot + round) % 2;
            let start = std::time::Instant::now();
            for _ in 0..BATCH {
                let (k, work) = accepted(std::hint::black_box(candidate), guided == 1);
                std::hint::black_box((k.emit(), work));
            }
            ns[guided][round] = start.elapsed().as_nanos() / BATCH;
        }
    }
    for (index, mut times) in ns.into_iter().enumerate() {
        times.sort_unstable();
        println!(
            "{example} guided={} median_ns={} batches=15 calls_per_batch={BATCH} sorted_ns={times:?}",
            index == 1,
            times[7]
        );
    }
}

#[function(outputs(y))]
fn identity(x: Value<Real, 1>) -> Value<Real, 1> {
    x
}

fn vector(
    target: TargetArch,
    shape: (u64, u32),
    n: u64,
    stride: u32,
    contract: Contract,
    suggest: bool,
) -> Submission {
    let t = Tensor::f32([n]);
    let op = identity::freeze(identity::Tensors { x: t, y: t }, contract).unwrap();
    let launch = Launch {
        entry: "grid_copy",
        target,
        grid: [shape.0, 1, 1],
        block: [shape.1, 1, 1],
    };
    build(&op, launch, |k, op| {
        let (a, b, off) = (k.rd()?, k.rd()?, k.rd()?);
        let (ct, th, f) = (k.r()?, k.r()?, k.f32()?);
        let x = k.ld_param_u64(a, op.ports().x)?;
        let y = k.ld_param_u64(b, op.ports().y)?;
        let cta = k.read_special(ct, SpecialReg::CtaIdX)?;
        let tid = k.read_special(th, SpecialReg::TidX)?;
        let id = k.mad_lo_u32(th, cta, stride, tid)?;
        let offset = k.mul_wide_u32(off, id, 4)?;
        let dst = k.add_u64(b, y, offset)?;
        let src = k.add_u64(a, x, offset)?;
        let word = k.ld_global_f32(f, src)?;
        if suggest {
            k.hint(word).represents(op.math().y, [0]);
        }
        k.st_global_f32(dst, word)?;
        Ok(())
    })
    .unwrap()
}

fn exact_reals() -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 0, e: 0 },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

fn guarded(target: TargetArch, n: u32, guard: u32) -> Submission {
    let t = Tensor::f32([u64::from(n)]);
    let op = identity::freeze(identity::Tensors { x: t, y: t }, exact_reals()).unwrap();
    let launch = Launch {
        block: [16, 1, 1],
        ..Launch::scalar("tail", target)
    };
    build(&op, launch, |k, op| {
        let (x, y) = (k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let (lane, base, end) = (k.r()?, k.r()?, k.r()?);
        let lane = k.read_special(lane, SpecialReg::TidX)?;
        let base = k.mov_u32(base, 0)?;
        let end = k.mov_u32(end, n)?;
        k.while_lt_u32(base, end, 16, ([], []), |k, base, state| {
            let (i, p) = (k.r()?, k.pred()?);
            let i = k.add_u32(i, base, lane)?;
            let active = k.setp_u32(p, verikernel::CmpOp::Lt, i, guard)?;
            k.if_else(
                active,
                |k| {
                    let (off, src, dst, f) = (k.rd()?, k.rd()?, k.rd()?, k.f32()?);
                    let off = k.mul_wide_u32(off, i, 4)?;
                    let src = k.add_u64(src, x, off)?;
                    let dst = k.add_u64(dst, y, off)?;
                    let value = k.ld_global_f32(f, src)?;
                    k.st_global_f32(dst, value)
                },
                |_| Ok(()),
            )?;
            Ok(state)
        })?;
        Ok(())
    })
    .unwrap()
}

fn iterate<'k>(
    k: &mut verikernel::Kernel<'k>,
    x: verikernel::Def<'k, Reg64>,
    n: u32,
    increment: u32,
) -> verikernel::Result<verikernel::Def<'k, RegF32>> {
    let (iv, limit) = (k.r()?, k.r()?);
    let iv = k.mov_u32(iv, 0)?;
    let limit = k.mov_u32(limit, n)?;
    let (one, delta, f) = (k.f32()?, k.f32()?, k.f32()?);
    let one = k.mov_f32(one, 0x3f80_0000)?;
    let step = k.mov_f32(delta, increment)?;
    let init = k.ld_global_f32(f, x)?;
    let (_, ([], [exit])) = k.while_lt_u32(iv, limit, 1, ([], [init]), |k, _, ([], [acc])| {
        Ok(([], [k.fma_rn_f32(acc.reg(), acc, one, step)?]))
    })?;
    Ok(exit)
}

fn carried(target: TargetArch, n: u32, suggest: bool) -> Submission {
    let t = Tensor::f32([1]);
    let op = identity::freeze(identity::Tensors { x: t, y: t }, exact_reals()).unwrap();
    build(&op, Launch::scalar("carried", target), |k, op| {
        let (x, y) = (k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let result = iterate(k, x, n, 0)?;
        if suggest {
            k.hint(result).represents(op.math().y, [0]);
        }
        k.st_global_f32(y, result)
    })
    .unwrap()
}

#[function(outputs(y))]
fn advance(x: Value<Real, 1>) -> Value<Real, 1> {
    x.fold(0..17, |_, acc| acc + CoreDy { m: 1, e: -48 })
}

fn advanced(target: TargetArch, trips: u32, suggest: bool) -> Submission {
    let v = Tensor::f32([1]);
    let op = advance::freeze(advance::Tensors { x: v, y: v }, budget(-21)).unwrap();
    build(&op, Launch::scalar("advance", target), |k, op| {
        let (x, y) = (k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let result = iterate(k, x, trips, 0x2780_0000)?;
        if suggest {
            k.hint(result).represents(op.math().y, [0]);
        }
        k.st_global_f32(y, result)
    })
    .unwrap()
}

#[function(outputs(total, through))]
fn singleton(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let seed = x.fold(3..3, |i, acc| acc + x.at(i));
    (seed.sum(), seed.prefix_sum())
}

fn recurrences() {
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let good = advanced(target, 17, false);
        let short = advanced(target, 16, true);
        let guided = advanced(target, 17, true);
        assert_eq!(good.frames(), guided.frames());
        let (a, plain) = accepted(&good, false);
        let (b, work) = accepted(&guided, true);
        assert_eq!(a.emit(), b.emit());
        assert!(plain.expanded_nodes >= 17);
        assert_eq!((work.issue, work.unresolved), (None, None));
        assert_eq!(work.reused, 1);
        assert_eq!(work.expanded_nodes, 0);
        let (s, p, l) = short.frames();
        assert_eq!(good.frames().0, s);
        let hints = short.hints();
        for h in [None, Some(&hints)] {
            let report = verify(s, p, l, h);
            assert!(matches!(
                report.verdict,
                Verdict::Fail(Violation::IdealAtZero { .. })
            ));
            assert_eq!(report.work.unresolved.is_some(), h.is_some());
        }
        let v = Tensor::f32([1]);
        let op = singleton::freeze(
            singleton::Tensors {
                x: v,
                total: v,
                through: v,
            },
            exact_reals(),
        )
        .unwrap();
        let submitted = build(&op, Launch::scalar("singleton", target), |k, op| {
            let (x, y, z) = (k.rd()?, k.rd()?, k.rd()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().total)?;
            let z = k.ld_param_u64(z, op.ports().through)?;
            let seed = iterate(k, x, 0, 0x3f80_0000)?;
            k.hint(seed).represents(op.math().total, [0]);
            k.st_global_f32(y, seed)?;
            k.st_global_f32(z, seed)
        })
        .unwrap();
        let (plain, _) = accepted(&submitted, false);
        let (guided, work) = accepted(&submitted, true);
        assert_eq!(plain.emit(), guided.emit());
        assert_eq!((work.issue, work.unresolved, work.reused), (None, None, 1));
    }
}

fn control_decisions() {
    use verikernel_check::Pending;
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        for n in [1, 16, 17, 32, 33] {
            accepted(&guarded(target, n, n), false);
        }
        let gap = guarded(target, 17, 16);
        let (s, p, l) = gap.frames();
        assert!(matches!(verify(s, p, l, None).verdict,
            Verdict::Fail(Violation::MissingGridStore { cell }) if cell.buffer == 1 && cell.index == 16));
        let fault = guarded(target, 17, 18);
        let (s, p, l) = fault.frames();
        assert!(matches!(
            verify(s, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Thread { thread: 1, .. })
        ));
        for n in [0, 1, 17] {
            let plain = carried(target, n, false);
            let hinted = carried(target, n, true);
            assert_eq!(plain.frames(), hinted.frames());
            let (a, _) = accepted(&plain, false);
            let (b, work) = accepted(&hinted, true);
            assert_eq!(a.emit(), b.emit());
            assert_eq!(work.reused, 1);
            assert_eq!(work.dense_nodes, 0);
        }
    }
}

// A four-byte and a two-byte port in both directions, parameter order unchanged.
fn convert(target: TargetArch, n: u64, stride: u32, widen: bool, contract: Contract) -> Submission {
    let single = Tensor::f32([n]);
    let half = Tensor::bf16([n]);
    let (x, y) = if widen {
        (half, single)
    } else {
        (
            single.range(CoreValueRange {
                lo: CoreDy { m: -1, e: 0 },
                hi: CoreDy { m: 1, e: 0 },
            }),
            half,
        )
    };
    let op = identity::freeze(identity::Tensors { x, y }, contract).unwrap();
    let launch = Launch {
        entry: "convert",
        target,
        grid: [2, 1, 1],
        block: [33, 1, 1],
    };
    build(&op, launch, |k, op| {
        let (a, b, off) = (k.rd()?, k.rd()?, k.rd()?);
        let (ct, th, f) = (k.r()?, k.r()?, k.f32()?);
        let src = k.ld_param_u64(a, op.ports().x)?;
        let dst = k.ld_param_u64(b, op.ports().y)?;
        let cta = k.read_special(ct, SpecialReg::CtaIdX)?;
        let tid = k.read_special(th, SpecialReg::TidX)?;
        let id = k.mad_lo_u32(th, cta, stride, tid)?;
        let dx = k.mul_wide_u32(off, id, if widen { 2 } else { 4 })?;
        let src = k.add_u64(a, src, dx)?;
        let dy = k.mul_wide_u32(off, id, if widen { 4 } else { 2 })?;
        let dst = k.add_u64(b, dst, dy)?;
        if widen {
            let word = k.ld_global_bf16_to_f32(f, src)?;
            k.hint(word).represents(op.math().y, [0]);
            k.st_global_f32(dst, word)
        } else {
            let word = k.ld_global_f32(f, src)?;
            k.hint(word).represents(op.math().y, [0]);
            k.st_global_f32_as_bf16(dst, word)
        }
    })
    .unwrap()
}

fn conversion_decisions(arch: TargetArch) {
    use verikernel_check::{
        Pending,
        scalar::{compare::Mismatch, outputs::Issue},
    };
    for (widen, tolerance) in [(true, exact_reals()), (false, budget(-7))] {
        let v = convert(arch, 66, 33, widen, tolerance);
        let (plain, _) = accepted(&v, false);
        let (guided, _) = accepted(&v, true);
        assert_eq!(plain.emit(), guided.emit());
        let (s, p, l) = v.frames();
        let program = verikernel_format::read_program(p).unwrap();
        assert_eq!(program.reg_h_count, 1);
        assert_eq!(
            plain.emit(),
            encode_ptx(&verikernel_format::read_launch(l).unwrap(), &program).unwrap()
        );
        if !widen {
            let strict = convert(arch, 66, 33, false, exact_reals());
            let (ss, pp, ll) = strict.frames();
            assert_eq!((pp, ll), (p, l));
            assert_ne!(ss, s);
            assert!(matches!(
                verify(ss, pp, ll, Some(&v.hints())).verdict,
                Verdict::Inconclusive(Pending::Output(Issue::Mismatch {
                    mismatch: Mismatch::InsufficientBound,
                    ..
                }))
            ));
        }
    }
    let overlap = convert(arch, 66, 32, false, budget(-7));
    let (s, p, l) = overlap.frames();
    assert!(matches!(verify(s, p, l, Some(&overlap.hints())).verdict,
        Verdict::Fail(Violation::DuplicateStore { cell, thread: 33 }) if cell.buffer == 1 && cell.index == 32));
    let gap = convert(arch, 67, 33, false, budget(-7));
    let (s, p, l) = gap.frames();
    assert!(matches!(verify(s, p, l, None).verdict,
        Verdict::Fail(Violation::MissingGridStore { cell }) if cell.buffer == 1 && cell.index == 66));
}

#[function(outputs(y, z))]
fn routes(a: Value<Real, 1>, b: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    (a, b)
}

// The first output is written last. Both the temporary pointer and the F32
// register are overwritten after the first store, before the second load.
fn routed(target: TargetArch, wrong_source: bool) -> Submission {
    let t = Tensor::f32([1 << 24]);
    let op = routes::freeze(
        routes::Tensors {
            a: t,
            b: t,
            y: t,
            z: t,
        },
        exact_reals(),
    )
    .unwrap();
    let launch = Launch {
        entry: "scattered_order",
        target,
        grid: [1 << 17, 1, 1],
        block: [128, 1, 1],
    };
    build(&op, launch, |k, op| {
        let (c, t) = (k.r()?, k.r()?);
        let (ptr, off, f) = (k.rd()?, k.rd()?, k.f32()?);
        let tid = k.read_special(t, SpecialReg::TidX)?;
        let block = k.read_special(c, SpecialReg::CtaIdX)?;
        let id = k.mad_lo_u32(c, block, 128, tid)?;
        let bytes = k.mul_wide_u32(off, id, 4)?;
        let b = k.ld_param_u64(ptr, op.ports().b)?;
        let src = k.add_u64(ptr, bytes, b)?;
        let word = k.ld_global_f32(f, src)?;
        let z = k.ld_param_u64(ptr, op.ports().z)?;
        let dst = k.add_u64(ptr, z, bytes)?;
        k.st_global_f32(dst, word)?;
        let a = if wrong_source {
            k.ld_param_u64(ptr, op.ports().b)?
        } else {
            k.ld_param_u64(ptr, op.ports().a)?
        };
        let src = k.add_u64(ptr, a, bytes)?;
        let word = k.ld_global_f32(f, src)?;
        let y = k.ld_param_u64(ptr, op.ports().y)?;
        let dst = k.add_u64(ptr, y, bytes)?;
        k.st_global_f32(dst, word)
    })
    .unwrap()
}

fn indexed_decisions(arch: TargetArch) {
    use verikernel_check::Pending;
    for shape in [(4097, 33), (1 << 26, 64)] {
        let n = shape.0 * u64::from(shape.1);
        let plain = vector(arch, shape, n, shape.1, exact_reals(), false);
        let hinted = vector(arch, shape, n, shape.1, exact_reals(), true);
        let (a, _) = accepted(&plain, false);
        let (b, work) = accepted(&hinted, true);
        assert_eq!(a.frames(), b.frames());
        assert_eq!(a.emit(), b.emit());
        assert_eq!(work.reused, 0);
        // Correct declarations and an apparently helpful hint cannot repair
        // a collision in an unenumerated CTA, or change a bitwise obligation.
        let alias = vector(arch, shape, n, shape.1 - 1, exact_reals(), true);
        let (s, p, l) = alias.frames();
        assert_eq!((s, l), (a.frames().0, a.frames().2));
        assert!(matches!(
            verify(s, p, l, Some(&alias.hints())).verdict,
            Verdict::Inconclusive(Pending::Execution(_))
        ));
        let bits = vector(arch, shape, n, shape.1, Contract::exact_bits(), false);
        let (s, p, l) = bits.frames();
        assert_eq!((p, l), (a.frames().1, a.frames().2));
        assert!(matches!(
            verify(s, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Output(_))
        ));
    }
    let right = routed(arch, false);
    let wrong = routed(arch, true);
    let (k, _) = accepted(&right, false);
    let (s, p, l) = wrong.frames();
    assert_eq!((s, l), (k.frames().0, k.frames().2));
    assert!(matches!(
        verify(s, p, l, None).verdict,
        Verdict::Inconclusive(Pending::Output(_))
    ));
}

fn grid_decisions() {
    use verikernel_check::Pending;
    for arch in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        conversion_decisions(arch);
        indexed_decisions(arch);
        let plain = vector(arch, (2, 33), 66, 33, exact_reals(), false);
        let hinted = vector(arch, (2, 33), 66, 33, exact_reals(), true);
        assert_eq!(plain.frames(), hinted.frames());
        let (a, _) = accepted(&plain, false);
        let (b, _) = accepted(&hinted, true);
        assert_eq!(a.emit(), b.emit());

        let overlap = vector(arch, (2, 33), 66, 32, exact_reals(), true);
        let (s, p, l) = overlap.frames();
        assert_eq!((s, l), (a.frames().0, a.frames().2));
        assert_ne!(p, a.frames().1);
        for h in [None, Some(&overlap.hints())] {
            assert!(matches!(verify(s, p, l, h).verdict,
                Verdict::Fail(Violation::DuplicateStore { cell, thread: 33 })
                    if cell.buffer == 1 && cell.index == 32));
        }

        let gap = vector(arch, (2, 33), 67, 33, exact_reals(), false);
        let (s, p, l) = gap.frames();
        assert_eq!((p, l), (a.frames().1, a.frames().2));
        assert!(matches!(verify(s, p, l, None).verdict,
            Verdict::Fail(Violation::MissingGridStore { cell }) if cell.buffer == 1 && cell.index == 66));

        let overrun = vector(arch, (2, 33), 66, 34, exact_reals(), true);
        let (s, p, l) = overrun.frames();
        assert!(matches!(
            verify(s, p, l, Some(&overrun.hints())).verdict,
            Verdict::Inconclusive(Pending::Thread { thread: 65, .. })
        ));

        let bits = vector(arch, (2, 33), 66, 33, Contract::exact_bits(), false);
        let (s, p, l) = bits.frames();
        assert_eq!((p, l), (a.frames().1, a.frames().2));
        assert!(matches!(
            verify(s, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Output(_))
        ));
    }
}

#[function(outputs(total, dot, through))]
fn reductions(
    x: Value<Real, 1>,
    weights: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>, Value<Real, 1>) {
    (x.sum(), (x * weights).sum(), x.prefix_sum())
}

fn accumulations(
    target: TargetArch,
    len: u32,
    trips: u32,
    bounded: bool,
    tol: Contract,
) -> Submission {
    let v = Tensor::f32([u64::from(len)]);
    let single = Tensor::f32([1]);
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let spec = reductions::freeze(
        reductions::Tensors {
            x: v.range(r),
            weights: if bounded { v.range(r) } else { v },
            total: single,
            dot: single,
            through: v,
        },
        tol,
    )
    .unwrap();
    build(&spec, Launch::scalar("accumulations", target), |k, op| {
        let (x, weights, prefix) = (k.rd()?, k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let weights = k.ld_param_u64(weights, op.ports().weights)?;
        let prefix = k.ld_param_u64(prefix, op.ports().through)?;
        let (iv, limit) = (k.r()?, k.r()?);
        let iv = k.mov_u32(iv, 0)?;
        let limit = k.mov_u32(limit, trips)?;
        let (total, dot, one) = (k.f32()?, k.f32()?, k.f32()?);
        let one = k.mov_f32(one, 0x3f80_0000)?;
        let a = k.mov_f32(total, 0)?;
        let b = k.mov_f32(dot, 0)?;
        let (_, ([], [a, b])) =
            k.while_lt_u32(iv, limit, 1, ([], [a, b]), |k, i, ([], [a, b])| {
                let (off, addr) = (k.rd()?, k.rd()?);
                let off = k.mul_wide_u32(off, i, 4)?;
                let (u, w) = (k.f32()?, k.f32()?);
                let p = k.add_u64(addr, x, off)?;
                let u = k.ld_global_f32(u, p)?;
                let p = k.add_u64(addr, weights, off)?;
                let w = k.ld_global_f32(w, p)?;
                let a = k.fma_rn_f32(total, u, one, a)?;
                let b = k.fma_rn_f32(dot, u, w, b)?;
                let p = k.add_u64(addr, prefix, off)?;
                k.st_global_f32(p, a)?;
                Ok(([], [a, b]))
            })?;
        let (left, right) = (k.rd()?, k.rd()?);
        let left = k.ld_param_u64(left, op.ports().total)?;
        let right = k.ld_param_u64(right, op.ports().dot)?;
        k.st_global_f32(right, b)?;
        k.st_global_f32(left, a)
    })
    .unwrap()
}

fn accumulation_decisions() {
    use verikernel_check::Pending;
    let empty = Tensor::f32([0]);
    let scalar = Tensor::f32([1]);
    assert!(matches!(
        reductions::freeze(
            reductions::Tensors {
                x: empty,
                weights: empty,
                total: scalar,
                dot: scalar,
                through: empty,
            },
            budget(-13)
        ),
        Err(verimath::Error::EmptyAxis { axis: 0 })
    ));
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let submit = |n, trips| accumulations(target, n, trips, true, budget(-13));
        for n in [1, 16, 17, 33] {
            let good = submit(n, n);
            let (_, work) = accepted(&good, false);
            assert!(work.expanded_nodes > 0);
        }
        let good = submit(17, 17);
        let (s, p, l) = good.frames();
        let short = submit(17, 16);
        let (_, q, _) = short.frames();
        assert!(matches!(verify(s, q, l, None).verdict,
            Verdict::Fail(Violation::MissingStore { cell, .. }) if cell.index == 16));
        let long = submit(17, 18);
        assert!(matches!(
            verify(s, long.frames().1, l, None).verdict,
            Verdict::Inconclusive(Pending::Execution(_))
        ));
        let unbounded = accumulations(target, 17, 17, false, budget(-13));
        let tight = accumulations(target, 17, 17, true, budget(-25));
        for other in [&unbounded, &tight] {
            assert_eq!((p, l), (other.frames().1, other.frames().2));
        }
        assert!(matches!(
            verify(unbounded.frames().0, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Execution(_))
        ));
        assert!(matches!(
            verify(tight.frames().0, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Output(_))
        ));
    }
}

#[function(outputs(y))]
fn seven_products(x: Value<Real, 1>) -> Value<Real, 1> {
    // Each of the seven matrices has sixteen columns of 1, 2, ..., 7 respectively.
    x + CoreDy { m: 7, e: 6 }
}

#[derive(Clone, Copy, PartialEq)]
enum Ring {
    Ordered,
    NoRelease,
    LostGeneration,
    OldDrain,
}

fn pipeline(target: TargetArch, mode: Ring) -> Submission {
    let t = Tensor::f32([32]);
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let spec = seven_products::freeze(
        seven_products::Tensors {
            x: t.range(r),
            y: t,
        },
        budget(2),
    )
    .unwrap();
    let launch = Launch {
        entry: "pipeline",
        target,
        grid: [1, 1, 1],
        block: [32, 1, 1],
    };
    build(&spec, launch, |k, op| {
        let (x, y, offset, ptr) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let y = k.ld_param_u64(y, op.ports().y)?;
        let (lane, base, a, b) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let lane = k.read_special(lane, SpecialReg::TidX)?;
        let offset = k.mul_wide_u32(offset, lane, 4)?;
        let addr = k.add_u64(ptr, x, offset)?;
        let (acc, generation, unit) = (k.f32()?, k.f32()?, k.f32()?);
        let acc = k.ld_global_f32(acc, addr)?;
        let one = k.mov_f32(unit, 0x3f80_0000)?;
        let first = k.mov_f32(generation, one)?;
        let reg = k.r()?;
        let ones = k.cvt_rn_bf16x2_f32(reg, one, one)?;
        let space = k.shared_b8(1024)?;
        let base = k.smem_base(base, space)?;
        let a = k.mad_lo_u32(a, lane, 16, base)?;
        let b = k.add_u32(b, a, 512)?;
        // Prologue publishes generation one. The same two program points
        // now each handle three different pairs of producer/reader epochs.
        k.stmatrix_x4_b16(a, [ones; 4], false)?;
        k.bar_sync()?;
        let (iv, end) = (k.r()?, k.r()?);
        let iv = k.mov_u32(iv, 0)?;
        let end = k.mov_u32(end, 3)?;
        let (_, ([], [_, acc])) = k.while_lt_u32(
            iv,
            end,
            1,
            ([], [first, acc]),
            |k, _, ([], [mut next, mut sum])| {
                let dst = [sum.reg(), k.f32()?, k.f32()?, k.f32()?];
                let regs = [k.r()?, k.r()?, k.r()?, k.r()?];
                for (produce, consume, publish) in
                    [(b, a, true), (a, b, mode != Ring::LostGeneration)]
                {
                    next = k.fma_rn_f32(generation, one, one, next)?;
                    let pack = k.r()?;
                    let pack = k.cvt_rn_bf16x2_f32(pack, next, next)?;
                    if publish {
                        k.stmatrix_x4_b16(produce, [pack; 4], false)?;
                    }
                    let tile = k.ldmatrix_x4_b16(regs, consume, false)?;
                    sum = k.mma_sync_bf16_m16n8k16(dst, tile, [ones; 2], [sum; 4])?[0];
                    if mode != Ring::NoRelease {
                        k.bar_sync()?;
                    }
                }
                Ok(([], [next, sum]))
            },
        )?;
        // Drain the last published row, not a different, still readable row.
        let src = if mode == Ring::OldDrain { b } else { a };
        let regs = [k.r()?, k.r()?, k.r()?, k.r()?];
        let dst = [acc.reg(), k.f32()?, k.f32()?, k.f32()?];
        let tile = k.ldmatrix_x4_b16(regs, src, false)?;
        let out = k.mma_sync_bf16_m16n8k16(dst, tile, [ones; 2], [acc; 4])?[0];
        let addr = k.add_u64(ptr, y, offset)?;
        k.hint(out).represents(op.math().y, [0]);
        k.st_global_f32(addr, out)
    })
    .unwrap()
}

fn ring_decisions() {
    use verikernel_check::{Pending, scalar::replay::Stop};
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let good = pipeline(target, Ring::Ordered);
        let (s, _, l) = good.frames();
        let (proof, _) = accepted(&good, false);
        let (guided, work) = accepted(&good, true);
        assert_eq!(proof.emit(), guided.emit());
        assert_eq!((work.issue, work.unresolved, work.reused), (None, None, 1));
        for mode in [Ring::NoRelease, Ring::LostGeneration, Ring::OldDrain] {
            let changed = pipeline(target, mode);
            let (other, q, launch) = changed.frames();
            assert_eq!((s, l), (other, launch));
            match verify(s, q, l, Some(&good.hints())).verdict {
                Verdict::Inconclusive(Pending::Warp {
                    first_thread: 0,
                    stop: Stop::Memory { .. },
                }) if mode == Ring::NoRelease => (),
                Verdict::Inconclusive(Pending::Output(_)) if mode != Ring::NoRelease => (),
                Verdict::Inconclusive(p) => panic!("unexpected pipeline obligation: {p:?}"),
                Verdict::Invalid(e) => panic!("malformed pipeline: {e:?}"),
                Verdict::Fail(e) => panic!("unexpected counterexample: {e:?}"),
                Verdict::Pass(_) => panic!("accepted a missing release or stale generation"),
            }
        }
    }
}

// The reference is row-major mathematics, not an unrolled copy of the
// physical XOR/FMA tree. Every coordinate receives the whole warp's sum.
#[function(outputs(partner, total))]
fn warp_row(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let i = x.indices();
    let lane = i.floor_mod(i.integer_like(32));
    let start = i - lane;
    let partner = x.at(start + (i.integer_like(31) - lane));
    let sum = x.at(start).fold(1..32, |j, acc| acc + x.at(start + j));
    (partner, sum)
}

fn butterflies(
    target: TargetArch,
    blocks: u32,
    width: u32,
    offset: u32,
    trips: u32,
    tol: Contract,
) -> Submission {
    let v = Tensor::f32([u64::from(blocks) * u64::from(width)]);
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let spec = warp_row::freeze(
        warp_row::Tensors {
            x: v.range(r),
            partner: v,
            total: v,
        },
        tol,
    )
    .unwrap();
    let launch = Launch {
        entry: "warp_row",
        target,
        grid: [u64::from(blocks), 1, 1],
        block: [width, 1, 1],
    };
    build(&spec, launch, |k, op| {
        let (x, left, right, off) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
        let x = k.ld_param_u64(x, op.ports().x)?;
        let left = k.ld_param_u64(left, op.ports().partner)?;
        let right = k.ld_param_u64(right, op.ports().total)?;
        let (ct, th, iv, end) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let cta = k.read_special(ct, SpecialReg::CtaIdX)?;
        let tid = k.read_special(th, SpecialReg::TidX)?;
        let id = k.mad_lo_u32(th, cta, width, tid)?;
        let off = k.mul_wide_u32(off, id, 4)?;
        let src = k.add_u64(x.reg(), x, off)?;
        let left = k.add_u64(left.reg(), left, off)?;
        let right = k.add_u64(right.reg(), right, off)?;
        let (total, other, one) = (k.f32()?, k.f32()?, k.f32()?);
        let mut sum = k.ld_global_f32(total, src)?;
        let one = k.mov_f32(one, 0x3f80_0000)?;
        let initial = k.shfl_bfly_f32(other, sum, offset)?;
        let iv = k.mov_u32(iv, 0)?;
        let end = k.mov_u32(end, trips)?;
        let (_, ([], [peer])) =
            k.while_lt_u32(iv, end, 1, ([], [initial]), |k, _, ([], [old])| {
                let exchanged = k.shfl_bfly_f32(old.reg(), old, offset)?;
                Ok(([], [exchanged]))
            })?;
        // The loop returns the last exchange, or the initial one for zero trips.
        k.hint(peer).represents(op.math().partner, [0]);
        k.st_global_f32(left, peer)?;
        for delta in [1, 2, 4, 8, 16] {
            let peer = k.shfl_bfly_f32(other, sum, delta)?;
            sum = k.fma_rn_f32(total, peer, one, sum)?;
        }
        k.st_global_f32(right, sum)
    })
    .unwrap()
}

// One mathematical contraction, independent of the lane, register, and load order.
#[function(outputs(y))]
fn product(a: Value<Real, 1>, b: Value<Real, 1>) -> Value<Real, 1> {
    ordered_product(a, b, 16, 16)
}

#[function(outputs(y))]
fn product32(a: Value<Real, 1>, b: Value<Real, 1>) -> Value<Real, 1> {
    ordered_product(a, b, 16, 32)
}

#[function(outputs(y))]
fn product17(a: Value<Real, 1>, b: Value<Real, 1>) -> Value<Real, 1> {
    ordered_product(a, b, 16, 17)
}

fn ordered_product<'m>(
    a: Value<'m, Real, 1>,
    b: Value<'m, Real, 1>,
    rows: u64,
    depth: i64,
) -> Value<'m, Real, 1> {
    let i = a.indices_in(rows * 8);
    let row = i.floor_div(i.integer_like(8)) * i.integer_like(depth);
    let col = i.floor_mod(i.integer_like(8)) * i.integer_like(depth);
    (a.at(row) * b.at(col)).fold(1..depth, |k, sum| sum + a.at(row + k) * b.at(col + k))
}

#[derive(Clone, Copy, Debug)]
enum TileLayout {
    Correct,
    SwapB,
    RepeatA,
    SwapOutputs,
    OmitTile,
    RepeatTile,
    WrongBTile,
    SwapAcc,
    ReverseTiles,
    DuplicateTail,
    Divergent,
}

fn contraction(target: TargetArch, layout: TileLayout, tol: Contract) -> Submission {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    let spec = product::freeze(
        product::Tensors {
            a: Tensor::f32([256]).range(r),
            b: Tensor::f32([128]).range(r),
            y: Tensor::f32([128]),
        },
        tol,
    )
    .unwrap();
    let launch = Launch {
        entry: "product",
        target,
        grid: [1; 3],
        block: [32, 1, 1],
    };
    build(&spec, launch, |k, op| {
        tiles(
            k,
            [op.ports().a, op.ports().b],
            op.ports().y,
            op.math().y,
            16,
            &[0],
            layout,
        )
    })
    .unwrap()
}

fn chained(target: TargetArch, depth: u32, layout: TileLayout, storage: Storage) -> Submission {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    let a = Tensor::new(storage, [16 * u64::from(depth)]).range(r);
    let b = Tensor::new(storage, [8 * u64::from(depth)]).range(r);
    let y = Tensor::new(storage, [128]);
    let launch = Launch {
        entry: "product",
        target,
        grid: [1; 3],
        block: [32, 1, 1],
    };
    let tol = budget(-7);
    match depth {
        32 => {
            let order = if matches!(layout, TileLayout::ReverseTiles) {
                [16, 0]
            } else {
                [0, 16]
            };
            let spec = product32::freeze(product32::Tensors { a, b, y }, tol).unwrap();
            build(&spec, launch, |k, op| {
                tiles(
                    k,
                    [op.ports().a, op.ports().b],
                    op.ports().y,
                    op.math().y,
                    depth,
                    &order,
                    layout,
                )
            })
            .unwrap()
        }
        17 => {
            let spec = product17::freeze(product17::Tensors { a, b, y }, tol).unwrap();
            build(&spec, launch, |k, op| {
                tiles(
                    k,
                    [op.ports().a, op.ports().b],
                    op.ports().y,
                    op.math().y,
                    depth,
                    &[0, 16],
                    layout,
                )
            })
            .unwrap()
        }
        _ => unreachable!(),
    }
}

fn element_bytes(storage: Storage) -> u32 {
    match storage {
        Storage::Bf16 => 2,
        Storage::F32 => 4,
        _ => unreachable!("unsupported matrix storage"),
    }
}

fn read_element<'k>(
    k: &mut verikernel::Kernel<'k>,
    storage: Storage,
    reg: verikernel::Reg<'k, RegF32>,
    addr: verikernel::Def<'k, Reg64>,
) -> verikernel::Result<verikernel::Def<'k, RegF32>> {
    match storage {
        Storage::Bf16 => k.ld_global_bf16_to_f32(reg, addr),
        Storage::F32 => k.ld_global_f32(reg, addr),
        _ => unreachable!("unsupported matrix storage"),
    }
}

fn write_element<'k>(
    k: &mut verikernel::Kernel<'k>,
    storage: Storage,
    addr: verikernel::Def<'k, Reg64>,
    value: verikernel::Def<'k, RegF32>,
) -> verikernel::Result<()> {
    match storage {
        Storage::Bf16 => k.st_global_f32_as_bf16(addr, value),
        Storage::F32 => k.st_global_f32(addr, value),
        _ => unreachable!("unsupported matrix storage"),
    }
}

// Pack a lane's K pair in each half of a 16-wide panel.
fn panel<'k>(
    k: &mut verikernel::Kernel<'k>,
    storage: Storage,
    base: verikernel::Def<'k, Reg64>,
    offset: verikernel::Def<'k, Reg64>,
) -> verikernel::Result<[Word<'k>; 2]> {
    let size = u64::from(element_bytes(storage));
    let (start, addr) = (k.rd()?, k.rd()?);
    let start = k.add_u64(start, base, offset)?;
    let (lo, hi) = (k.f32()?, k.f32()?);
    let mut pack = |at| -> verikernel::Result<_> {
        let p = k.add_u64_imm(addr, start, at)?;
        let low = read_element(k, storage, lo, p)?;
        let q = k.add_u64_imm(addr, p, size)?;
        let high = read_element(k, storage, hi, q)?;
        let word = k.r()?;
        k.cvt_rn_bf16x2_f32(word, high, low)
    };
    Ok([pack(0)?, pack(8 * size)?])
}

fn counted_product(
    target: TargetArch,
    storage: Storage,
    k_stride_bytes: u32,
    suggest: bool,
) -> Submission {
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: -3 },
        hi: CoreDy { m: 1, e: -3 },
    };
    let spec = product32::freeze(
        product32::Tensors {
            a: Tensor::new(storage, [16 * 32]).range(r),
            b: Tensor::new(storage, [8 * 32]).range(r),
            y: Tensor::new(storage, [128]),
        },
        budget(-7),
    )
    .unwrap();
    let launch = Launch {
        entry: "product",
        target,
        grid: [1; 3],
        block: [32, 1, 1],
    };
    build(&spec, launch, |k, op| {
        let storage = op.ports().a.storage();
        let width = element_bytes(storage);
        let (rb, ra, lower, bytes) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
        let b = k.ld_param_u64(rb, op.ports().b)?;
        let a = k.ld_param_u64(ra, op.ports().a)?;
        let (lane, group, index) = (k.r()?, k.r()?, k.r()?);
        let id = k.read_special(lane, SpecialReg::LaneId)?;
        let group = k.shr_u32(group, id, 2)?;
        let local = k.and_b32(lane, id, 3)?;
        let pair = k.shl_b32(lane, local, 1)?;
        let first = k.mad_lo_u32(index, group, 32, pair)?;
        let offset = k.mul_wide_u32(bytes, first, width)?;
        let b = k.add_u64(rb, b, offset)?;
        let top = k.add_u64(ra, a, offset)?;
        let bottom = k.add_u64_imm(lower, top, 8 * 32 * u64::from(width))?;

        let (iv, end) = (k.r()?, k.r()?);
        let iv = k.mov_u32(iv, 0)?;
        let end = k.mov_u32(end, 32)?;
        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
        let [p, q, r, s] = dst.map(|reg| k.mov_f32(reg, 0));
        let (_, ([], d)) =
            k.while_lt_u32(iv, end, 16, ([], [p?, q?, r?, s?]), |k, i, ([], d)| {
                let delta = k.rd()?;
                let delta = k.mul_wide_u32(delta, i, k_stride_bytes)?;
                // Load B first, then each A row in K order. Interleave rows for MMA.
                let b = panel(k, storage, b, delta)?;
                let [a0, a2] = panel(k, storage, top, delta)?;
                let [a1, a3] = panel(k, storage, bottom, delta)?;
                Ok(([], k.mma_sync_bf16_m16n8k16(dst, [a0, a1, a2, a3], b, d)?))
            })?;

        let y = k.ld_param_u64(rb, op.ports().y)?;
        let first = k.mad_lo_u32(index, group, 8, pair)?;
        let offset = k.mul_wide_u32(bytes, first, width)?;
        let y = k.add_u64(rb, y, offset)?;
        // Stage each live-out at a distinct post-loop definition for lane-zero hints.
        let out = k.f32()?;
        for (value, cell) in d.into_iter().zip([0, 1, 64, 65]) {
            let value = k.mov_f32(out, value)?;
            if suggest {
                k.hint(value).represents(op.math().y, [cell]);
            }
            let addr = k.add_u64_imm(ra, y, u64::from(width) * u64::from(cell))?;
            write_element(k, storage, addr, value)?;
        }
        Ok(())
    })
    .unwrap()
}

// Only the private assembly run creates this directory. Write the exact
// checked bytes, never a second lowering of the input or a patched module.
fn save_panel(kind: &str, storage: Storage, kernel: &verikernel_check::CheckedKernel<'_>) {
    if std::env::args().nth(1).as_deref() != Some("--assemble") {
        return;
    }
    let arch = match verikernel_format::read_launch(kernel.frames().2)
        .unwrap()
        .target_arch
    {
        TargetArch::Sm90 => "sm_90",
        TargetArch::Sm90a => "sm_90a",
        TargetArch::Sm120 => "sm_120",
        TargetArch::Sm120a => "sm_120a",
    };
    let path = format!("panels/{kind}.{storage:?}.{arch}.ptx");
    std::fs::write(path, kernel.emit()).unwrap();
}

fn counted_decisions(target: TargetArch, storage: Storage, unrolled: &Submission) {
    use verikernel_check::{
        Pending,
        scalar::{compare::Mismatch, outputs::Issue},
    };
    let plain = counted_product(target, storage, element_bytes(storage), false);
    let guided = counted_product(target, storage, element_bytes(storage), true);
    let (s, p, l) = plain.frames();
    assert_eq!(guided.frames(), (s, p, l));
    let (spec, program, launch) = unrolled.frames();
    assert_eq!((s, l), (spec, launch));
    assert_ne!(p, program);
    let (checked, _) = accepted(&plain, false);
    let (with_hints, work) = accepted(&guided, true);
    assert_eq!(work.reused, 4);
    assert_eq!(checked.emit(), with_hints.emit());
    save_panel("mma", storage, &checked);
    let ptx = std::str::from_utf8(checked.emit()).unwrap();
    assert_eq!(ptx.matches("mma.sync.").count(), 1);
    if storage == Storage::Bf16 {
        assert_eq!(ptx.matches("ld.global.b16").count(), 12);
        assert_eq!(ptx.matches("st.global.b16").count(), 4);
        assert!(!ptx.contains("ld.global.f32") && !ptx.contains("st.global.f32"));
    }
    let (before, after) = ptx
        .split_once("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
        .unwrap();
    let head = after
        .lines()
        .find_map(|line| line.trim().strip_prefix("bra ")?.strip_suffix(';'))
        .unwrap();
    assert!(
        before
            .lines()
            .any(|line| line.trim().strip_suffix(':') == Some(head))
    );

    // A zero byte stride issues both MMAs but covers the first 16 terms twice.
    let repeated = counted_product(target, storage, 0, true);
    let (spec, program, launch) = repeated.frames();
    assert_eq!((s, l), (spec, launch));
    assert_ne!(p, program);
    let pending = pending_projection(&repeated);
    assert!(
        matches!(pending, Pending::Output(Issue::Mismatch { cell, mismatch: Mismatch::IdealMismatch })
        if cell.buffer == 2 && cell.index == 0),
        "{target:?}: {pending:?}"
    );
}

fn tiles<'k>(
    k: &mut verikernel::Kernel<'k>,
    [a, b]: [verimath::Port<'k, verimath::Input, Real, 1>; 2],
    y: verimath::Port<'k, verimath::Output, Real, 1>,
    result: verimath::Reference<'k, Real, 1>,
    depth: u32,
    order: &[u64],
    layout: TileLayout,
) -> verikernel::Result<()> {
    let storage = a.storage();
    assert_eq!(storage, b.storage());
    assert_eq!(storage, y.storage());
    let width = element_bytes(storage);
    let size = u64::from(width);
    let (ra, rb, ry) = (k.rd()?, k.rd()?, k.rd()?);
    let a = k.ld_param_u64(ra, a)?;
    let b = k.ld_param_u64(rb, b)?;
    let y = k.ld_param_u64(ry, y)?;
    let (lane, group, pair, index) = (k.r()?, k.r()?, k.r()?, k.r()?);
    let lane = k.read_special(lane, SpecialReg::LaneId)?;
    let group = k.shr_u32(group, lane, 2)?;
    let local = k.and_b32(pair, lane, 3)?;
    let pair = k.shl_b32(pair, local, 1)?;

    // The quad selects an A row and a B column. Each lane supplies
    // adjacent K values in both halves of the contraction.
    let first = k.mad_lo_u32(index, group, depth, pair)?;
    let (offset, addr) = (k.rd()?, k.rd()?);
    let bytes = k.mul_wide_u32(offset, first, width)?;
    let a = k.add_u64(a.reg(), a, bytes)?;
    let b = k.add_u64(b.reg(), b, bytes)?;
    let (lo, hi) = (k.f32()?, k.f32()?);
    let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
    let zero = k.mov_f32(dst[0], 0)?;
    let mut d = [zero; 4];
    let stride = 8 * u64::from(depth);
    for (step, &start) in order.iter().enumerate() {
        let (mut ai, mut bi) = (start, start);
        if step == 1 {
            match layout {
                TileLayout::OmitTile => break,
                TileLayout::RepeatTile => (ai, bi) = (order[0], order[0]),
                TileLayout::WrongBTile => bi = order[0],
                TileLayout::SwapAcc => d.swap(0, 1),
                _ => {}
            }
        }
        let (mut a, mut b) = if depth == 17 && start == 16 {
            if matches!(layout, TileLayout::Divergent) {
                guarded_tail(k, storage, pair, a, b)
            } else {
                masked_tail(k, storage, pair, a, b, layout)
            }
        } else {
            let mut pack = |base, start: u64| -> verikernel::Result<_> {
                let p = k.add_u64_imm(addr, base, size * start)?;
                let low = read_element(k, storage, lo, p)?;
                let q = k.add_u64_imm(addr, p, size)?;
                let high = read_element(k, storage, hi, q)?;
                let word = k.r()?;
                k.cvt_rn_bf16x2_f32(word, high, low)
            };
            Ok((
                [
                    pack(a, ai)?,
                    pack(a, stride + ai)?,
                    pack(a, ai + 8)?,
                    pack(a, stride + ai + 8)?,
                ],
                [pack(b, bi)?, pack(b, bi + 8)?],
            ))
        }?;
        if matches!(layout, TileLayout::SwapB) {
            b.swap(0, 1);
        }
        if matches!(layout, TileLayout::RepeatA) {
            a[3] = a[1];
        }
        d = k.mma_sync_bf16_m16n8k16(dst, a, b, d)?;
    }
    // Lane zero's four results at the same definition, in reverse slot order.
    for (value, index) in d.into_iter().zip([0, 1, 64, 65]).rev() {
        k.hint(value).represents(result, [index]);
    }
    if matches!(layout, TileLayout::SwapOutputs) {
        d.swap(2, 3);
    }
    let first = k.mad_lo_u32(index, group, 8, pair)?;
    let bytes = k.mul_wide_u32(offset, first, width)?;
    let y = k.add_u64(y.reg(), y, bytes)?;
    for (value, cell) in d.into_iter().zip([0, 1, 64, 65]) {
        let out = k.add_u64_imm(addr, y, size * cell)?;
        write_element(k, storage, out, value)?;
    }
    Ok(())
}

type Word<'k> = verikernel::Def<'k, verikernel::Reg32>;

fn masked_tail<'k>(
    k: &mut verikernel::Kernel<'k>,
    storage: Storage,
    pair: Word<'k>,
    a: verikernel::Def<'k, Reg64>,
    b: verikernel::Def<'k, Reg64>,
    layout: TileLayout,
) -> verikernel::Result<([Word<'k>; 4], [Word<'k>; 2])> {
    // Each lane's base already includes pair. Address K=16 on every lane;
    // masking an out-of-bounds load afterwards would not make it legal.
    let (at, delta, pred) = (k.r()?, k.r()?, k.pred()?);
    let at = k.add_u32(at, pair, 16)?;
    let limit = if matches!(layout, TileLayout::DuplicateTail) {
        19
    } else {
        17
    };
    let active = k.setp_u32(pred, verikernel::CmpOp::Lt, at, limit)?;
    let delta = k.mov_u32(delta, 16)?;
    let delta = k.sub_u32(delta.reg(), delta, pair)?;
    let (off, addr) = (k.rd()?, k.rd()?);
    let bytes = k.mul_wide_u32(off, delta, element_bytes(storage))?;
    let (zero, value) = (k.f32()?, k.f32()?);
    let zero = k.mov_f32(zero, 0)?;
    let empty = k.r()?;
    let empty = k.cvt_rn_bf16x2_f32(empty, zero, zero)?;
    let mut low = |base, displacement| -> verikernel::Result<_> {
        let last = k.add_u64(addr, base, bytes)?;
        let last = k.add_u64_imm(addr, last, displacement)?;
        let x = read_element(k, storage, value, last)?;
        let x = k.selp_f32(value, x, zero, active)?;
        let slot = k.r()?;
        k.cvt_rn_bf16x2_f32(slot, zero, x)
    };
    Ok((
        [
            low(a, 0)?,
            low(a, u64::from(element_bytes(storage)) * 8 * 17)?,
            empty,
            empty,
        ],
        [low(b, 0)?, empty],
    ))
}

fn guarded_tail<'k>(
    k: &mut verikernel::Kernel<'k>,
    storage: Storage,
    pair: Word<'k>,
    a: verikernel::Def<'k, Reg64>,
    b: verikernel::Def<'k, Reg64>,
) -> verikernel::Result<([Word<'k>; 4], [Word<'k>; 2])> {
    // A zero- or one-trip loop gives typed live-outs at the join.
    // Only pair == 0 has even a low half in the last tile.
    let (iv, end) = (k.r()?, k.r()?);
    let iv = k.add_u32(iv, pair, 16)?;
    let end = k.mov_u32(end, 17)?;
    let (x, y, z) = (k.f32()?, k.f32()?, k.f32()?);
    let init = [k.mov_f32(x, 0)?, k.mov_f32(y, 0)?, k.mov_f32(z, 0)?];
    let (_, ([], lows)) = k.while_lt_u32(iv, end, 1, ([], init), |k, _, ([], mut values)| {
        let tmp = k.rd()?;
        for (v, (base, at)) in values.iter_mut().zip([(a, 16), (a, 8 * 17 + 16), (b, 16)]) {
            let p = k.add_u64_imm(tmp, base, u64::from(element_bytes(storage)) * at)?;
            *v = read_element(k, storage, v.reg(), p)?;
        }
        Ok(([], values))
    })?;
    let f = k.f32()?;
    let f = k.mov_f32(f, 0)?;
    let mut low = |v| {
        let word = k.r()?;
        k.cvt_rn_bf16x2_f32(word, f, v)
    };
    let zero = low(f)?;
    Ok((
        [low(lows[0])?, low(lows[1])?, zero, zero],
        [low(lows[2])?, zero],
    ))
}

fn pending_projection(candidate: &Submission) -> verikernel_check::Pending {
    let (s, p, l) = candidate.frames();
    let hints = candidate.hints();
    let check = |h| match verify(s, p, l, h).verdict {
        Verdict::Inconclusive(r) => r,
        Verdict::Fail(v) => panic!("unexpected violation: {v:?}"),
        Verdict::Invalid(e) => panic!("invalid: {e:?}"),
        Verdict::Pass(_) => panic!("unexpectedly accepted contraction"),
    };
    let pending = check(None);
    assert_eq!(pending, check(Some(&hints)));
    pending
}

fn checked_tiles(submission: &Submission) -> verikernel_check::CheckedKernel<'_> {
    let (plain, _) = accepted(submission, false);
    let (guided, work) = accepted(submission, true);
    assert_eq!(
        (work.issue, work.unresolved, work.discarded, work.reused),
        (None, None, None, 4)
    );
    let bytes = plain.emit();
    assert_eq!(bytes, guided.emit());
    let mma = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
    assert_eq!(std::str::from_utf8(&bytes).unwrap().matches(mma).count(), 2);
    plain
}

fn chained_decisions(target: TargetArch, storage: Storage) {
    use TileLayout::*;
    use verikernel_check::Pending;
    use verikernel_check::scalar::{compare::Mismatch, outputs::Issue, replay::Stop};
    let good = chained(target, 32, Correct, storage);
    counted_decisions(target, storage, &good);
    let (s, p, l) = good.frames();
    let plain = checked_tiles(&good);
    let reversed = chained(target, 32, ReverseTiles, storage);
    let (rs, rp, rl) = reversed.frames();
    assert_eq!((s, l), (rs, rl));
    assert_ne!(p, rp);
    let other = checked_tiles(&reversed);
    assert_ne!(plain.emit(), other.emit());
    for layout in [OmitTile, RepeatTile, WrongBTile, SwapAcc, SwapOutputs] {
        let bad = chained(target, 32, layout, storage);
        let (spec, program, launch) = bad.frames();
        assert_eq!((spec, launch), (s, l));
        assert_ne!(program, p);
        let pending = pending_projection(&bad);
        let expected = match layout {
            OmitTile | RepeatTile | SwapOutputs => matches!(pending,
                Pending::Output(Issue::Mismatch { cell, mismatch: Mismatch::IdealMismatch })
                    if cell.buffer == 2 && cell.index == if matches!(layout, SwapOutputs) { 64 } else { 0 }),
            WrongBTile | SwapAcc => matches!(pending,
                Pending::Warp { first_thread: 0, stop: Stop::Float { pc } }
                    if pc == bad.hints().observations[0].statement as usize),
            _ => unreachable!(),
        };
        assert!(expected, "{target:?} {layout:?}: {pending:?}");
    }
}

// In the negative control the zero- or one-trip loop diverges before any
// tail load. A common-PC proof must not ignore that branch.
fn guarded_tail_boundary(target: TargetArch, storage: Storage) {
    use verikernel_check::{Pending, scalar::replay::Stop};
    use verikernel_format::{lower_ptx, read_launch, read_program};
    use verikernel_model::ir::FlatPtxLine;
    let legal = chained(target, 17, TileLayout::Correct, storage);
    let masked = checked_tiles(&legal);
    assert_eq!(
        std::str::from_utf8(masked.emit())
            .unwrap()
            .matches("selp.f32")
            .count(),
        3
    );
    let (spec, program, launch) = legal.frames();
    let doubled = chained(target, 17, TileLayout::DuplicateTail, storage);
    let (s, p, l) = doubled.frames();
    assert_eq!((spec, launch), (s, l));
    assert_ne!(program, p);
    assert!(matches!(pending_projection(&doubled),
        Pending::Warp { first_thread: 0, stop: Stop::Float { pc } }
            if pc == doubled.hints().observations[0].statement as usize));
    let missing = chained(target, 17, TileLayout::OmitTile, storage);
    assert!(matches!(pending_projection(&missing),
        Pending::Output(verikernel_check::scalar::outputs::Issue::Mismatch { cell,
            mismatch: verikernel_check::scalar::compare::Mismatch::IdealMismatch })
            if cell.buffer == 2 && cell.index == 0));
    let tail = chained(target, 17, TileLayout::Divergent, storage);
    let (s, p, l) = tail.frames();
    assert_eq!((spec, launch), (s, l));
    assert_ne!(program, p);
    let module = lower_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap();
    let pc = module
        .lines
        .iter()
        .position(|line| matches!(line, FlatPtxLine::BranchIf { .. }))
        .unwrap();
    assert_eq!(
        pending_projection(&tail),
        Pending::Warp {
            first_thread: 0,
            stop: Stop::Control { pc }
        }
    );
}

fn contraction_decisions(measure: bool) {
    use TileLayout::*;
    use verikernel_check::Pending;
    use verikernel_check::scalar::{compare::Mismatch, outputs::Issue, replay::Stop};
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let good = contraction(target, Correct, budget(-8));
        let (s, p, l) = good.frames();
        let (plain, base) = accepted(&good, false);
        let (guided, work) = accepted(&good, true);
        let bytes = plain.emit();
        assert_eq!(bytes, guided.emit());
        assert_eq!(
            (work.issue, work.unresolved, work.discarded, work.reused),
            (None, None, None, 4)
        );
        let visits = |w: Work| w.dense_nodes + w.expanded_nodes + w.sparse_nodes;
        // More than the observed cells benefit: all other coordinates still
        // need a fresh proof but can share repeated indices within that proof.
        assert!(
            visits(work) < visits(base),
            "{target:?}: {base:?} vs {work:?}"
        );
        assert!(work.expanded_nodes * 128 < base.expanded_nodes * (128 - work.reused));
        if measure && target == TargetArch::Sm90a {
            println!("contraction projection work: without={base:?} with={work:?}");
            time_verification("contraction", &good);
        }
        let mut hints = good.hints();
        let mut rows = hints.observations.to_vec();
        rows[0].index = 64; // d[3] represents 65, not d[2]'s cell.
        hints.observations = &rows;
        let changed = verify(s, p, l, Some(&hints));
        assert_eq!(
            (changed.work.unresolved, changed.work.reused),
            (Some(rows[0]), 3)
        );
        let Verdict::Pass(checked) = changed.verdict else {
            panic!("wrong hint changed proof")
        };
        assert_eq!(bytes, checked.emit());
        let mut rejected = good.hints();
        let mut swapped = rejected.observations.to_vec();
        for row in &mut swapped {
            row.index ^= 1;
        }
        rejected.observations = &swapped;
        let other = verify(s, p, l, Some(&rejected));
        let first = swapped.iter().min_by_key(|row| row.result.id).copied();
        assert_eq!((other.work.unresolved, other.work.reused), (first, 0));
        assert_eq!(
            (other.work.dense_nodes, other.work.expanded_nodes),
            (base.dense_nodes, base.expanded_nodes)
        );
        let Verdict::Pass(replayed) = other.verdict else {
            panic!("bad rows blocked replay")
        };
        assert_eq!(bytes, replayed.emit());
        let mma = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
        assert_eq!(std::str::from_utf8(&bytes).unwrap().matches(mma).count(), 1);

        for (layout, exponent) in [
            (SwapB, -8),
            (RepeatA, -8),
            (SwapOutputs, -8),
            (Correct, -25),
        ] {
            let other = contraction(target, layout, budget(exponent));
            let (spec, program, launch) = other.frames();
            assert_eq!(l, launch);
            if matches!(layout, Correct) {
                assert_eq!(p, program);
                assert_ne!(s, spec);
            } else {
                assert_eq!(s, spec);
                assert_ne!(p, program);
            }
            // All four results name the same MMA in this straight-line program.
            let hints = other.hints();
            let mma_pc = hints.observations[0].statement;
            for h in [None, Some(&hints)] {
                let pending = match verify(spec, program, launch, h).verdict {
                    Verdict::Inconclusive(r) => r,
                    Verdict::Fail(v) => panic!("unexpected violation: {v:?}"),
                    Verdict::Invalid(e) => panic!("invalid: {e:?}"),
                    Verdict::Pass(_) => panic!("accepted {target:?} {layout:?} at 2^{exponent}"),
                };
                let expected = match layout {
                    SwapB | RepeatA => matches!(pending,
                        Pending::Warp { first_thread: 0, stop: Stop::Float { pc } }
                            if pc as usize == mma_pc as usize),
                    SwapOutputs => matches!(pending,
                        Pending::Output(Issue::Mismatch { cell, mismatch: Mismatch::IdealMismatch })
                            if cell.buffer == 2 && cell.index == 64),
                    Correct => matches!(pending,
                        Pending::Output(Issue::Mismatch { cell, mismatch: Mismatch::InsufficientBound })
                            if cell.buffer == 2 && cell.index == 0),
                    _ => unreachable!(),
                };
                assert!(expected, "{target:?} {layout:?}: {pending:?}");
            }
        }
        for storage in [Storage::F32, Storage::Bf16] {
            chained_decisions(target, storage);
            guarded_tail_boundary(target, storage);
        }
    }
}

fn warp_decisions() {
    use verikernel_check::Pending;
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let run = |blocks, width, offset, trips| {
            butterflies(target, blocks, width, offset, trips, budget(-10))
        };
        for (blocks, width, trips) in [(1, 32, 0), (1, 64, 2), (2, 32, 4)] {
            let good = run(blocks, width, 31, trips);
            let (a, _) = accepted(&good, false);
            let (b, work) = accepted(&good, true);
            assert_eq!(work.reused, 1);
            assert_eq!(a.emit(), b.emit());
            assert!(
                a.emit()
                    .windows(b"shfl.sync.bfly.b32".len())
                    .any(|w| w == b"shfl.sync.bfly.b32")
            );
        }
        let good = run(1, 32, 31, 2);
        let (s, p, l) = good.frames();
        for wrong in [run(1, 32, 30, 2), run(1, 32, 31, 1)] {
            let (other, q, launch) = wrong.frames();
            assert_eq!((s, l), (other, launch));
            let hints = wrong.hints();
            for hints in [None, Some(&hints)] {
                let report = verify(s, q, l, hints);
                assert!(matches!(
                    report.verdict,
                    Verdict::Inconclusive(Pending::Output(_))
                ));
                assert_eq!(report.work.unresolved.is_some(), hints.is_some());
            }
        }
        let tight = butterflies(target, 1, 32, 31, 2, budget(-25));
        assert_eq!((p, l), (tight.frames().1, tight.frames().2));
        assert!(matches!(
            verify(tight.frames().0, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Output(_))
        ));
        // Two partial CTAs do not make one physical warp. Nor can a tail
        // borrow 31 members from the next CTA when the total is divisible by 32.
        for (blocks, width) in [(2, 16), (1, 33), (2, 48)] {
            let short = run(blocks, width, 31, 2);
            let (s, p, l) = short.frames();
            assert!(matches!(verify(s, p, l, None).verdict,
                Verdict::Inconclusive(Pending::PartialWarp { width: n }) if n == width));
        }
        // Separate preflight exhaustion from participation. Keep the same
        // 1,056 lanes and shorten the body to reach the second gate.
        use verikernel_check::scalar::{Limit, PrepareError};
        let large = run(32, 33, 31, 2);
        let (s, p, l) = large.frames();
        assert!(matches!(
            verify(s, p, l, None).verdict,
            Verdict::Inconclusive(Pending::Preparation(PrepareError::WorkLimit(
                Limit::Projection
            )))
        ));
        let v = Tensor::f32([1056]);
        let r = CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        };
        let op = warp_row::freeze(
            warp_row::Tensors {
                x: v.range(r),
                partner: v,
                total: v,
            },
            budget(-10),
        )
        .unwrap();
        let short = build(
            &op,
            Launch {
                entry: "warp_row",
                target,
                grid: [32, 1, 1],
                block: [33, 1, 1],
            },
            |k, _| {
                let f = k.f32()?;
                let src = k.mov_f32(f, 0)?;
                k.shfl_bfly_f32(f, src, 31)?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(s, short.frames().0);
        assert!(matches!(
            verify(s, short.frames().1, short.frames().2, None).verdict,
            Verdict::Inconclusive(Pending::PartialWarp { width: 33 })
        ));
    }
}

#[function(outputs(y))]
fn exchange_result(x: Value<Real, 1>) -> Value<Real, 1> {
    x + CoreDy { m: 1, e: 4 }
}

// Repeated provider addresses still cost a search. In particular, 64
// disjoint stores followed by 300 x4 reads of the last row would scan
// 19,660,800 entries on a single warp without a launch-wide guard.
fn row_work() {
    use verikernel_check::{Pending, scalar::replay::Stop};
    let run = |blocks: u32, stores: u32, reads: u32, cyclic: bool| {
        let v = Tensor::f32([u64::from(blocks) * 32]);
        let r = CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        };
        let spec = exchange_result::freeze(
            exchange_result::Tensors {
                x: v.range(r),
                y: v,
            },
            budget(-10),
        )
        .unwrap();
        let launch = Launch {
            entry: "rows",
            target: TargetArch::Sm90a,
            grid: [u64::from(blocks), 1, 1],
            block: [32, 1, 1],
        };
        build(&spec, launch, |k, op| {
            let (base, row, lane, cta, idx, last, pair) =
                (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
            let (x, y, off) = (k.rd()?, k.rd()?, k.rd()?);
            let (seed, one) = (k.f32()?, k.f32()?);
            let x = k.ld_param_u64(x, op.ports().x)?;
            let y = k.ld_param_u64(y, op.ports().y)?;
            let lane = k.read_special(lane, SpecialReg::LaneId)?;
            let cta = k.read_special(cta, SpecialReg::CtaIdX)?;
            let index = k.mad_lo_u32(idx, cta, 32, lane)?;
            let off = k.mul_wide_u32(off, index, 4)?;
            let x = k.add_u64(x.reg(), x, off)?;
            let y = k.add_u64(y.reg(), y, off)?;
            let seed = k.ld_global_f32(seed, x)?;
            let one = k.mov_f32(one, 0x3f80_0000)?;
            let pair = k.cvt_rn_bf16x2_f32(pair, one, one)?;
            let tile = k.shared_b8(512 * stores)?;
            let base = k.smem_base(base, tile)?;
            let mut addr = k.mad_lo_u32(row, lane, 16, base)?;
            for i in 0..stores {
                if i != 0 {
                    addr = k.add_u32(row, addr, 512)?;
                }
                k.stmatrix_x4_b16(addr, [pair; 4], false)?;
            }
            k.bar_sync()?;
            let last = k.add_u32(last, base, 512 * stores - 16)?;
            let dst = [k.r()?, k.r()?, k.r()?, k.r()?];
            if cyclic {
                let (iv, limit) = (k.r()?, k.r()?);
                let iv = k.mov_u32(iv, 0)?;
                let limit = k.mov_u32(limit, reads - 1)?;
                k.while_lt_u32(iv, limit, 1, ([], []), |k, _, _| {
                    let local = [k.r()?, k.r()?, k.r()?, k.r()?];
                    k.ldmatrix_x4_b16(local, last, false)?;
                    Ok(([], []))
                })?;
            } else {
                for _ in 1..reads {
                    k.ldmatrix_x4_b16(dst, last, false)?;
                }
            }
            let tile = k.ldmatrix_x4_b16(dst, last, false)?;
            let out = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
            let d = k.mma_sync_bf16_m16n8k16(out, tile, [tile[0], tile[1]], [seed; 4])?;
            k.st_global_f32(y, d[0])
        })
        .unwrap()
    };
    for (blocks, stores, reads, cyclic) in
        [(1, 64, 300, false), (1, 64, 300, true), (2, 32, 33, true)]
    {
        let exact = run(blocks, stores, 128 / blocks - stores, cyclic);
        accepted(&exact, false);
        let over = run(blocks, stores, reads, cyclic);
        let pending = pending_projection(&over);
        assert!(
            matches!(pending, Pending::Warp {first_thread, stop: Stop::RowLimit {
            used:4096,requested:32,..}} if first_thread==u64::from(blocks-1)*32),
            "{pending:?}"
        );
    }
}

// In each guarded-barrier trial the innermost conditional before bar.sync
// selects its arm, not the earlier producer branch or the loop condition.
fn barrier_guard(candidate: &Submission) -> usize {
    use verikernel_format::{lower_ptx, read_launch, read_program};
    use verikernel_model::ir::FlatPtxLine;
    let (_, p, l) = candidate.frames();
    let m = lower_ptx(&read_launch(l).unwrap(), &read_program(p).unwrap()).unwrap();
    let barrier = m
        .lines
        .iter()
        .position(|line| {
            matches!(
                line,
                FlatPtxLine::Inst {
                    inst: KernelInst::BarSync
                }
            )
        })
        .unwrap();
    m.lines[..barrier]
        .iter()
        .rposition(|line| matches!(line, FlatPtxLine::BranchIf { .. }))
        .unwrap()
}

fn exchange_decisions() {
    use verikernel_check::{
        Pending,
        scalar::{compare::Mismatch, outputs::Issue, replay::Stop},
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Exchange {
        Once,
        Released,
        EarlyReuse,
        NoBarrier,
        ReaderOnlyBarrier,
        NoRows,
        AliasedRows,
        Corrupt,
    }
    use Exchange::*;

    let v = Tensor::f32([32]);
    let r = CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let spec = exchange_result::freeze(
        exchange_result::Tensors {
            x: v.range(r),
            y: v,
        },
        budget(-10),
    )
    .unwrap();
    for target in [
        TargetArch::Sm90,
        TargetArch::Sm90a,
        TargetArch::Sm120,
        TargetArch::Sm120a,
    ] {
        let submit = |case| {
            let launch = Launch {
                entry: "exchange",
                target,
                grid: [1; 3],
                block: [64, 1, 1],
            };
            build(&spec, launch, |k, op| {
                let tile = k.shared_b8(512)?;
                let (base, row, lane, tid, pred) = (k.r()?, k.r()?, k.r()?, k.r()?, k.pred()?);
                let base = k.smem_base(base, tile)?;
                let lane = k.read_special(lane, SpecialReg::LaneId)?;
                let row = k.mad_lo_u32(row, lane, 16, base)?;
                let tid = k.read_special(tid, SpecialReg::TidX)?;
                let producer = k.setp_u32(pred, verikernel::CmpOp::Lt, tid, 32)?;

                // Only top-level definitions are observable. Name the seed,
                // not the result of the MMA inside the reader's branch.
                let (x, off, seed) = (k.rd()?, k.rd()?, k.f32()?);
                let x = k.ld_param_u64(x, op.ports().x)?;
                let off = k.mul_wide_u32(off, lane, 4)?;
                let src = k.add_u64(x.reg(), x, off)?;
                let c = k.ld_global_f32(seed, src)?;
                k.hint(c).represents(op.math().x, [0]);

                k.if_else(
                    producer,
                    |k| {
                        let (f, p) = (k.f32()?, k.r()?);
                        let value = if case == Corrupt { 0.5f32 } else { 1.0f32 };
                        let f = k.mov_f32(f, value.to_bits())?;
                        let packed = k.cvt_rn_bf16x2_f32(p, f, f)?;
                        if case != NoRows {
                            let addr = if case == AliasedRows { base } else { row };
                            k.stmatrix_x4_b16(addr, [packed; 4], false)?;
                        }
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
                if !matches!(case, NoBarrier | ReaderOnlyBarrier) {
                    k.bar_sync()?;
                }
                k.if_else(
                    producer,
                    |_| Ok(()),
                    |k| {
                        if case == ReaderOnlyBarrier {
                            k.bar_sync()?;
                        }
                        let words = [k.r()?, k.r()?, k.r()?, k.r()?];
                        let a = k.ldmatrix_x4_b16(words, row, false)?;
                        let dst = [k.f32()?, k.f32()?, k.f32()?, k.f32()?];
                        let d = k.mma_sync_bf16_m16n8k16(dst, a, [a[0], a[1]], [c; 4])?;
                        let y = k.rd()?;
                        let y = k.ld_param_u64(y, op.ports().y)?;
                        let out = k.add_u64(y.reg(), y, off)?;
                        k.st_global_f32(out, d[0])
                    },
                )?;

                // The two reuse schedules differ only by reader release.
                if case == Released {
                    k.bar_sync()?;
                }
                if matches!(case, Released | EarlyReuse) {
                    k.if_else(
                        producer,
                        |k| {
                            let (f, p) = (k.f32()?, k.r()?);
                            let two = k.mov_f32(f, 2f32.to_bits())?;
                            let packed = k.cvt_rn_bf16x2_f32(p, two, two)?;
                            k.stmatrix_x4_b16(row, [packed; 4], false)
                        },
                        |_| Ok(()),
                    )?;
                }
                Ok(())
            })
            .unwrap()
        };

        let good = submit(Once);
        let (s, _, l) = good.frames();
        for case in [
            NoBarrier,
            ReaderOnlyBarrier,
            NoRows,
            AliasedRows,
            Corrupt,
            EarlyReuse,
        ] {
            let wrong = submit(case);
            let (spec, p, launch) = wrong.frames();
            assert_eq!((spec, launch), (s, l));
            let reader_guard = (case == ReaderOnlyBarrier).then(|| barrier_guard(&wrong));
            let hints = wrong.hints();
            for h in [None, Some(&hints)] {
                let Verdict::Inconclusive(reason) = verify(s, p, l, h).verdict else {
                    panic!("{target:?} {case:?}: expected an incomplete CTA check");
                };
                let expected = match case {
                    ReaderOnlyBarrier => matches!(
                        reason,
                        Pending::Warp {
                            first_thread: 32,
                            stop: Stop::Control { pc },
                        } if Some(pc) == reader_guard
                    ),
                    AliasedRows => matches!(
                        reason,
                        Pending::Warp {
                            first_thread: 0,
                            stop: Stop::Memory { .. },
                        }
                    ),
                    NoBarrier | NoRows | EarlyReuse => matches!(
                        reason,
                        Pending::Warp {
                            first_thread: 32,
                            stop: Stop::Memory { .. },
                        }
                    ),
                    Corrupt => matches!(reason, Pending::Output(Issue::Mismatch {
                        cell, mismatch: Mismatch::IdealMismatch,
                    }) if cell.buffer == 1 && cell.index == 0),
                    Once | Released => unreachable!(),
                };
                assert!(expected, "{target:?} {case:?}: {reason:?}");
            }
        }

        for (candidate, reuse) in [(&good, false), (&submit(Released), true)] {
            assert_eq!((candidate.frames().0, candidate.frames().2), (s, l));
            let (plain, _) = accepted(candidate, false);
            let (guided, work) = accepted(candidate, true);
            assert_eq!(plain.emit(), guided.emit());
            assert!(work.issue.is_none() && work.unresolved.is_none() && work.sparse_nodes > 0);
            let ptx = std::str::from_utf8(plain.emit()).unwrap();
            assert!(
                ptx.lines()
                    .any(|line| line.trim().starts_with(".shared .align 16 .b8 ")
                        && line.ends_with("[512];"))
            );
            let store = "stmatrix.sync.aligned.m8n8.x4.shared.b16";
            let load = "ldmatrix.sync.aligned.m8n8.x4.shared.b16";
            let mma = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
            let mut ops = ptx
                .split_ascii_whitespace()
                .filter(|word| ["bar.sync", store, load, mma].contains(word));
            assert!(ops.by_ref().take(4).eq([store, "bar.sync", load, mma]));
            if reuse {
                assert!(ops.by_ref().take(2).eq(["bar.sync", store]));
            }
            assert_eq!(ops.next(), None);
        }
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--assemble") {
        transfer::assemble_controls();
        causal::assemble_controls();
    }
    decisions();
    special_functions();
    warpgroup::decisions();
    exchange_decisions();
    row_work();
    grid_decisions();
    control_decisions();
    recurrences();
    ring_decisions();
    accumulation_decisions();
    let measure = std::env::args().nth(1).as_deref() == Some("--measure");
    contraction_decisions(measure);
    warp_decisions();
    compare_work(measure);
    let at = |m| {
        let x = CoreDy { m, e: 0 };
        CoreValueRange { lo: x, hi: x }
    };
    assert!(inverse_sqrt_rounds_to(at(128), 0x3db504f3));
    assert!(!inverse_sqrt_rounds_to(at(128), 0x3db504f2));
    assert!(inverse_log_rounds_to(at(2), 0x3fb8aa3b, 9));
    assert!(!inverse_log_rounds_to(at(2), 0x3fb8aa3b, 3));
    let ptr = |id, name: &[u8]| CoreParamDecl {
        param_id: id,
        name: name.to_vec(),
        kind: CoreParamKind::Ptr { buf_id: id },
    };
    let launch = CoreLaunch {
        entry_name: b"copy".to_vec(),
        target_arch: TargetArch::Sm90a,
        block: [1; 3],
        grid: [DimExpr::Const { val: 1 }; 3],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 0,
        maxnreg: None,
        params: vec![ptr(0, b"src"), ptr(1, b"dst")],
        tensor_maps: vec![],
        shared_regions: vec![],
    };
    let stmt = |site_id, inst| KernelStmt::Inst { site_id, inst };
    let src = Reg64 { id: 0 };
    let dst = Reg64 { id: 1 };
    let word = RegF32 { id: 0 };
    let program = KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 2,
        reg_f_count: 1,
        body: vec![
            stmt(
                0,
                KernelInst::LoadParamU64 {
                    dst_rd: src,
                    param_id: 0,
                },
            ),
            stmt(
                1,
                KernelInst::LoadParamU64 {
                    dst_rd: dst,
                    param_id: 1,
                },
            ),
            stmt(
                2,
                KernelInst::LdGlobalF32 {
                    dst_f: word,
                    addr_rd: src,
                },
            ),
            stmt(
                3,
                KernelInst::StGlobalF32 {
                    addr_rd: dst,
                    val_f: word,
                },
            ),
        ],
    };
    let mut bytes = encode_ptx(&launch, &program).unwrap();
    assert_eq!(
        bytes,
        concat!(
            ".version 8.7\n.target sm_90a\n.address_size 64\n",
            ".visible .entry copy(.param .u64 src, .param .u64 dst)\n{\n",
            "    .reg .b64 %rd<2>;\n    .reg .f32 %f<1>;\n",
            "    ld.param.u64 %rd0, [src];\n    ld.param.u64 %rd1, [dst];\n",
            "    ld.global.f32 %f0, [%rd0];\n    st.global.f32 [%rd1], %f0;\n",
            "    ret;\n}\n",
        )
        .as_bytes()
    );
    assert!(bind_ptx(&launch, &program, &bytes).unwrap().is_some());
    bytes.push(b'\n');
    assert!(bind_ptx(&launch, &program, &bytes).unwrap().is_none());
    println!("Ordinary Rust consumer OK: typed verification, emission, witnesses and byte binding");
}
