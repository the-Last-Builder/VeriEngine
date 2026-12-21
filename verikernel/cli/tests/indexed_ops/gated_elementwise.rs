//! The sigmoid-weighted gate uses an exponential with a nonpositive
//! argument. The reference keeps the original definition of SiLU.
use super::*;
use verikernel::{Constant, Source};

#[function(outputs(out))]
fn gated_elementwise(
    gate: Value<Real, 2>,
    value: Value<Real, 2>,
    rows: Value<Int, 0>,
) -> Value<Real, 2> {
    let _ = rows;
    let domain = gate.domain([gate.axis(0), gate.axis(1)]);
    let one = domain.dyadic(CoreDy { m: 1, e: 0 });
    (gate / ((-gate).exp() + one)) * value
}

fn gated(target: TargetArch, abs: CoreDy, shift: f32) -> Submission {
    let t = Tensor::bf16([1, 12288]).with_dim(0, ROWS);
    let op = gated_elementwise::freeze(
        gated_elementwise::Tensors {
            gate: t.range(UNIT),
            value: t.range(UNIT),
            rows: Tensor::dim_u32(ROWS),
            out: t,
        },
        contract(abs, ZERO),
    )
    .unwrap();
    let grid = [DimExpr::Const { val: 96 }, ROW_COUNT, ONE];
    let launch = LaunchConfig::new("gated_elementwise", target, grid, [128, 1, 1]);
    build(&op, launch, |k, op| {
        let p = op.ports();
        let (a, b, c) = (k.rd()?, k.rd()?, k.rd()?);
        let gate = k.ld_param_u64(a, p.gate)?;
        let value = k.ld_param_u64(b, p.value)?;
        let out = k.ld_param_u64(c, p.out)?;
        let (x, y, i) = (k.r()?, k.r()?, k.r()?);
        let x = k.read_special(x, SpecialReg::CtaIdX)?;
        let y = k.read_special(y, SpecialReg::CtaIdY)?;
        let i = k.read_special(i, SpecialReg::TidX)?;
        let col = k.mad_lo_u32(i.reg(), x, 128, i)?;
        let index = k.mad_lo_u32(i.reg(), y, 12288, col)?;
        let off = k.rd()?;
        let off = k.mul_wide_u32(off, index, 2)?;
        let gate = k.add_u64(a, gate, off)?;
        let value = k.add_u64(b, value, off)?;
        let out = k.add_u64(c, out, off)?;
        let (f, g, z) = (k.f32()?, k.f32()?, k.f32()?);
        let gate = k.ld_global_bf16_to_f32(f, gate)?;
        let value = k.ld_global_bf16_to_f32(g, value)?;
        let zero = k.mov_f32(z, 0)?;
        // p = max(x, 0), t = x - 2p = -|x|. Then SiLU(x) = p + t exp(t)/(1 + exp(t)).
        let pos = k.max_f32(z, gate, zero)?;
        let (r, v) = (k.f32()?, k.f32()?);
        let minus_two = k.mov_f32(r, (-2.0_f32).to_bits())?;
        let t = k.fma_rn_f32(f, pos, minus_two, gate)?;
        let log2e = Source::Rounded {
            value: Constant::InvLog { n: 2 },
            bits: 0x3fb8_aa3b,
        };
        let scaled = k.mul_rn_f32(r, t, log2e)?;
        let e = k.ex2_approx_ftz_f32(r, scaled)?;
        let one = k.mov_f32(v, shift.to_bits())?;
        let mass = k.add_rn_f32(v, e, one)?;
        let inv = k.rcp_approx_ftz_f32(v, mass)?;
        let ratio = k.mul_rn_f32(v, e, inv)?;
        let active = k.fma_rn_f32(f, t, ratio, pos)?;
        let product = k.mul_rn_f32(f, active, value)?;
        k.st_global_f32_as_bf16(out, product)
    })
    .unwrap()
}

#[test]
fn gated_product() {
    for target in TARGETS {
        package(
            target,
            gated(target, CoreDy { m: 1, e: -7 }, 1.0),
            &[
                "max.f32",
                "fma.rn.f32",
                "ex2.approx.ftz.f32",
                "rcp.approx.ftz.f32",
                "fma.rn.f32",
                "mul.rn.f32",
                "cvt.rn.bf16.f32",
            ],
        );
    }
}

#[test]
fn rejects_insufficient_rounding_budget() {
    for target in TARGETS {
        let reference = gated(target, CoreDy { m: 1, e: -7 }, 1.0);
        for bound in [ZERO, CoreDy { m: 255, e: -15 }] {
            reject_contract(&reference, gated(target, bound, 1.0));
        }
    }
}

#[test]
fn accepts_equivalent_and_larger_rounding_budgets() {
    for target in TARGETS {
        let reference = gated(target, CoreDy { m: 1, e: -7 }, 1.0);
        let checked = certified(&reference);
        for bound in [CoreDy { m: 2, e: -8 }, CoreDy { m: 1, e: -6 }] {
            let wider = gated(target, bound, 1.0);
            assert_eq!(certified(&wider).emit(), checked.emit());
        }
    }
}

#[test]
fn rejects_wrong_denominator() {
    for target in TARGETS {
        let budget = CoreDy { m: 1, e: -7 };
        let reference = gated(target, budget, 1.0);
        reject_program(&reference, gated(target, budget, 0.5));
    }
}
