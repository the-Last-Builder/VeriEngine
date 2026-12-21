//! Weighted root-mean-square normalization on one warp per row.
use super::*;
use verikernel::RegF32;

const EPS: CoreDy = CoreDy { m: 1, e: -16 };
const REL: CoreDy = CoreDy { m: 65, e: -14 };

fn normalize<'m>(
    x: Value<'m, Real, 2>,
    weight: Value<'m, Real, 1>,
    residual: Option<Value<'m, Real, 2>>,
) -> Value<'m, Real, 2> {
    let d = x.domain([x.axis(0), x.axis(1)]);
    let row = d.coord(0);
    let col = d.coord(1);
    let input = |i| {
        let a = x.gather([row, i]);
        if let Some(r) = residual {
            a + r.gather([row, i])
        } else {
            a
        }
    };
    let n = x.const_axis(1).unwrap();
    let sum = d.sum_over(d.int(n as i64), |i| {
        let v = input(i);
        v * v
    });
    let scale = d.dyadic(CoreDy {
        m: 1,
        e: -i64::from(n.ilog2()),
    });
    let factor = (sum * scale + d.dyadic(EPS)).rsqrt();
    input(col) * factor * weight.gather([col])
}

#[function(outputs(out))]
fn row_normalize(x: Value<Real, 2>, weight: Value<Real, 1>, rows: Value<Int, 0>) -> Value<Real, 2> {
    let _ = rows;
    normalize(x, weight, None)
}

#[function(outputs(out))]
fn add_normalize(
    x: Value<Real, 2>,
    weight: Value<Real, 1>,
    residual: Value<Real, 2>,
    rows: Value<Int, 0>,
) -> Value<Real, 2> {
    let _ = rows;
    normalize(x, weight, Some(residual))
}

fn read<'k>(k: &mut Kernel<'k>, ptr: Def<'k, Reg64>, i: Def<'k, Reg32>) -> Result<Def<'k, RegF32>> {
    let addr = address(k, ptr, i, 2)?;
    let reg = k.f32()?;
    k.ld_global_bf16_to_f32(reg, addr)
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Original,
    MissingRefinement,
    RepeatedPartner,
}

fn emit<'k>(
    k: &mut Kernel<'k>,
    x: Def<'k, Reg64>,
    weight: Def<'k, Reg64>,
    residual: Option<Def<'k, Reg64>>,
    out: Def<'k, Reg64>,
    width: u32,
    variant: Variant,
) -> Result<()> {
    let (row, lane, end) = (k.r()?, k.r()?, k.r()?);
    let row = k.read_special(row, SpecialReg::CtaIdY)?;
    let col = k.read_special(lane, SpecialReg::TidX)?;
    let end = k.mov_u32(end, width)?;
    let acc = k.f32()?;
    let zero = k.mov_f32(acc, 0)?;
    let input = |k: &mut Kernel<'k>, i| {
        let v = read(k, x, i)?;
        if let Some(r) = residual {
            let other = read(k, r, i)?;
            k.add_rn_f32(v.reg(), v, other)
        } else {
            Ok(v)
        }
    };
    let (_, (_, [mut sum])) = k.while_lt_u32(col, end, 32, ([], [zero]), |k, col, ([], [a])| {
        let i = k.r()?;
        let index = k.mad_lo_u32(i, row, width, col)?;
        let v = input(k, index)?;
        let next = k.fma_rn_f32(a.reg(), v, v, a)?;
        Ok(([], [next]))
    })?;
    let tmp = k.f32()?;
    for offset in [1, 2, 4, 8, 16] {
        let offset = if variant == Variant::RepeatedPartner && offset == 16 {
            8
        } else {
            offset
        };
        let partner = k.shfl_bfly_f32(tmp, sum, offset)?;
        sum = k.add_rn_f32(acc, sum, partner)?;
    }
    let mean = k.mul_rn_f32(acc, sum, (1.0_f32 / width as f32).to_bits())?;
    let eps = k.mov_f32(tmp, (1.0_f32 / 65536.0).to_bits())?;
    let shifted = k.add_rn_f32(acc, mean, eps)?;
    let y = k.rsqrt_approx_ftz_f32(tmp, shifted)?;
    let y = if variant != Variant::MissingRefinement {
        // y + y * (1/2 - (y/2) * (shifted * y)).
        let (a, b) = (k.f32()?, k.f32()?);
        let half = k.mov_f32(a, 0.5_f32.to_bits())?;
        let minus = k.mul_rn_f32(b, y, (-0.5_f32).to_bits())?;
        let product = k.mul_rn_f32(acc, shifted, y)?;
        let delta = k.fma_rn_f32(a, minus, product, half)?;
        k.fma_rn_f32(tmp, y, delta, y)?
    } else {
        y
    };
    let col = k.read_special(lane, SpecialReg::TidX)?;
    k.while_lt_u32(col, end, 32, ([], []), |k, col, _| {
        let i = k.r()?;
        let index = k.mad_lo_u32(i, row, width, col)?;
        let v = input(k, index)?;
        let g = read(k, weight, col)?;
        let normal = k.mul_rn_f32(v.reg(), v, y)?;
        let scaled = k.mul_rn_f32(v.reg(), normal, g)?;
        let addr = address(k, out, index, 2)?;
        k.st_global_f32_as_bf16(addr, scaled)?;
        Ok(([], []))
    })?;
    Ok(())
}

fn norm(target: TargetArch, width: u32, fused: bool, variant: Variant) -> Submission {
    let t = Tensor::bf16([1, width as u64]).with_dim(0, ROWS);
    let x = t.range(UNIT);
    let weight = Tensor::bf16([width as u64]).range(UNIT);
    let rows = Tensor::dim_u32(ROWS);
    let policy = contract(EPS, REL);
    let entry = if fused {
        "add_normalize"
    } else if width == 128 {
        "head_normalize"
    } else {
        "row_normalize"
    };
    let launch = LaunchConfig::new(entry, target, [ONE, ROW_COUNT, ONE], [32, 1, 1]);
    if fused {
        let op = add_normalize::freeze(
            add_normalize::Tensors {
                x,
                weight,
                residual: x,
                rows,
                out: t,
            },
            policy,
        )
        .unwrap();
        build(&op, launch, |k, op| {
            let p = op.ports();
            let (a, b, c, d) = (k.rd()?, k.rd()?, k.rd()?, k.rd()?);
            let x = k.ld_param_u64(a, p.x)?;
            let w = k.ld_param_u64(b, p.weight)?;
            let r = k.ld_param_u64(c, p.residual)?;
            let out = k.ld_param_u64(d, p.out)?;
            emit(k, x, w, Some(r), out, width, variant)
        })
        .unwrap()
    } else {
        let op = row_normalize::freeze(
            row_normalize::Tensors {
                x,
                weight,
                rows,
                out: t,
            },
            policy,
        )
        .unwrap();
        build(&op, launch, |k, op| {
            let p = op.ports();
            let (a, b, c) = (k.rd()?, k.rd()?, k.rd()?);
            let x = k.ld_param_u64(a, p.x)?;
            let w = k.ld_param_u64(b, p.weight)?;
            let out = k.ld_param_u64(c, p.out)?;
            emit(k, x, w, None, out, width, variant)
        })
        .unwrap()
    }
}

const NORMALIZATION: &[&str] = &[
    "fma.rn.f32",
    "shfl.sync.bfly.b32",
    "shfl.sync.bfly.b32",
    "shfl.sync.bfly.b32",
    "shfl.sync.bfly.b32",
    "shfl.sync.bfly.b32",
    "rsqrt.approx.ftz.f32",
    "fma.rn.f32",
    "fma.rn.f32",
    "cvt.rn.bf16.f32",
    "st.global.b16",
];

#[test]
fn weighted_rows_and_heads() {
    for target in TARGETS {
        for width in [4096, 128] {
            package(
                target,
                norm(target, width, false, Variant::Original),
                NORMALIZATION,
            );
        }
    }
}

#[test]
fn residual_add_and_normalize() {
    for target in TARGETS {
        package(
            target,
            norm(target, 4096, true, Variant::Original),
            NORMALIZATION,
        );
    }
}

#[test]
fn rejects_missing_refinement() {
    for target in TARGETS {
        for (width, fused) in [(4096, false), (128, false), (4096, true)] {
            let reference = norm(target, width, fused, Variant::Original);
            reject_program(
                &reference,
                norm(target, width, fused, Variant::MissingRefinement),
            );
        }
    }
}

#[test]
fn rejects_repeated_shuffle_partner() {
    for target in TARGETS {
        let reference = norm(target, 4096, false, Variant::Original);
        reject_program(
            &reference,
            norm(target, 4096, false, Variant::RepeatedPartner),
        );
    }
}

#[test]
fn rejects_different_epsilon_in_reference() {
    use verimath_model::opspec::Expr;
    for target in TARGETS {
        let kernel = norm(target, 4096, true, Variant::Original);
        let checked = certified(&kernel);
        let (s, p, l) = checked.frames();
        let mut spec = verikernel_format::read_spec(s).unwrap();
        let epsilon = spec
            .math
            .nodes
            .iter_mut()
            .find(|node| **node == Expr::RealLit { real_val: EPS })
            .unwrap();
        *epsilon = Expr::RealLit {
            real_val: CoreDy { m: 1, e: -15 },
        };
        let other = verikernel_format::freeze_spec(&spec).unwrap();
        assert_ne!(s, other);
        rejected(&other, p, l);
    }
}
