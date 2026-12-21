//! Arithmetic on complete FP32 vectors. The grid is a whole number of
//! warps or one scalar thread. All offsets count bytes from a typed port.
mod vector;

pub use vector::{average, normalize, persist, unpack};

use super::*;
use verikernel::{Def, Kernel, Launch, Reg64, RegF32, Submission, build};
use verimath::{Input, Port, Value, function};

fn launch(entry: &str, target: TargetArch, n: u64) -> Launch<'_> {
    Launch {
        entry,
        target,
        grid: [n.div_ceil(32), 1, 1],
        block: [n.min(32) as u32, 1, 1],
    }
}

fn ptr<'k, A>(
    k: &mut Kernel<'k>,
    port: Port<'k, A, Real, 1>,
    off: Def<'k, Reg64>,
) -> verikernel::Result<Def<'k, Reg64>> {
    let base = k.rd()?;
    let base = k.ld_param_u64(base, port)?;
    k.add_u64(base.reg(), base, off)
}

fn load<'k>(
    k: &mut Kernel<'k>,
    port: Port<'k, Input, Real, 1>,
    off: Def<'k, Reg64>,
) -> verikernel::Result<Def<'k, RegF32>> {
    let address = ptr(k, port, off)?;
    let v = k.f32()?;
    k.ld_global_f32(v, address)
}

fn store<'k>(
    k: &mut Kernel<'k>,
    port: Port<'k, verimath::Output, Real, 1>,
    off: Def<'k, Reg64>,
    value: Def<'k, RegF32>,
    joint: bool,
) -> verikernel::Result<()> {
    let y = ptr(k, port, off)?;
    if joint {
        k.bar_sync()?;
    }
    k.st_global_f32(y, value)
}

// Encode the exact FP32 literal in the mathematical reference.
fn dy(x: f32) -> CoreDy {
    let bits = x.to_bits();
    let e = i64::from((bits >> 23) & 255);
    let m = i128::from(bits & 0x7fffff) + if e == 0 { 0 } else { 1 << 23 };
    CoreDy {
        m: if bits >> 31 == 0 { m } else { -m },
        e: if m == 0 { 0 } else { e.max(1) - 150 },
    }
}

macro_rules! unary {
    ($name:ident, $limit:literal, $tol:expr, |$x:ident| $reference:expr, |$k:ident,$a:ident| $code:expr) => {
        pub mod $name {
            use super::*;
            #[function(outputs(y))]
            fn formula($x: Value<Real, 1>) -> Value<Real, 1> {
                $reference
            }

            pub fn submit(target: TargetArch, n: u64) -> Result<Submission> {
                let op = formula::freeze(
                    formula::Tensors {
                        x: bounded(n, $limit),
                        y: Tensor::f32([n]),
                    },
                    $tol,
                )
                .map_err(|e| format!("{e:?}"))?;
                build(&op, launch(stringify!($name), target, n), |$k, op| {
                    let off = rows::offset($k)?;
                    let $a = load($k, op.ports().x, off)?;
                    let value = $code;
                    store($k, op.ports().y, off, value, n >= 32)
                })
                .map_err(|e| format!("{e:?}"))
            }
        }
    };
}

macro_rules! binary {
    ($name:ident, $xmax:literal, $zmax:literal, $tol:expr, |$x:ident,$z:ident| $reference:expr, |$k:ident,$a:ident,$b:ident| $code:expr) => {
        pub mod $name {
            use super::*;
            #[function(outputs(y))]
            fn formula($x: Value<Real, 1>, $z: Value<Real, 1>) -> Value<Real, 1> {
                $reference
            }

            pub fn submit(target: TargetArch, n: u64) -> Result<Submission> {
                let op = formula::freeze(
                    formula::Tensors {
                        x: bounded(n, $xmax),
                        z: bounded(n, $zmax),
                        y: Tensor::f32([n]),
                    },
                    $tol,
                )
                .map_err(|e| format!("{e:?}"))?;
                build(&op, launch(stringify!($name), target, n), |$k, op| {
                    let off = rows::offset($k)?;
                    let $a = load($k, op.ports().x, off)?;
                    let $b = load($k, op.ports().z, off)?;
                    let value = $code;
                    store($k, op.ports().y, off, value, false)
                })
                .map_err(|e| format!("{e:?}"))
            }
        }
    };
}

// The position palette is the exact dyadic sequence -8/32 through 8/32.
unary!(
    origin,
    1,
    contract(0, 0),
    |x| x.dyadic_like(dy(-0.25)),
    |k, a| k.mov_f32(a.reg(), (-0.25f32).to_bits())?
);
unary!(advance, 1, contract(1, -23), |x| x + dy(0.03125), |k, a| k
    .add_rn_f32(a.reg(), a, 0.03125f32.to_bits())?);
unary!(half, 4, contract(1, -21), |x| x * dy(0.5), |k, a| k
    .mul_rn_f32(a.reg(), a, 0.5f32.to_bits())?);
unary!(
    scale_scores,
    16,
    contract(1, -22),
    |x| x * dy(0.25 / 32f32.sqrt()),
    |k, a| k.mul_rn_f32(a.reg(), a, (0.25 / 32f32.sqrt()).to_bits())?
);
unary!(
    scale_gate,
    4,
    contract(1, -22),
    |x| x * dy(-0.25),
    |k, a| k.mul_rn_f32(a.reg(), a, (-0.25f32).to_bits())?
);
unary!(square, 4, contract(1, -18), |x| x * x, |k, a| k
    .mul_rn_f32(a.reg(), a, a)?);
unary!(
    square_plus_one,
    4,
    contract(1, -18),
    |x| x * x + dy(1.0),
    |k, a| {
        let t = k.f32()?;
        let one = k.mov_f32(t, 1f32.to_bits())?;
        k.fma_rn_f32(a.reg(), a, a, one)?
    }
);
unary!(
    one,
    16,
    contract(0, 0),
    |x| x.dyadic_like(dy(1.)),
    |k, a| k.mov_f32(a.reg(), 1f32.to_bits())?
);
unary!(
    zero,
    16,
    contract(0, 0),
    |x| x.dyadic_like(dy(0.)),
    |k, a| k.mov_f32(a.reg(), 0f32.to_bits())?
);
unary!(
    quarter,
    16,
    contract(0, 0),
    |x| x.dyadic_like(dy(0.25)),
    |k, a| k.mov_f32(a.reg(), 0.25f32.to_bits())?
);
unary!(
    inverse_seed,
    1024,
    contract(0, 0),
    |x| x.dyadic_like(dy(1. / 1024.)),
    |k, a| k.mov_f32(a.reg(), (1f32 / 1024.).to_bits())?
);
binary!(
    multiply,
    16,
    16,
    contract(1, -14),
    |x, z| x * z,
    |k, a, b| k.mul_rn_f32(a.reg(), a, b)?
);
binary!(
    correction,
    1024,
    8,
    contract(1, -9),
    |x, z| x.dyadic_like(dy(2.)) - x * z,
    |k, a, b| {
        let t = k.f32()?;
        let two = k.mov_f32(t, 2f32.to_bits())?;
        let neg = k.mul_rn_f32(b.reg(), b, (-1f32).to_bits())?;
        k.fma_rn_f32(a.reg(), a, neg, two)?
    }
);

// Horner evaluation for exp(t) at |t| <= 0.51. The two final
// squarings recover exp(4t). Each stage certifies its own rounded operation.
unary!(
    exp_start,
    1,
    contract(1, -24),
    |x| x * dy(1. / 362880.) + dy(1. / 40320.),
    |k, a| {
        let (b, c) = (k.f32()?, k.f32()?);
        let b = k.mov_f32(b, (1f32 / 362880.).to_bits())?;
        let c = k.mov_f32(c, (1f32 / 40320.).to_bits())?;
        k.fma_rn_f32(a.reg(), a, b, c)?
    }
);
macro_rules! coefficient {
    ($name:ident,$factorial:literal) => {
        binary!(
            $name,
            1,
            4,
            contract(1, -20),
            |x, z| x * z + dy(1. / $factorial),
            |k, a, b| {
                let t = k.f32()?;
                let c = k.mov_f32(t, (1f32 / $factorial).to_bits())?;
                k.fma_rn_f32(a.reg(), a, b, c)?
            }
        );
    };
}
coefficient!(exp_seventh, 5040.);
coefficient!(exp_sixth, 720.);
coefficient!(exp_fifth, 120.);
coefficient!(exp_fourth, 24.);
coefficient!(exp_third, 6.);
coefficient!(exp_second, 2.);
coefficient!(mul_add_one, 1.);
