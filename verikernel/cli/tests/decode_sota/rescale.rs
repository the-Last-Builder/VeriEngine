//! Merge two disjoint ranges in a common exponential scale.
use super::pages::{Fault, address, normalize, ptr, weight};
use verikernel::{Def, Kernel, Reg32, Reg64, RegF32, Result, SpecialReg};
use verimath::{Input, Int, Output, Port, Real, Reference};

type F<'k> = Def<'k, RegF32>;
fn read<'k>(k: &mut Kernel<'k>, base: Def<'k, Reg64>, idx: Def<'k, Reg32>) -> Result<F<'k>> {
    let a = address(k, base, idx, 4)?;
    let f = k.f32()?;
    k.ld_global_f32(f, a)
}

fn weighted_pair<'k>(k: &mut Kernel<'k>, u: F<'k>, w: F<'k>, a: F<'k>, b: F<'k>) -> Result<F<'k>> {
    let x = k.mul_rn_f32(a.reg(), u, a)?;
    let y = k.mul_rn_f32(b.reg(), w, b)?;
    k.add_rn_f32(a.reg(), x, y)
}

pub struct Merge<'k> {
    pub partial: Port<'k, Input, Real, 5>,
    pub peak: Port<'k, Input, Real, 4>,
    pub mass: Port<'k, Input, Real, 4>,
    pub rows: Port<'k, Input, Int, 0>,
    pub out: Port<'k, Output, Real, 4>,
    pub reference: Reference<'k, Real, 4>,
}

pub fn emit<'k>(k: &mut Kernel<'k>, args: Merge<'k>, fault: Fault) -> Result<()> {
    let r = k.r()?;
    let rows = k.ld_param_u32(r, args.rows)?;
    let i = k.r()?;
    let h = k.r()?;
    let b = k.r()?;
    let c = k.r()?;
    let i = k.read_special(i, SpecialReg::CtaIdX)?;
    let h = k.read_special(h, SpecialReg::CtaIdY)?;
    let b = k.read_special(b, SpecialReg::CtaIdZ)?;
    let c = k.read_special(c, SpecialReg::TidX)?;
    let num = ptr(k, args.partial)?;
    let peak = ptr(k, args.peak)?;
    let mass = ptr(k, args.mass)?;
    let out = ptr(k, args.out)?;
    let x = k.r()?;
    let y = k.r()?;
    let a = k.r()?;
    let z = k.r()?;
    let head = k.mad_lo_u32(x, b, 4, h)?;
    let x = k.mad_lo_u32(x, head, rows, i)?;
    let y = k.mad_lo_u32(y, rows, 8, x)?;
    let a = k.mad_lo_u32(a, x, 128, c)?;
    let z = k.mad_lo_u32(z, y, 128, c)?;
    let m0 = read(k, peak, x)?;
    let m1 = read(k, peak, y)?;
    let n0 = read(k, num, a)?;
    let n1 = read(k, num, z)?;
    let d0 = read(k, mass, x)?;
    let d1 = read(k, mass, y)?;
    let top = k.f32()?;
    let m = k.max_f32(top, m0, m1)?;
    let u = weight(k, m0, m)?;
    let w = weight(k, m1, if matches!(fault, Fault::Scale) { m1 } else { m })?;
    let n = weighted_pair(k, u, w, n0, n1)?;
    let d = weighted_pair(
        k,
        u,
        if matches!(fault, Fault::Mass) { u } else { w },
        d0,
        d1,
    )?;
    let value = normalize(k, n, d)?;
    k.hint(value).represents_symbolic(args.reference);
    let addr = address(k, out, a, 4)?;
    k.st_global_f32(addr, value)
}
