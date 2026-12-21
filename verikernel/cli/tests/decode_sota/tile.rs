//! Each warp covers one output row and 32 columns. Keep the row-stride
//! multiplication wide even when the matrix has more than 2^32 elements.
use verikernel::{
    CmpOp, Def, DimExpr, Kernel, LaunchConfig, Reg32, Reg64, Result, SpecialReg, TargetArch,
};
use verimath::{Int, Port, Real, Reference};

#[derive(Clone, Copy)]
pub enum Fault {
    None,
    Store,
    RowLoad,
    Load,
    Sum,
    Stride,
    RowStride,
    Padding,
}

pub fn launch(entry: &str, arch: TargetArch, n: u32, splits: u64, height: u32) -> LaunchConfig<'_> {
    assert!(n.is_multiple_of(32));
    LaunchConfig::new(
        entry,
        arch,
        [
            DimExpr::Const {
                val: u64::from(n / 32),
            },
            if height == 1 {
                DimExpr::Dim { dim_id: 0 }
            } else {
                DimExpr::CdivConst {
                    dim_id: 0,
                    divisor: height.into(),
                }
            },
            DimExpr::Const { val: splits },
        ],
        [32, height, 1],
    )
}

struct Tile<'k> {
    batch: Def<'k, Reg32>,
    row: Def<'k, Reg32>,
    col: Def<'k, Reg32>,
    rows: Def<'k, Reg32>,
    active: Def<'k, verikernel::Pred>,
}

fn tile<'k, A>(k: &mut Kernel<'k>, m: Port<'k, A, Int, 0>, height: u32) -> Result<Tile<'k>> {
    let r = k.r()?;
    let rows = k.ld_param_u32(r, m)?;
    let x = k.r()?;
    let y = k.r()?;
    let z = k.r()?;
    let u = k.r()?;
    let v = k.r()?;
    let c = k.r()?;
    let r = k.r()?;
    let x = k.read_special(x, SpecialReg::CtaIdX)?;
    let y = k.read_special(y, SpecialReg::CtaIdY)?;
    let batch = k.read_special(z, SpecialReg::CtaIdZ)?;
    let u = k.read_special(u, SpecialReg::TidX)?;
    let v = k.read_special(v, SpecialReg::TidY)?;
    let col = k.mad_lo_u32(c, x, 32, u)?;
    let row = k.mad_lo_u32(r, y, height, v)?;
    let p = k.pred()?;
    let active = k.setp_u32(p, CmpOp::Lt, row, rows)?;
    Ok(Tile {
        batch,
        row,
        col,
        rows,
        active,
    })
}

fn pointer<'k, A, const R: usize>(
    k: &mut Kernel<'k>,
    port: Port<'k, A, Real, R>,
) -> Result<Def<'k, Reg64>> {
    let r = k.rd()?;
    k.ld_param_u64(r, port)
}

fn address<'k>(
    k: &mut Kernel<'k>,
    base: Def<'k, Reg64>,
    i: Def<'k, Reg32>,
    stride: u32,
) -> Result<Def<'k, Reg64>> {
    let r = k.rd()?;
    let offset = k.mul_wide_u32(r, i, stride)?;
    k.add_u64(r, base, offset)
}

pub struct Dot<'k, A, B, C, M, const R: usize> {
    pub a: Port<'k, A, Real, R>,
    pub b: Port<'k, B, Real, R>,
    pub c: Port<'k, C, Real, R>,
    pub m: Port<'k, M, Int, 0>,
    pub reference: Reference<'k, Real, R>,
}

pub fn emit<'k, A, B, C, M, const R: usize>(
    k: &mut Kernel<'k>,
    d: Dot<'k, A, B, C, M, R>,
    n: u32,
    width: u32,
    height: u32,
    fault: Fault,
) -> Result<()> {
    let stride = if matches!(fault, Fault::RowStride) {
        2
    } else {
        height
    };
    let t = tile(k, d.m, stride)?;
    let a = pointer(k, d.a)?;
    let b = pointer(k, d.b)?;
    let c = pointer(k, d.c)?;
    let ar = k.r()?;
    let br = k.r()?;
    let ci = k.r()?;
    let splits = if R == 3 { 2u32 } else { 1u32 };
    let ar = k.mad_lo_u32(ar, t.row, splits, t.batch)?;
    let factor = if matches!(fault, Fault::Stride) {
        1
    } else {
        splits
    };
    let br = k.mad_lo_u32(br, t.col, factor, t.batch)?;
    let plane = k.mad_lo_u32(ci, t.batch, t.rows, t.row)?;
    let ci = k.mad_lo_u32(ci, plane, n, t.col)?;
    let zero = k.f32()?;
    let zero = k.mov_f32(zero, 0u32)?;
    // A one-past-end read must fail even when the store stays guarded.
    let load_row = if matches!(fault, Fault::RowLoad) {
        let guard = k.pred()?;
        k.setp_u32(guard, CmpOp::Le, t.row, t.rows)?
    } else {
        t.active
    };
    let ([], [sum]) = k.if_then_state(load_row, ([], [zero]), |k, ([], [acc])| {
        let ap = address(k, a, ar, 2 * width)?;
        let bp = address(k, b, br, 2 * width)?;
        let i = k.r()?;
        let end = k.r()?;
        let limit = k.r()?;
        let i = k.mov_u32(i, 0)?;
        let end = k.mov_u32(end, width.next_multiple_of(16))?;
        let limit = k.mov_u32(limit, width)?;
        let (_, ([], [sum])) = k.while_lt_u32(i, end, 1, ([], [acc]), |k, i, ([], [acc])| {
            k.hint(acc).represents_prefix(d.reference, i);
            let f = k.f32()?;
            let h = k.f32()?;
            let fill = if matches!(fault, Fault::Padding) {
                1f32.to_bits()
            } else {
                0u32
            };
            let av = k.mov_f32(f, fill)?;
            let bv = k.mov_f32(h, fill)?;
            let p = k.pred()?;
            let valid = k.setp_u32(
                p,
                if matches!(fault, Fault::Load) {
                    CmpOp::Le
                } else {
                    CmpOp::Lt
                },
                i,
                limit,
            )?;
            let ([], [av, bv]) = k.if_then_state(valid, ([], [av, bv]), |k, ([], [av, bv])| {
                let off = k.rd()?;
                let off = k.mul_wide_u32(off, i, 2)?;
                let ax = k.rd()?;
                let bx = k.rd()?;
                let ax = k.add_u64(ax, ap, off)?;
                let bx = k.add_u64(bx, bp, off)?;
                let a = k.ld_global_bf16_to_f32(av.reg(), ax)?;
                let b = k.ld_global_bf16_to_f32(bv.reg(), bx)?;
                Ok(([], [a, b]))
            })?;
            let next = k.fma_rn_f32(acc.reg(), av, bv, acc)?;
            Ok(([], [next]))
        })?;
        Ok(([], [sum]))
    })?;
    let store = |k: &mut Kernel<'k>| {
        let cp = address(k, c, ci, 4)?;
        k.st_global_f32(cp, sum)
    };
    if matches!(fault, Fault::Store) {
        store(k)
    } else {
        k.if_then(t.active, store)
    }
}

pub fn reduce<'k, A, B, M>(
    k: &mut Kernel<'k>,
    partial: Port<'k, A, Real, 3>,
    out: Port<'k, B, Real, 2>,
    rows: Port<'k, M, Int, 0>,
    reference: Reference<'k, Real, 2>,
    n: u32,
    fault: Fault,
) -> Result<()> {
    let t = tile(k, rows, 1)?;
    k.if_then(t.active, |k| {
        let p = pointer(k, partial)?;
        let c = pointer(k, out)?;
        let ix = k.r()?;
        let ix = k.mad_lo_u32(ix, t.row, n, t.col)?;
        let iy = k.r()?;
        let iy = k.mad_lo_u32(iy, t.rows, n, ix)?;
        let px = address(k, p, ix, 4)?;
        let py = address(k, p, iy, 4)?;
        let dst = address(k, c, ix, 4)?;
        let x = k.f32()?;
        let y = k.f32()?;
        let x = k.ld_global_f32(x, px)?;
        let y = k.ld_global_f32(y, py)?;
        let sum = k.add_rn_f32(x.reg(), x, if matches!(fault, Fault::Sum) { x } else { y })?;
        k.hint(sum).represents_symbolic(reference);
        k.st_global_f32(dst, sum)
    })
}
