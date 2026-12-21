//! Each lane owns one value component. A CTA shares its query position,
//! logical key interval and grouped KV head. Lane zero publishes row statistics.
use verikernel::{
    CmpOp, Constant, Def, DimExpr, Kernel, LaunchConfig, Reg32, Reg64, RegF32, Result, Source,
    SpecialReg, TargetArch,
};
use verimath::{Input, Int, Output, Port, Real, Reference};

type U<'k> = Def<'k, Reg32>;
type P<'k> = Def<'k, Reg64>;
type F<'k> = Def<'k, RegF32>;
type K<'k> = Kernel<'k>;

#[derive(Clone, Copy)]
pub enum Fault {
    None,
    Future,
    Past,
    Overlap,
    Table,
    Mass,
    Unchecked,
    Scale,
    Head,
}

pub fn config(entry: &str, arch: TargetArch, split: bool) -> LaunchConfig<'_> {
    LaunchConfig::new(
        entry,
        arch,
        [
            DimExpr::Dim { dim_id: 0 },
            DimExpr::Const { val: 4 },
            DimExpr::Const {
                val: if split { 4 } else { 2 },
            },
        ],
        [128, 1, 1],
    )
}

pub fn ptr<'k, A, D, const R: usize>(k: &mut K<'k>, p: Port<'k, A, D, R>) -> Result<P<'k>> {
    let r = k.rd()?;
    k.ld_param_u64(r, p)
}

pub fn address<'k>(k: &mut K<'k>, p: P<'k>, i: U<'k>, stride: u32) -> Result<P<'k>> {
    let r = k.rd()?;
    let x = k.mul_wide_u32(r, i, stride)?;
    k.add_u64(r, p, x)
}

pub fn weight<'k>(k: &mut K<'k>, s: F<'k>, m: F<'k>) -> Result<F<'k>> {
    let f = k.f32()?;
    let d = k.sub_rn_f32(f, s, m)?;
    let d = k.mul_rn_f32(
        f,
        d,
        Source::Rounded {
            value: Constant::InvLog { n: 2 },
            bits: 0x3fb8_aa3b,
        },
    )?;
    k.ex2_approx_ftz_f32(f, d)
}

pub fn normalize<'k>(k: &mut K<'k>, num: F<'k>, den: F<'k>) -> Result<F<'k>> {
    let r = k.rcp_approx_ftz_f32(den.reg(), den)?;
    k.mul_rn_f32(num.reg(), num, r)
}

pub struct Inputs<'k> {
    pub q: Port<'k, Input, Real, 4>,
    pub key: Port<'k, Input, Real, 4>,
    pub v: Port<'k, Input, Real, 4>,
    pub table: Port<'k, Input, Int, 2>,
    pub seq: Port<'k, Input, Int, 1>,
    pub rows: Port<'k, Input, Int, 0>,
}

pub type Stats<'k> = (Port<'k, Output, Real, 4>, Port<'k, Output, Real, 4>);

#[derive(Clone, Copy)]
struct Row<'k> {
    q: P<'k>,
    key: P<'k>,
    v: P<'k>,
    table: P<'k>,
    b: U<'k>,
    head: U<'k>,
    col: U<'k>,
    width: U<'k>,
    bound: U<'k>,
}

impl<'k> Row<'k> {
    fn read(self, k: &mut K<'k>, j: U<'k>, value: bool, fault: Fault) -> Result<[F<'k>; 2]> {
        let r = k.r()?;
        let page = k.shr_u32(r, j, if matches!(fault, Fault::Table) { 3 } else { 4 })?;
        let index = k.mad_lo_u32(r, self.b, 256, page)?;
        let slot = address(k, self.table, index, 4)?;
        let id = k.ld_global_u32(r, slot)?;
        let p = k.pred()?;
        let ok = k.setp_u32(p, CmpOp::Lt, id, self.bound)?;
        let dot = k.f32()?;
        let v = k.f32()?;
        let start = ([], [k.mov_f32(dot, 0u32)?, k.mov_f32(v, 0u32)?]);
        let read = |k: &mut K<'k>, ([], [d, v]): ([U<'k>; 0], [F<'k>; 2])| {
            let token = k.r()?;
            let pos = k.and_b32(token, j, 15)?;
            let group = k.mad_lo_u32(r, id, 2, self.head)?;
            let row = k.mad_lo_u32(r, group, 16, pos)?;
            let key = address(k, self.key, row, 256)?;
            let i = k.mov_u32(token, 0)?;
            let (_, ([], [d])) =
                k.while_lt_u32(i, self.width, 1, ([], [d]), |k, i, ([], [d])| {
                    let off = k.rd()?;
                    let off = k.mul_wide_u32(off, i, 2)?;
                    let q = k.rd()?;
                    let a = k.rd()?;
                    let q = k.add_u64(q, self.q, off)?;
                    let a = k.add_u64(a, key, off)?;
                    let x = k.f32()?;
                    let y = k.f32()?;
                    let x = k.ld_global_bf16_to_f32(x, q)?;
                    let y = k.ld_global_bf16_to_f32(y, a)?;
                    let d = k.fma_rn_f32(d.reg(), x, y, d)?;
                    Ok(([], [d]))
                })?;
            let score = k.mul_rn_f32(
                d.reg(),
                d,
                Source::Rounded {
                    value: Constant::InvSqrt { n: 128 },
                    bits: 0x3db5_04f3,
                },
            )?;
            let val = if value {
                let idx = k.mad_lo_u32(r, row, 128, self.col)?;
                let addr = address(k, self.v, idx, 2)?;
                k.ld_global_bf16_to_f32(v.reg(), addr)?
            } else {
                v
            };
            Ok(([], [score, val]))
        };
        let ([], pair) = if matches!(fault, Fault::Unchecked) {
            read(k, start)?
        } else {
            k.if_then_state(ok, start, read)?
        };
        Ok(pair)
    }
}

pub fn emit<'k, const D: usize>(
    k: &mut K<'k>,
    x: Inputs<'k>,
    out: Port<'k, Output, Real, D>,
    reference: Reference<'k, Real, D>,
    stats: Option<Stats<'k>>,
    fault: Fault,
) -> Result<()> {
    let r = k.r()?;
    let rows = k.ld_param_u32(r, x.rows)?;
    let i = k.r()?;
    let h = k.r()?;
    let z = k.r()?;
    let c = k.r()?;
    let i = k.read_special(i, SpecialReg::CtaIdX)?;
    let h = k.read_special(h, SpecialReg::CtaIdY)?;
    let z = k.read_special(z, SpecialReg::CtaIdZ)?;
    let col = k.read_special(c, SpecialReg::TidX)?;
    let q = ptr(k, x.q)?;
    let key = ptr(k, x.key)?;
    let v = ptr(k, x.v)?;
    let table = ptr(k, x.table)?;
    let lengths = ptr(k, x.seq)?;
    let dst = ptr(k, out)?;
    let b = k.r()?;
    let s = k.r()?;
    let head = k.r()?;
    let b = k.and_b32(b, z, 1)?;
    let s = k.shr_u32(s, z, 1)?;
    let head = k.shr_u32(head, h, if matches!(fault, Fault::Head) { 2 } else { 1 })?;
    let lengths = address(k, lengths, b, 4)?;
    let end = k.r()?;
    let n = k.ld_global_u32(end, lengths)?;
    let base = k.sub_u32(end, n, rows)?;
    let pos = k.add_u32(end, base, i)?;
    let include = match fault {
        Fault::Future => 2,
        Fault::Past => 0,
        _ => 1,
    };
    let limit = k.add_u32(end, pos, include)?;
    let zero = k.r()?;
    let first = k.r()?;
    let cap = k.r()?;
    let zero = k.mov_u32(zero, 0)?;
    let first = k.mad_lo_u32(
        first,
        s,
        if matches!(fault, Fault::Overlap) {
            2032
        } else {
            2048
        },
        zero,
    )?;
    let cap = k.add_u32(cap, first, if stats.is_some() { 2048 } else { 4096 })?;
    let end = k.min_u32(end, limit, cap)?;
    let qr = k.r()?;
    let oi = k.r()?;
    let elem = k.r()?;
    let qh = k.mad_lo_u32(qr, b, 4, h)?;
    let qr = k.mad_lo_u32(qr, qh, rows, i)?;
    let oh = k.mad_lo_u32(oi, z, 4, h)?;
    let oi = k.mad_lo_u32(oi, oh, rows, i)?;
    let elem = k.mad_lo_u32(elem, oi, 128, col)?;
    let q = address(k, q, qr, 256)?;
    let width = k.r()?;
    let bound = k.r()?;
    let width = k.mov_u32(width, 128)?;
    let bound = k.mov_u32(bound, 512)?;
    let row = Row {
        q,
        key,
        v,
        table,
        b,
        head,
        col,
        width,
        bound,
    };
    let j = k.r()?;
    let peak = k.f32()?;
    let m = k.mov_f32(peak, 0xc180_0000u32)?;
    let start = k.add_u32(j, first, 0)?;
    let (_, ([], [m])) = k.while_lt_u32(start, end, 1, ([], [m]), |k, j, ([], [m])| {
        let [s, _] = row.read(k, j, false, fault)?;
        Ok(([], [k.max_f32(peak, m, s)?]))
    })?;
    let n = k.f32()?;
    let d = k.f32()?;
    let n = k.mov_f32(n, 0u32)?;
    let d = k.mov_f32(d, 0u32)?;
    let start = k.add_u32(j, first, 0)?;
    let (_, ([], [n, d])) = k.while_lt_u32(start, end, 1, ([], [n, d]), |k, j, ([], [n, d])| {
        let [s, v] = row.read(k, j, true, fault)?;
        let w = weight(k, s, m)?;
        let n = k.fma_rn_f32(n.reg(), w, v, n)?;
        let d = k.add_rn_f32(d.reg(), d, w)?;
        Ok(([], [n, d]))
    })?;
    let result = if stats.is_some() {
        n
    } else {
        normalize(k, n, d)?
    };
    k.hint(result).represents_symbolic(reference);
    let addr = address(k, dst, elem, 4)?;
    k.st_global_f32(addr, result)?;
    if let Some((peak, mass)) = stats {
        let p = k.pred()?;
        let p = k.setp_u32(p, CmpOp::Lt, col, 1)?;
        k.if_then(p, |k| {
            let a = ptr(k, peak)?;
            let b = ptr(k, mass)?;
            let a = address(k, a, oi, 4)?;
            let b = address(k, b, oi, 4)?;
            k.st_global_f32(a, m)?;
            k.st_global_f32(b, d)
        })?;
    }
    Ok(())
}
