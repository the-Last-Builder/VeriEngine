//! Shared-memory descriptors, matrix updates and per-lane output mapping.
use super::ring::Mode;
use verikernel::{CmpOp, Def, Kernel, Reg32, Reg64, RegF32, Result, SwizzleKind, WgmmaAcc};

pub type U<'k> = Def<'k, Reg32>;
pub type Acc<'k> = [Def<'k, RegF32>; 8];
pub const SWIZZLE: SwizzleKind = SwizzleKind::Xor64B;

/// Split a K=64 slice into three groups. The second consumes the first
/// result, then the third consumes the second while only the first retires.
pub fn staggered<'k>(
    k: &mut Kernel<'k>,
    a: U<'k>,
    b: U<'k>,
    acc: Acc<'k>,
    mode: Mode,
) -> Result<Acc<'k>> {
    let layout = SwizzleKind::Xor128B;
    let (ar, br) = (k.rd()?, k.rd()?);
    let da = k.gmma_smem_desc(ar, a, layout)?;
    let db = k.gmma_smem_desc(br, b, layout)?;
    let mut desc = [(da, db); 4];
    for (i, pair) in desc.iter_mut().enumerate().skip(1) {
        let offset = 32 * i as u32;
        let (x, y) = (k.rd()?, k.rd()?);
        *pair = (
            k.gmma_desc_add_byte_offset(x, da, offset)?,
            k.gmma_desc_add_byte_offset(y, db, offset)?,
        );
    }
    k.wgmma_fence()?;
    let mut d = acc;
    for (i, (a, b)) in desc.into_iter().enumerate() {
        d = k.wgmma_mma_async_ss_bf16(WgmmaAcc::InPlace(d), a, b, false, false)?;
        if i < 2 && mode != Mode::SingleGroup && !(i == 1 && mode == Mode::MissingCommit) {
            k.wgmma_commit_group()?;
        }
        if i == 1 && mode != Mode::SingleGroup {
            k.wgmma_wait_group(if mode == Mode::WrongLimit { 2 } else { 1 })?;
            match mode {
                Mode::Clobber => d[0] = k.mov_f32(d[0].reg(), 0u32)?,
                Mode::Read => {
                    let r = k.f32()?;
                    k.add_rn_f32(r, d[0], d[1])?;
                }
                _ => {}
            }
        }
    }
    k.wgmma_commit_group()?;
    Ok(d)
}

pub fn warp<'k>(
    k: &mut Kernel<'k>,
    a: U<'k>,
    b: U<'k>,
    row: U<'k>,
    col: U<'k>,
    mut acc: Acc<'k>,
) -> Result<Acc<'k>> {
    let left = [k.r()?, k.r()?, k.r()?, k.r()?];
    let right = [k.r()?, k.r()?, k.r()?, k.r()?];
    let (r, off) = (k.r()?, k.r()?);
    for ks in 0..2 {
        let c = if ks == 0 {
            col
        } else {
            k.add_u32(off, col, 32)?
        };
        let at = k.swizzled_smem_addr(r, a, row, c, 64, SWIZZLE)?;
        let x = k.ldmatrix_x4_b16(left, at, false)?;
        let bt = k.swizzled_smem_addr(r, b, row, c, 64, SWIZZLE)?;
        let y = k.ldmatrix_x4_b16(right, bt, false)?;
        for j in 0..2 {
            let base = 4 * j;
            let d = [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]];
            let out = k.mma_sync_bf16_m16n8k16(d.map(|v| v.reg()), x, [y[j], y[j + 2]], d)?;
            acc[base..base + 4].copy_from_slice(&out);
        }
    }
    Ok(acc)
}

pub fn store<'k>(
    k: &mut Kernel<'k>,
    ptr: Def<'k, Reg64>,
    origin: [U<'k>; 2],
    lane: U<'k>,
    tid: Option<U<'k>>,
    sums: Acc<'k>,
) -> Result<()> {
    let (r, g, h, t, u) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
    let q = k.shr_u32(r, lane, 2)?;
    let j = k.and_b32(g, lane, 3)?;
    let pair = k.shl_b32(h, j, 1)?;
    let local = if let Some(id) = tid {
        let (x, y) = (k.r()?, k.r()?);
        let w = k.shr_u32(x, id, 5)?;
        k.mad_lo_u32(y, w, 16, q)?
    } else {
        q
    };
    let i = k.add_u32(t, origin[0], local)?;
    let j = k.add_u32(u, origin[1], pair)?;
    let (ir, jr, fr, off, addr) = (k.r()?, k.r()?, k.r()?, k.rd()?, k.rd()?);
    for (idx, v) in sums.into_iter().enumerate() {
        let a = 8 * ((idx as u32 / 2) % 2);
        let b = 8 * (idx as u32 / 4) + (idx as u32 % 2);
        let row = if a == 0 { i } else { k.add_u32(ir, i, a)? };
        let col = if b == 0 { j } else { k.add_u32(jr, j, b)? };
        let flat = k.mad_lo_u32(fr, row, 64, col)?;
        let delta = k.mul_wide_u32(off, flat, 4)?;
        let out = k.add_u64(addr, ptr, delta)?;
        k.st_global_f32(out, v)?;
    }
    Ok(())
}

pub fn advance<'k>(k: &mut Kernel<'k>, state: [U<'k>; 3]) -> Result<[U<'k>; 3]> {
    let [slot, par, empty] = state;
    let (r, t, p) = (k.r()?, k.r()?, k.pred()?);
    let incr = k.add_u32(r, slot, 1)?;
    let wrap = k.setp_u32(p, CmpOp::Eq, incr, 3)?;
    let saved = k.mov_u32(t, par)?;
    let par = k.selp_u32(par.reg(), empty, par, wrap)?;
    let empty = k.selp_u32(empty.reg(), saved, empty, wrap)?;
    let slot = k.selp_u32(slot.reg(), 0, incr, wrap)?;
    Ok([slot, par, empty])
}
