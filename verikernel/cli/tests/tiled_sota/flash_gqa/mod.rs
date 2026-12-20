//! Two-stage Tensor-Core Causal GQA (`Q*K^T -> Online Softmax -> P*V`)
//! production DSL builders on Hopper `sm_90a` (`WgmmaSs` + `ShflSyncBfly` +
//! `CvtRnBf16x2` + in-SMEM `ldmatrix/stmatrix.trans` + `WgmmaRs`) and
//! Blackwell `sm_120a` (`ldmatrix` + `MmaSync` + `ShflSyncBfly` + `CvtRnBf16x2`
//! + `ldmatrix.trans` + `MmaSync`), authored 100% via native `verimath::#[function]`.

use verikernel::{CmpOp, Def, Kernel, Pred, Reg, Reg32, Reg64, Result};

pub mod sm120a;
pub mod sm90a;
mod tests;

/// Emit `Xor128B` (`row_bytes = 128`) swizzled SMEM address using caller-owned
/// scratch registers `(lin_r, swz_r)` instead of allocating fresh dead virtual
/// registers per call (identical PTX sequence to `Kernel::swizzled_smem_addr`).
pub(super) fn swizzled_xor128b<'k>(
    k: &mut Kernel<'k>,
    dst: Reg<'k, Reg32>,
    lin_r: Reg<'k, Reg32>,
    swz_r: Reg<'k, Reg32>,
    base: Def<'k, Reg32>,
    row: Def<'k, Reg32>,
    col_bytes: Def<'k, Reg32>,
) -> Result<Def<'k, Reg32>> {
    let off = k.mad_lo_u32(lin_r, row, 128, col_bytes)?;
    let atom = k.shr_u32(swz_r, off, 7)?;
    let bits = k.and_b32(swz_r, atom, 7)?;
    let swz = k.shl_b32(swz_r, bits, 4)?;
    let swz_off = k.xor_b32(lin_r, off, swz)?;
    k.add_u32(dst, base, swz_off)
}

/// Emit `(full[slot], empty[slot])` shared addresses using caller-owned
/// registers `(f_reg, e_reg)` (identical PTX to `MbarrierRing::slot_barriers`).
pub(super) fn slot_bars<'k>(
    k: &mut Kernel<'k>,
    f_reg: Reg<'k, Reg32>,
    e_reg: Reg<'k, Reg32>,
    full_base: Def<'k, Reg32>,
    empty_base: Def<'k, Reg32>,
    slot: Def<'k, Reg32>,
) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)> {
    let off = k.shl_b32(f_reg, slot, 3)?;
    let empty = k.add_u32(e_reg, empty_base, off)?;
    let full = k.add_u32(f_reg, full_base, off)?;
    Ok((full, empty))
}

/// Advance `(slot, parity)` in place using caller-owned scratch
/// `(next_r, flip_r, wrap_p)` (identical PTX to `MbarrierRing::advance_slot`).
pub(super) fn advance_slot_in<'k>(
    k: &mut Kernel<'k>,
    stages: u32,
    next_r: Reg<'k, Reg32>,
    flip_r: Reg<'k, Reg32>,
    wrap_p: Reg<'k, Pred>,
    slot: Def<'k, Reg32>,
    parity: Def<'k, Reg32>,
) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)> {
    let next = k.add_u32(next_r, slot, 1)?;
    let wrap = k.setp_u32(wrap_p, CmpOp::Eq, next, stages)?;
    let flipped = k.xor_b32(flip_r, parity, 1)?;
    let next_parity = k.selp_u32(parity.reg(), flipped, parity, wrap)?;
    let next_slot = k.selp_u32(slot.reg(), 0, next, wrap)?;
    Ok((next_slot, next_parity))
}

/// Encode a 64-bit `Xor128B` WGMMA SMEM descriptor using caller-owned `tmp_r`
/// (identical PTX to `Kernel::gmma_smem_desc(..., Xor128B)`).
pub(super) fn gmma_desc_xor128b<'k>(
    k: &mut Kernel<'k>,
    dst: Reg<'k, Reg64>,
    tmp_r: Reg<'k, Reg32>,
    smem_addr: Def<'k, Reg32>,
) -> Result<Def<'k, Reg64>> {
    let upper = (1u64 << 16) | (64u64 << 32) | (1u64 << 62);
    let sh = k.shr_u32(tmp_r, smem_addr, 4)?;
    let lo = k.and_b32(tmp_r, sh, 0x3fff)?;
    let wide = k.cvt_u64_u32(dst, lo)?;
    k.or_b64_imm(dst, wide, upper)
}

/// Initialize all `stages` pairs `(full[s], empty[s])` from materialized bases
/// using caller-owned `addr_r`, followed by `fence_mbarrier_init_release_cluster`.
pub(super) fn init_ring_bars<'k>(
    k: &mut Kernel<'k>,
    stages: u32,
    addr_r: Reg<'k, Reg32>,
    full_base: Def<'k, Reg32>,
    empty_base: Def<'k, Reg32>,
    full_arrivals: u32,
    empty_arrivals: u32,
) -> Result<()> {
    for s in 0..stages {
        let off = s * 8;
        if off == 0 {
            k.mbarrier_init(full_base, full_arrivals)?;
            k.mbarrier_init(empty_base, empty_arrivals)?;
        } else {
            let fs = k.add_u32(addr_r, full_base, off)?;
            k.mbarrier_init(fs, full_arrivals)?;
            let es = k.add_u32(addr_r, empty_base, off)?;
            k.mbarrier_init(es, empty_arrivals)?;
        }
    }
    k.fence_mbarrier_init_release_cluster()
}
