//! Warp-level collective and matrix instructions (`bar.warp.sync`, `elect.sync`,
//! `shfl.sync`, `ldmatrix`, and `mma.sync` for BF16/F16/NVFP4/MXFP8).

use super::alu::{EvalCtx, RegState};
use super::memory::{
    SimError, SimErrorKind, SmemState, eval_smem_addr_u32, extract_tuple_regs, req_op, req_reg,
};
use super::numerics::{
    bf16_to_f32, e2m1_to_f32, e4m3_to_f32, f16_to_f32, ue4m3_to_f32, ue8m0_to_f32,
};
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst};
use verikernel_core::ir::MmaKind;

/// Validates `bar.warp.sync` membermask convergence against active warp lanes.
pub(super) fn execute_bar_warp_sync(
    inst: &PtxInst,
    warp_regs: &[RegState],
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
) -> Result<(), SimError> {
    if !exec_lanes.is_empty() {
        let first_t = &warp_regs[exec_lanes[0]];
        let mask = ctx.eval_u64(req_op(inst, 0)?, first_t, inst.line)? as u32;
        if mask == 0 || (active_mask & mask) != mask {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::ItsMaskMismatch,
                message: format!(
                    "bar.warp.sync mask 0x{mask:08x} mismatches active lanes 0x{active_mask:08x}"
                ),
            });
        }
    }
    Ok(())
}

/// Executes `elect.sync` leader election within the active membermask.
pub(super) fn execute_elect(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
) -> Result<(), SimError> {
    if exec_lanes.is_empty() {
        return Ok(());
    }
    let first_t = &warp_regs[exec_lanes[0]];
    let mask = ctx.eval_u64(req_op(inst, 1)?, first_t, inst.line)? as u32;
    if mask == 0 || (active_mask & mask) != mask {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!(
                "elect.sync membermask 0x{mask:08x} mismatches active 0x{active_mask:08x}"
            ),
        });
    }
    let elected_lane = mask.trailing_zeros() as usize;
    let dst_op = req_op(inst, 0)?;
    for &lane in exec_lanes {
        let th = &mut warp_regs[lane];
        let is_leader = lane == elected_lane;
        match dst_op {
            Operand::DualReg(r, p) => {
                if r != "_" {
                    th.set_u64(r, u64::from(mask));
                }
                if p != "_" {
                    th.preds.insert(p.clone(), is_leader);
                }
            }
            Operand::Reg(p) => {
                th.preds.insert(p.clone(), is_leader);
            }
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: "elect.sync invalid destination operand".to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Executes `shfl.sync.{bfly,down,up,idx}` across active warp lanes.
pub(super) fn execute_shfl(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    exec_lanes: &[usize],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
) -> Result<(), SimError> {
    if exec_lanes.is_empty() {
        return Ok(());
    }
    let dst_op = req_op(inst, 0)?;
    let src_op = req_op(inst, 1)?;
    let bval_op = req_op(inst, 2)?;
    let cval_op = req_op(inst, 3)?;
    let mask_op = req_op(inst, 4)?;

    let first_t = &warp_regs[exec_lanes[0]];
    let membermask = ctx.eval_u64(mask_op, first_t, inst.line)? as u32;
    if (active_mask & membermask) != membermask || (active_mask & !membermask) != 0 {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!(
                "shfl.sync membermask 0x{membermask:08x} disagrees with active lanes 0x{active_mask:08x}"
            ),
        });
    }

    let mut src_vals = [0u32; 32];
    for &lane in exec_lanes {
        src_vals[lane] = ctx.eval_u64(src_op, &warp_regs[lane], inst.line)? as u32;
    }

    let mode = if inst.has_modifier("bfly") {
        "bfly"
    } else if inst.has_modifier("down") {
        "down"
    } else if inst.has_modifier("up") {
        "up"
    } else if inst.has_modifier("idx") {
        "idx"
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported shfl mode `{}`", inst.full_mnemonic()),
        });
    };

    for &lane in exec_lanes {
        let th = &warp_regs[lane];
        let bval = (ctx.eval_u64(bval_op, th, inst.line)? & 0x1f) as usize;
        let cval = ctx.eval_u64(cval_op, th, inst.line)? as u32;
        let clamp = (cval & 0x1f) as usize;
        let segmask = ((cval >> 8) & 0x1f) as usize;
        let max_lane = (lane & segmask) | (clamp & !segmask);
        let min_lane = lane & segmask;

        let (src_lane, in_bounds) = match mode {
            "bfly" => {
                let j = lane ^ bval;
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
            "down" => {
                let j = lane + bval;
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
            "up" => {
                let low_clamp = clamp | min_lane;
                if lane >= bval && lane - bval >= low_clamp {
                    (lane - bval, true)
                } else {
                    (lane, false)
                }
            }
            _ => {
                let j = min_lane | (bval & !segmask);
                if j <= max_lane {
                    (j, true)
                } else {
                    (lane, false)
                }
            }
        };
        let out_val = src_vals[src_lane];
        let th_mut = &mut warp_regs[lane];
        match dst_op {
            Operand::Reg(r) => th_mut.set_u64(r, u64::from(out_val)),
            Operand::DualReg(r, p) => {
                if r != "_" {
                    th_mut.set_u64(r, u64::from(out_val));
                }
                if p != "_" {
                    th_mut.preds.insert(p.clone(), in_bounds);
                }
            }
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::InvalidOperand,
                    message: "shfl.sync invalid destination operand".to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Executes warp-collective `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16`.
pub(super) fn execute_ldmatrix(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    active_mask: u32,
    smem: &SmemState,
    ctx: &EvalCtx<'_>,
) -> Result<(), SimError> {
    if active_mask != 0xffff_ffff {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!("ldmatrix requires full warp active, got 0x{active_mask:08x}"),
        });
    }
    let count: usize = if inst.has_modifier("x4") {
        4
    } else if inst.has_modifier("x2") {
        2
    } else {
        1
    };
    let trans = inst.has_modifier("trans");
    let dst_regs = extract_tuple_regs(req_op(inst, 0)?);
    if dst_regs.len() != count {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "ldmatrix expected {count} dest regs, got {}",
                dst_regs.len()
            ),
        });
    }
    let addr_op = req_op(inst, 1)?;
    let mut mats = [[[0u16; 8]; 8]; 4];
    for (m, mat) in mats.iter_mut().enumerate().take(count) {
        for (r, row) in mat.iter_mut().enumerate() {
            let src_lane = m * 8 + r;
            let raw_addr = ctx.eval_mem_addr(addr_op, &warp_regs[src_lane], inst.line)?;
            let base = eval_smem_addr_u32(raw_addr, inst.line)? as usize;
            let slice = smem.bytes.get(base..base + 16).ok_or_else(|| SimError {
                line: inst.line,
                kind: SimErrorKind::SharedOob,
                message: format!(
                    "ldmatrix OOB at smem offset {base} + 16 > {}",
                    smem.bytes.len()
                ),
            })?;
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = u16::from_le_bytes([slice[2 * c], slice[2 * c + 1]]);
            }
        }
    }
    for (lane, th) in warp_regs.iter_mut().enumerate().take(32) {
        let g = lane / 4;
        let t = lane % 4;
        for (m, dst_reg) in dst_regs.iter().enumerate().take(count) {
            let (lo, hi) = if !trans {
                (mats[m][g][2 * t], mats[m][g][2 * t + 1])
            } else {
                (mats[m][2 * t][g], mats[m][2 * t + 1][g])
            };
            let packed = u32::from(lo) | (u32::from(hi) << 16);
            th.set_u64(dst_reg, u64::from(packed));
        }
    }
    Ok(())
}

fn extract_selector_pair(op: &Operand, line: u32) -> Result<(usize, usize), SimError> {
    match op {
        Operand::Tuple(v) if v.len() == 2 => {
            let a = match v[0] {
                Operand::ImmInt(x) if x >= 0 => x as usize,
                _ => {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: "invalid MMA scale selector byte_id".to_string(),
                    });
                }
            };
            let b = match v[1] {
                Operand::ImmInt(x) if x >= 0 => x as usize,
                _ => {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: "invalid MMA scale selector tid".to_string(),
                    });
                }
            };
            Ok((a, b))
        }
        _ => Err(SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: "expected `{byte_id, tid}` scale selector tuple".to_string(),
        }),
    }
}

/// Executes warp-collective `mma.sync.aligned` (BF16, F16, NVFP4, and MXFP8).
pub(super) fn execute_mma(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
) -> Result<(), SimError> {
    if active_mask != 0xffff_ffff {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!("mma.sync requires full warp active, got 0x{active_mask:08x}"),
        });
    }
    let desc = MmaDescriptor::parse(inst).map_err(|message| SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message,
    })?;
    let d_regs = extract_tuple_regs(req_op(inst, 0)?);
    let a_regs = extract_tuple_regs(req_op(inst, 1)?);
    let b_regs = extract_tuple_regs(req_op(inst, 2)?);
    let c_regs = extract_tuple_regs(req_op(inst, 3)?);
    if d_regs.len() != 4 || a_regs.len() != 4 || b_regs.len() != 2 || c_regs.len() != 4 {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: "mma.sync operand register tuple count mismatch".to_string(),
        });
    }

    let mut a_raw = [[0u32; 4]; 32];
    let mut b_raw = [[0u32; 2]; 32];
    let mut c_f32 = [[0.0f32; 4]; 32];
    for (lane, th) in warp_regs.iter().enumerate().take(32) {
        for i in 0..4 {
            a_raw[lane][i] = ctx.get_u64(th, &a_regs[i]) as u32;
            c_f32[lane][i] = ctx.get_f32(th, &c_regs[i]);
        }
        for i in 0..2 {
            b_raw[lane][i] = ctx.get_u64(th, &b_regs[i]) as u32;
        }
    }

    let mut d_mat = [[0.0f32; 8]; 16];
    for (lane, c_lane) in c_f32.iter().enumerate() {
        let g = lane / 4;
        let t = lane % 4;
        d_mat[g][2 * t] = c_lane[0];
        d_mat[g][2 * t + 1] = c_lane[1];
        d_mat[g + 8][2 * t] = c_lane[2];
        d_mat[g + 8][2 * t + 1] = c_lane[3];
    }

    match desc.kind {
        MmaKind::M16N8K64NvFp4 => {
            let mut a_mat = [[0.0f32; 64]; 16];
            let mut b_mat = [[0.0f32; 64]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for nib in 0..8 {
                    a_mat[g][t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][0] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g + 8][t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][1] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g][32 + t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][2] >> (4 * nib)) & 0xf) as u8);
                    a_mat[g + 8][32 + t * 8 + nib] =
                        e2m1_to_f32(((a_raw[lane][3] >> (4 * nib)) & 0xf) as u8);
                    b_mat[g][t * 8 + nib] =
                        e2m1_to_f32(((b_raw[lane][0] >> (4 * nib)) & 0xf) as u8);
                    b_mat[g][32 + t * 8 + nib] =
                        e2m1_to_f32(((b_raw[lane][1] >> (4 * nib)) & 0xf) as u8);
                }
            }
            let sfa_reg = req_reg(inst, 4)?;
            let (_byte_a, tid_a) = extract_selector_pair(req_op(inst, 5)?, inst.line)?;
            let sfb_reg = req_reg(inst, 6)?;
            let (_byte_b, tid_b) = extract_selector_pair(req_op(inst, 7)?, inst.line)?;
            let mut sfa_words = [0u32; 32];
            let mut sfb_words = [0u32; 32];
            for (lane, th) in warp_regs.iter().enumerate().take(32) {
                sfa_words[lane] = ctx.get_u64(th, sfa_reg) as u32;
                sfb_words[lane] = ctx.get_u64(th, sfb_reg) as u32;
            }
            for r in 0..16 {
                let sfa_lane = (r % 8) * 4 + ((tid_a & 1) * 2) + (r / 8);
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let mut sum = 0.0f32;
                    for sb in 0..4 {
                        let sa = ue4m3_to_f32(((sfa_words[sfa_lane] >> (8 * sb)) & 0xff) as u8);
                        let sb_v = ue4m3_to_f32(((sfb_words[sfb_lane] >> (8 * sb)) & 0xff) as u8);
                        let mut block_dot = 0.0f32;
                        for kk in (sb * 16)..((sb + 1) * 16) {
                            block_dot += a_mat[r][kk] * b_mat[n][kk];
                        }
                        sum += block_dot * (sa * sb_v);
                    }
                    d_mat[r][n] += sum;
                }
            }
        }
        MmaKind::M16N8K32MxFp8 => {
            let mut a_mat = [[0.0f32; 32]; 16];
            let mut b_mat = [[0.0f32; 32]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for b in 0..4 {
                    a_mat[g][t * 4 + b] = e4m3_to_f32(((a_raw[lane][0] >> (8 * b)) & 0xff) as u8);
                    a_mat[g + 8][t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][1] >> (8 * b)) & 0xff) as u8);
                    a_mat[g][16 + t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][2] >> (8 * b)) & 0xff) as u8);
                    a_mat[g + 8][16 + t * 4 + b] =
                        e4m3_to_f32(((a_raw[lane][3] >> (8 * b)) & 0xff) as u8);
                    b_mat[g][t * 4 + b] = e4m3_to_f32(((b_raw[lane][0] >> (8 * b)) & 0xff) as u8);
                    b_mat[g][16 + t * 4 + b] =
                        e4m3_to_f32(((b_raw[lane][1] >> (8 * b)) & 0xff) as u8);
                }
            }
            let sfa_reg = req_reg(inst, 4)?;
            let (byte_a, tid_a) = extract_selector_pair(req_op(inst, 5)?, inst.line)?;
            let sfb_reg = req_reg(inst, 6)?;
            let (byte_b, tid_b) = extract_selector_pair(req_op(inst, 7)?, inst.line)?;
            let mut sfa_words = [0u32; 32];
            let mut sfb_words = [0u32; 32];
            for (lane, th) in warp_regs.iter().enumerate().take(32) {
                sfa_words[lane] = ctx.get_u64(th, sfa_reg) as u32;
                sfb_words[lane] = ctx.get_u64(th, sfb_reg) as u32;
            }
            for r in 0..16 {
                let sfa_lane = (r % 8) * 4 + ((tid_a & 1) * 2) + (r / 8);
                let sa = ue8m0_to_f32(((sfa_words[sfa_lane] >> (8 * (byte_a & 3))) & 0xff) as u8);
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let sb_v =
                        ue8m0_to_f32(((sfb_words[sfb_lane] >> (8 * (byte_b & 3))) & 0xff) as u8);
                    let mut dot = 0.0f32;
                    for kk in 0..32 {
                        dot += a_mat[r][kk] * b_mat[n][kk];
                    }
                    d_mat[r][n] += dot * (sa * sb_v);
                }
            }
        }
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => {
            let is_f16 = desc.kind == MmaKind::M16N8K16F16;
            let decode16 = |u: u16| {
                if is_f16 {
                    f16_to_f32(u)
                } else {
                    bf16_to_f32(u)
                }
            };
            let mut a_mat = [[0.0f32; 16]; 16];
            let mut b_mat = [[0.0f32; 16]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                a_mat[g][2 * t] = decode16((a_raw[lane][0] & 0xffff) as u16);
                a_mat[g][2 * t + 1] = decode16((a_raw[lane][0] >> 16) as u16);
                a_mat[g + 8][2 * t] = decode16((a_raw[lane][1] & 0xffff) as u16);
                a_mat[g + 8][2 * t + 1] = decode16((a_raw[lane][1] >> 16) as u16);
                a_mat[g][8 + 2 * t] = decode16((a_raw[lane][2] & 0xffff) as u16);
                a_mat[g][8 + 2 * t + 1] = decode16((a_raw[lane][2] >> 16) as u16);
                a_mat[g + 8][8 + 2 * t] = decode16((a_raw[lane][3] & 0xffff) as u16);
                a_mat[g + 8][8 + 2 * t + 1] = decode16((a_raw[lane][3] >> 16) as u16);
                b_mat[g][2 * t] = decode16((b_raw[lane][0] & 0xffff) as u16);
                b_mat[g][2 * t + 1] = decode16((b_raw[lane][0] >> 16) as u16);
                b_mat[g][8 + 2 * t] = decode16((b_raw[lane][1] & 0xffff) as u16);
                b_mat[g][8 + 2 * t + 1] = decode16((b_raw[lane][1] >> 16) as u16);
            }
            for r in 0..16 {
                for n in 0..8 {
                    let mut dot = 0.0f32;
                    for kk in 0..16 {
                        dot += a_mat[r][kk] * b_mat[n][kk];
                    }
                    d_mat[r][n] += dot;
                }
            }
        }
    }

    for (lane, th) in warp_regs.iter_mut().enumerate().take(32) {
        let g = lane / 4;
        let t = lane % 4;
        th.set_f32(&d_regs[0], d_mat[g][2 * t]);
        th.set_f32(&d_regs[1], d_mat[g][2 * t + 1]);
        th.set_f32(&d_regs[2], d_mat[g + 8][2 * t]);
        th.set_f32(&d_regs[3], d_mat[g + 8][2 * t + 1]);
    }
    Ok(())
}
