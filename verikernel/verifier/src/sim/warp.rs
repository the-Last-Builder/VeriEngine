//! Warp-level collective and matrix instructions (`bar.warp.sync`, `elect.sync`,
//! `shfl.sync`, `ldmatrix`, and `mma.sync` for BF16/F16/NVFP4/MXFP8).

use super::alu::{EvalCtx, RegState};
use super::exec::TraceRecorder;
use super::memory::{
    SimError, SimErrorKind, SmemState, apply_tma_swizzle, eval_smem_addr_u32, extract_tuple_regs,
    req_op, req_reg,
};
use super::mma::{MmaDotInput, eval_mma_dot, eval_sm90_fp8_warp_mma_dot};
use crate::hw_numerics::{TensorCoreConfig, TensorCoreLowering, f16_to_f32};
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst, PtxTarget, WgmmaDescriptor};
use verikernel_core::ir::{DType, MmaKind, SwizzleKind, WgmmaInputKind};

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
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_ldmatrix(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    active_mask: u32,
    smem: &SmemState,
    ctx: &EvalCtx<'_>,
    c_idx: usize,
    warp_start: usize,
    mut trace: Option<&mut TraceRecorder>,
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
            if let Some(tr) = trace.as_deref_mut() {
                tr.record_shared_read(
                    c_idx,
                    base,
                    16,
                    c_idx,
                    warp_start + src_lane,
                    ctx.ctaid,
                    warp_regs[src_lane].tid,
                );
            }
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

/// Executes warp-collective `stmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_stmatrix(
    inst: &PtxInst,
    warp_regs: &[RegState],
    active_mask: u32,
    smem: &mut SmemState,
    ctx: &EvalCtx<'_>,
    c_idx: usize,
    warp_start: usize,
    mut trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    if active_mask != 0xffff_ffff {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!("stmatrix requires full warp active, got 0x{active_mask:08x}"),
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
    let addr_op = req_op(inst, 0)?;
    let src_regs = extract_tuple_regs(req_op(inst, 1)?);
    if src_regs.len() != count {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "stmatrix expected {count} source regs, got {}",
                src_regs.len()
            ),
        });
    }
    let mut mats = [[[0u16; 8]; 8]; 4];
    for (lane, th) in warp_regs.iter().enumerate().take(32) {
        let g = lane / 4;
        let t = lane % 4;
        for (m, src_reg) in src_regs.iter().enumerate().take(count) {
            let packed = ctx.get_u64(th, src_reg) as u32;
            let lo = (packed & 0xffff) as u16;
            let hi = (packed >> 16) as u16;
            if !trans {
                mats[m][g][2 * t] = lo;
                mats[m][g][2 * t + 1] = hi;
            } else {
                mats[m][2 * t][g] = lo;
                mats[m][2 * t + 1][g] = hi;
            }
        }
    }
    for (m, mat) in mats.iter().enumerate().take(count) {
        for (r, row) in mat.iter().enumerate() {
            let dst_lane = m * 8 + r;
            let raw_addr = ctx.eval_mem_addr(addr_op, &warp_regs[dst_lane], inst.line)?;
            let base = eval_smem_addr_u32(raw_addr, inst.line)? as usize;
            let mut row_bytes = [0u8; 16];
            for (c, &cell) in row.iter().enumerate() {
                let le = cell.to_le_bytes();
                row_bytes[2 * c] = le[0];
                row_bytes[2 * c + 1] = le[1];
            }
            smem.write_slice(base, &row_bytes, "stmatrix", true, inst.line)?;
            if let Some(tr) = trace.as_deref_mut() {
                tr.record_shared_write(
                    c_idx,
                    base,
                    16,
                    c_idx,
                    warp_start + dst_lane,
                    None,
                    ctx.ctaid,
                    warp_regs[dst_lane].tid,
                );
            }
        }
    }
    Ok(())
}

fn target_arch_from_ptx(target: &PtxTarget) -> verikernel_core::ir::TargetArch {
    match target {
        PtxTarget::Sm90 => verikernel_core::ir::TargetArch::Sm90,
        PtxTarget::Sm90a => verikernel_core::ir::TargetArch::Sm90a,
        PtxTarget::Sm120 => verikernel_core::ir::TargetArch::Sm120,
        PtxTarget::Sm120a | PtxTarget::Other(_) => verikernel_core::ir::TargetArch::Sm120a,
    }
}

fn eval_mma_dot_for_target(
    target: &PtxTarget,
    kind: MmaKind,
    input: MmaDotInput<'_>,
    c_bits: u32,
    d_is_f16: bool,
) -> u32 {
    let arch = target_arch_from_ptx(target);
    match TensorCoreLowering::for_mma(arch, kind, d_is_f16) {
        Some(TensorCoreLowering::HopperFp8ViaDualHmma { .. }) => {
            if let MmaDotInput::Fp8 {
                a,
                b,
                a_is_e5m2,
                b_is_e5m2,
            } = input
            {
                eval_sm90_fp8_warp_mma_dot(a, b, a_is_e5m2, b_is_e5m2, c_bits, d_is_f16)
            } else if d_is_f16 {
                0x7fff
            } else {
                0x7fff_ffff
            }
        }
        Some(TensorCoreLowering::Single(cfg)) => eval_mma_dot(input, c_bits, d_is_f16, &cfg),
        None => {
            if d_is_f16 {
                0x7fff
            } else {
                0x7fff_ffff
            }
        }
    }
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

/// Executes warp-collective `mma.sync.aligned` (BF16, F16, FP8, NVFP4, and MXFP8).
pub(super) fn execute_mma(
    inst: &PtxInst,
    warp_regs: &mut [RegState],
    active_mask: u32,
    ctx: &EvalCtx<'_>,
    target: &PtxTarget,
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
    let d_is_f16 = desc.d_dtype == DType::F16;
    let c_is_f16 = desc.c_dtype == DType::F16;
    let exp_d = if d_is_f16 { 2 } else { 4 };
    let exp_c = if c_is_f16 { 2 } else { 4 };
    let d_regs = extract_tuple_regs(req_op(inst, 0)?);
    let a_regs = extract_tuple_regs(req_op(inst, 1)?);
    let b_regs = extract_tuple_regs(req_op(inst, 2)?);
    let c_regs = extract_tuple_regs(req_op(inst, 3)?);
    if d_regs.len() != exp_d || a_regs.len() != 4 || b_regs.len() != 2 || c_regs.len() != exp_c {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: "mma.sync operand register tuple count mismatch".to_string(),
        });
    }

    let mut a_raw = [[0u32; 4]; 32];
    let mut b_raw = [[0u32; 2]; 32];
    let mut c_bits = [[0u32; 8]; 16];
    for (lane, th) in warp_regs.iter().enumerate().take(32) {
        let g = lane / 4;
        let t = lane % 4;
        for i in 0..4 {
            a_raw[lane][i] = ctx.get_u64(th, &a_regs[i]) as u32;
        }
        for i in 0..2 {
            b_raw[lane][i] = ctx.get_u64(th, &b_regs[i]) as u32;
        }
        if c_is_f16 {
            let c0 = ctx.get_u64(th, &c_regs[0]) as u32;
            let c1 = ctx.get_u64(th, &c_regs[1]) as u32;
            c_bits[g][2 * t] = f16_to_f32((c0 & 0xffff) as u16).to_bits();
            c_bits[g][2 * t + 1] = f16_to_f32((c0 >> 16) as u16).to_bits();
            c_bits[g + 8][2 * t] = f16_to_f32((c1 & 0xffff) as u16).to_bits();
            c_bits[g + 8][2 * t + 1] = f16_to_f32((c1 >> 16) as u16).to_bits();
        } else {
            c_bits[g][2 * t] = ctx.get_u64(th, &c_regs[0]) as u32;
            c_bits[g][2 * t + 1] = ctx.get_u64(th, &c_regs[1]) as u32;
            c_bits[g + 8][2 * t] = ctx.get_u64(th, &c_regs[2]) as u32;
            c_bits[g + 8][2 * t + 1] = ctx.get_u64(th, &c_regs[3]) as u32;
        }
    }

    let mut d_bits = [[0u32; 8]; 16];

    match desc.kind {
        MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            let mut a_mat = [[0u8; 32]; 16];
            let mut b_mat = [[0u8; 32]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for b in 0..4 {
                    a_mat[g][t * 4 + b] = ((a_raw[lane][0] >> (8 * b)) & 0xff) as u8;
                    a_mat[g + 8][t * 4 + b] = ((a_raw[lane][1] >> (8 * b)) & 0xff) as u8;
                    a_mat[g][16 + t * 4 + b] = ((a_raw[lane][2] >> (8 * b)) & 0xff) as u8;
                    a_mat[g + 8][16 + t * 4 + b] = ((a_raw[lane][3] >> (8 * b)) & 0xff) as u8;
                    b_mat[g][t * 4 + b] = ((b_raw[lane][0] >> (8 * b)) & 0xff) as u8;
                    b_mat[g][16 + t * 4 + b] = ((b_raw[lane][1] >> (8 * b)) & 0xff) as u8;
                }
            }
            for r in 0..16 {
                for n in 0..8 {
                    d_bits[r][n] = eval_mma_dot_for_target(
                        target,
                        desc.kind,
                        MmaDotInput::Fp8 {
                            a: &a_mat[r],
                            b: &b_mat[n],
                            a_is_e5m2,
                            b_is_e5m2,
                        },
                        c_bits[r][n],
                        d_is_f16,
                    );
                }
            }
        }
        MmaKind::M16N8K64NvFp4 => {
            let mut a_mat = [[0u8; 64]; 16];
            let mut b_mat = [[0u8; 64]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for nib in 0..8 {
                    a_mat[g][t * 8 + nib] = ((a_raw[lane][0] >> (4 * nib)) & 0xf) as u8;
                    a_mat[g + 8][t * 8 + nib] = ((a_raw[lane][1] >> (4 * nib)) & 0xf) as u8;
                    a_mat[g][32 + t * 8 + nib] = ((a_raw[lane][2] >> (4 * nib)) & 0xf) as u8;
                    a_mat[g + 8][32 + t * 8 + nib] = ((a_raw[lane][3] >> (4 * nib)) & 0xf) as u8;
                    b_mat[g][t * 8 + nib] = ((b_raw[lane][0] >> (4 * nib)) & 0xf) as u8;
                    b_mat[g][32 + t * 8 + nib] = ((b_raw[lane][1] >> (4 * nib)) & 0xf) as u8;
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
                let sfa = sfa_words[sfa_lane].to_le_bytes();
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let sfb = sfb_words[sfb_lane].to_le_bytes();
                    d_bits[r][n] = eval_mma_dot_for_target(
                        target,
                        desc.kind,
                        MmaDotInput::NvFp4 {
                            a: &a_mat[r],
                            b: &b_mat[n],
                            sfa,
                            sfb,
                        },
                        c_bits[r][n],
                        d_is_f16,
                    );
                }
            }
        }
        MmaKind::M16N8K32MxFp8 => {
            let mut a_mat = [[0u8; 32]; 16];
            let mut b_mat = [[0u8; 32]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                for b in 0..4 {
                    a_mat[g][t * 4 + b] = ((a_raw[lane][0] >> (8 * b)) & 0xff) as u8;
                    a_mat[g + 8][t * 4 + b] = ((a_raw[lane][1] >> (8 * b)) & 0xff) as u8;
                    a_mat[g][16 + t * 4 + b] = ((a_raw[lane][2] >> (8 * b)) & 0xff) as u8;
                    a_mat[g + 8][16 + t * 4 + b] = ((a_raw[lane][3] >> (8 * b)) & 0xff) as u8;
                    b_mat[g][t * 4 + b] = ((b_raw[lane][0] >> (8 * b)) & 0xff) as u8;
                    b_mat[g][16 + t * 4 + b] = ((b_raw[lane][1] >> (8 * b)) & 0xff) as u8;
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
                let sfa = ((sfa_words[sfa_lane] >> (8 * (byte_a & 3))) & 0xff) as u8;
                for n in 0..8 {
                    let sfb_lane = n * 4 + (tid_b & 3);
                    let sfb = ((sfb_words[sfb_lane] >> (8 * (byte_b & 3))) & 0xff) as u8;
                    d_bits[r][n] = eval_mma_dot_for_target(
                        target,
                        desc.kind,
                        MmaDotInput::MxFp8 {
                            a: &a_mat[r],
                            b: &b_mat[n],
                            sfa,
                            sfb,
                        },
                        c_bits[r][n],
                        d_is_f16,
                    );
                }
            }
        }
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => {
            let is_f16 = desc.kind == MmaKind::M16N8K16F16;
            let mut a_mat = [[0u16; 16]; 16];
            let mut b_mat = [[0u16; 16]; 8];
            for lane in 0..32 {
                let g = lane / 4;
                let t = lane % 4;
                a_mat[g][2 * t] = (a_raw[lane][0] & 0xffff) as u16;
                a_mat[g][2 * t + 1] = (a_raw[lane][0] >> 16) as u16;
                a_mat[g + 8][2 * t] = (a_raw[lane][1] & 0xffff) as u16;
                a_mat[g + 8][2 * t + 1] = (a_raw[lane][1] >> 16) as u16;
                a_mat[g][8 + 2 * t] = (a_raw[lane][2] & 0xffff) as u16;
                a_mat[g][8 + 2 * t + 1] = (a_raw[lane][2] >> 16) as u16;
                a_mat[g + 8][8 + 2 * t] = (a_raw[lane][3] & 0xffff) as u16;
                a_mat[g + 8][8 + 2 * t + 1] = (a_raw[lane][3] >> 16) as u16;
                b_mat[g][2 * t] = (b_raw[lane][0] & 0xffff) as u16;
                b_mat[g][2 * t + 1] = (b_raw[lane][0] >> 16) as u16;
                b_mat[g][8 + 2 * t] = (b_raw[lane][1] & 0xffff) as u16;
                b_mat[g][8 + 2 * t + 1] = (b_raw[lane][1] >> 16) as u16;
            }
            for r in 0..16 {
                for n in 0..8 {
                    let input = if is_f16 {
                        MmaDotInput::F16 {
                            a: &a_mat[r],
                            b: &b_mat[n],
                        }
                    } else {
                        MmaDotInput::Bf16 {
                            a: &a_mat[r],
                            b: &b_mat[n],
                        }
                    };
                    d_bits[r][n] =
                        eval_mma_dot_for_target(target, desc.kind, input, c_bits[r][n], d_is_f16);
                }
            }
        }
    }

    for (lane, th) in warp_regs.iter_mut().enumerate().take(32) {
        let g = lane / 4;
        let t = lane % 4;
        if d_is_f16 {
            let d0 = (d_bits[g][2 * t] & 0xffff) | ((d_bits[g][2 * t + 1] & 0xffff) << 16);
            let d1 = (d_bits[g + 8][2 * t] & 0xffff) | ((d_bits[g + 8][2 * t + 1] & 0xffff) << 16);
            th.set_u64(&d_regs[0], u64::from(d0));
            th.set_u64(&d_regs[1], u64::from(d1));
        } else {
            th.set_u64(&d_regs[0], u64::from(d_bits[g][2 * t]));
            th.set_u64(&d_regs[1], u64::from(d_bits[g][2 * t + 1]));
            th.set_u64(&d_regs[2], u64::from(d_bits[g + 8][2 * t]));
            th.set_u64(&d_regs[3], u64::from(d_bits[g + 8][2 * t + 1]));
        }
    }
    Ok(())
}

struct DecodedGmmaDesc {
    start_byte: usize,
    lbo_bytes: usize,
    sbo_bytes: usize,
    tile_base: usize,
    k_sub: usize,
    row_bytes: usize,
    swizzle: SwizzleKind,
}

fn decode_gmma_desc(raw: u64) -> DecodedGmmaDesc {
    let start_byte = ((raw & 0x3fff) as usize) * 16;
    let lbo_bytes = (((raw >> 16) & 0x3fff) as usize) * 16;
    let sbo_bytes = (((raw >> 32) & 0x3fff) as usize) * 16;
    let swizzle = match (raw >> 62) & 0x3 {
        0 => SwizzleKind::Linear,
        1 => SwizzleKind::Xor128B,
        2 => SwizzleKind::Xor64B,
        _ => SwizzleKind::Xor32B,
    };
    let sw_period = match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 1usize,
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
    };
    let k_sub = start_byte % sw_period;
    let tile_base = start_byte - k_sub;
    let row_bytes = if sbo_bytes > 0 { sbo_bytes / 8 } else { 32 };
    DecodedGmmaDesc {
        start_byte,
        lbo_bytes,
        sbo_bytes,
        tile_base,
        k_sub,
        row_bytes,
        swizzle,
    }
}

fn read_gmma_elem_bytes<'a>(
    desc: &DecodedGmmaDesc,
    smem: &'a SmemState,
    mn: usize,
    k: usize,
    elem_bytes: usize,
    is_mn_major: bool,
    line: u32,
) -> Result<(usize, &'a [u8]), SimError> {
    let phys = if desc.swizzle == SwizzleKind::Linear {
        if is_mn_major {
            let mn_byte = mn * elem_bytes;
            desc.start_byte
                + (k / 8) * desc.sbo_bytes
                + (k % 8) * 16
                + (mn_byte / 16) * desc.lbo_bytes
                + (mn_byte % 16)
        } else {
            let k_byte = k * elem_bytes;
            desc.start_byte
                + (mn / 8) * desc.sbo_bytes
                + (mn % 8) * 16
                + (k_byte / 16) * desc.lbo_bytes
                + (k_byte % 16)
        }
    } else {
        let lin_rel = if is_mn_major {
            k * desc.row_bytes + desc.k_sub + mn * elem_bytes
        } else {
            mn * desc.row_bytes + desc.k_sub + k * elem_bytes
        };
        desc.tile_base + apply_tma_swizzle(lin_rel, desc.swizzle)
    };
    let slice = smem.read_slice(phys, elem_bytes, "wgmma smem read", line)?;
    Ok((phys, slice))
}

/// Executes 128-thread warpgroup-collective Hopper `wgmma.mma_async.sync.aligned.m64nNk{16,32}`.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_wgmma(
    inst: &PtxInst,
    wg_regs: &mut [RegState],
    smem: &SmemState,
    ctx: &EvalCtx<'_>,
    c_idx: usize,
    wg_start: usize,
    mut trace: Option<&mut TraceRecorder>,
) -> Result<(), SimError> {
    if wg_regs.len() != 128 {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::ItsMaskMismatch,
            message: format!(
                "wgmma requires 128 warpgroup threads, got {}",
                wg_regs.len()
            ),
        });
    }
    let desc = WgmmaDescriptor::parse(inst).map_err(|message| SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message,
    })?;
    let n_dim = desc.kind.n_dim as usize;
    let num_n8 = n_dim / 8;
    let d_is_f16 = desc.d_dtype == DType::F16;
    let exp_d = if d_is_f16 { 2 * num_n8 } else { 4 * num_n8 };
    let d_regs = extract_tuple_regs(req_op(inst, 0)?);
    if d_regs.len() != exp_d {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "wgmma expected {exp_d} accumulator regs, got {}",
                d_regs.len()
            ),
        });
    }

    let th0 = &wg_regs[0];
    let scale_d = match inst.operands.get(3) {
        Some(op) => ctx.eval_u64(op, th0, inst.line)? != 0,
        None => true,
    };
    let neg_a = match inst.operands.get(4) {
        Some(op) => (ctx.eval_u64(op, th0, inst.line)? as i64) < 0,
        None => false,
    };
    let neg_b = match inst.operands.get(5) {
        Some(op) => (ctx.eval_u64(op, th0, inst.line)? as i64) < 0,
        None => false,
    };
    let is_fp8 = matches!(desc.kind.input, WgmmaInputKind::Fp8 { .. });
    let (trans_a, trans_b) = if is_fp8 {
        (false, false)
    } else if desc.a_in_regs {
        let tb = match inst.operands.get(6) {
            Some(op) => ctx.eval_u64(op, th0, inst.line)? != 0,
            None => false,
        };
        (false, tb)
    } else {
        let ta = match inst.operands.get(6) {
            Some(op) => ctx.eval_u64(op, th0, inst.line)? != 0,
            None => false,
        };
        let tb = match inst.operands.get(7) {
            Some(op) => ctx.eval_u64(op, th0, inst.line)? != 0,
            None => false,
        };
        (ta, tb)
    };

    let mut c_bits = vec![vec![0u32; n_dim]; 64];
    if scale_d {
        for wg_warp in 0..4 {
            let m_base = wg_warp * 16;
            for lane in 0..32 {
                let th = &wg_regs[wg_warp * 32 + lane];
                let g = lane / 4;
                let t = lane % 4;
                for nb in 0..num_n8 {
                    let col0 = nb * 8 + 2 * t;
                    let col1 = col0 + 1;
                    if d_is_f16 {
                        let d0 = ctx.get_u64(th, &d_regs[2 * nb]) as u32;
                        let d1 = ctx.get_u64(th, &d_regs[2 * nb + 1]) as u32;
                        c_bits[m_base + g][col0] = f16_to_f32((d0 & 0xffff) as u16).to_bits();
                        c_bits[m_base + g][col1] = f16_to_f32((d0 >> 16) as u16).to_bits();
                        c_bits[m_base + g + 8][col0] = f16_to_f32((d1 & 0xffff) as u16).to_bits();
                        c_bits[m_base + g + 8][col1] = f16_to_f32((d1 >> 16) as u16).to_bits();
                    } else {
                        c_bits[m_base + g][col0] = ctx.get_u64(th, &d_regs[4 * nb]) as u32;
                        c_bits[m_base + g][col1] = ctx.get_u64(th, &d_regs[4 * nb + 1]) as u32;
                        c_bits[m_base + g + 8][col0] = ctx.get_u64(th, &d_regs[4 * nb + 2]) as u32;
                        c_bits[m_base + g + 8][col1] = ctx.get_u64(th, &d_regs[4 * nb + 3]) as u32;
                    }
                }
            }
        }
    }

    let b_raw_desc = ctx.eval_u64(req_op(inst, 2)?, &wg_regs[0], inst.line)?;
    let b_desc = decode_gmma_desc(b_raw_desc);
    let Some(cfg) =
        TensorCoreConfig::for_wgmma(verikernel_core::ir::TargetArch::Sm90a, desc.kind, d_is_f16)
    else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: "wgmma.mma_async requires sm_90a target".to_string(),
        });
    };
    let mut d_bits = vec![vec![0u32; n_dim]; 64];

    match desc.kind.input {
        WgmmaInputKind::Bf16 | WgmmaInputKind::F16 => {
            let is_f16 = matches!(desc.kind.input, WgmmaInputKind::F16);
            let mut a_mat = [[0u16; 16]; 64];
            if desc.a_in_regs {
                let a_regs = extract_tuple_regs(req_op(inst, 1)?);
                if a_regs.len() != 4 {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("RS wgmma expects 4 A regs, got {}", a_regs.len()),
                    });
                }
                for wg_warp in 0..4 {
                    let m_base = wg_warp * 16;
                    for lane in 0..32 {
                        let th = &wg_regs[wg_warp * 32 + lane];
                        let g = lane / 4;
                        let t = lane % 4;
                        let r0 = ctx.get_u64(th, &a_regs[0]) as u32;
                        let r1 = ctx.get_u64(th, &a_regs[1]) as u32;
                        let r2 = ctx.get_u64(th, &a_regs[2]) as u32;
                        let r3 = ctx.get_u64(th, &a_regs[3]) as u32;
                        a_mat[m_base + g][2 * t] = (r0 & 0xffff) as u16;
                        a_mat[m_base + g][2 * t + 1] = (r0 >> 16) as u16;
                        a_mat[m_base + g + 8][2 * t] = (r1 & 0xffff) as u16;
                        a_mat[m_base + g + 8][2 * t + 1] = (r1 >> 16) as u16;
                        a_mat[m_base + g][8 + 2 * t] = (r2 & 0xffff) as u16;
                        a_mat[m_base + g][8 + 2 * t + 1] = (r2 >> 16) as u16;
                        a_mat[m_base + g + 8][8 + 2 * t] = (r3 & 0xffff) as u16;
                        a_mat[m_base + g + 8][8 + 2 * t + 1] = (r3 >> 16) as u16;
                    }
                }
            } else {
                let a_raw_desc = ctx.eval_u64(req_op(inst, 1)?, &wg_regs[0], inst.line)?;
                let a_desc = decode_gmma_desc(a_raw_desc);
                let tid0 = wg_regs[0].tid;
                for (m, row) in a_mat.iter_mut().enumerate() {
                    for (k, cell) in row.iter_mut().enumerate() {
                        let (phys, bytes) =
                            read_gmma_elem_bytes(&a_desc, smem, m, k, 2, trans_a, inst.line)?;
                        if let Some(tr) = trace.as_deref_mut() {
                            tr.record_shared_read(c_idx, phys, 2, c_idx, wg_start, ctx.ctaid, tid0);
                        }
                        *cell = u16::from_le_bytes([bytes[0], bytes[1]]);
                    }
                }
            }
            if neg_a {
                for row in &mut a_mat {
                    for cell in row {
                        *cell ^= 0x8000;
                    }
                }
            }
            let mut b_mat = vec![[0u16; 16]; n_dim];
            let tid0 = wg_regs[0].tid;
            for (n, row) in b_mat.iter_mut().enumerate() {
                for (k, cell) in row.iter_mut().enumerate() {
                    let (phys, bytes) =
                        read_gmma_elem_bytes(&b_desc, smem, n, k, 2, trans_b, inst.line)?;
                    if let Some(tr) = trace.as_deref_mut() {
                        tr.record_shared_read(c_idx, phys, 2, c_idx, wg_start, ctx.ctaid, tid0);
                    }
                    let mut v = u16::from_le_bytes([bytes[0], bytes[1]]);
                    if neg_b {
                        v ^= 0x8000;
                    }
                    *cell = v;
                }
            }
            for m in 0..64 {
                for n in 0..n_dim {
                    let input = if is_f16 {
                        MmaDotInput::F16 {
                            a: &a_mat[m],
                            b: &b_mat[n],
                        }
                    } else {
                        MmaDotInput::Bf16 {
                            a: &a_mat[m],
                            b: &b_mat[n],
                        }
                    };
                    d_bits[m][n] = eval_mma_dot(input, c_bits[m][n], d_is_f16, &cfg);
                }
            }
        }
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            let mut a_mat = [[0u8; 32]; 64];
            if desc.a_in_regs {
                let a_regs = extract_tuple_regs(req_op(inst, 1)?);
                if a_regs.len() != 4 {
                    return Err(SimError {
                        line: inst.line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("RS wgmma expects 4 A regs, got {}", a_regs.len()),
                    });
                }
                for wg_warp in 0..4 {
                    let m_base = wg_warp * 16;
                    for lane in 0..32 {
                        let th = &wg_regs[wg_warp * 32 + lane];
                        let g = lane / 4;
                        let t = lane % 4;
                        let r0 = ctx.get_u64(th, &a_regs[0]) as u32;
                        let r1 = ctx.get_u64(th, &a_regs[1]) as u32;
                        let r2 = ctx.get_u64(th, &a_regs[2]) as u32;
                        let r3 = ctx.get_u64(th, &a_regs[3]) as u32;
                        for b in 0..4 {
                            a_mat[m_base + g][4 * t + b] = ((r0 >> (8 * b)) & 0xff) as u8;
                            a_mat[m_base + g + 8][4 * t + b] = ((r1 >> (8 * b)) & 0xff) as u8;
                            a_mat[m_base + g][16 + 4 * t + b] = ((r2 >> (8 * b)) & 0xff) as u8;
                            a_mat[m_base + g + 8][16 + 4 * t + b] = ((r3 >> (8 * b)) & 0xff) as u8;
                        }
                    }
                }
            } else {
                let a_raw_desc = ctx.eval_u64(req_op(inst, 1)?, &wg_regs[0], inst.line)?;
                let a_desc = decode_gmma_desc(a_raw_desc);
                let tid0 = wg_regs[0].tid;
                for (m, row) in a_mat.iter_mut().enumerate() {
                    for (k, cell) in row.iter_mut().enumerate() {
                        let (phys, bytes) =
                            read_gmma_elem_bytes(&a_desc, smem, m, k, 1, false, inst.line)?;
                        if let Some(tr) = trace.as_deref_mut() {
                            tr.record_shared_read(c_idx, phys, 1, c_idx, wg_start, ctx.ctaid, tid0);
                        }
                        *cell = bytes[0];
                    }
                }
            }
            if neg_a {
                for row in &mut a_mat {
                    for cell in row {
                        *cell ^= 0x80;
                    }
                }
            }
            let mut b_mat = vec![[0u8; 32]; n_dim];
            let tid0 = wg_regs[0].tid;
            for (n, row) in b_mat.iter_mut().enumerate() {
                for (k, cell) in row.iter_mut().enumerate() {
                    let (phys, bytes) =
                        read_gmma_elem_bytes(&b_desc, smem, n, k, 1, false, inst.line)?;
                    if let Some(tr) = trace.as_deref_mut() {
                        tr.record_shared_read(c_idx, phys, 1, c_idx, wg_start, ctx.ctaid, tid0);
                    }
                    let mut v = bytes[0];
                    if neg_b {
                        v ^= 0x80;
                    }
                    *cell = v;
                }
            }
            for m in 0..64 {
                for n in 0..n_dim {
                    d_bits[m][n] = eval_mma_dot(
                        MmaDotInput::Fp8 {
                            a: &a_mat[m],
                            b: &b_mat[n],
                            a_is_e5m2,
                            b_is_e5m2,
                        },
                        c_bits[m][n],
                        d_is_f16,
                        &cfg,
                    );
                }
            }
        }
    }

    for wg_warp in 0..4 {
        let m_base = wg_warp * 16;
        for lane in 0..32 {
            let th = &mut wg_regs[wg_warp * 32 + lane];
            let g = lane / 4;
            let t = lane % 4;
            for nb in 0..num_n8 {
                let col0 = nb * 8 + 2 * t;
                let col1 = col0 + 1;
                if d_is_f16 {
                    let d0 = (d_bits[m_base + g][col0] & 0xffff)
                        | ((d_bits[m_base + g][col1] & 0xffff) << 16);
                    let d1 = (d_bits[m_base + g + 8][col0] & 0xffff)
                        | ((d_bits[m_base + g + 8][col1] & 0xffff) << 16);
                    th.set_u64(&d_regs[2 * nb], u64::from(d0));
                    th.set_u64(&d_regs[2 * nb + 1], u64::from(d1));
                } else {
                    th.set_u64(&d_regs[4 * nb], u64::from(d_bits[m_base + g][col0]));
                    th.set_u64(&d_regs[4 * nb + 1], u64::from(d_bits[m_base + g][col1]));
                    th.set_u64(&d_regs[4 * nb + 2], u64::from(d_bits[m_base + g + 8][col0]));
                    th.set_u64(&d_regs[4 * nb + 3], u64::from(d_bits[m_base + g + 8][col1]));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::hw_numerics::f32_to_f16_rn;
    use crate::ptx::parse_ptx;
    use crate::sim::{SimConfig, simulate_grid};

    #[test]
    fn mma_f16_accum_2reg_cd_layout_and_rne() {
        // Every lane fills A=1.0 (0x3c003c00), B=0.5 (0x38003800), C=(1.0, 2.0) in c0 and (-1.0, 0.5) in c1.
        // K=16 dot product = 16 * 1.0 * 0.5 = 8.0.
        // Expected D: d0=(9.0, 10.0), d1=(7.0, 8.5) across all 32 lanes!
        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry mma_f16_2reg(.param .u64 out_ptr)
{
    .reg .b32 %r<12>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %laneid;
    mov.b32 %r1, 0x3c003c00;
    mov.b32 %r2, 0x3c003c00;
    mov.b32 %r3, 0x3c003c00;
    mov.b32 %r4, 0x3c003c00;
    mov.b32 %r5, 0x38003800;
    mov.b32 %r6, 0x38003800;
    mov.b32 %r7, 0x40003c00;
    mov.b32 %r8, 0x3800bc00;
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
        {%r9, %r10},
        {%r1, %r2, %r3, %r4},
        {%r5, %r6},
        {%r7, %r8};
    mul.wide.u32 %rd1, %r0, 8;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r9;
    st.global.u32 [%rd2 + 4], %r10;
    ret;
}
"#;
        let module = parse_ptx(ptx).expect("parse f16 mma");
        let mut cfg = SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            ..Default::default()
        };
        cfg.buffers.insert("out_ptr".to_string(), vec![0u8; 32 * 8]);
        let res = simulate_grid(&module, "mma_f16_2reg", &cfg).expect("simulate f16 mma");
        let words: Vec<u32> = res.buffers["out_ptr"]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let exp_d0 = u32::from(f32_to_f16_rn(9.0)) | (u32::from(f32_to_f16_rn(10.0)) << 16);
        let exp_d1 = u32::from(f32_to_f16_rn(7.0)) | (u32::from(f32_to_f16_rn(8.5)) << 16);
        for lane in 0..32 {
            assert_eq!(words[lane * 2], exp_d0, "lane {lane} d0 mismatch");
            assert_eq!(words[lane * 2 + 1], exp_d1, "lane {lane} d1 mismatch");
        }
    }
}
