//! Per-thread register/predicate state, operand evaluation, scalar/packed ALU,
//! bit manipulation, floating-point math, and `cvt` numeric conversions.

use super::memory::{ResolvedTensorMap, SimError, SimErrorKind, TMAP_HANDLE_BASE, req_op, req_reg};
use super::numerics::{
    bf16_to_f32, bf16x2_binop, bf16x2_fma, cvt_e2m1x2_to_f16x2, cvt_e4m3x2_to_f16x2,
    cvt_f32x2_to_bf16x2_rn, cvt_f32x2_to_e2m1x2_rn_satfinite, cvt_f32x2_to_e4m3x2_rn_satfinite,
    cvt_f32x2_to_f16x2_rn, cvt_f32x2_to_ue8m0x2_rp_satfinite, cvt_ue8m0x2_to_bf16x2_rn, f16_to_f32,
    f16x2_binop, f16x2_fma, f32_to_bf16_rn, f32_to_e4m3_rn_satfinite, f32_to_f16_rn,
};
use crate::ptx::ast::{Operand, PtxInst};
use std::collections::BTreeMap;

/// Per-thread register file, predicate file, and static thread identity.
#[derive(Clone, Debug)]
pub(super) struct RegState {
    pub(super) tid: [u32; 3],
    pub(super) flat_tid: u32,
    pub(super) regs: BTreeMap<String, u64>,
    pub(super) preds: BTreeMap<String, bool>,
}

impl RegState {
    pub(super) fn new(tid: [u32; 3], flat_tid: u32) -> Self {
        Self {
            tid,
            flat_tid,
            regs: BTreeMap::new(),
            preds: BTreeMap::new(),
        }
    }

    pub(super) fn set_u64(&mut self, name: &str, val: u64) {
        self.regs.insert(name.to_string(), val);
    }

    pub(super) fn set_f32(&mut self, name: &str, val: f32) {
        self.regs.insert(name.to_string(), u64::from(val.to_bits()));
    }
}

/// Immutable per-CTA operand and symbol evaluation context shared across simulator helpers.
pub(super) struct EvalCtx<'a> {
    pub(super) ctaid: [u32; 3],
    pub(super) nctaid: [u32; 3],
    pub(super) ntid: [u32; 3],
    pub(super) rank: u32,
    pub(super) nrank: u32,
    pub(super) smem_syms: &'a BTreeMap<String, u32>,
    pub(super) data_syms: &'a BTreeMap<String, u64>,
    pub(super) tmap_syms: &'a BTreeMap<String, usize>,
    pub(super) tmaps: &'a [ResolvedTensorMap],
}

impl<'a> EvalCtx<'a> {
    pub(super) fn get_u64(&self, t: &RegState, name: &str) -> u64 {
        match name {
            "%tid.x" => u64::from(t.tid[0]),
            "%tid.y" => u64::from(t.tid[1]),
            "%tid.z" => u64::from(t.tid[2]),
            "%ntid.x" => u64::from(self.ntid[0]),
            "%ntid.y" => u64::from(self.ntid[1]),
            "%ntid.z" => u64::from(self.ntid[2]),
            "%ctaid.x" => u64::from(self.ctaid[0]),
            "%ctaid.y" => u64::from(self.ctaid[1]),
            "%ctaid.z" => u64::from(self.ctaid[2]),
            "%nctaid.x" => u64::from(self.nctaid[0]),
            "%nctaid.y" => u64::from(self.nctaid[1]),
            "%nctaid.z" => u64::from(self.nctaid[2]),
            "%laneid" => u64::from(t.flat_tid & 31),
            "%warpid" => u64::from(t.flat_tid >> 5),
            "%cluster_ctarank" => u64::from(self.rank),
            "%cluster_nctarank" => u64::from(self.nrank),
            _ => t.regs.get(name).copied().unwrap_or(0),
        }
    }

    pub(super) fn get_f32(&self, t: &RegState, name: &str) -> f32 {
        f32::from_bits(self.get_u64(t, name) as u32)
    }

    pub(super) fn eval_u64(&self, op: &Operand, t: &RegState, line: u32) -> Result<u64, SimError> {
        match op {
            Operand::Reg(r) => Ok(self.get_u64(t, r)),
            Operand::ImmInt(v) => Ok(*v as u64),
            Operand::ImmF32Bits(b) => Ok(u64::from(*b)),
            Operand::ImmF64Bits(b) => Ok(*b),
            Operand::Ident(name) => {
                if let Some(&o) = self.smem_syms.get(name) {
                    Ok(u64::from(o))
                } else if let Some(&addr) = self.data_syms.get(name) {
                    Ok(addr)
                } else if let Some(&tidx) = self.tmap_syms.get(name) {
                    Ok(TMAP_HANDLE_BASE + tidx as u64)
                } else {
                    Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("unknown shared/symbol identifier `{name}`"),
                    })
                }
            }
            _ => Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("cannot evaluate `{op}` as integer operand"),
            }),
        }
    }

    pub(super) fn eval_f32(&self, op: &Operand, t: &RegState, line: u32) -> Result<f32, SimError> {
        match op {
            Operand::Reg(r) => Ok(self.get_f32(t, r)),
            Operand::ImmF32Bits(b) => Ok(f32::from_bits(*b)),
            Operand::ImmInt(v) => Ok(*v as f32),
            _ => Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("cannot evaluate `{op}` as f32 operand"),
            }),
        }
    }

    pub(super) fn eval_f64(&self, op: &Operand, t: &RegState, line: u32) -> Result<f64, SimError> {
        match op {
            Operand::Reg(r) => Ok(f64::from_bits(self.get_u64(t, r))),
            Operand::ImmF64Bits(b) => Ok(f64::from_bits(*b)),
            Operand::ImmF32Bits(b) => Ok(f64::from(f32::from_bits(*b))),
            Operand::ImmInt(v) => Ok(*v as f64),
            _ => Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("cannot evaluate `{op}` as f64 operand"),
            }),
        }
    }

    pub(super) fn eval_mem_addr(
        &self,
        op: &Operand,
        t: &RegState,
        line: u32,
    ) -> Result<u64, SimError> {
        match op {
            Operand::Mem { base, offset } => {
                let b = if base.starts_with('%') {
                    self.get_u64(t, base)
                } else if let Some(&s) = self.smem_syms.get(base) {
                    u64::from(s)
                } else if let Some(&addr) = self.data_syms.get(base) {
                    addr
                } else if let Some(&tidx) = self.tmap_syms.get(base) {
                    TMAP_HANDLE_BASE + tidx as u64
                } else {
                    return Err(SimError {
                        line,
                        kind: SimErrorKind::InvalidOperand,
                        message: format!("unknown memory base symbol `{base}`"),
                    });
                };
                Ok(b.wrapping_add(*offset as u64))
            }
            _ => self.eval_u64(op, t, line),
        }
    }

    pub(super) fn resolve_tmap_idx(
        &self,
        base: &str,
        t: &RegState,
        line: u32,
    ) -> Result<usize, SimError> {
        if base.starts_with('%') {
            let v = self.get_u64(t, base);
            if v >= TMAP_HANDLE_BASE {
                let idx = (v - TMAP_HANDLE_BASE) as usize;
                if idx < self.tmaps.len() {
                    return Ok(idx);
                }
            }
            return Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("register `{base}` does not hold a valid CUtensorMap handle"),
            });
        }
        self.tmap_syms.get(base).copied().ok_or_else(|| SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: format!("unknown CUtensorMap symbol `{base}`"),
        })
    }
}

fn eval_pred_op(op: &Operand, t: &RegState, line: u32) -> Result<bool, SimError> {
    match op {
        Operand::Reg(pr) => Ok(t.preds.get(pr).copied().unwrap_or(false)),
        Operand::ImmInt(v) => Ok(*v != 0),
        other => Err(SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: format!("expected predicate operand, got `{other}`"),
        }),
    }
}

pub(super) fn write_loaded_operand(
    op: &Operand,
    bytes: &[u8],
    elem_bytes: usize,
    t: &mut RegState,
) {
    let write_lane = |t: &mut RegState, i: usize, r: &str| {
        let mut buf = [0u8; 8];
        let start = i * elem_bytes;
        let len = elem_bytes.min(bytes.len().saturating_sub(start)).min(8);
        if let Some(src) = bytes.get(start..start + len) {
            buf[..len].copy_from_slice(src);
        }
        t.set_u64(r, u64::from_le_bytes(buf));
    };
    match op {
        Operand::Reg(r) if r != "_" => write_lane(t, 0, r),
        Operand::Tuple(items) => {
            // Enumerate BEFORE skipping `Operand::Discard` so `{_, %r1, _, %r3}` preserves lane indices!
            for (i, item) in items.iter().enumerate() {
                if let Operand::Reg(r) = item
                    && r != "_"
                {
                    write_lane(t, i, r);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn read_store_operand(
    op: &Operand,
    elem_bytes: usize,
    vec_len: usize,
    t: &RegState,
    ctx: &EvalCtx<'_>,
    line: u32,
) -> Result<Vec<u8>, SimError> {
    let mut out = Vec::with_capacity(elem_bytes * vec_len);
    let items: Vec<&Operand> = match op {
        Operand::Tuple(v) => v.iter().collect(),
        single => vec![single],
    };
    for item in items.into_iter().take(vec_len) {
        let val = ctx.eval_u64(item, t, line)?;
        let le = val.to_le_bytes();
        out.extend_from_slice(&le[..elem_bytes.min(8)]);
    }
    Ok(out)
}

/// Attempts to execute a pure register/predicate ALU, conversion, bit-manipulation, or math
/// instruction on a single thread. Returns `Ok(true)` if handled, `Ok(false)` otherwise.
pub(super) fn try_execute_alu(
    inst: &PtxInst,
    t: &mut RegState,
    ctx: &EvalCtx<'_>,
) -> Result<bool, SimError> {
    match inst.opcode.as_str() {
        "mov" => execute_mov(inst, t, ctx)?,
        "add" | "sub" | "mul" | "div" | "rem" | "and" | "or" | "xor" | "shl" | "shr" | "min"
        | "max" => execute_alu_bin(inst, t, ctx)?,
        "not" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("pred") {
                let p = eval_pred_op(req_op(inst, 1)?, t, inst.line)?;
                t.preds.insert(dst, !p);
            } else {
                let v = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(&dst, !v);
            }
        }
        "mad" | "fma" => execute_fma_mad(inst, t, ctx)?,
        "setp" => execute_setp(inst, t, ctx)?,
        "selp" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("pred") {
                let a = eval_pred_op(req_op(inst, 1)?, t, inst.line)?;
                let b = eval_pred_op(req_op(inst, 2)?, t, inst.line)?;
                let p = eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
                t.preds.insert(dst, if p { a } else { b });
            } else {
                let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
                let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
                let p = eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
                t.set_u64(&dst, if p { a } else { b });
            }
        }
        "cvt" => execute_cvt(inst, t, ctx)?,
        "copysign" => {
            // PTX ISA order: sign bit from `op[1]` (`a`), magnitude bits from `op[2]` (`b`).
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("f64") {
                let a_bits = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
                let b_bits = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
                let res = (a_bits & 0x8000_0000_0000_0000) | (b_bits & 0x7fff_ffff_ffff_ffff);
                t.set_u64(&dst, res);
            } else if inst.has_modifier("f32") {
                let a_bits = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
                let b_bits = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
                let res = (a_bits & 0x8000_0000) | (b_bits & 0x7fff_ffff);
                t.set_u64(&dst, u64::from(res));
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported copysign variant `{}`", inst.full_mnemonic()),
                });
            }
        }
        "lop3" => execute_lop3(inst, t, ctx)?,
        "bfe" => execute_bfe(inst, t, ctx)?,
        "bfi" => execute_bfi(inst, t, ctx)?,
        "bfind" => execute_bfind(inst, t, ctx)?,
        "brev" => {
            let dst = req_reg(inst, 0)?.to_string();
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let out = if inst.has_modifier("b64") {
                a.reverse_bits()
            } else {
                u64::from((a as u32).reverse_bits())
            };
            t.set_u64(&dst, out);
        }
        "clz" => {
            let dst = req_reg(inst, 0)?.to_string();
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let out = if inst.has_modifier("b64") {
                a.leading_zeros()
            } else {
                (a as u32).leading_zeros()
            };
            t.set_u64(&dst, u64::from(out));
        }
        "popc" => {
            let dst = req_reg(inst, 0)?.to_string();
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let out = if inst.has_modifier("b64") {
                a.count_ones()
            } else {
                (a as u32).count_ones()
            };
            t.set_u64(&dst, u64::from(out));
        }
        "rsqrt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, 1.0f32 / x.sqrt());
        }
        "sqrt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.sqrt());
        }
        "rcp" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, 1.0f32 / x);
        }
        "ex2" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.exp2());
        }
        "lg2" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.log2());
        }
        "sin" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.sin());
        }
        "cos" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.cos());
        }
        "tanh" => {
            let dst = req_reg(inst, 0)?.to_string();
            let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
            t.set_f32(&dst, x.tanh());
        }
        "neg" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("f32") {
                let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
                t.set_f32(&dst, -x);
            } else {
                let x = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as i64;
                t.set_u64(&dst, x.wrapping_neg() as u64);
            }
        }
        "abs" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("f32") {
                let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
                t.set_f32(&dst, x.abs());
            } else if inst.has_modifier("s32") {
                let x = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as i32;
                t.set_u64(&dst, u64::from(x.wrapping_abs() as u32));
            } else if inst.has_modifier("s64") {
                let x = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as i64;
                t.set_u64(&dst, x.wrapping_abs() as u64);
            } else {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported abs variant `{}`", inst.full_mnemonic()),
                });
            }
        }
        "prmt" => execute_prmt(inst, t, ctx)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn execute_mov(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst_op = req_op(inst, 0)?;
    let src_op = req_op(inst, 1)?;
    if inst.has_modifier("pred") {
        let dst = req_reg(inst, 0)?.to_string();
        let val = eval_pred_op(src_op, t, inst.line)?;
        t.preds.insert(dst, val);
        return Ok(());
    }
    let is_64 = inst.has_modifier("b64")
        || inst.has_modifier("u64")
        || inst.has_modifier("s64")
        || inst.has_modifier("f64");
    let is_16 = inst.has_modifier("b16")
        || inst.has_modifier("u16")
        || inst.has_modifier("s16")
        || inst.has_modifier("f16")
        || inst.has_modifier("bf16");
    let total_bits: u32 = if is_64 {
        64
    } else if is_16 {
        16
    } else {
        32
    };
    match (dst_op, src_op) {
        (Operand::Reg(dst), Operand::Tuple(items)) if matches!(items.len(), 2 | 4) => {
            let lane_bits = total_bits / (items.len() as u32);
            let lane_mask = if lane_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << lane_bits) - 1
            };
            let mut packed = 0u64;
            for (i, item) in items.iter().enumerate() {
                let v = ctx.eval_u64(item, t, inst.line)?;
                packed |= (v & lane_mask) << ((i as u32) * lane_bits);
            }
            t.set_u64(dst, packed);
        }
        (Operand::Tuple(items), src) if matches!(items.len(), 2 | 4) => {
            let val = ctx.eval_u64(src, t, inst.line)?;
            let lane_bits = total_bits / (items.len() as u32);
            let lane_mask = if lane_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << lane_bits) - 1
            };
            for (i, item) in items.iter().enumerate() {
                if let Operand::Reg(r) = item
                    && r != "_"
                {
                    let lane_val = (val >> ((i as u32) * lane_bits)) & lane_mask;
                    t.set_u64(r, lane_val);
                }
            }
        }
        (Operand::Reg(dst), src) => {
            let val = ctx.eval_u64(src, t, inst.line)?;
            t.set_u64(dst, val);
        }
        _ => {
            return Err(SimError {
                line: inst.line,
                kind: SimErrorKind::InvalidOperand,
                message: format!(
                    "unsupported mov operands `{dst_op}`, `{src_op}` in `{}`",
                    inst.full_mnemonic()
                ),
            });
        }
    }
    Ok(())
}

fn execute_lop3(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
    let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
    let lut = (ctx.eval_u64(req_op(inst, 4)?, t, inst.line)? & 0xff) as u8;
    let mut out = 0u32;
    for pat in 0u32..8 {
        if ((lut >> pat) & 1) != 0 {
            let ma = if (pat & 4) != 0 { a } else { !a };
            let mb = if (pat & 2) != 0 { b } else { !b };
            let mc = if (pat & 1) != 0 { c } else { !c };
            out |= ma & mb & mc;
        }
    }
    t.set_u64(&dst, u64::from(out));
    Ok(())
}

fn execute_bfe(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let pos = (ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? & 0xff) as u32;
    let len = (ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? & 0xff) as u32;
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
    let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
    let msb: u32 = if is_64 { 63 } else { 31 };
    let sbit: u64 = if !is_signed || len == 0 {
        0
    } else {
        let spos = pos.saturating_add(len - 1).min(msb);
        (a >> spos) & 1
    };
    let mut out = 0u64;
    for i in 0..=msb {
        let bit = if i < len && pos.saturating_add(i) <= msb {
            (a >> (pos + i)) & 1
        } else {
            sbit
        };
        out |= bit << i;
    }
    t.set_u64(&dst, if is_64 { out } else { u64::from(out as u32) });
    Ok(())
}

fn execute_bfi(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let f = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let a = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let pos = (ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? & 0xff) as u32;
    let len = (ctx.eval_u64(req_op(inst, 4)?, t, inst.line)? & 0xff) as u32;
    let is_64 = inst.has_modifier("b64");
    let msb: u32 = if is_64 { 63 } else { 31 };
    let mut out = if is_64 { a } else { u64::from(a as u32) };
    for i in 0..len {
        let dst_bit = pos.saturating_add(i);
        if dst_bit > msb {
            break;
        }
        let bit = (f >> i) & 1;
        out = (out & !(1u64 << dst_bit)) | (bit << dst_bit);
    }
    t.set_u64(&dst, if is_64 { out } else { u64::from(out as u32) });
    Ok(())
}

fn execute_bfind(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
    let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
    let shiftamt = inst.has_modifier("shiftamt");
    let msb: u32 = if is_64 { 63 } else { 31 };
    let (target_bit, start_bit) = if is_signed {
        let sign = (a >> msb) & 1;
        (1u64 ^ sign, msb - 1)
    } else {
        (1u64, msb)
    };
    let mut found: u32 = u32::MAX;
    for i in (0..=start_bit).rev() {
        if ((a >> i) & 1) == target_bit {
            found = if shiftamt { msb - i } else { i };
            break;
        }
    }
    t.set_u64(&dst, u64::from(found));
    Ok(())
}

fn execute_prmt(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
    let sel = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
    let src_bytes: [u8; 8] = [
        (a & 0xff) as u8,
        ((a >> 8) & 0xff) as u8,
        ((a >> 16) & 0xff) as u8,
        ((a >> 24) & 0xff) as u8,
        (b & 0xff) as u8,
        ((b >> 8) & 0xff) as u8,
        ((b >> 16) & 0xff) as u8,
        ((b >> 24) & 0xff) as u8,
    ];
    let mut out = 0u32;
    for i in 0..4 {
        let s = ((sel >> (4 * i)) & 0x7) as usize;
        out |= u32::from(src_bytes[s]) << (8 * i);
    }
    t.set_u64(&dst, u64::from(out));
    Ok(())
}

fn execute_alu_bin(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    if inst.has_modifier("pred") {
        let a = eval_pred_op(req_op(inst, 1)?, t, inst.line)?;
        let b = eval_pred_op(req_op(inst, 2)?, t, inst.line)?;
        let res = match inst.opcode.as_str() {
            "and" => a && b,
            "or" => a || b,
            "xor" => a ^ b,
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported pred op `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.preds.insert(dst, res);
        return Ok(());
    }
    if inst.has_modifier("f16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let res = match inst.opcode.as_str() {
            "add" => f16x2_binop(a, b, |x, y| x + y),
            "sub" => f16x2_binop(a, b, |x, y| x - y),
            "mul" => f16x2_binop(a, b, |x, y| x * y),
            "max" => f16x2_binop(a, b, f32::max),
            "min" => f16x2_binop(a, b, f32::min),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f16x2 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, u64::from(res));
        return Ok(());
    }
    if inst.has_modifier("bf16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let res = match inst.opcode.as_str() {
            "add" => bf16x2_binop(a, b, |x, y| x + y),
            "sub" => bf16x2_binop(a, b, |x, y| x - y),
            "mul" => bf16x2_binop(a, b, |x, y| x * y),
            "max" => bf16x2_binop(a, b, f32::max),
            "min" => bf16x2_binop(a, b, f32::min),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported bf16x2 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, u64::from(res));
        return Ok(());
    }
    if inst.has_modifier("f16") {
        let a = f16_to_f32((ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16);
        let b = f16_to_f32((ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? & 0xffff) as u16);
        let res = match inst.opcode.as_str() {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "max" => a.max(b),
            "min" => a.min(b),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f16 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, u64::from(f32_to_f16_rn(res)));
        return Ok(());
    }
    if inst.has_modifier("bf16") {
        let a = bf16_to_f32((ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16);
        let b = bf16_to_f32((ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? & 0xffff) as u16);
        let res = match inst.opcode.as_str() {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "max" => a.max(b),
            "min" => a.min(b),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported bf16 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, u64::from(f32_to_bf16_rn(res)));
        return Ok(());
    }
    if inst.has_modifier("f64") {
        let a = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f64(req_op(inst, 2)?, t, inst.line)?;
        let res = match inst.opcode.as_str() {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "div" => a / b,
            "max" => a.max(b),
            "min" => a.min(b),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f64 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, res.to_bits());
        return Ok(());
    }
    if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        let res = match inst.opcode.as_str() {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "div" => a / b,
            "max" => a.max(b),
            "min" => a.min(b),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f32 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_f32(&dst, res);
        return Ok(());
    }
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
    let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
    let res = if inst.opcode == "mul" && inst.has_modifier("hi") {
        if is_64 {
            if is_signed {
                ((i128::from(a as i64) * i128::from(b as i64)) >> 64) as u64
            } else {
                ((u128::from(a) * u128::from(b)) >> 64) as u64
            }
        } else if is_signed {
            u64::from(((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32)
        } else {
            u64::from(((u64::from(a as u32) * u64::from(b as u32)) >> 32) as u32)
        }
    } else if inst.opcode == "mul" && inst.has_modifier("wide") {
        if is_signed {
            (i64::from(a as i32) * i64::from(b as i32)) as u64
        } else {
            u64::from(a as u32) * u64::from(b as u32)
        }
    } else if is_64 {
        match inst.opcode.as_str() {
            "add" => a.wrapping_add(b),
            "sub" => a.wrapping_sub(b),
            "mul" => a.wrapping_mul(b),
            "div" => {
                if b == 0 {
                    0
                } else if is_signed {
                    (a as i64).wrapping_div(b as i64) as u64
                } else {
                    a / b
                }
            }
            "rem" => {
                if b == 0 {
                    0
                } else if is_signed {
                    (a as i64).wrapping_rem(b as i64) as u64
                } else {
                    a % b
                }
            }
            "and" => a & b,
            "or" => a | b,
            "xor" => a ^ b,
            "shl" => a.wrapping_shl(b as u32),
            "shr" => {
                if is_signed {
                    (a as i64).wrapping_shr(b as u32) as u64
                } else {
                    a.wrapping_shr(b as u32)
                }
            }
            "min" => {
                if is_signed {
                    (a as i64).min(b as i64) as u64
                } else {
                    a.min(b)
                }
            }
            "max" => {
                if is_signed {
                    (a as i64).max(b as i64) as u64
                } else {
                    a.max(b)
                }
            }
            _ => 0,
        }
    } else {
        let a32 = a as u32;
        let b32 = b as u32;
        let r32 = match inst.opcode.as_str() {
            "add" => a32.wrapping_add(b32),
            "sub" => a32.wrapping_sub(b32),
            "mul" => a32.wrapping_mul(b32),
            "div" => {
                if b32 == 0 {
                    0
                } else if is_signed {
                    (a32 as i32).wrapping_div(b32 as i32) as u32
                } else {
                    a32 / b32
                }
            }
            "rem" => {
                if b32 == 0 {
                    0
                } else if is_signed {
                    (a32 as i32).wrapping_rem(b32 as i32) as u32
                } else {
                    a32 % b32
                }
            }
            "and" => a32 & b32,
            "or" => a32 | b32,
            "xor" => a32 ^ b32,
            "shl" => a32.wrapping_shl(b32),
            "shr" => {
                if is_signed {
                    (a32 as i32).wrapping_shr(b32) as u32
                } else {
                    a32.wrapping_shr(b32)
                }
            }
            "min" => {
                if is_signed {
                    (a32 as i32).min(b32 as i32) as u32
                } else {
                    a32.min(b32)
                }
            }
            "max" => {
                if is_signed {
                    (a32 as i32).max(b32 as i32) as u32
                } else {
                    a32.max(b32)
                }
            }
            _ => 0,
        };
        u64::from(r32)
    };
    t.set_u64(&dst, res);
    Ok(())
}

fn execute_fma_mad(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    if inst.has_modifier("f16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
        t.set_u64(&dst, u64::from(f16x2_fma(a, b, c)));
        return Ok(());
    }
    if inst.has_modifier("bf16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
        t.set_u64(&dst, u64::from(bf16x2_fma(a, b, c)));
        return Ok(());
    }
    if inst.has_modifier("f64") {
        let a = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f64(req_op(inst, 2)?, t, inst.line)?;
        let c = ctx.eval_f64(req_op(inst, 3)?, t, inst.line)?;
        t.set_u64(&dst, a.mul_add(b, c).to_bits());
        return Ok(());
    }
    if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        let c = ctx.eval_f32(req_op(inst, 3)?, t, inst.line)?;
        t.set_f32(&dst, a.mul_add(b, c));
        return Ok(());
    }
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)?;
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
    let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
    let res = if inst.has_modifier("wide") {
        if is_signed {
            (i64::from(a as i32) * i64::from(b as i32)).wrapping_add(c as i64) as u64
        } else {
            (u64::from(a as u32) * u64::from(b as u32)).wrapping_add(c)
        }
    } else if inst.has_modifier("hi") {
        if is_64 {
            let hi = if is_signed {
                ((i128::from(a as i64) * i128::from(b as i64)) >> 64) as u64
            } else {
                ((u128::from(a) * u128::from(b)) >> 64) as u64
            };
            hi.wrapping_add(c)
        } else {
            let hi = if is_signed {
                ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32
            } else {
                ((u64::from(a as u32) * u64::from(b as u32)) >> 32) as u32
            };
            u64::from(hi.wrapping_add(c as u32))
        }
    } else if is_64 {
        a.wrapping_mul(b).wrapping_add(c)
    } else {
        u64::from((a as u32).wrapping_mul(b as u32).wrapping_add(c as u32))
    };
    t.set_u64(&dst, res);
    Ok(())
}

fn execute_setp(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let cmp = inst.modifiers.first().map(String::as_str).unwrap_or("eq");
    let mut res = if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        match cmp {
            "eq" => a == b,
            "ne" | "neu" => a != b,
            "lt" => a < b,
            "le" => a <= b,
            "gt" => a > b,
            "ge" => a >= b,
            _ => false,
        }
    } else {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
        let is_64 =
            inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
        let is_signed = inst.has_modifier("s32") || inst.has_modifier("s64");
        if is_signed {
            let (sa, sb) = if is_64 {
                (a as i64, b as i64)
            } else {
                (i64::from(a as i32), i64::from(b as i32))
            };
            match cmp {
                "eq" => sa == sb,
                "ne" => sa != sb,
                "lt" => sa < sb,
                "le" => sa <= sb,
                "gt" => sa > sb,
                "ge" => sa >= sb,
                _ => false,
            }
        } else {
            let (ua, ub) = if is_64 {
                (a, b)
            } else {
                (u64::from(a as u32), u64::from(b as u32))
            };
            match cmp {
                "eq" => ua == ub,
                "ne" => ua != ub,
                "lt" | "lo" => ua < ub,
                "le" | "ls" => ua <= ub,
                "gt" | "hi" => ua > ub,
                "ge" | "hs" => ua >= ub,
                _ => false,
            }
        }
    };
    if inst.has_modifier("and") {
        res = res && eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
    } else if inst.has_modifier("or") {
        res = res || eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
    }
    t.preds.insert(dst, res);
    Ok(())
}

fn execute_cvt(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let src_op = req_op(inst, 1)?;
    let full = inst.full_mnemonic();

    // 3-operand packed narrowing conversions (`op[1]` = HIGH, `op[2]` = LOW per PTX ISA!).
    if full.contains("bf16x2.f32") {
        let hi = ctx.eval_f32(src_op, t, inst.line)?;
        let lo = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        t.set_u64(&dst, u64::from(cvt_f32x2_to_bf16x2_rn(hi, lo)));
        return Ok(());
    }
    if full.contains("f16x2.f32") {
        let hi = ctx.eval_f32(src_op, t, inst.line)?;
        let lo = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        t.set_u64(&dst, u64::from(cvt_f32x2_to_f16x2_rn(hi, lo)));
        return Ok(());
    }
    if full.contains("e2m1x2.f32") {
        let hi = ctx.eval_f32(src_op, t, inst.line)?;
        let lo = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        t.set_u64(&dst, u64::from(cvt_f32x2_to_e2m1x2_rn_satfinite(hi, lo)));
        return Ok(());
    }
    if full.contains("e4m3x2.f32") {
        let hi = ctx.eval_f32(src_op, t, inst.line)?;
        let lo = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        t.set_u64(&dst, u64::from(cvt_f32x2_to_e4m3x2_rn_satfinite(hi, lo)));
        return Ok(());
    }
    if full.contains("ue8m0x2.f32") {
        let hi = ctx.eval_f32(src_op, t, inst.line)?;
        let lo = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        t.set_u64(&dst, u64::from(cvt_f32x2_to_ue8m0x2_rp_satfinite(hi, lo)));
        return Ok(());
    }

    let src_u = ctx.eval_u64(src_op, t, inst.line)?;
    if full.contains("bf16x2.ue8m0x2") {
        t.set_u64(
            &dst,
            u64::from(cvt_ue8m0x2_to_bf16x2_rn((src_u & 0xffff) as u16)),
        );
    } else if full.contains("e4m3.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f32_to_e4m3_rn_satfinite(f)));
    } else if full.contains("f16x2.e2m1x2") {
        t.set_u64(&dst, u64::from(cvt_e2m1x2_to_f16x2((src_u & 0xff) as u8)));
    } else if full.contains("f16x2.e4m3x2") {
        t.set_u64(
            &dst,
            u64::from(cvt_e4m3x2_to_f16x2((src_u & 0xffff) as u16)),
        );
    } else if full.contains("f32.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        let out = if inst.has_modifier("sat") {
            if f.is_nan() {
                0.0f32
            } else {
                f.clamp(0.0, 1.0)
            }
        } else {
            f
        };
        t.set_f32(&dst, out);
    } else if full.contains("f64.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, f64::from(f).to_bits());
    } else if full.contains("f32.f64") {
        let f = ctx.eval_f64(src_op, t, inst.line)? as f32;
        let out = if inst.has_modifier("sat") {
            if f.is_nan() {
                0.0f32
            } else {
                f.clamp(0.0, 1.0)
            }
        } else {
            f
        };
        t.set_f32(&dst, out);
    } else if full.contains("bf16.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f32_to_bf16_rn(f)));
    } else if full.contains("f32.bf16") {
        t.set_f32(&dst, bf16_to_f32((src_u & 0xffff) as u16));
    } else if full.contains("f16.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f32_to_f16_rn(f)));
    } else if full.contains("f32.f16") {
        t.set_f32(&dst, f16_to_f32((src_u & 0xffff) as u16));
    } else if full.contains("f32.u32") {
        t.set_f32(&dst, (src_u as u32) as f32);
    } else if full.contains("f32.s32") {
        t.set_f32(&dst, (src_u as i32) as f32);
    } else if full.contains("u32.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from(f.max(0.0) as u32));
    } else if full.contains("s32.f32") {
        let f = ctx.eval_f32(src_op, t, inst.line)?;
        t.set_u64(&dst, u64::from((f as i32) as u32));
    } else if full.contains("u64.u32") || full.contains("s64.u32") {
        t.set_u64(&dst, u64::from(src_u as u32));
    } else if full.contains("s64.s32") || full.contains("u64.s32") {
        t.set_u64(&dst, i64::from(src_u as i32) as u64);
    } else if full.contains("u32.u64")
        || full.contains("s32.s64")
        || full.contains("u32.s64")
        || full.contains("s32.u64")
        || full.contains("u32.s32")
        || full.contains("s32.u32")
    {
        t.set_u64(&dst, u64::from(src_u as u32));
    } else if full.contains("u8.u32") || full.contains("u32.u8") || full.contains("u16.u8") {
        t.set_u64(&dst, src_u & 0xff);
    } else if full.contains("s32.s8") {
        t.set_u64(&dst, u64::from(i32::from(src_u as i8) as u32));
    } else if full.contains("u16.u32") || full.contains("u32.u16") {
        t.set_u64(&dst, src_u & 0xffff);
    } else if full.contains("s32.s16") {
        t.set_u64(&dst, u64::from(i32::from(src_u as i16) as u32));
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported cvt conversion `{full}` in simulator"),
        });
    }
    Ok(())
}
