//! Per-thread register/predicate state, operand evaluation, scalar/packed ALU,
//! bit manipulation, floating-point math, and `cvt` numeric conversions.

use super::memory::{
    ResolvedTensorMap, SimError, SimErrorKind, TMAP_HANDLE_BASE, TMAP_PARAM_RAW_BASE, req_op,
    req_reg,
};
use crate::hw_numerics::{
    CANONICAL_F32_QNAN, CANONICAL_F64_QNAN, Dy, FloatRoundMode, bf16_to_f32, bf16x2_binop,
    bf16x2_fma, cvt_e2m1x2_to_f16x2, cvt_e4m3x2_to_f16x2, cvt_e5m2x2_to_f16x2,
    cvt_f32x2_to_bf16x2_rn, cvt_f32x2_to_e2m1x2_rn_satfinite, cvt_f32x2_to_e4m3x2_rn_satfinite,
    cvt_f32x2_to_e5m2x2_rn_satfinite, cvt_f32x2_to_f16x2_rn, cvt_f32x2_to_ue8m0x2_rp_satfinite,
    cvt_ue8m0x2_to_bf16x2_rn, e4m3_to_f32, e5m2_to_f32, f16_to_f32, f16x2_binop, f16x2_fma,
    f32_to_bf16_rn, f32_to_e4m3_rn_satfinite, f32_to_e5m2_rn_satfinite, f32_to_f16_rn,
    round_dy_to_f32_signed, round_dy_to_f64_signed,
};
use crate::ptx::ast::{Operand, PtxInst};
use std::cmp::Ordering;
use std::collections::BTreeMap;

fn flush_f32_ftz(v: f32, ftz: bool) -> f32 {
    if !ftz {
        return v;
    }
    let bits = v.to_bits();
    if (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
        f32::from_bits(bits & 0x8000_0000)
    } else {
        v
    }
}

fn flush_f16_ftz(bits: u16, ftz: bool) -> u16 {
    if !ftz {
        return bits;
    }
    if (bits & 0x7c00) == 0 && (bits & 0x03ff) != 0 {
        bits & 0x8000
    } else {
        bits
    }
}

fn apply_sat_f32(v: f32, sat: bool) -> f32 {
    if !sat {
        return v;
    }
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

fn apply_sat_f64(v: f64, sat: bool) -> f64 {
    if !sat {
        return v;
    }
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

fn f32_min_max(a: f32, b: f32, is_max: bool, ftz: bool, nan_prop: bool) -> f32 {
    let a = flush_f32_ftz(a, ftz);
    let b = flush_f32_ftz(b, ftz);
    if nan_prop && (a.is_nan() || b.is_nan()) {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if a.is_nan() && b.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        let a_neg = (a.to_bits() >> 31) != 0;
        let b_neg = (b.to_bits() >> 31) != 0;
        return if is_max {
            if a_neg && b_neg { -0.0 } else { 0.0 }
        } else if a_neg || b_neg {
            -0.0
        } else {
            0.0
        };
    }
    if is_max {
        if a > b { a } else { b }
    } else if a < b {
        a
    } else {
        b
    }
}

fn f64_min_max(a: f64, b: f64, is_max: bool, nan_prop: bool) -> f64 {
    if nan_prop && (a.is_nan() || b.is_nan()) {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if a.is_nan() && b.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        let a_neg = (a.to_bits() >> 63) != 0;
        let b_neg = (b.to_bits() >> 63) != 0;
        return if is_max {
            if a_neg && b_neg { -0.0 } else { 0.0 }
        } else if a_neg || b_neg {
            -0.0
        } else {
            0.0
        };
    }
    if is_max {
        if a > b { a } else { b }
    } else if a < b {
        a
    } else {
        b
    }
}

fn f32_add_directed(a: f32, b: f32, mode: FloatRoundMode, ftz: bool) -> f32 {
    let a = flush_f32_ftz(a, ftz);
    let b = flush_f32_ftz(b, ftz);
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if a.is_infinite() || b.is_infinite() {
        let r = a + b;
        return if r.is_nan() {
            f32::from_bits(CANONICAL_F32_QNAN)
        } else {
            r
        };
    }
    if a == 0.0 && b == 0.0 {
        let a_neg = (a.to_bits() >> 31) != 0;
        let b_neg = (b.to_bits() >> 31) != 0;
        return if a_neg && b_neg {
            -0.0
        } else if !a_neg && !b_neg {
            0.0
        } else if mode == FloatRoundMode::Rm {
            -0.0
        } else {
            0.0
        };
    }
    if mode == FloatRoundMode::Rn {
        return flush_f32_ftz(a + b, ftz);
    }
    let (Some(da), Some(db)) = (
        Dy::from_f32_bits(a.to_bits()),
        Dy::from_f32_bits(b.to_bits()),
    ) else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    let sum = match da.cmp(&db.neg()) {
        Ordering::Equal => {
            return if mode == FloatRoundMode::Rm {
                -0.0
            } else {
                0.0
            };
        }
        Ordering::Greater => match mode {
            FloatRoundMode::Rp => da.add_up(db),
            _ => da.add_down(db),
        },
        Ordering::Less => match mode {
            FloatRoundMode::Rm => da.add_down(db),
            _ => da.add_up(db),
        },
    };
    f32::from_bits(round_dy_to_f32_signed(sum, false, mode, ftz))
}

fn f32_mul_directed(a: f32, b: f32, mode: FloatRoundMode, ftz: bool) -> f32 {
    let a = flush_f32_ftz(a, ftz);
    let b = flush_f32_ftz(b, ftz);
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    let neg = ((a.to_bits() ^ b.to_bits()) >> 31) != 0;
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return f32::from_bits(CANONICAL_F32_QNAN);
        }
        return if neg {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if a == 0.0 || b == 0.0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if mode == FloatRoundMode::Rn {
        return flush_f32_ftz(a * b, ftz);
    }
    let (Some(da), Some(db)) = (
        Dy::from_f32_bits(a.to_bits()),
        Dy::from_f32_bits(b.to_bits()),
    ) else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    // Exact product (`<= 48` bits <= 96-bit `Dy` cap).
    let prod = da.mul_down(db);
    f32::from_bits(round_dy_to_f32_signed(prod, neg, mode, ftz))
}

fn f32_fma_directed(a: f32, b: f32, c: f32, mode: FloatRoundMode, ftz: bool) -> f32 {
    let a = flush_f32_ftz(a, ftz);
    let b = flush_f32_ftz(b, ftz);
    let c = flush_f32_ftz(c, ftz);
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    let prod_neg = ((a.to_bits() ^ b.to_bits()) >> 31) != 0;
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return f32::from_bits(CANONICAL_F32_QNAN);
        }
        let p_inf = if prod_neg {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
        let r = p_inf + c;
        return if r.is_nan() {
            f32::from_bits(CANONICAL_F32_QNAN)
        } else {
            r
        };
    }
    if c.is_infinite() {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        let z = if prod_neg { -0.0 } else { 0.0 };
        return f32_add_directed(z, c, mode, ftz);
    }
    if mode == FloatRoundMode::Rn {
        return flush_f32_ftz(a.mul_add(b, c), ftz);
    }
    let (Some(da), Some(db), Some(dc)) = (
        Dy::from_f32_bits(a.to_bits()),
        Dy::from_f32_bits(b.to_bits()),
        Dy::from_f32_bits(c.to_bits()),
    ) else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    let prod = da.mul_down(db);
    let sum = match prod.cmp(&dc.neg()) {
        Ordering::Equal => {
            return if mode == FloatRoundMode::Rm {
                -0.0
            } else {
                0.0
            };
        }
        Ordering::Greater => match mode {
            FloatRoundMode::Rp => prod.add_up(dc),
            _ => prod.add_down(dc),
        },
        Ordering::Less => match mode {
            FloatRoundMode::Rm => prod.add_down(dc),
            _ => prod.add_up(dc),
        },
    };
    f32::from_bits(round_dy_to_f32_signed(sum, false, mode, ftz))
}

fn f32_div_directed(a: f32, b: f32, mode: FloatRoundMode, ftz: bool) -> f32 {
    let a = flush_f32_ftz(a, ftz);
    let b = flush_f32_ftz(b, ftz);
    if a.is_nan() || b.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    let neg = ((a.to_bits() ^ b.to_bits()) >> 31) != 0;
    if (a.is_infinite() && b.is_infinite()) || (a == 0.0 && b == 0.0) {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if a.is_infinite() || b == 0.0 {
        return if neg {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if b.is_infinite() || a == 0.0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if mode == FloatRoundMode::Rn {
        return flush_f32_ftz(a / b, ftz);
    }
    let (Some(da), Some(db)) = (
        Dy::from_f32_bits(a.to_bits()),
        Dy::from_f32_bits(b.to_bits()),
    ) else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    let q_opt = if mode == FloatRoundMode::Rm || (mode == FloatRoundMode::Rz && !neg) {
        da.div_down(db)
    } else {
        da.div_up(db)
    };
    let Some(q) = q_opt else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    f32::from_bits(round_dy_to_f32_signed(q, neg, mode, ftz))
}

fn f32_sqrt_directed(x: f32, mode: FloatRoundMode, ftz: bool) -> f32 {
    let x = flush_f32_ftz(x, ftz);
    if x.is_nan() {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if x == 0.0 {
        return x;
    }
    if x < 0.0 {
        return f32::from_bits(CANONICAL_F32_QNAN);
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if mode == FloatRoundMode::Rn {
        return flush_f32_ftz(x.sqrt(), ftz);
    }
    let Some(dx) = Dy::from_f32_bits(x.to_bits()) else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    let s_opt = if mode == FloatRoundMode::Rp {
        dx.sqrt_up()
    } else {
        dx.sqrt_down()
    };
    let Some(s) = s_opt else {
        return f32::from_bits(CANONICAL_F32_QNAN);
    };
    f32::from_bits(round_dy_to_f32_signed(s, false, mode, ftz))
}

fn f64_add_directed(a: f64, b: f64, mode: FloatRoundMode) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if a.is_infinite() || b.is_infinite() {
        let r = a + b;
        return if r.is_nan() {
            f64::from_bits(CANONICAL_F64_QNAN)
        } else {
            r
        };
    }
    if a == 0.0 && b == 0.0 {
        let a_neg = (a.to_bits() >> 63) != 0;
        let b_neg = (b.to_bits() >> 63) != 0;
        return if a_neg && b_neg {
            -0.0
        } else if !a_neg && !b_neg {
            0.0
        } else if mode == FloatRoundMode::Rm {
            -0.0
        } else {
            0.0
        };
    }
    if mode == FloatRoundMode::Rn {
        return a + b;
    }
    let (Some(da), Some(db)) = (Dy::from_f64_exact(a), Dy::from_f64_exact(b)) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    match da.cmp(&db.neg()) {
        Ordering::Equal => {
            if mode == FloatRoundMode::Rm {
                -0.0
            } else {
                0.0
            }
        }
        Ordering::Greater => match mode {
            FloatRoundMode::Rp => da.add_up(db).to_f64_up(),
            _ => da.add_down(db).to_f64_down(),
        },
        Ordering::Less => match mode {
            FloatRoundMode::Rm => da.add_down(db).to_f64_down(),
            _ => da.add_up(db).to_f64_up(),
        },
    }
}

fn f64_mul_directed(a: f64, b: f64, mode: FloatRoundMode) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    let neg = ((a.to_bits() ^ b.to_bits()) >> 63) != 0;
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return f64::from_bits(CANONICAL_F64_QNAN);
        }
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if a == 0.0 || b == 0.0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if mode == FloatRoundMode::Rn {
        return a * b;
    }
    let (Some(da), Some(db)) = (Dy::from_f64_exact(a), Dy::from_f64_exact(b)) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    // Normalized `f64` significands use at most 53 bits, so `da.m * db.m` is exact in `i128` (`<= 106` bits).
    let Some(prod_m) = da.m.checked_mul(db.m) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    let prod = Dy::normalize(prod_m, da.e + db.e);
    f64::from_bits(round_dy_to_f64_signed(prod, neg, mode))
}

fn f64_fma_directed(a: f64, b: f64, c: f64, mode: FloatRoundMode) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    let prod_neg = ((a.to_bits() ^ b.to_bits()) >> 63) != 0;
    if a.is_infinite() || b.is_infinite() {
        if a == 0.0 || b == 0.0 {
            return f64::from_bits(CANONICAL_F64_QNAN);
        }
        let p_inf = if prod_neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let r = p_inf + c;
        return if r.is_nan() {
            f64::from_bits(CANONICAL_F64_QNAN)
        } else {
            r
        };
    }
    if c.is_infinite() {
        return c;
    }
    if a == 0.0 || b == 0.0 {
        return f64_add_directed(if prod_neg { -0.0 } else { 0.0 }, c, mode);
    }
    if mode == FloatRoundMode::Rn {
        return a.mul_add(b, c);
    }
    let (Some(da), Some(db), Some(dc)) = (
        Dy::from_f64_exact(a),
        Dy::from_f64_exact(b),
        Dy::from_f64_exact(c),
    ) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    // Normalized `f64` significands use at most 53 bits, so `da.m * db.m` is exact in `i128` (`<= 106` bits).
    let Some(prod_m) = da.m.checked_mul(db.m) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    let prod = Dy::normalize(prod_m, da.e + db.e);
    let sum = match prod.cmp(&dc.neg()) {
        Ordering::Equal => {
            return if mode == FloatRoundMode::Rm {
                -0.0
            } else {
                0.0
            };
        }
        Ordering::Greater => match mode {
            FloatRoundMode::Rp => prod.add_up(dc),
            _ => prod.add_down(dc),
        },
        Ordering::Less => match mode {
            FloatRoundMode::Rm => prod.add_down(dc),
            _ => prod.add_up(dc),
        },
    };
    f64::from_bits(round_dy_to_f64_signed(sum, false, mode))
}

fn f64_div_directed(a: f64, b: f64, mode: FloatRoundMode) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    let neg = ((a.to_bits() ^ b.to_bits()) >> 63) != 0;
    if (a.is_infinite() && b.is_infinite()) || (a == 0.0 && b == 0.0) {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if a.is_infinite() || b == 0.0 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if b.is_infinite() || a == 0.0 {
        return if neg { -0.0 } else { 0.0 };
    }
    if mode == FloatRoundMode::Rn {
        return a / b;
    }
    let (Some(da), Some(db)) = (Dy::from_f64_exact(a), Dy::from_f64_exact(b)) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    let round_down = mode == FloatRoundMode::Rm || (mode == FloatRoundMode::Rz && !neg);
    let out = if round_down {
        da.div_down(db).map_or(f64::NAN, Dy::to_f64_down)
    } else {
        da.div_up(db).map_or(f64::NAN, Dy::to_f64_up)
    };
    if out == 0.0 && neg { -0.0 } else { out }
}

fn f64_sqrt_directed(x: f64, mode: FloatRoundMode) -> f64 {
    if x.is_nan() {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if x == 0.0 {
        return x;
    }
    if x < 0.0 {
        return f64::from_bits(CANONICAL_F64_QNAN);
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if mode == FloatRoundMode::Rn {
        return x.sqrt();
    }
    let Some(dx) = Dy::from_f64_exact(x) else {
        return f64::from_bits(CANONICAL_F64_QNAN);
    };
    if mode == FloatRoundMode::Rp {
        dx.sqrt_up().map_or(f64::NAN, Dy::to_f64_up)
    } else {
        dx.sqrt_down().map_or(f64::NAN, Dy::to_f64_down)
    }
}

fn round_float_to_int_f64(inst: &PtxInst, x: f64) -> f64 {
    if inst.has_modifier("rni") {
        x.round_ties_even()
    } else if inst.has_modifier("rmi") {
        x.floor()
    } else if inst.has_modifier("rpi") {
        x.ceil()
    } else {
        // `.rzi` (or default float-to-int truncation)
        x.trunc()
    }
}

fn cvt_f64_to_u32_sat(r: f64) -> u32 {
    if r.is_nan() || r <= 0.0 {
        0
    } else if r >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        r as u32
    }
}

fn cvt_f64_to_s32_sat(r: f64) -> i32 {
    if r.is_nan() {
        0
    } else if r <= f64::from(i32::MIN) {
        i32::MIN
    } else if r >= f64::from(i32::MAX) {
        i32::MAX
    } else {
        r as i32
    }
}

fn cvt_f64_to_u64_sat(r: f64) -> u64 {
    if r.is_nan() || r <= 0.0 {
        0
    } else if r >= 18_446_744_073_709_551_616.0_f64 {
        u64::MAX
    } else {
        r as u64
    }
}

fn cvt_f64_to_s64_sat(r: f64) -> i64 {
    if r.is_nan() {
        0
    } else if r <= -9_223_372_036_854_775_808.0_f64 {
        i64::MIN
    } else if r >= 9_223_372_036_854_775_808.0_f64 {
        i64::MAX
    } else {
        r as i64
    }
}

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
                    Ok(TMAP_PARAM_RAW_BASE + tidx as u64)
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
                    TMAP_PARAM_RAW_BASE + tidx as u64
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
            if (TMAP_PARAM_RAW_BASE..TMAP_HANDLE_BASE).contains(&v) {
                return Err(SimError {
                    line,
                    kind: SimErrorKind::InvalidOperand,
                    message: format!(
                        "TMA descriptor register `{base}` holds a raw `.param` offset; convert via `cvta.param.u64` before `cp.async.bulk.tensor`"
                    ),
                });
            }
            return Err(SimError {
                line,
                kind: SimErrorKind::InvalidOperand,
                message: format!("register `{base}` does not hold a valid CUtensorMap handle"),
            });
        }
        Err(SimError {
            line,
            kind: SimErrorKind::InvalidOperand,
            message: format!(
                "TMA descriptor `{base}` must be converted to a generic 64-bit pointer via `cvta.param.u64`"
            ),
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
            let ftz = inst.has_modifier("ftz");
            let sat = inst.has_modifier("sat");
            if inst.has_modifier("f64") {
                let x = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(&dst, apply_sat_f64(1.0f64 / x.sqrt(), sat).to_bits());
            } else {
                let x = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
                let res = apply_sat_f32(flush_f32_ftz(1.0f32 / x.sqrt(), ftz), sat);
                t.set_f32(&dst, res);
            }
        }
        "sqrt" => {
            let dst = req_reg(inst, 0)?.to_string();
            let ftz = inst.has_modifier("ftz");
            let sat = inst.has_modifier("sat");
            let mode = inst.parse_float_round_mode();
            if inst.has_modifier("f64") {
                let x = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(
                    &dst,
                    apply_sat_f64(f64_sqrt_directed(x, mode), sat).to_bits(),
                );
            } else {
                let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
                let res = apply_sat_f32(f32_sqrt_directed(x, mode, ftz), sat);
                t.set_f32(&dst, res);
            }
        }
        "rcp" => {
            let dst = req_reg(inst, 0)?.to_string();
            let ftz = inst.has_modifier("ftz");
            let sat = inst.has_modifier("sat");
            let mode = inst.parse_float_round_mode();
            if inst.has_modifier("f64") {
                let x = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(
                    &dst,
                    apply_sat_f64(f64_div_directed(1.0, x, mode), sat).to_bits(),
                );
            } else {
                let x = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
                let res = apply_sat_f32(f32_div_directed(1.0, x, mode, ftz), sat);
                t.set_f32(&dst, res);
            }
        }
        "ex2" => execute_unary_sfu(inst, t, ctx, true, f32::exp2)?,
        "lg2" => execute_unary_sfu(inst, t, ctx, false, f32::log2)?,
        "sin" => execute_unary_sfu(inst, t, ctx, false, f32::sin)?,
        "cos" => execute_unary_sfu(inst, t, ctx, false, f32::cos)?,
        "tanh" => execute_unary_sfu(inst, t, ctx, true, f32::tanh)?,
        "neg" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("f64") {
                let x = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(&dst, (-x).to_bits());
            } else if inst.has_modifier("f32") {
                let ftz = inst.has_modifier("ftz");
                let x = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
                t.set_f32(&dst, -x);
            } else {
                let x = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as i64;
                t.set_u64(&dst, x.wrapping_neg() as u64);
            }
        }
        "abs" => {
            let dst = req_reg(inst, 0)?.to_string();
            if inst.has_modifier("f64") {
                let x = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
                t.set_u64(&dst, x.abs().to_bits());
            } else if inst.has_modifier("f32") {
                let ftz = inst.has_modifier("ftz");
                let x = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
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
        "shf" => execute_shf(inst, t, ctx)?,
        "set" => execute_set(inst, t, ctx)?,
        "slct" => execute_slct(inst, t, ctx)?,
        "addc" | "subc" => {
            let dst = req_reg(inst, 0)?.to_string();
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
            let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64");
            let res = if is_64 {
                if inst.opcode == "addc" {
                    a.wrapping_add(b)
                } else {
                    a.wrapping_sub(b)
                }
            } else {
                let r32 = if inst.opcode == "addc" {
                    (a as u32).wrapping_add(b as u32)
                } else {
                    (a as u32).wrapping_sub(b as u32)
                };
                u64::from(r32)
            };
            t.set_u64(&dst, res);
        }
        "dp4a" => execute_dp4a(inst, t, ctx)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn execute_unary_sfu(
    inst: &PtxInst,
    t: &mut RegState,
    ctx: &EvalCtx<'_>,
    allow_half: bool,
    op: impl Fn(f32) -> f32,
) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let ftz = inst.has_modifier("ftz");
    let sat = inst.has_modifier("sat");
    if inst.has_modifier("f32") {
        let x = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
        t.set_f32(&dst, apply_sat_f32(flush_f32_ftz(op(x), ftz), sat));
        return Ok(());
    }
    if allow_half && inst.has_modifier("f16x2") {
        let raw = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let lo_in = flush_f16_ftz((raw & 0xffff) as u16, ftz);
        let hi_in = flush_f16_ftz((raw >> 16) as u16, ftz);
        let lo = flush_f16_ftz(
            f32_to_f16_rn(apply_sat_f32(op(f16_to_f32(lo_in)), sat)),
            ftz,
        );
        let hi = flush_f16_ftz(
            f32_to_f16_rn(apply_sat_f32(op(f16_to_f32(hi_in)), sat)),
            ftz,
        );
        t.set_u64(&dst, u64::from(u32::from(lo) | (u32::from(hi) << 16)));
        return Ok(());
    }
    if allow_half && inst.has_modifier("bf16x2") {
        let raw = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let lo_in = flush_f32_ftz(bf16_to_f32((raw & 0xffff) as u16), ftz);
        let hi_in = flush_f32_ftz(bf16_to_f32((raw >> 16) as u16), ftz);
        let lo = f32_to_bf16_rn(apply_sat_f32(flush_f32_ftz(op(lo_in), ftz), sat));
        let hi = f32_to_bf16_rn(apply_sat_f32(flush_f32_ftz(op(hi_in), ftz), sat));
        t.set_u64(&dst, u64::from(u32::from(lo) | (u32::from(hi) << 16)));
        return Ok(());
    }
    if allow_half && inst.has_modifier("f16") {
        let x_bits = flush_f16_ftz(
            (ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16,
            ftz,
        );
        let y = apply_sat_f32(op(f16_to_f32(x_bits)), sat);
        t.set_u64(&dst, u64::from(flush_f16_ftz(f32_to_f16_rn(y), ftz)));
        return Ok(());
    }
    if allow_half && inst.has_modifier("bf16") {
        let x = flush_f32_ftz(
            bf16_to_f32((ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16),
            ftz,
        );
        let y = apply_sat_f32(flush_f32_ftz(op(x), ftz), sat);
        t.set_u64(&dst, u64::from(f32_to_bf16_rn(y)));
        return Ok(());
    }
    Err(SimError {
        line: inst.line,
        kind: SimErrorKind::UnsupportedInstruction,
        message: format!(
            "unsupported {} variant `{}`",
            inst.opcode,
            inst.full_mnemonic()
        ),
    })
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
        let nib = ((sel >> (4 * i)) & 0xf) as usize;
        let byte = if nib < 8 {
            src_bytes[nib]
        } else if (src_bytes[nib & 7] & 0x80) != 0 {
            0xff
        } else {
            0x00
        };
        out |= u32::from(byte) << (8 * i);
    }
    t.set_u64(&dst, u64::from(out));
    Ok(())
}

fn execute_shf(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
    let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
    let shift = if inst.has_modifier("wrap") {
        c & 31
    } else {
        c.min(32)
    };
    let pair: u64 = (u64::from(b) << 32) | u64::from(a);
    let out = if inst.has_modifier("l") {
        ((pair << shift) >> 32) as u32
    } else {
        (pair >> shift) as u32
    };
    t.set_u64(&dst, u64::from(out));
    Ok(())
}

fn execute_set(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let cmp = inst.modifiers.first().map(String::as_str).unwrap_or("eq");
    let src_ty = inst.modifiers.last().map(String::as_str).unwrap_or("u32");
    let dst_ty = if inst.modifiers.len() >= 2 {
        inst.modifiers[inst.modifiers.len() - 2].as_str()
    } else {
        "u32"
    };
    let cond = match src_ty {
        "f32" => {
            let ftz = inst.has_modifier("ftz");
            let a = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
            let b = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
            let nan = a.is_nan() || b.is_nan();
            match cmp {
                "eq" => !nan && a == b,
                "ne" => !nan && a != b,
                "lt" => !nan && a < b,
                "le" => !nan && a <= b,
                "gt" => !nan && a > b,
                "ge" => !nan && a >= b,
                "equ" => nan || a == b,
                "neu" => nan || a != b,
                "ltu" => nan || a < b,
                "leu" => nan || a <= b,
                "gtu" => nan || a > b,
                "geu" => nan || a >= b,
                _ => false,
            }
        }
        "s16" | "s32" | "s64" => {
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
            let (sa, sb) = match src_ty {
                "s16" => (i64::from(a as i16), i64::from(b as i16)),
                "s32" => (i64::from(a as i32), i64::from(b as i32)),
                _ => (a as i64, b as i64),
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
        }
        _ => {
            let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
            let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
            let (ua, ub) = match src_ty {
                "u16" | "b16" => (u64::from(a as u16), u64::from(b as u16)),
                "u32" | "b32" => (u64::from(a as u32), u64::from(b as u32)),
                _ => (a, b),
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
    let out_bits: u64 = if dst_ty == "f32" {
        u64::from(if cond { 1.0f32.to_bits() } else { 0u32 })
    } else if cond {
        0xffff_ffffu64
    } else {
        0u64
    };
    t.set_u64(&dst, out_bits);
    Ok(())
}

fn execute_slct(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
    let choose_a = if inst.modifiers.last().map(String::as_str) == Some("f32") {
        let c = ctx.eval_f32(req_op(inst, 3)?, t, inst.line)?;
        c >= 0.0
    } else {
        let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as i32;
        c >= 0
    };
    t.set_u64(&dst, if choose_a { a } else { b });
    Ok(())
}

fn execute_dp4a(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
    let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
    let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
    let a_signed = inst.modifiers.first().map(String::as_str) == Some("s32");
    let b_signed = inst.modifiers.get(1).map(String::as_str) == Some("s32");
    let mut acc = c as i32;
    for i in 0..4 {
        let ba = ((a >> (8 * i)) & 0xff) as u8;
        let bb = ((b >> (8 * i)) & 0xff) as u8;
        let va = if a_signed {
            i32::from(ba as i8)
        } else {
            i32::from(ba)
        };
        let vb = if b_signed {
            i32::from(bb as i8)
        } else {
            i32::from(bb)
        };
        acc = acc.wrapping_add(va.wrapping_mul(vb));
    }
    t.set_u64(&dst, u64::from(acc as u32));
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
    let ftz = inst.has_modifier("ftz");
    let sat = inst.has_modifier("sat");
    let nan_prop = inst.has_modifier("NaN");
    let mode = inst.parse_float_round_mode();
    if inst.has_modifier("f16x2") {
        let mut a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let mut b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        if ftz {
            a = u32::from(flush_f16_ftz((a & 0xffff) as u16, true))
                | (u32::from(flush_f16_ftz((a >> 16) as u16, true)) << 16);
            b = u32::from(flush_f16_ftz((b & 0xffff) as u16, true))
                | (u32::from(flush_f16_ftz((b >> 16) as u16, true)) << 16);
        }
        let mut res = match inst.opcode.as_str() {
            "add" => f16x2_binop(a, b, |x, y| apply_sat_f32(x + y, sat)),
            "sub" => f16x2_binop(a, b, |x, y| apply_sat_f32(x - y, sat)),
            "mul" => f16x2_binop(a, b, |x, y| apply_sat_f32(x * y, sat)),
            "max" => f16x2_binop(a, b, |x, y| f32_min_max(x, y, true, false, nan_prop)),
            "min" => f16x2_binop(a, b, |x, y| f32_min_max(x, y, false, false, nan_prop)),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f16x2 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        if ftz {
            res = u32::from(flush_f16_ftz((res & 0xffff) as u16, true))
                | (u32::from(flush_f16_ftz((res >> 16) as u16, true)) << 16);
        }
        t.set_u64(&dst, u64::from(res));
        return Ok(());
    }
    if inst.has_modifier("bf16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let res = match inst.opcode.as_str() {
            "add" => bf16x2_binop(a, b, |x, y| apply_sat_f32(x + y, sat)),
            "sub" => bf16x2_binop(a, b, |x, y| apply_sat_f32(x - y, sat)),
            "mul" => bf16x2_binop(a, b, |x, y| apply_sat_f32(x * y, sat)),
            "max" => bf16x2_binop(a, b, |x, y| f32_min_max(x, y, true, false, nan_prop)),
            "min" => bf16x2_binop(a, b, |x, y| f32_min_max(x, y, false, false, nan_prop)),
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
        let a_bits = flush_f16_ftz(
            (ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16,
            ftz,
        );
        let b_bits = flush_f16_ftz(
            (ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? & 0xffff) as u16,
            ftz,
        );
        let a = f16_to_f32(a_bits);
        let b = f16_to_f32(b_bits);
        let res = match inst.opcode.as_str() {
            "add" => apply_sat_f32(a + b, sat),
            "sub" => apply_sat_f32(a - b, sat),
            "mul" => apply_sat_f32(a * b, sat),
            "max" => f32_min_max(a, b, true, false, nan_prop),
            "min" => f32_min_max(a, b, false, false, nan_prop),
            _ => {
                return Err(SimError {
                    line: inst.line,
                    kind: SimErrorKind::UnsupportedInstruction,
                    message: format!("unsupported f16 ALU `{}`", inst.full_mnemonic()),
                });
            }
        };
        t.set_u64(&dst, u64::from(flush_f16_ftz(f32_to_f16_rn(res), ftz)));
        return Ok(());
    }
    if inst.has_modifier("bf16") {
        let a = bf16_to_f32((ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? & 0xffff) as u16);
        let b = bf16_to_f32((ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? & 0xffff) as u16);
        let res = match inst.opcode.as_str() {
            "add" => apply_sat_f32(a + b, sat),
            "sub" => apply_sat_f32(a - b, sat),
            "mul" => apply_sat_f32(a * b, sat),
            "max" => f32_min_max(a, b, true, false, nan_prop),
            "min" => f32_min_max(a, b, false, false, nan_prop),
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
            "add" => apply_sat_f64(f64_add_directed(a, b, mode), sat),
            "sub" => apply_sat_f64(f64_add_directed(a, -b, mode), sat),
            "mul" => apply_sat_f64(f64_mul_directed(a, b, mode), sat),
            "div" => apply_sat_f64(f64_div_directed(a, b, mode), sat),
            "max" => f64_min_max(a, b, true, nan_prop),
            "min" => f64_min_max(a, b, false, nan_prop),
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
            "add" => apply_sat_f32(f32_add_directed(a, b, mode, ftz), sat),
            "sub" => apply_sat_f32(f32_add_directed(a, -b, mode, ftz), sat),
            "mul" => apply_sat_f32(f32_mul_directed(a, b, mode, ftz), sat),
            "div" => apply_sat_f32(f32_div_directed(a, b, mode, ftz), sat),
            "max" => f32_min_max(a, b, true, ftz, nan_prop),
            "min" => f32_min_max(a, b, false, ftz, nan_prop),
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
    let is_16 = inst.has_modifier("u16") || inst.has_modifier("s16") || inst.has_modifier("b16");
    let is_64 = inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
    let is_signed =
        inst.has_modifier("s16") || inst.has_modifier("s32") || inst.has_modifier("s64");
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
        if is_16 {
            if is_signed {
                u64::from((i32::from(a as i16) * i32::from(b as i16)) as u32)
            } else {
                u64::from(u32::from(a as u16) * u32::from(b as u16))
            }
        } else if is_signed {
            (i64::from(a as i32) * i64::from(b as i32)) as u64
        } else {
            u64::from(a as u32) * u64::from(b as u32)
        }
    } else if is_16 {
        let a16 = a as u16;
        let b16 = b as u16;
        let r16 = match inst.opcode.as_str() {
            "add" => a16.wrapping_add(b16),
            "sub" => a16.wrapping_sub(b16),
            "mul" => a16.wrapping_mul(b16),
            "div" => {
                if b16 == 0 {
                    0
                } else if is_signed {
                    (a16 as i16).wrapping_div(b16 as i16) as u16
                } else {
                    a16 / b16
                }
            }
            "rem" => {
                if b16 == 0 {
                    0
                } else if is_signed {
                    (a16 as i16).wrapping_rem(b16 as i16) as u16
                } else {
                    a16 % b16
                }
            }
            "and" => a16 & b16,
            "or" => a16 | b16,
            "xor" => a16 ^ b16,
            "shl" => a16.wrapping_shl(b as u32),
            "shr" => {
                if is_signed {
                    (a16 as i16).wrapping_shr(b as u32) as u16
                } else {
                    a16.wrapping_shr(b as u32)
                }
            }
            "min" => {
                if is_signed {
                    (a16 as i16).min(b16 as i16) as u16
                } else {
                    a16.min(b16)
                }
            }
            "max" => {
                if is_signed {
                    (a16 as i16).max(b16 as i16) as u16
                } else {
                    a16.max(b16)
                }
            }
            _ => 0,
        };
        u64::from(r16)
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
    let ftz = inst.has_modifier("ftz");
    let sat = inst.has_modifier("sat");
    let mode = inst.parse_float_round_mode();
    if inst.has_modifier("f16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
        let mut res = f16x2_fma(a, b, c);
        if sat {
            let lo = f32_to_f16_rn(apply_sat_f32(f16_to_f32((res & 0xffff) as u16), true));
            let hi = f32_to_f16_rn(apply_sat_f32(f16_to_f32((res >> 16) as u16), true));
            res = u32::from(lo) | (u32::from(hi) << 16);
        }
        t.set_u64(&dst, u64::from(res));
        return Ok(());
    }
    if inst.has_modifier("bf16x2") {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)? as u32;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)? as u32;
        let c = ctx.eval_u64(req_op(inst, 3)?, t, inst.line)? as u32;
        let mut res = bf16x2_fma(a, b, c);
        if sat {
            let lo = f32_to_bf16_rn(apply_sat_f32(bf16_to_f32((res & 0xffff) as u16), true));
            let hi = f32_to_bf16_rn(apply_sat_f32(bf16_to_f32((res >> 16) as u16), true));
            res = u32::from(lo) | (u32::from(hi) << 16);
        }
        t.set_u64(&dst, u64::from(res));
        return Ok(());
    }
    if inst.has_modifier("f64") {
        let a = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f64(req_op(inst, 2)?, t, inst.line)?;
        let c = ctx.eval_f64(req_op(inst, 3)?, t, inst.line)?;
        let res = apply_sat_f64(f64_fma_directed(a, b, c, mode), sat);
        t.set_u64(&dst, res.to_bits());
        return Ok(());
    }
    if inst.has_modifier("f32") {
        let a = ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?;
        let c = ctx.eval_f32(req_op(inst, 3)?, t, inst.line)?;
        let res = apply_sat_f32(f32_fma_directed(a, b, c, mode, ftz), sat);
        t.set_f32(&dst, res);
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
        let ftz = inst.has_modifier("ftz");
        let a = flush_f32_ftz(ctx.eval_f32(req_op(inst, 1)?, t, inst.line)?, ftz);
        let b = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        let nan = a.is_nan() || b.is_nan();
        match cmp {
            "eq" => !nan && a == b,
            "ne" => !nan && a != b,
            "lt" => !nan && a < b,
            "le" => !nan && a <= b,
            "gt" => !nan && a > b,
            "ge" => !nan && a >= b,
            "num" => !nan,
            "equ" => nan || a == b,
            "neu" => nan || a != b,
            "ltu" => nan || a < b,
            "leu" => nan || a <= b,
            "gtu" => nan || a > b,
            "geu" => nan || a >= b,
            "nan" => nan,
            _ => false,
        }
    } else if inst.has_modifier("f64") {
        let a = ctx.eval_f64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_f64(req_op(inst, 2)?, t, inst.line)?;
        let nan = a.is_nan() || b.is_nan();
        match cmp {
            "eq" => !nan && a == b,
            "ne" => !nan && a != b,
            "lt" => !nan && a < b,
            "le" => !nan && a <= b,
            "gt" => !nan && a > b,
            "ge" => !nan && a >= b,
            "num" => !nan,
            "equ" => nan || a == b,
            "neu" => nan || a != b,
            "ltu" => nan || a < b,
            "leu" => nan || a <= b,
            "gtu" => nan || a > b,
            "geu" => nan || a >= b,
            "nan" => nan,
            _ => false,
        }
    } else {
        let a = ctx.eval_u64(req_op(inst, 1)?, t, inst.line)?;
        let b = ctx.eval_u64(req_op(inst, 2)?, t, inst.line)?;
        let is_16 =
            inst.has_modifier("u16") || inst.has_modifier("s16") || inst.has_modifier("b16");
        let is_64 =
            inst.has_modifier("u64") || inst.has_modifier("s64") || inst.has_modifier("b64");
        let is_signed =
            inst.has_modifier("s16") || inst.has_modifier("s32") || inst.has_modifier("s64");
        if is_signed {
            let (sa, sb) = if is_64 {
                (a as i64, b as i64)
            } else if is_16 {
                (i64::from(a as i16), i64::from(b as i16))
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
            } else if is_16 {
                (u64::from(a as u16), u64::from(b as u16))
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
    } else if inst.has_modifier("xor") {
        res ^= eval_pred_op(req_op(inst, 3)?, t, inst.line)?;
    }
    t.preds.insert(dst, res);
    Ok(())
}

fn execute_cvt(inst: &PtxInst, t: &mut RegState, ctx: &EvalCtx<'_>) -> Result<(), SimError> {
    let dst = req_reg(inst, 0)?.to_string();
    let src_op = req_op(inst, 1)?;
    let full = inst.full_mnemonic();
    let ftz = inst.has_modifier("ftz");
    let sat = inst.has_modifier("sat");
    let mode = inst.parse_float_round_mode();

    // 3-operand packed narrowing conversions (`op[1]` = HIGH, `op[2]` = LOW per PTX ISA!).
    if full.contains("bf16x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(cvt_f32x2_to_bf16x2_rn(hi, lo)));
        return Ok(());
    }
    if full.contains("f16x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(cvt_f32x2_to_f16x2_rn(hi, lo)));
        return Ok(());
    }
    if full.contains("e2m1x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(cvt_f32x2_to_e2m1x2_rn_satfinite(hi, lo)));
        return Ok(());
    }
    if full.contains("e4m3x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(cvt_f32x2_to_e4m3x2_rn_satfinite(hi, lo)));
        return Ok(());
    }
    if full.contains("e5m2x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(cvt_f32x2_to_e5m2x2_rn_satfinite(hi, lo)));
        return Ok(());
    }
    if full.contains("ue8m0x2.f32") {
        let hi = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let lo = flush_f32_ftz(ctx.eval_f32(req_op(inst, 2)?, t, inst.line)?, ftz);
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
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(f32_to_e4m3_rn_satfinite(f)));
    } else if full.contains("e5m2.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(f32_to_e5m2_rn_satfinite(f)));
    } else if full.contains("f32.e4m3") {
        t.set_f32(&dst, e4m3_to_f32((src_u & 0xff) as u8));
    } else if full.contains("f32.e5m2") {
        t.set_f32(&dst, e5m2_to_f32((src_u & 0xff) as u8));
    } else if full.contains("f16x2.e2m1x2") {
        t.set_u64(&dst, u64::from(cvt_e2m1x2_to_f16x2((src_u & 0xff) as u8)));
    } else if full.contains("f16x2.e4m3x2") {
        t.set_u64(
            &dst,
            u64::from(cvt_e4m3x2_to_f16x2((src_u & 0xffff) as u16)),
        );
    } else if full.contains("f16x2.e5m2x2") {
        t.set_u64(
            &dst,
            u64::from(cvt_e5m2x2_to_f16x2((src_u & 0xffff) as u16)),
        );
    } else if full.contains("f32.f32") {
        let mut f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        if inst.has_modifier("rni")
            || inst.has_modifier("rmi")
            || inst.has_modifier("rpi")
            || inst.has_modifier("rzi")
        {
            f = round_float_to_int_f64(inst, f64::from(f)) as f32;
        }
        let out = apply_sat_f32(flush_f32_ftz(f, ftz), sat);
        t.set_f32(&dst, out);
    } else if full.contains("f64.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        t.set_u64(&dst, apply_sat_f64(f64::from(f), sat).to_bits());
    } else if full.contains("f32.f64") {
        let f64_v = ctx.eval_f64(src_op, t, inst.line)?;
        let f = if f64_v.is_nan() {
            f32::from_bits(CANONICAL_F32_QNAN)
        } else if f64_v.is_infinite() {
            if f64_v.is_sign_negative() {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else if f64_v == 0.0 {
            if f64_v.is_sign_negative() { -0.0 } else { 0.0 }
        } else if mode == FloatRoundMode::Rn {
            flush_f32_ftz(f64_v as f32, ftz)
        } else if let Some(d) = Dy::from_f64_exact(f64_v) {
            f32::from_bits(round_dy_to_f32_signed(
                d,
                f64_v.is_sign_negative(),
                mode,
                ftz,
            ))
        } else {
            f32::from_bits(CANONICAL_F32_QNAN)
        };
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("bf16.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(f32_to_bf16_rn(apply_sat_f32(f, sat))));
    } else if full.contains("f32.bf16") {
        let f = flush_f32_ftz(bf16_to_f32((src_u & 0xffff) as u16), ftz);
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f16.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        t.set_u64(&dst, u64::from(f32_to_f16_rn(apply_sat_f32(f, sat))));
    } else if full.contains("f32.f16") {
        let f = flush_f32_ftz(f16_to_f32((src_u & 0xffff) as u16), ftz);
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.u16") {
        let d = Dy::normalize(i128::from((src_u & 0xffff) as u16), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.s16") {
        let d = Dy::normalize(i128::from((src_u & 0xffff) as i16), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.u8") {
        let d = Dy::normalize(i128::from((src_u & 0xff) as u8), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.s8") {
        let d = Dy::normalize(i128::from((src_u & 0xff) as i8), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.u32") {
        let d = Dy::normalize(i128::from(src_u as u32), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.s32") {
        let d = Dy::normalize(i128::from(src_u as i32), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.u64") {
        let d = Dy::normalize(i128::from(src_u), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("f32.s64") {
        let d = Dy::normalize(i128::from(src_u as i64), 0);
        let f = f32::from_bits(round_dy_to_f32_signed(d, false, mode, ftz));
        t.set_f32(&dst, apply_sat_f32(f, sat));
    } else if full.contains("u32.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let r = round_float_to_int_f64(inst, f64::from(f));
        t.set_u64(&dst, u64::from(cvt_f64_to_u32_sat(r)));
    } else if full.contains("s32.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let r = round_float_to_int_f64(inst, f64::from(f));
        t.set_u64(&dst, u64::from(cvt_f64_to_s32_sat(r) as u32));
    } else if full.contains("u64.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let r = round_float_to_int_f64(inst, f64::from(f));
        t.set_u64(&dst, cvt_f64_to_u64_sat(r));
    } else if full.contains("s64.f32") {
        let f = flush_f32_ftz(ctx.eval_f32(src_op, t, inst.line)?, ftz);
        let r = round_float_to_int_f64(inst, f64::from(f));
        t.set_u64(&dst, cvt_f64_to_s64_sat(r) as u64);
    } else if full.contains("u32.f64") {
        let f = ctx.eval_f64(src_op, t, inst.line)?;
        let r = round_float_to_int_f64(inst, f);
        t.set_u64(&dst, u64::from(cvt_f64_to_u32_sat(r)));
    } else if full.contains("s32.f64") {
        let f = ctx.eval_f64(src_op, t, inst.line)?;
        let r = round_float_to_int_f64(inst, f);
        t.set_u64(&dst, u64::from(cvt_f64_to_s32_sat(r) as u32));
    } else if full.contains("u64.f64") {
        let f = ctx.eval_f64(src_op, t, inst.line)?;
        let r = round_float_to_int_f64(inst, f);
        t.set_u64(&dst, cvt_f64_to_u64_sat(r));
    } else if full.contains("s64.f64") {
        let f = ctx.eval_f64(src_op, t, inst.line)?;
        let r = round_float_to_int_f64(inst, f);
        t.set_u64(&dst, cvt_f64_to_s64_sat(r) as u64);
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
    } else if full.contains("u8.u32")
        || full.contains("u32.u8")
        || full.contains("u16.u8")
        || full.contains("u64.u8")
    {
        t.set_u64(&dst, src_u & 0xff);
    } else if full.contains("s16.s8") {
        t.set_u64(&dst, u64::from(i16::from(src_u as i8) as u16));
    } else if full.contains("s32.s8") {
        t.set_u64(&dst, u64::from(i32::from(src_u as i8) as u32));
    } else if full.contains("u16.u32")
        || full.contains("u32.u16")
        || full.contains("u64.u16")
        || full.contains("u16.s16")
        || full.contains("s16.u16")
    {
        t.set_u64(&dst, src_u & 0xffff);
    } else if full.contains("s32.s16") {
        t.set_u64(&dst, u64::from(i32::from(src_u as i16) as u32));
    } else if full.contains("s64.s16") {
        t.set_u64(&dst, i64::from(src_u as i16) as u64);
    } else {
        return Err(SimError {
            line: inst.line,
            kind: SimErrorKind::UnsupportedInstruction,
            message: format!("unsupported cvt conversion `{full}` in simulator"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{f64_fma_directed, f64_mul_directed};
    use crate::hw_numerics::{FloatRoundMode, f32_to_bf16_rn, f32_to_f16_rn};
    use crate::ptx::parse_ptx;
    use crate::sim::{SimConfig, SimErrorKind, simulate_grid};

    fn run_u32_kernel(ptx: &str, entry: &str, out_words: usize) -> Vec<u32> {
        let module = parse_ptx(ptx).expect("parse ptx");
        let mut cfg = SimConfig {
            grid: [1, 1, 1],
            block: [1, 1, 1],
            ..Default::default()
        };
        cfg.buffers
            .insert("out_ptr".to_string(), vec![0u8; out_words * 4]);
        let res = simulate_grid(&module, entry, &cfg).expect("simulate");
        let bytes = &res.buffers["out_ptr"];
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn alu_honors_ftz_sat_nan_directed_rounding_cvt_and_unordered_setp() {
        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry test_alu_mods(.param .u64 out_ptr)
{
    .reg .pred %p<10>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [out_ptr];

    // 1. `.ftz` flushes subnormal input & output to sign-preserving zero:
    // `-2^-140` = 0x80000200; add.ftz.f32(-sub, 0.0) -> +0.0, mul.ftz.f32(-sub, 1.0) -> -0.0
    mov.b32 %f0, 0x80000200;
    mov.f32 %f1, 0f3f800000;
    mul.rn.ftz.f32 %f2, %f0, %f1;
    st.global.f32 [%rd0 + 0], %f2;

    // 2. `.sat` clamps to `[0.0, 1.0]` and maps `NaN -> +0.0`:
    mov.f32 %f3, 0f3fc00000; // 1.5
    add.rn.sat.f32 %f4, %f3, %f1; // 2.5 -> 1.0
    st.global.f32 [%rd0 + 4], %f4;
    mov.b32 %f5, 0x7fc00000; // NaN
    add.rn.sat.f32 %f6, %f5, %f1; // NaN -> +0.0
    st.global.f32 [%rd0 + 8], %f6;

    // 3. `.NaN` on `min`/`max`: default `max.f32(NaN, 1.0) = 1.0`, `max.NaN.f32(NaN, 1.0) = NaN`:
    max.f32 %f7, %f5, %f1;
    st.global.f32 [%rd0 + 12], %f7;
    max.NaN.f32 %f8, %f5, %f1;
    st.global.f32 [%rd0 + 16], %f8;

    // 4. Directed rounding `.rz`, `.rm`, `.rp` on `add`/`div`/`sqrt`:
    // `1.0 + 2^-24` (`0x3f800000 + 0x33800000`):
    // `.rz` -> 1.0 (0x3f800000), `.rp` -> 1.0 + 2^-23 (0x3f800001)
    mov.b32 %f9, 0x33800000;
    add.rz.f32 %f10, %f1, %f9;
    add.rp.f32 %f11, %f1, %f9;
    st.global.f32 [%rd0 + 20], %f10;
    st.global.f32 [%rd0 + 24], %f11;

    // `-1.0 - 2^-24`: `.rm` -> -(1 + 2^-23) (0xbf800001), `.rz` -> -1.0 (0xbf800000)
    mov.f32 %f12, 0fbf800000;
    sub.rm.f32 %f13, %f12, %f9;
    sub.rz.f32 %f14, %f12, %f9;
    st.global.f32 [%rd0 + 28], %f13;
    st.global.f32 [%rd0 + 32], %f14;

    // `div.rm.f32(1.0, 3.0)` = 0x3eaaaaab - 1 = 0x3eaaaaaa; `div.rp.f32(1.0, 3.0)` = 0x3eaaaaab
    mov.f32 %f15, 0f40400000; // 3.0
    div.rm.f32 %f16, %f1, %f15;
    div.rp.f32 %f17, %f1, %f15;
    st.global.f32 [%rd0 + 36], %f16;
    st.global.f32 [%rd0 + 40], %f17;

    // `sqrt.rm.f32(2.0)` vs `sqrt.rp.f32(2.0)` differ by 1 ULP:
    mov.f32 %f18, 0f40000000; // 2.0
    sqrt.rm.f32 %f19, %f18;
    st.global.f32 [%rd0 + 44], %f19;
    sqrt.rp.f32 %f19, %f18;
    st.global.f32 [%rd0 + 48], %f19;

    // 5. Float-to-int `cvt.{rni,rmi,rpi,rzi}.s32.f32` on `-2.5` (0xc0200000):
    // rni -> -2 (ties to even), rmi -> -3 (floor), rpi -> -2 (ceil), rzi -> -2 (trunc)
    // And on `2.5` (0x40200000): rni -> 2, rmi -> 2, rpi -> 3, rzi -> 2
    mov.f32 %f18, 0fc0200000; // -2.5
    cvt.rni.s32.f32 %r0, %f18;
    cvt.rmi.s32.f32 %r1, %f18;
    cvt.rpi.s32.f32 %r2, %f18;
    cvt.rzi.s32.f32 %r3, %f18;
    st.global.u32 [%rd0 + 52], %r0;
    st.global.u32 [%rd0 + 56], %r1;
    st.global.u32 [%rd0 + 60], %r2;
    st.global.u32 [%rd0 + 64], %r3;

    // 6. Ordered vs unordered `setp.f32` with NaN (`%f5 = NaN`, `%f1 = 1.0`):
    // ordered `ne` must be FALSE; unordered `equ`, `neu`, `ltu`, `nan` must be TRUE; `num` must be FALSE!
    setp.ne.f32 %p0, %f5, %f1;
    setp.neu.f32 %p1, %f5, %f1;
    setp.equ.f32 %p2, %f5, %f1;
    setp.ltu.f32 %p3, %f5, %f1;
    setp.num.f32 %p4, %f5, %f1;
    setp.nan.f32 %p5, %f5, %f1;
    setp.num.f32 %p6, %f1, %f1;
    selp.u32 %r4, 1, 0, %p0;
    selp.u32 %r5, 2, 0, %p1;
    selp.u32 %r6, 4, 0, %p2;
    selp.u32 %r7, 8, 0, %p3;
    selp.u32 %r8, 16, 0, %p4;
    selp.u32 %r9, 32, 0, %p5;
    selp.u32 %r10, 64, 0, %p6;
    or.b32 %r4, %r4, %r5;
    or.b32 %r4, %r4, %r6;
    or.b32 %r4, %r4, %r7;
    or.b32 %r4, %r4, %r8;
    or.b32 %r4, %r4, %r9;
    or.b32 %r4, %r4, %r10;
    st.global.u32 [%rd0 + 68], %r4;
    ret;
}
"#;
        let w = run_u32_kernel(ptx, "test_alu_mods", 18);
        assert_eq!(w[0], 0x8000_0000); // -0.0 from `.ftz`
        assert_eq!(w[1], 1.0_f32.to_bits()); // `.sat` clamped to 1.0
        assert_eq!(w[2], 0x0000_0000); // `.sat` NaN -> +0.0
        assert_eq!(w[3], 1.0_f32.to_bits()); // max.f32(NaN, 1.0) = 1.0
        assert!(f32::from_bits(w[4]).is_nan()); // max.NaN.f32(NaN, 1.0) = NaN
        assert_eq!(w[5], 0x3f80_0000); // add.rz
        assert_eq!(w[6], 0x3f80_0001); // add.rp
        assert_eq!(w[7], 0xbf80_0001); // sub.rm
        assert_eq!(w[8], 0xbf80_0000); // sub.rz
        assert_eq!(w[9], 0x3eaa_aaaa); // div.rm(1, 3)
        assert_eq!(w[10], 0x3eaa_aaab); // div.rp(1, 3)
        assert_eq!(w[11] + 1, w[12]); // sqrt.rm(2) + 1 ULP == sqrt.rp(2)
        assert_eq!(w[13] as i32, -2); // rni(-2.5) = -2
        assert_eq!(w[14] as i32, -3); // rmi(-2.5) = -3
        assert_eq!(w[15] as i32, -2); // rpi(-2.5) = -2
        assert_eq!(w[16] as i32, -2); // rzi(-2.5) = -2
        // Expected mask: p0(ne)=0, p1(neu)=2, p2(equ)=4, p3(ltu)=8, p4(num)=0, p5(nan)=32, p6(num)=64 => 110
        assert_eq!(w[17], 2 | 4 | 8 | 32 | 64);
    }

    #[test]
    fn f64_fma_and_mul_directed_preserve_exact_106bit_product() {
        // `a = b = 1 + 2^-52` -> exact product `1 + 2^-51 + 2^-104` (105 significand bits).
        let a = f64::from_bits(0x3ff0_0000_0000_0001);
        let b = a;
        // Exact cancellation of the top 53 bits leaves `2^-104` (`0x3970_0000_0000_0000`).
        let c_cancel = -(1.0 + 2.0_f64.powi(-51));
        let expected_exact = 2.0_f64.powi(-104).to_bits();
        assert_eq!(
            f64_fma_directed(a, b, c_cancel, FloatRoundMode::Rm).to_bits(),
            expected_exact
        );
        assert_eq!(
            f64_fma_directed(a, b, c_cancel, FloatRoundMode::Rp).to_bits(),
            expected_exact
        );
        assert_eq!(
            f64_fma_directed(a, b, c_cancel, FloatRoundMode::Rz).to_bits(),
            expected_exact
        );

        // Near-cancellation: `a * b - 1 = 2^-51 + 2^-104`, strictly between `2^-51` and next `f64`.
        assert_eq!(
            f64_fma_directed(a, b, -1.0, FloatRoundMode::Rm).to_bits(),
            0x3cc0_0000_0000_0000
        );
        assert_eq!(
            f64_fma_directed(a, b, -1.0, FloatRoundMode::Rz).to_bits(),
            0x3cc0_0000_0000_0000
        );
        assert_eq!(
            f64_fma_directed(a, b, -1.0, FloatRoundMode::Rp).to_bits(),
            0x3cc0_0000_0000_0001
        );

        // Directed `f64` multiply rounds the exact 106-bit product cleanly.
        assert_eq!(
            f64_mul_directed(a, b, FloatRoundMode::Rm).to_bits(),
            0x3ff0_0000_0000_0002
        );
        assert_eq!(
            f64_mul_directed(a, b, FloatRoundMode::Rz).to_bits(),
            0x3ff0_0000_0000_0002
        );
        assert_eq!(
            f64_mul_directed(a, b, FloatRoundMode::Rp).to_bits(),
            0x3ff0_0000_0000_0003
        );
    }

    #[test]
    fn unary_sfu_supports_half_ex2_tanh_and_rejects_unsupported_modifiers() {
        let ptx_half = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry test_half_sfu(.param .u64 out_ptr)
{
    .reg .b16 %rs<4>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd0, [out_ptr];
    mov.b16 %rs0, 0x3c00; // f16 1.0 -> ex2(1.0) = 2.0 (0x4000)
    ex2.approx.f16 %rs1, %rs0;
    mov.b16 %rs2, 0x3f80; // bf16 1.0 -> tanh(1.0)
    tanh.approx.bf16 %rs3, %rs2;
    cvt.u32.u16 %r0, %rs1;
    cvt.u32.u16 %r1, %rs3;
    st.global.u32 [%rd0 + 0], %r0;
    st.global.u32 [%rd0 + 4], %r1;
    ret;
}
"#;
        let out = run_u32_kernel(ptx_half, "test_half_sfu", 2);
        assert_eq!(out[0], u32::from(f32_to_f16_rn(2.0)));
        assert_eq!(out[1], u32::from(f32_to_bf16_rn(1.0_f32.tanh())));

        for bad_inst in [
            "lg2.approx.f16 %rs1, %rs0;",
            "sin.approx.bf16 %rs1, %rs0;",
            "cos.approx.f16 %rs1, %rs0;",
            "ex2.approx.f64 %fd1, %fd0;",
            "tanh.approx.f64 %fd1, %fd0;",
        ] {
            let ptx_bad = format!(
                ".version 8.7\n.target sm_120a\n.address_size 64\n\
                 .visible .entry bad_sfu() {{\n\
                     .reg .b16 %rs<2>;\n\
                     .reg .f64 %fd<2>;\n\
                     mov.b16 %rs0, 0x3c00;\n\
                     mov.f64 %fd0, 0d3ff0000000000000;\n\
                     {bad_inst}\n\
                     ret;\n\
                 }}\n"
            );
            let module = parse_ptx(&ptx_bad).expect("parse bad sfu ptx");
            let cfg = SimConfig {
                grid: [1, 1, 1],
                block: [1, 1, 1],
                ..Default::default()
            };
            let err = simulate_grid(&module, "bad_sfu", &cfg)
                .expect_err("unsupported SFU modifier must trap");
            assert_eq!(
                err.kind,
                SimErrorKind::UnsupportedInstruction,
                "expected UnsupportedInstruction for `{bad_inst}`, got {err:?}"
            );
        }
    }
}
