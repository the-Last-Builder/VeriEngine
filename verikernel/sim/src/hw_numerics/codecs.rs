//! Bit-exact IEEE-754 and NVIDIA Blackwell (`sm_120a`) scalar, packed, and dyadic rounding codecs.

use super::dyadic::Dy;
use super::format::FloatRoundMode;
use std::cmp::Ordering;

/// Canonical quiet NaN bit pattern for IEEE-754 `f32`.
pub const CANONICAL_F32_QNAN: u32 = 0x7fc0_0000;
/// Canonical quiet NaN bit pattern for IEEE-754 `f64`.
pub const CANONICAL_F64_QNAN: u64 = 0x7ff8_0000_0000_0000;

/// Rounds an exact dyadic `d` to an IEEE-754 `f32` bit pattern under `mode` and optional `.ftz`.
///
/// For `d == 0`, returns `+0.0` (`0x0000_0000`). Use [`round_dy_to_f32_signed`] when signed zero
/// provenance must be preserved.
#[must_use]
pub fn round_dy_to_f32(d: Dy, mode: FloatRoundMode, ftz: bool) -> u32 {
    round_dy_to_f32_signed(d, false, mode, ftz)
}

/// Rounds an exact dyadic `d` to an IEEE-754 `f32` bit pattern, using `neg_if_zero` for `d == 0`.
#[must_use]
pub fn round_dy_to_f32_signed(d: Dy, neg_if_zero: bool, mode: FloatRoundMode, ftz: bool) -> u32 {
    let n = d.normalized();
    if n.m == 0 {
        return if neg_if_zero { 0x8000_0000 } else { 0 };
    }
    let neg = n.m < 0;
    let sign_bit = if neg { 0x8000_0000u32 } else { 0u32 };
    let mag = n.m.unsigned_abs();
    let bits = 128 - mag.leading_zeros();
    let msb = i128::from(n.e) + i128::from(bits - 1);

    let overflow_bits = |neg: bool, mode: FloatRoundMode| -> u32 {
        let s = if neg { 0x8000_0000u32 } else { 0u32 };
        match mode {
            FloatRoundMode::Rn => s | 0x7f80_0000,
            FloatRoundMode::Rz => s | 0x7f7f_ffff,
            FloatRoundMode::Rm => {
                if neg {
                    0xff80_0000
                } else {
                    0x7f7f_ffff
                }
            }
            FloatRoundMode::Rp => {
                if neg {
                    0xff7f_ffff
                } else {
                    0x7f80_0000
                }
            }
        }
    };

    let should_inc = |q_lsb: u32, rem_nonzero: bool, rem_cmp_half: Ordering| -> bool {
        match mode {
            FloatRoundMode::Rn => match rem_cmp_half {
                Ordering::Greater => true,
                Ordering::Equal => (q_lsb & 1) == 1,
                Ordering::Less => false,
            },
            FloatRoundMode::Rz => false,
            FloatRoundMode::Rm => neg && rem_nonzero,
            FloatRoundMode::Rp => !neg && rem_nonzero,
        }
    };

    if msb > 127 {
        return overflow_bits(neg, mode);
    }

    if msb < -126 {
        let q: u32;
        if msb < -150 {
            q = u32::from(should_inc(0, true, Ordering::Less));
        } else {
            let shift = -149 - i128::from(n.e);
            if shift <= 0 {
                q = (mag << ((-shift) as u32)) as u32;
            } else {
                let sh = shift as u32;
                let (q_raw, rem_nonzero, rem_cmp_half) = if sh == 128 {
                    (0u32, true, mag.cmp(&(1u128 << 127)))
                } else {
                    let qr = (mag >> sh) as u32;
                    let rem = mag & ((1u128 << sh) - 1);
                    let half = 1u128 << (sh - 1);
                    (qr, rem != 0, rem.cmp(&half))
                };
                q = q_raw + u32::from(should_inc(q_raw, rem_nonzero, rem_cmp_half));
            }
        }
        if q >= 0x0080_0000 {
            return sign_bit | 0x0080_0000;
        }
        return if ftz { sign_bit } else { sign_bit | q };
    }

    let mut q: u32;
    if bits <= 24 {
        q = (mag << (24 - bits)) as u32;
    } else {
        let sh = bits - 24;
        let q_raw = (mag >> sh) as u32;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        q = q_raw + u32::from(should_inc(q_raw, rem != 0, rem.cmp(&half)));
    }
    let mut exp_u = msb as i64;
    if q >= (1u32 << 24) {
        q >>= 1;
        exp_u += 1;
        if exp_u > 127 {
            return overflow_bits(neg, mode);
        }
    }
    let exp_bits = ((exp_u + 127) as u32) << 23;
    sign_bit | exp_bits | (q & 0x007f_ffff)
}

/// Rounds an exact dyadic `d` to an IEEE-754 `f64` bit pattern, using `neg_if_zero` for `d == 0`.
#[must_use]
pub fn round_dy_to_f64_signed(d: Dy, neg_if_zero: bool, mode: FloatRoundMode) -> u64 {
    let n = d.normalized();
    if n.m == 0 {
        return if neg_if_zero { 1u64 << 63 } else { 0 };
    }
    let neg = n.m < 0;
    let sign_bit = if neg { 1u64 << 63 } else { 0u64 };
    let mag = n.m.unsigned_abs();
    let bits = 128 - mag.leading_zeros();
    let msb = i128::from(n.e) + i128::from(bits - 1);

    let overflow_bits = |neg: bool, mode: FloatRoundMode| -> u64 {
        let s = if neg { 1u64 << 63 } else { 0u64 };
        match mode {
            FloatRoundMode::Rn => s | 0x7ff0_0000_0000_0000,
            FloatRoundMode::Rz => s | 0x7fef_ffff_ffff_ffff,
            FloatRoundMode::Rm => {
                if neg {
                    0xfff0_0000_0000_0000
                } else {
                    0x7fef_ffff_ffff_ffff
                }
            }
            FloatRoundMode::Rp => {
                if neg {
                    0xffef_ffff_ffff_ffff
                } else {
                    0x7ff0_0000_0000_0000
                }
            }
        }
    };

    let should_inc = |q_lsb: u64, rem_nonzero: bool, rem_cmp_half: Ordering| -> bool {
        match mode {
            FloatRoundMode::Rn => match rem_cmp_half {
                Ordering::Greater => true,
                Ordering::Equal => (q_lsb & 1) == 1,
                Ordering::Less => false,
            },
            FloatRoundMode::Rz => false,
            FloatRoundMode::Rm => neg && rem_nonzero,
            FloatRoundMode::Rp => !neg && rem_nonzero,
        }
    };

    if msb > 1023 {
        return overflow_bits(neg, mode);
    }

    if msb < -1022 {
        let q: u64;
        if msb < -1075 {
            q = u64::from(should_inc(0, true, Ordering::Less));
        } else {
            let shift = -1074 - i128::from(n.e);
            if shift <= 0 {
                q = (mag << ((-shift) as u32)) as u64;
            } else {
                let sh = shift as u32;
                let (q_raw, rem_nonzero, rem_cmp_half) = if sh == 128 {
                    (0u64, true, mag.cmp(&(1u128 << 127)))
                } else {
                    let qr = (mag >> sh) as u64;
                    let rem = mag & ((1u128 << sh) - 1);
                    let half = 1u128 << (sh - 1);
                    (qr, rem != 0, rem.cmp(&half))
                };
                q = q_raw + u64::from(should_inc(q_raw, rem_nonzero, rem_cmp_half));
            }
        }
        if q >= (1u64 << 52) {
            return sign_bit | (1u64 << 52);
        }
        return sign_bit | q;
    }

    let mut q: u64;
    if bits <= 53 {
        q = (mag << (53 - bits)) as u64;
    } else {
        let sh = bits - 53;
        let q_raw = (mag >> sh) as u64;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        q = q_raw + u64::from(should_inc(q_raw, rem != 0, rem.cmp(&half)));
    }
    let mut exp_u = msb as i64;
    if q >= (1u64 << 53) {
        q >>= 1;
        exp_u += 1;
        if exp_u > 1023 {
            return overflow_bits(neg, mode);
        }
    }
    let exp_bits = ((exp_u + 1023) as u64) << 52;
    sign_bit | exp_bits | (q & 0x000f_ffff_ffff_ffff)
}

/// Decodes a 16-bit BF16 bit pattern to `f32`.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Encodes `f32` to BF16 using IEEE round-to-nearest-even (`cvt.rn.bf16.f32`).
#[must_use]
pub fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        // Inf or NaN: preserve canonical quiet NaN on NaN.
        if frac != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Decodes IEEE-754 binary16 (`f16`) bits to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 0x1f {
        let f32_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f32_frac);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

/// Encodes `f32` to IEEE-754 binary16 (`f16`) using round-to-nearest-even.
#[must_use]
pub fn f32_to_f16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased == -25 {
        // `2^-25 * (1 + frac / 2^23)`: exact tie (`frac == 0`) rounds to even (`0`), else `2^-24`.
        return if frac != 0 { sign | 1 } else { sign };
    }
    if unbiased < -14 {
        // Subnormal f16
        let full_m = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_m & mask;
        let mut q = full_m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let lsb = (frac >> 13) & 1;
    let rounded = frac + 0x0fff + lsb;
    if rounded >= 0x0080_0000 {
        let next_exp = h_exp + 0x0400;
        return sign | next_exp;
    }
    sign | h_exp | ((rounded >> 13) as u16)
}

/// Encodes `f64` to IEEE-754 binary16 (`f16`) using exact single-rounding RNE.
#[must_use]
pub fn f64_to_f16_rn(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 42) as u16);
    }
    if exp == 0 && frac == 0 {
        return sign;
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased == -25 {
        return if frac != 0 { sign | 1 } else { sign };
    }
    if unbiased < -14 {
        let full_m = frac | (1u64 << 52);
        let shift = (-14 - unbiased) as u32 + 42;
        let half = 1u64 << (shift - 1);
        let mask = (1u64 << shift) - 1;
        let rem = full_m & mask;
        let mut q = full_m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let lsb = (frac >> 42) & 1;
    let rounded = frac + ((1u64 << 41) - 1) + lsb;
    if rounded >= (1u64 << 52) {
        let next_exp = h_exp + 0x0400;
        return sign | next_exp;
    }
    sign | h_exp | ((rounded >> 42) as u16)
}

/// Decodes a 4-bit NVFP4 `e2m1` nibble (`0..16`) to `f32`.
/// Values: `0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0` (and negated for bit 3 == 1).
#[must_use]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[usize::from(nibble & 0x0f)]
}

/// Decodes an 8-bit FP8 `e4m3fn` byte to `f32` (bias = 7; `0x7f`/`0xff` = NaN; max = `448.0`).
#[must_use]
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0f;
    let man = byte & 0x07;
    if exp == 0x0f && man == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if man == 0 {
            return if sign < 0.0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (man / 8) * 2^-6 = man * 2^-9
        return sign * (f32::from(man) * (1.0f32 / 512.0f32));
    }
    let scale = f32::from_bits(((i32::from(exp) - 7 + 127) as u32) << 23);
    let mant = 1.0f32 + f32::from(man) * 0.125f32;
    sign * mant * scale
}

/// Decodes an unsigned `ue4m3` (E4M3FN non-negative scale byte used by NVFP4 `scale_vec::4X`) to `f32`.
/// Matches NVIDIA PTX `ue4m3`: sign bit 0, 4-bit exp (bias 7), 3-bit mantissa; `0x7f` and >= `0x80`
/// high-bit encodings follow `e4m3` unsigned representation (`0x00..=0x7e` finite, `0x7f` NaN).
#[must_use]
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    let u = byte & 0x7f;
    e4m3_to_f32(u)
}

/// Encodes a non-negative `f32` to unsigned `ue4m3` (RN, saturating to max finite `0x7e`, `0x7f` for NaN).
#[must_use]
pub fn f32_to_ue4m3_rn_sat(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    if v <= 0.0 {
        return 0x00;
    }
    f32_to_e4m3_rn_satfinite(v) & 0x7f
}

/// Decodes an unsigned `ue8m0` scale byte (`MXFP8` `scale_vec::1X`) to `f32`.
/// Crucially: `raw == 0` represents `2^-127` (`0x0040_0000` in IEEE-754 f32!), NOT `0.0`;
/// `raw in 1..=254` represents `2^(raw - 127)`; `raw == 255` represents NaN.
#[must_use]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xff {
        return f32::NAN;
    }
    if byte == 0 {
        // 2^-127 is f32 subnormal 0x0040_0000.
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits(u32::from(byte) << 23)
}

/// Packs two `e2m1` nibbles in `b` (`lo = b & 0xf`, `hi = b >> 4`) into `f16x2` (`u32`).
#[must_use]
pub fn cvt_e2m1x2_to_f16x2(b: u8) -> u32 {
    let lo = u32::from(f32_to_f16_rn(e2m1_to_f32(b & 0x0f)));
    let hi = u32::from(f32_to_f16_rn(e2m1_to_f32((b >> 4) & 0x0f)));
    lo | (hi << 16)
}

/// Decodes an 8-bit FP8 `e5m2` byte to `f32` (bias = 15; `0x7c`/`0xfc` = `+/-Inf`;
/// `exp == 31, man != 0` = NaN; max finite = `57344.0`).
#[must_use]
pub fn e5m2_to_f32(byte: u8) -> f32 {
    // IEEE-aligned 1-5-2 format embeds losslessly into binary16 via left-shift by 8 bits.
    f16_to_f32(u16::from(byte) << 8)
}

/// Packs two `e4m3` bytes in `w` (`lo = w & 0xff`, `hi = (w >> 8) & 0xff`) into `f16x2` (`u32`).
#[must_use]
pub fn cvt_e4m3x2_to_f16x2(w: u16) -> u32 {
    let lo = u32::from(f32_to_f16_rn(e4m3_to_f32((w & 0xff) as u8)));
    let hi = u32::from(f32_to_f16_rn(e4m3_to_f32((w >> 8) as u8)));
    lo | (hi << 16)
}

/// Packs two `e5m2` bytes in `w` (`lo = w & 0xff`, `hi = (w >> 8) & 0xff`) into `f16x2` (`u32`).
/// Canonicalizes all `e5m2` NaNs to `0x7fff`, matching Hopper `F2FP.F16.E5M2`.
#[must_use]
pub fn cvt_e5m2x2_to_f16x2(w: u16) -> u32 {
    let cvt = |b: u8| -> u32 {
        if (b & 0x7c) == 0x7c && (b & 0x03) != 0 {
            0x7fff
        } else {
            u32::from(f32_to_f16_rn(e5m2_to_f32(b)))
        }
    };
    let lo = cvt((w & 0xff) as u8);
    let hi = cvt((w >> 8) as u8);
    lo | (hi << 16)
}

/// Encodes `f32` to 4-bit NVFP4 `e2m1` using round-to-nearest-even with `.satfinite` clamping
/// to `[-6.0, +6.0]` (bit 3 = sign, bits 2..0 = magnitude index).
#[must_use]
pub fn f32_to_e2m1_rn_satfinite(v: f32) -> u8 {
    let sign = if (v.to_bits() & 0x8000_0000) != 0 {
        0x08u8
    } else {
        0u8
    };
    if v.is_nan() {
        return 0;
    }
    let a = v.abs();
    let mag: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Encodes `f32` to 8-bit FP8 `e4m3fn` using round-to-nearest-even with `.satfinite` clamping
/// (`+/-Inf` and magnitudes `>= 448.0` saturate to `0x7e`/`0xfe`; `NaN` maps to `0x7f`/`0xff`).
#[must_use]
pub fn f32_to_e4m3_rn_satfinite(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 { sign | 0x7f } else { sign | 0x7e };
    }
    if v.abs() >= 448.0 {
        return sign | 0x7e;
    }
    let unbiased = exp - 127;
    if unbiased < -10 {
        return sign;
    }
    if unbiased < -6 {
        let full_m = frac | 0x0080_0000;
        let shift = (-6 - unbiased) as u32 + 20;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_m & mask;
        let mut q = full_m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u8);
    }
    let mut e4_exp = (unbiased + 7) as u8;
    let lsb = (frac >> 20) & 1;
    let rounded = frac + 0x0007_ffff + lsb;
    let man = if rounded >= 0x0080_0000 {
        e4_exp += 1;
        0u8
    } else {
        (rounded >> 20) as u8
    };
    if e4_exp > 15 || (e4_exp == 15 && man >= 7) {
        return sign | 0x7e;
    }
    sign | (e4_exp << 3) | man
}

/// Encodes `(hi, lo)` `f32` inputs into packed `bf16x2` (`lo` in bits `0..16`, `hi` in bits `16..32`),
/// matching PTX `cvt.rn.bf16x2.f32 d, a, b` where `op[1]` (`a`) is high and `op[2]` (`b`) is low.
#[must_use]
pub fn cvt_f32x2_to_bf16x2_rn(hi: f32, lo: f32) -> u32 {
    u32::from(f32_to_bf16_rn(lo)) | (u32::from(f32_to_bf16_rn(hi)) << 16)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `f16x2` (`lo` in bits `0..16`, `hi` in bits `16..32`),
/// matching PTX `cvt.rn.f16x2.f32 d, a, b` where `op[1]` (`a`) is high and `op[2]` (`b`) is low.
#[must_use]
pub fn cvt_f32x2_to_f16x2_rn(hi: f32, lo: f32) -> u32 {
    u32::from(f32_to_f16_rn(lo)) | (u32::from(f32_to_f16_rn(hi)) << 16)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `e2m1x2` byte (`lo` in bits `0..4`, `hi` in bits `4..8`),
/// matching PTX `cvt.rn.satfinite.e2m1x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
#[must_use]
pub fn cvt_f32x2_to_e2m1x2_rn_satfinite(hi: f32, lo: f32) -> u8 {
    (f32_to_e2m1_rn_satfinite(lo) & 0x0f) | ((f32_to_e2m1_rn_satfinite(hi) & 0x0f) << 4)
}

/// Encodes `f32` to 8-bit FP8 `e5m2` using round-to-nearest-even with `.satfinite` clamping
/// (`+/-Inf` and magnitudes overflowing `57344.0` saturate to `0x7b`/`0xfb`; `NaN` maps to `0x7f`).
#[must_use]
pub fn f32_to_e5m2_rn_satfinite(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac != 0 { 0x7f } else { sign | 0x7b };
    }
    if v.abs() >= 57_344.0 {
        return sign | 0x7b;
    }
    let unbiased = exp - 127;
    if unbiased < -17 {
        return sign;
    }
    if unbiased < -14 {
        let full_m = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 21;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full_m & mask;
        let mut q = full_m >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u8);
    }
    let mut e5_exp = (unbiased + 15) as u8;
    let lsb = (frac >> 21) & 1;
    let rounded = frac + 0x000f_ffff + lsb;
    let man = if rounded >= 0x0080_0000 {
        e5_exp += 1;
        0u8
    } else {
        (rounded >> 21) as u8
    };
    if e5_exp >= 31 {
        return sign | 0x7b;
    }
    sign | (e5_exp << 2) | man
}

/// Encodes `(hi, lo)` `f32` inputs into packed `e4m3x2` halfword (`lo` in bits `0..8`, `hi` in bits `8..16`),
/// matching PTX `cvt.rn.satfinite.e4m3x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
#[must_use]
pub fn cvt_f32x2_to_e4m3x2_rn_satfinite(hi: f32, lo: f32) -> u16 {
    u16::from(f32_to_e4m3_rn_satfinite(lo)) | (u16::from(f32_to_e4m3_rn_satfinite(hi)) << 8)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `e5m2x2` halfword (`lo` in bits `0..8`, `hi` in bits `8..16`),
/// matching PTX `cvt.rn.satfinite.e5m2x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
#[must_use]
pub fn cvt_f32x2_to_e5m2x2_rn_satfinite(hi: f32, lo: f32) -> u16 {
    u16::from(f32_to_e5m2_rn_satfinite(lo)) | (u16::from(f32_to_e5m2_rn_satfinite(hi)) << 8)
}

/// Applies a lane-wise IEEE binary16 (`f16x2`) binary operation with round-to-nearest-even.
pub fn f16x2_binop(a: u32, b: u32, op: impl Fn(f32, f32) -> f32) -> u32 {
    let lo = f32_to_f16_rn(op(
        f16_to_f32((a & 0xffff) as u16),
        f16_to_f32((b & 0xffff) as u16),
    ));
    let hi = f32_to_f16_rn(op(
        f16_to_f32((a >> 16) as u16),
        f16_to_f32((b >> 16) as u16),
    ));
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Applies a lane-wise `bf16x2` binary operation with round-to-nearest-even.
pub fn bf16x2_binop(a: u32, b: u32, op: impl Fn(f32, f32) -> f32) -> u32 {
    let lo = f32_to_bf16_rn(op(
        bf16_to_f32((a & 0xffff) as u16),
        bf16_to_f32((b & 0xffff) as u16),
    ));
    let hi = f32_to_bf16_rn(op(
        bf16_to_f32((a >> 16) as u16),
        bf16_to_f32((b >> 16) as u16),
    ));
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Evaluates lane-wise `fma.rn.f16x2` (`a * b + c`) with zero double-rounding via `f64::mul_add`
/// and exact single-rounding `f64 -> f16` RNE.
#[must_use]
pub fn f16x2_fma(a: u32, b: u32, c: u32) -> u32 {
    let lo = f64_to_f16_rn(f64::from(f16_to_f32((a & 0xffff) as u16)).mul_add(
        f64::from(f16_to_f32((b & 0xffff) as u16)),
        f64::from(f16_to_f32((c & 0xffff) as u16)),
    ));
    let hi = f64_to_f16_rn(f64::from(f16_to_f32((a >> 16) as u16)).mul_add(
        f64::from(f16_to_f32((b >> 16) as u16)),
        f64::from(f16_to_f32((c >> 16) as u16)),
    ));
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Encodes `f32` to unsigned `ue8m0` scale byte using exact IEEE-754 round-towards-+Inf (`rp`)
/// with `.satfinite` clamping (`NaN -> 0xff`, `v <= 0.0 -> 0x00`, `+Inf -> 254`, finite
/// `v > 0.0 -> ceil(log2(v)) + 127` clamped to `0..=254`).
#[must_use]
pub fn f32_to_ue8m0_rp_satfinite(v: f32) -> u8 {
    if v.is_nan() {
        return 0xff;
    }
    if v <= 0.0 {
        return 0x00;
    }
    if !v.is_finite() {
        return 254;
    }
    let bits = v.to_bits();
    let raw_exp = (bits >> 23) & 0xff;
    let mant = bits & 0x7f_ffff;
    if raw_exp == 0 {
        // Subnormal: `0x0040_0000` is exact `2^-127` (`ue8m0 = 0`); strictly larger subnormals
        // lie in `(2^-127, 2^-126)` and round up to `2^-126` (`ue8m0 = 1`).
        u8::from(mant > 0x40_0000)
    } else {
        raw_exp.saturating_add(u32::from(mant != 0)).min(254) as u8
    }
}

/// Encodes `(hi, lo)` `f32` inputs into packed `ue8m0x2` halfword (`lo` in bits `0..8`, `hi` in
/// bits `8..16`), matching PTX `cvt.rp.satfinite.ue8m0x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
#[must_use]
pub fn cvt_f32x2_to_ue8m0x2_rp_satfinite(hi: f32, lo: f32) -> u16 {
    u16::from(f32_to_ue8m0_rp_satfinite(lo)) | (u16::from(f32_to_ue8m0_rp_satfinite(hi)) << 8)
}

/// Decodes packed `ue8m0x2` halfword (`lo` in bits `0..8`, `hi` in bits `8..16`) into packed `bf16x2`
/// (`cvt.rn.bf16x2.ue8m0x2`).
#[must_use]
pub fn cvt_ue8m0x2_to_bf16x2_rn(packed: u16) -> u32 {
    let lo = f32_to_bf16_rn(ue8m0_to_f32((packed & 0xff) as u8));
    let hi = f32_to_bf16_rn(ue8m0_to_f32(((packed >> 8) & 0xff) as u8));
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Evaluates lane-wise `fma.rn.bf16x2` (`a * b + c`).
#[must_use]
pub fn bf16x2_fma(a: u32, b: u32, c: u32) -> u32 {
    let lo = f32_to_bf16_rn(bf16_to_f32((a & 0xffff) as u16).mul_add(
        bf16_to_f32((b & 0xffff) as u16),
        bf16_to_f32((c & 0xffff) as u16),
    ));
    let hi = f32_to_bf16_rn(
        bf16_to_f32((a >> 16) as u16)
            .mul_add(bf16_to_f32((b >> 16) as u16), bf16_to_f32((c >> 16) as u16)),
    );
    u32::from(lo) | (u32::from(hi) << 16)
}

/// High-precision pure-std error function `erf(x)` accurate to `< 1e-15` across `(-inf, +inf)`.
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return x;
    }
    if ax >= 6.0 {
        return sign;
    }
    if ax < 3.5 {
        // Positive-term confluent hypergeometric expansion (zero subtractive cancellation):
        // erf(ax) = (2 / sqrt(pi)) * exp(-ax^2) * sum_{n=0..} (2^n * ax^(2n+1)) / (2n+1)!!
        let x2 = ax * ax;
        let two_x2 = 2.0 * x2;
        let mut term = ax;
        let mut sum = ax;
        let mut denom = 1.0;
        for _ in 0..160 {
            denom += 2.0;
            term *= two_x2 / denom;
            let next = sum + term;
            if next == sum {
                break;
            }
            sum = next;
        }
        sign * (std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * sum).min(1.0)
    } else {
        // Laplace continued fraction for erfc(ax):
        // erfc(ax) = (1 / sqrt(pi)) * exp(-ax^2) / (ax + (1/2)/(ax + (2/2)/(ax + ...)))
        let mut cf = 0.0f64;
        for n in (1..=48).rev() {
            cf = (0.5 * (n as f64)) / (ax + cf);
        }
        let inv_sqrt_pi = 0.5 * std::f64::consts::FRAC_2_SQRT_PI;
        let erfc = inv_sqrt_pi * (-(ax * ax)).exp() / (ax + cf);
        sign * (1.0 - erfc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16x2_fma_has_zero_double_rounding() {
        // `a = 1.5` (`0x3e00`), `b = 683 * 2^-10` (`0x3956`), `c = 2^-24` (`0x0001`):
        // `a * b = 1 + 2^-11` is the exact `f16` midpoint between `1.0` and `1.0 + 2^-10`, so
        // `a * b + c` must round up to `0x3c01`, whereas `f32::mul_add` double-rounds to `0x3c00`.
        let a_h: u16 = 0x3e00;
        let b_h: u16 = 0x3956;
        let c_h: u16 = 0x0001;
        let a_f = f16_to_f32(a_h);
        let b_f = f16_to_f32(b_h);
        let c_f = f16_to_f32(c_h);
        assert_eq!(f32_to_f16_rn(a_f.mul_add(b_f, c_f)), 0x3c00);
        let pack = |h: u16| u32::from(h) | (u32::from(h) << 16);
        let out = f16x2_fma(pack(a_h), pack(b_h), pack(c_h));
        assert_eq!(out & 0xffff, 0x3c01);
        assert_eq!(out >> 16, 0x3c01);
    }

    #[test]
    fn round_dy_to_f32_directed_modes_and_ftz() {
        // `1.0 + 2^-30` lies strictly between `1.0` (0x3f800000) and `1.0 + 2^-23` (0x3f800001).
        let x = Dy::ONE.add_up(Dy::pow2(-30));
        assert_eq!(round_dy_to_f32(x, FloatRoundMode::Rn, false), 0x3f80_0000);
        assert_eq!(round_dy_to_f32(x, FloatRoundMode::Rz, false), 0x3f80_0000);
        assert_eq!(round_dy_to_f32(x, FloatRoundMode::Rm, false), 0x3f80_0000);
        assert_eq!(round_dy_to_f32(x, FloatRoundMode::Rp, false), 0x3f80_0001);

        let nx = x.neg();
        assert_eq!(round_dy_to_f32(nx, FloatRoundMode::Rn, false), 0xbf80_0000);
        assert_eq!(round_dy_to_f32(nx, FloatRoundMode::Rz, false), 0xbf80_0000);
        assert_eq!(round_dy_to_f32(nx, FloatRoundMode::Rm, false), 0xbf80_0001);
        assert_eq!(round_dy_to_f32(nx, FloatRoundMode::Rp, false), 0xbf80_0000);

        // Subnormal with `.ftz` flushes to signed zero.
        let sub = Dy::pow2(-140);
        assert_eq!(round_dy_to_f32(sub, FloatRoundMode::Rn, false), 1u32 << 9);
        assert_eq!(round_dy_to_f32(sub, FloatRoundMode::Rn, true), 0x0000_0000);
        assert_eq!(
            round_dy_to_f32(sub.neg(), FloatRoundMode::Rn, true),
            0x8000_0000
        );
    }

    #[test]
    fn round_dy_to_f64_directed_modes_and_subnormals() {
        // `1.0 + 2^-60` lies strictly between `1.0` (`0x3ff0_0000_0000_0000`) and next `f64`.
        let x = Dy::ONE.add_up(Dy::pow2(-60));
        assert_eq!(
            round_dy_to_f64_signed(x, false, FloatRoundMode::Rn),
            0x3ff0_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(x, false, FloatRoundMode::Rz),
            0x3ff0_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(x, false, FloatRoundMode::Rm),
            0x3ff0_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(x, false, FloatRoundMode::Rp),
            0x3ff0_0000_0000_0001
        );

        let nx = x.neg();
        assert_eq!(
            round_dy_to_f64_signed(nx, false, FloatRoundMode::Rm),
            0xbff0_0000_0000_0001
        );
        assert_eq!(
            round_dy_to_f64_signed(nx, false, FloatRoundMode::Rp),
            0xbff0_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(nx, false, FloatRoundMode::Rz),
            0xbff0_0000_0000_0000
        );

        // Negative underflow below `2^-1075` preserves `-0.0` under `Rz`/`Rp` and `-2^-1074` under `Rm`.
        let tiny_neg = Dy::pow2(-1200).neg();
        assert_eq!(
            round_dy_to_f64_signed(tiny_neg, false, FloatRoundMode::Rz),
            0x8000_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(tiny_neg, false, FloatRoundMode::Rp),
            0x8000_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(tiny_neg, false, FloatRoundMode::Rm),
            0x8000_0000_0000_0001
        );

        // Overflow respects directed rounding modes.
        let huge = Dy::pow2(1024);
        assert_eq!(
            round_dy_to_f64_signed(huge, false, FloatRoundMode::Rz),
            0x7fef_ffff_ffff_ffff
        );
        assert_eq!(
            round_dy_to_f64_signed(huge, false, FloatRoundMode::Rm),
            0x7fef_ffff_ffff_ffff
        );
        assert_eq!(
            round_dy_to_f64_signed(huge, false, FloatRoundMode::Rp),
            0x7ff0_0000_0000_0000
        );
        assert_eq!(
            round_dy_to_f64_signed(huge.neg(), false, FloatRoundMode::Rp),
            0xffef_ffff_ffff_ffff
        );
        assert_eq!(
            round_dy_to_f64_signed(huge.neg(), false, FloatRoundMode::Rm),
            0xfff0_0000_0000_0000
        );
    }
}
