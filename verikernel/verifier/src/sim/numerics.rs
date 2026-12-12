//! Bit-exact IEEE-754 and NVIDIA Blackwell (`sm_120a`) floating-point and block-scaled
//! quantization codecs (`bf16`, `f16`, `e4m3`, `e2m1`, `ue4m3`, `ue8m0`).

/// Decodes a 16-bit BF16 bit pattern to `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Encodes `f32` to BF16 using IEEE round-to-nearest-even (`cvt.rn.bf16.f32`).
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
    if unbiased < -24 {
        return sign;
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

/// Decodes a 4-bit NVFP4 `e2m1` nibble (`0..16`) to `f32`.
/// Values: `0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0` (and negated for bit 3 == 1).
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[usize::from(nibble & 0x0f)]
}

/// Decodes an 8-bit FP8 `e4m3fn` byte to `f32` (bias = 7; `0x7f`/`0xff` = NaN; max = `448.0`).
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
pub fn ue4m3_to_f32(byte: u8) -> f32 {
    let u = byte & 0x7f;
    e4m3_to_f32(u)
}

/// Decodes an unsigned `ue8m0` scale byte (`MXFP8` `scale_vec::1X`) to `f32`.
/// Crucially: `raw == 0` represents `2^-127` (`0x0040_0000` in IEEE-754 f32!), NOT `0.0`;
/// `raw in 1..=254` represents `2^(raw - 127)`; `raw == 255` represents NaN.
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
pub fn cvt_e2m1x2_to_f16x2(b: u8) -> u32 {
    let lo = u32::from(f32_to_f16_rn(e2m1_to_f32(b & 0x0f)));
    let hi = u32::from(f32_to_f16_rn(e2m1_to_f32((b >> 4) & 0x0f)));
    lo | (hi << 16)
}

/// Packs two `e4m3` bytes in `w` (`lo = w & 0xff`, `hi = (w >> 8) & 0xff`) into `f16x2` (`u32`).
pub fn cvt_e4m3x2_to_f16x2(w: u16) -> u32 {
    let lo = u32::from(f32_to_f16_rn(e4m3_to_f32((w & 0xff) as u8)));
    let hi = u32::from(f32_to_f16_rn(e4m3_to_f32((w >> 8) as u8)));
    lo | (hi << 16)
}

/// Encodes `f32` to 4-bit NVFP4 `e2m1` using round-to-nearest-even with `.satfinite` clamping
/// to `[-6.0, +6.0]` (bit 3 = sign, bits 2..0 = magnitude index).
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
pub fn cvt_f32x2_to_bf16x2_rn(hi: f32, lo: f32) -> u32 {
    u32::from(f32_to_bf16_rn(lo)) | (u32::from(f32_to_bf16_rn(hi)) << 16)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `f16x2` (`lo` in bits `0..16`, `hi` in bits `16..32`),
/// matching PTX `cvt.rn.f16x2.f32 d, a, b` where `op[1]` (`a`) is high and `op[2]` (`b`) is low.
pub fn cvt_f32x2_to_f16x2_rn(hi: f32, lo: f32) -> u32 {
    u32::from(f32_to_f16_rn(lo)) | (u32::from(f32_to_f16_rn(hi)) << 16)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `e2m1x2` byte (`lo` in bits `0..4`, `hi` in bits `4..8`),
/// matching PTX `cvt.rn.satfinite.e2m1x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
pub fn cvt_f32x2_to_e2m1x2_rn_satfinite(hi: f32, lo: f32) -> u8 {
    (f32_to_e2m1_rn_satfinite(lo) & 0x0f) | ((f32_to_e2m1_rn_satfinite(hi) & 0x0f) << 4)
}

/// Encodes `(hi, lo)` `f32` inputs into packed `e4m3x2` halfword (`lo` in bits `0..8`, `hi` in bits `8..16`),
/// matching PTX `cvt.rn.satfinite.e4m3x2.f32 d, a, b` (`op[1]` high, `op[2]` low).
pub fn cvt_f32x2_to_e4m3x2_rn_satfinite(hi: f32, lo: f32) -> u16 {
    u16::from(f32_to_e4m3_rn_satfinite(lo)) | (u16::from(f32_to_e4m3_rn_satfinite(hi)) << 8)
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

/// Evaluates lane-wise `fma.rn.f16x2` (`a * b + c`).
pub fn f16x2_fma(a: u32, b: u32, c: u32) -> u32 {
    let lo = f32_to_f16_rn(f16_to_f32((a & 0xffff) as u16).mul_add(
        f16_to_f32((b & 0xffff) as u16),
        f16_to_f32((c & 0xffff) as u16),
    ));
    let hi = f32_to_f16_rn(
        f16_to_f32((a >> 16) as u16)
            .mul_add(f16_to_f32((b >> 16) as u16), f16_to_f32((c >> 16) as u16)),
    );
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Encodes `f32` to unsigned `ue8m0` scale byte using exact IEEE-754 round-towards-+Inf (`rp`)
/// with `.satfinite` clamping (`NaN -> 0xff`, `v <= 0.0 -> 0x00`, `+Inf -> 254`, finite
/// `v > 0.0 -> ceil(log2(v)) + 127` clamped to `0..=254`).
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
pub fn cvt_f32x2_to_ue8m0x2_rp_satfinite(hi: f32, lo: f32) -> u16 {
    u16::from(f32_to_ue8m0_rp_satfinite(lo)) | (u16::from(f32_to_ue8m0_rp_satfinite(hi)) << 8)
}

/// Decodes packed `ue8m0x2` halfword (`lo` in bits `0..8`, `hi` in bits `8..16`) into packed `bf16x2`
/// (`cvt.rn.bf16x2.ue8m0x2`).
pub fn cvt_ue8m0x2_to_bf16x2_rn(packed: u16) -> u32 {
    let lo = f32_to_bf16_rn(ue8m0_to_f32((packed & 0xff) as u8));
    let hi = f32_to_bf16_rn(ue8m0_to_f32(((packed >> 8) & 0xff) as u8));
    u32::from(lo) | (u32::from(hi) << 16)
}

/// Evaluates lane-wise `fma.rn.bf16x2` (`a * b + c`).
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
