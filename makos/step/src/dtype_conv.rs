//! Pure-CPU IEEE-754 half-precision (`bf16` / `f16`) bit-level conversion primitives.

/// Converts IEEE-754 `bfloat16` bits to `f32`.
#[inline]
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts `f32` to IEEE-754 `bfloat16` bits using round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7f80_0000;
    let mant = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && mant != 0 {
        // Canonical quiet NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts IEEE-754 `float16` bits to `f32`.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half-precision value.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f32_mant);
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_f16_conversions_handle_normal_subnormal_and_special_values() {
        for v in [0.0f32, -0.0, 1.0, -3.5, 65504.0, 1e-4] {
            let b = f32_to_bf16(v);
            let round = bf16_to_f32(b);
            assert!((round - v).abs() <= v.abs() * 0.01 + 1e-6);
        }
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert!(bf16_to_f32(f32_to_bf16(f32::INFINITY)).is_infinite());
        assert!(bf16_to_f32(f32_to_bf16(f32::NEG_INFINITY)).is_sign_negative());

        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0x7c00).is_infinite());
        // Smallest positive f16 subnormal: 2^-24.
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }
}
