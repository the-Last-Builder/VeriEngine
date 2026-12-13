//! Exact outward-capped dyadic rational arithmetic (`m * 2^e`).

use std::cmp::Ordering;

/// Maximum retained significand bit width for outward-capped [`Dy`] arithmetic.
pub const MAX_MANTISSA_BITS: u32 = 96;

/// Safe positive exponent ceiling for outward-capped dyadic arithmetic (`2^(10^9) >> f64::MAX`).
const MAX_EXP: i64 = 1_000_000_000;
/// Safe negative exponent floor for outward-capped dyadic arithmetic (`2^(-10^9) << f64::MIN_POSITIVE`).
const MIN_EXP: i64 = -1_000_000_000;
/// Short-circuit exponent ceiling for `pow_up` (`2^(10^6) >> f64::MAX`).
const POW_UP_CAP_EXP: i64 = 1_000_000;

/// Exact dyadic rational `m * 2^e` with outward-directed rounding caps so `i128` never overflows.
///
/// Canonical zero is `Dy { m: 0, e: 0 }`; non-zero canonical values have odd `m`.
/// Equality and ordering compare the exact mathematical value `m * 2^e` regardless of whether
/// fields were constructed in canonical form.
#[derive(Clone, Copy, Debug)]
pub struct Dy {
    pub m: i128,
    pub e: i64,
}

impl Dy {
    pub const ZERO: Self = Self { m: 0, e: 0 };
    pub const ONE: Self = Self { m: 1, e: 0 };

    /// Normalizes `(m, e)` by canonicalizing zero and stripping trailing zero bits from `m`.
    #[must_use]
    pub fn normalize(mut m: i128, mut e: i64) -> Self {
        if m == 0 {
            return Self::ZERO;
        }
        let tz = m.trailing_zeros();
        if tz > 0 {
            m >>= tz;
            e = e.saturating_add(i64::from(tz));
        }
        Self { m, e }
    }

    #[must_use]
    pub fn normalized(self) -> Self {
        Self::normalize(self.m, self.e)
    }

    #[must_use]
    pub fn is_zero(self) -> bool {
        self.m == 0
    }

    #[must_use]
    pub fn from_int(v: i64) -> Self {
        Self::normalize(i128::from(v), 0)
    }

    #[must_use]
    pub fn pow2(exp: i64) -> Self {
        Self { m: 1, e: exp }
    }

    /// Constructs an exact [`Dy`] from an IEEE-754 `f32` bit pattern (`None` on `Inf`/`NaN`).
    #[must_use]
    pub fn from_f32_bits(bits: u32) -> Option<Self> {
        let neg = (bits >> 31) != 0;
        let exp = i64::from((bits >> 23) & 0xff);
        let frac = bits & 0x007f_ffff;
        if exp == 0xff {
            return None;
        }
        if exp == 0 {
            if frac == 0 {
                return Some(Self::ZERO);
            }
            let mag = i128::from(frac);
            return Some(Self::normalize(if neg { -mag } else { mag }, -149));
        }
        let mag = i128::from(0x0080_0000 | frac);
        Some(Self::normalize(
            if neg { -mag } else { mag },
            exp - 127 - 23,
        ))
    }

    /// Constructs an exact [`Dy`] from an IEEE-754 `f64` bit pattern (`None` on `Inf`/`NaN`).
    #[must_use]
    pub fn from_f64_bits(bits: u64) -> Option<Self> {
        let neg = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & 0x000f_ffff_ffff_ffff;
        if exp == 0x7ff {
            return None;
        }
        if exp == 0 {
            if frac == 0 {
                return Some(Self::ZERO);
            }
            let mag = i128::from(frac);
            return Some(Self::normalize(if neg { -mag } else { mag }, -1074));
        }
        let mag = i128::from((1u64 << 52) | frac);
        Some(Self::normalize(
            if neg { -mag } else { mag },
            exp - 1023 - 52,
        ))
    }

    /// Constructs an exact [`Dy`] from a finite `f64` (`None` on `Inf`/`NaN`).
    #[must_use]
    pub fn from_f64_exact(v: f64) -> Option<Self> {
        Self::from_f64_bits(v.to_bits())
    }

    /// Exact negation (`-self`).
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        let n = self.normalized();
        if n.m == 0 {
            Self::ZERO
        } else {
            Self { m: -n.m, e: n.e }
        }
    }

    /// Exact absolute value (`|self|`).
    #[must_use]
    pub fn abs(self) -> Self {
        let n = self.normalized();
        if n.m < 0 { Self { m: -n.m, e: n.e } } else { n }
    }

    fn msb_i128(self) -> Option<i128> {
        let n = self.normalized();
        if n.m == 0 {
            return None;
        }
        let bits = 128 - n.m.unsigned_abs().leading_zeros();
        Some(i128::from(n.e) + i128::from(bits - 1))
    }

    /// Constructs a canonical [`Dy`] from `(neg, mag, e)` with outward exponent overflow/underflow
    /// guards over `[MIN_EXP, MAX_EXP]`.
    fn from_sign_mag_directed(neg: bool, mut mag: u128, mut e: i128, round_up: bool) -> Self {
        if mag == 0 {
            return Self::ZERO;
        }
        let round_away = (!neg && round_up) || (neg && !round_up);
        let tz = mag.trailing_zeros();
        if tz > 0 {
            mag >>= tz;
            e += i128::from(tz);
        }
        if mag >= (1u128 << 127) {
            let rem = mag & 1;
            mag >>= 1;
            if round_away && rem != 0 {
                mag += 1;
            }
            e += 1;
            let tz2 = mag.trailing_zeros();
            if tz2 > 0 {
                mag >>= tz2;
                e += i128::from(tz2);
            }
        }
        let bits = 128 - mag.leading_zeros();
        let msb = e + i128::from(bits - 1);

        if msb >= i128::from(MAX_EXP) {
            return Self {
                m: if neg { -1 } else { 1 },
                e: MAX_EXP,
            };
        }
        if msb < i128::from(MIN_EXP) {
            return if round_away {
                Self {
                    m: if neg { -1 } else { 1 },
                    e: MIN_EXP,
                }
            } else {
                Self::ZERO
            };
        }
        if e < i128::from(MIN_EXP) {
            // `msb >= MIN_EXP` while `e < MIN_EXP`, so `1 <= shift <= bits - 1 <= 126`.
            let shift = (i128::from(MIN_EXP) - e) as u32;
            let mut q = mag >> shift;
            let rem = mag & ((1u128 << shift) - 1);
            if round_away && rem != 0 {
                q += 1;
            }
            return Self::from_sign_mag_directed(neg, q, i128::from(MIN_EXP), round_up);
        }

        let m = if neg { -(mag as i128) } else { mag as i128 };
        Self { m, e: e as i64 }
    }

    fn cap_directed(self, max_bits: u32, round_up: bool) -> Self {
        let n = self.normalized();
        if n.m == 0 {
            return Self::ZERO;
        }
        let max_bits = max_bits.clamp(1, 126);
        let neg = n.m < 0;
        let mag = n.m.unsigned_abs();
        let bits = 128 - mag.leading_zeros();
        if bits <= max_bits {
            return Self::from_sign_mag_directed(neg, mag, i128::from(n.e), round_up);
        }
        let shift = bits - max_bits;
        let mut q = mag >> shift;
        let rem = mag & ((1u128 << shift) - 1);
        let round_away = (!neg && round_up) || (neg && !round_up);
        if round_away && rem != 0 {
            q += 1;
        }
        Self::from_sign_mag_directed(neg, q, i128::from(n.e) + i128::from(shift), round_up)
    }

    /// Floors `self` toward `-Inf` so its significand uses at most `max_bits` bits (`res <= self`).
    #[must_use]
    pub fn cap_down(self, max_bits: u32) -> Self {
        self.cap_directed(max_bits, false)
    }

    /// Ceils `self` toward `+Inf` so its significand uses at most `max_bits` bits (`res >= self`).
    #[must_use]
    pub fn cap_up(self, max_bits: u32) -> Self {
        self.cap_directed(max_bits, true)
    }

    fn to_f64_directed(self, round_up: bool) -> f64 {
        let n = self.normalized();
        if n.m == 0 {
            return 0.0;
        }
        let neg = n.m < 0;
        let sign_bit = if neg { 1u64 << 63 } else { 0u64 };
        let mag = n.m.unsigned_abs();
        let bits = 128 - mag.leading_zeros();
        let msb = i128::from(n.e) + i128::from(bits - 1);
        let round_away = (!neg && round_up) || (neg && !round_up);

        if msb > 1023 {
            return if round_away {
                if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else if neg {
                -f64::MAX
            } else {
                f64::MAX
            };
        }
        if msb < -1074 {
            return if round_away {
                f64::from_bits(sign_bit | 1)
            } else {
                0.0
            };
        }
        if msb < -1022 {
            // Subnormal binary64 range (`-1074 <= msb <= -1023`).
            let shift = i128::from(n.e) + 1074;
            let (mut q, rem_nonzero) = if shift >= 0 {
                (mag << (shift as u32), false)
            } else {
                let sh = (-shift) as u32;
                (mag >> sh, (mag & ((1u128 << sh) - 1)) != 0)
            };
            if round_away && rem_nonzero {
                q += 1;
            }
            return f64::from_bits(sign_bit | (q as u64));
        }

        // Normal binary64 range (`-1022 <= msb <= 1023`).
        let (mut q, rem_nonzero) = if bits <= 53 {
            (mag << (53 - bits), false)
        } else {
            let sh = bits - 53;
            (mag >> sh, (mag & ((1u128 << sh) - 1)) != 0)
        };
        if round_away && rem_nonzero {
            q += 1;
        }
        let mut exp_u = msb as i64;
        if q >= (1u128 << 53) {
            q >>= 1;
            exp_u += 1;
            if exp_u > 1023 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }
        let exp_bits = ((exp_u + 1023) as u64) << 52;
        let frac_bits = (q as u64) & 0x000f_ffff_ffff_ffff;
        f64::from_bits(sign_bit | exp_bits | frac_bits)
    }

    /// Converts `self` to `f64` rounded toward `-Inf` (never exceeds `self`).
    #[must_use]
    pub fn to_f64_down(self) -> f64 {
        self.to_f64_directed(false)
    }

    /// Converts `self` to `f64` rounded toward `+Inf` (never less than `self`).
    #[must_use]
    pub fn to_f64_up(self) -> f64 {
        self.to_f64_directed(true)
    }

    fn add_directed(self, rhs: Self, round_up: bool) -> Self {
        // Retain up to 125 significand bits prior to alignment so exact 106-bit `f64 * f64`
        // products preserve all low bits across cancellation before capping the final sum.
        let mut a = self.cap_directed(125, round_up);
        let mut b = rhs.cap_directed(125, round_up);
        if a.m == 0 {
            return b.cap_directed(MAX_MANTISSA_BITS, round_up);
        }
        if b.m == 0 {
            return a.cap_directed(MAX_MANTISSA_BITS, round_up);
        }
        let bits_a = 128 - a.m.unsigned_abs().leading_zeros();
        let bits_b = 128 - b.m.unsigned_abs().leading_zeros();
        let msb_a = i128::from(a.e) + i128::from(bits_a - 1);
        let msb_b = i128::from(b.e) + i128::from(bits_b - 1);
        if msb_b > msb_a {
            std::mem::swap(&mut a, &mut b);
        }
        let bits_a = 128 - a.m.unsigned_abs().leading_zeros();
        if a.e < b.e {
            // `b` fits completely inside `a`'s bit span because `msb_a >= msb_b` and `a.e < b.e`.
            let diff = (i128::from(b.e) - i128::from(a.e)) as u32;
            let sum = a.m + (b.m << diff);
            return Self::from_sign_mag_directed(
                sum < 0,
                sum.unsigned_abs(),
                i128::from(a.e),
                round_up,
            )
            .cap_directed(MAX_MANTISSA_BITS, round_up);
        }

        let diff = i128::from(a.e) - i128::from(b.e);
        let max_exact_shift = i128::from(125u32.saturating_sub(bits_a));
        if diff <= max_exact_shift {
            let sum = (a.m << (diff as u32)) + b.m;
            return Self::from_sign_mag_directed(
                sum < 0,
                sum.unsigned_abs(),
                i128::from(b.e),
                round_up,
            )
            .cap_directed(MAX_MANTISSA_BITS, round_up);
        }

        // Align `a` into a 125-bit window and round `b` at the window floor in `round_up`.
        let shift_a = max_exact_shift as u32;
        let target_e = i128::from(a.e) - i128::from(shift_a);
        let shift_b = target_e - i128::from(b.e);
        let b_aligned: i128 = if shift_b >= 128 {
            if round_up {
                if b.m > 0 { 1 } else { 0 }
            } else if b.m < 0 {
                -1
            } else {
                0
            }
        } else {
            let sh = shift_b as u32;
            let mag_b = b.m.unsigned_abs();
            let q = mag_b >> sh;
            let rem = mag_b & ((1u128 << sh) - 1);
            if b.m > 0 {
                if round_up && rem != 0 {
                    (q + 1) as i128
                } else {
                    q as i128
                }
            } else if !round_up && rem != 0 {
                -((q + 1) as i128)
            } else {
                -(q as i128)
            }
        };
        let sum = (a.m << shift_a) + b_aligned;
        Self::from_sign_mag_directed(sum < 0, sum.unsigned_abs(), target_e, round_up)
            .cap_directed(MAX_MANTISSA_BITS, round_up)
    }

    #[must_use]
    pub fn add_down(self, rhs: Self) -> Self {
        self.add_directed(rhs, false)
    }

    #[must_use]
    pub fn add_up(self, rhs: Self) -> Self {
        self.add_directed(rhs, true)
    }

    #[must_use]
    pub fn sub_down(self, rhs: Self) -> Self {
        self.add_down(rhs.neg())
    }

    #[must_use]
    pub fn sub_up(self, rhs: Self) -> Self {
        self.add_up(rhs.neg())
    }

    fn mul_directed(self, rhs: Self, round_up: bool) -> Self {
        let a = self.normalized();
        let b = rhs.normalized();
        if a.m == 0 || b.m == 0 {
            return Self::ZERO;
        }
        let neg = (a.m < 0) ^ (b.m < 0);
        let (hi, lo) = mul_u128_wide(a.m.unsigned_abs(), b.m.unsigned_abs());
        let total_bits = if hi != 0 {
            256 - hi.leading_zeros()
        } else {
            128 - lo.leading_zeros()
        };
        let (mut q, rem_nonzero, shift) = if total_bits <= MAX_MANTISSA_BITS {
            (lo, false, 0u32)
        } else {
            let sh = total_bits - MAX_MANTISSA_BITS;
            if sh >= 128 {
                let s = sh - 128;
                let q = hi >> s;
                let hi_rem = if s == 0 { 0 } else { hi & ((1u128 << s) - 1) };
                (q, lo != 0 || hi_rem != 0, sh)
            } else {
                let q = (hi << (128 - sh)) | (lo >> sh);
                let rem = lo & ((1u128 << sh) - 1);
                (q, rem != 0, sh)
            }
        };
        let round_away = (!neg && round_up) || (neg && !round_up);
        if round_away && rem_nonzero {
            q += 1;
        }
        let out_e = i128::from(a.e) + i128::from(b.e) + i128::from(shift);
        Self::from_sign_mag_directed(neg, q, out_e, round_up)
    }

    #[must_use]
    pub fn mul_down(self, rhs: Self) -> Self {
        self.mul_directed(rhs, false)
    }

    #[must_use]
    pub fn mul_up(self, rhs: Self) -> Self {
        self.mul_directed(rhs, true)
    }

    fn div_directed(self, rhs: Self, round_up: bool) -> Option<Self> {
        let a = self.normalized();
        let b = rhs.normalized();
        if b.m == 0 {
            return None;
        }
        if a.m == 0 {
            return Some(Self::ZERO);
        }
        let neg = (a.m < 0) ^ (b.m < 0);
        let round_away = (!neg && round_up) || (neg && !round_up);
        let num = a.m.unsigned_abs();
        let den = b.m.unsigned_abs();
        let bits_n = 128 - num.leading_zeros();
        let bits_d = 128 - den.leading_zeros();
        let n_norm = num << (128 - bits_n);
        let d_norm = den << (128 - bits_d);

        let mut q_msb =
            (i128::from(a.e) + i128::from(bits_n)) - (i128::from(b.e) + i128::from(bits_d));
        let mut rem = n_norm;
        let mut carry = false;
        if rem < d_norm {
            q_msb -= 1;
            carry = (rem >> 127) != 0;
            rem <<= 1;
        }

        let mut q = 0u128;
        for step in 0..MAX_MANTISSA_BITS {
            let bit = carry || rem >= d_norm;
            if bit {
                let (new_rem, borrow) = rem.overflowing_sub(d_norm);
                rem = new_rem;
                carry = carry && !borrow;
            }
            q = (q << 1) | u128::from(bit);
            if step + 1 < MAX_MANTISSA_BITS {
                carry = (rem >> 127) != 0;
                rem <<= 1;
            }
        }
        let rem_nonzero = rem != 0 || carry;
        if round_away && rem_nonzero {
            q += 1;
        }
        let out_e = q_msb - i128::from(MAX_MANTISSA_BITS - 1);
        Some(Self::from_sign_mag_directed(neg, q, out_e, round_up))
    }

    /// Divides `self / rhs`, rounding toward `-Inf` to [`MAX_MANTISSA_BITS`]. Returns `None` if `rhs == 0`.
    #[must_use]
    pub fn div_down(self, rhs: Self) -> Option<Self> {
        self.div_directed(rhs, false)
    }

    /// Divides `self / rhs`, rounding toward `+Inf` to [`MAX_MANTISSA_BITS`]. Returns `None` if `rhs == 0`.
    #[must_use]
    pub fn div_up(self, rhs: Self) -> Option<Self> {
        self.div_directed(rhs, true)
    }

    fn sqrt_directed(self, round_up: bool) -> Option<Self> {
        let n = self.normalized();
        if n.m < 0 {
            return None;
        }
        if n.m == 0 {
            return Some(Self::ZERO);
        }
        let mag = n.m.unsigned_abs();
        let bits = 128 - mag.leading_zeros();
        let top = bits - 1;
        let msb = i128::from(n.e) + i128::from(top);
        let parity = msb.rem_euclid(2);
        let out_msb = msb.div_euclid(2);

        let mut cursor = (top as i32) + if parity == 0 { 1 } else { 0 };
        let mut rem = 0u128;
        let mut q = 0u128;
        for _ in 0..MAX_MANTISSA_BITS {
            let b_hi = if (0..128).contains(&cursor) {
                (mag >> (cursor as u32)) & 1
            } else {
                0
            };
            let c_lo = cursor - 1;
            let b_lo = if (0..128).contains(&c_lo) {
                (mag >> (c_lo as u32)) & 1
            } else {
                0
            };
            let pair = (b_hi << 1) | b_lo;
            cursor -= 2;

            rem = (rem << 2) | pair;
            let trial = (q << 2) | 1;
            if rem >= trial {
                rem -= trial;
                q = (q << 1) | 1;
            } else {
                q <<= 1;
            }
        }
        let unconsumed_nonzero = cursor >= 0 && (mag & ((1u128 << ((cursor as u32) + 1)) - 1)) != 0;
        if round_up && (rem != 0 || unconsumed_nonzero) {
            q += 1;
        }
        let out_e = out_msb - i128::from(MAX_MANTISSA_BITS - 1);
        Some(Self::from_sign_mag_directed(false, q, out_e, round_up))
    }

    /// Square root rounded toward `-Inf` to [`MAX_MANTISSA_BITS`]. Returns `None` for negative values.
    #[must_use]
    pub fn sqrt_down(self) -> Option<Self> {
        self.sqrt_directed(false)
    }

    /// Square root rounded toward `+Inf` to [`MAX_MANTISSA_BITS`]. Returns `None` for negative values.
    #[must_use]
    pub fn sqrt_up(self) -> Option<Self> {
        self.sqrt_directed(true)
    }

    /// Binary exponentiation `self^n` rounded upward (`>= self^n`) with [`MAX_MANTISSA_BITS`] cap.
    ///
    /// For `self > 1`, once the intermediate MSB exceeds `1_000_000`, short-circuits to
    /// `Dy::pow2(1_000_000)` (safely `>> f64::MAX` and `>> f32::MAX`) without exponent overflow.
    #[must_use]
    pub fn pow_up(self, mut n: u64) -> Self {
        if n == 0 {
            return Self::ONE;
        }
        if n == 1 {
            return self.cap_up(MAX_MANTISSA_BITS);
        }
        if self.m == 0 {
            return Self::ZERO;
        }
        if self.m < 0 {
            return if (n & 1) == 0 {
                self.abs().pow_up(n)
            } else {
                self.abs().pow_down(n).neg()
            };
        }
        let growing = self > Self::ONE;
        let mut base = self.cap_up(MAX_MANTISSA_BITS);
        let mut acc = Self::ONE;
        while n > 0 {
            if (n & 1) != 0 {
                acc = acc.mul_up(base);
                if growing
                    && acc
                        .msb_i128()
                        .is_some_and(|msb| msb > i128::from(POW_UP_CAP_EXP))
                {
                    return Self::pow2(POW_UP_CAP_EXP);
                }
            }
            n >>= 1;
            if n > 0 {
                base = base.mul_up(base);
                if growing
                    && base
                        .msb_i128()
                        .is_some_and(|msb| msb > i128::from(POW_UP_CAP_EXP))
                {
                    return Self::pow2(POW_UP_CAP_EXP);
                }
            }
        }
        acc
    }

    /// Binary exponentiation `self^n` rounded downward (`<= self^n`) with [`MAX_MANTISSA_BITS`] cap.
    #[must_use]
    pub fn pow_down(self, mut n: u64) -> Self {
        if n == 0 {
            return Self::ONE;
        }
        if n == 1 {
            return self.cap_down(MAX_MANTISSA_BITS);
        }
        if self.m == 0 {
            return Self::ZERO;
        }
        if self.m < 0 {
            return if (n & 1) == 0 {
                self.abs().pow_down(n)
            } else {
                self.abs().pow_up(n).neg()
            };
        }
        let mut base = self.cap_down(MAX_MANTISSA_BITS);
        let mut acc = Self::ONE;
        while n > 0 {
            if (n & 1) != 0 {
                acc = acc.mul_down(base);
                if acc.is_zero() {
                    return Self::ZERO;
                }
            }
            n >>= 1;
            if n > 0 {
                base = base.mul_down(base);
                if base.is_zero() {
                    return Self::ZERO;
                }
            }
        }
        acc
    }
}

impl std::ops::Neg for Dy {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Dy::neg(self)
    }
}

impl PartialEq for Dy {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Dy {}

impl PartialOrd for Dy {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Dy {
    fn cmp(&self, other: &Self) -> Ordering {
        let a = self.normalized();
        let b = other.normalized();
        let sa = a.m.cmp(&0);
        let sb = b.m.cmp(&0);
        if sa != sb {
            return sa.cmp(&sb);
        }
        if sa == Ordering::Equal {
            return Ordering::Equal;
        }
        let mag_a = a.m.unsigned_abs();
        let mag_b = b.m.unsigned_abs();
        let lz_a = mag_a.leading_zeros();
        let lz_b = mag_b.leading_zeros();
        let msb_a = i128::from(a.e) + i128::from(127 - lz_a);
        let msb_b = i128::from(b.e) + i128::from(127 - lz_b);
        let mag_ord = match msb_a.cmp(&msb_b) {
            Ordering::Equal => (mag_a << lz_a).cmp(&(mag_b << lz_b)),
            ord => ord,
        };
        if sa == Ordering::Less {
            mag_ord.reverse()
        } else {
            mag_ord
        }
    }
}

fn mul_u128_wide(x: u128, y: u128) -> (u128, u128) {
    let lo_mask: u128 = 0xffff_ffff_ffff_ffff;
    let x0 = x & lo_mask;
    let x1 = x >> 64;
    let y0 = y & lo_mask;
    let y1 = y >> 64;
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let mid = (p00 >> 64) + (p01 & lo_mask) + (p10 & lo_mask);
    let lo = (p00 & lo_mask) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dy_outward_rounding_invariants_and_exact_ordering() {
        // Non-canonical construction compares equal to canonical form.
        assert_eq!(Dy { m: 8, e: -3 }, Dy::ONE);
        assert_eq!(Dy { m: 0, e: 42 }, Dy::ZERO);
        assert!(Dy::from_int(-3) < Dy::ZERO);
        assert!(Dy::pow2(-500) < Dy::pow2(-499));
        assert!(Dy::pow2(500) > Dy::pow2(499));

        // Outward capping guarantees `cap_down <= x <= cap_up`.
        let wide = Dy {
            m: (1i128 << 110) + 12345,
            e: -40,
        };
        let lo = wide.cap_down(96);
        let hi = wide.cap_up(96);
        assert!(lo <= wide && wide <= hi);
        assert!(128 - lo.m.unsigned_abs().leading_zeros() <= 96);
        assert!(128 - hi.m.unsigned_abs().leading_zeros() <= 96);

        let neg_wide = wide.neg();
        let nlo = neg_wide.cap_down(96);
        let nhi = neg_wide.cap_up(96);
        assert!(nlo <= neg_wide && neg_wide <= nhi);

        // Huge exponent gap addition never overflows and preserves strict outward bounds.
        let one = Dy::ONE;
        let tiny = Dy::pow2(-1000);
        let sum_lo = one.add_down(tiny);
        let sum_hi = one.add_up(tiny);
        assert_eq!(sum_lo, Dy::ONE);
        assert!(sum_hi > Dy::ONE);
        let sub_lo = one.sub_down(tiny);
        let sub_hi = one.sub_up(tiny);
        assert!(sub_lo < Dy::ONE);
        assert_eq!(sub_hi, Dy::ONE);

        // Division `1/3`: `3 * div_down <= 1 <= 3 * div_up`.
        let three = Dy::from_int(3);
        let q_lo = Dy::ONE.div_down(three).expect("non-zero");
        let q_hi = Dy::ONE.div_up(three).expect("non-zero");
        assert!(q_lo < q_hi);
        assert!(q_lo.mul_up(three) <= Dy::ONE);
        assert!(q_hi.mul_down(three) >= Dy::ONE);
        assert!(Dy::ONE.div_down(Dy::ZERO).is_none());

        // Square root: exact for perfect squares, outward brackets for `sqrt(2)`.
        assert_eq!(Dy::from_int(9).sqrt_down(), Some(Dy::from_int(3)));
        assert_eq!(Dy::from_int(9).sqrt_up(), Some(Dy::from_int(3)));
        assert_eq!(Dy::pow2(-10).sqrt_down(), Some(Dy::pow2(-5)));
        let s_lo = Dy::from_int(2).sqrt_down().expect("positive");
        let s_hi = Dy::from_int(2).sqrt_up().expect("positive");
        assert!(s_lo < s_hi);
        assert!(s_lo.mul_up(s_lo) <= Dy::from_int(2));
        assert!(s_hi.mul_down(s_hi) >= Dy::from_int(2));
        assert!(Dy::from_int(-1).sqrt_down().is_none());

        // Binary exponentiation `pow_up` for `(1 + u)^N`.
        let u = Dy::pow2(-24);
        let factor = Dy::ONE.add_up(u).pow_up(4096);
        let f_lo = factor.to_f64_down();
        let f_hi = factor.to_f64_up();
        let exact_approx = (1.0_f64 + 2.0_f64.powi(-24)).powi(4096);
        assert!(f_hi >= exact_approx);
        assert!(Dy::from_f64_exact(f_lo).expect("finite") <= factor);
        assert!(factor <= Dy::from_f64_exact(f_hi).expect("finite"));

        // `to_f64_down`/`to_f64_up` around subnormals and overflow boundaries.
        let sub_tiny = Dy::pow2(-1200);
        assert_eq!(sub_tiny.to_f64_down(), 0.0);
        assert_eq!(sub_tiny.to_f64_up().to_bits(), 1);
        let huge = Dy::pow2(1024);
        assert_eq!(huge.to_f64_down(), f64::MAX);
        assert_eq!(huge.to_f64_up(), f64::INFINITY);
    }

    #[test]
    fn dy_extreme_exponent_overflow_underflow_and_pow_up_cap() {
        // Underflow beyond `MIN_EXP` must round outward: down -> `ZERO`, up -> `+2^MIN_EXP`
        // for positive products, and down -> `-2^MIN_EXP`, up -> `ZERO` for negative products.
        let tiny = Dy::pow2(-600_000_000);
        assert_eq!(tiny.mul_down(tiny), Dy::ZERO);
        assert_eq!(tiny.mul_up(tiny), Dy::pow2(MIN_EXP));
        assert_eq!(tiny.neg().mul_down(tiny), Dy::pow2(MIN_EXP).neg());
        assert_eq!(tiny.neg().mul_up(tiny), Dy::ZERO);

        // Overflow beyond `MAX_EXP` clamps cleanly without `i64` overflow.
        let huge = Dy::pow2(600_000_000);
        assert_eq!(huge.mul_up(huge), Dy::pow2(MAX_EXP));
        assert_eq!(huge.mul_down(huge), Dy::pow2(MAX_EXP));
        assert_eq!(huge.mul_up(huge).to_f64_up(), f64::INFINITY);
        assert_eq!(huge.mul_down(huge).to_f64_down(), f64::MAX);

        // Division with extreme exponents also guards outward cleanly.
        assert_eq!(tiny.div_down(huge), Some(Dy::ZERO));
        assert_eq!(tiny.div_up(huge), Some(Dy::pow2(MIN_EXP)));
        assert_eq!(huge.div_up(tiny), Some(Dy::pow2(MAX_EXP)));

        // `pow_up` short-circuits cleanly on huge exponentiation of `self > 1`.
        let capped = Dy::ONE.add_up(Dy::pow2(-24)).pow_up(1u64 << 60);
        assert_eq!(capped, Dy::pow2(POW_UP_CAP_EXP));
        assert_eq!(capped.to_f64_up(), f64::INFINITY);

        // `pow_up` / `pow_down` on `0 < self < 1` with huge exponent never overflows.
        let decayed_up = Dy::pow2(-1).pow_up(1u64 << 60);
        let decayed_down = Dy::pow2(-1).pow_down(1u64 << 60);
        assert_eq!(decayed_up, Dy::pow2(MIN_EXP));
        assert_eq!(decayed_down, Dy::ZERO);

        // Raw extreme `i64` exponent fields compare and convert without overflow panics.
        let max_raw = Dy { m: 1, e: i64::MAX };
        let min_raw = Dy { m: 1, e: i64::MIN };
        assert!(min_raw < max_raw);
        assert_eq!(max_raw.to_f64_up(), f64::INFINITY);
        assert_eq!(min_raw.to_f64_down(), 0.0);
    }
}
