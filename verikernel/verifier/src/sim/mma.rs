//! Pure-integer bit-exact NVIDIA Blackwell (`sm_120`/`sm_120a`) Tensor Core BFMA
//! dot-accumulate evaluator (`BF16`, `F16`, `MXFP8`, `NVFP4`).
//!
//! Zero host `f32`/`f64` FPU instructions are executed during accumulation: all operands,
//! block scales, alignment shifts, wide fixed-point sums, and final rounding are computed
//! solely in exact integer arithmetic.

use crate::hw_numerics::{FinalRoundMode, Sm90TensorCoreConfig, Sm120BfmaConfig};

/// Raw bit-level input operands for a single output element `(r, n)` of a Tensor Core
/// `mma.sync` or `wgmma.mma_async` dot product.
#[derive(Clone, Copy, Debug)]
pub enum MmaDotInput<'a> {
    Bf16 {
        a: &'a [u16; 16],
        b: &'a [u16; 16],
    },
    F16 {
        a: &'a [u16; 16],
        b: &'a [u16; 16],
    },
    Fp8 {
        a: &'a [u8; 32],
        b: &'a [u8; 32],
        a_is_e5m2: bool,
        b_is_e5m2: bool,
    },
    MxFp8 {
        a: &'a [u8; 32],
        b: &'a [u8; 32],
        sfa: u8,
        sfb: u8,
    },
    NvFp4 {
        /// Unpacked 4-bit `e2m1` nibbles (`0..16`).
        a: &'a [u8; 64],
        /// Unpacked 4-bit `e2m1` nibbles (`0..16`).
        b: &'a [u8; 64],
        /// Four `ue4m3` scale bytes (one per 16-element K sub-block).
        sfa: [u8; 4],
        /// Four `ue4m3` scale bytes (one per 16-element K sub-block).
        sfb: [u8; 4],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodedFloat {
    Zero {
        neg: bool,
    },
    Finite {
        neg: bool,
        mant: u64,
        lsb_exp: i32,
        nom_exp: i32,
    },
    Inf {
        neg: bool,
    },
    Nan,
}

#[derive(Clone, Copy, Debug)]
struct FiniteTerm {
    neg: bool,
    mant: u128,
    lsb_exp: i32,
    nom_exp: i32,
}

fn canonical_nan(out_is_f16: bool, canonical_nan_bits: u32) -> u32 {
    if out_is_f16 {
        0x7fff
    } else {
        canonical_nan_bits
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SpecialFlags {
    nan: bool,
    pos_inf: bool,
    neg_inf: bool,
}

impl SpecialFlags {
    const fn new() -> Self {
        Self {
            nan: false,
            pos_inf: false,
            neg_inf: false,
        }
    }

    fn note_inf(&mut self, neg: bool) {
        if neg {
            self.neg_inf = true;
        } else {
            self.pos_inf = true;
        }
    }

    fn resolve_special(self, out_is_f16: bool, canonical_nan_bits: u32) -> Option<u32> {
        if self.nan || (self.pos_inf && self.neg_inf) {
            return Some(canonical_nan(out_is_f16, canonical_nan_bits));
        }
        if self.pos_inf {
            return Some(if out_is_f16 { 0x7c00 } else { 0x7f80_0000 });
        }
        if self.neg_inf {
            return Some(if out_is_f16 { 0xfc00 } else { 0xff80_0000 });
        }
        None
    }
}

fn decode_bf16(bits: u16, input_subnormals: bool) -> DecodedFloat {
    let neg = (bits >> 15) != 0;
    let exp = i32::from((bits >> 7) & 0xff);
    let frac = u64::from(bits & 0x7f);
    if exp == 0xff {
        return if frac != 0 {
            DecodedFloat::Nan
        } else {
            DecodedFloat::Inf { neg }
        };
    }
    if exp == 0 {
        if frac == 0 || !input_subnormals {
            return DecodedFloat::Zero { neg };
        }
        // Hardware does not pre-normalize subnormal exponents: `nom_exp = emin = -126`.
        return DecodedFloat::Finite {
            neg,
            mant: frac,
            lsb_exp: -133,
            nom_exp: -126,
        };
    }
    let nom_exp = exp - 127;
    DecodedFloat::Finite {
        neg,
        mant: 0x80 | frac,
        lsb_exp: nom_exp - 7,
        nom_exp,
    }
}

fn decode_f16(bits: u16, input_subnormals: bool) -> DecodedFloat {
    let neg = (bits >> 15) != 0;
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = u64::from(bits & 0x03ff);
    if exp == 0x1f {
        return if frac != 0 {
            DecodedFloat::Nan
        } else {
            DecodedFloat::Inf { neg }
        };
    }
    if exp == 0 {
        if frac == 0 || !input_subnormals {
            return DecodedFloat::Zero { neg };
        }
        return DecodedFloat::Finite {
            neg,
            mant: frac,
            lsb_exp: -24,
            nom_exp: -14,
        };
    }
    let nom_exp = exp - 15;
    DecodedFloat::Finite {
        neg,
        mant: 0x0400 | frac,
        lsb_exp: nom_exp - 10,
        nom_exp,
    }
}

fn decode_f32(bits: u32, input_subnormals: bool) -> DecodedFloat {
    let neg = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = u64::from(bits & 0x007f_ffff);
    if exp == 0xff {
        return if frac != 0 {
            DecodedFloat::Nan
        } else {
            DecodedFloat::Inf { neg }
        };
    }
    if exp == 0 {
        if frac == 0 || !input_subnormals {
            return DecodedFloat::Zero { neg };
        }
        return DecodedFloat::Finite {
            neg,
            mant: frac,
            lsb_exp: -149,
            nom_exp: -126,
        };
    }
    let nom_exp = exp - 127;
    DecodedFloat::Finite {
        neg,
        mant: 0x0080_0000 | frac,
        lsb_exp: nom_exp - 23,
        nom_exp,
    }
}

fn decode_e4m3(byte: u8, input_subnormals: bool) -> DecodedFloat {
    let neg = (byte >> 7) != 0;
    let exp = i32::from((byte >> 3) & 0x0f);
    let frac = u64::from(byte & 0x07);
    if exp == 0x0f && frac == 0x07 {
        return DecodedFloat::Nan;
    }
    if exp == 0 {
        if frac == 0 || !input_subnormals {
            return DecodedFloat::Zero { neg };
        }
        return DecodedFloat::Finite {
            neg,
            mant: frac,
            lsb_exp: -9,
            nom_exp: -6,
        };
    }
    let nom_exp = exp - 7;
    DecodedFloat::Finite {
        neg,
        mant: 8 | frac,
        lsb_exp: nom_exp - 3,
        nom_exp,
    }
}

fn decode_e5m2(byte: u8, input_subnormals: bool) -> DecodedFloat {
    let neg = (byte >> 7) != 0;
    let exp = i32::from((byte >> 2) & 0x1f);
    let frac = u64::from(byte & 0x03);
    if exp == 0x1f {
        return if frac != 0 {
            DecodedFloat::Nan
        } else {
            DecodedFloat::Inf { neg }
        };
    }
    if exp == 0 {
        if frac == 0 || !input_subnormals {
            return DecodedFloat::Zero { neg };
        }
        return DecodedFloat::Finite {
            neg,
            mant: frac,
            lsb_exp: -16,
            nom_exp: -14,
        };
    }
    let nom_exp = exp - 15;
    DecodedFloat::Finite {
        neg,
        mant: 4 | frac,
        lsb_exp: nom_exp - 2,
        nom_exp,
    }
}

fn decode_ue4m3(byte: u8, input_subnormals: bool) -> DecodedFloat {
    decode_e4m3(byte & 0x7f, input_subnormals)
}

/// Exact `2 * e2m1(nibble)` in `{-12..=12}` (`0.5` flushed to `0` if `!input_subnormals`).
fn e2m1_x2(nibble: u8, input_subnormals: bool) -> i32 {
    const MAG_X2: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    let n = nibble & 0x0f;
    let idx = usize::from(n & 0x07);
    if idx == 1 && !input_subnormals {
        return 0;
    }
    let neg = (n >> 3) != 0;
    let mag = MAG_X2[idx];
    if neg { -mag } else { mag }
}

fn push_product(
    a: DecodedFloat,
    b: DecodedFloat,
    unnormalized_products: bool,
    flags: &mut SpecialFlags,
    terms: &mut Vec<FiniteTerm>,
) {
    match (a, b) {
        (DecodedFloat::Nan, _) | (_, DecodedFloat::Nan) => {
            flags.nan = true;
        }
        (DecodedFloat::Inf { .. }, DecodedFloat::Zero { .. })
        | (DecodedFloat::Zero { .. }, DecodedFloat::Inf { .. }) => {
            flags.nan = true;
        }
        (DecodedFloat::Inf { neg: sa }, DecodedFloat::Inf { neg: sb })
        | (DecodedFloat::Inf { neg: sa }, DecodedFloat::Finite { neg: sb, .. })
        | (DecodedFloat::Finite { neg: sa, .. }, DecodedFloat::Inf { neg: sb }) => {
            flags.note_inf(sa ^ sb);
        }
        (DecodedFloat::Zero { .. }, DecodedFloat::Zero { .. })
        | (DecodedFloat::Zero { .. }, DecodedFloat::Finite { .. })
        | (DecodedFloat::Finite { .. }, DecodedFloat::Zero { .. }) => {}
        (
            DecodedFloat::Finite {
                neg: sa,
                mant: ma,
                lsb_exp: la,
                nom_exp: na,
            },
            DecodedFloat::Finite {
                neg: sb,
                mant: mb,
                lsb_exp: lb,
                nom_exp: nb,
            },
        ) => {
            let mant = u128::from(ma) * u128::from(mb);
            let lsb_exp = la + lb;
            let nom_exp = if unnormalized_products {
                na + nb
            } else {
                let bl = 128 - mant.leading_zeros();
                lsb_exp + (bl as i32 - 1)
            };
            terms.push(FiniteTerm {
                neg: sa ^ sb,
                mant,
                lsb_exp,
                nom_exp,
            });
        }
    }
}

fn round_raw_to_f32(
    neg: bool,
    mag: u128,
    lsb_exp: i32,
    round_mode: FinalRoundMode,
    output_subnormals: bool,
) -> u32 {
    if mag == 0 {
        return 0;
    }
    let sign_bit = if neg { 0x8000_0000u32 } else { 0u32 };
    let bl = 128 - mag.leading_zeros();
    let msb = lsb_exp + (bl as i32 - 1);
    if msb > 127 {
        return sign_bit | 0x7f80_0000;
    }
    if msb < -126 {
        if !output_subnormals || msb < -150 {
            return 0;
        }
        let shift = -149 - lsb_exp;
        let mut q: u32;
        if shift <= 0 {
            q = (mag << ((-shift) as u32)) as u32;
        } else if shift == 128 {
            q = u32::from(round_mode == FinalRoundMode::Rne && mag > (1u128 << 127));
        } else {
            let sh = shift as u32;
            q = (mag >> sh) as u32;
            let rem = mag & ((1u128 << sh) - 1);
            let half = 1u128 << (sh - 1);
            if round_mode == FinalRoundMode::Rne && (rem > half || (rem == half && (q & 1) == 1)) {
                q += 1;
            }
        }
        return if q == 0 { 0 } else { sign_bit | q };
    }
    let mut q: u32;
    if bl <= 24 {
        q = (mag << (24 - bl)) as u32;
    } else {
        let sh = bl - 24;
        q = (mag >> sh) as u32;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        if round_mode == FinalRoundMode::Rne && (rem > half || (rem == half && (q & 1) == 1)) {
            q += 1;
        }
    }
    let mut exp_u = msb;
    if q >= (1u32 << 24) {
        q >>= 1;
        exp_u += 1;
        if exp_u > 127 {
            return sign_bit | 0x7f80_0000;
        }
    }
    sign_bit | (((exp_u + 127) as u32) << 23) | (q & 0x007f_ffff)
}

fn round_raw_to_f16(
    neg: bool,
    mag: u128,
    lsb_exp: i32,
    round_mode: FinalRoundMode,
    output_subnormals: bool,
) -> u16 {
    if mag == 0 {
        return 0;
    }
    let sign_bit = if neg { 0x8000u16 } else { 0u16 };
    let bl = 128 - mag.leading_zeros();
    let msb = lsb_exp + (bl as i32 - 1);
    if msb > 15 {
        return sign_bit | 0x7c00;
    }
    if msb < -14 {
        if !output_subnormals || msb < -25 {
            return 0;
        }
        let shift = -24 - lsb_exp;
        let mut q: u32;
        if shift <= 0 {
            q = (mag << ((-shift) as u32)) as u32;
        } else if shift == 128 {
            q = u32::from(round_mode == FinalRoundMode::Rne && mag > (1u128 << 127));
        } else {
            let sh = shift as u32;
            q = (mag >> sh) as u32;
            let rem = mag & ((1u128 << sh) - 1);
            let half = 1u128 << (sh - 1);
            if round_mode == FinalRoundMode::Rne && (rem > half || (rem == half && (q & 1) == 1)) {
                q += 1;
            }
        }
        return if q == 0 { 0 } else { sign_bit | (q as u16) };
    }
    let mut q: u32;
    if bl <= 11 {
        q = (mag << (11 - bl)) as u32;
    } else {
        let sh = bl - 11;
        q = (mag >> sh) as u32;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        if round_mode == FinalRoundMode::Rne && (rem > half || (rem == half && (q & 1) == 1)) {
            q += 1;
        }
    }
    let mut exp_u = msb;
    if q >= (1u32 << 11) {
        q >>= 1;
        exp_u += 1;
        if exp_u > 15 {
            return sign_bit | 0x7c00;
        }
    }
    sign_bit | (((exp_u + 15) as u16) << 10) | ((q as u16) & 0x03ff)
}

/// Core pure-integer `Q(23 + extra_align_bits)` wide fixed-point BFMA accumulation step.
/// Returns `Some((neg, mag, lsb_exp))` when at least one non-zero term was present, or `None`
/// if all terms were empty.
fn accumulate_bfma_raw(
    terms: &[FiniteTerm],
    c_term: Option<FiniteTerm>,
    cfg: &Sm120BfmaConfig,
) -> Option<(bool, u128, i32)> {
    let mut e_max: Option<i32> = None;
    for t in terms {
        e_max = Some(e_max.map_or(t.nom_exp, |cur| cur.max(t.nom_exp)));
    }
    if let Some(c) = c_term {
        e_max = Some(e_max.map_or(c.nom_exp, |cur| cur.max(c.nom_exp)));
    }
    let e_max = e_max?.max(cfg.min_exp_limit);
    let lsb_exp = e_max - (23 + cfg.extra_align_bits as i32);

    let align_term = |t: FiniteTerm| -> i128 {
        let diff = t.lsb_exp - lsb_exp;
        let mag = if diff >= 0 {
            let sh = diff as u32;
            if sh >= 126 {
                1u128 << 125
            } else {
                t.mant << sh
            }
        } else {
            let sh = (-diff) as u32;
            if sh >= 128 {
                u128::from(cfg.alignment_sticky_bit && t.mant != 0)
            } else {
                let mut shifted = t.mant >> sh;
                if cfg.alignment_sticky_bit && (t.mant & ((1u128 << sh) - 1)) != 0 {
                    shifted |= 1;
                }
                shifted
            }
        };
        if t.neg { -(mag as i128) } else { mag as i128 }
    };

    let mut total: i128 = 0;
    if let Some(c) = c_term {
        total += align_term(c);
    }
    for &t in terms {
        total += align_term(t);
    }
    if total == 0 {
        Some((false, 0, lsb_exp))
    } else {
        Some((total < 0, total.unsigned_abs(), lsb_exp))
    }
}

fn round_raw_output(
    neg: bool,
    mag: u128,
    lsb_exp: i32,
    out_is_f16: bool,
    cfg: &Sm120BfmaConfig,
) -> u32 {
    if out_is_f16 {
        u32::from(round_raw_to_f16(
            neg,
            mag,
            lsb_exp,
            cfg.final_round,
            cfg.output_subnormals,
        ))
    } else {
        round_raw_to_f32(neg, mag, lsb_exp, cfg.final_round, cfg.output_subnormals)
    }
}

fn reduce_terms_with_addend(
    terms: &mut [FiniteTerm],
    c_f32_bits: u32,
    scale_exp_shift: i32,
    out_is_f16: bool,
    flags: &mut SpecialFlags,
    cfg: &Sm120BfmaConfig,
) -> u32 {
    let c_dec = decode_f32(c_f32_bits, cfg.input_subnormals);
    match c_dec {
        DecodedFloat::Nan => flags.nan = true,
        DecodedFloat::Inf { neg } => flags.note_inf(neg),
        DecodedFloat::Zero { .. } | DecodedFloat::Finite { .. } => {}
    }
    if let Some(special) = flags.resolve_special(out_is_f16, cfg.canonical_nan_bits) {
        return special;
    }

    if terms.is_empty() {
        return match c_dec {
            // Blackwell Tensor Cores always emit `+0.0` when the result is zero.
            DecodedFloat::Zero { .. } => 0,
            DecodedFloat::Finite {
                neg, mant, lsb_exp, ..
            } => round_raw_output(neg, u128::from(mant), lsb_exp, out_is_f16, cfg),
            DecodedFloat::Inf { .. } | DecodedFloat::Nan => flags
                .resolve_special(out_is_f16, cfg.canonical_nan_bits)
                .unwrap_or_else(|| canonical_nan(out_is_f16, cfg.canonical_nan_bits)),
        };
    }

    if scale_exp_shift != 0 {
        for t in terms.iter_mut() {
            t.lsb_exp += scale_exp_shift;
            t.nom_exp += scale_exp_shift;
        }
    }

    let c_term = match c_dec {
        DecodedFloat::Finite {
            neg,
            mant,
            lsb_exp,
            nom_exp,
        } => Some(FiniteTerm {
            neg,
            mant: u128::from(mant),
            lsb_exp,
            nom_exp,
        }),
        DecodedFloat::Zero { .. } | DecodedFloat::Inf { .. } | DecodedFloat::Nan => None,
    };
    let (neg, mag, lsb_exp) = accumulate_bfma_raw(terms, c_term, cfg).unwrap_or((false, 0, 0));
    round_raw_output(neg, mag, lsb_exp, out_is_f16, cfg)
}

/// Evaluates one scalar dot-accumulate element `D[r, n] = A[r, :] · B[n, :] + C[r, n]`
/// under the parameterized `sm_120`/`sm_120a` Tensor Core BFMA model `cfg` using pure integer
/// `Q23 + extra_align_bits` fixed-point arithmetic (zero host FPU).
///
/// Returns IEEE-754 `f32` bits when `out_is_f16 == false`, or IEEE-754 `f16` bits (in the low
/// 16 bits of `u32`) when `out_is_f16 == true`.
#[must_use]
pub fn eval_sm120_mma_dot(
    input: MmaDotInput<'_>,
    c_f32_bits: u32,
    out_is_f16: bool,
    cfg: &Sm120BfmaConfig,
) -> u32 {
    let mut flags = SpecialFlags::new();
    let mut terms: Vec<FiniteTerm> = Vec::new();
    let mut scale_exp_shift = 0i32;

    match input {
        MmaDotInput::Bf16 { a, b } => {
            terms.reserve(16);
            for k in 0..16 {
                let da = decode_bf16(a[k], cfg.input_subnormals);
                let db = decode_bf16(b[k], cfg.input_subnormals);
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::F16 { a, b } => {
            terms.reserve(16);
            for k in 0..16 {
                let da = decode_f16(a[k], cfg.input_subnormals);
                let db = decode_f16(b[k], cfg.input_subnormals);
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::Fp8 {
            a,
            b,
            a_is_e5m2,
            b_is_e5m2,
        } => {
            terms.reserve(32);
            for k in 0..32 {
                let da = if a_is_e5m2 {
                    decode_e5m2(a[k], cfg.input_subnormals)
                } else {
                    decode_e4m3(a[k], cfg.input_subnormals)
                };
                let db = if b_is_e5m2 {
                    decode_e5m2(b[k], cfg.input_subnormals)
                } else {
                    decode_e4m3(b[k], cfg.input_subnormals)
                };
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::MxFp8 { a, b, sfa, sfb } => {
            if sfa == 0xff || sfb == 0xff {
                return canonical_nan(out_is_f16, cfg.canonical_nan_bits);
            }
            scale_exp_shift = (i32::from(sfa) - 127) + (i32::from(sfb) - 127);
            terms.reserve(32);
            for k in 0..32 {
                let da = decode_e4m3(a[k], cfg.input_subnormals);
                let db = decode_e4m3(b[k], cfg.input_subnormals);
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::NvFp4 { a, b, sfa, sfb } => {
            let mut sfa_dec = [DecodedFloat::Nan; 4];
            let mut sfb_dec = [DecodedFloat::Nan; 4];
            for sb in 0..4 {
                sfa_dec[sb] = decode_ue4m3(sfa[sb], cfg.input_subnormals);
                sfb_dec[sb] = decode_ue4m3(sfb[sb], cfg.input_subnormals);
                // Any `ue4m3` NaN (`0x7f` or `0xff`) in any sub-block propagates immediately,
                // even in a dead sub-block with zero data or zero partner scale.
                if matches!(sfa_dec[sb], DecodedFloat::Nan)
                    || matches!(sfb_dec[sb], DecodedFloat::Nan)
                {
                    return canonical_nan(out_is_f16, cfg.canonical_nan_bits);
                }
            }
            // `OMMA.SF.16864` aligns every non-zero `e2m1 * e2m1` product directly at
            // its sub-block scale exponent `exp = esa + esb`, with `mag = |a*b|_q2 * msa * msb`
            // and `lsb_exp = esa + esb - 8` (`total_rshift = (max_exp - exp) - (15 + neab)`).
            terms.reserve(64);
            for k in 0..64 {
                let sb = k / 16;
                let prod_x4 =
                    e2m1_x2(a[k], cfg.input_subnormals) * e2m1_x2(b[k], cfg.input_subnormals);
                if prod_x4 == 0 {
                    continue;
                }
                if let (
                    DecodedFloat::Finite {
                        mant: msa,
                        lsb_exp: lsa,
                        nom_exp: esa,
                        ..
                    },
                    DecodedFloat::Finite {
                        mant: msb,
                        lsb_exp: lsb,
                        nom_exp: esb,
                        ..
                    },
                ) = (sfa_dec[sb], sfb_dec[sb])
                {
                    let mant =
                        u128::from(prod_x4.unsigned_abs()) * u128::from(msa) * u128::from(msb);
                    let lsb_exp = -2 + lsa + lsb;
                    let nom_exp = esa + esb;
                    terms.push(FiniteTerm {
                        neg: prod_x4 < 0,
                        mant,
                        lsb_exp,
                        nom_exp,
                    });
                }
            }
        }
    }

    reduce_terms_with_addend(
        &mut terms,
        c_f32_bits,
        scale_exp_shift,
        out_is_f16,
        &mut flags,
        cfg,
    )
}

fn round_sm90_f32(
    neg: bool,
    mag: u128,
    lsb_exp: i32,
    round_mode: FinalRoundMode,
    output_subnormals: bool,
    out_frac_bits: u32,
) -> u32 {
    if mag == 0 {
        return 0;
    }
    let keep = out_frac_bits.clamp(1, 23);
    let low_shift = 23 - keep;
    let sig_bits = keep + 1;
    let sign_bit = if neg { 0x8000_0000u32 } else { 0u32 };
    let bl = 128 - mag.leading_zeros();
    let msb = lsb_exp + (bl as i32 - 1);
    if msb > 127 {
        return if round_mode == FinalRoundMode::Rz {
            let max_fin = (0x7f7f_ffffu32 >> low_shift) << low_shift;
            sign_bit | max_fin
        } else {
            sign_bit | 0x7f80_0000
        };
    }
    if msb < -126 {
        if !output_subnormals || msb < -150 {
            return 0;
        }
        return round_raw_to_f32(neg, mag, lsb_exp, round_mode, true);
    }
    let mut q: u32;
    if bl <= sig_bits {
        q = (mag << (sig_bits - bl)) as u32;
    } else {
        let sh = bl - sig_bits;
        q = (mag >> sh) as u32;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        if round_mode == FinalRoundMode::Rne && (rem > half || (rem == half && (q & 1) == 1)) {
            q += 1;
        }
    }
    let mut exp_u = msb;
    if q >= (1u32 << sig_bits) {
        q >>= 1;
        exp_u += 1;
        if exp_u > 127 {
            return sign_bit | 0x7f80_0000;
        }
    }
    let frac_mask = (1u32 << keep) - 1;
    sign_bit | (((exp_u + 127) as u32) << 23) | ((q & frac_mask) << low_shift)
}

fn e4m3_to_f16_bits(byte: u8) -> u16 {
    let sign = u16::from(byte & 0x80) << 8;
    let exp = (byte >> 3) & 0x0f;
    let frac = byte & 0x07;
    if exp == 0x0f && frac == 0x07 {
        return 0x7fff;
    }
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        let bit_len = 8 - frac.leading_zeros();
        let unbiased = -9 + (bit_len as i32 - 1);
        let f16_exp = ((unbiased + 15) as u16) << 10;
        let f16_frac = (u16::from(frac) << (10 - (bit_len - 1))) & 0x03ff;
        return sign | f16_exp | f16_frac;
    }
    let f16_exp = (u16::from(exp) + 8) << 10;
    let f16_frac = u16::from(frac) << 7;
    sign | f16_exp | f16_frac
}

fn e5m2_to_f16_bits(byte: u8) -> u16 {
    if (byte & 0x7c) == 0x7c && (byte & 0x03) != 0 {
        0x7fff
    } else {
        u16::from(byte) << 8
    }
}

fn ieee_f32_add_rn_bits(a_bits: u32, b_bits: u32) -> u32 {
    let da = decode_f32(a_bits, true);
    let db = decode_f32(b_bits, true);
    match (da, db) {
        (DecodedFloat::Nan, _) | (_, DecodedFloat::Nan) => 0x7fff_ffff,
        (DecodedFloat::Inf { neg: sa }, DecodedFloat::Inf { neg: sb }) => {
            if sa != sb {
                0x7fff_ffff
            } else if sa {
                0xff80_0000
            } else {
                0x7f80_0000
            }
        }
        (DecodedFloat::Inf { neg }, _) | (_, DecodedFloat::Inf { neg }) => {
            if neg {
                0xff80_0000
            } else {
                0x7f80_0000
            }
        }
        (DecodedFloat::Zero { neg: sa }, DecodedFloat::Zero { neg: sb }) => {
            if sa && sb {
                0x8000_0000
            } else {
                0
            }
        }
        (DecodedFloat::Zero { .. }, DecodedFloat::Finite { .. }) => b_bits,
        (DecodedFloat::Finite { .. }, DecodedFloat::Zero { .. }) => a_bits,
        (
            DecodedFloat::Finite {
                neg: sa,
                mant: ma,
                lsb_exp: la,
                ..
            },
            DecodedFloat::Finite {
                neg: sb,
                mant: mb,
                lsb_exp: lb,
                ..
            },
        ) => {
            let (s_hi, m_hi, l_hi, s_lo, m_lo, l_lo) = if la >= lb {
                (sa, ma, la, sb, mb, lb)
            } else {
                (sb, mb, lb, sa, ma, la)
            };
            let diff = l_hi - l_lo;
            let (v_hi, v_lo, lsb_exp) = if diff <= 60 {
                (u128::from(m_hi) << (diff as u32), u128::from(m_lo), l_lo)
            } else {
                // `26` extra bits below `l_hi` (49 bits below `msb_hi`) preserves exact GRS sticky.
                (u128::from(m_hi) << 26, 1u128, l_hi - 26)
            };
            let signed_hi = if s_hi { -(v_hi as i128) } else { v_hi as i128 };
            let signed_lo = if s_lo { -(v_lo as i128) } else { v_lo as i128 };
            let sum = signed_hi + signed_lo;
            if sum == 0 {
                0
            } else {
                round_raw_to_f32(
                    sum < 0,
                    sum.unsigned_abs(),
                    lsb_exp,
                    FinalRoundMode::Rne,
                    true,
                )
            }
        }
    }
}

/// Evaluates one scalar dot-accumulate element `D[r, n] = A[r, :] · B[n, :] + C[r, n]`
/// under the Hopper (`sm_90`/`sm_90a`) Tensor Core model `cfg` using pure integer
/// fixed-point arithmetic aligned to `cfg.acc_frac_bits` fractional bits (zero host FPU).
#[must_use]
pub fn eval_sm90_mma_dot(
    input: MmaDotInput<'_>,
    c_f32_bits: u32,
    out_is_f16: bool,
    cfg: &Sm90TensorCoreConfig,
) -> u32 {
    let mut flags = SpecialFlags::new();
    let mut terms: Vec<FiniteTerm> = Vec::new();
    match input {
        MmaDotInput::Bf16 { a, b } => {
            terms.reserve(16);
            for k in 0..16 {
                let da = decode_bf16(a[k], cfg.input_subnormals);
                let db = decode_bf16(b[k], cfg.input_subnormals);
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::F16 { a, b } => {
            terms.reserve(16);
            for k in 0..16 {
                let da = decode_f16(a[k], cfg.input_subnormals);
                let db = decode_f16(b[k], cfg.input_subnormals);
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::Fp8 {
            a,
            b,
            a_is_e5m2,
            b_is_e5m2,
        } => {
            terms.reserve(32);
            for k in 0..32 {
                let da = if a_is_e5m2 {
                    decode_e5m2(a[k], cfg.input_subnormals)
                } else {
                    decode_e4m3(a[k], cfg.input_subnormals)
                };
                let db = if b_is_e5m2 {
                    decode_e5m2(b[k], cfg.input_subnormals)
                } else {
                    decode_e4m3(b[k], cfg.input_subnormals)
                };
                push_product(da, db, cfg.unnormalized_products, &mut flags, &mut terms);
            }
        }
        MmaDotInput::MxFp8 { .. } | MmaDotInput::NvFp4 { .. } => {
            return canonical_nan(out_is_f16, cfg.canonical_nan_bits);
        }
    }

    let c_dec = decode_f32(c_f32_bits, cfg.input_c_subnormals);
    match c_dec {
        DecodedFloat::Nan => flags.nan = true,
        DecodedFloat::Inf { neg } => flags.note_inf(neg),
        DecodedFloat::Zero { .. } | DecodedFloat::Finite { .. } => {}
    }
    if let Some(special) = flags.resolve_special(out_is_f16, cfg.canonical_nan_bits) {
        return special;
    }

    if terms.is_empty() {
        return match c_dec {
            DecodedFloat::Zero { .. } => 0,
            DecodedFloat::Finite {
                neg, mant, lsb_exp, ..
            } => {
                if out_is_f16 {
                    u32::from(round_raw_to_f16(
                        neg,
                        u128::from(mant),
                        lsb_exp,
                        cfg.final_round,
                        cfg.output_subnormals,
                    ))
                } else {
                    round_sm90_f32(
                        neg,
                        u128::from(mant),
                        lsb_exp,
                        cfg.final_round,
                        cfg.output_subnormals,
                        cfg.out_frac_bits,
                    )
                }
            }
            DecodedFloat::Inf { .. } | DecodedFloat::Nan => flags
                .resolve_special(out_is_f16, cfg.canonical_nan_bits)
                .unwrap_or_else(|| canonical_nan(out_is_f16, cfg.canonical_nan_bits)),
        };
    }

    let c_term = match c_dec {
        DecodedFloat::Finite {
            neg,
            mant,
            lsb_exp,
            nom_exp,
        } => Some(FiniteTerm {
            neg,
            mant: u128::from(mant),
            lsb_exp,
            nom_exp,
        }),
        DecodedFloat::Zero { .. } | DecodedFloat::Inf { .. } | DecodedFloat::Nan => None,
    };

    let mut e_max: Option<i32> = None;
    for t in &terms {
        e_max = Some(e_max.map_or(t.nom_exp, |cur| cur.max(t.nom_exp)));
    }
    if let Some(c) = c_term {
        e_max = Some(e_max.map_or(c.nom_exp, |cur| cur.max(c.nom_exp)));
    }
    let Some(e_max) = e_max.map(|e| e.max(cfg.min_exp_limit)) else {
        return 0;
    };
    let lsb_exp = e_max - (cfg.acc_frac_bits as i32);
    let align_term = |t: FiniteTerm| -> i128 {
        let diff = t.lsb_exp - lsb_exp;
        let mag = if diff >= 0 {
            let sh = diff as u32;
            if sh >= 126 {
                1u128 << 125
            } else {
                t.mant << sh
            }
        } else {
            let sh = (-diff) as u32;
            if sh >= 128 {
                u128::from(cfg.alignment_sticky_bit && t.mant != 0)
            } else {
                let mut shifted = t.mant >> sh;
                if cfg.alignment_sticky_bit && (t.mant & ((1u128 << sh) - 1)) != 0 {
                    shifted |= 1;
                }
                shifted
            }
        };
        if t.neg { -(mag as i128) } else { mag as i128 }
    };

    let mut total: i128 = 0;
    if let Some(c) = c_term {
        total += align_term(c);
    }
    for &t in &terms {
        total += align_term(t);
    }
    let (neg, mag) = if total == 0 {
        (false, 0u128)
    } else {
        (total < 0, total.unsigned_abs())
    };
    if out_is_f16 {
        u32::from(round_raw_to_f16(
            neg,
            mag,
            lsb_exp,
            cfg.final_round,
            cfg.output_subnormals,
        ))
    } else {
        round_sm90_f32(
            neg,
            mag,
            lsb_exp,
            cfg.final_round,
            cfg.output_subnormals,
            cfg.out_frac_bits,
        )
    }
}

/// Evaluates Hopper (`sm_90`/`sm_90a`) warp-level FP8 `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}`
/// matching the exact `ptxas -arch=sm_90a` SASS lowering: `F2FP.F16.{E4M3,E5M2}.UNPACK_B` +
/// two chained `HMMA.16816.F32` (even `k%4 < 2` with `C=0`, odd `k%4 >= 2` with `C=r4`) + `FADD.RN`.
#[must_use]
pub fn eval_sm90_fp8_warp_mma_dot(
    a: &[u8; 32],
    b: &[u8; 32],
    a_is_e5m2: bool,
    b_is_e5m2: bool,
    c_f32_bits: u32,
    out_is_f16: bool,
) -> u32 {
    let mut even_a = [0u16; 16];
    let mut even_b = [0u16; 16];
    let mut odd_a = [0u16; 16];
    let mut odd_b = [0u16; 16];
    let cvt_a = |x: u8| {
        if a_is_e5m2 {
            e5m2_to_f16_bits(x)
        } else {
            e4m3_to_f16_bits(x)
        }
    };
    let cvt_b = |x: u8| {
        if b_is_e5m2 {
            e5m2_to_f16_bits(x)
        } else {
            e4m3_to_f16_bits(x)
        }
    };
    for g in 0..8 {
        even_a[2 * g] = cvt_a(a[4 * g]);
        even_a[2 * g + 1] = cvt_a(a[4 * g + 1]);
        even_b[2 * g] = cvt_b(b[4 * g]);
        even_b[2 * g + 1] = cvt_b(b[4 * g + 1]);
        odd_a[2 * g] = cvt_a(a[4 * g + 2]);
        odd_a[2 * g + 1] = cvt_a(a[4 * g + 3]);
        odd_b[2 * g] = cvt_b(b[4 * g + 2]);
        odd_b[2 * g + 1] = cvt_b(b[4 * g + 3]);
    }
    let hmma_cfg =
        Sm90TensorCoreConfig::for_mma_kind(verikernel_core::ir::MmaKind::M16N8K16F16, false);
    let r4 = eval_sm90_mma_dot(
        MmaDotInput::F16 {
            a: &even_a,
            b: &even_b,
        },
        0,
        false,
        &hmma_cfg,
    );
    let r8 = eval_sm90_mma_dot(
        MmaDotInput::F16 {
            a: &odd_a,
            b: &odd_b,
        },
        r4,
        false,
        &hmma_cfg,
    );
    let sum_f32 = ieee_f32_add_rn_bits(r8, c_f32_bits);
    if out_is_f16 {
        match decode_f32(sum_f32, true) {
            DecodedFloat::Nan => 0x7fff,
            DecodedFloat::Inf { neg } => {
                if neg {
                    0xfc00
                } else {
                    0x7c00
                }
            }
            DecodedFloat::Zero { .. } => 0,
            DecodedFloat::Finite {
                neg, mant, lsb_exp, ..
            } => u32::from(round_raw_to_f16(
                neg,
                u128::from(mant),
                lsb_exp,
                FinalRoundMode::Rne,
                true,
            )),
        }
    } else {
        sum_f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw_numerics::{BlockScaleStaging, f32_to_bf16_rn, f32_to_f16_rn};
    use verikernel_core::ir::MmaKind;

    #[test]
    fn bf16_neab_boundary_keeps_2_neg25_and_drops_2_neg26() {
        let cfg = Sm120BfmaConfig::for_mma_kind(MmaKind::M16N8K16Bf16, false);
        let one_bf16 = f32_to_bf16_rn(1.0);
        let p25_bf16 = f32_to_bf16_rn(2.0_f32.powi(-25));
        let p26_bf16 = f32_to_bf16_rn(2.0_f32.powi(-26));

        // `1.0 + 4 * 2^-25`: each `2^-25` sits at the lowest aligned bit (`e_max - 25`),
        // survives alignment, sums to `4 * 2^-25 = 2^-23`, and advances `1.0` by 1 ULP!
        let mut a = [0u16; 16];
        let mut b = [0u16; 16];
        for k in 0..4 {
            a[k] = p25_bf16;
            b[k] = one_bf16;
        }
        let res_25 = eval_sm120_mma_dot(
            MmaDotInput::Bf16 { a: &a, b: &b },
            1.0_f32.to_bits(),
            false,
            &cfg,
        );
        assert_eq!(res_25, 0x3f80_0001);

        // `1.0 + 8 * 2^-26`: each `2^-26` falls strictly below `e_max - 25` (`neab = 2`, no sticky),
        // truncates to 0 during alignment, and leaves `1.0` unchanged!
        let mut a26 = [0u16; 16];
        let mut b26 = [0u16; 16];
        for k in 0..8 {
            a26[k] = p26_bf16;
            b26[k] = one_bf16;
        }
        let res_26 = eval_sm120_mma_dot(
            MmaDotInput::Bf16 { a: &a26, b: &b26 },
            1.0_f32.to_bits(),
            false,
            &cfg,
        );
        assert_eq!(res_26, 0x3f80_0000);
    }

    #[test]
    fn mxfp8_extreme_ue8m0_scales_zero_dot_and_subnormal_output() {
        let cfg = Sm120BfmaConfig::for_mma_kind(MmaKind::M16N8K32MxFp8, false);

        // Extreme high scales `sfa = 200 (2^73)`, `sfb = 200 (2^73)` => `sfa * sfb = 2^146` overflows f32,
        // yet with `A = B = 0` and `C = 1.0`, shared exponent bias produces exact `0.0 + 1.0 = 1.0` (NOT NaN!).
        let zeros = [0u8; 32];
        let res_zero = eval_sm120_mma_dot(
            MmaDotInput::MxFp8 {
                a: &zeros,
                b: &zeros,
                sfa: 200,
                sfb: 200,
            },
            1.0_f32.to_bits(),
            false,
            &cfg,
        );
        assert_eq!(res_zero, 1.0_f32.to_bits());

        // Extreme low scales `sfa = 0 (2^-127)`, `sfb = 100 (2^-27)` => `scale_exp = -154`,
        // which would underflow to `0.0` in naive f32 `sa * sb`. With `A[k] = B[k] = 4.0` (`0x48` in e4m3),
        // `dot = 32 * 16 = 512 = 2^9`, so exact scaled result is `2^(9 - 154) = 2^-145` (f32 subnormal `0x0000_0010`)!
        let fours = [0x48u8; 32];
        let res_sub = eval_sm120_mma_dot(
            MmaDotInput::MxFp8 {
                a: &fours,
                b: &fours,
                sfa: 0,
                sfb: 100,
            },
            0.0_f32.to_bits(),
            false,
            &cfg,
        );
        assert_eq!(res_sub, 0x0000_0010);
    }

    #[test]
    fn nvfp4_35bit_alignment_and_intra_subblock_cancellation() {
        let cfg_hw = Sm120BfmaConfig::for_mma_kind(MmaKind::M16N8K64NvFp4, false);
        assert_eq!(cfg_hw.extra_align_bits, 12);
        assert_eq!(
            cfg_hw.scale_staging,
            BlockScaleStaging::PerElementScaleUe4m3
        );

        // Sub-block 0 has `sfa = 256 (0x78, esa=8)`, `sfb = 256 (0x78, esb=8)` -> `esa+esb = +16`,
        // with exact intra-subblock cancellation `+1.0*1.0 + (-1.0)*1.0 = 0`.
        // Sub-block 1 has tiny scale `sfa = 2^-9 (0x01, esa=-6)`, `sfb = 2^-9 (0x01, esb=-6)` ->
        // `product = 0.5 * 0.5 * 2^-18 = 2^-20`, which is `36` bits below `e_max = +16` (`> 35`!).
        // On real `OMMA.SF.16864` (`PerElementScaleUe4m3`, 35 fractional bits), `2^-20` is truncated
        // to `0.0` at shift 36, while `1.0 * 1.0 * 2^-18 = 2^-18` (`34 <= 35` bits below `+16`) survives!
        let mut a = [0u8; 64];
        let mut b = [0u8; 64];
        a[0] = 0x2; // +1.0
        b[0] = 0x2; // +1.0
        a[1] = 0xa; // -1.0
        b[1] = 0x2; // +1.0
        a[16] = 0x1; // 0.5 -> prod 0.25 * 2^-18 = 2^-20 (shift 36 > 35 -> dropped!)
        b[16] = 0x1; // 0.5

        let sfa = [0x78, 0x01, 0x38, 0x38]; // sb0 = 256 (esa=8), sb1 = 2^-9 (esa=-6)
        let sfb = [0x78, 0x01, 0x38, 0x38];
        let res_drop = eval_sm120_mma_dot(
            MmaDotInput::NvFp4 {
                a: &a,
                b: &b,
                sfa,
                sfb,
            },
            0.0_f32.to_bits(),
            false,
            &cfg_hw,
        );
        assert_eq!(res_drop, 0x0000_0000);

        // Increase sb1 product to `1.0 * 1.0 * 2^-18 = 2^-18` (shift 34 <= 35 -> survives!).
        a[16] = 0x2;
        b[16] = 0x2;
        let res_keep = eval_sm120_mma_dot(
            MmaDotInput::NvFp4 {
                a: &a,
                b: &b,
                sfa,
                sfb,
            },
            0.0_f32.to_bits(),
            false,
            &cfg_hw,
        );
        assert_eq!(res_keep, 2.0_f32.powi(-18).to_bits());

        // Verify dead-subblock `ue4m3` NaN (`0xff` high bit) still propagates canonical `0x7fff_ffff`.
        let sfa_nan = [0x38, 0x38, 0xff, 0x38];
        let res_nan = eval_sm120_mma_dot(
            MmaDotInput::NvFp4 {
                a: &[0u8; 64],
                b: &[0u8; 64],
                sfa: sfa_nan,
                sfb: [0x38; 4],
            },
            1.0_f32.to_bits(),
            false,
            &cfg_hw,
        );
        assert_eq!(res_nan, 0x7fff_ffff);
    }

    #[test]
    fn f16_output_uses_rne_rounding() {
        let cfg = Sm120BfmaConfig::for_mma_kind(MmaKind::M16N8K16F16, true);
        let mut a = [0u16; 16];
        let mut b = [0u16; 16];
        // `1.0 + 3 * 2^-12 = 1.0 + 0.75 * ulp_f16(1.0)` rounds UP to `1.0 + 2^-10` (`0x3c01`) under RNE!
        a[0] = f32_to_f16_rn(2.0_f32.powi(-12));
        b[0] = f32_to_f16_rn(3.0);
        let out = eval_sm120_mma_dot(
            MmaDotInput::F16 { a: &a, b: &b },
            1.0_f32.to_bits(),
            true,
            &cfg,
        );
        assert_eq!(out, 0x3c01);
    }
}
