//! Concrete witness encoding and valid input-domain construction.
use super::super::compose::*;
use super::super::lemmas::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::indices::*;
use super::lemmas::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::root::*;
use crate::model_proofs::number as number_proofs;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};
// ============================================================================
// Verified IEEE Float / Integer Exact Bit Encoding
// ============================================================================

pub(super) proof fn lemma_two_mul_pow2(e: int, k: nat)
    ensures
        two(e - k as int) * (pow2(k) as real) == two(e),
{
    lemma_pow2_pos(k);
    if e >= k as int {
        let d = (e - k as int) as nat;
        lemma_pow2_adds(d, k);
        assert(d + k == e as nat);
        assert((pow2(d) as real) * (pow2(k) as real) == pow2(d + k) as real) by (nonlinear_arith)
            requires
                pow2(d + k) == pow2(d) * pow2(k),
        ;
    } else if e >= 0 {
        let d = (k as int - e) as nat;
        lemma_pow2_adds(e as nat, d);
        lemma_pow2_pos(d);
        assert((e as nat) + d == k);
        assert((1real / (pow2(d) as real)) * (pow2(k) as real) == pow2(e as nat) as real)
            by (nonlinear_arith)
            requires
                pow2(d) > 0,
                pow2(k) == pow2(e as nat) * pow2(d),
        ;
    } else {
        let ne = (-e) as nat;
        lemma_pow2_adds(ne, k);
        lemma_pow2_pos(ne);
        lemma_pow2_pos(ne + k);
        assert((-(e - k as int)) as nat == ne + k);
        assert((1real / (pow2(ne + k) as real)) * (pow2(k) as real) == 1real / (pow2(ne) as real))
            by (nonlinear_arith)
            requires
                pow2(ne) > 0,
                pow2(k) > 0,
                pow2(ne + k) == pow2(ne) * pow2(k),
        ;
    }
}

pub(super) proof fn lemma_real_dy_mul_two(m: i128, e: i64)
    ensures
        real_dy(CoreDy { m, e }) == (m as real) * two(e as int),
{
    let d = CoreDy { m, e };
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    if e >= 0 {
        lemma_pow2_pos(e as nat);
        assert(((m as int) * (pow2(e as nat) as int)) as real / 1real == (m as real) * (pow2(
            e as nat,
        ) as real)) by (nonlinear_arith);
    } else {
        lemma_pow2_pos((-e) as nat);
        assert((m as real) / (pow2((-e) as nat) as real) == (m as real) * (1real / (pow2(
            (-e) as nat,
        ) as real))) by (nonlinear_arith)
            requires
                pow2((-e) as nat) > 0,
        ;
    }
}

fn encode_zero(dtype: Storage) -> (out: Option<(u64, CoreDy)>)
    ensures
        out is Some ==> {
            let (bits, val) = out->Some_0;
            &&& dtype.finite(bits as int)
            &&& dtype.decode(bits as int) == real_dy(val)
            &&& val == (CoreDy { m: 0, e: 0 })
        },
{
    match dtype {
        Storage::F32
        | Storage::Bf16
        | Storage::F16
        | Storage::U8
        | Storage::U16
        | Storage::U32
        | Storage::I32
        | Storage::U64 => {
            let val = core_dy_zero();
            proof {
                lemma2_to64();
                lemma_real_dy_mul_two(0, 0);
                if matches!(dtype, Storage::F32 | Storage::Bf16 | Storage::F16) {
                    let unit = pow2(dtype.fraction_bits()) as int;
                    lemma_pow2_pos(dtype.fraction_bits());
                    assert(0int % dtype.sign_bit() == 0);
                    assert(0int / unit == 0);
                    assert(0int % unit == 0);
                    assert((0real / (unit as real)) * two(1 - (dtype.sign_bit() / (2 * unit) - 1))
                        == 0real) by (nonlinear_arith)
                        requires
                            unit > 0,
                    ;
                }
            }
            Some((0u64, val))
        },
        _ => None,
    }
}

pub(super) fn encode_int_val(dtype: Storage, v: i64) -> (out: Option<(u64, CoreDy)>)
    ensures
        out is Some ==> {
            let (bits, val) = out->Some_0;
            &&& dtype.finite(bits as int)
            &&& dtype.decode(bits as int) == real_dy(val)
            &&& real_dy(val) == v as real
        },
{
    let val = core_dy_from_int(v);
    match dtype {
        Storage::U8 if v >= 0 && v <= u8::MAX as i64 => {
            proof {
                lemma2_to64();
                lemma_real_dy_mul_two(v as i128, 0);
                assert(val == (CoreDy { m: v as i128, e: 0 }));
                assert(two(0) == 1real);
            }
            Some((v as u64, val))
        },
        Storage::U16 if v >= 0 && v <= u16::MAX as i64 => {
            proof {
                lemma2_to64();
                lemma_real_dy_mul_two(v as i128, 0);
                assert(val == (CoreDy { m: v as i128, e: 0 }));
                assert(two(0) == 1real);
            }
            Some((v as u64, val))
        },
        Storage::U32 if v >= 0 && v <= u32::MAX as i64 => {
            proof {
                lemma2_to64();
                lemma2_to64_rest();
                lemma_real_dy_mul_two(v as i128, 0);
                assert(val == (CoreDy { m: v as i128, e: 0 }));
                assert(two(0) == 1real);
            }
            Some((v as u64, val))
        },
        Storage::U64 if v >= 0 => {
            proof {
                lemma2_to64();
                lemma2_to64_rest();
                lemma_real_dy_mul_two(v as i128, 0);
                assert(val == (CoreDy { m: v as i128, e: 0 }));
                assert(two(0) == 1real);
            }
            Some((v as u64, val))
        },
        Storage::I32 if v >= i32::MIN as i64 && v <= i32::MAX as i64 => {
            let bits: u64 = if v >= 0 {
                v as u64
            } else {
                (v as i128 + 4294967296i128) as u64
            };
            proof {
                lemma2_to64();
                lemma2_to64_rest();
                lemma_real_dy_mul_two(v as i128, 0);
                assert(val == (CoreDy { m: v as i128, e: 0 }));
                assert(two(0) == 1real);
            }
            Some((bits, val))
        },
        _ => None,
    }
}

fn encode_normal_float(dtype: Storage, neg: bool, exp_field: u32, mant: u32) -> (out: Option<
    (u64, CoreDy),
>)
    ensures
        out is Some ==> {
            let (bits, val) = out->Some_0;
            &&& dtype.finite(bits as int)
            &&& dtype.decode(bits as int) == real_dy(val)
        },
{
    let (sign_bit, unit, max_exp, bias, fb): (u64, u64, u32, i64, i64) = match dtype {
        Storage::F32 => (2147483648u64, 8388608u64, 254u32, 127i64, 23i64),
        Storage::Bf16 => (32768u64, 128u64, 254u32, 127i64, 7i64),
        Storage::F16 => (32768u64, 1024u64, 30u32, 15i64, 10i64),
        _ => return None,
    };
    if exp_field == 0 || exp_field > max_exp || (mant as u64) >= unit {
        return None;
    }
    let mag: u64 = (exp_field as u64) * unit + (mant as u64);
    let bits: u64 = if neg {
        sign_bit + mag
    } else {
        mag
    };
    let abs_m: i128 = (unit + (mant as u64)) as i128;
    let m: i128 = if neg {
        -abs_m
    } else {
        abs_m
    };
    let e: i64 = (exp_field as i64) - bias - fb;
    let val = CoreDy { m, e };
    proof {
        lemma2_to64();
        assert(dtype.sign_bit() == sign_bit as int);
        assert(pow2(dtype.fraction_bits()) as int == unit as int);
        assert(dtype.fraction_bits() == fb as nat);
        match dtype {
            Storage::F32 => assert(2147483648int / (2 * 8388608int) - 1 == 127int),
            Storage::Bf16 => assert(32768int / (2 * 128int) - 1 == 127int),
            Storage::F16 => assert(32768int / (2 * 1024int) - 1 == 15int),
            _ => {},
        }
        assert(dtype.sign_bit() / (2 * (unit as int)) - 1 == bias as int);
        assert(0 <= mag < sign_bit);
        if neg {
            lemma_fundamental_div_mod_converse(bits as int, sign_bit as int, 1, mag as int);
        } else {
            lemma_small_mod(mag as nat, sign_bit as nat);
        }
        assert((bits as int) % dtype.sign_bit() == mag as int);
        lemma_fundamental_div_mod_converse(mag as int, unit as int, exp_field as int, mant as int);
        assert((mag as int) / (unit as int) == exp_field as int);
        assert((mag as int) % (unit as int) == mant as int);
        assert(dtype.finite(bits as int));
        lemma_two_mul_pow2((exp_field as int) - (bias as int), fb as nat);
        lemma_real_dy_mul_two(m, e);
        let sig = (mant as real) / (unit as real);
        let t_big = two((exp_field as int) - (bias as int));
        let t_small = two(e as int);
        assert((1real + sig) * t_big == (abs_m as real) * t_small) by (nonlinear_arith)
            requires
                unit > 0,
                sig == (mant as real) / (unit as real),
                abs_m as real == (unit as real) + (mant as real),
                t_small * (unit as real) == t_big,
        ;
        if neg {
            assert(-((abs_m as real) * t_small) == (m as real) * t_small) by (nonlinear_arith)
                requires
                    m as real == -(abs_m as real),
            ;
        }
    }
    Some((bits, val))
}

fn check_val_fits(
    dtype: Storage,
    positive_req: bool,
    range: Option<CoreValueRange>,
    cand: (u64, CoreDy),
) -> (ok: bool)
    requires
        dtype.finite(cand.0 as int),
        dtype.decode(cand.0 as int) == real_dy(cand.1),
    ensures
        ok ==> {
            &&& input_bits_value_ok(dtype, cand.0 as int, range)
            &&& (!positive_req || dtype.decode(cand.0 as int) > 0real)
        },
{
    let (_, val) = cand;
    if positive_req {
        let z = core_dy_zero();
        if !dy_lt(z, val) {
            return false;
        }
        proof {
            lemma_dy_lt_real(z, val);
            lemma_real_dy_mul_two(0, 0);
        }
    }
    if let Some(r) = range {
        if !dy_le(r.lo, val) || !dy_le(val, r.hi) {
            return false;
        }
        proof {
            lemma_dy_le_real(r.lo, val);
            lemma_dy_le_real(val, r.hi);
        }
    }
    true
}

/// Try to encode an arbitrary `CoreDy` target near/at `target` into `dtype`, returning a
/// verified finite encoding `(bits, val)` if it fits within `(positive_req, range)`.
fn try_encode_near_dy(
    dtype: Storage,
    positive_req: bool,
    range: Option<CoreValueRange>,
    target: CoreDy,
) -> (out: Option<(u64, CoreDy)>)
    ensures
        out is Some ==> {
            let (bits, val) = out->Some_0;
            &&& dtype.finite(bits as int)
            &&& dtype.decode(bits as int) == real_dy(val)
            &&& input_bits_value_ok(dtype, bits as int, range)
            &&& (!positive_req || dtype.decode(bits as int) > 0real)
        },
{
    if target.m == 0 {
        if let Some(c) = encode_zero(dtype) {
            if check_val_fits(dtype, positive_req, range, c) {
                return Some(c);
            }
        }
        return None;
    }
    let (max_exp, bias, fb): (u32, i64, u32) = match dtype {
        Storage::F32 => (254u32, 127i64, 23u32),
        Storage::Bf16 => (254u32, 127i64, 7u32),
        Storage::F16 => (30u32, 15i64, 10u32),
        _ => return None,
    };
    let neg = target.m < 0;
    let abs_m: u128 = if target.m == i128::MIN {
        return None;
    } else if neg {
        (-target.m) as u128
    } else {
        target.m as u128
    };
    // Find msb position of `abs_m` (`2^msb <= abs_m < 2^(msb + 1)`).
    let mut msb: u32 = 0;
    let mut tmp: u128 = abs_m;
    while tmp > 1
        invariant
            tmp >= 1,
            msb <= 127,
        decreases tmp,
    {
        tmp = tmp / 2;
        if msb < 127 {
            msb += 1;
        }
    }
    // Extract top `fb + 1` bits as `(1 << fb) + mant`.
    let mut sig: u128 = abs_m;
    if msb > fb {
        let mut sh: u32 = msb - fb;
        while sh > 0
            invariant
                sh <= 127,
            decreases sh,
        {
            sig = sig / 2;
            sh -= 1;
        }
    } else {
        let mut sh: u32 = fb - msb;
        while sh > 0
            invariant
                sh <= 23,
            decreases sh,
        {
            if sig <= (u128::MAX / 2) {
                sig = sig * 2;
            }
            sh -= 1;
        }
    }
    let unit_u128: u128 = match dtype {
        Storage::F32 => 8388608u128,
        Storage::Bf16 => 128u128,
        Storage::F16 => 1024u128,
        _ => 1u128,
    };
    if sig < unit_u128 || sig >= 2 * unit_u128 {
        return None;
    }
    let mant: u32 = (sig - unit_u128) as u32;
    let unbiased_i128: i128 = (target.e as i128) + (msb as i128);
    let exp_i128: i128 = unbiased_i128 + (bias as i128);
    if exp_i128 < 1 || exp_i128 > max_exp as i128 {
        return None;
    }
    let exp_f: u32 = exp_i128 as u32;
    // Try both truncated mantissa and rounded-up mantissa (+1 ulp).
    if let Some(c) = encode_normal_float(dtype, neg, exp_f, mant) {
        if check_val_fits(dtype, positive_req, range, c) {
            return Some(c);
        }
    }
    if (mant as u128) + 1 < unit_u128 {
        if let Some(c) = encode_normal_float(dtype, neg, exp_f, mant + 1) {
            if check_val_fits(dtype, positive_req, range, c) {
                return Some(c);
            }
        }
    } else if exp_f < max_exp {
        if let Some(c) = encode_normal_float(dtype, neg, exp_f + 1, 0) {
            if check_val_fits(dtype, positive_req, range, c) {
                return Some(c);
            }
        }
    }
    None
}

/// Collect up to 4 verified distinct finite `(bits, CoreDy)` values inside `(positive_req, range)`.
pub(super) fn pick_values_in_range(
    dtype: Storage,
    positive_req: bool,
    range: Option<CoreValueRange>,
) -> (vals: Vec<(u64, CoreDy)>)
    ensures
        forall|i: int|
            0 <= i < vals@.len() ==> {
                let (bits, val) = #[trigger] vals@[i];
                &&& dtype.finite(bits as int)
                &&& dtype.decode(bits as int) == real_dy(val)
                &&& input_bits_value_ok(dtype, bits as int, range)
                &&& (!positive_req || dtype.decode(bits as int) > 0real)
            },
{
    let mut vals: Vec<(u64, CoreDy)> = Vec::new();
    // Helper closure-free push avoiding duplicates.
    if matches!(dtype, Storage::F32 | Storage::Bf16 | Storage::F16) {
        let bias: i32 = match dtype {
            Storage::F16 => 15,
            _ => 127,
        };
        // Candidate `(neg, unbiased_exp)` pairs covering `[2^-14 .. 2^2]` and negatives.
        // Prefer `1.0`, `2.0`, `0.5`, `-1.0`, `0.25`, `4.0`, `0.0`, and small positive powers for eps.
        let mut step: usize = 0;
        while step < 16 && vals.len() < 4
            invariant
                step <= 16,
                bias == 15 || bias == 127,
                forall|i: int|
                    0 <= i < vals@.len() ==> {
                        let (bits, val) = #[trigger] vals@[i];
                        &&& dtype.finite(bits as int)
                        &&& dtype.decode(bits as int) == real_dy(val)
                        &&& input_bits_value_ok(dtype, bits as int, range)
                        &&& (!positive_req || dtype.decode(bits as int) > 0real)
                    },
            decreases 16 - step,
        {
            let cand: Option<(u64, CoreDy)> = match step {
                0 => encode_normal_float(dtype, false, bias as u32, 0),  // 1.0
                1 => encode_normal_float(dtype, false, (bias - 1) as u32, 0),  // 0.5
                2 => encode_normal_float(dtype, true, bias as u32, 0),  // -1.0
                3 => encode_normal_float(dtype, false, (bias + 1) as u32, 0),  // 2.0
                4 => encode_normal_float(dtype, false, (bias - 2) as u32, 0),  // 0.25
                5 => encode_normal_float(dtype, false, (bias + 2) as u32, 0),  // 4.0
                6 => encode_zero(dtype),  // 0.0
                7 => encode_normal_float(dtype, true, (bias - 1) as u32, 0),  // -0.5
                8 => encode_normal_float(dtype, false, (bias - 4) as u32, 0),  // 2^-4
                9 => encode_normal_float(dtype, false, (bias - 8) as u32, 0),  // 2^-8
                10 => encode_normal_float(dtype, false, (bias - 10) as u32, 0),  // 2^-10
                11 => encode_normal_float(dtype, false, (bias - 12) as u32, 0),  // 2^-12
                12 => encode_normal_float(dtype, false, (bias - 14) as u32, 0),  // 2^-14
                13 => if bias >= 20 {
                    encode_normal_float(dtype, false, (bias - 16) as u32, 0)
                } else {
                    None
                },
                14 => if let Some(r) = range {
                    try_encode_near_dy(dtype, positive_req, range, r.lo)
                } else {
                    None
                },
                _ => if let Some(r) = range {
                    try_encode_near_dy(dtype, positive_req, range, r.hi)
                } else {
                    None
                },
            };
            if let Some(c) = cand {
                if check_val_fits(dtype, positive_req, range, c) {
                    let mut dup = false;
                    let mut k = 0;
                    while k < vals.len()
                        invariant
                            k <= vals.len(),
                        decreases vals.len() - k,
                    {
                        if dy_cmp(vals[k].1, c.1) == 0 {
                            dup = true;
                        }
                        k += 1;
                    }
                    if !dup {
                        vals.push(c);
                    }
                }
            }
            step += 1;
        }
    } else if is_integer_storage(dtype) {
        let mut step: usize = 0;
        while step < 4 && vals.len() < 3
            invariant
                step <= 4,
                forall|i: int|
                    0 <= i < vals@.len() ==> {
                        let (bits, val) = #[trigger] vals@[i];
                        &&& dtype.finite(bits as int)
                        &&& dtype.decode(bits as int) == real_dy(val)
                        &&& input_bits_value_ok(dtype, bits as int, range)
                        &&& (!positive_req || dtype.decode(bits as int) > 0real)
                    },
            decreases 4 - step,
        {
            let iv: i64 = match step {
                0 => 1,
                1 => 2,
                2 => 0,
                _ => -1,
            };
            if let Some(c) = encode_int_val(dtype, iv) {
                if check_val_fits(dtype, positive_req, range, c) {
                    vals.push(c);
                }
            }
            step += 1;
        }
    }
    vals
}

// ============================================================================
// Witness Validation (`check_witness_valid` -> `input_valid(ref_spec, &inp)`)
// ============================================================================
pub(crate) open spec fn witness_dims_fn(dims: Seq<u64>) -> spec_fn(u32) -> int {
    |d: u32|
        if (d as int) < dims.len() {
            dims[d as int] as int
        } else {
            0int
        }
}

impl WitnessInput {
    pub(crate) open spec fn to_input_state(&self, ref_spec: &OpSpec) -> InputState {
        let dims_fn = witness_dims_fn(self.dims@);
        InputState {
            dims: dims_fn,
            scalar_bits: |s: u32|
                if (s as int) < self.scalars@.len() {
                    self.scalars@[s as int].0 as int
                } else {
                    0int
                },
            tensors: |b: u32|
                if (b as int) < ref_spec.domain.buffers@.len() && (b as int) < self.buffers@.len() {
                    let sh = shape(ref_spec.domain.buffers@[b as int].shape@, dims_fn);
                    bit_tensor(
                        sh,
                        true,
                        |p: Shape|
                            match self.buffers@[b as int] {
                                BufPattern::Const { bits, .. } => index_bits(
                                    &ref_spec.domain.buffers@[b as int],
                                    sh,
                                    bits as int,
                                    p,
                                ),
                                BufPattern::AxisTwo { axis, bits0, bits1, .. } => if (axis as int)
                                    < p.len() && p[axis as int] == 0 {
                                    bits0 as int
                                } else {
                                    bits1 as int
                                },
                            },
                    )
                } else {
                    bit_tensor(Seq::empty(), false, |_: Shape| -1int)
                },
        }
    }

    pub(crate) open spec fn wf(&self, ref_spec: &OpSpec) -> bool {
        &&& self.dims@.len() == ref_spec.domain.dims@.len()
        &&& self.scalars@.len() == ref_spec.domain.scalars@.len()
        &&& self.buffers@.len() == ref_spec.domain.buffers@.len()
        &&& input_valid(ref_spec, &self.to_input_state(ref_spec))
        &&& forall|si: int|
            0 <= si < self.scalars@.len() ==> {
                let (bits, val) = #[trigger] self.scalars@[si];
                ref_spec.domain.scalars@[si].dtype.finite(bits as int)
                    && ref_spec.domain.scalars@[si].dtype.decode(bits as int) == real_dy(val)
            }
        &&& forall|bi: int|
            0 <= bi < self.buffers@.len() ==> match #[trigger] self.buffers@[bi] {
                BufPattern::Const { bits, val } => ref_spec.domain.buffers@[bi].dtype.finite(
                    bits as int,
                ) && ref_spec.domain.buffers@[bi].dtype.decode(bits as int) == real_dy(val),
                BufPattern::AxisTwo { bits0, val0, bits1, val1, .. } => {
                    &&& ref_spec.domain.buffers@[bi].dtype.finite(bits0 as int)
                    &&& ref_spec.domain.buffers@[bi].dtype.decode(bits0 as int) == real_dy(val0)
                    &&& ref_spec.domain.buffers@[bi].dtype.finite(bits1 as int)
                    &&& ref_spec.domain.buffers@[bi].dtype.decode(bits1 as int) == real_dy(val1)
                },
            }
    }
}

pub(super) fn eval_extent_concrete(dims: &Vec<u64>, e: &Extent) -> (res: Option<u64>)
    ensures
        res is Some ==> {
            let v = res->Some_0;
            v > 0 && extent(*e, witness_dims_fn(dims@)) == v as int
        },
    decreases e,
{
    match e {
        Extent::Const { val } => if *val > 0 {
            Some(*val)
        } else {
            None
        },
        Extent::Dim { dim_id } => {
            let d = *dim_id as usize;
            if d < dims.len() && dims[d] > 0 {
                Some(dims[d])
            } else {
                None
            }
        },
        Extent::Div { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d < dims.len() && *divisor > 0 && dims[d] % *divisor == 0 && dims[d] / *divisor > 0 {
                Some(dims[d] / *divisor)
            } else {
                None
            }
        },
        Extent::Cdiv { dim_id, divisor } => {
            let d = *dim_id as usize;
            if d < dims.len() && *divisor > 0 && dims[d] > 0 {
                let x = dims[d] as u128;
                let dv = *divisor as u128;
                let q = (x + dv - 1) / dv;
                if q > 0 && q <= u64::MAX as u128 {
                    Some(q as u64)
                } else {
                    None
                }
            } else {
                None
            }
        },
        Extent::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return None;
            }
            let n = eval_extent_concrete(dims, inner)? as u128;
            let dv = *divisor as u128;
            let q = (n + dv - 1) / dv;
            if q > 0 && q <= u64::MAX as u128 {
                Some(q as u64)
            } else {
                None
            }
        },
        Extent::Add(a, b) => {
            let va = eval_extent_concrete(dims, a)? as u128;
            let vb = eval_extent_concrete(dims, b)? as u128;
            let s = va + vb;
            if s > 0 && s <= u64::MAX as u128 {
                Some(s as u64)
            } else {
                None
            }
        },
        Extent::Mul(a, b) => {
            let va = eval_extent_concrete(dims, a)? as u128;
            let vb = eval_extent_concrete(dims, b)? as u128;
            let p = va.checked_mul(vb)?;
            if p > 0 && p <= u64::MAX as u128 {
                Some(p as u64)
            } else {
                None
            }
        },
    }
}

pub(super) fn eval_shape_concrete(dims: &Vec<u64>, sh: &Vec<Extent>) -> (res: Option<Vec<u64>>)
    ensures
        res is Some ==> {
            let v = res->Some_0@;
            let s = shape(sh@, witness_dims_fn(dims@));
            &&& v.len() == sh@.len()
            &&& positive(s)
            &&& forall|i: int| 0 <= i < v.len() ==> s[i] == (#[trigger] v[i]) as int
        },
{
    let mut out: Vec<u64> = Vec::with_capacity(sh.len());
    let mut i = 0;
    while i < sh.len()
        invariant
            i <= sh.len(),
            out.len() == i,
            forall|k: int|
                0 <= k < i ==> {
                    let v = #[trigger] out@[k];
                    v > 0 && extent(sh@[k], witness_dims_fn(dims@)) == v as int
                },
        decreases sh.len() - i,
    {
        let v = eval_extent_concrete(dims, &sh[i])?;
        out.push(v);
        i += 1;
    }
    proof {
        let s = shape(sh@, witness_dims_fn(dims@));
        assert forall|k: int| 0 <= k < s.len() implies #[trigger] s[k] > 0 by {
            assert(s[k] == out@[k] as int);
        };
        assert forall|k: int| 0 <= k < out@.len() implies s[k] == (#[trigger] out@[k]) as int by {
            let _ = out@[k];
        };
    }
    Some(out)
}

/// Construct a concrete witness input satisfying `input_valid(ref_spec, &w.to_input_state(ref_spec))`
/// (with optional per-buffer `BufPattern` overrides for counterexample synthesis).
/// When `prefer_dim_ge2` is `true`, symbolic dims with `max >= 2` prefer values `>= 2`
/// so multi-axis counterexamples exist even when `min == 1`.
pub(crate) fn build_witness_mode(
    ref_spec: &OpSpec,
    buf_overrides: &Vec<Option<BufPattern>>,
    prefer_dim_ge2: bool,
) -> (res: Option<WitnessInput>)
    requires
        well_formed(ref_spec),
        buf_overrides@.len() == ref_spec.domain.buffers@.len(),
        forall|bi: int|
            0 <= bi < buf_overrides@.len() ==> match #[trigger] buf_overrides@[bi] {
                None => true,
                Some(BufPattern::Const { bits, val }) => {
                    let b = &ref_spec.domain.buffers@[bi];
                    b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                        && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                },
                Some(BufPattern::AxisTwo { bits0, val0, bits1, val1, .. }) => {
                    let b = &ref_spec.domain.buffers@[bi];
                    b.dtype.finite(bits0 as int) && b.dtype.decode(bits0 as int) == real_dy(val0)
                        && input_bits_value_ok(b.dtype, bits0 as int, b.value_range)
                        && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int) == real_dy(
                        val1,
                    ) && input_bits_value_ok(b.dtype, bits1 as int, b.value_range)
                },
            },
    ensures
        res is Some ==> res->Some_0.wf(ref_spec),
{
    if !ref_spec.domain.constraints.is_empty() {
        return None;
    }
    // 1. Choose valid dim assignment in `[min, max]` that is a multiple of `multiple_of`.

    let n_dims = ref_spec.domain.dims.len();
    let mut dims: Vec<u64> = Vec::with_capacity(n_dims);
    let mut di = 0;
    while di < n_dims
        invariant
            well_formed(ref_spec),
            n_dims == ref_spec.domain.dims.len(),
            di <= n_dims,
            dims.len() == di,
            forall|k: int|
                0 <= k < di ==> {
                    let b = ref_spec.domain.dims@[k];
                    let v = #[trigger] dims@[k];
                    b.min <= v && v <= b.max && b.multiple_of > 0 && v % b.multiple_of == 0
                },
        decreases n_dims - di,
    {
        let b = ref_spec.domain.dims[di];
        let base_lo: u64 = if prefer_dim_ge2 && b.min < 2 && b.max >= 2 {
            2
        } else {
            b.min
        };
        let rem_p = base_lo % b.multiple_of;
        let cand_p: u128 = if rem_p == 0 {
            base_lo as u128
        } else {
            (base_lo as u128) + ((b.multiple_of - rem_p) as u128)
        };
        let cand: u128 = if cand_p <= b.max as u128 {
            cand_p
        } else {
            let rem = b.min % b.multiple_of;
            if rem == 0 {
                b.min as u128
            } else {
                (b.min as u128) + ((b.multiple_of - rem) as u128)
            }
        };
        if cand > b.max as u128 {
            return None;
        }
        let v = cand as u64;
        if v < b.min || v % b.multiple_of != 0 {
            return None;
        }
        dims.push(v);
        di += 1;
    }

    // 2. Choose valid scalar values.
    let n_sc = ref_spec.domain.scalars.len();
    let mut scalars: Vec<(u64, CoreDy)> = Vec::with_capacity(n_sc);
    let mut si = 0;
    while si < n_sc
        invariant
            well_formed(ref_spec),
            dims.len() == n_dims,
            n_dims == ref_spec.domain.dims.len(),
            n_sc == ref_spec.domain.scalars.len(),
            si <= n_sc,
            scalars.len() == si,
            forall|k: int|
                0 <= k < si ==> {
                    let sc = ref_spec.domain.scalars@[k];
                    let (bits, val) = #[trigger] scalars@[k];
                    &&& sc.dtype.finite(bits as int)
                    &&& sc.dtype.decode(bits as int) == real_dy(val)
                    &&& input_bits_value_ok(sc.dtype, bits as int, sc.value_range)
                    &&& (!sc.positive || sc.dtype.decode(bits as int) > 0real)
                    &&& match sc.binds_dim {
                        Some(d) => (d as int) < dims@.len() && sc.dtype.decode(bits as int)
                            == dims@[d as int] as real,
                        None => true,
                    }
                },
        decreases n_sc - si,
    {
        let sc = ref_spec.domain.scalars[si];
        let chosen = if let Some(dim_id) = sc.binds_dim {
            let dv = dims[dim_id as usize];
            if dv > i64::MAX as u64 {
                return None;
            }
            let Some(c) = encode_int_val(sc.dtype, dv as i64) else {
                return None;
            };
            if !check_val_fits(sc.dtype, sc.positive, sc.value_range, c) {
                return None;
            }
            c
        } else {
            let cands = pick_values_in_range(sc.dtype, sc.positive, sc.value_range);
            if cands.is_empty() {
                return None;
            }
            cands[0]
        };
        scalars.push(chosen);
        si += 1;
    }

    // 3. Choose valid buffer patterns and check every buffer shape is strictly positive.
    let n_buf = ref_spec.domain.buffers.len();
    let mut buffers: Vec<BufPattern> = Vec::with_capacity(n_buf);
    let mut bi = 0;
    while bi < n_buf
        invariant
            well_formed(ref_spec),
            dims.len() == n_dims,
            n_dims == ref_spec.domain.dims.len(),
            n_buf == ref_spec.domain.buffers.len(),
            buf_overrides@.len() == n_buf,
            bi <= n_buf,
            buffers.len() == bi,
            forall|k: int|
                0 <= k < buf_overrides@.len() ==> match #[trigger] buf_overrides@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::AxisTwo { bits0, val0, bits1, val1, .. }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits0 as int) && b.dtype.decode(bits0 as int) == real_dy(
                            val0,
                        ) && input_bits_value_ok(b.dtype, bits0 as int, b.value_range)
                            && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int)
                            == real_dy(val1) && input_bits_value_ok(
                            b.dtype,
                            bits1 as int,
                            b.value_range,
                        )
                    },
                },
            forall|k: int|
                0 <= k < bi ==> {
                    let b = &ref_spec.domain.buffers@[k];
                    let sh = shape(
                        b.shape@,
                        |d: u32|
                            if (d as int) < dims@.len() {
                                dims@[d as int] as int
                            } else {
                                0int
                            },
                    );
                    &&& positive(sh)
                    &&& b.elem_invariant is Some ==> pattern_ok(b, sh, buffers@[k])
                    &&& match #[trigger] buffers@[k] {
                        BufPattern::Const { bits, val } => b.dtype.finite(bits as int)
                            && b.dtype.decode(bits as int) == real_dy(val) && input_bits_value_ok(
                            b.dtype,
                            bits as int,
                            b.value_range,
                        ),
                        BufPattern::AxisTwo { bits0, val0, bits1, val1, .. } => b.dtype.finite(
                            bits0 as int,
                        ) && b.dtype.decode(bits0 as int) == real_dy(val0) && input_bits_value_ok(
                            b.dtype,
                            bits0 as int,
                            b.value_range,
                        ) && b.dtype.finite(bits1 as int) && b.dtype.decode(bits1 as int)
                            == real_dy(val1) && input_bits_value_ok(
                            b.dtype,
                            bits1 as int,
                            b.value_range,
                        ),
                    }
                },
        decreases n_buf - bi,
    {
        let b = &ref_spec.domain.buffers[bi];
        let dims_b = eval_shape_concrete(&dims, &b.shape)?;
        if dims_b.is_empty() {
            return None;
        }
        let ghost sh = shape(b.shape@, witness_dims_fn(dims@));
        let pat = if b.elem_invariant.is_some() || (buf_overrides[bi].is_none()
            && matches!(b.dtype, Storage::U32 | Storage::I32)) {
            index_pattern(b, &dims_b, Ghost(sh))?
        } else {
            match buf_overrides[bi] {
                Some(p) => p,
                None => {
                    let cands = pick_values_in_range(b.dtype, false, b.value_range);
                    if cands.is_empty() {
                        return None;
                    }
                    BufPattern::Const { bits: cands[0].0, val: cands[0].1 }
                },
            }
        };
        buffers.push(pat);
        bi += 1;
    }

    let w = WitnessInput { dims, scalars, buffers };
    proof {
        let inp = w.to_input_state(ref_spec);
        reveal(index_bits);
        assert forall|d: int| 0 <= d < ref_spec.domain.dims@.len() implies dim_assignment_ok(
            ref_spec,
            &inp,
            d,
        ) by {
            let _v = w.dims@[d];
        };
        assert forall|s: int| 0 <= s < ref_spec.domain.scalars@.len() implies scalar_input_ok(
            ref_spec,
            &inp,
            s,
        ) by {
            let _v = w.scalars@[s];
        };
        assert forall|b: int| 0 <= b < ref_spec.domain.buffers@.len() implies buffer_input_ok(
            ref_spec,
            &inp,
            b,
        ) by {
            let pat = w.buffers@[b];
            let decl = &ref_spec.domain.buffers@[b];
            if decl.elem_invariant is Some {
                valid_indices(decl, buffer_shape(ref_spec, &inp, b), pat, (inp.tensors)(b as u32));
            }
        };
        assert(input_valid(ref_spec, &inp));
    }
    Some(w)
}

pub(crate) fn find_valid_witness(ref_spec: &OpSpec) -> (res: Option<WitnessInput>)
    requires
        well_formed(ref_spec),
    ensures
        res is Some ==> res->Some_0.wf(ref_spec) && input_domain_nonempty(ref_spec),
{
    let n = ref_spec.domain.buffers.len();
    let mut overrides: Vec<Option<BufPattern>> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n
        invariant
            i <= n,
            overrides.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] overrides@[k]) is None,
        decreases n - i,
    {
        overrides.push(None);
        i += 1;
    }
    let w = build_witness_mode(ref_spec, &overrides, false)?;
    proof {
        let inp = w.to_input_state(ref_spec);
        assert(input_valid(ref_spec, &inp));
    }
    Some(w)
}

} // verus!
