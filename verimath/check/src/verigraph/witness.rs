//! Verified concrete witness construction (`find_valid_witness`), interval expression
//! evaluation (`eval_interval_node`), and sound semantic-mismatch refutation
//! (`try_refute_mismatch`).
use super::compose::*;
use super::lemmas::*;
use super::types::*;
use super::well_formed::*;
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

/// Concrete bit-pattern assignment for one external input/state buffer.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) enum BufPattern {
    Const { bits: u64, val: CoreDy },
    Axis0Two { bits0: u64, val0: CoreDy, bits1: u64, val1: CoreDy },
}

/// Complete concrete witness input for `ref_spec`.
pub(crate) struct WitnessInput {
    pub dims: Vec<u64>,
    pub scalars: Vec<(u64, CoreDy)>,
    pub buffers: Vec<BufPattern>,
}

/// Sound value enclosure produced by the concrete interval evaluator.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) enum EvalVal {
    Bool(bool),
    Int(i128),
    Real(CoreValueRange),
}

// ============================================================================
// CoreDy / Real / Cut Bridge Lemmas
// ============================================================================
pub(crate) proof fn lemma_dy_le_real(a: CoreDy, b: CoreDy)
    requires
        rat_le(dy_to_rat(a), dy_to_rat(b)),
    ensures
        real_dy(a) <= real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = dy_to_rat(a);
    let rb = dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num as real) / (ra.den as real) <= (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) <= rb.num * (ra.den as int),
    ;
}

pub(crate) proof fn lemma_dy_lt_real(a: CoreDy, b: CoreDy)
    requires
        rat_lt(dy_to_rat(a), dy_to_rat(b)),
    ensures
        real_dy(a) < real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    let ra = dy_to_rat(a);
    let rb = dy_to_rat(b);
    number_proofs::lemma_rat_defs(ra, rb);
    assert((ra.num as real) / (ra.den as real) < (rb.num as real) / (rb.den as real))
        by (nonlinear_arith)
        requires
            ra.den > 0,
            rb.den > 0,
            ra.num * (rb.den as int) < rb.num * (ra.den as int),
    ;
}

pub(crate) proof fn lemma_rat_real(r: SpecRat) -> (x: real)
    requires
        rat_wf(r),
    ensures
        x == (r.num as real) / (r.den as real),
{
    (r.num as real) / (r.den as real)
}

pub(crate) proof fn lemma_rat_add_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_add(a, b).num as real) / (rat_add(a, b).den as real) == (a.num as real) / (
        a.den as real) + (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num * (b.den as int) + b.num * (a.den as int)) as real / ((a.den * b.den) as real)
        == (a.num as real) / (a.den as real) + (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_sub_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_sub(a, b).num as real) / (rat_sub(a, b).den as real) == (a.num as real) / (
        a.den as real) - (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num * (b.den as int) - b.num * (a.den as int)) as real / ((a.den * b.den) as real)
        == (a.num as real) / (a.den as real) - (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_mul_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        (rat_mul(a, b).num as real) / (rat_mul(a, b).den as real) == ((a.num as real) / (
        a.den as real)) * ((b.num as real) / (b.den as real)),
{
    number_proofs::lemma_rat_defs(a, b);
    assert(((a.num * b.num) as real) / ((a.den * b.den) as real) == ((a.num as real) / (
    a.den as real)) * ((b.num as real) / (b.den as real))) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub(crate) proof fn lemma_rat_le_real(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_le(a, b),
    ensures
        (a.num as real) / (a.den as real) <= (b.num as real) / (b.den as real),
{
    number_proofs::lemma_rat_defs(a, b);
    assert((a.num as real) / (a.den as real) <= (b.num as real) / (b.den as real))
        by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
            a.num * (b.den as int) <= b.num * (a.den as int),
    ;
}

pub(crate) proof fn lemma_cut_in_range_iff(x: Cut, lo: real, hi: real)
    requires
        x.wf(),
    ensures
        (!x.below(lo) <==> Cut::point(lo).le(x)),
        (!x.above(hi) <==> x.le(Cut::point(hi))),
{
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    if !x.below(lo) {
        assert forall|q: real| Cut::point(lo).above(q) implies x.above(q) by {
            if !x.above(q) {
                assert(q < lo && !x.above(q));
                assert(x.below(lo));
            }
        };
    } else {
        let r = choose|r: real| r < lo && !x.above(r);
        assert(Cut::point(lo).above(r) && !x.above(r));
    }
    if !x.above(hi) {
        assert forall|q: real| x.above(q) implies Cut::point(hi).above(q) by {
            cut_proofs::lemma_separate(x, q, hi);
        };
    } else {
        assert(x.above(hi) && !Cut::point(hi).above(hi));
    }
}

pub(crate) proof fn lemma_cut_disjoint_ranges(
    x: Cut,
    y: Cut,
    lo1: real,
    hi1: real,
    lo2: real,
    hi2: real,
)
    requires
        x.wf(),
        y.wf(),
        !x.below(lo1),
        !x.above(hi1),
        !y.below(lo2),
        !y.above(hi2),
        hi1 < lo2 || hi2 < lo1,
    ensures
        x != y,
{
    lemma_cut_in_range_iff(x, lo1, hi1);
    lemma_cut_in_range_iff(y, lo2, hi2);
    cut_proofs::lemma_point(hi1);
    cut_proofs::lemma_point(lo2);
    cut_proofs::lemma_point(hi2);
    cut_proofs::lemma_point(lo1);
    if x == y {
        if hi1 < lo2 {
            assert(Cut::point(lo2).above(hi1));
            assert(y.above(hi1));
            assert(!x.above(hi1));
        } else {
            assert(Cut::point(lo1).above(hi2));
            assert(x.above(hi2));
            assert(!y.above(hi2));
        }
    }
}

// ============================================================================
// Verified IEEE Float / Integer Exact Bit Encoding
// ============================================================================
proof fn lemma_two_mul_pow2(e: int, k: nat)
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

proof fn lemma_real_dy_mul_two(m: i128, e: i64)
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

fn encode_int_val(dtype: Storage, v: i64) -> (out: Option<(u64, CoreDy)>)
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
fn pick_values_in_range(dtype: Storage, positive_req: bool, range: Option<CoreValueRange>) -> (vals:
    Vec<(u64, CoreDy)>)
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
                                BufPattern::Const { bits, .. } => bits as int,
                                BufPattern::Axis0Two { bits0, bits1, .. } => if p.len() > 0 && p[0]
                                    == 0 {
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
                BufPattern::Axis0Two { bits0, val0, bits1, val1 } => {
                    &&& ref_spec.domain.buffers@[bi].dtype.finite(bits0 as int)
                    &&& ref_spec.domain.buffers@[bi].dtype.decode(bits0 as int) == real_dy(val0)
                    &&& ref_spec.domain.buffers@[bi].dtype.finite(bits1 as int)
                    &&& ref_spec.domain.buffers@[bi].dtype.decode(bits1 as int) == real_dy(val1)
                },
            }
    }
}

fn eval_extent_concrete(dims: &Vec<u64>, e: &Extent) -> (res: Option<u64>)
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

fn eval_shape_concrete(dims: &Vec<u64>, sh: &Vec<Extent>) -> (res: Option<Vec<u64>>)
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
pub(crate) fn build_witness(ref_spec: &OpSpec, buf_overrides: &Vec<Option<BufPattern>>) -> (res:
    Option<WitnessInput>)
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
                Some(BufPattern::Axis0Two { bits0, val0, bits1, val1 }) => {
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
    // 1. Choose smallest valid dim assignment `>= min` that is a multiple of `multiple_of`.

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
        let rem = b.min % b.multiple_of;
        let cand: u128 = if rem == 0 {
            b.min as u128
        } else {
            (b.min as u128) + ((b.multiple_of - rem) as u128)
        };
        if cand > b.max as u128 {
            return None;
        }
        let v = cand as u64;
        if v % b.multiple_of != 0 {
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
                    Some(BufPattern::Axis0Two { bits0, val0, bits1, val1 }) => {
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
                    &&& b.elem_invariant is None
                    &&& match #[trigger] buffers@[k] {
                        BufPattern::Const { bits, val } => b.dtype.finite(bits as int)
                            && b.dtype.decode(bits as int) == real_dy(val) && input_bits_value_ok(
                            b.dtype,
                            bits as int,
                            b.value_range,
                        ),
                        BufPattern::Axis0Two { bits0, val0, bits1, val1 } => b.dtype.finite(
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
        if b.elem_invariant.is_some() {
            return None;
        }
        if eval_shape_concrete(&dims, &b.shape).is_none() {
            return None;
        }
        let pat = match buf_overrides[bi] {
            Some(p) => p,
            None => {
                let cands = pick_values_in_range(b.dtype, false, b.value_range);
                if cands.is_empty() {
                    return None;
                }
                BufPattern::Const { bits: cands[0].0, val: cands[0].1 }
            },
        };
        buffers.push(pat);
        bi += 1;
    }

    let w = WitnessInput { dims, scalars, buffers };
    proof {
        let inp = w.to_input_state(ref_spec);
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
            let _v = w.buffers@[b];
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
    let w = build_witness(ref_spec, &overrides)?;
    proof {
        let inp = w.to_input_state(ref_spec);
        assert(input_valid(ref_spec, &inp));
    }
    Some(w)
}

// ============================================================================
// Verified Concrete Dyadic Interval Evaluator (`eval_interval_node`)
// ============================================================================
pub(crate) open spec fn eval_val_matches(ev: EvalVal, v: Value) -> bool {
    match ev {
        EvalVal::Bool(b) => v == Value::Bool(b),
        EvalVal::Int(i) => v == Value::Int(i as int),
        EvalVal::Real(r) => match Quantity::read(v) {
            Some(q) => q.valid() && !q.x.below(real_dy(r.lo)) && !q.x.above(real_dy(r.hi)),
            None => false,
        },
    }
}

pub(crate) open spec fn eval_locals_match(ev_locals: Seq<EvalVal>, locals: Seq<Value>) -> bool {
    &&& ev_locals.len() == locals.len()
    &&& forall|d: int|
        0 <= d < ev_locals.len() ==> eval_val_matches(
            #[trigger] ev_locals[ev_locals.len() - 1 - d],
            locals[d],
        )
}

pub(crate) open spec fn coords_seq(coords: Seq<u64>) -> Seq<int> {
    Seq::new(coords.len(), |i: int| coords[i] as int)
}

/// Dyadic binary-search enclosure of `1 / sqrt(x)` for `x in [lo, hi]` with `lo > 0`.
pub(crate) fn dy_rsqrt_interval(lo: CoreDy, hi: CoreDy) -> (res: Option<CoreValueRange>)
    requires
        rat_lt(rat_zero(), dy_to_rat(lo)),
        rat_le(dy_to_rat(lo), dy_to_rat(hi)),
    ensures
        res is Some ==> {
            let r = res->Some_0;
            &&& rat_lt(rat_zero(), dy_to_rat(r.lo))
            &&& rat_le(dy_to_rat(r.lo), dy_to_rat(r.hi))
            &&& forall|x: Cut|
                x.wf() && !x.below(real_dy(lo)) && !x.above(real_dy(hi)) ==> {
                    let y = Cut::point(1real).div(x.sqrt());
                    &&& y.wf()
                    &&& !y.below(real_dy(r.lo))
                    &&& !y.above(real_dy(r.hi))
                }
        },
{
    let one = core_dy_one();
    let zero = core_dy_zero();
    // Initial coarse lower bracket `l` with `l^2 * hi <= 1` and upper bracket `u` with `u^2 * lo >= 1`.
    let mut l = CoreDy { m: 1, e: -64 };
    let mut u = CoreDy { m: 1, e: 64 };
    if !dy_le(l, u) || !dy_lt(zero, l) {
        return None;
    }
    let l2 = dy_mul_up(l, l)?;
    let l2hi = dy_mul_up(l2, hi)?;
    if !dy_le(l2hi, one) {
        return None;
    }
    let u2 = dy_mul_down(u, u)?;
    let u2lo = dy_mul_down(u2, lo)?;
    if !dy_le(one, u2lo) {
        return None;
    }
    proof {
        lemma_dy_zero_one_rat();
        lemma_rat_order_props(rat_zero(), dy_to_rat(lo));
        lemma_rat_le_trans(rat_zero(), dy_to_rat(lo), dy_to_rat(hi));
        lemma_rat_mul_le_nonneg(dy_to_rat(hi), rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(l2));
        lemma_rat_le_trans(
            rat_mul(rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(hi)),
            rat_mul(dy_to_rat(l2), dy_to_rat(hi)),
            dy_to_rat(l2hi),
        );
        lemma_rat_le_trans(
            rat_mul(rat_mul(dy_to_rat(l), dy_to_rat(l)), dy_to_rat(hi)),
            dy_to_rat(l2hi),
            rat_one(),
        );
        lemma_rat_mul_le_nonneg(dy_to_rat(lo), dy_to_rat(u2), rat_mul(dy_to_rat(u), dy_to_rat(u)));
        lemma_rat_le_trans(
            dy_to_rat(u2lo),
            rat_mul(dy_to_rat(u2), dy_to_rat(lo)),
            rat_mul(rat_mul(dy_to_rat(u), dy_to_rat(u)), dy_to_rat(lo)),
        );
        lemma_rat_le_trans(
            rat_one(),
            dy_to_rat(u2lo),
            rat_mul(rat_mul(dy_to_rat(u), dy_to_rat(u)), dy_to_rat(lo)),
        );
    }
    // Refine `l` upward (`r_lo`) so `l^2 * hi <= 1` by bisection on `[l, u]`.
    let mut r_lo = l;
    let mut hi_bound_for_lo = u;
    let mut iter: u32 = 0;
    while iter < 120
        invariant
            rat_lt(rat_zero(), dy_to_rat(lo)),
            rat_le(rat_zero(), dy_to_rat(lo)),
            rat_le(dy_to_rat(lo), dy_to_rat(hi)),
            rat_le(rat_zero(), dy_to_rat(hi)),
            dy_to_rat(one) == rat_one(),
            dy_to_rat(zero) == rat_zero(),
            rat_lt(rat_zero(), dy_to_rat(r_lo)),
            rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
            rat_le(dy_to_rat(r_lo), dy_to_rat(hi_bound_for_lo)),
            rat_le(dy_to_rat(hi_bound_for_lo), dy_to_rat(u)),
            iter <= 120,
        decreases 120 - iter,
    {
        let sum = match dy_add_down(r_lo, hi_bound_for_lo) {
            Some(v) => v,
            None => break,
        };
        let half = CoreDy { m: 1, e: -1 };
        let mid = match dy_mul_down(sum, half) {
            Some(v) => v,
            None => break,
        };
        let mid_c = match dy_cap_down(mid, 64) {
            Some(v) => v,
            None => break,
        };
        if !dy_lt(zero, mid_c) || !dy_lt(r_lo, mid_c) || !dy_lt(mid_c, hi_bound_for_lo) {
            break;
        }
        let m2 = match dy_mul_up(mid_c, mid_c) {
            Some(v) => v,
            None => break,
        };
        let m2hi = match dy_mul_up(m2, hi) {
            Some(v) => v,
            None => break,
        };
        if dy_le(m2hi, one) {
            proof {
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo));
                lemma_rat_mul_le_nonneg(
                    dy_to_rat(hi),
                    rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)),
                    dy_to_rat(m2),
                );
                lemma_rat_le_trans(
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(hi)),
                    rat_mul(dy_to_rat(m2), dy_to_rat(hi)),
                    dy_to_rat(m2hi),
                );
                lemma_rat_le_trans(
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(hi)),
                    dy_to_rat(m2hi),
                    rat_one(),
                );
            }
            r_lo = mid_c;
        } else {
            proof {
                lemma_rat_order_props(dy_to_rat(r_lo), dy_to_rat(mid_c));
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo));
                lemma_rat_le_trans(dy_to_rat(mid_c), dy_to_rat(hi_bound_for_lo), dy_to_rat(u));
            }
            hi_bound_for_lo = mid_c;
        }
        iter += 1;
    }

    // Refine `u` downward (`r_hi`) so `u^2 * lo >= 1` by bisection on `[r_lo, u]`.
    proof {
        lemma_rat_le_trans(dy_to_rat(r_lo), dy_to_rat(hi_bound_for_lo), dy_to_rat(u));
    }
    let mut lo_bound_for_hi = r_lo;
    let mut r_hi = u;
    let mut iter2: u32 = 0;
    while iter2 < 120
        invariant
            rat_lt(rat_zero(), dy_to_rat(lo)),
            rat_le(rat_zero(), dy_to_rat(lo)),
            rat_le(dy_to_rat(lo), dy_to_rat(hi)),
            dy_to_rat(one) == rat_one(),
            dy_to_rat(zero) == rat_zero(),
            rat_lt(rat_zero(), dy_to_rat(r_lo)),
            rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
            rat_le(dy_to_rat(r_lo), dy_to_rat(lo_bound_for_hi)),
            rat_le(dy_to_rat(lo_bound_for_hi), dy_to_rat(r_hi)),
            rat_le(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo))),
            iter2 <= 120,
        decreases 120 - iter2,
    {
        let sum = match dy_add_up(lo_bound_for_hi, r_hi) {
            Some(v) => v,
            None => break,
        };
        let half = CoreDy { m: 1, e: -1 };
        let mid = match dy_mul_up(sum, half) {
            Some(v) => v,
            None => break,
        };
        let mid_c = match dy_cap_up(mid, 64) {
            Some(v) => v,
            None => break,
        };
        if !dy_lt(lo_bound_for_hi, mid_c) || !dy_lt(mid_c, r_hi) {
            break;
        }
        let m2 = match dy_mul_down(mid_c, mid_c) {
            Some(v) => v,
            None => break,
        };
        let m2lo = match dy_mul_down(m2, lo) {
            Some(v) => v,
            None => break,
        };
        if dy_le(one, m2lo) {
            proof {
                lemma_rat_order_props(dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
                lemma_rat_mul_le_nonneg(
                    dy_to_rat(lo),
                    dy_to_rat(m2),
                    rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)),
                );
                lemma_rat_le_trans(
                    dy_to_rat(m2lo),
                    rat_mul(dy_to_rat(m2), dy_to_rat(lo)),
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(lo)),
                );
                lemma_rat_le_trans(
                    rat_one(),
                    dy_to_rat(m2lo),
                    rat_mul(rat_mul(dy_to_rat(mid_c), dy_to_rat(mid_c)), dy_to_rat(lo)),
                );
            }
            r_hi = mid_c;
        } else {
            proof {
                lemma_rat_order_props(dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
                lemma_rat_order_props(dy_to_rat(mid_c), dy_to_rat(r_hi));
                lemma_rat_le_trans(dy_to_rat(r_lo), dy_to_rat(lo_bound_for_hi), dy_to_rat(mid_c));
            }
            lo_bound_for_hi = mid_c;
        }
        iter2 += 1;
    }

    if !dy_lt(zero, r_lo) || !dy_le(r_lo, r_hi) {
        return None;
    }
    proof {
        assert forall|x: Cut| x.wf() && !x.below(real_dy(lo)) && !x.above(real_dy(hi)) implies {
            let y = Cut::point(1real).div(x.sqrt());
            &&& y.wf()
            &&& !y.below(real_dy(r_lo))
            &&& !y.above(real_dy(r_hi))
        } by {
            lemma_rsqrt_cut_bounds(x, lo, hi, r_lo, r_hi);
        };
    }
    Some(CoreValueRange { lo: r_lo, hi: r_hi })
}

proof fn lemma_rsqrt_cut_bounds(x: Cut, lo: CoreDy, hi: CoreDy, r_lo: CoreDy, r_hi: CoreDy)
    requires
        x.wf(),
        rat_lt(rat_zero(), dy_to_rat(lo)),
        rat_le(dy_to_rat(lo), dy_to_rat(hi)),
        rat_lt(rat_zero(), dy_to_rat(r_lo)),
        rat_le(dy_to_rat(r_lo), dy_to_rat(r_hi)),
        rat_le(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one()),
        rat_le(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo))),
        !x.below(real_dy(lo)),
        !x.above(real_dy(hi)),
    ensures
        ({
            let y = Cut::point(1real).div(x.sqrt());
            &&& y.wf()
            &&& !y.below(real_dy(r_lo))
            &&& !y.above(real_dy(r_hi))
        }),
{
    let rlo = real_dy(lo);
    let rhi = real_dy(hi);
    let qlo = real_dy(r_lo);
    let qhi = real_dy(r_hi);
    lemma_dy_zero_one_rat();
    lemma_dy_lt_real(CoreDy { m: 0, e: 0 }, lo);
    lemma_dy_le_real(lo, hi);
    lemma_dy_lt_real(CoreDy { m: 0, e: 0 }, r_lo);
    lemma_dy_le_real(r_lo, r_hi);
    lemma_real_dy_mul_two(0, 0);
    lemma_rat_mul_real(dy_to_rat(r_lo), dy_to_rat(r_lo));
    lemma_rat_mul_real(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi));
    lemma_rat_le_real(rat_mul(rat_mul(dy_to_rat(r_lo), dy_to_rat(r_lo)), dy_to_rat(hi)), rat_one());
    lemma_rat_mul_real(dy_to_rat(r_hi), dy_to_rat(r_hi));
    lemma_rat_mul_real(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo));
    lemma_rat_le_real(rat_one(), rat_mul(rat_mul(dy_to_rat(r_hi), dy_to_rat(r_hi)), dy_to_rat(lo)));
    assert(rlo > 0real && rlo <= rhi && qlo > 0real && qlo <= qhi);
    assert(qlo * qlo * rhi <= 1real && 1real <= qhi * qhi * rlo);

    // Show `x.above(0real)` and `y == x.reciprocal().sqrt()`.
    lemma_cut_in_range_iff(x, rlo, rhi);
    cut_proofs::lemma_point(rlo);
    assert(Cut::point(rlo).above(0real));
    assert(x.above(0real));
    assert(x.nonnegative()) by {
        cut_proofs::lemma_point(0real);
        assert forall|q: real| Cut::point(0real).above(q) implies x.above(q) by {};
    };
    lemma_sqrt(x);
    lemma_reciprocal(x);
    lemma_sqrt(x.reciprocal());
    let sx = x.sqrt();
    let rx = x.reciprocal();
    let srx = rx.sqrt();
    // Show `sx != Cut::point(0real)` and `Cut::point(1real).div(sx) == srx`.
    assert(sx.above(0real)) by {
        lemma_square_order(sx, 0real);
        assert(0real * 0real == 0real);
    };
    cut_proofs::lemma_point(0real);
    assert(sx != Cut::point(0real));
    cut_proofs::lemma_point(1real);
    let y = Cut::point(1real).div(sx);
    lemma_div(Cut::point(1real), sx);
    // `(sx * srx)^2 == sx^2 * srx^2 == x * (1/x) == 1 == 1^2`, so `sx * srx == 1`, hence `y == srx`.
    lemma_mul(sx, srx);
    lemma_mul(sx, sx);
    lemma_mul(srx, srx);
    let p = sx.mul(srx);
    assert(p.nonnegative());
    lemma_mul(p, p);
    lemma_mul_assoc(sx, srx, p);
    lemma_mul_assoc(srx, sx, srx);
    lemma_mul(srx, sx);
    lemma_mul_assoc(sx, srx, srx);
    lemma_mul_assoc(sx, sx, srx.mul(srx));
    reveal(Cut::mul);
    assert(srx.mul(p) == (srx.mul(sx)).mul(srx));
    assert((srx.mul(sx)).mul(srx) == (sx.mul(srx)).mul(srx));
    assert((sx.mul(srx)).mul(srx) == sx.mul(srx.mul(srx)));
    assert(p.mul(p) == sx.mul(srx.mul(p)));
    assert(p.mul(p) == sx.mul(sx.mul(srx.mul(srx))));
    assert(p.mul(p) == (sx.mul(sx)).mul(srx.mul(srx)));
    assert(sx.mul(sx) == sx.product(sx));
    assert(srx.mul(srx) == srx.product(srx));
    assert(sx.mul(sx) == x);
    assert(srx.mul(srx) == rx);
    assert(x.mul(rx) == Cut::point(1real));
    assert(p.product(p) == p.mul(p));
    assert(p.product(p) == Cut::point(1real));
    lemma_sqrt(Cut::point(1real));
    lemma_mul_points(1real, 1real);
    assert(Cut::point(1real).product(Cut::point(1real)) == Cut::point(1real));
    assert(p == Cut::point(1real));
    // Now `y.mul(sx) == 1 == srx.mul(sx)` => `y == srx` via `lemma_div_cancel` / multiplying by `srx`.
    lemma_mul_assoc(y, sx, srx);
    lemma_mul_one(y);
    lemma_mul_one(srx);
    assert(y == srx);

    // Apply `lemma_inverse_root_order` at `qlo` and `qhi`.
    lemma_inverse_root_order(x, qlo);
    lemma_inverse_root_order(x, qhi);
    assert(rhi <= 1real / (qlo * qlo)) by (nonlinear_arith)
        requires
            qlo > 0real,
            qlo * qlo * rhi <= 1real,
    ;
    assert(1real / (qhi * qhi) <= rlo) by (nonlinear_arith)
        requires
            qhi > 0real,
            1real <= qhi * qhi * rlo,
    ;
    // `!x.above(rhi)` and `rhi <= 1/(qlo^2)` => `!x.above(1/(qlo^2))` => `!srx.below(qlo)`.
    assert(!x.above(1real / (qlo * qlo))) by {
        if x.above(1real / (qlo * qlo)) {
            if rhi < 1real / (qlo * qlo) {
                assert(x.above(rhi));
            }
        }
    };
    // `!x.below(rlo)` and `1/(qhi^2) <= rlo` => `!x.below(1/(qhi^2))` => `!srx.above(qhi)`.
    assert(!x.below(1real / (qhi * qhi))) by {
        if x.below(1real / (qhi * qhi)) {
            let r = choose|r: real| r < 1real / (qhi * qhi) && !x.above(r);
            assert(r < rlo && !x.above(r));
            assert(x.below(rlo));
        }
    };
}

// ============================================================================
// Modular Interval Helpers (Add, Sub, Mul, Div, Neg, Abs, Rsqrt)
// ============================================================================
proof fn lemma_cut_interval_add(
    a: Cut,
    b: Cut,
    r1: CoreValueRange,
    r2: CoreValueRange,
    lo: CoreDy,
    hi: CoreDy,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(real_dy(r1.lo)),
        !a.above(real_dy(r1.hi)),
        !b.below(real_dy(r2.lo)),
        !b.above(real_dy(r2.hi)),
        rat_le(dy_to_rat(lo), rat_add(dy_to_rat(r1.lo), dy_to_rat(r2.lo))),
        rat_le(rat_add(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi)),
    ensures
        a.add(b).wf(),
        !a.add(b).below(real_dy(lo)),
        !a.add(b).above(real_dy(hi)),
{
    lemma_add(a, b);
    lemma_cut_in_range_iff(a, real_dy(r1.lo), real_dy(r1.hi));
    lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(r1.lo));
    cut_proofs::lemma_point(real_dy(r1.hi));
    cut_proofs::lemma_point(real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    lemma_add_points(real_dy(r1.lo), real_dy(r2.lo));
    lemma_add_points(real_dy(r1.hi), real_dy(r2.hi));
    lemma_add_order(Cut::point(real_dy(r1.lo)), a, Cut::point(real_dy(r2.lo)));
    lemma_add_order(Cut::point(real_dy(r2.lo)), b, a);
    lemma_add(Cut::point(real_dy(r2.lo)), a);
    lemma_add(b, a);
    lemma_add_order(a, Cut::point(real_dy(r1.hi)), b);
    lemma_add_order(b, Cut::point(real_dy(r2.hi)), Cut::point(real_dy(r1.hi)));
    lemma_add(b, Cut::point(real_dy(r1.hi)));
    lemma_add(Cut::point(real_dy(r2.hi)), Cut::point(real_dy(r1.hi)));
    lemma_rat_add_real(dy_to_rat(r1.lo), dy_to_rat(r2.lo));
    lemma_rat_add_real(dy_to_rat(r1.hi), dy_to_rat(r2.hi));
    lemma_rat_le_real(dy_to_rat(lo), rat_add(dy_to_rat(r1.lo), dy_to_rat(r2.lo)));
    lemma_rat_le_real(rat_add(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi));
    limits_proofs::lemma_point_order(real_dy(lo), real_dy(r1.lo) + real_dy(r2.lo));
    limits_proofs::lemma_point_order(real_dy(r1.hi) + real_dy(r2.hi), real_dy(hi));
    lemma_cut_in_range_iff(a.add(b), real_dy(lo), real_dy(hi));
}

pub(crate) proof fn lemma_cut_neg_le(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.le(y),
    ensures
        y.neg().le(x.neg()),
{
    lemma_neg(x);
    lemma_neg(y);
    assert forall|q: real| y.neg().above(q) implies x.neg().above(q) by {
        lemma_neg_order(y, q);
        lemma_neg_order(x, q);
        assert(y.below(-q));
        let r = choose|r: real| r < -q && !y.above(r);
        assert(!x.above(r));
        assert(x.below(-q));
    };
}

proof fn lemma_cut_interval_sub(
    a: Cut,
    b: Cut,
    r1: CoreValueRange,
    r2: CoreValueRange,
    lo: CoreDy,
    hi: CoreDy,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(real_dy(r1.lo)),
        !a.above(real_dy(r1.hi)),
        !b.below(real_dy(r2.lo)),
        !b.above(real_dy(r2.hi)),
        rat_le(dy_to_rat(lo), rat_sub(dy_to_rat(r1.lo), dy_to_rat(r2.hi))),
        rat_le(rat_sub(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi)),
    ensures
        a.sub(b).wf(),
        !a.sub(b).below(real_dy(lo)),
        !a.sub(b).above(real_dy(hi)),
{
    lemma_sub(a, b);
    lemma_neg(b);
    lemma_cut_in_range_iff(a, real_dy(r1.lo), real_dy(r1.hi));
    lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
    cut_proofs::lemma_point(real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r2.hi));
    lemma_add_points(real_dy(r2.lo), 0real);
    lemma_add_points(real_dy(r2.hi), 0real);
    lemma_cut_neg_le(Cut::point(real_dy(r2.lo)), b);
    lemma_cut_neg_le(b, Cut::point(real_dy(r2.hi)));
    cut_proofs::lemma_point(-real_dy(r2.hi));
    cut_proofs::lemma_point(-real_dy(r2.lo));
    lemma_cut_in_range_iff(b.neg(), -real_dy(r2.hi), -real_dy(r2.lo));
    cut_proofs::lemma_point(real_dy(r1.lo));
    cut_proofs::lemma_point(real_dy(r1.hi));
    lemma_add_points(real_dy(r1.lo), -real_dy(r2.hi));
    lemma_add_points(real_dy(r1.hi), -real_dy(r2.lo));
    lemma_add_order(Cut::point(real_dy(r1.lo)), a, Cut::point(-real_dy(r2.hi)));
    lemma_add_order(Cut::point(-real_dy(r2.hi)), b.neg(), a);
    lemma_add(Cut::point(-real_dy(r2.hi)), a);
    lemma_add(b.neg(), a);
    lemma_add_order(a, Cut::point(real_dy(r1.hi)), b.neg());
    lemma_add_order(b.neg(), Cut::point(-real_dy(r2.lo)), Cut::point(real_dy(r1.hi)));
    lemma_add(b.neg(), Cut::point(real_dy(r1.hi)));
    lemma_add(Cut::point(-real_dy(r2.lo)), Cut::point(real_dy(r1.hi)));
    lemma_rat_sub_real(dy_to_rat(r1.lo), dy_to_rat(r2.hi));
    lemma_rat_sub_real(dy_to_rat(r1.hi), dy_to_rat(r2.lo));
    lemma_rat_le_real(dy_to_rat(lo), rat_sub(dy_to_rat(r1.lo), dy_to_rat(r2.hi)));
    lemma_rat_le_real(rat_sub(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    limits_proofs::lemma_point_order(real_dy(lo), real_dy(r1.lo) - real_dy(r2.hi));
    limits_proofs::lemma_point_order(real_dy(r1.hi) - real_dy(r2.lo), real_dy(hi));
    lemma_cut_in_range_iff(a.sub(b), real_dy(lo), real_dy(hi));
}

pub(crate) proof fn lemma_cut_mul_endpoints(
    a: Cut,
    b: Cut,
    a_lo: real,
    a_hi: real,
    b_lo: real,
    b_hi: real,
    lo: real,
    hi: real,
)
    requires
        a.wf(),
        b.wf(),
        !a.below(a_lo),
        !a.above(a_hi),
        !b.below(b_lo),
        !b.above(b_hi),
        lo <= a_lo * b_lo && lo <= a_lo * b_hi && lo <= a_hi * b_lo && lo <= a_hi * b_hi,
        a_lo * b_lo <= hi && a_lo * b_hi <= hi && a_hi * b_lo <= hi && a_hi * b_hi <= hi,
    ensures
        a.mul(b).wf(),
        !a.mul(b).below(lo),
        !a.mul(b).above(hi),
{
    lemma_mul(a, b);
    lemma_cut_in_range_iff(a, a_lo, a_hi);
    lemma_cut_in_range_iff(b, b_lo, b_hi);
    cut_proofs::lemma_point(a_lo);
    cut_proofs::lemma_point(a_hi);
    cut_proofs::lemma_point(b_lo);
    cut_proofs::lemma_point(b_hi);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    cut_proofs::lemma_point(0real);
    // Case-split on the signs of `a` and `b` using `lemma_mul_order` on nonnegative factors.
    if b.nonnegative() {
        lemma_mul_order(Cut::point(a_lo), a, b);
        lemma_mul_order(a, Cut::point(a_hi), b);
    } else {
        lemma_neg(b);
        cut_proofs::lemma_order(Cut::point(0real), b);
        lemma_sub_order(Cut::point(0real), b);
        lemma_add(Cut::point(0real), b.neg());
        lemma_add_zero(b.neg());
        assert(Cut::point(0real).sub(b) == b.neg());
        assert(b.neg().nonnegative());
        lemma_mul_order(Cut::point(a_lo), a, b.neg());
        lemma_mul_order(a, Cut::point(a_hi), b.neg());
        lemma_mul(Cut::point(a_lo), b);
        lemma_mul(Cut::point(a_hi), b);
        lemma_mul_neg(Cut::point(a_lo), b);
        lemma_mul_neg(a, b);
        lemma_mul_neg(Cut::point(a_hi), b);
        lemma_neg(Cut::point(a_lo).mul(b));
        lemma_neg(a.mul(b));
        lemma_neg(Cut::point(a_hi).mul(b));
        lemma_cut_neg_le(Cut::point(a_lo).mul(b).neg(), a.mul(b).neg());
        lemma_cut_neg_le(a.mul(b).neg(), Cut::point(a_hi).mul(b).neg());
    }
    // Now `a*b` lies between `Cut::point(a_lo)*b` and `Cut::point(a_hi)*b`.
    // Each of those lies between the 4 products `a_i * b_j`.
    lemma_mul_point_bounds(a_lo, b, b_lo, b_hi, lo, hi);
    lemma_mul_point_bounds(a_hi, b, b_lo, b_hi, lo, hi);
    lemma_cut_in_range_iff(a.mul(b), lo, hi);
}

proof fn lemma_mul_point_bounds(c: real, b: Cut, b_lo: real, b_hi: real, lo: real, hi: real)
    requires
        b.wf(),
        !b.below(b_lo),
        !b.above(b_hi),
        lo <= c * b_lo && lo <= c * b_hi,
        c * b_lo <= hi && c * b_hi <= hi,
    ensures
        Cut::point(lo).le(Cut::point(c).mul(b)),
        Cut::point(c).mul(b).le(Cut::point(hi)),
{
    lemma_cut_in_range_iff(b, b_lo, b_hi);
    cut_proofs::lemma_point(c);
    cut_proofs::lemma_point(b_lo);
    cut_proofs::lemma_point(b_hi);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(hi);
    lemma_mul(Cut::point(c), b);
    lemma_mul_points(c, b_lo);
    lemma_mul_points(c, b_hi);
    if c >= 0real {
        assert(Cut::point(c).nonnegative());
        lemma_mul_order(Cut::point(b_lo), b, Cut::point(c));
        lemma_mul_order(b, Cut::point(b_hi), Cut::point(c));
        lemma_mul(Cut::point(b_lo), Cut::point(c));
        lemma_mul(Cut::point(b_hi), Cut::point(c));
        limits_proofs::lemma_point_order(lo, c * b_lo);
        limits_proofs::lemma_point_order(c * b_hi, hi);
    } else {
        cut_proofs::lemma_point(-c);
        assert(Cut::point(-c).nonnegative());
        lemma_add_points(c, 0real);
        assert(Cut::point(c).neg() == Cut::point(-c));
        lemma_mul_order(Cut::point(b_lo), b, Cut::point(-c));
        lemma_mul_order(b, Cut::point(b_hi), Cut::point(-c));
        lemma_mul(Cut::point(b_lo), Cut::point(-c));
        lemma_mul(Cut::point(b_hi), Cut::point(-c));
        lemma_mul(b, Cut::point(-c));
        lemma_mul(Cut::point(c), Cut::point(b_lo));
        lemma_mul(Cut::point(c), Cut::point(b_hi));
        lemma_mul_neg(Cut::point(c), b);
        lemma_mul_neg(Cut::point(c), Cut::point(b_lo));
        lemma_mul_neg(Cut::point(c), Cut::point(b_hi));
        lemma_neg(Cut::point(c).mul(b));
        lemma_neg(Cut::point(c).mul(Cut::point(b_lo)));
        lemma_neg(Cut::point(c).mul(Cut::point(b_hi)));
        lemma_cut_neg_le(Cut::point(c).mul(Cut::point(b_lo)).neg(), Cut::point(c).mul(b).neg());
        lemma_cut_neg_le(Cut::point(c).mul(b).neg(), Cut::point(c).mul(Cut::point(b_hi)).neg());
        limits_proofs::lemma_point_order(lo, c * b_hi);
        limits_proofs::lemma_point_order(c * b_lo, hi);
    }
}

fn interval_add(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.add(b).wf() && !a.add(b).below(real_dy(r.lo)) && !a.add(b).above(real_dy(r.hi))
            },
{
    let lo = dy_add_down(r1.lo, r2.lo)?;
    let hi = dy_add_up(r1.hi, r2.hi)?;
    proof {
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.add(b).wf() && !a.add(b).below(real_dy(lo))
            && !a.add(b).above(real_dy(hi)) by {
            lemma_cut_interval_add(a, b, r1, r2, lo, hi);
        };
    }
    Some(CoreValueRange { lo, hi })
}

fn interval_sub(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.sub(b).wf() && !a.sub(b).below(real_dy(r.lo)) && !a.sub(b).above(real_dy(r.hi))
            },
{
    let lo = dy_sub_down(r1.lo, r2.hi)?;
    let hi = dy_sub_up(r1.hi, r2.lo)?;
    proof {
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.sub(b).wf() && !a.sub(b).below(real_dy(lo))
            && !a.sub(b).above(real_dy(hi)) by {
            lemma_cut_interval_sub(a, b, r1, r2, lo, hi);
        };
    }
    Some(CoreValueRange { lo, hi })
}

fn interval_mul(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) ==> {
                let r = out->Some_0;
                a.mul(b).wf() && !a.mul(b).below(real_dy(r.lo)) && !a.mul(b).above(real_dy(r.hi))
            },
{
    let p1_lo = dy_mul_down(r1.lo, r2.lo)?;
    let p2_lo = dy_mul_down(r1.lo, r2.hi)?;
    let p3_lo = dy_mul_down(r1.hi, r2.lo)?;
    let p4_lo = dy_mul_down(r1.hi, r2.hi)?;
    let lo12 = dy_min(p1_lo, p2_lo);
    let lo34 = dy_min(p3_lo, p4_lo);
    let lo = dy_min(lo12, lo34);
    let p1_hi = dy_mul_up(r1.lo, r2.lo)?;
    let p2_hi = dy_mul_up(r1.lo, r2.hi)?;
    let p3_hi = dy_mul_up(r1.hi, r2.lo)?;
    let p4_hi = dy_mul_up(r1.hi, r2.hi)?;
    let hi12 = dy_max(p1_hi, p2_hi);
    let hi34 = dy_max(p3_hi, p4_hi);
    let hi = dy_max(hi12, hi34);
    proof {
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p1_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p1_lo),
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo12), dy_to_rat(p2_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p2_lo),
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p3_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p3_lo),
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)),
        );
        lemma_rat_le_trans(dy_to_rat(lo), dy_to_rat(lo34), dy_to_rat(p4_lo));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            dy_to_rat(p4_lo),
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)),
        );
        lemma_rat_le_trans(dy_to_rat(p1_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)),
            dy_to_rat(p1_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p2_hi), dy_to_rat(hi12), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)),
            dy_to_rat(p2_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p3_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)),
            dy_to_rat(p3_hi),
            dy_to_rat(hi),
        );
        lemma_rat_le_trans(dy_to_rat(p4_hi), dy_to_rat(hi34), dy_to_rat(hi));
        lemma_rat_le_trans(
            rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)),
            dy_to_rat(p4_hi),
            dy_to_rat(hi),
        );
        lemma_rat_mul_real(dy_to_rat(r1.lo), dy_to_rat(r2.lo));
        lemma_rat_mul_real(dy_to_rat(r1.lo), dy_to_rat(r2.hi));
        lemma_rat_mul_real(dy_to_rat(r1.hi), dy_to_rat(r2.lo));
        lemma_rat_mul_real(dy_to_rat(r1.hi), dy_to_rat(r2.hi));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)));
        lemma_rat_le_real(dy_to_rat(lo), rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.lo), dy_to_rat(r2.hi)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.lo)), dy_to_rat(hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(r1.hi), dy_to_rat(r2.hi)), dy_to_rat(hi));
        assert forall|a: Cut, b: Cut|
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies a.mul(b).wf() && !a.mul(b).below(real_dy(lo))
            && !a.mul(b).above(real_dy(hi)) by {
            lemma_cut_mul_endpoints(
                a,
                b,
                real_dy(r1.lo),
                real_dy(r1.hi),
                real_dy(r2.lo),
                real_dy(r2.hi),
                real_dy(lo),
                real_dy(hi),
            );
        };
    }
    Some(CoreValueRange { lo, hi })
}

/// Divide interval `r1` by a strictly positive interval `r2` (`0 < r2.lo <= r2.hi`).
fn interval_div_pos(r1: CoreValueRange, r2: CoreValueRange) -> (out: Option<CoreValueRange>)
    ensures
        out is Some ==> {
            &&& rat_lt(rat_zero(), dy_to_rat(r2.lo))
            &&& forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> {
                    let r = out->Some_0;
                    b != Cut::point(0real) && a.div(b).wf() && !a.div(b).below(real_dy(r.lo))
                        && !a.div(b).above(real_dy(r.hi))
                }
        },
{
    let zero = core_dy_zero();
    let one = core_dy_one();
    if !dy_lt(zero, r2.lo) || !dy_le(r2.lo, r2.hi) {
        return None;
    }
    let inv_lo = dy_div_down(one, r2.hi)?;
    let inv_hi = dy_div_up(one, r2.lo)?;
    let inv_r = CoreValueRange { lo: inv_lo, hi: inv_hi };
    let res = interval_mul(r1, inv_r)?;
    proof {
        lemma_dy_zero_one_rat();
        lemma_dy_lt_real(zero, r2.lo);
        lemma_dy_le_real(r2.lo, r2.hi);
        lemma_real_dy_mul_two(0, 0);
        lemma_rat_mul_real(dy_to_rat(inv_lo), dy_to_rat(r2.hi));
        lemma_rat_le_real(rat_mul(dy_to_rat(inv_lo), dy_to_rat(r2.hi)), rat_one());
        lemma_rat_mul_real(dy_to_rat(inv_hi), dy_to_rat(r2.lo));
        lemma_rat_le_real(rat_one(), rat_mul(dy_to_rat(inv_hi), dy_to_rat(r2.lo)));
        assert(real_dy(inv_lo) * real_dy(r2.hi) <= 1real);
        assert(1real <= real_dy(inv_hi) * real_dy(r2.lo));
        assert forall|a: Cut, b: Cut|
            #![trigger a.wf(), b.wf()]
            a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi)) && !b.below(
                real_dy(r2.lo),
            ) && !b.above(real_dy(r2.hi)) implies b != Cut::point(0real) && a.div(b).wf() && !a.div(
            b,
        ).below(real_dy(res.lo)) && !a.div(b).above(real_dy(res.hi)) by {
            lemma_cut_in_range_iff(b, real_dy(r2.lo), real_dy(r2.hi));
            cut_proofs::lemma_point(real_dy(r2.lo));
            cut_proofs::lemma_point(0real);
            assert(Cut::point(real_dy(r2.lo)).above(0real));
            assert(b.above(0real));
            assert(b != Cut::point(0real));
            assert(b.nonnegative());
            lemma_reciprocal(b);
            reveal(Cut::div);
            assert(b.abs() == b);
            assert(a.div(b) == a.mul(b.reciprocal()));
            // Bound `b.reciprocal()` in `[inv_lo, inv_hi]`.
            lemma_inverse_order(b, real_dy(r2.hi));
            lemma_inverse_order(b, real_dy(r2.lo));
            assert(real_dy(inv_lo) <= 1real / real_dy(r2.hi)) by (nonlinear_arith)
                requires
                    real_dy(r2.hi) > 0real,
                    real_dy(inv_lo) * real_dy(r2.hi) <= 1real,
            ;
            assert(1real / real_dy(r2.lo) <= real_dy(inv_hi)) by (nonlinear_arith)
                requires
                    real_dy(r2.lo) > 0real,
                    1real <= real_dy(inv_hi) * real_dy(r2.lo),
            ;
            assert(!b.reciprocal().below(real_dy(inv_lo))) by {
                if b.reciprocal().below(real_dy(inv_lo)) {
                    let r = choose|r: real| r < real_dy(inv_lo) && !b.reciprocal().above(r);
                    assert(r < 1real / real_dy(r2.hi) && !b.reciprocal().above(r));
                    assert(b.reciprocal().below(1real / real_dy(r2.hi)));
                }
            };
            assert(!b.reciprocal().above(real_dy(inv_hi))) by {
                if b.reciprocal().above(real_dy(inv_hi)) {
                    if 1real / real_dy(r2.lo) < real_dy(inv_hi) {
                        assert(b.reciprocal().above(1real / real_dy(r2.lo)));
                    }
                }
            };
            assert(a.mul(b.reciprocal()).wf());
            assert(!a.mul(b.reciprocal()).below(real_dy(res.lo)));
            assert(!a.mul(b.reciprocal()).above(real_dy(res.hi)));
        };
    }
    Some(res)
}

proof fn lemma_eval_val_matches_point(d: CoreDy)
    ensures
        eval_val_matches(
            EvalVal::Real(CoreValueRange { lo: d, hi: d }),
            Value::Real(exact(real_dy(d))),
        ),
{
    let x = real_dy(d);
    cut_proofs::lemma_point(x);
    cut_proofs::lemma_point(abs(x));
    lemma_abs_point(x);
    limits_proofs::lemma_point_order(abs(x), abs(x));
    limits_proofs::lemma_endpoints(Cut::point(x), x);
}

fn eval_interval_leaf(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &Vec<EvalVal>,
    e: ValueId,
    op: Expr,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == op,
        w.wf(ref_spec),
        matches!(
            op,
            Expr::BoolLit { .. }
                | Expr::IntLit { .. }
                | Expr::RealLit { .. }
                | Expr::Dim { .. }
                | Expr::Scalar { .. }
                | Expr::Coord { .. }
                | Expr::Local { .. }
                | Expr::Length { .. }
        ),
    ensures
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(ev_locals@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
{
    match op {
        Expr::BoolLit { bool_val } => Some(EvalVal::Bool(bool_val)),
        Expr::IntLit { int_val } => Some(EvalVal::Int(int_val as i128)),
        Expr::RealLit { real_val } => {
            proof {
                lemma_eval_val_matches_point(real_val);
            }
            Some(EvalVal::Real(CoreValueRange { lo: real_val, hi: real_val }))
        },
        Expr::Dim { id } => {
            if (id as usize) < w.dims.len() {
                Some(EvalVal::Int(w.dims[id as usize] as i128))
            } else {
                None
            }
        },
        Expr::Scalar { id } => {
            let si = id as usize;
            if si >= w.scalars.len() {
                return None;
            }
            let sc = ref_spec.domain.scalars[si];
            let (_, val) = w.scalars[si];
            if is_integer_storage(sc.dtype) {
                None
            } else {
                proof {
                    lemma_eval_val_matches_point(val);
                }
                Some(EvalVal::Real(CoreValueRange { lo: val, hi: val }))
            }
        },
        Expr::Coord { axis } => {
            if (axis as usize) < coords.len() {
                Some(EvalVal::Int(coords[axis as usize] as i128))
            } else {
                None
            }
        },
        Expr::Local { depth } => {
            let d = depth as usize;
            if d < ev_locals.len() {
                let res_v = ev_locals[ev_locals.len() - 1 - d];
                proof {
                    assert forall|locals: Seq<Value>|
                        eval_locals_match(ev_locals@, locals) implies eval_val_matches(
                        res_v,
                        locals[d as int],
                    ) by {
                        assert(ev_locals@[ev_locals@.len() - 1 - (d as int)] == res_v);
                    };
                }
                Some(res_v)
            } else {
                None
            }
        },
        Expr::Length { buf, axis } => {
            let b = buf as usize;
            let a = axis as usize;
            if b < ref_spec.domain.buffers.len() && a < ref_spec.domain.buffers[b].shape.len() {
                let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[b].shape)?;
                Some(EvalVal::Int(sh[a] as i128))
            } else {
                None
            }
        },
        _ => None,
    }
}

fn eval_interval_read(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    buf: u32,
    index: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Read { buf, index }),
        before(index, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let b = buf as usize;
    if b >= ref_spec.domain.buffers.len()
        || !matches!(ref_spec.effects.access[b], Access::In | Access::InOut) || is_integer_storage(
        ref_spec.domain.buffers[b].dtype,
    ) {
        return None;
    }
    let Some(EvalVal::Int(idx)) = eval_interval_node(
        ref_spec,
        nodes,
        w,
        coords,
        ev_locals,
        index,
    ) else {
        return None;
    };
    if idx < 0 {
        return None;
    }
    let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[b].shape)?;
    // Compute total size and check `0 <= idx < size` + recover `p[0]`.
    if sh.len() == 1 {
        if (idx as u128) >= (sh[0] as u128) {
            return None;
        }
        let val = match w.buffers[b] {
            BufPattern::Const { val, .. } => val,
            BufPattern::Axis0Two { val0, val1, .. } => if idx == 0 {
                val0
            } else {
                val1
            },
        };
        proof {
            let inp = w.to_input_state(ref_spec);
            let s = shape(ref_spec.domain.buffers@[b as int].shape@, inp.dims);
            assert(s.len() == 1 && s[0] == sh@[0] as int);
            assert(s.skip(1).len() == 0 && size(s.skip(1)) == 1nat);
            assert(size(s) == (s[0] as nat) * 1nat);
            lemma_small_mod(idx as nat, s[0] as nat);
            assert(s.skip(0int + 1) =~= s.skip(1));
            assert((idx as int) / 1 == idx as int);
            assert(coord(s, idx as int) =~= seq![idx as int]);
            assert(inside(s, coord(s, idx as int)));
            lemma_eval_val_matches_point(val);
        }
        return Some(EvalVal::Real(CoreValueRange { lo: val, hi: val }));
    }
    if sh.len() == 2 {
        let d0 = sh[0] as u128;
        let d1 = sh[1] as u128;
        let total = d0.checked_mul(d1)?;
        if (idx as u128) >= total {
            return None;
        }
        let row = (idx as u128) / d1;
        let col = (idx as u128) % d1;
        let val = match w.buffers[b] {
            BufPattern::Const { val, .. } => val,
            BufPattern::Axis0Two { val0, val1, .. } => if row == 0 {
                val0
            } else {
                val1
            },
        };
        proof {
            let inp = w.to_input_state(ref_spec);
            let s = shape(ref_spec.domain.buffers@[b as int].shape@, inp.dims);
            assert(s.len() == 2 && s[0] == sh@[0] as int && s[1] == sh@[1] as int);
            let s1 = s.skip(1);
            assert(s1.len() == 1 && s1[0] == s[1]);
            assert(s1.skip(1).len() == 0 && size(s1.skip(1)) == 1nat);
            assert(s.skip(2).len() == 0 && size(s.skip(2)) == 1nat);
            assert(size(s1) == (s1[0] as nat) * size(s1.skip(1)));
            assert(size(s.skip(1)) == s[1] as nat);
            assert(size(s) == (s[0] as nat) * (s[1] as nat));
            let p = coord(s, idx as int);
            lemma_fundamental_div_mod(idx as int, s[1]);
            assert((idx as int) / s[1] == row as int);
            assert(0 <= row < d0) by (nonlinear_arith)
                requires
                    0 <= idx < d0 * d1,
                    d1 > 0,
                    row == (idx as u128) / d1,
            ;
            lemma_small_mod(row as nat, s[0] as nat);
            assert(p[0] == row as int);
            assert(0 <= p[0] < s[0]);
            assert(s.skip(1int + 1) =~= s.skip(2));
            assert((idx as int) / 1 == idx as int);
            assert(p[1] == col as int);
            assert(0 <= p[1] < s[1]);
            assert(inside(s, p));
            lemma_eval_val_matches_point(val);
        }
        return Some(EvalVal::Real(CoreValueRange { lo: val, hi: val }));
    }
    None
}

proof fn lemma_eval_unary_neg_sound(v: Value, r: CoreValueRange, lo: CoreDy, hi: CoreDy)
    requires
        eval_val_matches(EvalVal::Real(r), v),
        rat_le(dy_to_rat(lo), rat_sub(dy_to_rat(CoreDy { m: 0, e: 0 }), dy_to_rat(r.hi))),
        rat_le(rat_sub(dy_to_rat(CoreDy { m: 0, e: 0 }), dy_to_rat(r.lo)), dy_to_rat(hi)),
    ensures
        eval_val_matches(EvalVal::Real(CoreValueRange { lo, hi }), eval_unary(UnaryOp::Neg, v)),
{
    let z = CoreDy { m: 0, e: 0 };
    cut_proofs::lemma_point(0real);
    lemma_real_dy_mul_two(0, 0);
    match v {
        Value::Real(n) => {
            cut_proofs::lemma_point(n.x);
            cut_proofs::lemma_point(-n.x);
            cut_proofs::lemma_point(n.mag);
            lemma_abs_point(-n.x);
            lemma_abs_point(n.x);
            limits_proofs::lemma_point_order(abs(-n.x), n.mag);
            lemma_add_points(n.x, 0real);
            assert(Cut::point(-n.x) == Cut::point(n.x).neg());
            lemma_cut_interval_sub(
                Cut::point(0real),
                Cut::point(n.x),
                CoreValueRange { lo: z, hi: z },
                r,
                lo,
                hi,
            );
            lemma_neg(Cut::point(n.x));
            lemma_add_zero(Cut::point(n.x).neg());
            lemma_add(Cut::point(0real), Cut::point(n.x).neg());
        },
        Value::Completed(q) => {
            lemma_neg(q.x);
            lemma_abs(q.x);
            let qout = Quantity { x: q.x.neg(), mag: q.mag };
            quantity_proofs::lemma_value(qout);
            lemma_cut_interval_sub(
                Cut::point(0real),
                q.x,
                CoreValueRange { lo: z, hi: z },
                r,
                lo,
                hi,
            );
            lemma_add_zero(q.x.neg());
            lemma_add(Cut::point(0real), q.x.neg());
        },
        _ => {},
    }
}

proof fn lemma_eval_unary_rsqrt_sound(v: Value, r: CoreValueRange, out_r: CoreValueRange)
    requires
        eval_val_matches(EvalVal::Real(r), v),
        real_dy(r.lo) > 0real,
        forall|x: Cut|
            x.wf() && !x.below(real_dy(r.lo)) && !x.above(real_dy(r.hi)) ==> {
                let y = Cut::point(1real).div(x.sqrt());
                &&& y.wf()
                &&& !y.below(real_dy(out_r.lo))
                &&& !y.above(real_dy(out_r.hi))
            },
    ensures
        eval_val_matches(EvalVal::Real(out_r), eval_unary(UnaryOp::Rsqrt, v)),
{
    if let Some(q) = Quantity::read(v) {
        lemma_cut_in_range_iff(q.x, real_dy(r.lo), real_dy(r.hi));
        cut_proofs::lemma_point(real_dy(r.lo));
        assert(Cut::point(real_dy(r.lo)).above(0real));
        assert(q.x.above(0real));
        let y = Cut::point(1real).div(q.x.sqrt());
        let qout = Quantity::exact(y);
        lemma_abs(y);
        quantity_proofs::lemma_value(qout);
    }
}

fn eval_interval_unary(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    unary_op: UnaryOp,
    arg: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Unary { unary_op, arg }),
        before(arg, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let av = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, arg)?;
    match (unary_op, av) {
        (UnaryOp::Neg, EvalVal::Real(r)) => {
            let z = core_dy_zero();
            let lo = dy_sub_down(z, r.hi)?;
            let hi = dy_sub_up(z, r.lo)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(CoreValueRange { lo, hi }),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let v = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &arg,
                    );
                    lemma_eval_unary_neg_sound(v, r, lo, hi);
                };
            }
            Some(EvalVal::Real(CoreValueRange { lo, hi }))
        },
        (UnaryOp::ToReal, EvalVal::Int(i)) if i >= i64::MIN as i128 && i <= i64::MAX as i128 => {
            let d = core_dy_from_int(i as i64);
            proof {
                lemma2_to64();
                lemma_real_dy_mul_two(i, 0);
                assert(d == (CoreDy { m: i, e: 0 }));
                assert(two(0) == 1real);
                assert(real_dy(d) == i as real) by (nonlinear_arith)
                    requires
                        real_dy(d) == (i as real) * 1real,
                ;
                lemma_eval_val_matches_point(d);
            }
            Some(EvalVal::Real(CoreValueRange { lo: d, hi: d }))
        },
        (UnaryOp::Rsqrt, EvalVal::Real(r)) => {
            let z = core_dy_zero();
            if !dy_lt(z, r.lo) || !dy_le(r.lo, r.hi) {
                return None;
            }
            let out_r = dy_rsqrt_interval(r.lo, r.hi)?;
            proof {
                lemma_dy_lt_real(z, r.lo);
                lemma_real_dy_mul_two(0, 0);
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let v = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &arg,
                    );
                    lemma_eval_unary_rsqrt_sound(v, r, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        _ => None,
    }
}

proof fn lemma_eval_binary_real_sound(
    op: BinaryOp,
    vl: Value,
    vr: Value,
    r1: CoreValueRange,
    r2: CoreValueRange,
    out_r: CoreValueRange,
)
    requires
        eval_val_matches(EvalVal::Real(r1), vl),
        eval_val_matches(EvalVal::Real(r2), vr),
        match op {
            BinaryOp::Add => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.add(b).wf()
                    && !a.add(b).below(real_dy(out_r.lo)) && !a.add(b).above(real_dy(out_r.hi)),
            BinaryOp::Sub => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.sub(b).wf()
                    && !a.sub(b).below(real_dy(out_r.lo)) && !a.sub(b).above(real_dy(out_r.hi)),
            BinaryOp::Mul => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> a.mul(b).wf()
                    && !a.mul(b).below(real_dy(out_r.lo)) && !a.mul(b).above(real_dy(out_r.hi)),
            BinaryOp::Div => forall|a: Cut, b: Cut|
                a.wf() && b.wf() && !a.below(real_dy(r1.lo)) && !a.above(real_dy(r1.hi))
                    && !b.below(real_dy(r2.lo)) && !b.above(real_dy(r2.hi)) ==> b != Cut::point(
                    0real,
                ) && a.div(b).wf() && !a.div(b).below(real_dy(out_r.lo)) && !a.div(b).above(
                    real_dy(out_r.hi),
                ),
            _ => false,
        },
    ensures
        eval_val_matches(EvalVal::Real(out_r), eval_binary(op, vl, vr)),
{
    let qa = Quantity::read(vl)->Some_0;
    let qb = Quantity::read(vr)->Some_0;
    agreement::lemma_binary(op, vl, vr);
    match op {
        BinaryOp::Add => lemma_eval_binary_real_add_valid(qa, qb),
        BinaryOp::Sub => lemma_eval_binary_real_sub_valid(qa, qb),
        BinaryOp::Mul => lemma_eval_binary_real_mul_valid(qa, qb),
        BinaryOp::Div => {
            lemma_div_bound(qa.x, qb.x, qa.mag);
            lemma_div(qa.x, qb.x);
            let qout = Quantity { x: qa.x.div(qb.x), mag: qa.mag.div(qb.x.abs()) };
            quantity_proofs::lemma_value(qout);
        },
        _ => {},
    }
}

fn eval_interval_binary(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    binary_op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Binary { binary_op, lhs, rhs }),
        before(lhs, e.node as int),
        before(rhs, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    let lv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, lhs)?;
    let rv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, rhs)?;
    match (binary_op, lv, rv) {
        (BinaryOp::Add, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_add(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::Sub, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_sub(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::Mul, EvalVal::Int(a), EvalVal::Int(b)) => match a.checked_mul(b) {
            Some(s) => Some(EvalVal::Int(s)),
            None => None,
        },
        (BinaryOp::Add, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_add(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Add, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Sub, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_sub(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Sub, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Mul, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_mul(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Mul, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        (BinaryOp::Div, EvalVal::Real(r1), EvalVal::Real(r2)) => {
            let out_r = interval_div_pos(r1, r2)?;
            proof {
                assert forall|locals: Seq<Value>|
                    eval_locals_match(old(ev_locals)@, locals) implies eval_val_matches(
                    EvalVal::Real(out_r),
                    eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &e,
                    ),
                ) by {
                    let vl = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &lhs,
                    );
                    let vr = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        &rhs,
                    );
                    lemma_eval_binary_real_sound(BinaryOp::Div, vl, vr, r1, r2, out_r);
                };
            }
            Some(EvalVal::Real(out_r))
        },
        _ => None,
    }
}

proof fn lemma_cut_triangle(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
    ensures
        a.add(b).abs().le(a.abs().add(b.abs())),
{
    lemma_abs(a);
    lemma_abs(b);
    lemma_add(a, b);
    lemma_add(a.abs(), b.abs());
    lemma_neg(a);
    lemma_neg(b);
    lemma_add(a.neg(), b.neg());
    // `a <= |a|`, `b <= |b|` => `a + b <= |a| + |b|`, and `-a <= |a|`, `-b <= |b|` => `-(a+b) <= |a|+|b|`.
    assert(a.le(a.abs()) && a.neg().le(a.abs())) by {
        cut_proofs::lemma_point(0real);
        if a.nonnegative() {
            lemma_add_zero(a.neg());
            lemma_sub_order(Cut::point(0real), a);
        } else {
            lemma_add_zero(a.neg());
            lemma_sub_order(Cut::point(0real), a);
            cut_proofs::lemma_order(Cut::point(0real), a);
        }
    };
    assert(b.le(b.abs()) && b.neg().le(b.abs())) by {
        cut_proofs::lemma_point(0real);
        if b.nonnegative() {
            lemma_add_zero(b.neg());
            lemma_sub_order(Cut::point(0real), b);
        } else {
            lemma_add_zero(b.neg());
            lemma_sub_order(Cut::point(0real), b);
            cut_proofs::lemma_order(Cut::point(0real), b);
        }
    };
    lemma_add_order(a, a.abs(), b);
    lemma_add_order(b, b.abs(), a.abs());
    lemma_add(b, a.abs());
    lemma_add(b.abs(), a.abs());
    lemma_add_order(a.neg(), a.abs(), b.neg());
    lemma_add_order(b.neg(), b.abs(), a.abs());
    lemma_add(b.neg(), a.abs());
    lemma_neg_add(a, b);
}

proof fn lemma_eval_binary_real_add_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.add(qb.x), mag: qa.mag.add(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_add(qa.x, qb.x);
    lemma_add(qa.mag, qb.mag);
    lemma_cut_triangle(qa.x, qb.x);
    lemma_abs(qa.x);
    lemma_abs(qb.x);
    lemma_add_order(qa.x.abs(), qa.mag, qb.x.abs());
    lemma_add_order(qb.x.abs(), qb.mag, qa.mag);
    lemma_add(qb.x.abs(), qa.mag);
    lemma_add(qb.mag, qa.mag);
    let q = Quantity { x: qa.x.add(qb.x), mag: qa.mag.add(qb.mag) };
    quantity_proofs::lemma_value(q);
}

proof fn lemma_eval_binary_real_sub_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.sub(qb.x), mag: qa.mag.add(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_neg(qb.x);
    lemma_abs(qb.x);
    lemma_eval_binary_real_add_valid(qa, Quantity { x: qb.x.neg(), mag: qb.mag });
}

proof fn lemma_eval_binary_real_mul_valid(qa: Quantity, qb: Quantity)
    requires
        qa.valid(),
        qb.valid(),
    ensures
        ({
            let q = Quantity { x: qa.x.mul(qb.x), mag: qa.mag.mul(qb.mag) };
            q.valid() && Quantity::read(q.value()) == Some(q)
        }),
{
    lemma_mul(qa.x, qb.x);
    lemma_mul(qa.mag, qb.mag);
    lemma_abs(qa.x);
    lemma_abs(qb.x);
    lemma_abs(qa.x.mul(qb.x));
    lemma_mul(qa.x.abs(), qb.x.abs());
    lemma_mul_neg(qa.x, qb.x);
    assert(qa.x.mul(qb.x).abs() == qa.x.abs().mul(qb.x.abs()));
    assert(qb.mag.nonnegative()) by {
        cut_proofs::lemma_point(0real);
        assert(Cut::point(0real).le(qb.x.abs()));
    };
    lemma_mul_order(qa.x.abs(), qa.mag, qb.x.abs());
    lemma_mul_order(qb.x.abs(), qb.mag, qa.mag);
    lemma_mul(qb.x.abs(), qa.mag);
    lemma_mul(qb.mag, qa.mag);
    let q = Quantity { x: qa.x.mul(qb.x), mag: qa.mag.mul(qb.mag) };
    quantity_proofs::lemma_value(q);
}

proof fn lemma_eval_val_matches_valid(ev: EvalVal, v: Value)
    requires
        eval_val_matches(ev, v),
    ensures
        value_valid(v),
{
    match ev {
        EvalVal::Bool(_) | EvalVal::Int(_) => {},
        EvalVal::Real(_) => match v {
            Value::Real(n) => {
                lemma_abs_point(n.x);
                limits_proofs::lemma_point_order(abs(n.x), n.mag);
            },
            Value::Completed(_) => {},
            _ => {},
        },
    }
}

proof fn lemma_push_local_match(orig_ev: Seq<EvalVal>, locals: Seq<Value>, ev: EvalVal, v: Value)
    requires
        eval_locals_match(orig_ev, locals),
        eval_val_matches(ev, v),
    ensures
        eval_locals_match(orig_ev.push(ev), seq![v] + locals),
{
    let ev2 = orig_ev.push(ev);
    let fr = seq![v] + locals;
    assert forall|d: int| 0 <= d < ev2.len() implies eval_val_matches(
        #[trigger] ev2[ev2.len() - 1 - d],
        fr[d],
    ) by {
        if d == 0 {
            assert(ev2[ev2.len() - 1] == ev);
            assert(fr[0] == v);
        } else {
            assert(ev2[ev2.len() - 1 - d] == orig_ev[orig_ev.len() - 1 - (d - 1)]);
            assert(fr[d] == locals[d - 1]);
        }
    };
}

fn eval_interval_reduce(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
    kind: ReduceKind,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        nodes@[e.node as int] == (Expr::Reduce { kind, lo, hi, body }),
        before(lo, e.node as int),
        before(hi, e.node as int),
        before(body, e.node as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 0nat,
{
    if !matches!(kind, ReduceKind::Sum) {
        return None;
    }
    let Some(EvalVal::Int(l)) = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, lo) else {
        return None;
    };
    let Some(EvalVal::Int(h)) = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, hi) else {
        return None;
    };
    if l >= h {
        return None;
    }
    let Some(span) = h.checked_sub(l) else {
        return None;
    };
    if span <= 0 || span > 4096 {
        return None;
    }
    let ghost orig_ev = ev_locals@;
    ev_locals.push(EvalVal::Int(l));
    let first_opt = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
    let _ = ev_locals.pop();
    assert(ev_locals@ =~= orig_ev);
    let Some(EvalVal::Real(acc)) = first_opt else {
        return None;
    };
    let mut cur: i128 = l + 1;
    let count: usize = span as usize;
    let mut terms: Vec<CoreValueRange> = Vec::with_capacity(count);
    terms.push(acc);
    proof {
        assert forall|locals: Seq<Value>|
            eval_locals_match(orig_ev, locals) implies eval_val_matches(
            EvalVal::Real(terms@[0]),
            eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            ),
        ) by {
            lemma_push_local_match(orig_ev, locals, EvalVal::Int(l), Value::Int(l as int));
        };
    }
    while cur < h
        invariant
            well_formed(ref_spec),
            graph_ordered(nodes@),
            before(body, e.node as int),
            before(e, nodes@.len() as int),
            w.wf(ref_spec),
            ev_locals@ == orig_ev,
            orig_ev == old(ev_locals)@,
            l < cur <= h,
            h - l == span,
            0 < span <= 4096,
            terms.len() == (cur - l) as usize,
            forall|k: int|
                0 <= k < terms@.len() ==> forall|locals: Seq<Value>|
                    eval_locals_match(orig_ev, locals) ==> eval_val_matches(
                        EvalVal::Real(#[trigger] terms@[k]),
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            seq![Value::Int(l as int + k)] + locals,
                            &body,
                        ),
                    ),
        decreases h - cur,
    {
        ev_locals.push(EvalVal::Int(cur));
        let t_opt = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
        let _ = ev_locals.pop();
        assert(ev_locals@ =~= orig_ev);
        let Some(EvalVal::Real(tr)) = t_opt else {
            return None;
        };
        proof {
            assert forall|locals: Seq<Value>|
                eval_locals_match(orig_ev, locals) implies eval_val_matches(
                EvalVal::Real(tr),
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    seq![Value::Int(cur as int)] + locals,
                    &body,
                ),
            ) by {
                lemma_push_local_match(orig_ev, locals, EvalVal::Int(cur), Value::Int(cur as int));
            };
        }
        terms.push(tr);
        cur += 1;
    }
    let mut sum_r = terms[0];
    proof {
        assert forall|locals: Seq<Value>| eval_locals_match(orig_ev, locals) implies {
            let first = eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            );
            value_valid(first) && eval_val_matches(
                EvalVal::Real(sum_r),
                eval_steps(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    l as int + 1,
                    first,
                ),
            )
        } by {
            let first = eval_node(
                ref_spec,
                nodes@,
                &w.to_input_state(ref_spec),
                coords_seq(coords@),
                seq![Value::Int(l as int)] + locals,
                &body,
            );
            assert(eval_val_matches(EvalVal::Real(terms@[0]), first));
            lemma_eval_val_matches_valid(EvalVal::Real(terms@[0]), first);
        };
    }
    let mut idx: usize = 1;
    while idx < terms.len()
        invariant
            ev_locals@ == orig_ev,
            orig_ev == old(ev_locals)@,
            1 <= idx <= terms.len(),
            0 < span <= 4096,
            terms.len() == span as usize,
            h - l == span,
            forall|k: int|
                0 <= k < terms@.len() ==> forall|locals: Seq<Value>|
                    eval_locals_match(orig_ev, locals) ==> eval_val_matches(
                        EvalVal::Real(#[trigger] terms@[k]),
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            seq![Value::Int(l as int + k)] + locals,
                            &body,
                        ),
                    ),
            forall|locals: Seq<Value>|
                eval_locals_match(orig_ev, locals) ==> {
                    let first = eval_node(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        seq![Value::Int(l as int)] + locals,
                        &body,
                    );
                    value_valid(first) && eval_val_matches(
                        EvalVal::Real(sum_r),
                        eval_steps(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            Some(ReduceKind::Sum),
                            body,
                            l as int + 1,
                            l as int + idx as int,
                            first,
                        ),
                    )
                },
        decreases terms.len() - idx,
    {
        let next_r = interval_add(sum_r, terms[idx])?;
        proof {
            assert forall|locals: Seq<Value>| eval_locals_match(orig_ev, locals) implies {
                let first = eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    seq![Value::Int(l as int)] + locals,
                    &body,
                );
                value_valid(first) && eval_val_matches(
                    EvalVal::Real(next_r),
                    eval_steps(
                        ref_spec,
                        nodes@,
                        &w.to_input_state(ref_spec),
                        coords_seq(coords@),
                        locals,
                        Some(ReduceKind::Sum),
                        body,
                        l as int + 1,
                        l as int + (idx + 1) as int,
                        first,
                    ),
                )
            } by {
                let inp = w.to_input_state(ref_spec);
                let first = eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    seq![Value::Int(l as int)] + locals,
                    &body,
                );
                lemma_eval_steps_snoc(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    locals,
                    ReduceKind::Sum,
                    body,
                    l as int + 1,
                    l as int + idx as int,
                    first,
                );
                let prev_v = eval_steps(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    locals,
                    Some(ReduceKind::Sum),
                    body,
                    l as int + 1,
                    l as int + idx as int,
                    first,
                );
                let term_v = eval_node(
                    ref_spec,
                    nodes@,
                    &inp,
                    coords_seq(coords@),
                    seq![Value::Int(l as int + idx as int)] + locals,
                    &body,
                );
                assert(eval_val_matches(EvalVal::Real(terms@[idx as int]), term_v));
                lemma_eval_val_matches_valid(EvalVal::Real(sum_r), prev_v);
                lemma_eval_val_matches_valid(EvalVal::Real(terms@[idx as int]), term_v);
                lemma_eval_binary_real_sound(
                    BinaryOp::Add,
                    prev_v,
                    term_v,
                    sum_r,
                    terms@[idx as int],
                    next_r,
                );
                lemma_eval_val_matches_valid(
                    EvalVal::Real(next_r),
                    eval_binary(BinaryOp::Add, prev_v, term_v),
                );
            };
        }
        sum_r = next_r;
        idx += 1;
    }
    Some(EvalVal::Real(sum_r))
}

proof fn lemma_eval_steps_snoc(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    kind: ReduceKind,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        i <= hi,
    ensures
        ({
            let prev = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc);
            let term = eval_node(s, nodes, inp, coords, seq![Value::Int(hi)] + locals, &step);
            let full = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi + 1, acc);
            value_valid(prev) && value_valid(term) && value_valid(combine_reduce(kind, prev, term))
                ==> full == combine_reduce(kind, prev, term)
        }),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let frame = seq![Value::Int(i)] + locals;
        let t = eval_node(s, nodes, inp, coords, frame, &step);
        if value_valid(t) {
            let next = combine_reduce(kind, acc, t);
            if value_valid(next) {
                lemma_eval_steps_snoc(s, nodes, inp, coords, locals, kind, step, i + 1, hi, next);
            } else {
                assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc)
                    == Value::Invalid);
            }
        } else {
            assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, i, hi, acc)
                == Value::Invalid);
        }
    } else {
        assert(i == hi);
        let prev = eval_steps(s, nodes, inp, coords, locals, Some(kind), step, hi, hi, acc);
        assert(prev == acc);
        let term = eval_node(s, nodes, inp, coords, seq![Value::Int(hi)] + locals, &step);
        if value_valid(prev) && value_valid(term) && value_valid(combine_reduce(kind, prev, term)) {
            let next = combine_reduce(kind, acc, term);
            assert(eval_steps(s, nodes, inp, coords, locals, Some(kind), step, hi + 1, hi + 1, next)
                == next);
        }
    }
}

pub(crate) fn eval_interval_node(
    ref_spec: &OpSpec,
    nodes: &Vec<Expr>,
    w: &WitnessInput,
    coords: &Vec<u64>,
    ev_locals: &mut Vec<EvalVal>,
    e: ValueId,
) -> (res: Option<EvalVal>)
    requires
        well_formed(ref_spec),
        graph_ordered(nodes@),
        before(e, nodes@.len() as int),
        w.wf(ref_spec),
    ensures
        final(ev_locals)@ == old(ev_locals)@,
        res is Some ==> forall|locals: Seq<Value>|
            eval_locals_match(old(ev_locals)@, locals) ==> eval_val_matches(
                res->Some_0,
                eval_node(
                    ref_spec,
                    nodes@,
                    &w.to_input_state(ref_spec),
                    coords_seq(coords@),
                    locals,
                    &e,
                ),
            ),
    decreases e.node, 1nat,
{
    let op = nodes[e.node as usize];
    assert(operands_before(op, e.node as int));
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => eval_interval_leaf(ref_spec, nodes, w, coords, ev_locals, e, op),
        Expr::Read { buf, index } => eval_interval_read(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            buf,
            index,
        ),
        Expr::Unary { unary_op, arg } => eval_interval_unary(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            unary_op,
            arg,
        ),
        Expr::Binary { binary_op, lhs, rhs } => eval_interval_binary(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            binary_op,
            lhs,
            rhs,
        ),
        Expr::Reduce { kind, lo, hi, body } => eval_interval_reduce(
            ref_spec,
            nodes,
            w,
            coords,
            ev_locals,
            e,
            kind,
            lo,
            hi,
            body,
        ),
        Expr::Let { value, body } => {
            let vv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, value)?;
            let ghost orig_ev = ev_locals@;
            ev_locals.push(vv);
            let bv = eval_interval_node(ref_spec, nodes, w, coords, ev_locals, body);
            let _ = ev_locals.pop();
            assert(ev_locals@ =~= orig_ev);
            if let Some(res_v) = bv {
                proof {
                    assert forall|locals: Seq<Value>|
                        eval_locals_match(orig_ev, locals) implies eval_val_matches(
                        res_v,
                        eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            &e,
                        ),
                    ) by {
                        let v_eval = eval_node(
                            ref_spec,
                            nodes@,
                            &w.to_input_state(ref_spec),
                            coords_seq(coords@),
                            locals,
                            &value,
                        );
                        lemma_eval_val_matches_valid(vv, v_eval);
                        lemma_push_local_match(orig_ev, locals, vv, v_eval);
                    };
                }
                Some(res_v)
            } else {
                None
            }
        },
        _ => None,
    }
}

// ============================================================================
// Verified Counterexample Synthesis & Refutation (`try_refute_mismatch`)
// ============================================================================
fn test_single_witness_at(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
    w: &WitnessInput,
    coord: &Vec<u64>,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
        w.wf(ref_spec),
        inside(
            buffer_shape(ref_spec, &w.to_input_state(ref_spec), ref_buf as int),
            coords_seq(coord@),
        ),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let mut locals_tmp: Vec<EvalVal> = Vec::new();
    let Some(EvalVal::Real(r_ref)) = eval_interval_node(
        ref_spec,
        &ref_spec.math.nodes,
        w,
        coord,
        &mut locals_tmp,
        ref_body,
    ) else {
        return None;
    };
    let Some(EvalVal::Real(r_cand)) = eval_interval_node(
        ref_spec,
        &composed.nodes,
        w,
        coord,
        &mut locals_tmp,
        cand_body,
    ) else {
        return None;
    };
    if dy_lt(r_ref.hi, r_cand.lo) || dy_lt(r_cand.hi, r_ref.lo) {
        proof {
            let inp = w.to_input_state(ref_spec);
            let p = coords_seq(coord@);
            assert(eval_locals_match(Seq::empty(), Seq::empty()));
            let v_ref = eval_expr(ref_spec, &inp, p, Seq::empty(), &ref_body);
            let v_cand = eval_node(ref_spec, composed.nodes@, &inp, p, Seq::empty(), &cand_body);
            if rat_lt(dy_to_rat(r_ref.hi), dy_to_rat(r_cand.lo)) {
                lemma_dy_lt_real(r_ref.hi, r_cand.lo);
            } else {
                lemma_dy_lt_real(r_cand.hi, r_ref.lo);
            }
            if let (Some(qr), Some(qc)) = (Quantity::read(v_ref), Quantity::read(v_cand)) {
                lemma_cut_disjoint_ranges(
                    qr.x,
                    qc.x,
                    real_dy(r_ref.lo),
                    real_dy(r_ref.hi),
                    real_dy(r_cand.lo),
                    real_dy(r_cand.hi),
                );
                assert(!value_agrees_exact(v_cand, v_ref));
            }
            if graph_ideal_satisfied(ref_spec, graph) {
                let final_mem = eval_graph_ideal(ref_spec, graph, &inp, graph.calls@.len() as int);
                let sh = buffer_shape(ref_spec, &inp, ref_buf as int);
                assert(slot_well_formed(ref_spec, graph, slot_sid as int));
                lemma_shape_eq(
                    graph.slots@[slot_sid as int].shape@,
                    ref_spec.domain.buffers@[ref_buf as int].shape@,
                    inp.dims,
                );
                reveal(slots_match_ideal_mem);
                assert(slot_expr_matches_ideal(
                    ref_spec,
                    composed.nodes@,
                    &inp,
                    composed.final_slots@[slot_sid as int],
                    (final_mem.tensors)(slot_sid as u32),
                    (final_mem.init)(slot_sid as u32),
                    slot_shape(ref_spec, graph, &inp, slot_sid as int),
                ));
                assert(((final_mem.tensors)(slot_sid as u32).at)(p) == v_cand);
                assert(value_agrees_exact(((final_mem.tensors)(slot_sid as u32).at)(p), v_ref));
                assert(false);
            }
        }
        let mut wc: Vec<u64> = Vec::with_capacity(coord.len());
        let mut i = 0;
        while i < coord.len()
            invariant
                i <= coord.len(),
            decreases coord.len() - i,
        {
            wc.push(coord[i]);
            i += 1;
        }
        return Some(
            GraphViolation::SemanticMismatch {
                ref_buf,
                is_state,
                diff,
                witness_coord: wc,
                ref_interval: r_ref,
                cand_interval: r_cand,
            },
        );
    }
    None
}

fn try_witness_coords(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
    w: &WitnessInput,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
        w.wf(ref_spec),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let sh = eval_shape_concrete(&w.dims, &ref_spec.domain.buffers[ref_buf as usize].shape)?;
    // Probe coordinate `[0, 0, ...]`, then `[0, 1]` and `[1, 0]` for rank-2 tensors.
    let mut c0: Vec<u64> = Vec::with_capacity(sh.len());
    let mut i = 0;
    while i < sh.len()
        invariant
            i <= sh.len(),
            c0.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] c0@[k]) == 0u64,
        decreases sh.len() - i,
    {
        c0.push(0);
        i += 1;
    }
    if let Some(v) = test_single_witness_at(
        ref_spec,
        graph,
        composed,
        ref_buf,
        is_state,
        slot_sid,
        ref_body,
        cand_body,
        diff,
        w,
        &c0,
    ) {
        return Some(v);
    }
    if sh.len() == 2 && sh[1] > 1 {
        let mut c01: Vec<u64> = Vec::with_capacity(2);
        c01.push(0);
        c01.push(1);
        if let Some(v) = test_single_witness_at(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            w,
            &c01,
        ) {
            return Some(v);
        }
    }
    if sh.len() == 2 && sh[0] > 1 {
        let mut c10: Vec<u64> = Vec::with_capacity(2);
        c10.push(1);
        c10.push(0);
        if let Some(v) = test_single_witness_at(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            w,
            &c10,
        ) {
            return Some(v);
        }
    }
    None
}

/// Synthesize concrete witnesses tailored to `diff` and try to refute ideal agreement.
pub(crate) fn try_refute_mismatch(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    composed: &ComposedGraph,
    ref_buf: u32,
    is_state: bool,
    slot_sid: usize,
    ref_body: ValueId,
    cand_body: ValueId,
    diff: DependencyDiff,
) -> (res: Option<GraphViolation>)
    requires
        graph_well_formed(ref_spec, graph),
        composed.matches_ideal(ref_spec, graph),
        (ref_buf as int) < ref_spec.domain.buffers@.len(),
        slot_sid < graph.slots@.len(),
        slot_ref_buf(graph.slots@[slot_sid as int].kind) == Some(ref_buf),
        graph.slots@[slot_sid as int].kind is ExternalOut
            || graph.slots@[slot_sid as int].kind is State,
        match ref_output_for_buf(ref_spec, ref_buf) {
            Some(o) => o.body == ref_body,
            None => false,
        },
        match composed.final_slots@[slot_sid as int] {
            Some(SlotExpr::Computed { body, .. }) => body == cand_body,
            _ => false,
        },
        before(ref_body, ref_spec.math.nodes@.len() as int),
        before(cand_body, composed.nodes@.len() as int),
    ensures
        res is Some ==> !graph_ideal_satisfied(ref_spec, graph),
{
    let n_buf = ref_spec.domain.buffers.len();
    // Strategy 1: assign distinct constant values across input buffers (and specifically separate
    // `expected_buf` vs `actual_buf` if `WrongBufferRead`).
    let mut overrides1: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi = 0;
    while bi < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi <= n_buf,
            overrides1.len() == bi,
            forall|k: int|
                0 <= k < bi ==> match #[trigger] overrides1@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::Axis0Two { bits0, val0, bits1, val1 }) => {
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
        decreases n_buf - bi,
    {
        let b = &ref_spec.domain.buffers[bi];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.is_empty() {
            None
        } else {
            let pick_idx = match diff {
                DependencyDiff::WrongBufferRead { expected_buf, actual_buf } => {
                    if bi as u32 == expected_buf {
                        0usize
                    } else if bi as u32 == actual_buf && cands.len() > 1 {
                        1usize
                    } else {
                        0usize
                    }
                },
                _ => bi % cands.len(),
            };
            Some(BufPattern::Const { bits: cands[pick_idx].0, val: cands[pick_idx].1 })
        };
        overrides1.push(pat);
        bi += 1;
    }
    if let Some(w1) = build_witness(ref_spec, &overrides1) {
        if let Some(v) = try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w1,
        ) {
            return Some(v);
        }
    }
    // Strategy 2: assign row-varying `Axis0Two` patterns to all readable rank-2+ buffers
    // (catches transposed row/column broadcasts even when `rows == width`!).

    let mut overrides2: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi2 = 0;
    while bi2 < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi2 <= n_buf,
            overrides2.len() == bi2,
            forall|k: int|
                0 <= k < bi2 ==> match #[trigger] overrides2@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::Axis0Two { bits0, val0, bits1, val1 }) => {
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
        decreases n_buf - bi2,
    {
        let b = &ref_spec.domain.buffers[bi2];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.len() >= 2 && b.shape.len() >= 2 {
            Some(
                BufPattern::Axis0Two {
                    bits0: cands[0].0,
                    val0: cands[0].1,
                    bits1: cands[1].0,
                    val1: cands[1].1,
                },
            )
        } else if !cands.is_empty() {
            Some(BufPattern::Const { bits: cands[0].0, val: cands[0].1 })
        } else {
            None
        };
        overrides2.push(pat);
        bi2 += 1;
    }
    if let Some(w2) = build_witness(ref_spec, &overrides2) {
        if let Some(v) = try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w2,
        ) {
            return Some(v);
        }
    }
    // Strategy 3: try alternative constant combinations (e.g., distinct buffers cycling from offset 1).

    let mut overrides3: Vec<Option<BufPattern>> = Vec::with_capacity(n_buf);
    let mut bi3 = 0;
    while bi3 < n_buf
        invariant
            well_formed(ref_spec),
            n_buf == ref_spec.domain.buffers.len(),
            bi3 <= n_buf,
            overrides3.len() == bi3,
            forall|k: int|
                0 <= k < bi3 ==> match #[trigger] overrides3@[k] {
                    None => true,
                    Some(BufPattern::Const { bits, val }) => {
                        let b = &ref_spec.domain.buffers@[k];
                        b.dtype.finite(bits as int) && b.dtype.decode(bits as int) == real_dy(val)
                            && input_bits_value_ok(b.dtype, bits as int, b.value_range)
                    },
                    Some(BufPattern::Axis0Two { bits0, val0, bits1, val1 }) => {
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
        decreases n_buf - bi3,
    {
        let b = &ref_spec.domain.buffers[bi3];
        let cands = pick_values_in_range(b.dtype, false, b.value_range);
        let pat = if cands.is_empty() {
            None
        } else {
            let pick_idx = (bi3 + 1) % cands.len();
            Some(BufPattern::Const { bits: cands[pick_idx].0, val: cands[pick_idx].1 })
        };
        overrides3.push(pat);
        bi3 += 1;
    }
    if let Some(w3) = build_witness(ref_spec, &overrides3) {
        if let Some(v) = try_witness_coords(
            ref_spec,
            graph,
            composed,
            ref_buf,
            is_state,
            slot_sid,
            ref_body,
            cand_body,
            diff,
            &w3,
        ) {
            return Some(v);
        }
    }
    None
}

} // verus!
