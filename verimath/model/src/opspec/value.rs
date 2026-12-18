//! Exact reals, finite storage encodings, explicit casts/quantization and exact scalar values.
//! E2M1 is indexed by logical nibble (low lane first), never by packed byte.
//!
//! Follow a code through `Storage::finite` and `decode_bits_value` to a `Value`.
//! Arithmetic on a `Number` tracks both the ideal answer and a scale for error
//! budgets. In the opposite direction `reference_bits_defined` asks whether a
//! canonical output code exists. `tolerance_holds` instead compares decoded
//! values. The analytic definitions below `sum` use mathematical limits and
//! roots, not target instructions or a fixed number of approximation steps.
use self::quantity::Quantity;
use super::*;
use crate::rounding::interval::completed::codes;
use vstd::arithmetic::power2::*;

pub mod exponential;
pub mod quantity;

verus! {

pub open spec fn real_dy(x: CoreDy) -> real {
    let r = crate::dy_to_rat(x);
    r.num as real / r.den as real
}

pub open spec fn abs(x: real) -> real {
    if x < 0real {
        -x
    } else {
        x
    }
}

pub open spec fn max(x: real, y: real) -> real {
    if x > y {
        x
    } else {
        y
    }
}

pub open spec fn floor(x: real) -> int {
    x.floor()
}

pub open spec fn two(e: int) -> real {
    if e >= 0 {
        pow2(e as nat) as real
    } else {
        1real / pow2((-e) as nat) as real
    }
}

proof fn lemma_pow2_product(a: nat, b: nat)
    ensures
        pow2(a + b) as real == pow2(a) as real * pow2(b) as real,
{
    lemma_pow2_adds(a, b);
    assert((pow2(a) * pow2(b)) as real == pow2(a) as real * pow2(b) as real) by (nonlinear_arith);
}

/// Shift a signed binary exponent by a natural number of places.
pub proof fn lemma_two_shift(k: int, n: nat)
    ensures
        two(k) > 0real,
        two(k + n) == pow2(n) as real * two(k),
{
    lemma_pow2_pos(n);
    if k >= 0 {
        lemma_pow2_pos(k as nat);
        lemma_pow2_product(n, k as nat);
    } else {
        lemma_pow2_pos((-k) as nat);
        let a = pow2((-k) as nat) as real;
        let b = pow2(n) as real;
        if k + n >= 0 {
            lemma_pow2_product((-k) as nat, (k + n) as nat);
            let c = pow2((k + n) as nat) as real;
            assert(1real / a > 0real && c == b * (1real / a)) by (nonlinear_arith)
                requires
                    a > 0real,
                    b == a * c,
            ;
        } else {
            lemma_pow2_product(n, (-(k + n)) as nat);
            let c = pow2((-(k + n)) as nat) as real;
            assert(1real / a > 0real && 1real / c == b * (1real / a)) by (nonlinear_arith)
                requires
                    a > 0real,
                    a == b * c,
            ;
        }
    }
}

/// Interpret a finite dyadic by its signed significand and exact binary scale.
pub proof fn lemma_dy_scale(d: CoreDy)
    ensures
        real_dy(d) == d.m as real * two(d.e as int),
{
    crate::lemma_dy_to_rat_def(d);
    if d.e < 0 {
        let p = pow2((-d.e) as nat) as real;
        assert(d.m as real / p == d.m as real * (1real / p)) by (nonlinear_arith)
            requires
                p > 0real,
        ;
    } else {
        let p = pow2(d.e as nat);
        assert((d.m * p) as real / 1real == d.m as real * p as real) by (nonlinear_arith);
    }
}

impl Storage {
    pub open spec fn integer(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::I32 | Self::U64)
    }

    pub open spec fn is_acc_float(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32)
    }

    pub open spec fn is_float_or_quant(self) -> bool {
        !self.integer()
    }

    pub open spec fn bits(self) -> nat {
        match self {
            Self::U64 => 64,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U16 | Self::F16 | Self::Bf16 => 16,
            Self::E2m1x2 => 4,
            Self::U8 | Self::E4m3 | Self::E5m2 | Self::Ue4m3 | Self::Ue8m0 => 8,
        }
    }

    pub open spec fn fraction_bits(self) -> nat {
        match self {
            Self::F32 => 23,
            Self::F16 => 10,
            Self::Bf16 => 7,
            Self::E4m3 | Self::Ue4m3 => 3,
            Self::E5m2 => 2,
            Self::E2m1x2 => 1,
            _ => 0,
        }
    }

    pub open spec fn exponent_bits(self) -> nat {
        match self {
            Self::F32 => 8,
            Self::F16 => 5,
            Self::Bf16 => 8,
            Self::E4m3 => 4,
            Self::E5m2 => 5,
            Self::E2m1x2 => 2,
            Self::Ue4m3 => 4,
            Self::Ue8m0 => 8,
            _ => 0,
        }
    }

    pub open spec fn sign_bit(self) -> int {
        pow2((self.bits() - 1) as nat) as int
    }

    // Codes are unsigned integers even when the decoded value is negative.
    // Check width as well as the format's reserved encodings. For example,
    // 31744 is the F16 all-ones exponent with zero fraction; testing the
    // magnitude excludes infinity and NaNs of either sign from that point on.
    pub open spec fn finite(self, bits: int) -> bool {
        let mag = bits % self.sign_bit();
        &&& 0 <= bits < pow2(self.bits())
        &&& match self {
            Self::F16 => mag < 31744,
            Self::Bf16 => mag < 32640,
            Self::F32 => mag < 2139095040,
            Self::E4m3 => mag < 127,
            Self::Ue4m3 => bits < 127,
            Self::Ue8m0 => bits < 255,
            Self::E5m2 => mag < 124,
            Self::E2m1x2 | Self::U8 | Self::U16 | Self::U32 | Self::I32 | Self::U64 => true,
        }
    }

    /// Only interpreted for finite bit patterns.
    pub open spec fn decode(self, bits: int) -> real {
        if self.integer() {
            if self is I32 && bits >= self.sign_bit() {
                (bits - 4294967296) as real
            } else {
                bits as real
            }
        } else if self is Ue8m0 {
            // This exponent-only format has no zero: code 0 means 2^-127.
            two(bits - 127)
        } else {
            // One exponent step spans `unit` codes. For exponent field zero
            // omit the leading one and use the smallest normal exponent.
            // Both zero signs then denote the same mathematical real.
            let unit = pow2(self.fraction_bits()) as int;
            let mag = bits % self.sign_bit();
            let e = mag / unit;
            let bias = self.sign_bit() / (2 * unit) - 1;
            let significand = (mag % unit) as real / unit as real;
            let v = if e == 0 {
                significand * two(1 - bias)
            } else {
                (1real + significand) * two(e - bias)
            };
            if bits >= self.sign_bit() {
                -v
            } else {
                v
            }
        }
    }

    /// Signed-magnitude floating/quantized encodings reserve the high bit for sign.
    pub open spec fn signed_magnitude(self) -> bool {
        matches!(self, Self::F16 | Self::Bf16 | Self::F32 | Self::E4m3 | Self::E5m2 | Self::E2m1x2)
    }

    pub open spec fn min_int(self) -> int {
        match self {
            Self::I32 => -2147483648,
            _ => 0,
        }
    }

    pub open spec fn max_int(self) -> int {
        match self {
            Self::U8 => 255,
            Self::U16 => 65535,
            Self::U32 => 4294967295,
            Self::U64 => 18446744073709551615,
            Self::I32 => 2147483647,
            _ => 0,
        }
    }

    /// Round to the nearest integer, choosing the even integer on an exact midpoint.
    pub open spec fn round_half_even(x: real) -> int {
        let f = floor(x);
        let r = x - f as real;
        if r < 0.5real {
            f
        } else if r > 0.5real {
            f + 1
        } else if f == 2 * (f / 2) {
            f
        } else {
            f + 1
        }
    }

    // Round in the value domain, clamp, then encode. Thus -1.5 rounds to -2
    // (the even neighbor), which becomes code 0 in U8 and 4294967294 in I32.
    // U8 at 255.5 rounds to 256 before clamping to 255, not wrapping to 0.
    /// Total saturating nearest-even code for integer storage formats.
    pub open spec fn nearest_integer(self, x: real) -> int {
        let r = Self::round_half_even(x);
        let lo = self.min_int();
        let hi = self.max_int();
        let clamped = if r < lo {
            lo
        } else if r > hi {
            hi
        } else {
            r
        };
        encode_int(self, clamped)
    }

    // Compare against every finite competitor, not just adjacent codes. A
    // tie with any even competitor requires b itself to be even. This alone
    // cannot distinguish the two even F32 zero codes: the sign condition
    // selects +0 for exact zero, but -0 for a tiny negative x nearest zero.
    /// Candidate nearest finite code with sign preservation for signed floating formats and
    /// even-code tie-break on exact midpoints.
    pub open spec fn nearest_candidate(self, b: int, x: real) -> bool {
        self.finite(b) && (!self.signed_magnitude() || (b >= self.sign_bit()) == (x < 0real))
            && forall|c: int| #[trigger]
            self.finite(c) ==> {
                let db = abs(self.decode(b) - x);
                let dc = abs(self.decode(c) - x);
                db <= dc && (db == dc && c % 2 == 0 ==> b % 2 == 0)
            }
    }

    // `choose` in `nearest` is not a search algorithm or an existence proof.
    // Require a witness and rule out every different witness before treating
    // its choice as the canonical encoding. Uniqueness is of codes, not reals.
    /// Definedness and uniqueness of the nearest finite code relation for non-integer storage.
    /// Integer storage uses the explicit total `nearest_integer` saturating formula.
    pub open spec fn nearest_defined(self, x: real) -> bool {
        exists|b: int|
            self.nearest_candidate(b, x) && forall|c: int| #[trigger]
                self.nearest_candidate(c, x) ==> c == b
    }

    pub open spec fn nearest_ok(self, x: real) -> bool {
        if self.integer() {
            true
        } else {
            self.nearest_defined(x)
        }
    }

    /// Nearest finite code. Integer targets are total and saturating; non-integer targets are
    /// only meaningful under `nearest_ok`.
    pub open spec fn nearest(self, x: real) -> int {
        if self.integer() {
            self.nearest_integer(x)
        } else {
            choose|b: int| self.nearest_candidate(b, x)
        }
    }

    // A nearest *finite* code need not be the result of a non-overflowing
    // cast. F16's largest finite value is 65504; 65520 is the excluded
    // midpoint to 65536. `Number::cast` checks this strict bound, whereas
    // `Expr::Quantize` asks only for a unique nearest finite code.
    pub open spec fn castable(self, x: real) -> bool {
        match self {
            Self::F32 => abs(x) < two(128) - two(103),
            Self::Bf16 => abs(x) < two(128) - two(119),
            Self::F16 => abs(x) < 65520real,
            _ => true,
        }
    }
}

/// The reference value and its cancellation-free magnitude travel together.
pub ghost struct Number {
    pub x: real,
    pub mag: real,
    pub valid: bool,
}

pub open spec fn exact(x: real) -> Number {
    Number { x, mag: abs(x), valid: true }
}

// The zero fields are placeholders, not a numeric fallback. `value_valid`
// requires both the flag and the magnitude bound for a Real; `eval_expr`
// rejects an invalid cast rather than returning the placeholder as zero.
pub open spec fn invalid() -> Number {
    Number { x: 0real, mag: 0real, valid: false }
}

impl Number {
    pub open spec fn plus(self, b: Self) -> Self {
        Self { x: self.x + b.x, mag: self.mag + b.mag, valid: self.valid && b.valid }
    }

    pub open spec fn neg(self) -> Self {
        Self { x: -self.x, ..self }
    }

    pub open spec fn times(self, b: Self) -> Self {
        Self { x: self.x * b.x, mag: self.mag * b.mag, valid: self.valid && b.valid }
    }

    // Divide the numerator scale by the actual divisor's absolute value.
    // A large `b.mag` after cancellation would understate this quotient's
    // scale. `eval_binary` rejects zero before using the quotient.
    pub open spec fn over(self, b: Self) -> Self {
        Self {
            x: self.x / b.x,
            mag: self.mag / abs(b.x),
            valid: self.valid && b.valid && b.x != 0real,
        }
    }

    // Rounding can increase |x|. Keep the previous scale for cancellation
    // but enlarge it if necessary to cover the rounded result itself.
    pub open spec fn cast(self, t: Storage) -> Self {
        if self.valid && t.castable(self.x) && t.nearest_ok(self.x) {
            let x = t.decode(t.nearest(self.x));
            Self { x, mag: max(self.mag, abs(x)), valid: true }
        } else {
            invalid()
        }
    }

    pub open spec fn integral(self) -> bool {
        self.valid && self.x == floor(self.x) as real
    }
}

/// Exact scalar/expression value. Invalid propagates undefined operations.
pub ghost enum Value {
    Bool(bool),
    Int(int),
    /// A native ideal and native scale; their embedding is exact.
    Real(Number),
    /// A completed ideal or scale that cannot be projected to a point pair.
    Completed(Quantity),
    Invalid,
}

pub open spec fn value_valid(v: Value) -> bool {
    match v {
        Value::Bool(_) => true,
        Value::Int(_) => true,
        Value::Real(n) => n.valid && abs(n.x) <= n.mag,
        Value::Completed(q) => q.valid(),
        Value::Invalid => false,
    }
}

/// Native projection for the affine checker. Its `valid` flag is false
/// for a completed pair. Never use the fields of a failed projection.
pub open spec fn value_to_number(v: Value) -> Number {
    match v {
        Value::Int(i) => exact(i as real),
        Value::Real(n) => n,
        _ => invalid(),
    }
}

pub open spec fn decode_int_bits(dtype: Storage, bits: int) -> int {
    if matches!(dtype, Storage::I32) && bits >= dtype.sign_bit() {
        bits - 4294967296
    } else {
        bits as int
    }
}

pub open spec fn decode_bits_value(dtype: Storage, bits: int) -> Value {
    if dtype.finite(bits) {
        if dtype.integer() {
            Value::Int(decode_int_bits(dtype, bits))
        } else {
            Value::Real(exact(dtype.decode(bits)))
        }
    } else {
        Value::Invalid
    }
}

/// Integer representability in an integer storage encoding.
pub open spec fn int_representable(dtype: Storage, i: int) -> bool {
    match dtype {
        Storage::U8 => 0 <= i && i < 256,
        Storage::U16 => 0 <= i && i < 65536,
        Storage::U32 => 0 <= i && i < 4294967296,
        Storage::U64 => 0 <= i && i < pow2(64),
        Storage::I32 => -2147483648 <= i && i < 2147483648,
        _ => false,
    }
}

pub open spec fn encode_int(dtype: Storage, i: int) -> int {
    if matches!(dtype, Storage::I32) && i < 0 {
        i + 4294967296
    } else {
        i
    }
}

/// Determined canonical bit encoding of an output reference value, or `-1` when the reference
/// value or its nearest-code encoding is undefined.
pub open spec fn reference_bits(dtype: Storage, v: Value) -> int {
    if !reference_bits_defined(dtype, v) {
        -1
    } else {
        match v {
            Value::Int(i) => encode_int(dtype, i),
            Value::Real(n) => dtype.nearest(n.x),
            Value::Completed(q) => codes::nearest(dtype, q.x),
            _ => -1,
        }
    }
}

/// Is the formula a valid answer before encoding? Integer results must fit;
/// a U8 formula yielding 256 fails rather than implicitly saturating. For a
/// non-integer output the ideal and magnitude must be valid, but the ideal
/// need not be exactly representable or even pass `castable` here.
pub open spec fn reference_value_defined(dtype: Storage, v: Value) -> bool {
    if dtype.integer() {
        match v {
            Value::Int(i) => int_representable(dtype, i),
            _ => false,
        }
    } else {
        match v {
            Value::Real(n) => n.valid && abs(n.x) <= n.mag,
            Value::Completed(q) => q.valid(),
            _ => false,
        }
    }
}

// A Read of F32 -0 yields the real zero. Encoding it for F32 ExactBits
// selects +0, so copying the negative zero code fails `output_value_ok`
// even though it would have zero decoded error under a bounded policy.
/// Whether the canonical exact-bit encoding of a reference value is defined: integer outputs
/// require representable integer values; non-integer outputs require a valid ideal real and a
/// defined unique nearest finite code.
pub open spec fn reference_bits_defined(dtype: Storage, v: Value) -> bool {
    if dtype.integer() {
        reference_value_defined(dtype, v)
    } else {
        match v {
            Value::Real(n) => reference_value_defined(dtype, v) && dtype.nearest_ok(n.x),
            Value::Completed(q) => q.valid() && codes::nearest_ok(dtype, q.x),
            _ => false,
        }
    }
}

/// Extra reference check used by `require_finite`. For F16, Bf16 and F32
/// reject overflow at the cast threshold, independently of whether the
/// nearest finite code exists. Observed codes are checked separately.
pub open spec fn reference_finite_storable(dtype: Storage, v: Value) -> bool {
    match v {
        Value::Int(i) => dtype.integer() && int_representable(dtype, i),
        Value::Real(n) => !dtype.integer() && n.valid && (match dtype {
            Storage::F16 | Storage::Bf16 | Storage::F32 => dtype.castable(n.x),
            _ => true,
        }),
        Value::Completed(q) => !dtype.integer() && q.valid() && codes::castable(dtype, q.x),
        _ => false,
    }
}

pub open spec fn value_cast(t: Storage, v: Value) -> Value {
    match v {
        Value::Completed(q) => q.cast(t),
        _ => {
            let n = value_to_number(v).cast(t);
            if n.valid {
                Value::Real(n)
            } else {
                Value::Invalid
            }
        },
    }
}

pub open spec fn value_quantize(t: Storage, v: Value) -> Value {
    match v {
        Value::Completed(q) => if q.valid() && codes::nearest_ok(t, q.x) {
            Value::Int(codes::nearest(t, q.x))
        } else {
            Value::Invalid
        },
        _ => {
            let n = value_to_number(v);
            if n.valid && t.nearest_ok(n.x) {
                Value::Int(t.nearest(n.x))
            } else {
                Value::Invalid
            }
        },
    }
}

pub open spec fn value_within(p: &TolerancePolicy, observed: real, v: Value) -> bool {
    match v {
        Value::Completed(q) => q.valid() && q.within(p, observed),
        Value::Real(n) => n.valid && tolerance_holds(p, observed, n),
        Value::Int(i) => tolerance_holds(p, observed, exact(i as real)),
        _ => false,
    }
}

pub open spec fn value_add(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a + b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b)),
        _ => quantity::binary(BinaryOp::Add, l, r),
    }
}

pub open spec fn value_sub(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a - b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b.neg())),
        _ => quantity::binary(BinaryOp::Sub, l, r),
    }
}

pub open spec fn value_mul(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a * b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.times(b)),
        _ => quantity::binary(BinaryOp::Mul, l, r),
    }
}

pub open spec fn value_min(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
        (Value::Real(a), Value::Real(b)) => if a.x <= b.x {
            Value::Real(a)
        } else {
            Value::Real(b)
        },
        _ => quantity::binary(BinaryOp::Min, l, r),
    }
}

pub open spec fn value_max(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        (Value::Real(a), Value::Real(b)) => if a.x >= b.x {
            Value::Real(a)
        } else {
            Value::Real(b)
        },
        _ => quantity::binary(BinaryOp::Max, l, r),
    }
}

pub open spec fn policy_well_formed(policy: &TolerancePolicy) -> bool {
    match policy {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale: _ } => {
            0real <= real_dy(*abs_tol) && 0real <= real_dy(*rel_tol)
        },
        TolerancePolicy::ExactBits => true,
    }
}

// For an ideal subtraction 2 - 2, `plus` and `neg` give x = 0 and mag = 4.
// With no absolute allowance and relative tolerance 1/4, Exact permits no
// error; Magnitude permits error up to 1. Neither scale tests bit identity:
// `output_value_ok` handles ExactBits without decoding the observed word.
pub open spec fn tolerance_holds(
    policy: &TolerancePolicy,
    observed: real,
    reference: Number,
) -> bool {
    match policy {
        TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
            let s = match scale {
                ToleranceScale::Exact => abs(reference.x),
                ToleranceScale::Magnitude => reference.mag,
            };
            abs(observed - reference.x) <= real_dy(*abs_tol) + real_dy(*rel_tol) * s
        },
        TolerancePolicy::ExactBits => false,
    }
}

// F16 and Bf16 each occupy 16 bits but neither dominates the other: F16
// has more fraction bits, Bf16 more exponent bits. F32 dominates both.
/// Minimum accumulator precision: an accumulator must dominate both significand and exponent
/// width of the required floating format.
pub open spec fn acc_dtype_ok(actual: Storage, required: Storage) -> bool {
    actual == required || (actual.is_acc_float() && required.is_acc_float()
        && actual.fraction_bits() >= required.fraction_bits() && actual.exponent_bits()
        >= required.exponent_bits())
}

// This helper sums n Numbers with a zero identity. Do not infer an empty
// `Expr::Reduce` rule from it: that evaluator requires a first term.
pub open spec fn sum(n: nat, f: spec_fn(int) -> Number) -> Number
    decreases n,
{
    if n == 0 {
        exact(0real)
    } else {
        sum((n - 1) as nat, f).plus(f(n - 1))
    }
}

/// Natural powers for series terms. The constant term uses x^0 = 1 even at x = 0.
pub open spec fn pow(x: real, n: nat) -> real
    decreases n,
{
    if n == 0 {
        1real
    } else {
        x * pow(x, (n - 1) as nat)
    }
}

pub open spec fn factorial(n: nat) -> real
    decreases n,
{
    if n == 0 {
        1real
    } else {
        n as real * factorial((n - 1) as nat)
    }
}

/// The Taylor and Leibniz coefficients never divide by zero, including at index zero.
pub proof fn series_denominators_positive(n: nat)
    ensures
        factorial(n) > 0real,
        (2 * n + 1) as real > 0real,
        factorial(n) * (2 * n + 1) as real > 0real,
    decreases n,
{
    if n > 0 {
        series_denominators_positive((n - 1) as nat);
        assert(n as real * factorial((n - 1) as nat) > 0real) by (nonlinear_arith)
            requires
                n as real > 0real,
                factorial((n - 1) as nat) > 0real,
        ;
    }
    assert(factorial(n) * (2 * n + 1) as real > 0real) by (nonlinear_arith)
        requires
            factorial(n) > 0real,
            (2 * n + 1) as real > 0real,
    ;
}

// `partial(f, n)` sums terms 0 through n-1. Read `limit` from the outside
// in: for every positive epsilon there exists a cutoff n, possibly depending
// on epsilon, after which *every* partial sum is close to the same s. A
// single accurate truncation, or even a convergent subsequence, is not enough.
pub open spec fn partial(f: spec_fn(nat) -> real, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        partial(f, (n - 1) as nat) + f((n - 1) as nat)
    }
}

pub open spec fn within(f: spec_fn(nat) -> real, s: real, eps: real, n: nat) -> bool {
    forall|m: nat| m >= n ==> abs(#[trigger] partial(f, m) - s) < eps
}

pub open spec fn converges(f: spec_fn(nat) -> real, s: real, eps: real) -> bool {
    exists|n: nat| #[trigger] within(f, s, eps, n)
}

pub open spec fn limit(f: spec_fn(nat) -> real, s: real) -> bool {
    forall|eps: real| eps > 0real ==> #[trigger] converges(f, s, eps)
}

/// Existence is an obligation of the formula, not an assumption on its inputs.
pub open spec fn series(f: spec_fn(nat) -> real) -> Option<real> {
    if exists|s: real| limit(f, s) {
        Some(choose|s: real| limit(f, s))
    } else {
        None
    }
}

/// Two distinct limits would give disjoint open intervals containing a common partial sum.
pub proof fn series_is_limit(f: spec_fn(nat) -> real, s: real)
    ensures
        (series(f) == Some(s)) == limit(f, s),
{
    if exists|t: real| limit(f, t) {
        let t = choose|t: real| limit(f, t);
        if limit(f, s) && s != t {
            let eps = abs(s - t) / 2real;
            assert(converges(f, s, eps));
            assert(converges(f, t, eps));
            let i = choose|i: nat| within(f, s, eps, i);
            let j = choose|j: nat| within(f, t, eps, j);
            // The two cutoffs may differ. Their sum is at least both, so
            // the same approximation would lie strictly within half the
            // separation of each candidate. The strict inequalities matter.
            assert(abs(partial(f, i + j) - s) < eps);
            assert(abs(partial(f, i + j) - t) < eps);
            assert(false);
        }
    }
}

pub open spec fn exp(x: real) -> Option<real> {
    series(|n: nat| pow(x, n) / factorial(n))
}

/// Invert only the graph of the defined exponential. Uniqueness of this preimage is
/// required separately from uniqueness of each series limit.
pub open spec fn log(x: real) -> Option<real> {
    if x > 0real && (exists|y: real| exp(y) == Some(x)) {
        let y = choose|y: real| exp(y) == Some(x);
        if forall|z: real| exp(z) == Some(x) ==> z == y {
            Some(y)
        } else {
            None
        }
    } else {
        None
    }
}

pub proof fn log_is_unique_inverse(x: real, y: real)
    ensures
        (log(x) == Some(y)) == (x > 0real && exp(y) == Some(x) && forall|z: real|
            exp(z) == Some(x) ==> z == y),
{
    if x > 0real && (exists|z: real| exp(z) == Some(x)) {
        let z = choose|z: real| exp(z) == Some(x);
        assert(exp(z) == Some(x));
    }
}

pub open spec fn principal_root(x: real, y: real) -> bool {
    y >= 0real && y * y == x
}

pub open spec fn sqrt(x: real) -> Option<real> {
    if x >= 0real && (exists|y: real| principal_root(x, y)) {
        Some(choose|y: real| principal_root(x, y))
    } else {
        None
    }
}

// Equal squares alone would also admit opposite signs. Nonnegativity of
// both witnesses removes that ambiguity. The equivalence identifies any
// returned root; it does not supply a root for every nonnegative input.
pub proof fn sqrt_is_principal_root(x: real, y: real)
    ensures
        (sqrt(x) == Some(y)) == (y >= 0real && y * y == x),
{
    assert(y * y >= 0real) by (nonlinear_arith);
    assert(principal_root(x, y) == (y >= 0real && y * y == x));
    if exists|z: real| principal_root(x, z) {
        let z = choose|z: real| principal_root(x, z);
        if principal_root(x, y) {
            assert(z == y) by (nonlinear_arith)
                requires
                    z >= 0real,
                    y >= 0real,
                    z * z == y * y,
            ;
        }
    }
}

pub open spec fn trig(x: real, odd: nat) -> Option<real> {
    series(|n: nat| pow(-1real, n) * pow(x, 2 * n + odd) / factorial(2 * n + odd))
}

// Compose the Leibniz series for pi/4 with the error-function series at
// z = x / sqrt(2). The latter still needs its 2 / sqrt(pi) factor. Neither
// convergence nor a nonzero divisor is supplied by the name of the function.
pub open spec fn gelu(x: real) -> Option<real> {
    let quarter_pi = series(|n: nat| pow(-1real, n) / (2 * n + 1) as real);
    match (quarter_pi, sqrt(2real)) {
        (Some(p), Some(r)) if r != 0real => {
            let z = x / r;
            let sum = series(
                |n: nat| pow(-1real, n) * pow(z, 2 * n + 1) / (factorial(n) * (2 * n + 1) as real),
            );
            match (sqrt(4real * p), sum) {
                (Some(d), Some(s)) if d != 0real => Some(x * (1real + 2real / d * s) / 2real),
                _ => None,
            }
        },
        _ => None,
    }
}

proof fn constant_partial_sum(f: spec_fn(nat) -> real, n: nat)
    requires
        n > 0,
        forall|i: nat| i > 0 ==> #[trigger] f(i) == 0real,
    ensures
        partial(f, n) == f(0),
    decreases n,
{
    if n > 1 {
        constant_partial_sum(f, (n - 1) as nat);
    } else {
        assert(partial(f, 0) == 0real);
    }
}

// A concrete existence proof: when all terms after the first vanish,
// cutoff 1 works for every positive epsilon. `series_at_zero` proves that
// premise for the exponential and both trigonometric series at zero.
proof fn series_with_zero_tail(f: spec_fn(nat) -> real)
    requires
        forall|i: nat| i > 0 ==> #[trigger] f(i) == 0real,
    ensures
        series(f) == Some(f(0)),
{
    assert forall|eps: real| eps > 0real implies #[trigger] converges(f, f(0), eps) by {
        assert forall|n: nat| n >= 1 implies abs(#[trigger] partial(f, n) - f(0)) < eps by {
            constant_partial_sum(f, n);
        }
        assert(within(f, f(0), eps, 1));
    }
    series_is_limit(f, f(0));
}

pub proof fn series_at_zero()
    ensures
        exp(0real) == Some(1real),
        trig(0real, 0) == Some(1real),
        trig(0real, 1) == Some(0real),
{
    let e = |n: nat| pow(0real, n) / factorial(n);
    assert forall|n: nat| n > 0 implies #[trigger] e(n) == 0real by {
        series_denominators_positive(n);
        assert(pow(0real, n) == 0real);
    }
    series_with_zero_tail(e);
    assert forall|odd: nat| odd <= 1 implies #[trigger] trig(0real, odd) == Some(
        if odd == 0 {
            1real
        } else {
            0real
        },
    ) by {
        let f = |n: nat| pow(-1real, n) * pow(0real, 2 * n + odd) / factorial(2 * n + odd);
        assert forall|n: nat| n > 0 || odd > 0 implies #[trigger] f(n) == 0real by {
            series_denominators_positive(2 * n + odd);
            assert(pow(0real, 2 * n + odd) == 0real);
            assert(pow(-1real, n) * pow(0real, 2 * n + odd) == 0real) by (nonlinear_arith)
                requires
                    pow(0real, 2 * n + odd) == 0real,
            ;
        }
        series_with_zero_tail(f);
        if odd == 0 {
            assert(f(0) == 1real);
        } else {
            assert(f(0) == 0real);
        }
    }
}

// Conversely, consecutive sums of ones differ by exactly one. They cannot
// both lie strictly within 1/2 of any proposed limit, however late the cutoff.
proof fn divergent_series_has_no_value()
    ensures
        series(|n: nat| 1real) == None::<real>,
{
    let f = |n: nat| 1real;
    if exists|s: real| limit(f, s) {
        let s = choose|s: real| limit(f, s);
        assert(converges(f, s, 0.5real));
        let n = choose|n: nat| within(f, s, 0.5real, n);
        assert(abs(partial(f, n) - s) < 0.5real);
        assert(abs(partial(f, n + 1) - s) < 0.5real);
        assert(partial(f, n + 1) == partial(f, n) + 1real);
    }
}

} // verus!
