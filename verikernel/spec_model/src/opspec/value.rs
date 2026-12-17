//! Exact reals, finite storage encodings, explicit casts/quantization and exact scalar values.
//! E2M1 is indexed by logical nibble (low lane first), never by packed byte.
use super::*;
#[cfg(verus_only)]
use vstd::arithmetic::power2::pow2;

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
            two(bits - 127)
        } else {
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

    pub open spec fn over(self, b: Self) -> Self {
        Self {
            x: self.x / b.x,
            mag: self.mag / abs(b.x),
            valid: self.valid && b.valid && b.x != 0real,
        }
    }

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
    Real(Number),
    Invalid,
}

pub open spec fn value_valid(v: Value) -> bool {
    match v {
        Value::Bool(_) => true,
        Value::Int(_) => true,
        Value::Real(n) => n.valid && abs(n.x) <= n.mag,
        Value::Invalid => false,
    }
}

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
            Value::Int(i) => if dtype.integer() && int_representable(dtype, i) {
                encode_int(dtype, i)
            } else {
                dtype.nearest(i as real)
            },
            Value::Real(n) => if dtype.integer() && n.integral() && int_representable(
                dtype,
                floor(n.x),
            ) {
                encode_int(dtype, floor(n.x))
            } else {
                dtype.nearest(n.x)
            },
            _ => -1,
        }
    }
}

/// Whether the reference formula has a defined exact representation for this output storage:
/// integral values must fit integer storage; real values must be valid magic-carrying ideals.
pub open spec fn reference_value_defined(dtype: Storage, v: Value) -> bool {
    if dtype.integer() {
        match v {
            Value::Int(i) => int_representable(dtype, i),
            _ => false,
        }
    } else {
        match v {
            Value::Real(n) => n.valid && abs(n.x) <= n.mag,
            _ => false,
        }
    }
}

/// Whether the canonical exact-bit encoding of a reference value is defined: integer outputs
/// require representable integer values; non-integer outputs require a valid ideal real and a
/// defined unique nearest finite code.
pub open spec fn reference_bits_defined(dtype: Storage, v: Value) -> bool {
    if dtype.integer() {
        reference_value_defined(dtype, v)
    } else {
        match v {
            Value::Real(n) => reference_value_defined(dtype, v) && dtype.nearest_ok(n.x),
            _ => false,
        }
    }
}

/// Finite-storage condition used by `require_finite`: integer values are exact; binary float
/// references must fit their finite range instead of overflowing on quantization.
pub open spec fn reference_finite_storable(dtype: Storage, v: Value) -> bool {
    match v {
        Value::Int(i) => dtype.integer() && int_representable(dtype, i),
        Value::Real(n) => !dtype.integer() && n.valid && (match dtype {
            Storage::F16 | Storage::Bf16 | Storage::F32 => dtype.castable(n.x),
            _ => true,
        }),
        _ => false,
    }
}

pub open spec fn value_add(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a + b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b)),
        _ => Value::Invalid,
    }
}

pub open spec fn value_sub(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a - b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b.neg())),
        _ => Value::Invalid,
    }
}

pub open spec fn value_mul(l: Value, r: Value) -> Value {
    match (l, r) {
        (Value::Int(a), Value::Int(b)) => Value::Int(a * b),
        (Value::Real(a), Value::Real(b)) => Value::Real(a.times(b)),
        _ => Value::Invalid,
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
        _ => Value::Invalid,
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
        _ => Value::Invalid,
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

/// Minimum accumulator precision: an accumulator must dominate both significand and exponent
/// width of the required floating format.
pub open spec fn acc_dtype_ok(actual: Storage, required: Storage) -> bool {
    actual == required || (actual.is_acc_float() && required.is_acc_float()
        && actual.fraction_bits() >= required.fraction_bits() && actual.exponent_bits()
        >= required.exponent_bits())
}

pub open spec fn sum(n: nat, f: spec_fn(int) -> Number) -> Number
    decreases n,
{
    if n == 0 {
        exact(0real)
    } else {
        sum((n - 1) as nat, f).plus(f(n - 1))
    }
}

/// Analytic functions are defined by convergent real series, not by a caller's oracle.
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

pub open spec fn partial(f: spec_fn(nat) -> real, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        partial(f, (n - 1) as nat) + f((n - 1) as nat)
    }
}

pub open spec fn within(f: spec_fn(nat) -> real, s: real, k: nat, n: nat) -> bool {
    forall|m: nat| m >= n ==> abs(#[trigger] partial(f, m) - s) < two(-(k as int))
}

pub open spec fn converges(f: spec_fn(nat) -> real, s: real, k: nat) -> bool {
    exists|n: nat| #[trigger] within(f, s, k, n)
}

pub open spec fn limit(f: spec_fn(nat) -> real, s: real) -> bool {
    forall|k: nat| #[trigger] converges(f, s, k)
}

pub open spec fn series(f: spec_fn(nat) -> real) -> real {
    choose|s: real| limit(f, s)
}

pub open spec fn exp(x: real) -> real {
    series(|n: nat| pow(x, n) / factorial(n))
}

pub open spec fn log(x: real) -> real {
    choose|y: real| exp(y) == x
}

pub open spec fn sqrt(x: real) -> real {
    choose|y: real| y >= 0real && pow(y, 2) == x
}

pub open spec fn tanh(x: real) -> real {
    1real - 2real / (exp(2real * x) + 1real)
}

pub open spec fn trig(x: real, odd: nat) -> real {
    series(|n: nat| pow(-1real, n) * pow(x, 2 * n + odd) / factorial(2 * n + odd))
}

pub open spec fn gelu(x: real) -> real {
    let pi = 4real * series(|n: nat| pow(-1real, n) / (2 * n + 1) as real);
    let z = x / sqrt(2real);
    let erf = 2real / sqrt(pi) * series(
        |n: nat| pow(-1real, n) * pow(z, 2 * n + 1) / (factorial(n) * (2 * n + 1) as real),
    );
    x * (1real + erf) / 2real
}

} // verus!
