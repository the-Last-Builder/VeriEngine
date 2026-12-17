//! Finite BF16 warp MMA model, conditional on the selected profile. PTX 8.7 §9.7.14.5.14
//! does not specify accumulation order, rounding or subnormal handling. The physical assumption
//! here is that in the guarded range the device produces a finite F32 within the profile bound.
//! Calibration must check that assumption per target, including cancellation, subnormal anchors,
//! signed zeros, large C, and the overflow boundary. This is not a proof about silicon.
use crate::*;
#[cfg(verus_only)]
use verikernel_spec_model::opspec::value::{real_dy, two};
use verikernel_spec_model::opspec::Storage;
#[cfg(verus_only)]
use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos, pow2};

verus! {

/// Exact dyadic form of the independent finite BF16/F32 storage decoding.
pub open spec fn mma_dy(t: Storage, bits: int) -> CoreDy {
    let unit = pow2(t.fraction_bits()) as int;
    let mag = bits % t.sign_bit();
    let exp = mag / unit;
    let m = mag % unit + if exp == 0 {
        0
    } else {
        unit
    };
    CoreDy {
        m: (if bits >= t.sign_bit() {
            -m
        } else {
            m
        }) as i128,
        e: ((if exp == 0 {
            1
        } else {
            exp
        }) - 127 - t.fraction_bits()) as i64,
    }
}

#[verifier::nonlinear]
proof fn scale_exponent(e: int, f: nat)
    ensures
        two(e - f) * pow2(f) as real == two(e),
{
    lemma_pow2_pos(f);
    if e < 0 {
        lemma_pow2_pos((-e) as nat);
        lemma_pow2_adds((-e) as nat, f);
    } else if e < f {
        lemma_pow2_pos((f - e) as nat);
        lemma_pow2_adds((f - e) as nat, e as nat);
    } else {
        lemma_pow2_adds((e - f) as nat, f);
    }
}

#[verifier::nonlinear]
pub proof fn lemma_mma_decode(t: Storage, bits: int)
    requires
        t == Storage::Bf16 || t == Storage::F32,
        t.finite(bits),
    ensures
        real_dy(mma_dy(t, bits)) == t.decode(bits),
{
    reveal(vstd::arithmetic::power::pow);
    if t == Storage::Bf16 {
        assert(Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128) by (compute_only);
    } else {
        assert(Storage::F32.sign_bit() == 2147483648 && pow2(23) == 8388608) by (compute_only);
    }
    let d = mma_dy(t, bits);
    verikernel_spec_model::lemma_dy_to_rat_def(d);
    assert(real_dy(d) == d.m as real * two(d.e as int));
    let f = t.fraction_bits();
    let unit = pow2(f) as int;
    let mag = bits % t.sign_bit();
    let exp = mag / unit;
    let e = (if exp == 0 {
        1int
    } else {
        exp
    }) - 127;
    scale_exponent(e, f);
    let fraction = mag % unit;
    let m = fraction + if exp == 0 {
        0int
    } else {
        unit
    };
    assert(d.e == e - f && d.m == if bits >= t.sign_bit() {
        -m
    } else {
        m
    });
    assert(t.sign_bit() / (2 * unit) == 128 && unit > 0);
    let s = if exp == 0 {
        fraction as real / unit as real
    } else {
        1real + fraction as real / unit as real
    };
    assert(m as real * two(e - f) == s * two(e));
    assert(t.decode(bits) == if bits >= t.sign_bit() {
        -(s * two(e))
    } else {
        s * two(e)
    });
}

/// A row of A and a column of B in ascending contraction order, plus the old F32 C word.
pub ghost struct Bf16Dot {
    pub a: Seq<u16>,
    pub b: Seq<u16>,
    pub c: u32,
}

/// Tight signed interval of a nonempty operand vector, including zeros and subnormals.
pub open spec fn bf16_range(v: Seq<u16>, n: nat) -> Option<CoreValueRange>
    decreases n,
{
    if n == 0 || n > v.len() || !Storage::Bf16.finite(v[n - 1] as int) {
        None
    } else {
        let d = mma_dy(Storage::Bf16, v[n - 1] as int);
        if n == 1 {
            Some(CoreValueRange { lo: d, hi: d })
        } else {
            match bf16_range(v, (n - 1) as nat) {
                None => None,
                Some(r) => Some(
                    CoreValueRange {
                        lo: if rat_lt(dy_to_rat(d), dy_to_rat(r.lo)) {
                            d
                        } else {
                            r.lo
                        },
                        hi: if rat_lt(dy_to_rat(r.hi), dy_to_rat(d)) {
                            d
                        } else {
                            r.hi
                        },
                    },
                ),
            }
        }
    }
}

#[verifier::nonlinear]
proof fn dy_order(a: CoreDy, b: CoreDy)
    ensures
        rat_lt(dy_to_rat(a), dy_to_rat(b)) == (real_dy(a) < real_dy(b)),
{
    reveal(rat_lt);
    verikernel_spec_model::lemma_dy_to_rat_def(a);
    verikernel_spec_model::lemma_dy_to_rat_def(b);
}

/// Every participating bit pattern is finite and lies in the interval used for alignment.
pub proof fn lemma_bf16_range(v: Seq<u16>, n: nat, i: int)
    requires
        0 <= i < n <= v.len(),
        bf16_range(v, n) is Some,
    ensures
        Storage::Bf16.finite(v[i] as int),
        ({
            let r = bf16_range(v, n)->Some_0;
            let x = Storage::Bf16.decode(v[i] as int);
            real_dy(r.lo) <= x <= real_dy(r.hi)
        }),
    decreases n,
{
    let d = mma_dy(Storage::Bf16, v[n - 1] as int);
    if n > 1 {
        let r = bf16_range(v, (n - 1) as nat)->Some_0;
        dy_order(d, r.lo);
        dy_order(r.hi, d);
        if i < n - 1 {
            lemma_bf16_range(v, (n - 1) as nat, i);
        }
    }
    lemma_mma_decode(Storage::Bf16, v[i] as int);
}

impl Bf16Dot {
    /// Exact C + sum(A*B) and |C| + sum(|A*B|). No intermediate rounding.
    pub open spec fn sums(self, n: nat) -> (SpecRat, SpecRat)
        recommends
            n <= self.a.len(),
            n <= self.b.len(),
        decreases n,
    {
        if n == 0 {
            let c = dy_to_rat(mma_dy(Storage::F32, self.c as int));
            (c, rat_abs(c))
        } else {
            let (x, m) = self.sums((n - 1) as nat);
            let prod = rat_mul(
                dy_to_rat(mma_dy(Storage::Bf16, self.a[n - 1] as int)),
                dy_to_rat(mma_dy(Storage::Bf16, self.b[n - 1] as int)),
            );
            (rat_add(x, prod), rat_add(m, rat_abs(prod)))
        }
    }

    /// All finite output words in the enclosure, not an implementation of a rounding mode.
    pub open spec fn permits(self, arch: TargetArch, d: u32) -> bool {
        let p = spec_hw_profile(arch);
        match (bf16_range(self.a, 16), bf16_range(self.b, 16)) {
            (Some(a), Some(b)) => {
                let (x, m) = self.sums(16);
                let err = rat_add(
                    rat_mul(dy_to_rat(p.mma_bf16_step_rel), m),
                    rat_add(
                        dy_to_rat(p.mma_bf16_step_abs),
                        spec_bf16_subnormal_anchor_bound(p, a, b),
                    ),
                );
                &&& self.a.len() == 16 && self.b.len() == 16
                &&& Storage::F32.finite(self.c as int)
                &&& spec_hw_f32_finite(p, rat_add(m, err))
                &&& Storage::F32.finite(d as int)
                &&& spec_hw_bf16_mma_step_axiom(
                    p,
                    a,
                    b,
                    dy_to_rat(mma_dy(Storage::F32, d as int)),
                    x,
                    m,
                )
            },
            _ => false,
        }
    }
}

proof fn lemma_signed_zero(dot: Bf16Dot, arch: TargetArch)
    ensures
        dot.permits(arch, 0) == dot.permits(arch, 0x80000000),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.finite(0x80000000)) by (compute_only);
    assert(mma_dy(Storage::F32, 0) == mma_dy(Storage::F32, 0x80000000)) by (compute);
}

} // verus!
