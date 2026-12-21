//! Finite BF16 warp MMA model, conditional on the selected profile. PTX 8.7 §9.7.14.5.14
//! does not specify accumulation order, rounding or subnormal handling. The physical assumption
//! here is that in the guarded range the device produces a finite F32 within the profile bound.
//! Calibration must check that assumption per target, including cancellation, subnormal anchors,
//! signed zeros, large C, and the overflow boundary. This is not a proof about silicon.
//!
//! Read `Bf16Dot::permits` for one proposed output cell. `fragments::mma_dot`
//! in PTX semantics gathers its inputs from a snapshot; `mma_writes` requires
//! this relation for all 16 by 8 cells of one joint write. Given valid operands,
//! one witness per cell suffices to construct a write, not to prove a property
//! of every possible write.
//! With no joint witness, `mma_sync` gives Unsupported, not a successful no-op.
use super::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::power2::*;

verus! {

/// Exact dyadic form of the independent finite BF16/F32 storage decoding.
/// As in `verimath_model::rounding::binary_value`, the exponent bias is 127. Here the fraction
/// denominator 2^f moves into the exponent instead. With field zero there is
/// no hidden one: BF16 word 1 has m = 1 and e = 1 - 127 - 7 = -133.
/// This conversion itself does not reject an all-ones exponent.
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

/// A row of A and a column of B in ascending contraction order, plus the old F32 C word.
/// Index k pairs `A[row,k]` with `B[k,col]`, not lane k with lane k. The sequences
/// hold raw BF16 halves, not F32 values awaiting conversion. Their lengths
/// and the finiteness of all three sources are obligations of `permits`.
pub ghost struct Bf16Dot {
    pub a: Seq<u16>,
    pub b: Seq<u16>,
    pub c: u32,
}

/// Tight signed interval of the first n words, including zeros and subnormals.
/// None means an empty or missing prefix or a nonfinite member, not `[0,0]`.
/// Extend the interval by comparing decoded values: unsigned word order would
/// put a negative BF16 above every positive BF16.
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

impl Bf16Dot {
    /// Exact C + sum(A*B) and |C| + sum(|A*B|). No intermediate rounding.
    /// Start both sums with C's contribution, even for n = 0. With C = 0,
    /// products +1 and -1 and all other products zero, the pair is (0, 2).
    /// The relative error term therefore survives perfect cancellation.
    /// Prefix recursion defines the reference, not a hardware reduction order.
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
    /// Fix the target and input words before testing d. The ranges, exact sum x,
    /// magnitude sum m and error radius err are independent of that candidate.
    pub open spec fn permits(self, arch: TargetArch, d: u32) -> bool {
        let p = spec_hw_profile(arch);
        match (bf16_range(self.a, 16), bf16_range(self.b, 16)) {
            (Some(a), Some(b)) => {
                let (x, m) = self.sums(16);
                // Use the same radius as spec_hw_bf16_mma_step_axiom, but
                // here to test headroom. The alignment term depends on the
                // two signed input intervals, not on the rounded output.
                let err = rat_add(
                    rat_mul(dy_to_rat(p.mma_bf16_step_rel), m),
                    rat_add(
                        dy_to_rat(p.mma_bf16_step_abs),
                        spec_bf16_subnormal_anchor_bound(p, a, b),
                    ),
                );
                // Successful ranges cover the first 16 words; reject extra
                // words too. The triangle inequality gives |x| <= m, so
                // checking m + err is stricter than just checking |x| or d.
                // Even C = max finite with zero products fails: the positive
                // allowance extends past the limit. This is a model exclusion,
                // not a prediction that such an instruction overflows.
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

} // verus!
/// Nonemptiness of one BF16 MMA cell and the error guarantee for every permitted word.
/// Nearest-even supplies an existence witness, not a restriction on the device result.
pub mod feasibility {
    use super::*;
    use verimath_model::rounding::*;

    verus! {

impl Bf16Dot {
    /// Independent real reference on the decoded operands. `Number::times` multiplies
    /// magnitudes, and `plus` adds them without cancellation, including the old C.
    pub open spec fn decoded(self, n: nat) -> Number
        recommends
            n <= self.a.len(),
            n <= self.b.len(),
    {
        exact(Storage::F32.decode(self.c as int)).plus(
            sum(
                n,
                |k: int|
                    exact(Storage::Bf16.decode(self.a[k] as int)).times(
                        exact(Storage::Bf16.decode(self.b[k] as int)),
                    ),
            ),
        )
    }

    /// The radius used in both the headroom check and the output comparison.
    pub open spec fn radius(self, arch: TargetArch) -> SpecRat
        recommends
            self.a.len() == 16 && self.b.len() == 16,
            bf16_range(self.a, 16) is Some,
            bf16_range(self.b, 16) is Some,
    {
        let p = spec_hw_profile(arch);
        let a = bf16_range(self.a, 16)->Some_0;
        let b = bf16_range(self.b, 16)->Some_0;
        rat_add(
            rat_mul(dy_to_rat(p.mma_bf16_step_rel), self.sums(16).1),
            rat_add(dy_to_rat(p.mma_bf16_step_abs), spec_bf16_subnormal_anchor_bound(p, a, b)),
        )
    }

    /// Exactly the input-side guards of `permits`. Neither a candidate output
    /// nor a rounding-mode or accumulation-order assumption is needed.
    pub open spec fn has_headroom(self, arch: TargetArch) -> bool {
        &&& self.a.len() == 16 && self.b.len() == 16
        &&& Storage::F32.finite(self.c as int)
        &&& bf16_range(self.a, 16) is Some
        &&& bf16_range(self.b, 16) is Some
        &&& spec_hw_f32_finite(spec_hw_profile(arch), rat_add(self.sums(16).1, self.radius(arch)))
    }
}

} // verus!
}
