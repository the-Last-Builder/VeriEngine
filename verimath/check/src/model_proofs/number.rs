//! Proof laws for exact rational (`SpecRat`) and dyadic (`CoreDy`) representations.
use verimath_model::number::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

// `opaque` keeps nonlinear products out of automatic unfolding. `reveal`
// exposes each definition locally; the postconditions let callers use these
// particular equations without unfolding every rational in their proof.
pub proof fn lemma_rat_defs(a: SpecRat, b: SpecRat)
    ensures
        rat_eq(a, b) == (a.num * (b.den as int) == b.num * (a.den as int)),
        rat_le(a, b) == (a.num * (b.den as int) <= b.num * (a.den as int)),
        rat_lt(a, b) == (a.num * (b.den as int) < b.num * (a.den as int)),
        rat_neg(a) == (SpecRat { num: -a.num, den: a.den }),
        rat_abs(a) == (SpecRat {
            num: if a.num >= 0 {
                a.num
            } else {
                -a.num
            },
            den: a.den,
        }),
        rat_add(a, b) == (SpecRat {
            num: a.num * (b.den as int) + b.num * (a.den as int),
            den: a.den * b.den,
        }),
        rat_sub(a, b) == (SpecRat {
            num: a.num * (b.den as int) - b.num * (a.den as int),
            den: a.den * b.den,
        }),
        rat_mul(a, b) == (SpecRat { num: a.num * b.num, den: a.den * b.den }),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_neg);
    reveal(rat_abs);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_mul);
}

// Only negative exponents need a denominator proof: the other branch uses
// one. `lemma_pow2_pos` rules out zero regardless of the significand.
pub proof fn lemma_dy_to_rat_def(d: CoreDy)
    ensures
        dy_to_rat(d) == dy_int_to_rat(d.m as int, d.e as int),
        dy_int_to_rat(d.m as int, d.e as int) == if d.e >= 0 {
            SpecRat { num: (d.m as int) * (pow2(d.e as nat) as int), den: 1nat }
        } else {
            SpecRat { num: d.m as int, den: pow2((-d.e) as nat) }
        },
        rat_wf(dy_to_rat(d)),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    if d.e < 0 {
        lemma_pow2_pos((-d.e) as nat);
    }
}

pub proof fn lemma_dy_int_to_rat_def(m: int, e: int)
    ensures
        dy_int_to_rat(m, e) == if e >= 0 {
            SpecRat { num: m * (pow2(e as nat) as int), den: 1nat }
        } else {
            SpecRat { num: m, den: pow2((-e) as nat) }
        },
        rat_wf(dy_int_to_rat(m, e)),
{
    reveal(dy_int_to_rat);
    if e < 0 {
        lemma_pow2_pos((-e) as nat);
    }
}

} // verus!
