//! Verified outward-rounded dyadic rational arithmetic (`CoreDy`) without bit-vector shifts.
use super::bit_mask_u128;
use super::rat::*;
use crate::model_proofs::number as number_proofs;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

broadcast use group_rat_order;

mod dy_wf_broadcast {
    use super::*;

    pub broadcast proof fn lemma_rat_wf_dy_bcast(d: CoreDy)
        ensures
            rat_wf(#[trigger] dy_to_rat(d)),
    {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        if d.e < 0 {
            lemma_pow2_pos((-d.e) as nat);
        }
    }

    pub broadcast proof fn lemma_rat_wf_dy_int_bcast(m: int, e: int)
        ensures
            rat_wf(#[trigger] dy_int_to_rat(m, e)),
    {
        reveal(dy_int_to_rat);
        if e < 0 {
            lemma_pow2_pos((-e) as nat);
        }
    }

}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub broadcast group group_dy_wf {
    dy_wf_broadcast::lemma_rat_wf_dy_bcast,
    dy_wf_broadcast::lemma_rat_wf_dy_int_bcast,
}

pub proof fn lemma_dy_to_rat_wf(d: CoreDy)
    ensures
        rat_wf(dy_to_rat(d)),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    if d.e < 0 {
        lemma_pow2_pos((-d.e) as nat);
    }
}

pub proof fn lemma_dy_int_wf(m: int, e: int)
    ensures
        rat_wf(dy_int_to_rat(m, e)),
{
    reveal(dy_int_to_rat);
    if e < 0 {
        lemma_pow2_pos((-e) as nat);
    }
}

pub proof fn lemma_dy_zero_one_rat()
    ensures
        rat_wf(dy_to_rat(CoreDy { m: 0, e: 0 })),
        dy_to_rat(CoreDy { m: 0, e: 0 }) == rat_zero(),
        rat_eq(dy_to_rat(CoreDy { m: 0, e: 0 }), rat_zero()),
        rat_wf(dy_to_rat(CoreDy { m: 1, e: 0 })),
        dy_to_rat(CoreDy { m: 1, e: 0 }) == rat_one(),
        rat_eq(dy_to_rat(CoreDy { m: 1, e: 0 }), rat_one()),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    lemma2_to64();
    assert(pow2(0) == 1);
}

/// Executable zero constructor refining the declarative rational model.
pub fn core_dy_zero() -> (d: CoreDy)
    ensures
        d.m == 0,
        d.e == 0,
        rat_wf(dy_to_rat(d)),
        dy_to_rat(d) == rat_zero(),
        rat_eq(dy_to_rat(d), rat_zero()),
{
    let d = CoreDy { m: 0, e: 0 };
    proof {
        lemma_dy_zero_one_rat();
    }
    d
}

/// Executable one constructor refining the declarative rational model.
pub fn core_dy_one() -> (d: CoreDy)
    ensures
        d.m == 1,
        d.e == 0,
        rat_wf(dy_to_rat(d)),
        dy_to_rat(d) == rat_one(),
        rat_eq(dy_to_rat(d), rat_one()),
{
    let d = CoreDy { m: 1, e: 0 };
    proof {
        lemma_dy_zero_one_rat();
    }
    d
}

proof fn lemma_dy_from_int_rat(v: i64)
    ensures
        rat_wf(dy_to_rat(CoreDy { m: v as i128, e: 0 })),
        dy_to_rat(CoreDy { m: v as i128, e: 0 }) == rat_from_int(v as int),
        rat_eq(dy_to_rat(CoreDy { m: v as i128, e: 0 }), rat_from_int(v as int)),
{
    let d = CoreDy { m: v as i128, e: 0 };
    number_proofs::lemma_dy_to_rat_def(d);
    number_proofs::lemma_rat_defs(dy_to_rat(d), rat_from_int(v as int));
    lemma2_to64();
    assert(pow2(0) == 1);
    assert((v as i128) as int == v as int);
    assert(dy_to_rat(d) == SpecRat { num: v as int, den: 1nat });
    assert(rat_from_int(v as int) == SpecRat { num: v as int, den: 1nat });
}

/// Executable integer constructor refining the declarative rational model.
pub fn core_dy_from_int(v: i64) -> (d: CoreDy)
    ensures
        d.m == v as i128,
        d.e == 0,
        rat_wf(dy_to_rat(d)),
        dy_to_rat(d) == rat_from_int(v as int),
        rat_eq(dy_to_rat(d), rat_from_int(v as int)),
{
    let d = CoreDy { m: v as i128, e: 0 };
    proof {
        lemma_dy_from_int_rat(v);
    }
    d
}

pub proof fn lemma_dy_nonneg_iff(d: CoreDy)
    ensures
        rat_wf(dy_to_rat(d)),
        rat_le(rat_zero(), dy_to_rat(d)) <==> d.m >= 0,
        rat_lt(rat_zero(), dy_to_rat(d)) <==> d.m > 0,
        rat_le(dy_to_rat(d), rat_zero()) <==> d.m <= 0,
        rat_lt(dy_to_rat(d), rat_zero()) <==> d.m < 0,
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    if d.e >= 0 {
        lemma_pow2_pos(d.e as nat);
        let p = pow2(d.e as nat) as int;
        lemma_mul_basics(p);
        if d.m > 0 {
            lemma_mul_strictly_positive(d.m as int, p);
        } else if d.m < 0 {
            lemma_mul_inequality(d.m as int, -1, p);
            lemma_mul_unary_negation(1, p);
        }
    } else {
        lemma_pow2_pos((-d.e) as nat);
    }
}

proof fn lemma_dy_int_zero(e: int)
    ensures
        rat_eq(dy_int_to_rat(0, e), rat_zero()),
{
    reveal(dy_int_to_rat);
    reveal(rat_eq);
    if e >= 0 {
        lemma_mul_basics(pow2(e as nat) as int);
    } else {
        lemma_mul_basics(pow2((-e) as nat) as int);
    }
}

proof fn lemma_dy_int_cmp(m1: int, e1: int, m2: int, e2: int)
    requires
        e1 >= e2,
    ensures
        rat_le(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2)) <==> m1 * (pow2(
            (e1 - e2) as nat,
        ) as int) <= m2,
        rat_lt(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2)) <==> m1 * (pow2(
            (e1 - e2) as nat,
        ) as int) < m2,
        rat_eq(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2)) <==> m1 * (pow2(
            (e1 - e2) as nat,
        ) as int) == m2,
{
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_eq);
    let d: nat = (e1 - e2) as nat;
    lemma_pow2_pos(d);
    if e2 >= 0 {
        lemma_pow2_adds(e2 as nat, d);
        lemma_pow2_pos(e2 as nat);
        let p2 = pow2(e2 as nat) as int;
        let pd = pow2(d) as int;
        assert(pow2(e1 as nat) as int == p2 * pd);
        lemma_mul_basics(m1 * (p2 * pd));
        lemma_mul_basics(m2 * p2);
        lemma_mul_is_commutative(p2, pd);
        lemma_mul_is_associative(m1, pd, p2);
        assert(m1 * (p2 * pd) == (m1 * pd) * p2);
        if (m1 * pd) * p2 <= m2 * p2 {
            lemma_int_mul_cancel_pos(m1 * pd, m2, p2);
        }
        if m1 * pd <= m2 {
            lemma_mul_inequality(m1 * pd, m2, p2);
        }
        if (m1 * pd) * p2 < m2 * p2 {
            if m1 * pd >= m2 {
                lemma_mul_inequality(m2, m1 * pd, p2);
                assert(false);
            }
        }
        if m1 * pd < m2 {
            lemma_mul_inequality(m1 * pd + 1, m2, p2);
            lemma_mul_is_distributive_add_other_way(p2, m1 * pd, 1);
            lemma_mul_basics(p2);
        }
    } else if e1 >= 0 {
        lemma_pow2_adds(e1 as nat, (-e2) as nat);
        assert((e1 as nat) + ((-e2) as nat) == d);
        lemma_mul_basics(m2);
        lemma_mul_is_associative(m1, pow2(e1 as nat) as int, pow2((-e2) as nat) as int);
        assert((m1 * (pow2(e1 as nat) as int)) * (pow2((-e2) as nat) as int) == m1 * (pow2(
            d,
        ) as int));
    } else {
        lemma_pow2_adds((-e1) as nat, d);
        lemma_pow2_pos((-e1) as nat);
        let p1 = pow2((-e1) as nat) as int;
        let pd = pow2(d) as int;
        assert(pow2((-e2) as nat) as int == p1 * pd);
        lemma_mul_is_commutative(p1, pd);
        lemma_mul_is_associative(m1, pd, p1);
        assert(m1 * (p1 * pd) == (m1 * pd) * p1);
        if (m1 * pd) * p1 <= m2 * p1 {
            lemma_int_mul_cancel_pos(m1 * pd, m2, p1);
        }
        if m1 * pd <= m2 {
            lemma_mul_inequality(m1 * pd, m2, p1);
        }
        if (m1 * pd) * p1 < m2 * p1 {
            if m1 * pd >= m2 {
                lemma_mul_inequality(m2, m1 * pd, p1);
                assert(false);
            }
        }
        if m1 * pd < m2 {
            lemma_mul_inequality(m1 * pd + 1, m2, p1);
            lemma_mul_is_distributive_add_other_way(p1, m1 * pd, 1);
            lemma_mul_basics(p1);
        }
    }
}

proof fn lemma_dy_int_shift(m: int, e: int, k: nat)
    ensures
        rat_eq(dy_int_to_rat(m * (pow2(k) as int), e - (k as int)), dy_int_to_rat(m, e)),
{
    lemma_dy_int_cmp(m, e, m * (pow2(k) as int), e - (k as int));
    lemma_rat_eq_sym(dy_int_to_rat(m, e), dy_int_to_rat(m * (pow2(k) as int), e - (k as int)));
}

proof fn lemma_dy_int_add_same_exp(m1: int, m2: int, e: int)
    ensures
        rat_eq(rat_add(dy_int_to_rat(m1, e), dy_int_to_rat(m2, e)), dy_int_to_rat(m1 + m2, e)),
{
    reveal(dy_int_to_rat);
    reveal(rat_eq);
    reveal(rat_add);
    if e >= 0 {
        let p = pow2(e as nat) as int;
        lemma_mul_is_distributive_add_other_way(p, m1, m2);
        lemma_mul_basics(m1 * p);
        lemma_mul_basics(m2 * p);
        lemma_mul_basics((m1 + m2) * p);
        lemma_mul_basics((m1 * p) * 1 + (m2 * p) * 1);
        assert(((m1 * p) * 1 + (m2 * p) * 1) * 1 == ((m1 + m2) * p) * (1 * 1));
    } else {
        let p = pow2((-e) as nat) as int;
        lemma_mul_is_distributive_add_other_way(p, m1, m2);
        lemma_mul_is_associative(m1 + m2, p, p);
    }
}

proof fn lemma_dy_int_mul(m1: int, e1: int, m2: int, e2: int)
    ensures
        rat_eq(
            rat_mul(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2)),
            dy_int_to_rat(m1 * m2, e1 + e2),
        ),
{
    reveal(dy_int_to_rat);
    reveal(rat_eq);
    reveal(rat_mul);
    let e = e1 + e2;
    if e1 >= 0 && e2 >= 0 {
        lemma_pow2_adds(e1 as nat, e2 as nat);
        lemma_int_swap_mul4(m1, pow2(e1 as nat) as int, m2, pow2(e2 as nat) as int);
    } else if e1 < 0 && e2 < 0 {
        lemma_pow2_adds((-e1) as nat, (-e2) as nat);
        assert((pow2((-e1) as nat) as int) * (pow2((-e2) as nat) as int) == pow2(
            (-e) as nat,
        ) as int);
    } else if e1 >= 0 && e2 < 0 {
        if e >= 0 {
            lemma_pow2_adds(e as nat, (-e2) as nat);
            let pe = pow2(e as nat) as int;
            let p2 = pow2((-e2) as nat) as int;
            assert(pow2(e1 as nat) as int == pe * p2);
            lemma_mul_basics(p2);
            lemma_mul_basics((m1 * (pe * p2)) * m2);
            lemma_mul_is_associative(m1, pe, p2);
            lemma_mul_is_associative(m1 * pe, p2, m2);
            lemma_mul_is_commutative(p2, m2);
            lemma_mul_is_associative(m1 * pe, m2, p2);
            lemma_mul_is_associative(m1, pe, m2);
            lemma_mul_is_commutative(pe, m2);
            lemma_mul_is_associative(m1, m2, pe);
        } else {
            lemma_pow2_adds(e1 as nat, (-e) as nat);
            let p1 = pow2(e1 as nat) as int;
            let pe = pow2((-e) as nat) as int;
            assert(pow2((-e2) as nat) as int == p1 * pe);
            lemma_mul_basics(p1 * pe);
            lemma_mul_is_associative(m1, p1, m2);
            lemma_mul_is_commutative(p1, m2);
            lemma_mul_is_associative(m1, m2, p1);
            lemma_mul_is_associative(m1 * m2, p1, pe);
        }
    } else {
        if e >= 0 {
            lemma_pow2_adds(e as nat, (-e1) as nat);
            let pe = pow2(e as nat) as int;
            let p1 = pow2((-e1) as nat) as int;
            assert(pow2(e2 as nat) as int == pe * p1);
            lemma_mul_basics(p1);
            lemma_mul_basics(m1 * (m2 * (pe * p1)));
            lemma_mul_is_associative(m2, pe, p1);
            lemma_mul_is_associative(m1, m2 * pe, p1);
            lemma_mul_is_associative(m1, m2, pe);
        } else {
            lemma_pow2_adds(e2 as nat, (-e) as nat);
            let p2 = pow2(e2 as nat) as int;
            let pe = pow2((-e) as nat) as int;
            assert(pow2((-e1) as nat) as int == p2 * pe);
            lemma_mul_basics(p2 * pe);
            lemma_mul_is_associative(m1, m2, p2);
            lemma_mul_is_associative(m1 * m2, p2, pe);
        }
    }
}

proof fn lemma_dy_int_neg(m: int, e: int)
    ensures
        rat_eq(rat_neg(dy_int_to_rat(m, e)), dy_int_to_rat(-m, e)),
{
    reveal(dy_int_to_rat);
    reveal(rat_eq);
    reveal(rat_neg);
    if e >= 0 {
        let p = pow2(e as nat) as int;
        lemma_mul_unary_negation(m, p);
    }
}

proof fn lemma_dy_int_eq_neg(m1: int, e1: int, m2: int, e2: int)
    requires
        rat_eq(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2)),
    ensures
        rat_eq(dy_int_to_rat(-m1, e1), dy_int_to_rat(-m2, e2)),
{
    lemma_dy_int_wf(m1, e1);
    lemma_dy_int_wf(m2, e2);
    lemma_dy_int_wf(-m1, e1);
    lemma_dy_int_wf(-m2, e2);
    lemma_dy_int_neg(m1, e1);
    lemma_dy_int_neg(m2, e2);
    lemma_rat_wf_ops(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2));
    lemma_rat_neg_props(dy_int_to_rat(m1, e1), dy_int_to_rat(m2, e2));
    lemma_rat_neg_props(dy_int_to_rat(m2, e2), dy_int_to_rat(m1, e1));
    lemma_rat_le_antisym(rat_neg(dy_int_to_rat(m1, e1)), rat_neg(dy_int_to_rat(m2, e2)));
    lemma_rat_eq_sym(rat_neg(dy_int_to_rat(m1, e1)), dy_int_to_rat(-m1, e1));
    lemma_rat_eq_trans(
        dy_int_to_rat(-m1, e1),
        rat_neg(dy_int_to_rat(m1, e1)),
        rat_neg(dy_int_to_rat(m2, e2)),
    );
    lemma_rat_eq_trans(
        dy_int_to_rat(-m1, e1),
        rat_neg(dy_int_to_rat(m2, e2)),
        dy_int_to_rat(-m2, e2),
    );
}

/// Computes `2^k` as `i128` using integer multiplication (zero bit-vector shifts).
fn pow2_i128(k: u32) -> (p: i128)
    requires
        k <= 125,
    ensures
        p as nat == pow2(k as nat),
        p > 0,
{
    let pu = bit_mask_u128(k);
    proof {
        lemma2_to64();
        lemma_pow2_strictly_increases(k as nat, 126nat);
        lemma_pow2_unfold(64);
        assert(pow2(64) == 0x1_0000_0000_0000_0000nat);
        assert(pow2(62) == 0x4000_0000_0000_0000nat) by {
            lemma_pow2_unfold(63);
        }
        lemma_pow2_adds(64, 62);
        assert(pow2(126) <= i128::MAX as nat);
    }
    pu as i128
}

proof fn lemma_pow2_128_eq()
    ensures
        pow2(128) == (u128::MAX as nat) + 1,
        pow2(127) == (i128::MAX as nat) + 1,
        pow2(126) * 2 == pow2(127),
        pow2(125) * 2 == pow2(126),
        pow2(127) * 2 == pow2(128),
{
    lemma2_to64();
    assert(pow2(64) == 0x1_0000_0000_0000_0000nat);
    lemma_pow2_adds(64, 64);
    lemma_pow2_unfold(128);
    lemma_pow2_unfold(127);
    lemma_pow2_unfold(126);
}

fn abs_i128_to_u128(x: i128) -> (mag: u128)
    ensures
        (mag as int) == if x >= 0 {
            x as int
        } else {
            -(x as int)
        },
{
    if x >= 0 {
        x as u128
    } else if x == i128::MIN {
        let p = bit_mask_u128(127);
        proof {
            lemma_pow2_128_eq();
        }
        p
    } else {
        (-x) as u128
    }
}

/// Computes exact bit length of positive `x: u128` (`pow2(bits - 1) <= x < pow2(bits)`),
/// using Euclidean division by 2 (zero bit-vector shifts).
fn bit_len_u128(x: u128) -> (bits: u32)
    requires
        x > 0,
    ensures
        1 <= bits <= 128,
        pow2((bits - 1) as nat) <= x as nat,
        (x as nat) < pow2(bits as nat),
{
    let mut cur: u128 = x;
    let mut bits: u32 = 0;
    proof {
        lemma2_to64();
        assert(pow2(0) == 1);
    }
    while cur > 0
        invariant
            0 <= bits <= 128,
            (cur as int) == (x as int) / (pow2(bits as nat) as int),
            bits > 0 ==> pow2((bits - 1) as nat) <= x as nat,
        decreases cur,
    {
        proof {
            lemma_pow2_128_eq();
            if bits == 128 {
                lemma_fundamental_div_mod(x as int, pow2(128) as int);
                assert(false);
            }
            lemma_pow2_pos(bits as nat);
            lemma_fundamental_div_mod(x as int, pow2(bits as nat) as int);
            assert(pow2(bits as nat) <= x as nat) by {
                lemma_mul_inequality(1, cur as int, pow2(bits as nat) as int);
                lemma_mul_is_commutative(cur as int, pow2(bits as nat) as int);
            }
            lemma_pow2_unfold((bits + 1) as nat);
            lemma_div_denominator(x as int, pow2(bits as nat) as int, 2);
            lemma_mul_is_commutative(pow2(bits as nat) as int, 2);
        }
        cur = cur / 2;
        bits = bits + 1;
    }
    proof {
        lemma_pow2_pos(bits as nat);
        lemma_fundamental_div_mod(x as int, pow2(bits as nat) as int);
        lemma_mul_basics(pow2(bits as nat) as int);
    }
    bits
}

fn strip_tz_u128(mag_in: u128, e_in: i128) -> (res: (u128, i128))
    requires
        mag_in > 0,
        e_in <= CORE_DY_MAX_EXP as i128,
    ensures
        res.0 > 0,
        res.0 <= mag_in,
        e_in <= res.1 <= CORE_DY_MAX_EXP as i128,
        rat_eq(
            dy_int_to_rat(res.0 as int, res.1 as int),
            dy_int_to_rat(mag_in as int, e_in as int),
        ),
{
    let mut mag: u128 = mag_in;
    let mut e: i128 = e_in;
    while mag % 2 == 0 && e < CORE_DY_MAX_EXP as i128
        invariant
            mag > 0,
            mag <= mag_in,
            e_in <= e <= CORE_DY_MAX_EXP as i128,
            rat_eq(dy_int_to_rat(mag as int, e as int), dy_int_to_rat(mag_in as int, e_in as int)),
        decreases mag,
    {
        let next_mag = mag / 2;
        let next_e = e + 1;
        proof {
            lemma_dy_int_wf(mag as int, e as int);
            lemma_dy_int_wf(next_mag as int, next_e as int);
            lemma_dy_int_wf(mag_in as int, e_in as int);
            lemma2_to64();
            assert(pow2(1) == 2);
            assert((next_mag as int) * (pow2(1) as int) == (mag as int));
            lemma_dy_int_shift(next_mag as int, next_e as int, 1nat);
            lemma_rat_eq_sym(
                dy_int_to_rat(mag as int, e as int),
                dy_int_to_rat(next_mag as int, next_e as int),
            );
            lemma_rat_eq_trans(
                dy_int_to_rat(next_mag as int, next_e as int),
                dy_int_to_rat(mag as int, e as int),
                dy_int_to_rat(mag_in as int, e_in as int),
            );
        }
        mag = next_mag;
        e = next_e;
    }
    (mag, e)
}

proof fn lemma_round_shift_directed(
    neg: bool,
    mag: int,
    q: int,
    rem: int,
    p: int,
    sh: nat,
    e: int,
    round_up: bool,
)
    requires
        mag >= 0,
        q >= 0,
        0 <= rem < p,
        p == pow2(sh) as int,
        mag == q * p + rem,
    ensures
        ({
            let round_away = (!neg && round_up) || (neg && !round_up);
            let q2 = if round_away && rem != 0 {
                q + 1
            } else {
                q
            };
            let orig_m = if neg {
                -mag
            } else {
                mag
            };
            let new_m = if neg {
                -q2
            } else {
                q2
            };
            if round_up {
                rat_le(dy_int_to_rat(orig_m, e), dy_int_to_rat(new_m, e + (sh as int)))
            } else {
                rat_le(dy_int_to_rat(new_m, e + (sh as int)), dy_int_to_rat(orig_m, e))
            }
        }),
{
    let round_away = (!neg && round_up) || (neg && !round_up);
    let q2 = if round_away && rem != 0 {
        q + 1
    } else {
        q
    };
    let orig_m = if neg {
        -mag
    } else {
        mag
    };
    let new_m = if neg {
        -q2
    } else {
        q2
    };
    lemma_dy_int_wf(orig_m, e);
    lemma_dy_int_wf(new_m, e + (sh as int));
    lemma_dy_int_wf(new_m * p, e);
    lemma_dy_int_cmp(new_m, e + (sh as int), orig_m, e);
    lemma_dy_int_cmp(orig_m, e, new_m * p, e);
    lemma2_to64();
    assert(pow2(0) == 1);
    lemma_mul_basics(orig_m);
    lemma_mul_is_distributive_add_other_way(p, q, 1);
    lemma_mul_basics(p);
    if !neg {
        if round_up {
            assert(orig_m <= new_m * p);
            assert(rat_le(dy_int_to_rat(orig_m, e), dy_int_to_rat(new_m * p, e)));
            lemma_dy_int_shift(new_m, e + (sh as int), sh);
            lemma_rat_eq_le_congr(
                dy_int_to_rat(orig_m, e),
                dy_int_to_rat(orig_m, e),
                dy_int_to_rat(new_m * p, e),
                dy_int_to_rat(new_m, e + (sh as int)),
            );
        } else {
            assert(new_m * p <= orig_m);
        }
    } else {
        lemma_mul_unary_negation(q2, p);
        if round_up {
            assert(orig_m <= new_m * p);
            assert(rat_le(dy_int_to_rat(orig_m, e), dy_int_to_rat(new_m * p, e)));
            lemma_dy_int_shift(new_m, e + (sh as int), sh);
            lemma_rat_eq_le_congr(
                dy_int_to_rat(orig_m, e),
                dy_int_to_rat(orig_m, e),
                dy_int_to_rat(new_m * p, e),
                dy_int_to_rat(new_m, e + (sh as int)),
            );
        } else {
            assert(new_m * p <= orig_m);
        }
    }
}

/// Outward-directed underflow when `|mag * 2^e| < 2^CORE_DY_MIN_EXP`.
fn dy_underflow_tiny(neg: bool, mag: u128, e: i128, max_bits: u32, round_up: bool) -> (d: CoreDy)
    requires
        1 <= max_bits <= 125,
        e < CORE_DY_MIN_EXP as i128,
        (mag as nat) < pow2(((CORE_DY_MIN_EXP as int) - (e as int)) as nat),
    ensures
        ({
            let orig_m: int = if neg {
                -(mag as int)
            } else {
                mag as int
            };
            rat_wf(dy_to_rat(d)) && (if !neg {
                d.m >= 0
            } else {
                d.m <= 0
            }) && (if d.m >= 0 {
                d.m as int
            } else {
                -(d.m as int)
            }) < pow2(max_bits as nat) && CORE_DY_MIN_EXP <= d.e <= CORE_DY_MAX_EXP && (
            if round_up {
                rat_le(dy_int_to_rat(orig_m, e as int), dy_to_rat(d))
            } else {
                rat_le(dy_to_rat(d), dy_int_to_rat(orig_m, e as int))
            })
        }),
{
    let round_away = (!neg && round_up) || (neg && !round_up);
    let d = if round_away {
        CoreDy {
            m: if neg {
                -1
            } else {
                1
            },
            e: CORE_DY_MIN_EXP,
        }
    } else {
        core_dy_zero()
    };
    proof {
        reveal(dy_to_rat);
        lemma_dy_to_rat_wf(d);
        let orig_m: int = if neg {
            -(mag as int)
        } else {
            mag as int
        };
        lemma_dy_int_wf(orig_m, e as int);
        lemma_pow2_pos(max_bits as nat);
        lemma2_to64();
        assert(pow2(1) == 2);
        if max_bits > 1 {
            lemma_pow2_strictly_increases(1nat, max_bits as nat);
        }
        assert(pow2(max_bits as nat) >= 2);
        let delta: nat = ((CORE_DY_MIN_EXP as int) - (e as int)) as nat;
        lemma_dy_int_wf(pow2(delta) as int, e as int);
        lemma_dy_int_wf(0, e as int);
        lemma_dy_int_cmp(d.m as int, d.e as int, orig_m, e as int);
        if round_away {
            if !neg {
                lemma_dy_int_shift(1, CORE_DY_MIN_EXP as int, delta);
                lemma_dy_int_cmp(orig_m, e as int, pow2(delta) as int, e as int);
                assert(pow2(0) == 1);
                lemma_mul_basics(orig_m);
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(orig_m, e as int),
                    dy_int_to_rat(orig_m, e as int),
                    dy_int_to_rat(pow2(delta) as int, e as int),
                    dy_to_rat(d),
                );
            } else {
                lemma_mul_unary_negation(1, pow2(delta) as int);
                lemma_mul_basics(pow2(delta) as int);
            }
        } else {
            lemma_dy_zero_one_rat();
            lemma_dy_int_zero(e as int);
            assert(pow2(0) == 1);
            lemma_mul_basics(0);
            lemma_mul_basics(orig_m);
            if !neg {
                lemma_dy_int_cmp(0, e as int, orig_m, e as int);
                lemma_rat_eq_le_congr(
                    dy_to_rat(d),
                    dy_int_to_rat(0, e as int),
                    dy_int_to_rat(orig_m, e as int),
                    dy_int_to_rat(orig_m, e as int),
                );
            } else {
                lemma_dy_int_cmp(orig_m, e as int, 0, e as int);
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(orig_m, e as int),
                    dy_int_to_rat(orig_m, e as int),
                    dy_int_to_rat(0, e as int),
                    dy_to_rat(d),
                );
            }
        }
    }
    d
}

/// Strips trailing zeros and rounds magnitude outward to `< 2^max_bits`.
fn dy_round_mag_bits(neg: bool, mag_in: u128, e_in: i128, max_bits: u32, round_up: bool) -> (res: (
    u128,
    i128,
))
    requires
        mag_in > 0,
        1 <= max_bits <= 125,
        e_in <= CORE_DY_MAX_EXP as i128,
        e_in >= (CORE_DY_MIN_EXP as i128) - 256,
    ensures
        ({
            let orig_m: int = if neg {
                -(mag_in as int)
            } else {
                mag_in as int
            };
            let new_m: int = if neg {
                -(res.0 as int)
            } else {
                res.0 as int
            };
            (res.0 as nat) < pow2(max_bits as nat) && res.1 >= (CORE_DY_MIN_EXP as i128) - 256
                && res.1 <= (CORE_DY_MAX_EXP as i128) + 256 && (if round_up {
                rat_le(dy_int_to_rat(orig_m, e_in as int), dy_int_to_rat(new_m, res.1 as int))
            } else {
                rat_le(dy_int_to_rat(new_m, res.1 as int), dy_int_to_rat(orig_m, e_in as int))
            })
        }),
{
    let round_away = (!neg && round_up) || (neg && !round_up);
    let (mut mag, mut e) = strip_tz_u128(mag_in, e_in);
    proof {
        if neg {
            lemma_dy_int_eq_neg(mag as int, e as int, mag_in as int, e_in as int);
        }
    }

    let bits = bit_len_u128(mag);
    if bits > max_bits {
        let sh = bits - max_bits;
        let p = bit_mask_u128(sh);
        let q0 = mag / p;
        let rem = mag % p;
        let ghost prev_mag = mag;
        let ghost prev_e = e;
        proof {
            lemma_fundamental_div_mod(mag as int, p as int);
            lemma_pow2_adds(max_bits as nat, sh as nat);
            assert((q0 as nat) < pow2(max_bits as nat)) by {
                if (q0 as nat) >= pow2(max_bits as nat) {
                    lemma_mul_inequality(pow2(max_bits as nat) as int, q0 as int, p as int);
                    lemma_mul_is_commutative(p as int, q0 as int);
                    assert(false);
                }
            }
            lemma_pow2_128_eq();
            lemma_pow2_strictly_increases(max_bits as nat, 127nat);
        }
        let mut q = if round_away && rem != 0 {
            q0 + 1
        } else {
            q0
        };
        let mut next_e = e + (sh as i128);
        proof {
            lemma_round_shift_directed(
                neg,
                prev_mag as int,
                q0 as int,
                rem as int,
                p as int,
                sh as nat,
                prev_e as int,
                round_up,
            );
            let orig_m: int = if neg {
                -(mag_in as int)
            } else {
                mag_in as int
            };
            let prev_m: int = if neg {
                -(prev_mag as int)
            } else {
                prev_mag as int
            };
            let new_m: int = if neg {
                -(q as int)
            } else {
                q as int
            };
            lemma_dy_int_wf(orig_m, e_in as int);
            lemma_dy_int_wf(prev_m, prev_e as int);
            lemma_dy_int_wf(new_m, next_e as int);
            if round_up {
                lemma_rat_le_trans(
                    dy_int_to_rat(orig_m, e_in as int),
                    dy_int_to_rat(prev_m, prev_e as int),
                    dy_int_to_rat(new_m, next_e as int),
                );
            } else {
                lemma_rat_le_trans(
                    dy_int_to_rat(new_m, next_e as int),
                    dy_int_to_rat(prev_m, prev_e as int),
                    dy_int_to_rat(orig_m, e_in as int),
                );
            }
        }
        let p_max = bit_mask_u128(max_bits);
        if q == p_max {
            proof {
                lemma_pow2_unfold(max_bits as nat);
                lemma2_to64();
                assert(pow2(1) == 2);
            }
            let q_half = q / 2;
            let e_plus = next_e + 1;
            proof {
                let m1: int = if neg {
                    -(q as int)
                } else {
                    q as int
                };
                let m2: int = if neg {
                    -(q_half as int)
                } else {
                    q_half as int
                };
                lemma_mul_unary_negation(q_half as int, 2);
                assert(m2 * (pow2(1) as int) == m1);
                lemma_dy_int_shift(m2, e_plus as int, 1nat);
                let orig_m: int = if neg {
                    -(mag_in as int)
                } else {
                    mag_in as int
                };
                lemma_dy_int_wf(orig_m, e_in as int);
                lemma_dy_int_wf(m1, next_e as int);
                lemma_dy_int_wf(m2, e_plus as int);
                if round_up {
                    lemma_rat_le_trans(
                        dy_int_to_rat(orig_m, e_in as int),
                        dy_int_to_rat(m1, next_e as int),
                        dy_int_to_rat(m2, e_plus as int),
                    );
                } else {
                    lemma_rat_le_trans(
                        dy_int_to_rat(m2, e_plus as int),
                        dy_int_to_rat(m1, next_e as int),
                        dy_int_to_rat(orig_m, e_in as int),
                    );
                }
            }
            q = q_half;
            next_e = e_plus;
        }
        mag = q;
        e = next_e;
    } else {
        proof {
            if bits < max_bits {
                lemma_pow2_strictly_increases(bits as nat, max_bits as nat);
            }
        }
    }
    (mag, e)
}

/// Shifts a sub-minimum-exponent `(neg, mag, e)` (`e < CORE_DY_MIN_EXP`) up to `CORE_DY_MIN_EXP` outward.
fn dy_flush_min_exp(neg: bool, mag: u128, e: i128, max_bits: u32, round_up: bool) -> (d: CoreDy)
    requires
        1 <= max_bits <= 125,
        (mag as nat) < pow2(max_bits as nat),
        e < CORE_DY_MIN_EXP as i128,
    ensures
        ({
            let cur_m: int = if neg {
                -(mag as int)
            } else {
                mag as int
            };
            rat_wf(dy_to_rat(d)) && (if !neg {
                d.m >= 0
            } else {
                d.m <= 0
            }) && (if d.m >= 0 {
                d.m as int
            } else {
                -(d.m as int)
            }) < pow2(max_bits as nat) && CORE_DY_MIN_EXP <= d.e <= CORE_DY_MAX_EXP && (
            if round_up {
                rat_le(dy_int_to_rat(cur_m, e as int), dy_to_rat(d))
            } else {
                rat_le(dy_to_rat(d), dy_int_to_rat(cur_m, e as int))
            })
        }),
{
    let sh_i128 = (CORE_DY_MIN_EXP as i128) - e;
    if sh_i128 >= 127 {
        proof {
            lemma_pow2_strictly_increases(max_bits as nat, sh_i128 as nat);
        }
        return dy_underflow_tiny(neg, mag, e, max_bits, round_up);
    }
    let round_away = (!neg && round_up) || (neg && !round_up);
    let sh = sh_i128 as u32;
    let p = bit_mask_u128(sh);
    let q0 = mag / p;
    let rem = mag % p;
    proof {
        lemma_fundamental_div_mod(mag as int, p as int);
        lemma_mul_is_commutative(p as int, q0 as int);
        assert(q0 <= mag) by {
            lemma_mul_inequality(1, p as int, q0 as int);
            lemma_mul_is_commutative(1, q0 as int);
        }
        lemma_pow2_128_eq();
        lemma_pow2_unfold(128);
        lemma_pow2_strictly_increases(max_bits as nat, 127nat);
        assert((q0 as nat) < pow2(127));
    }
    let q = if round_away && rem != 0 {
        q0 + 1
    } else {
        q0
    };
    proof {
        lemma_round_shift_directed(
            neg,
            mag as int,
            q0 as int,
            rem as int,
            p as int,
            sh as nat,
            e as int,
            round_up,
        );
        lemma_pow2_unfold(max_bits as nat);
        lemma_pow2_pos((max_bits - 1) as nat);
        assert(p >= 2) by {
            lemma2_to64();
            if sh > 1 {
                lemma_pow2_strictly_increases(1nat, sh as nat);
            }
            assert(pow2(1) == 2);
        }
        lemma_mul_inequality(2, p as int, q0 as int);
        lemma_mul_is_commutative(2, q0 as int);
        lemma_mul_is_commutative(p as int, q0 as int);
        assert((q as nat) < pow2(max_bits as nat));
    }
    let m: i128 = if neg {
        -(q as i128)
    } else {
        q as i128
    };
    let d = CoreDy { m, e: CORE_DY_MIN_EXP };
    proof {
        reveal(dy_to_rat);
        lemma_dy_to_rat_wf(d);
    }
    d
}

/// Core outward-rounding normalizer from `(neg, mag, e)` to a bounded `CoreDy` with at most
/// `max_bits` significand bits (`1 <= max_bits <= 125`) and exponent in `[MIN_EXP, MAX_EXP]`.
fn core_dy_from_sign_mag_directed(
    neg: bool,
    mag_in: u128,
    e_in: i128,
    max_bits: u32,
    round_up: bool,
) -> (res: Option<CoreDy>)
    requires
        1 <= max_bits <= 125,
    ensures
        match res {
            Some(d) => {
                let orig_m: int = if neg {
                    -(mag_in as int)
                } else {
                    mag_in as int
                };
                rat_wf(dy_to_rat(d)) && (if !neg {
                    d.m >= 0
                } else {
                    d.m <= 0
                }) && (if d.m >= 0 {
                    d.m as int
                } else {
                    -(d.m as int)
                }) < pow2(max_bits as nat) && CORE_DY_MIN_EXP <= d.e <= CORE_DY_MAX_EXP && (
                if round_up {
                    rat_le(dy_int_to_rat(orig_m, e_in as int), dy_to_rat(d))
                } else {
                    rat_le(dy_to_rat(d), dy_int_to_rat(orig_m, e_in as int))
                })
            },
            None => true,
        },
{
    if mag_in == 0 {
        let z = core_dy_zero();
        proof {
            lemma_dy_int_wf(0, e_in as int);
            lemma_dy_int_zero(e_in as int);
            lemma_rat_eq_le_congr(
                dy_int_to_rat(0, e_in as int),
                rat_zero(),
                dy_to_rat(z),
                rat_zero(),
            );
            lemma_rat_eq_le_congr(
                dy_to_rat(z),
                rat_zero(),
                dy_int_to_rat(0, e_in as int),
                rat_zero(),
            );
            lemma_pow2_pos(max_bits as nat);
        }
        return Some(z);
    }
    if e_in > CORE_DY_MAX_EXP as i128 {
        return None;
    }
    if e_in < (CORE_DY_MIN_EXP as i128) - 256 {
        let bits0 = bit_len_u128(mag_in);
        let msb0: i128 = e_in + (bits0 as i128) - 1;
        if msb0 < CORE_DY_MIN_EXP as i128 {
            proof {
                let delta: nat = ((CORE_DY_MIN_EXP as int) - (e_in as int)) as nat;
                if (bits0 as nat) < delta {
                    lemma_pow2_strictly_increases(bits0 as nat, delta);
                }
            }
            return Some(dy_underflow_tiny(neg, mag_in, e_in, max_bits, round_up));
        }
        return None;
    }
    let (mag, e) = dy_round_mag_bits(neg, mag_in, e_in, max_bits, round_up);
    if e > CORE_DY_MAX_EXP as i128 {
        return None;
    }
    if e < CORE_DY_MIN_EXP as i128 {
        let d = dy_flush_min_exp(neg, mag, e, max_bits, round_up);
        proof {
            let orig_m: int = if neg {
                -(mag_in as int)
            } else {
                mag_in as int
            };
            let cur_m: int = if neg {
                -(mag as int)
            } else {
                mag as int
            };
            lemma_dy_int_wf(orig_m, e_in as int);
            lemma_dy_int_wf(cur_m, e as int);
            if round_up {
                lemma_rat_le_trans(
                    dy_int_to_rat(orig_m, e_in as int),
                    dy_int_to_rat(cur_m, e as int),
                    dy_to_rat(d),
                );
            } else {
                lemma_rat_le_trans(
                    dy_to_rat(d),
                    dy_int_to_rat(cur_m, e as int),
                    dy_int_to_rat(orig_m, e_in as int),
                );
            }
        }
        return Some(d);
    }
    proof {
        lemma_pow2_128_eq();
        lemma_pow2_unfold(128);
        lemma_pow2_strictly_increases(max_bits as nat, 127nat);
    }
    let m: i128 = if neg {
        -(mag as i128)
    } else {
        mag as i128
    };
    let d = CoreDy { m, e: e as i64 };
    proof {
        reveal(dy_to_rat);
        lemma_dy_to_rat_wf(d);
    }
    Some(d)
}

/// Rounds `a` downward (`<= a`) to at most `max_bits` significand bits (`1 <= max_bits <= 125`;
/// fails closed to `None` outside that range).
pub fn dy_cap_down(a: CoreDy, max_bits: u32) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => 1 <= max_bits <= 125 && rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(r),
                dy_to_rat(a),
            ) && (if a.m >= 0 {
                r.m >= 0
            } else {
                r.m <= 0
            }) && (if r.m >= 0 {
                r.m as int
            } else {
                -(r.m as int)
            }) < pow2(max_bits as nat) && CORE_DY_MIN_EXP <= r.e <= CORE_DY_MAX_EXP,
            None => true,
        },
{
    if max_bits < 1 {
        return None;
    }
    if max_bits > 125 {
        return None;
    }
    let mag = abs_i128_to_u128(a.m);
    let neg = a.m < 0;
    let res = core_dy_from_sign_mag_directed(neg, mag, a.e as i128, max_bits, false);
    proof {
        reveal(dy_to_rat);
    }
    res
}

/// Rounds `a` upward (`>= a`) to at most `max_bits` significand bits (`1 <= max_bits <= 125`;
/// fails closed to `None` outside that range).
pub fn dy_cap_up(a: CoreDy, max_bits: u32) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => 1 <= max_bits <= 125 && rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(a),
                dy_to_rat(r),
            ) && (if a.m >= 0 {
                r.m >= 0
            } else {
                r.m <= 0
            }) && (if r.m >= 0 {
                r.m as int
            } else {
                -(r.m as int)
            }) < pow2(max_bits as nat) && CORE_DY_MIN_EXP <= r.e <= CORE_DY_MAX_EXP,
            None => true,
        },
{
    if max_bits < 1 {
        return None;
    }
    if max_bits > 125 {
        return None;
    }
    let mag = abs_i128_to_u128(a.m);
    let neg = a.m < 0;
    let res = core_dy_from_sign_mag_directed(neg, mag, a.e as i128, max_bits, true);
    proof {
        reveal(dy_to_rat);
    }
    res
}

/// Compares two positive magnitudes `(mag_a * 2^e_a)` vs `(mag_b * 2^e_b)` without overflow or bit-shifts.
fn cmp_pos_dy(mag_a: u128, e_a: i64, mag_b: u128, e_b: i64) -> (ord: i8)
    requires
        mag_a > 0,
        mag_b > 0,
    ensures
        ord == -1 || ord == 0 || ord == 1,
        ord == -1 <==> rat_lt(
            dy_int_to_rat(mag_a as int, e_a as int),
            dy_int_to_rat(mag_b as int, e_b as int),
        ),
        ord == 0 <==> rat_eq(
            dy_int_to_rat(mag_a as int, e_a as int),
            dy_int_to_rat(mag_b as int, e_b as int),
        ),
        ord == 1 <==> rat_lt(
            dy_int_to_rat(mag_b as int, e_b as int),
            dy_int_to_rat(mag_a as int, e_a as int),
        ),
{
    proof {
        lemma_rat_order_props(
            dy_int_to_rat(mag_a as int, e_a as int),
            dy_int_to_rat(mag_b as int, e_b as int),
        );
    }
    let bits_a = bit_len_u128(mag_a);
    let bits_b = bit_len_u128(mag_b);
    let msb_a: i128 = (e_a as i128) + (bits_a as i128) - 1;
    let msb_b: i128 = (e_b as i128) + (bits_b as i128) - 1;
    if msb_a < msb_b {
        proof {
            lemma_dy_int_wf(mag_a as int, e_a as int);
            lemma_dy_int_wf(mag_b as int, e_b as int);
            let cut: int = (msb_a as int) + 1;
            // `mag_a * 2^e_a < 2^cut <= 2^msb_b <= mag_b * 2^e_b`.
            lemma_dy_int_cmp(1, cut, mag_a as int, e_a as int);
            assert((cut - (e_a as int)) as nat == bits_a as nat);
            assert(rat_lt(dy_int_to_rat(mag_a as int, e_a as int), dy_int_to_rat(1, cut))) by {
                lemma_dy_int_wf(1, cut);
                lemma_dy_int_wf(pow2(bits_a as nat) as int, e_a as int);
                lemma_dy_int_shift(1, cut, bits_a as nat);
                assert(rat_lt(
                    dy_int_to_rat(mag_a as int, e_a as int),
                    dy_int_to_rat(pow2(bits_a as nat) as int, e_a as int),
                )) by {
                    lemma_dy_int_cmp(
                        mag_a as int,
                        e_a as int,
                        pow2(bits_a as nat) as int,
                        e_a as int,
                    );
                    lemma2_to64();
                    assert(pow2(0) == 1);
                }
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(mag_a as int, e_a as int),
                    dy_int_to_rat(mag_a as int, e_a as int),
                    dy_int_to_rat(pow2(bits_a as nat) as int, e_a as int),
                    dy_int_to_rat(1, cut),
                );
            }
            lemma_dy_int_cmp(1, msb_b as int, 1, cut);
            lemma_dy_int_wf(1, cut);
            lemma_dy_int_wf(1, msb_b as int);
            assert(rat_le(dy_int_to_rat(1, cut), dy_int_to_rat(1, msb_b as int))) by {
                let gap: nat = ((msb_b as int) - cut) as nat;
                lemma_pow2_pos(gap);
                lemma_dy_int_wf(pow2(gap) as int, cut);
                lemma_dy_int_shift(1, msb_b as int, gap);
                lemma_dy_int_cmp(1, cut, pow2(gap) as int, cut);
                lemma2_to64();
                assert(pow2(0) == 1);
                lemma_mul_basics(1);
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(pow2(gap) as int, cut),
                    dy_int_to_rat(1, msb_b as int),
                );
            }
            lemma_dy_int_cmp(1, msb_b as int, mag_b as int, e_b as int);
            assert(rat_le(dy_int_to_rat(1, msb_b as int), dy_int_to_rat(mag_b as int, e_b as int)));
            lemma_rat_le_trans(
                dy_int_to_rat(1, cut),
                dy_int_to_rat(1, msb_b as int),
                dy_int_to_rat(mag_b as int, e_b as int),
            );
            if rat_le(
                dy_int_to_rat(mag_b as int, e_b as int),
                dy_int_to_rat(mag_a as int, e_a as int),
            ) {
                lemma_rat_le_trans(
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(mag_b as int, e_b as int),
                    dy_int_to_rat(mag_a as int, e_a as int),
                );
                assert(false);
            }
        }
        return -1;
    }
    if msb_a > msb_b {
        proof {
            lemma_dy_int_wf(mag_a as int, e_a as int);
            lemma_dy_int_wf(mag_b as int, e_b as int);
            let cut: int = (msb_b as int) + 1;
            lemma_dy_int_wf(1, cut);
            lemma_dy_int_wf(1, msb_a as int);
            assert(rat_lt(dy_int_to_rat(mag_b as int, e_b as int), dy_int_to_rat(1, cut))) by {
                lemma_dy_int_wf(pow2(bits_b as nat) as int, e_b as int);
                lemma_dy_int_shift(1, cut, bits_b as nat);
                lemma_dy_int_cmp(mag_b as int, e_b as int, pow2(bits_b as nat) as int, e_b as int);
                lemma2_to64();
                assert(pow2(0) == 1);
                lemma_mul_basics(mag_b as int);
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(mag_b as int, e_b as int),
                    dy_int_to_rat(mag_b as int, e_b as int),
                    dy_int_to_rat(pow2(bits_b as nat) as int, e_b as int),
                    dy_int_to_rat(1, cut),
                );
            }
            assert(rat_le(dy_int_to_rat(1, cut), dy_int_to_rat(1, msb_a as int))) by {
                let gap: nat = ((msb_a as int) - cut) as nat;
                lemma_pow2_pos(gap);
                lemma_dy_int_wf(pow2(gap) as int, cut);
                lemma_dy_int_shift(1, msb_a as int, gap);
                lemma_dy_int_cmp(1, cut, pow2(gap) as int, cut);
                lemma2_to64();
                assert(pow2(0) == 1);
                lemma_mul_basics(1);
                lemma_rat_eq_le_congr(
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(pow2(gap) as int, cut),
                    dy_int_to_rat(1, msb_a as int),
                );
            }
            lemma_dy_int_cmp(1, msb_a as int, mag_a as int, e_a as int);
            lemma_dy_int_wf(1, cut);
            lemma_dy_int_wf(1, msb_a as int);
            lemma_rat_le_trans(
                dy_int_to_rat(1, cut),
                dy_int_to_rat(1, msb_a as int),
                dy_int_to_rat(mag_a as int, e_a as int),
            );
            if rat_le(
                dy_int_to_rat(mag_a as int, e_a as int),
                dy_int_to_rat(mag_b as int, e_b as int),
            ) {
                lemma_rat_le_trans(
                    dy_int_to_rat(1, cut),
                    dy_int_to_rat(mag_a as int, e_a as int),
                    dy_int_to_rat(mag_b as int, e_b as int),
                );
                assert(false);
            }
        }
        return 1;
    }
    // `msb_a == msb_b`, so `e_a + bits_a == e_b + bits_b`.

    if e_a >= e_b {
        let sh: u32 = bits_b - bits_a;
        let p = bit_mask_u128(sh);
        proof {
            lemma_pow2_adds(bits_a as nat, sh as nat);
            lemma_pow2_128_eq();
            if bits_b < 128 {
                lemma_pow2_strictly_increases(bits_b as nat, 128nat);
            }
            lemma_mul_inequality(mag_a as int, (pow2(bits_a as nat) as int) - 1, p as int);
            lemma_mul_is_distributive_sub_other_way(p as int, pow2(bits_a as nat) as int, 1);
            assert((mag_a as int) * (p as int) <= (u128::MAX as int));
            lemma_dy_int_cmp(mag_a as int, e_a as int, mag_b as int, e_b as int);
        }
        let scaled_a = mag_a * p;
        if scaled_a < mag_b {
            -1
        } else if scaled_a > mag_b {
            1
        } else {
            0
        }
    } else {
        let sh: u32 = bits_a - bits_b;
        let p = bit_mask_u128(sh);
        proof {
            lemma_pow2_adds(bits_b as nat, sh as nat);
            lemma_pow2_128_eq();
            if bits_a < 128 {
                lemma_pow2_strictly_increases(bits_a as nat, 128nat);
            }
            lemma_mul_inequality(mag_b as int, (pow2(bits_b as nat) as int) - 1, p as int);
            lemma_mul_is_distributive_sub_other_way(p as int, pow2(bits_b as nat) as int, 1);
            assert((mag_b as int) * (p as int) <= (u128::MAX as int));
            lemma_dy_int_cmp(mag_b as int, e_b as int, mag_a as int, e_a as int);
        }
        let scaled_b = mag_b * p;
        if mag_a < scaled_b {
            -1
        } else if mag_a > scaled_b {
            1
        } else {
            0
        }
    }
}

/// Exact total ordering of two `CoreDy` values (`-1`, `0`, `1`).
pub fn dy_cmp(a: CoreDy, b: CoreDy) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        ord == -1 <==> rat_lt(dy_to_rat(a), dy_to_rat(b)),
        ord == 0 <==> rat_eq(dy_to_rat(a), dy_to_rat(b)),
        ord == 1 <==> rat_lt(dy_to_rat(b), dy_to_rat(a)),
{
    proof {
        lemma_dy_nonneg_iff(a);
        lemma_dy_nonneg_iff(b);
        lemma_rat_order_props(dy_to_rat(a), dy_to_rat(b));
    }
    if a.m == 0 && b.m == 0 {
        proof {
            reveal(dy_to_rat);
            lemma_dy_int_zero(a.e as int);
            lemma_dy_int_zero(b.e as int);
            lemma_rat_eq_sym(dy_to_rat(b), rat_zero());
            lemma_rat_eq_trans(dy_to_rat(a), rat_zero(), dy_to_rat(b));
        }
        return 0;
    }
    if a.m <= 0 && b.m > 0 {
        proof {
            lemma_rat_le_trans(dy_to_rat(a), rat_zero(), dy_to_rat(b));
            if rat_le(dy_to_rat(b), dy_to_rat(a)) {
                lemma_rat_le_trans(dy_to_rat(b), dy_to_rat(a), rat_zero());
                assert(false);
            }
        }
        return -1;
    }
    if a.m >= 0 && b.m < 0 {
        proof {
            lemma_rat_le_trans(dy_to_rat(b), rat_zero(), dy_to_rat(a));
            if rat_le(dy_to_rat(a), dy_to_rat(b)) {
                lemma_rat_le_trans(rat_zero(), dy_to_rat(a), dy_to_rat(b));
                assert(false);
            }
        }
        return 1;
    }
    if a.m < 0 && b.m == 0 {
        proof {
            reveal(dy_to_rat);
            lemma_dy_nonneg_iff(a);
            lemma_dy_int_zero(b.e as int);
            lemma_rat_eq_le_congr(dy_to_rat(a), dy_to_rat(a), rat_zero(), dy_to_rat(b));
            lemma_rat_eq_le_congr(rat_zero(), dy_to_rat(b), dy_to_rat(a), dy_to_rat(a));
        }
        return -1;
    }
    if a.m > 0 && b.m == 0 {
        proof {
            reveal(dy_to_rat);
            lemma_dy_nonneg_iff(a);
            lemma_dy_int_zero(b.e as int);
            lemma_rat_eq_le_congr(dy_to_rat(a), dy_to_rat(a), rat_zero(), dy_to_rat(b));
            lemma_rat_eq_le_congr(rat_zero(), dy_to_rat(b), dy_to_rat(a), dy_to_rat(a));
        }
        return 1;
    }
    let mag_a = abs_i128_to_u128(a.m);
    let mag_b = abs_i128_to_u128(b.m);
    let mag_ord = cmp_pos_dy(mag_a, a.e, mag_b, b.e);
    if a.m > 0 {
        proof {
            reveal(dy_to_rat);
        }
        mag_ord
    } else {
        let rev: i8 = -mag_ord;
        proof {
            reveal(dy_to_rat);
            lemma_dy_int_wf(mag_a as int, a.e as int);
            lemma_dy_int_wf(mag_b as int, b.e as int);
            lemma_dy_int_neg(mag_a as int, a.e as int);
            lemma_dy_int_neg(mag_b as int, b.e as int);
            lemma_rat_wf_ops(
                dy_int_to_rat(mag_a as int, a.e as int),
                dy_int_to_rat(mag_b as int, b.e as int),
            );
            lemma_rat_neg_props(
                dy_int_to_rat(mag_a as int, a.e as int),
                dy_int_to_rat(mag_b as int, b.e as int),
            );
            lemma_rat_neg_props(
                dy_int_to_rat(mag_b as int, b.e as int),
                dy_int_to_rat(mag_a as int, a.e as int),
            );
            lemma_rat_eq_le_congr(
                rat_neg(dy_int_to_rat(mag_a as int, a.e as int)),
                dy_to_rat(a),
                rat_neg(dy_int_to_rat(mag_b as int, b.e as int)),
                dy_to_rat(b),
            );
            lemma_rat_eq_le_congr(
                rat_neg(dy_int_to_rat(mag_b as int, b.e as int)),
                dy_to_rat(b),
                rat_neg(dy_int_to_rat(mag_a as int, a.e as int)),
                dy_to_rat(a),
            );
            if rev == 0 {
                lemma_rat_le_antisym(dy_to_rat(a), dy_to_rat(b));
            }
            if rat_eq(dy_to_rat(a), dy_to_rat(b)) {
                lemma_rat_le_antisym(
                    dy_int_to_rat(mag_a as int, a.e as int),
                    dy_int_to_rat(mag_b as int, b.e as int),
                );
            }
        }
        rev
    }
}

pub fn dy_le(a: CoreDy, b: CoreDy) -> (res: bool)
    ensures
        res <==> rat_le(dy_to_rat(a), dy_to_rat(b)),
{
    dy_cmp(a, b) <= 0
}

pub fn dy_lt(a: CoreDy, b: CoreDy) -> (res: bool)
    ensures
        res <==> rat_lt(dy_to_rat(a), dy_to_rat(b)),
{
    dy_cmp(a, b) < 0
}

pub fn dy_max(a: CoreDy, b: CoreDy) -> (res: CoreDy)
    ensures
        rat_wf(dy_to_rat(res)),
        res == a || res == b,
        rat_eq(dy_to_rat(res), rat_max(dy_to_rat(a), dy_to_rat(b))),
        rat_le(dy_to_rat(a), dy_to_rat(res)),
        rat_le(dy_to_rat(b), dy_to_rat(res)),
{
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_order_props(dy_to_rat(a), dy_to_rat(b));
    }
    if dy_le(a, b) {
        b
    } else {
        a
    }
}

pub fn dy_min(a: CoreDy, b: CoreDy) -> (res: CoreDy)
    ensures
        rat_wf(dy_to_rat(res)),
        res == a || res == b,
        rat_eq(dy_to_rat(res), rat_min(dy_to_rat(a), dy_to_rat(b))),
        rat_le(dy_to_rat(res), dy_to_rat(a)),
        rat_le(dy_to_rat(res), dy_to_rat(b)),
{
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_order_props(dy_to_rat(a), dy_to_rat(b));
    }
    if dy_le(a, b) {
        a
    } else {
        b
    }
}

/// Exact negation `-a` (`None` only when `a == i128::MIN * 2^i64::MAX`).
pub fn dy_neg(a: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_eq(dy_to_rat(r), rat_neg(dy_to_rat(a))),
            None => true,
        },
{
    if a.m == i128::MIN {
        if a.e == i64::MAX {
            return None;
        }
        let p125 = pow2_i128(125);
        proof {
            lemma_pow2_128_eq();
            lemma_pow2_unfold(126);
            lemma_pow2_unfold(127);
            lemma_pow2_unfold(128);
        }
        let m_pos = p125 * 2;
        let r = CoreDy { m: m_pos, e: a.e + 1 };
        proof {
            reveal(dy_to_rat);
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(r);
            lemma_dy_int_wf(-(a.m as int), a.e as int);
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(r));
            lemma_pow2_128_eq();
            lemma2_to64();
            assert(pow2(1) == 2);
            assert((r.m as int) * (pow2(1) as int) == -(a.m as int));
            lemma_dy_int_shift(r.m as int, r.e as int, 1nat);
            lemma_dy_int_neg(a.m as int, a.e as int);
            lemma_rat_eq_sym(rat_neg(dy_to_rat(a)), dy_int_to_rat(-(a.m as int), a.e as int));
            lemma_rat_eq_sym(dy_int_to_rat(-(a.m as int), a.e as int), dy_to_rat(r));
            lemma_rat_eq_trans(
                dy_to_rat(r),
                dy_int_to_rat(-(a.m as int), a.e as int),
                rat_neg(dy_to_rat(a)),
            );
        }
        Some(r)
    } else {
        let r = CoreDy { m: -a.m, e: a.e };
        proof {
            reveal(dy_to_rat);
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(r);
            lemma_dy_int_wf(-(a.m as int), a.e as int);
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(r));
            lemma_dy_int_neg(a.m as int, a.e as int);
            lemma_rat_eq_sym(rat_neg(dy_to_rat(a)), dy_to_rat(r));
        }
        Some(r)
    }
}

/// Exact absolute value `|a|` (`None` only when `a == i128::MIN * 2^i64::MAX`).
pub fn dy_abs(a: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && r.m >= 0 && rat_eq(
                dy_to_rat(r),
                rat_abs(dy_to_rat(a)),
            ),
            None => true,
        },
{
    if a.m >= 0 {
        proof {
            lemma_dy_nonneg_iff(a);
            lemma_rat_abs_sign(dy_to_rat(a));
            lemma_rat_eq_sym(rat_abs(dy_to_rat(a)), dy_to_rat(a));
        }
        Some(a)
    } else {
        let r = match dy_neg(a) {
            Some(v) => v,
            None => return None,
        };
        proof {
            lemma_dy_nonneg_iff(a);
            lemma_dy_nonneg_iff(r);
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(r));
            lemma_rat_abs_props(dy_to_rat(a), rat_abs(dy_to_rat(a)));
            lemma_rat_abs_sign(dy_to_rat(a));
            lemma_rat_eq_sym(rat_abs(dy_to_rat(a)), rat_neg(dy_to_rat(a)));
            lemma_rat_eq_trans(dy_to_rat(r), rat_neg(dy_to_rat(a)), rat_abs(dy_to_rat(a)));
            assert(rat_le(rat_zero(), dy_to_rat(r))) by {
                lemma_rat_eq_le_congr(rat_zero(), rat_zero(), rat_abs(dy_to_rat(a)), dy_to_rat(r));
            }
        }
        Some(r)
    }
}

/// Outward-rounded dyadic addition (`a + b`) with 125-bit alignment window and 96-bit output cap.
/// Wide-gap alignment for `a + b` when `a.e - b.e > 125 - bits_a`.
fn dy_add_align_wide_gap(a: CoreDy, b: CoreDy, bits_a: u32, round_up: bool) -> (res: (i128, i128))
    requires
        a.m != 0,
        b.m != 0,
        1 <= bits_a <= 125,
        (if a.m >= 0 {
            a.m as int
        } else {
            -(a.m as int)
        }) < pow2(bits_a as nat),
        (if b.m >= 0 {
            b.m as int
        } else {
            -(b.m as int)
        }) < pow2(125),
        (a.e as i128) - (b.e as i128) > (125 - bits_a) as i128,
        CORE_DY_MIN_EXP <= a.e <= CORE_DY_MAX_EXP,
        CORE_DY_MIN_EXP <= b.e <= CORE_DY_MAX_EXP,
    ensures
        if round_up {
            rat_le(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_int_to_rat(res.0 as int, res.1 as int))
        } else {
            rat_le(dy_int_to_rat(res.0 as int, res.1 as int), rat_add(dy_to_rat(a), dy_to_rat(b)))
        },
{
    let headroom: u32 = 125 - bits_a;
    let p_a = pow2_i128(headroom);
    let target_e: i128 = (a.e as i128) - (headroom as i128);
    let sh_b_i128: i128 = target_e - (b.e as i128);
    proof {
        lemma_pow2_adds(bits_a as nat, headroom as nat);
        lemma_pow2_128_eq();
        let mag_a = if a.m >= 0 {
            a.m as int
        } else {
            -(a.m as int)
        };
        lemma_mul_inequality(mag_a, (pow2(bits_a as nat) as int) - 1, p_a as int);
        lemma_mul_is_distributive_sub_other_way(p_a as int, pow2(bits_a as nat) as int, 1);
        lemma_mul_unary_negation(a.m as int, p_a as int);
        assert(-((pow2(125) as int)) < (a.m as int) * (p_a as int) < (pow2(125) as int));
    }
    let a_scaled: i128 = a.m * p_a;
    let b_aligned: i128 = if sh_b_i128 >= 126 {
        if b.m > 0 {
            if round_up {
                1
            } else {
                0
            }
        } else if !round_up {
            -1
        } else {
            0
        }
    } else {
        let sh_b: u32 = sh_b_i128 as u32;
        let p_b = bit_mask_u128(sh_b);
        let mag_b = abs_i128_to_u128(b.m);
        let q = mag_b / p_b;
        let rem = mag_b % p_b;
        proof {
            lemma_fundamental_div_mod(mag_b as int, p_b as int);
            assert(q <= mag_b) by {
                lemma_mul_inequality(1, p_b as int, q as int);
                lemma_mul_is_commutative(p_b as int, q as int);
                lemma_mul_is_commutative(1, q as int);
            }
            lemma_pow2_128_eq();
        }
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
    proof {
        reveal(dy_to_rat);
        lemma_pow2_128_eq();
        lemma_dy_int_wf(a_scaled as int, target_e as int);
        lemma_dy_int_wf(b_aligned as int, target_e as int);
        lemma_dy_int_shift(a.m as int, a.e as int, headroom as nat);
        if sh_b_i128 >= 126 {
            let delta: nat = sh_b_i128 as nat;
            lemma_pow2_strictly_increases(125nat, delta);
            lemma_dy_int_cmp(b_aligned as int, target_e as int, b.m as int, b.e as int);
            lemma_mul_basics(pow2(delta) as int);
            lemma_mul_unary_negation(1, pow2(delta) as int);
        } else {
            let sh_b: u32 = sh_b_i128 as u32;
            let p_b = pow2(sh_b as nat) as int;
            let mag_b: int = if b.m >= 0 {
                b.m as int
            } else {
                -(b.m as int)
            };
            lemma_fundamental_div_mod(mag_b, p_b);
            lemma_mul_is_commutative(p_b, mag_b / p_b);
            lemma_round_shift_directed(
                b.m < 0,
                mag_b,
                mag_b / p_b,
                mag_b % p_b,
                p_b,
                sh_b as nat,
                b.e as int,
                round_up,
            );
        }
    }
    let s: i128 = a_scaled + b_aligned;
    proof {
        reveal(dy_to_rat);
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_dy_int_wf(a_scaled as int, target_e as int);
        lemma_dy_int_wf(b_aligned as int, target_e as int);
        lemma_dy_int_wf(s as int, target_e as int);
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_wf_ops(
            dy_int_to_rat(a_scaled as int, target_e as int),
            dy_int_to_rat(b_aligned as int, target_e as int),
        );
        lemma_dy_int_add_same_exp(a_scaled as int, b_aligned as int, target_e as int);
        if round_up {
            lemma_rat_add_le_compat(
                dy_to_rat(a),
                dy_int_to_rat(a_scaled as int, target_e as int),
                dy_to_rat(b),
                dy_int_to_rat(b_aligned as int, target_e as int),
            );
            lemma_rat_le_trans(
                rat_add(dy_to_rat(a), dy_to_rat(b)),
                rat_add(
                    dy_int_to_rat(a_scaled as int, target_e as int),
                    dy_int_to_rat(b_aligned as int, target_e as int),
                ),
                dy_int_to_rat(s as int, target_e as int),
            );
        } else {
            lemma_rat_add_le_compat(
                dy_int_to_rat(a_scaled as int, target_e as int),
                dy_to_rat(a),
                dy_int_to_rat(b_aligned as int, target_e as int),
                dy_to_rat(b),
            );
            lemma_rat_eq_sym(
                rat_add(
                    dy_int_to_rat(a_scaled as int, target_e as int),
                    dy_int_to_rat(b_aligned as int, target_e as int),
                ),
                dy_int_to_rat(s as int, target_e as int),
            );
            lemma_rat_le_trans(
                dy_int_to_rat(s as int, target_e as int),
                rat_add(
                    dy_int_to_rat(a_scaled as int, target_e as int),
                    dy_int_to_rat(b_aligned as int, target_e as int),
                ),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            );
        }
    }
    (s, target_e)
}

/// Ordered non-zero alignment for `a + b` where `msb(a) >= msb(b)` and `|a.m|, |b.m| < 2^125`.
fn dy_add_align_ordered(a: CoreDy, b: CoreDy, bits_a: u32, bits_b: u32, round_up: bool) -> (res: (
    i128,
    i128,
))
    requires
        a.m != 0,
        b.m != 0,
        1 <= bits_a <= 125,
        1 <= bits_b <= 125,
        (if a.m >= 0 {
            a.m as int
        } else {
            -(a.m as int)
        }) < pow2(bits_a as nat),
        (if b.m >= 0 {
            b.m as int
        } else {
            -(b.m as int)
        }) < pow2(bits_b as nat),
        (if a.m >= 0 {
            a.m as int
        } else {
            -(a.m as int)
        }) < pow2(125),
        (if b.m >= 0 {
            b.m as int
        } else {
            -(b.m as int)
        }) < pow2(125),
        (a.e as i128) + (bits_a as i128) >= (b.e as i128) + (bits_b as i128),
        CORE_DY_MIN_EXP <= a.e <= CORE_DY_MAX_EXP,
        CORE_DY_MIN_EXP <= b.e <= CORE_DY_MAX_EXP,
    ensures
        if round_up {
            rat_le(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_int_to_rat(res.0 as int, res.1 as int))
        } else {
            rat_le(dy_int_to_rat(res.0 as int, res.1 as int), rat_add(dy_to_rat(a), dy_to_rat(b)))
        },
{
    if a.e <= b.e {
        let diff_i128: i128 = (b.e as i128) - (a.e as i128);
        let diff: u32 = diff_i128 as u32;
        let p = pow2_i128(diff);
        proof {
            lemma_pow2_adds(bits_b as nat, diff as nat);
            lemma_pow2_128_eq();
            if bits_b + diff < 125 {
                lemma_pow2_strictly_increases((bits_b + diff) as nat, 125nat);
            }
            let mag_b = if b.m >= 0 {
                b.m as int
            } else {
                -(b.m as int)
            };
            lemma_mul_inequality(mag_b, (pow2(bits_b as nat) as int) - 1, p as int);
            lemma_mul_is_distributive_sub_other_way(p as int, pow2(bits_b as nat) as int, 1);
            lemma_mul_unary_negation(b.m as int, p as int);
            assert(-((pow2(125) as int)) < (b.m as int) * (p as int) < (pow2(125) as int));
        }
        let s: i128 = a.m + b.m * p;
        proof {
            reveal(dy_to_rat);
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(b);
            lemma_dy_int_shift(b.m as int, b.e as int, diff as nat);
            lemma_dy_int_add_same_exp(a.m as int, (b.m as int) * (p as int), a.e as int);
            lemma_dy_int_wf((b.m as int) * (p as int), a.e as int);
            lemma_dy_int_wf(s as int, a.e as int);
            lemma_rat_wf_ops(dy_to_rat(a), dy_int_to_rat((b.m as int) * (p as int), a.e as int));
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
            lemma_rat_add_le_compat(
                dy_to_rat(a),
                dy_to_rat(a),
                dy_int_to_rat((b.m as int) * (p as int), a.e as int),
                dy_to_rat(b),
            );
            lemma_rat_add_le_compat(
                dy_to_rat(a),
                dy_to_rat(a),
                dy_to_rat(b),
                dy_int_to_rat((b.m as int) * (p as int), a.e as int),
            );
            lemma_rat_le_antisym(
                rat_add(dy_to_rat(a), dy_int_to_rat((b.m as int) * (p as int), a.e as int)),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            );
            lemma_rat_eq_sym(
                rat_add(dy_to_rat(a), dy_int_to_rat((b.m as int) * (p as int), a.e as int)),
                dy_int_to_rat(s as int, a.e as int),
            );
            lemma_rat_eq_trans(
                dy_int_to_rat(s as int, a.e as int),
                rat_add(dy_to_rat(a), dy_int_to_rat((b.m as int) * (p as int), a.e as int)),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            );
        }
        (s, a.e as i128)
    } else {
        let diff_i128: i128 = (a.e as i128) - (b.e as i128);
        let headroom: u32 = 125 - bits_a;
        if diff_i128 <= headroom as i128 {
            let diff: u32 = diff_i128 as u32;
            let p = pow2_i128(diff);
            proof {
                lemma_pow2_adds(bits_a as nat, diff as nat);
                lemma_pow2_128_eq();
                if bits_a + diff < 125 {
                    lemma_pow2_strictly_increases((bits_a + diff) as nat, 125nat);
                }
                let mag_a = if a.m >= 0 {
                    a.m as int
                } else {
                    -(a.m as int)
                };
                lemma_mul_inequality(mag_a, (pow2(bits_a as nat) as int) - 1, p as int);
                lemma_mul_is_distributive_sub_other_way(p as int, pow2(bits_a as nat) as int, 1);
                lemma_mul_unary_negation(a.m as int, p as int);
                assert(-((pow2(125) as int)) < (a.m as int) * (p as int) < (pow2(125) as int));
            }
            let s: i128 = a.m * p + b.m;
            proof {
                reveal(dy_to_rat);
                lemma_dy_to_rat_wf(a);
                lemma_dy_to_rat_wf(b);
                lemma_dy_int_shift(a.m as int, a.e as int, diff as nat);
                lemma_dy_int_add_same_exp((a.m as int) * (p as int), b.m as int, b.e as int);
                lemma_dy_int_wf((a.m as int) * (p as int), b.e as int);
                lemma_dy_int_wf(s as int, b.e as int);
                lemma_rat_wf_ops(
                    dy_int_to_rat((a.m as int) * (p as int), b.e as int),
                    dy_to_rat(b),
                );
                lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
                lemma_rat_add_le_compat(
                    dy_int_to_rat((a.m as int) * (p as int), b.e as int),
                    dy_to_rat(a),
                    dy_to_rat(b),
                    dy_to_rat(b),
                );
                lemma_rat_add_le_compat(
                    dy_to_rat(a),
                    dy_int_to_rat((a.m as int) * (p as int), b.e as int),
                    dy_to_rat(b),
                    dy_to_rat(b),
                );
                lemma_rat_le_antisym(
                    rat_add(dy_int_to_rat((a.m as int) * (p as int), b.e as int), dy_to_rat(b)),
                    rat_add(dy_to_rat(a), dy_to_rat(b)),
                );
                lemma_rat_eq_sym(
                    rat_add(dy_int_to_rat((a.m as int) * (p as int), b.e as int), dy_to_rat(b)),
                    dy_int_to_rat(s as int, b.e as int),
                );
                lemma_rat_eq_trans(
                    dy_int_to_rat(s as int, b.e as int),
                    rat_add(dy_int_to_rat((a.m as int) * (p as int), b.e as int), dy_to_rat(b)),
                    rat_add(dy_to_rat(a), dy_to_rat(b)),
                );
            }
            (s, b.e as i128)
        } else {
            dy_add_align_wide_gap(a, b, bits_a, round_up)
        }
    }
}

fn dy_add_directed(a_in: CoreDy, b_in: CoreDy, round_up: bool) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && (if round_up {
                rat_le(rat_add(dy_to_rat(a_in), dy_to_rat(b_in)), dy_to_rat(r))
            } else {
                rat_le(dy_to_rat(r), rat_add(dy_to_rat(a_in), dy_to_rat(b_in)))
            }),
            None => true,
        },
{
    let a0 = match if round_up {
        dy_cap_up(a_in, 125)
    } else {
        dy_cap_down(a_in, 125)
    } {
        Some(v) => v,
        None => return None,
    };
    let b0 = match if round_up {
        dy_cap_up(b_in, 125)
    } else {
        dy_cap_down(b_in, 125)
    } {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_to_rat_wf(a_in);
        lemma_dy_to_rat_wf(b_in);
        if round_up {
            lemma_rat_add_le_compat(dy_to_rat(a_in), dy_to_rat(a0), dy_to_rat(b_in), dy_to_rat(b0));
        } else {
            lemma_rat_add_le_compat(dy_to_rat(a0), dy_to_rat(a_in), dy_to_rat(b0), dy_to_rat(b_in));
        }
    }
    if a0.m == 0 {
        let r = match if round_up {
            dy_cap_up(b0, CORE_DY_MAX_MANTISSA_BITS)
        } else {
            dy_cap_down(b0, CORE_DY_MAX_MANTISSA_BITS)
        } {
            Some(v) => v,
            None => return None,
        };
        proof {
            reveal(dy_to_rat);
            lemma_dy_int_zero(a0.e as int);
            lemma_rat_wf_ops(dy_to_rat(a0), dy_to_rat(b0));
            lemma_rat_wf_ops(rat_zero(), dy_to_rat(b0));
            lemma_rat_wf_ops(dy_to_rat(a_in), dy_to_rat(b_in));
            lemma_rat_add_zero(dy_to_rat(b0));
            lemma_rat_add_le_compat(dy_to_rat(a0), rat_zero(), dy_to_rat(b0), dy_to_rat(b0));
            lemma_rat_add_le_compat(rat_zero(), dy_to_rat(a0), dy_to_rat(b0), dy_to_rat(b0));
            lemma_rat_le_antisym(
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(rat_zero(), dy_to_rat(b0)),
            );
            lemma_rat_eq_trans(
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(rat_zero(), dy_to_rat(b0)),
                dy_to_rat(b0),
            );
            if round_up {
                lemma_rat_le_trans(
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                    dy_to_rat(b0),
                );
                lemma_rat_le_trans(
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                    dy_to_rat(b0),
                    dy_to_rat(r),
                );
            } else {
                lemma_rat_le_trans(
                    dy_to_rat(r),
                    dy_to_rat(b0),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                );
                lemma_rat_le_trans(
                    dy_to_rat(r),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                );
            }
        }
        return Some(r);
    }
    if b0.m == 0 {
        let r = match if round_up {
            dy_cap_up(a0, CORE_DY_MAX_MANTISSA_BITS)
        } else {
            dy_cap_down(a0, CORE_DY_MAX_MANTISSA_BITS)
        } {
            Some(v) => v,
            None => return None,
        };
        proof {
            reveal(dy_to_rat);
            lemma_dy_int_zero(b0.e as int);
            lemma_rat_wf_ops(dy_to_rat(a0), dy_to_rat(b0));
            lemma_rat_wf_ops(dy_to_rat(a0), rat_zero());
            lemma_rat_wf_ops(dy_to_rat(a_in), dy_to_rat(b_in));
            lemma_rat_add_zero(dy_to_rat(a0));
            lemma_rat_add_le_compat(dy_to_rat(a0), dy_to_rat(a0), dy_to_rat(b0), rat_zero());
            lemma_rat_add_le_compat(dy_to_rat(a0), dy_to_rat(a0), rat_zero(), dy_to_rat(b0));
            lemma_rat_le_antisym(
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(dy_to_rat(a0), rat_zero()),
            );
            lemma_rat_eq_trans(
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(dy_to_rat(a0), rat_zero()),
                dy_to_rat(a0),
            );
            if round_up {
                lemma_rat_le_trans(
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                    dy_to_rat(a0),
                );
                lemma_rat_le_trans(
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                    dy_to_rat(a0),
                    dy_to_rat(r),
                );
            } else {
                lemma_rat_le_trans(
                    dy_to_rat(r),
                    dy_to_rat(a0),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                );
                lemma_rat_le_trans(
                    dy_to_rat(r),
                    rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                    rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                );
            }
        }
        return Some(r);
    }
    let mag_a0 = abs_i128_to_u128(a0.m);
    let mag_b0 = abs_i128_to_u128(b0.m);
    let bits_a0 = bit_len_u128(mag_a0);
    let bits_b0 = bit_len_u128(mag_b0);
    let msb_a0: i128 = (a0.e as i128) + (bits_a0 as i128) - 1;
    let msb_b0: i128 = (b0.e as i128) + (bits_b0 as i128) - 1;
    let (a, b, bits_a, bits_b) = if msb_b0 > msb_a0 {
        (b0, a0, bits_b0, bits_a0)
    } else {
        (a0, b0, bits_a0, bits_b0)
    };
    proof {
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_wf_ops(dy_to_rat(a0), dy_to_rat(b0));
        lemma_rat_add_comm(dy_to_rat(a0), dy_to_rat(b0));
        if msb_b0 > msb_a0 {
            assert(rat_eq(
                rat_add(dy_to_rat(a), dy_to_rat(b)),
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
            ));
        } else {
            lemma_rat_eq_refl(rat_add(dy_to_rat(a), dy_to_rat(b)));
        }
        assert(bits_a <= 125) by {
            if bits_a > 125 {
                if bits_a - 1 > 125 {
                    lemma_pow2_strictly_increases(125nat, (bits_a - 1) as nat);
                }
                assert(false);
            }
        }
        assert(bits_b <= 125) by {
            if bits_b > 125 {
                if bits_b - 1 > 125 {
                    lemma_pow2_strictly_increases(125nat, (bits_b - 1) as nat);
                }
                assert(false);
            }
        }
    }

    let (sum_m, sum_e) = dy_add_align_ordered(a, b, bits_a, bits_b, round_up);
    let sum_mag = abs_i128_to_u128(sum_m);
    let r = match core_dy_from_sign_mag_directed(
        sum_m < 0,
        sum_mag,
        sum_e,
        CORE_DY_MAX_MANTISSA_BITS,
        round_up,
    ) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_int_wf(sum_m as int, sum_e as int);
        lemma_rat_wf_ops(dy_to_rat(a_in), dy_to_rat(b_in));
        if round_up {
            lemma_rat_le_trans(
                rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            );
            lemma_rat_le_trans(
                rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
                dy_int_to_rat(sum_m as int, sum_e as int),
            );
            lemma_rat_le_trans(
                rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
                dy_int_to_rat(sum_m as int, sum_e as int),
                dy_to_rat(r),
            );
        } else {
            lemma_rat_le_trans(
                dy_to_rat(r),
                dy_int_to_rat(sum_m as int, sum_e as int),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            );
            lemma_rat_le_trans(
                dy_to_rat(r),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
            );
            lemma_rat_le_trans(
                dy_to_rat(r),
                rat_add(dy_to_rat(a0), dy_to_rat(b0)),
                rat_add(dy_to_rat(a_in), dy_to_rat(b_in)),
            );
        }
    }
    Some(r)
}

pub fn dy_add_down(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(r),
                rat_add(dy_to_rat(a), dy_to_rat(b)),
            ),
            None => true,
        },
{
    dy_add_directed(a, b, false)
}

pub fn dy_add_up(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                rat_add(dy_to_rat(a), dy_to_rat(b)),
                dy_to_rat(r),
            ),
            None => true,
        },
{
    dy_add_directed(a, b, true)
}

pub fn dy_sub_down(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(r),
                rat_sub(dy_to_rat(a), dy_to_rat(b)),
            ),
            None => true,
        },
{
    let nb = match dy_neg(b) {
        Some(v) => v,
        None => return None,
    };
    let r = match dy_add_down(a, nb) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_dy_to_rat_wf(nb);
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(nb));
        lemma_rat_wf_ops(dy_to_rat(a), rat_neg(dy_to_rat(b)));
        lemma_rat_neg_props(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_add_le_compat(dy_to_rat(a), dy_to_rat(a), dy_to_rat(nb), rat_neg(dy_to_rat(b)));
        lemma_rat_le_trans(
            dy_to_rat(r),
            rat_add(dy_to_rat(a), dy_to_rat(nb)),
            rat_add(dy_to_rat(a), rat_neg(dy_to_rat(b))),
        );
        lemma_rat_eq_sym(
            rat_sub(dy_to_rat(a), dy_to_rat(b)),
            rat_add(dy_to_rat(a), rat_neg(dy_to_rat(b))),
        );
        lemma_rat_le_trans(
            dy_to_rat(r),
            rat_add(dy_to_rat(a), rat_neg(dy_to_rat(b))),
            rat_sub(dy_to_rat(a), dy_to_rat(b)),
        );
    }
    Some(r)
}

pub fn dy_sub_up(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                rat_sub(dy_to_rat(a), dy_to_rat(b)),
                dy_to_rat(r),
            ),
            None => true,
        },
{
    let nb = match dy_neg(b) {
        Some(v) => v,
        None => return None,
    };
    let r = match dy_add_up(a, nb) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_dy_to_rat_wf(nb);
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(nb));
        lemma_rat_wf_ops(dy_to_rat(a), rat_neg(dy_to_rat(b)));
        lemma_rat_neg_props(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_add_le_compat(dy_to_rat(a), dy_to_rat(a), rat_neg(dy_to_rat(b)), dy_to_rat(nb));
        lemma_rat_le_trans(
            rat_sub(dy_to_rat(a), dy_to_rat(b)),
            rat_add(dy_to_rat(a), rat_neg(dy_to_rat(b))),
            rat_add(dy_to_rat(a), dy_to_rat(nb)),
        );
        lemma_rat_le_trans(
            rat_sub(dy_to_rat(a), dy_to_rat(b)),
            rat_add(dy_to_rat(a), dy_to_rat(nb)),
            dy_to_rat(r),
        );
    }
    Some(r)
}

proof fn lemma_wide_mul_identity(
    b: int,
    x: int,
    y: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    p00: int,
    p01: int,
    p10: int,
    p11: int,
    lo0: int,
    c0: int,
    p01_lo: int,
    p01_hi: int,
    p10_lo: int,
    p10_hi: int,
    mid: int,
    lo1: int,
    c1: int,
    lo: int,
    hi: int,
)
    requires
        x == x1 * b + x0,
        y == y1 * b + y0,
        p00 == x0 * y0,
        p01 == x0 * y1,
        p10 == x1 * y0,
        p11 == x1 * y1,
        p00 == c0 * b + lo0,
        p01 == p01_hi * b + p01_lo,
        p10 == p10_hi * b + p10_lo,
        mid == c0 + p01_lo + p10_lo,
        mid == c1 * b + lo1,
        lo == lo1 * b + lo0,
        hi == p11 + p01_hi + p10_hi + c1,
    ensures
        hi * (b * b) + lo == x * y,
{
    // Expand `x * y == p11 * (b * b) + (p01 + p10) * b + p00` purely with distributivity/associativity.
    lemma_mul_is_distributive_add(x, y1 * b, y0);
    lemma_mul_is_distributive_add_other_way(y1 * b, x1 * b, x0);
    lemma_mul_is_distributive_add_other_way(y0, x1 * b, x0);
    lemma_int_swap_mul4(x1, b, y1, b);
    lemma_mul_is_associative(x0, y1, b);
    lemma_mul_is_associative(x1, b, y0);
    lemma_mul_is_commutative(b, y0);
    lemma_mul_is_associative(x1, y0, b);
    lemma_mul_is_distributive_add_other_way(b, p01, p10);
    assert(x * y == p11 * (b * b) + (p01 + p10) * b + p00);

    // Substitute `p01 = p01_hi * b + p01_lo`, `p10 = p10_hi * b + p10_lo`, `p00 = c0 * b + lo0`.
    lemma_mul_is_distributive_add_other_way(b, p01_hi * b, p01_lo);
    lemma_mul_is_distributive_add_other_way(b, p10_hi * b, p10_lo);
    lemma_mul_is_associative(p01_hi, b, b);
    lemma_mul_is_associative(p10_hi, b, b);
    lemma_mul_is_distributive_add_other_way(b, c0, p01_lo + p10_lo);
    lemma_mul_is_distributive_add_other_way(b, p01_lo, p10_lo);
    lemma_mul_is_distributive_add_other_way(b, c1 * b, lo1);
    lemma_mul_is_associative(c1, b, b);
    assert(mid * b == c0 * b + p01_lo * b + p10_lo * b);
    assert(mid * b == c1 * (b * b) + lo1 * b);

    lemma_mul_is_distributive_add_other_way(b * b, p11 + p01_hi + p10_hi, c1);
    lemma_mul_is_distributive_add_other_way(b * b, p11 + p01_hi, p10_hi);
    lemma_mul_is_distributive_add_other_way(b * b, p11, p01_hi);
    assert(hi * (b * b) + lo == x * y);
}

/// Exact `128 x 128 -> 256`-bit unsigned multiplication via base-`2^64` integer division (zero bit-shifts).
fn mul_u128_wide(x: u128, y: u128) -> (res: (u128, u128))
    ensures
        (res.0 as int) * (pow2(128) as int) + (res.1 as int) == (x as int) * (y as int),
{
    let b: u128 = 18_446_744_073_709_551_616u128;
    let x0 = x % b;
    let x1 = x / b;
    let y0 = y % b;
    let y1 = y / b;
    proof {
        lemma2_to64();
        assert(b as nat == pow2(64));
        lemma_pow2_adds(64, 64);
        lemma_pow2_128_eq();
        assert((b as int) * (b as int) == pow2(128) as int);
        lemma_fundamental_div_mod(x as int, b as int);
        lemma_fundamental_div_mod(y as int, b as int);
        let bi: int = b as int;
        if x1 >= b {
            lemma_mul_inequality(bi, x1 as int, bi);
            lemma_mul_is_commutative(bi, x1 as int);
            assert(false);
        }
        if y1 >= b {
            lemma_mul_inequality(bi, y1 as int, bi);
            lemma_mul_is_commutative(bi, y1 as int);
            assert(false);
        }
        lemma_mul_inequality(x0 as int, bi - 1, y0 as int);
        lemma_mul_inequality(y0 as int, bi - 1, bi - 1);
        lemma_mul_is_commutative(bi - 1, y0 as int);
        lemma_mul_inequality(x0 as int, bi - 1, y1 as int);
        lemma_mul_inequality(y1 as int, bi - 1, bi - 1);
        lemma_mul_is_commutative(bi - 1, y1 as int);
        lemma_mul_inequality(x1 as int, bi - 1, y0 as int);
        lemma_mul_inequality(x1 as int, bi - 1, y1 as int);
        lemma_mul_is_distributive_sub(bi - 1, bi, 1);
        lemma_mul_is_distributive_sub_other_way(bi, bi, 1);
        lemma_mul_basics(bi - 1);
        lemma_mul_basics(bi);
        assert((bi - 1) * (bi - 1) == bi * bi - 2 * bi + 1);
        assert((x0 as int) * (y0 as int) <= (bi - 1) * (bi - 1));
        assert((x0 as int) * (y1 as int) <= (bi - 1) * (bi - 1));
        assert((x1 as int) * (y0 as int) <= (bi - 1) * (bi - 1));
        assert((x1 as int) * (y1 as int) <= (bi - 1) * (bi - 1));
    }
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let lo0 = p00 % b;
    let c0 = p00 / b;
    let p01_lo = p01 % b;
    let p01_hi = p01 / b;
    let p10_lo = p10 % b;
    let p10_hi = p10 / b;
    proof {
        let bi: int = b as int;
        lemma_fundamental_div_mod(p00 as int, bi);
        lemma_fundamental_div_mod(p01 as int, bi);
        lemma_fundamental_div_mod(p10 as int, bi);
        lemma_mul_is_distributive_sub(bi, bi, 1);
        lemma_mul_basics(bi);
        assert(bi * (bi - 1) == bi * bi - bi);
        assert((p00 as int) < bi * (bi - 1));
        assert((p01 as int) < bi * (bi - 1));
        assert((p10 as int) < bi * (bi - 1));
        if (c0 as int) >= bi - 1 {
            lemma_mul_inequality(bi - 1, c0 as int, bi);
            lemma_mul_is_commutative(bi, c0 as int);
            lemma_mul_is_commutative(bi - 1, bi);
            assert(false);
        }
        if (p01_hi as int) >= bi - 1 {
            lemma_mul_inequality(bi - 1, p01_hi as int, bi);
            lemma_mul_is_commutative(bi, p01_hi as int);
            lemma_mul_is_commutative(bi - 1, bi);
            assert(false);
        }
        if (p10_hi as int) >= bi - 1 {
            lemma_mul_inequality(bi - 1, p10_hi as int, bi);
            lemma_mul_is_commutative(bi, p10_hi as int);
            lemma_mul_is_commutative(bi - 1, bi);
            assert(false);
        }
        assert((c0 as int) <= bi - 2 && (p01_hi as int) <= bi - 2 && (p10_hi as int) <= bi - 2);
    }
    let mid = c0 + p01_lo + p10_lo;
    let lo1 = mid % b;
    let c1 = mid / b;
    proof {
        let bi: int = b as int;
        lemma_fundamental_div_mod(mid as int, bi);
        if (c1 as int) >= 3 {
            lemma_mul_inequality(3, c1 as int, bi);
            lemma_mul_is_commutative(bi, c1 as int);
            assert(false);
        }
        lemma_mul_inequality(lo1 as int, bi - 1, bi);
        lemma_mul_is_distributive_sub_other_way(bi, bi, 1);
        lemma_mul_basics(bi);
        assert((lo1 as int) * bi + (lo0 as int) <= u128::MAX as int);
        assert((p11 as int) + (p01_hi as int) + (p10_hi as int) + (c1 as int) <= u128::MAX as int);
    }
    let lo = lo1 * b + lo0;
    let hi = p11 + p01_hi + p10_hi + c1;
    proof {
        lemma_wide_mul_identity(
            b as int,
            x as int,
            y as int,
            x0 as int,
            x1 as int,
            y0 as int,
            y1 as int,
            p00 as int,
            p01 as int,
            p10 as int,
            p11 as int,
            lo0 as int,
            c0 as int,
            p01_lo as int,
            p01_hi as int,
            p10_lo as int,
            p10_hi as int,
            mid as int,
            lo1 as int,
            c1 as int,
            lo as int,
            hi as int,
        );
    }
    (hi, lo)
}

/// Outward-rounded dyadic multiplication (`a * b`) capped to 96 significand bits.
fn dy_mul_directed(a: CoreDy, b: CoreDy, round_up: bool) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && (if round_up {
                rat_le(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r))
            } else {
                rat_le(dy_to_rat(r), rat_mul(dy_to_rat(a), dy_to_rat(b)))
            }),
            None => true,
        },
{
    if a.m == 0 || b.m == 0 {
        let z = core_dy_zero();
        proof {
            reveal(dy_to_rat);
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(b);
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
            if a.m == 0 {
                lemma_rat_wf_ops(rat_zero(), dy_to_rat(b));
                lemma_dy_int_zero(a.e as int);
                lemma_rat_mul_congr(dy_to_rat(a), rat_zero(), dy_to_rat(b), dy_to_rat(b));
                lemma_rat_mul_one_zero(dy_to_rat(b));
                lemma_rat_eq_trans(
                    rat_mul(dy_to_rat(a), dy_to_rat(b)),
                    rat_mul(rat_zero(), dy_to_rat(b)),
                    rat_zero(),
                );
            } else {
                lemma_rat_wf_ops(dy_to_rat(a), rat_zero());
                lemma_dy_int_zero(b.e as int);
                lemma_rat_mul_congr(dy_to_rat(a), dy_to_rat(a), dy_to_rat(b), rat_zero());
                lemma_rat_mul_one_zero(dy_to_rat(a));
                lemma_rat_eq_trans(
                    rat_mul(dy_to_rat(a), dy_to_rat(b)),
                    rat_mul(dy_to_rat(a), rat_zero()),
                    rat_zero(),
                );
            }
            lemma_rat_eq_le_congr(
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                rat_zero(),
                dy_to_rat(z),
                rat_zero(),
            );
            lemma_rat_eq_le_congr(
                dy_to_rat(z),
                rat_zero(),
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                rat_zero(),
            );
        }
        return Some(z);
    }
    let neg = (a.m < 0) != (b.m < 0);
    let mag_a = abs_i128_to_u128(a.m);
    let mag_b = abs_i128_to_u128(b.m);
    let (hi, lo) = mul_u128_wide(mag_a, mag_b);
    let base_e: i128 = (a.e as i128) + (b.e as i128);
    let ghost prod_mag: int = (mag_a as int) * (mag_b as int);
    let ghost prod_signed: int = (a.m as int) * (b.m as int);
    proof {
        lemma_mul_unary_negation(a.m as int, b.m as int);
        lemma_mul_unary_negation(-(a.m as int), b.m as int);
        assert(prod_signed == if neg {
            -prod_mag
        } else {
            prod_mag
        });
        reveal(dy_to_rat);
        lemma_dy_int_mul(a.m as int, a.e as int, b.m as int, b.e as int);
    }

    if hi == 0 {
        let r = match core_dy_from_sign_mag_directed(
            neg,
            lo,
            base_e,
            CORE_DY_MAX_MANTISSA_BITS,
            round_up,
        ) {
            Some(v) => v,
            None => return None,
        };
        proof {
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(b);
            lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
            lemma_dy_int_wf(prod_signed, base_e as int);
            if round_up {
                lemma_rat_le_trans(
                    rat_mul(dy_to_rat(a), dy_to_rat(b)),
                    dy_int_to_rat(prod_signed, base_e as int),
                    dy_to_rat(r),
                );
            } else {
                lemma_rat_eq_sym(
                    rat_mul(dy_to_rat(a), dy_to_rat(b)),
                    dy_int_to_rat(prod_signed, base_e as int),
                );
                lemma_rat_le_trans(
                    dy_to_rat(r),
                    dy_int_to_rat(prod_signed, base_e as int),
                    rat_mul(dy_to_rat(a), dy_to_rat(b)),
                );
            }
        }
        return Some(r);
    }
    let hi_bits = bit_len_u128(hi);
    let sh: u32 = 32 + hi_bits;
    let round_away = (!neg && round_up) || (neg && !round_up);
    let (q_rounded, out_e): (u128, i128) = if sh >= 128 {
        let s: u32 = sh - 128;
        let p_s = bit_mask_u128(s);
        let q0 = hi / p_s;
        let hi_rem = hi % p_s;
        let rem_nz = lo != 0 || hi_rem != 0;
        proof {
            lemma_fundamental_div_mod(hi as int, p_s as int);
            lemma_pow2_adds(128nat, s as nat);
            lemma_pow2_128_eq();
            assert(pow2(sh as nat) as int == (pow2(128) as int) * (p_s as int));
            let total_rem: int = (hi_rem as int) * (pow2(128) as int) + (lo as int);
            lemma_mul_is_distributive_add_other_way(
                pow2(128) as int,
                (p_s as int) * (q0 as int),
                hi_rem as int,
            );
            lemma_mul_is_associative(p_s as int, q0 as int, pow2(128) as int);
            lemma_mul_is_commutative(q0 as int, pow2(128) as int);
            lemma_mul_is_associative(p_s as int, pow2(128) as int, q0 as int);
            lemma_mul_is_commutative(p_s as int, pow2(128) as int);
            lemma_mul_is_commutative(pow2(sh as nat) as int, q0 as int);
            assert(prod_mag == (q0 as int) * (pow2(sh as nat) as int) + total_rem);
            lemma_mul_inequality(0, hi_rem as int, pow2(128) as int);
            lemma_mul_inequality(hi_rem as int, (p_s as int) - 1, pow2(128) as int);
            lemma_mul_is_distributive_sub_other_way(pow2(128) as int, p_s as int, 1);
            lemma_mul_is_commutative(p_s as int, pow2(128) as int);
            lemma_mul_basics(pow2(128) as int);
            assert(0 <= total_rem < pow2(sh as nat) as int);
            if hi_rem > 0 {
                lemma_mul_inequality(1, hi_rem as int, pow2(128) as int);
            }
            assert((total_rem != 0) == rem_nz);
            lemma_pow2_adds(96nat, s as nat);
            assert((q0 as nat) < pow2(96)) by {
                if (q0 as nat) >= pow2(96) {
                    lemma_mul_inequality(pow2(96) as int, q0 as int, p_s as int);
                    lemma_mul_is_commutative(p_s as int, q0 as int);
                    assert(false);
                }
            }
            lemma_pow2_strictly_increases(96nat, 127nat);
            lemma_round_shift_directed(
                neg,
                prod_mag,
                q0 as int,
                total_rem,
                pow2(sh as nat) as int,
                sh as nat,
                base_e as int,
                round_up,
            );
        }
        let q = if round_away && rem_nz {
            q0 + 1
        } else {
            q0
        };
        (q, base_e + (sh as i128))
    } else {
        let hi_shift: u32 = 128 - sh;
        let p_hi = bit_mask_u128(hi_shift);
        let p_lo = bit_mask_u128(sh);
        let q_lo = lo / p_lo;
        let rem = lo % p_lo;
        proof {
            lemma_fundamental_div_mod(lo as int, p_lo as int);
            lemma_pow2_adds(hi_shift as nat, sh as nat);
            lemma_pow2_adds(hi_bits as nat, hi_shift as nat);
            lemma_pow2_128_eq();
            assert((p_hi as int) * (p_lo as int) == pow2(128) as int);
            assert(hi_bits + hi_shift == 96);
            assert((hi as int) * (p_hi as int) + (q_lo as int) < pow2(96) as int) by {
                lemma_mul_inequality(hi as int, (pow2(hi_bits as nat) as int) - 1, p_hi as int);
                lemma_mul_is_distributive_sub_other_way(
                    p_hi as int,
                    pow2(hi_bits as nat) as int,
                    1,
                );
                assert((q_lo as int) < (p_hi as int)) by {
                    if (q_lo as int) >= (p_hi as int) {
                        lemma_mul_inequality(p_hi as int, q_lo as int, p_lo as int);
                        lemma_mul_is_commutative(p_lo as int, q_lo as int);
                        assert(false);
                    }
                }
            }
            lemma_pow2_strictly_increases(96nat, 127nat);
            let q0_int: int = (hi as int) * (p_hi as int) + (q_lo as int);
            lemma_mul_is_distributive_add_other_way(
                p_lo as int,
                (hi as int) * (p_hi as int),
                q_lo as int,
            );
            lemma_mul_is_associative(hi as int, p_hi as int, p_lo as int);
            lemma_mul_is_commutative(q_lo as int, p_lo as int);
            assert(prod_mag == q0_int * (p_lo as int) + (rem as int));
            lemma_round_shift_directed(
                neg,
                prod_mag,
                q0_int,
                rem as int,
                p_lo as int,
                sh as nat,
                base_e as int,
                round_up,
            );
        }
        let q0 = hi * p_hi + q_lo;
        let q = if round_away && rem != 0 {
            q0 + 1
        } else {
            q0
        };
        (q, base_e + (sh as i128))
    };

    let r = match core_dy_from_sign_mag_directed(
        neg,
        q_rounded,
        out_e,
        CORE_DY_MAX_MANTISSA_BITS,
        round_up,
    ) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_to_rat_wf(a);
        lemma_dy_to_rat_wf(b);
        lemma_rat_wf_ops(dy_to_rat(a), dy_to_rat(b));
        let q_signed: int = if neg {
            -(q_rounded as int)
        } else {
            q_rounded as int
        };
        lemma_dy_int_wf(prod_signed, base_e as int);
        lemma_dy_int_wf(q_signed, out_e as int);
        if round_up {
            lemma_rat_le_trans(
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                dy_int_to_rat(prod_signed, base_e as int),
                dy_int_to_rat(q_signed, out_e as int),
            );
            lemma_rat_le_trans(
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                dy_int_to_rat(q_signed, out_e as int),
                dy_to_rat(r),
            );
        } else {
            lemma_rat_le_trans(
                dy_to_rat(r),
                dy_int_to_rat(q_signed, out_e as int),
                dy_int_to_rat(prod_signed, base_e as int),
            );
            lemma_rat_eq_sym(
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                dy_int_to_rat(prod_signed, base_e as int),
            );
            lemma_rat_le_trans(
                dy_to_rat(r),
                dy_int_to_rat(prod_signed, base_e as int),
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
            );
        }
    }
    Some(r)
}

pub fn dy_mul_down(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(r),
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
            ),
            None => true,
        },
{
    dy_mul_directed(a, b, false)
}

pub fn dy_mul_up(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && rat_le(
                rat_mul(dy_to_rat(a), dy_to_rat(b)),
                dy_to_rat(r),
            ),
            None => true,
        },
{
    dy_mul_directed(a, b, true)
}

/// Outward-rounded upward dyadic division `a / b` for `a >= 0, b > 0` (`a <= res * b`),
/// with 96-bit precision and zero bit-vector shifts.
pub fn dy_div_up(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => a.m >= 0 && b.m > 0 && r.m >= 0 && rat_wf(dy_to_rat(r)) && rat_le(
                dy_to_rat(a),
                rat_mul(dy_to_rat(r), dy_to_rat(b)),
            ),
            None => true,
        },
{
    dy_div_directed(a, b, true)
}

/// Downward-rounded `a / b` for `a >= 0, b > 0` (`res * b <= a`).
pub fn dy_div_down(a: CoreDy, b: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => a.m >= 0 && b.m > 0 && r.m >= 0 && rat_wf(dy_to_rat(r)) && rat_le(
                rat_mul(dy_to_rat(r), dy_to_rat(b)),
                dy_to_rat(a),
            ),
            None => true,
        },
{
    dy_div_directed(a, b, false)
}

fn dy_div_directed(a: CoreDy, b: CoreDy, round_up: bool) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => a.m >= 0 && b.m > 0 && r.m >= 0 && rat_wf(dy_to_rat(r)) && (if round_up {
                rat_le(dy_to_rat(a), rat_mul(dy_to_rat(r), dy_to_rat(b)))
            } else {
                rat_le(rat_mul(dy_to_rat(r), dy_to_rat(b)), dy_to_rat(a))
            }),
            None => true,
        },
{
    if a.m < 0 || b.m <= 0 {
        return None;
    }
    if a.m == 0 {
        let z = core_dy_zero();
        proof {
            reveal(dy_to_rat);
            lemma_dy_to_rat_wf(a);
            lemma_dy_to_rat_wf(b);
            lemma_rat_wf_ops(dy_to_rat(z), dy_to_rat(b));
            lemma_dy_int_zero(a.e as int);
            lemma_rat_mul_one_zero(dy_to_rat(b));
            lemma_rat_eq_le_congr(
                dy_to_rat(a),
                rat_zero(),
                rat_mul(dy_to_rat(z), dy_to_rat(b)),
                rat_zero(),
            );
            lemma_rat_eq_le_congr(
                rat_mul(dy_to_rat(z), dy_to_rat(b)),
                rat_zero(),
                dy_to_rat(a),
                rat_zero(),
            );
        }
        return Some(z);
    }
    let num: u128 = a.m as u128;
    let den: u128 = b.m as u128;
    let bits_n = bit_len_u128(num);
    let bits_d = bit_len_u128(den);
    proof {
        lemma_pow2_128_eq();
        assert(bits_n <= 127) by {
            if bits_n > 127 {
                assert(bits_n == 128);
                assert(false);
            }
        }
        assert(bits_d <= 127) by {
            if bits_d > 127 {
                assert(bits_d == 128);
                assert(false);
            }
        }
    }
    let sh_n: u32 = 127 - bits_n;
    let sh_d: u32 = 127 - bits_d;
    let p_n = bit_mask_u128(sh_n);
    let p_d = bit_mask_u128(sh_d);
    proof {
        lemma_pow2_adds(bits_n as nat, sh_n as nat);
        lemma_pow2_adds(bits_d as nat, sh_d as nat);
        lemma_pow2_128_eq();
        lemma_mul_inequality(num as int, (pow2(bits_n as nat) as int) - 1, p_n as int);
        lemma_mul_is_distributive_sub_other_way(p_n as int, pow2(bits_n as nat) as int, 1);
        lemma_mul_inequality(den as int, (pow2(bits_d as nat) as int) - 1, p_d as int);
        lemma_mul_is_distributive_sub_other_way(p_d as int, pow2(bits_d as nat) as int, 1);
        lemma_mul_inequality(pow2((bits_n - 1) as nat) as int, num as int, p_n as int);
        lemma_pow2_adds((bits_n - 1) as nat, sh_n as nat);
        lemma_mul_inequality(pow2((bits_d - 1) as nat) as int, den as int, p_d as int);
        lemma_pow2_adds((bits_d - 1) as nat, sh_d as nat);
    }
    let n0: u128 = num * p_n;
    let d0: u128 = den * p_d;
    let mut q_msb: i128 = (a.e as i128) + (bits_n as i128) - ((b.e as i128) + (bits_d as i128));
    let mut rem: u128 = n0;
    let extra_mul2: bool = rem < d0;
    if extra_mul2 {
        q_msb = q_msb - 1;
        rem = rem * 2;
    }
    let ghost n_init: u128 = rem;
    let (q, rem) = dy_div_long_bits(rem, d0);
    proof {
        lemma_pow2_128_eq();
        lemma_pow2_strictly_increases(CORE_DY_MAX_MANTISSA_BITS as nat, 127nat);
    }
    let rounded: u128 = if round_up && rem != 0 {
        q + 1
    } else {
        q
    };
    let out_e: i128 = q_msb - ((CORE_DY_MAX_MANTISSA_BITS - 1) as i128);
    let r = match core_dy_from_sign_mag_directed(
        false,
        rounded,
        out_e,
        CORE_DY_MAX_MANTISSA_BITS,
        round_up,
    ) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_dy_div_post(
            a,
            b,
            r,
            num,
            den,
            bits_n,
            bits_d,
            sh_n,
            sh_d,
            p_n,
            p_d,
            n0,
            d0,
            extra_mul2,
            n_init,
            q,
            rem,
            rounded,
            round_up,
            out_e,
        );
    }
    Some(r)
}

fn dy_div_long_bits(n_init: u128, d0: u128) -> (res: (u128, u128))
    requires
        d0 > 0,
        (d0 as int) < pow2(127) as int,
        (n_init as int) < 2 * (d0 as int),
    ensures
        (res.0 as nat) < pow2(CORE_DY_MAX_MANTISSA_BITS as nat),
        (res.1 as int) < 2 * (d0 as int),
        (n_init as int) * (pow2(CORE_DY_MAX_MANTISSA_BITS as nat) as int) == 2 * (res.0 as int) * (
        d0 as int) + (res.1 as int),
{
    let mut rem: u128 = n_init;
    let mut q: u128 = 0;
    let mut step: u32 = 0;
    proof {
        lemma2_to64();
        assert(pow2(0) == 1);
        lemma_mul_basics(n_init as int);
        lemma_mul_basics(d0 as int);
    }
    while step < CORE_DY_MAX_MANTISSA_BITS
        invariant
            0 <= step <= CORE_DY_MAX_MANTISSA_BITS,
            d0 > 0,
            (d0 as int) < pow2(127) as int,
            (rem as int) < 2 * (d0 as int),
            (q as nat) < pow2(step as nat),
            (n_init as int) * (pow2(step as nat) as int) == 2 * (q as int) * (d0 as int) + (
            rem as int),
        decreases CORE_DY_MAX_MANTISSA_BITS - step,
    {
        let ghost prev_q = q;
        let ghost prev_rem = rem;
        proof {
            lemma_pow2_128_eq();
            lemma_pow2_unfold((step + 1) as nat);
            if step + 1 < 127 {
                lemma_pow2_strictly_increases((step + 1) as nat, 127nat);
            }
        }
        if rem >= d0 {
            let rem1 = rem - d0;
            q = 2 * q + 1;
            rem = 2 * rem1;
            proof {
                lemma_mul_is_associative(n_init as int, 2, pow2(step as nat) as int);
                lemma_mul_is_commutative(n_init as int, 2);
                lemma_mul_is_associative(2, n_init as int, pow2(step as nat) as int);
                lemma_mul_is_distributive_add(
                    2,
                    2 * (prev_q as int) * (d0 as int),
                    prev_rem as int,
                );
                lemma_mul_is_distributive_add_other_way(d0 as int, 4 * (prev_q as int), 2);
                lemma_mul_is_associative(2, 2 * (prev_q as int), d0 as int);
                assert((n_init as int) * (pow2((step + 1) as nat) as int) == 2 * (q as int) * (
                d0 as int) + (rem as int));
            }
        } else {
            q = 2 * q;
            rem = 2 * rem;
            proof {
                lemma_mul_is_associative(n_init as int, 2, pow2(step as nat) as int);
                lemma_mul_is_commutative(n_init as int, 2);
                lemma_mul_is_associative(2, n_init as int, pow2(step as nat) as int);
                lemma_mul_is_distributive_add(
                    2,
                    2 * (prev_q as int) * (d0 as int),
                    prev_rem as int,
                );
                lemma_mul_is_associative(2, 2 * (prev_q as int), d0 as int);
                assert((n_init as int) * (pow2((step + 1) as nat) as int) == 2 * (q as int) * (
                d0 as int) + (rem as int));
            }
        }
        step = step + 1;
    }
    (q, rem)
}

proof fn lemma_dy_div_int_ineq(
    num: u128,
    den: u128,
    sh_n: u32,
    sh_d: u32,
    p_n: u128,
    p_d: u128,
    n0: u128,
    d0: u128,
    extra_mul2: bool,
    n_init: u128,
    q: u128,
    rem: u128,
    rounded: u128,
    round_up: bool,
)
    requires
        p_n as nat == pow2(sh_n as nat),
        p_d as nat == pow2(sh_d as nat),
        n0 as int == (num as int) * (p_n as int),
        d0 as int == (den as int) * (p_d as int),
        n_init as int == if extra_mul2 {
            (n0 as int) * 2
        } else {
            n0 as int
        },
        (rem as int) < 2 * (d0 as int),
        (n_init as int) * (pow2(CORE_DY_MAX_MANTISSA_BITS as nat) as int) == 2 * (q as int) * (
        d0 as int) + (rem as int),
        rounded as int == if round_up && rem != 0 {
            (q as int) + 1
        } else {
            q as int
        },
    ensures
        ({
            let extra_n: nat = if extra_mul2 {
                1nat
            } else {
                0nat
            };
            let lhs_exp: nat = (sh_n as nat) + extra_n + 95nat;
            let rhs_exp: nat = sh_d as nat;
            let lhs = (num as int) * (pow2(lhs_exp) as int);
            let rhs = ((rounded as int) * (den as int)) * (pow2(rhs_exp) as int);
            if round_up {
                lhs <= rhs
            } else {
                rhs <= lhs
            }
        }),
{
    lemma_pow2_unfold(CORE_DY_MAX_MANTISSA_BITS as nat);
    lemma_mul_is_associative(n_init as int, 2, pow2(95) as int);
    lemma_mul_is_commutative(n_init as int, 2);
    lemma_mul_is_associative(2, n_init as int, pow2(95) as int);
    lemma_mul_is_associative(2, q as int, d0 as int);
    if rem != 0 {
        lemma_mul_is_distributive_add_other_way(d0 as int, q as int, 1);
        lemma_mul_basics(d0 as int);
        lemma_mul_is_distributive_add(2, (q as int) * (d0 as int), d0 as int);
    }
    if round_up {
        assert((n_init as int) * (pow2(95) as int) <= (rounded as int) * (d0 as int));
    } else {
        assert((rounded as int) * (d0 as int) <= (n_init as int) * (pow2(95) as int));
    }
    let extra_n: nat = if extra_mul2 {
        1nat
    } else {
        0nat
    };
    let lhs_exp: nat = (sh_n as nat) + extra_n + 95nat;
    let rhs_exp: nat = sh_d as nat;
    lemma_pow2_adds(sh_n as nat, extra_n);
    lemma_pow2_adds((sh_n as nat) + extra_n, 95nat);
    lemma2_to64();
    assert(pow2(0) == 1 && pow2(1) == 2);
    lemma_mul_is_associative(num as int, p_n as int, pow2(extra_n) as int);
    lemma_mul_is_associative(num as int, pow2((sh_n as nat) + extra_n) as int, pow2(95) as int);
    lemma_mul_is_associative(rounded as int, den as int, p_d as int);
}

// Compare at the common exponent of the scaled long-division identity.
proof fn lemma_dy_scaled_le(x: int, ex: int, kx: nat, y: int, ey: int, ky: nat)
    requires
        ex - kx == ey - ky,
        x * (pow2(kx) as int) <= y * (pow2(ky) as int),
    ensures
        rat_le(dy_int_to_rat(x, ex), dy_int_to_rat(y, ey)),
{
    let e = ex - kx;
    let u = x * (pow2(kx) as int);
    let v = y * (pow2(ky) as int);
    lemma_dy_int_shift(x, ex, kx);
    lemma_dy_int_shift(y, ey, ky);
    lemma_dy_int_cmp(u, e, v, e);
    lemma2_to64();
    lemma_mul_basics(u);
    lemma_dy_int_wf(u, e);
    lemma_dy_int_wf(v, e);
    lemma_dy_int_wf(x, ex);
    lemma_dy_int_wf(y, ey);
    lemma_rat_eq_le_congr(
        dy_int_to_rat(u, e),
        dy_int_to_rat(x, ex),
        dy_int_to_rat(v, e),
        dy_int_to_rat(y, ey),
    );
}

proof fn lemma_dy_div_post(
    a: CoreDy,
    b: CoreDy,
    r: CoreDy,
    num: u128,
    den: u128,
    bits_n: u32,
    bits_d: u32,
    sh_n: u32,
    sh_d: u32,
    p_n: u128,
    p_d: u128,
    n0: u128,
    d0: u128,
    extra_mul2: bool,
    n_init: u128,
    q: u128,
    rem: u128,
    rounded: u128,
    round_up: bool,
    out_e: i128,
)
    requires
        a.m > 0,
        b.m > 0,
        num == a.m as u128,
        den == b.m as u128,
        1 <= bits_n <= 127,
        1 <= bits_d <= 127,
        sh_n == 127 - bits_n,
        sh_d == 127 - bits_d,
        p_n as nat == pow2(sh_n as nat),
        p_d as nat == pow2(sh_d as nat),
        n0 as int == (num as int) * (p_n as int),
        d0 as int == (den as int) * (p_d as int),
        n_init as int == if extra_mul2 {
            (n0 as int) * 2
        } else {
            n0 as int
        },
        (rem as int) < 2 * (d0 as int),
        (n_init as int) * (pow2(CORE_DY_MAX_MANTISSA_BITS as nat) as int) == 2 * (q as int) * (
        d0 as int) + (rem as int),
        rounded as int == if round_up && rem != 0 {
            (q as int) + 1
        } else {
            q as int
        },
        out_e as int == (a.e as int) + (bits_n as int) - ((b.e as int) + (bits_d as int)) - (
        if extra_mul2 {
            1int
        } else {
            0int
        }) - 95,
        if round_up {
            rat_le(dy_int_to_rat(rounded as int, out_e as int), dy_to_rat(r))
        } else {
            rat_le(dy_to_rat(r), dy_int_to_rat(rounded as int, out_e as int))
        },
    ensures
        if round_up {
            rat_le(dy_to_rat(a), rat_mul(dy_to_rat(r), dy_to_rat(b)))
        } else {
            rat_le(rat_mul(dy_to_rat(r), dy_to_rat(b)), dy_to_rat(a))
        },
{
    lemma_dy_div_int_ineq(
        num,
        den,
        sh_n,
        sh_d,
        p_n,
        p_d,
        n0,
        d0,
        extra_mul2,
        n_init,
        q,
        rem,
        rounded,
        round_up,
    );
    let extra_n: nat = if extra_mul2 {
        1nat
    } else {
        0nat
    };
    let lhs_exp: nat = (sh_n as nat) + extra_n + 95nat;
    let rhs_exp: nat = sh_d as nat;
    let prod_m = (rounded as int) * (den as int);
    let prod_e = (out_e as int) + (b.e as int);
    let d = dy_int_to_rat(rounded as int, out_e as int);
    let ar = dy_to_rat(a);
    let br = dy_to_rat(b);
    let rr = dy_to_rat(r);
    reveal(dy_to_rat);
    lemma_dy_to_rat_wf(a);
    lemma_dy_nonneg_iff(b);
    lemma_dy_to_rat_wf(r);
    lemma_dy_int_wf(rounded as int, out_e as int);
    lemma_dy_int_wf(prod_m, prod_e);
    lemma_dy_int_mul(rounded as int, out_e as int, den as int, b.e as int);
    lemma_rat_wf_ops(d, br);
    lemma_rat_wf_ops(rr, br);
    lemma_rat_eq_refl(ar);
    if round_up {
        lemma_dy_scaled_le(num as int, a.e as int, lhs_exp, prod_m, prod_e, rhs_exp);
        lemma_rat_eq_le_congr(ar, ar, rat_mul(d, br), dy_int_to_rat(prod_m, prod_e));
        lemma_rat_mul_le_nonneg(br, d, rr);
        lemma_rat_le_trans(ar, rat_mul(d, br), rat_mul(rr, br));
    } else {
        lemma_dy_scaled_le(prod_m, prod_e, rhs_exp, num as int, a.e as int, lhs_exp);
        lemma_rat_eq_le_congr(rat_mul(d, br), dy_int_to_rat(prod_m, prod_e), ar, ar);
        lemma_rat_mul_le_nonneg(br, rr, d);
        lemma_rat_le_trans(rat_mul(rr, br), rat_mul(d, br), ar);
    }
}

/// Exact `max(|lo|, |hi|)` for an interval `[lo, hi]`.
pub fn dy_range_abs_max(lo: CoreDy, hi: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && r.m >= 0 && rat_eq(
                dy_to_rat(r),
                rat_max(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi))),
            ),
            None => true,
        },
{
    let alo = match dy_abs(lo) {
        Some(v) => v,
        None => return None,
    };
    let ahi = match dy_abs(hi) {
        Some(v) => v,
        None => return None,
    };
    let r = dy_max(alo, ahi);
    proof {
        lemma_dy_to_rat_wf(lo);
        lemma_dy_to_rat_wf(hi);
        lemma_rat_wf_ops(dy_to_rat(lo), dy_to_rat(hi));
        lemma_dy_nonneg_iff(alo);
        lemma_dy_nonneg_iff(ahi);
        lemma_dy_nonneg_iff(r);
        lemma_rat_le_trans(rat_zero(), dy_to_rat(alo), dy_to_rat(r));
        lemma_rat_eq_le_congr(
            dy_to_rat(alo),
            rat_abs(dy_to_rat(lo)),
            dy_to_rat(ahi),
            rat_abs(dy_to_rat(hi)),
        );
        if rat_le(dy_to_rat(alo), dy_to_rat(ahi)) {
            lemma_rat_eq_trans(dy_to_rat(r), dy_to_rat(ahi), rat_abs(dy_to_rat(hi)));
        } else {
            lemma_rat_eq_trans(dy_to_rat(r), dy_to_rat(alo), rat_abs(dy_to_rat(lo)));
        }
    }
    Some(r)
}

/// Exact `min_{x in [lo, hi]} |x|` (`0` if `lo <= 0 <= hi`, else `min(|lo|, |hi|)`).
/// Fails closed to `None` when `lo > hi`.
pub fn dy_range_abs_min(lo: CoreDy, hi: CoreDy) -> (res: Option<CoreDy>)
    ensures
        match res {
            Some(r) => rat_wf(dy_to_rat(r)) && r.m >= 0 && (forall|x: SpecRat| #[trigger]
                rat_wf(x) && rat_le(dy_to_rat(lo), x) && rat_le(x, dy_to_rat(hi)) ==> rat_le(
                    dy_to_rat(r),
                    rat_abs(x),
                )),
            None => true,
        },
{
    if !dy_le(lo, hi) {
        return None;
    }
    let z = core_dy_zero();
    if dy_le(lo, z) && dy_le(z, hi) {
        proof {
            assert forall|x: SpecRat| #[trigger]
                rat_wf(x) && rat_le(dy_to_rat(lo), x) && rat_le(x, dy_to_rat(hi)) implies rat_le(
                dy_to_rat(z),
                rat_abs(x),
            ) by {
                lemma_rat_wf_ops(x, x);
                lemma_rat_abs_props(x, rat_abs(x));
                lemma_rat_eq_le_congr(dy_to_rat(z), rat_zero(), rat_abs(x), rat_abs(x));
            }
        }
        return Some(z);
    }
    let alo = match dy_abs(lo) {
        Some(v) => v,
        None => return None,
    };
    let ahi = match dy_abs(hi) {
        Some(v) => v,
        None => return None,
    };
    let r = dy_min(alo, ahi);
    proof {
        lemma_dy_to_rat_wf(lo);
        lemma_dy_to_rat_wf(hi);
        lemma_dy_nonneg_iff(r);
        assert(r.m >= 0) by {
            lemma_dy_nonneg_iff(alo);
            lemma_dy_nonneg_iff(ahi);
            if rat_le(dy_to_rat(alo), dy_to_rat(ahi)) {
                lemma_rat_eq_le_congr(rat_zero(), rat_zero(), dy_to_rat(alo), dy_to_rat(r));
            } else {
                lemma_rat_eq_le_congr(rat_zero(), rat_zero(), dy_to_rat(ahi), dy_to_rat(r));
            }
        }
        assert forall|x: SpecRat| #[trigger]
            rat_wf(x) && rat_le(dy_to_rat(lo), x) && rat_le(x, dy_to_rat(hi)) implies rat_le(
            dy_to_rat(r),
            rat_abs(x),
        ) by {
            lemma_rat_wf_ops(x, x);
            lemma_rat_wf_ops(dy_to_rat(lo), dy_to_rat(hi));
            lemma_rat_abs_props(x, rat_abs(x));
            lemma_rat_abs_props(dy_to_rat(lo), rat_abs(dy_to_rat(lo)));
            lemma_rat_abs_props(dy_to_rat(hi), rat_abs(dy_to_rat(hi)));
            lemma_rat_order_props(rat_zero(), dy_to_rat(lo));
            lemma_rat_order_props(dy_to_rat(hi), rat_zero());
            if rat_lt(rat_zero(), dy_to_rat(lo)) {
                lemma_rat_le_trans(rat_zero(), dy_to_rat(lo), x);
                lemma_rat_abs_sign(dy_to_rat(lo));
                lemma_rat_abs_sign(x);
                lemma_rat_eq_trans(dy_to_rat(alo), rat_abs(dy_to_rat(lo)), dy_to_rat(lo));
                lemma_rat_eq_sym(rat_abs(x), x);
                lemma_rat_eq_le_congr(dy_to_rat(alo), dy_to_rat(lo), rat_abs(x), x);
                lemma_rat_le_trans(dy_to_rat(r), dy_to_rat(alo), rat_abs(x));
            } else {
                if rat_le(rat_zero(), dy_to_rat(hi)) {
                    assert(false);
                }
                assert(rat_lt(dy_to_rat(hi), rat_zero()));
                lemma_rat_le_trans(x, dy_to_rat(hi), rat_zero());
                lemma_rat_abs_sign(dy_to_rat(hi));
                lemma_rat_abs_sign(x);
                lemma_rat_eq_trans(dy_to_rat(ahi), rat_abs(dy_to_rat(hi)), rat_neg(dy_to_rat(hi)));
                lemma_rat_eq_sym(rat_abs(x), rat_neg(x));
                lemma_rat_neg_props(x, dy_to_rat(hi));
                lemma_rat_eq_le_congr(
                    dy_to_rat(ahi),
                    rat_neg(dy_to_rat(hi)),
                    rat_abs(x),
                    rat_neg(x),
                );
                lemma_rat_le_trans(dy_to_rat(r), dy_to_rat(ahi), rat_abs(x));
            }
        }
    }
    Some(r)
}

pub(super) proof fn lemma_range_abs_max_bounds_x(lo: CoreDy, hi: CoreDy, x: SpecRat)
    requires
        rat_wf(x),
        rat_le(dy_to_rat(lo), x),
        rat_le(x, dy_to_rat(hi)),
    ensures
        rat_le(rat_abs(x), rat_max(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi)))),
{
    lemma_dy_to_rat_wf(lo);
    lemma_dy_to_rat_wf(hi);
    lemma_rat_wf_ops(dy_to_rat(lo), dy_to_rat(hi));
    let m = rat_max(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi)));
    lemma_rat_wf_ops(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi)));
    lemma_rat_wf_ops(m, rat_abs(dy_to_rat(lo)));
    lemma_rat_max_min_props(rat_abs(dy_to_rat(lo)), rat_abs(dy_to_rat(hi)));
    lemma_rat_abs_props(dy_to_rat(lo), rat_abs(dy_to_rat(lo)));
    lemma_rat_abs_props(dy_to_rat(hi), rat_abs(dy_to_rat(hi)));
    lemma_rat_abs_props(x, m);
    lemma_rat_le_trans(x, dy_to_rat(hi), rat_abs(dy_to_rat(hi)));
    lemma_rat_le_trans(x, rat_abs(dy_to_rat(hi)), m);
    lemma_rat_neg_props(rat_abs(dy_to_rat(lo)), m);
    lemma_rat_le_trans(rat_neg(m), rat_neg(rat_abs(dy_to_rat(lo))), dy_to_rat(lo));
    lemma_rat_le_trans(rat_neg(m), dy_to_rat(lo), x);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_division_exact_and_fractional() {
        let zero = core_dy_zero();
        let one = core_dy_one();
        let three = core_dy_from_int(3);
        let six = core_dy_from_int(6);
        for div in [dy_div_down, dy_div_up] {
            assert_eq!(div(zero, three), Some(zero));
            assert_eq!(dy_cmp(div(six, three).unwrap(), core_dy_from_int(2)), 0);
        }

        // The two neighbors of 1/3 on the 96-bit significand grid.
        let floor = (1i128 << 97) / 3;
        let down = dy_div_down(one, three).unwrap();
        let up = dy_div_up(one, three).unwrap();
        assert_eq!(dy_cmp(down, CoreDy { m: floor, e: -97 }), 0);
        assert_eq!(
            dy_cmp(
                up,
                CoreDy {
                    m: floor + 1,
                    e: -97
                }
            ),
            0
        );
    }

    #[test]
    fn directed_division_rejects_invalid_signs_and_exponent_overflow() {
        let one = core_dy_one();
        let negative = core_dy_from_int(-1);
        let large = CoreDy {
            m: 1,
            e: CORE_DY_MAX_EXP,
        };
        let small = CoreDy {
            m: 1,
            e: CORE_DY_MIN_EXP,
        };
        for div in [dy_div_down, dy_div_up] {
            assert!(div(one, core_dy_zero()).is_none());
            assert!(div(one, negative).is_none());
            assert!(div(negative, one).is_none());
            assert!(div(large, small).is_none());
        }
    }
}
