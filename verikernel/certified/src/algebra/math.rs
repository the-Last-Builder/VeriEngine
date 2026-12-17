//! Exact rational scalar expressions (`CoreMathExpr`), checked rational arithmetic (`CoreRat`),
//! rational division over `crate::numerics::rat::SpecRat`, and abstract mathematical environment
//! (`MathEnv`) with focused, quantifier-free soundness lemmas.
#[cfg(verus_only)]
pub use self::eval_math as eval_tensor_expr;
use crate::numerics::rat::*;
#[cfg(verus_only)]
pub use verikernel_spec_model::number::rat_div;
use verikernel_spec_model::SpecRat;
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
    lemma_mul_strictly_positive, lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;

/// Reserved atom identifier denoting the exact irrational constant `log2(e)` inside [`CoreMathExpr`].
pub const CORE_LOG2E_ATOM_ID: u32 = u32::MAX;

// ============================================================================
// 1. Checked Executable Rationals (`CoreRat`) and `SpecRat` Division Lemmas
// ============================================================================
/// Exact rational literal `num / den` with positive denominator `den > 0`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreRat {
    pub num: i128,
    pub den: u128,
}

pub open spec fn core_rat_wf(r: CoreRat) -> bool {
    r.den > 0
}

pub open spec fn core_rat_to_spec(r: CoreRat) -> SpecRat {
    SpecRat { num: r.num as int, den: r.den as nat }
}

pub fn core_rat_zero() -> (res: CoreRat)
    ensures
        core_rat_wf(res),
        core_rat_to_spec(res) == rat_zero(),
{
    CoreRat { num: 0, den: 1 }
}

pub fn core_rat_one() -> (res: CoreRat)
    ensures
        core_rat_wf(res),
        core_rat_to_spec(res) == rat_one(),
{
    CoreRat { num: 1, den: 1 }
}

pub fn core_rat_neg_one() -> (res: CoreRat)
    ensures
        core_rat_wf(res),
        core_rat_to_spec(res) == rat_from_int(-1),
{
    CoreRat { num: -1, den: 1 }
}

pub proof fn lemma_rat_nonzero_iff(b: SpecRat)
    requires
        rat_wf(b),
    ensures
        rat_eq(b, rat_zero()) <==> b.num == 0,
{
    reveal(rat_eq);
    lemma_mul_basics(b.num);
    lemma_mul_basics(b.den as int);
}

pub proof fn lemma_rat_div_wf(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        !rat_eq(b, rat_zero()),
    ensures
        rat_wf(rat_div(a, b)),
{
    lemma_rat_nonzero_iff(b);
    reveal(rat_div);
    if b.num > 0 {
        lemma_mul_strictly_positive(a.den as int, b.num);
    } else {
        lemma_mul_strictly_positive(a.den as int, -b.num);
    }
}

proof fn lemma_int_swap4(a: int, b: int, c: int, d: int)
    ensures
        (a * b) * (c * d) == (a * c) * (b * d),
{
    lemma_mul_is_associative(a, b, c * d);
    lemma_mul_is_associative(b, c, d);
    lemma_mul_is_commutative(b, c);
    lemma_mul_is_associative(c, b, d);
    lemma_mul_is_associative(a, c, b * d);
}

proof fn lemma_rat_div_cross_sign(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        b.num != 0,
    ensures
        (rat_div(a, b).num) * ((if b.num > 0 {
            1int
        } else {
            -1int
        })) == a.num * (b.den as int),
        (rat_div(a, b).den as int) * ((if b.num > 0 {
            1int
        } else {
            -1int
        })) == (a.den as int) * b.num,
{
    reveal(rat_div);
    if b.num > 0 {
        lemma_mul_basics(a.num * (b.den as int));
        lemma_mul_basics((a.den as int) * b.num);
    } else {
        lemma_mul_unary_negation(a.num, b.den as int);
        lemma_mul_unary_negation(a.den as int, b.num);
        lemma_mul_is_commutative((-a.num) * (b.den as int), -1int);
        lemma_mul_unary_negation(1int, (-a.num) * (b.den as int));
        lemma_mul_basics((-a.num) * (b.den as int));
        lemma_mul_is_commutative((a.den as int) * (-b.num), -1int);
        lemma_mul_unary_negation(1int, (a.den as int) * (-b.num));
        lemma_mul_basics((a.den as int) * (-b.num));
    }
}

pub proof fn lemma_rat_div_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
        !rat_eq(b1, rat_zero()),
    ensures
        !rat_eq(b2, rat_zero()),
        rat_wf(rat_div(a1, b1)),
        rat_wf(rat_div(a2, b2)),
        rat_eq(rat_div(a1, b1), rat_div(a2, b2)),
{
    lemma_rat_nonzero_iff(b1);
    lemma_rat_nonzero_iff(b2);
    if b2.num == 0 {
        lemma_rat_eq_trans(b1, b2, rat_zero());
        assert(false);
    }
    lemma_rat_div_wf(a1, b1);
    lemma_rat_div_wf(a2, b2);
    let q1 = rat_div(a1, b1);
    let q2 = rat_div(a2, b2);
    let s1: int = if b1.num > 0 {
        1
    } else {
        -1
    };
    let s2: int = if b2.num > 0 {
        1
    } else {
        -1
    };
    lemma_rat_div_cross_sign(a1, b1);
    lemma_rat_div_cross_sign(a2, b2);
    reveal(rat_eq);
    // Notice `s1 == s2` because `b1.num * b2.den == b2.num * b1.den` and `b1.den, b2.den > 0`.
    if b1.num > 0 && b2.num < 0 {
        lemma_mul_strictly_positive(b1.num, b2.den as int);
        lemma_mul_strictly_positive(-b2.num, b1.den as int);
        lemma_mul_unary_negation(b2.num, b1.den as int);
        assert(false);
    }
    if b1.num < 0 && b2.num > 0 {
        lemma_mul_strictly_positive(-b1.num, b2.den as int);
        lemma_mul_unary_negation(b1.num, b2.den as int);
        lemma_mul_strictly_positive(b2.num, b1.den as int);
        assert(false);
    }
    assert(s1 == s2);
    assert(s1 * s2 == 1);
    // Multiply `q1.num * q2.den` by `s1 * s2 == 1`:
    // `(q1.num * s1) * (q2.den * s2) == (a1.num * b1.den) * (a2.den * b2.num)`
    // `== (a1.num * a2.den) * (b2.num * b1.den) == (a2.num * a1.den) * (b1.num * b2.den)`
    // `== (a2.num * b2.den) * (a1.den * b1.num) == (q2.num * s2) * (q1.den * s1)`.
    lemma_int_swap4(q1.num, s1, q2.den as int, s2);
    lemma_int_swap4(q2.num, s2, q1.den as int, s1);
    lemma_mul_basics(q1.num * (q2.den as int));
    lemma_mul_basics(q2.num * (q1.den as int));
    lemma_int_swap4(a1.num, b1.den as int, a2.den as int, b2.num);
    lemma_mul_is_commutative(b1.den as int, b2.num);
    lemma_int_swap4(a2.num, b2.den as int, a1.den as int, b1.num);
    lemma_mul_is_commutative(b2.den as int, b1.num);
    assert(q1.num * (q2.den as int) == q2.num * (q1.den as int));
}

pub proof fn lemma_rat_div_one(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_eq(rat_div(a, rat_one()), a),
{
    reveal(rat_div);
    reveal(rat_eq);
    lemma_mul_basics(a.num);
    lemma_mul_basics(a.den as int);
}

pub proof fn lemma_rat_div_zero_num(b: SpecRat)
    requires
        rat_wf(b),
        !rat_eq(b, rat_zero()),
    ensures
        rat_eq(rat_div(rat_zero(), b), rat_zero()),
{
    lemma_rat_nonzero_iff(b);
    reveal(rat_div);
    reveal(rat_eq);
    lemma_mul_basics(b.den as int);
    lemma_mul_basics(rat_div(rat_zero(), b).den as int);
}

pub proof fn lemma_rat_div_mul_cancel(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        !rat_eq(b, rat_zero()),
    ensures
        rat_eq(rat_mul(rat_div(a, b), b), a),
{
    lemma_rat_nonzero_iff(b);
    lemma_rat_div_wf(a, b);
    reveal(rat_div);
    reveal(rat_mul);
    reveal(rat_eq);
    let q = rat_div(a, b);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    if bn > 0 {
        // LHS: `((an * bd) * bn) * ad == (an * (bn * bd)) * ad == an * ((ad * bn) * bd)`
        lemma_mul_is_associative(an, bd, bn);
        lemma_mul_is_commutative(bd, bn);
        lemma_mul_is_associative(an, bn * bd, ad);
        lemma_mul_is_commutative(bn * bd, ad);
        lemma_mul_is_associative(ad, bn, bd);
        assert((q.num * bn) * ad == an * ((q.den as int) * bd));
    } else {
        let pbn = -bn;
        lemma_mul_unary_negation(an, bd);
        lemma_mul_is_commutative(-(an * bd), bn);
        lemma_mul_unary_negation(bn, an * bd);
        lemma_mul_is_commutative(bn, an * bd);
        lemma_mul_unary_negation(an * bd, bn);
        assert(((-an) * bd) * bn == (an * bd) * pbn);
        lemma_mul_is_associative(an, bd, pbn);
        lemma_mul_is_commutative(bd, pbn);
        lemma_mul_is_associative(an, pbn * bd, ad);
        lemma_mul_is_commutative(pbn * bd, ad);
        lemma_mul_is_associative(ad, pbn, bd);
        assert((q.num * bn) * ad == an * ((q.den as int) * bd));
    }
}

pub proof fn lemma_rat_div_mul_left(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        !rat_eq(b, rat_zero()),
    ensures
        rat_eq(rat_mul(rat_div(a, b), c), rat_div(rat_mul(a, c), b)),
{
    lemma_rat_nonzero_iff(b);
    lemma_rat_div_wf(a, b);
    lemma_rat_div_wf(rat_mul(a, c), b);
    reveal(rat_div);
    reveal(rat_mul);
    reveal(rat_eq);
    if b.num > 0 {
        lemma_int_swap4(a.num, b.den as int, c.num, 1int);
        lemma_mul_basics(c.num);
        lemma_mul_basics(a.num * c.num);
        lemma_mul_is_associative(a.num, b.den as int, c.num);
        lemma_mul_is_commutative(b.den as int, c.num);
        lemma_mul_is_associative(a.num, c.num, b.den as int);
        lemma_mul_is_associative(a.den as int, b.num, c.den as int);
        lemma_mul_is_commutative(b.num, c.den as int);
        lemma_mul_is_associative(a.den as int, c.den as int, b.num);
    } else {
        lemma_mul_unary_negation(a.num, c.num);
        lemma_mul_is_associative(-a.num, b.den as int, c.num);
        lemma_mul_is_commutative(b.den as int, c.num);
        lemma_mul_is_associative(-a.num, c.num, b.den as int);
        lemma_mul_is_associative(a.den as int, -b.num, c.den as int);
        lemma_mul_is_commutative(-b.num, c.den as int);
        lemma_mul_is_associative(a.den as int, c.den as int, -b.num);
    }
}

pub proof fn lemma_rat_div_mul_right(c: SpecRat, a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        !rat_eq(b, rat_zero()),
    ensures
        rat_eq(rat_mul(c, rat_div(a, b)), rat_div(rat_mul(c, a), b)),
{
    lemma_rat_div_wf(a, b);
    lemma_rat_div_wf(rat_mul(a, c), b);
    lemma_rat_div_wf(rat_mul(c, a), b);
    lemma_rat_mul_comm(c, rat_div(a, b));
    lemma_rat_div_mul_left(a, b, c);
    lemma_rat_mul_comm(a, c);
    lemma_rat_div_congr(rat_mul(a, c), rat_mul(c, a), b, b);
    lemma_rat_eq_trans(
        rat_mul(c, rat_div(a, b)),
        rat_mul(rat_div(a, b), c),
        rat_div(rat_mul(a, c), b),
    );
    lemma_rat_eq_trans(
        rat_mul(c, rat_div(a, b)),
        rat_div(rat_mul(a, c), b),
        rat_div(rat_mul(c, a), b),
    );
}

pub proof fn lemma_rat_div_add_common(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        !rat_eq(c, rat_zero()),
    ensures
        rat_eq(rat_add(rat_div(a, c), rat_div(b, c)), rat_div(rat_add(a, b), c)),
{
    lemma_rat_div_wf(a, c);
    lemma_rat_div_wf(b, c);
    lemma_rat_div_wf(rat_add(a, b), c);
    // Multiply `rat_div(rat_one(), c)` by `rat_add(a, b)` using distributivity!
    lemma_rat_div_wf(rat_one(), c);
    let inv = rat_div(rat_one(), c);
    lemma_rat_div_mul_left(rat_one(), c, a);
    lemma_rat_div_mul_left(rat_one(), c, b);
    lemma_rat_div_mul_left(rat_one(), c, rat_add(a, b));
    lemma_rat_mul_one_zero(a);
    lemma_rat_mul_one_zero(b);
    lemma_rat_mul_one_zero(rat_add(a, b));
    lemma_rat_div_congr(rat_mul(rat_one(), a), a, c, c);
    lemma_rat_div_congr(rat_mul(rat_one(), b), b, c, c);
    lemma_rat_div_congr(rat_mul(rat_one(), rat_add(a, b)), rat_add(a, b), c, c);
    lemma_rat_eq_trans(rat_mul(inv, a), rat_div(rat_mul(rat_one(), a), c), rat_div(a, c));
    lemma_rat_eq_trans(rat_mul(inv, b), rat_div(rat_mul(rat_one(), b), c), rat_div(b, c));
    lemma_rat_eq_trans(
        rat_mul(inv, rat_add(a, b)),
        rat_div(rat_mul(rat_one(), rat_add(a, b)), c),
        rat_div(rat_add(a, b), c),
    );
    lemma_rat_mul_distrib_add_left(inv, a, b);
    lemma_rat_eq_sym(rat_mul(inv, a), rat_div(a, c));
    lemma_rat_eq_sym(rat_mul(inv, b), rat_div(b, c));
    lemma_rat_add_congr(rat_div(a, c), rat_mul(inv, a), rat_div(b, c), rat_mul(inv, b));
    lemma_rat_eq_sym(rat_mul(inv, rat_add(a, b)), rat_add(rat_mul(inv, a), rat_mul(inv, b)));
    lemma_rat_eq_trans(
        rat_add(rat_div(a, c), rat_div(b, c)),
        rat_add(rat_mul(inv, a), rat_mul(inv, b)),
        rat_mul(inv, rat_add(a, b)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_div(a, c), rat_div(b, c)),
        rat_mul(inv, rat_add(a, b)),
        rat_div(rat_add(a, b), c),
    );
}

pub proof fn lemma_rat_mul_nonzero(b: SpecRat, c: SpecRat)
    requires
        rat_wf(b),
        rat_wf(c),
        !rat_eq(b, rat_zero()),
        !rat_eq(c, rat_zero()),
    ensures
        !rat_eq(rat_mul(b, c), rat_zero()),
{
    lemma_rat_nonzero_iff(b);
    lemma_rat_nonzero_iff(c);
    lemma_rat_nonzero_iff(rat_mul(b, c));
    reveal(rat_mul);
    if b.num > 0 {
        if c.num > 0 {
            lemma_mul_strictly_positive(b.num, c.num);
        } else {
            lemma_mul_strictly_positive(b.num, -c.num);
            lemma_mul_unary_negation(b.num, c.num);
        }
    } else {
        if c.num > 0 {
            lemma_mul_strictly_positive(-b.num, c.num);
            lemma_mul_unary_negation(b.num, c.num);
        } else {
            lemma_mul_strictly_positive(-b.num, -c.num);
            lemma_mul_unary_negation(b.num, c.num);
            lemma_mul_unary_negation(-b.num, c.num);
        }
    }
}

pub proof fn lemma_rat_div_div_left(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        !rat_eq(b, rat_zero()),
        !rat_eq(c, rat_zero()),
    ensures
        !rat_eq(rat_mul(b, c), rat_zero()),
        rat_eq(rat_div(rat_div(a, b), c), rat_div(a, rat_mul(b, c))),
{
    lemma_rat_mul_nonzero(b, c);
    lemma_rat_div_wf(a, b);
    lemma_rat_div_wf(rat_div(a, b), c);
    lemma_rat_div_wf(a, rat_mul(b, c));
    lemma_rat_nonzero_iff(b);
    lemma_rat_nonzero_iff(c);
    lemma_rat_nonzero_iff(rat_mul(b, c));
    let q1 = rat_div(a, b);
    let lhs = rat_div(q1, c);
    let bc = rat_mul(b, c);
    let rhs = rat_div(a, bc);
    let sb: int = if b.num > 0 {
        1
    } else {
        -1
    };
    let sc: int = if c.num > 0 {
        1
    } else {
        -1
    };
    let sbc: int = if bc.num > 0 {
        1
    } else {
        -1
    };
    lemma_rat_div_cross_sign(a, b);
    lemma_rat_div_cross_sign(q1, c);
    lemma_rat_div_cross_sign(a, bc);
    reveal(rat_mul);
    reveal(rat_eq);
    // Check `sb * sc == sbc`:
    if b.num > 0 && c.num > 0 {
        lemma_mul_strictly_positive(b.num, c.num);
    } else if b.num > 0 && c.num < 0 {
        lemma_mul_strictly_positive(b.num, -c.num);
        lemma_mul_unary_negation(b.num, c.num);
    } else if b.num < 0 && c.num > 0 {
        lemma_mul_strictly_positive(-b.num, c.num);
        lemma_mul_unary_negation(b.num, c.num);
    } else {
        lemma_mul_strictly_positive(-b.num, -c.num);
        lemma_mul_unary_negation(b.num, c.num);
        lemma_mul_unary_negation(-b.num, c.num);
    }
    assert(sb * sc == sbc);
    // `lhs.num * sbc = (lhs.num * sc) * sb = (q1.num * c.den) * sb = (q1.num * sb) * c.den = (a.num * b.den) * c.den = a.num * bc.den = rhs.num * sbc`
    lemma_mul_is_associative(lhs.num, sc, sb);
    lemma_mul_is_commutative(sc, sb);
    lemma_mul_is_associative(q1.num, c.den as int, sb);
    lemma_mul_is_commutative(c.den as int, sb);
    lemma_mul_is_associative(q1.num, sb, c.den as int);
    lemma_mul_is_associative(a.num, b.den as int, c.den as int);
    assert(lhs.num * sbc == rhs.num * sbc);
    // `lhs.den * sbc = (lhs.den * sc) * sb = (q1.den * c.num) * sb = (q1.den * sb) * c.num = (a.den * b.num) * c.num = a.den * bc.num = rhs.den * sbc`
    lemma_mul_is_associative(lhs.den as int, sc, sb);
    lemma_mul_is_associative(q1.den as int, c.num, sb);
    lemma_mul_is_commutative(c.num, sb);
    lemma_mul_is_associative(q1.den as int, sb, c.num);
    lemma_mul_is_associative(a.den as int, b.num, c.num);
    assert((lhs.den as int) * sbc == (rhs.den as int) * sbc);
    if sbc == 1 {
        lemma_mul_basics(lhs.num);
        lemma_mul_basics(rhs.num);
        lemma_mul_basics(lhs.den as int);
        lemma_mul_basics(rhs.den as int);
    } else {
        lemma_mul_is_commutative(lhs.num, -1int);
        lemma_mul_unary_negation(1int, lhs.num);
        lemma_mul_basics(lhs.num);
        lemma_mul_is_commutative(rhs.num, -1int);
        lemma_mul_unary_negation(1int, rhs.num);
        lemma_mul_basics(rhs.num);
        lemma_mul_is_commutative(lhs.den as int, -1int);
        lemma_mul_unary_negation(1int, lhs.den as int);
        lemma_mul_basics(lhs.den as int);
        lemma_mul_is_commutative(rhs.den as int, -1int);
        lemma_mul_unary_negation(1int, rhs.den as int);
        lemma_mul_basics(rhs.den as int);
    }
    assert(lhs.num == rhs.num && lhs.den == rhs.den);
}

pub proof fn lemma_rat_div_div_right(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        !rat_eq(c, rat_zero()),
        !rat_eq(rat_div(b, c), rat_zero()),
    ensures
        !rat_eq(b, rat_zero()),
        rat_eq(rat_div(a, rat_div(b, c)), rat_div(rat_mul(a, c), b)),
{
    lemma_rat_nonzero_iff(b);
    lemma_rat_nonzero_iff(c);
    lemma_rat_div_wf(b, c);
    lemma_rat_nonzero_iff(rat_div(b, c));
    if b.num == 0 {
        lemma_rat_div_zero_num(c);
        lemma_rat_div_congr(b, rat_zero(), c, c);
        lemma_rat_eq_trans(rat_div(b, c), rat_div(rat_zero(), c), rat_zero());
        assert(false);
    }
    lemma_rat_div_wf(a, rat_div(b, c));
    lemma_rat_div_wf(rat_mul(a, c), b);
    let bc = rat_div(b, c);
    let lhs = rat_div(a, bc);
    let rhs = rat_div(rat_mul(a, c), b);
    let sc: int = if c.num > 0 {
        1
    } else {
        -1
    };
    let sbc: int = if bc.num > 0 {
        1
    } else {
        -1
    };
    let sb: int = if b.num > 0 {
        1
    } else {
        -1
    };
    lemma_rat_div_cross_sign(b, c);
    lemma_rat_div_cross_sign(a, bc);
    lemma_rat_div_cross_sign(rat_mul(a, c), b);
    reveal(rat_mul);
    reveal(rat_eq);
    // `lhs.num * (sbc * sc) = (lhs.num * sbc) * sc = (a.num * bc.den) * sc = a.num * (bc.den * sc) = a.num * (b.den * c.num) = (a.num * c.num) * b.den = rhs.num * sb`.
    // Wait: `sbc * sc == sb` because `bc.num * sc == b.num * c.den` and `c.den > 0`.
    if bc.num > 0 && c.num > 0 {
        reveal(rat_div);
        assert(b.num * (c.den as int) == bc.num);
        if b.num <= 0 {
            lemma_mul_inequality(b.num, 0int, c.den as int);
            lemma_mul_basics(c.den as int);
            assert(false);
        }
    } else if bc.num > 0 && c.num < 0 {
        reveal(rat_div);
        lemma_mul_unary_negation(b.num, c.den as int);
        assert(b.num * (c.den as int) == -bc.num);
        if b.num >= 0 {
            lemma_mul_inequality(0int, b.num, c.den as int);
            lemma_mul_basics(c.den as int);
            assert(false);
        }
    } else if bc.num < 0 && c.num > 0 {
        reveal(rat_div);
        assert(b.num * (c.den as int) == bc.num);
        if b.num >= 0 {
            lemma_mul_inequality(0int, b.num, c.den as int);
            lemma_mul_basics(c.den as int);
            assert(false);
        }
    } else {
        reveal(rat_div);
        lemma_mul_unary_negation(b.num, c.den as int);
        assert(b.num * (c.den as int) == -bc.num);
        if b.num <= 0 {
            lemma_mul_inequality(b.num, 0int, c.den as int);
            lemma_mul_basics(c.den as int);
            assert(false);
        }
    }
    assert(sbc * sc == sb);
    lemma_mul_is_associative(lhs.num, sbc, sc);
    lemma_mul_is_associative(a.num, bc.den as int, sc);
    lemma_mul_is_associative(a.num, b.den as int, c.num);
    lemma_mul_is_commutative(b.den as int, c.num);
    lemma_mul_is_associative(a.num, c.num, b.den as int);
    assert(lhs.num * sb == rhs.num * sb);
    lemma_mul_is_associative(lhs.den as int, sbc, sc);
    lemma_mul_is_associative(a.den as int, bc.num, sc);
    lemma_mul_is_associative(a.den as int, b.num, c.den as int);
    lemma_mul_is_commutative(b.num, c.den as int);
    lemma_mul_is_associative(a.den as int, c.den as int, b.num);
    assert((lhs.den as int) * sb == (rhs.den as int) * sb);
    if sb == 1 {
        lemma_mul_basics(lhs.num);
        lemma_mul_basics(rhs.num);
        lemma_mul_basics(lhs.den as int);
        lemma_mul_basics(rhs.den as int);
    } else {
        lemma_mul_is_commutative(lhs.num, -1int);
        lemma_mul_unary_negation(1int, lhs.num);
        lemma_mul_basics(lhs.num);
        lemma_mul_is_commutative(rhs.num, -1int);
        lemma_mul_unary_negation(1int, rhs.num);
        lemma_mul_basics(rhs.num);
        lemma_mul_is_commutative(lhs.den as int, -1int);
        lemma_mul_unary_negation(1int, lhs.den as int);
        lemma_mul_basics(lhs.den as int);
        lemma_mul_is_commutative(rhs.den as int, -1int);
        lemma_mul_unary_negation(1int, rhs.den as int);
        lemma_mul_basics(rhs.den as int);
    }
    assert(lhs.num == rhs.num && lhs.den == rhs.den);
}

pub proof fn lemma_rat_abs_div(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        !rat_eq(b, rat_zero()),
    ensures
        !rat_eq(rat_abs(b), rat_zero()),
        rat_lt(rat_zero(), rat_abs(b)),
        rat_eq(rat_abs(rat_div(a, b)), rat_div(rat_abs(a), rat_abs(b))),
{
    lemma_rat_nonzero_iff(b);
    lemma_rat_div_wf(a, b);
    reveal(rat_abs);
    reveal(rat_lt);
    reveal(rat_div);
    reveal(rat_eq);
    lemma_mul_basics(b.den as int);
    lemma_mul_basics(rat_abs(b).num);
    assert(rat_abs(b).num > 0);
    assert(!rat_eq(rat_abs(b), rat_zero())) by {
        lemma_rat_nonzero_iff(rat_abs(b));
    }
    if b.num > 0 {
        if a.num >= 0 {
            lemma_mul_inequality(0int, a.num, b.den as int);
            lemma_mul_basics(b.den as int);
        } else {
            lemma_mul_strictly_positive(-a.num, b.den as int);
            lemma_mul_unary_negation(a.num, b.den as int);
        }
    } else {
        if a.num >= 0 {
            lemma_mul_inequality(0int, a.num, b.den as int);
            lemma_mul_basics(b.den as int);
            lemma_mul_unary_negation(a.num, b.den as int);
        } else {
            lemma_mul_strictly_positive(-a.num, b.den as int);
        }
    }
}

pub proof fn lemma_rat_div_le_nonneg_denom(a1: SpecRat, a2: SpecRat, d: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(d),
        rat_lt(rat_zero(), d),
        rat_le(a1, a2),
    ensures
        !rat_eq(d, rat_zero()),
        rat_wf(rat_div(a1, d)),
        rat_wf(rat_div(a2, d)),
        rat_le(rat_div(a1, d), rat_div(a2, d)),
{
    reveal(rat_lt);
    reveal(rat_le);
    reveal(rat_div);
    lemma_mul_basics(d.num);
    lemma_mul_basics(d.den as int);
    assert(d.num > 0);
    lemma_rat_nonzero_iff(d);
    lemma_rat_div_wf(a1, d);
    lemma_rat_div_wf(a2, d);
    lemma_mul_strictly_positive(d.den as int, d.num);
    lemma_mul_inequality(
        a1.num * (a2.den as int),
        a2.num * (a1.den as int),
        (d.den as int) * d.num,
    );
    lemma_int_swap4(a1.num, d.den as int, a2.den as int, d.num);
    lemma_int_swap4(a2.num, d.den as int, a1.den as int, d.num);
}

pub proof fn lemma_rat_div_nonneg(a: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(d),
        rat_le(rat_zero(), a),
        rat_lt(rat_zero(), d),
    ensures
        rat_le(rat_zero(), rat_div(a, d)),
{
    lemma_rat_div_le_nonneg_denom(rat_zero(), a, d);
    lemma_rat_div_zero_num(d);
    lemma_rat_eq_le_congr(rat_div(rat_zero(), d), rat_zero(), rat_div(a, d), rat_div(a, d));
}

pub proof fn lemma_rat_mul_neg_one(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_eq(rat_mul(rat_from_int(-1), a), rat_neg(a)),
        rat_eq(rat_mul(a, rat_from_int(-1)), rat_neg(a)),
{
    reveal(rat_mul);
    reveal(rat_neg);
    reveal(rat_eq);
    lemma_mul_unary_negation(1int, a.num);
    lemma_mul_is_commutative(a.num, -1int);
    lemma_mul_basics(a.num);
    lemma_mul_basics(a.den as int);
}

pub proof fn lemma_rat_abs_idempotent(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_eq(rat_abs(rat_abs(a)), rat_abs(a)),
{
    lemma_rat_abs_props(a, a);
    lemma_rat_abs_sign(rat_abs(a));
}

pub proof fn lemma_rat_neg_congr(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_eq(a, b),
    ensures
        rat_eq(rat_neg(a), rat_neg(b)),
{
    reveal(rat_neg);
    reveal(rat_eq);
    lemma_mul_unary_negation(a.num, b.den as int);
    lemma_mul_unary_negation(b.num, a.den as int);
}

pub proof fn lemma_rat_max_comm(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_max(a, b), rat_max(b, a)),
{
    lemma_rat_order_props(a, b);
    if rat_le(a, b) && rat_le(b, a) {
        lemma_rat_le_antisym(a, b);
    }
}

pub proof fn lemma_rat_min_comm(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_min(a, b), rat_min(b, a)),
{
    lemma_rat_order_props(a, b);
    if rat_le(a, b) && rat_le(b, a) {
        lemma_rat_le_antisym(a, b);
    }
}

pub proof fn lemma_rat_max_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
    ensures
        rat_eq(rat_max(a1, b1), rat_max(a2, b2)),
{
    lemma_rat_eq_le_congr(a1, a2, b1, b2);
}

pub proof fn lemma_rat_min_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
    ensures
        rat_eq(rat_min(a1, b1), rat_min(a2, b2)),
{
    lemma_rat_eq_le_congr(a1, a2, b1, b2);
}

pub proof fn lemma_rat_add_zero_to_neg(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_eq(rat_add(a, b), rat_zero()),
    ensures
        rat_eq(a, rat_neg(b)),
{
    lemma_rat_neg_props(b, b);
    lemma_rat_add_congr(rat_add(a, b), rat_zero(), rat_neg(b), rat_neg(b));
    lemma_rat_add_assoc(a, b, rat_neg(b));
    lemma_rat_add_congr(a, a, rat_add(b, rat_neg(b)), rat_zero());
    lemma_rat_add_zero(a);
    lemma_rat_add_zero(rat_neg(b));
    lemma_rat_eq_sym(rat_add(a, rat_zero()), a);
    lemma_rat_eq_sym(rat_add(a, rat_add(b, rat_neg(b))), rat_add(a, rat_zero()));
    lemma_rat_eq_sym(rat_add(rat_add(a, b), rat_neg(b)), rat_add(a, rat_add(b, rat_neg(b))));
    lemma_rat_eq_trans(a, rat_add(a, rat_zero()), rat_add(a, rat_add(b, rat_neg(b))));
    lemma_rat_eq_trans(a, rat_add(a, rat_add(b, rat_neg(b))), rat_add(rat_add(a, b), rat_neg(b)));
    lemma_rat_eq_trans(a, rat_add(rat_add(a, b), rat_neg(b)), rat_add(rat_zero(), rat_neg(b)));
    lemma_rat_eq_trans(a, rat_add(rat_zero(), rat_neg(b)), rat_neg(b));
}

// ============================================================================
// 2. Checked `CoreRat` Operations with Verified Runtime GCD Reduction
// ============================================================================
fn gcd_u128_step(a_in: u128, b_in: u128) -> (g: u128)
    ensures
        g >= 1,
{
    let mut a: u128 = a_in;
    let mut b: u128 = b_in;
    while b != 0
        decreases b,
    {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

/// Reduces `num / den` (`den > 0`) by their Euclidean GCD with verified divisibility checks.
pub(super) fn core_rat_reduce(num: i128, den: u128) -> (res: CoreRat)
    requires
        den > 0,
    ensures
        core_rat_wf(res),
        rat_eq(core_rat_to_spec(res), SpecRat { num: num as int, den: den as nat }),
{
    if num == 0 {
        let z = CoreRat { num: 0, den: 1 };
        proof {
            reveal(rat_eq);
            lemma_mul_basics(den as int);
        }
        return z;
    }
    if num == i128::MIN {
        return CoreRat { num, den };
    }
    let abs_num: u128 = if num >= 0 {
        num as u128
    } else {
        (-num) as u128
    };
    let g = gcd_u128_step(abs_num, den);
    if g > 1 && g <= i128::MAX as u128 {
        let g_i = g as i128;
        let qn = num / g_i;
        let qd = den / g;
        if qd > 0 {
            if let (Some(cn), Some(cd)) = (qn.checked_mul(g_i), qd.checked_mul(g)) {
                if cn == num && cd == den {
                    let res = CoreRat { num: qn, den: qd };
                    proof {
                        reveal(rat_eq);
                        lemma_mul_is_associative(qn as int, qd as int, g as int);
                        lemma_mul_is_commutative(qd as int, g as int);
                        lemma_mul_is_associative(qn as int, g as int, qd as int);
                    }
                    return res;
                }
            }
        }
    }
    CoreRat { num, den }
}

/// Total checked rational constructor reducing `num / den` by their Euclidean GCD; fails closed
/// to `None` when `den == 0`.
pub fn core_rat_try_reduce(num: i128, den: u128) -> (res: Option<CoreRat>)
    ensures
        match res {
            Some(r) => den > 0 && core_rat_wf(r) && rat_eq(
                core_rat_to_spec(r),
                SpecRat { num: num as int, den: den as nat },
            ),
            None => den == 0,
        },
{
    if den == 0 {
        return None;
    }
    Some(core_rat_reduce(num, den))
}

pub(super) fn core_rat_neg(a: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && rat_eq(core_rat_to_spec(r), rat_neg(core_rat_to_spec(a))),
            None => true,
        },
{
    if a.num == i128::MIN {
        return None;
    }
    let n = -a.num;
    let r = CoreRat { num: n, den: a.den };
    proof {
        reveal(rat_neg);
        reveal(rat_eq);
    }
    Some(r)
}

pub(super) fn core_rat_abs(a: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && rat_eq(core_rat_to_spec(r), rat_abs(core_rat_to_spec(a)))
                && rat_le(rat_zero(), core_rat_to_spec(r)),
            None => true,
        },
{
    if a.num >= 0 {
        proof {
            reveal(rat_abs);
            reveal(rat_eq);
            reveal(rat_le);
            lemma_mul_basics(a.den as int);
        }
        Some(a)
    } else {
        if a.num == i128::MIN {
            return None;
        }
        let n = -a.num;
        let r = CoreRat { num: n, den: a.den };
        proof {
            reveal(rat_abs);
            reveal(rat_eq);
            reveal(rat_le);
            lemma_mul_basics(a.den as int);
        }
        Some(r)
    }
}

pub(super) fn core_rat_add(a: CoreRat, b: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
        core_rat_wf(b),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && rat_eq(
                core_rat_to_spec(r),
                rat_add(core_rat_to_spec(a), core_rat_to_spec(b)),
            ),
            None => true,
        },
{
    let g_raw = gcd_u128_step(a.den, b.den);
    let (g, ad_r, bd_r) = {
        let q_a = a.den / g_raw;
        let q_b = b.den / g_raw;
        if q_a > 0 && q_b > 0 && q_a.checked_mul(g_raw) == Some(a.den) && q_b.checked_mul(g_raw)
            == Some(b.den) {
            (g_raw, q_a, q_b)
        } else {
            (1u128, a.den, b.den)
        }
    };
    let den_u = match ad_r.checked_mul(b.den) {
        Some(v) if v > 0 && v <= i128::MAX as u128 => v,
        _ => return None,
    };
    if ad_r > i128::MAX as u128 || bd_r > i128::MAX as u128 {
        return None;
    }
    let ad_i = ad_r as i128;
    let bd_i = bd_r as i128;
    let t1 = match a.num.checked_mul(bd_i) {
        Some(v) => v,
        None => return None,
    };
    let t2 = match b.num.checked_mul(ad_i) {
        Some(v) => v,
        None => return None,
    };
    let num = match t1.checked_add(t2) {
        Some(v) => v,
        None => return None,
    };
    let res = core_rat_reduce(num, den_u);
    proof {
        let raw = SpecRat { num: num as int, den: den_u as nat };
        let spec_sum = rat_add(core_rat_to_spec(a), core_rat_to_spec(b));
        assert(rat_eq(raw, spec_sum)) by {
            reveal(rat_eq);
            reveal(rat_add);
            // `a.den == ad_r * g`, `b.den == bd_r * g`, `den_u == ad_r * b.den`.
            // Show `spec_sum.num == raw.num * g` and `spec_sum.den == raw.den * g`!
            lemma_mul_is_associative(a.num as int, bd_r as int, g as int);
            lemma_mul_is_associative(b.num as int, ad_r as int, g as int);
            lemma_mul_is_distributive_add_other_way(g as int, t1 as int, t2 as int);
            assert(spec_sum.num == (num as int) * (g as int));
            lemma_mul_is_associative(ad_r as int, g as int, b.den as int);
            lemma_mul_is_commutative(g as int, b.den as int);
            lemma_mul_is_associative(ad_r as int, b.den as int, g as int);
            assert(spec_sum.den as int == (den_u as int) * (g as int));
            lemma_mul_is_associative(num as int, den_u as int, g as int);
            lemma_mul_is_commutative(den_u as int, g as int);
            lemma_mul_is_associative(num as int, g as int, den_u as int);
        }
        lemma_rat_eq_trans(core_rat_to_spec(res), raw, spec_sum);
    }
    Some(res)
}

pub(super) fn core_rat_sub(a: CoreRat, b: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
        core_rat_wf(b),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && rat_eq(
                core_rat_to_spec(r),
                rat_sub(core_rat_to_spec(a), core_rat_to_spec(b)),
            ),
            None => true,
        },
{
    let nb = match core_rat_neg(b) {
        Some(v) => v,
        None => return None,
    };
    let r = match core_rat_add(a, nb) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_add_congr(
            core_rat_to_spec(a),
            core_rat_to_spec(a),
            core_rat_to_spec(nb),
            rat_neg(core_rat_to_spec(b)),
        );
        lemma_rat_sub_as_add_neg(core_rat_to_spec(a), core_rat_to_spec(b));
        lemma_rat_eq_sym(
            rat_sub(core_rat_to_spec(a), core_rat_to_spec(b)),
            rat_add(core_rat_to_spec(a), rat_neg(core_rat_to_spec(b))),
        );
        lemma_rat_eq_trans(
            core_rat_to_spec(r),
            rat_add(core_rat_to_spec(a), core_rat_to_spec(nb)),
            rat_add(core_rat_to_spec(a), rat_neg(core_rat_to_spec(b))),
        );
        lemma_rat_eq_trans(
            core_rat_to_spec(r),
            rat_add(core_rat_to_spec(a), rat_neg(core_rat_to_spec(b))),
            rat_sub(core_rat_to_spec(a), core_rat_to_spec(b)),
        );
    }
    Some(r)
}

pub(super) fn core_rat_mul(a: CoreRat, b: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
        core_rat_wf(b),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && rat_eq(
                core_rat_to_spec(r),
                rat_mul(core_rat_to_spec(a), core_rat_to_spec(b)),
            ),
            None => true,
        },
{
    if a.num == 0 || b.num == 0 {
        let z = core_rat_zero();
        proof {
            reveal(rat_mul);
            reveal(rat_eq);
            lemma_mul_basics(a.num as int);
            lemma_mul_basics(b.num as int);
            lemma_mul_basics((a.den as int) * (b.den as int));
        }
        return Some(z);
    }
    let ar = core_rat_reduce(a.num, a.den);
    let br = core_rat_reduce(b.num, b.den);
    let num = match ar.num.checked_mul(br.num) {
        Some(v) => v,
        None => return None,
    };
    let den = match ar.den.checked_mul(br.den) {
        Some(v) if v > 0 && v <= i128::MAX as u128 => v,
        _ => return None,
    };
    let res = core_rat_reduce(num, den);
    proof {
        let raw = SpecRat { num: num as int, den: den as nat };
        assert(raw == rat_mul(core_rat_to_spec(ar), core_rat_to_spec(br))) by {
            reveal(rat_mul);
        }
        lemma_rat_mul_congr(
            core_rat_to_spec(ar),
            core_rat_to_spec(a),
            core_rat_to_spec(br),
            core_rat_to_spec(b),
        );
        lemma_rat_eq_trans(
            core_rat_to_spec(res),
            raw,
            rat_mul(core_rat_to_spec(a), core_rat_to_spec(b)),
        );
    }
    Some(res)
}

pub(super) fn core_rat_div(a: CoreRat, b: CoreRat) -> (res: Option<CoreRat>)
    requires
        core_rat_wf(a),
        core_rat_wf(b),
    ensures
        match res {
            Some(r) => core_rat_wf(r) && !rat_eq(core_rat_to_spec(b), rat_zero()) && rat_eq(
                core_rat_to_spec(r),
                rat_div(core_rat_to_spec(a), core_rat_to_spec(b)),
            ),
            None => true,
        },
{
    if b.num == 0 || b.num == i128::MIN || b.den > i128::MAX as u128 {
        return None;
    }
    let inv = if b.num > 0 {
        CoreRat { num: b.den as i128, den: b.num as u128 }
    } else {
        let bd_i = b.den as i128;
        let neg_bd = -bd_i;
        CoreRat { num: neg_bd, den: (-b.num) as u128 }
    };
    let res = match core_rat_mul(a, inv) {
        Some(v) => v,
        None => return None,
    };
    proof {
        lemma_rat_nonzero_iff(core_rat_to_spec(b));
        lemma_rat_div_wf(core_rat_to_spec(a), core_rat_to_spec(b));
        assert(rat_eq(
            rat_mul(core_rat_to_spec(a), core_rat_to_spec(inv)),
            rat_div(core_rat_to_spec(a), core_rat_to_spec(b)),
        )) by {
            reveal(rat_mul);
            reveal(rat_div);
            reveal(rat_eq);
            if b.num < 0 {
                lemma_mul_unary_negation(a.num as int, b.den as int);
                lemma_mul_is_commutative(-(a.num as int), b.den as int);
                lemma_mul_is_commutative(a.num as int, -(b.den as int));
                lemma_mul_unary_negation(b.den as int, a.num as int);
            }
        }
        lemma_rat_eq_trans(
            core_rat_to_spec(res),
            rat_mul(core_rat_to_spec(a), core_rat_to_spec(inv)),
            rat_div(core_rat_to_spec(a), core_rat_to_spec(b)),
        );
    }
    Some(res)
}

pub(super) fn core_rat_le(a: CoreRat, b: CoreRat) -> (res: Option<bool>)
    requires
        core_rat_wf(a),
        core_rat_wf(b),
    ensures
        match res {
            Some(le) => le <==> rat_le(core_rat_to_spec(a), core_rat_to_spec(b)),
            None => true,
        },
{
    if a.den > i128::MAX as u128 || b.den > i128::MAX as u128 {
        return None;
    }
    let lhs = match a.num.checked_mul(b.den as i128) {
        Some(v) => v,
        None => return None,
    };
    let rhs = match b.num.checked_mul(a.den as i128) {
        Some(v) => v,
        None => return None,
    };
    proof {
        reveal(rat_le);
    }
    Some(lhs <= rhs)
}

// ============================================================================
// 3. `CoreMathExpr` AST and Abstract Mathematical Semantics (`MathEnv`)
// ============================================================================
/// Unary mathematical operator in [`CoreMathExpr`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CoreUnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Exp2,
    Sigmoid,
    Silu,
    Log,
    Cos,
    Sin,
    Rsqrt,
    /// Flattened buffer read at a symbolic index.
    Load(u32),
    Cast(u32),
    /// Predicate on a signed difference, identified by its comparison kind.
    Cmp(u32),
    OpaqueNonneg(u32),
    OpaqueAbsBounded(u32),
    OpaqueSigned(u32),
}

/// Binary mathematical operator in [`CoreMathExpr`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CoreBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

/// Core algebraic expression tree over exact rationals, symbolic atoms, transcendental unary ops,
/// branch guards, and bounded integer-indexed reductions.
#[derive(PartialEq, Eq, Debug)]
pub enum CoreMathExpr {
    Const(CoreRat),
    Atom(u32),
    Unary(CoreUnaryOp, Box<CoreMathExpr>),
    Binary(CoreBinOp, Box<CoreMathExpr>, Box<CoreMathExpr>),
    Fma(Box<CoreMathExpr>, Box<CoreMathExpr>, Box<CoreMathExpr>),
    Ite(u32, Box<CoreMathExpr>, Box<CoreMathExpr>),
    ReduceSum { var_id: u32, lo: i64, hi: i64, body: Box<CoreMathExpr> },
    ReduceMax { var_id: u32, lo: i64, hi: i64, body: Box<CoreMathExpr> },
    ReduceMin { var_id: u32, lo: i64, hi: i64, body: Box<CoreMathExpr> },
}

/// Abstract mathematical interpretation of atoms, branch conditions, and transcendental functions.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct MathEnv {
    pub atom_val: spec_fn(u32) -> SpecRat,
    pub cond_val: spec_fn(u32, Seq<(u32, int)>) -> bool,
    pub bound_stack: Seq<(u32, int)>,
    pub tensor_fn: spec_fn(CoreUnaryOp, SpecRat) -> SpecRat,
    pub sqrt_fn: spec_fn(SpecRat) -> SpecRat,
    pub exp_fn: spec_fn(SpecRat) -> SpecRat,
    pub exp2_fn: spec_fn(SpecRat) -> SpecRat,
    pub sigmoid_fn: spec_fn(SpecRat) -> SpecRat,
    pub silu_fn: spec_fn(SpecRat) -> SpecRat,
    pub opaque_nonneg_fn: spec_fn(u32, SpecRat) -> SpecRat,
    pub opaque_abs_bounded_fn: spec_fn(u32, SpecRat) -> SpecRat,
    pub opaque_signed_fn: spec_fn(u32, SpecRat) -> SpecRat,
    pub log2e: SpecRat,
}

/// Extends `env` by binding loop variable `var_id` to integer iteration `val`.
pub open spec fn env_bind(env: MathEnv, var_id: u32, val: int) -> MathEnv {
    MathEnv {
        atom_val: |id: u32|
            if id == var_id {
                rat_from_int(val)
            } else {
                (env.atom_val)(id)
            },
        cond_val: env.cond_val,
        bound_stack: env.bound_stack.push((var_id, val)),
        tensor_fn: env.tensor_fn,
        sqrt_fn: env.sqrt_fn,
        exp_fn: env.exp_fn,
        exp2_fn: env.exp2_fn,
        sigmoid_fn: env.sigmoid_fn,
        silu_fn: env.silu_fn,
        opaque_nonneg_fn: env.opaque_nonneg_fn,
        opaque_abs_bounded_fn: env.opaque_abs_bounded_fn,
        opaque_signed_fn: env.opaque_signed_fn,
        log2e: env.log2e,
    }
}

/// Mathematical laws satisfied by a well-formed [`MathEnv`] (opaque to prevent solver quantifier
/// saturation; accessed via focused extractor lemmas below).
#[verifier::opaque]
pub open spec fn math_env_wf(env: MathEnv) -> bool {
    (forall|op: CoreUnaryOp, x: SpecRat| rat_wf(x) ==> rat_wf(#[trigger] (env.tensor_fn)(op, x)))
        && (forall|op: CoreUnaryOp, x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.tensor_fn)(op, x),
            #[trigger] (env.tensor_fn)(op, y),
        )) && (forall|x: SpecRat|
        rat_wf(x) && rat_le(rat_zero(), x) && !rat_eq((env.sqrt_fn)(x), rat_zero()) ==> rat_eq(
            #[trigger] (env.tensor_fn)(CoreUnaryOp::Rsqrt, x),
            rat_div(rat_one(), (env.sqrt_fn)(x)),
        )) && (forall|id: u32| rat_wf(#[trigger] (env.atom_val)(id))) && rat_wf(env.log2e)
        && rat_lt(rat_zero(), env.log2e) && rat_eq((env.atom_val)(CORE_LOG2E_ATOM_ID), env.log2e)
        && (forall|x: SpecRat|
        rat_wf(x) && rat_le(rat_zero(), x) ==> rat_wf(#[trigger] (env.sqrt_fn)(x)) && rat_le(
            rat_zero(),
            (env.sqrt_fn)(x),
        )) && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_le(rat_zero(), x) && rat_le(x, y) ==> rat_le(
            #[trigger] (env.sqrt_fn)(x),
            #[trigger] (env.sqrt_fn)(y),
        )) && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_le(rat_zero(), x) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.sqrt_fn)(x),
            #[trigger] (env.sqrt_fn)(y),
        )) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.exp_fn)(x)) && rat_lt(rat_zero(), (env.exp_fn)(x)))
        && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.exp_fn)(x),
            #[trigger] (env.exp_fn)(y),
        )) && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) ==> rat_eq(
            #[trigger] (env.exp_fn)(rat_add(x, y)),
            rat_mul((env.exp_fn)(x), (env.exp_fn)(y)),
        )) && rat_eq((env.exp_fn)(rat_zero()), rat_one()) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.exp2_fn)(x)) && rat_lt(rat_zero(), (env.exp2_fn)(x)))
        && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.exp2_fn)(x),
            #[trigger] (env.exp2_fn)(y),
        )) && rat_eq((env.exp2_fn)(rat_zero()), rat_one()) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_eq(#[trigger] (env.exp2_fn)(rat_mul(x, env.log2e)), (env.exp_fn)(x))) && (
    forall|x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.sigmoid_fn)(x)) && rat_le(
            rat_zero(),
            (env.sigmoid_fn)(x),
        )) && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.sigmoid_fn)(x),
            #[trigger] (env.sigmoid_fn)(y),
        )) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_eq(
            rat_div(rat_one(), rat_add(rat_one(), (env.exp_fn)(rat_neg(x)))),
            #[trigger] (env.sigmoid_fn)(x),
        )) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.silu_fn)(x)) && rat_le(
            rat_abs((env.silu_fn)(x)),
            rat_abs(x),
        )) && (forall|x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.silu_fn)(x),
            #[trigger] (env.silu_fn)(y),
        )) && (forall|x: SpecRat|
        rat_wf(x) ==> rat_eq(rat_mul(x, (env.sigmoid_fn)(x)), #[trigger] (env.silu_fn)(x))) && (
    forall|x: SpecRat|
        rat_wf(x) ==> rat_eq(
            rat_div(x, rat_add(rat_one(), (env.exp_fn)(rat_neg(x)))),
            #[trigger] (env.silu_fn)(x),
        )) && (forall|id: u32, x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.opaque_nonneg_fn)(id, x)) && rat_le(
            rat_zero(),
            (env.opaque_nonneg_fn)(id, x),
        )) && (forall|id: u32, x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.opaque_nonneg_fn)(id, x),
            #[trigger] (env.opaque_nonneg_fn)(id, y),
        )) && (forall|id: u32, x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.opaque_abs_bounded_fn)(id, x)) && rat_le(
            rat_abs((env.opaque_abs_bounded_fn)(id, x)),
            rat_one(),
        )) && (forall|id: u32, x: SpecRat, y: SpecRat|
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.opaque_abs_bounded_fn)(id, x),
            #[trigger] (env.opaque_abs_bounded_fn)(id, y),
        )) && (forall|id: u32, x: SpecRat|
        rat_wf(x) ==> rat_wf(#[trigger] (env.opaque_signed_fn)(id, x))) && (forall|
        id: u32,
        x: SpecRat,
        y: SpecRat,
    |
        rat_wf(x) && rat_wf(y) && rat_eq(x, y) ==> rat_eq(
            #[trigger] (env.opaque_signed_fn)(id, x),
            #[trigger] (env.opaque_signed_fn)(id, y),
        ))
}

pub proof fn lemma_env_atom_wf(env: MathEnv, id: u32)
    requires
        math_env_wf(env),
    ensures
        rat_wf((env.atom_val)(id)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_log2e(env: MathEnv)
    requires
        math_env_wf(env),
    ensures
        rat_wf(env.log2e),
        rat_lt(rat_zero(), env.log2e),
        rat_le(rat_zero(), env.log2e),
        rat_eq((env.atom_val)(CORE_LOG2E_ATOM_ID), env.log2e),
{
    reveal(math_env_wf);
    lemma_rat_order_props(rat_zero(), env.log2e);
}

pub proof fn lemma_env_bind_wf(env: MathEnv, var_id: u32, val: int)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
    ensures
        math_env_wf(env_bind(env, var_id, val)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_sqrt_props(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
        rat_le(rat_zero(), x),
    ensures
        rat_wf((env.sqrt_fn)(x)),
        rat_le(rat_zero(), (env.sqrt_fn)(x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_sqrt_mono(env: MathEnv, x: SpecRat, y: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
        rat_wf(y),
        rat_le(rat_zero(), x),
        rat_le(x, y),
    ensures
        rat_le((env.sqrt_fn)(x), (env.sqrt_fn)(y)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_exp_props(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.exp_fn)(x)),
        rat_lt(rat_zero(), (env.exp_fn)(x)),
        rat_le(rat_zero(), (env.exp_fn)(x)),
{
    reveal(math_env_wf);
    lemma_rat_order_props(rat_zero(), (env.exp_fn)(x));
}

pub proof fn lemma_env_exp_zero(env: MathEnv)
    requires
        math_env_wf(env),
    ensures
        rat_eq((env.exp_fn)(rat_zero()), rat_one()),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_exp2_props(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.exp2_fn)(x)),
        rat_lt(rat_zero(), (env.exp2_fn)(x)),
        rat_le(rat_zero(), (env.exp2_fn)(x)),
{
    reveal(math_env_wf);
    lemma_rat_order_props(rat_zero(), (env.exp2_fn)(x));
}

pub proof fn lemma_env_exp2_zero(env: MathEnv)
    requires
        math_env_wf(env),
    ensures
        rat_eq((env.exp2_fn)(rat_zero()), rat_one()),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_exp2_log2e(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_eq((env.exp2_fn)(rat_mul(x, env.log2e)), (env.exp_fn)(x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_sigmoid_props(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.sigmoid_fn)(x)),
        rat_le(rat_zero(), (env.sigmoid_fn)(x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_sigmoid_def(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        !rat_eq(rat_add(rat_one(), (env.exp_fn)(rat_neg(x))), rat_zero()),
        rat_eq(
            rat_div(rat_one(), rat_add(rat_one(), (env.exp_fn)(rat_neg(x)))),
            (env.sigmoid_fn)(x),
        ),
{
    reveal(math_env_wf);
    let ex = (env.exp_fn)(rat_neg(x));
    lemma_rat_order_props(rat_zero(), ex);
    lemma_rat_from_int_order(0, 1);
    lemma_rat_add_le_compat(rat_one(), rat_one(), rat_zero(), ex);
    lemma_rat_add_zero(rat_one());
    lemma_rat_le_trans(rat_one(), rat_add(rat_one(), rat_zero()), rat_add(rat_one(), ex));
    lemma_rat_order_props(rat_zero(), rat_add(rat_one(), ex));
    if rat_eq(rat_add(rat_one(), ex), rat_zero()) {
        lemma_rat_le_trans(rat_one(), rat_add(rat_one(), ex), rat_zero());
        assert(false);
    }
}

pub proof fn lemma_env_silu_props(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.silu_fn)(x)),
        rat_le(rat_abs((env.silu_fn)(x)), rat_abs(x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_silu_mul_sigmoid(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_eq(rat_mul(x, (env.sigmoid_fn)(x)), (env.silu_fn)(x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_silu_div_exp(env: MathEnv, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        !rat_eq(rat_add(rat_one(), (env.exp_fn)(rat_neg(x))), rat_zero()),
        rat_eq(rat_div(x, rat_add(rat_one(), (env.exp_fn)(rat_neg(x)))), (env.silu_fn)(x)),
{
    lemma_env_sigmoid_def(env, x);
    reveal(math_env_wf);
}

pub proof fn lemma_env_opaque_nonneg_props(env: MathEnv, id: u32, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.opaque_nonneg_fn)(id, x)),
        rat_le(rat_zero(), (env.opaque_nonneg_fn)(id, x)),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_opaque_abs_bounded_props(env: MathEnv, id: u32, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.opaque_abs_bounded_fn)(id, x)),
        rat_le(rat_abs((env.opaque_abs_bounded_fn)(id, x)), rat_one()),
{
    reveal(math_env_wf);
}

pub proof fn lemma_env_opaque_signed_props(env: MathEnv, id: u32, x: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
    ensures
        rat_wf((env.opaque_signed_fn)(id, x)),
{
    reveal(math_env_wf);
}

pub open spec fn eval_unary_op(op: CoreUnaryOp, x: SpecRat, env: MathEnv) -> SpecRat {
    match op {
        CoreUnaryOp::Neg => rat_neg(x),
        CoreUnaryOp::Abs => rat_abs(x),
        CoreUnaryOp::Sqrt => (env.sqrt_fn)(x),
        CoreUnaryOp::Exp => (env.exp_fn)(x),
        CoreUnaryOp::Exp2 => (env.exp2_fn)(x),
        CoreUnaryOp::Sigmoid => (env.sigmoid_fn)(x),
        CoreUnaryOp::Silu => (env.silu_fn)(x),
        CoreUnaryOp::Log
        | CoreUnaryOp::Cos
        | CoreUnaryOp::Sin
        | CoreUnaryOp::Rsqrt
        | CoreUnaryOp::Load(_)
        | CoreUnaryOp::Cast(_)
        | CoreUnaryOp::Cmp(_) => (env.tensor_fn)(op, x),
        CoreUnaryOp::OpaqueNonneg(id) => (env.opaque_nonneg_fn)(id, x),
        CoreUnaryOp::OpaqueAbsBounded(id) => (env.opaque_abs_bounded_fn)(id, x),
        CoreUnaryOp::OpaqueSigned(id) => (env.opaque_signed_fn)(id, x),
    }
}

pub proof fn lemma_env_unary_congr(env: MathEnv, op: CoreUnaryOp, x: SpecRat, y: SpecRat)
    requires
        math_env_wf(env),
        rat_wf(x),
        rat_wf(y),
        rat_eq(x, y),
        matches!(op, CoreUnaryOp::Sqrt) ==> rat_le(rat_zero(), x),
    ensures
        rat_wf(eval_unary_op(op, x, env)),
        rat_wf(eval_unary_op(op, y, env)),
        rat_eq(eval_unary_op(op, x, env), eval_unary_op(op, y, env)),
{
    reveal(math_env_wf);
    match op {
        CoreUnaryOp::Neg => {
            lemma_rat_neg_congr(x, y);
        },
        CoreUnaryOp::Abs => {
            lemma_rat_abs_congr(x, y);
        },
        CoreUnaryOp::Sqrt => {
            lemma_rat_eq_le_congr(rat_zero(), rat_zero(), x, y);
        },
        CoreUnaryOp::Exp
        | CoreUnaryOp::Exp2
        | CoreUnaryOp::Sigmoid
        | CoreUnaryOp::Silu
        | CoreUnaryOp::Log
        | CoreUnaryOp::Cos
        | CoreUnaryOp::Sin
        | CoreUnaryOp::Rsqrt
        | CoreUnaryOp::Load(_)
        | CoreUnaryOp::Cast(_)
        | CoreUnaryOp::Cmp(_)
        | CoreUnaryOp::OpaqueNonneg(_)
        | CoreUnaryOp::OpaqueAbsBounded(_)
        | CoreUnaryOp::OpaqueSigned(_) => {},
    }
}

pub open spec fn eval_bin_op(op: CoreBinOp, l: SpecRat, r: SpecRat) -> SpecRat {
    match op {
        CoreBinOp::Add => rat_add(l, r),
        CoreBinOp::Sub => rat_sub(l, r),
        CoreBinOp::Mul => rat_mul(l, r),
        CoreBinOp::Div => rat_div(l, r),
        CoreBinOp::Max => rat_max(l, r),
        CoreBinOp::Min => rat_min(l, r),
    }
}

/// Evaluates `ReduceSum { var_id, lo, hi, body }` over integer range `[lo, hi)`.
pub open spec fn eval_reduce_sum(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
) -> SpecRat
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo {
        rat_zero()
    } else {
        rat_add(
            eval_reduce_sum(var_id, lo, hi - 1, body, env),
            eval_math(&body, env_bind(env, var_id, hi - 1)),
        )
    }
}

/// Evaluates `ReduceMax { var_id, lo, hi, body }` over non-empty integer range `[lo, hi)`.
pub open spec fn eval_reduce_max(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
) -> SpecRat
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        eval_math(&body, env_bind(env, var_id, lo))
    } else {
        rat_max(
            eval_reduce_max(var_id, lo, hi - 1, body, env),
            eval_math(&body, env_bind(env, var_id, hi - 1)),
        )
    }
}

/// Evaluates `ReduceMin { var_id, lo, hi, body }` over non-empty integer range `[lo, hi)`.
pub open spec fn eval_reduce_min(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env: MathEnv,
) -> SpecRat
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        eval_math(&body, env_bind(env, var_id, lo))
    } else {
        rat_min(
            eval_reduce_min(var_id, lo, hi - 1, body, env),
            eval_math(&body, env_bind(env, var_id, hi - 1)),
        )
    }
}

/// Evaluates a [`CoreMathExpr`] to an exact [`SpecRat`] under `env`.
pub open spec fn eval_math(e: &CoreMathExpr, env: MathEnv) -> SpecRat
    decreases *e, 0nat,
{
    match *e {
        CoreMathExpr::Const(r) => core_rat_to_spec(r),
        CoreMathExpr::Atom(id) => (env.atom_val)(id),
        CoreMathExpr::Unary(op, b) => eval_unary_op(op, eval_math(&*b, env), env),
        CoreMathExpr::Binary(op, l, r) => eval_bin_op(op, eval_math(&*l, env), eval_math(&*r, env)),
        CoreMathExpr::Fma(a, b, c) => rat_add(
            rat_mul(eval_math(&*a, env), eval_math(&*b, env)),
            eval_math(&*c, env),
        ),
        CoreMathExpr::Ite(cid, t, f) => if (env.cond_val)(cid, env.bound_stack) {
            eval_math(&*t, env)
        } else {
            eval_math(&*f, env)
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => eval_reduce_sum(
            var_id,
            lo as int,
            hi as int,
            *body,
            env,
        ),
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => eval_reduce_max(
            var_id,
            lo as int,
            hi as int,
            *body,
            env,
        ),
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => eval_reduce_min(
            var_id,
            lo as int,
            hi as int,
            *body,
            env,
        ),
    }
}

/// Domain well-formedness predicate for [`CoreMathExpr`] under `env`:
/// - Every `Const(r)` has `r.den > 0`.
/// - Every `Unary(Sqrt, x)` has `eval_math(x, env) >= 0`.
/// - Every `Binary(Div, l, r)` has nonzero denominator `!rat_eq(eval_math(r, env), rat_zero())`.
/// - Every `ReduceMax`/`ReduceMin` is non-empty (`lo < hi`); `ReduceSum` allows empty ranges
///   (`lo >= hi`, evaluating to `0`), and no reduction binds `CORE_LOG2E_ATOM_ID`.
pub open spec fn expr_wf(e: &CoreMathExpr, env: MathEnv) -> bool
    decreases *e,
{
    match *e {
        CoreMathExpr::Const(r) => core_rat_wf(r),
        CoreMathExpr::Atom(_) => true,
        CoreMathExpr::Unary(op, b) => expr_wf(&*b, env) && (matches!(op, CoreUnaryOp::Sqrt)
            ==> rat_le(rat_zero(), eval_math(&*b, env))),
        CoreMathExpr::Binary(op, l, r) => expr_wf(&*l, env) && expr_wf(&*r, env) && (
        matches!(
            op,
            CoreBinOp::Div,
        ) ==> !rat_eq(
            eval_math(&*r, env),
            rat_zero(),
        )),
        CoreMathExpr::Fma(a, b, c) => expr_wf(&*a, env) && expr_wf(&*b, env) && expr_wf(&*c, env),
        CoreMathExpr::Ite(_, t, f) => expr_wf(&*t, env) && expr_wf(&*f, env),
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => var_id != CORE_LOG2E_ATOM_ID && (forall|
            i: int,
        |
            (lo as int) <= i < (hi as int) ==> expr_wf(
                &*body,
                #[trigger] env_bind(env, var_id, i),
            )),
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => var_id != CORE_LOG2E_ATOM_ID && lo < hi
            && (forall|i: int|
            (lo as int) <= i < (hi as int) ==> expr_wf(
                &*body,
                #[trigger] env_bind(env, var_id, i),
            )),
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => var_id != CORE_LOG2E_ATOM_ID && lo < hi
            && (forall|i: int|
            (lo as int) <= i < (hi as int) ==> expr_wf(
                &*body,
                #[trigger] env_bind(env, var_id, i),
            )),
    }
}

proof fn lemma_eval_reduce_sum_wf(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_sum(var_id, lo, hi, body, env)),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi > lo {
        lemma_eval_reduce_sum_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

proof fn lemma_eval_reduce_max_wf(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_max(var_id, lo, hi, body, env)),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        lemma_env_bind_wf(env, var_id, lo);
        lemma_eval_math_wf(&body, env_bind(env, var_id, lo));
    } else {
        lemma_eval_reduce_max_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

proof fn lemma_eval_reduce_min_wf(var_id: u32, lo: int, hi: int, body: CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        var_id != CORE_LOG2E_ATOM_ID,
        lo < hi,
        forall|i: int| lo <= i < hi ==> expr_wf(&body, #[trigger] env_bind(env, var_id, i)),
    ensures
        rat_wf(eval_reduce_min(var_id, lo, hi, body, env)),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        lemma_env_bind_wf(env, var_id, lo);
        lemma_eval_math_wf(&body, env_bind(env, var_id, lo));
    } else {
        lemma_eval_reduce_min_wf(var_id, lo, hi - 1, body, env);
        lemma_env_bind_wf(env, var_id, hi - 1);
        lemma_eval_math_wf(&body, env_bind(env, var_id, hi - 1));
    }
}

pub proof fn lemma_eval_math_wf(e: &CoreMathExpr, env: MathEnv)
    requires
        math_env_wf(env),
        expr_wf(e, env),
    ensures
        rat_wf(eval_math(e, env)),
    decreases *e, 0nat,
{
    match *e {
        CoreMathExpr::Const(_) => {},
        CoreMathExpr::Atom(id) => {
            lemma_env_atom_wf(env, id);
        },
        CoreMathExpr::Unary(op, b) => {
            lemma_eval_math_wf(&*b, env);
            let x = eval_math(&*b, env);
            match op {
                CoreUnaryOp::Neg | CoreUnaryOp::Abs => {},
                CoreUnaryOp::Sqrt => lemma_env_sqrt_props(env, x),
                CoreUnaryOp::Exp => lemma_env_exp_props(env, x),
                CoreUnaryOp::Exp2 => lemma_env_exp2_props(env, x),
                CoreUnaryOp::Sigmoid => lemma_env_sigmoid_props(env, x),
                CoreUnaryOp::Silu => lemma_env_silu_props(env, x),
                CoreUnaryOp::Log
                | CoreUnaryOp::Cos
                | CoreUnaryOp::Sin
                | CoreUnaryOp::Rsqrt
                | CoreUnaryOp::Load(_)
                | CoreUnaryOp::Cast(_)
                | CoreUnaryOp::Cmp(_) => {
                    reveal(math_env_wf);
                },
                CoreUnaryOp::OpaqueNonneg(id) => lemma_env_opaque_nonneg_props(env, id, x),
                CoreUnaryOp::OpaqueAbsBounded(id) => lemma_env_opaque_abs_bounded_props(env, id, x),
                CoreUnaryOp::OpaqueSigned(id) => lemma_env_opaque_signed_props(env, id, x),
            }
        },
        CoreMathExpr::Binary(op, l, r) => {
            lemma_eval_math_wf(&*l, env);
            lemma_eval_math_wf(&*r, env);
            if matches!(op, CoreBinOp::Div) {
                lemma_rat_div_wf(eval_math(&*l, env), eval_math(&*r, env));
            }
        },
        CoreMathExpr::Fma(a, b, c) => {
            lemma_eval_math_wf(&*a, env);
            lemma_eval_math_wf(&*b, env);
            lemma_eval_math_wf(&*c, env);
        },
        CoreMathExpr::Ite(_, t, f) => {
            lemma_eval_math_wf(&*t, env);
            lemma_eval_math_wf(&*f, env);
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            lemma_eval_reduce_sum_wf(var_id, lo as int, hi as int, *body, env);
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            lemma_eval_reduce_max_wf(var_id, lo as int, hi as int, *body, env);
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            lemma_eval_reduce_min_wf(var_id, lo as int, hi as int, *body, env);
        },
    }
}

// ============================================================================
// 4. Verified Structural Clone, Total-Order Comparator, and Variable Freedom
// ============================================================================
/// Verified structural deep-copy of a [`CoreMathExpr`].
pub fn dup_expr(e: &CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        res == *e,
    decreases *e,
{
    match e {
        CoreMathExpr::Const(r) => CoreMathExpr::Const(*r),
        CoreMathExpr::Atom(id) => CoreMathExpr::Atom(*id),
        CoreMathExpr::Unary(op, b) => CoreMathExpr::Unary(*op, Box::new(dup_expr(b))),
        CoreMathExpr::Binary(op, l, r) => CoreMathExpr::Binary(
            *op,
            Box::new(dup_expr(l)),
            Box::new(dup_expr(r)),
        ),
        CoreMathExpr::Fma(a, b, c) => CoreMathExpr::Fma(
            Box::new(dup_expr(a)),
            Box::new(dup_expr(b)),
            Box::new(dup_expr(c)),
        ),
        CoreMathExpr::Ite(cid, t, f) => CoreMathExpr::Ite(
            *cid,
            Box::new(dup_expr(t)),
            Box::new(dup_expr(f)),
        ),
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => CoreMathExpr::ReduceSum {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(dup_expr(body)),
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => CoreMathExpr::ReduceMax {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(dup_expr(body)),
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => CoreMathExpr::ReduceMin {
            var_id: *var_id,
            lo: *lo,
            hi: *hi,
            body: Box::new(dup_expr(body)),
        },
    }
}

fn cmp_u32(a: u32, b: u32) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

fn cmp_i64(a: i64, b: i64) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

fn cmp_i128(a: i128, b: i128) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

fn cmp_u128(a: u128, b: u128) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    }
}

pub fn cmp_core_rat(a: CoreRat, b: CoreRat) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    let c = cmp_i128(a.num, b.num);
    if c != 0 {
        c
    } else {
        cmp_u128(a.den, b.den)
    }
}

spec fn spec_unary_op_tag(op: CoreUnaryOp) -> u32 {
    match op {
        CoreUnaryOp::Neg => 0,
        CoreUnaryOp::Abs => 1,
        CoreUnaryOp::Sqrt => 2,
        CoreUnaryOp::Exp => 3,
        CoreUnaryOp::Exp2 => 4,
        CoreUnaryOp::Sigmoid => 5,
        CoreUnaryOp::Silu => 6,
        CoreUnaryOp::OpaqueNonneg(_) => 7,
        CoreUnaryOp::OpaqueAbsBounded(_) => 8,
        CoreUnaryOp::OpaqueSigned(_) => 9,
        CoreUnaryOp::Log => 10,
        CoreUnaryOp::Cos => 11,
        CoreUnaryOp::Sin => 12,
        CoreUnaryOp::Rsqrt => 13,
        CoreUnaryOp::Load(_) => 14,
        CoreUnaryOp::Cast(_) => 15,
        CoreUnaryOp::Cmp(_) => 16,
    }
}

fn unary_op_tag(op: CoreUnaryOp) -> (tag: u32)
    ensures
        tag == spec_unary_op_tag(op),
{
    match op {
        CoreUnaryOp::Neg => 0,
        CoreUnaryOp::Abs => 1,
        CoreUnaryOp::Sqrt => 2,
        CoreUnaryOp::Exp => 3,
        CoreUnaryOp::Exp2 => 4,
        CoreUnaryOp::Sigmoid => 5,
        CoreUnaryOp::Silu => 6,
        CoreUnaryOp::OpaqueNonneg(_) => 7,
        CoreUnaryOp::OpaqueAbsBounded(_) => 8,
        CoreUnaryOp::OpaqueSigned(_) => 9,
        CoreUnaryOp::Log => 10,
        CoreUnaryOp::Cos => 11,
        CoreUnaryOp::Sin => 12,
        CoreUnaryOp::Rsqrt => 13,
        CoreUnaryOp::Load(_) => 14,
        CoreUnaryOp::Cast(_) => 15,
        CoreUnaryOp::Cmp(_) => 16,
    }
}

pub fn cmp_unary_op(a: CoreUnaryOp, b: CoreUnaryOp) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    let c = cmp_u32(unary_op_tag(a), unary_op_tag(b));
    if c != 0 {
        return c;
    }
    match (a, b) {
        (CoreUnaryOp::OpaqueNonneg(x), CoreUnaryOp::OpaqueNonneg(y)) => cmp_u32(x, y),
        (CoreUnaryOp::OpaqueAbsBounded(x), CoreUnaryOp::OpaqueAbsBounded(y)) => cmp_u32(x, y),
        (CoreUnaryOp::Load(x), CoreUnaryOp::Load(y)) => cmp_u32(x, y),
        (CoreUnaryOp::Cast(x), CoreUnaryOp::Cast(y)) => cmp_u32(x, y),
        (CoreUnaryOp::Cmp(x), CoreUnaryOp::Cmp(y)) => cmp_u32(x, y),
        (CoreUnaryOp::OpaqueSigned(x), CoreUnaryOp::OpaqueSigned(y)) => cmp_u32(x, y),
        _ => 0,
    }
}

spec fn spec_bin_op_tag(op: CoreBinOp) -> u32 {
    match op {
        CoreBinOp::Add => 0,
        CoreBinOp::Sub => 1,
        CoreBinOp::Mul => 2,
        CoreBinOp::Div => 3,
        CoreBinOp::Max => 4,
        CoreBinOp::Min => 5,
    }
}

fn bin_op_tag(op: CoreBinOp) -> (tag: u32)
    ensures
        tag == spec_bin_op_tag(op),
{
    match op {
        CoreBinOp::Add => 0,
        CoreBinOp::Sub => 1,
        CoreBinOp::Mul => 2,
        CoreBinOp::Div => 3,
        CoreBinOp::Max => 4,
        CoreBinOp::Min => 5,
    }
}

pub fn cmp_bin_op(a: CoreBinOp, b: CoreBinOp) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a == b),
{
    cmp_u32(bin_op_tag(a), bin_op_tag(b))
}

spec fn spec_expr_tag(e: CoreMathExpr) -> u32 {
    match e {
        CoreMathExpr::Const(_) => 0,
        CoreMathExpr::Atom(_) => 1,
        CoreMathExpr::Unary(_, _) => 2,
        CoreMathExpr::Binary(_, _, _) => 3,
        CoreMathExpr::Fma(_, _, _) => 4,
        CoreMathExpr::Ite(_, _, _) => 5,
        CoreMathExpr::ReduceSum { .. } => 6,
        CoreMathExpr::ReduceMax { .. } => 7,
        CoreMathExpr::ReduceMin { .. } => 8,
    }
}

fn expr_tag(e: &CoreMathExpr) -> (tag: u32)
    ensures
        tag == spec_expr_tag(*e),
{
    match e {
        CoreMathExpr::Const(_) => 0,
        CoreMathExpr::Atom(_) => 1,
        CoreMathExpr::Unary(_, _) => 2,
        CoreMathExpr::Binary(_, _, _) => 3,
        CoreMathExpr::Fma(_, _, _) => 4,
        CoreMathExpr::Ite(_, _, _) => 5,
        CoreMathExpr::ReduceSum { .. } => 6,
        CoreMathExpr::ReduceMax { .. } => 7,
        CoreMathExpr::ReduceMin { .. } => 8,
    }
}

/// Deterministic total-order structural comparator on [`CoreMathExpr`] returning `-1` (`<`),
/// `0` (`==`), or `1` (`>`), verified to coincide with structural equality at `0`.
pub fn cmp_core_math_expr(a: &CoreMathExpr, b: &CoreMathExpr) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (*a == *b),
    decreases *a,
{
    let t = cmp_u32(expr_tag(a), expr_tag(b));
    if t != 0 {
        return t;
    }
    match (a, b) {
        (CoreMathExpr::Const(x), CoreMathExpr::Const(y)) => cmp_core_rat(*x, *y),
        (CoreMathExpr::Atom(x), CoreMathExpr::Atom(y)) => cmp_u32(*x, *y),
        (CoreMathExpr::Unary(op1, b1), CoreMathExpr::Unary(op2, b2)) => {
            let c = cmp_unary_op(*op1, *op2);
            if c != 0 {
                c
            } else {
                cmp_core_math_expr(b1, b2)
            }
        },
        (CoreMathExpr::Binary(op1, l1, r1), CoreMathExpr::Binary(op2, l2, r2)) => {
            let c = cmp_bin_op(*op1, *op2);
            if c != 0 {
                return c;
            }
            let cl = cmp_core_math_expr(l1, l2);
            if cl != 0 {
                cl
            } else {
                cmp_core_math_expr(r1, r2)
            }
        },
        (CoreMathExpr::Fma(a1, b1, c1), CoreMathExpr::Fma(a2, b2, c2)) => {
            let ca = cmp_core_math_expr(a1, a2);
            if ca != 0 {
                return ca;
            }
            let cb = cmp_core_math_expr(b1, b2);
            if cb != 0 {
                cb
            } else {
                cmp_core_math_expr(c1, c2)
            }
        },
        (CoreMathExpr::Ite(cid1, t1, f1), CoreMathExpr::Ite(cid2, t2, f2)) => {
            let cc = cmp_u32(*cid1, *cid2);
            if cc != 0 {
                return cc;
            }
            let ct = cmp_core_math_expr(t1, t2);
            if ct != 0 {
                ct
            } else {
                cmp_core_math_expr(f1, f2)
            }
        },
        (
            CoreMathExpr::ReduceSum { var_id: first_var, lo: l1, hi: h1, body: b1 },
            CoreMathExpr::ReduceSum { var_id: second_var, lo: l2, hi: h2, body: b2 },
        )
        | (
            CoreMathExpr::ReduceMax { var_id: first_var, lo: l1, hi: h1, body: b1 },
            CoreMathExpr::ReduceMax { var_id: second_var, lo: l2, hi: h2, body: b2 },
        )
        | (
            CoreMathExpr::ReduceMin { var_id: first_var, lo: l1, hi: h1, body: b1 },
            CoreMathExpr::ReduceMin { var_id: second_var, lo: l2, hi: h2, body: b2 },
        ) => {
            let cv = cmp_u32(*first_var, *second_var);
            if cv != 0 {
                return cv;
            }
            let cl = cmp_i64(*l1, *l2);
            if cl != 0 {
                return cl;
            }
            let ch = cmp_i64(*h1, *h2);
            if ch != 0 {
                return ch;
            }
            cmp_core_math_expr(b1, b2)
        },
        _ => 0,
    }
}

pub fn eq_core_math_expr(a: &CoreMathExpr, b: &CoreMathExpr) -> (eq: bool)
    ensures
        eq <==> (*a == *b),
{
    cmp_core_math_expr(a, b) == 0
}

// ============================================================================
// 5. Loop-Variable Independence (`mentions_var`) and Environment Agreement
// ============================================================================
pub open spec fn spec_has_ite(e: &CoreMathExpr) -> bool
    decreases *e,
{
    match *e {
        CoreMathExpr::Const(_) | CoreMathExpr::Atom(_) => false,
        CoreMathExpr::Unary(_, b) => spec_has_ite(&*b),
        CoreMathExpr::Binary(_, l, r) => spec_has_ite(&*l) || spec_has_ite(&*r),
        CoreMathExpr::Fma(a, b, c) => spec_has_ite(&*a) || spec_has_ite(&*b) || spec_has_ite(&*c),
        CoreMathExpr::Ite(_, _, _) => true,
        CoreMathExpr::ReduceSum { body, .. }
        | CoreMathExpr::ReduceMax { body, .. }
        | CoreMathExpr::ReduceMin { body, .. } => spec_has_ite(&*body),
    }
}

pub open spec fn spec_free_atom(e: &CoreMathExpr, target: u32) -> bool
    decreases *e,
{
    match *e {
        CoreMathExpr::Const(_) => false,
        CoreMathExpr::Atom(id) => id == target,
        CoreMathExpr::Unary(_, b) => spec_free_atom(&*b, target),
        CoreMathExpr::Binary(_, l, r) => spec_free_atom(&*l, target) || spec_free_atom(&*r, target),
        CoreMathExpr::Fma(a, b, c) => spec_free_atom(&*a, target) || spec_free_atom(&*b, target)
            || spec_free_atom(&*c, target),
        CoreMathExpr::Ite(_, t, f) => spec_free_atom(&*t, target) || spec_free_atom(&*f, target),
        CoreMathExpr::ReduceSum { var_id, body, .. }
        | CoreMathExpr::ReduceMax { var_id, body, .. }
        | CoreMathExpr::ReduceMin { var_id, body, .. } => var_id != target && spec_free_atom(
            &*body,
            target,
        ),
    }
}

pub open spec fn spec_mentions_var(e: &CoreMathExpr, target: u32) -> bool {
    spec_has_ite(e) || spec_free_atom(e, target)
}

fn has_ite_exec(e: &CoreMathExpr) -> (res: bool)
    ensures
        res == spec_has_ite(e),
    decreases *e,
{
    match e {
        CoreMathExpr::Const(_) | CoreMathExpr::Atom(_) => false,
        CoreMathExpr::Unary(_, b) => has_ite_exec(b),
        CoreMathExpr::Binary(_, l, r) => has_ite_exec(l) || has_ite_exec(r),
        CoreMathExpr::Fma(a, b, c) => has_ite_exec(a) || has_ite_exec(b) || has_ite_exec(c),
        CoreMathExpr::Ite(_, _, _) => true,
        CoreMathExpr::ReduceSum { body, .. }
        | CoreMathExpr::ReduceMax { body, .. }
        | CoreMathExpr::ReduceMin { body, .. } => has_ite_exec(body),
    }
}

fn free_atom_exec(e: &CoreMathExpr, target: u32) -> (res: bool)
    ensures
        res == spec_free_atom(e, target),
    decreases *e,
{
    match e {
        CoreMathExpr::Const(_) => false,
        CoreMathExpr::Atom(id) => *id == target,
        CoreMathExpr::Unary(_, b) => free_atom_exec(b, target),
        CoreMathExpr::Binary(_, l, r) => free_atom_exec(l, target) || free_atom_exec(r, target),
        CoreMathExpr::Fma(a, b, c) => {
            free_atom_exec(a, target) || free_atom_exec(b, target) || free_atom_exec(c, target)
        },
        CoreMathExpr::Ite(_, t, f) => free_atom_exec(t, target) || free_atom_exec(f, target),
        CoreMathExpr::ReduceSum { var_id, body, .. }
        | CoreMathExpr::ReduceMax { var_id, body, .. }
        | CoreMathExpr::ReduceMin { var_id, body, .. } => {
            *var_id != target && free_atom_exec(body, target)
        },
    }
}

/// Conservative check for whether `e` may depend on loop binder `var_id`.
pub fn mentions_var(e: &CoreMathExpr, var_id: u32) -> (res: bool)
    ensures
        res == spec_mentions_var(e, var_id),
{
    has_ite_exec(e) || free_atom_exec(e, var_id)
}

pub open spec fn env_same_ops(e1: MathEnv, e2: MathEnv) -> bool {
    e1.tensor_fn == e2.tensor_fn && e1.sqrt_fn == e2.sqrt_fn && e1.exp_fn == e2.exp_fn && e1.exp2_fn
        == e2.exp2_fn && e1.sigmoid_fn == e2.sigmoid_fn && e1.silu_fn == e2.silu_fn
        && e1.opaque_nonneg_fn == e2.opaque_nonneg_fn && e1.opaque_abs_bounded_fn
        == e2.opaque_abs_bounded_fn && e1.opaque_signed_fn == e2.opaque_signed_fn && e1.log2e
        == e2.log2e
}

proof fn lemma_eval_reduce_sum_agree(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env1: MathEnv,
    env2: MathEnv,
)
    requires
        !spec_has_ite(&body),
        env_same_ops(env1, env2),
        forall|id: u32|
            (id != var_id && #[trigger] spec_free_atom(&body, id)) ==> (env1.atom_val)(id) == (
            env2.atom_val)(id),
    ensures
        eval_reduce_sum(var_id, lo, hi, body, env1) == eval_reduce_sum(var_id, lo, hi, body, env2),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi > lo {
        lemma_eval_reduce_sum_agree(var_id, lo, hi - 1, body, env1, env2);
        let e1 = env_bind(env1, var_id, hi - 1);
        let e2 = env_bind(env2, var_id, hi - 1);
        assert forall|id: u32| #[trigger] spec_free_atom(&body, id) implies (e1.atom_val)(id) == (
        e2.atom_val)(id) by {
            if id == var_id {
                assert((e1.atom_val)(id) == rat_from_int(hi - 1));
                assert((e2.atom_val)(id) == rat_from_int(hi - 1));
            }
        }
        lemma_eval_agree_on_free_atoms(&body, e1, e2);
    }
}

proof fn lemma_eval_reduce_max_agree(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env1: MathEnv,
    env2: MathEnv,
)
    requires
        !spec_has_ite(&body),
        env_same_ops(env1, env2),
        forall|id: u32|
            (id != var_id && #[trigger] spec_free_atom(&body, id)) ==> (env1.atom_val)(id) == (
            env2.atom_val)(id),
    ensures
        eval_reduce_max(var_id, lo, hi, body, env1) == eval_reduce_max(var_id, lo, hi, body, env2),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        let e1 = env_bind(env1, var_id, lo);
        let e2 = env_bind(env2, var_id, lo);
        assert forall|id: u32| #[trigger] spec_free_atom(&body, id) implies (e1.atom_val)(id) == (
        e2.atom_val)(id) by {
            if id == var_id {
                assert((e1.atom_val)(id) == rat_from_int(lo));
                assert((e2.atom_val)(id) == rat_from_int(lo));
            }
        }
        lemma_eval_agree_on_free_atoms(&body, e1, e2);
    } else {
        lemma_eval_reduce_max_agree(var_id, lo, hi - 1, body, env1, env2);
        let e1 = env_bind(env1, var_id, hi - 1);
        let e2 = env_bind(env2, var_id, hi - 1);
        assert forall|id: u32| #[trigger] spec_free_atom(&body, id) implies (e1.atom_val)(id) == (
        e2.atom_val)(id) by {
            if id == var_id {
                assert((e1.atom_val)(id) == rat_from_int(hi - 1));
                assert((e2.atom_val)(id) == rat_from_int(hi - 1));
            }
        }
        lemma_eval_agree_on_free_atoms(&body, e1, e2);
    }
}

proof fn lemma_eval_reduce_min_agree(
    var_id: u32,
    lo: int,
    hi: int,
    body: CoreMathExpr,
    env1: MathEnv,
    env2: MathEnv,
)
    requires
        !spec_has_ite(&body),
        env_same_ops(env1, env2),
        forall|id: u32|
            (id != var_id && #[trigger] spec_free_atom(&body, id)) ==> (env1.atom_val)(id) == (
            env2.atom_val)(id),
    ensures
        eval_reduce_min(var_id, lo, hi, body, env1) == eval_reduce_min(var_id, lo, hi, body, env2),
    decreases
            body,
            (1int + if hi > lo {
                hi - lo
            } else {
                0int
            }),
{
    if hi <= lo + 1 {
        let e1 = env_bind(env1, var_id, lo);
        let e2 = env_bind(env2, var_id, lo);
        assert forall|id: u32| #[trigger] spec_free_atom(&body, id) implies (e1.atom_val)(id) == (
        e2.atom_val)(id) by {
            if id == var_id {
                assert((e1.atom_val)(id) == rat_from_int(lo));
                assert((e2.atom_val)(id) == rat_from_int(lo));
            }
        }
        lemma_eval_agree_on_free_atoms(&body, e1, e2);
    } else {
        lemma_eval_reduce_min_agree(var_id, lo, hi - 1, body, env1, env2);
        let e1 = env_bind(env1, var_id, hi - 1);
        let e2 = env_bind(env2, var_id, hi - 1);
        assert forall|id: u32| #[trigger] spec_free_atom(&body, id) implies (e1.atom_val)(id) == (
        e2.atom_val)(id) by {
            if id == var_id {
                assert((e1.atom_val)(id) == rat_from_int(hi - 1));
                assert((e2.atom_val)(id) == rat_from_int(hi - 1));
            }
        }
        lemma_eval_agree_on_free_atoms(&body, e1, e2);
    }
}

/// If `e` has no `Ite` and `env1`/`env2` agree on operators and all free atoms of `e`, then
/// `e` has identical well-formedness and identical `SpecRat` value in both environments.
pub proof fn lemma_eval_agree_on_free_atoms(e: &CoreMathExpr, env1: MathEnv, env2: MathEnv)
    requires
        !spec_has_ite(e),
        env_same_ops(env1, env2),
        forall|id: u32| #[trigger]
            spec_free_atom(e, id) ==> (env1.atom_val)(id) == (env2.atom_val)(id),
    ensures
        expr_wf(e, env1) == expr_wf(e, env2),
        eval_math(e, env1) == eval_math(e, env2),
    decreases *e, 0nat,
{
    match *e {
        CoreMathExpr::Const(_) => {},
        CoreMathExpr::Atom(id) => {
            assert(spec_free_atom(e, id));
        },
        CoreMathExpr::Unary(_, b) => {
            assert forall|id: u32| #[trigger] spec_free_atom(&*b, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_agree_on_free_atoms(&*b, env1, env2);
        },
        CoreMathExpr::Binary(_, l, r) => {
            assert forall|id: u32| #[trigger] spec_free_atom(&*l, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            assert forall|id: u32| #[trigger] spec_free_atom(&*r, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_agree_on_free_atoms(&*l, env1, env2);
            lemma_eval_agree_on_free_atoms(&*r, env1, env2);
        },
        CoreMathExpr::Fma(a, b, c) => {
            assert forall|id: u32| #[trigger] spec_free_atom(&*a, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            assert forall|id: u32| #[trigger] spec_free_atom(&*b, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            assert forall|id: u32| #[trigger] spec_free_atom(&*c, id) implies (env1.atom_val)(id)
                == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_agree_on_free_atoms(&*a, env1, env2);
            lemma_eval_agree_on_free_atoms(&*b, env1, env2);
            lemma_eval_agree_on_free_atoms(&*c, env1, env2);
        },
        CoreMathExpr::Ite(_, _, _) => {
            assert(false);
        },
        CoreMathExpr::ReduceSum { var_id, lo, hi, body } => {
            let b_val = *body;
            assert forall|i: int|
                #![trigger env_bind(env1, var_id, i)]
                #![trigger env_bind(env2, var_id, i)]
                (lo as int) <= i < (hi as int) implies expr_wf(&*body, env_bind(env1, var_id, i))
                == expr_wf(&*body, env_bind(env2, var_id, i)) by {
                let e1 = env_bind(env1, var_id, i);
                let e2 = env_bind(env2, var_id, i);
                assert forall|id: u32| #[trigger] spec_free_atom(&*body, id) implies (e1.atom_val)(
                    id,
                ) == (e2.atom_val)(id) by {
                    if id != var_id {
                        assert(spec_free_atom(e, id));
                    }
                }
                lemma_eval_agree_on_free_atoms(&*body, e1, e2);
            }
            assert forall|id: u32| (id != var_id && #[trigger] spec_free_atom(&b_val, id)) implies (
            env1.atom_val)(id) == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_reduce_sum_agree(var_id, lo as int, hi as int, b_val, env1, env2);
        },
        CoreMathExpr::ReduceMax { var_id, lo, hi, body } => {
            let b_val = *body;
            assert forall|i: int|
                #![trigger env_bind(env1, var_id, i)]
                #![trigger env_bind(env2, var_id, i)]
                (lo as int) <= i < (hi as int) implies expr_wf(&*body, env_bind(env1, var_id, i))
                == expr_wf(&*body, env_bind(env2, var_id, i)) by {
                let e1 = env_bind(env1, var_id, i);
                let e2 = env_bind(env2, var_id, i);
                assert forall|id: u32| #[trigger] spec_free_atom(&*body, id) implies (e1.atom_val)(
                    id,
                ) == (e2.atom_val)(id) by {
                    if id != var_id {
                        assert(spec_free_atom(e, id));
                    }
                }
                lemma_eval_agree_on_free_atoms(&*body, e1, e2);
            }
            assert forall|id: u32| (id != var_id && #[trigger] spec_free_atom(&b_val, id)) implies (
            env1.atom_val)(id) == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_reduce_max_agree(var_id, lo as int, hi as int, b_val, env1, env2);
        },
        CoreMathExpr::ReduceMin { var_id, lo, hi, body } => {
            let b_val = *body;
            assert forall|i: int|
                #![trigger env_bind(env1, var_id, i)]
                #![trigger env_bind(env2, var_id, i)]
                (lo as int) <= i < (hi as int) implies expr_wf(&*body, env_bind(env1, var_id, i))
                == expr_wf(&*body, env_bind(env2, var_id, i)) by {
                let e1 = env_bind(env1, var_id, i);
                let e2 = env_bind(env2, var_id, i);
                assert forall|id: u32| #[trigger] spec_free_atom(&*body, id) implies (e1.atom_val)(
                    id,
                ) == (e2.atom_val)(id) by {
                    if id != var_id {
                        assert(spec_free_atom(e, id));
                    }
                }
                lemma_eval_agree_on_free_atoms(&*body, e1, e2);
            }
            assert forall|id: u32| (id != var_id && #[trigger] spec_free_atom(&b_val, id)) implies (
            env1.atom_val)(id) == (env2.atom_val)(id) by {
                assert(spec_free_atom(e, id));
            }
            lemma_eval_reduce_min_agree(var_id, lo as int, hi as int, b_val, env1, env2);
        },
    }
}

/// Corollary: if `!spec_mentions_var(e, var_id)`, binding `var_id` to any `val` leaves `e`
/// completely unchanged.
pub proof fn lemma_eval_independent_of_var(e: &CoreMathExpr, env: MathEnv, var_id: u32, val: int)
    requires
        !spec_mentions_var(e, var_id),
    ensures
        expr_wf(e, env_bind(env, var_id, val)) == expr_wf(e, env),
        eval_math(e, env_bind(env, var_id, val)) == eval_math(e, env),
{
    let env2 = env_bind(env, var_id, val);
    assert forall|id: u32| #[trigger] spec_free_atom(e, id) implies (env2.atom_val)(id) == (
    env.atom_val)(id) by {
        assert(id != var_id);
    }
    lemma_eval_agree_on_free_atoms(e, env2, env);
}

} // verus!
