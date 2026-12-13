//! Exact integer-polynomial rational specification domain (`SpecRat`) and ring-algebra lemmas.
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
    lemma_mul_is_distributive_sub, lemma_mul_is_distributive_sub_other_way,
    lemma_mul_strictly_positive, lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Exact integer-polynomial rational specification domain (`SpecRat`)
// ============================================================================
/// Exact mathematical rational `num / den` (`den > 0`), encoded purely in integer arithmetic.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct SpecRat {
    pub num: int,
    pub den: nat,
}

pub open spec fn rat_wf(r: SpecRat) -> bool {
    r.den > 0
}

pub open spec fn rat_zero() -> SpecRat {
    SpecRat { num: 0, den: 1nat }
}

pub open spec fn rat_one() -> SpecRat {
    SpecRat { num: 1, den: 1nat }
}

pub open spec fn rat_from_int(n: int) -> SpecRat {
    SpecRat { num: n, den: 1nat }
}

#[verifier::opaque]
pub open spec fn rat_eq(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) == b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_le(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) <= b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_lt(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) < b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_neg(a: SpecRat) -> SpecRat {
    SpecRat { num: -a.num, den: a.den }
}

#[verifier::opaque]
pub open spec fn rat_abs(a: SpecRat) -> SpecRat {
    SpecRat {
        num: if a.num >= 0 {
            a.num
        } else {
            -a.num
        },
        den: a.den,
    }
}

#[verifier::opaque]
pub open spec fn rat_add(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * (b.den as int) + b.num * (a.den as int), den: a.den * b.den }
}

#[verifier::opaque]
pub open spec fn rat_sub(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * (b.den as int) - b.num * (a.den as int), den: a.den * b.den }
}

#[verifier::opaque]
pub open spec fn rat_mul(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * b.num, den: a.den * b.den }
}

pub open spec fn rat_max(a: SpecRat, b: SpecRat) -> SpecRat {
    if rat_le(a, b) {
        b
    } else {
        a
    }
}

pub open spec fn rat_min(a: SpecRat, b: SpecRat) -> SpecRat {
    if rat_le(a, b) {
        a
    } else {
        b
    }
}

pub proof fn lemma_rat_wf_ops(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_wf(rat_zero()),
        rat_wf(rat_one()),
        rat_wf(rat_neg(a)),
        rat_wf(rat_neg(b)),
        rat_wf(rat_abs(a)),
        rat_wf(rat_abs(b)),
        rat_wf(rat_add(a, b)),
        rat_wf(rat_sub(a, b)),
        rat_wf(rat_mul(a, b)),
        rat_wf(rat_max(a, b)),
        rat_wf(rat_min(a, b)),
{
    reveal(rat_neg);
    reveal(rat_abs);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_mul);
    lemma_mul_strictly_positive(a.den as int, b.den as int);
}

mod rat_wf_broadcast {
    use super::*;

    pub broadcast proof fn lemma_rat_wf_add(a: SpecRat, b: SpecRat)
        requires
            rat_wf(a),
            rat_wf(b),
        ensures
            rat_wf(#[trigger] rat_add(a, b)),
    {
        reveal(rat_add);
        lemma_mul_strictly_positive(a.den as int, b.den as int);
    }

    pub broadcast proof fn lemma_rat_wf_sub(a: SpecRat, b: SpecRat)
        requires
            rat_wf(a),
            rat_wf(b),
        ensures
            rat_wf(#[trigger] rat_sub(a, b)),
    {
        reveal(rat_sub);
        lemma_mul_strictly_positive(a.den as int, b.den as int);
    }

    pub broadcast proof fn lemma_rat_wf_mul(a: SpecRat, b: SpecRat)
        requires
            rat_wf(a),
            rat_wf(b),
        ensures
            rat_wf(#[trigger] rat_mul(a, b)),
    {
        reveal(rat_mul);
        lemma_mul_strictly_positive(a.den as int, b.den as int);
    }

    pub broadcast proof fn lemma_rat_wf_neg(a: SpecRat)
        requires
            rat_wf(a),
        ensures
            rat_wf(#[trigger] rat_neg(a)),
    {
        reveal(rat_neg);
    }

    pub broadcast proof fn lemma_rat_wf_abs(a: SpecRat)
        requires
            rat_wf(a),
        ensures
            rat_wf(#[trigger] rat_abs(a)),
    {
        reveal(rat_abs);
    }

    pub broadcast proof fn lemma_rat_wf_max(a: SpecRat, b: SpecRat)
        requires
            rat_wf(a),
            rat_wf(b),
        ensures
            rat_wf(#[trigger] rat_max(a, b)),
    {
    }

    pub broadcast proof fn lemma_rat_wf_min(a: SpecRat, b: SpecRat)
        requires
            rat_wf(a),
            rat_wf(b),
        ensures
            rat_wf(#[trigger] rat_min(a, b)),
    {
    }

    pub broadcast proof fn lemma_rat_eq_refl_bcast(a: SpecRat)
        ensures
            #[trigger] rat_eq(a, a),
    {
        reveal(rat_eq);
    }

    pub broadcast proof fn lemma_rat_le_refl_bcast(a: SpecRat)
        ensures
            #[trigger] rat_le(a, a),
    {
        reveal(rat_le);
    }

    pub broadcast proof fn lemma_rat_eq_props_bcast(a: SpecRat, b: SpecRat)
        ensures
            #[trigger] rat_eq(a, b) <==> (rat_le(a, b) && rat_le(b, a)),
    {
        reveal(rat_eq);
        reveal(rat_le);
    }

    pub broadcast proof fn lemma_rat_lt_props_bcast(a: SpecRat, b: SpecRat)
        ensures
            #[trigger] rat_lt(a, b) <==> !rat_le(b, a),
    {
        reveal(rat_lt);
        reveal(rat_le);
    }

}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub broadcast group group_rat_order {
    rat_wf_broadcast::lemma_rat_eq_refl_bcast,
    rat_wf_broadcast::lemma_rat_le_refl_bcast,
    rat_wf_broadcast::lemma_rat_eq_props_bcast,
    rat_wf_broadcast::lemma_rat_lt_props_bcast,
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub broadcast group group_rat_wf {
    rat_wf_broadcast::lemma_rat_wf_add,
    rat_wf_broadcast::lemma_rat_wf_sub,
    rat_wf_broadcast::lemma_rat_wf_mul,
    rat_wf_broadcast::lemma_rat_wf_neg,
    rat_wf_broadcast::lemma_rat_wf_abs,
    rat_wf_broadcast::lemma_rat_wf_max,
    rat_wf_broadcast::lemma_rat_wf_min,
    rat_wf_broadcast::lemma_rat_eq_refl_bcast,
    rat_wf_broadcast::lemma_rat_le_refl_bcast,
    rat_wf_broadcast::lemma_rat_eq_props_bcast,
    rat_wf_broadcast::lemma_rat_lt_props_bcast,
}

pub(super) proof fn lemma_int_mul_cancel_pos(x: int, y: int, k: int)
    requires
        k > 0,
        x * k <= y * k,
    ensures
        x <= y,
{
    if x > y {
        lemma_mul_inequality(y + 1, x, k);
        lemma_mul_is_distributive_add_other_way(k, y, 1);
        assert(false);
    }
}

pub(super) proof fn lemma_int_mul_cancel_pos_eq(x: int, y: int, k: int)
    requires
        k > 0,
        x * k == y * k,
    ensures
        x == y,
{
    lemma_int_mul_cancel_pos(x, y, k);
    lemma_int_mul_cancel_pos(y, x, k);
}

pub proof fn lemma_rat_eq_refl(a: SpecRat)
    ensures
        rat_eq(a, a),
{
    reveal(rat_eq);
}

pub proof fn lemma_rat_eq_sym(a: SpecRat, b: SpecRat)
    requires
        rat_eq(a, b),
    ensures
        rat_eq(b, a),
{
    reveal(rat_eq);
}

pub proof fn lemma_rat_eq_trans(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_eq(a, b),
        rat_eq(b, c),
    ensures
        rat_eq(a, c),
{
    reveal(rat_eq);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    lemma_mul_is_associative(an, bd, cd);
    lemma_mul_is_commutative(bd, cd);
    lemma_mul_is_associative(an, cd, bd);
    lemma_mul_is_associative(bn, ad, cd);
    lemma_mul_is_commutative(ad, cd);
    lemma_mul_is_associative(bn, cd, ad);
    lemma_mul_is_associative(cn, bd, ad);
    lemma_mul_is_commutative(bd, ad);
    lemma_mul_is_associative(cn, ad, bd);
    assert((an * cd) * bd == (an * bd) * cd);
    assert((an * bd) * cd == (bn * ad) * cd);
    assert((bn * ad) * cd == (bn * cd) * ad);
    assert((bn * cd) * ad == (cn * bd) * ad);
    assert((cn * bd) * ad == (cn * ad) * bd);
    lemma_int_mul_cancel_pos_eq(an * cd, cn * ad, bd);
}

pub proof fn lemma_rat_le_refl(a: SpecRat)
    ensures
        rat_le(a, a),
{
    reveal(rat_le);
}

pub proof fn lemma_rat_le_trans(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_le(a, b),
        rat_le(b, c),
    ensures
        rat_le(a, c),
{
    reveal(rat_le);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    lemma_mul_inequality(an * bd, bn * ad, cd);
    lemma_mul_inequality(bn * cd, cn * bd, ad);
    lemma_mul_is_associative(an, bd, cd);
    lemma_mul_is_commutative(bd, cd);
    lemma_mul_is_associative(an, cd, bd);
    lemma_mul_is_associative(bn, ad, cd);
    lemma_mul_is_commutative(ad, cd);
    lemma_mul_is_associative(bn, cd, ad);
    lemma_mul_is_associative(cn, bd, ad);
    lemma_mul_is_commutative(bd, ad);
    lemma_mul_is_associative(cn, ad, bd);
    lemma_int_mul_cancel_pos(an * cd, cn * ad, bd);
}

pub proof fn lemma_rat_le_antisym(a: SpecRat, b: SpecRat)
    requires
        rat_le(a, b),
        rat_le(b, a),
    ensures
        rat_eq(a, b),
{
    reveal(rat_eq);
    reveal(rat_le);
}

pub proof fn lemma_rat_order_props(a: SpecRat, b: SpecRat)
    ensures
        rat_eq(a, a),
        rat_le(a, a),
        rat_le(a, b) || rat_le(b, a),
        rat_eq(a, b) <==> (rat_le(a, b) && rat_le(b, a)),
        rat_lt(a, b) <==> !rat_le(b, a),
        rat_lt(a, b) ==> rat_le(a, b),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_lt);
}

pub proof fn lemma_rat_from_int_order(m: int, n: int)
    ensures
        rat_le(rat_from_int(m), rat_from_int(n)) <==> m <= n,
        rat_lt(rat_from_int(m), rat_from_int(n)) <==> m < n,
        rat_eq(rat_from_int(m), rat_from_int(n)) <==> m == n,
        rat_le(rat_zero(), rat_one()),
        rat_lt(rat_zero(), rat_one()),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_lt);
    lemma_mul_basics(m);
    lemma_mul_basics(n);
}

pub proof fn lemma_rat_eq_le_congr(a: SpecRat, a2: SpecRat, b: SpecRat, b2: SpecRat)
    requires
        rat_wf(a),
        rat_wf(a2),
        rat_wf(b),
        rat_wf(b2),
        rat_eq(a, a2),
        rat_eq(b, b2),
    ensures
        rat_le(a, b) <==> rat_le(a2, b2),
        rat_lt(a, b) <==> rat_lt(a2, b2),
{
    lemma_rat_order_props(a, a2);
    lemma_rat_order_props(b, b2);
    lemma_rat_order_props(a, b);
    lemma_rat_order_props(a2, b2);
    if rat_le(a, b) {
        lemma_rat_le_trans(a2, a, b);
        lemma_rat_le_trans(a2, b, b2);
    }
    if rat_le(a2, b2) {
        lemma_rat_le_trans(a, a2, b2);
        lemma_rat_le_trans(a, b2, b);
    }
    if rat_lt(a, b) && rat_le(b2, a2) {
        lemma_rat_le_trans(b, b2, a2);
        lemma_rat_le_trans(b, a2, a);
        assert(false);
    }
    if rat_lt(a2, b2) && rat_le(b, a) {
        lemma_rat_le_trans(b2, b, a);
        lemma_rat_le_trans(b2, a, a2);
        assert(false);
    }
}

pub(super) proof fn lemma_int_swap_mul4(a: int, b: int, c: int, d: int)
    ensures
        (a * b) * (c * d) == (a * c) * (b * d),
{
    lemma_mul_is_associative(a, b, c * d);
    lemma_mul_is_associative(b, c, d);
    lemma_mul_is_commutative(b, c);
    lemma_mul_is_associative(c, b, d);
    lemma_mul_is_associative(a, c, b * d);
}

pub proof fn lemma_rat_add_comm(a: SpecRat, b: SpecRat)
    ensures
        rat_eq(rat_add(a, b), rat_add(b, a)),
{
    reveal(rat_eq);
    reveal(rat_add);
    let ad = a.den as int;
    let bd = b.den as int;
    lemma_mul_is_commutative(ad, bd);
}

pub proof fn lemma_rat_add_assoc(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_add(rat_add(a, b), c), rat_add(a, rat_add(b, c))),
{
    reveal(rat_eq);
    reveal(rat_add);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    lemma_mul_is_associative(ad, bd, cd);
    lemma_mul_is_distributive_add_other_way(cd, an * bd, bn * ad);
    lemma_mul_is_distributive_add_other_way(ad, bn * cd, cn * bd);
    lemma_mul_is_associative(an, bd, cd);
    lemma_mul_is_associative(bn, ad, cd);
    lemma_mul_is_commutative(ad, cd);
    lemma_mul_is_associative(bn, cd, ad);
    lemma_mul_is_commutative(cn, ad * bd);
    lemma_mul_is_associative(ad, bd, cn);
    lemma_mul_is_commutative(bd, cn);
    lemma_mul_is_commutative(cn * bd, ad);
    assert((an * bd + bn * ad) * cd + cn * (ad * bd) == an * (bd * cd) + (bn * cd + cn * bd) * ad);
}

pub proof fn lemma_rat_add_zero(a: SpecRat)
    ensures
        rat_eq(rat_add(a, rat_zero()), a),
        rat_eq(rat_add(rat_zero(), a), a),
{
    reveal(rat_eq);
    reveal(rat_add);
    lemma_mul_basics(a.num);
    lemma_mul_basics(a.den as int);
}

pub proof fn lemma_rat_add_le_compat(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
        rat_le(a, b),
        rat_le(c, d),
    ensures
        rat_le(rat_add(a, c), rat_add(b, d)),
{
    reveal(rat_le);
    reveal(rat_add);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    let dn = d.num;
    let dd = d.den as int;
    lemma_mul_is_distributive_add_other_way(bd * dd, an * cd, cn * ad);
    lemma_mul_is_distributive_add_other_way(ad * cd, bn * dd, dn * bd);
    lemma_mul_strictly_positive(cd, dd);
    lemma_mul_inequality(an * bd, bn * ad, cd * dd);
    lemma_int_swap_mul4(an, cd, bd, dd);
    lemma_int_swap_mul4(bn, dd, ad, cd);
    lemma_mul_is_commutative(dd, cd);
    assert((an * cd) * (bd * dd) <= (bn * dd) * (ad * cd));
    lemma_mul_strictly_positive(ad, bd);
    lemma_mul_inequality(cn * dd, dn * cd, ad * bd);
    lemma_mul_is_commutative(bd, dd);
    lemma_int_swap_mul4(cn, ad, dd, bd);
    lemma_mul_is_commutative(ad, cd);
    lemma_int_swap_mul4(dn, bd, cd, ad);
    lemma_mul_is_commutative(bd, ad);
    assert((cn * ad) * (bd * dd) <= (dn * bd) * (ad * cd));
}

pub proof fn lemma_rat_sub_le_compat(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
        rat_le(a, b),
        rat_le(d, c),
    ensures
        rat_le(rat_sub(a, c), rat_sub(b, d)),
{
    reveal(rat_le);
    reveal(rat_sub);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    let dn = d.num;
    let dd = d.den as int;
    lemma_mul_is_distributive_sub_other_way(bd * dd, an * cd, cn * ad);
    lemma_mul_is_distributive_sub_other_way(ad * cd, bn * dd, dn * bd);
    lemma_mul_strictly_positive(cd, dd);
    lemma_mul_inequality(an * bd, bn * ad, cd * dd);
    lemma_int_swap_mul4(an, cd, bd, dd);
    lemma_int_swap_mul4(bn, dd, ad, cd);
    lemma_mul_is_commutative(dd, cd);
    assert((an * cd) * (bd * dd) <= (bn * dd) * (ad * cd));
    lemma_mul_strictly_positive(ad, bd);
    lemma_mul_inequality(dn * cd, cn * dd, ad * bd);
    lemma_mul_is_commutative(bd, dd);
    lemma_int_swap_mul4(cn, ad, dd, bd);
    lemma_mul_is_commutative(ad, cd);
    lemma_int_swap_mul4(dn, bd, cd, ad);
    lemma_mul_is_commutative(bd, ad);
    assert((dn * bd) * (ad * cd) <= (cn * ad) * (bd * dd));
}

pub proof fn lemma_rat_sub_add_cancel(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_add(rat_sub(a, b), b), a),
        rat_eq(rat_sub(rat_add(a, b), b), a),
{
    reveal(rat_eq);
    reveal(rat_add);
    reveal(rat_sub);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    lemma_mul_is_distributive_sub_other_way(bd, an * bd, bn * ad);
    lemma_mul_is_distributive_add_other_way(bd, an * bd, bn * ad);
    lemma_mul_is_associative(bn, ad, bd);
    assert((an * bd - bn * ad) * bd + bn * (ad * bd) == (an * bd) * bd);
    assert((an * bd + bn * ad) * bd - bn * (ad * bd) == (an * bd) * bd);
    lemma_mul_is_associative(an, bd, bd);
    lemma_mul_is_associative(an, bd * bd, ad);
    lemma_mul_is_commutative(bd * bd, ad);
    lemma_mul_is_associative(ad, bd, bd);
    assert(((an * bd) * bd) * ad == an * ((ad * bd) * bd));
}

pub proof fn lemma_rat_neg_props(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_neg(rat_neg(a)), a),
        rat_eq(rat_sub(a, b), rat_add(a, rat_neg(b))),
        rat_le(a, b) <==> rat_le(rat_neg(b), rat_neg(a)),
        rat_eq(rat_add(a, rat_neg(a)), rat_zero()),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_neg);
    reveal(rat_add);
    reveal(rat_sub);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    lemma_mul_unary_negation(an, bd);
    lemma_mul_unary_negation(bn, ad);
    lemma_mul_is_commutative(-bn, ad);
    lemma_mul_is_commutative(bn, ad);
    lemma_mul_unary_negation(ad, bn);
    lemma_mul_unary_negation(an, ad);
    assert((an * bd - bn * ad) * (ad * bd) == (an * bd + (-bn) * ad) * (ad * bd));
    assert((an * ad + (-an) * ad) == 0);
}

pub proof fn lemma_rat_mul_comm(a: SpecRat, b: SpecRat)
    ensures
        rat_eq(rat_mul(a, b), rat_mul(b, a)),
{
    reveal(rat_eq);
    reveal(rat_mul);
    lemma_mul_is_commutative(a.num, b.num);
    lemma_mul_is_commutative(a.den as int, b.den as int);
}

pub proof fn lemma_rat_mul_assoc(a: SpecRat, b: SpecRat, c: SpecRat)
    ensures
        rat_eq(rat_mul(rat_mul(a, b), c), rat_mul(a, rat_mul(b, c))),
{
    reveal(rat_eq);
    reveal(rat_mul);
    lemma_mul_is_associative(a.num, b.num, c.num);
    lemma_mul_is_associative(a.den as int, b.den as int, c.den as int);
}

pub proof fn lemma_rat_mul_one_zero(a: SpecRat)
    ensures
        rat_eq(rat_mul(rat_one(), a), a),
        rat_eq(rat_mul(a, rat_one()), a),
        rat_eq(rat_mul(rat_zero(), a), rat_zero()),
        rat_eq(rat_mul(a, rat_zero()), rat_zero()),
{
    reveal(rat_eq);
    reveal(rat_mul);
    lemma_mul_basics(a.num);
    lemma_mul_basics(a.den as int);
}

pub proof fn lemma_rat_mul_distrib_add_left(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(a, rat_add(b, c)), rat_add(rat_mul(a, b), rat_mul(a, c))),
{
    reveal(rat_eq);
    reveal(rat_mul);
    reveal(rat_add);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    let lhs = rat_mul(a, rat_add(b, c));
    let rhs = rat_add(rat_mul(a, b), rat_mul(a, c));
    // Show `rhs.num == ad * lhs.num` and `rhs.den == ad * lhs.den`.
    lemma_mul_is_distributive_add(an, bn * cd, cn * bd);
    lemma_mul_is_distributive_add(ad, an * (bn * cd), an * (cn * bd));
    lemma_int_swap_mul4(an, bn, ad, cd);
    lemma_mul_is_commutative(an, ad);
    lemma_mul_is_associative(ad, an, bn * cd);
    lemma_int_swap_mul4(an, cn, ad, bd);
    lemma_mul_is_associative(ad, an, cn * bd);
    assert(rhs.num == ad * lhs.num);
    lemma_int_swap_mul4(ad, bd, ad, cd);
    lemma_mul_is_associative(ad, ad, bd * cd);
    assert(rhs.den as int == ad * (lhs.den as int));
    lemma_mul_is_associative(lhs.num, ad, lhs.den as int);
    lemma_mul_is_commutative(lhs.num, ad);
    lemma_mul_is_associative(ad, lhs.num, lhs.den as int);
}

pub proof fn lemma_rat_mul_distrib_sub_left(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(a, rat_sub(b, c)), rat_sub(rat_mul(a, b), rat_mul(a, c))),
{
    reveal(rat_eq);
    reveal(rat_mul);
    reveal(rat_sub);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    let lhs = rat_mul(a, rat_sub(b, c));
    let rhs = rat_sub(rat_mul(a, b), rat_mul(a, c));
    // Show `rhs.num == ad * lhs.num` and `rhs.den == ad * lhs.den`.
    lemma_mul_is_distributive_sub(an, bn * cd, cn * bd);
    lemma_mul_is_distributive_sub(ad, an * (bn * cd), an * (cn * bd));
    lemma_int_swap_mul4(an, bn, ad, cd);
    lemma_mul_is_commutative(an, ad);
    lemma_mul_is_associative(ad, an, bn * cd);
    lemma_int_swap_mul4(an, cn, ad, bd);
    lemma_mul_is_associative(ad, an, cn * bd);
    assert(rhs.num == ad * lhs.num);
    lemma_int_swap_mul4(ad, bd, ad, cd);
    lemma_mul_is_associative(ad, ad, bd * cd);
    assert(rhs.den as int == ad * (lhs.den as int));
    lemma_mul_is_associative(lhs.num, ad, lhs.den as int);
    lemma_mul_is_commutative(lhs.num, ad);
    lemma_mul_is_associative(ad, lhs.num, lhs.den as int);
}

pub proof fn lemma_rat_mul_le_nonneg(c: SpecRat, a: SpecRat, b: SpecRat)
    requires
        rat_wf(c),
        rat_wf(a),
        rat_wf(b),
        rat_le(rat_zero(), c),
        rat_le(a, b),
    ensures
        rat_le(rat_mul(c, a), rat_mul(c, b)),
        rat_le(rat_mul(a, c), rat_mul(b, c)),
{
    reveal(rat_le);
    reveal(rat_mul);
    let cn = c.num;
    let cd = c.den as int;
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    assert(cn >= 0);
    lemma_mul_inequality(0, cn, cd);
    lemma_mul_basics(cd);
    lemma_mul_inequality(an * bd, bn * ad, cn * cd);
    lemma_int_swap_mul4(cn, an, cd, bd);
    lemma_mul_is_commutative(cn * cd, an * bd);
    lemma_int_swap_mul4(cn, bn, cd, ad);
    lemma_mul_is_commutative(cn * cd, bn * ad);
    assert((cn * an) * (cd * bd) <= (cn * bn) * (cd * ad));
    lemma_int_swap_mul4(an, cn, bd, cd);
    lemma_int_swap_mul4(bn, cn, ad, cd);
    assert((an * cn) * (bd * cd) <= (bn * cn) * (ad * cd));
}

pub proof fn lemma_rat_mul_le_compat_nonneg(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
        rat_le(rat_zero(), a),
        rat_le(a, b),
        rat_le(rat_zero(), c),
        rat_le(c, d),
    ensures
        rat_le(rat_zero(), rat_mul(a, c)),
        rat_le(rat_zero(), rat_mul(b, d)),
        rat_le(rat_mul(a, c), rat_mul(b, d)),
{
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(b, d);
    lemma_rat_le_trans(rat_zero(), a, b);
    lemma_rat_mul_le_nonneg(c, a, b);
    lemma_rat_mul_le_nonneg(b, c, d);
    lemma_rat_le_trans(rat_mul(a, c), rat_mul(b, c), rat_mul(b, d));
    assert(rat_le(rat_zero(), rat_mul(a, c))) by {
        reveal(rat_le);
        reveal(rat_mul);
        lemma_mul_inequality(0, a.num, c.num);
    }
    lemma_rat_le_trans(rat_zero(), rat_mul(a, c), rat_mul(b, d));
}

pub proof fn lemma_rat_mul_cancel_pos(c: SpecRat, a: SpecRat, b: SpecRat)
    requires
        rat_wf(c),
        rat_wf(a),
        rat_wf(b),
        rat_lt(rat_zero(), c),
        rat_le(rat_mul(c, a), rat_mul(c, b)),
    ensures
        rat_le(a, b),
{
    reveal(rat_lt);
    reveal(rat_le);
    reveal(rat_mul);
    let cn = c.num;
    let cd = c.den as int;
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    assert(cn > 0);
    lemma_mul_strictly_positive(cn, cd);
    lemma_int_swap_mul4(cn, an, cd, bd);
    lemma_mul_is_commutative(cn * cd, an * bd);
    lemma_int_swap_mul4(cn, bn, cd, ad);
    lemma_mul_is_commutative(cn * cd, bn * ad);
    lemma_int_mul_cancel_pos(an * bd, bn * ad, cn * cd);
}

pub proof fn lemma_rat_abs_props(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_le(rat_zero(), rat_abs(a)),
        rat_eq(rat_abs(rat_neg(a)), rat_abs(a)),
        rat_le(rat_neg(rat_abs(a)), a),
        rat_le(a, rat_abs(a)),
        rat_le(rat_abs(a), b) <==> (rat_le(rat_neg(b), a) && rat_le(a, b)),
        rat_eq(rat_abs(rat_mul(a, b)), rat_mul(rat_abs(a), rat_abs(b))),
        rat_eq(rat_abs(rat_sub(a, b)), rat_abs(rat_sub(b, a))),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_abs);
    reveal(rat_neg);
    reveal(rat_mul);
    reveal(rat_sub);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let aabs = if an >= 0 {
        an
    } else {
        -an
    };
    let babs = if bn >= 0 {
        bn
    } else {
        -bn
    };
    lemma_mul_inequality(-aabs, an, ad);
    lemma_mul_inequality(an, aabs, ad);
    lemma_mul_unary_negation(aabs, ad);
    lemma_mul_unary_negation(an, bd);
    lemma_mul_unary_negation(bn, ad);
    assert(rat_le(rat_abs(a), b) <==> (rat_le(rat_neg(b), a) && rat_le(a, b))) by {
        if an >= 0 {
            assert(aabs == an);
            if an * bd <= bn * ad {
                lemma_mul_inequality(0, an, bd);
                lemma_mul_basics(bd);
                assert(0 <= bn * ad);
                assert((-bn) * ad <= an * bd);
            }
        } else {
            assert(aabs == -an);
            if (-an) * bd <= bn * ad {
                lemma_mul_inequality(an, 0, bd);
                lemma_mul_basics(bd);
                assert(an * bd <= 0);
                assert(an * bd <= bn * ad);
            }
        }
    }
    if an >= 0 {
        if bn >= 0 {
            lemma_mul_inequality(0, an, bn);
            lemma_mul_basics(bn);
        } else {
            lemma_mul_unary_negation(an, bn);
            lemma_mul_inequality(0, an, -bn);
            lemma_mul_basics(-bn);
        }
    } else {
        if bn >= 0 {
            lemma_mul_unary_negation(an, bn);
            lemma_mul_inequality(0, -an, bn);
            lemma_mul_basics(bn);
        } else {
            lemma_mul_unary_negation(an, bn);
            lemma_mul_unary_negation(-an, bn);
            lemma_mul_inequality(0, -an, -bn);
            lemma_mul_basics(-bn);
        }
    }
    let d1 = an * bd - bn * ad;
    let d2 = bn * ad - an * bd;
    assert(d1 == -d2);
    assert((if d1 >= 0 {
        d1
    } else {
        -d1
    }) == (if d2 >= 0 {
        d2
    } else {
        -d2
    }));
    lemma_mul_is_commutative(ad, bd);
}

pub proof fn lemma_rat_abs_sign(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_le(rat_zero(), a) ==> rat_eq(rat_abs(a), a),
        rat_le(a, rat_zero()) ==> rat_eq(rat_abs(a), rat_neg(a)),
{
    reveal(rat_le);
    reveal(rat_eq);
    reveal(rat_abs);
    reveal(rat_neg);
    lemma_mul_basics(a.num);
}

pub proof fn lemma_rat_abs_triangle(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_le(rat_abs(rat_add(a, b)), rat_add(rat_abs(a), rat_abs(b))),
{
    reveal(rat_le);
    reveal(rat_abs);
    reveal(rat_add);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let aabs = if an >= 0 {
        an
    } else {
        -an
    };
    let babs = if bn >= 0 {
        bn
    } else {
        -bn
    };
    let s = an * bd + bn * ad;
    let sabs = if s >= 0 {
        s
    } else {
        -s
    };
    lemma_mul_inequality(-aabs, an, bd);
    lemma_mul_inequality(an, aabs, bd);
    lemma_mul_unary_negation(aabs, bd);
    lemma_mul_inequality(-babs, bn, ad);
    lemma_mul_inequality(bn, babs, ad);
    lemma_mul_unary_negation(babs, ad);
    assert(sabs <= aabs * bd + babs * ad);
    lemma_mul_inequality(sabs, aabs * bd + babs * ad, ad * bd);
}

pub proof fn lemma_rat_abs_sub_triangle(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_le(rat_abs(rat_sub(a, c)), rat_add(rat_abs(rat_sub(a, b)), rat_abs(rat_sub(b, c)))),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(a, c);
    let ab = rat_sub(a, b);
    let bc = rat_sub(b, c);
    let ac = rat_sub(a, c);
    let an = a.num;
    let ad = a.den as int;
    let bn = b.num;
    let bd = b.den as int;
    let cn = c.num;
    let cd = c.den as int;
    assert(rat_eq(ac, rat_add(ab, bc))) by {
        reveal(rat_eq);
        reveal(rat_add);
        reveal(rat_sub);
        let sum = rat_add(ab, bc);
        let b2 = bd * bd;
        // Show `sum.num == b2 * ac.num` and `sum.den == b2 * ac.den`.
        lemma_mul_is_distributive_sub_other_way(bd * cd, an * bd, bn * ad);
        lemma_mul_is_distributive_sub_other_way(ad * bd, bn * cd, cn * bd);
        lemma_int_swap_mul4(an, bd, bd, cd);
        lemma_mul_is_commutative(an * bd, bd * cd);
        lemma_int_swap_mul4(bd, an, bd, cd);
        lemma_int_swap_mul4(bn, ad, bd, cd);
        lemma_int_swap_mul4(bn, cd, ad, bd);
        lemma_mul_is_commutative(cd, ad);
        lemma_int_swap_mul4(cn, bd, ad, bd);
        lemma_mul_is_commutative(ad, bd);
        lemma_int_swap_mul4(bd, cn, bd, ad);
        lemma_mul_is_distributive_sub(b2, an * cd, cn * ad);
        assert((an * bd) * (bd * cd) == b2 * (an * cd)) by {
            lemma_int_swap_mul4(an, bd, cd, bd);
            lemma_mul_is_commutative(bd, cd);
            lemma_mul_is_commutative(an * cd, bd * bd);
        }
        assert((bn * ad) * (bd * cd) == (bn * cd) * (ad * bd)) by {
            lemma_int_swap_mul4(bn, ad, cd, bd);
            lemma_mul_is_commutative(bd, cd);
            lemma_int_swap_mul4(bn, cd, ad, bd);
        }
        assert((cn * bd) * (ad * bd) == b2 * (cn * ad)) by {
            lemma_int_swap_mul4(cn, bd, ad, bd);
            lemma_mul_is_commutative(cn * ad, bd * bd);
        }
        assert(sum.num == b2 * ac.num);
        assert(sum.den as int == b2 * (ac.den as int)) by {
            lemma_int_swap_mul4(ad, bd, cd, bd);
            lemma_mul_is_commutative(bd, cd);
            lemma_mul_is_commutative(ad * cd, bd * bd);
        }
        lemma_mul_is_associative(ac.num, b2, ac.den as int);
        lemma_mul_is_commutative(ac.num, b2);
        lemma_mul_is_associative(b2, ac.num, ac.den as int);
    }
    lemma_rat_wf_ops(ab, bc);
    lemma_rat_abs_triangle(ab, bc);
    assert(rat_eq(rat_abs(ac), rat_abs(rat_add(ab, bc)))) by {
        reveal(rat_eq);
        reveal(rat_abs);
        let x = ac;
        let y = rat_add(ab, bc);
        assert(x.num * (y.den as int) == y.num * (x.den as int));
        lemma_mul_unary_negation(x.num, y.den as int);
        lemma_mul_unary_negation(y.num, x.den as int);
        if x.num >= 0 {
            lemma_mul_inequality(0, x.num, y.den as int);
            lemma_mul_basics(y.den as int);
            if y.num < 0 {
                lemma_mul_inequality(y.num, -1, x.den as int);
                lemma_mul_unary_negation(1, x.den as int);
                lemma_mul_basics(x.den as int);
                assert(false);
            }
        } else {
            lemma_mul_inequality(x.num, -1, y.den as int);
            lemma_mul_unary_negation(1, y.den as int);
            lemma_mul_basics(y.den as int);
            if y.num >= 0 {
                lemma_mul_inequality(0, y.num, x.den as int);
                lemma_mul_basics(x.den as int);
                assert(false);
            }
        }
    }
    lemma_rat_wf_ops(bc, ab);
    lemma_rat_wf_ops(rat_add(ab, bc), ac);
    lemma_rat_wf_ops(ac, rat_add(ab, bc));
    lemma_rat_wf_ops(rat_abs(ab), rat_abs(bc));
    lemma_rat_eq_refl(rat_add(rat_abs(ab), rat_abs(bc)));
    lemma_rat_eq_le_congr(
        rat_abs(ac),
        rat_abs(rat_add(ab, bc)),
        rat_add(rat_abs(ab), rat_abs(bc)),
        rat_add(rat_abs(ab), rat_abs(bc)),
    );
}

pub proof fn lemma_rat_max_min_props(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_le(a, rat_max(a, b)),
        rat_le(b, rat_max(a, b)),
        rat_le(rat_min(a, b), a),
        rat_le(rat_min(a, b), b),
{
    lemma_rat_order_props(a, b);
    lemma_rat_order_props(b, a);
}

pub proof fn lemma_rat_add_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
    ensures
        rat_eq(rat_add(a1, b1), rat_add(a2, b2)),
{
    lemma_rat_order_props(a1, a2);
    lemma_rat_order_props(b1, b2);
    lemma_rat_wf_ops(a1, b1);
    lemma_rat_wf_ops(a2, b2);
    lemma_rat_add_le_compat(a1, a2, b1, b2);
    lemma_rat_add_le_compat(a2, a1, b2, b1);
    lemma_rat_le_antisym(rat_add(a1, b1), rat_add(a2, b2));
}

pub proof fn lemma_rat_sub_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
    ensures
        rat_eq(rat_sub(a1, b1), rat_sub(a2, b2)),
{
    lemma_rat_order_props(a1, a2);
    lemma_rat_order_props(b1, b2);
    lemma_rat_wf_ops(a1, b1);
    lemma_rat_wf_ops(a2, b2);
    lemma_rat_sub_le_compat(a1, a2, b1, b2);
    lemma_rat_sub_le_compat(a2, a1, b2, b1);
    lemma_rat_le_antisym(rat_sub(a1, b1), rat_sub(a2, b2));
}

pub proof fn lemma_rat_mul_congr(a1: SpecRat, a2: SpecRat, b1: SpecRat, b2: SpecRat)
    requires
        rat_wf(a1),
        rat_wf(a2),
        rat_wf(b1),
        rat_wf(b2),
        rat_eq(a1, a2),
        rat_eq(b1, b2),
    ensures
        rat_eq(rat_mul(a1, b1), rat_mul(a2, b2)),
{
    reveal(rat_eq);
    reveal(rat_mul);
    lemma_int_swap_mul4(a1.num, b1.num, a2.den as int, b2.den as int);
    lemma_int_swap_mul4(a2.num, b2.num, a1.den as int, b1.den as int);
    assert((a1.num * (a2.den as int)) * (b1.num * (b2.den as int)) == (a2.num * (a1.den as int)) * (
    b2.num * (b1.den as int)));
}

pub proof fn lemma_rat_abs_congr(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_eq(a, b),
    ensures
        rat_eq(rat_abs(a), rat_abs(b)),
{
    reveal(rat_eq);
    reveal(rat_abs);
    lemma_mul_unary_negation(a.num, b.den as int);
    lemma_mul_unary_negation(b.num, a.den as int);
    if a.num >= 0 {
        lemma_mul_inequality(0, a.num, b.den as int);
        lemma_mul_basics(b.den as int);
        if b.num < 0 {
            lemma_mul_inequality(b.num, -1, a.den as int);
            lemma_mul_unary_negation(1, a.den as int);
            lemma_mul_basics(a.den as int);
            assert(false);
        }
    } else {
        lemma_mul_inequality(a.num, -1, b.den as int);
        lemma_mul_unary_negation(1, b.den as int);
        lemma_mul_basics(b.den as int);
        if b.num >= 0 {
            lemma_mul_inequality(0, b.num, a.den as int);
            lemma_mul_basics(a.den as int);
            assert(false);
        }
    }
}

pub proof fn lemma_rat_sub_as_add_neg(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_sub(a, b), rat_add(a, rat_neg(b))),
{
    reveal(rat_eq);
    reveal(rat_sub);
    reveal(rat_add);
    reveal(rat_neg);
    lemma_mul_is_commutative(-b.num, a.den as int);
    lemma_mul_is_commutative(b.num, a.den as int);
    lemma_mul_unary_negation(a.den as int, b.num);
    assert(a.num * (b.den as int) - b.num * (a.den as int) == a.num * (b.den as int) + (-b.num) * (
    a.den as int));
}

pub proof fn lemma_rat_neg_add(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_eq(rat_neg(rat_add(a, b)), rat_add(rat_neg(a), rat_neg(b))),
{
    reveal(rat_eq);
    reveal(rat_neg);
    reveal(rat_add);
    lemma_mul_unary_negation(a.num, b.den as int);
    lemma_mul_unary_negation(b.num, a.den as int);
    assert(-(a.num * (b.den as int) + b.num * (a.den as int)) == (-a.num) * (b.den as int) + (
    -b.num) * (a.den as int));
}

pub proof fn lemma_rat_mul_distrib_add_right(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(rat_add(a, b), c), rat_add(rat_mul(a, c), rat_mul(b, c))),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(c, a);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(rat_add(a, b), c);
    lemma_rat_wf_ops(c, rat_add(a, b));
    lemma_rat_wf_ops(rat_mul(a, c), rat_mul(b, c));
    lemma_rat_wf_ops(rat_mul(c, a), rat_mul(c, b));
    lemma_rat_mul_comm(rat_add(a, b), c);
    lemma_rat_mul_distrib_add_left(c, a, b);
    lemma_rat_mul_comm(c, a);
    lemma_rat_mul_comm(c, b);
    lemma_rat_add_congr(rat_mul(c, a), rat_mul(a, c), rat_mul(c, b), rat_mul(b, c));
    lemma_rat_eq_trans(
        rat_mul(rat_add(a, b), c),
        rat_mul(c, rat_add(a, b)),
        rat_add(rat_mul(c, a), rat_mul(c, b)),
    );
    lemma_rat_eq_trans(
        rat_mul(rat_add(a, b), c),
        rat_add(rat_mul(c, a), rat_mul(c, b)),
        rat_add(rat_mul(a, c), rat_mul(b, c)),
    );
}

pub proof fn lemma_rat_mul_distrib_sub_right(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(rat_sub(a, b), c), rat_sub(rat_mul(a, c), rat_mul(b, c))),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(c, a);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(rat_sub(a, b), c);
    lemma_rat_wf_ops(c, rat_sub(a, b));
    lemma_rat_wf_ops(rat_mul(a, c), rat_mul(b, c));
    lemma_rat_wf_ops(rat_mul(c, a), rat_mul(c, b));
    lemma_rat_mul_comm(rat_sub(a, b), c);
    lemma_rat_mul_distrib_sub_left(c, a, b);
    lemma_rat_mul_comm(c, a);
    lemma_rat_mul_comm(c, b);
    lemma_rat_sub_congr(rat_mul(c, a), rat_mul(a, c), rat_mul(c, b), rat_mul(b, c));
    lemma_rat_eq_trans(
        rat_mul(rat_sub(a, b), c),
        rat_mul(c, rat_sub(a, b)),
        rat_sub(rat_mul(c, a), rat_mul(c, b)),
    );
    lemma_rat_eq_trans(
        rat_mul(rat_sub(a, b), c),
        rat_sub(rat_mul(c, a), rat_mul(c, b)),
        rat_sub(rat_mul(a, c), rat_mul(b, c)),
    );
}

pub proof fn lemma_rat_mul_swap_left(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(a, rat_mul(b, c)), rat_mul(b, rat_mul(a, c))),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(b, a);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(rat_mul(a, b), c);
    lemma_rat_wf_ops(rat_mul(b, a), c);
    lemma_rat_wf_ops(a, rat_mul(b, c));
    lemma_rat_wf_ops(b, rat_mul(a, c));
    lemma_rat_mul_assoc(a, b, c);
    lemma_rat_eq_sym(rat_mul(rat_mul(a, b), c), rat_mul(a, rat_mul(b, c)));
    lemma_rat_mul_comm(a, b);
    lemma_rat_eq_refl(c);
    lemma_rat_mul_congr(rat_mul(a, b), rat_mul(b, a), c, c);
    lemma_rat_mul_assoc(b, a, c);
    lemma_rat_eq_trans(
        rat_mul(a, rat_mul(b, c)),
        rat_mul(rat_mul(a, b), c),
        rat_mul(rat_mul(b, a), c),
    );
    lemma_rat_eq_trans(
        rat_mul(a, rat_mul(b, c)),
        rat_mul(rat_mul(b, a), c),
        rat_mul(b, rat_mul(a, c)),
    );
}

pub proof fn lemma_rat_add_rot3(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_add(rat_add(a, b), c), rat_add(rat_add(a, c), b)),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(rat_add(a, b), c);
    lemma_rat_wf_ops(rat_add(a, c), b);
    lemma_rat_wf_ops(a, rat_add(b, c));
    lemma_rat_wf_ops(a, rat_add(c, b));
    lemma_rat_add_assoc(a, b, c);
    lemma_rat_add_comm(b, c);
    lemma_rat_eq_refl(a);
    lemma_rat_add_congr(a, a, rat_add(b, c), rat_add(c, b));
    lemma_rat_add_assoc(a, c, b);
    lemma_rat_eq_sym(rat_add(rat_add(a, c), b), rat_add(a, rat_add(c, b)));
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), c),
        rat_add(a, rat_add(b, c)),
        rat_add(a, rat_add(c, b)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), c),
        rat_add(a, rat_add(c, b)),
        rat_add(rat_add(a, c), b),
    );
}

pub proof fn lemma_rat_add_shuffle4(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
    ensures
        rat_eq(rat_add(rat_add(a, b), rat_add(c, d)), rat_add(rat_add(a, c), rat_add(b, d))),
{
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(c, d);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, d);
    lemma_rat_wf_ops(rat_add(a, b), c);
    lemma_rat_wf_ops(rat_add(a, c), b);
    lemma_rat_wf_ops(rat_add(rat_add(a, b), c), d);
    lemma_rat_wf_ops(rat_add(rat_add(a, c), b), d);
    lemma_rat_wf_ops(rat_add(a, b), rat_add(c, d));
    lemma_rat_wf_ops(rat_add(a, c), rat_add(b, d));
    lemma_rat_add_assoc(rat_add(a, b), c, d);
    lemma_rat_eq_sym(rat_add(rat_add(rat_add(a, b), c), d), rat_add(rat_add(a, b), rat_add(c, d)));
    lemma_rat_add_rot3(a, b, c);
    lemma_rat_eq_refl(d);
    lemma_rat_add_congr(rat_add(rat_add(a, b), c), rat_add(rat_add(a, c), b), d, d);
    lemma_rat_add_assoc(rat_add(a, c), b, d);
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), rat_add(c, d)),
        rat_add(rat_add(rat_add(a, b), c), d),
        rat_add(rat_add(rat_add(a, c), b), d),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(a, b), rat_add(c, d)),
        rat_add(rat_add(rat_add(a, c), b), d),
        rat_add(rat_add(a, c), rat_add(b, d)),
    );
}

pub proof fn lemma_rat_sub_add_shuffle(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
    ensures
        rat_eq(rat_sub(rat_add(a, b), rat_add(c, d)), rat_add(rat_sub(a, c), rat_sub(b, d))),
{
    let nc = rat_neg(c);
    let nd = rat_neg(d);
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(c, d);
    lemma_rat_wf_ops(d, c);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, d);
    lemma_rat_wf_ops(a, nc);
    lemma_rat_wf_ops(b, nd);
    lemma_rat_wf_ops(nc, nd);
    lemma_rat_wf_ops(rat_add(c, d), rat_add(a, b));
    lemma_rat_wf_ops(rat_add(a, b), rat_add(c, d));
    lemma_rat_wf_ops(rat_add(a, b), rat_neg(rat_add(c, d)));
    lemma_rat_wf_ops(rat_add(a, b), rat_add(nc, nd));
    lemma_rat_wf_ops(rat_add(a, nc), rat_add(b, nd));
    lemma_rat_wf_ops(rat_sub(a, c), rat_sub(b, d));
    lemma_rat_eq_refl(rat_add(a, b));
    lemma_rat_sub_as_add_neg(rat_add(a, b), rat_add(c, d));
    lemma_rat_neg_add(c, d);
    lemma_rat_add_congr(rat_add(a, b), rat_add(a, b), rat_neg(rat_add(c, d)), rat_add(nc, nd));
    lemma_rat_add_shuffle4(a, b, nc, nd);
    lemma_rat_sub_as_add_neg(a, c);
    lemma_rat_sub_as_add_neg(b, d);
    lemma_rat_eq_sym(rat_sub(a, c), rat_add(a, nc));
    lemma_rat_eq_sym(rat_sub(b, d), rat_add(b, nd));
    lemma_rat_add_congr(rat_add(a, nc), rat_sub(a, c), rat_add(b, nd), rat_sub(b, d));
    lemma_rat_eq_trans(
        rat_sub(rat_add(a, b), rat_add(c, d)),
        rat_add(rat_add(a, b), rat_neg(rat_add(c, d))),
        rat_add(rat_add(a, b), rat_add(nc, nd)),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_add(a, b), rat_add(c, d)),
        rat_add(rat_add(a, b), rat_add(nc, nd)),
        rat_add(rat_add(a, nc), rat_add(b, nd)),
    );
    lemma_rat_eq_trans(
        rat_sub(rat_add(a, b), rat_add(c, d)),
        rat_add(rat_add(a, nc), rat_add(b, nd)),
        rat_add(rat_sub(a, c), rat_sub(b, d)),
    );
}

pub proof fn lemma_rat_add_sub_comm(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_add(rat_sub(a, b), c), rat_sub(rat_add(a, c), b)),
        rat_eq(rat_add(rat_sub(a, b), c), rat_sub(a, rat_add(b, rat_neg(c)))),
{
    let nb = rat_neg(b);
    let nc = rat_neg(c);
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(a, nb);
    lemma_rat_wf_ops(rat_sub(a, b), c);
    lemma_rat_wf_ops(rat_add(a, nb), c);
    lemma_rat_wf_ops(rat_add(a, c), nb);
    lemma_rat_wf_ops(rat_add(a, c), b);
    lemma_rat_eq_refl(a);
    lemma_rat_eq_refl(nb);
    lemma_rat_eq_refl(c);
    lemma_rat_sub_as_add_neg(a, b);
    lemma_rat_add_congr(rat_sub(a, b), rat_add(a, nb), c, c);
    lemma_rat_add_rot3(a, nb, c);
    lemma_rat_sub_as_add_neg(rat_add(a, c), b);
    lemma_rat_eq_sym(rat_sub(rat_add(a, c), b), rat_add(rat_add(a, c), nb));
    lemma_rat_eq_trans(
        rat_add(rat_sub(a, b), c),
        rat_add(rat_add(a, nb), c),
        rat_add(rat_add(a, c), nb),
    );
    lemma_rat_eq_trans(
        rat_add(rat_sub(a, b), c),
        rat_add(rat_add(a, c), nb),
        rat_sub(rat_add(a, c), b),
    );

    // Second identity: `(a - b) + c == a - (b + (-c))`.
    lemma_rat_wf_ops(b, nc);
    lemma_rat_wf_ops(nb, c);
    lemma_rat_wf_ops(rat_add(b, nc), a);
    lemma_rat_wf_ops(a, rat_add(nb, c));
    lemma_rat_wf_ops(a, rat_add(b, nc));
    lemma_rat_wf_ops(a, rat_neg(rat_add(b, nc)));
    lemma_rat_wf_ops(nc, nc);
    lemma_rat_wf_ops(nb, rat_neg(nc));
    lemma_rat_neg_props(c, c);
    lemma_rat_neg_add(b, nc);
    lemma_rat_add_congr(nb, nb, rat_neg(nc), c);
    lemma_rat_eq_trans(rat_neg(rat_add(b, nc)), rat_add(nb, rat_neg(nc)), rat_add(nb, c));
    lemma_rat_eq_sym(rat_neg(rat_add(b, nc)), rat_add(nb, c));
    lemma_rat_add_assoc(a, nb, c);
    lemma_rat_add_congr(a, a, rat_add(nb, c), rat_neg(rat_add(b, nc)));
    lemma_rat_sub_as_add_neg(a, rat_add(b, nc));
    lemma_rat_eq_sym(rat_sub(a, rat_add(b, nc)), rat_add(a, rat_neg(rat_add(b, nc))));
    lemma_rat_eq_trans(
        rat_add(rat_sub(a, b), c),
        rat_add(rat_add(a, nb), c),
        rat_add(a, rat_add(nb, c)),
    );
    lemma_rat_eq_trans(
        rat_add(rat_sub(a, b), c),
        rat_add(a, rat_add(nb, c)),
        rat_add(a, rat_neg(rat_add(b, nc))),
    );
    lemma_rat_eq_trans(
        rat_add(rat_sub(a, b), c),
        rat_add(a, rat_neg(rat_add(b, nc))),
        rat_sub(a, rat_add(b, nc)),
    );
}

pub proof fn lemma_rat_le_add_shift(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_le(a, rat_add(b, c)) <==> rat_le(rat_sub(a, c), b),
        rat_le(rat_sub(a, b), c) <==> rat_le(a, rat_add(b, c)),
{
    broadcast use group_rat_order;

    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(rat_add(b, c), c);
    lemma_rat_wf_ops(rat_sub(a, c), c);
    lemma_rat_wf_ops(rat_sub(a, b), b);
    lemma_rat_wf_ops(rat_add(c, b), b);
    lemma_rat_sub_add_cancel(b, c);
    lemma_rat_sub_add_cancel(a, c);
    lemma_rat_sub_add_cancel(a, b);
    lemma_rat_add_comm(b, c);
    if rat_le(a, rat_add(b, c)) {
        lemma_rat_sub_le_compat(a, rat_add(b, c), c, c);
        lemma_rat_eq_le_congr(rat_sub(a, c), rat_sub(a, c), rat_sub(rat_add(b, c), c), b);
    }
    if rat_le(rat_sub(a, c), b) {
        lemma_rat_add_le_compat(rat_sub(a, c), b, c, c);
        lemma_rat_eq_le_congr(rat_add(rat_sub(a, c), c), a, rat_add(b, c), rat_add(b, c));
    }
    if rat_le(rat_sub(a, b), c) {
        lemma_rat_add_le_compat(rat_sub(a, b), c, b, b);
        lemma_rat_add_comm(c, b);
        lemma_rat_eq_le_congr(rat_add(rat_sub(a, b), b), a, rat_add(c, b), rat_add(b, c));
    }
    if rat_le(a, rat_add(b, c)) {
        lemma_rat_eq_le_congr(a, a, rat_add(b, c), rat_add(c, b));
        lemma_rat_sub_le_compat(a, rat_add(c, b), b, b);
        lemma_rat_sub_add_cancel(c, b);
        lemma_rat_eq_le_congr(rat_sub(a, b), rat_sub(a, b), rat_sub(rat_add(c, b), b), c);
    }
}

pub proof fn lemma_rat_abs_le_band_iff(h: SpecRat, x: SpecRat, b: SpecRat)
    requires
        rat_wf(h),
        rat_wf(x),
        rat_wf(b),
    ensures
        rat_le(rat_abs(rat_sub(h, x)), b) <==> (rat_le(rat_sub(x, b), h) && rat_le(
            h,
            rat_add(x, b),
        )),
{
    broadcast use group_rat_order;

    lemma_rat_wf_ops(h, x);
    lemma_rat_wf_ops(x, b);
    lemma_rat_wf_ops(b, x);
    lemma_rat_wf_ops(rat_neg(b), x);
    lemma_rat_wf_ops(x, rat_neg(b));
    lemma_rat_wf_ops(rat_sub(h, x), x);
    lemma_rat_wf_ops(rat_add(rat_neg(b), x), x);
    lemma_rat_abs_props(rat_sub(h, x), b);
    lemma_rat_le_add_shift(h, x, b);
    lemma_rat_add_comm(rat_neg(b), x);
    lemma_rat_sub_as_add_neg(x, b);
    lemma_rat_eq_sym(rat_sub(x, b), rat_add(x, rat_neg(b)));
    lemma_rat_eq_trans(rat_add(rat_neg(b), x), rat_add(x, rat_neg(b)), rat_sub(x, b));
    // `rat_le(-b, h - x) <==> rat_le(-b + x, h) <==> rat_le(x - b, h)`.
    if rat_le(rat_neg(b), rat_sub(h, x)) {
        lemma_rat_add_le_compat(rat_neg(b), rat_sub(h, x), x, x);
        lemma_rat_sub_add_cancel(h, x);
        lemma_rat_eq_le_congr(rat_add(rat_neg(b), x), rat_sub(x, b), rat_add(rat_sub(h, x), x), h);
    }
    if rat_le(rat_sub(x, b), h) {
        lemma_rat_eq_le_congr(rat_sub(x, b), rat_add(rat_neg(b), x), h, h);
        lemma_rat_sub_le_compat(rat_add(rat_neg(b), x), h, x, x);
        lemma_rat_sub_add_cancel(rat_neg(b), x);
        lemma_rat_eq_le_congr(
            rat_sub(rat_add(rat_neg(b), x), x),
            rat_neg(b),
            rat_sub(h, x),
            rat_sub(h, x),
        );
    }
}

pub proof fn lemma_rat_mul_le_nonpos(c: SpecRat, a: SpecRat, b: SpecRat)
    requires
        rat_wf(c),
        rat_wf(a),
        rat_wf(b),
        rat_le(c, rat_zero()),
        rat_le(a, b),
    ensures
        rat_le(rat_mul(c, b), rat_mul(c, a)),
        rat_le(rat_mul(b, c), rat_mul(a, c)),
{
    let nc = rat_neg(c);
    lemma_rat_wf_ops(c, a);
    lemma_rat_wf_ops(c, b);
    lemma_rat_wf_ops(a, c);
    lemma_rat_wf_ops(b, c);
    lemma_rat_wf_ops(nc, a);
    lemma_rat_wf_ops(nc, b);
    lemma_rat_neg_props(c, rat_zero());
    assert(rat_neg(rat_zero()) == rat_zero()) by {
        reveal(rat_neg);
    }
    lemma_rat_mul_le_nonneg(nc, a, b);
    assert(rat_neg(rat_mul(nc, a)) == rat_mul(c, a) && rat_neg(rat_mul(nc, b)) == rat_mul(c, b))
        by {
        reveal(rat_neg);
        reveal(rat_mul);
        lemma_mul_unary_negation(c.num, a.num);
        lemma_mul_unary_negation(c.num, b.num);
    }
    lemma_rat_neg_props(rat_mul(nc, a), rat_mul(nc, b));
    lemma_rat_mul_comm(c, a);
    lemma_rat_mul_comm(c, b);
    lemma_rat_eq_le_congr(rat_mul(c, b), rat_mul(b, c), rat_mul(c, a), rat_mul(a, c));
}

proof fn lemma_rat_f_lo_hi_eq_nonneg(r: SpecRat, t: SpecRat)
    requires
        rat_wf(r),
        rat_wf(t),
        rat_le(rat_zero(), t),
    ensures
        rat_eq(rat_add(t, rat_mul(r, rat_abs(t))), rat_mul(rat_add(rat_one(), r), t)),
        rat_eq(rat_sub(t, rat_mul(r, rat_abs(t))), rat_mul(rat_sub(rat_one(), r), t)),
{
    let p_r = rat_add(rat_one(), r);
    let m_r = rat_sub(rat_one(), r);
    lemma_rat_wf_ops(rat_one(), r);
    lemma_rat_wf_ops(rat_one(), t);
    lemma_rat_wf_ops(r, t);
    lemma_rat_wf_ops(p_r, t);
    lemma_rat_wf_ops(m_r, t);
    lemma_rat_wf_ops(t, rat_mul(r, t));
    lemma_rat_wf_ops(rat_mul(rat_one(), t), rat_mul(r, t));
    lemma_rat_mul_one_zero(t);
    lemma_rat_mul_distrib_add_right(rat_one(), r, t);
    lemma_rat_mul_distrib_sub_right(rat_one(), r, t);
    assert(rat_abs(t) == t) by {
        reveal(rat_abs);
        reveal(rat_le);
        lemma_mul_basics(t.num);
    }
    lemma_rat_order_props(rat_mul(r, t), rat_mul(r, t));
    lemma_rat_eq_sym(rat_mul(rat_one(), t), t);
    lemma_rat_add_congr(t, rat_mul(rat_one(), t), rat_mul(r, t), rat_mul(r, t));
    lemma_rat_sub_congr(t, rat_mul(rat_one(), t), rat_mul(r, t), rat_mul(r, t));
    lemma_rat_eq_sym(rat_mul(p_r, t), rat_add(rat_mul(rat_one(), t), rat_mul(r, t)));
    lemma_rat_eq_sym(rat_mul(m_r, t), rat_sub(rat_mul(rat_one(), t), rat_mul(r, t)));
    lemma_rat_eq_trans(
        rat_add(t, rat_mul(r, t)),
        rat_add(rat_mul(rat_one(), t), rat_mul(r, t)),
        rat_mul(p_r, t),
    );
    lemma_rat_eq_trans(
        rat_sub(t, rat_mul(r, t)),
        rat_sub(rat_mul(rat_one(), t), rat_mul(r, t)),
        rat_mul(m_r, t),
    );
}

proof fn lemma_rat_nonpos_abs_mul(r: SpecRat, t: SpecRat)
    requires
        rat_wf(r),
        rat_wf(t),
        rat_le(t, rat_zero()),
    ensures
        rat_eq(rat_abs(t), rat_neg(t)),
        rat_mul(r, rat_neg(t)) == rat_neg(rat_mul(r, t)),
{
    reveal(rat_abs);
    reveal(rat_neg);
    reveal(rat_mul);
    reveal(rat_eq);
    reveal(rat_le);
    lemma_mul_basics(t.num);
    lemma_mul_unary_negation(r.num, t.num);
}

proof fn lemma_rat_mul_swap4(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
    ensures
        rat_eq(rat_mul(rat_mul(a, b), rat_mul(c, d)), rat_mul(rat_mul(a, c), rat_mul(b, d))),
{
    reveal(rat_eq);
    reveal(rat_mul);
    lemma_int_swap_mul4(a.num, b.num, c.num, d.num);
    lemma_int_swap_mul4(a.den as int, b.den as int, c.den as int, d.den as int);
    lemma_mul_is_commutative(a.num * c.num, b.num * d.num);
    lemma_mul_is_commutative((a.den * c.den) as int, (b.den * d.den) as int);
}

proof fn lemma_rat_f_lo_hi_eq_nonpos(r: SpecRat, t: SpecRat)
    requires
        rat_wf(r),
        rat_wf(t),
        rat_le(t, rat_zero()),
    ensures
        rat_eq(rat_add(t, rat_mul(r, rat_abs(t))), rat_mul(rat_sub(rat_one(), r), t)),
        rat_eq(rat_sub(t, rat_mul(r, rat_abs(t))), rat_mul(rat_add(rat_one(), r), t)),
{
    let p_r = rat_add(rat_one(), r);
    let m_r = rat_sub(rat_one(), r);
    lemma_rat_wf_ops(rat_one(), r);
    lemma_rat_wf_ops(rat_one(), t);
    lemma_rat_wf_ops(t, t);
    lemma_rat_wf_ops(r, t);
    lemma_rat_wf_ops(r, rat_abs(t));
    lemma_rat_wf_ops(r, rat_neg(t));
    lemma_rat_wf_ops(p_r, t);
    lemma_rat_wf_ops(m_r, t);
    lemma_rat_wf_ops(rat_mul(r, t), rat_mul(r, t));
    lemma_rat_wf_ops(rat_neg(rat_mul(r, t)), rat_neg(rat_mul(r, t)));
    lemma_rat_wf_ops(t, rat_mul(r, rat_abs(t)));
    lemma_rat_wf_ops(t, rat_neg(rat_mul(r, t)));
    lemma_rat_wf_ops(t, rat_mul(r, t));
    lemma_rat_wf_ops(t, rat_neg(rat_neg(rat_mul(r, t))));
    lemma_rat_wf_ops(rat_mul(rat_one(), t), rat_mul(r, t));
    lemma_rat_mul_one_zero(t);
    lemma_rat_mul_distrib_add_right(rat_one(), r, t);
    lemma_rat_mul_distrib_sub_right(rat_one(), r, t);
    lemma_rat_nonpos_abs_mul(r, t);
    lemma_rat_order_props(r, r);
    lemma_rat_order_props(t, t);
    lemma_rat_order_props(rat_mul(r, t), rat_mul(r, t));
    lemma_rat_eq_sym(rat_mul(rat_one(), t), t);
    lemma_rat_mul_congr(r, r, rat_abs(t), rat_neg(t));
    assert(rat_eq(rat_add(t, rat_mul(r, rat_abs(t))), rat_mul(m_r, t))) by {
        lemma_rat_add_congr(t, t, rat_mul(r, rat_abs(t)), rat_neg(rat_mul(r, t)));
        lemma_rat_sub_as_add_neg(t, rat_mul(r, t));
        lemma_rat_eq_sym(rat_sub(t, rat_mul(r, t)), rat_add(t, rat_neg(rat_mul(r, t))));
        lemma_rat_sub_congr(t, rat_mul(rat_one(), t), rat_mul(r, t), rat_mul(r, t));
        lemma_rat_eq_sym(rat_mul(m_r, t), rat_sub(rat_mul(rat_one(), t), rat_mul(r, t)));
        lemma_rat_eq_trans(
            rat_add(t, rat_mul(r, rat_abs(t))),
            rat_add(t, rat_neg(rat_mul(r, t))),
            rat_sub(t, rat_mul(r, t)),
        );
        lemma_rat_eq_trans(
            rat_add(t, rat_mul(r, rat_abs(t))),
            rat_sub(t, rat_mul(r, t)),
            rat_sub(rat_mul(rat_one(), t), rat_mul(r, t)),
        );
        lemma_rat_eq_trans(
            rat_add(t, rat_mul(r, rat_abs(t))),
            rat_sub(rat_mul(rat_one(), t), rat_mul(r, t)),
            rat_mul(m_r, t),
        );
    }
    assert(rat_eq(rat_sub(t, rat_mul(r, rat_abs(t))), rat_mul(p_r, t))) by {
        lemma_rat_sub_congr(t, t, rat_mul(r, rat_abs(t)), rat_neg(rat_mul(r, t)));
        lemma_rat_sub_as_add_neg(t, rat_neg(rat_mul(r, t)));
        lemma_rat_neg_props(rat_mul(r, t), rat_mul(r, t));
        lemma_rat_add_congr(
            t,
            rat_mul(rat_one(), t),
            rat_neg(rat_neg(rat_mul(r, t))),
            rat_mul(r, t),
        );
        lemma_rat_eq_sym(rat_mul(p_r, t), rat_add(rat_mul(rat_one(), t), rat_mul(r, t)));
        lemma_rat_eq_trans(
            rat_sub(t, rat_mul(r, rat_abs(t))),
            rat_sub(t, rat_neg(rat_mul(r, t))),
            rat_add(t, rat_neg(rat_neg(rat_mul(r, t)))),
        );
        lemma_rat_eq_trans(
            rat_sub(t, rat_mul(r, rat_abs(t))),
            rat_add(t, rat_neg(rat_neg(rat_mul(r, t)))),
            rat_add(rat_mul(rat_one(), t), rat_mul(r, t)),
        );
        lemma_rat_eq_trans(
            rat_sub(t, rat_mul(r, rat_abs(t))),
            rat_add(rat_mul(rat_one(), t), rat_mul(r, t)),
            rat_mul(p_r, t),
        );
    }
}

/// Monotonicity of `t + r * |t|` and `t - r * |t|` for `0 <= r <= 1`.
pub proof fn lemma_rat_f_lo_hi_monotone(r: SpecRat, t1: SpecRat, t2: SpecRat)
    requires
        rat_wf(r),
        rat_wf(t1),
        rat_wf(t2),
        rat_le(rat_zero(), r),
        rat_le(r, rat_one()),
        rat_le(t1, t2),
    ensures
        rat_le(rat_add(t1, rat_mul(r, rat_abs(t1))), rat_add(t2, rat_mul(r, rat_abs(t2)))),
        rat_le(rat_sub(t1, rat_mul(r, rat_abs(t1))), rat_sub(t2, rat_mul(r, rat_abs(t2)))),
    decreases
            (if t1.num < 0 && t2.num > 0 {
                1int
            } else {
                0int
            }),
{
    let p_r = rat_add(rat_one(), r);
    let m_r = rat_sub(rat_one(), r);
    lemma_rat_wf_ops(rat_one(), r);
    lemma_rat_wf_ops(t1, t2);
    lemma_rat_wf_ops(t2, t1);
    lemma_rat_wf_ops(rat_zero(), rat_zero());
    lemma_rat_wf_ops(rat_one(), rat_one());
    lemma_rat_wf_ops(r, rat_abs(t1));
    lemma_rat_wf_ops(r, rat_abs(t2));
    lemma_rat_wf_ops(t1, rat_mul(r, rat_abs(t1)));
    lemma_rat_wf_ops(t2, rat_mul(r, rat_abs(t2)));
    lemma_rat_wf_ops(p_r, t1);
    lemma_rat_wf_ops(p_r, t2);
    lemma_rat_wf_ops(m_r, t1);
    lemma_rat_wf_ops(m_r, t2);
    lemma_rat_from_int_order(0, 1);
    lemma_rat_order_props(rat_zero(), rat_zero());
    lemma_rat_order_props(rat_zero(), t1);
    lemma_rat_order_props(t2, rat_zero());
    lemma_rat_order_props(rat_one(), rat_one());
    lemma_rat_order_props(m_r, m_r);
    lemma_rat_add_le_compat(rat_zero(), rat_one(), rat_zero(), r);
    lemma_rat_add_zero(rat_zero());
    lemma_rat_order_props(rat_add(rat_zero(), rat_zero()), rat_zero());
    lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), p_r);
    lemma_rat_sub_le_compat(rat_one(), rat_one(), rat_one(), r);
    lemma_rat_sub_as_add_neg(rat_one(), rat_one());
    lemma_rat_neg_props(rat_one(), rat_one());
    lemma_rat_wf_ops(rat_one(), rat_neg(rat_one()));
    lemma_rat_eq_trans(
        rat_sub(rat_one(), rat_one()),
        rat_add(rat_one(), rat_neg(rat_one())),
        rat_zero(),
    );
    lemma_rat_eq_sym(rat_sub(rat_one(), rat_one()), rat_zero());
    lemma_rat_eq_le_congr(rat_zero(), rat_sub(rat_one(), rat_one()), m_r, m_r);

    if rat_le(rat_zero(), t1) {
        lemma_rat_le_trans(rat_zero(), t1, t2);
        lemma_rat_f_lo_hi_eq_nonneg(r, t1);
        lemma_rat_f_lo_hi_eq_nonneg(r, t2);
        lemma_rat_eq_sym(rat_add(t1, rat_mul(r, rat_abs(t1))), rat_mul(p_r, t1));
        lemma_rat_eq_sym(rat_add(t2, rat_mul(r, rat_abs(t2))), rat_mul(p_r, t2));
        lemma_rat_eq_sym(rat_sub(t1, rat_mul(r, rat_abs(t1))), rat_mul(m_r, t1));
        lemma_rat_eq_sym(rat_sub(t2, rat_mul(r, rat_abs(t2))), rat_mul(m_r, t2));
        lemma_rat_mul_le_nonneg(p_r, t1, t2);
        lemma_rat_mul_le_nonneg(m_r, t1, t2);
        lemma_rat_eq_le_congr(
            rat_mul(p_r, t1),
            rat_add(t1, rat_mul(r, rat_abs(t1))),
            rat_mul(p_r, t2),
            rat_add(t2, rat_mul(r, rat_abs(t2))),
        );
        lemma_rat_eq_le_congr(
            rat_mul(m_r, t1),
            rat_sub(t1, rat_mul(r, rat_abs(t1))),
            rat_mul(m_r, t2),
            rat_sub(t2, rat_mul(r, rat_abs(t2))),
        );
    } else if rat_le(t2, rat_zero()) {
        lemma_rat_le_trans(t1, t2, rat_zero());
        lemma_rat_f_lo_hi_eq_nonpos(r, t1);
        lemma_rat_f_lo_hi_eq_nonpos(r, t2);
        lemma_rat_eq_sym(rat_add(t1, rat_mul(r, rat_abs(t1))), rat_mul(m_r, t1));
        lemma_rat_eq_sym(rat_add(t2, rat_mul(r, rat_abs(t2))), rat_mul(m_r, t2));
        lemma_rat_eq_sym(rat_sub(t1, rat_mul(r, rat_abs(t1))), rat_mul(p_r, t1));
        lemma_rat_eq_sym(rat_sub(t2, rat_mul(r, rat_abs(t2))), rat_mul(p_r, t2));
        lemma_rat_mul_le_nonneg(m_r, t1, t2);
        lemma_rat_mul_le_nonneg(p_r, t1, t2);
        lemma_rat_eq_le_congr(
            rat_mul(m_r, t1),
            rat_add(t1, rat_mul(r, rat_abs(t1))),
            rat_mul(m_r, t2),
            rat_add(t2, rat_mul(r, rat_abs(t2))),
        );
        lemma_rat_eq_le_congr(
            rat_mul(p_r, t1),
            rat_sub(t1, rat_mul(r, rat_abs(t1))),
            rat_mul(p_r, t2),
            rat_sub(t2, rat_mul(r, rat_abs(t2))),
        );
    } else {
        assert(t1.num < 0 && t2.num > 0) by {
            reveal(rat_le);
            lemma_mul_basics(t1.num);
            lemma_mul_basics(t2.num);
        }
        lemma_rat_f_lo_hi_monotone(r, t1, rat_zero());
        lemma_rat_f_lo_hi_monotone(r, rat_zero(), t2);
        lemma_rat_wf_ops(r, rat_abs(rat_zero()));
        lemma_rat_wf_ops(rat_zero(), rat_mul(r, rat_abs(rat_zero())));
        lemma_rat_le_trans(
            rat_add(t1, rat_mul(r, rat_abs(t1))),
            rat_add(rat_zero(), rat_mul(r, rat_abs(rat_zero()))),
            rat_add(t2, rat_mul(r, rat_abs(t2))),
        );
        lemma_rat_le_trans(
            rat_sub(t1, rat_mul(r, rat_abs(t1))),
            rat_sub(rat_zero(), rat_mul(r, rat_abs(rat_zero()))),
            rat_sub(t2, rat_mul(r, rat_abs(t2))),
        );
    }
}

/// `(r * x + a) + (r * y + b) == r * (x + y) + (a + b)`
pub proof fn lemma_rat_lin_combine_same_r(
    r: SpecRat,
    x: SpecRat,
    a: SpecRat,
    y: SpecRat,
    b: SpecRat,
)
    requires
        rat_wf(r),
        rat_wf(x),
        rat_wf(a),
        rat_wf(y),
        rat_wf(b),
    ensures
        rat_eq(
            rat_add(rat_add(rat_mul(r, x), a), rat_add(rat_mul(r, y), b)),
            rat_add(rat_mul(r, rat_add(x, y)), rat_add(a, b)),
        ),
{
    lemma_rat_wf_ops(r, x);
    lemma_rat_wf_ops(r, y);
    lemma_rat_wf_ops(x, y);
    lemma_rat_wf_ops(a, b);
    lemma_rat_wf_ops(r, rat_add(x, y));
    lemma_rat_wf_ops(rat_mul(r, x), a);
    lemma_rat_wf_ops(rat_mul(r, y), b);
    lemma_rat_wf_ops(rat_add(rat_mul(r, x), a), rat_add(rat_mul(r, y), b));
    lemma_rat_wf_ops(rat_mul(r, x), rat_mul(r, y));
    lemma_rat_wf_ops(rat_add(rat_mul(r, x), rat_mul(r, y)), rat_add(a, b));
    lemma_rat_wf_ops(rat_mul(r, rat_add(x, y)), rat_add(a, b));
    lemma_rat_add_shuffle4(rat_mul(r, x), a, rat_mul(r, y), b);
    lemma_rat_mul_distrib_add_left(r, x, y);
    lemma_rat_eq_sym(rat_mul(r, rat_add(x, y)), rat_add(rat_mul(r, x), rat_mul(r, y)));
    lemma_rat_eq_refl(rat_add(a, b));
    lemma_rat_add_congr(
        rat_add(rat_mul(r, x), rat_mul(r, y)),
        rat_mul(r, rat_add(x, y)),
        rat_add(a, b),
        rat_add(a, b),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(r, x), a), rat_add(rat_mul(r, y), b)),
        rat_add(rat_add(rat_mul(r, x), rat_mul(r, y)), rat_add(a, b)),
        rat_add(rat_mul(r, rat_add(x, y)), rat_add(a, b)),
    );
}

/// `(r1 * x + a1) + (r2 * x + a2) == (r1 + r2) * x + (a1 + a2)`
pub proof fn lemma_rat_lin_combine_same_x(
    r1: SpecRat,
    r2: SpecRat,
    x: SpecRat,
    a1: SpecRat,
    a2: SpecRat,
)
    requires
        rat_wf(r1),
        rat_wf(r2),
        rat_wf(x),
        rat_wf(a1),
        rat_wf(a2),
    ensures
        rat_eq(
            rat_add(rat_add(rat_mul(r1, x), a1), rat_add(rat_mul(r2, x), a2)),
            rat_add(rat_mul(rat_add(r1, r2), x), rat_add(a1, a2)),
        ),
{
    lemma_rat_wf_ops(r1, x);
    lemma_rat_wf_ops(r2, x);
    lemma_rat_wf_ops(r1, r2);
    lemma_rat_wf_ops(a1, a2);
    lemma_rat_wf_ops(rat_add(r1, r2), x);
    lemma_rat_wf_ops(rat_mul(r1, x), a1);
    lemma_rat_wf_ops(rat_mul(r2, x), a2);
    lemma_rat_wf_ops(rat_add(rat_mul(r1, x), a1), rat_add(rat_mul(r2, x), a2));
    lemma_rat_wf_ops(rat_mul(r1, x), rat_mul(r2, x));
    lemma_rat_wf_ops(rat_add(rat_mul(r1, x), rat_mul(r2, x)), rat_add(a1, a2));
    lemma_rat_wf_ops(rat_mul(rat_add(r1, r2), x), rat_add(a1, a2));
    lemma_rat_add_shuffle4(rat_mul(r1, x), a1, rat_mul(r2, x), a2);
    lemma_rat_mul_distrib_add_right(r1, r2, x);
    lemma_rat_eq_sym(rat_mul(rat_add(r1, r2), x), rat_add(rat_mul(r1, x), rat_mul(r2, x)));
    lemma_rat_eq_refl(rat_add(a1, a2));
    lemma_rat_add_congr(
        rat_add(rat_mul(r1, x), rat_mul(r2, x)),
        rat_mul(rat_add(r1, r2), x),
        rat_add(a1, a2),
        rat_add(a1, a2),
    );
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(r1, x), a1), rat_add(rat_mul(r2, x), a2)),
        rat_add(rat_add(rat_mul(r1, x), rat_mul(r2, x)), rat_add(a1, a2)),
        rat_add(rat_mul(rat_add(r1, r2), x), rat_add(a1, a2)),
    );
}

/// `ha * hb - xa * xb == ((ha - xa) * xb + xa * (hb - xb)) + (ha - xa) * (hb - xb)`
pub proof fn lemma_rat_diff_prod_expand(ha: SpecRat, hb: SpecRat, xa: SpecRat, xb: SpecRat)
    requires
        rat_wf(ha),
        rat_wf(hb),
        rat_wf(xa),
        rat_wf(xb),
    ensures
        rat_eq(
            rat_sub(rat_mul(ha, hb), rat_mul(xa, xb)),
            rat_add(
                rat_add(rat_mul(rat_sub(ha, xa), xb), rat_mul(xa, rat_sub(hb, xb))),
                rat_mul(rat_sub(ha, xa), rat_sub(hb, xb)),
            ),
        ),
{
    broadcast use group_rat_wf;

    let da = rat_sub(ha, xa);
    let db = rat_sub(hb, xb);
    lemma_rat_wf_ops(ha, xa);
    lemma_rat_wf_ops(hb, xb);
    lemma_rat_wf_ops(ha, hb);
    lemma_rat_wf_ops(xa, xb);
    lemma_rat_wf_ops(da, xb);
    lemma_rat_wf_ops(xa, db);
    lemma_rat_wf_ops(da, db);
    lemma_rat_wf_ops(xa, da);
    lemma_rat_wf_ops(da, xa);
    lemma_rat_wf_ops(xb, db);
    lemma_rat_wf_ops(db, xb);
    lemma_rat_wf_ops(rat_add(xa, da), rat_add(xb, db));
    lemma_rat_wf_ops(rat_add(xa, da), xb);
    lemma_rat_wf_ops(rat_add(xa, da), db);
    lemma_rat_wf_ops(rat_mul(rat_add(xa, da), xb), rat_mul(rat_add(xa, da), db));
    lemma_rat_wf_ops(rat_mul(xa, xb), rat_mul(da, xb));
    lemma_rat_wf_ops(rat_mul(xa, db), rat_mul(da, db));
    lemma_rat_wf_ops(
        rat_add(rat_mul(xa, xb), rat_mul(da, xb)),
        rat_add(rat_mul(xa, db), rat_mul(da, db)),
    );
    lemma_rat_wf_ops(rat_mul(da, xb), rat_mul(xa, db));
    let t1 = rat_mul(da, xb);
    let t2 = rat_mul(xa, db);
    let t3 = rat_mul(da, db);
    let p0 = rat_mul(xa, xb);
    let rhs = rat_add(rat_add(t1, t2), t3);
    lemma_rat_wf_ops(t2, t3);
    lemma_rat_wf_ops(t1, rat_add(t2, t3));
    lemma_rat_wf_ops(p0, rat_add(t1, rat_add(t2, t3)));
    lemma_rat_wf_ops(rat_add(t1, t2), t3);
    lemma_rat_wf_ops(p0, rhs);
    lemma_rat_wf_ops(rhs, p0);
    lemma_rat_wf_ops(rat_add(rhs, p0), p0);
    // `ha == xa + da` and `hb == xb + db`.
    lemma_rat_sub_add_cancel(ha, xa);
    lemma_rat_add_comm(xa, da);
    lemma_rat_eq_trans(rat_add(xa, da), rat_add(da, xa), ha);
    lemma_rat_eq_sym(rat_add(xa, da), ha);
    lemma_rat_sub_add_cancel(hb, xb);
    lemma_rat_add_comm(xb, db);
    lemma_rat_eq_trans(rat_add(xb, db), rat_add(db, xb), hb);
    lemma_rat_eq_sym(rat_add(xb, db), hb);
    // `ha * hb == (xa + da) * (xb + db) == (xa*xb + da*xb) + (xa*db + da*db) == xa*xb + ((da*xb + xa*db) + da*db)`.
    lemma_rat_mul_congr(ha, rat_add(xa, da), hb, rat_add(xb, db));
    lemma_rat_mul_distrib_add_left(rat_add(xa, da), xb, db);
    lemma_rat_mul_distrib_add_right(xa, da, xb);
    lemma_rat_mul_distrib_add_right(xa, da, db);
    lemma_rat_add_congr(
        rat_mul(rat_add(xa, da), xb),
        rat_add(p0, t1),
        rat_mul(rat_add(xa, da), db),
        rat_add(t2, t3),
    );
    lemma_rat_add_assoc(p0, t1, rat_add(t2, t3));
    lemma_rat_add_assoc(t1, t2, t3);
    lemma_rat_eq_sym(rat_add(rat_add(t1, t2), t3), rat_add(t1, rat_add(t2, t3)));
    lemma_rat_add_congr(p0, p0, rat_add(t1, rat_add(t2, t3)), rhs);
    lemma_rat_eq_trans(
        rat_mul(ha, hb),
        rat_mul(rat_add(xa, da), rat_add(xb, db)),
        rat_add(rat_mul(rat_add(xa, da), xb), rat_mul(rat_add(xa, da), db)),
    );
    lemma_rat_eq_trans(
        rat_mul(ha, hb),
        rat_add(rat_mul(rat_add(xa, da), xb), rat_mul(rat_add(xa, da), db)),
        rat_add(rat_add(p0, t1), rat_add(t2, t3)),
    );
    lemma_rat_eq_trans(
        rat_mul(ha, hb),
        rat_add(rat_add(p0, t1), rat_add(t2, t3)),
        rat_add(p0, rat_add(t1, rat_add(t2, t3))),
    );
    lemma_rat_eq_trans(
        rat_mul(ha, hb),
        rat_add(p0, rat_add(t1, rat_add(t2, t3))),
        rat_add(p0, rhs),
    );
    lemma_rat_add_comm(p0, rhs);
    lemma_rat_eq_trans(rat_mul(ha, hb), rat_add(p0, rhs), rat_add(rhs, p0));
    // Subtract `p0` from both sides.
    lemma_rat_sub_congr(rat_mul(ha, hb), rat_add(rhs, p0), p0, p0);
    lemma_rat_sub_add_cancel(rhs, p0);
    lemma_rat_eq_trans(rat_sub(rat_mul(ha, hb), p0), rat_sub(rat_add(rhs, p0), p0), rhs);
}

proof fn lemma_mul_err_expand_parts(
    ra: SpecRat,
    aa: SpecRat,
    sa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    sb: SpecRat,
)
    requires
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(sa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(sb),
    ensures
        ({
            let rasa = rat_mul(ra, sa);
            let rbsb = rat_mul(rb, sb);
            let ea = rat_add(rasa, aa);
            let eb = rat_add(rbsb, ab);
            let sasb = rat_mul(sa, sb);
            let p_ra = rat_mul(ra, sasb);
            let p_rb = rat_mul(rb, sasb);
            let p_q = rat_mul(rat_mul(ra, rb), sasb);
            let p_aa_sb = rat_mul(aa, sb);
            let p_aa_rbsb = rat_mul(aa, rbsb);
            let p_ab_sa = rat_mul(ab, sa);
            let p_ra_ab_sa = rat_mul(rasa, ab);
            let aaab = rat_mul(aa, ab);
            rat_eq(rat_mul(ea, sb), rat_add(p_ra, p_aa_sb)) && rat_eq(
                rat_mul(sa, eb),
                rat_add(p_rb, p_ab_sa),
            ) && rat_eq(
                rat_mul(ea, eb),
                rat_add(p_q, rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab))),
            )
        }),
{
    broadcast use group_rat_order;

    let rasa = rat_mul(ra, sa);
    let rbsb = rat_mul(rb, sb);
    let ea = rat_add(rasa, aa);
    let eb = rat_add(rbsb, ab);
    let sasb = rat_mul(sa, sb);
    let rarb = rat_mul(ra, rb);
    let aaab = rat_mul(aa, ab);
    let p_ra = rat_mul(ra, sasb);
    let p_rb = rat_mul(rb, sasb);
    let p_q = rat_mul(rarb, sasb);
    let p_aa_sb = rat_mul(aa, sb);
    let p_aa_rbsb = rat_mul(aa, rbsb);
    let p_ab_sa = rat_mul(ab, sa);
    let p_ra_ab_sa = rat_mul(rasa, ab);

    lemma_rat_wf_ops(ra, sa);
    lemma_rat_wf_ops(rb, sb);
    lemma_rat_wf_ops(rasa, aa);
    lemma_rat_wf_ops(rbsb, ab);
    lemma_rat_wf_ops(sa, sb);
    lemma_rat_wf_ops(ra, rb);
    lemma_rat_wf_ops(aa, ab);
    lemma_rat_wf_ops(ra, sasb);
    lemma_rat_wf_ops(rb, sasb);
    lemma_rat_wf_ops(rarb, sasb);
    lemma_rat_wf_ops(aa, sb);
    lemma_rat_wf_ops(aa, rbsb);
    lemma_rat_wf_ops(ab, sa);
    lemma_rat_wf_ops(rasa, ab);
    lemma_rat_wf_ops(ea, sb);
    lemma_rat_wf_ops(sa, eb);
    lemma_rat_wf_ops(ea, eb);
    lemma_rat_wf_ops(rasa, sb);
    lemma_rat_wf_ops(sa, rbsb);
    lemma_rat_wf_ops(sa, ab);
    lemma_rat_wf_ops(rasa, rbsb);
    lemma_rat_wf_ops(rat_mul(rasa, sb), p_aa_sb);
    lemma_rat_wf_ops(p_ra, p_aa_sb);
    lemma_rat_wf_ops(rat_mul(sa, rbsb), rat_mul(sa, ab));
    lemma_rat_wf_ops(p_rb, p_ab_sa);
    lemma_rat_wf_ops(ea, rbsb);
    lemma_rat_wf_ops(ea, ab);
    lemma_rat_wf_ops(rat_mul(ea, rbsb), rat_mul(ea, ab));
    lemma_rat_wf_ops(rat_mul(rasa, rbsb), p_aa_rbsb);
    lemma_rat_wf_ops(p_q, p_aa_rbsb);
    lemma_rat_wf_ops(p_ra_ab_sa, aaab);
    lemma_rat_wf_ops(rat_add(p_q, p_aa_rbsb), rat_add(p_ra_ab_sa, aaab));
    lemma_rat_wf_ops(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    lemma_rat_wf_ops(p_q, rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab)));

    lemma_rat_mul_distrib_add_right(rasa, aa, sb);
    lemma_rat_mul_assoc(ra, sa, sb);
    lemma_rat_add_congr(rat_mul(rasa, sb), p_ra, p_aa_sb, p_aa_sb);
    lemma_rat_eq_trans(
        rat_mul(ea, sb),
        rat_add(rat_mul(rasa, sb), p_aa_sb),
        rat_add(p_ra, p_aa_sb),
    );

    lemma_rat_mul_distrib_add_left(sa, rbsb, ab);
    lemma_rat_mul_swap_left(sa, rb, sb);
    lemma_rat_mul_comm(sa, ab);
    lemma_rat_add_congr(rat_mul(sa, rbsb), p_rb, rat_mul(sa, ab), p_ab_sa);
    lemma_rat_eq_trans(
        rat_mul(sa, eb),
        rat_add(rat_mul(sa, rbsb), rat_mul(sa, ab)),
        rat_add(p_rb, p_ab_sa),
    );

    lemma_rat_mul_distrib_add_left(ea, rbsb, ab);
    lemma_rat_mul_distrib_add_right(rasa, aa, rbsb);
    lemma_rat_mul_distrib_add_right(rasa, aa, ab);
    lemma_rat_mul_swap4(ra, sa, rb, sb);
    lemma_rat_add_congr(rat_mul(rasa, rbsb), p_q, p_aa_rbsb, p_aa_rbsb);
    lemma_rat_eq_trans(
        rat_mul(ea, rbsb),
        rat_add(rat_mul(rasa, rbsb), p_aa_rbsb),
        rat_add(p_q, p_aa_rbsb),
    );
    lemma_rat_add_congr(
        rat_mul(ea, rbsb),
        rat_add(p_q, p_aa_rbsb),
        rat_mul(ea, ab),
        rat_add(p_ra_ab_sa, aaab),
    );
    lemma_rat_eq_trans(
        rat_mul(ea, eb),
        rat_add(rat_mul(ea, rbsb), rat_mul(ea, ab)),
        rat_add(rat_add(p_q, p_aa_rbsb), rat_add(p_ra_ab_sa, aaab)),
    );
    lemma_rat_add_assoc(p_q, p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    lemma_rat_eq_trans(
        rat_mul(ea, eb),
        rat_add(rat_add(p_q, p_aa_rbsb), rat_add(p_ra_ab_sa, aaab)),
        rat_add(p_q, rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab))),
    );
}

proof fn lemma_mul_err_t1_t2(
    ra: SpecRat,
    aa: SpecRat,
    sa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    sb: SpecRat,
)
    requires
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(sa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(sb),
    ensures
        rat_eq(
            rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb),
            rat_add(rat_mul(aa, sb), rat_mul(aa, rat_mul(rb, sb))),
        ),
        rat_eq(
            rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa),
            rat_add(rat_mul(ab, sa), rat_mul(rat_mul(ra, sa), ab)),
        ),
{
    broadcast use group_rat_order;

    let rasa = rat_mul(ra, sa);
    let rbsb = rat_mul(rb, sb);
    let p_aa_sb = rat_mul(aa, sb);
    let p_aa_rbsb = rat_mul(aa, rbsb);
    let p_ab_sa = rat_mul(ab, sa);
    let p_ra_ab_sa = rat_mul(rasa, ab);
    let t1 = rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb);
    let t2 = rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa);

    lemma_rat_wf_ops(ra, sa);
    lemma_rat_wf_ops(rb, sb);
    lemma_rat_wf_ops(rat_one(), rb);
    lemma_rat_wf_ops(rat_one(), ra);
    lemma_rat_wf_ops(aa, rat_one());
    lemma_rat_wf_ops(aa, rb);
    lemma_rat_wf_ops(aa, rat_add(rat_one(), rb));
    lemma_rat_wf_ops(rat_mul(aa, rat_one()), rat_mul(aa, rb));
    lemma_rat_wf_ops(aa, rat_mul(aa, rb));
    lemma_rat_wf_ops(rat_mul(aa, rat_add(rat_one(), rb)), sb);
    lemma_rat_wf_ops(rat_add(aa, rat_mul(aa, rb)), sb);
    lemma_rat_wf_ops(aa, sb);
    lemma_rat_wf_ops(aa, rbsb);
    lemma_rat_wf_ops(rat_mul(aa, rb), sb);
    lemma_rat_wf_ops(p_aa_sb, rat_mul(rat_mul(aa, rb), sb));
    lemma_rat_wf_ops(p_aa_sb, p_aa_rbsb);
    lemma_rat_mul_distrib_add_left(aa, rat_one(), rb);
    lemma_rat_mul_one_zero(aa);
    lemma_rat_add_congr(rat_mul(aa, rat_one()), aa, rat_mul(aa, rb), rat_mul(aa, rb));
    lemma_rat_eq_trans(
        rat_mul(aa, rat_add(rat_one(), rb)),
        rat_add(rat_mul(aa, rat_one()), rat_mul(aa, rb)),
        rat_add(aa, rat_mul(aa, rb)),
    );
    lemma_rat_mul_congr(rat_mul(aa, rat_add(rat_one(), rb)), rat_add(aa, rat_mul(aa, rb)), sb, sb);
    lemma_rat_mul_distrib_add_right(aa, rat_mul(aa, rb), sb);
    lemma_rat_mul_assoc(aa, rb, sb);
    lemma_rat_add_congr(p_aa_sb, p_aa_sb, rat_mul(rat_mul(aa, rb), sb), p_aa_rbsb);
    lemma_rat_eq_trans(
        t1,
        rat_mul(rat_add(aa, rat_mul(aa, rb)), sb),
        rat_add(p_aa_sb, rat_mul(rat_mul(aa, rb), sb)),
    );
    lemma_rat_eq_trans(
        t1,
        rat_add(p_aa_sb, rat_mul(rat_mul(aa, rb), sb)),
        rat_add(p_aa_sb, p_aa_rbsb),
    );

    lemma_rat_wf_ops(ab, rat_one());
    lemma_rat_wf_ops(ab, ra);
    lemma_rat_wf_ops(ab, rat_add(rat_one(), ra));
    lemma_rat_wf_ops(rat_mul(ab, rat_one()), rat_mul(ab, ra));
    lemma_rat_wf_ops(ab, rat_mul(ab, ra));
    lemma_rat_wf_ops(rat_mul(ab, rat_add(rat_one(), ra)), sa);
    lemma_rat_wf_ops(rat_add(ab, rat_mul(ab, ra)), sa);
    lemma_rat_wf_ops(ab, sa);
    lemma_rat_wf_ops(ab, rasa);
    lemma_rat_wf_ops(rasa, ab);
    lemma_rat_wf_ops(rat_mul(ab, ra), sa);
    lemma_rat_wf_ops(p_ab_sa, rat_mul(rat_mul(ab, ra), sa));
    lemma_rat_wf_ops(p_ab_sa, p_ra_ab_sa);
    lemma_rat_mul_distrib_add_left(ab, rat_one(), ra);
    lemma_rat_mul_one_zero(ab);
    lemma_rat_add_congr(rat_mul(ab, rat_one()), ab, rat_mul(ab, ra), rat_mul(ab, ra));
    lemma_rat_eq_trans(
        rat_mul(ab, rat_add(rat_one(), ra)),
        rat_add(rat_mul(ab, rat_one()), rat_mul(ab, ra)),
        rat_add(ab, rat_mul(ab, ra)),
    );
    lemma_rat_mul_congr(rat_mul(ab, rat_add(rat_one(), ra)), rat_add(ab, rat_mul(ab, ra)), sa, sa);
    lemma_rat_mul_distrib_add_right(ab, rat_mul(ab, ra), sa);
    lemma_rat_mul_assoc(ab, ra, sa);
    lemma_rat_mul_comm(ab, rasa);
    lemma_rat_eq_trans(rat_mul(rat_mul(ab, ra), sa), rat_mul(ab, rasa), p_ra_ab_sa);
    lemma_rat_add_congr(p_ab_sa, p_ab_sa, rat_mul(rat_mul(ab, ra), sa), p_ra_ab_sa);
    lemma_rat_eq_trans(
        t2,
        rat_mul(rat_add(ab, rat_mul(ab, ra)), sa),
        rat_add(p_ab_sa, rat_mul(rat_mul(ab, ra), sa)),
    );
    lemma_rat_eq_trans(
        t2,
        rat_add(p_ab_sa, rat_mul(rat_mul(ab, ra), sa)),
        rat_add(p_ab_sa, p_ra_ab_sa),
    );
}

proof fn lemma_mul_err_group_abs(
    p_aa_sb: SpecRat,
    p_ab_sa: SpecRat,
    p_aa_rbsb: SpecRat,
    p_ra_ab_sa: SpecRat,
    aaab: SpecRat,
    t1: SpecRat,
    t2: SpecRat,
)
    requires
        rat_wf(p_aa_sb),
        rat_wf(p_ab_sa),
        rat_wf(p_aa_rbsb),
        rat_wf(p_ra_ab_sa),
        rat_wf(aaab),
        rat_wf(t1),
        rat_wf(t2),
        rat_eq(t1, rat_add(p_aa_sb, p_aa_rbsb)),
        rat_eq(t2, rat_add(p_ab_sa, p_ra_ab_sa)),
    ensures
        rat_eq(
            rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab))),
            rat_add(rat_add(t1, t2), aaab),
        ),
{
    broadcast use group_rat_order;

    let tail_eb = rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    let g_abs = rat_add(rat_add(p_aa_sb, p_ab_sa), tail_eb);
    let a_exact = rat_add(rat_add(t1, t2), aaab);
    lemma_rat_wf_ops(p_aa_sb, p_ab_sa);
    lemma_rat_wf_ops(p_aa_rbsb, p_ra_ab_sa);
    lemma_rat_wf_ops(p_ra_ab_sa, aaab);
    lemma_rat_wf_ops(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    lemma_rat_wf_ops(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab);
    lemma_rat_wf_ops(rat_add(p_aa_sb, p_ab_sa), tail_eb);
    lemma_rat_wf_ops(rat_add(p_aa_sb, p_ab_sa), rat_add(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab));
    lemma_rat_wf_ops(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa));
    lemma_rat_wf_ops(rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)), aaab);
    lemma_rat_wf_ops(p_aa_sb, p_aa_rbsb);
    lemma_rat_wf_ops(p_ab_sa, p_ra_ab_sa);
    lemma_rat_wf_ops(rat_add(p_aa_sb, p_aa_rbsb), rat_add(p_ab_sa, p_ra_ab_sa));
    lemma_rat_wf_ops(t1, t2);
    lemma_rat_wf_ops(rat_add(t1, t2), aaab);

    lemma_rat_add_assoc(p_aa_rbsb, p_ra_ab_sa, aaab);
    lemma_rat_eq_sym(rat_add(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab), tail_eb);
    lemma_rat_add_congr(
        rat_add(p_aa_sb, p_ab_sa),
        rat_add(p_aa_sb, p_ab_sa),
        tail_eb,
        rat_add(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab),
    );
    lemma_rat_add_assoc(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa), aaab);
    lemma_rat_eq_sym(
        rat_add(rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)), aaab),
        rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab)),
    );
    lemma_rat_add_shuffle4(p_aa_sb, p_ab_sa, p_aa_rbsb, p_ra_ab_sa);
    lemma_rat_eq_sym(t1, rat_add(p_aa_sb, p_aa_rbsb));
    lemma_rat_eq_sym(t2, rat_add(p_ab_sa, p_ra_ab_sa));
    lemma_rat_add_congr(rat_add(p_aa_sb, p_aa_rbsb), t1, rat_add(p_ab_sa, p_ra_ab_sa), t2);
    lemma_rat_eq_trans(
        rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)),
        rat_add(rat_add(p_aa_sb, p_aa_rbsb), rat_add(p_ab_sa, p_ra_ab_sa)),
        rat_add(t1, t2),
    );
    lemma_rat_add_congr(
        rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)),
        rat_add(t1, t2),
        aaab,
        aaab,
    );
    lemma_rat_eq_trans(
        g_abs,
        rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(rat_add(p_aa_rbsb, p_ra_ab_sa), aaab)),
        rat_add(rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)), aaab),
    );
    lemma_rat_eq_trans(
        g_abs,
        rat_add(rat_add(rat_add(p_aa_sb, p_ab_sa), rat_add(p_aa_rbsb, p_ra_ab_sa)), aaab),
        a_exact,
    );
}

/// Exact polynomial regrouping for quadratic product error:
/// `(ea * sb + sa * eb) + ea * eb == ((ra + rb) + ra * rb) * (sa * sb) + (((aa * (1 + rb)) * sb + (ab * (1 + ra)) * sa) + aa * ab)`
/// where `ea = ra * sa + aa`, `eb = rb * sb + ab`.
pub proof fn lemma_rat_mul_err_poly_group(
    ra: SpecRat,
    aa: SpecRat,
    sa: SpecRat,
    rb: SpecRat,
    ab: SpecRat,
    sb: SpecRat,
)
    requires
        rat_wf(ra),
        rat_wf(aa),
        rat_wf(sa),
        rat_wf(rb),
        rat_wf(ab),
        rat_wf(sb),
    ensures
        ({
            let ea = rat_add(rat_mul(ra, sa), aa);
            let eb = rat_add(rat_mul(rb, sb), ab);
            let r_exact = rat_add(rat_add(ra, rb), rat_mul(ra, rb));
            let t1 = rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb);
            let t2 = rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa);
            let a_exact = rat_add(rat_add(t1, t2), rat_mul(aa, ab));
            rat_eq(
                rat_add(rat_add(rat_mul(ea, sb), rat_mul(sa, eb)), rat_mul(ea, eb)),
                rat_add(rat_mul(r_exact, rat_mul(sa, sb)), a_exact),
            )
        }),
{
    broadcast use group_rat_order;

    let rasa = rat_mul(ra, sa);
    let rbsb = rat_mul(rb, sb);
    let ea = rat_add(rasa, aa);
    let eb = rat_add(rbsb, ab);
    let sasb = rat_mul(sa, sb);
    let rarb = rat_mul(ra, rb);
    let r_exact = rat_add(rat_add(ra, rb), rarb);
    let aaab = rat_mul(aa, ab);
    let p_ra = rat_mul(ra, sasb);
    let p_rb = rat_mul(rb, sasb);
    let p_q = rat_mul(rarb, sasb);
    let p_aa_sb = rat_mul(aa, sb);
    let p_aa_rbsb = rat_mul(aa, rbsb);
    let p_ab_sa = rat_mul(ab, sa);
    let p_ra_ab_sa = rat_mul(rasa, ab);
    let t1 = rat_mul(rat_mul(aa, rat_add(rat_one(), rb)), sb);
    let t2 = rat_mul(rat_mul(ab, rat_add(rat_one(), ra)), sa);
    let a_exact = rat_add(rat_add(t1, t2), aaab);
    let g_rel = rat_add(rat_add(p_ra, p_rb), p_q);
    let tail_eb = rat_add(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    let g_abs = rat_add(rat_add(p_aa_sb, p_ab_sa), tail_eb);

    lemma_rat_wf_ops(ra, sa);
    lemma_rat_wf_ops(rb, sb);
    lemma_rat_wf_ops(rasa, aa);
    lemma_rat_wf_ops(rbsb, ab);
    lemma_rat_wf_ops(sa, sb);
    lemma_rat_wf_ops(ra, rb);
    lemma_rat_wf_ops(rat_add(ra, rb), rarb);
    lemma_rat_wf_ops(aa, ab);
    lemma_rat_wf_ops(ra, sasb);
    lemma_rat_wf_ops(rb, sasb);
    lemma_rat_wf_ops(rarb, sasb);
    lemma_rat_wf_ops(rat_add(ra, rb), sasb);
    lemma_rat_wf_ops(r_exact, sasb);
    lemma_rat_wf_ops(aa, sb);
    lemma_rat_wf_ops(aa, rbsb);
    lemma_rat_wf_ops(ab, sa);
    lemma_rat_wf_ops(rasa, ab);
    lemma_rat_wf_ops(ea, sb);
    lemma_rat_wf_ops(sa, eb);
    lemma_rat_wf_ops(ea, eb);
    lemma_rat_wf_ops(rat_one(), rb);
    lemma_rat_wf_ops(rat_one(), ra);
    lemma_rat_wf_ops(aa, rat_add(rat_one(), rb));
    lemma_rat_wf_ops(ab, rat_add(rat_one(), ra));
    lemma_rat_wf_ops(rat_mul(aa, rat_add(rat_one(), rb)), sb);
    lemma_rat_wf_ops(rat_mul(ab, rat_add(rat_one(), ra)), sa);
    lemma_rat_wf_ops(t1, t2);
    lemma_rat_wf_ops(rat_add(t1, t2), aaab);
    lemma_rat_wf_ops(p_ra, p_aa_sb);
    lemma_rat_wf_ops(p_rb, p_ab_sa);
    lemma_rat_wf_ops(p_ra, p_rb);
    lemma_rat_wf_ops(p_aa_sb, p_ab_sa);
    lemma_rat_wf_ops(p_ra_ab_sa, aaab);
    lemma_rat_wf_ops(p_aa_rbsb, rat_add(p_ra_ab_sa, aaab));
    lemma_rat_wf_ops(p_q, tail_eb);
    lemma_rat_wf_ops(rat_add(p_ra, p_rb), p_q);
    lemma_rat_wf_ops(rat_add(p_aa_sb, p_ab_sa), tail_eb);
    lemma_rat_wf_ops(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa));
    lemma_rat_wf_ops(rat_mul(ea, sb), rat_mul(sa, eb));
    lemma_rat_wf_ops(rat_add(p_ra, p_aa_sb), rat_add(p_rb, p_ab_sa));
    lemma_rat_wf_ops(rat_add(rat_mul(ea, sb), rat_mul(sa, eb)), rat_mul(ea, eb));
    lemma_rat_wf_ops(
        rat_add(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa)),
        rat_add(p_q, tail_eb),
    );
    lemma_rat_wf_ops(g_rel, g_abs);
    lemma_rat_wf_ops(rat_mul(r_exact, sasb), a_exact);

    lemma_mul_err_expand_parts(ra, aa, sa, rb, ab, sb);
    lemma_mul_err_t1_t2(ra, aa, sa, rb, ab, sb);
    lemma_mul_err_group_abs(p_aa_sb, p_ab_sa, p_aa_rbsb, p_ra_ab_sa, aaab, t1, t2);

    lemma_rat_add_congr(
        rat_mul(ea, sb),
        rat_add(p_ra, p_aa_sb),
        rat_mul(sa, eb),
        rat_add(p_rb, p_ab_sa),
    );
    lemma_rat_add_shuffle4(p_ra, p_aa_sb, p_rb, p_ab_sa);
    lemma_rat_eq_trans(
        rat_add(rat_mul(ea, sb), rat_mul(sa, eb)),
        rat_add(rat_add(p_ra, p_aa_sb), rat_add(p_rb, p_ab_sa)),
        rat_add(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa)),
    );
    lemma_rat_add_congr(
        rat_add(rat_mul(ea, sb), rat_mul(sa, eb)),
        rat_add(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa)),
        rat_mul(ea, eb),
        rat_add(p_q, tail_eb),
    );
    lemma_rat_add_shuffle4(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa), p_q, tail_eb);
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(ea, sb), rat_mul(sa, eb)), rat_mul(ea, eb)),
        rat_add(rat_add(rat_add(p_ra, p_rb), rat_add(p_aa_sb, p_ab_sa)), rat_add(p_q, tail_eb)),
        rat_add(g_rel, g_abs),
    );
    lemma_rat_wf_ops(rat_mul(rat_add(ra, rb), sasb), p_q);
    lemma_rat_mul_distrib_add_right(rat_add(ra, rb), rarb, sasb);
    lemma_rat_mul_distrib_add_right(ra, rb, sasb);
    lemma_rat_add_congr(rat_mul(rat_add(ra, rb), sasb), rat_add(p_ra, p_rb), p_q, p_q);
    lemma_rat_eq_trans(rat_mul(r_exact, sasb), rat_add(rat_mul(rat_add(ra, rb), sasb), p_q), g_rel);
    lemma_rat_eq_sym(rat_mul(r_exact, sasb), g_rel);
    lemma_rat_add_congr(g_rel, rat_mul(r_exact, sasb), g_abs, a_exact);
    lemma_rat_eq_trans(
        rat_add(rat_add(rat_mul(ea, sb), rat_mul(sa, eb)), rat_mul(ea, eb)),
        rat_add(g_rel, g_abs),
        rat_add(rat_mul(r_exact, sasb), a_exact),
    );
}

pub proof fn lemma_rat_from_int_add(m: int, n: int)
    ensures
        rat_eq(rat_add(rat_from_int(m), rat_from_int(n)), rat_from_int(m + n)),
{
    reveal(rat_eq);
    reveal(rat_add);
    lemma_mul_basics(m);
    lemma_mul_basics(n);
    lemma_mul_basics(m + n);
}

pub proof fn lemma_rat_sub_self_zero(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_wf(rat_sub(a, a)),
        rat_eq(rat_sub(a, a), rat_zero()),
        rat_eq(rat_zero(), rat_sub(a, a)),
{
    lemma_rat_wf_ops(a, a);
    reveal(rat_eq);
    reveal(rat_sub);
    lemma_mul_basics(a.den as int);
}

pub proof fn lemma_rat_abs_sq(a: SpecRat)
    requires
        rat_wf(a),
    ensures
        rat_eq(rat_mul(rat_abs(a), rat_abs(a)), rat_mul(a, a)),
{
    reveal(rat_eq);
    reveal(rat_abs);
    reveal(rat_mul);
    if a.num < 0 {
        lemma_mul_unary_negation(a.num, a.num);
        lemma_mul_is_commutative(-a.num, a.num);
        lemma_mul_unary_negation(a.num, -a.num);
    }
}

pub proof fn lemma_rat_abs_sub_ordered(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_le(a, b) ==> rat_eq(rat_abs(rat_sub(a, b)), rat_sub(b, a)),
        rat_le(b, a) ==> rat_eq(rat_abs(rat_sub(a, b)), rat_sub(a, b)),
{
    reveal(rat_le);
    reveal(rat_eq);
    reveal(rat_abs);
    reveal(rat_sub);
    lemma_mul_is_commutative(a.den as int, b.den as int);
}

pub proof fn lemma_rat_abs_add_same_sign(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        (rat_le(rat_zero(), a) && rat_le(rat_zero(), b)) || (rat_le(a, rat_zero()) && rat_le(
            b,
            rat_zero(),
        )),
    ensures
        rat_eq(rat_abs(rat_add(a, b)), rat_add(rat_abs(a), rat_abs(b))),
{
    reveal(rat_le);
    reveal(rat_eq);
    reveal(rat_abs);
    reveal(rat_add);
    let xad = a.den as int;
    let xbd = b.den as int;
    lemma_mul_basics(xad);
    lemma_mul_basics(xbd);
    if a.num >= 0 && b.num >= 0 {
        lemma_mul_inequality(0, a.num, xbd);
        lemma_mul_inequality(0, b.num, xad);
    } else {
        lemma_mul_inequality(a.num, 0, xbd);
        lemma_mul_inequality(b.num, 0, xad);
        lemma_mul_unary_negation(a.num, xbd);
        lemma_mul_unary_negation(b.num, xad);
    }
}

pub proof fn lemma_rat_abs_add_opp_sign(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        (rat_le(rat_zero(), a) && rat_le(b, rat_zero())) || (rat_le(a, rat_zero()) && rat_le(
            rat_zero(),
            b,
        )),
    ensures
        rat_le(rat_abs(a), rat_abs(b)) ==> rat_eq(
            rat_abs(rat_add(a, b)),
            rat_sub(rat_abs(b), rat_abs(a)),
        ),
        rat_le(rat_abs(b), rat_abs(a)) ==> rat_eq(
            rat_abs(rat_add(a, b)),
            rat_sub(rat_abs(a), rat_abs(b)),
        ),
{
    reveal(rat_le);
    reveal(rat_eq);
    reveal(rat_abs);
    reveal(rat_add);
    reveal(rat_sub);
    let xad = a.den as int;
    let xbd = b.den as int;
    lemma_mul_basics(xad);
    lemma_mul_basics(xbd);
    lemma_mul_is_commutative(xad, xbd);
    if a.num >= 0 {
        lemma_mul_unary_negation(b.num, xad);
    } else {
        lemma_mul_unary_negation(a.num, xbd);
    }
}

} // verus!
