//! Directed dyadic operations with real-valued postconditions for completed-real bounds.
use super::super::witness::*;
use super::lemmas::*;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

broadcast use {group_rat_wf, group_dy_wf, group_rat_order};

pub(super) fn minimum(a: CoreDy, b: CoreDy) -> (v: CoreDy)
    ensures
        v == a || v == b,
        real_dy(v) <= real_dy(a),
        real_dy(v) <= real_dy(b),
{
    let v = dy_min(a, b);
    proof {
        lemma_dy_le_real(v, a);
        lemma_dy_le_real(v, b);
    }
    v
}

pub(super) fn maximum(a: CoreDy, b: CoreDy) -> (v: CoreDy)
    ensures
        v == a || v == b,
        real_dy(a) <= real_dy(v),
        real_dy(b) <= real_dy(v),
{
    let v = dy_max(a, b);
    proof {
        lemma_dy_le_real(a, v);
        lemma_dy_le_real(b, v);
    }
    v
}

pub(super) fn add_up(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> real_dy(a) + real_dy(b) <= real_dy(v->Some_0),
{
    let r = dy_add_up(a, b)?;
    proof {
        lemma_rat_add_real(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_le_real(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
    }
    Some(r)
}

pub(super) fn sub_down(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> real_dy(v->Some_0) <= real_dy(a) - real_dy(b),
{
    let r = dy_sub_down(a, b)?;
    proof {
        lemma_rat_sub_real(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_le_real(dy_to_rat(r), rat_sub(dy_to_rat(a), dy_to_rat(b)));
    }
    Some(r)
}

pub(super) fn mul_up(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> real_dy(a) * real_dy(b) <= real_dy(v->Some_0),
{
    let r = dy_mul_up(a, b)?;
    proof {
        lemma_rat_mul_real(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_le_real(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
    }
    Some(r)
}

pub(super) fn mul_down(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> real_dy(v->Some_0) <= real_dy(a) * real_dy(b),
{
    let r = dy_mul_down(a, b)?;
    proof {
        lemma_rat_mul_real(dy_to_rat(a), dy_to_rat(b));
        lemma_rat_le_real(dy_to_rat(r), rat_mul(dy_to_rat(a), dy_to_rat(b)));
    }
    Some(r)
}

pub(super) fn div_up(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> 0real <= real_dy(a) && 0real < real_dy(b) && real_dy(a) <= real_dy(v->Some_0)
            * real_dy(b) && real_dy(a) / real_dy(b) <= real_dy(v->Some_0),
{
    let r = dy_div_up(a, b)?;
    let z = core_dy_zero();
    if !dy_lt(z, b) {
        return None;
    }
    proof {
        lemma_dy_zero_real();
        lemma_dy_nonneg_real(a);
        lemma_dy_lt_real(z, b);
        lemma_rat_mul_real(dy_to_rat(r), dy_to_rat(b));
        lemma_rat_le_real(dy_to_rat(a), rat_mul(dy_to_rat(r), dy_to_rat(b)));
        assert(real_dy(a) / real_dy(b) <= real_dy(r)) by (nonlinear_arith)
            requires
                real_dy(b) > 0real,
                real_dy(a) <= real_dy(r) * real_dy(b),
        ;
    }
    Some(r)
}

pub(super) fn div_down(a: CoreDy, b: CoreDy) -> (v: Option<CoreDy>)
    ensures
        v is Some ==> 0real <= real_dy(v->Some_0) <= real_dy(a) / real_dy(b) && real_dy(b) > 0real,
{
    let r = dy_div_down(a, b)?;
    let z = core_dy_zero();
    if !dy_lt(z, b) {
        return None;
    }
    proof {
        lemma_dy_zero_real();
        lemma_dy_nonneg_real(r);
        lemma_dy_lt_real(z, b);
        lemma_rat_mul_real(dy_to_rat(r), dy_to_rat(b));
        lemma_rat_le_real(rat_mul(dy_to_rat(r), dy_to_rat(b)), dy_to_rat(a));
        assert(real_dy(r) <= real_dy(a) / real_dy(b)) by (nonlinear_arith)
            requires
                real_dy(b) > 0real,
                real_dy(r) * real_dy(b) <= real_dy(a),
        ;
    }
    Some(r)
}

pub(super) fn opposite(a: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> real_dy(r->Some_0) == -real_dy(a),
{
    if a.m == i128::MIN {
        return None;
    }
    let n = CoreDy { m: -a.m, e: a.e };
    proof {
        value_proofs::lemma_dy_scale(a);
        value_proofs::lemma_dy_scale(n);
        assert(real_dy(n) == -real_dy(a)) by (nonlinear_arith)
            requires
                real_dy(a) == (a.m as real) * two(a.e as int),
                real_dy(n) == ((-a.m) as real) * two(a.e as int),
        ;
    }
    Some(n)
}

} // verus!
