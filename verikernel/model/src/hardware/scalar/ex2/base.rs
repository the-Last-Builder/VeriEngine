//! Exact change of base for ideal Ex2, before any rounding or flushing.
use super::*;

verus! {

pub proof fn lemma_exp2(x: Cut)
    requires
        x.wf(),
    ensures
        x.mul(Cut::point(2real).log()).wf(),
        exp2(x).wf(),
        exp2(x).above(0real),
        exp2(x).nonnegative(),
{
    analysis::lemma_point(2real);
    logarithm::lemma_log_wf(Cut::point(2real));
    ring::lemma_mul(x, Cut::point(2real).log());
    exponential::lemma_exp(x.mul(Cut::point(2real).log()));
}

pub proof fn lemma_change_base(x: Cut)
    requires
        x.wf(),
    ensures
        ({
            let l = Cut::point(2real).log();
            let argument = x.mul(l.reciprocal());
            &&& l.wf()
            &&& l.above(0real)
            &&& l.reciprocal().wf()
            &&& l.reciprocal().above(0real)
            &&& argument.wf()
            &&& argument.mul(l) == x
            &&& exp2(argument) == x.exp()
            &&& x.exp().wf()
            &&& x.exp().above(0real)
            &&& x.exp().nonnegative()
        }),
{
    let two = Cut::point(2real);
    let l = two.log();
    analysis::lemma_point(2real);
    logarithm::lemma_log_wf(two);
    logarithm::lemma_log_above(two, 0real);
    exponential::lemma_exp_zero();
    limits::lemma_point_order(2real, 1real);
    positive::lemma_reciprocal(l);
    limits::lemma_endpoints(l, 0real);
    limits::lemma_endpoints(l.reciprocal(), 0real);
    ring::lemma_mul(l, l.reciprocal());
    ring::lemma_mul(x, l.reciprocal());
    ring::lemma_mul_assoc(x, l.reciprocal(), l);
    ring::lemma_mul_one(x);
    exponential::lemma_exp(x);
}

pub proof fn lemma_scaled_difference(score: Cut, shift: Cut)
    requires
        score.wf(),
        shift.wf(),
    ensures
        ({
            let d = score.sub(shift);
            let scale = Cut::point(2real).log().reciprocal();
            &&& d.wf()
            &&& scale.wf()
            &&& scale.above(0real)
            &&& d.mul(scale).wf()
            &&& exp2(d.mul(scale)) == d.exp()
            &&& d.exp().wf()
            &&& d.exp().above(0real)
            &&& d.exp().nonnegative()
        }),
{
    addition::lemma_sub(score, shift);
    lemma_change_base(score.sub(shift));
}

proof fn omitted_shift_control(shift: Cut)
    requires
        shift.wf(),
        shift.above(0real),
    ensures
        ({
            let zero = Cut::point(0real);
            let scale = Cut::point(2real).log().reciprocal();
            exp2(zero.mul(scale)) != exp2(zero.sub(shift).mul(scale))
        }),
{
    let zero = Cut::point(0real);
    analysis::lemma_point(0real);
    lemma_change_base(zero);
    lemma_scaled_difference(zero, shift);
    logarithm::lemma_log_exp(zero);
    logarithm::lemma_log_exp(zero.sub(shift));
    limits::lemma_endpoints(shift, 0real);
    addition::lemma_sub_order(zero, shift);
    limits::lemma_point_order(0real, 0real);
}

} // verus!
