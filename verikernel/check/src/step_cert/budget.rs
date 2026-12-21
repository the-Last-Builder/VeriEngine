//! Verify an absolute AllReduce budget from the source range of each shard.
//! Outward dyadic arithmetic bounds every intermediate sum for any tree.
use super::*;
use verimath_check::numerics::*;
use verimath_check::spec_laws::number as laws;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::OpSpec;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub open spec fn local(r: &Reduction) -> real {
    r.local_error as real * two(r.exponent as int)
}

pub open spec fn add(r: &Reduction) -> real {
    r.add_error as real * two(r.exponent as int)
}

pub open spec fn amplitude(v: CoreValueRange) -> real {
    max(abs(real_dy(v.lo)), abs(real_dy(v.hi)))
}

pub open spec fn limit(r: &Reduction, v: CoreValueRange) -> real {
    r.width as real * amplitude(v) + local(r)
}

pub open spec fn enough(r: &Reduction, v: CoreValueRange) -> bool {
    let peak = r.world_size as real * (limit(r, v) + add(r));
    &&& peak <= two(127)
    &&& peak <= 16777216real * add(r)
    &&& two(-149) <= add(r)
}

pub open spec fn covered(r: &Reduction, s: &OpSpec) -> bool {
    r.world_size <= 1 || match s.domain.buffers@[0].value_range {
        Some(v) => enough(r, v),
        None => false,
    }
}

fn le(a: CoreDy, b: CoreDy) -> (ok: bool)
    ensures
        ok == (real_dy(a) <= real_dy(b)),
{
    proof {
        laws::lemma_dy_to_rat_def(a);
        laws::lemma_dy_to_rat_def(b);
        laws::lemma_rat_compare(dy_to_rat(a), dy_to_rat(b));
    }
    dy_le(a, b)
}

fn absolute(a: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> real_dy(r->Some_0) == abs(real_dy(a)),
{
    let Some(out) = dy_abs(a) else { return None };
    proof {
        let x = dy_to_rat(a);
        let y = dy_to_rat(out);
        laws::lemma_dy_to_rat_def(a);
        laws::lemma_rat_abs(x);
        laws::lemma_rat_compare(y, rat_abs(x));
        laws::lemma_rat_compare(rat_abs(x), y);
        reveal(rat_eq);
        reveal(rat_le);
        assert(rat_real(y) == rat_real(rat_abs(x)));
    }
    Some(out)
}

fn plus(a: CoreDy, b: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> real_dy(a) + real_dy(b) <= real_dy(r->Some_0),
{
    let Some(out) = dy_add_up(a, b) else { return None };
    proof {
        laws::lemma_dy_to_rat_def(a);
        laws::lemma_dy_to_rat_def(b);
        laws::lemma_rat_add(dy_to_rat(a), dy_to_rat(b));
        laws::lemma_rat_compare(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(out));
    }
    Some(out)
}

fn scale(n: u64, a: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> n as real * real_dy(a) <= real_dy(r->Some_0),
{
    let m = CoreDy { m: n as i128, e: 0 };
    let Some(out) = dy_mul_up(m, a) else { return None };
    proof {
        laws::lemma_dy_to_rat_def(a);
        laws::lemma_dy_to_rat_def(m);
        laws::lemma_rat_mul(dy_to_rat(m), dy_to_rat(a));
        laws::lemma_rat_compare(rat_mul(dy_to_rat(m), dy_to_rat(a)), dy_to_rat(out));
        partial::dyadic(n as i128, 0);
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(0) == 1) by (compute);
        assert(two(0) == 1real);
        assert(real_dy(m) == n as real) by (nonlinear_arith)
            requires
                real_dy(m) == n as real * two(0),
                two(0) == 1real,
        ;
        assert(real_dy(m) * real_dy(a) == rat_real(rat_mul(dy_to_rat(m), dy_to_rat(a))));
        assert(real_dy(m) * real_dy(a) <= real_dy(out));
    }
    Some(out)
}

fn peak(r: &Reduction, v: CoreValueRange) -> (res: Option<CoreDy>)
    ensures
        res is Some ==> r.world_size as real * (limit(r, v) + add(r)) <= real_dy(res->Some_0),
{
    let lo = absolute(v.lo)?;
    let hi = absolute(v.hi)?;
    let mag = if le(lo, hi) {
        hi
    } else {
        lo
    };
    let sum = scale(r.width, mag)?;
    let round = CoreDy { m: r.local_error as i128 + r.add_error as i128, e: r.exponent };
    let per_rank = plus(sum, round)?;
    proof {
        partial::dyadic(round.m, round.e);
        assert(real_dy(round) == local(r) + add(r)) by (nonlinear_arith)
            requires
                real_dy(round) == (r.local_error + r.add_error) as real * two(r.exponent as int),
        ;
        assert(real_dy(mag) == amplitude(v));
        let n = r.world_size as real;
        assert(n * (limit(r, v) + add(r)) <= n * real_dy(per_rank)) by (nonlinear_arith)
            requires
                n >= 0real,
                limit(r, v) + add(r) <= real_dy(per_rank),
        ;
    }
    scale(r.world_size as u64, per_rank)
}

pub(super) fn check(s: &OpSpec, r: &Reduction) -> (ok: bool)
    requires
        reduction::sum(s, r),
    ensures
        ok ==> covered(r, s),
{
    if r.world_size <= 1 {
        return true;
    }
    let Some(v) = s.domain.buffers[0].value_range else { return false };
    let Some(upper) = peak(r, v) else { return false };
    let err = CoreDy { m: r.add_error as i128, e: r.exponent };
    let relative = CoreDy { m: 16777216i128 * r.add_error as i128, e: r.exponent };
    proof {
        partial::dyadic(1, 127);
        partial::dyadic(1, -149i64);
        partial::dyadic(err.m, err.e);
        partial::dyadic(relative.m, relative.e);
        assert(real_dy(relative) == 16777216real * add(r)) by (nonlinear_arith)
            requires
                real_dy(relative) == (16777216 * r.add_error) as real * two(r.exponent as int),
        ;
    }
    le(upper, CoreDy { m: 1, e: 127 }) && le(upper, relative) && le(CoreDy { m: 1, e: -149 }, err)
}

} // verus!
