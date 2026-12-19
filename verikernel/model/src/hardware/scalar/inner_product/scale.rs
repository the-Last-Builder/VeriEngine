//! Full-width score: the coefficient used by PTX is a word, but the
//! coefficient in the reference product is the exact completed real.
use super::*;
use verimath_model::analysis::{self, addition, limits, ring, Cut};
use verimath_model::rounding::interval::completed;

mod controls;

verus! {

pub open spec fn ideal(x: real) -> Cut {
    Cut::point(x).mul(Cut::point(128real).sqrt().reciprocal())
}

pub open spec fn scaled(x: real, y: int) -> bool {
    let v = Storage::F32.decode(y);
    &&& Storage::F32.finite(y)
    &&& -12real < v < 12real
    &&& ideal(x).wf()
    &&& ideal(x).above(v - 1real / 4096real)
    &&& ideal(x).below(v + 1real / 4096real)
}

// The two exact midpoints are one unit either side of the coefficient
// when expressed over 2^28. Multiplication preserves their order for x >= 0.
proof fn positive(x: real, v: real)
    requires
        0real <= x <= 128real,
        abs(v - x * (23726566real / 268435456real)) <= 1real / 8000real,
    ensures
        ideal(x).wf(),
        ideal(x).above(v - 1real / 4096real),
        ideal(x).below(v + 1real / 4096real),
{
    let r = Cut::point(128real).sqrt().reciprocal();
    let lo = 23726565real / 268435456real;
    let hi = 23726567real / 268435456real;
    analysis::multiplication::lemma_inverse_sqrt_cell();
    limits::lemma_endpoints(r, lo);
    limits::lemma_endpoints(r, hi);
    analysis::lemma_point(lo);
    analysis::lemma_point(hi);
    analysis::lemma_point(x);
    limits::lemma_point_order(0real, x);
    ring::lemma_mul(Cut::point(x), r);
    ring::lemma_mul_order(Cut::point(lo), r, Cut::point(x));
    ring::lemma_mul_order(r, Cut::point(hi), Cut::point(x));
    ring::lemma_mul_points(lo, x);
    ring::lemma_mul_points(hi, x);
    assert(Cut::point(lo * x).le(ideal(x)));
    assert(ideal(x).le(Cut::point(hi * x)));
    assert(Cut::point(lo * x).above(v - 1real / 4096real));
    assert(!ideal(x).above(hi * x));
}

proof fn signed(x: real, v: real)
    requires
        abs(x) <= 128real,
        abs(v - x * (23726566real / 268435456real)) <= 1real / 8000real,
    ensures
        -12real < v < 12real,
        ideal(x).wf(),
        ideal(x).above(v - 1real / 4096real),
        ideal(x).below(v + 1real / 4096real),
{
    if x >= 0real {
        positive(x, v);
    } else {
        positive(-x, -v);
        let r = Cut::point(128real).sqrt().reciprocal();
        analysis::multiplication::lemma_inverse_sqrt_cell();
        analysis::lemma_point(-x);
        addition::lemma_add_points(-x, 0real);
        ring::lemma_mul_neg(Cut::point(-x), r);
        assert(ideal(x) == ideal(-x).neg());
        addition::lemma_neg(ideal(-x));
        addition::lemma_neg_order(ideal(-x), v - 1real / 4096real);
        addition::lemma_neg_order(ideal(-x), v + 1real / 4096real);
    }
}

/// Construct the result and cover any allowed request for this history.
pub proof fn lemma_scale(arch: TargetArch, w: Operands, xs: Factors, lo: int, h: Seq<int>) -> (y:
    int)
    requires
        w.bounded(xs, lo, lo + 128),
        w.history(arch, lo, lo + 128, h),
    ensures
        completed::nearest(Cut::point(128real).sqrt().reciprocal()) == 0x3db504f3,
        mul_rn_f32(arch, h.last(), 0x3db504f3) == ScalarResult::Finite(set![y]),
        mul_rn_f32(arch, h.last(), 0x3db504f3).allows(y),
        forall|z: int| #[trigger] mul_rn_f32(arch, h.last(), 0x3db504f3).allows(z) ==> z == y,
        scaled(xs.prefix(lo, lo + 128).x, y),
{
    lemma_prefix(arch, w, xs, lo, lo + 128, h);
    completed::lemma_inverse_root_nearest();
    let t = Storage::F32;
    let a = h.last();
    let b = 0x3db504f3int;
    let x = xs.prefix(lo, lo + 128).x;
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x3db504f3)
        &&& t.decode(0x3db504f3) == 23726566real / 268435456real
        &&& 12real < two(128) - two(103)
        &&& two(-149) < 1real / 1000000real
    }) by (compute);
    let exact = t.decode(a) * t.decode(b);
    assert(exact == t.decode(a) * (23726566real / 268435456real));
    assert(abs(exact) < 12real);
    let y = rounding::binary::lemma_mul_singleton(arch, a, b);
    lemma_cell_error(
        y,
        rat_mul(binary_value(t, a), binary_value(t, b)),
        (a >= t.sign_bit()) != (b >= t.sign_bit()),
    );
    assert(abs(t.decode(y) - exact) <= 1real / 1000000real);
    signed(x, t.decode(y));
    y
}

/// Two independently requested sweeps, even on different targets. No error
/// bound or agreement of either intermediate history is assumed.
pub proof fn lemma_repeat(
    p: TargetArch,
    q: TargetArch,
    w: Operands,
    lo: int,
    h: Seq<int>,
    k: Seq<int>,
    y: int,
    z: int,
)
    requires
        w.history(p, lo, lo + 128, h),
        w.history(q, lo, lo + 128, k),
        mul_rn_f32(p, h.last(), 0x3db504f3).allows(y),
        mul_rn_f32(q, k.last(), 0x3db504f3).allows(z),
    ensures
        h == k,
        y == z,
{
    super::lemma_repeat(p, q, w, lo, lo + 128, h, k);
    let t = Storage::F32;
    let a = h.last();
    let b = 0x3db504f3int;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_rat_mul(binary_value(t, a), binary_value(t, b));
    lemma_rn_cell_unique(
        y,
        z,
        rat_mul(binary_value(t, a), binary_value(t, b)),
        (a >= t.sign_bit()) != (b >= t.sign_bit()),
    );
}

} // verus!
