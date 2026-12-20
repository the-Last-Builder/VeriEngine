//! Verified proof lemmas for `hardware_inner_product` declarative specifications.
pub mod inner_product {
    use verikernel_model::hardware::scalar::inner_product::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::expr::inner_product::Factors;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

// The fused input can exceed 128 by the accumulated drift. Even at 129
// the relative cell bound is below 1/100000; the subnormal case is smaller.
pub(crate) proof fn round(arch: TargetArch, a: int, b: int, c: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        abs(Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c)) <= 129real,
    ensures
        Storage::F32.castable(
            Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c),
        ),
        fma_rn_f32(arch, a, b, c).allows(y),
        forall|z: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(z) ==> z == y,
        Storage::F32.finite(y),
        abs(
            Storage::F32.decode(y) - (Storage::F32.decode(a) * Storage::F32.decode(b)
                + Storage::F32.decode(c)),
        ) <= 1real / 100000real,
{
    let t = Storage::F32;
    assert(129real < two(128) - two(103) && two(-149) < 1real / 100000real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(129real < two(128) - two(103) && two(-149) < 1real / 100000real) by (compute);
    }
    crate::model_proofs::hardware_rounding::rounding::lemma_fma_exact(a, b, c);
    let y = crate::model_proofs::hardware_rounding::rounding::lemma_fma_singleton(arch, a, b, c);
    lemma_cell_error(
        y,
        rounding::fma_exact(a, b, c),
        ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit(),
    );
    y
}

pub(crate) proof fn product(x: real, y: real)
    requires
        abs(x) <= 1real,
        abs(y) <= 1real,
    ensures
        -1real <= x * y <= 1real,
{
    assert(-1real <= x * y <= 1real) by (nonlinear_arith)
        requires
            -1real <= x <= 1real,
            -1real <= y <= 1real,
    ;
}

pub(crate) proof fn extend(xs: Factors, lo: int, i: int)
    requires
        lo <= i,
    ensures
        xs.prefix(lo, i + 1).x == xs.prefix(lo, i).x + (xs.left)(i) * (xs.right)(i),
{
}

/// Construct the unique next word before requiring any extension of the history.
pub proof fn lemma_next(
    arch: TargetArch,
    w: Operands,
    xs: Factors,
    lo: int,
    i: int,
    acc: int,
) -> (y: int)
    requires
        lo <= i < lo + 128,
        w.paired(xs, i),
        accurate(xs, lo, i, acc),
    ensures
        Storage::F32.castable((xs.left)(i) * (xs.right)(i) + Storage::F32.decode(acc)),
        w.step(arch, i, acc).allows(y),
        forall|z: int| #[trigger] w.step(arch, i, acc).allows(z) ==> z == y,
        accurate(xs, lo, i + 1, y),
{
    let x = (xs.left)(i);
    let b = (xs.right)(i);
    product(x, b);
    extend(xs, lo, i);
    round(arch, (w.left)(i), (w.right)(i), acc)
}

pub proof fn lemma_seed(xs: Factors, lo: int)
    ensures
        accurate(xs, lo, lo, 0),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

pub proof fn lemma_prefix(
    arch: TargetArch,
    w: Operands,
    xs: Factors,
    lo: int,
    end: int,
    h: Seq<int>,
)
    requires
        w.bounded(xs, lo, end),
        w.history(arch, lo, end, h),
    ensures
        accurate(xs, lo, end, h.last()),
    decreases end - lo,
{
    if end == lo {
        lemma_seed(xs, lo);
    } else {
        lemma_prefix(arch, w, xs, lo, end - 1, h.drop_last());
        assert(h.drop_last().last() == h[h.len() - 2]);
        let y = lemma_next(arch, w, xs, lo, end - 1, h.drop_last().last());
        assert(w.step(arch, end - 1, h.drop_last().last()).allows(h.last()));
        assert(y == h.last());
    }
}

pub proof fn lemma_exists(arch: TargetArch, w: Operands, xs: Factors, lo: int, end: int) -> (h: Seq<
    int,
>)
    requires
        w.bounded(xs, lo, end),
    ensures
        w.history(arch, lo, end, h),
        accurate(xs, lo, end, h.last()),
    decreases end - lo,
{
    if lo == end {
        lemma_seed(xs, lo);
        seq![0int]
    } else {
        let prior = lemma_exists(arch, w, xs, lo, end - 1);
        let y = lemma_next(arch, w, xs, lo, end - 1, prior.last());
        let h = prior.push(y);
        assert(h.drop_last() =~= prior);
        h
    }
}

} // verus!
}

pub mod scale {
    use crate::model_proofs::hardware_inner_product::inner_product::*;
    use verikernel_model::hardware::scalar::inner_product::scale::*;
    use verikernel_model::hardware::scalar::inner_product::*;
    use verikernel_model::hardware::scalar::*;
    use verikernel_model::hardware::*;
    use verikernel_model::launch::TargetArch;
    use verimath_check::model_proofs::rounding::*;
    use verimath_model::analysis;
    use verimath_model::analysis::addition;
    use verimath_model::analysis::limits;
    use verimath_model::analysis::logarithm;
    use verimath_model::analysis::ring;
    use verimath_model::analysis::Cut;
    use verimath_model::number::*;
    use verimath_model::opspec::expr::inner_product::Factors;
    use verimath_model::opspec::value;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Storage;
    use verimath_model::rounding::interval::completed;
    use verimath_model::rounding::*;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

// The two exact midpoints are one unit either side of the coefficient
// when expressed over 2^28. Multiplication preserves their order for x >= 0.
pub(crate) proof fn positive(x: real, v: real)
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
    verimath_check::model_proofs::analysis::multiplication::lemma_inverse_sqrt_cell();
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(r, lo);
    verimath_check::model_proofs::analysis::limits::lemma_endpoints(r, hi);
    verimath_check::model_proofs::analysis::lemma_point(lo);
    verimath_check::model_proofs::analysis::lemma_point(hi);
    verimath_check::model_proofs::analysis::lemma_point(x);
    verimath_check::model_proofs::analysis::limits::lemma_point_order(0real, x);
    verimath_check::model_proofs::analysis::ring::lemma_mul(Cut::point(x), r);
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(Cut::point(lo), r, Cut::point(x));
    verimath_check::model_proofs::analysis::ring::lemma_mul_order(r, Cut::point(hi), Cut::point(x));
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(lo, x);
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(hi, x);
    assert(Cut::point(lo * x).le(ideal(x)));
    assert(ideal(x).le(Cut::point(hi * x)));
    assert(Cut::point(lo * x).above(v - 1real / 4096real));
    assert(!ideal(x).above(hi * x));
}

pub(crate) proof fn signed(x: real, v: real)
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
        verimath_check::model_proofs::analysis::multiplication::lemma_inverse_sqrt_cell();
        verimath_check::model_proofs::analysis::lemma_point(-x);
        verimath_check::model_proofs::analysis::addition::lemma_add_points(-x, 0real);
        verimath_check::model_proofs::analysis::ring::lemma_mul_neg(Cut::point(-x), r);
        assert(ideal(x) == ideal(-x).neg());
        verimath_check::model_proofs::analysis::addition::lemma_neg(ideal(-x));
        verimath_check::model_proofs::analysis::addition::lemma_neg_order(
            ideal(-x),
            v - 1real / 4096real,
        );
        verimath_check::model_proofs::analysis::addition::lemma_neg_order(
            ideal(-x),
            v + 1real / 4096real,
        );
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
    verimath_check::model_proofs::rounding::completed::lemma_inverse_root_nearest();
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
    let y = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, a, b);
    lemma_cell_error(
        y,
        rat_mul(binary_value(t, a), binary_value(t, b)),
        (a >= t.sign_bit()) != (b >= t.sign_bit()),
    );
    assert(abs(t.decode(y) - exact) <= 1real / 1000000real);
    signed(x, t.decode(y));
    y
}

} // verus!
}
