//! Absolute error budgets for the FMA recurrence and the pairwise join.
//! The subnormal branch uses the F32 cell bound without a normality premise.
use super::grid::*;
use crate::model_proofs::hardware_rounding::{binary::*, rounding::*};
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::rounding::*;

verus! {

pub open spec fn val(w: int) -> real {
    Storage::F32.decode(w)
}

pub open spec fn budget(i: int) -> real {
    (i as real) / 262144real
}

pub open spec fn accurate(i: int, x: real, w: int) -> bool {
    &&& 0 <= i <= 155648
    &&& Storage::F32.finite(w)
    &&& abs(x) <= (i as real) / 4096real
    &&& abs(val(w) - x) <= budget(i)
}

pub proof fn limits()
    ensures
        129real < two(128) - two(103),
        two(-149) < 1real / 262144real,
        Storage::F32.finite(0),
        val(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(129real < two(128) - two(103) && two(-149) < 1real / 262144real) by (compute);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

pub proof fn product(a: real, b: real)
    requires
        abs(a) <= 1real / 64real,
        abs(b) <= 1real / 64real,
    ensures
        abs(a * b) <= 1real / 4096real,
{
    assert(-1real / 4096real <= a * b <= 1real / 4096real) by (nonlinear_arith)
        requires
            -1real / 64real <= a <= 1real / 64real,
            -1real / 64real <= b <= 1real / 64real,
    ;
}

pub proof fn fma(arch: TargetArch, i: int, x: real, a: int, b: int, c: int) -> (w: int)
    requires
        accurate(i, x, c),
        i < 155648,
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        abs(val(a)) <= 1real / 64real,
        abs(val(b)) <= 1real / 64real,
    ensures
        Storage::F32.castable(val(a) * val(b) + val(c)),
        fma_rn_f32(arch, a, b, c).allows(w),
        forall|q: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(q) ==> q == w,
        accurate(i + 1, x + val(a) * val(b), w),
{
    limits();
    product(val(a), val(b));
    let t = Storage::F32;
    let e = val(a) * val(b) + val(c);
    assert(abs(e) <= 64real);
    lemma_fma_exact(a, b, c);
    let w = lemma_fma_singleton(arch, a, b, c);
    lemma_cell_error(
        w,
        rounding::fma_exact(a, b, c),
        ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit(),
    );
    assert(abs(val(w) - e) <= 1real / 262144real);
    w
}

pub proof fn plus(arch: TargetArch, a: int, b: int) -> (w: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        abs(val(a)) <= 64real,
        abs(val(b)) <= 64real,
    ensures
        Storage::F32.castable(val(a) + val(b)),
        add_rn_f32(arch, a, b).allows(w),
        forall|q: int| #[trigger] add_rn_f32(arch, a, b).allows(q) ==> q == w,
        Storage::F32.finite(w),
        abs(val(w) - (val(a) + val(b))) <= 1real / 131072real,
{
    limits();
    let t = Storage::F32;
    let w = lemma_add_singleton(arch, a, b);
    lemma_cell_error(
        w,
        rat_add(binary_value(t, a), binary_value(t, b)),
        a >= t.sign_bit() && b >= t.sign_bit(),
    );
    w
}

} // verus!
