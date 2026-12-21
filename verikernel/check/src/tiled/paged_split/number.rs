//! Physical F32 bits and the completed-real value computed in parallel.
use super::distance::*;
use super::estimate::*;
use crate::model_proofs::hardware_rounding::rounding::*;
use crate::tiled::online::*;
use verikernel_model::hardware::scalar::envelope::shift::drift::*;
pub use verikernel_model::hardware::scalar::*;
pub use verikernel_model::launch::TargetArch;
pub use verimath_model::opspec::{value::*, Storage};
use vstd::prelude::*;

verus! {

pub ghost struct Float {
    pub bits: int,
    pub ideal: Cut,
}

pub open spec fn val(w: int) -> real {
    Storage::F32.decode(w)
}

pub open spec fn fp(w: int, x: Cut) -> Float {
    Float { bits: w, ideal: x }
}

pub open spec fn raw(w: int) -> Float {
    fp(w, pt(val(w)))
}

impl Float {
    pub open spec fn tracks(self, e: real) -> bool {
        Storage::F32.finite(self.bits) && near(pt(val(self.bits)), self.ideal, e)
    }

    pub open spec fn peak(self) -> bool {
        self.tracks(1real / 4096real) && abs(val(self.bits)) <= 16real
    }
}

pub proof fn literal(w: int)
    requires
        Storage::F32.finite(w),
    ensures
        raw(w).tracks(0real),
        raw(w).tracks(1real / 4096real),
{
    native(val(w), val(w), 0real);
    enlarge(pt(val(w)), pt(val(w)), 0real, 1real / 4096real);
}

pub proof fn top(arch: TargetArch, x: Float, y: Float) -> (z: Float)
    requires
        x.peak(),
        y.peak(),
    ensures
        z.peak(),
        z.ideal == greater(x.ideal, y.ideal),
        max_f32(arch, x.bits, y.bits) == ScalarResult::Finite(set![z.bits]),
        max_f32(arch, x.bits, y.bits).allows(z.bits),
        val(z.bits) == max(val(x.bits), val(y.bits)),
        x == raw(x.bits) && y == raw(y.bits) ==> z == raw(z.bits),
{
    let w = lemma_max_singleton(arch, x.bits, y.bits);
    let a = val(x.bits);
    let b = val(y.bits);
    lemma_point_order(a, b);
    max_error(pt(a), pt(b), x.ideal, y.ideal, 1real / 4096real);
    fp(w, greater(x.ideal, y.ideal))
}

pub open spec fn weight(x: Float, m: Float, w: int) -> Float {
    fp(w, x.ideal.sub(m.ideal).exp())
}

pub open spec fn factor(x: Float, m: Float, w: int) -> bool {
    &&& 0real <= val(w) <= 1real + 1real / 1048576real
    &&& val(x.bits) == val(m.bits) ==> val(w) == 1real
    &&& weight(x, m, w).tracks(1real / 896real)
    &&& x == raw(x.bits) && m == raw(m.bits) ==> weight(x, m, w).tracks(1real / 16000real)
}

pub proof fn exponent(arch: TargetArch, x: Float, m: Float) -> (out: (int, int))
    requires
        x.peak(),
        m.peak(),
        val(x.bits) <= val(m.bits),
    ensures
        ({
            let (delta, t) = out;
            &&& Storage::F32.finite(delta) && Storage::F32.finite(t)
            &&& sub_rn_f32(arch, x.bits, m.bits) == ScalarResult::Finite(set![delta])
            &&& mul_rn_f32(arch, delta, log2_e_word()) == ScalarResult::Finite(set![t])
            &&& exists|w: int| #[trigger] ex2_approx_ftz_f32(arch, t).allows(w)
            &&& forall|w: int| #[trigger] ex2_approx_ftz_f32(arch, t).allows(w) ==> factor(x, m, w)
        }),
{
    let (d, t) = lemma_rescale_factor_error(arch, x.bits, m.bits);
    let a = val(x.bits);
    let b = val(m.bits);
    let r = pt(a - b).exp();
    let v = x.ideal.sub(m.ideal).exp();
    native(a, b, 0real);
    lemma_point_order(a, b);
    exp_error(pt(a), pt(b), x.ideal, m.ideal);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-123) < 1real / 1000000000real) by (compute);
    assert forall|w: int| #[trigger] ex2_approx_ftz_f32(arch, t).allows(w) implies factor(
        x,
        m,
        w,
    ) by {
        let z = pt(val(w));
        lemma_point(val(w));
        let e = val(w) / 16384real + two(-123);
        assert(near(z, r, e));
        enlarge(z, r, e, 1real / 16000real);
        chain(z, r, v, 1real / 16000real, 1real / 1024real);
        enlarge(z, v, 1real / 16000real + 1real / 1024real, 1real / 896real);
    }
    (d, t)
}

} // verus!
