//! O(1) verified Tensor-Core `Bf16Dot` loop affine error & headroom envelope,
//! independent of tensor rank, buffer bindings, or outer operator. Supports
//! identity or constant-scaled F32 epilogues and F32 or BF16 output storage.
use crate::profile::hw_profile;
use crate::spec_laws::packed::*;
use crate::spec_laws::rounding::binary::*;
use crate::spec_laws::tensor::feasibility::*;
use crate::spec_laws::tensor::tensor::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::feasibility::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Storage, TolerancePolicy, ToleranceScale};
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Verified O(1) error envelope for a loop of 16-element BF16 tensor-core dots,
/// optionally followed by a constant F32 epilogue scale and BF16 cast.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DotLoopErrorPlan {
    pub steps_max: u64,
    pub block_mag: CoreDy,
    pub mag_cap: CoreDy,
    pub out_mag_cap: CoreDy,
    pub eps_step: CoreDy,
    pub total_err: CoreDy,
}

pub open spec fn dot_hi_ab(ba: real, bb: real) -> real {
    if ba >= bb {
        if ba >= two(-126) {
            ba
        } else {
            two(-126)
        }
    } else {
        if bb >= two(-126) {
            bb
        } else {
            two(-126)
        }
    }
}

impl DotLoopErrorPlan {
    /// Soundness of the O(1) envelope for `scale_abs = |alpha|` (`1` when unscaled).
    pub open spec fn sound(
        &self,
        arch: TargetArch,
        bound_a: CoreDy,
        bound_b: CoreDy,
        out_dtype: Storage,
        k_max: u64,
        abs_tol: CoreDy,
        has_scale: bool,
        scale_abs: CoreDy,
    ) -> bool {
        let p = spec_hw_profile(arch);
        let ba = real_dy(bound_a);
        let bb = real_dy(bound_b);
        let sa = real_dy(scale_abs);
        let bm = real_dy(self.block_mag);
        let mc = real_dy(self.mag_cap);
        let omc = real_dy(self.out_mag_cap);
        let es = real_dy(self.eps_step);
        let te = real_dy(self.total_err);
        let st = self.steps_max as real;
        let f32_err = st * es;
        let scaled_err = if has_scale {
            sa * f32_err + real_dy(p.f32_mul_rel) * (sa * mc) + real_dy(p.f32_subnormal_abs)
        } else {
            f32_err
        };
        &&& self.steps_max * 16 == k_max
        &&& ba >= 0real && bb >= 0real && sa >= 0real
        &&& (!has_scale ==> sa == 1real)
        &&& bm >= 16real * ba * bb && bm >= 0real
        &&& es >= 0real && mc >= 0real && omc >= 0real
        &&& st * bm + st * es + bm <= mc
        &&& mc + es <= real_dy(p.f32_max_finite)
        &&& sa * mc + (if has_scale {
            real_dy(p.f32_mul_rel) * (sa * mc) + real_dy(p.f32_subnormal_abs)
        } else {
            0real
        }) <= omc
        &&& (out_dtype is Bf16 ==> omc < two(128) - two(119))
        &&& (out_dtype is F32 ==> omc < two(128) - two(103))
        &&& (has_scale ==> sa * mc < two(128) - two(103))
        &&& real_dy(p.mma_bf16_step_rel) * mc + real_dy(p.mma_bf16_step_abs) + real_dy(
            p.mma_bf16_step_rel,
        ) * two(-126) * dot_hi_ab(ba, bb) + two(-24) * ba * bb <= es
        &&& (if out_dtype is Bf16 {
            scaled_err + real_dy(p.bf16_cast_rel) * omc + real_dy(p.bf16_cast_abs) <= te
        } else {
            scaled_err <= te
        })
        &&& te <= real_dy(abs_tol)
    }
}

proof fn lemma_dy_nonneg(d: CoreDy)
    requires
        d.m >= 0,
    ensures
        real_dy(d) >= 0real,
{
    lemma_dy_scale(d);
    lemma_scale(d.e as int);
    assert(real_dy(d) >= 0real) by (nonlinear_arith)
        requires
            real_dy(d) == (d.m as real) * two(d.e as int),
            d.m >= 0,
            two(d.e as int) > 0real,
    ;
}

proof fn lemma_abs_mul_le(x: real, y: real, bx: real, by: real)
    requires
        abs(x) <= bx,
        abs(y) <= by,
        bx >= 0real && by >= 0real,
    ensures
        abs(x * y) <= bx * by,
{
    let ax = if x >= 0real {
        x
    } else {
        -x
    };
    let ay = if y >= 0real {
        y
    } else {
        -y
    };
    assert(ax == abs(x) && ay == abs(y));
    assert(ax * ay <= bx * by) by (nonlinear_arith)
        requires
            0real <= ax <= bx,
            0real <= ay <= by,
    ;
    if x >= 0real && y >= 0real {
        assert(x * y >= 0real && x * y == ax * ay) by (nonlinear_arith)
            requires
                x >= 0real && y >= 0real && ax == x && ay == y,
        ;
    } else if x >= 0real && y < 0real {
        assert(x * y <= 0real && -(x * y) == ax * ay) by (nonlinear_arith)
            requires
                x >= 0real && y < 0real && ax == x && ay == -y,
        ;
    } else if x < 0real && y >= 0real {
        assert(x * y <= 0real && -(x * y) == ax * ay) by (nonlinear_arith)
            requires
                x < 0real && y >= 0real && ax == -x && ay == y,
        ;
    } else {
        assert(x * y >= 0real && x * y == ax * ay) by (nonlinear_arith)
            requires
                x < 0real && y < 0real && ax == -x && ay == -y,
        ;
    }
}

proof fn lemma_two_120_castable()
    ensures
        two(0) == 1real,
        two(120) < two(128) - two(119),
        two(120) < two(128) - two(103),
        two(-126) > 0real,
        two(-24) > 0real,
{
    lemma_scale(0);
    lemma_scale(103);
    lemma_scale(119);
    lemma_scale(120);
    lemma_scale(128);
    lemma_scale(-126);
    lemma_scale(-24);
    lemma_pow2_adds(119, 1);
    lemma_pow2_adds(120, 8);
    lemma_pow2_adds(103, 17);
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(0) == 1 && pow2(1) == 2 && pow2(8) == 256 && pow2(17) == 131072) by (compute);
    assert(two(0) == 1real && two(120) == two(119) * 2real && two(128) == two(120) * 256real && two(
        120,
    ) == two(103) * 131072real) by (nonlinear_arith)
        requires
            two(0) == pow2(0) as real,
            two(119) == pow2(119) as real,
            two(120) == pow2(120) as real,
            two(128) == pow2(128) as real,
            two(103) == pow2(103) as real,
            pow2(0) == 1,
            pow2(120) == pow2(119) * 2,
            pow2(128) == pow2(120) * 256,
            pow2(120) == pow2(103) * 131072,
    ;
    assert(two(120) < two(128) - two(119) && two(120) < two(128) - two(103)) by (nonlinear_arith)
        requires
            two(119) > 0real && two(103) > 0real && two(120) > 0real,
            two(120) == two(119) * 2real,
            two(128) == two(120) * 256real,
            two(120) == two(103) * 131072real,
    ;
}

proof fn lemma_anchor_upper(
    arch: TargetArch,
    a: CoreValueRange,
    b: CoreValueRange,
    ba: real,
    bb: real,
)
    requires
        ba >= 0real && bb >= 0real,
        abs(real_dy(a.lo)) <= ba && abs(real_dy(a.hi)) <= ba,
        abs(real_dy(b.lo)) <= bb && abs(real_dy(b.hi)) <= bb,
    ensures
        ({
            let p = spec_hw_profile(arch);
            let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
            rat_wf(anchor) && 0real <= rat_real(anchor) && rat_real(anchor) <= real_dy(
                p.mma_bf16_step_rel,
            ) * two(-126) * dot_hi_ab(ba, bb) + two(-24) * ba * bb
        }),
{
    let p = spec_hw_profile(arch);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    lemma_dy_nonneg(p.mma_bf16_step_rel);
    lemma_scale(-126);
    lemma_scale(-24);
    assert(p.bf16_subnormal_exp == -126 && real_dy(p.mma_bf16_step_rel) >= 0real && two(-126)
        > 0real && two(-24) > 0real);
    lemma_dy_to_rat_def(a.lo);
    lemma_dy_to_rat_def(a.hi);
    lemma_dy_to_rat_def(b.lo);
    lemma_dy_to_rat_def(b.hi);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_rat_abs(dy_to_rat(a.lo));
    lemma_rat_abs(dy_to_rat(a.hi));
    lemma_rat_abs(dy_to_rat(b.lo));
    lemma_rat_abs(dy_to_rat(b.hi));
    let ma = spec_range_abs_max(a);
    let mb = spec_range_abs_max(b);
    lemma_rat_compare(rat_abs(dy_to_rat(a.lo)), rat_abs(dy_to_rat(a.hi)));
    lemma_rat_compare(rat_abs(dy_to_rat(b.lo)), rat_abs(dy_to_rat(b.hi)));
    assert(0real <= rat_real(ma) <= ba);
    assert(0real <= rat_real(mb) <= bb);
    let norm = dy_int_to_rat(1, -126);
    let ulp = dy_int_to_rat(1, -24);
    lemma_dy_int_to_rat_def(1, -126);
    lemma_dy_int_to_rat_def(1, -24);
    assert(rat_real(norm) == two(-126) && rat_real(ulp) == two(-24)) by {
        lemma_scale(-126);
        lemma_scale(-24);
    }
    let hi_ab = dot_hi_ab(ba, bb);
    let rel = dy_to_rat(p.mma_bf16_step_rel);
    let high = rat_max(rat_max(ma, mb), norm);
    lemma_rat_compare(ma, mb);
    lemma_rat_compare(rat_max(ma, mb), norm);
    assert(0real <= rat_real(high) <= hi_ab);
    lemma_rat_mul(norm, high);
    lemma_rat_mul(rel, rat_mul(norm, high));
    lemma_rat_mul(ma, mb);
    lemma_rat_mul(ulp, rat_mul(ma, mb));
    let nominal = rat_mul(rel, rat_mul(norm, high));
    let product = rat_mul(ulp, rat_mul(ma, mb));
    lemma_rat_compare(nominal, product);
    assert(rat_real(nominal) >= 0real && rat_real(nominal) <= real_dy(p.mma_bf16_step_rel) * two(
        -126,
    ) * hi_ab) by (nonlinear_arith)
        requires
            rat_real(nominal) == real_dy(p.mma_bf16_step_rel) * (two(-126) * rat_real(high)),
            real_dy(p.mma_bf16_step_rel) >= 0real,
            two(-126) > 0real,
            0real <= rat_real(high) <= hi_ab,
    ;
    assert(rat_real(product) >= 0real && rat_real(product) <= two(-24) * ba * bb)
        by (nonlinear_arith)
        requires
            rat_real(product) == two(-24) * (rat_real(ma) * rat_real(mb)),
            two(-24) > 0real,
            0real <= rat_real(ma) <= ba,
            0real <= rat_real(mb) <= bb,
    ;
    let anchor = spec_bf16_subnormal_anchor_bound(p, a, b);
    assert(rat_wf(rat_zero()) && rat_real(rat_zero()) == 0real);
    assert(anchor == rat_zero() || anchor == nominal || anchor == product);
    assert(0real <= rat_real(anchor) && rat_real(anchor) <= real_dy(p.mma_bf16_step_rel) * two(-126)
        * hi_ab + two(-24) * ba * bb);
}

proof fn lemma_bf16_range_some(xs: Seq<u16>, n: nat)
    requires
        1 <= n <= xs.len(),
        forall|k: int| 0 <= k < n ==> Storage::Bf16.finite(#[trigger] xs[k] as int),
    ensures
        bf16_range(xs, n) is Some,
    decreases n,
{
    if n > 1 {
        lemma_bf16_range_some(xs, (n - 1) as nat);
    }
}

proof fn lemma_block_sums_bound(dot: Bf16Dot, ba: real, bb: real, n: nat)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        n <= 16,
        Storage::F32.finite(dot.c as int),
        ba >= 0real && bb >= 0real,
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.a[k] as int) && abs(
                Storage::Bf16.decode(dot.a[k] as int),
            ) <= ba,
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.b[k] as int) && abs(
                Storage::Bf16.decode(dot.b[k] as int),
            ) <= bb,
    ensures
        bf16_range(dot.a, 16) is Some && bf16_range(dot.b, 16) is Some,
        ({
            let (x, m) = dot.sums(n);
            &&& rat_wf(x) && rat_wf(m)
            &&& 0real <= rat_real(m)
            &&& rat_real(m) <= abs(Storage::F32.decode(dot.c as int)) + (n as real) * ba * bb
        }),
    decreases n,
{
    lemma_bf16_range_some(dot.a, 16);
    lemma_bf16_range_some(dot.b, 16);
    lemma_dot_prefix(dot, n);
    if n == 0 {
        let c = mma_dy(Storage::F32, dot.c as int);
        lemma_mma_decode(Storage::F32, dot.c as int);
        lemma_dy_to_rat_def(c);
        lemma_rat_abs(dy_to_rat(c));
        assert((0 as real) * ba * bb == 0real) by (nonlinear_arith);
    } else {
        let prev = (n - 1) as nat;
        lemma_block_sums_bound(dot, ba, bb, prev);
        let k = prev as int;
        let da = mma_dy(Storage::Bf16, dot.a[k] as int);
        let db = mma_dy(Storage::Bf16, dot.b[k] as int);
        lemma_mma_decode(Storage::Bf16, dot.a[k] as int);
        lemma_mma_decode(Storage::Bf16, dot.b[k] as int);
        lemma_dy_to_rat_def(da);
        lemma_dy_to_rat_def(db);
        let prod = rat_mul(dy_to_rat(da), dy_to_rat(db));
        lemma_rat_mul(dy_to_rat(da), dy_to_rat(db));
        lemma_rat_abs(prod);
        lemma_abs_mul_le(
            Storage::Bf16.decode(dot.a[k] as int),
            Storage::Bf16.decode(dot.b[k] as int),
            ba,
            bb,
        );
        assert(rat_real(rat_abs(prod)) <= ba * bb);
        lemma_rat_add(dot.sums(prev).1, rat_abs(prod));
        assert(((prev as real) * ba * bb) + ba * bb == (n as real) * ba * bb) by (nonlinear_arith)
            requires
                n == prev + 1,
        ;
    }
}

proof fn lemma_range_bounded(v: Seq<u16>, n: nat, bound: real)
    requires
        0 < n <= v.len(),
        bound >= 0real,
        bf16_range(v, n) is Some,
        forall|k: int|
            0 <= k < n ==> Storage::Bf16.finite(#[trigger] v[k] as int) && abs(
                Storage::Bf16.decode(v[k] as int),
            ) <= bound,
    ensures
        ({
            let r = bf16_range(v, n)->Some_0;
            abs(real_dy(r.lo)) <= bound && abs(real_dy(r.hi)) <= bound
        }),
    decreases n,
{
    let k = (n - 1) as int;
    let d = mma_dy(Storage::Bf16, v[k] as int);
    lemma_mma_decode(Storage::Bf16, v[k] as int);
    if n > 1 {
        lemma_range_bounded(v, (n - 1) as nat, bound);
    }
}

proof fn lemma_dot_delta_bound(dot: Bf16Dot, ba: real, bb: real, n: nat)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        n <= 16,
        Storage::F32.finite(dot.c as int),
        ba >= 0real && bb >= 0real,
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.a[k] as int) && abs(
                Storage::Bf16.decode(dot.a[k] as int),
            ) <= ba,
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.b[k] as int) && abs(
                Storage::Bf16.decode(dot.b[k] as int),
            ) <= bb,
    ensures
        abs(dot.decoded(n).x - Storage::F32.decode(dot.c as int)) <= (n as real) * ba * bb,
    decreases n,
{
    if n == 0 {
        assert((0 as real) * ba * bb == 0real) by (nonlinear_arith);
    } else {
        let prev = (n - 1) as nat;
        lemma_dot_delta_bound(dot, ba, bb, prev);
        let k = prev as int;
        let ak = Storage::Bf16.decode(dot.a[k] as int);
        let bk = Storage::Bf16.decode(dot.b[k] as int);
        lemma_abs_mul_le(ak, bk, ba, bb);
        assert(((prev as real) * ba * bb) + ba * bb == (n as real) * ba * bb) by (nonlinear_arith)
            requires
                n == prev + 1,
        ;
    }
}

/// One inductive 16-element BF16 tensor-core step: establishes `dot.has_headroom(arch)`
/// and propagates the affine error bound for every permitted F32 result word `d`.
pub proof fn lemma_dot_loop_step(
    plan: &DotLoopErrorPlan,
    arch: TargetArch,
    bound_a: CoreDy,
    bound_b: CoreDy,
    out_dtype: Storage,
    k_max: u64,
    abs_tol: CoreDy,
    has_scale: bool,
    scale_abs: CoreDy,
    dot: Bf16Dot,
    step_idx: nat,
    prev_exact: real,
    next_exact: real,
)
    requires
        plan.sound(arch, bound_a, bound_b, out_dtype, k_max, abs_tol, has_scale, scale_abs),
        step_idx < plan.steps_max,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        abs(prev_exact) <= (step_idx as real) * real_dy(plan.block_mag),
        abs(Storage::F32.decode(dot.c as int) - prev_exact) <= (step_idx as real) * real_dy(
            plan.eps_step,
        ),
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.a[k] as int) && abs(
                Storage::Bf16.decode(dot.a[k] as int),
            ) <= real_dy(bound_a),
        forall|k: int|
            0 <= k < 16 ==> Storage::Bf16.finite(#[trigger] dot.b[k] as int) && abs(
                Storage::Bf16.decode(dot.b[k] as int),
            ) <= real_dy(bound_b),
        next_exact == prev_exact + (dot.decoded(16).x - Storage::F32.decode(dot.c as int)),
    ensures
        dot.has_headroom(arch),
        exists|w: u32| #[trigger] dot.permits(arch, w),
        abs(next_exact) <= ((step_idx + 1) as real) * real_dy(plan.block_mag),
        forall|d: u32| #[trigger]
            dot.permits(arch, d) ==> Storage::F32.finite(d as int) && abs(
                Storage::F32.decode(d as int) - next_exact,
            ) <= ((step_idx + 1) as real) * real_dy(plan.eps_step),
{
    let ba = real_dy(bound_a);
    let bb = real_dy(bound_b);
    let bm = real_dy(plan.block_mag);
    let mc = real_dy(plan.mag_cap);
    let es = real_dy(plan.eps_step);
    let p = spec_hw_profile(arch);
    lemma_block_sums_bound(dot, ba, bb, 16);
    let a_rng = bf16_range(dot.a, 16)->Some_0;
    let b_rng = bf16_range(dot.b, 16)->Some_0;
    lemma_range_bounded(dot.a, 16, ba);
    lemma_range_bounded(dot.b, 16, bb);
    lemma_anchor_upper(arch, a_rng, b_rng, ba, bb);

    let (x, m) = dot.sums(16);
    let c_val = Storage::F32.decode(dot.c as int);
    assert(abs(c_val) <= (step_idx as real) * bm + (step_idx as real) * es);
    assert(rat_real(m) <= mc) by (nonlinear_arith)
        requires
            0 <= step_idx < plan.steps_max,
            bm >= 16real * ba * bb && bm >= 0real && es >= 0real,
            abs(c_val) <= (step_idx as real) * bm + (step_idx as real) * es,
            rat_real(m) <= abs(c_val) + 16real * ba * bb,
            (plan.steps_max as real) * bm + (plan.steps_max as real) * es + bm <= mc,
    ;
    let r = dot.radius(arch);
    let anchor = spec_bf16_subnormal_anchor_bound(p, a_rng, b_rng);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    lemma_dy_nonneg(p.mma_bf16_step_rel);
    lemma_dy_nonneg(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.mma_bf16_step_rel);
    lemma_dy_to_rat_def(p.mma_bf16_step_abs);
    lemma_dy_to_rat_def(p.f32_max_finite);
    lemma_rat_mul(dy_to_rat(p.mma_bf16_step_rel), m);
    lemma_rat_add(dy_to_rat(p.mma_bf16_step_abs), anchor);
    lemma_rat_add(
        rat_mul(dy_to_rat(p.mma_bf16_step_rel), m),
        rat_add(dy_to_rat(p.mma_bf16_step_abs), anchor),
    );
    assert(0real <= rat_real(r) && rat_real(r) <= es) by (nonlinear_arith)
        requires
            rat_real(r) == real_dy(p.mma_bf16_step_rel) * rat_real(m) + real_dy(p.mma_bf16_step_abs)
                + rat_real(anchor),
            0real <= rat_real(m) <= mc,
            real_dy(p.mma_bf16_step_rel) >= 0real && real_dy(p.mma_bf16_step_abs) >= 0real,
            0real <= rat_real(anchor) <= real_dy(p.mma_bf16_step_rel) * two(-126) * dot_hi_ab(
                ba,
                bb,
            ) + two(-24) * ba * bb,
            real_dy(p.mma_bf16_step_rel) * mc + real_dy(p.mma_bf16_step_abs) + real_dy(
                p.mma_bf16_step_rel,
            ) * two(-126) * dot_hi_ab(ba, bb) + two(-24) * ba * bb <= es,
    ;
    lemma_rat_add(m, r);
    lemma_rat_abs(rat_add(m, r));
    lemma_rat_compare(rat_abs(rat_add(m, r)), dy_to_rat(p.f32_max_finite));
    assert(spec_hw_f32_finite(p, rat_add(m, r)));
    assert(dot.has_headroom(arch));
    let w = lemma_dot_exists(dot, arch);
    assert(dot.permits(arch, w));

    lemma_dot_prefix(dot, 16);
    lemma_dot_delta_bound(dot, ba, bb, 16);
    let delta = dot.decoded(16).x - c_val;
    assert(((step_idx as real) * bm) + bm == ((step_idx + 1) as real) * bm) by (nonlinear_arith);
    assert(abs(next_exact) <= abs(prev_exact) + abs(delta));
    assert(abs(next_exact) <= ((step_idx + 1) as real) * bm);
    assert forall|d: u32| #[trigger] dot.permits(arch, d) implies Storage::F32.finite(d as int)
        && abs(Storage::F32.decode(d as int) - next_exact) <= ((step_idx + 1) as real) * es by {
        lemma_dot_error(dot, arch, d);
        let d_val = Storage::F32.decode(d as int);
        assert(abs(d_val - dot.decoded(16).x) <= rat_real(r) <= es);
        assert(((step_idx as real) * es) + es == ((step_idx + 1) as real) * es)
            by (nonlinear_arith);
        assert(d_val - next_exact == (d_val - dot.decoded(16).x) + (c_val - prev_exact));
    }
}

/// Optional F32 constant scale step (`mul.rn.f32(f32_bits, scale_bits)`) before output cast.
pub proof fn lemma_dot_scale_step(
    plan: &DotLoopErrorPlan,
    arch: TargetArch,
    bound_a: CoreDy,
    bound_b: CoreDy,
    out_dtype: Storage,
    k_max: u64,
    abs_tol: CoreDy,
    scale_abs: CoreDy,
    scale_bits: int,
    steps: nat,
    f32_bits: int,
    exact_x: real,
) -> (y_bits: int)
    requires
        plan.sound(arch, bound_a, bound_b, out_dtype, k_max, abs_tol, true, scale_abs),
        steps <= plan.steps_max,
        Storage::F32.finite(f32_bits),
        Storage::F32.finite(scale_bits),
        abs(Storage::F32.decode(scale_bits)) == real_dy(scale_abs),
        abs(exact_x) <= (steps as real) * real_dy(plan.block_mag),
        abs(Storage::F32.decode(f32_bits) - exact_x) <= (steps as real) * real_dy(plan.eps_step),
    ensures
        mul_rn_f32(arch, f32_bits, scale_bits) == ScalarResult::Finite(set![y_bits]),
        Storage::F32.finite(y_bits),
        ({
            let p = spec_hw_profile(arch);
            let sa = real_dy(scale_abs);
            let mc = real_dy(plan.mag_cap);
            let f32_err = (plan.steps_max as real) * real_dy(plan.eps_step);
            let scaled_exact = Storage::F32.decode(scale_bits) * exact_x;
            &&& abs(scaled_exact) <= real_dy(plan.out_mag_cap)
            &&& abs(Storage::F32.decode(y_bits)) <= real_dy(plan.out_mag_cap)
            &&& abs(Storage::F32.decode(y_bits) - scaled_exact) <= sa * f32_err + real_dy(
                p.f32_mul_rel,
            ) * (sa * mc) + real_dy(p.f32_subnormal_abs)
        }),
{
    let p = spec_hw_profile(arch);
    let sa = real_dy(scale_abs);
    let alpha = Storage::F32.decode(scale_bits);
    let bm = real_dy(plan.block_mag);
    let mc = real_dy(plan.mag_cap);
    let omc = real_dy(plan.out_mag_cap);
    let es = real_dy(plan.eps_step);
    let v = Storage::F32.decode(f32_bits);
    assert(abs(exact_x) <= mc && abs(v) <= mc) by (nonlinear_arith)
        requires
            0 <= steps <= plan.steps_max,
            bm >= 0real && es >= 0real,
            abs(exact_x) <= (steps as real) * bm,
            abs(v - exact_x) <= (steps as real) * es,
            (plan.steps_max as real) * bm + (plan.steps_max as real) * es + bm <= mc,
    ;
    lemma_abs_mul_le(v, alpha, mc, sa);
    lemma_abs_mul_le(alpha, exact_x, sa, mc);
    assert(abs(v * alpha) <= sa * mc && abs(alpha * exact_x) <= sa * mc) by (nonlinear_arith)
        requires
            abs(v * alpha) <= mc * sa,
            abs(alpha * exact_x) <= sa * mc,
    ;
    assert(Storage::F32.castable(v * alpha));
    let y = lemma_mul_singleton(arch, f32_bits, scale_bits);
    let prod_r = rat_mul(
        binary_value(Storage::F32, f32_bits),
        binary_value(Storage::F32, scale_bits),
    );
    let y_r = binary_value(Storage::F32, y);
    lemma_binary_value(Storage::F32, y);
    lemma_dy_to_rat_def(p.f32_mul_rel);
    lemma_dy_to_rat_def(p.f32_subnormal_abs);
    lemma_rat_sub(y_r, prod_r);
    lemma_rat_abs(rat_sub(y_r, prod_r));
    lemma_rat_abs(prod_r);
    lemma_rat_mul(dy_to_rat(p.f32_mul_rel), rat_abs(prod_r));
    lemma_rat_add(
        rat_mul(dy_to_rat(p.f32_mul_rel), rat_abs(prod_r)),
        dy_to_rat(p.f32_subnormal_abs),
    );
    lemma_rat_compare(
        rat_abs(rat_sub(y_r, prod_r)),
        rat_add(rat_mul(dy_to_rat(p.f32_mul_rel), rat_abs(prod_r)), dy_to_rat(p.f32_subnormal_abs)),
    );
    let yv = Storage::F32.decode(y);
    assert(real_dy(p.f32_mul_rel) >= 0real && real_dy(p.f32_subnormal_abs) >= 0real) by {
        match arch {
            TargetArch::Sm90 | TargetArch::Sm90a => {},
            TargetArch::Sm120 | TargetArch::Sm120a => {},
        }
        lemma_dy_nonneg(p.f32_mul_rel);
        lemma_dy_nonneg(p.f32_subnormal_abs);
    }
    assert(abs(yv - v * alpha) <= real_dy(p.f32_mul_rel) * (sa * mc) + real_dy(p.f32_subnormal_abs))
        by (nonlinear_arith)
        requires
            abs(yv - v * alpha) <= real_dy(p.f32_mul_rel) * abs(v * alpha) + real_dy(
                p.f32_subnormal_abs,
            ),
            0real <= abs(v * alpha) <= sa * mc,
            real_dy(p.f32_mul_rel) >= 0real,
    ;
    assert(abs(yv) <= omc) by {
        assert(abs(yv) <= abs(v * alpha) + abs(yv - v * alpha));
    }
    assert(yv - alpha * exact_x == (yv - v * alpha) + alpha * (v - exact_x)) by (nonlinear_arith);
    assert(abs(v - exact_x) <= (plan.steps_max as real) * es) by (nonlinear_arith)
        requires
            0 <= steps <= plan.steps_max,
            es >= 0real,
            abs(v - exact_x) <= (steps as real) * es,
    ;
    lemma_abs_mul_le(alpha, v - exact_x, sa, (plan.steps_max as real) * es);
    assert(abs(yv - alpha * exact_x) <= abs(yv - v * alpha) + abs(alpha * (v - exact_x)));
    y
}

/// Prove final output cast (F32 or BF16) succeeds and satisfies `value_within` and `reference_finite_storable`.
pub proof fn lemma_dot_output_ok(
    plan: &DotLoopErrorPlan,
    arch: TargetArch,
    bound_a: CoreDy,
    bound_b: CoreDy,
    out_dtype: Storage,
    k_max: u64,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
    has_scale: bool,
    scale_abs: CoreDy,
    f32_bits: int,
    exact_out: real,
    exact_mag: real,
)
    requires
        plan.sound(arch, bound_a, bound_b, out_dtype, k_max, abs_tol, has_scale, scale_abs),
        out_dtype is Bf16 || out_dtype is F32,
        real_dy(abs_tol) >= 0real && real_dy(rel_tol) >= 0real && exact_mag >= 0real,
        Storage::F32.finite(f32_bits),
        abs(exact_out) <= real_dy(plan.out_mag_cap),
        abs(Storage::F32.decode(f32_bits)) <= real_dy(plan.out_mag_cap),
        ({
            let p = spec_hw_profile(arch);
            let sa = real_dy(scale_abs);
            let mc = real_dy(plan.mag_cap);
            let f32_err = (plan.steps_max as real) * real_dy(plan.eps_step);
            let scaled_err = if has_scale {
                sa * f32_err + real_dy(p.f32_mul_rel) * (sa * mc) + real_dy(p.f32_subnormal_abs)
            } else {
                f32_err
            };
            abs(Storage::F32.decode(f32_bits) - exact_out) <= scaled_err
        }),
    ensures
        ({
            let policy = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
            let ref_v = Value::Real(Number { x: exact_out, mag: exact_mag, valid: true });
            &&& reference_finite_storable(out_dtype, ref_v)
            &&& if out_dtype is Bf16 {
                &&& Storage::Bf16.castable(Storage::F32.decode(f32_bits))
                &&& (exists|b16: int| #[trigger] cvt_rn_bf16_f32(arch, f32_bits).allows(b16))
                &&& (forall|b16: int| #[trigger]
                    cvt_rn_bf16_f32(arch, f32_bits).allows(b16) ==> Storage::Bf16.finite(b16)
                        && value_within(&policy, Storage::Bf16.decode(b16), ref_v))
            } else {
                &&& value_within(&policy, Storage::F32.decode(f32_bits), ref_v)
            }
        }),
{
    let omc = real_dy(plan.out_mag_cap);
    let te = real_dy(plan.total_err);
    let v = Storage::F32.decode(f32_bits);
    let policy = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
    let ref_v = Value::Real(Number { x: exact_out, mag: exact_mag, valid: true });
    let sc = match scale {
        ToleranceScale::Exact => abs(exact_out),
        ToleranceScale::Magnitude => exact_mag,
    };
    assert(real_dy(rel_tol) * sc >= 0real) by (nonlinear_arith)
        requires
            real_dy(rel_tol) >= 0real,
            sc >= 0real,
    ;
    if out_dtype is Bf16 {
        assert(Storage::Bf16.castable(exact_out));
        assert(Storage::Bf16.castable(v));
        let p = spec_hw_profile(arch);
        let x = binary_value(Storage::F32, f32_bits);
        lemma_binary_value(Storage::F32, f32_bits);
        let w0 = lemma_packed_exists(arch, f32_bits, f32_bits);
        lemma_packed_halves(arch, f32_bits, f32_bits, w0);
        let b0 = w0 % 65536;
        assert(cvt_rn_bf16_f32(arch, f32_bits).allows(b0)) by {
            vstd::set_lib::lemma_int_range(0, 0x100000000);
            assert(cvt_rn_bf16x2_f32(arch, f32_bits, f32_bits).allows(w0));
        }
        assert forall|b16: int| #[trigger]
            cvt_rn_bf16_f32(arch, f32_bits).allows(b16) implies Storage::Bf16.finite(b16)
            && value_within(&policy, Storage::Bf16.decode(b16), ref_v) by {
            lemma_binary_value(Storage::Bf16, b16);
            lemma_dy_to_rat_def(p.bf16_cast_rel);
            lemma_dy_to_rat_def(p.bf16_cast_abs);
            lemma_rat_sub(binary_value(Storage::Bf16, b16), x);
            lemma_rat_abs(rat_sub(binary_value(Storage::Bf16, b16), x));
            lemma_rat_abs(x);
            lemma_rat_mul(dy_to_rat(p.bf16_cast_rel), rat_abs(x));
            lemma_rat_add(
                rat_mul(dy_to_rat(p.bf16_cast_rel), rat_abs(x)),
                dy_to_rat(p.bf16_cast_abs),
            );
            lemma_rat_compare(
                rat_abs(rat_sub(binary_value(Storage::Bf16, b16), x)),
                rat_add(
                    rat_mul(dy_to_rat(p.bf16_cast_rel), rat_abs(x)),
                    dy_to_rat(p.bf16_cast_abs),
                ),
            );
            let bv = Storage::Bf16.decode(b16);
            assert(real_dy(p.bf16_cast_rel) >= 0real) by {
                match arch {
                    TargetArch::Sm90 | TargetArch::Sm90a => {},
                    TargetArch::Sm120 | TargetArch::Sm120a => {},
                }
                lemma_dy_nonneg(p.bf16_cast_rel);
            }
            assert(abs(bv - v) <= real_dy(p.bf16_cast_rel) * omc + real_dy(p.bf16_cast_abs))
                by (nonlinear_arith)
                requires
                    real_dy(p.bf16_cast_rel) >= 0real,
                    0real <= abs(v) <= omc,
                    abs(bv - v) <= real_dy(p.bf16_cast_rel) * abs(v) + real_dy(p.bf16_cast_abs),
            ;
            assert(abs(bv - exact_out) <= te);
            assert(value_within(&policy, bv, ref_v));
        }
    } else {
        assert(Storage::F32.castable(exact_out));
        assert(value_within(&policy, v, ref_v));
    }
}

proof fn lemma_dy_le_real(a: CoreDy, b: CoreDy)
    requires
        rat_le(dy_to_rat(a), dy_to_rat(b)),
    ensures
        real_dy(a) <= real_dy(b),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    lemma_dy_to_rat_def(a);
    lemma_dy_to_rat_def(b);
    lemma_rat_compare(dy_to_rat(a), dy_to_rat(b));
}

proof fn lemma_dy_mul_ge_real(a: CoreDy, b: CoreDy, r: CoreDy)
    requires
        rat_le(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r)),
    ensures
        real_dy(a) * real_dy(b) <= real_dy(r),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    lemma_dy_to_rat_wf(r);
    lemma_dy_to_rat_def(a);
    lemma_dy_to_rat_def(b);
    lemma_dy_to_rat_def(r);
    lemma_rat_mul(dy_to_rat(a), dy_to_rat(b));
    lemma_rat_compare(rat_mul(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
}

proof fn lemma_dy_add_ge_real(a: CoreDy, b: CoreDy, r: CoreDy)
    requires
        rat_le(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r)),
    ensures
        real_dy(a) + real_dy(b) <= real_dy(r),
{
    lemma_dy_to_rat_wf(a);
    lemma_dy_to_rat_wf(b);
    lemma_dy_to_rat_wf(r);
    lemma_dy_to_rat_def(a);
    lemma_dy_to_rat_def(b);
    lemma_dy_to_rat_def(r);
    lemma_rat_add(dy_to_rat(a), dy_to_rat(b));
    lemma_rat_compare(rat_add(dy_to_rat(a), dy_to_rat(b)), dy_to_rat(r));
}

/// Executable O(1) tensor-core loop numerical budget verifier. Rejects any breached tolerance.
pub(crate) fn check_dot_error_plan(
    arch: TargetArch,
    bound_a: CoreDy,
    bound_b: CoreDy,
    out_dtype: Storage,
    k_max: u64,
    abs_tol: CoreDy,
    scale_abs_opt: Option<CoreDy>,
) -> (out: Option<DotLoopErrorPlan>)
    requires
        real_dy(bound_a) >= 0real && real_dy(bound_b) >= 0real,
        out_dtype is Bf16 || out_dtype is F32,
        match scale_abs_opt {
            Some(sa) => real_dy(sa) >= 0real,
            None => true,
        },
    ensures
        out is Some ==> out->Some_0.sound(
            arch,
            bound_a,
            bound_b,
            out_dtype,
            k_max,
            abs_tol,
            scale_abs_opt is Some,
            match scale_abs_opt {
                Some(sa) => sa,
                None => CoreDy { m: 1, e: 0 },
            },
        ),
{
    if k_max == 0 || k_max % 16 != 0 {
        return None;
    }
    let steps_max = k_max / 16;
    let prof = hw_profile(arch);
    let ba_bb = dy_mul_up(bound_a, bound_b)?;
    let sixteen = CoreDy { m: 16, e: 0 };
    let block_mag = dy_mul_up(sixteen, ba_bb)?;
    let st_dy = CoreDy { m: steps_max as i128, e: 0 };
    let exact_max = dy_mul_up(st_dy, block_mag)?;
    let two_dy = CoreDy { m: 2, e: 0 };
    let one_dy = CoreDy { m: 1, e: 0 };
    let m1 = dy_add_up(exact_max, block_mag)?;
    let m2 = dy_mul_up(two_dy, m1)?;
    let mag_cap = dy_add_up(m2, one_dy)?;

    let cast_lim = CoreDy { m: 1, e: 120 };
    let norm_dy = CoreDy { m: 1, e: -126 };
    let ab_max = if dy_le(bound_a, bound_b) {
        bound_b
    } else {
        bound_a
    };
    let hi_ab = if dy_le(ab_max, norm_dy) {
        norm_dy
    } else {
        ab_max
    };
    let t_rel_mc = dy_mul_up(prof.mma_bf16_step_rel, mag_cap)?;
    let t_rel_norm = dy_mul_up(prof.mma_bf16_step_rel, norm_dy)?;
    let t_anchor_nom = dy_mul_up(t_rel_norm, hi_ab)?;
    let ulp24 = CoreDy { m: 1, e: -24 };
    let t_anchor_prod = dy_mul_up(ulp24, ba_bb)?;
    let e1 = dy_add_up(t_rel_mc, prof.mma_bf16_step_abs)?;
    let e2 = dy_add_up(e1, t_anchor_nom)?;
    let eps_step = dy_add_up(e2, t_anchor_prod)?;

    let f32_err = dy_mul_up(st_dy, eps_step)?;
    let need_cap = dy_add_up(m1, f32_err)?;
    if !dy_le(need_cap, mag_cap) {
        return None;
    }
    let cap_plus_eps = dy_add_up(mag_cap, eps_step)?;
    if !dy_le(cap_plus_eps, prof.f32_max_finite) {
        return None;
    }
    let zero_dy = CoreDy { m: 0, e: 0 };
    let (has_scale, scale_abs, sa_mc, mr_dy, mul_err_dy, out_mag_cap, se0_dy, scaled_err_dy) =
        match scale_abs_opt {
        Some(sa) => {
            let sm = dy_mul_up(sa, mag_cap)?;
            if !dy_le(sm, cast_lim) {
                return None;
            }
            let mr = dy_mul_up(prof.f32_mul_rel, sm)?;
            let me = dy_add_up(mr, prof.f32_subnormal_abs)?;
            let omc = dy_add_up(sm, me)?;
            let se0 = dy_mul_up(sa, f32_err)?;
            let se = dy_add_up(se0, me)?;
            (true, sa, sm, mr, me, omc, se0, se)
        },
        None => (false, one_dy, mag_cap, zero_dy, zero_dy, mag_cap, f32_err, f32_err),
    };
    if !dy_le(out_mag_cap, cast_lim) {
        return None;
    }
    let (cast_rel_mc_dy, cast_tot_dy, total_err) = match out_dtype {
        Storage::Bf16 => {
            let cast_rel_mc = dy_mul_up(prof.bf16_cast_rel, out_mag_cap)?;
            let cast_tot = dy_add_up(cast_rel_mc, prof.bf16_cast_abs)?;
            let te = dy_add_up(scaled_err_dy, cast_tot)?;
            (cast_rel_mc, cast_tot, te)
        },
        _ => (zero_dy, zero_dy, scaled_err_dy),
    };
    if !dy_le(total_err, abs_tol) {
        return None;
    }
    let plan = DotLoopErrorPlan { steps_max, block_mag, mag_cap, out_mag_cap, eps_step, total_err };
    proof {
        let p = spec_hw_profile(arch);
        lemma_dy_scale(sixteen);
        lemma_dy_scale(st_dy);
        lemma_dy_scale(one_dy);
        lemma_dy_scale(norm_dy);
        lemma_dy_scale(ulp24);
        lemma_dy_scale(cast_lim);
        lemma_dy_scale(two_dy);
        lemma_two_120_castable();
        assert(real_dy(sixteen) == 16real && real_dy(st_dy) == (steps_max as real) && real_dy(
            two_dy,
        ) == 2real && real_dy(one_dy) == 1real && real_dy(norm_dy) == two(-126) && real_dy(ulp24)
            == two(-24) && real_dy(cast_lim) == two(120)) by (nonlinear_arith)
            requires
                two(0) == 1real,
                real_dy(sixteen) == 16real * two(0),
                real_dy(st_dy) == (steps_max as real) * two(0),
                real_dy(two_dy) == 2real * two(0),
                real_dy(one_dy) == 1real * two(0),
                real_dy(norm_dy) == 1real * two(-126),
                real_dy(ulp24) == 1real * two(-24),
                real_dy(cast_lim) == 1real * two(120),
        ;
        match arch {
            TargetArch::Sm90 | TargetArch::Sm90a => {},
            TargetArch::Sm120 | TargetArch::Sm120a => {},
        }
        lemma_dy_nonneg(p.mma_bf16_step_rel);
        lemma_dy_nonneg(p.mma_bf16_step_abs);
        lemma_dy_nonneg(p.f32_mul_rel);
        lemma_dy_nonneg(p.f32_subnormal_abs);
        lemma_dy_nonneg(p.bf16_cast_rel);
        lemma_dy_nonneg(p.bf16_cast_abs);

        lemma_dy_mul_ge_real(bound_a, bound_b, ba_bb);
        lemma_dy_mul_ge_real(sixteen, ba_bb, block_mag);
        lemma_dy_mul_ge_real(st_dy, block_mag, exact_max);
        lemma_dy_add_ge_real(exact_max, block_mag, m1);
        lemma_dy_mul_ge_real(two_dy, m1, m2);
        lemma_dy_add_ge_real(m2, one_dy, mag_cap);
        assert(real_dy(block_mag) >= 16real * real_dy(bound_a) * real_dy(bound_b) && real_dy(
            block_mag,
        ) >= 0real && real_dy(m1) >= 0real && real_dy(mag_cap) >= 1real) by (nonlinear_arith)
            requires
                real_dy(bound_a) >= 0real && real_dy(bound_b) >= 0real,
                real_dy(bound_a) * real_dy(bound_b) <= real_dy(ba_bb),
                16real * real_dy(ba_bb) <= real_dy(block_mag),
                (steps_max as real) * real_dy(block_mag) <= real_dy(exact_max),
                real_dy(exact_max) + real_dy(block_mag) <= real_dy(m1),
                2real * real_dy(m1) <= real_dy(m2),
                real_dy(m2) + 1real <= real_dy(mag_cap),
                steps_max >= 1,
        ;
        lemma_dy_le_real(out_mag_cap, cast_lim);
        lemma_dy_mul_ge_real(p.mma_bf16_step_rel, mag_cap, t_rel_mc);
        lemma_dy_mul_ge_real(p.mma_bf16_step_rel, norm_dy, t_rel_norm);
        lemma_dy_mul_ge_real(t_rel_norm, hi_ab, t_anchor_nom);
        lemma_dy_mul_ge_real(ulp24, ba_bb, t_anchor_prod);
        lemma_dy_add_ge_real(t_rel_mc, p.mma_bf16_step_abs, e1);
        lemma_dy_add_ge_real(e1, t_anchor_nom, e2);
        lemma_dy_add_ge_real(e2, t_anchor_prod, eps_step);
        lemma_dy_mul_ge_real(st_dy, eps_step, f32_err);
        lemma_dy_add_ge_real(m1, f32_err, need_cap);
        lemma_dy_le_real(need_cap, mag_cap);
        lemma_dy_add_ge_real(mag_cap, eps_step, cap_plus_eps);
        lemma_dy_le_real(cap_plus_eps, p.f32_max_finite);
        lemma_dy_le_real(total_err, abs_tol);

        // Relate hi_ab and dot_hi_ab.
        lemma_dy_to_rat_wf(bound_a);
        lemma_dy_to_rat_wf(bound_b);
        lemma_dy_to_rat_wf(ab_max);
        lemma_dy_to_rat_wf(norm_dy);
        lemma_dy_to_rat_def(bound_a);
        lemma_dy_to_rat_def(bound_b);
        lemma_dy_to_rat_def(ab_max);
        lemma_dy_to_rat_def(norm_dy);
        lemma_rat_compare(dy_to_rat(bound_a), dy_to_rat(bound_b));
        lemma_rat_compare(dy_to_rat(ab_max), dy_to_rat(norm_dy));
        assert(real_dy(bound_a) <= real_dy(hi_ab) && real_dy(bound_b) <= real_dy(hi_ab) && two(-126)
            <= real_dy(hi_ab));
        assert(real_dy(p.mma_bf16_step_rel) * two(-126) * dot_hi_ab(
            real_dy(bound_a),
            real_dy(bound_b),
        ) <= real_dy(t_anchor_nom)) by (nonlinear_arith)
            requires
                real_dy(p.mma_bf16_step_rel) >= 0real,
                two(-126) > 0real,
                0real <= dot_hi_ab(real_dy(bound_a), real_dy(bound_b)) <= real_dy(hi_ab),
                real_dy(p.mma_bf16_step_rel) * two(-126) <= real_dy(t_rel_norm),
                real_dy(t_rel_norm) * real_dy(hi_ab) <= real_dy(t_anchor_nom),
        ;
        assert(two(-24) * real_dy(bound_a) * real_dy(bound_b) <= real_dy(t_anchor_prod))
            by (nonlinear_arith)
            requires
                two(-24) > 0real,
                real_dy(bound_a) * real_dy(bound_b) <= real_dy(ba_bb),
                two(-24) * real_dy(ba_bb) <= real_dy(t_anchor_prod),
        ;

        assert(real_dy(eps_step) >= 0real) by (nonlinear_arith)
            requires
                real_dy(p.mma_bf16_step_rel) >= 0real && real_dy(p.mma_bf16_step_abs) >= 0real,
                real_dy(mag_cap) >= 0real && two(-126) > 0real && two(-24) > 0real,
                real_dy(bound_a) >= 0real && real_dy(bound_b) >= 0real,
                dot_hi_ab(real_dy(bound_a), real_dy(bound_b)) >= 0real,
                real_dy(p.mma_bf16_step_rel) * real_dy(mag_cap) <= real_dy(t_rel_mc),
                real_dy(p.mma_bf16_step_rel) * two(-126) * dot_hi_ab(
                    real_dy(bound_a),
                    real_dy(bound_b),
                ) <= real_dy(t_anchor_nom),
                two(-24) * real_dy(bound_a) * real_dy(bound_b) <= real_dy(t_anchor_prod),
                real_dy(t_rel_mc) + real_dy(p.mma_bf16_step_abs) <= real_dy(e1),
                real_dy(e1) + real_dy(t_anchor_nom) <= real_dy(e2),
                real_dy(e2) + real_dy(t_anchor_prod) <= real_dy(eps_step),
        ;
        if has_scale {
            let sa = scale_abs;
            lemma_dy_mul_ge_real(sa, mag_cap, sa_mc);
            lemma_dy_le_real(sa_mc, cast_lim);
            lemma_dy_mul_ge_real(p.f32_mul_rel, sa_mc, mr_dy);
            lemma_dy_add_ge_real(mr_dy, p.f32_subnormal_abs, mul_err_dy);
            lemma_dy_add_ge_real(sa_mc, mul_err_dy, out_mag_cap);
            lemma_dy_mul_ge_real(sa, f32_err, se0_dy);
            lemma_dy_add_ge_real(se0_dy, mul_err_dy, scaled_err_dy);
            assert(real_dy(sa) * real_dy(mag_cap) >= 0real && real_dy(p.f32_mul_rel) * (real_dy(sa)
                * real_dy(mag_cap)) <= real_dy(p.f32_mul_rel) * real_dy(sa_mc) && real_dy(
                p.f32_mul_rel,
            ) * real_dy(sa_mc) >= 0real) by (nonlinear_arith)
                requires
                    real_dy(sa) >= 0real && real_dy(mag_cap) >= 0real,
                    real_dy(p.f32_mul_rel) >= 0real,
                    real_dy(sa) * real_dy(mag_cap) <= real_dy(sa_mc),
            ;
            assert(real_dy(sa) * ((steps_max as real) * real_dy(eps_step)) <= real_dy(sa) * real_dy(
                f32_err,
            )) by (nonlinear_arith)
                requires
                    real_dy(sa) >= 0real,
                    (steps_max as real) * real_dy(eps_step) <= real_dy(f32_err),
            ;
        }
        assert(real_dy(out_mag_cap) >= 0real);
        assert((steps_max as real) * real_dy(block_mag) + (steps_max as real) * real_dy(eps_step)
            + real_dy(block_mag) <= real_dy(mag_cap));
        assert(real_dy(mag_cap) + real_dy(eps_step) <= real_dy(p.f32_max_finite));
        if out_dtype is Bf16 {
            lemma_dy_mul_ge_real(p.bf16_cast_rel, out_mag_cap, cast_rel_mc_dy);
            lemma_dy_add_ge_real(cast_rel_mc_dy, p.bf16_cast_abs, cast_tot_dy);
            lemma_dy_add_ge_real(scaled_err_dy, cast_tot_dy, total_err);
        }
        assert(real_dy(scale_abs) * real_dy(mag_cap) == real_dy(mag_cap) || has_scale)
            by (nonlinear_arith)
            requires
                !has_scale ==> real_dy(scale_abs) == 1real,
        ;
        assert(plan.sound(arch, bound_a, bound_b, out_dtype, k_max, abs_tol, has_scale, scale_abs));
    }
    Some(plan)
}

} // verus!
