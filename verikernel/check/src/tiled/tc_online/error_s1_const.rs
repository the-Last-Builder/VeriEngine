//! Stage-1 O(1) dot-plan soundness, `sum_cuts` splitting, and `InvSqrt { n: 64 | 128 }`
//! F32 constant rounding proofs supporting `error_s1`.
use super::types::*;
use crate::tiled::dot_error::*;
use crate::tiled::tc_step::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verimath_check::model_proofs::analysis::native::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::completed as completed_proofs;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::interval::completed;
use verimath_model::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Fixed O(1) `DotLoopErrorPlan` for Stage-1 inner products (`|Q|, |K| <= 1`, `d_head = 64 | 128`).
pub open spec fn s1_dot_error_plan(d_head: u32) -> DotLoopErrorPlan {
    let steps = (d_head / 16) as u64;
    DotLoopErrorPlan {
        steps_max: steps,
        block_mag: CoreDy { m: 16, e: 0 },
        mag_cap: CoreDy { m: 160, e: 0 },
        out_mag_cap: CoreDy { m: 160, e: 0 },
        eps_step: CoreDy { m: 1i128, e: -13i64 },
        total_err: CoreDy { m: steps as i128, e: -13i64 },
    }
}

/// Bundled `TcKTileAccCtx` for Stage-1 inner products (`bound_a = bound_b = 1`).
pub open spec fn s1_acc_ctx(arch: TargetArch, d_head: u32) -> TcKTileAccCtx {
    let steps = (d_head / 16) as i128;
    TcKTileAccCtx {
        err: s1_dot_error_plan(d_head),
        arch,
        bound_a: CoreDy { m: 1i128, e: 0i64 },
        bound_b: CoreDy { m: 1i128, e: 0i64 },
        out_dtype: Storage::F32,
        k_max: d_head as u64,
        abs_tol: CoreDy { m: steps, e: -13i64 },
        has_scale: false,
        scale_abs: CoreDy { m: 1i128, e: 0i64 },
    }
}

pub proof fn lemma_sum_cuts_wf(n: nat, f: spec_fn(int) -> Cut)
    requires
        forall|i: int| 0 <= i < n as int ==> (#[trigger] f(i)).wf(),
    ensures
        quantity::sum_cuts(n, f).wf(),
    decreases n,
{
    if n == 0 {
        lemma_point(0real);
    } else {
        let nm1 = (n - 1) as nat;
        lemma_sum_cuts_wf(nm1, f);
        addition::lemma_add(quantity::sum_cuts(nm1, f), f(nm1 as int));
    }
}

pub proof fn lemma_sum_cuts_split(n: nat, m: nat, f: spec_fn(int) -> Cut)
    requires
        forall|i: int| 0 <= i < (n + m) as int ==> (#[trigger] f(i)).wf(),
    ensures
        quantity::sum_cuts(n, f).wf(),
        quantity::sum_cuts(n + m, f) == quantity::sum_cuts(n, f).add(
            quantity::sum_cuts(m, |i: int| f((n as int) + i)),
        ),
    decreases m,
{
    let g = |i: int| f((n as int) + i);
    if m == 0 {
        lemma_sum_cuts_wf(n, f);
        addition::lemma_add_zero(quantity::sum_cuts(n, f));
        assert(n + 0 == n);
    } else {
        let mm1 = (m - 1) as nat;
        lemma_sum_cuts_split(n, mm1, f);
        lemma_sum_cuts_wf(mm1, g);
        let c = f((n + mm1) as int);
        assert(g(mm1 as int) == c);
        addition::lemma_add_assoc(quantity::sum_cuts(n, f), quantity::sum_cuts(mm1, g), c);
        assert(n + m == (n + mm1) + 1);
    }
}

/// Proves `s1_acc_ctx(arch, d_head).sound()` for Hopper and Blackwell targets.
pub proof fn lemma_s1_dot_plan_sound(arch: TargetArch, d_head: u32)
    requires
        d_head == 64 || d_head == 128,
    ensures
        s1_acc_ctx(arch, d_head).sound(),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    let ac = s1_acc_ctx(arch, d_head);
    let p = spec_hw_profile(arch);
    lemma_dy_scale(ac.bound_a);
    lemma_dy_scale(ac.bound_b);
    lemma_dy_scale(ac.scale_abs);
    lemma_dy_scale(ac.err.block_mag);
    lemma_dy_scale(ac.err.mag_cap);
    lemma_dy_scale(ac.err.out_mag_cap);
    lemma_dy_scale(ac.err.eps_step);
    lemma_dy_scale(ac.err.total_err);
    lemma_dy_scale(ac.abs_tol);
    lemma_dy_scale(p.mma_bf16_step_rel);
    lemma_dy_scale(p.mma_bf16_step_abs);
    lemma_dy_scale(p.f32_max_finite);
    lemma_scale(0);
    lemma_scale(-13);
    lemma_scale(-24);
    lemma_scale(-48);
    lemma_scale(-126);
    lemma_scale(-174);
    lemma_scale(103);
    lemma_scale(104);
    lemma_scale(128);
    lemma2_to64();
    lemma_pow2_adds(25, 103);
    lemma_pow2_adds(24, 24);
    lemma_pow2_adds(13, 35);
    lemma_pow2_adds(48, 126);
    lemma_pow2_pos(103);
    lemma_pow2_pos(104);
    lemma_pow2_pos(126);
    lemma_pow2_strictly_increases(10, 103);
    lemma_pow2_strictly_increases(10, 104);
    lemma_pow2_strictly_increases(10, 126);
    assert(pow2(0) == 1 && pow2(10) == 1024 && pow2(13) == 8192 && pow2(24) == 16_777_216);
    assert(pow2(25) == 33_554_432 && pow2(35) == 34_359_738_368);
    assert(pow2(48) == 16_777_216 * 16_777_216);
    assert(two(0) == 1real && two(-13) == 1real / 8192real && two(-24) == 1real / 16777216real);
    assert(two(128) == (pow2(25) as real) * (pow2(103) as real)) by (nonlinear_arith)
        requires
            two(128) == pow2(128) as real,
            pow2(128) == pow2(25) * pow2(103),
    ;
    assert(two(-126) < 1real && 160real < two(128) - two(103) && 161real <= real_dy(
        p.f32_max_finite,
    )) by (nonlinear_arith)
        requires
            two(128) == (pow2(25) as real) * (pow2(103) as real),
            two(103) == pow2(103) as real,
            pow2(25) == 33_554_432,
            pow2(103) > 1024,
            real_dy(p.f32_max_finite) == 16777215real * (pow2(104) as real),
            pow2(104) > 1024,
            two(-126) == 1real / (pow2(126) as real),
            pow2(126) > 1024,
    ;
    let rel = real_dy(p.mma_bf16_step_rel);
    let abs_e = real_dy(p.mma_bf16_step_abs);
    assert(rel * 160real + abs_e + rel * two(-126) * 1real + two(-24) * 1real * 1real <= two(-13))
        by (nonlinear_arith)
        requires
            rel == 176160785real * (1real / (pow2(48) as real)),
            abs_e == 176160785real * (1real / (pow2(174) as real)),
            two(-126) == 1real / (pow2(126) as real),
            two(-24) == 1real / (pow2(24) as real),
            two(-13) == 1real / (pow2(13) as real),
            pow2(48) == pow2(24) * pow2(24),
            pow2(48) == pow2(13) * pow2(35),
            pow2(174) == pow2(48) * pow2(126),
            pow2(13) == 8192,
            pow2(24) == 16_777_216,
            pow2(35) == 34_359_738_368,
            pow2(126) > 1024,
    ;
    assert(dot_hi_ab(1real, 1real) == 1real);
    assert(real_dy(ac.bound_a) == 1real && real_dy(ac.bound_b) == 1real && real_dy(ac.scale_abs)
        == 1real && real_dy(ac.err.block_mag) == 16real && real_dy(ac.err.mag_cap) == 160real
        && real_dy(ac.err.out_mag_cap) == 160real && real_dy(ac.err.eps_step) == 1real / 8192real
        && real_dy(ac.err.total_err) == ((d_head / 16) as real) / 8192real && real_dy(ac.abs_tol)
        == ((d_head / 16) as real) / 8192real) by (nonlinear_arith)
        requires
            two(0) == 1real,
            two(-13) == 1real / 8192real,
            real_dy(ac.bound_a) == 1real * two(0),
            real_dy(ac.bound_b) == 1real * two(0),
            real_dy(ac.scale_abs) == 1real * two(0),
            real_dy(ac.err.block_mag) == 16real * two(0),
            real_dy(ac.err.mag_cap) == 160real * two(0),
            real_dy(ac.err.out_mag_cap) == 160real * two(0),
            real_dy(ac.err.eps_step) == 1real * two(-13),
            real_dy(ac.err.total_err) == ((d_head / 16) as real) * two(-13),
            real_dy(ac.abs_tol) == ((d_head / 16) as real) * two(-13),
    ;
    let st = (d_head / 16) as real;
    assert(st * 16real + st * (1real / 8192real) + 16real <= 160real && 1real * 160real == 160real
        && 16real * 1real * 1real == 16real && st * (1real / 8192real) == ((d_head / 16) as real)
        / 8192real) by (nonlinear_arith)
        requires
            d_head == 64 || d_head == 128,
            st == (d_head / 16) as real,
    ;
}

/// Exact `1 / sqrt(64) = 1 / 8 = 0x3e00_0000` identity and F32 nearest proof.
pub proof fn lemma_inv_sqrt_64_exact()
    ensures
        inv_sqrt_ideal(64) == Cut::point(1real / 8real),
        inv_sqrt_ideal(64).wf(),
        completed::nearest(inv_sqrt_ideal(64)) == 0x3e00_0000,
        Storage::F32.finite(0x3e00_0000),
        Storage::F32.decode(0x3e00_0000) == 1real / 8real,
{
    let t = Storage::F32;
    let b = 0x3e00_0000int;
    lemma_point(64real);
    lemma_point(8real);
    lemma_point(1real / 8real);
    lemma_point(1real);
    sqrt_is_principal_root(64real, 8real);
    lemma_sqrt_point(64real, 8real);
    assert(Cut::point(8real).above(0real));
    assert(Cut::point(1real / 8real).nonnegative()) by {
        limits::lemma_point_order(0real, 1real / 8real);
    }
    positive::lemma_reciprocal(Cut::point(8real));
    positive::lemma_product(Cut::point(8real), Cut::point(8real).reciprocal());
    multiplication::lemma_product_points(1real / 8real, 8real);
    multiplication::lemma_product_cancel(
        Cut::point(8real).reciprocal(),
        Cut::point(1real / 8real),
        Cut::point(8real),
    );
    assert(inv_sqrt_ideal(64) == Cut::point(1real / 8real));

    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3e00_0000) && Storage::F32.decode(0x3e00_0000) == 1real / 8real)
        by (compute);
    lemma_layout(b);
    let x = Cut::point(1real / 8real);
    completed_proofs::lemma_nearest_defined(x);
    assert(!x.below(0real)) by {
        limits::lemma_point_order(0real, 1real / 8real);
    }
    assert forall|c: int| #[trigger] t.finite(c) implies completed::preferred(b, c, x) by {
        if c != b {
            lemma_layout(c);
            lemma_significand(c);
            let v = t.decode(c);
            let u = 1real / 8real;
            if c >= t.sign_bit() {
                assert(v <= 0real);
            } else if c < b {
                lemma_f32_magnitude_order(c, b);
            } else {
                lemma_f32_magnitude_order(b, c);
            }
            let m = (u + v) / 2real;
            if u < v {
                assert(u < m && !x.above(u));
                assert(x.below(m));
            } else {
                assert(m < u && x.above(m));
                assert(!completed::closer(x, v, u)) by {
                    if x.below(m) {
                        let r = choose|r: real| r < m && !x.above(r);
                        assert(r < u && x.above(r));
                    }
                }
            }
        }
    }
    assert(completed::nearest_candidate(b, x));
}

/// Unified `InvSqrt { n: d_head }` F32 constant characterization for `d_head in {64, 128}`.
pub proof fn lemma_inv_sqrt_word(d_head: u32)
    requires
        d_head == 64 || d_head == 128,
    ensures
        inv_sqrt_ideal(d_head).wf(),
        completed::nearest(inv_sqrt_ideal(d_head)) == inv_sqrt_f32_word(d_head),
        Storage::F32.finite(inv_sqrt_f32_word(d_head)),
        d_head == 64 ==> inv_sqrt_ideal(64) == Cut::point(1real / 8real) && Storage::F32.decode(
            inv_sqrt_f32_word(64),
        ) == 1real / 8real,
        d_head == 128 ==> Storage::F32.decode(inv_sqrt_f32_word(128)) == 23726566real
            / 268435456real,
{
    if d_head == 64 {
        lemma_inv_sqrt_64_exact();
    } else {
        completed_proofs::lemma_inverse_root_nearest();
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0x3db5_04f3) && Storage::F32.decode(0x3db5_04f3) == 23726566real
            / 268435456real) by (compute);
    }
}

} // verus!
