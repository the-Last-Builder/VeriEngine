//! Hardware numerical bounds, BF16/F32 prefix sums, Stage-2 `Bf16Dot` step-error
//! bounds, and concrete `<= 1/16` budget decomposition supporting `error_p_*`.
use super::types::*;
use crate::model_proofs::hardware_tensor::feasibility as hw_feas;
use crate::model_proofs::hardware_tensor::tensor as hw_ten;
use verikernel_model::hardware::scalar::envelope::shift::drift as shift_drift;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Sum of the first `n` decoded BF16 elements of `v`.
#[verifier::opaque]
pub open spec fn sum_bf16_prefix(v: Seq<u16>, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        sum_bf16_prefix(v, (n - 1) as nat) + Storage::Bf16.decode(v[(n - 1) as int] as int)
    }
}

/// Sum of the first `n` decoded BF16 products `a[i] * b[i]`.
#[verifier::opaque]
pub open spec fn sum_bf16_prod_prefix(a: Seq<u16>, b: Seq<u16>, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        let idx = (n - 1) as int;
        sum_bf16_prod_prefix(a, b, (n - 1) as nat) + Storage::Bf16.decode(a[idx] as int)
            * Storage::Bf16.decode(b[idx] as int)
    }
}

/// Sum of the first `n` decoded F32 elements of `ws`.
#[verifier::opaque]
pub open spec fn sum_f32_prefix(ws: Seq<int>, n: nat) -> real
    decreases n,
{
    if n == 0 {
        0real
    } else {
        sum_f32_prefix(ws, (n - 1) as nat) + Storage::F32.decode(ws[(n - 1) as int])
    }
}

/// Hardware constant bounds and bit-pattern constants for Hopper and Blackwell.
pub proof fn lemma_tc_hw_bounds(arch: TargetArch)
    ensures
        ({
            let h = spec_hw_profile(arch);
            &&& 150000real < two(128) - two(103)
            &&& 150000real < real_dy(h.f32_max_finite)
            &&& two(-24) == 1real / 16777216real
            &&& 0real < two(-149) < 1real / 1000000000000000real
            &&& two(-146) == 8real * two(-149)
            &&& 0real < two(-134) < 1real / 1000000000000000real
            &&& 0real < two(-125) < 1real / 1000000000000000real
            &&& two(-123) == 4real * two(-125)
            &&& 0real < two(-126) < 1real / 1000000000000000real
            &&& 0real <= real_dy(h.mma_bf16_step_rel) <= 11real / 16777216real
            &&& 0real <= real_dy(h.mma_bf16_step_abs) <= two(-146)
            &&& 0real <= real_dy(h.ex2_approx_rel) <= 1real / 2097152real
            &&& 0real <= real_dy(h.ex2_approx_abs) <= two(-125)
            &&& 0real <= real_dy(h.rcp_approx_rel) <= 1real / 4194304real
            &&& 0real <= real_dy(h.rcp_approx_abs) <= two(-125)
            &&& real_dy(h.f32_mul_rel) == 1real / 16777216real
            &&& real_dy(h.f32_subnormal_abs) == two(-149)
            &&& real_dy(h.bf16_cast_rel) == 1real / 256real
            &&& real_dy(h.bf16_cast_abs) == two(-134)
            &&& Storage::F32.finite(0) && Storage::F32.decode(0) == 0real
            &&& Storage::F32.finite(0x3f80_0000) && Storage::F32.decode(0x3f80_0000) == 1real
            &&& Storage::F32.finite(0x0080_0000) && Storage::F32.decode(0x0080_0000) == two(-126)
            &&& Storage::F32.finite(shift_drift::log2_e_word())
            &&& Storage::F32.decode(shift_drift::log2_e_word()) == 12102203real / 8388608real
            &&& Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real
            &&& Storage::Bf16.finite(0x3f80) && Storage::Bf16.decode(0x3f80) == 1real
            &&& Storage::Bf16.finite(0x3f81) && Storage::Bf16.decode(0x3f81) == 129real / 128real
        }),
{
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    let h = spec_hw_profile(arch);
    lemma_dy_scale(h.mma_bf16_step_rel);
    lemma_dy_scale(h.mma_bf16_step_abs);
    lemma_dy_scale(h.ex2_approx_rel);
    lemma_dy_scale(h.ex2_approx_abs);
    lemma_dy_scale(h.rcp_approx_rel);
    lemma_dy_scale(h.rcp_approx_abs);
    lemma_dy_scale(h.f32_mul_rel);
    lemma_dy_scale(h.f32_subnormal_abs);
    lemma_dy_scale(h.bf16_cast_rel);
    lemma_dy_scale(h.bf16_cast_abs);
    lemma_dy_scale(h.f32_max_finite);
    lemma_scale(103);
    lemma_scale(104);
    lemma_scale(128);
    lemma_scale(-8);
    lemma_scale(-24);
    lemma_scale(-48);
    lemma_scale(-117);
    lemma_scale(-118);
    lemma_scale(-123);
    lemma_scale(-125);
    lemma_scale(-126);
    lemma_scale(-134);
    lemma_scale(-146);
    lemma_scale(-149);
    lemma_scale(-174);
    lemma_scale(-221);
    lemma2_to64();
    lemma_pow2_adds(25, 103);
    lemma_pow2_adds(24, 24);
    lemma_pow2_adds(48, 48);
    lemma_pow2_adds(96, 21);
    lemma_pow2_adds(96, 22);
    lemma_pow2_adds(96, 125);
    lemma_pow2_adds(2, 123);
    lemma_pow2_adds(3, 146);
    lemma_pow2_adds(28, 146);
    lemma_pow2_pos(103);
    lemma_pow2_pos(104);
    lemma_pow2_pos(117);
    lemma_pow2_pos(118);
    lemma_pow2_pos(123);
    lemma_pow2_pos(125);
    lemma_pow2_pos(126);
    lemma_pow2_pos(134);
    lemma_pow2_pos(146);
    lemma_pow2_pos(149);
    lemma_pow2_pos(174);
    lemma_pow2_pos(221);
    lemma_pow2_strictly_increases(20, 103);
    lemma_pow2_strictly_increases(20, 104);
    lemma_pow2_strictly_increases(50, 125);
    lemma_pow2_strictly_increases(50, 126);
    lemma_pow2_strictly_increases(50, 134);
    lemma_pow2_strictly_increases(50, 149);
    assert(pow2(8) == 256 && pow2(20) == 1048576 && pow2(21) == 2097152 && pow2(22) == 4194304
        && pow2(24) == 16_777_216 && pow2(25) == 33_554_432 && pow2(28) == 268_435_456 && pow2(50)
        == 1_125_899_906_842_624) by (compute);
    assert(pow2(48) == 16_777_216 * 16_777_216 && pow2(96) == pow2(48) * pow2(48));
    assert(two(128) == (pow2(25) as real) * (pow2(103) as real)) by (nonlinear_arith)
        requires
            two(128) == pow2(128) as real,
            pow2(128) == pow2(25) * pow2(103),
    ;
    assert(150000real < two(128) - two(103) && 150000real < real_dy(h.f32_max_finite))
        by (nonlinear_arith)
        requires
            two(128) == (pow2(25) as real) * (pow2(103) as real),
            two(103) == pow2(103) as real,
            real_dy(h.f32_max_finite) == 16777215real * (pow2(104) as real),
            pow2(25) == 33_554_432 && pow2(103) > 1048576 && pow2(104) > 1048576,
    ;
    assert(two(-146) == 8real * two(-149) && two(-123) == 4real * two(-125)) by (nonlinear_arith)
        requires
            pow2(125) == 4 * pow2(123) && pow2(149) == 8 * pow2(146),
            two(-123) == 1real / (pow2(123) as real) && two(-125) == 1real / (pow2(125) as real),
            two(-146) == 1real / (pow2(146) as real) && two(-149) == 1real / (pow2(149) as real),
            pow2(123) > 0 && pow2(146) > 0,
    ;
    assert(0real < two(-149) < 1real / 1000000000000000real && 0real < two(-134) < 1real
        / 1000000000000000real && 0real < two(-125) < 1real / 1000000000000000real && 0real < two(
        -126,
    ) < 1real / 1000000000000000real) by (nonlinear_arith)
        requires
            pow2(50) == 1_125_899_906_842_624,
            pow2(125) > pow2(50) && pow2(126) > pow2(50) && pow2(134) > pow2(50) && pow2(149)
                > pow2(50),
            two(-125) == 1real / (pow2(125) as real) && two(-126) == 1real / (pow2(126) as real),
            two(-134) == 1real / (pow2(134) as real) && two(-149) == 1real / (pow2(149) as real),
    ;
    assert(0real <= real_dy(h.mma_bf16_step_rel) <= 11real / 16777216real) by (nonlinear_arith)
        requires
            real_dy(h.mma_bf16_step_rel) == 176160785real * (1real / (pow2(48) as real)),
            pow2(48) == 16_777_216 * 16_777_216,
    ;
    assert(0real <= real_dy(h.mma_bf16_step_abs) <= two(-146)) by (nonlinear_arith)
        requires
            real_dy(h.mma_bf16_step_abs) == 176160785real * (1real / (pow2(174) as real)),
            two(-146) == 1real / (pow2(146) as real),
            pow2(174) == 268_435_456 * pow2(146) && pow2(146) > 0,
    ;
    assert(pow2(96) > 60_000_000_000_000_000_000_000_000_000nat) by (nonlinear_arith)
        requires
            pow2(48) == 16_777_216 * 16_777_216 && pow2(96) == pow2(48) * pow2(48),
    ;
    assert(0real <= real_dy(h.ex2_approx_rel) <= 1real / 2097152real) by (nonlinear_arith)
        requires
            real_dy(h.ex2_approx_rel) == 49517613377334232920516198561real * (1real / (pow2(
                117,
            ) as real)),
            pow2(117) == pow2(96) * 2097152 && pow2(96) > 60_000_000_000_000_000_000_000_000_000nat,
    ;
    assert(0real <= real_dy(h.ex2_approx_abs) <= two(-125)) by (nonlinear_arith)
        requires
            real_dy(h.ex2_approx_abs) == 39614093063051190721323204769real * (1real / (pow2(
                221,
            ) as real)),
            two(-125) == 1real / (pow2(125) as real),
            pow2(221) == pow2(96) * pow2(125) && pow2(125) > 0 && pow2(96)
                > 60_000_000_000_000_000_000_000_000_000nat,
    ;
    assert(0real <= real_dy(h.rcp_approx_rel) <= 1real / 4194304real) by (nonlinear_arith)
        requires
            real_dy(h.rcp_approx_rel) == 59421128969248821924656578573real * (1real / (pow2(
                118,
            ) as real)),
            pow2(118) == pow2(96) * 4194304 && pow2(96) > 60_000_000_000_000_000_000_000_000_000nat,
    ;
    assert(0real <= real_dy(h.rcp_approx_abs) <= two(-125)) by (nonlinear_arith)
        requires
            real_dy(h.rcp_approx_abs) == 39614088340682737526270590989real * (1real / (pow2(
                221,
            ) as real)),
            two(-125) == 1real / (pow2(125) as real),
            pow2(221) == pow2(96) * pow2(125) && pow2(125) > 0 && pow2(96)
                > 60_000_000_000_000_000_000_000_000_000nat,
    ;
    reveal(vstd::arithmetic::power::pow);
    assert(two(-8) == 1real / 256real && two(-24) == 1real / 16777216real) by (compute);
    assert(real_dy(h.f32_mul_rel) == 1real / 16777216real && real_dy(h.f32_subnormal_abs) == two(
        -149,
    ) && real_dy(h.bf16_cast_rel) == 1real / 256real && real_dy(h.bf16_cast_abs) == two(-134))
        by (nonlinear_arith)
        requires
            real_dy(h.f32_mul_rel) == 1real * two(-24) && two(-24) == 1real / 16777216real,
            real_dy(h.f32_subnormal_abs) == 1real * two(-149),
            real_dy(h.bf16_cast_rel) == 1real * two(-8) && two(-8) == 1real / 256real,
            real_dy(h.bf16_cast_abs) == 1real * two(-134),
    ;
    assert({
        let f = Storage::F32;
        let b = Storage::Bf16;
        &&& f.finite(0) && f.decode(0) == 0real
        &&& f.finite(0x3f80_0000) && f.decode(0x3f80_0000) == 1real
        &&& f.finite(0x0080_0000) && f.decode(0x0080_0000) == two(-126)
        &&& f.finite(0x3fb8_aa3b) && f.decode(0x3fb8_aa3b) == 12102203real / 8388608real
        &&& b.finite(0) && b.decode(0) == 0real
        &&& b.finite(0x3f80) && b.decode(0x3f80) == 1real
        &&& b.finite(0x3f81) && b.decode(0x3f81) == 129real / 128real
    }) by (compute);
}

proof fn lemma_dot_decoded_prefix_bounds(dot: Bf16Dot, n: nat)
    requires
        n <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        forall|j: int|
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < n as int ==> {
                let av = Storage::Bf16.decode(dot.a[j] as int);
                let bv = Storage::Bf16.decode(dot.b[j] as int);
                &&& Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
                &&& Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
            },
    ensures
        ({
            let s = sum(
                n,
                |k: int|
                    exact(Storage::Bf16.decode(dot.a[k] as int)).times(
                        exact(Storage::Bf16.decode(dot.b[k] as int)),
                    ),
            );
            &&& s.valid
            &&& s.x == sum_bf16_prod_prefix(dot.a, dot.b, n)
            &&& s.mag <= sum_bf16_prefix(dot.a, n)
        }),
        dot.decoded(n).valid,
        dot.decoded(n).x == Storage::F32.decode(dot.c as int) + sum_bf16_prod_prefix(
            dot.a,
            dot.b,
            n,
        ),
        dot.decoded(n).mag <= abs(Storage::F32.decode(dot.c as int)) + sum_bf16_prefix(dot.a, n),
        0real <= sum_bf16_prefix(dot.a, n) <= (n as real) * (129real / 128real),
        abs(sum_bf16_prod_prefix(dot.a, dot.b, n)) <= sum_bf16_prefix(dot.a, n),
        n > 0 ==> bf16_range(dot.a, n) is Some && bf16_range(dot.b, n) is Some && abs(
            real_dy(bf16_range(dot.a, n)->Some_0.lo),
        ) <= 2real && abs(real_dy(bf16_range(dot.a, n)->Some_0.hi)) <= 2real && abs(
            real_dy(bf16_range(dot.b, n)->Some_0.lo),
        ) <= 1real && abs(real_dy(bf16_range(dot.b, n)->Some_0.hi)) <= 1real,
    decreases n,
{
    reveal(sum_bf16_prefix);
    reveal(sum_bf16_prod_prefix);
    if n > 0 {
        let nm1 = (n - 1) as nat;
        assert forall|j: int|
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < nm1 as int implies {
            let av = Storage::Bf16.decode(dot.a[j] as int);
            let bv = Storage::Bf16.decode(dot.b[j] as int);
            &&& Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
            &&& Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
        } by {
            assert(0 <= j < n as int);
        }
        lemma_dot_decoded_prefix_bounds(dot, nm1);
        let j = nm1 as int;
        let av = Storage::Bf16.decode(dot.a[j] as int);
        let bv = Storage::Bf16.decode(dot.b[j] as int);
        assert(abs(av * bv) <= av && abs(av) * abs(bv) <= av) by (nonlinear_arith)
            requires
                0real <= av <= 129real / 128real,
                -1real <= bv <= 1real,
        ;
        hw_ten::lemma_mma_decode(Storage::Bf16, dot.a[j] as int);
        hw_ten::lemma_mma_decode(Storage::Bf16, dot.b[j] as int);
    }
}

/// Stage-2 16-element `Bf16Dot(P_bf16, V_bf16)` headroom and tight error bound.
pub proof fn lemma_tc_bf16_dot_step_err(arch: TargetArch, dot: Bf16Dot, out_w: u32)
    requires
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        abs(Storage::F32.decode(dot.c as int)) <= 20000real,
        forall|j: int|
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < 16 ==> {
                let av = Storage::Bf16.decode(dot.a[j] as int);
                let bv = Storage::Bf16.decode(dot.b[j] as int);
                &&& Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
                &&& Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
            },
        dot.permits(arch, out_w),
    ensures
        dot.has_headroom(arch),
        Storage::F32.finite(out_w as int),
        ({
            let cv = Storage::F32.decode(dot.c as int);
            let sum_pb = sum_bf16_prefix(dot.a, 16);
            let sum_prod = sum_bf16_prod_prefix(dot.a, dot.b, 16);
            &&& 0real <= sum_pb <= 16real * (129real / 128real)
            &&& abs(sum_prod) <= sum_pb
            &&& abs(Storage::F32.decode(out_w as int) - (cv + sum_prod)) <= (11real / 16777216real)
                * (abs(cv) + sum_pb) + 3real / 16777216real
        }),
{
    lemma_tc_hw_bounds(arch);
    lemma_dot_decoded_prefix_bounds(dot, 16);
    hw_feas::lemma_dot_error(dot, arch, out_w);
    let p = spec_hw_profile(arch);
    let ra = bf16_range(dot.a, 16)->Some_0;
    let rb = bf16_range(dot.b, 16)->Some_0;
    let anchor = spec_bf16_subnormal_anchor_bound(p, ra, rb);
    assert(rat_real(anchor) <= 2real * two(-24) + 2real * real_dy(p.mma_bf16_step_rel) * two(-126))
        by {
        let ma = spec_range_abs_max(ra);
        let mb = spec_range_abs_max(rb);
        lemma_dy_to_rat_def(ra.lo);
        lemma_dy_to_rat_def(ra.hi);
        lemma_dy_to_rat_def(rb.lo);
        lemma_dy_to_rat_def(rb.hi);
        lemma_rat_abs(dy_to_rat(ra.lo));
        lemma_rat_abs(dy_to_rat(ra.hi));
        lemma_rat_abs(dy_to_rat(rb.lo));
        lemma_rat_abs(dy_to_rat(rb.hi));
        lemma_rat_compare(rat_abs(dy_to_rat(ra.lo)), rat_abs(dy_to_rat(ra.hi)));
        lemma_rat_compare(rat_abs(dy_to_rat(rb.lo)), rat_abs(dy_to_rat(rb.hi)));
        if rat_lt(rat_zero(), ma) && rat_lt(rat_zero(), mb) && (spec_range_may_subnormal(p, ra)
            || spec_range_may_subnormal(p, rb)) {
            let norm = dy_int_to_rat(1, p.bf16_subnormal_exp as int);
            let ulp = dy_int_to_rat(1, -24);
            lemma_dy_int_to_rat_def(1, p.bf16_subnormal_exp as int);
            lemma_dy_int_to_rat_def(1, -24);
            let high = rat_max(rat_max(ma, mb), norm);
            lemma_rat_compare(ma, mb);
            lemma_rat_compare(rat_max(ma, mb), norm);
            let rel = dy_to_rat(p.mma_bf16_step_rel);
            lemma_dy_to_rat_def(p.mma_bf16_step_rel);
            lemma_rat_mul(norm, high);
            lemma_rat_mul(rel, rat_mul(norm, high));
            lemma_rat_mul(ma, mb);
            lemma_rat_mul(ulp, rat_mul(ma, mb));
            lemma_rat_compare(rat_mul(rel, rat_mul(norm, high)), rat_mul(ulp, rat_mul(ma, mb)));
            assert(rat_real(anchor) <= 2real * two(-24) + 2real * real_dy(p.mma_bf16_step_rel)
                * two(-126)) by (nonlinear_arith)
                requires
                    0real <= rat_real(ma) <= 2real && 0real <= rat_real(mb) <= 1real,
                    0real <= rat_real(high) <= 2real,
                    rat_real(norm) == two(-126) && rat_real(ulp) == two(-24),
                    0real <= rat_real(rel) && rat_real(rel) == real_dy(p.mma_bf16_step_rel),
                    rat_real(anchor) <= rat_real(rel) * (rat_real(norm) * rat_real(high))
                        || rat_real(anchor) <= rat_real(ulp) * (rat_real(ma) * rat_real(mb)),
                    0real < two(-24) && 0real < two(-126),
            ;
        } else {
            assert(anchor == rat_zero());
            assert(rat_real(anchor) == 0real) by (nonlinear_arith)
                requires
                    anchor == rat_zero(),
            ;
            assert(0real <= 2real * two(-24) + 2real * real_dy(p.mma_bf16_step_rel) * two(-126))
                by (nonlinear_arith)
                requires
                    0real < two(-24) && 0real < two(-126),
                    0real <= real_dy(p.mma_bf16_step_rel),
            ;
        }
    }
    let cv = Storage::F32.decode(dot.c as int);
    let sum_pb = sum_bf16_prefix(dot.a, 16);
    let tiny = 1real / 1000000000000000real;
    assert(rat_real(anchor) <= 2real / 16777216real + 2real * tiny) by (nonlinear_arith)
        requires
            0real <= real_dy(p.mma_bf16_step_rel) <= 11real / 16777216real,
            rat_real(anchor) <= 2real * two(-24) + 2real * real_dy(p.mma_bf16_step_rel) * two(-126),
            two(-24) == 1real / 16777216real,
            0real < two(-126) < tiny && tiny == 1real / 1000000000000000real,
    ;
    assert(real_dy(p.mma_bf16_step_rel) * dot.decoded(16).mag <= (11real / 16777216real) * (abs(cv)
        + sum_pb)) by (nonlinear_arith)
        requires
            0real <= dot.decoded(16).mag <= abs(cv) + sum_pb,
            0real <= real_dy(p.mma_bf16_step_rel) <= 11real / 16777216real,
    ;
    assert(rat_real(dot.radius(arch)) <= (11real / 16777216real) * (abs(cv) + sum_pb) + 3real
        / 16777216real);
}

/// Decomposes `tc_online_budget_dy` and proves `<= 1 / 16 = 0.0625` across all
/// `0 < s_max <= 4096`, `t_max <= 128`, `d_head in {64, 128}`, `out_dtype in {F32, Bf16}`.
pub proof fn lemma_tc_budget_le_one_sixteenth(
    s_max: u32,
    t_max: u32,
    d_head: u32,
    out_dtype: Storage,
)
    requires
        0 < s_max <= 4096,
        t_max <= 128,
        d_head == 64 || d_head == 128,
        out_dtype is Bf16 || out_dtype is F32,
    ensures
        out_dtype is F32 ==> tc_f32_budget_real(s_max, t_max) == real_dy(
            tc_online_budget_dy(s_max, t_max, d_head, out_dtype),
        ),
        out_dtype is Bf16 ==> tc_f32_budget_real(s_max, t_max) + 1real / 128real + 1real
            / 1048576real == real_dy(tc_online_budget_dy(s_max, t_max, d_head, out_dtype)),
        tc_f32_budget_real(s_max, t_max) < 1real / 16real,
        real_dy(tc_online_budget_dy(s_max, t_max, d_head, out_dtype)) <= 1real / 16real,
{
    let b = tc_online_budget_dy(s_max, t_max, d_head, out_dtype);
    lemma_dy_scale(b);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-20) == 1real / 1048576real) by (compute);
}

} // verus!
