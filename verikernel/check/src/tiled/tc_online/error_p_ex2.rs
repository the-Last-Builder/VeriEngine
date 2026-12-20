//! Generalized F32 `ex2_approx_ftz` shifted-weight bound (`d_head in {64, 128}`),
//! normal-positive word classifier, and BF16 epilogue narrowing helper.
use super::error_p_cut::*;
use super::error_p_hw::*;
use super::types::*;
use crate::model_proofs::hardware_envelope::drift;
use crate::model_proofs::hardware_envelope::weight_precision::*;
use crate::model_proofs::hardware_packed as hw_pk_proofs;
use crate::model_proofs::hardware_rounding::binary as hw_bin;
use verikernel_model::hardware::scalar::envelope::shift::drift as shift_drift;
use verikernel_model::hardware::scalar::envelope::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verimath_check::model_proofs::analysis::variation::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Generalized F32 `ex2_approx_ftz((score - m) * log2_e)` bound for `d_head in {64, 128}`.
pub proof fn lemma_tc_weight_f32_from_ex2(
    arch: TargetArch,
    d_head: u32,
    m_word: int,
    dot: real,
    score_word: int,
) -> (out: (int, int))
    requires
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
        tc_scaled_score(d_head, dot, score_word),
        Storage::F32.decode(score_word) <= Storage::F32.decode(m_word),
    ensures
        ({
            let (d, a) = out;
            let t = Storage::F32;
            let e = scaled_score_ideal(d_head, dot).sub(Cut::point(t.decode(m_word))).exp();
            &&& t.finite(d) && t.finite(a)
            &&& sub_rn_f32(arch, score_word, m_word) == ScalarResult::Finite(set![d])
            &&& mul_rn_f32(arch, d, shift_drift::log2_e_word()) == ScalarResult::Finite(set![a])
            &&& exists|w: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(w)
            &&& e.wf() && e.above(0real)
            &&& forall|w: int| #[trigger]
                ex2_approx_ftz_f32(arch, a).allows(w) ==> {
                    let wv = t.decode(w);
                    &&& t.finite(w) && 0 <= w < t.sign_bit()
                    &&& 0real <= wv <= 129real / 128real
                    &&& (t.decode(score_word) == t.decode(m_word) ==> w == 0x3f80_0000 && wv
                        == 1real)
                    &&& Cut::point(wv).sub(e).abs().le(
                        Cut::point((3real / 1024real) * wv + 1real / 4194304real),
                    )
                }
        }),
{
    let t = Storage::F32;
    let sc = shift_drift::log2_e_word();
    lemma_tc_hw_bounds(arch);
    let mv = t.decode(m_word);
    let sv = t.decode(score_word);
    let exact = sv - mv;
    let d = hw_bin::lemma_sub_singleton(arch, score_word, m_word);
    lemma_zero(false);
    lemma_layout(d);
    assert(abs(t.decode(d) - exact) <= abs(t.decode(0) - exact));
    drift::rounded(
        d,
        rat_sub(binary_value(t, score_word), binary_value(t, m_word)),
        score_word >= t.sign_bit() && m_word < t.sign_bit(),
    );
    let a = hw_bin::lemma_mul_singleton(arch, d, sc);
    lemma_layout(a);
    let prod = t.decode(d) * t.decode(sc);
    assert(abs(t.decode(a) - prod) <= abs(t.decode(0) - prod));
    assert(-64real <= prod <= 0real) by (nonlinear_arith)
        requires
            prod == t.decode(d) * t.decode(sc) && -33real <= t.decode(d) <= 0real,
            t.decode(sc) == 12102203real / 8388608real,
    ;
    drift::rounded(
        a,
        rat_mul(binary_value(t, d), binary_value(t, sc)),
        (d >= t.sign_bit()) != (sc >= t.sign_bit()),
    );
    drift::flush_error(a);
    let fl = flushed(a);
    let f = rat_real(fl);
    assert(fl.num <= 0) by {
        lemma_layout(a);
        if a % t.sign_bit() >= 0x0080_0000 {
            lemma_binary_value(t, a);
            assert(fl.num <= 0) by (nonlinear_arith)
                requires
                    (fl.num as real) / (fl.den as real) <= 0real && fl.den > 0,
            ;
        }
    }
    if exact == 0real {
        lemma_significand(sc);
        assert(prod == 0real && (a == 0 || a == t.sign_bit()) && fl == rat_zero());
    }
    crate::model_proofs::hardware_ex2::existence::lemma_nonpositive(arch, a);
    drift::composed_error(exact, t.decode(d), t.decode(a), f);
    drift::change_base(f, exact);
    crate::model_proofs::hardware_ex2::ex2::lemma_ideal(fl);
    let m_cut = Cut::point(mv);
    let s_ideal = scaled_score_ideal(d_head, dot);
    let x_exact = s_ideal.sub(m_cut);
    let z = Cut::point(f).mul(Cut::point(2real).log());
    lemma_point(mv);
    lemma_point(sv);
    lemma_point(exact);
    lemma_point(-exact);
    lemma_point(1real / 4096real);
    lemma_point(1real / 2048real);
    addition::lemma_sub(s_ideal, m_cut);
    addition::lemma_sub(s_ideal, Cut::point(sv));
    addition::lemma_sub(x_exact, Cut::point(exact));
    addition::lemma_add_points(mv, 0real);
    addition::lemma_add_points(sv, 0real);
    addition::lemma_add_points(exact, 0real);
    addition::lemma_neg(Cut::point(sv));
    addition::lemma_neg(m_cut);
    addition::lemma_neg(Cut::point(exact));
    addition::lemma_add_assoc(s_ideal, m_cut.neg(), Cut::point(exact).neg());
    addition::lemma_add_points(-mv, -exact);
    assert(x_exact.sub(Cut::point(exact)) == s_ideal.sub(Cut::point(sv)));
    limits::lemma_endpoints(s_ideal, sv - 1real / 4096real);
    limits::lemma_endpoints(s_ideal, sv + 1real / 4096real);
    lemma_point(sv - 1real / 4096real);
    lemma_point(sv + 1real / 4096real);
    lemma_point(-1real / 4096real);
    addition::lemma_add_points(-1real / 4096real, sv);
    addition::lemma_add_points(1real / 4096real, sv);
    addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        s_ideal.sub(Cut::point(sv)),
        Cut::point(sv),
    );
    addition::lemma_add_order(
        s_ideal.sub(Cut::point(sv)),
        Cut::point(1real / 4096real),
        Cut::point(sv),
    );
    addition::lemma_neg(s_ideal.sub(Cut::point(sv)));
    addition::lemma_neg_order(s_ideal.sub(Cut::point(sv)), 1real / 4096real);
    limits::lemma_endpoints(s_ideal.sub(Cut::point(sv)), -1real / 4096real);
    limits::lemma_endpoints(s_ideal.sub(Cut::point(sv)).neg(), 1real / 4096real);
    limits::lemma_endpoints(z, exact - 1real / 4096real);
    limits::lemma_endpoints(z, exact + 1real / 4096real);
    lemma_point(exact - 1real / 4096real);
    lemma_point(exact + 1real / 4096real);
    addition::lemma_sub(z, Cut::point(exact));
    addition::lemma_add_points(-1real / 4096real, exact);
    addition::lemma_add_points(1real / 4096real, exact);
    addition::lemma_add_order(
        Cut::point(-1real / 4096real),
        z.sub(Cut::point(exact)),
        Cut::point(exact),
    );
    addition::lemma_add_order(
        z.sub(Cut::point(exact)),
        Cut::point(1real / 4096real),
        Cut::point(exact),
    );
    addition::lemma_neg(z.sub(Cut::point(exact)));
    addition::lemma_neg_order(z.sub(Cut::point(exact)), 1real / 4096real);
    limits::lemma_endpoints(z.sub(Cut::point(exact)), -1real / 4096real);
    limits::lemma_endpoints(z.sub(Cut::point(exact)).neg(), 1real / 4096real);
    lemma_tc_cut_abs_sym(x_exact, Cut::point(exact));
    lemma_tc_cut_triangle(
        z,
        Cut::point(exact),
        x_exact,
        Cut::point(1real / 4096real),
        Cut::point(1real / 4096real),
    );
    addition::lemma_add_points(1real / 4096real, 1real / 4096real);
    lemma_exp_variation(z, x_exact);
    assert forall|w: int| #[trigger] ex2_approx_ftz_f32(arch, a).allows(w) implies {
        let wv = t.decode(w);
        &&& t.finite(w) && 0 <= w < t.sign_bit()
        &&& 0real <= wv <= 129real / 128real
        &&& (t.decode(score_word) == t.decode(m_word) ==> w == 0x3f80_0000 && wv == 1real)
        &&& Cut::point(wv).sub(x_exact.exp()).abs().le(
            Cut::point((3real / 1024real) * wv + 1real / 4194304real),
        )
    } by {
        lemma_precision(arch, a, w);
        vstd::set_lib::lemma_int_range(0x0080_0000, 0x7f80_0000);
        lemma_layout(w);
        let wv = t.decode(w);
        let p_err = wv / 1024real + 1real / 8388608real;
        let ze = z.exp();
        lemma_point(0real);
        lemma_point(wv);
        lemma_point(p_err);
        lemma_point(wv + p_err);
        lemma_point(1real / 1024real);
        addition::lemma_sub(ze, Cut::point(wv));
        ring::quotient::lemma_abs(ze.sub(Cut::point(wv)));
        lemma_order(ze.sub(Cut::point(wv)), Cut::point(0real));
        addition::lemma_add_order(ze.sub(Cut::point(wv)), Cut::point(p_err), Cut::point(wv));
        addition::lemma_add_points(p_err, wv);
        limits::lemma_point_order(0real, 1real / 1024real);
        ring::lemma_mul_order(ze, Cut::point(wv + p_err), Cut::point(1real / 1024real));
        ring::lemma_mul_points(wv + p_err, 1real / 1024real);
        lemma_tc_cut_abs_sym(ze, Cut::point(wv));
        lemma_point((wv + p_err) * (1real / 1024real));
        lemma_tc_cut_triangle(
            Cut::point(wv),
            ze,
            x_exact.exp(),
            Cut::point(p_err),
            Cut::point((wv + p_err) * (1real / 1024real)),
        );
        addition::lemma_add_points(p_err, (wv + p_err) * (1real / 1024real));
        let total = (3real / 1024real) * wv + 1real / 4194304real;
        lemma_point(total);
        limits::lemma_point_order(p_err + (wv + p_err) * (1real / 1024real), total);
    }
    (d, a)
}

/// Positive normal F32 word classifier (`decode >= 1 ==> 0x0080_0000 <= w <= 0x7f7f_ffff`).
pub proof fn lemma_tc_normal_positive_word(w: int)
    requires
        Storage::F32.finite(w) && Storage::F32.decode(w) >= 1real,
    ensures
        0x0080_0000 <= w <= 0x7f7f_ffff,
{
    lemma_layout(w);
    lemma_significand(w);
    lemma_tc_hw_bounds(TargetArch::Sm90a);
    if w < 0x0080_0000 {
        lemma_f32_magnitude_order(w, 0x0080_0000);
        assert(false);
    }
}

/// BF16 output narrowing step for `lemma_tc_online_epilogue`.
pub proof fn lemma_tc_bf16_narrow_epilogue(
    arch: TargetArch,
    s_max: u32,
    t_max: u32,
    d_head: u32,
    y: Cut,
    q: int,
)
    requires
        0 < s_max <= 4096 && t_max <= 128 && (d_head == 64 || d_head == 128),
        y.wf() && y.abs().le(Cut::point(1real)),
        Storage::F32.finite(q),
        Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
            Cut::point(tc_f32_budget_real(s_max, t_max)),
        ),
    ensures
        hw_packed::castable(q),
        exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b),
        forall|b: int| #[trigger]
            cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                &&& Storage::Bf16.finite(b) && 0 <= b < 65536
                &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                    Cut::point(real_dy(tc_online_budget_dy(s_max, t_max, d_head, Storage::Bf16))),
                )
            },
{
    let t = Storage::F32;
    let qv = t.decode(q);
    let f32_tol = tc_f32_budget_real(s_max, t_max);
    lemma_tc_hw_bounds(arch);
    lemma_tc_budget_le_one_sixteenth(s_max, t_max, d_head, Storage::Bf16);
    lemma_point(qv);
    lemma_point(f32_tol);
    lemma_point(1real);
    lemma_point(0real);
    addition::lemma_add_points(0real, 0real);
    addition::lemma_neg(Cut::point(0real));
    addition::lemma_add_zero(y);
    addition::lemma_sub(y, Cut::point(0real));
    lemma_tc_cut_triangle(
        Cut::point(qv),
        y,
        Cut::point(0real),
        Cut::point(f32_tol),
        Cut::point(1real),
    );
    addition::lemma_add_points(f32_tol, 1real);
    ring::quotient::lemma_abs_point(qv);
    addition::lemma_add_points(qv, -0real);
    limits::lemma_point_order(abs(qv), f32_tol + 1real);
    assert(Storage::Bf16.castable(qv)) by {
        lemma2_to64();
        lemma_scale(119);
        lemma_scale(128);
        lemma_pow2_adds(9, 119);
        lemma_pow2_strictly_increases(10, 119);
        assert(two(128) == (pow2(9) as real) * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == pow2(128) as real && pow2(128) == pow2(9) * pow2(119),
        ;
        assert(two(128) - two(119) == 511real * (pow2(119) as real)) by (nonlinear_arith)
            requires
                two(128) == (pow2(9) as real) * (pow2(119) as real),
                two(119) == pow2(119) as real && pow2(9) == 512,
        ;
    }
    let pair = hw_pk_proofs::lemma_packed_exists(arch, q, q);
    assert(cvt_rn_bf16_f32(arch, q).allows(pair % 65536));
    vstd::set_lib::lemma_int_range(0, 65536);
    assert forall|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b) implies {
        &&& Storage::Bf16.finite(b) && 0 <= b < 65536
        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
            Cut::point(real_dy(tc_online_budget_dy(s_max, t_max, d_head, Storage::Bf16))),
        )
    } by {
        assert(hw_packed::rounded(arch, q, b));
        let bv = Storage::Bf16.decode(b);
        let h = spec_hw_profile(arch);
        let x_rat = binary_value(t, q);
        let y_rat = binary_value(Storage::Bf16, b);
        lemma_binary_value(t, q);
        lemma_binary_value(Storage::Bf16, b);
        lemma_dy_to_rat_def(h.bf16_cast_rel);
        lemma_dy_to_rat_def(h.bf16_cast_abs);
        lemma_rat_sub(y_rat, x_rat);
        lemma_rat_abs(rat_sub(y_rat, x_rat));
        lemma_rat_abs(x_rat);
        lemma_rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat));
        lemma_rat_add(
            rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
            dy_to_rat(h.bf16_cast_abs),
        );
        lemma_rat_compare(
            rat_abs(rat_sub(y_rat, x_rat)),
            rat_add(
                rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x_rat)),
                dy_to_rat(h.bf16_cast_abs),
            ),
        );
        let c_tol = 1real / 128real + 1real / 1048576real;
        assert(abs(bv - qv) <= c_tol) by (nonlinear_arith)
            requires
                abs(bv - qv) <= real_dy(h.bf16_cast_rel) * abs(qv) + real_dy(h.bf16_cast_abs),
                real_dy(h.bf16_cast_rel) == 1real / 256real,
                real_dy(h.bf16_cast_abs) == two(-134),
                0real < two(-134) < 1real / 1000000000000000real,
                abs(qv) <= 2real && c_tol == 1real / 128real + 1real / 1048576real,
        ;
        lemma_point(bv);
        lemma_point(c_tol);
        addition::lemma_add_points(bv, -qv);
        ring::quotient::lemma_abs_point(bv - qv);
        limits::lemma_point_order(abs(bv - qv), c_tol);
        lemma_tc_cut_triangle(
            Cut::point(bv),
            Cut::point(qv),
            y,
            Cut::point(c_tol),
            Cut::point(f32_tol),
        );
        addition::lemma_add_points(c_tol, f32_tol);
    }
}

} // verus!
