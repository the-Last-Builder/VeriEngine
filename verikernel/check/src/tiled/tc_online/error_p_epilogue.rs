//! Normalization epilogue proof (`lemma_tc_online_epilogue`) for two-stage
//! tensor-core rowwise rescaling (F32 and BF16 output storage).
use super::error_p_cut::*;
use super::error_p_ex2::*;
use super::error_p_hw::*;
use super::types::*;
use crate::model_proofs::hardware_envelope::normalization::*;
use verikernel_model::hardware::scalar::envelope::normalization::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::*;
use vstd::prelude::*;

verus! {

/// Epilogue proof for `rcp_approx_ftz_f32(mass) * num` (-> F32 or BF16), meeting
/// `tc_online_budget_dy(s_max, rv.base.t_max, rv.d_head, out_dtype)` (`<= 1/16`)
/// and exact ideal `Cut` equality `exact0.numerator.div(exact0.mass)`.
pub proof fn lemma_tc_online_epilogue(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    s_max: u32,
    out_dtype: Storage,
    abs_tol: CoreDy,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, st),
        st.k_done == rv.base.seq_len,
        st.mass_ge_one,
        rv.base.seq_len <= s_max as int <= 4096,
        out_dtype is Bf16 || out_dtype is F32,
        real_dy(tc_online_budget_dy(s_max, rv.base.t_max, rv.d_head, out_dtype)) <= real_dy(
            abs_tol,
        ),
    ensures
        exists|r: int| #[trigger] rcp_approx_ftz_f32(rv.base.arch, st.mass_word).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(rv.base.arch, st.mass_word).allows(r) ==> {
                &&& exists|q: int| #[trigger] mul_rn_f32(rv.base.arch, st.num_word, r).allows(q)
                &&& forall|q: int| #[trigger]
                    mul_rn_f32(rv.base.arch, st.num_word, r).allows(q) ==> {
                        let xs = rv.samples();
                        let exact0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
                        let y = exact0.numerator.div(exact0.mass);
                        &&& Storage::F32.finite(q)
                        &&& exact0.normalized() == Some(y) && y.wf()
                        &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
                            Cut::point(tc_f32_budget_real(s_max, rv.base.t_max)),
                        )
                        &&& (out_dtype is F32 ==> Cut::point(Storage::F32.decode(q)).sub(
                            y,
                        ).abs().le(Cut::point(real_dy(abs_tol))))
                        &&& (out_dtype is Bf16 ==> {
                            &&& hw_packed::castable(q)
                            &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(rv.base.arch, q).allows(b)
                            &&& forall|b: int| #[trigger]
                                cvt_rn_bf16_f32(rv.base.arch, q).allows(b) ==> {
                                    &&& Storage::Bf16.finite(b) && 0 <= b < 65536
                                    &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                                        Cut::point(real_dy(abs_tol)),
                                    )
                                }
                        })
                    }
            },
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    let arch = rv.base.arch;
    let f32t = Storage::F32;
    let xs = rv.samples();
    let seq_len = rv.base.seq_len;
    let t_max = rv.base.t_max;
    lemma_tc_hw_bounds(arch);
    lemma_tc_budget_le_one_sixteenth(s_max, t_max, rv.d_head, out_dtype);
    let nv = f32t.decode(st.num_word);
    let mv = f32t.decode(st.mass_word);
    lemma_tc_normal_positive_word(st.mass_word);
    let c = reciprocal_charge(arch, st.num_word, st.mass_word);
    let rad = radius(arch, st.num_word, st.mass_word);
    let p_hw = spec_hw_profile(arch);
    assert(1real <= mv <= 8192real && abs(nv) <= 2real * mv && 0real <= c <= mv / 1048576real && rad
        <= mv / 1024real && abs(nv) + c < mv * (two(128) - two(103))) by (nonlinear_arith)
        requires
            1real <= mv && 0 <= st.t <= t_max as int <= 128 && 0 < seq_len <= 4096,
            mv <= tc_cm_at(st.t, seq_len) * (seq_len as real),
            abs(nv) <= tc_cn_at(st.t, seq_len) * mv + ((st.t + seq_len) as real) / 4194304real,
            tc_cm_at(st.t, seq_len) == 3real / 2real + (st.t as real) / 1024real + (seq_len as real)
                / 1048576real,
            tc_cn_at(st.t, seq_len) == 33real / 32real + (st.t as real) / 1048576real + (
            seq_len as real) / 524288real,
            0real <= real_dy(p_hw.rcp_approx_rel) <= 1real / 4194304real,
            0real <= real_dy(p_hw.rcp_approx_abs) <= two(-125),
            0real < two(-125) < 1real / 1000000000000000real,
            real_dy(p_hw.f32_mul_rel) == 1real / 16777216real,
            real_dy(p_hw.f32_subnormal_abs) == two(-149),
            0real < two(-149) < 1real / 1000000000000000real,
            c == abs(nv) * (real_dy(p_hw.rcp_approx_rel) + mv * real_dy(p_hw.rcp_approx_abs)),
            rad == c + real_dy(p_hw.f32_mul_rel) * (abs(nv) + c) + mv * real_dy(
                p_hw.f32_subnormal_abs,
            ),
            150000real < two(128) - two(103),
    ;
    let _r0 = lemma_nonempty(arch, st.num_word, st.mass_word);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
            lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        }
    }
    assert(xs.has_active(0, seq_len));
    lemma_point(0real);
    lemma_point(1real);
    lemma_point(f32t.decode(st.m_word));
    let m_cut = Cut::point(f32t.decode(st.m_word));
    lemma_normalized(xs, 0, seq_len, Cut::point(0real));
    lemma_normalized(xs, 0, seq_len, m_cut);
    lemma_fold(xs, 0, seq_len, m_cut);
    assert forall|j: int| 0 <= j < seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        ring::quotient::lemma_abs_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        limits::lemma_point_order(abs(Storage::Bf16.decode(rv.v_halves[j] as int)), 1real);
    }
    weighted_range::lemma_fold_bound(xs, 0, seq_len, Cut::point(0real), Cut::point(1real));
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let exactm = xs.fold(0, seq_len, m_cut);
    let y = exact0.numerator.div(exact0.mass);
    ring::quotient::lemma_div(exactm.numerator, exactm.mass);
    lemma_point(nv);
    lemma_point(mv);
    let cnv = Cut::point(nv);
    let cmv = Cut::point(mv);
    let rk = cnv.sub(exactm.numerator).sub(y.mul(cmv.sub(exactm.mass)));
    let direct = cnv.sub(y.mul(cmv));
    assert(rk == direct) by {
        addition::lemma_neg(exactm.mass);
        addition::lemma_neg(exactm.numerator);
        ring::lemma_mul(y, cmv);
        ring::lemma_mul(y, exactm.mass);
        ring::lemma_mul_neg(y, exactm.mass);
        ring::lemma_distributive(y, cmv, exactm.mass.neg());
        addition::lemma_neg_add(y.mul(cmv), y.mul(exactm.mass).neg());
        addition::lemma_neg(y.mul(cmv));
        addition::lemma_neg(y.mul(exactm.mass).neg());
        addition::lemma_add(y.mul(cmv).neg(), exactm.numerator);
        addition::lemma_add(exactm.numerator.neg(), y.mul(cmv).neg());
        addition::lemma_add(exactm.numerator.neg(), exactm.numerator);
        addition::lemma_sub(exactm.numerator, exactm.numerator);
        addition::lemma_add_assoc(
            cnv,
            exactm.numerator.neg(),
            y.mul(cmv).neg().add(exactm.numerator),
        );
        addition::lemma_add_assoc(exactm.numerator.neg(), y.mul(cmv).neg(), exactm.numerator);
        addition::lemma_add_assoc(exactm.numerator.neg(), exactm.numerator, y.mul(cmv).neg());
        addition::lemma_add(Cut::point(0real), y.mul(cmv).neg());
        addition::lemma_add_zero(y.mul(cmv).neg());
    }
    let f32_tol = tc_f32_budget_real(s_max, t_max);
    assert(tc_err_at(st.t, seq_len, mv) + rad <= f32_tol * mv) by (nonlinear_arith)
        requires
            1real <= mv && 0 <= st.t <= t_max as int <= 128 && 0 < seq_len <= s_max as int <= 4096,
            rad <= mv / 1024real,
            tc_err_at(st.t, seq_len, mv) == (15real / 1024real + (3 * st.t) as real / 16384real + (
            seq_len as real) / 2097152real) * mv + ((st.t + seq_len) as real) / 1048576real,
            f32_tol == (16384real + 193real * (t_max as real) + 2real * (s_max as real))
                / 1048576real,
    ;
    assert forall|r: int| #[trigger] rcp_approx_ftz_f32(arch, st.mass_word).allows(r) implies {
        &&& exists|q: int| #[trigger] mul_rn_f32(arch, st.num_word, r).allows(q)
        &&& forall|q: int| #[trigger]
            mul_rn_f32(arch, st.num_word, r).allows(q) ==> {
                &&& f32t.finite(q) && exact0.normalized() == Some(y) && y.wf()
                &&& Cut::point(f32t.decode(q)).sub(y).abs().le(Cut::point(f32_tol))
                &&& (out_dtype is F32 ==> Cut::point(f32t.decode(q)).sub(y).abs().le(
                    Cut::point(real_dy(abs_tol)),
                ))
                &&& (out_dtype is Bf16 ==> {
                    &&& hw_packed::castable(q)
                    &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                    &&& forall|b: int| #[trigger]
                        cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                            &&& Storage::Bf16.finite(b) && 0 <= b < 65536
                            &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                                Cut::point(real_dy(abs_tol)),
                            )
                        }
                })
            }
    } by {
        assert forall|q: int| #[trigger] mul_rn_f32(arch, st.num_word, r).allows(q) implies {
            &&& f32t.finite(q) && exact0.normalized() == Some(y) && y.wf()
            &&& Cut::point(f32t.decode(q)).sub(y).abs().le(Cut::point(f32_tol))
            &&& (out_dtype is F32 ==> Cut::point(f32t.decode(q)).sub(y).abs().le(
                Cut::point(real_dy(abs_tol)),
            ))
            &&& (out_dtype is Bf16 ==> {
                &&& hw_packed::castable(q)
                &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                &&& forall|b: int| #[trigger]
                    cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                        &&& Storage::Bf16.finite(b) && 0 <= b < 65536
                        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                            Cut::point(real_dy(abs_tol)),
                        )
                    }
            })
        } by {
            lemma_radius(arch, st.num_word, st.mass_word, r, q);
            let qv = f32t.decode(q);
            let cqv = Cut::point(qv);
            lemma_point(qv);
            lemma_point(qv * mv);
            lemma_point(rad);
            lemma_point(tc_err_at(st.t, seq_len, mv));
            lemma_point(f32_tol);
            lemma_point(f32_tol * mv);
            ring::lemma_mul_points(qv, mv);
            addition::lemma_add_points(nv, 0real);
            addition::lemma_add_points(qv * mv, -nv);
            ring::quotient::lemma_abs_point(qv * mv - nv);
            limits::lemma_point_order(abs(qv * mv - nv), rad);
            ring::lemma_mul(y, cmv);
            lemma_tc_cut_triangle(
                cqv.mul(cmv),
                cnv,
                y.mul(cmv),
                Cut::point(rad),
                Cut::point(tc_err_at(st.t, seq_len, mv)),
            );
            addition::lemma_add_points(rad, tc_err_at(st.t, seq_len, mv));
            limits::lemma_point_order(rad + tc_err_at(st.t, seq_len, mv), f32_tol * mv);
            addition::lemma_neg(y);
            ring::lemma_mul(cqv, cmv);
            ring::lemma_mul(cmv, y.neg());
            ring::lemma_mul_neg(cmv, y);
            ring::lemma_distributive(cmv, cqv, y.neg());
            addition::lemma_sub(cqv, y);
            ring::lemma_mul(cmv, cqv.sub(y));
            assert(cqv.sub(y).mul(cmv) == cqv.mul(cmv).sub(y.mul(cmv)));
            lemma_tc_cut_mul_abs(cqv.sub(y), cmv);
            ring::quotient::lemma_abs(cqv.sub(y));
            ring::quotient::lemma_abs_point(mv);
            ring::lemma_mul(cqv.sub(y).abs(), cmv);
            limits::lemma_point_order(0real, f32_tol);
            limits::lemma_point_order(0real, mv);
            multiplication::lemma_product_points(f32_tol, mv);
            ring::lemma_mul_points(f32_tol, mv);
            assert(abs(mv) == mv && cmv.abs() == cmv);
            assert(cmv.above(0real) && cmv.nonnegative() && Cut::point(f32_tol).nonnegative());
            assert(cqv.sub(y).abs().product(cmv) == cqv.sub(y).abs().mul(cmv.abs()));
            assert(cqv.sub(y).abs().product(cmv) == cqv.mul(cmv).sub(y.mul(cmv)).abs());
            assert(cqv.mul(cmv).sub(y.mul(cmv)).abs().le(
                Cut::point(rad + tc_err_at(st.t, seq_len, mv)),
            ));
            assert(Cut::point(rad + tc_err_at(st.t, seq_len, mv)).le(Cut::point(f32_tol * mv)));
            assert(cqv.sub(y).abs().product(cmv).le(Cut::point(f32_tol).product(cmv)));
            multiplication::lemma_product_order(cqv.sub(y).abs(), Cut::point(f32_tol), cmv);
            lemma_point(real_dy(abs_tol));
            if out_dtype is F32 {
                limits::lemma_point_order(f32_tol, real_dy(abs_tol));
            } else {
                lemma_tc_bf16_narrow_epilogue(arch, s_max, t_max, rv.d_head, y, q);
                assert forall|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b) implies {
                    &&& Storage::Bf16.finite(b) && 0 <= b < 65536
                    &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                        Cut::point(real_dy(abs_tol)),
                    )
                } by {
                    let b_dy = real_dy(tc_online_budget_dy(s_max, t_max, rv.d_head, Storage::Bf16));
                    lemma_point(b_dy);
                    limits::lemma_point_order(b_dy, real_dy(abs_tol));
                }
            }
        }
    }
}

} // verus!
