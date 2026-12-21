//! Initialization and pre-tile online rescaling proofs (`lemma_tc_online_init`,
//! `lemma_tc_online_rescale_step`) for two-stage tensor-core rowwise rescaling.
use super::error_p_arith::*;
use super::error_p_cut::*;
use super::error_p_hw::*;
use super::types::*;
use crate::model_proofs::hardware_rounding::binary as hw_bin;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use verimath_model::*;
use vstd::prelude::*;

verus! {

/// Base case at `t = 0, k_done = 0, num = 0, mass = 0, mass_ge_one = false`.
pub proof fn lemma_tc_online_init(rv: TcStage1RowVecs, m_word: int, m_ideal: Cut)
    requires
        rv.valid(),
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
        m_ideal.wf(),
    ensures
        tc_online_acc_inv(
            rv,
            TcOnlineAccState {
                t: 0,
                k_done: 0,
                m_word,
                m_ideal,
                num_word: 0,
                mass_word: 0,
                mass_ge_one: false,
            },
        ),
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    lemma_tc_hw_bounds(rv.base.arch);
    let xs = rv.samples();
    let zero = Cut::point(0real);
    lemma_point(0real);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < rv.base.seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
            lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        }
    }
    assert(xs.has_active(0, rv.base.seq_len));
    lemma_normalized(xs, 0, rv.base.seq_len, zero);
    let y = xs.fold(0, rv.base.seq_len, zero).numerator.div(xs.fold(0, rv.base.seq_len, zero).mass);
    addition::lemma_add_points(0real, 0real);
    addition::lemma_neg(zero);
    addition::lemma_add_points(0real, -0real);
    ring::lemma_mul_zero(y);
    ring::quotient::lemma_abs_point(0real);
}

/// Pre-tile online rescaling transition `(t, k, m_prev) -> (t + 1, k, m_new)`.
pub proof fn lemma_tc_online_rescale_step(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    m_new: int,
    m_new_ideal: Cut,
    alpha: int,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, st),
        0 <= st.t < rv.base.t_max as int <= 128,
        Storage::F32.finite(m_new) && m_new_ideal.wf(),
        -16real <= Storage::F32.decode(st.m_word) <= Storage::F32.decode(m_new) <= 16real,
        Storage::F32.finite(alpha) && 0real <= Storage::F32.decode(alpha) <= 1real + 1real
            / 1048576real,
        Storage::F32.decode(st.m_word) == Storage::F32.decode(m_new) ==> alpha == 0x3f80_0000
            && Storage::F32.decode(alpha) == 1real,
        Cut::point(Storage::F32.decode(alpha)).sub(
            Cut::point(Storage::F32.decode(st.m_word) - Storage::F32.decode(m_new)).exp(),
        ).abs().le(Cut::point(Storage::F32.decode(alpha) / 16384real + two(-123))),
    ensures
        exists|n2: int| #[trigger] mul_rn_f32(rv.base.arch, st.num_word, alpha).allows(n2),
        exists|m2: int| #[trigger] mul_rn_f32(rv.base.arch, st.mass_word, alpha).allows(m2),
        forall|n2: int, m2: int| #[trigger]
            mul_rn_f32(rv.base.arch, st.num_word, alpha).allows(n2) && #[trigger] mul_rn_f32(
                rv.base.arch,
                st.mass_word,
                alpha,
            ).allows(m2) ==> tc_online_acc_inv(
                rv,
                TcOnlineAccState {
                    t: st.t + 1,
                    k_done: st.k_done,
                    m_word: m_new,
                    m_ideal: m_new_ideal,
                    num_word: n2,
                    mass_word: m2,
                    mass_ge_one: st.mass_ge_one && Storage::F32.decode(st.m_word)
                        == Storage::F32.decode(m_new),
                },
            ),
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    let arch = rv.base.arch;
    let f32t = Storage::F32;
    let xs = rv.samples();
    lemma_tc_hw_bounds(arch);
    let nv = f32t.decode(st.num_word);
    let mv = f32t.decode(st.mass_word);
    let av = f32t.decode(alpha);
    assert(abs(nv * av) < 150000real && abs(mv * av) < 150000real && 0real <= mv * av)
        by (nonlinear_arith)
        requires
            0 <= st.t < 128 && 0 <= st.k_done <= 4096,
            0real <= mv <= tc_cm_at(st.t, st.k_done) * (st.k_done as real),
            abs(nv) <= tc_cn_at(st.t, st.k_done) * mv + ((st.t + st.k_done) as real) / 4194304real,
            0real <= av <= 1real + 1real / 1048576real,
            tc_cm_at(st.t, st.k_done) == 3real / 2real + (st.t as real) / 1024real + (
            st.k_done as real) / 1048576real,
            tc_cn_at(st.t, st.k_done) == 33real / 32real + (st.t as real) / 1048576real + (
            st.k_done as real) / 524288real,
    ;
    let nw = hw_bin::lemma_mul_singleton(arch, st.num_word, alpha);
    let mw = hw_bin::lemma_mul_singleton(arch, st.mass_word, alpha);
    let nv2 = f32t.decode(nw);
    let mv2 = f32t.decode(mw);
    let dn = nv2 - nv * av;
    let dm = mv2 - mv * av;
    let ex_n = rat_mul(binary_value(f32t, st.num_word), binary_value(f32t, alpha));
    let ex_m = rat_mul(binary_value(f32t, st.mass_word), binary_value(f32t, alpha));
    lemma_binary_value(f32t, st.num_word);
    lemma_binary_value(f32t, st.mass_word);
    lemma_binary_value(f32t, alpha);
    lemma_rat_mul(binary_value(f32t, st.num_word), binary_value(f32t, alpha));
    lemma_rat_mul(binary_value(f32t, st.mass_word), binary_value(f32t, alpha));
    lemma_cell_error(nw, ex_n, (st.num_word >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
    lemma_cell_error(mw, ex_m, (st.mass_word >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
    lemma_distance(nw, ex_n);
    lemma_distance(mw, ex_m);
    assert(abs(nv * av) == abs(nv) * av) by (nonlinear_arith)
        requires
            av >= 0real,
    ;
    assert(mv2 >= 0real) by {
        lemma_zero(false);
        lemma_rn_cell_nearest(
            mw,
            0,
            ex_m,
            (st.mass_word >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()),
        );
        lemma_distance(0, ex_m);
    }
    if f32t.decode(st.m_word) == f32t.decode(m_new) {
        assert(rat_real(ex_m) == mv) by (nonlinear_arith)
            requires
                rat_real(ex_m) == mv * av && av == 1real,
        ;
        lemma_rn_cell_nearest(
            mw,
            st.mass_word,
            ex_m,
            (st.mass_word >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()),
        );
        lemma_distance(st.mass_word, ex_m);
    }
    if st.k_done == 0 {
        assert(mv == 0real && rat_real(ex_m) == 0real) by (nonlinear_arith)
            requires
                0real <= mv <= tc_cm_at(st.t, st.k_done) * (st.k_done as real),
                st.k_done == 0 && rat_real(ex_m) == mv * av,
        ;
        lemma_zero(false);
        lemma_rn_cell_nearest(
            mw,
            0,
            ex_m,
            (st.mass_word >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()),
        );
        lemma_distance(0, ex_m);
    }
    let a_err = av / 16384real + two(-123);
    lemma_tc_rescale_arith(
        TcRescaleArithCtx { t: st.t, k: st.k_done, mv, mv2, nv, nv2, av, a_err, dn, dm },
    );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < rv.base.seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
            lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        }
    }
    assert(xs.has_active(0, rv.base.seq_len));
    lemma_point(0real);
    lemma_point(1real);
    lemma_point(f32t.decode(st.m_word));
    lemma_point(f32t.decode(m_new));
    let m_old = Cut::point(f32t.decode(st.m_word));
    let m_cur = Cut::point(f32t.decode(m_new));
    assert forall|j: int|
        0 <= j < rv.base.seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        ring::quotient::lemma_abs_point(Storage::Bf16.decode(rv.v_halves[j] as int));
        limits::lemma_point_order(abs(Storage::Bf16.decode(rv.v_halves[j] as int)), 1real);
    }
    weighted_range::lemma_fold_bound(xs, 0, rv.base.seq_len, Cut::point(0real), Cut::point(1real));
    lemma_fold(xs, 0, st.k_done, m_old);
    lemma_shift(xs, 0, st.k_done, m_old, m_cur);
    let exact0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk_old = xs.fold(0, st.k_done, m_old);
    let diff_m = f32t.decode(st.m_word) - f32t.decode(m_new);
    lemma_point(diff_m);
    addition::lemma_add_points(f32t.decode(m_new), 0real);
    addition::lemma_add_points(f32t.decode(st.m_word), -f32t.decode(m_new));
    addition::lemma_neg(m_cur);
    let e_scale = Cut::point(diff_m).exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(Cut::point(diff_m));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    limits::lemma_point_order(diff_m, 0real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(
        Cut::point(diff_m),
        Cut::point(0real),
    );
    let prev_b = tc_err_at(st.t, st.k_done, mv);
    let eps = 15real / 1024real + (3 * st.t) as real / 16384real + (st.k_done as real)
        / 2097152real;
    let del = ((st.t + st.k_done) as real) / 1048576real;
    assert(prev_b >= 0real && 0real <= eps * mv && nv2 == av * nv + dn && mv2 == av * mv + dm)
        by (nonlinear_arith)
        requires
            0 <= st.t < 128 && 0 <= st.k_done <= 4096 && mv >= 0real,
            eps == 15real / 1024real + (3 * st.t) as real / 16384real + (st.k_done as real)
                / 2097152real,
            del == ((st.t + st.k_done) as real) / 1048576real,
            prev_b == eps * mv + del && dn == nv2 - nv * av && dm == mv2 - mv * av,
    ;
    lemma_tc_cut_rescale_algebra(
        TcCutRescaleCtx {
            y,
            p_num: pk_old.numerator,
            p_mass: pk_old.mass,
            e_scale,
            nv,
            mv,
            nv2,
            mv2,
            dn,
            dm,
            alpha: av,
            prev_bound: prev_b,
            a_err,
        },
    );
    assert(e_scale.le(Cut::point(av + a_err))) by {
        lemma_point(av);
        lemma_point(a_err);
        lemma_point(av + a_err);
        lemma_tc_cut_abs_sym(Cut::point(av), e_scale);
        addition::lemma_sub(e_scale, Cut::point(av));
        ring::quotient::lemma_abs(e_scale.sub(Cut::point(av)));
        lemma_order(e_scale.sub(Cut::point(av)), Cut::point(0real));
        addition::lemma_add_order(e_scale.sub(Cut::point(av)), Cut::point(a_err), Cut::point(av));
        addition::lemma_add_points(a_err, av);
    }
    let tail = a_err * (abs(nv) + mv) + abs(dn) + abs(dm);
    let rhs_real = eps * mv * (av + a_err) + del + tail;
    assert(e_scale.mul(Cut::point(prev_b)).le(Cut::point(eps * mv * (av + a_err) + del))) by {
        lemma_point(eps * mv);
        lemma_point(del);
        lemma_point(av + a_err);
        lemma_point(eps * mv * (av + a_err));
        addition::lemma_add_points(eps * mv, del);
        ring::lemma_distributive(e_scale, Cut::point(eps * mv), Cut::point(del));
        limits::lemma_point_order(0real, eps * mv);
        limits::lemma_point_order(0real, del);
        ring::lemma_mul_order(e_scale, Cut::point(av + a_err), Cut::point(eps * mv));
        ring::lemma_mul_points(av + a_err, eps * mv);
        assert((av + a_err) * (eps * mv) == eps * mv * (av + a_err)) by (nonlinear_arith);
        ring::lemma_mul_order(e_scale, Cut::point(1real), Cut::point(del));
        ring::lemma_mul_points(1real, del);
        assert(1real * del == del);
        ring::lemma_mul(e_scale, Cut::point(eps * mv));
        ring::lemma_mul(e_scale, Cut::point(del));
        addition::lemma_add_order(
            e_scale.mul(Cut::point(eps * mv)),
            Cut::point(eps * mv * (av + a_err)),
            e_scale.mul(Cut::point(del)),
        );
        addition::lemma_add(Cut::point(eps * mv * (av + a_err)), e_scale.mul(Cut::point(del)));
        addition::lemma_add_order(
            e_scale.mul(Cut::point(del)),
            Cut::point(del),
            Cut::point(eps * mv * (av + a_err)),
        );
        addition::lemma_add_points(del, eps * mv * (av + a_err));
    }
    lemma_point(prev_b);
    ring::lemma_mul(e_scale, Cut::point(prev_b));
    lemma_point(eps * mv * (av + a_err) + del);
    lemma_point(tail);
    lemma_point(rhs_real);
    lemma_point(tc_err_at(st.t + 1, st.k_done, mv2));
    addition::lemma_add_order(
        e_scale.mul(Cut::point(prev_b)),
        Cut::point(eps * mv * (av + a_err) + del),
        Cut::point(tail),
    );
    addition::lemma_add_points(eps * mv * (av + a_err) + del, tail);
    limits::lemma_point_order(rhs_real, tc_err_at(st.t + 1, st.k_done, mv2));
}

} // verus!
