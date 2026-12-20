//! Per-key accumulation step and F32/BF16 normalization epilogue proofs
//! preserving `online_acc_inv` for both single-pass tiled and two-pass kernels.
use super::err::*;
use super::err_exp::*;
use super::err_online::*;
use crate::model_proofs::hardware_envelope::normalization::*;
use verikernel_model::hardware::scalar::envelope::normalization::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::rounding;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

proof fn lemma_key_algebra(
    y: Cut,
    nv: real,
    mv: real,
    nv2: real,
    mv2: real,
    p_num: Cut,
    p_mass: Cut,
    e: Cut,
    v: real,
    w: real,
    dn: real,
    dm: real,
    prev_bound: real,
    w_err: real,
)
    requires
        y.wf() && y.abs().le(Cut::point(1real)),
        p_num.wf() && p_mass.wf() && e.wf(),
        abs(v) <= 1real,
        nv2 == w * v + nv + dn,
        mv2 == mv + w + dm,
        prev_bound >= 0real && w_err >= 0real,
        Cut::point(nv).sub(p_num).sub(y.mul(Cut::point(mv).sub(p_mass))).abs().le(
            Cut::point(prev_bound),
        ),
        Cut::point(w).sub(e).abs().le(Cut::point(w_err)),
    ensures
        ({
            let next_num = p_num.add(e.mul(Cut::point(v)));
            let next_mass = p_mass.add(e);
            let rk2 = Cut::point(nv2).sub(next_num).sub(y.mul(Cut::point(mv2).sub(next_mass)));
            &&& rk2.wf()
            &&& rk2.abs().le(Cut::point(prev_bound + 2real * w_err + abs(dn) + abs(dm)))
        }),
{
    let cv = Cut::point(v);
    let cw = Cut::point(w);
    let cdn = Cut::point(dn);
    let cdm = Cut::point(dm);
    let cnv = Cut::point(nv);
    let cmv = Cut::point(mv);
    let cnv2 = Cut::point(nv2);
    let cmv2 = Cut::point(mv2);
    lemma_point(v);
    lemma_point(w);
    lemma_point(dn);
    lemma_point(dm);
    lemma_point(nv);
    lemma_point(mv);
    lemma_point(nv2);
    lemma_point(mv2);
    lemma_point(1real);
    lemma_point(2real);

    let rk = cnv.sub(p_num).sub(y.mul(cmv.sub(p_mass)));
    let dw = cw.sub(e);
    let diff_vy = cv.sub(y);
    let t1 = dw.mul(diff_vy);
    let t2 = cdn.sub(y.mul(cdm));

    addition::lemma_sub(cnv, p_num);
    addition::lemma_sub(cmv, p_mass);
    ring::lemma_mul(y, cmv.sub(p_mass));
    addition::lemma_sub(cnv.sub(p_num), y.mul(cmv.sub(p_mass)));
    addition::lemma_sub(cw, e);
    addition::lemma_sub(cv, y);
    ring::lemma_mul(dw, diff_vy);
    ring::lemma_mul(y, cdm);
    addition::lemma_sub(cdn, y.mul(cdm));

    let next_num = p_num.add(e.mul(cv));
    let next_mass = p_mass.add(e);
    ring::lemma_mul(e, cv);
    addition::lemma_add(p_num, e.mul(cv));
    addition::lemma_add(p_mass, e);
    addition::lemma_sub(cnv2, next_num);
    addition::lemma_sub(cmv2, next_mass);
    ring::lemma_mul(y, cmv2.sub(next_mass));
    let rk2 = cnv2.sub(next_num).sub(y.mul(cmv2.sub(next_mass)));
    addition::lemma_sub(cnv2.sub(next_num), y.mul(cmv2.sub(next_mass)));

    let a_num = cnv.sub(p_num);
    let a_mass = cmv.sub(p_mass);
    ring::lemma_mul_points(w, v);
    addition::lemma_add_points(w * v, nv);
    addition::lemma_add_points(w * v + nv, dn);
    addition::lemma_add_points(mv, w);
    addition::lemma_add_points(mv + w, dm);
    addition::lemma_neg(e);
    addition::lemma_neg(p_mass);
    addition::lemma_neg(p_num);
    addition::lemma_neg(e.mul(cv));
    addition::lemma_neg_add(p_num, e.mul(cv));
    addition::lemma_neg_add(p_mass, e);
    ring::lemma_mul_neg(cv, e);
    ring::lemma_mul(cv, dw);
    ring::lemma_mul(cv, cw);
    ring::lemma_mul(cv, e);
    ring::lemma_distributive(cv, cw, e.neg());
    assert(dw.mul(cv) == cw.mul(cv).sub(e.mul(cv)));

    let b_mass = a_mass.add(dw).add(cdm);
    addition::lemma_add(a_mass, dw);
    addition::lemma_add(a_mass.add(dw), cdm);
    assert(cmv2.sub(next_mass) == b_mass) by {
        addition::lemma_add(cmv, cw);
        addition::lemma_add(p_mass.neg(), e.neg());
        addition::lemma_add(cmv.add(cw), cdm);
        addition::lemma_add(cdm, p_mass.neg().add(e.neg()));
        addition::lemma_add_assoc(cmv.add(cw), cdm, p_mass.neg().add(e.neg()));
        addition::lemma_add(cmv.add(cw), p_mass.neg().add(e.neg()));
        addition::lemma_add_assoc(cmv.add(cw), p_mass.neg().add(e.neg()), cdm);
        lemma_cut_rearrange4(cmv, cw, p_mass.neg(), e.neg());
    }

    let b_num = a_num.add(dw.mul(cv)).add(cdn);
    ring::lemma_mul(dw, cv);
    addition::lemma_add(a_num, dw.mul(cv));
    addition::lemma_add(a_num.add(dw.mul(cv)), cdn);
    assert(cnv2.sub(next_num) == b_num) by {
        let wv_c = cw.mul(cv);
        let ev_c = e.mul(cv);
        addition::lemma_add(wv_c, cnv);
        addition::lemma_add(p_num.neg(), ev_c.neg());
        addition::lemma_add(wv_c.add(cnv), cdn);
        addition::lemma_add(cdn, p_num.neg().add(ev_c.neg()));
        addition::lemma_add_assoc(wv_c.add(cnv), cdn, p_num.neg().add(ev_c.neg()));
        addition::lemma_add(cnv.add(wv_c), p_num.neg().add(ev_c.neg()));
        addition::lemma_add_assoc(cnv.add(wv_c), p_num.neg().add(ev_c.neg()), cdn);
        lemma_cut_rearrange4(cnv, wv_c, p_num.neg(), ev_c.neg());
    }

    ring::lemma_distributive(y, a_mass.add(dw), cdm);
    ring::lemma_distributive(y, a_mass, dw);
    ring::lemma_mul(y, dw);
    ring::lemma_mul(y, a_mass);
    addition::lemma_add(y.mul(a_mass), y.mul(dw));
    addition::lemma_neg(y);
    addition::lemma_neg(y.mul(a_mass));
    addition::lemma_neg(y.mul(dw));
    addition::lemma_neg(y.mul(cdm));
    addition::lemma_neg_add(y.mul(a_mass).add(y.mul(dw)), y.mul(cdm));
    addition::lemma_neg_add(y.mul(a_mass), y.mul(dw));
    ring::lemma_mul_neg(dw, y);
    ring::lemma_distributive(dw, cv, y.neg());
    assert(t1 == dw.mul(cv).sub(y.mul(dw)));

    assert(rk2 == rk.add(t1.add(t2))) by {
        let u1 = a_num;
        let u2 = dw.mul(cv);
        let u3 = cdn;
        let v1 = y.mul(a_mass).neg();
        let v2 = y.mul(dw).neg();
        let v3 = y.mul(cdm).neg();
        addition::lemma_add(u1, u2);
        addition::lemma_add(v1, v2);
        addition::lemma_add(u1, v1);
        addition::lemma_add(u2, v2);
        addition::lemma_add(u3, v3);
        lemma_cut_rearrange4(u1.add(u2), u3, v1.add(v2), v3);
        lemma_cut_rearrange4(u1, u2, v1, v2);
        addition::lemma_add_assoc(rk, t1, t2);
    }

    ring::quotient::lemma_abs_point(v);
    limits::lemma_point_order(abs(v), 1real);
    weighted_range::lemma_difference_bound(cv, y, Cut::point(1real));
    ring::lemma_mul_points(2real, 1real);
    lemma_point(w_err);
    lemma_point(2real * w_err);
    ring::quotient::lemma_abs(dw);
    ring::quotient::lemma_abs(diff_vy);
    lemma_cut_mul_abs(dw, diff_vy);
    ring::lemma_mul(Cut::point(w_err), diff_vy.abs());
    ring::lemma_mul(Cut::point(w_err), Cut::point(2real));
    ring::lemma_mul_order(dw.abs(), Cut::point(w_err), diff_vy.abs());
    ring::lemma_mul_order(diff_vy.abs(), Cut::point(2real), Cut::point(w_err));
    ring::lemma_mul_points(w_err, 2real);

    lemma_point(abs(dn));
    lemma_point(abs(dm));
    ring::quotient::lemma_abs_point(dn);
    ring::quotient::lemma_abs_point(dm);
    lemma_cut_mul_abs(y, cdm);
    ring::lemma_mul_order(y.abs(), Cut::point(1real), cdm.abs());
    ring::lemma_mul_points(1real, abs(dm));
    ring::quotient::lemma_abs(y.mul(cdm));
    lemma_cut_add_abs(cdn, y.mul(cdm).neg(), Cut::point(abs(dn)), Cut::point(abs(dm)));
    addition::lemma_add_points(abs(dn), abs(dm));

    let b_t12 = 2real * w_err + abs(dn) + abs(dm);
    lemma_point(b_t12);
    lemma_point(prev_bound);
    lemma_point(abs(dn) + abs(dm));
    lemma_cut_add_abs(t1, t2, Cut::point(2real * w_err), Cut::point(abs(dn) + abs(dm)));
    addition::lemma_add_points(2real * w_err, abs(dn) + abs(dm));
    lemma_cut_add_abs(rk, t1.add(t2), Cut::point(prev_bound), Cut::point(b_t12));
    addition::lemma_add_points(prev_bound, b_t12);
}

/// Key step `(t, k) -> (t, k + 1)` at fixed running/global maximum `m_word`.
pub proof fn lemma_online_key_step(
    arch: TargetArch,
    seq_len: int,
    t_max: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    t: int,
    k: int,
    m_word: int,
    num: int,
    mass: int,
    w: int,
    mass_ge_one: bool,
)
    requires
        0 < seq_len <= 65536,
        0 <= t <= t_max as int <= 64,
        0 <= k < seq_len,
        dots.len() == seq_len && scores.len() == seq_len && active.len() == seq_len && v_words.len()
            == seq_len,
        exists|j: int| 0 <= j < seq_len && active[j],
        forall|j: int| 0 <= j < seq_len ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < seq_len ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        active[k] ==> {
            let f32t = Storage::F32;
            let e = scale::ideal(dots[k]).sub(Cut::point(f32t.decode(m_word))).exp();
            &&& f32t.decode(scores[k]) <= f32t.decode(m_word)
            &&& f32t.finite(w)
            &&& 0real <= f32t.decode(w) <= 129real / 128real
            &&& (f32t.decode(scores[k]) == f32t.decode(m_word) ==> f32t.decode(w) == 1real)
            &&& Cut::point(f32t.decode(w)).sub(e).abs().le(
                Cut::point((3real / 1024real) * f32t.decode(w) + 1real / 4194304real),
            )
        },
        !active[k] ==> w == 0,
        online_acc_inv(
            arch,
            seq_len,
            t_max,
            make_samples(dots, active, v_words),
            t,
            k,
            m_word,
            num,
            mass,
            mass_ge_one,
        ),
    ensures
        exists|n2: int| #[trigger] fma_rn_f32(arch, w, v_words[k], num).allows(n2),
        exists|m2: int| #[trigger] add_rn_f32(arch, mass, w).allows(m2),
        forall|n2: int, m2: int| #[trigger]
            fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
                arch,
                mass,
                w,
            ).allows(m2) ==> online_acc_inv(
                arch,
                seq_len,
                t_max,
                make_samples(dots, active, v_words),
                t,
                k + 1,
                m_word,
                n2,
                m2,
                mass_ge_one || (active[k] && Storage::F32.decode(scores[k]) == Storage::F32.decode(
                    m_word,
                )),
            ),
{
    let f32t = Storage::F32;
    let xs = make_samples(dots, active, v_words);
    lemma_f32_overflow_margin();
    let m_cut = Cut::point(f32t.decode(m_word));
    lemma_point(f32t.decode(m_word));
    lemma_point(0real);
    lemma_point(1real);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(f32t.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, seq_len));
    assert forall|j: int| 0 <= j < seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        ring::quotient::lemma_abs_point(f32t.decode(v_words[j]));
        limits::lemma_point_order(abs(f32t.decode(v_words[j])), 1real);
    }
    weighted_range::lemma_fold_bound(xs, 0, seq_len, Cut::point(0real), Cut::point(1real));
    lemma_fold(xs, 0, k, m_cut);
    lemma_term(xs, k, m_cut);
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk = xs.fold(0, k, m_cut);

    if !active[k] {
        lemma_zero_term_exact(arch, v_words[k], num, mass);
        addition::lemma_add_zero(pk.numerator);
        addition::lemma_add_zero(pk.mass);
        assert(xs.fold(0, k + 1, m_cut) == pk);
        let mv = f32t.decode(mass);
        assert((3real / 2real + (t as real) / 1024real + (k as real) / 1048576real) * (k as real)
            <= (3real / 2real + (t as real) / 1024real + ((k + 1) as real) / 1048576real) * ((k
            + 1) as real)) by (nonlinear_arith)
            requires
                0 <= t <= 64,
                0 <= k < 65536,
        ;
        assert((1real + (t as real) / 1048576real + (k as real) / 2097152real) * mv + ((t
            + k) as real) * two(-146) <= (1real + (t as real) / 1048576real + ((k + 1) as real)
            / 2097152real) * mv + ((t + k + 1) as real) * two(-146)) by (nonlinear_arith)
            requires
                mv >= 0real,
                two(-146) > 0real,
        ;
        assert(err_at_online(t, k, mv) <= err_at_online(t, k + 1, mv)) by (nonlinear_arith)
            requires
                mv >= 0real,
                err_at_online(t, k, mv) == (6real / 1024real + (t as real) / 4096real + (k as real)
                    / 2097152real) * mv + ((t + k) as real) / 1048576real,
                err_at_online(t, k + 1, mv) == (6real / 1024real + (t as real) / 4096real + ((k
                    + 1) as real) / 2097152real) * mv + ((t + k + 1) as real) / 1048576real,
        ;
        assert forall|n2: int, m2: int| #[trigger]
            fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
                arch,
                mass,
                w,
            ).allows(m2) implies online_acc_inv(
            arch,
            seq_len,
            t_max,
            xs,
            t,
            k + 1,
            m_word,
            n2,
            m2,
            mass_ge_one,
        ) by {
            lemma_point(err_at_online(t, k, mv));
            lemma_point(err_at_online(t, k + 1, mv));
            limits::lemma_point_order(err_at_online(t, k, mv), err_at_online(t, k + 1, mv));
        }
        return;
    }
    let wv = f32t.decode(w);
    let vv = f32t.decode(v_words[k]);
    let nv = f32t.decode(num);
    let mv = f32t.decode(mass);
    let cm = 3real / 2real + (t as real) / 1024real + (k as real) / 1048576real;
    let cn = 1real + (t as real) / 1048576real + (k as real) / 2097152real;
    assert(abs(wv * vv) <= wv) by (nonlinear_arith)
        requires
            0real <= wv,
            -1real <= vv <= 1real,
    ;
    assert(mv <= 2real * (k as real) && abs(nv) <= 140_000real) by (nonlinear_arith)
        requires
            0 <= t <= 64,
            0 <= k < 65536,
            0real <= mv <= cm * (k as real),
            cm == 3real / 2real + (t as real) / 1024real + (k as real) / 1048576real,
            cn == 1real + (t as real) / 1048576real + (k as real) / 2097152real,
            abs(nv) <= cn * mv + ((t + k) as real) * two(-146),
            two(-146) == 8real * two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;
    assert(abs(wv * vv + nv) < 150_000real && abs(mv + wv) < 150_000real);
    let nw = crate::model_proofs::hardware_rounding::rounding::lemma_fma_singleton(
        arch,
        w,
        v_words[k],
        num,
    );
    let mw = crate::model_proofs::hardware_rounding::binary::lemma_add_singleton(arch, mass, w);
    assert(fma_rn_f32(arch, w, v_words[k], num).allows(nw));
    assert(add_rn_f32(arch, mass, w).allows(mw));
    lemma_add_monotone(arch, mass, w, mw);
    let nv2 = f32t.decode(nw);
    let mv2 = f32t.decode(mw);
    let dn = nv2 - (wv * vv + nv);
    let dm = mv2 - (mv + wv);
    crate::model_proofs::hardware_rounding::rounding::lemma_fma_exact(w, v_words[k], num);
    lemma_cell_error(
        nw,
        rounding::fma_exact(w, v_words[k], num),
        ((w >= f32t.sign_bit()) != (v_words[k] >= f32t.sign_bit())) && num >= f32t.sign_bit(),
    );
    lemma_distance(nw, rounding::fma_exact(w, v_words[k], num));
    lemma_binary_value(f32t, mass);
    lemma_binary_value(f32t, w);
    let add_ex = rat_add(binary_value(f32t, mass), binary_value(f32t, w));
    lemma_rat_add(binary_value(f32t, mass), binary_value(f32t, w));
    lemma_cell_error(mw, add_ex, mass >= f32t.sign_bit() && w >= f32t.sign_bit());
    lemma_distance(mw, add_ex);
    assert(abs(dn) <= (abs(nv) + wv) / 16777216real + two(-149));
    assert(abs(dm) <= (mv + wv) / 16777216real + two(-149));

    let cm2 = 3real / 2real + (t as real) / 1024real + ((k + 1) as real) / 1048576real;
    assert(mv2 <= cm2 * ((k + 1) as real)) by (nonlinear_arith)
        requires
            0 <= t <= 64,
            0 <= k < 65536,
            0real <= mv <= cm * (k as real),
            mv <= 2real * (k as real),
            cm == 3real / 2real + (t as real) / 1024real + (k as real) / 1048576real,
            cm2 == 3real / 2real + (t as real) / 1024real + ((k + 1) as real) / 1048576real,
            0real <= wv <= 129real / 128real,
            mv2 == mv + wv + dm,
            abs(dm) <= (mv + wv) / 16777216real + two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;
    let cn2 = 1real + (t as real) / 1048576real + ((k + 1) as real) / 2097152real;
    let s146 = two(-146);
    let s149 = two(-149);
    assert(1real <= cn <= 17real / 16real) by (nonlinear_arith)
        requires
            0 <= t <= 64,
            0 <= k < 65536,
            cn == 1real + (t as real) / 1048576real + (k as real) / 2097152real,
    ;
    assert(mv + wv <= (16777216real / 16777215real) * (mv2 + s149));
    assert(cn * (16777217real / 16777216real) * (16777216real / 16777215real) <= cn2)
        by (nonlinear_arith)
        requires
            1real <= cn <= 17real / 16real,
            cn2 == cn + 1real / 2097152real,
    ;
    assert(abs(nv) + wv <= cn * (mv + wv) + ((t + k) as real) * s146) by (nonlinear_arith)
        requires
            1real <= cn,
            0real <= wv,
            abs(nv) <= cn * mv + ((t + k) as real) * s146,
    ;
    let p_cn = cn * (16777217real / 16777216real);
    assert(p_cn * (mv + wv) <= cn2 * mv2 + cn2 * s149) by (nonlinear_arith)
        requires
            0real <= mv2,
            0real <= mv + wv <= (16777216real / 16777215real) * (mv2 + s149),
            0real <= p_cn,
            p_cn * (16777216real / 16777215real) <= cn2,
    ;
    assert(((t + k) as real) * (16777217real / 16777216real) <= ((t + k) as real) + 1real / 4real)
        by (nonlinear_arith)
        requires
            0 <= t <= 64,
            0 <= k < 65536,
    ;
    assert(abs(nv2) <= cn2 * mv2 + ((t + k + 1) as real) * s146) by (nonlinear_arith)
        requires
            p_cn == cn * (16777217real / 16777216real),
            p_cn * (mv + wv) <= cn2 * mv2 + cn2 * s149,
            cn2 <= 2real,
            abs(nv) + wv <= cn * (mv + wv) + ((t + k) as real) * s146,
            abs(nv2) <= (16777217real / 16777216real) * (abs(nv) + wv) + s149,
            ((t + k) as real) * (16777217real / 16777216real) <= ((t + k) as real) + 1real / 4real,
            s146 == 8real * s149,
            0real < s149,
    ;

    let e_cut = scale::ideal(dots[k]).sub(m_cut).exp();
    let w_err = (3real / 1024real) * wv + 1real / 4194304real;
    let eps = 6real / 1024real + (t as real) / 4096real + (k as real) / 2097152real;
    let del = ((t + k) as real) / 1048576real;
    assert(err_at_online(t, k, mv) >= 0real) by (nonlinear_arith)
        requires
            0 <= t <= 64,
            0 <= k < 65536,
            mv >= 0real,
            err_at_online(t, k, mv) == (6real / 1024real + (t as real) / 4096real + (k as real)
                / 2097152real) * mv + ((t + k) as real) / 1048576real,
    ;
    lemma_key_algebra(
        y,
        nv,
        mv,
        nv2,
        mv2,
        pk.numerator,
        pk.mass,
        e_cut,
        vv,
        wv,
        dn,
        dm,
        err_at_online(t, k, mv),
        w_err,
    );
    assert(err_at_online(t, k, mv) + 2real * w_err + abs(dn) + abs(dm) <= err_at_online(
        t,
        k + 1,
        mv2,
    )) by {
        assert(abs(dm) <= 2real * mv2 / 16777216real + s149);
        assert(abs(nv) <= (17real / 16real) * mv2 + 70000real * s146) by (nonlinear_arith)
            requires
                0 <= t <= 64,
                0 <= k < 65536,
                1real <= cn <= 17real / 16real,
                0real <= mv <= mv2,
                abs(nv) <= cn * mv + ((t + k) as real) * s146,
                s146 > 0real,
        ;
        assert(abs(dn) <= 3real * mv2 / 16777216real + 2real * s149);
        assert((6real / 1024real) * (mv + wv) <= (6real / 1024real) * (mv2 + abs(dm)));
        assert(((t as real) / 4096real + (k as real) / 2097152real) * mv <= ((t as real) / 4096real
            + (k as real) / 2097152real) * mv2) by (nonlinear_arith)
            requires
                0 <= t <= 64,
                0 <= k < 65536,
                0real <= mv <= mv2,
        ;
        assert(err_at_online(t, k, mv) == (6real / 1024real) * mv + ((t as real) / 4096real + (
        k as real) / 2097152real) * mv + del) by (nonlinear_arith)
            requires
                del == ((t + k) as real) / 1048576real,
                err_at_online(t, k, mv) == (6real / 1024real + (t as real) / 4096real + (k as real)
                    / 2097152real) * mv + ((t + k) as real) / 1048576real,
        ;
        assert(err_at_online(t, k + 1, mv2) == (6real / 1024real) * mv2 + ((t as real) / 4096real
            + (k as real) / 2097152real) * mv2 + (1real / 2097152real) * mv2 + del + 1real
            / 1048576real) by (nonlinear_arith)
            requires
                del == ((t + k) as real) / 1048576real,
                err_at_online(t, k + 1, mv2) == (6real / 1024real + (t as real) / 4096real + ((k
                    + 1) as real) / 2097152real) * mv2 + ((t + k + 1) as real) / 1048576real,
        ;
    }
    lemma_point(err_at_online(t, k, mv) + 2real * w_err + abs(dn) + abs(dm));
    lemma_point(err_at_online(t, k + 1, mv2));
    limits::lemma_point_order(
        err_at_online(t, k, mv) + 2real * w_err + abs(dn) + abs(dm),
        err_at_online(t, k + 1, mv2),
    );
    assert forall|n2: int, m2: int| #[trigger]
        fma_rn_f32(arch, w, v_words[k], num).allows(n2) && #[trigger] add_rn_f32(
            arch,
            mass,
            w,
        ).allows(m2) implies online_acc_inv(
        arch,
        seq_len,
        t_max,
        xs,
        t,
        k + 1,
        m_word,
        n2,
        m2,
        mass_ge_one || (active[k] && f32t.decode(scores[k]) == f32t.decode(m_word)),
    ) by {
        assert(n2 == nw && m2 == mw);
    }
}

/// Epilogue proof for BOTH `Storage::F32` and `Storage::Bf16` outputs.
pub proof fn lemma_online_epilogue(
    arch: TargetArch,
    seq_len: int,
    s_max: u32,
    t_max: u32,
    out_dtype: Storage,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    t: int,
    m_word: int,
    num: int,
    mass: int,
    abs_tol: CoreDy,
)
    requires
        0 < seq_len <= s_max as int <= 65536,
        0 <= t <= t_max as int <= 64,
        out_dtype is Bf16 || out_dtype is F32,
        real_dy(online_budget_dy(s_max, t_max, out_dtype)) <= real_dy(abs_tol),
        dots.len() == seq_len && scores.len() == seq_len && active.len() == seq_len && v_words.len()
            == seq_len,
        exists|j: int| 0 <= j < seq_len && active[j],
        forall|j: int| 0 <= j < seq_len ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < seq_len ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        online_acc_inv(
            arch,
            seq_len,
            t_max,
            make_samples(dots, active, v_words),
            t,
            seq_len,
            m_word,
            num,
            mass,
            true,
        ),
    ensures
        exists|r: int| #[trigger] rcp_approx_ftz_f32(arch, mass).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(arch, mass).allows(r) ==> {
                &&& exists|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q)
                &&& forall|q: int| #[trigger]
                    mul_rn_f32(arch, num, r).allows(q) ==> {
                        let xs = make_samples(dots, active, v_words);
                        let exact0 = xs.fold(0, seq_len, Cut::point(0real));
                        let y = exact0.numerator.div(exact0.mass);
                        &&& Storage::F32.finite(q)
                        &&& exact0.normalized() == Some(y)
                        &&& y.wf()
                        &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
                            Cut::point(f32_budget_real(s_max, t_max)),
                        )
                        &&& (out_dtype is F32 ==> Cut::point(Storage::F32.decode(q)).sub(
                            y,
                        ).abs().le(Cut::point(real_dy(abs_tol))))
                        &&& (out_dtype is Bf16 ==> {
                            &&& hw_packed::castable(q)
                            &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                            &&& forall|b: int| #[trigger]
                                cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                                    &&& Storage::Bf16.finite(b)
                                    &&& 0 <= b < 65536
                                    &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                                        Cut::point(real_dy(abs_tol)),
                                    )
                                }
                        })
                    }
            },
{
    let f32t = Storage::F32;
    let xs = make_samples(dots, active, v_words);
    lemma_f32_overflow_margin();
    lemma_hw_bounds(arch);
    lemma_budget_decompose(s_max, t_max, out_dtype);
    let nv = f32t.decode(num);
    let mv = f32t.decode(mass);
    lemma_normal_positive_word(mass);
    assert(1real <= mv <= 131_072real) by (nonlinear_arith)
        requires
            1real <= mv,
            0 <= t <= 64,
            0 < seq_len <= 65536,
            mv <= (3real / 2real + (t as real) / 1024real + (seq_len as real) / 1048576real) * (
            seq_len as real),
    ;
    assert(abs(nv) <= 2real * mv) by (nonlinear_arith)
        requires
            1real <= mv <= 131_072real,
            0 <= t <= 64,
            0 < seq_len <= 65536,
            abs(nv) <= (1real + (t as real) / 1048576real + (seq_len as real) / 2097152real) * mv
                + ((t + seq_len) as real) * two(-146),
            two(-146) == 8real * two(-149),
            0real < two(-149) < 1real / 1000000000000real,
    ;
    let c = reciprocal_charge(arch, num, mass);
    let rad = radius(arch, num, mass);
    let r_rcp = real_dy(spec_hw_profile(arch).rcp_approx_rel);
    let a_rcp = real_dy(spec_hw_profile(arch).rcp_approx_abs);
    let r_mul = real_dy(spec_hw_profile(arch).f32_mul_rel);
    let a_sub = real_dy(spec_hw_profile(arch).f32_subnormal_abs);
    assert(0real <= r_rcp + mv * a_rcp <= 1real / 2097152real) by (nonlinear_arith)
        requires
            1real <= mv <= 131_072real,
            0real <= r_rcp <= 1real / 4194304real,
            0real <= a_rcp <= two(-125),
            0real < two(-125) < 1real / 1000000000000000real,
    ;
    assert(0real <= c <= mv / 1048576real) by (nonlinear_arith)
        requires
            0real <= abs(nv) <= 2real * mv,
            0real <= r_rcp + mv * a_rcp <= 1real / 2097152real,
            c == abs(nv) * (r_rcp + mv * a_rcp),
    ;
    assert(rad <= mv / 1024real) by (nonlinear_arith)
        requires
            1real <= mv,
            0real <= abs(nv) <= 2real * mv,
            0real <= c <= mv / 1048576real,
            r_mul == 1real / 16777216real,
            a_sub == two(-149),
            0real < two(-149) < 1real / 1000000000000real,
            rad == c + r_mul * (abs(nv) + c) + mv * a_sub,
    ;
    assert(abs(nv) + c < mv * (two(128) - two(103))) by (nonlinear_arith)
        requires
            1real <= mv,
            abs(nv) <= 2real * mv,
            c <= mv / 1048576real,
            150000real < two(128) - two(103),
    ;
    let _r0 = lemma_nonempty(arch, num, mass);

    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(f32t.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, seq_len));
    lemma_point(0real);
    lemma_point(1real);
    lemma_point(f32t.decode(m_word));
    let m_cut = Cut::point(f32t.decode(m_word));
    lemma_normalized(xs, 0, seq_len, Cut::point(0real));
    lemma_normalized(xs, 0, seq_len, m_cut);
    lemma_fold(xs, 0, seq_len, m_cut);
    assert forall|j: int| 0 <= j < seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        ring::quotient::lemma_abs_point(f32t.decode(v_words[j]));
        limits::lemma_point_order(abs(f32t.decode(v_words[j])), 1real);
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

    let f32_tol = f32_budget_real(s_max, t_max);
    assert(err_at_online(t, seq_len, mv) + rad <= f32_tol * mv) by (nonlinear_arith)
        requires
            1real <= mv,
            0 <= t <= t_max as int <= 64,
            0 < seq_len <= s_max as int <= 65536,
            rad <= mv / 1024real,
            err_at_online(t, seq_len, mv) == (6real / 1024real + (t as real) / 4096real + (
            seq_len as real) / 2097152real) * mv + ((t + seq_len) as real) / 1048576real,
            f32_tol == (7168real + 257real * (t_max as real) + 2real * (s_max as real))
                / 1048576real,
    ;

    assert forall|r: int| #[trigger] rcp_approx_ftz_f32(arch, mass).allows(r) implies {
        &&& exists|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q)
        &&& forall|q: int| #[trigger]
            mul_rn_f32(arch, num, r).allows(q) ==> {
                &&& Storage::F32.finite(q)
                &&& exact0.normalized() == Some(y)
                &&& y.wf()
                &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(Cut::point(f32_tol))
                &&& (out_dtype is F32 ==> Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
                    Cut::point(real_dy(abs_tol)),
                ))
                &&& (out_dtype is Bf16 ==> {
                    &&& hw_packed::castable(q)
                    &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                    &&& forall|b: int| #[trigger]
                        cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                            &&& Storage::Bf16.finite(b)
                            &&& 0 <= b < 65536
                            &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                                Cut::point(real_dy(abs_tol)),
                            )
                        }
                })
            }
    } by {
        assert forall|q: int| #[trigger] mul_rn_f32(arch, num, r).allows(q) implies {
            &&& Storage::F32.finite(q)
            &&& exact0.normalized() == Some(y)
            &&& y.wf()
            &&& Cut::point(Storage::F32.decode(q)).sub(y).abs().le(Cut::point(f32_tol))
            &&& (out_dtype is F32 ==> Cut::point(Storage::F32.decode(q)).sub(y).abs().le(
                Cut::point(real_dy(abs_tol)),
            ))
            &&& (out_dtype is Bf16 ==> {
                &&& hw_packed::castable(q)
                &&& exists|b: int| #[trigger] cvt_rn_bf16_f32(arch, q).allows(b)
                &&& forall|b: int| #[trigger]
                    cvt_rn_bf16_f32(arch, q).allows(b) ==> {
                        &&& Storage::Bf16.finite(b)
                        &&& 0 <= b < 65536
                        &&& Cut::point(Storage::Bf16.decode(b)).sub(y).abs().le(
                            Cut::point(real_dy(abs_tol)),
                        )
                    }
            })
        } by {
            lemma_radius(arch, num, mass, r, q);
            let qv = f32t.decode(q);
            let actual = abs(qv * mv - nv);
            lemma_point(actual);
            lemma_point(rad);
            lemma_point(err_at_online(t, seq_len, mv));
            lemma_point(f32_tol);
            lemma_point(f32_tol * mv);
            limits::lemma_point_order(actual, rad);
            ring::quotient::lemma_abs(direct);
            addition::lemma_add_order(
                direct.abs(),
                Cut::point(err_at_online(t, seq_len, mv)),
                Cut::point(actual),
            );
            addition::lemma_add(Cut::point(err_at_online(t, seq_len, mv)), Cut::point(actual));
            addition::lemma_add(Cut::point(err_at_online(t, seq_len, mv)), Cut::point(rad));
            addition::lemma_add_order(
                Cut::point(actual),
                Cut::point(rad),
                Cut::point(err_at_online(t, seq_len, mv)),
            );
            addition::lemma_add_points(err_at_online(t, seq_len, mv), rad);
            limits::lemma_point_order(err_at_online(t, seq_len, mv) + rad, f32_tol * mv);
            ring::lemma_mul_points(f32_tol, mv);
            weighted_residual::lemma_normalized_bound(
                xs,
                0,
                seq_len,
                nv,
                mv,
                qv,
                Cut::point(f32_tol),
            );
            if out_dtype is F32 {
                lemma_point(real_dy(abs_tol));
                limits::lemma_point_order(f32_tol, real_dy(abs_tol));
            } else {
                lemma_epilogue_bf16_step(arch, s_max, t_max, y, q, abs_tol);
            }
        }
    }
}

} // verus!
