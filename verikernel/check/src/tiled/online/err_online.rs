//! Unified O(1) inductive accumulator invariant, initialization, and
//! once-per-tile rescaling transfer for online rescaled-monoid reductions.
use super::err::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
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
use vstd::prelude::*;

verus! {

/// Unified inductive invariant after `t` tile rescalings and `k` keys.
pub open spec fn online_acc_inv(
    arch: TargetArch,
    seq_len: int,
    t_max: u32,
    xs: Samples,
    t: int,
    k: int,
    m_word: int,
    num: int,
    mass: int,
    mass_ge_one: bool,
) -> bool {
    let f32t = Storage::F32;
    let m_cut = Cut::point(f32t.decode(m_word));
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk = xs.fold(0, k, m_cut);
    let nv = f32t.decode(num);
    let mv = f32t.decode(mass);
    let rk = Cut::point(nv).sub(pk.numerator).sub(y.mul(Cut::point(mv).sub(pk.mass)));
    &&& 0 < seq_len <= 65536
    &&& 0 <= t <= t_max as int <= 64
    &&& 0 <= k <= seq_len
    &&& f32t.finite(m_word)
    &&& -16real <= f32t.decode(m_word) <= 16real
    &&& f32t.finite(num)
    &&& f32t.finite(mass)
    &&& 0real <= mv <= (3real / 2real + (t as real) / 1024real + (k as real) / 1048576real) * (
    k as real)
    &&& (mass_ge_one ==> mv >= 1real)
    &&& abs(nv) <= (1real + (t as real) / 1048576real + (k as real) / 2097152real) * mv + ((t
        + k) as real) * two(-146)
    &&& rk.wf()
    &&& rk.abs().le(Cut::point(err_at_online(t, k, mv)))
}

/// Base case at `t = 0, k = 0, num = 0, mass = 0, mass_ge_one = false` for any
/// finite `m_word` in `[-16, 16]`.
pub proof fn lemma_online_init(
    arch: TargetArch,
    seq_len: int,
    t_max: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    m_word: int,
)
    requires
        0 < seq_len <= 65536,
        t_max <= 64,
        dots.len() == seq_len && scores.len() == seq_len && active.len() == seq_len && v_words.len()
            == seq_len,
        exists|j: int| 0 <= j < seq_len && active[j],
        forall|j: int| 0 <= j < seq_len ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < seq_len ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
    ensures
        online_acc_inv(
            arch,
            seq_len,
            t_max,
            make_samples(dots, active, v_words),
            0,
            0,
            m_word,
            0,
            0,
            false,
        ),
{
    lemma_f32_overflow_margin();
    let xs = make_samples(dots, active, v_words);
    let zero = Cut::point(0real);
    lemma_point(0real);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(scale::scaled(dots[j], scores[j]));
            lemma_point(Storage::F32.decode(v_words[j]));
        }
    }
    assert(xs.has_active(0, seq_len));
    lemma_normalized(xs, 0, seq_len, zero);
    let y = xs.fold(0, seq_len, zero).numerator.div(xs.fold(0, seq_len, zero).mass);
    addition::lemma_add_points(0real, 0real);
    addition::lemma_neg(zero);
    addition::lemma_add_points(0real, -0real);
    ring::lemma_mul_zero(y);
    ring::quotient::lemma_abs_point(0real);
    assert(zero.sub(zero) == zero);
    assert(y.mul(zero) == zero);
    assert(zero.sub(y.mul(zero)) == zero);
    assert(err_at_online(0, 0, 0real) == 0real);
}

proof fn lemma_rescale_algebra(
    y: Cut,
    nv: real,
    mv: real,
    nv2: real,
    mv2: real,
    p_num: Cut,
    p_mass: Cut,
    e_scale: Cut,
    alpha: real,
    dn: real,
    dm: real,
    prev_bound: real,
    a_err: real,
)
    requires
        y.wf() && y.abs().le(Cut::point(1real)),
        p_num.wf() && p_mass.wf(),
        e_scale.wf() && e_scale.above(0real) && e_scale.le(Cut::point(1real)),
        mv >= 0real && alpha >= 0real,
        nv2 == alpha * nv + dn,
        mv2 == alpha * mv + dm,
        prev_bound >= 0real && a_err >= 0real,
        Cut::point(nv).sub(p_num).sub(y.mul(Cut::point(mv).sub(p_mass))).abs().le(
            Cut::point(prev_bound),
        ),
        Cut::point(alpha).sub(e_scale).abs().le(Cut::point(a_err)),
    ensures
        ({
            let next_num = e_scale.mul(p_num);
            let next_mass = e_scale.mul(p_mass);
            let rk2 = Cut::point(nv2).sub(next_num).sub(y.mul(Cut::point(mv2).sub(next_mass)));
            &&& rk2.wf()
            &&& rk2.abs().le(
                e_scale.mul(Cut::point(prev_bound)).add(
                    Cut::point(a_err * (abs(nv) + mv) + abs(dn) + abs(dm)),
                ),
            )
        }),
{
    let ca = Cut::point(alpha);
    let cnv = Cut::point(nv);
    let cmv = Cut::point(mv);
    let cnv2 = Cut::point(nv2);
    let cmv2 = Cut::point(mv2);
    let cdn = Cut::point(dn);
    let cdm = Cut::point(dm);
    lemma_point(alpha);
    lemma_point(nv);
    lemma_point(mv);
    lemma_point(nv2);
    lemma_point(mv2);
    lemma_point(dn);
    lemma_point(dm);
    lemma_point(1real);
    lemma_point(prev_bound);
    lemma_point(a_err);
    lemma_point(abs(nv));
    lemma_point(abs(dn));
    lemma_point(abs(dm));

    let rk = cnv.sub(p_num).sub(y.mul(cmv.sub(p_mass)));
    let da = ca.sub(e_scale);
    let diff_nm = cnv.sub(y.mul(cmv));
    let t1 = e_scale.mul(rk);
    let t2 = da.mul(diff_nm);
    let t3 = cdn.sub(y.mul(cdm));

    addition::lemma_sub(cnv, p_num);
    addition::lemma_sub(cmv, p_mass);
    ring::lemma_mul(y, cmv.sub(p_mass));
    addition::lemma_sub(cnv.sub(p_num), y.mul(cmv.sub(p_mass)));
    addition::lemma_sub(ca, e_scale);
    ring::lemma_mul(y, cmv);
    addition::lemma_sub(cnv, y.mul(cmv));
    ring::lemma_mul(e_scale, rk);
    ring::lemma_mul(da, diff_nm);
    ring::lemma_mul(y, cdm);
    addition::lemma_sub(cdn, y.mul(cdm));

    let next_num = e_scale.mul(p_num);
    let next_mass = e_scale.mul(p_mass);
    ring::lemma_mul(e_scale, p_num);
    ring::lemma_mul(e_scale, p_mass);
    addition::lemma_sub(cnv2, next_num);
    addition::lemma_sub(cmv2, next_mass);
    ring::lemma_mul(y, cmv2.sub(next_mass));
    let rk2 = cnv2.sub(next_num).sub(y.mul(cmv2.sub(next_mass)));
    addition::lemma_sub(cnv2.sub(next_num), y.mul(cmv2.sub(next_mass)));

    ring::lemma_mul_points(alpha, nv);
    ring::lemma_mul_points(alpha, mv);
    addition::lemma_add_points(alpha * nv, dn);
    addition::lemma_add_points(alpha * mv, dm);
    addition::lemma_neg(e_scale);
    addition::lemma_neg(p_num);
    addition::lemma_neg(p_mass);
    addition::lemma_neg(next_num);
    addition::lemma_neg(next_mass);
    addition::lemma_neg(y.mul(cmv));
    addition::lemma_neg(y.mul(cdm));
    addition::lemma_neg(y.mul(cmv.sub(p_mass)));

    ring::lemma_mul(e_scale, cnv);
    ring::lemma_mul(ca, cnv);
    ring::lemma_mul(cnv, da);
    ring::lemma_mul(cnv, ca);
    ring::lemma_mul(cnv, e_scale);
    ring::lemma_mul_neg(e_scale, p_num);
    ring::lemma_distributive(e_scale, cnv, p_num.neg());
    ring::lemma_mul(da, cnv);
    ring::lemma_mul_neg(cnv, e_scale);
    ring::lemma_distributive(cnv, ca, e_scale.neg());
    assert(da.mul(cnv) == ca.mul(cnv).sub(e_scale.mul(cnv)));
    let b_num = e_scale.mul(cnv.sub(p_num)).add(da.mul(cnv)).add(cdn);
    assert(cnv2.sub(next_num) == b_num) by {
        let s1 = e_scale.mul(cnv).add(next_num.neg());
        let s2 = ca.mul(cnv).add(e_scale.mul(cnv).neg());
        assert(e_scale.mul(cnv.sub(p_num)) == s1);
        assert(da.mul(cnv) == s2);
        addition::lemma_neg(e_scale.mul(cnv));
        addition::lemma_add(e_scale.mul(cnv), next_num.neg());
        addition::lemma_add(ca.mul(cnv), e_scale.mul(cnv).neg());
        addition::lemma_add(ca.mul(cnv), cdn);
        assert(s2 == e_scale.mul(cnv).neg().add(ca.mul(cnv)));
        lemma_cut_rearrange4(e_scale.mul(cnv), next_num.neg(), e_scale.mul(cnv).neg(), ca.mul(cnv));
        addition::lemma_add(e_scale.mul(cnv), e_scale.mul(cnv).neg());
        addition::lemma_sub(e_scale.mul(cnv), e_scale.mul(cnv));
        addition::lemma_add(next_num.neg(), ca.mul(cnv));
        addition::lemma_add(Cut::point(0real), next_num.neg().add(ca.mul(cnv)));
        addition::lemma_add_zero(next_num.neg().add(ca.mul(cnv)));
        assert(s1.add(s2) == ca.mul(cnv).add(next_num.neg()));
        addition::lemma_add(cdn, next_num.neg());
        addition::lemma_add_assoc(ca.mul(cnv), cdn, next_num.neg());
        addition::lemma_add_assoc(ca.mul(cnv), next_num.neg(), cdn);
    }

    ring::lemma_mul(e_scale, cmv);
    ring::lemma_mul(ca, cmv);
    ring::lemma_mul(cmv, da);
    ring::lemma_mul(cmv, ca);
    ring::lemma_mul(cmv, e_scale);
    ring::lemma_mul_neg(e_scale, p_mass);
    ring::lemma_distributive(e_scale, cmv, p_mass.neg());
    ring::lemma_mul(da, cmv);
    ring::lemma_mul_neg(cmv, e_scale);
    ring::lemma_distributive(cmv, ca, e_scale.neg());
    assert(da.mul(cmv) == ca.mul(cmv).sub(e_scale.mul(cmv)));
    let b_mass = e_scale.mul(cmv.sub(p_mass)).add(da.mul(cmv)).add(cdm);
    assert(cmv2.sub(next_mass) == b_mass) by {
        let s1 = e_scale.mul(cmv).add(next_mass.neg());
        let s2 = ca.mul(cmv).add(e_scale.mul(cmv).neg());
        assert(e_scale.mul(cmv.sub(p_mass)) == s1);
        assert(da.mul(cmv) == s2);
        addition::lemma_neg(e_scale.mul(cmv));
        addition::lemma_add(e_scale.mul(cmv), next_mass.neg());
        addition::lemma_add(ca.mul(cmv), e_scale.mul(cmv).neg());
        addition::lemma_add(ca.mul(cmv), cdm);
        assert(s2 == e_scale.mul(cmv).neg().add(ca.mul(cmv)));
        lemma_cut_rearrange4(
            e_scale.mul(cmv),
            next_mass.neg(),
            e_scale.mul(cmv).neg(),
            ca.mul(cmv),
        );
        addition::lemma_add(e_scale.mul(cmv), e_scale.mul(cmv).neg());
        addition::lemma_sub(e_scale.mul(cmv), e_scale.mul(cmv));
        addition::lemma_add(next_mass.neg(), ca.mul(cmv));
        addition::lemma_add(Cut::point(0real), next_mass.neg().add(ca.mul(cmv)));
        addition::lemma_add_zero(next_mass.neg().add(ca.mul(cmv)));
        assert(s1.add(s2) == ca.mul(cmv).add(next_mass.neg()));
        addition::lemma_add(cdm, next_mass.neg());
        addition::lemma_add_assoc(ca.mul(cmv), cdm, next_mass.neg());
        addition::lemma_add_assoc(ca.mul(cmv), next_mass.neg(), cdm);
    }

    assert(rk2 == t1.add(t2.add(t3))) by {
        let m1 = e_scale.mul(cmv.sub(p_mass));
        let m2 = da.mul(cmv);
        ring::lemma_mul(e_scale, cnv.sub(p_num));
        ring::lemma_mul(e_scale, cmv.sub(p_mass));
        ring::lemma_mul(e_scale, y.mul(cmv.sub(p_mass)));
        ring::lemma_mul_neg(e_scale, y.mul(cmv.sub(p_mass)));
        ring::lemma_distributive(e_scale, cnv.sub(p_num), y.mul(cmv.sub(p_mass)).neg());
        ring::lemma_mul_assoc(e_scale, y, cmv.sub(p_mass));
        ring::lemma_mul(e_scale, y);
        ring::lemma_mul_assoc(y, e_scale, cmv.sub(p_mass));
        assert(e_scale.mul(y.mul(cmv.sub(p_mass))) == y.mul(m1));
        assert(t1 == e_scale.mul(cnv.sub(p_num)).sub(y.mul(m1)));

        ring::lemma_mul(da, y.mul(cmv));
        ring::lemma_mul_neg(da, y.mul(cmv));
        ring::lemma_distributive(da, cnv, y.mul(cmv).neg());
        ring::lemma_mul_assoc(da, y, cmv);
        ring::lemma_mul(da, y);
        ring::lemma_mul_assoc(y, da, cmv);
        assert(da.mul(y.mul(cmv)) == y.mul(m2));
        assert(t2 == da.mul(cnv).sub(y.mul(m2)));

        addition::lemma_add(m1, m2);
        ring::lemma_distributive(y, m1.add(m2), cdm);
        ring::lemma_distributive(y, m1, m2);
        ring::lemma_mul(y, m1);
        ring::lemma_mul(y, m2);
        addition::lemma_add(y.mul(m1), y.mul(m2));
        addition::lemma_neg(y.mul(m1));
        addition::lemma_neg(y.mul(m2));
        addition::lemma_neg_add(y.mul(m1).add(y.mul(m2)), y.mul(cdm));
        addition::lemma_neg_add(y.mul(m1), y.mul(m2));

        let u1 = e_scale.mul(cnv.sub(p_num));
        let u2 = da.mul(cnv);
        let v1 = y.mul(m1).neg();
        let v2 = y.mul(m2).neg();
        let v3 = y.mul(cdm).neg();
        addition::lemma_add(u1, u2);
        addition::lemma_add(v1, v2);
        addition::lemma_add(u1, v1);
        addition::lemma_add(u2, v2);
        addition::lemma_add(cdn, v3);
        lemma_cut_rearrange4(u1.add(u2), cdn, v1.add(v2), v3);
        lemma_cut_rearrange4(u1, u2, v1, v2);
        addition::lemma_add_assoc(t1, t2, t3);
    }

    lemma_cut_mul_abs(e_scale, rk);
    ring::quotient::lemma_abs(rk);
    ring::quotient::lemma_abs(e_scale);
    lemma_point(0real);
    lemma_order(e_scale, Cut::point(0real));
    ring::lemma_mul(e_scale, rk.abs());
    ring::lemma_mul(e_scale, Cut::point(prev_bound));
    ring::lemma_mul_order(rk.abs(), Cut::point(prev_bound), e_scale);
    assert(t1.abs().le(e_scale.mul(Cut::point(prev_bound))));

    ring::quotient::lemma_abs_point(nv);
    ring::quotient::lemma_abs_point(mv);
    ring::quotient::lemma_abs(y);
    lemma_cut_mul_abs(y, cmv);
    ring::lemma_mul_order(y.abs(), Cut::point(1real), cmv.abs());
    ring::lemma_mul_points(1real, mv);
    addition::lemma_neg(y.mul(cmv));
    ring::quotient::lemma_abs(y.mul(cmv));
    lemma_cut_add_abs(cnv, y.mul(cmv).neg(), Cut::point(abs(nv)), Cut::point(mv));
    addition::lemma_add_points(abs(nv), mv);
    lemma_point(abs(nv) + mv);
    lemma_cut_mul_abs(da, diff_nm);
    ring::quotient::lemma_abs(da);
    ring::quotient::lemma_abs(diff_nm);
    ring::lemma_mul(Cut::point(a_err), diff_nm.abs());
    ring::lemma_mul(Cut::point(a_err), Cut::point(abs(nv) + mv));
    ring::lemma_mul_order(da.abs(), Cut::point(a_err), diff_nm.abs());
    ring::lemma_mul_order(diff_nm.abs(), Cut::point(abs(nv) + mv), Cut::point(a_err));
    ring::lemma_mul_points(a_err, abs(nv) + mv);
    lemma_point(a_err * (abs(nv) + mv));

    ring::quotient::lemma_abs_point(dn);
    ring::quotient::lemma_abs_point(dm);
    lemma_cut_mul_abs(y, cdm);
    ring::lemma_mul_order(y.abs(), Cut::point(1real), cdm.abs());
    ring::lemma_mul_points(1real, abs(dm));
    ring::quotient::lemma_abs(y.mul(cdm));
    lemma_cut_add_abs(cdn, y.mul(cdm).neg(), Cut::point(abs(dn)), Cut::point(abs(dm)));
    addition::lemma_add_points(abs(dn), abs(dm));
    lemma_point(abs(dn) + abs(dm));

    lemma_cut_add_abs(t2, t3, Cut::point(a_err * (abs(nv) + mv)), Cut::point(abs(dn) + abs(dm)));
    addition::lemma_add_points(a_err * (abs(nv) + mv), abs(dn) + abs(dm));
    lemma_point(a_err * (abs(nv) + mv) + abs(dn) + abs(dm));
    lemma_cut_add_abs(
        t1,
        t2.add(t3),
        e_scale.mul(Cut::point(prev_bound)),
        Cut::point(a_err * (abs(nv) + mv) + abs(dn) + abs(dm)),
    );
}

/// Rescale step `(t, k, m_prev) -> (t + 1, k, m_new)`: proves `mul.rn(num, alpha)` and
/// `mul.rn(mass, alpha)` non-faulting and preserves `online_acc_inv` with tight `+1/4096` slope.
pub proof fn lemma_online_rescale_step(
    arch: TargetArch,
    seq_len: int,
    t_max: u32,
    dots: Seq<real>,
    scores: Seq<int>,
    active: Seq<bool>,
    v_words: Seq<int>,
    t: int,
    k: int,
    m_prev: int,
    m_new: int,
    alpha: int,
    num: int,
    mass: int,
    mass_ge_one: bool,
)
    requires
        0 < seq_len <= 65536,
        0 <= t < t_max as int <= 64,
        0 <= k <= seq_len,
        dots.len() == seq_len && scores.len() == seq_len && active.len() == seq_len && v_words.len()
            == seq_len,
        exists|j: int| 0 <= j < seq_len && active[j],
        forall|j: int| 0 <= j < seq_len ==> #[trigger] scale::scaled(dots[j], scores[j]),
        forall|j: int|
            0 <= j < seq_len ==> Storage::F32.finite(#[trigger] v_words[j]) && abs(
                Storage::F32.decode(v_words[j]),
            ) <= 1real,
        Storage::F32.finite(m_prev) && Storage::F32.finite(m_new),
        -16real <= Storage::F32.decode(m_prev) <= Storage::F32.decode(m_new) <= 16real,
        Storage::F32.finite(alpha),
        0real <= Storage::F32.decode(alpha) <= 1real + 1real / 1048576real,
        Storage::F32.decode(m_prev) == Storage::F32.decode(m_new) ==> alpha == 0x3f80_0000
            && Storage::F32.decode(alpha) == 1real,
        Cut::point(Storage::F32.decode(alpha)).sub(
            Cut::point(Storage::F32.decode(m_prev) - Storage::F32.decode(m_new)).exp(),
        ).abs().le(Cut::point(Storage::F32.decode(alpha) / 16384real + two(-123))),
        online_acc_inv(
            arch,
            seq_len,
            t_max,
            make_samples(dots, active, v_words),
            t,
            k,
            m_prev,
            num,
            mass,
            mass_ge_one,
        ),
    ensures
        exists|n2: int| #[trigger] mul_rn_f32(arch, num, alpha).allows(n2),
        exists|m2: int| #[trigger] mul_rn_f32(arch, mass, alpha).allows(m2),
        forall|n2: int, m2: int| #[trigger]
            mul_rn_f32(arch, num, alpha).allows(n2) && #[trigger] mul_rn_f32(
                arch,
                mass,
                alpha,
            ).allows(m2) ==> online_acc_inv(
                arch,
                seq_len,
                t_max,
                make_samples(dots, active, v_words),
                t + 1,
                k,
                m_new,
                n2,
                m2,
                mass_ge_one && Storage::F32.decode(m_prev) == Storage::F32.decode(m_new),
            ),
{
    let f32t = Storage::F32;
    let xs = make_samples(dots, active, v_words);
    lemma_f32_overflow_margin();
    let nv = f32t.decode(num);
    let mv = f32t.decode(mass);
    let av = f32t.decode(alpha);
    let cm = 3real / 2real + (t as real) / 1024real + (k as real) / 1048576real;
    let cn = 1real + (t as real) / 1048576real + (k as real) / 2097152real;
    let kr = k as real;
    assert(0real <= cm <= 2real && 0real <= cn <= 17real / 16real);
    assert(mv <= 2real * kr) by (nonlinear_arith)
        requires
            0real <= kr,
            mv <= cm * kr,
            cm <= 2real,
    ;
    assert(mv <= 131_072real);
    let tk = (t + k) as real;
    let s146 = two(-146);
    assert(cn * mv <= (17real / 16real) * mv) by (nonlinear_arith)
        requires
            0real <= mv,
            cn <= 17real / 16real,
    ;
    assert(tk * s146 <= 70000real * s146) by (nonlinear_arith)
        requires
            0real <= tk <= 70000real,
            s146 > 0real,
    ;
    assert(abs(nv) <= 140_000real);
    let av_hi = 1real + 1real / 1048576real;
    assert(abs(nv * av) == abs(nv) * av) by (nonlinear_arith)
        requires
            av >= 0real,
    ;
    assert(abs(nv) * av <= 140_000real * av_hi && mv * av <= 131_072real * av_hi)
        by (nonlinear_arith)
        requires
            0real <= abs(nv) <= 140_000real,
            0real <= mv <= 131_072real,
            0real <= av <= av_hi,
    ;
    assert(0real <= mv * av) by (nonlinear_arith)
        requires
            0real <= mv,
            0real <= av,
    ;
    assert(abs(nv * av) < 150_000real && abs(mv * av) < 150_000real);
    let nw = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, num, alpha);
    let mw = crate::model_proofs::hardware_rounding::binary::lemma_mul_singleton(arch, mass, alpha);
    assert(mul_rn_f32(arch, num, alpha).allows(nw));
    assert(mul_rn_f32(arch, mass, alpha).allows(mw));

    let nv2 = f32t.decode(nw);
    let mv2 = f32t.decode(mw);
    let dn = nv2 - nv * av;
    let dm = mv2 - mv * av;
    lemma_binary_value(f32t, num);
    lemma_binary_value(f32t, mass);
    lemma_binary_value(f32t, alpha);
    let ex_n = rat_mul(binary_value(f32t, num), binary_value(f32t, alpha));
    let ex_m = rat_mul(binary_value(f32t, mass), binary_value(f32t, alpha));
    lemma_rat_mul(binary_value(f32t, num), binary_value(f32t, alpha));
    lemma_rat_mul(binary_value(f32t, mass), binary_value(f32t, alpha));
    lemma_cell_error(nw, ex_n, (num >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
    lemma_cell_error(mw, ex_m, (mass >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
    lemma_distance(nw, ex_n);
    lemma_distance(mw, ex_m);
    assert(abs(nv * av) == abs(nv) * av) by (nonlinear_arith)
        requires
            av >= 0real,
    ;
    assert(abs(dn) <= (abs(nv) * av) / 16777216real + two(-149));
    assert(abs(dm) <= (mv * av) / 16777216real + two(-149));
    assert(mv2 >= 0real) by {
        lemma_zero(false);
        lemma_rn_cell_nearest(mw, 0, ex_m, (mass >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
        lemma_distance(0, ex_m);
    }
    if f32t.decode(m_prev) == f32t.decode(m_new) {
        assert(rat_real(ex_m) == mv) by (nonlinear_arith)
            requires
                rat_real(ex_m) == mv * av,
                av == 1real,
        ;
        lemma_rn_cell_nearest(
            mw,
            mass,
            ex_m,
            (mass >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()),
        );
        lemma_distance(mass, ex_m);
        assert(mv2 == mv);
    }
    let mva = mv * av;
    let s146 = two(-146);
    let s149 = two(-149);
    let cm2 = 3real / 2real + ((t + 1) as real) / 1024real + (k as real) / 1048576real;
    let cn2 = 1real + ((t + 1) as real) / 1048576real + (k as real) / 2097152real;
    if k == 0 {
        assert(mv == 0real) by (nonlinear_arith)
            requires
                0real <= mv <= cm * (k as real),
                k == 0,
        ;
        assert(rat_real(ex_m) == 0real) by (nonlinear_arith)
            requires
                rat_real(ex_m) == mv * av,
                mv == 0real,
        ;
        lemma_zero(false);
        lemma_rn_cell_nearest(mw, 0, ex_m, (mass >= f32t.sign_bit()) != (alpha >= f32t.sign_bit()));
        lemma_distance(0, ex_m);
        assert(mv2 == 0real);
    }
    lemma_rescale_mag_bounds(t, k, mv, mv2, nv, nv2, av, dn, dm, cm, cn);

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
    lemma_point(f32t.decode(m_prev));
    lemma_point(f32t.decode(m_new));
    let m_old = Cut::point(f32t.decode(m_prev));
    let m_cur = Cut::point(f32t.decode(m_new));
    assert forall|j: int| 0 <= j < seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        ring::quotient::lemma_abs_point(f32t.decode(v_words[j]));
        limits::lemma_point_order(abs(f32t.decode(v_words[j])), 1real);
    }
    weighted_range::lemma_fold_bound(xs, 0, seq_len, Cut::point(0real), Cut::point(1real));
    lemma_fold(xs, 0, k, m_old);
    lemma_shift(xs, 0, k, m_old, m_cur);
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk_old = xs.fold(0, k, m_old);
    let diff_m = f32t.decode(m_prev) - f32t.decode(m_new);
    lemma_point(diff_m);
    addition::lemma_add_points(f32t.decode(m_new), 0real);
    addition::lemma_add_points(f32t.decode(m_prev), -f32t.decode(m_new));
    addition::lemma_neg(m_cur);
    assert(m_old.sub(m_cur) == Cut::point(diff_m));
    let e_scale = Cut::point(diff_m).exp();
    verimath_check::model_proofs::analysis::exponential::lemma_exp(Cut::point(diff_m));
    verimath_check::model_proofs::analysis::exponential::lemma_exp_zero();
    limits::lemma_point_order(diff_m, 0real);
    verimath_check::model_proofs::analysis::exponential::lemma_exp_order(
        Cut::point(diff_m),
        Cut::point(0real),
    );
    let eps = 6real / 1024real + (t as real) / 4096real + (k as real) / 2097152real;
    let del = ((t + k) as real) / 1048576real;
    let a_err = av / 16384real + two(-123);
    let prev_b = err_at_online(t, k, mv);
    assert(0real <= eps && 0real <= del && 0real <= a_err);
    assert(0real <= eps * mv) by (nonlinear_arith)
        requires
            0real <= eps,
            0real <= mv,
    ;
    assert(prev_b >= 0real);
    lemma_rescale_algebra(
        y,
        nv,
        mv,
        nv2,
        mv2,
        pk_old.numerator,
        pk_old.mass,
        e_scale,
        av,
        dn,
        dm,
        prev_b,
        a_err,
    );

    assert(e_scale.le(Cut::point(av + a_err))) by {
        lemma_point(av);
        lemma_point(a_err);
        lemma_point(av + a_err);
        lemma_cut_abs_symmetric(Cut::point(av), e_scale);
        addition::lemma_sub(e_scale, Cut::point(av));
        ring::quotient::lemma_abs(e_scale.sub(Cut::point(av)));
        lemma_order(e_scale.sub(Cut::point(av)), Cut::point(0real));
        addition::lemma_add_order(e_scale.sub(Cut::point(av)), Cut::point(a_err), Cut::point(av));
        addition::lemma_add_points(a_err, av);
    }
    let rhs_real = eps * mv * (av + a_err) + del + a_err * (abs(nv) + mv) + abs(dn) + abs(dm);
    assert(0real <= eps * mv && (av + a_err) * (eps * mv) == eps * mv * (av + a_err))
        by (nonlinear_arith)
        requires
            0real <= eps,
            0real <= mv,
    ;
    assert(e_scale.mul(Cut::point(prev_b)).le(Cut::point(eps * mv * (av + a_err) + del))) by {
        assert(prev_b == eps * mv + del);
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
    lemma_rescale_budget_arith(t, k, mv, mv2, nv, av, a_err, dn, dm, cn);
    let tail = a_err * (abs(nv) + mv) + abs(dn) + abs(dm);
    lemma_point(prev_b);
    ring::lemma_mul(e_scale, Cut::point(prev_b));
    lemma_point(eps * mv * (av + a_err) + del);
    lemma_point(tail);
    lemma_point(rhs_real);
    lemma_point(err_at_online(t + 1, k, mv2));
    addition::lemma_add_order(
        e_scale.mul(Cut::point(prev_b)),
        Cut::point(eps * mv * (av + a_err) + del),
        Cut::point(tail),
    );
    addition::lemma_add_points(eps * mv * (av + a_err) + del, tail);
    limits::lemma_point_order(rhs_real, err_at_online(t + 1, k, mv2));

    assert forall|n2: int, m2: int| #[trigger]
        mul_rn_f32(arch, num, alpha).allows(n2) && #[trigger] mul_rn_f32(arch, mass, alpha).allows(
            m2,
        ) implies online_acc_inv(
        arch,
        seq_len,
        t_max,
        xs,
        t + 1,
        k,
        m_new,
        n2,
        m2,
        mass_ge_one && f32t.decode(m_prev) == f32t.decode(m_new),
    ) by {
        assert(n2 == nw && m2 == mw);
    }
}

} // verus!
