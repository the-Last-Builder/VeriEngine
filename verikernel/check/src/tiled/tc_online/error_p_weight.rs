//! BF16 weight conversion accuracy (`lemma_bf16_weight_from_ex2`) and unified
//! F32/BF16-mass weight validity predicate (`tc_bf16_weight_pair_ok`).
use super::error_p_cut::*;
use super::error_p_ex2::*;
use super::error_p_hw::*;
use super::types::*;
use crate::model_proofs::hardware_packed as hw_pk_proofs;
use verikernel_model::hardware::scalar::envelope::shift::drift as shift_drift;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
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

/// Bundled input for `lemma_bf16_weight_from_ex2`.
pub ghost struct TcEx2WeightIn {
    pub d_head: u32,
    pub m_word: int,
    pub dot: real,
    pub score_word: int,
    pub active: bool,
    pub p_f32: int,
}

/// Unified per-key `(p_bf16, mass_w)` weight validity predicate covering BOTH:
/// - F32-mass accumulation (`mass_w = p_f32`), and
/// - BF16-mass accumulation (`mass_w = (p_bf16 as int) * 65536`).
pub open spec fn tc_bf16_weight_pair_ok(
    rv: TcStage1RowVecs,
    j: int,
    m_word: int,
    pb: u16,
    mw: int,
) -> bool {
    let f32t = Storage::F32;
    let bf16t = Storage::Bf16;
    if rv.base.active[j] {
        let pv = bf16t.decode(pb as int);
        let mv = f32t.decode(mw);
        let e = scaled_score_ideal(rv.d_head, rv.base.dots[j]).sub(
            Cut::point(f32t.decode(m_word)),
        ).exp();
        &&& f32t.decode(rv.base.scores[j]) <= f32t.decode(m_word)
        &&& bf16t.finite(pb as int) && 0real <= pv <= 129real / 128real
        &&& f32t.finite(mw) && 0real <= mv <= 129real / 128real
        &&& pv <= (257real / 256real) * mv + two(-134)
        &&& (f32t.decode(rv.base.scores[j]) == f32t.decode(m_word) ==> pv == 1real && mv == 1real)
        &&& exists|d_me: real|
            {
                &&& d_me >= 0real
                &&& Cut::point(mv).sub(e).abs().le(#[trigger] Cut::point(d_me))
                &&& abs(pv - mv) + 2real * d_me <= (15real / 1024real) * mv + 12real / 16777216real
            }
    } else {
        pb == 0u16 && mw == 0
    }
}

/// Isolates the BF16 cast error and Cut triangle bound for one active `ex2` weight.
proof fn lemma_bf16_cast_active_bound(arch: TargetArch, inp: TcEx2WeightIn, pb: int, e: Cut)
    requires
        Storage::F32.finite(inp.p_f32),
        0real <= Storage::F32.decode(inp.p_f32) <= 129real / 128real,
        Storage::Bf16.finite(pb) && 0real <= Storage::Bf16.decode(pb) <= 129real / 128real,
        hw_packed::rounded(arch, inp.p_f32, pb),
        e.wf() && e.above(0real),
        Cut::point(Storage::F32.decode(inp.p_f32)).sub(e).abs().le(
            Cut::point((3real / 1024real) * Storage::F32.decode(inp.p_f32) + 1real / 4194304real),
        ),
    ensures
        ({
            let pv = Storage::Bf16.decode(pb);
            let fv = Storage::F32.decode(inp.p_f32);
            &&& abs(pv - fv) <= fv / 256real + two(-134)
            &&& pv <= (257real / 256real) * fv + two(-134)
            &&& Cut::point(pv).sub(e).abs().le(
                Cut::point((29real / 4096real) * pv + 5real / 16777216real),
            )
        }),
{
    let t = Storage::F32;
    let fv = t.decode(inp.p_f32);
    let pv = Storage::Bf16.decode(pb);
    lemma_tc_hw_bounds(arch);
    let h = spec_hw_profile(arch);
    let x = binary_value(t, inp.p_f32);
    let y_rat = binary_value(Storage::Bf16, pb);
    lemma_binary_value(t, inp.p_f32);
    lemma_binary_value(Storage::Bf16, pb);
    lemma_dy_to_rat_def(h.bf16_cast_rel);
    lemma_dy_to_rat_def(h.bf16_cast_abs);
    lemma_rat_sub(y_rat, x);
    lemma_rat_abs(rat_sub(y_rat, x));
    lemma_rat_abs(x);
    lemma_rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x));
    lemma_rat_add(rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x)), dy_to_rat(h.bf16_cast_abs));
    lemma_rat_compare(
        rat_abs(rat_sub(y_rat, x)),
        rat_add(rat_mul(dy_to_rat(h.bf16_cast_rel), rat_abs(x)), dy_to_rat(h.bf16_cast_abs)),
    );
    assert(abs(pv - fv) <= fv / 256real + two(-134) && pv <= (257real / 256real) * fv + two(-134))
        by (nonlinear_arith)
        requires
            0real <= fv && 0real <= pv,
            abs(pv - fv) <= real_dy(h.bf16_cast_rel) * abs(fv) + real_dy(h.bf16_cast_abs),
            real_dy(h.bf16_cast_rel) == 1real / 256real && real_dy(h.bf16_cast_abs) == two(-134),
    ;
    let b_cast = fv / 256real + two(-134);
    let b_ex2 = (3real / 1024real) * fv + 1real / 4194304real;
    lemma_point(pv);
    lemma_point(fv);
    lemma_point(b_cast);
    lemma_point(b_ex2);
    addition::lemma_add_points(fv, 0real);
    addition::lemma_add_points(pv, -fv);
    ring::quotient::lemma_abs_point(pv - fv);
    limits::lemma_point_order(abs(pv - fv), b_cast);
    lemma_tc_cut_triangle(Cut::point(pv), Cut::point(fv), e, Cut::point(b_cast), Cut::point(b_ex2));
    addition::lemma_add_points(b_cast, b_ex2);
    let tot = (29real / 4096real) * pv + 5real / 16777216real;
    assert(b_cast + b_ex2 <= tot) by (nonlinear_arith)
        requires
            0real <= fv && 0real <= pv,
            abs(pv - fv) <= fv / 256real + two(-134),
            b_cast == fv / 256real + two(-134),
            b_ex2 == (3real / 1024real) * fv + 1real / 4194304real,
            tot == (29real / 4096real) * pv + 5real / 16777216real,
            0real < two(-134) < 1real / 1000000000000000real,
    ;
    lemma_point(tot);
    limits::lemma_point_order(b_cast + b_ex2, tot);
}

/// Proves `p_bf16 = cvt_rn_bf16_f32(p_f32)` from `p_f32 = ex2_approx_ftz((score - m) * log2_e)`
/// yields finite BF16 in `[0, 129/128]`, exact `1.0` when `score == m`, exact `0.0` when masked,
/// and bounded Cut error `<= (29/4096) * decode(p_bf16) + 5/16777216`.
pub proof fn lemma_bf16_weight_from_ex2(arch: TargetArch, inp: TcEx2WeightIn)
    requires
        Storage::F32.finite(inp.m_word) && -16real <= Storage::F32.decode(inp.m_word) <= 16real,
        inp.active ==> {
            &&& tc_scaled_score(inp.d_head, inp.dot, inp.score_word)
            &&& Storage::F32.decode(inp.score_word) <= Storage::F32.decode(inp.m_word)
            &&& exists|d: int, a: int| #[trigger]
                sub_rn_f32(arch, inp.score_word, inp.m_word).allows(d) && #[trigger] mul_rn_f32(
                    arch,
                    d,
                    shift_drift::log2_e_word(),
                ).allows(a) && ex2_approx_ftz_f32(arch, a).allows(inp.p_f32)
        },
        !inp.active ==> inp.p_f32 == 0,
    ensures
        hw_packed::castable(inp.p_f32),
        exists|pb: int| #[trigger] cvt_rn_bf16_f32(arch, inp.p_f32).allows(pb),
        forall|pb: int| #[trigger]
            cvt_rn_bf16_f32(arch, inp.p_f32).allows(pb) ==> {
                let pv = Storage::Bf16.decode(pb);
                let fv = Storage::F32.decode(inp.p_f32);
                &&& Storage::Bf16.finite(pb) && 0 <= pb < 32768
                &&& 0real <= pv <= 129real / 128real
                &&& (!inp.active ==> pb == 0 && pv == 0real)
                &&& (inp.active ==> {
                    let e = scaled_score_ideal(inp.d_head, inp.dot).sub(
                        Cut::point(Storage::F32.decode(inp.m_word)),
                    ).exp();
                    &&& (Storage::F32.decode(inp.score_word) == Storage::F32.decode(inp.m_word)
                        ==> pb == 0x3f80 && pv == 1real)
                    &&& abs(pv - fv) <= fv / 256real + two(-134)
                    &&& pv <= (257real / 256real) * fv + two(-134)
                    &&& Cut::point(pv).sub(e).abs().le(
                        Cut::point((29real / 4096real) * pv + 5real / 16777216real),
                    )
                })
            },
{
    let t = Storage::F32;
    lemma_tc_hw_bounds(arch);
    if inp.active {
        let (d0, a0) = lemma_tc_weight_f32_from_ex2(
            arch,
            inp.d_head,
            inp.m_word,
            inp.dot,
            inp.score_word,
        );
        let (d, a) = choose|d: int, a: int|
            sub_rn_f32(arch, inp.score_word, inp.m_word).allows(d) && mul_rn_f32(
                arch,
                d,
                shift_drift::log2_e_word(),
            ).allows(a) && ex2_approx_ftz_f32(arch, a).allows(inp.p_f32);
        assert(d == d0 && a == a0 && ex2_approx_ftz_f32(arch, a0).allows(inp.p_f32));
    }
    let fv = t.decode(inp.p_f32);
    lemma_layout(0);
    assert(0real <= fv <= 129real / 128real && 0 <= inp.p_f32 < t.sign_bit());
    assert(Storage::Bf16.castable(fv)) by {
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
    let pair = hw_pk_proofs::lemma_packed_exists(arch, inp.p_f32, inp.p_f32);
    assert(cvt_rn_bf16_f32(arch, inp.p_f32).allows(pair % 65536));
    vstd::set_lib::lemma_int_range(0, 65536);
    assert forall|pb: int| #[trigger] cvt_rn_bf16_f32(arch, inp.p_f32).allows(pb) implies {
        let pv = Storage::Bf16.decode(pb);
        &&& Storage::Bf16.finite(pb) && 0 <= pb < 32768
        &&& 0real <= pv <= 129real / 128real
        &&& (!inp.active ==> pb == 0 && pv == 0real)
        &&& (inp.active ==> {
            let e = scaled_score_ideal(inp.d_head, inp.dot).sub(
                Cut::point(t.decode(inp.m_word)),
            ).exp();
            &&& (t.decode(inp.score_word) == t.decode(inp.m_word) ==> pb == 0x3f80 && pv == 1real)
            &&& abs(pv - fv) <= fv / 256real + two(-134)
            &&& pv <= (257real / 256real) * fv + two(-134)
            &&& Cut::point(pv).sub(e).abs().le(
                Cut::point((29real / 4096real) * pv + 5real / 16777216real),
            )
        })
    } by {
        assert(hw_packed::rounded(arch, inp.p_f32, pb));
        let x = binary_value(t, inp.p_f32);
        let y_rat = binary_value(Storage::Bf16, pb);
        lemma_binary_value(t, inp.p_f32);
        lemma_binary_value(Storage::Bf16, pb);
        hw_pk_proofs::layout(pb);
        hw_pk_proofs::significand(pb);
        assert(x.num >= 0) by (nonlinear_arith)
            requires
                rat_real(x) == fv && fv >= 0real && x.den > 0,
        ;
        if pb > 0x3f81 {
            hw_pk_proofs::layout(pb - 1);
            hw_pk_proofs::adjacent(pb - 1);
            if pb - 1 > 0x3f81 {
                hw_pk_proofs::magnitude_order(0x3f81, pb - 1);
            }
            hw_pk_proofs::distance_to(pb, x);
            hw_pk_proofs::distance_to(pb - 1, x);
            lemma_rat_compare(hw_pk_proofs::err(pb, x), hw_pk_proofs::err(pb - 1, x));
            assert(false);
        }
        if pb < 0x3f81 {
            hw_pk_proofs::magnitude_order(pb, 0x3f81);
        }
        let pv = Storage::Bf16.decode(pb);
        if !inp.active {
            hw_pk_proofs::lemma_exact(arch, inp.p_f32, pb, 0);
            if pb > 0 {
                hw_pk_proofs::magnitude_order(0, pb);
            }
        } else {
            if t.decode(inp.score_word) == t.decode(inp.m_word) {
                hw_pk_proofs::lemma_exact(arch, inp.p_f32, pb, 0x3f80);
                if pb < 0x3f80 {
                    hw_pk_proofs::magnitude_order(pb, 0x3f80);
                } else if pb > 0x3f80 {
                    hw_pk_proofs::magnitude_order(0x3f80, pb);
                }
            }
            let e = scaled_score_ideal(inp.d_head, inp.dot).sub(
                Cut::point(t.decode(inp.m_word)),
            ).exp();
            lemma_bf16_cast_active_bound(arch, inp, pb, e);
        }
    }
}

/// Bridge: any `p_bf16` from `lemma_bf16_weight_from_ex2` satisfies `tc_bf16_weight_pair_ok`
/// for BOTH F32-mass (`mass_w = p_f32`) AND widened BF16-mass (`mass_w = p_bf16 * 65536`).
pub proof fn lemma_bf16_weight_pair_bridge(
    rv: TcStage1RowVecs,
    j: int,
    m_word: int,
    p_f32: int,
    p_bf16: u16,
)
    requires
        rv.valid(),
        0 <= j < rv.base.seq_len,
        Storage::F32.finite(m_word) && -16real <= Storage::F32.decode(m_word) <= 16real,
        rv.base.active[j] ==> {
            &&& Storage::F32.decode(rv.base.scores[j]) <= Storage::F32.decode(m_word)
            &&& exists|d: int, a: int| #[trigger]
                sub_rn_f32(rv.base.arch, rv.base.scores[j], m_word).allows(d)
                    && #[trigger] mul_rn_f32(rv.base.arch, d, shift_drift::log2_e_word()).allows(a)
                    && ex2_approx_ftz_f32(rv.base.arch, a).allows(p_f32)
        },
        !rv.base.active[j] ==> p_f32 == 0,
        cvt_rn_bf16_f32(rv.base.arch, p_f32).allows(p_bf16 as int),
    ensures
        tc_bf16_weight_pair_ok(rv, j, m_word, p_bf16, p_f32),
        Storage::F32.finite((p_bf16 as int) * 65536) && Storage::F32.decode((p_bf16 as int) * 65536)
            == Storage::Bf16.decode(p_bf16 as int) ==> tc_bf16_weight_pair_ok(
            rv,
            j,
            m_word,
            p_bf16,
            (p_bf16 as int) * 65536,
        ),
{
    reveal(TcStage1RowVecs::valid);
    lemma_tc_hw_bounds(rv.base.arch);
    let inp = TcEx2WeightIn {
        d_head: rv.d_head,
        m_word,
        dot: rv.base.dots[j],
        score_word: rv.base.scores[j],
        active: rv.base.active[j],
        p_f32,
    };
    lemma_bf16_weight_from_ex2(rv.base.arch, inp);
    if rv.base.active[j] {
        let (d0, a0) = lemma_tc_weight_f32_from_ex2(
            rv.base.arch,
            rv.d_head,
            m_word,
            rv.base.dots[j],
            rv.base.scores[j],
        );
        let (d, a) = choose|d: int, a: int|
            sub_rn_f32(rv.base.arch, rv.base.scores[j], m_word).allows(d) && mul_rn_f32(
                rv.base.arch,
                d,
                shift_drift::log2_e_word(),
            ).allows(a) && ex2_approx_ftz_f32(rv.base.arch, a).allows(p_f32);
        assert(d == d0 && a == a0 && ex2_approx_ftz_f32(rv.base.arch, a0).allows(p_f32));
        let fv = Storage::F32.decode(p_f32);
        let pv = Storage::Bf16.decode(p_bf16 as int);
        let e = scaled_score_ideal(rv.d_head, rv.base.dots[j]).sub(
            Cut::point(Storage::F32.decode(m_word)),
        ).exp();
        let d_me1 = (3real / 1024real) * fv + 1real / 4194304real;
        assert(Cut::point(fv).sub(e).abs().le(Cut::point(d_me1)));
        assert(abs(pv - fv) + 2real * d_me1 <= (15real / 1024real) * fv + 12real / 16777216real);
        if Storage::F32.finite((p_bf16 as int) * 65536) && Storage::F32.decode(
            (p_bf16 as int) * 65536,
        ) == pv {
            let d_me2 = (29real / 4096real) * pv + 5real / 16777216real;
            assert(Cut::point(pv).sub(e).abs().le(Cut::point(d_me2)));
            assert(abs(pv - pv) + 2real * d_me2 <= (15real / 1024real) * pv + 12real
                / 16777216real);
        }
    }
}

} // verus!
