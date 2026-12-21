//! Stage-1 BF16 tensor-core inner-product chain (`d_head in {64, 128}`) and
//! `InvSqrt { n: d_head }` scaling error bounds yielding `tc_scaled_score`.
use super::error_s1_const::*;
use super::types::*;
use crate::model_proofs::hardware_inner_product::scale as hw_scale;
use crate::model_proofs::hardware_rounding::binary as hw_bin;
use crate::tiled::tc_step::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Per-element Stage-1 exact BF16 product cut `Q[i] * K[i]`.
pub open spec fn s1_prod_cut(q: Seq<u16>, k: Seq<u16>) -> spec_fn(int) -> Cut {
    |i: int|
        Cut::point(Storage::Bf16.decode(q[i] as int)).mul(
            Cut::point(Storage::Bf16.decode(k[i] as int)),
        )
}

/// Opaque validity predicate for an `n`-step Stage-1 `Bf16Dot` chain.
#[verifier::opaque]
pub open spec fn s1_chain_valid(
    arch: TargetArch,
    d_head: u32,
    ch: TcStage1DotChain,
    n: nat,
) -> bool {
    &&& (d_head == 64 || d_head == 128)
    &&& n <= (d_head / 16) as nat
    &&& ch.q.len() >= 16 * n && ch.k.len() >= 16 * n
    &&& ch.dots.len() >= n && ch.words.len() >= n + 1 && ch.choices.len() >= n
    &&& ch.words[0] == 0u32
    &&& (forall|i: int|
        #![trigger ch.q[i]]
        #![trigger ch.k[i]]
        0 <= i < (16 * n) as int ==> {
            let qa = ch.q[i] as int;
            let kb = ch.k[i] as int;
            &&& Storage::Bf16.finite(qa) && abs(Storage::Bf16.decode(qa)) <= 1real
            &&& Storage::Bf16.finite(kb) && abs(Storage::Bf16.decode(kb)) <= 1real
        })
    &&& (forall|s: int|
        0 <= s < n as int ==> {
            let dot = #[trigger] ch.dots[s];
            &&& dot.a.len() == 16 && dot.b.len() == 16
            &&& dot.c == ch.words[s]
            &&& (forall|j: int|
                #![trigger dot.a[j]]
                #![trigger dot.b[j]]
                0 <= j < 16 ==> dot.a[j] == ch.q[16 * s + j] && dot.b[j] == ch.k[16 * s + j])
            &&& resolve_bf16_dot(dot, arch, ch.choices[s]) == Some(ch.words[s + 1])
        })
}

/// Inductive Stage-1 `Bf16Dot` chain (`n <= d_head / 16` steps of width 16) via
/// `tc_step::lemma_tc_ktile_accum_step`.
pub proof fn lemma_s1_dot_chain(
    arch: TargetArch,
    d_head: u32,
    ch: TcStage1DotChain,
    n: nat,
) -> (exact_dot: real)
    requires
        s1_chain_valid(arch, d_head, ch, n),
    ensures
        Storage::F32.finite(ch.words[n as int] as int),
        abs(exact_dot) <= (16 * n) as real,
        abs(Storage::F32.decode(ch.words[n as int] as int) - exact_dot) <= (n as real) / 8192real,
        quantity::sum_cuts(16 * n, s1_prod_cut(ch.q, ch.k)) == Cut::point(exact_dot),
    decreases n,
{
    reveal(s1_chain_valid);
    let pf = s1_prod_cut(ch.q, ch.k);
    if n == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
        0real
    } else {
        let nm1 = (n - 1) as nat;
        assert(s1_chain_valid(arch, d_head, ch, nm1)) by {
            assert forall|i: int|
                #![trigger ch.q[i]]
                #![trigger ch.k[i]]
                0 <= i < (16 * nm1) as int implies {
                let qa = ch.q[i] as int;
                let kb = ch.k[i] as int;
                &&& Storage::Bf16.finite(qa) && abs(Storage::Bf16.decode(qa)) <= 1real
                &&& Storage::Bf16.finite(kb) && abs(Storage::Bf16.decode(kb)) <= 1real
            } by {
                assert(0 <= i < (16 * n) as int);
            }
            assert forall|s: int| 0 <= s < nm1 as int implies {
                let dot = #[trigger] ch.dots[s];
                &&& dot.a.len() == 16 && dot.b.len() == 16
                &&& dot.c == ch.words[s]
                &&& (forall|j: int|
                    #![trigger dot.a[j]]
                    #![trigger dot.b[j]]
                    0 <= j < 16 ==> dot.a[j] == ch.q[16 * s + j] && dot.b[j] == ch.k[16 * s + j])
                &&& resolve_bf16_dot(dot, arch, ch.choices[s]) == Some(ch.words[s + 1])
            } by {
                assert(0 <= s < n as int);
            }
        }
        let prev_exact = lemma_s1_dot_chain(arch, d_head, ch, nm1);
        lemma_s1_dot_plan_sound(arch, d_head);
        let ac = s1_acc_ctx(arch, d_head);
        lemma_dy_scale(ac.err.block_mag);
        lemma_dy_scale(ac.err.eps_step);
        lemma_dy_scale(ac.bound_a);
        lemma_dy_scale(ac.bound_b);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real && two(-13) == 1real / 8192real) by (compute);
        let dot = ch.dots[nm1 as int];
        let step_pf = |j: int| pf(16 * (nm1 as int) + j);
        assert forall|j: int|
            #![trigger step_pf(j)]
            #![trigger dot.a[j]]
            #![trigger dot.b[j]]
            0 <= j < 16 implies {
            let av = Storage::Bf16.decode(dot.a[j] as int);
            let bv = Storage::Bf16.decode(dot.b[j] as int);
            &&& Storage::Bf16.finite(dot.a[j] as int)
            &&& Storage::Bf16.finite(dot.b[j] as int)
            &&& abs(av) <= real_dy(ac.bound_a)
            &&& abs(bv) <= real_dy(ac.bound_b)
            &&& step_pf(j) == Cut::point(av).mul(Cut::point(bv))
        } by {
            let idx = 16 * (nm1 as int) + j;
            assert(ch.dots[nm1 as int] == dot);
            assert(dot.a[j] == ch.q[idx] && dot.b[j] == ch.k[idx]);
        }
        let (next_w, next_exact) = lemma_tc_ktile_accum_step(
            ac,
            dot,
            nm1,
            prev_exact,
            step_pf,
            ch.choices[nm1 as int],
        );
        assert(next_w == ch.words[n as int]);
        assert forall|i: int| 0 <= i < (16 * n) as int implies (#[trigger] pf(i)).wf() by {
            lemma_point(Storage::Bf16.decode(ch.q[i] as int));
            lemma_point(Storage::Bf16.decode(ch.k[i] as int));
            ring::lemma_mul(
                Cut::point(Storage::Bf16.decode(ch.q[i] as int)),
                Cut::point(Storage::Bf16.decode(ch.k[i] as int)),
            );
        }
        lemma_sum_cuts_split(16 * nm1, 16, pf);
        assert(16 * nm1 + 16 == 16 * n);
        assert(quantity::sum_cuts(16, |j: int| pf(((16 * nm1) as int) + j)) == quantity::sum_cuts(
            16,
            step_pf,
        ));
        next_exact
    }
}

/// Stage-1 scaling `mul_rn_f32(_, InvSqrt { n: d_head })` yielding finite score in `(-12, 12)`
/// (hence `[-16, 16]`) with error `< 1/4096` for both `d_head = 64` and `d_head = 128`.
pub proof fn lemma_s1_scale_score(
    arch: TargetArch,
    d_head: u32,
    dot_word: int,
    exact_dot: real,
) -> (score_word: int)
    requires
        d_head == 64 || d_head == 128,
        Storage::F32.finite(dot_word),
        abs(exact_dot) <= d_head as real,
        abs(Storage::F32.decode(dot_word) - exact_dot) <= (d_head as real) / 131072real,
    ensures
        mul_rn_f32(arch, dot_word, inv_sqrt_f32_word(d_head)) == ScalarResult::Finite(
            set![score_word],
        ),
        tc_scaled_score(d_head, exact_dot, score_word),
        -16real <= Storage::F32.decode(score_word) <= 16real,
        d_head == 128 ==> scale::scaled(exact_dot, score_word),
        Cut::point(Storage::F32.decode(score_word)).sub(
            scaled_score_ideal(d_head, exact_dot),
        ).abs().le(Cut::point(1real / 4096real)),
{
    let t = Storage::F32;
    let b = inv_sqrt_f32_word(d_head);
    lemma_inv_sqrt_word(d_head);
    reveal(vstd::arithmetic::power::pow);
    assert(12real < two(128) - two(103) && two(-149) < 1real / 1000000real) by (compute);
    let exact_mul = t.decode(dot_word) * t.decode(b);
    assert(abs(exact_mul) < 12real) by (nonlinear_arith)
        requires
            d_head == 64 || d_head == 128,
            abs(exact_dot) <= d_head as real,
            abs(t.decode(dot_word) - exact_dot) <= (d_head as real) / 131072real,
            d_head == 64 ==> t.decode(b) == 1real / 8real,
            d_head == 128 ==> t.decode(b) == 23726566real / 268435456real,
            exact_mul == t.decode(dot_word) * t.decode(b),
    ;
    let y = hw_bin::lemma_mul_singleton(arch, dot_word, b);
    lemma_cell_error(
        y,
        rat_mul(binary_value(t, dot_word), binary_value(t, b)),
        (dot_word >= t.sign_bit()) != (b >= t.sign_bit()),
    );
    let v = t.decode(y);
    assert(abs(v - exact_mul) <= 1real / 1000000real);
    let ideal = scaled_score_ideal(d_head, exact_dot);
    if d_head == 128 {
        assert(abs(v - exact_dot * (23726566real / 268435456real)) <= 1real / 8000real)
            by (nonlinear_arith)
            requires
                abs(v - exact_mul) <= 1real / 1000000real,
                exact_mul == t.decode(dot_word) * (23726566real / 268435456real),
                abs(t.decode(dot_word) - exact_dot) <= 128real / 131072real,
        ;
        hw_scale::signed(exact_dot, v);
        assert(scale::scaled(exact_dot, y));
    } else {
        lemma_point(exact_dot);
        lemma_point(1real / 8real);
        ring::lemma_mul_points(exact_dot, 1real / 8real);
        assert(ideal == Cut::point(exact_dot / 8real));
        lemma_point(exact_dot / 8real);
        assert(-12real < v < 12real && abs(v - exact_dot / 8real) < 1real / 4096real)
            by (nonlinear_arith)
            requires
                abs(exact_dot) <= 64real,
                abs(t.decode(dot_word) - exact_dot) <= 64real / 131072real,
                exact_mul == t.decode(dot_word) * (1real / 8real),
                abs(v - exact_mul) <= 1real / 1000000real,
        ;
        assert(ideal.above(v - 1real / 4096real) && ideal.below(v + 1real / 4096real)) by {
            let mid = ((exact_dot / 8real) + (v + 1real / 4096real)) / 2real;
            assert(mid < v + 1real / 4096real && !ideal.above(mid));
        }
    }
    assert(Cut::point(v).sub(ideal).abs().le(Cut::point(1real / 4096real))) by {
        let gap = 1real / 4096real;
        lemma_point(v);
        lemma_point(gap);
        lemma_point(-gap);
        lemma_point(v - gap);
        lemma_point(v + gap);
        limits::lemma_endpoints(ideal, v - gap);
        limits::lemma_endpoints(ideal, v + gap);
        addition::lemma_sub(ideal, Cut::point(v));
        addition::lemma_sub(Cut::point(v), ideal);
        addition::lemma_add_points(-gap, v);
        addition::lemma_add_points(gap, v);
        addition::lemma_add_order(Cut::point(-gap), ideal.sub(Cut::point(v)), Cut::point(v));
        addition::lemma_add_order(ideal.sub(Cut::point(v)), Cut::point(gap), Cut::point(v));
        addition::lemma_neg(ideal.sub(Cut::point(v)));
        addition::lemma_neg_order(ideal.sub(Cut::point(v)), gap);
        limits::lemma_endpoints(ideal.sub(Cut::point(v)), -gap);
        limits::lemma_endpoints(ideal.sub(Cut::point(v)).neg(), gap);
        addition::lemma_neg(Cut::point(v));
        addition::lemma_neg(ideal);
        addition::lemma_neg_add(ideal, Cut::point(v).neg());
        addition::lemma_add(ideal.neg(), Cut::point(v));
        ring::quotient::lemma_abs(ideal.sub(Cut::point(v)));
    }
    y
}

/// End-to-end Stage-1 theorem: `d_head / 16` BF16 tensor-core dot steps followed by
/// `mul_rn_f32(_, InvSqrt { n: d_head })` yield a finite scaled score in `(-12, 12)`
/// within `1 / 4096` of `exact_dot / sqrt(d_head)`.
pub proof fn lemma_s1_dot_and_scale(arch: TargetArch, d_head: u32, ch: TcStage1DotChain) -> (out: (
    int,
    real,
))
    requires
        s1_chain_valid(arch, d_head, ch, (d_head / 16) as nat),
    ensures
        ({
            let (score_word, exact_dot) = out;
            let dot_word = ch.words[(d_head / 16) as int] as int;
            &&& Storage::F32.finite(dot_word)
            &&& abs(exact_dot) <= d_head as real
            &&& quantity::sum_cuts(d_head as nat, s1_prod_cut(ch.q, ch.k)) == Cut::point(exact_dot)
            &&& mul_rn_f32(arch, dot_word, inv_sqrt_f32_word(d_head)) == ScalarResult::Finite(
                set![score_word],
            )
            &&& tc_scaled_score(d_head, exact_dot, score_word)
            &&& -16real <= Storage::F32.decode(score_word) <= 16real
            &&& d_head == 128 ==> scale::scaled(exact_dot, score_word)
            &&& Cut::point(Storage::F32.decode(score_word)).sub(
                scaled_score_ideal(d_head, exact_dot),
            ).abs().le(Cut::point(1real / 4096real))
        }),
{
    reveal(s1_chain_valid);
    let n = (d_head / 16) as nat;
    let exact_dot = lemma_s1_dot_chain(arch, d_head, ch, n);
    let dot_word = ch.words[n as int] as int;
    assert(16 * n == d_head as nat);
    assert((n as real) / 8192real == (d_head as real) / 131072real);
    let score_word = lemma_s1_scale_score(arch, d_head, dot_word, exact_dot);
    (score_word, exact_dot)
}

} // verus!
