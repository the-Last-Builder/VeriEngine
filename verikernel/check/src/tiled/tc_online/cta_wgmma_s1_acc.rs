//! Select the prior Stage-1 accumulator and its ideal value.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::error_s1::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use crate::tiled::tc_step::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::ring::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_f32_zero_val()
    ensures
        Storage::F32.finite(0) && Storage::F32.decode(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

/// Pure numerical Stage-1 accumulation step (ZERO `CtaState` or `tc_inv_*` in scope).
pub(super) proof fn lemma_s1_cell_accum_core(
    ctx: TcCtaCtx,
    row_j: (int, int),
    step: int,
    prev: TcStage1DotChain,
    choice: u32,
) -> (ch2: TcStage1DotChain)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= step < (4 * ctx.geo().d_halves) as int,
        0 <= row_j.0 < ctx.geo().seq_len as int && 0 <= row_j.1 < ctx.geo().seq_len as int,
        step > 0 ==> s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, prev, step as nat) && (
        forall|d: int|
            #![trigger prev.q[d]]
            #![trigger prev.k[d]]
            0 <= d < 16 * step ==> prev.q[d] == ctx.q_half(row_j.0, d) && prev.k[d] == ctx.k_half(
                row_j.1,
                d,
            )),
    ensures
        ({
            let a_seq = Seq::new(16nat, |k: int| ctx.q_half(row_j.0, 16 * step + k));
            let b_seq = Seq::new(16nat, |k: int| ctx.k_half(row_j.1, 16 * step + k));
            let dot = Bf16Dot {
                a: a_seq,
                b: b_seq,
                c: if step == 0 {
                    0u32
                } else {
                    prev.words[step]
                },
            };
            let out_w = resolve_bf16_dot(dot, ctx.l.target_arch, choice)->Some_0;
            let q2 = Seq::new(ctx.geo().feat_dim as nat, |d: int| ctx.q_half(row_j.0, d));
            let k2 = Seq::new(ctx.geo().feat_dim as nat, |d: int| ctx.k_half(row_j.1, d));
            let prev_id = if step == 0 {
                Cut::point(0real)
            } else {
                quantity::sum_cuts((16 * step) as nat, s1_prod_cut(prev.q, prev.k))
            };
            let step_pf = |k: int|
                Cut::point(Storage::Bf16.decode(a_seq[k] as int)).mul(
                    Cut::point(Storage::Bf16.decode(b_seq[k] as int)),
                );
            &&& ch2 == (TcStage1DotChain {
                q: q2,
                k: k2,
                dots: if step == 0 {
                    seq![dot]
                } else {
                    prev.dots.subrange(0, step).push(dot)
                },
                words: if step == 0 {
                    seq![0u32, out_w]
                } else {
                    prev.words.subrange(0, step + 1).push(out_w)
                },
                choices: if step == 0 {
                    seq![choice]
                } else {
                    prev.choices.subrange(0, step).push(choice)
                },
            })
            &&& resolve_bf16_dot(dot, ctx.l.target_arch, choice) == Some(out_w)
            &&& ch2.words[step + 1] == out_w
            &&& s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, (step + 1) as nat)
            &&& (forall|d: int|
                #![trigger ch2.q[d]]
                #![trigger ch2.k[d]]
                0 <= d < 16 * (step + 1) ==> ch2.q[d] == ctx.q_half(row_j.0, d) && ch2.k[d]
                    == ctx.k_half(row_j.1, d))
            &&& prev_id.add(quantity::sum_cuts(16, step_pf)) == quantity::sum_cuts(
                (16 * (step + 1)) as nat,
                s1_prod_cut(ch2.q, ch2.k),
            )
            &&& (forall|pi: int|
                #![trigger quantity::sum_cuts((16 * (pi + 1)) as nat, s1_prod_cut(prev.q, prev.k))]
                0 <= pi < step ==> quantity::sum_cuts(
                    (16 * (pi + 1)) as nat,
                    s1_prod_cut(prev.q, prev.k),
                ) == quantity::sum_cuts((16 * (pi + 1)) as nat, s1_prod_cut(ch2.q, ch2.k)))
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    reveal(s1_chain_valid);
    let (row, j) = row_j;
    let a_seq = Seq::new(16nat, |k: int| ctx.q_half(row, 16 * step + k));
    let b_seq = Seq::new(16nat, |k: int| ctx.k_half(j, 16 * step + k));
    let dot = Bf16Dot {
        a: a_seq,
        b: b_seq,
        c: if step == 0 {
            0u32
        } else {
            prev.words[step]
        },
    };
    let prev_exact: real = if step == 0 {
        lemma_f32_zero_val();
        0real
    } else {
        lemma_s1_dot_chain(ctx.l.target_arch, ctx.geo().feat_dim, prev, step as nat)
    };
    lemma_s1_dot_plan_sound(ctx.l.target_arch, ctx.geo().feat_dim);
    let ac = s1_acc_ctx(ctx.l.target_arch, ctx.geo().feat_dim);
    lemma_dy_scale(ac.err.block_mag);
    lemma_dy_scale(ac.err.eps_step);
    lemma_dy_scale(ac.bound_a);
    lemma_dy_scale(ac.bound_b);
    reveal(vstd::arithmetic::power::pow);
    assert(two(0) == 1real && two(-13) == 1real / 8192real) by (compute);
    let step_pf = |k: int|
        Cut::point(Storage::Bf16.decode(a_seq[k] as int)).mul(
            Cut::point(Storage::Bf16.decode(b_seq[k] as int)),
        );
    assert forall|k: int|
        #![trigger step_pf(k)]
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        0 <= k < 16 implies {
        let av = Storage::Bf16.decode(dot.a[k] as int);
        let bv = Storage::Bf16.decode(dot.b[k] as int);
        &&& Storage::Bf16.finite(dot.a[k] as int) && Storage::Bf16.finite(dot.b[k] as int)
        &&& abs(av) <= real_dy(ac.bound_a) && abs(bv) <= real_dy(ac.bound_b)
        &&& step_pf(k) == Cut::point(av).mul(Cut::point(bv))
    } by {
        lemma_qkv_half_valid(ctx, row, j, 16 * step + k);
    }
    lemma_tc_ktile_accum_step(ac, dot, step as nat, prev_exact, step_pf, choice);
    let out_w = resolve_bf16_dot(dot, ctx.l.target_arch, choice)->Some_0;
    let q2 = Seq::new(ctx.geo().feat_dim as nat, |d: int| ctx.q_half(row, d));
    let k2 = Seq::new(ctx.geo().feat_dim as nat, |d: int| ctx.k_half(j, d));
    let ch2 = TcStage1DotChain {
        q: q2,
        k: k2,
        dots: if step == 0 {
            seq![dot]
        } else {
            prev.dots.subrange(0, step).push(dot)
        },
        words: if step == 0 {
            seq![0u32, out_w]
        } else {
            prev.words.subrange(0, step + 1).push(out_w)
        },
        choices: if step == 0 {
            seq![choice]
        } else {
            prev.choices.subrange(0, step).push(choice)
        },
    };
    let pf2 = s1_prod_cut(ch2.q, ch2.k);
    assert forall|d: int|
        #![trigger ch2.q[d]]
        #![trigger ch2.k[d]]
        0 <= d < 16 * (step + 1) implies {
        &&& Storage::Bf16.finite(ch2.q[d] as int) && abs(Storage::Bf16.decode(ch2.q[d] as int))
            <= 1real
        &&& Storage::Bf16.finite(ch2.k[d] as int) && abs(Storage::Bf16.decode(ch2.k[d] as int))
            <= 1real
        &&& pf2(d).wf()
    } by {
        lemma_qkv_half_valid(ctx, row, j, d);
        lemma_point(Storage::Bf16.decode(ch2.q[d] as int));
        lemma_point(Storage::Bf16.decode(ch2.k[d] as int));
        lemma_mul(
            Cut::point(Storage::Bf16.decode(ch2.q[d] as int)),
            Cut::point(Storage::Bf16.decode(ch2.k[d] as int)),
        );
    }
    lemma_sum_cuts_ext(16, step_pf, |k: int| pf2(16 * step + k));
    if step == 0 {
        lemma_point(0real);
        lemma_sum_cuts_wf(16, pf2);
        lemma_sum_cuts_ext(16, step_pf, pf2);
        lemma_add_zero(quantity::sum_cuts(16, pf2));
        lemma_add(Cut::point(0real), quantity::sum_cuts(16, pf2));
    } else {
        lemma_sum_cuts_ext((16 * step) as nat, s1_prod_cut(prev.q, prev.k), pf2);
        lemma_sum_cuts_split((16 * step) as nat, 16, pf2);
        assert forall|pi: int|
            #![trigger quantity::sum_cuts((16 * (pi + 1)) as nat, s1_prod_cut(prev.q, prev.k))]
            0 <= pi < step implies quantity::sum_cuts(
            (16 * (pi + 1)) as nat,
            s1_prod_cut(prev.q, prev.k),
        ) == quantity::sum_cuts((16 * (pi + 1)) as nat, pf2) by {
            lemma_sum_cuts_ext((16 * (pi + 1)) as nat, s1_prod_cut(prev.q, prev.k), pf2);
        }
    }
    assert forall|s: int| 0 <= s <= step implies {
        let part = #[trigger] ch2.dots[s];
        &&& part.a.len() == 16 && part.b.len() == 16
        &&& part.c == ch2.words[s]
        &&& resolve_bf16_dot(part, ctx.l.target_arch, ch2.choices[s]) == Some(ch2.words[s + 1])
        &&& (forall|k: int|
            #![trigger part.a[k]]
            #![trigger part.b[k]]
            0 <= k < 16 ==> part.a[k] == ch2.q[16 * s + k] && part.b[k] == ch2.k[16 * s + k])
    } by {
        if s < step {
            assert(ch2.dots[s] == prev.dots[s]);
            assert forall|k: int|
                #![trigger prev.dots[s].a[k]]
                0 <= k < 16 implies prev.dots[s].a[k] == ch2.q[16 * s + k] && prev.dots[s].b[k]
                == ch2.k[16 * s + k] by {
                touch(prev.q[16 * s + k]);
                touch(prev.k[16 * s + k]);
            }
        } else {
            assert(ch2.dots[s] == dot);
        }
    }
    assert(s1_chain_valid(ctx.l.target_arch, ctx.geo().feat_dim, ch2, (step + 1) as nat));
    ch2
}

} // verus!
