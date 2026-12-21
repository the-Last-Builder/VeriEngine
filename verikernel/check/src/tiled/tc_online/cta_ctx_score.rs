//! BF16 dot prefixes, scaled score witnesses, and row vector validity.
use super::cta_ctx::*;
use super::error_s1::*;
use super::error_s1_const::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use crate::model_proofs::hardware::scalar::*;
use crate::tiled::tc_step::*;
use verikernel_model::hardware::tensor::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::spec_laws::opspec::value::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Helper: prefix of `Bf16Dot::decoded` matches `m <= 16` steps of `tc_flat_dot_real`.
pub proof fn lemma_flat_dot_prefix(ctx: TcCtaCtx, i: int, j: int, nm1: nat, dot: Bf16Dot, m: nat)
    requires
        ctx.wf(),
        0 <= i < ctx.sp().seq_len as int && 0 <= j < ctx.sp().seq_len as int,
        16 * (nm1 + 1) <= ctx.geo().feat_dim as nat && m <= 16,
        dot.a.len() == 16 && dot.b.len() == 16,
        forall|k: int|
            0 <= k < 16 ==> dot.a[k] == ctx.q_half(i, 16 * (nm1 as int) + k) && dot.b[k]
                == ctx.k_half(j, 16 * (nm1 as int) + k),
    ensures
        ({
            let sp = ctx.sp();
            let sl = sp.seq_len as int;
            let dh = sp.feat_dim as int;
            let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + i;
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
            let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
            let prev = tc_flat_dot_real(
                &ctx.inp,
                sp.q_buf as int,
                sp.k_buf as int,
                q_sh,
                k_sh,
                q_row,
                k_row,
                dh,
                16 * nm1,
            );
            let cur = tc_flat_dot_real(
                &ctx.inp,
                sp.q_buf as int,
                sp.k_buf as int,
                q_sh,
                k_sh,
                q_row,
                k_row,
                dh,
                16 * nm1 + m,
            );
            cur == prev + (dot.decoded(m).x - Storage::F32.decode(dot.c as int))
        }),
    decreases m,
{
    if m > 0 {
        let mm1 = (m - 1) as nat;
        lemma_flat_dot_prefix(ctx, i, j, nm1, dot, mm1);
        assert(ctx.geo().feat_dim == ctx.sp().feat_dim) by {
            reveal(TcCtaCtx::wf);
            reveal(tc_plan_valid);
            reveal(TcGeo::valid);
        }
        lemma_qkv_half_valid(ctx, i, j, 16 * (nm1 as int) + (mm1 as int));
    }
}

/// Inductive helper: construct a valid Stage-1 BF16 dot word at step `n <= feat_dim / 16`.
proof fn lemma_build_s1_dot_step(ctx: TcCtaCtx, i: int, j: int, n: nat) -> (out: (u32, real))
    requires
        ctx.wf(),
        0 <= i < ctx.sp().seq_len as int && 0 <= j < ctx.sp().seq_len as int,
        n <= (ctx.geo().feat_dim / 16) as nat,
    ensures
        ({
            let (w, ex) = out;
            let sp = ctx.sp();
            let sl = sp.seq_len as int;
            let dh = sp.feat_dim as int;
            let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + i;
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
            let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
            &&& Storage::F32.finite(w as int)
            &&& ex == tc_flat_dot_real(
                &ctx.inp,
                sp.q_buf as int,
                sp.k_buf as int,
                q_sh,
                k_sh,
                q_row,
                k_row,
                dh,
                16 * n,
            )
            &&& abs(ex) <= (16 * n) as real
            &&& abs(Storage::F32.decode(w as int) - ex) <= (n as real) / 8192real
        }),
    decreases n,
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    assert(ctx.geo().feat_dim == ctx.sp().feat_dim) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    if n == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
        (0u32, 0real)
    } else {
        let nm1 = (n - 1) as nat;
        let (pw, pex) = lemma_build_s1_dot_step(ctx, i, j, nm1);
        lemma_s1_dot_plan_sound(ctx.l.target_arch, ctx.geo().feat_dim);
        let ac = s1_acc_ctx(ctx.l.target_arch, ctx.geo().feat_dim);
        lemma_dy_scale(ac.err.block_mag);
        lemma_dy_scale(ac.err.eps_step);
        lemma_dy_scale(ac.bound_a);
        lemma_dy_scale(ac.bound_b);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real && two(-13) == 1real / 8192real) by (compute);
        let a_seq = Seq::new(16nat, |k: int| ctx.q_half(i, 16 * (nm1 as int) + k));
        let b_seq = Seq::new(16nat, |k: int| ctx.k_half(j, 16 * (nm1 as int) + k));
        let dot = Bf16Dot { a: a_seq, b: b_seq, c: pw };
        let pf = |k: int|
            Cut::point(Storage::Bf16.decode(a_seq[k] as int)).mul(
                Cut::point(Storage::Bf16.decode(b_seq[k] as int)),
            );
        assert forall|k: int|
            #![trigger pf(k)]
            #![trigger dot.a[k]]
            #![trigger dot.b[k]]
            0 <= k < 16 implies {
            let av = Storage::Bf16.decode(dot.a[k] as int);
            let bv = Storage::Bf16.decode(dot.b[k] as int);
            &&& Storage::Bf16.finite(dot.a[k] as int) && Storage::Bf16.finite(dot.b[k] as int)
            &&& abs(av) <= real_dy(ac.bound_a) && abs(bv) <= real_dy(ac.bound_b)
            &&& pf(k) == Cut::point(av).mul(Cut::point(bv))
        } by {
            lemma_qkv_half_valid(ctx, i, j, 16 * (nm1 as int) + k);
        }
        let (nw, nex) = lemma_tc_ktile_accum_step(ac, dot, nm1, pex, pf, 0u32);
        lemma_flat_dot_prefix(ctx, i, j, nm1, dot, 16);
        (nw, nex)
    }
}

/// Existence of a valid initial `tc_scaled_score` witness for every `(i, j)`.
pub proof fn lemma_exists_scaled_score(ctx: TcCtaCtx, i: int, j: int) -> (w: int)
    requires
        ctx.wf(),
        0 <= i < ctx.sp().seq_len as int && 0 <= j < ctx.sp().seq_len as int,
    ensures
        tc_scaled_score(ctx.geo().feat_dim, ctx.row_dot(i, j), w),
{
    lemma_cta_regions_valid(ctx);
    assert(ctx.geo().feat_dim == ctx.sp().feat_dim) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    let dh = ctx.geo().feat_dim;
    let steps = (dh / 16) as nat;
    let (dw, ex) = lemma_build_s1_dot_step(ctx, i, j, steps);
    assert(16 * steps == dh as nat && ex == ctx.row_dot(i, j));
    assert((steps as real) / 8192real == (dh as real) / 131072real);
    lemma_s1_scale_score(ctx.l.target_arch, dh, dw as int, ex)
}

/// Any valid `row_scores` yields `ctx.row_vecs(q_cta + r_loc, d, row_scores[r_loc]).valid()`.
pub proof fn lemma_tc_row_vecs_valid(ctx: TcCtaCtx, row_scores: Seq<Seq<int>>, r_loc: int, d: int)
    requires
        ctx.wf(),
        0 <= r_loc < ctx.geo().br as int && 0 <= d < ctx.geo().feat_dim as int,
        row_scores.len() == ctx.geo().br as nat && row_scores[r_loc].len() == ctx.kv_limit(),
        forall|j: int|
            0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                ctx.geo().feat_dim,
                ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
                row_scores[r_loc][j],
            ),
    ensures
        ctx.row_vecs(ctx.q_cta_row0() + r_loc, d, row_scores[r_loc]).valid(),
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcStage1RowVecs::valid);
    let i = ctx.q_cta_row0() + r_loc;
    let rv = ctx.row_vecs(i, d, row_scores[r_loc]);
    assert(rv.base.active[i]);
    assert forall|j: int| 0 <= j < rv.base.seq_len implies {
        let h = #[trigger] rv.v_halves[j] as int;
        &&& Storage::Bf16.finite(h) && abs(Storage::Bf16.decode(h)) <= 1real
        &&& rv.base.v_words[j] == h * 65536
        &&& Storage::F32.finite(rv.base.v_words[j])
        &&& Storage::F32.decode(rv.base.v_words[j]) == Storage::Bf16.decode(h)
    } by {
        lemma_qkv_half_valid(ctx, i, j, d);
        let _ = lemma_widen_value(rv.v_halves[j] as int);
    }
}

} // verus!
