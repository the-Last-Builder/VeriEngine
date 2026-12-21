//! Input bounds, inactive-tail fold equivalence, and barrier disjointness.
use super::cta_ctx::*;
pub use super::cta_ctx_score::*;
use super::error_s1_const::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Helper: 4D shape `[b, h, s, d]` has `size == b * h * s * d`.
pub proof fn lemma_shape4_size(b: int, h: int, s: int, d: int)
    requires
        b > 0 && h > 0 && s > 0 && d > 0,
    ensures
        size(seq![b, h, s, d]) as int == b * h * s * d,
{
    let sh = seq![b, h, s, d];
    reveal_with_fuel(size, 5);
    let s1 = sh.skip(1);
    let s2 = s1.skip(1);
    let s3 = s2.skip(1);
    let s4 = s3.skip(1);
    assert(s1 =~= seq![h, s, d] && s2 =~= seq![s, d] && s1.skip(1) =~= s2);
    assert(s3 =~= seq![d] && s2.skip(1) =~= s3 && s4 =~= Seq::<int>::empty() && s3.skip(1) =~= s4);
    assert(size(s4) == 1 && size(s3) == (d as nat) * size(s4));
    assert(size(s2) == (s as nat) * size(s3) && size(s1) == (h as nat) * size(s2));
    assert(size(sh) == (b as nat) * size(s1));
    assert(b * (h * (s * (d * 1))) == b * h * s * d) by (nonlinear_arith);
}

/// A row-major index for an in-bounds 4D coordinate fits in the flattened shape.
pub proof fn lemma_flat4_bound(
    (i0, i1, i2, i3): (int, int, int, int),
    (d0, d1, d2, d3): (int, int, int, int),
)
    requires
        0 <= i0 < d0 && 0 <= i1 < d1 && 0 <= i2 < d2 && 0 <= i3 < d3,
    ensures
        0 <= ((i0 * d1 + i1) * d2 + i2) * d3 + i3 < d0 * d1 * d2 * d3,
{
    let bh = i0 * d1 + i1;
    assert(0 <= bh < d0 * d1) by (nonlinear_arith)
        requires
            0 <= i0 < d0,
            0 <= i1 < d1,
            bh == i0 * d1 + i1,
    ;
    let bhs = bh * d2 + i2;
    assert(0 <= bhs < (d0 * d1) * d2) by (nonlinear_arith)
        requires
            0 <= bh < d0 * d1,
            0 <= i2 < d2,
            bhs == bh * d2 + i2,
    ;
    assert(0 <= bhs * d3 + i3 < ((d0 * d1) * d2) * d3) by (nonlinear_arith)
        requires
            0 <= bhs < (d0 * d1) * d2,
            0 <= i3 < d3,
    ;
}

/// Inactive suffix of a `Samples` stream contributes zero to `Samples::fold`.
pub proof fn lemma_fold_inactive_tail(xs: Samples, lo: int, hi: int, m: Cut)
    requires
        xs.wf(),
        m.wf(),
        0 <= lo <= hi <= xs.scores.len(),
        forall|j: int| lo <= j < hi ==> !xs.active[j],
    ensures
        xs.fold(0, hi, m) == xs.fold(0, lo, m),
    decreases hi - lo,
{
    if lo < hi {
        let prev = xs.fold(0, hi - 1, m);
        lemma_fold(xs, 0, hi - 1, m);
        addition::lemma_add_zero(prev.mass);
        addition::lemma_add_zero(prev.numerator);
        assert(prev.add(Totals::zero()) == prev);
        lemma_fold_inactive_tail(xs, lo, hi - 1, m);
    }
}

/// Prefix equivalence: two `Samples` streams matching on `[0..k)` produce identical `fold(0, k, m)`.
pub proof fn lemma_fold_prefix_eq(a: Samples, b: Samples, k: int, m: Cut)
    requires
        0 <= k <= a.scores.len() && k <= b.scores.len(),
        a.scores.len() == a.active.len() && a.scores.len() == a.values.len(),
        b.scores.len() == b.active.len() && b.scores.len() == b.values.len(),
        forall|j: int|
            0 <= j < k ==> a.scores[j] == b.scores[j] && a.active[j] == b.active[j] && a.values[j]
                == b.values[j],
    ensures
        a.fold(0, k, m) == b.fold(0, k, m),
    decreases k,
{
    if k > 0 {
        lemma_fold_prefix_eq(a, b, k - 1, m);
    }
}

/// Every BF16 input half in `Q`, `K`, `V` is exact, finite, and bounded by `|v| <= 1`.
pub proof fn lemma_qkv_half_valid(ctx: TcCtaCtx, i: int, j: int, d: int)
    requires
        ctx.wf(),
        0 <= i < ctx.sp().seq_len as int,
        0 <= j < ctx.sp().seq_len as int,
        0 <= d < ctx.sp().feat_dim as int,
    ensures
        ({
            let qh = ctx.q_half(i, d) as int;
            let kh = ctx.k_half(j, d) as int;
            let vh = ctx.v_half(j, d) as int;
            let sp = ctx.sp();
            let sl = sp.seq_len as int;
            let dh = sp.feat_dim as int;
            let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + i;
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
            let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
            let v_sh = buffer_shape(&ctx.s, &ctx.inp, sp.v_buf as int);
            &&& qh == old_bits(&ctx.inp, sp.q_buf as int, coord(q_sh, q_row * dh + d))
            &&& kh == old_bits(&ctx.inp, sp.k_buf as int, coord(k_sh, k_row * dh + d))
            &&& vh == old_bits(&ctx.inp, sp.v_buf as int, coord(v_sh, k_row * dh + d))
            &&& Storage::Bf16.finite(qh) && abs(Storage::Bf16.decode(qh)) <= 1real
            &&& Storage::Bf16.finite(kh) && abs(Storage::Bf16.decode(kh)) <= 1real
            &&& Storage::Bf16.finite(vh) && abs(Storage::Bf16.decode(vh)) <= 1real
        }),
{
    lemma_cta_ctx_coords(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    reveal(binding);
    let sp = ctx.sp();
    let sl = sp.seq_len as int;
    let dh = sp.feat_dim as int;
    let q_sh = buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int);
    let k_sh = buffer_shape(&ctx.s, &ctx.inp, sp.k_buf as int);
    let v_sh = buffer_shape(&ctx.s, &ctx.inp, sp.v_buf as int);
    assert(q_sh =~= seq![sp.batch as int, sp.heads as int, sl, dh]);
    assert(k_sh =~= seq![sp.batch as int, sp.kv_heads as int, sl, dh]);
    assert(v_sh =~= seq![sp.batch as int, sp.kv_heads as int, sl, dh]);
    lemma_shape4_size(sp.batch as int, sp.heads as int, sl, dh);
    lemma_shape4_size(sp.batch as int, sp.kv_heads as int, sl, dh);
    let q_row = (ctx.cta_batch() * (sp.heads as int) + ctx.cta_head()) * sl + i;
    let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
    lemma_flat4_bound(
        (ctx.cta_batch(), ctx.cta_head(), i, d),
        (sp.batch as int, sp.heads as int, sl, dh),
    );
    lemma_flat4_bound(
        (ctx.cta_batch(), ctx.kv_head(), j, d),
        (sp.batch as int, sp.kv_heads as int, sl, dh),
    );
    lemma_coord_inside(q_sh, q_row * dh + d);
    lemma_coord_inside(k_sh, k_row * dh + d);
    lemma_coord_inside(v_sh, k_row * dh + d);
    lemma2_to64();
    assert(Storage::Bf16.bits() == 16 && pow2(16) == 65536);
    let pq = coord(q_sh, q_row * dh + d);
    let pk = coord(k_sh, k_row * dh + d);
    let pv = coord(v_sh, k_row * dh + d);
    assert(input_valid(&ctx.s, &ctx.inp));
    assert(old_bits(&ctx.inp, sp.q_buf as int, pq) == tensor_bits(&ctx.inp, sp.q_buf as int, pq));
    assert(old_bits(&ctx.inp, sp.k_buf as int, pk) == tensor_bits(&ctx.inp, sp.k_buf as int, pk));
    assert(old_bits(&ctx.inp, sp.v_buf as int, pv) == tensor_bits(&ctx.inp, sp.v_buf as int, pv));
}

/// Causal truncation theorem: for any row `i < kv_limit <= seq_len`, the exact
/// `Samples::fold(0, kv_limit, 0)` of `ctx.row_vecs(i, d, scores)` equals the
/// full-sequence `tc_nd_row_samples(...).fold(0, seq_len, 0)` from `OpSpec`.
pub proof fn lemma_causal_truncation_eq(ctx: TcCtaCtx, i: int, d: int, scores: Seq<int>)
    requires
        ctx.wf(),
        0 <= i < ctx.kv_limit() <= ctx.sp().seq_len as int,
        0 <= d < ctx.sp().feat_dim as int,
        scores.len() == ctx.kv_limit(),
    ensures
        ({
            let full = tc_nd_row_samples(
                &ctx.s,
                &ctx.inp,
                &ctx.sp(),
                ctx.cta_batch(),
                ctx.cta_head(),
                i,
                d,
            );
            let trunc = ctx.row_vecs(i, d, scores).samples();
            trunc.fold(0, ctx.kv_limit(), Cut::point(0real)) == full.fold(
                0,
                ctx.sp().seq_len as int,
                Cut::point(0real),
            )
        }),
{
    lemma_cta_ctx_coords(ctx);
    let full = tc_nd_row_samples(
        &ctx.s,
        &ctx.inp,
        &ctx.sp(),
        ctx.cta_batch(),
        ctx.cta_head(),
        i,
        d,
    );
    let trunc = ctx.row_vecs(i, d, scores).samples();
    let lim = ctx.kv_limit();
    let sl = ctx.sp().seq_len as int;
    let zero = Cut::point(0real);
    let sp = ctx.sp();
    let dh = sp.feat_dim as int;
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    lemma_point(0real);
    lemma_inv_sqrt_word(sp.feat_dim);
    let inv_r = inv_sqrt_ideal(sp.feat_dim);
    assert(full.wf()) by {
        assert forall|j: int| 0 <= j < sl implies (#[trigger] full.scores[j]).wf()
            && full.values[j].wf() by {
            lemma_point(ctx.row_dot(i, j));
            ring::lemma_mul(Cut::point(ctx.row_dot(i, j)), inv_r);
            let sh = buffer_shape(&ctx.s, &ctx.inp, sp.v_buf as int);
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            lemma_point(
                Storage::Bf16.decode(
                    old_bits(&ctx.inp, sp.v_buf as int, coord(sh, k_row * dh + d)),
                ),
            );
        }
    }
    assert forall|j: int| lim <= j < sl implies !full.active[j] by {}
    lemma_fold_inactive_tail(full, lim, sl, zero);
    assert forall|j: int| 0 <= j < lim implies trunc.scores[j] == full.scores[j] && trunc.active[j]
        == full.active[j] && trunc.values[j] == full.values[j] by {
        lemma_qkv_half_valid(ctx, i, j, d);
        assert(trunc.scores[j] == scaled_score_ideal(sp.feat_dim, ctx.row_dot(i, j)));
    }
    lemma_fold_prefix_eq(trunc, full, lim, zero);
}

/// Tiny projection: pairwise barrier-address disjointness and arena/barrier disjointness.
pub proof fn lemma_bar_addrs_disjoint(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger ctx.empty_bar_addr(si)]
            si < ctx.geo().stages ==> ctx.full_bar_addr(si) != ctx.q_bar_addr()
                && ctx.empty_bar_addr(si) != ctx.q_bar_addr(),
        forall|si: nat, sj: nat|
            #![trigger ctx.full_bar_addr(si), ctx.empty_bar_addr(sj)]
            si < ctx.geo().stages && sj < ctx.geo().stages ==> ctx.full_bar_addr(si)
                != ctx.empty_bar_addr(sj),
        forall|si: nat, sj: nat|
            #![trigger ctx.full_bar_addr(si), ctx.full_bar_addr(sj)]
            si < ctx.geo().stages && sj < ctx.geo().stages && si != sj ==> ctx.full_bar_addr(si)
                != ctx.full_bar_addr(sj),
        forall|si: nat, sj: nat|
            #![trigger ctx.empty_bar_addr(si), ctx.empty_bar_addr(sj)]
            si < ctx.geo().stages && sj < ctx.geo().stages && si != sj ==> ctx.empty_bar_addr(si)
                != ctx.empty_bar_addr(sj),
        !spans_overlap(ctx.arena_base(), ctx.geo().arena_bytes as nat, ctx.q_bar_addr(), 8),
        forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger ctx.empty_bar_addr(si)]
            si < ctx.geo().stages ==> !spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                ctx.full_bar_addr(si),
                8,
            ) && !spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                ctx.empty_bar_addr(si),
                8,
            ),
{
    let g = ctx.geo();
    let pl = ctx.place();
    assert(g.q_bar_region != g.full_region && g.q_bar_region != g.empty_region && g.q_bar_region
        != g.arena_region && g.full_region != g.empty_region && g.full_region != g.arena_region
        && g.empty_region != g.arena_region && region_ok(&ctx.l, g.q_bar_region, 8, 8) && region_ok(
        &ctx.l,
        g.full_region,
        (g.stages as nat) * 8,
        8,
    ) && region_ok(&ctx.l, g.empty_region, (g.stages as nat) * 8, 8) && region_ok(
        &ctx.l,
        g.arena_region,
        g.arena_bytes as nat,
        1024,
    ) && g.stages >= 2 && (g.n_wgs == 1 || g.n_wgs == 2) && (g.feat_dim == 64 || g.feat_dim == 128)
        && g.q_wg_bytes == 64 * g.feat_dim * 2 && g.q_bytes == g.n_wgs * g.q_wg_bytes && g.q_bytes
        <= g.arena_bytes && placement::general_admissible(&ctx.l, pl)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(async_service_configured);
    }
    assert(g.arena_bytes >= 8192) by (nonlinear_arith)
        requires
            g.n_wgs == 1 || g.n_wgs == 2,
            g.feat_dim == 64 || g.feat_dim == 128,
            g.q_wg_bytes == 64 * g.feat_dim * 2,
            g.q_bytes == g.n_wgs * g.q_wg_bytes,
            g.q_bytes <= g.arena_bytes,
    ;
    reveal(placement::general_shared);
    let ds = ctx.l.shared_regions@;
    let iq = choose|i: int| #[trigger]
        placement::names(ds, g.q_bar_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= 8;
    let ifu = choose|i: int| #[trigger]
        placement::names(ds, g.full_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8;
    let iem = choose|i: int| #[trigger]
        placement::names(ds, g.empty_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8;
    let iar = choose|i: int| #[trigger]
        placement::names(ds, g.arena_region, i) && placement::region_bytes(&ctx.l, ds[i])
            >= g.arena_bytes as nat;
    assert(iq != ifu && iq != iem && iq != iar && ifu != iem && ifu != iar && iem != iar);
    lemma_unique_region_idx(&ctx.l, g.q_bar_region, iq);
    lemma_unique_region_idx(&ctx.l, g.full_region, ifu);
    lemma_unique_region_idx(&ctx.l, g.empty_region, iem);
    lemma_unique_region_idx(&ctx.l, g.arena_region, iar);
    let rq = placement::general_binding(&ctx.l, pl, g.q_bar_region)->Some_0;
    let rfu = placement::general_binding(&ctx.l, pl, g.full_region)->Some_0;
    let rem = placement::general_binding(&ctx.l, pl, g.empty_region)->Some_0;
    let rar = placement::general_binding(&ctx.l, pl, g.arena_region)->Some_0;
    let _ = (pl.offsets[iq], pl.offsets[ifu], pl.offsets[iem], pl.offsets[iar]);
    assert(rar.base + rar.bytes <= rq.base || rq.base + rq.bytes <= rar.base);
    assert(rar.base + rar.bytes <= rfu.base || rfu.base + rfu.bytes <= rar.base);
    assert(rar.base + rar.bytes <= rem.base || rem.base + rem.bytes <= rar.base);
}

} // verus!
