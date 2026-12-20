//! Hopper (`TcBackend::Wgmma`) Stage-2 pure numerical helpers:
//! `Samples::fold` 16-element exact `Cut` step, and
//! `TcBf16TileStep` hardware-choice witness extension (`kb in 0..4`).
use super::cta_ctx::*;
use super::cta_inv_base::*;
use super::cta_wgmma_geo::*;
use super::cta_wgmma_s2_feas::*;
use super::error_p_bf16::*;
use super::error_p_hw::*;
use super::error_p_tile_aux::*;
use super::error_p_weight::*;
use super::error_s1_const::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::ring::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Exact `Samples::fold` numerator step over `m <= 16` consecutive keys from `lo + 16 * kb`.
pub proof fn lemma_s2_fold_prefix(
    ctx: TcCtaCtx,
    row_col: (int, int),
    scores: Seq<int>,
    lo_kb: (int, int),
    m_ideal: Cut,
    m: nat,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= row_col.0 < ctx.sp().seq_len as int && 0 <= row_col.1 < ctx.geo().feat_dim as int,
        scores.len() == ctx.kv_limit(),
        0 <= lo_kb.0 && 0 <= lo_kb.1 < 4 && lo_kb.0 + 16 * lo_kb.1 + (m as int) <= ctx.kv_limit(),
        m <= 16 && m_ideal.wf(),
        forall|j: int|
            0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                ctx.geo().feat_dim,
                ctx.row_dot(row_col.0, j),
                scores[j],
            ),
    ensures
        ({
            let (row, col) = row_col;
            let base = lo_kb.0 + 16 * lo_kb.1;
            let rv = ctx.row_vecs(row, col, scores);
            let terms = |k: int|
                tc_weight_ideal(ctx, row, base + k, m_ideal).mul(
                    Cut::point(Storage::Bf16.decode(ctx.v_half(base + k, col) as int)),
                );
            rv.samples().fold(0, base, m_ideal).numerator.add(quantity::sum_cuts(m, terms))
                == rv.samples().fold(0, base + (m as int), m_ideal).numerator
        }),
    decreases m,
{
    lemma_hopper_ctx_basics(ctx);
    let (row, col) = row_col;
    let base = lo_kb.0 + 16 * lo_kb.1;
    let rv = ctx.row_vecs(row, col, scores);
    let xs = rv.samples();
    let terms = |k: int|
        tc_weight_ideal(ctx, row, base + k, m_ideal).mul(
            Cut::point(Storage::Bf16.decode(ctx.v_half(base + k, col) as int)),
        );
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < ctx.kv_limit() implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            assert(tc_scaled_score(ctx.geo().feat_dim, ctx.row_dot(row, j), scores[j]));
            lemma_point(Storage::Bf16.decode(ctx.v_half(j, col) as int));
        }
    }
    if m == 0 {
        weighted::lemma_fold(xs, 0, base, m_ideal);
        lemma_add_zero(xs.fold(0, base, m_ideal).numerator);
    } else {
        let mm1 = (m - 1) as nat;
        lemma_s2_fold_prefix(ctx, row_col, scores, lo_kb, m_ideal, mm1);
        let j = base + (mm1 as int);
        weighted::lemma_fold(xs, 0, base, m_ideal);
        weighted::lemma_fold(xs, 0, j, m_ideal);
        let sum_prev = quantity::sum_cuts(mm1, terms);
        assert forall|k: int| 0 <= k < mm1 as int implies (#[trigger] terms(k)).wf() by {
            lemma_s2_term_wf(ctx, row_col, scores, base + k, m_ideal);
        }
        lemma_sum_cuts_wf(mm1, terms);
        lemma_s2_term_wf(ctx, row_col, scores, j, m_ideal);
        let prev_num = xs.fold(0, base, m_ideal).numerator;
        let term_last = terms(mm1 as int);
        lemma_add_assoc(prev_num, sum_prev, term_last);
        if j <= row {
            assert(xs.active[j] && xs.scores[j] == scaled_score_ideal(
                ctx.geo().feat_dim,
                ctx.row_dot(row, j),
            ) && xs.values[j] == Cut::point(Storage::Bf16.decode(ctx.v_half(j, col) as int)));
        } else {
            assert(!xs.active[j]);
            let v_cut = Cut::point(Storage::Bf16.decode(ctx.v_half(j, col) as int));
            lemma_point(0real);
            lemma_point(Storage::Bf16.decode(ctx.v_half(j, col) as int));
            lemma_mul_points(0real, Storage::Bf16.decode(ctx.v_half(j, col) as int));
            assert(term_last == Cut::point(0real));
            lemma_add_zero(xs.fold(0, j, m_ideal).numerator);
        }
    }
}

proof fn lemma_s2_term_wf(
    ctx: TcCtaCtx,
    row_col: (int, int),
    scores: Seq<int>,
    j: int,
    m_ideal: Cut,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= row_col.0 < ctx.sp().seq_len as int && 0 <= row_col.1 < ctx.geo().feat_dim as int,
        0 <= j < ctx.kv_limit() && scores.len() == ctx.kv_limit() && m_ideal.wf(),
        forall|k: int|
            0 <= k < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                ctx.geo().feat_dim,
                ctx.row_dot(row_col.0, k),
                scores[k],
            ),
    ensures
        tc_weight_ideal(ctx, row_col.0, j, m_ideal).mul(
            Cut::point(Storage::Bf16.decode(ctx.v_half(j, row_col.1) as int)),
        ).wf(),
{
    lemma_point(Storage::Bf16.decode(ctx.v_half(j, row_col.1) as int));
    if j <= row_col.0 {
        assert(tc_scaled_score(ctx.geo().feat_dim, ctx.row_dot(row_col.0, j), scores[j]));
        lemma_sub(scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row_col.0, j)), m_ideal);
        verimath_check::model_proofs::analysis::exponential::lemma_exp(
            scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row_col.0, j)).sub(m_ideal),
        );
    } else {
        lemma_point(0real);
    }
    lemma_mul(
        tc_weight_ideal(ctx, row_col.0, j, m_ideal),
        Cut::point(Storage::Bf16.decode(ctx.v_half(j, row_col.1) as int)),
    );
}

/// Predicate satisfied by a `TcBf16TileStep` updated at step `kb` with hardware choice `choice`.
pub open spec fn s2_tile_extended(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    kb: int,
    choice: u32,
    tile2: TcBf16TileStep,
) -> bool {
    let dot = tile.dots[kb];
    let w_next = resolve_bf16_dot(dot, rv.base.arch, choice)->Some_0;
    &&& tc_bf16_tile_valid(rv, acc, tile2)
    &&& tile2.lo == tile.lo && tile2.hi == tile.hi && tile2.m_new == tile.m_new
    &&& tile2.m_new_ideal == tile.m_new_ideal && tile2.alpha == tile.alpha
    &&& tile2.num_rescaled == tile.num_rescaled && tile2.mass_rescaled == tile.mass_rescaled
    &&& tile2.mass_next == tile.mass_next && tile2.p_bf16 == tile.p_bf16 && tile2.mass_w
        == tile.mass_w
    &&& tile2.dots.len() == 4 && tile2.num_words.len() == 5 && tile2.choices.len() == 4
    &&& (forall|i: int| 0 <= i <= kb ==> tile2.num_words[i] == tile.num_words[i])
    &&& (forall|i: int|
        0 <= i < kb ==> tile2.dots[i] == tile.dots[i] && tile2.choices[i] == tile.choices[i])
    &&& tile2.dots[kb] == dot && tile2.choices[kb] == choice && tile2.num_words[kb + 1] == w_next
}

/// Extends a valid Stage-2 `TcBf16TileStep` at step `kb in 0..4` with arbitrary hardware choice `choice`.
pub proof fn lemma_hopper_s2_extend_tile(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    kb: int,
    choice: u32,
) -> (tile2: TcBf16TileStep)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        tc_bf16_tile_valid(rv, acc, tile),
        tile.hi - tile.lo == 64 && 0 <= kb < 4,
    ensures
        resolve_bf16_dot(tile.dots[kb], rv.base.arch, choice) is Some,
        s2_tile_extended(rv, acc, tile, kb, choice, tile2),
{
    reveal(tc_bf16_tile_valid);
    let dot = tile.dots[kb];
    let w_kb1 = resolve_bf16_dot(dot, rv.base.arch, choice)->Some_0;
    assert(resolve_bf16_dot(dot, rv.base.arch, choice) == Some(w_kb1)) by {
        assert(resolve_bf16_dot(dot, rv.base.arch, tile.choices[kb]) == Some(
            tile.num_words[kb + 1],
        ));
        assert(dot.permits(rv.base.arch, tile.num_words[kb + 1]));
    }
    let (dots_f, words_f, chs_f) = lemma_s2_extend_rec(
        rv,
        acc,
        tile,
        (kb + 1) as nat,
        (
            tile.dots.subrange(0, kb + 1),
            tile.num_words.subrange(0, kb + 1).push(w_kb1),
            tile.choices.subrange(0, kb).push(choice),
        ),
    );
    let tile2 = TcBf16TileStep { dots: dots_f, num_words: words_f, choices: chs_f, ..tile };
    assert forall|i: int| 0 <= i <= kb implies (#[trigger] words_f[i]) == tile.num_words[i] by {
        assert(words_f.subrange(0, kb + 2)[i] == tile.num_words.subrange(0, kb + 1)[i]);
    }
    assert forall|i: int| 0 <= i < kb implies (#[trigger] tile2.dots[i]) == tile.dots[i]
        && tile2.choices[i] == tile.choices[i] by {
        assert(dots_f.subrange(0, kb + 1)[i] == tile.dots.subrange(0, kb + 1)[i]);
        assert(chs_f.subrange(0, kb + 1)[i] == tile.choices.subrange(0, kb).push(choice)[i]);
    }
    assert(dots_f.subrange(0, kb + 1)[kb] == dot);
    assert(chs_f.subrange(0, kb + 1)[kb] == choice);
    assert(words_f[kb + 1] == words_f.subrange(0, kb + 2)[kb + 1]);
    assert(words_f[kb + 1] == w_kb1);
    assert(dots_f[kb] == dot);
    assert(chs_f[kb] == choice);
    assert(tc_bf16_tile_valid(rv, acc, tile2));
    tile2
}

proof fn lemma_s2_extend_rec(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    s: nat,
    cur: (Seq<Bf16Dot>, Seq<u32>, Seq<u32>),
) -> (out: (Seq<Bf16Dot>, Seq<u32>, Seq<u32>))
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        tc_bf16_tile_valid(rv, acc, tile),
        tile.hi - tile.lo == 64 && 1 <= s <= 4,
        cur.0.len() == s && cur.1.len() == s + 1 && cur.2.len() == s,
        cur.1[0] as int == tile.num_rescaled,
        forall|i: int|
            0 <= i < s as int ==> {
                let dot = #[trigger] cur.0[i];
                &&& dot.a.len() == 16 && dot.b.len() == 16 && dot.c == cur.1[i]
                &&& (forall|j: int|
                    #![trigger dot.a[j]]
                    #![trigger dot.b[j]]
                    0 <= j < 16 ==> dot.a[j] == tile.p_bf16[16 * i + j] && dot.b[j]
                        == rv.v_halves[tile.lo + 16 * i + j])
                &&& resolve_bf16_dot(dot, rv.base.arch, cur.2[i]) == Some(cur.1[i + 1])
            },
    ensures
        out.0.len() == 4 && out.1.len() == 5 && out.2.len() == 4,
        out.0.subrange(0, s as int) == cur.0 && out.1.subrange(0, s as int + 1) == cur.1
            && out.2.subrange(0, s as int) == cur.2,
        out.1[0] as int == tile.num_rescaled,
        forall|i: int|
            0 <= i < 4 ==> {
                let dot = #[trigger] out.0[i];
                &&& dot.a.len() == 16 && dot.b.len() == 16 && dot.c == out.1[i]
                &&& (forall|j: int|
                    #![trigger dot.a[j]]
                    #![trigger dot.b[j]]
                    0 <= j < 16 ==> dot.a[j] == tile.p_bf16[16 * i + j] && dot.b[j]
                        == rv.v_halves[tile.lo + 16 * i + j])
                &&& resolve_bf16_dot(dot, rv.base.arch, out.2[i]) == Some(out.1[i + 1])
            },
    decreases 4 - s,
{
    if s == 4 {
        cur
    } else {
        reveal(TcStage1RowVecs::valid);
        reveal(tc_online_acc_inv);
        reveal(tc_bf16_tile_valid);
        let arch = rv.base.arch;
        lemma_tc_hw_bounds(arch);
        lemma_s2_prefix_word_bound(rv, acc, tile, cur, s);
        let a_s = Seq::new(16nat, |j: int| tile.p_bf16[16 * (s as int) + j]);
        let b_s = Seq::new(16nat, |j: int| rv.v_halves[tile.lo + 16 * (s as int) + j]);
        let dot_s = Bf16Dot { a: a_s, b: b_s, c: cur.1[s as int] };
        assert forall|j: int| #![trigger dot_s.a[j]] #![trigger dot_s.b[j]] 0 <= j < 16 implies {
            let av = Storage::Bf16.decode(dot_s.a[j] as int);
            let bv = Storage::Bf16.decode(dot_s.b[j] as int);
            Storage::Bf16.finite(dot_s.a[j] as int) && 0real <= av <= 129real / 128real
                && Storage::Bf16.finite(dot_s.b[j] as int) && abs(bv) <= 1real
        } by {
            let idx = 16 * (s as int) + j;
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + idx,
                tile.m_new,
                tile.p_bf16[idx],
                tile.mass_w[idx],
            ));
        }
        let w_s = lemma_s2_dot_feasible(arch, dot_s);
        assert(resolve_bf16_dot(dot_s, arch, w_s) == Some(w_s));
        let next = (cur.0.push(dot_s), cur.1.push(w_s), cur.2.push(w_s));
        let out = lemma_s2_extend_rec(rv, acc, tile, s + 1, next);
        assert(out.0.subrange(0, s as int) =~= cur.0 && out.1.subrange(0, s as int + 1) =~= cur.1
            && out.2.subrange(0, s as int) =~= cur.2);
        out
    }
}

proof fn lemma_s2_prefix_word_bound(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
    cur: (Seq<Bf16Dot>, Seq<u32>, Seq<u32>),
    s: nat,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        tc_bf16_tile_valid(rv, acc, tile),
        tile.hi - tile.lo == 64 && s <= 4,
        cur.0.len() >= s && cur.1.len() >= s + 1 && cur.2.len() >= s,
        cur.1[0] as int == tile.num_rescaled,
        forall|i: int|
            0 <= i < s as int ==> {
                let dot = #[trigger] cur.0[i];
                &&& dot.a.len() == 16 && dot.b.len() == 16 && dot.c == cur.1[i]
                &&& (forall|j: int|
                    #![trigger dot.a[j]]
                    #![trigger dot.b[j]]
                    0 <= j < 16 ==> dot.a[j] == tile.p_bf16[16 * i + j] && dot.b[j]
                        == rv.v_halves[tile.lo + 16 * i + j])
                &&& resolve_bf16_dot(dot, rv.base.arch, cur.2[i]) == Some(cur.1[i + 1])
            },
    ensures
        Storage::F32.finite(cur.1[s as int] as int),
        abs(Storage::F32.decode(cur.1[s as int] as int)) <= (1real + (12 * s) as real
            / 16777216real) * (abs(Storage::F32.decode(tile.num_rescaled)) + sum_bf16_prefix(
            tile.p_bf16,
            16 * s,
        )) + (4 * s) as real / 16777216real,
        abs(Storage::F32.decode(cur.1[s as int] as int)) <= 20000real,
    decreases s,
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    reveal(tc_bf16_tile_valid);
    lemma_tc_hw_bounds(rv.base.arch);
    lemma_tc_online_rescale_step(rv, acc, tile.m_new, tile.m_new_ideal, tile.alpha);
    lemma_tc_tile_exact_prefix(rv, acc, tile, 16 * s);
    let nv0 = Storage::F32.decode(tile.num_rescaled);
    let mv0 = Storage::F32.decode(tile.mass_rescaled);
    let sb = sum_bf16_prefix(tile.p_bf16, 16 * s);
    let sm = sum_f32_prefix(tile.mass_w, 16 * s);
    let tiny = 1real / 1000000000000000real;
    assert(abs(nv0) <= 10000real && 0real <= sb <= 66real) by (nonlinear_arith)
        requires
            0 <= acc.t < 128 && 0 <= tile.lo <= 4096 && s <= 4,
            0real <= mv0 <= (3real / 2real + ((acc.t + 1) as real) / 1024real + (tile.lo as real)
                / 1048576real) * (tile.lo as real),
            abs(nv0) <= (33real / 32real + ((acc.t + 1) as real) / 1048576real + (tile.lo as real)
                / 524288real) * mv0 + ((acc.t + 1 + tile.lo) as real) / 4194304real,
            0real <= sm <= ((16 * s) as real) * (129real / 128real),
            0real <= sb <= (257real / 256real) * sm + ((16 * s) as real) * two(-134),
            0real < two(-134) < tiny && tiny == 1real / 1000000000000000real,
    ;
    if s == 0 {
        reveal(sum_bf16_prefix);
    } else {
        let sm1 = (s - 1) as nat;
        lemma_s2_prefix_word_bound(rv, acc, tile, cur, sm1);
        let dot = cur.0[sm1 as int];
        let out_w = cur.1[s as int];
        assert(dot.permits(rv.base.arch, out_w));
        let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
        assert forall|j: int| #![trigger dot.a[j]] #![trigger dot.b[j]] 0 <= j < 16 implies {
            let av = Storage::Bf16.decode(dot.a[j] as int);
            let bv = Storage::Bf16.decode(dot.b[j] as int);
            dot.a[j] == tile.p_bf16[(16 * sm1) as int + j] && dot.b[j] == v_slice[(16 * sm1) as int
                + j] && Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
                && Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
        } by {
            let idx = (16 * sm1) as int + j;
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + idx,
                tile.m_new,
                tile.p_bf16[idx],
                tile.mass_w[idx],
            ));
        }
        lemma_prefix_split16(tile.p_bf16, v_slice, dot.a, dot.b, 16 * sm1, 16);
        assert forall|i: int| 0 <= i < 16 * sm1 implies Storage::Bf16.decode(
            #[trigger] tile.p_bf16[i] as int,
        ) >= 0real by {
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + i,
                tile.m_new,
                tile.p_bf16[i],
                tile.mass_w[i],
            ));
        }
        lemma_sum_bf16_nonneg(tile.p_bf16, 16 * sm1);
        lemma_tc_bf16_dot_step_err(rv.base.arch, dot, out_w);
        let prev_v = Storage::F32.decode(cur.1[sm1 as int] as int);
        let out_v = Storage::F32.decode(out_w as int);
        let sb_prev = sum_bf16_prefix(tile.p_bf16, 16 * sm1);
        let step_pb = sum_bf16_prefix(dot.a, 16);
        let step_sp = sum_bf16_prod_prefix(dot.a, dot.b, 16);
        assert(abs(step_sp) <= step_pb && sb == sb_prev + step_pb);
        assert(abs(out_v) <= (1real + (12 * s) as real / 16777216real) * (abs(nv0) + sb) + (4
            * s) as real / 16777216real && abs(out_v) <= 20000real) by (nonlinear_arith)
            requires
                1 <= s <= 4 && sm1 == (s - 1) as nat,
                0real <= abs(nv0) <= 10000real && 0real <= sb <= 66real,
                0real <= sb_prev && 0real <= step_pb && sb == sb_prev + step_pb && abs(step_sp)
                    <= step_pb,
                abs(prev_v) <= (1real + (12 * sm1) as real / 16777216real) * (abs(nv0) + sb_prev)
                    + (4 * sm1) as real / 16777216real,
                abs(out_v - (prev_v + step_sp)) <= (11real / 16777216real) * (abs(prev_v) + step_pb)
                    + 3real / 16777216real,
        ;
    }
}

} // verus!
