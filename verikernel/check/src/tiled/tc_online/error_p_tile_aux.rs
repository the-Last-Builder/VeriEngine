//! Stage-2 BF16-weight tile validity predicate, exact-prefix `Cut` telescoping,
//! and width-16 `Bf16Dot` chain bounds supporting `error_p_bf16`.
use super::error_p_cut_tile::*;
use super::error_p_hw::*;
use super::error_p_rescale::*;
use super::error_p_weight::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::satisfaction::general::*;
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

/// Opaque validity predicate for a `bc in {32, 64}` Stage-2 tile transition.
#[verifier::opaque]
pub open spec fn tc_bf16_tile_valid(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    tile: TcBf16TileStep,
) -> bool {
    let f32t = Storage::F32;
    let bc = tile.hi - tile.lo;
    let n_steps = bc / 16;
    let mv0 = f32t.decode(tile.mass_rescaled);
    let mv_next = f32t.decode(tile.mass_next);
    let sum_mw = sum_f32_prefix(tile.mass_w, bc as nat);
    let hit_tile = exists|j: int|
        tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && f32t.decode(rv.base.scores[j])
            == f32t.decode(tile.m_new);
    &&& (bc == 32 || bc == 64) && tile.lo == st.k_done && tile.hi <= rv.base.seq_len
    &&& 0 <= st.t < rv.base.t_max as int <= 128
    &&& f32t.finite(tile.m_new) && tile.m_new_ideal.wf()
    &&& -16real <= f32t.decode(st.m_word) <= f32t.decode(tile.m_new) <= 16real
    &&& f32t.finite(tile.alpha) && 0real <= f32t.decode(tile.alpha) <= 1real + 1real / 1048576real
    &&& (f32t.decode(st.m_word) == f32t.decode(tile.m_new) ==> tile.alpha == 0x3f80_0000
        && f32t.decode(tile.alpha) == 1real)
    &&& Cut::point(f32t.decode(tile.alpha)).sub(
        Cut::point(f32t.decode(st.m_word) - f32t.decode(tile.m_new)).exp(),
    ).abs().le(Cut::point(f32t.decode(tile.alpha) / 16384real + two(-123)))
    &&& mul_rn_f32(rv.base.arch, st.num_word, tile.alpha).allows(tile.num_rescaled)
    &&& mul_rn_f32(rv.base.arch, st.mass_word, tile.alpha).allows(tile.mass_rescaled)
    &&& tile.p_bf16.len() == bc && tile.mass_w.len() == bc
    &&& tile.dots.len() == n_steps && tile.num_words.len() == n_steps + 1 && tile.choices.len()
        == n_steps
    &&& tile.num_words[0] as int == tile.num_rescaled
    &&& (forall|i: int|
        0 <= i < bc ==> #[trigger] tc_bf16_weight_pair_ok(
            rv,
            tile.lo + i,
            tile.m_new,
            tile.p_bf16[i],
            tile.mass_w[i],
        ))
    &&& (forall|s: int|
        0 <= s < n_steps ==> {
            let dot = #[trigger] tile.dots[s];
            &&& dot.a.len() == 16 && dot.b.len() == 16 && dot.c == tile.num_words[s]
            &&& (forall|j: int|
                #![trigger dot.a[j]]
                #![trigger dot.b[j]]
                0 <= j < 16 ==> dot.a[j] == tile.p_bf16[16 * s + j] && dot.b[j]
                    == rv.v_halves[tile.lo + 16 * s + j])
            &&& resolve_bf16_dot(dot, rv.base.arch, tile.choices[s]) == Some(tile.num_words[s + 1])
        })
    &&& f32t.finite(tile.mass_next) && mv_next >= mv0 && (hit_tile ==> mv_next >= 1real)
    &&& abs(mv_next - (mv0 + sum_mw)) <= ((bc as real) / 8388608real) * (mv0 + sum_mw) + (2
        * bc) as real * two(-149)
}

/// Monotonicity of `sum_f32_prefix` for nonnegative entries.
pub proof fn lemma_sum_f32_mono(ws: Seq<int>, m: nat, n: nat)
    requires
        m <= n <= ws.len(),
        forall|i: int| 0 <= i < n as int ==> Storage::F32.decode(#[trigger] ws[i]) >= 0real,
    ensures
        sum_f32_prefix(ws, m) <= sum_f32_prefix(ws, n),
    decreases n - m,
{
    reveal(sum_f32_prefix);
    if m < n {
        let nm1 = (n - 1) as nat;
        lemma_sum_f32_mono(ws, m, nm1);
        assert(Storage::F32.decode(ws[nm1 as int]) >= 0real);
    }
}

/// Nonnegativity of `sum_bf16_prefix` for nonnegative entries.
pub proof fn lemma_sum_bf16_nonneg(v: Seq<u16>, n: nat)
    requires
        n <= v.len(),
        forall|i: int| 0 <= i < n as int ==> Storage::Bf16.decode(#[trigger] v[i] as int) >= 0real,
    ensures
        0real <= sum_bf16_prefix(v, n),
    decreases n,
{
    reveal(sum_bf16_prefix);
    if n > 0 {
        let nm1 = (n - 1) as nat;
        lemma_sum_bf16_nonneg(v, nm1);
        assert(Storage::Bf16.decode(v[nm1 as int] as int) >= 0real);
    }
}

/// Splits `sum_bf16_prefix` and `sum_bf16_prod_prefix` across a 16-element dot slice.
pub proof fn lemma_prefix_split16(
    p: Seq<u16>,
    v: Seq<u16>,
    da: Seq<u16>,
    db: Seq<u16>,
    off: nat,
    m: nat,
)
    requires
        m <= 16,
        off + m <= p.len() && off + m <= v.len() && da.len() == 16 && db.len() == 16,
        forall|j: int|
            #![trigger da[j]]
            #![trigger db[j]]
            0 <= j < m as int ==> da[j] == p[(off as int) + j] && db[j] == v[(off as int) + j],
    ensures
        sum_bf16_prefix(p, off + m) == sum_bf16_prefix(p, off) + sum_bf16_prefix(da, m),
        sum_bf16_prod_prefix(p, v, off + m) == sum_bf16_prod_prefix(p, v, off)
            + sum_bf16_prod_prefix(da, db, m),
    decreases m,
{
    reveal(sum_bf16_prefix);
    reveal(sum_bf16_prod_prefix);
    if m > 0 {
        let mm1 = (m - 1) as nat;
        assert forall|j: int| #![trigger da[j]] #![trigger db[j]] 0 <= j < mm1 as int implies da[j]
            == p[(off as int) + j] && db[j] == v[(off as int) + j] by {
            assert(0 <= j < m as int);
        }
        lemma_prefix_split16(p, v, da, db, off, mm1);
        assert(da[mm1 as int] == p[(off + mm1) as int] && db[mm1 as int] == v[(off + mm1) as int]);
    }
}

/// Inductive exact-prefix Cut telescoping over `0 <= n <= bc` keys in `tile`.
pub proof fn lemma_tc_tile_exact_prefix(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    tile: TcBf16TileStep,
    n: nat,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, st),
        tc_bf16_tile_valid(rv, st, tile),
        n <= (tile.hi - tile.lo) as nat,
    ensures
        ({
            let f32t = Storage::F32;
            let xs = rv.samples();
            let exact0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let m_cut = Cut::point(f32t.decode(tile.m_new));
            let pk = xs.fold(0, tile.lo + n as int, m_cut);
            let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
            let nv0 = f32t.decode(tile.num_rescaled);
            let mv0 = f32t.decode(tile.mass_rescaled);
            let sp = sum_bf16_prod_prefix(tile.p_bf16, v_slice, n);
            let sb = sum_bf16_prefix(tile.p_bf16, n);
            let sm = sum_f32_prefix(tile.mass_w, n);
            let rk = Cut::point(nv0 + sp).sub(pk.numerator).sub(
                y.mul(Cut::point(mv0 + sm).sub(pk.mass)),
            );
            &&& 0real <= sm <= (n as real) * (129real / 128real)
            &&& 0real <= sb <= (257real / 256real) * sm + (n as real) * two(-134)
            &&& rk.wf()
            &&& rk.abs().le(
                Cut::point(
                    tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * sm + (12 * n) as real
                        / 16777216real,
                ),
            )
        }),
    decreases n,
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    reveal(tc_bf16_tile_valid);
    reveal(sum_bf16_prefix);
    reveal(sum_bf16_prod_prefix);
    reveal(sum_f32_prefix);
    let f32t = Storage::F32;
    let xs = rv.samples();
    let m_cut = Cut::point(f32t.decode(tile.m_new));
    let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
    let nv0 = f32t.decode(tile.num_rescaled);
    let mv0 = f32t.decode(tile.mass_rescaled);
    if n == 0 {
        lemma_tc_online_rescale_step(rv, st, tile.m_new, tile.m_new_ideal, tile.alpha);
        assert(tc_online_acc_inv(
            rv,
            TcOnlineAccState {
                t: st.t + 1,
                k_done: st.k_done,
                m_word: tile.m_new,
                m_ideal: tile.m_new_ideal,
                num_word: tile.num_rescaled,
                mass_word: tile.mass_rescaled,
                mass_ge_one: st.mass_ge_one && f32t.decode(st.m_word) == f32t.decode(tile.m_new),
            },
        ));
        assert(nv0 + 0real == nv0 && mv0 + 0real == mv0 && tile.lo + 0int == tile.lo);
        assert(0real <= (0nat as real) * (129real / 128real) && 0real <= (257real / 256real) * 0real
            + (0nat as real) * two(-134));
        assert(tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * 0real + (12 * 0nat) as real
            / 16777216real == tc_err_at(st.t + 1, tile.lo, mv0));
    } else {
        let nm1 = (n - 1) as nat;
        let i = nm1 as int;
        let k = tile.lo + i;
        lemma_tc_tile_exact_prefix(rv, st, tile, nm1);
        lemma_tc_hw_bounds(rv.base.arch);
        lemma_tc_online_rescale_step(rv, st, tile.m_new, tile.m_new_ideal, tile.alpha);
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
        lemma_point(f32t.decode(tile.m_new));
        assert forall|j: int|
            0 <= j < rv.base.seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
            Cut::point(1real),
        ) by {
            ring::quotient::lemma_abs_point(Storage::Bf16.decode(rv.v_halves[j] as int));
            limits::lemma_point_order(abs(Storage::Bf16.decode(rv.v_halves[j] as int)), 1real);
        }
        weighted_range::lemma_fold_bound(
            xs,
            0,
            rv.base.seq_len,
            Cut::point(0real),
            Cut::point(1real),
        );
        lemma_fold(xs, 0, k, m_cut);
        lemma_term(xs, k, m_cut);
        let exact0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
        let y = exact0.numerator.div(exact0.mass);
        let pk = xs.fold(0, k, m_cut);
        let sp = sum_bf16_prod_prefix(tile.p_bf16, v_slice, nm1);
        let sm = sum_f32_prefix(tile.mass_w, nm1);
        let prev_b = tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * sm + (12
            * nm1) as real / 16777216real;
        assert(prev_b >= 0real) by (nonlinear_arith)
            requires
                0 <= st.t < 128 && 0 <= tile.lo <= 4096 && 0real <= mv0 && 0real <= sm,
                prev_b == (15real / 1024real + (3 * (st.t + 1)) as real / 16384real + (
                tile.lo as real) / 2097152real) * mv0 + ((st.t + 1 + tile.lo) as real) / 1048576real
                    + (15real / 1024real) * sm + (12 * nm1) as real / 16777216real,
        ;
        assert(tc_bf16_weight_pair_ok(rv, k, tile.m_new, tile.p_bf16[i], tile.mass_w[i]));
        let pb = Storage::Bf16.decode(tile.p_bf16[i] as int);
        let mw = f32t.decode(tile.mass_w[i]);
        let vv = Storage::Bf16.decode(v_slice[i] as int);
        let sb = sum_bf16_prefix(tile.p_bf16, nm1);
        assert(v_slice[i] == rv.v_halves[k] && abs(vv) <= 1real);
        assert(0real <= sm + mw <= (n as real) * (129real / 128real) && 0real <= sb + pb <= (257real
            / 256real) * (sm + mw) + (n as real) * two(-134)) by (nonlinear_arith)
            requires
                n == nm1 + 1,
                0real <= sm <= (nm1 as real) * (129real / 128real),
                0real <= mw <= 129real / 128real,
                0real <= sb <= (257real / 256real) * sm + (nm1 as real) * two(-134),
                0real <= pb <= (257real / 256real) * mw + two(-134),
                0real < two(-134),
        ;
        if !rv.base.active[k] {
            addition::lemma_add_zero(pk.numerator);
            addition::lemma_add_zero(pk.mass);
            assert(pb == 0real && mw == 0real && pb * vv == 0real);
            assert(xs.fold(0, tile.lo + n as int, m_cut) == pk);
            let next_b = tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * (sm + mw) + (12
                * n) as real / 16777216real;
            assert(prev_b <= next_b);
            lemma_point(prev_b);
            lemma_point(next_b);
            limits::lemma_point_order(prev_b, next_b);
        } else {
            let e = scaled_score_ideal(rv.d_head, rv.base.dots[k]).sub(m_cut).exp();
            let d_me = choose|d_me: real|
                d_me >= 0real && Cut::point(mw).sub(e).abs().le(#[trigger] Cut::point(d_me)) && abs(
                    pb - mw,
                ) + 2real * d_me <= (15real / 1024real) * mw + 12real / 16777216real;
            let d_pm = abs(pb - mw);
            lemma_tc_cut_key_step(
                TcCutKeyCtx {
                    y,
                    p_num: pk.numerator,
                    p_mass: pk.mass,
                    e,
                    nv: nv0 + sp,
                    mv: mv0 + sm,
                    pb,
                    mw,
                    v: vv,
                    prev_bound: prev_b,
                    d_pm,
                    d_me,
                },
            );
            let pk_next = xs.fold(0, tile.lo + n as int, m_cut);
            assert(pk_next.numerator == pk.numerator.add(e.mul(Cut::point(vv))) && pk_next.mass
                == pk.mass.add(e));
            lemma_point(prev_b + d_pm + 2real * d_me);
            let next_b = tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * (sm + mw) + (12
                * n) as real / 16777216real;
            assert(prev_b + d_pm + 2real * d_me <= next_b) by (nonlinear_arith)
                requires
                    n == nm1 + 1,
                    prev_b == tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * sm + (12
                        * nm1) as real / 16777216real,
                    next_b == tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * (sm + mw)
                        + (12 * n) as real / 16777216real,
                    d_pm + 2real * d_me <= (15real / 1024real) * mw + 12real / 16777216real,
            ;
            lemma_point(next_b);
            limits::lemma_point_order(prev_b + d_pm + 2real * d_me, next_b);
        }
    }
}

} // verus!
