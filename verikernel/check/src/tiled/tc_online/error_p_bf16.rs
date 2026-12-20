//! Two-stage BF16-weight online rowwise rescaling tile-step proof
//! (`lemma_tc_online_tile_step`) and public re-exports of the complete Stage-2
//! online rescaling lemma family.
use super::error_p_arith::*;
use super::error_p_cut_tile::*;
pub use super::error_p_epilogue::*;
pub use super::error_p_hw::*;
pub use super::error_p_rescale::*;
pub use super::error_p_tile_aux::*;
pub use super::error_p_weight::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::*;
use vstd::prelude::*;

verus! {

/// Inductive Stage-2 `Bf16Dot` chain over `0 <= s <= bc / 16 <= 4` width-16 steps.
pub proof fn lemma_tc_stage2_dot_chain(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    tile: TcBf16TileStep,
    s: nat,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, st),
        tc_bf16_tile_valid(rv, st, tile),
        s <= ((tile.hi - tile.lo) / 16) as nat,
    ensures
        ({
            let f32t = Storage::F32;
            let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
            let nv0 = f32t.decode(tile.num_rescaled);
            let nvs = f32t.decode(tile.num_words[s as int] as int);
            let mv_next = f32t.decode(tile.mass_next);
            let sb = sum_bf16_prefix(tile.p_bf16, 16 * s);
            let sp = sum_bf16_prod_prefix(tile.p_bf16, v_slice, 16 * s);
            &&& f32t.finite(tile.num_words[s as int] as int)
            &&& abs(nvs) <= (1real + (12 * s) as real / 16777216real) * (abs(nv0) + sb) + (4
                * s) as real / 16777216real
            &&& abs(nvs - (nv0 + sp)) <= ((13 * s) as real / 16777216real) * mv_next + (4
                * s) as real / 16777216real
        }),
    decreases s,
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    reveal(tc_bf16_tile_valid);
    let f32t = Storage::F32;
    let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
    let nv0 = f32t.decode(tile.num_rescaled);
    let mv0 = f32t.decode(tile.mass_rescaled);
    let mv_next = f32t.decode(tile.mass_next);
    lemma_tc_hw_bounds(rv.base.arch);
    lemma_tc_online_rescale_step(rv, st, tile.m_new, tile.m_new_ideal, tile.alpha);
    if s == 0 {
        reveal(sum_bf16_prefix);
        reveal(sum_bf16_prod_prefix);
    } else {
        let sm1 = (s - 1) as nat;
        let bc = tile.hi - tile.lo;
        lemma_tc_stage2_dot_chain(rv, st, tile, sm1);
        lemma_tc_tile_exact_prefix(rv, st, tile, bc as nat);
        lemma_tc_tile_exact_prefix(rv, st, tile, 16 * sm1);
        lemma_tc_tile_exact_prefix(rv, st, tile, 16 * s);
        let dot = tile.dots[sm1 as int];
        let out_w = tile.num_words[s as int];
        let prev_w = tile.num_words[sm1 as int];
        let prev_v = f32t.decode(prev_w as int);
        assert(resolve_bf16_dot(dot, rv.base.arch, tile.choices[sm1 as int]) == Some(out_w));
        assert(dot.permits(rv.base.arch, out_w));
        let sb_prev = sum_bf16_prefix(tile.p_bf16, 16 * sm1);
        let sp_prev = sum_bf16_prod_prefix(tile.p_bf16, v_slice, 16 * sm1);
        let sb_cur = sum_bf16_prefix(tile.p_bf16, 16 * s);
        let sp_cur = sum_bf16_prod_prefix(tile.p_bf16, v_slice, 16 * s);
        let sum_mw = sum_f32_prefix(tile.mass_w, bc as nat);
        assert forall|i: int| 0 <= i < bc implies Storage::F32.decode(#[trigger] tile.mass_w[i])
            >= 0real by {
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + i,
                tile.m_new,
                tile.p_bf16[i],
                tile.mass_w[i],
            ));
        }
        lemma_sum_f32_mono(tile.mass_w, 16 * s, bc as nat);
        assert forall|j: int| #![trigger dot.a[j]] #![trigger dot.b[j]] 0 <= j < 16 implies {
            let av = Storage::Bf16.decode(dot.a[j] as int);
            let bv = Storage::Bf16.decode(dot.b[j] as int);
            &&& dot.a[j] == tile.p_bf16[(16 * sm1) as int + j]
            &&& dot.b[j] == v_slice[(16 * sm1) as int + j]
            &&& Storage::Bf16.finite(dot.a[j] as int) && 0real <= av <= 129real / 128real
            &&& Storage::Bf16.finite(dot.b[j] as int) && abs(bv) <= 1real
        } by {
            let i = (16 * sm1) as int + j;
            assert(tile.dots[sm1 as int] == dot);
            assert(v_slice[i] == rv.v_halves[tile.lo + i]);
            assert(tc_bf16_weight_pair_ok(
                rv,
                tile.lo + i,
                tile.m_new,
                tile.p_bf16[i],
                tile.mass_w[i],
            ));
        }
        lemma_prefix_split16(tile.p_bf16, v_slice, dot.a, dot.b, 16 * sm1, 16);
        lemma_sum_bf16_nonneg(dot.a, 16);
        let tiny = 1real / 1000000000000000real;
        let s_tot = mv0 + sum_mw;
        assert(0real <= mv0 <= 8192real && 0real <= sum_mw <= 65real && abs(nv0) <= (17real
            / 16real) * mv0 + 1real / 512real && 0real <= sb_cur <= (257real / 256real) * sum_mw
            + 64real * tiny) by (nonlinear_arith)
            requires
                0 <= st.t < 128 && (bc == 32 || bc == 64) && 0 <= tile.lo <= 4096,
                1 <= s && (16 * s) as int <= bc,
                0real <= mv0 <= (3real / 2real + ((st.t + 1) as real) / 1024real + (tile.lo as real)
                    / 1048576real) * (tile.lo as real),
                abs(nv0) <= (33real / 32real + ((st.t + 1) as real) / 1048576real + (
                tile.lo as real) / 524288real) * mv0 + ((st.t + 1 + tile.lo) as real) / 4194304real,
                0real <= sum_f32_prefix(tile.mass_w, 16 * s) <= sum_mw <= (bc as real) * (129real
                    / 128real),
                0real <= sb_cur <= (257real / 256real) * sum_f32_prefix(tile.mass_w, 16 * s) + (16
                    * s) as real * two(-134),
                0real < two(-134) < tiny && tiny == 1real / 1000000000000000real,
        ;
        assert(s_tot <= (1real + 129real / 16777216real) * (mv_next + 128real * tiny))
            by (nonlinear_arith)
            requires
                bc == 32 || bc == 64,
                0real <= s_tot && s_tot == mv0 + sum_mw && 0real <= mv_next,
                abs(mv_next - s_tot) <= ((bc as real) / 8388608real) * s_tot + (2 * bc) as real
                    * two(-149),
                0real < two(-149) < tiny && tiny == 1real / 1000000000000000real,
        ;
        let step_pb = sum_bf16_prefix(dot.a, 16);
        let step_sp = sum_bf16_prod_prefix(dot.a, dot.b, 16);
        assert(abs(prev_v) <= 20000real && abs(prev_v) + step_pb <= (9real / 8real) * mv_next
            + 1real / 128real) by (nonlinear_arith)
            requires
                1 <= s <= 4 && sm1 == (s - 1) as nat,
                0real <= mv0 <= 8192real && 0real <= sum_mw <= 65real && 0real <= mv_next,
                s_tot == mv0 + sum_mw && s_tot <= (1real + 129real / 16777216real) * (mv_next
                    + 128real * tiny),
                abs(nv0) <= (17real / 16real) * mv0 + 1real / 512real,
                0real <= sb_cur <= (257real / 256real) * sum_mw + 64real * tiny,
                0real <= sb_prev && 0real <= step_pb && sb_cur == sb_prev + step_pb,
                abs(prev_v) <= (1real + (12 * sm1) as real / 16777216real) * (abs(nv0) + sb_prev)
                    + (4 * sm1) as real / 16777216real,
                tiny == 1real / 1000000000000000real,
        ;
        lemma_tc_bf16_dot_step_err(rv.base.arch, dot, out_w);
        let out_v = f32t.decode(out_w as int);
        assert(abs(out_v) <= (1real + (12 * s) as real / 16777216real) * (abs(nv0) + sb_cur) + (4
            * s) as real / 16777216real && abs(out_v - (nv0 + sp_cur)) <= ((13 * s) as real
            / 16777216real) * mv_next + (4 * s) as real / 16777216real) by (nonlinear_arith)
            requires
                1 <= s <= 4 && sm1 == (s - 1) as nat,
                0real <= mv_next && 0real <= sb_prev && 0real <= step_pb && sb_cur == sb_prev
                    + step_pb,
                sp_cur == sp_prev + step_sp && abs(step_sp) <= step_pb,
                abs(prev_v) <= (1real + (12 * sm1) as real / 16777216real) * (abs(nv0) + sb_prev)
                    + (4 * sm1) as real / 16777216real,
                abs(prev_v - (nv0 + sp_prev)) <= ((13 * sm1) as real / 16777216real) * mv_next + (4
                    * sm1) as real / 16777216real,
                abs(out_v - (prev_v + step_sp)) <= (11real / 16777216real) * (abs(prev_v) + step_pb)
                    + 3real / 16777216real,
                abs(prev_v) + step_pb <= (9real / 8real) * mv_next + 1real / 128real,
        ;
    }
}

/// Complete one-tile online transition (`Bc = 32 | 64`): rescales `(num, mass)` by `alpha`,
/// executes `Bc / 16` Stage-2 `Bf16Dot(P_bf16, V_bf16)` steps on `num` + F32/BF16 mass sum,
/// preserving `tc_online_acc_inv` and exact `Samples::fold` ideal `Cut`s.
pub proof fn lemma_tc_online_tile_step(
    rv: TcStage1RowVecs,
    st: TcOnlineAccState,
    tile: TcBf16TileStep,
)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, st),
        tc_bf16_tile_valid(rv, st, tile),
    ensures
        tc_online_acc_inv(
            rv,
            TcOnlineAccState {
                t: st.t + 1,
                k_done: tile.hi,
                m_word: tile.m_new,
                m_ideal: tile.m_new_ideal,
                num_word: tile.num_words.last() as int,
                mass_word: tile.mass_next,
                mass_ge_one: (st.mass_ge_one && Storage::F32.decode(st.m_word)
                    == Storage::F32.decode(tile.m_new)) || exists|j: int|
                    tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                        rv.base.scores[j],
                    ) == Storage::F32.decode(tile.m_new),
            },
        ),
{
    reveal(TcStage1RowVecs::valid);
    reveal(tc_online_acc_inv);
    reveal(tc_bf16_tile_valid);
    lemma_tc_hw_bounds(rv.base.arch);
    let bc = tile.hi - tile.lo;
    let n_steps = (bc / 16) as nat;
    lemma_tc_online_rescale_step(rv, st, tile.m_new, tile.m_new_ideal, tile.alpha);
    lemma_tc_tile_exact_prefix(rv, st, tile, bc as nat);
    lemma_tc_stage2_dot_chain(rv, st, tile, n_steps);
    let f32t = Storage::F32;
    let xs = rv.samples();
    let exact0 = xs.fold(0, rv.base.seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let m_cut = Cut::point(f32t.decode(tile.m_new));
    let pk = xs.fold(0, tile.hi, m_cut);
    let v_slice = rv.v_halves.subrange(tile.lo, tile.hi);
    let nv0 = f32t.decode(tile.num_rescaled);
    let mv0 = f32t.decode(tile.mass_rescaled);
    let nv_next = f32t.decode(tile.num_words.last() as int);
    let mv_next = f32t.decode(tile.mass_next);
    let sum_pb = sum_bf16_prefix(tile.p_bf16, bc as nat);
    let sum_sp = sum_bf16_prod_prefix(tile.p_bf16, v_slice, bc as nat);
    let sum_mw = sum_f32_prefix(tile.mass_w, bc as nat);
    let dn_tile = nv_next - (nv0 + sum_sp);
    let dm_tile = mv_next - (mv0 + sum_mw);
    assert(tile.num_words.last() == tile.num_words[n_steps as int] && 16 * n_steps == bc as nat);
    assert(abs(dn_tile) <= ((bc as real) / 16777216real) * mv_next + (bc as real) / 67108864real
        && abs(nv_next) <= (1real + 48real / 16777216real) * (abs(nv0) + sum_pb) + 16real
        / 16777216real) by (nonlinear_arith)
        requires
            (bc == 32 || bc == 64) && n_steps == (bc / 16) as nat,
            0real <= mv_next && 0real <= abs(nv0) + sum_pb,
            abs(dn_tile) <= ((13 * n_steps) as real / 16777216real) * mv_next + (4
                * n_steps) as real / 16777216real,
            abs(nv_next) <= (1real + (12 * n_steps) as real / 16777216real) * (abs(nv0) + sum_pb)
                + (4 * n_steps) as real / 16777216real,
    ;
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
    weighted_range::lemma_fold_bound(xs, 0, rv.base.seq_len, Cut::point(0real), Cut::point(1real));
    lemma_fold(xs, 0, tile.hi, m_cut);
    let exact_b = tc_err_at(st.t + 1, tile.lo, mv0) + (15real / 1024real) * sum_mw + (12
        * bc) as real / 16777216real;
    assert(exact_b >= 0real) by (nonlinear_arith)
        requires
            0 <= st.t < 128 && (bc == 32 || bc == 64) && 0 <= tile.lo <= 4096,
            0real <= mv0 && 0real <= sum_mw,
            exact_b == (15real / 1024real + (3 * (st.t + 1)) as real / 16384real + (tile.lo as real)
                / 2097152real) * mv0 + ((st.t + 1 + tile.lo) as real) / 1048576real + (15real
                / 1024real) * sum_mw + (12 * bc) as real / 16777216real,
    ;
    lemma_tc_cut_add_tail(
        TcCutTailCtx {
            y,
            p_num: pk.numerator,
            p_mass: pk.mass,
            nv_ex: nv0 + sum_sp,
            mv_ex: mv0 + sum_mw,
            dn: dn_tile,
            dm: dm_tile,
            exact_bound: exact_b,
        },
    );
    lemma_tc_tile_arith(
        TcTileArithCtx {
            t: st.t + 1,
            lo: tile.lo,
            bc,
            mv0,
            mv_next,
            nv0,
            nv_next,
            sum_pb,
            sum_mw,
            dn_tile,
            dm_tile,
        },
    );
    lemma_point(exact_b + abs(dn_tile) + abs(dm_tile));
    lemma_point(tc_err_at(st.t + 1, tile.hi, mv_next));
    limits::lemma_point_order(
        exact_b + abs(dn_tile) + abs(dm_tile),
        tc_err_at(st.t + 1, tile.hi, mv_next),
    );
}

} // verus!
