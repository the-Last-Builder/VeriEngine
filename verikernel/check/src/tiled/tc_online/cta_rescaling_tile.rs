//! Complete a rescaled output cell with a feasible sequence of width-16 dots.
use super::cta_mma_dot_feas::*;
use super::error_p_hw::*;
use super::error_p_rescale::*;
use super::error_p_tile_aux::*;
use super::error_p_weight::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn alpha_ok(prev: int, next: int, alpha: int) -> bool {
    let f = Storage::F32;
    &&& f.finite(alpha) && 0real <= f.decode(alpha) <= 1real + 1real / 1048576real
    &&& (f.decode(prev) == f.decode(next) ==> alpha == 0x3f80_0000 && f.decode(alpha) == 1real)
    &&& Cut::point(f.decode(alpha)).sub(Cut::point(f.decode(prev) - f.decode(next)).exp()).abs().le(
        Cut::point(f.decode(alpha) / 16384real + two(-123)),
    )
}

pub open spec fn rescaled_cell(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
) -> bool {
    let f = Storage::F32;
    &&& 0 <= acc.t < rv.base.t_max as int <= 128
    &&& f.finite(tile.m_new) && tile.m_new_ideal.wf()
    &&& -16real <= f.decode(acc.m_word) <= f.decode(tile.m_new) <= 16real
    &&& alpha_ok(acc.m_word, tile.m_new, tile.alpha)
    &&& mul_rn_f32(rv.base.arch, acc.num_word, tile.alpha).allows(tile.num_rescaled)
    &&& mul_rn_f32(rv.base.arch, acc.mass_word, tile.alpha).allows(tile.mass_rescaled)
}

pub proof fn lemma_rescaled_bounds(rv: TcStage1RowVecs, acc: TcOnlineAccState, tile: TcBf16TileStep)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        rescaled_cell(rv, acc, tile),
    ensures
        Storage::F32.finite(tile.num_rescaled) && abs(Storage::F32.decode(tile.num_rescaled))
            <= 10000real,
        Storage::F32.finite(tile.mass_rescaled) && 0real <= Storage::F32.decode(tile.mass_rescaled)
            <= 10000real,
{
    lemma_tc_online_rescale_step(rv, acc, tile.m_new, tile.m_new_ideal, tile.alpha);
    let a = TcOnlineAccState {
        t: acc.t + 1,
        k_done: acc.k_done,
        m_word: tile.m_new,
        m_ideal: tile.m_new_ideal,
        num_word: tile.num_rescaled,
        mass_word: tile.mass_rescaled,
        mass_ge_one: acc.mass_ge_one && Storage::F32.decode(acc.m_word) == Storage::F32.decode(
            tile.m_new,
        ),
    };
    assert(tc_online_acc_inv(rv, a));
    reveal(tc_online_acc_inv);
    let m = Storage::F32.decode(a.mass_word);
    let n = Storage::F32.decode(a.num_word);
    assert(m <= 10000real && abs(n) <= 10000real) by (nonlinear_arith)
        requires
            0 <= a.t <= 128,
            0 <= a.k_done <= 4096,
            0real <= m <= (3real / 2real + a.t as real / 1024real + a.k_done as real / 1048576real)
                * a.k_done as real,
            abs(n) <= (33real / 32real + a.t as real / 1048576real + a.k_done as real / 524288real)
                * m + ((a.t + a.k_done) as real) / 4194304real,
    ;
}

pub open spec fn tile_mass_ok(rv: TcStage1RowVecs, tile: TcBf16TileStep) -> bool {
    let f = Storage::F32;
    let bc = tile.hi - tile.lo;
    let mv = f.decode(tile.mass_rescaled);
    let out = f.decode(tile.mass_next);
    let exact = mv + sum_f32_prefix(tile.mass_w, bc as nat);
    &&& f.finite(tile.mass_next) && out >= mv
    &&& ((exists|j: int|
        tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && f.decode(rv.base.scores[j])
            == f.decode(tile.m_new)) ==> out >= 1real)
    &&& abs(out - exact) <= ((bc as real) / 8388608real) * exact + (2 * bc) as real * two(-149)
}

pub open spec fn tile_weights_ok(rv: TcStage1RowVecs, tile: TcBf16TileStep) -> bool {
    let bc = tile.hi - tile.lo;
    &&& (bc == 32 || bc == 64) && 0 <= tile.lo && tile.hi <= rv.base.seq_len
    &&& tile.p_bf16.len() == bc && tile.mass_w.len() == bc
    &&& (forall|i: int|
        0 <= i < bc ==> #[trigger] tc_bf16_weight_pair_ok(
            rv,
            tile.lo + i,
            tile.m_new,
            tile.p_bf16[i],
            tile.mass_w[i],
        ))
}

/// Each output cell gets a complete chain before either backend consumes the tile.
proof fn lemma_dot_chain(rv: TcStage1RowVecs, tile: TcBf16TileStep, n: nat) -> (chain: (
    Seq<Bf16Dot>,
    Seq<u32>,
))
    requires
        rv.valid(),
        tile_weights_ok(rv, tile),
        16 * n <= tile.hi - tile.lo,
        Storage::F32.finite(tile.num_rescaled) && abs(Storage::F32.decode(tile.num_rescaled))
            <= 10000real,
    ensures
        chain.0.len() == n && chain.1.len() == n + 1 && chain.1[0] as int == tile.num_rescaled,
        Storage::F32.finite(chain.1[n as int] as int),
        abs(Storage::F32.decode(chain.1[n as int] as int)) <= 10000real + 20real * n as real,
        forall|s: int|
            0 <= s < n ==> {
                let dot = #[trigger] chain.0[s];
                &&& dot.a.len() == 16 && dot.b.len() == 16 && dot.c == chain.1[s]
                &&& (forall|j: int|
                    #![trigger dot.a[j]]
                    #![trigger dot.b[j]]
                    0 <= j < 16 ==> dot.a[j] == tile.p_bf16[16 * s + j] && dot.b[j]
                        == rv.v_halves[tile.lo + 16 * s + j])
                &&& resolve_bf16_dot(dot, rv.base.arch, 0u32) == Some(chain.1[s + 1])
            },
    decreases n,
{
    if n == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(Storage::F32.bits()) == 4294967296) by (compute);
        assert(0 <= tile.num_rescaled <= u32::MAX);
        return (Seq::empty(), seq![tile.num_rescaled as u32]);
    }
    let k = (n - 1) as nat;
    let (dots, words) = lemma_dot_chain(rv, tile, k);
    let start = (16 * k) as int;
    let dot = Bf16Dot {
        a: tile.p_bf16.subrange(start, start + 16),
        b: rv.v_halves.subrange(tile.lo + start, tile.lo + start + 16),
        c: words[k as int],
    };
    reveal(TcStage1RowVecs::valid);
    assert forall|j: int| #![trigger dot.a[j]] #![trigger dot.b[j]] 0 <= j < 16 implies {
        let a = dot.a[j] as int;
        let b = dot.b[j] as int;
        &&& Storage::Bf16.finite(a) && 0real <= Storage::Bf16.decode(a) <= 129real / 128real
        &&& Storage::Bf16.finite(b) && abs(Storage::Bf16.decode(b)) <= 1real
    } by {
        let i = start + j;
        assert(tc_bf16_weight_pair_ok(rv, tile.lo + i, tile.m_new, tile.p_bf16[i], tile.mass_w[i]));
        if !rv.base.active[tile.lo + i] {
            reveal(vstd::arithmetic::power::pow);
            assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real) by (compute);
        }
        assert(dot.b[j] == rv.v_halves[tile.lo + i]);
    }
    let w = lemma_bf16_dot_feasible(dot, rv.base.arch, 0u32);
    lemma_tc_bf16_dot_step_err(rv.base.arch, dot, w);
    assert(abs(Storage::F32.decode(w as int)) <= 10000real + 20real * n as real);
    (dots.push(dot), words.push(w))
}

pub proof fn lemma_complete_tile(
    rv: TcStage1RowVecs,
    acc: TcOnlineAccState,
    tile: TcBf16TileStep,
) -> (out: TcBf16TileStep)
    requires
        rv.valid(),
        tc_online_acc_inv(rv, acc),
        tile.lo == acc.k_done,
        rescaled_cell(rv, acc, tile),
        tile_weights_ok(rv, tile),
        tile_mass_ok(rv, tile),
    ensures
        tc_bf16_tile_valid(rv, acc, out),
        out == (TcBf16TileStep {
            dots: out.dots,
            num_words: out.num_words,
            choices: out.choices,
            ..tile
        }),
        forall|i: int| 0 <= i < out.choices.len() ==> #[trigger] out.choices[i] == 0u32,
{
    lemma_rescaled_bounds(rv, acc, tile);
    let n = ((tile.hi - tile.lo) / 16) as nat;
    let (dots, num_words) = lemma_dot_chain(rv, tile, n);
    let out = TcBf16TileStep { dots, num_words, choices: Seq::new(n, |_: int| 0u32), ..tile };
    reveal(tc_bf16_tile_valid);
    out
}

} // verus!
