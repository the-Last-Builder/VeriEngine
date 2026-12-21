//! Arithmetic steps of the two local sums, butterfly reduction, and running mass.
use super::cta_rescaling_add::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_tile::*;
use super::error_p_hw::*;
use super::error_p_weight::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::launch::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_mass_zero()
    ensures
        Mass::zero().accum(0, 0, 0),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    lemma_point(0real);
    lemma_mass_leaf(0, 0);
}

pub proof fn lemma_mass_local(
    arch: TargetArch,
    partial: (Mass, int),
    term: (Mass, int),
    k: nat,
) -> (out: int)
    requires
        k < 16,
        partial.0.accum(partial.1, k, k),
        partial.0.exact <= 2real * k as real,
        term.0.ideal.wf(),
        Storage::F32.finite(term.1),
        term.0.exact == Storage::F32.decode(term.1),
        0real <= term.0.exact <= 2real,
        term.0.hit ==> term.0.exact == 1real,
    ensures
        add_rn_f32(arch, partial.1, term.1) == ScalarResult::Finite(set![out]),
        partial.0.plus(term.0).accum(out, k + 1, k + 1),
        partial.0.plus(term.0).exact <= 2real * (k + 1) as real,
{
    let (a, w) = partial;
    let (b, v) = term;
    lemma_add(a.ideal, b.ideal);
    lemma_mass_leaf(v, k);
    lemma_mass_add(arch, (w, a.exact, k), (v, b.exact, 0), k)
}

/// Both operand orders give the same ideal mass and preserve a unit term.
pub proof fn lemma_mass_butterfly(
    arch: TargetArch,
    left: (Mass, int),
    right: (Mass, int),
    depth: nat,
    count: nat,
) -> (out: int)
    requires
        depth <= 17,
        count <= 33,
        left.0.accum(left.1, depth, count),
        right.0.accum(right.1, depth, count),
        left.0.exact <= 2real * count as real,
        right.0.exact <= 2real * count as real,
    ensures
        add_rn_f32(arch, left.1, right.1) == ScalarResult::Finite(set![out]),
        left.0.plus(right.0) == right.0.plus(left.0),
        left.0.plus(right.0).accum(out, depth + 1, 2 * count + 1),
        left.0.plus(right.0).exact <= 2real * (2 * count + 1) as real,
{
    let (a, w) = left;
    let (b, v) = right;
    lemma_add(a.ideal, b.ideal);
    lemma_mass_add(arch, (w, a.exact, count), (v, b.exact, count), depth)
}

pub proof fn lemma_rescaling_samples(rv: TcStage1RowVecs)
    requires
        rv.valid(),
    ensures
        rv.samples().wf(),
        rv.samples().active.len() == rv.base.seq_len,
{
    reveal(TcStage1RowVecs::valid);
    let xs = rv.samples();
    assert forall|j: int| 0 <= j < xs.scores.len() implies (#[trigger] xs.scores[j]).wf()
        && xs.values[j].wf() by {
        assert(tc_scaled_score(rv.d_head, rv.base.dots[j], rv.base.scores[j]));
        lemma_point(Storage::Bf16.decode(rv.v_halves[j] as int));
    }
}

pub open spec fn tile_row_mass(rv: TcStage1RowVecs, tile: TcBf16TileStep) -> Mass {
    let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
    four_stripes(v, tile.hi - tile.lo)
}

pub proof fn lemma_mass_update(rv: TcStage1RowVecs, tile: TcBf16TileStep, w: int) -> (out: int)
    requires
        rv.valid(),
        tile_weights_ok(rv, tile),
        tile.m_new_ideal.wf(),
        Storage::F32.finite(tile.mass_rescaled),
        0real <= Storage::F32.decode(tile.mass_rescaled) <= 10000real,
        ({
            let bc = tile.hi - tile.lo;
            let a = tile_row_mass(rv, tile);
            &&& a.accum(w, (bc / 4 + 2) as nat, (bc + 3) as nat)
            &&& a.exact <= 2real * (bc + 3) as real
        }),
    ensures
        add_rn_f32(rv.base.arch, tile.mass_rescaled, w) == ScalarResult::Finite(set![out]),
        tile_mass_ok(rv, TcBf16TileStep { mass_next: out, ..tile }),
        rv.samples().fold(0, tile.lo, tile.m_new_ideal).mass.add(tile_row_mass(rv, tile).ideal)
            == rv.samples().fold(0, tile.hi, tile.m_new_ideal).mass,
{
    let m = tile.mass_rescaled;
    let f = Storage::F32;
    let xs = rv.samples();
    let bc = tile.hi - tile.lo;
    let mi = tile.m_new_ideal;
    let a = tile_row_mass(rv, tile);
    let v = row_mass(xs, tile.lo, mi, tile.mass_w);
    let d = (bc / 4 + 2) as nat;
    lemma_rescaling_samples(rv);
    lemma_tc_hw_bounds(rv.base.arch);
    lemma_mass_fold(xs, tile.lo, mi, tile.mass_w, bc as nat);
    lemma_mass_permutation(v, bc as nat);
    lemma_mass_leaf(m, d);
    let out = lemma_mass_add(rv.base.arch, (m, f.decode(m), 0), (w, a.exact, (bc + 3) as nat), d);
    lemma_mass_bound(f.decode(m) + a.exact, out, bc);
    if exists|j: int|
        tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && f.decode(rv.base.scores[j])
            == f.decode(tile.m_new) {
        let j = choose|j: int|
            tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && f.decode(rv.base.scores[j])
                == f.decode(tile.m_new);
        let i = j - tile.lo;
        assert(tc_bf16_weight_pair_ok(rv, tile.lo + i, tile.m_new, tile.p_bf16[i], tile.mass_w[i]));
        assert(v[i].hit);
        assert(a.hit);
    }
    out
}

} // verus!
