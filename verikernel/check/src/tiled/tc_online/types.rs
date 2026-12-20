//! Shared ghost bundles, opaque invariants, and dyadic error budgets for
//! two-stage tensor-core contraction and online rowwise rescaling.
use crate::swizzle::*;
use crate::tiled::ctx::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Generalized Stage-1 Scaling & Row Vector Context
// ============================================================================
/// Exact inverse square root `1 / sqrt(d_head)` as a completed `Cut`.
pub open spec fn inv_sqrt_ideal(d_head: u32) -> Cut {
    Cut::point(d_head as real).sqrt().reciprocal()
}

/// Nearest IEEE-754 F32 bit pattern for `1 / sqrt(d_head)` (`d_head in {64, 128}`).
pub open spec fn inv_sqrt_f32_word(d_head: u32) -> int {
    if d_head == 64 {
        0x3e00_0000
    } else {
        0x3db5_04f3
    }
}

/// Exact scaled Stage-1 score `dot / sqrt(d_head)` as a completed `Cut`.
pub open spec fn scaled_score_ideal(d_head: u32, dot: real) -> Cut {
    Cut::point(dot).mul(inv_sqrt_ideal(d_head))
}

/// Stage-1 scaled F32 score accuracy predicate for `d_head in {64, 128}`.
/// Matches `verikernel_model::hardware::scalar::inner_product::scale::scaled`
/// identically when `d_head == 128`.
pub open spec fn tc_scaled_score(d_head: u32, dot: real, score_word: int) -> bool {
    let v = Storage::F32.decode(score_word);
    let ideal = scaled_score_ideal(d_head, dot);
    &&& (d_head == 64 || d_head == 128)
    &&& Storage::F32.finite(score_word)
    &&& -12real < v < 12real
    &&& ideal.wf()
    &&& ideal.above(v - 1real / 4096real)
    &&& ideal.below(v + 1real / 4096real)
}

/// Exact `Samples` built from Stage-1 ideal dots, active mask, and BF16 value halves.
pub open spec fn tc_make_samples(
    d_head: u32,
    dots: Seq<real>,
    active: Seq<bool>,
    v_halves: Seq<u16>,
) -> Samples {
    Samples {
        scores: Seq::new(dots.len(), |j: int| scaled_score_ideal(d_head, dots[j])),
        active,
        values: Seq::new(
            v_halves.len(),
            |j: int| Cut::point(Storage::Bf16.decode(v_halves[j] as int)),
        ),
    }
}

/// Per-row Stage-1 score and Stage-2 BF16 value bundle extending `OnlineRowVecs`
/// for `d_head in {64, 128}`, `seq_len <= 4096`, `bc in {32, 64}`, `t_max <= 128`.
pub ghost struct TcStage1RowVecs {
    pub base: OnlineRowVecs,
    pub d_head: u32,
    pub bc: u32,
    pub v_halves: Seq<u16>,
}

impl TcStage1RowVecs {
    pub open spec fn samples(self) -> Samples {
        tc_make_samples(self.d_head, self.base.dots, self.base.active, self.v_halves)
    }

    #[verifier::opaque]
    pub open spec fn valid(self) -> bool {
        &&& (self.d_head == 64 || self.d_head == 128)
        &&& (self.bc == 32 || self.bc == 64)
        &&& 0 < self.base.seq_len <= 4096
        &&& self.base.t_max <= 128
        &&& self.base.dots.len() == self.base.seq_len
        &&& self.base.scores.len() == self.base.seq_len
        &&& self.base.active.len() == self.base.seq_len
        &&& self.base.v_words.len() == self.base.seq_len
        &&& self.v_halves.len() == self.base.seq_len
        &&& exists|j: int| 0 <= j < self.base.seq_len && self.base.active[j]
        &&& forall|j: int|
            0 <= j < self.base.seq_len ==> #[trigger] tc_scaled_score(
                self.d_head,
                self.base.dots[j],
                self.base.scores[j],
            )
        &&& forall|j: int|
            0 <= j < self.base.seq_len ==> {
                let h = #[trigger] self.v_halves[j] as int;
                &&& Storage::Bf16.finite(h)
                &&& abs(Storage::Bf16.decode(h)) <= 1real
                &&& self.base.v_words[j] == h * 65536
                &&& Storage::F32.finite(self.base.v_words[j])
                &&& Storage::F32.decode(self.base.v_words[j]) == Storage::Bf16.decode(h)
            }
    }
}

// ============================================================================
// 2. Two-Stage Online Accumulator State & Error Budgets
// ============================================================================
/// Per-row running accumulator state for two-stage BF16-weight online rescaling.
pub ghost struct TcOnlineAccState {
    pub t: int,
    pub k_done: int,
    pub m_word: int,
    pub m_ideal: Cut,
    pub num_word: int,
    pub mass_word: int,
    pub mass_ge_one: bool,
}

/// Dyadic error budget for `0 < s_max <= 4096`, `t_max <= 128`, `d_head in {64, 128}`:
/// - `F32`:  `(16384 + 193 * t_max + 2 * s_max) * 2^-20`
/// - `Bf16`: `(24577 + 193 * t_max + 2 * s_max) * 2^-20`
/// Strictly `<= 1/16 = 0.0625` across all `s_max <= 4096, t_max <= 128`.
pub open spec fn tc_online_budget_dy(
    s_max: u32,
    t_max: u32,
    _d_head: u32,
    out_dtype: Storage,
) -> CoreDy {
    let base: int = match out_dtype {
        Storage::F32 => 16384,
        _ => 24577,
    };
    CoreDy { m: (base + 193 * (t_max as int) + 2 * (s_max as int)) as i128, e: -20i64 }
}

/// Pre-narrowing F32 epilogue error budget as a real number.
pub open spec fn tc_f32_budget_real(s_max: u32, t_max: u32) -> real {
    (16384real + 193real * (t_max as real) + 2real * (s_max as real)) / 1048576real
}

/// Running residual error bound after `t` rescalings and `k` accumulated keys.
pub open spec fn tc_err_at(t: int, k: int, mv: real) -> real {
    (15real / 1024real + (3 * t) as real / 16384real + (k as real) / 2097152real) * mv + ((t
        + k) as real) / 1048576real
}

/// Running mass-to-count envelope coefficient `cm(t, k)`.
pub open spec fn tc_cm_at(t: int, k: int) -> real {
    3real / 2real + (t as real) / 1024real + (k as real) / 1048576real
}

/// Running numerator-to-mass envelope coefficient `cn(t, k)`.
pub open spec fn tc_cn_at(t: int, k: int) -> real {
    33real / 32real + (t as real) / 1048576real + (k as real) / 524288real
}

/// Unified inductive invariant for two-stage BF16-weight online rowwise rescaling.
#[verifier::opaque]
pub open spec fn tc_online_acc_inv(rv: TcStage1RowVecs, st: TcOnlineAccState) -> bool {
    let f32t = Storage::F32;
    let xs = rv.samples();
    let seq_len = rv.base.seq_len;
    let t_max = rv.base.t_max;
    let m_cut = Cut::point(f32t.decode(st.m_word));
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let pk = xs.fold(0, st.k_done, m_cut);
    let nv = f32t.decode(st.num_word);
    let mv = f32t.decode(st.mass_word);
    let rk = Cut::point(nv).sub(pk.numerator).sub(y.mul(Cut::point(mv).sub(pk.mass)));
    &&& 0 < seq_len <= 4096
    &&& 0 <= st.t <= t_max as int <= 128
    &&& 0 <= st.k_done <= seq_len
    &&& f32t.finite(st.m_word)
    &&& -16real <= f32t.decode(st.m_word) <= 16real
    &&& st.m_ideal.wf()
    &&& f32t.finite(st.num_word)
    &&& f32t.finite(st.mass_word)
    &&& 0real <= mv <= tc_cm_at(st.t, st.k_done) * (st.k_done as real)
    &&& (st.mass_ge_one ==> mv >= 1real)
    &&& abs(nv) <= tc_cn_at(st.t, st.k_done) * mv + ((st.t + st.k_done) as real) / 4194304real
    &&& rk.wf()
    &&& rk.abs().le(Cut::point(tc_err_at(st.t, st.k_done, mv)))
}

/// Executable tolerance check for `tc_online_budget_dy(s_max, t_max, d_head, out_dtype) <= abs_tol`.
pub fn tc_budget_sufficient(
    s_max: u32,
    t_max: u32,
    d_head: u32,
    out_dtype: Storage,
    abs_tol: CoreDy,
) -> (ok: bool)
    ensures
        ok ==> 0 < s_max <= 4096 && t_max <= 128 && (d_head == 64 || d_head == 128) && (
        out_dtype is Bf16 || out_dtype is F32) && real_dy(
            tc_online_budget_dy(s_max, t_max, d_head, out_dtype),
        ) <= real_dy(abs_tol),
{
    if s_max == 0 || s_max > 4096 || t_max > 128 || (d_head != 64 && d_head != 128) {
        return false;
    }
    let base: i128 = match out_dtype {
        Storage::F32 => 16384i128,
        Storage::Bf16 => 24577i128,
        _ => return false,
    };
    let b = CoreDy { m: base + 193i128 * (t_max as i128) + 2i128 * (s_max as i128), e: -20i64 };
    if !dy_le(b, abs_tol) {
        return false;
    }
    proof {
        lemma_dy_to_rat_wf(b);
        lemma_dy_to_rat_wf(abs_tol);
        lemma_dy_to_rat_def(b);
        lemma_dy_to_rat_def(abs_tol);
        lemma_rat_compare(dy_to_rat(b), dy_to_rat(abs_tol));
    }
    true
}

// ============================================================================
// 3. Bundled Ghost Structs for Stage-1, Stage-2, Shuffle, and Transpose
// ============================================================================
/// Stage-1 BF16 tensor-core inner-product chain (`d_head / 16` steps of width 16).
pub ghost struct TcStage1DotChain {
    pub q: Seq<u16>,
    pub k: Seq<u16>,
    pub dots: Seq<Bf16Dot>,
    pub words: Seq<u32>,
    pub choices: Seq<u32>,
}

/// One `Bc`-wide Stage-2 tile transition bundle (pre-tile rescale + `Bc / 16`
/// width-16 BF16 dots on `num` + tile F32/BF16 mass update).
pub ghost struct TcBf16TileStep {
    pub lo: int,
    pub hi: int,
    pub m_new: int,
    pub m_new_ideal: Cut,
    pub alpha: int,
    pub num_rescaled: int,
    pub mass_rescaled: int,
    pub p_bf16: Seq<u16>,
    pub mass_w: Seq<int>,
    pub dots: Seq<Bf16Dot>,
    pub num_words: Seq<u32>,
    pub choices: Seq<u32>,
    pub mass_next: int,
}

/// 4-lane row-group values (words and ideal cuts) for butterfly reductions.
pub ghost struct Shfl4LaneVals {
    pub w0: int,
    pub w1: int,
    pub w2: int,
    pub w3: int,
    pub i0: Cut,
    pub i1: Cut,
    pub i2: Cut,
    pub i3: Cut,
}

/// Read-only CTA warp execution context for `shfl_reduce` lemmas.
pub ghost struct ShflWarpCtx {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub g: int,
}

/// 16x16 (or 16x8) swizzled shared-memory tile specification for `v_transpose`.
pub ghost struct TransposeTileSpec {
    pub v_base: int,
    pub vt_base: int,
    pub v_stride: int,
    pub vt_stride: int,
    pub v_rows: int,
    pub vt_rows: int,
    pub j0: int,
    pub d0: int,
    pub sw_v: SwizzleKind,
    pub sw_vt: SwizzleKind,
    pub col_major_quads: bool,
}

/// Read-only CTA warp context for `v_transpose` lemmas.
pub ghost struct TransposeWarpCtx {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
    pub g: int,
    pub rid_v: u32,
    pub rid_vt: u32,
    pub range_v: SharedRange,
    pub range_vt: SharedRange,
}

impl TransposeTileSpec {
    /// Quadrant `(qj, qd) in {0,1} x {0,1}` assigned to sub-matrix `i in 0..4`.
    pub open spec fn quad_jd(self, i: int) -> (int, int) {
        if self.col_major_quads {
            (i % 2, i / 2)
        } else {
            (i / 2, i % 2)
        }
    }

    /// Physical swizzled SMEM address of `V[j0 + dj, d0 + dd]`.
    #[verifier::opaque]
    pub open spec fn v_addr(self, dj: int, dd: int) -> int {
        tma_swizzle_addr(
            self.v_base + ((self.j0 + dj) * self.v_stride + (self.d0 + dd)) * 2,
            self.sw_v,
        )
    }

    /// Physical swizzled SMEM address of `V_T[d0 + dd, j0 + dj]`.
    #[verifier::opaque]
    pub open spec fn vt_addr(self, dd: int, dj: int) -> int {
        tma_swizzle_addr(
            self.vt_base + ((self.d0 + dd) * self.vt_stride + (self.j0 + dj)) * 2,
            self.sw_vt,
        )
    }

    /// Expected `LdMatrixX4B16 { trans: false }` row address for provider `p in 0..32` on `V`.
    #[verifier::opaque]
    pub open spec fn hopper_ld_row(self, p: int) -> int {
        let (qj, qd) = self.quad_jd(p / 8);
        self.v_addr(8 * qj + (p % 8), 8 * qd)
    }

    /// Expected `StMatrixX4B16 { trans: true }` row address for provider `p in 0..32` on `V_T`.
    #[verifier::opaque]
    pub open spec fn hopper_st_row(self, p: int) -> int {
        let (qj, qd) = self.quad_jd(p / 8);
        self.vt_addr(8 * qd + (p % 8), 8 * qj)
    }

    /// Expected `LdMatrixX4B16 { trans: true }` row address for provider `p in 0..32` on `V`
    /// feeding one 16x8 panel (`panel2 == false`) or two 16x8 panels (`panel2 == true`).
    #[verifier::opaque]
    pub open spec fn blackwell_ld_row(self, p: int, panel2: bool) -> int {
        if p < 16 {
            self.v_addr(p, 0)
        } else if panel2 {
            self.v_addr(p - 16, 8)
        } else {
            self.v_addr(p - 16, 0)
        }
    }

    /// Tile geometry validity for Hopper `sm_90a` `V -> V_T` transpose.
    #[verifier::opaque]
    pub open spec fn hopper_valid(self) -> bool {
        &&& (self.sw_v is Xor64B || self.sw_v is Xor128B)
        &&& (self.sw_vt is Xor64B || self.sw_vt is Xor128B)
        &&& self.v_base >= 0 && self.v_base % tma_base_align(self.sw_v) == 0
        &&& self.vt_base >= 0 && self.vt_base % tma_base_align(self.sw_vt) == 0
        &&& tma_box_row_bytes_valid(self.sw_v, 2 * self.v_stride)
        &&& tma_box_row_bytes_valid(self.sw_vt, 2 * self.vt_stride)
        &&& self.v_rows >= 16 && self.vt_rows >= 16 && self.vt_rows <= 256 && self.vt_rows % 8 == 0
        &&& 0 <= self.j0 && self.j0 % 16 == 0 && self.j0 + 16 <= self.v_rows
        &&& self.j0 + 16 <= self.vt_stride
        &&& 0 <= self.d0 && self.d0 % 16 == 0 && self.d0 + 16 <= self.v_stride
        &&& self.d0 + 16 <= self.vt_rows
    }

    /// Tile geometry validity for Blackwell `sm_120a` `LdMatrixX4B16 { trans: true }`.
    #[verifier::opaque]
    pub open spec fn blackwell_valid(self, panel2: bool) -> bool {
        &&& (self.sw_v is Xor64B || self.sw_v is Xor128B)
        &&& self.v_base >= 0 && self.v_base % tma_base_align(self.sw_v) == 0
        &&& tma_box_row_bytes_valid(self.sw_v, 2 * self.v_stride)
        &&& self.v_rows >= 16
        &&& 0 <= self.j0 && self.j0 + 16 <= self.v_rows
        &&& 0 <= self.d0 && self.d0 % 8 == 0
        &&& (if panel2 {
            self.d0 + 16 <= self.v_stride
        } else {
            self.d0 + 8 <= self.v_stride
        })
    }
}

} // verus!
