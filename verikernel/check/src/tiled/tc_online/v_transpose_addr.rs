//! Swizzled row-address bounds, disjointness, and 16x16 quadrant bijections
//! supporting Hopper `sm_90a` and Blackwell `sm_120a` tile transpose proofs.
use super::types::*;
use crate::swizzle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Intra-16B commutation and 16B alignment of `tma_swizzle_addr` for `Xor64B`/`Xor128B`.
pub proof fn lemma_swizzle_intra16(kind: SwizzleKind, lin_row: int, off: int)
    requires
        kind is Xor64B || kind is Xor128B,
        lin_row >= 0 && lin_row % 16 == 0,
        0 <= off < 16,
    ensures
        tma_swizzle_addr(lin_row, kind) >= 0,
        tma_swizzle_addr(lin_row, kind) % 16 == 0,
        tma_swizzle_addr(lin_row, kind) + off == tma_swizzle_addr(lin_row + off, kind),
{
    lemma_fundamental_div_mod_converse(lin_row + off, 16, lin_row / 16, off);
    assert(tma_swizzle_addr(lin_row, kind) >= 0) by {
        lemma_tma_swizzle_involution(kind, lin_row);
    }
    lemma_tma_swizzle_eq_lin_chunk(kind, lin_row);
    lemma_tma_swizzle_eq_lin_chunk(kind, lin_row + off);
    let nc = swizzle_lin_chunk(kind, lin_row / 16);
    assert(tma_swizzle_addr(lin_row, kind) == 16 * nc);
    assert(tma_swizzle_addr(lin_row + off, kind) == 16 * nc + off);
    lemma_mod_multiples_basic(nc, 16);
}

/// Linear-address nonnegativity and 16B alignment for one 8-BF16 tile row (zero swizzle unfolding).
pub proof fn lemma_lin_row_aligned(
    kind: SwizzleKind,
    base: int,
    rows: int,
    stride: int,
    r: int,
    c0: int,
)
    requires
        kind is Xor64B || kind is Xor128B,
        base >= 0 && base % tma_base_align(kind) == 0,
        tma_box_row_bytes_valid(kind, 2 * stride),
        rows > 0 && 0 <= r < rows,
        0 <= c0 && c0 % 8 == 0 && c0 + 8 <= stride,
    ensures
        ({
            let lin = base + (r * stride + c0) * 2;
            &&& lin >= 0 && lin % 16 == 0
            &&& lin == base + r * (2 * stride) + 2 * c0
        }),
{
    let rb = 2 * stride;
    let cb = 2 * c0;
    let lin = base + (r * stride + c0) * 2;
    assert(lin == base + r * rb + cb && r * stride >= 0) by (nonlinear_arith)
        requires
            rb == 2 * stride && cb == 2 * c0,
            lin == base + (r * stride + c0) * 2 && 0 <= r && 0 < stride,
    ;
    match kind {
        SwizzleKind::Xor64B => {
            lemma_fundamental_div_mod(base, 512);
        },
        SwizzleKind::Xor128B => {
            lemma_fundamental_div_mod(base, 1024);
        },
        _ => {},
    }
    lemma_fundamental_div_mod(c0, 8);
    lemma_fundamental_div_mod(base, 16);
    lemma_fundamental_div_mod(rb, 16);
    lemma_fundamental_div_mod(cb, 16);
    let q = base / 16 + r * (rb / 16) + cb / 16;
    assert(lin == q * 16) by (nonlinear_arith)
        requires
            base == (base / 16) * 16 && rb == (rb / 16) * 16 && cb == (cb / 16) * 16,
            lin == base + r * rb + cb && q == base / 16 + r * (rb / 16) + cb / 16,
    ;
    lemma_mod_multiples_basic(q, 16);
}

/// Bounds and 16B alignment for one 8-BF16 swizzled tile row.
pub proof fn lemma_swizzle_row_in_range(
    kind: SwizzleKind,
    base: int,
    rows: int,
    stride: int,
    r: int,
    c0: int,
)
    requires
        kind is Xor64B || kind is Xor128B,
        base >= 0 && base % tma_base_align(kind) == 0,
        tma_box_row_bytes_valid(kind, 2 * stride),
        rows > 0 && 0 <= r < rows,
        0 <= c0 && c0 % 8 == 0 && c0 + 8 <= stride,
    ensures
        ({
            let lin = base + (r * stride + c0) * 2;
            let phys = tma_swizzle_addr(lin, kind);
            &&& lin >= 0 && lin % 16 == 0
            &&& phys % 16 == 0
            &&& base <= phys && phys + 16 <= base + 2 * rows * stride
        }),
{
    lemma_lin_row_aligned(kind, base, rows, stride, r, c0);
    let rb = 2 * stride;
    let cb = 2 * c0;
    let lin = base + (r * stride + c0) * 2;
    let phys = tma_swizzle_addr(lin, kind);
    assert(base <= phys && phys < base + rows * rb) by {
        lemma_tma_tile_swizzle_match(kind, base, r, cb, rows, rb);
    }
    lemma_swizzle_intra16(kind, lin, 0);
    let end = base + 2 * rows * stride;
    assert(end == base + rows * rb && end % 16 == 0) by {
        match kind {
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(base, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(base, 1024);
            },
            _ => {},
        }
        lemma_fundamental_div_mod(base, 16);
        lemma_fundamental_div_mod(rb, 16);
        let q = base / 16 + rows * (rb / 16);
        assert(end == base + rows * rb && end == q * 16) by (nonlinear_arith)
            requires
                base == (base / 16) * 16 && rb == (rb / 16) * 16 && rb == 2 * stride,
                end == base + 2 * rows * stride && q == base / 16 + rows * (rb / 16),
        ;
        lemma_mod_multiples_basic(q, 16);
    }
    assert(phys + 16 <= end) by {
        lemma_fundamental_div_mod(phys, 16);
        lemma_fundamental_div_mod(end, 16);
    }
}

/// Injectivity of `tma_swizzle_addr` implies disjoint 16B rows for distinct 16B linear rows.
pub proof fn lemma_swizzle_rows_disjoint(kind: SwizzleKind, lin1: int, lin2: int)
    requires
        kind is Xor64B || kind is Xor128B,
        lin1 >= 0 && lin1 % 16 == 0,
        lin2 >= 0 && lin2 % 16 == 0,
        lin1 != lin2,
    ensures
        tma_swizzle_addr(lin1, kind) + 16 <= tma_swizzle_addr(lin2, kind) || tma_swizzle_addr(
            lin2,
            kind,
        ) + 16 <= tma_swizzle_addr(lin1, kind),
{
    lemma_swizzle_intra16(kind, lin1, 0);
    lemma_swizzle_intra16(kind, lin2, 0);
    let p1 = tma_swizzle_addr(lin1, kind);
    let p2 = tma_swizzle_addr(lin2, kind);
    assert(p1 != p2) by {
        lemma_tma_swizzle_involution(kind, lin1);
        lemma_tma_swizzle_involution(kind, lin2);
    }
    assert(p1 + 16 <= p2 || p2 + 16 <= p1) by {
        lemma_fundamental_div_mod(p1, 16);
        lemma_fundamental_div_mod(p2, 16);
    }
}

/// Bijection mapping `(dj, dd) in 0..16 x 0..16` to the unique `(lane, i, h)` slot
/// transferred by `LdMatrixX4B16 { trans: false }` -> `StMatrixX4B16 { trans: true }`.
pub proof fn lemma_hopper_quad_bij(col_major_quads: bool, dj: int, dd: int) -> (out: (
    int,
    int,
    int,
))
    requires
        0 <= dj < 16,
        0 <= dd < 16,
    ensures
        ({
            let (lane, i, h) = out;
            let (p_ld, c_ld) = warp_mat::matrix_coord(false, lane, i, h);
            let (p_st, c_st) = warp_mat::matrix_coord(true, lane, i, h);
            let (qj, qd) = if col_major_quads {
                (i % 2, i / 2)
            } else {
                (i / 2, i % 2)
            };
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& 0 <= p_ld < 32 && 0 <= c_ld < 8
            &&& 0 <= p_st < 32 && 0 <= c_st < 8
            &&& p_ld / 8 == i && p_st / 8 == i
            &&& 8 * qj + (p_ld % 8) == dj && 8 * qd + c_ld == dd
            &&& 8 * qd + (p_st % 8) == dd && 8 * qj + c_st == dj
        }),
{
    let qj = dj / 8;
    let g = dj % 8;
    let qd = dd / 8;
    let t = dd % 8;
    let i = if col_major_quads {
        qj + 2 * qd
    } else {
        2 * qj + qd
    };
    let lane = 4 * g + t / 2;
    let h = t % 2;
    (lane, i, h)
}

/// Maps one Hopper provider row `p` and halfword column `col` to `spec.v_addr` and `spec.vt_addr`.
pub proof fn lemma_hopper_row_cell(spec: TransposeTileSpec, p: int, col: int)
    requires
        spec.hopper_valid(),
        0 <= p < 32,
        0 <= col < 8,
    ensures
        ({
            let (qj, qd) = spec.quad_jd(p / 8);
            &&& spec.hopper_ld_row(p) + 2 * col == spec.v_addr(8 * qj + (p % 8), 8 * qd + col)
            &&& spec.hopper_st_row(p) + 2 * col == spec.vt_addr(8 * qd + (p % 8), 8 * qj + col)
        }),
{
    let (qj, qd) = spec.quad_jd(p / 8);
    let dj = 8 * qj + (p % 8);
    let dd0 = 8 * qd;
    let dd = 8 * qd + (p % 8);
    let dj0 = 8 * qj;
    assert(spec.hopper_ld_row(p) + 2 * col == spec.v_addr(dj, dd0 + col)) by {
        reveal(TransposeTileSpec::hopper_valid);
        reveal(TransposeTileSpec::v_addr);
        reveal(TransposeTileSpec::hopper_ld_row);
        lemma_fundamental_div_mod(spec.d0, 16);
        assert((spec.d0 + dd0) % 8 == 0);
        lemma_lin_row_aligned(
            spec.sw_v,
            spec.v_base,
            spec.v_rows,
            spec.v_stride,
            spec.j0 + dj,
            spec.d0 + dd0,
        );
        let lin = spec.v_base + ((spec.j0 + dj) * spec.v_stride + (spec.d0 + dd0)) * 2;
        assert(lin + 2 * col == spec.v_base + ((spec.j0 + dj) * spec.v_stride + (spec.d0 + (dd0
            + col))) * 2);
        lemma_swizzle_intra16(spec.sw_v, lin, 2 * col);
    }
    assert(spec.hopper_st_row(p) + 2 * col == spec.vt_addr(dd, dj0 + col)) by {
        reveal(TransposeTileSpec::hopper_valid);
        reveal(TransposeTileSpec::vt_addr);
        reveal(TransposeTileSpec::hopper_st_row);
        lemma_fundamental_div_mod(spec.j0, 16);
        assert((spec.j0 + dj0) % 8 == 0);
        lemma_lin_row_aligned(
            spec.sw_vt,
            spec.vt_base,
            spec.vt_rows,
            spec.vt_stride,
            spec.d0 + dd,
            spec.j0 + dj0,
        );
        let lin = spec.vt_base + ((spec.d0 + dd) * spec.vt_stride + (spec.j0 + dj0)) * 2;
        assert(lin + 2 * col == spec.vt_base + ((spec.d0 + dd) * spec.vt_stride + (spec.j0 + (dj0
            + col))) * 2);
        lemma_swizzle_intra16(spec.sw_vt, lin, 2 * col);
    }
}

/// Proves all 32 Hopper `stmatrix.x4.trans` rows are disjoint 16B rows in `V_T`.
#[verifier::rlimit(50)]
pub proof fn lemma_hopper_rows_disjoint(spec: TransposeTileSpec)
    requires
        spec.hopper_valid(),
    ensures
        warp_mat::disjoint_rows(Seq::new(32, |p: int| spec.hopper_st_row(p))),
{
    hide(tma_swizzle_addr);
    let r_st = Seq::new(32, |p: int| spec.hopper_st_row(p));
    assert forall|p: int, q: int|
        #![trigger r_st[p], r_st[q]]
        0 <= p < 32 && 0 <= q < 32 && p != q implies r_st[p] + 16 <= r_st[q] || r_st[q] + 16
        <= r_st[p] by {
        reveal(TransposeTileSpec::hopper_valid);
        reveal(TransposeTileSpec::vt_addr);
        reveal(TransposeTileSpec::hopper_st_row);
        let (qjp, qdp) = spec.quad_jd(p / 8);
        let (qjq, qdq) = spec.quad_jd(q / 8);
        let rp = spec.d0 + 8 * qdp + (p % 8);
        let cp = spec.j0 + 8 * qjp;
        let rq = spec.d0 + 8 * qdq + (q % 8);
        let cq = spec.j0 + 8 * qjq;
        lemma_lin_row_aligned(spec.sw_vt, spec.vt_base, spec.vt_rows, spec.vt_stride, rp, cp);
        lemma_lin_row_aligned(spec.sw_vt, spec.vt_base, spec.vt_rows, spec.vt_stride, rq, cq);
        let lin_p = spec.vt_base + (rp * spec.vt_stride + cp) * 2;
        let lin_q = spec.vt_base + (rq * spec.vt_stride + cq) * 2;
        assert(rp != rq || cp != cq) by {
            if rp == rq && cp == cq {
                assert(p % 8 == q % 8 && qdp == qdq && qjp == qjq);
                assert(p / 8 == q / 8);
            }
        }
        if lin_p == lin_q {
            lemma_flatten_2d_injective(rp, cp, rq, cq, spec.vt_stride);
        }
        assert(lin_p != lin_q);
        assert(r_st[p] == tma_swizzle_addr(lin_p, spec.sw_vt));
        assert(r_st[q] == tma_swizzle_addr(lin_q, spec.sw_vt));
        lemma_swizzle_rows_disjoint(spec.sw_vt, lin_p, lin_q);
    }
}

/// Exact `b_slot(k, col)` coordinate + swizzled address identity for Blackwell
/// `LdMatrixX4B16 { trans: true }` (panel `0`: `d0 + col`, panel `1`: `d0 + 8 + col`).
pub proof fn lemma_blackwell_b_slot_cell(
    spec: TransposeTileSpec,
    panel2: bool,
    k: int,
    col: int,
    panel: int,
)
    requires
        spec.blackwell_valid(panel2),
        0 <= k < 16,
        0 <= col < 8,
        panel == 0 || (panel2 && panel == 1),
    ensures
        ({
            let (lane, bi, h) = b_slot(k, col);
            let i = 2 * panel + bi;
            let (p, c) = warp_mat::matrix_coord(true, lane, i, h);
            &&& 0 <= lane < 32 && 0 <= bi < 2 && 0 <= i < 4 && 0 <= h < 2
            &&& p == 16 * panel + k && c == col
            &&& spec.blackwell_ld_row(p, panel2) + 2 * c == spec.v_addr(k, 8 * panel + col)
        }),
{
    reveal(TransposeTileSpec::blackwell_valid);
    reveal(TransposeTileSpec::v_addr);
    reveal(TransposeTileSpec::blackwell_ld_row);
    let rv = spec.j0 + k;
    let cv = spec.d0 + 8 * panel;
    lemma_lin_row_aligned(spec.sw_v, spec.v_base, spec.v_rows, spec.v_stride, rv, cv);
    let lin = spec.v_base + (rv * spec.v_stride + cv) * 2;
    assert(lin + 2 * col == spec.v_base + ((spec.j0 + k) * spec.v_stride + (spec.d0 + (8 * panel
        + col))) * 2);
    lemma_swizzle_intra16(spec.sw_v, lin, 2 * col);
}

} // verus!
