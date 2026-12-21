//! Epilogue `TmaStoreS2g` geometry (`WgEpiGeom`), `StMatrixX4B16` <-> `wg::d_coord` <->
//! swizzled TMA S2G coordinate bijection, row disjointness, and inverse cell owner.
use crate::swizzle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled geometry of one CTA's `TmaStoreS2g` staging tile `[tile_m, tile_n]` BF16.
pub ghost struct WgEpiGeom {
    pub epi_base: int,
    pub cons_wgs: int,
    pub tile_n: int,
    pub sw: SwizzleKind,
}

impl WgEpiGeom {
    pub open spec fn tile_m(self) -> int {
        64 * self.cons_wgs
    }

    pub open spec fn row_bytes(self) -> int {
        2 * self.tile_n
    }

    pub open spec fn epi_bytes(self) -> int {
        2 * self.tile_m() * self.tile_n
    }

    pub open spec fn valid(self) -> bool {
        &&& 1 <= self.cons_wgs <= 16 && 16 <= self.tile_n <= 256 && self.tile_n % 16 == 0
        &&& !matches!(self.sw, SwizzleKind::Pad16B)
        &&& self.epi_base >= 0 && self.epi_base + self.epi_bytes() <= 4294967296
        &&& self.epi_base % tma_base_align(self.sw) == 0 && self.epi_base % 16 == 0
        &&& tma_box_row_bytes_valid(self.sw, self.row_bytes())
    }

    /// Physical address of BF16 element `(tile_row, col)` in the swizzled epilogue tile.
    pub open spec fn elem_phys(self, tile_row: int, col: int) -> int {
        tma_swizzle_addr(self.epi_base + (tile_row * self.tile_n + col) * 2, self.sw)
    }

    /// 16-byte aligned swizzled row address supplied by lane `p` in `(cwg, warp, chunk)`.
    pub open spec fn stmatrix_row(self, cwg: int, warp: int, chunk: int, p: int) -> int {
        let st_row = 64 * cwg + 16 * warp + (p % 16);
        let col_bytes = 16 * (p / 16) + 32 * chunk;
        tma_swizzle_addr(self.epi_base + st_row * self.row_bytes() + col_bytes, self.sw)
    }
}

/// Bundled context for single-thread epilogue model lemmas (`<= 5` args).
pub ghost struct WgCvtCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub members: Seq<ThreadContext>,
}

/// Bundled context for `StMatrixX4B16` warp step lemmas (`<= 5` args).
pub ghost struct WgStMatStepCtx {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub members: Seq<ThreadContext>,
    pub region_id: u32,
    pub geom: WgEpiGeom,
    pub cwg: int,
    pub warp: int,
    pub chunk: int,
    pub pc: nat,
}

/// Pure small-integer index correspondence between `stmatrix` and `wg::d_coord` (no swizzle).
proof fn lemma_stmatrix_idx_arith(warp: int, chunk: int, lane: int, i: int, h: int)
    requires
        0 <= warp < 4 && 0 <= chunk < 16 && 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            let ai = 8 * chunk + 2 * i + h;
            let (wg_row, col) = wg::d_coord(32 * warp + lane, ai);
            &&& 0 <= p < 32 && 0 <= col8 < 8
            &&& warp_mat::matrix_slot(false, p, col8) == (lane, i, h)
            &&& wg_row == 16 * warp + (p % 16)
            &&& 2 * col == 16 * (p / 16) + 32 * chunk + 2 * col8
            &&& 0 <= wg_row < 64 && 16 * chunk <= col < 16 * chunk + 16
        }),
{
    let quad = lane / 4;
    let pair = lane % 4;
    let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
    let ai = 8 * chunk + 2 * i + h;
    let lt = 32 * warp + lane;
    assert(p == 8 * i + quad && col8 == 2 * pair + h && 0 <= p < 32 && 0 <= col8 < 8);
    assert(p / 8 == i && p % 8 == quad && col8 / 2 == pair && col8 % 2 == h);
    assert(p / 16 == i / 2 && p % 16 == 8 * (i % 2) + quad);
    assert(lt / 32 == warp && lt % 32 == lane && (lt % 32) / 4 == quad && (lt % 32) % 4 == pair);
    assert(ai / 8 == chunk && (ai % 8) / 4 == i / 2 && ((ai % 8) % 4) / 2 == i % 2 && ai % 2 == h);
}

/// Pure swizzle intra-16B linearity helper.
proof fn lemma_swizzle_intra16_mod(sw: SwizzleKind, lin_row: int, off: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        lin_row >= 0 && lin_row % 16 == 0,
        0 <= off < 16,
    ensures
        tma_swizzle_addr(lin_row, sw) % 16 == 0,
        tma_swizzle_addr(lin_row, sw) + off == tma_swizzle_addr(lin_row + off, sw),
{
    lemma_fundamental_div_mod_converse(lin_row + off, 16, lin_row / 16, off);
    lemma_div_denominator(lin_row, 16, 8);
    lemma_div_denominator(lin_row + off, 16, 8);
    match sw {
        SwizzleKind::Linear => {},
        SwizzleKind::Xor32B => {
            let nc = ((lin_row / 16) / 2) * 2 + xor_bits(
                (lin_row / 16) % 2,
                (lin_row / 128) % 2,
                1,
            );
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor64B => {
            let nc = ((lin_row / 16) / 4) * 4 + xor_bits(
                (lin_row / 16) % 4,
                (lin_row / 128) % 4,
                2,
            );
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor128B => {
            let nc = ((lin_row / 16) / 8) * 8 + xor_bits(
                (lin_row / 16) % 8,
                (lin_row / 128) % 8,
                3,
            );
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Pad16B => {},
    }
}

/// Exact bijection between `stmatrix_x4_b16` `(cwg, warp, chunk, lane, i, h)`,
/// WGMMA accumulator `wg::d_coord(32*warp + lane, 8*chunk + 2*i + h)`, and swizzled TMA S2G address.
pub proof fn lemma_stmatrix_coord_bijection(
    gm: WgEpiGeom,
    cwg: int,
    warp: int,
    chunk: int,
    lane: int,
    i: int,
    h: int,
)
    requires
        gm.valid(),
        0 <= cwg < gm.cons_wgs && 0 <= warp < 4 && 0 <= chunk < gm.tile_n / 16,
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            let ai = 8 * chunk + 2 * i + h;
            let (wg_row, col) = wg::d_coord(32 * warp + lane, ai);
            let tile_row = 64 * cwg + wg_row;
            let row_addr = gm.stmatrix_row(cwg, warp, chunk, p);
            let phys = gm.elem_phys(tile_row, col);
            &&& 0 <= p < 32 && 0 <= col8 < 8
            &&& 0 <= tile_row < gm.tile_m() && 0 <= col < gm.tile_n
            &&& tile_row / 16 == 4 * cwg + warp && col / 16 == chunk
            &&& row_addr % 16 == 0
            &&& gm.epi_base <= row_addr && row_addr + 16 <= gm.epi_base + gm.epi_bytes()
            &&& row_addr + 2 * col8 == phys
            &&& gm.epi_base <= phys && phys + 2 <= gm.epi_base + gm.epi_bytes()
            &&& phys % 2 == 0
            &&& warp_mat::matrix_slot(false, p, col8) == (lane, i, h)
        }),
{
    lemma_stmatrix_idx_arith(warp, chunk, lane, i, h);
    let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
    let ai = 8 * chunk + 2 * i + h;
    let (wg_row, col) = wg::d_coord(32 * warp + lane, ai);
    let tile_row = 64 * cwg + wg_row;
    let st_row = 64 * cwg + 16 * warp + (p % 16);
    let col_bytes = 16 * (p / 16) + 32 * chunk;
    let lin_row = gm.epi_base + st_row * gm.row_bytes() + col_bytes;
    assert(st_row == tile_row && 0 <= st_row < gm.tile_m() && 0 <= col_bytes && col_bytes + 16
        <= gm.row_bytes() && gm.tile_m() * gm.row_bytes() == gm.epi_bytes() && lin_row + 2 * col8
        == gm.epi_base + (tile_row * gm.tile_n + col) * 2) by (nonlinear_arith)
        requires
            1 <= gm.cons_wgs <= 16 && 16 <= gm.tile_n <= 256 && gm.tile_n % 16 == 0,
            gm.tile_m() == 64 * gm.cons_wgs && gm.row_bytes() == 2 * gm.tile_n && gm.epi_bytes()
                == 2 * (64 * gm.cons_wgs) * gm.tile_n,
            0 <= cwg < gm.cons_wgs && 0 <= warp < 4 && 0 <= chunk < gm.tile_n / 16,
            0 <= p < 32 && 0 <= col8 < 8 && wg_row == 16 * warp + (p % 16),
            tile_row == 64 * cwg + wg_row && st_row == 64 * cwg + 16 * warp + (p % 16),
            col_bytes == 16 * (p / 16) + 32 * chunk && 2 * col == col_bytes + 2 * col8,
            lin_row == gm.epi_base + st_row * gm.row_bytes() + col_bytes,
    ;
    assert(lin_row % 16 == 0 && (gm.epi_base + gm.epi_bytes()) % 16 == 0) by {
        lemma_fundamental_div_mod(gm.epi_base, 16);
        lemma_fundamental_div_mod(gm.tile_n, 16);
        let qb = gm.epi_base / 16;
        let qn = gm.tile_n / 16;
        assert(lin_row == 16 * (qb + st_row * (2 * qn) + (p / 16) + 2 * chunk) && gm.epi_base
            + gm.epi_bytes() == 16 * (qb + 8 * gm.cons_wgs * gm.tile_n)) by (nonlinear_arith)
            requires
                gm.epi_base == 16 * qb && gm.tile_n == 16 * qn && gm.row_bytes() == 2 * gm.tile_n,
                gm.epi_bytes() == 2 * (64 * gm.cons_wgs) * gm.tile_n,
                col_bytes == 16 * (p / 16) + 32 * chunk,
                lin_row == gm.epi_base + st_row * gm.row_bytes() + col_bytes,
        ;
        lemma_mod_multiples_basic(qb + st_row * (2 * qn) + (p / 16) + 2 * chunk, 16);
        lemma_mod_multiples_basic(qb + 8 * gm.cons_wgs * gm.tile_n, 16);
    }
    lemma_tma_tile_swizzle_match(
        gm.sw,
        gm.epi_base,
        st_row,
        col_bytes,
        gm.tile_m(),
        gm.row_bytes(),
    );
    let row_addr = tma_swizzle_addr(lin_row, gm.sw);
    lemma_swizzle_intra16_mod(gm.sw, lin_row, 2 * col8);
    assert(row_addr + 16 <= gm.epi_base + gm.epi_bytes() && (row_addr + 2 * col8) % 2 == 0)
        by (nonlinear_arith)
        requires
            row_addr < gm.epi_base + gm.epi_bytes(),
            row_addr % 16 == 0 && (gm.epi_base + gm.epi_bytes()) % 16 == 0 && 0 <= col8 < 8,
    ;
}

/// Disjointness of any two 16-byte `stmatrix` rows across `(cwg, warp, chunk, p)`.
pub proof fn lemma_stmatrix_rows_disjoint(
    gm: WgEpiGeom,
    k1: (int, int, int, int),
    k2: (int, int, int, int),
)
    requires
        gm.valid(),
        0 <= k1.0 < gm.cons_wgs && 0 <= k1.1 < 4 && 0 <= k1.2 < gm.tile_n / 16 && 0 <= k1.3 < 32,
        0 <= k2.0 < gm.cons_wgs && 0 <= k2.1 < 4 && 0 <= k2.2 < gm.tile_n / 16 && 0 <= k2.3 < 32,
        k1 != k2,
    ensures
        ({
            let a1 = gm.stmatrix_row(k1.0, k1.1, k1.2, k1.3);
            let a2 = gm.stmatrix_row(k2.0, k2.1, k2.2, k2.3);
            a1 + 16 <= a2 || a2 + 16 <= a1
        }),
{
    let r1 = 64 * k1.0 + 16 * k1.1 + (k1.3 % 16);
    let c1 = 16 * (k1.3 / 16) + 32 * k1.2;
    let r2 = 64 * k2.0 + 16 * k2.1 + (k2.3 % 16);
    let c2 = 16 * (k2.3 / 16) + 32 * k2.2;
    assert((r1 != r2 || c1 != c2) && 0 <= r1 < gm.tile_m() && 0 <= c1 < gm.row_bytes() && 0 <= r2
        < gm.tile_m() && 0 <= c2 < gm.row_bytes()) by (nonlinear_arith)
        requires
            1 <= gm.cons_wgs <= 16 && 16 <= gm.tile_n <= 256 && gm.tile_n % 16 == 0,
            gm.tile_m() == 64 * gm.cons_wgs && gm.row_bytes() == 2 * gm.tile_n,
            0 <= k1.0 < gm.cons_wgs && 0 <= k1.1 < 4 && 0 <= k1.2 < gm.tile_n / 16 && 0 <= k1.3
                < 32,
            0 <= k2.0 < gm.cons_wgs && 0 <= k2.1 < 4 && 0 <= k2.2 < gm.tile_n / 16 && 0 <= k2.3
                < 32,
            k1 != k2,
            r1 == 64 * k1.0 + 16 * k1.1 + (k1.3 % 16) && c1 == 16 * (k1.3 / 16) + 32 * k1.2,
            r2 == 64 * k2.0 + 16 * k2.1 + (k2.3 % 16) && c2 == 16 * (k2.3 / 16) + 32 * k2.2,
    ;
    let a1 = gm.stmatrix_row(k1.0, k1.1, k1.2, k1.3);
    let a2 = gm.stmatrix_row(k2.0, k2.1, k2.2, k2.3);
    if a1 == a2 {
        lemma_tma_tile_swizzle_injective(
            gm.sw,
            gm.epi_base,
            r1,
            c1,
            r2,
            c2,
            gm.tile_m(),
            gm.row_bytes(),
        );
        assert(false);
    }
    let l1 = 4 * (k1.3 % 8);
    let i1 = k1.3 / 8;
    let l2 = 4 * (k2.3 % 8);
    let i2 = k2.3 / 8;
    assert(0 <= l1 < 32 && 0 <= i1 < 4 && warp_mat::matrix_coord(false, l1, i1, 0) == (k1.3, 0int));
    assert(0 <= l2 < 32 && 0 <= i2 < 4 && warp_mat::matrix_coord(false, l2, i2, 0) == (k2.3, 0int));
    lemma_stmatrix_coord_bijection(gm, k1.0, k1.1, k1.2, l1, i1, 0);
    lemma_stmatrix_coord_bijection(gm, k2.0, k2.1, k2.2, l2, i2, 0);
    assert(a1 + 16 <= a2 || a2 + 16 <= a1) by (nonlinear_arith)
        requires
            a1 != a2 && a1 % 16 == 0 && a2 % 16 == 0,
    ;
}

/// Pure row decomposition for `lemma_epi_cell_owner` (constant divisors only).
proof fn lemma_owner_row_decomp(cons_wgs: int, tile_row: int) -> (r: (int, int, int, int))
    requires
        1 <= cons_wgs <= 16 && 0 <= tile_row < 64 * cons_wgs,
    ensures
        0 <= r.0 < cons_wgs && 0 <= r.1 < 4 && 0 <= r.2 < 2 && 0 <= r.3 < 8,
        64 * r.0 + 16 * r.1 + 8 * r.2 + r.3 == tile_row,
{
    let cwg = tile_row / 64;
    let wg_row = tile_row % 64;
    let warp = wg_row / 16;
    let r16 = wg_row % 16;
    let group = r16 / 8;
    let quad = r16 % 8;
    (cwg, warp, group, quad)
}

/// Pure column decomposition for `lemma_epi_cell_owner` (constant divisors only).
proof fn lemma_owner_col_decomp(tile_n: int, col: int) -> (c: (int, int, int, int))
    requires
        16 <= tile_n <= 256 && tile_n % 16 == 0 && 0 <= col < tile_n,
    ensures
        0 <= c.0 < tile_n / 16 && 0 <= c.1 < 2 && 0 <= c.2 < 4 && 0 <= c.3 < 2,
        16 * c.0 + 8 * c.1 + 2 * c.2 + c.3 == col,
{
    let chunk = col / 16;
    let c16 = col % 16;
    let hi8 = c16 / 8;
    let c8 = c16 % 8;
    let pair = c8 / 2;
    let h = c8 % 2;
    (chunk, hi8, pair, h)
}

/// Pure constant-divisor index inversion for `lemma_epi_cell_owner` (isolated from swizzle).
proof fn lemma_owner_decomp(cons_wgs: int, tile_n: int, tile_row: int, col: int) -> (own: (
    int,
    int,
    int,
    int,
    int,
    int,
))
    requires
        1 <= cons_wgs <= 16 && 16 <= tile_n <= 256 && tile_n % 16 == 0,
        0 <= tile_row < 64 * cons_wgs && 0 <= col < tile_n,
    ensures
        ({
            let (cwg, warp, chunk, lane, i, h) = own;
            &&& 0 <= cwg < cons_wgs && 0 <= warp < 4 && 0 <= chunk < tile_n / 16
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& wg::d_coord(32 * warp + lane, 8 * chunk + 2 * i + h) == (tile_row - 64 * cwg, col)
        }),
{
    let (cwg, warp, group, quad) = lemma_owner_row_decomp(cons_wgs, tile_row);
    let (chunk, hi8, pair, h) = lemma_owner_col_decomp(tile_n, col);
    let lane = 4 * quad + pair;
    let i = 2 * hi8 + group;
    assert(lane / 4 == quad && lane % 4 == pair && i / 2 == hi8 && i % 2 == group);
    lemma_stmatrix_idx_arith(warp, chunk, lane, i, h);
    let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
    assert(p == 8 * i + quad && p / 16 == hi8 && p % 16 == 8 * group + quad && col8 == 2 * pair
        + h);
    (cwg, warp, chunk, lane, i, h)
}

/// Inverse owner of any epilogue cell `(tile_row, col)` in `[0, tile_m) x [0, tile_n)`.
pub proof fn lemma_epi_cell_owner(gm: WgEpiGeom, tile_row: int, col: int) -> (own: (
    int,
    int,
    int,
    int,
    int,
    int,
))
    requires
        gm.valid(),
        0 <= tile_row < gm.tile_m() && 0 <= col < gm.tile_n,
    ensures
        ({
            let (cwg, warp, chunk, lane, i, h) = own;
            let ai = 8 * chunk + 2 * i + h;
            let (p, col8) = warp_mat::matrix_coord(false, lane, i, h);
            &&& 0 <= cwg < gm.cons_wgs && 0 <= warp < 4 && 0 <= chunk < gm.tile_n / 16
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& tile_row / 16 == 4 * cwg + warp && col / 16 == chunk && 0 <= p < 32 && 0 <= col8 < 8
            &&& wg::d_coord(32 * warp + lane, ai) == (tile_row - 64 * cwg, col)
            &&& gm.stmatrix_row(cwg, warp, chunk, p) + 2 * col8 == gm.elem_phys(tile_row, col)
            &&& gm.epi_base <= gm.elem_phys(tile_row, col)
            &&& gm.elem_phys(tile_row, col) + 2 <= gm.epi_base + gm.epi_bytes()
        }),
{
    let (cwg, warp, chunk, lane, i, h) = lemma_owner_decomp(gm.cons_wgs, gm.tile_n, tile_row, col);
    lemma_stmatrix_coord_bijection(gm, cwg, warp, chunk, lane, i, h);
    (cwg, warp, chunk, lane, i, h)
}

/// Linear element index `0 <= k < tile_m * tile_n` maps to `(row, col)` with in-bounds swizzled phys addr.
pub proof fn lemma_epi_linear_elem(gm: WgEpiGeom, k: int) -> (rc: (int, int))
    requires
        gm.valid(),
        0 <= k < gm.tile_m() * gm.tile_n,
    ensures
        ({
            let (row, col) = rc;
            let phys = tma_swizzle_addr(gm.epi_base + k * 2, gm.sw);
            &&& 0 <= row < gm.tile_m() && 0 <= col < gm.tile_n
            &&& k == row * gm.tile_n + col
            &&& phys == gm.elem_phys(row, col)
            &&& gm.epi_base <= phys && phys + 2 <= gm.epi_base + gm.epi_bytes()
        }),
{
    let row = k / gm.tile_n;
    let col = k % gm.tile_n;
    assert(0 <= row < gm.tile_m() && 0 <= col < gm.tile_n && k == row * gm.tile_n + col)
        by (nonlinear_arith)
        requires
            0 <= k < gm.tile_m() * gm.tile_n && gm.tile_n > 0,
            row == k / gm.tile_n && col == k % gm.tile_n,
    ;
    let _ = lemma_epi_cell_owner(gm, row, col);
    (row, col)
}

/// Bridges `WgSymU32::EpiSwzAddr` (`epi_base + tma_swizzle_addr(lin, sw)`) to `gm.stmatrix_row`.
pub proof fn lemma_epi_swz_addr_eq(gm: WgEpiGeom, cwg: int, warp: int, chunk: int, p: int)
    requires
        gm.valid(),
        0 <= cwg < gm.cons_wgs && 0 <= warp < 4 && 0 <= chunk < gm.tile_n / 16 && 0 <= p < 32,
    ensures
        ({
            let st_row = 64 * cwg + 16 * warp + (p % 16);
            let col_bytes = 16 * (p / 16) + 32 * chunk;
            gm.epi_base + tma_swizzle_addr(st_row * gm.row_bytes() + col_bytes, gm.sw)
                == gm.stmatrix_row(cwg, warp, chunk, p)
        }),
{
    let st_row = 64 * cwg + 16 * warp + (p % 16);
    let col_bytes = 16 * (p / 16) + 32 * chunk;
    assert(0 <= st_row < gm.tile_m() && 0 <= col_bytes < gm.row_bytes()) by (nonlinear_arith)
        requires
            0 <= cwg < gm.cons_wgs && 0 <= warp < 4 && 0 <= p < 32,
            0 <= chunk < gm.tile_n / 16 && gm.tile_n % 16 == 0,
            st_row == 64 * cwg + 16 * warp + (p % 16),
            col_bytes == 16 * (p / 16) + 32 * chunk,
            gm.row_bytes() == 2 * gm.tile_n && gm.tile_m() == 64 * gm.cons_wgs,
    ;
    lemma_tma_tile_swizzle_match(
        gm.sw,
        gm.epi_base,
        st_row,
        col_bytes,
        gm.tile_m(),
        gm.row_bytes(),
    );
    lemma_tma_tile_swizzle_match(gm.sw, 0, st_row, col_bytes, gm.tile_m(), gm.row_bytes());
}

} // verus!
