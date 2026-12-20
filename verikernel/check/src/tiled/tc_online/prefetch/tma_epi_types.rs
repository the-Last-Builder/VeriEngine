//! Shared geometry, `Xor128B` swizzle bijections, and 2D/4D `TmaStoreS2G`
//! coordinate specs for reusable `StMatrixX4B16` + `TmaStoreS2G` epilogues.
use super::v_transpose_addr::*;
use crate::swizzle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Rank-polymorphic global tile anchor for one `Xor128B` BF16 `TmaStoreS2G` box.
pub ghost enum TmaEpiRank {
    /// 2D `[M, N]` box (`box_dims = [64, box_rows]`, `coords = [n_base, m_base]`).
    Rank2 { m_base: int, n_base: int },
    /// 4D `[B, H, S, D]` box (`box_dims = [64, 64, 1, 1]`, `coords = [d_off, q_row0, head, batch]`).
    Rank4 { batch: int, head: int, q_row0: int, d_off: int },
}

/// One `box_rows x 64` BF16 `Xor128B` shared-memory staging box for TMA S2G epilogues.
pub ghost struct TmaEpiBox {
    pub smem_base: int,
    pub box_rows: int,
    pub rank: TmaEpiRank,
}

impl TmaEpiBox {
    pub open spec fn box_elems(self) -> int {
        self.box_rows * 64
    }

    pub open spec fn box_bytes(self) -> int {
        self.box_rows * 128
    }

    pub open spec fn valid(self) -> bool {
        &&& (self.box_rows == 64 || self.box_rows == 128)
        &&& self.smem_base >= 0
        &&& self.smem_base % 1024 == 0
        &&& (self.rank is Rank4 ==> self.box_rows == 64)
    }

    /// Physical swizzled SMEM address of BF16 element `(r, c)` inside this `box_rows x 64` box.
    #[verifier::opaque]
    pub open spec fn cell_addr(self, r: int, c: int) -> int {
        tma_swizzle_addr(self.smem_base + (r * 64 + c) * 2, SwizzleKind::Xor128B)
    }

    /// Provider `p in 0..32` row address passed to `StMatrixX4B16 { trans: false }`
    /// for 16x16 sub-tile `(row0, 16 * chunk)`.
    #[verifier::opaque]
    pub open spec fn st_row_addr(self, row0: int, chunk: int, p: int) -> int {
        self.cell_addr(row0 + (p % 16), 16 * chunk + 8 * (p / 16))
    }

    /// Global tensor coordinate corresponding to local cell `(r, c)`.
    pub open spec fn global_pos(self, r: int, c: int) -> Shape {
        match self.rank {
            TmaEpiRank::Rank2 { m_base, n_base } => seq![m_base + r, n_base + c],
            TmaEpiRank::Rank4 { batch, head, q_row0, d_off } => seq![
                batch,
                head,
                q_row0 + r,
                d_off + c,
            ],
        }
    }

    /// Exact TMA descriptor + coordinate match for this staging box.
    pub open spec fn matches_map(self, m: CoreTensorMapDecl, coords: Seq<int>) -> bool {
        &&& m.swizzle == SwizzleKind::Xor128B
        &&& match self.rank {
            TmaEpiRank::Rank2 { m_base, n_base } => {
                &&& m.box_dims@ == seq![64u32, self.box_rows as u32]
                &&& m.elem_strides@ == seq![1u32, 1u32]
                &&& coords == seq![n_base, m_base]
            },
            TmaEpiRank::Rank4 { batch, head, q_row0, d_off } => {
                &&& m.box_dims@ == seq![64u32, 64u32, 1u32, 1u32]
                &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
                &&& coords == seq![d_off, q_row0, head, batch]
            },
        }
    }
}

/// Proves `b.st_row_addr(row0, chunk, p)` equals `b.smem_base + tma_swizzle_addr(off, Xor128B)`
/// matching the `swizzled_xor128b` PTX address arithmetic.
pub proof fn lemma_tma_epi_st_row_eq_swizzle(b: TmaEpiBox, row0: int, chunk: int, p: int)
    requires
        b.valid(),
        0 <= row0 && row0 % 16 == 0 && row0 + 16 <= b.box_rows,
        0 <= chunk < 4,
        0 <= p < 32,
    ensures
        ({
            let row = row0 + (p % 16);
            let col_bytes = 32 * chunk + 16 * (p / 16);
            let off = row * 128 + col_bytes;
            b.st_row_addr(row0, chunk, p) == b.smem_base + tma_swizzle_addr(
                off,
                SwizzleKind::Xor128B,
            )
        }),
{
    reveal(TmaEpiBox::cell_addr);
    reveal(TmaEpiBox::st_row_addr);
    let row = row0 + (p % 16);
    let col_bytes = 32 * chunk + 16 * (p / 16);
    let off = row * 128 + col_bytes;
    assert(b.smem_base + (row * 64 + (16 * chunk + 8 * (p / 16))) * 2 == b.smem_base + off);
    lemma_fundamental_div_mod(b.smem_base, 1024);
    assert(b.smem_base % 1024 == 0 && 0 <= off);
    let q = b.smem_base / 1024;
    assert(b.smem_base == 1024 * q);
    lemma_fundamental_div_mod(off, 16);
    lemma_fundamental_div_mod(off, 128);
    let chunk0 = off / 16;
    let row0_a = off / 128;
    let rem16 = off % 16;
    assert((b.smem_base + off) / 16 == 64 * q + chunk0 && (b.smem_base + off) % 16 == rem16) by {
        lemma_fundamental_div_mod_converse(b.smem_base + off, 16, 64 * q + chunk0, rem16);
    }
    assert((b.smem_base + off) / 128 == 8 * q + row0_a) by {
        lemma_fundamental_div_mod_converse(b.smem_base + off, 128, 8 * q + row0_a, off % 128);
    }
    assert((64 * q + chunk0) / 8 == 8 * q + chunk0 / 8 && (64 * q + chunk0) % 8 == chunk0 % 8) by {
        lemma_fundamental_div_mod(chunk0, 8);
        lemma_fundamental_div_mod_converse(64 * q + chunk0, 8, 8 * q + chunk0 / 8, chunk0 % 8);
    }
    assert((8 * q + row0_a) % 8 == row0_a % 8) by {
        lemma_fundamental_div_mod(row0_a, 8);
        lemma_fundamental_div_mod_converse(8 * q + row0_a, 8, q + row0_a / 8, row0_a % 8);
    }
}

/// Exact coordinate identity between `StMatrixX4B16 { trans: false }` on `b.st_row_addr`
/// and `b.cell_addr(row0 + r16, 16 * chunk + c16)` (matching both WGMMA `d_slot` and MMA panels).
pub proof fn lemma_tma_epi_stmatrix_cell(
    b: TmaEpiBox,
    row0: int,
    chunk: int,
    lane: int,
    i: int,
    h: int,
)
    requires
        b.valid(),
        0 <= row0 && row0 % 16 == 0 && row0 + 16 <= b.box_rows,
        0 <= chunk < 4,
        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2,
    ensures
        ({
            let r_addrs = Seq::new(32, |p: int| b.st_row_addr(row0, chunk, p));
            let r_cell = row0 + 8 * (i % 2) + (lane / 4);
            let c_cell = 16 * chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
            let (p, col) = warp_mat::matrix_coord(false, lane, i, h);
            &&& 0 <= p < 32 && 0 <= col < 8
            &&& 0 <= r_cell < b.box_rows && 0 <= c_cell < 64
            &&& warp_mat::matrix_addr(r_addrs, false, lane, i, h) == b.cell_addr(r_cell, c_cell)
            &&& (row0 % 64 == 0 || row0 % 16 == 0 ==> {
                let warp = (row0 % 64) / 16;
                let slot = 8 * chunk + 2 * i + h;
                let (dr, dc) = wg::d_coord(32 * warp + lane, slot);
                dr == (row0 % 64) + 8 * (i % 2) + (lane / 4) && dc == c_cell
            })
        }),
{
    reveal(TmaEpiBox::cell_addr);
    reveal(TmaEpiBox::st_row_addr);
    let g = lane / 4;
    let t = 2 * (lane % 4) + h;
    let p = 8 * i + g;
    assert(0 <= g < 8 && 0 <= t < 8 && 0 <= p < 32);
    assert(p % 16 == 8 * (i % 2) + g && p / 16 == i / 2);
    let r_cell = row0 + (p % 16);
    let c0 = 16 * chunk + 8 * (p / 16);
    lemma_lin_row_aligned(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, r_cell, c0);
    let lin = b.smem_base + (r_cell * 64 + c0) * 2;
    assert(lin + 2 * t == b.smem_base + (r_cell * 64 + (c0 + t)) * 2);
    lemma_swizzle_intra16(SwizzleKind::Xor128B, lin, 2 * t);
    let warp = (row0 % 64) / 16;
    let slot = 8 * chunk + 2 * i + h;
    assert(0 <= warp < 4 && 16 * warp == row0 % 64);
    assert((32 * warp + lane) / 32 == warp && (32 * warp + lane) % 32 == lane);
    assert(slot / 4 == 2 * chunk + (i / 2) && slot % 4 == 2 * (i % 2) + h);
}

/// Inverse of `lemma_tma_epi_stmatrix_cell`: every local cell `(r, c)` inside a
/// 16x16 sub-tile `(row0, 16 * chunk)` comes from a unique `(lane, i, h)`.
pub proof fn lemma_tma_epi_cell_to_slot(r_in_tile: int, c_in_tile: int) -> (out: (int, int, int))
    requires
        0 <= r_in_tile < 16,
        0 <= c_in_tile < 16,
    ensures
        ({
            let (lane, i, h) = out;
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& 8 * (i % 2) + (lane / 4) == r_in_tile
            &&& 8 * (i / 2) + 2 * (lane % 4) + h == c_in_tile
        }),
{
    let q_r = r_in_tile / 8;
    let g = r_in_tile % 8;
    let q_c = c_in_tile / 8;
    let t = c_in_tile % 8;
    let i = 2 * q_c + q_r;
    let lane = 4 * g + t / 2;
    let h = t % 2;
    (lane, i, h)
}

/// Bounds, 16B alignment, and pairwise disjointness of all 32 `st_row_addr`s of one 16x16 sub-tile.
pub proof fn lemma_tma_epi_st_rows_valid(b: TmaEpiBox, row0: int, chunk: int)
    requires
        b.valid(),
        0 <= row0 && row0 % 16 == 0 && row0 + 16 <= b.box_rows,
        0 <= chunk < 4,
    ensures
        ({
            let r_addrs = Seq::new(32, |p: int| b.st_row_addr(row0, chunk, p));
            &&& warp_mat::disjoint_rows(r_addrs)
            &&& (forall|p: int|
                0 <= p < 32 ==> {
                    let a = #[trigger] r_addrs[p];
                    &&& a % 16 == 0
                    &&& b.smem_base <= a && a + 16 <= b.smem_base + b.box_bytes()
                })
        }),
{
    let r_addrs = Seq::new(32, |p: int| b.st_row_addr(row0, chunk, p));
    assert forall|p: int| 0 <= p < 32 implies {
        let a = #[trigger] r_addrs[p];
        a % 16 == 0 && b.smem_base <= a && a + 16 <= b.smem_base + b.box_bytes()
    } by {
        reveal(TmaEpiBox::cell_addr);
        reveal(TmaEpiBox::st_row_addr);
        let rp = row0 + (p % 16);
        let cp = 16 * chunk + 8 * (p / 16);
        lemma_swizzle_row_in_range(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, rp, cp);
    }
    assert forall|p: int, q: int|
        #![trigger r_addrs[p], r_addrs[q]]
        0 <= p < 32 && 0 <= q < 32 && p != q implies r_addrs[p] + 16 <= r_addrs[q] || r_addrs[q]
        + 16 <= r_addrs[p] by {
        reveal(TmaEpiBox::cell_addr);
        reveal(TmaEpiBox::st_row_addr);
        let rp = row0 + (p % 16);
        let cp = 16 * chunk + 8 * (p / 16);
        let rq = row0 + (q % 16);
        let cq = 16 * chunk + 8 * (q / 16);
        lemma_lin_row_aligned(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, rp, cp);
        lemma_lin_row_aligned(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, rq, cq);
        let lin_p = b.smem_base + (rp * 64 + cp) * 2;
        let lin_q = b.smem_base + (rq * 64 + cq) * 2;
        assert(rp != rq || cp != cq);
        if lin_p == lin_q {
            lemma_flatten_2d_injective(rp, cp, rq, cq, 64);
        }
        lemma_swizzle_rows_disjoint(SwizzleKind::Xor128B, lin_p, lin_q);
    }
}

/// Bounds, alignment, and linear-index identity for one BF16 cell `(r, c)` inside `b`.
pub proof fn lemma_tma_epi_cell_in_box(b: TmaEpiBox, r: int, c: int)
    requires
        b.valid(),
        0 <= r < b.box_rows,
        0 <= c < 64,
    ensures
        ({
            let a = b.cell_addr(r, c);
            &&& a == tma_swizzle_addr(b.smem_base + 2 * (r * 64 + c), SwizzleKind::Xor128B)
            &&& a % 2 == 0
            &&& b.smem_base <= a && a + 2 <= b.smem_base + b.box_bytes()
        }),
{
    reveal(TmaEpiBox::cell_addr);
    let c0 = 8 * (c / 8);
    let rem = c % 8;
    lemma_swizzle_row_in_range(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, r, c0);
    let lin0 = b.smem_base + (r * 64 + c0) * 2;
    assert(lin0 + 2 * rem == b.smem_base + (r * 64 + c) * 2);
    lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * rem);
}

/// Distinct cells `(r1, c1) != (r2, c2)` in `b` occupy disjoint 2-byte physical spans.
pub proof fn lemma_tma_epi_cells_disjoint(b: TmaEpiBox, r1: int, c1: int, r2: int, c2: int)
    requires
        b.valid(),
        0 <= r1 < b.box_rows && 0 <= c1 < 64,
        0 <= r2 < b.box_rows && 0 <= c2 < 64,
        r1 != r2 || c1 != c2,
    ensures
        b.cell_addr(r1, c1) + 2 <= b.cell_addr(r2, c2) || b.cell_addr(r2, c2) + 2 <= b.cell_addr(
            r1,
            c1,
        ),
{
    reveal(TmaEpiBox::cell_addr);
    let lin1 = b.smem_base + (r1 * 64 + c1) * 2;
    let lin2 = b.smem_base + (r2 * 64 + c2) * 2;
    lemma_tma_epi_cell_in_box(b, r1, c1);
    lemma_tma_epi_cell_in_box(b, r2, c2);
    if r1 * 64 + c1 == r2 * 64 + c2 {
        lemma_flatten_2d_injective(r1, c1, r2, c2, 64);
    }
    assert(lin1 != lin2);
    assert(b.cell_addr(r1, c1) != b.cell_addr(r2, c2)) by {
        lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin1);
        lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin2);
    }
}

/// Every physical byte `a` in `[b.smem_base, b.smem_base + b.box_bytes())` maps to a
/// unique logical BF16 cell `(r, c)` and byte offset `off in {0, 1}` inside `b`.
pub proof fn lemma_tma_epi_byte_in_tile(b: TmaEpiBox, a: int) -> (out: (int, int, int))
    requires
        b.valid(),
        b.smem_base <= a < b.smem_base + b.box_bytes(),
    ensures
        ({
            let (r, c, off) = out;
            &&& 0 <= r < b.box_rows && 0 <= c < 64 && (off == 0 || off == 1)
            &&& a == b.cell_addr(r, c) + off
        }),
{
    hide(tma_swizzle_addr);
    let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
    let row_a = (a - b.smem_base) / 128;
    let col_a = (a - b.smem_base) % 128;
    assert(a == b.smem_base + row_a * 128 + col_a && 0 <= row_a < b.box_rows && 0 <= col_a < 128);
    assert(b.smem_base <= lin && lin < b.smem_base + b.box_bytes()) by {
        lemma_tma_tile_swizzle_match(
            SwizzleKind::Xor128B,
            b.smem_base,
            row_a,
            col_a,
            b.box_rows,
            128,
        );
    }
    let rel = lin - b.smem_base;
    let r = rel / 128;
    let c = (rel % 128) / 2;
    let off = rel % 2;
    assert(0 <= r < b.box_rows && 0 <= c < 64 && (off == 0 || off == 1));
    assert(lin == b.smem_base + (r * 64 + c) * 2 + off);
    assert(tma_swizzle_addr(lin, SwizzleKind::Xor128B) == b.cell_addr(r, c) + off) by {
        reveal(TmaEpiBox::cell_addr);
        let c0 = 8 * (c / 8);
        let lin0 = b.smem_base + (r * 64 + c0) * 2;
        lemma_lin_row_aligned(SwizzleKind::Xor128B, b.smem_base, b.box_rows, 64, r, c0);
        lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * (c % 8));
        lemma_swizzle_intra16(SwizzleKind::Xor128B, lin0, 2 * (c % 8) + off);
    }
    assert(tma_swizzle_addr(lin, SwizzleKind::Xor128B) == a) by {
        lemma_tma_swizzle_involution(SwizzleKind::Xor128B, a);
    }
    (r, c, off)
}

/// Exact `tma_box_elements`, `tma_box_bytes`, and `tma_global_pos` correspondence for
/// both 2D (`Rank2`) and 4D (`Rank4`) `TmaEpiBox`es.
pub proof fn lemma_tma_epi_global_pos(b: TmaEpiBox, m: CoreTensorMapDecl, coords: Seq<int>, k: int)
    requires
        b.valid(),
        b.matches_map(m, coords),
        0 <= k < b.box_elems(),
    ensures
        tma_box_elements(m.box_dims@, m.elem_strides@) == b.box_elems() as nat,
        tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@) == b.box_bytes() as nat,
        tma_global_pos(m.box_dims@, m.elem_strides@, coords, k) == b.global_pos(k / 64, k % 64),
{
    assert(element::width(Storage::Bf16) == 2nat);
    let sh = tma_tile_shape(m.box_dims@, m.elem_strides@);
    match b.rank {
        TmaEpiRank::Rank2 { m_base, n_base } => {
            assert(m.box_dims@.len() == 2 && m.elem_strides@.len() == 2);
            assert(tma_axis_count(64u32, 1u32) == 64nat);
            assert(tma_axis_count(b.box_rows as u32, 1u32) == b.box_rows as nat);
            assert(sh.len() == 2 && sh[0] == b.box_rows && sh[1] == 64int);
            assert(sh =~= seq![b.box_rows, 64int]);
            reveal_with_fuel(size, 4);
            assert(sh.skip(1) =~= seq![64int]);
            assert(sh.skip(2) =~= Seq::<int>::empty());
            assert(size(sh) == (b.box_rows * 64) as nat);
            assert(size(sh.skip(1)) == 64nat && size(sh.skip(2)) == 1nat);
            assert(0 <= k / 64 < b.box_rows);
            lemma_small_mod((k / 64) as nat, b.box_rows as nat);
            let rel = coord(sh, k);
            assert(rel.len() == 2 && rel[0] == k / 64 && rel[1] == k % 64);
            let gp = tma_global_pos(m.box_dims@, m.elem_strides@, coords, k);
            assert(gp.len() == 2 && gp[0] == m_base + k / 64 && gp[1] == n_base + k % 64);
            assert(gp =~= b.global_pos(k / 64, k % 64));
        },
        TmaEpiRank::Rank4 { batch, head, q_row0, d_off } => {
            assert(m.box_dims@.len() == 4 && m.elem_strides@.len() == 4);
            assert(tma_axis_count(64u32, 1u32) == 64nat && tma_axis_count(1u32, 1u32) == 1nat);
            assert(sh.len() == 4 && sh[0] == 1 && sh[1] == 1 && sh[2] == 64 && sh[3] == 64);
            assert(sh =~= seq![1int, 1int, 64int, 64int]);
            reveal_with_fuel(size, 6);
            assert(sh.skip(1) =~= seq![1int, 64int, 64int]);
            assert(sh.skip(2) =~= seq![64int, 64int]);
            assert(sh.skip(3) =~= seq![64int]);
            assert(sh.skip(4) =~= Seq::<int>::empty());
            assert(size(sh) == 4096nat);
            assert(size(sh.skip(1)) == 4096nat && size(sh.skip(2)) == 4096nat && size(sh.skip(3))
                == 64nat && size(sh.skip(4)) == 1nat);
            let rel = coord(sh, k);
            assert(rel[0] == (k / 4096) % 1 && rel[1] == (k / 4096) % 1 && rel[2] == (k / 64) % 64
                && rel[3] == (k / 1) % 64);
            assert(rel.len() == 4 && rel[0] == 0 && rel[1] == 0 && rel[2] == k / 64 && rel[3] == k
                % 64);
            let gp = tma_global_pos(m.box_dims@, m.elem_strides@, coords, k);
            assert(gp.len() == 4 && gp[0] == batch && gp[1] == head && gp[2] == q_row0 + k / 64
                && gp[3] == d_off + k % 64);
            assert(gp =~= b.global_pos(k / 64, k % 64));
        },
    }
}

} // verus!
