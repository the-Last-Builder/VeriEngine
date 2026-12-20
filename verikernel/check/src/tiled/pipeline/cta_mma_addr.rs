//! Swizzled shared-memory row address arithmetic for `MmaSync` `LdMatrixX4B16`
//! warp loads on aligned TMA ring tile slots.
use super::plan::MmaLoadSite;
use super::sym_val::LocalMatRow;
use crate::swizzle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Intra-16B invariance and 16B alignment of `tma_swizzle_addr` on any 16B-aligned linear address.
proof fn lemma_tma_swizzle_intra16(kind: SwizzleKind, lin_row: int, off: int)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        lin_row >= 0 && lin_row % 16 == 0,
        0 <= off < 16,
    ensures
        tma_swizzle_addr(lin_row, kind) % 16 == 0,
        tma_swizzle_addr(lin_row, kind) + off == tma_swizzle_addr(lin_row + off, kind),
{
    lemma_fundamental_div_mod_converse(lin_row + off, 16, lin_row / 16, off);
    lemma_div_denominator(lin_row, 16, 8);
    lemma_div_denominator(lin_row + off, 16, 8);
    assert((lin_row + off) / 16 == lin_row / 16 && (lin_row + off) % 16 == off && (lin_row + off)
        / 128 == lin_row / 128);
    let phys = tma_swizzle_addr(lin_row, kind);
    match kind {
        SwizzleKind::Linear => {},
        SwizzleKind::Xor32B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 2) * 2 + xor_bits(chunk % 2, row % 2, 1);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor64B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 4) * 4 + xor_bits(chunk % 4, row % 4, 2);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor128B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 8) * 8 + xor_bits(chunk % 8, row % 8, 3);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Pad16B => {},
    }
}

/// Expected `ldmatrix` row address for lane `p in 0..32` before swizzle commutation.
pub open spec fn mma_row_addr_expr(
    sw: SwizzleKind,
    base_slot: int,
    tile_k: int,
    n_panels: u32,
    ld: MmaLoadSite,
    p: int,
) -> int {
    let rk = if !ld.is_a && n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let local_row = if rk is Lane8 {
        p % 8
    } else {
        p % 16
    };
    let local_col = if p >= 16 {
        16int
    } else {
        0int
    };
    let off = local_row * (2 * tile_k) + local_col + 32 * (ld.ks as int);
    let panel_off = (ld.panel as int) * 32 * tile_k;
    base_slot + panel_off + tma_swizzle_addr(off, sw)
}

/// Named trigger predicate (zero `if` arguments) for one swizzled 16-bit halfword inside an `ldmatrix` row.
pub open spec fn mma_row_col_ok(
    sw: SwizzleKind,
    base_slot: int,
    tile_rows: int,
    tile_k: int,
    n_panels: u32,
    ld: MmaLoadSite,
    p: int,
    r_p: int,
    col: int,
) -> bool {
    let rk = if !ld.is_a && n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let row_in_tile = if rk is Lane8 {
        p % 8
    } else {
        16 * (ld.panel as int) + (p % 16)
    };
    let col_k = 16 * (ld.ks as int) + (if p >= 16 {
        8int
    } else {
        0int
    });
    &&& 0 <= row_in_tile < tile_rows
    &&& 0 <= col_k + col < tile_k
    &&& r_p + 2 * col == tma_swizzle_addr(
        base_slot + (row_in_tile * tile_k + (col_k + col)) * 2,
        sw,
    )
}

/// Pure swizzle and address-arithmetic lemma for `LdMatrixX4B16` on an aligned TMA tile slot.
pub proof fn lemma_mma_load_row_addr(
    sw: SwizzleKind,
    base_slot: int,
    tile_rows: int,
    tile_k: int,
    tile_bytes: int,
    n_panels: u32,
    k_steps: u32,
    ld: MmaLoadSite,
    p: int,
)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base_slot >= 0 && base_slot % tma_base_align(sw) == 0,
        k_steps == 1 || k_steps == 2 || k_steps == 4,
        n_panels == 1 || n_panels == 2 || n_panels == 4,
        tile_k == 16 * (k_steps as int),
        tile_bytes == 2 * tile_rows * tile_k,
        tma_box_row_bytes_valid(sw, 2 * tile_k),
        if ld.is_a {
            (tile_rows == 16 || tile_rows == 32) && 0 <= (ld.panel as int) < tile_rows / 16
        } else {
            tile_rows == 8 * (n_panels as int) && if n_panels == 1 {
                ld.panel == 0
            } else {
                0 <= (ld.panel as int) < (n_panels as int) / 2
            }
        },
        0 <= (ld.ks as int) < (k_steps as int),
        0 <= p < 32,
    ensures
        ({
            let row_addr = mma_row_addr_expr(sw, base_slot, tile_k, n_panels, ld, p);
            let rk = if !ld.is_a && n_panels == 1 {
                LocalMatRow::Lane8
            } else {
                LocalMatRow::Lane16
            };
            let row_in_tile = if rk is Lane8 {
                p % 8
            } else {
                16 * (ld.panel as int) + (p % 16)
            };
            let col_k = 16 * (ld.ks as int) + (if p >= 16 {
                8int
            } else {
                0int
            });
            &&& row_addr == tma_swizzle_addr(base_slot + (row_in_tile * tile_k + col_k) * 2, sw)
            &&& row_addr % 16 == 0
            &&& base_slot <= row_addr && row_addr + 16 <= base_slot + tile_bytes
            &&& (forall|col: int|
                0 <= col < 8 ==> #[trigger] mma_row_col_ok(
                    sw,
                    base_slot,
                    tile_rows,
                    tile_k,
                    n_panels,
                    ld,
                    p,
                    mma_row_addr_expr(sw, base_slot, tile_k, n_panels, ld, p),
                    col,
                ))
        }),
{
    hide(tma_swizzle_addr);
    hide(crate::swizzle::swizzle_byte_offset);
    hide(tma_swizzle_align);
    let row_bytes = 2 * tile_k;
    let rk = if !ld.is_a && n_panels == 1 {
        LocalMatRow::Lane8
    } else {
        LocalMatRow::Lane16
    };
    let local_row = if rk is Lane8 {
        p % 8
    } else {
        p % 16
    };
    let local_col = if p >= 16 {
        16int
    } else {
        0int
    };
    let col_bytes = local_col + 32 * (ld.ks as int);
    let off = local_row * row_bytes + col_bytes;
    let panel_rows = if rk is Lane8 {
        8int
    } else {
        16int
    };
    let panel_off = (ld.panel as int) * 32 * tile_k;
    let panel_base = base_slot + panel_off;
    let row_in_tile = if rk is Lane8 {
        p % 8
    } else {
        16 * (ld.panel as int) + (p % 16)
    };
    let col_k = 16 * (ld.ks as int) + (if p >= 16 {
        8int
    } else {
        0int
    });

    assert(0 <= local_row < panel_rows && 0 <= col_bytes < row_bytes && col_bytes % 16 == 0
        && col_bytes + 16 <= row_bytes) by {
        lemma_mod_multiples_basic(
            (if p >= 16 {
                1int
            } else {
                0int
            }) + 2 * (ld.ks as int),
            16,
        );
    }
    assert(panel_off == (ld.panel as int) * 16 * row_bytes && panel_off >= 0 && panel_base
        + panel_rows * row_bytes <= base_slot + tile_bytes) by (nonlinear_arith)
        requires
            row_bytes == 2 * tile_k && tile_bytes == 2 * tile_rows * tile_k,
            panel_off == (ld.panel as int) * 32 * tile_k && panel_base == base_slot + panel_off,
            tile_k == 16 * (k_steps as int) && k_steps >= 1,
            if rk is Lane8 {
                ld.panel == 0 && tile_rows == 8 && panel_rows == 8
            } else {
                panel_rows == 16 && 0 <= (ld.panel as int) && ((ld.panel as int) + 1) * 16
                    <= tile_rows
            },
    ;
    let align = tma_base_align(sw);
    assert(panel_base % align == 0 && panel_base % 16 == 0 && base_slot % 16 == 0 && row_bytes % 16
        == 0) by {
        match sw {
            SwizzleKind::Linear => {
                assert(align == 128 && row_bytes >= 32);
                assert(32 * tile_k == 128 * (4 * (k_steps as int))) by (nonlinear_arith)
                    requires
                        tile_k == 16 * (k_steps as int),
                ;
            },
            SwizzleKind::Xor32B => {
                assert(align == 256 && row_bytes == 32 && 32 * tile_k == 512);
            },
            SwizzleKind::Xor64B => {
                assert(align == 512 && row_bytes == 64 && 32 * tile_k == 1024);
            },
            SwizzleKind::Xor128B => {
                assert(align == 1024 && row_bytes == 128 && 32 * tile_k == 2048);
            },
            SwizzleKind::Pad16B => {},
        }
        lemma_fundamental_div_mod(base_slot, align);
        let q0 = base_slot / align;
        let q1 = (32 * tile_k) / align;
        lemma_fundamental_div_mod(32 * tile_k, align);
        assert(panel_base == (q0 + (ld.panel as int) * q1) * align) by (nonlinear_arith)
            requires
                base_slot == q0 * align,
                32 * tile_k == q1 * align,
                panel_base == base_slot + (ld.panel as int) * 32 * tile_k,
        ;
        lemma_mod_multiples_basic(q0 + (ld.panel as int) * q1, align);
        assert(align % 16 == 0);
        lemma_fundamental_div_mod(align, 16);
        let qa = align / 16;
        assert(panel_base == ((q0 + (ld.panel as int) * q1) * qa) * 16) by (nonlinear_arith)
            requires
                panel_base == (q0 + (ld.panel as int) * q1) * align,
                align == qa * 16,
        ;
        lemma_mod_multiples_basic((q0 + (ld.panel as int) * q1) * qa, 16);
        assert(base_slot == (q0 * qa) * 16) by (nonlinear_arith)
            requires
                base_slot == q0 * align,
                align == qa * 16,
        ;
        lemma_mod_multiples_basic(q0 * qa, 16);
    }
    lemma_tma_tile_swizzle_match(sw, 0, local_row, col_bytes, panel_rows, row_bytes);
    lemma_tma_tile_swizzle_match(sw, panel_base, local_row, col_bytes, panel_rows, row_bytes);
    let lin_row = panel_base + off;
    assert(lin_row == base_slot + (row_in_tile * tile_k + col_k) * 2) by (nonlinear_arith)
        requires
            lin_row == base_slot + (ld.panel as int) * 32 * tile_k + local_row * (2 * tile_k)
                + local_col + 32 * (ld.ks as int),
            col_k == 16 * (ld.ks as int) + (if p >= 16 {
                8int
            } else {
                0int
            }),
            local_col == (if p >= 16 {
                16int
            } else {
                0int
            }),
            if rk is Lane8 {
                ld.panel == 0 && row_in_tile == local_row
            } else {
                row_in_tile == 16 * (ld.panel as int) + local_row
            },
    ;
    let row_addr = panel_base + tma_swizzle_addr(off, sw);
    assert(row_addr == tma_swizzle_addr(lin_row, sw));
    assert(lin_row >= 0 && lin_row % 16 == 0) by {
        lemma_fundamental_div_mod(panel_base, 16);
        lemma_fundamental_div_mod(row_bytes, 16);
        lemma_fundamental_div_mod(col_bytes, 16);
        let q = panel_base / 16 + local_row * (row_bytes / 16) + col_bytes / 16;
        assert(lin_row == q * 16) by (nonlinear_arith)
            requires
                panel_base == (panel_base / 16) * 16,
                row_bytes == (row_bytes / 16) * 16,
                col_bytes == (col_bytes / 16) * 16,
                lin_row == panel_base + local_row * row_bytes + col_bytes,
                q == panel_base / 16 + local_row * (row_bytes / 16) + col_bytes / 16,
        ;
        lemma_mod_multiples_basic(q, 16);
    }
    lemma_tma_swizzle_intra16(sw, lin_row, 0);
    assert((base_slot + tile_bytes) % 16 == 0) by {
        lemma_fundamental_div_mod(base_slot, 16);
        lemma_fundamental_div_mod(row_bytes, 16);
        let q = base_slot / 16 + tile_rows * (row_bytes / 16);
        assert(base_slot + tile_bytes == q * 16) by (nonlinear_arith)
            requires
                base_slot == (base_slot / 16) * 16,
                row_bytes == (row_bytes / 16) * 16,
                row_bytes == 2 * tile_k,
                tile_bytes == 2 * tile_rows * tile_k,
                q == base_slot / 16 + tile_rows * (row_bytes / 16),
        ;
        lemma_mod_multiples_basic(q, 16);
    }
    assert(base_slot <= row_addr && row_addr + 16 <= base_slot + tile_bytes) by {
        lemma_fundamental_div_mod(row_addr, 16);
        lemma_fundamental_div_mod(base_slot + tile_bytes, 16);
    }
    assert forall|col: int| 0 <= col < 8 implies #[trigger] mma_row_col_ok(
        sw,
        base_slot,
        tile_rows,
        tile_k,
        n_panels,
        ld,
        p,
        mma_row_addr_expr(sw, base_slot, tile_k, n_panels, ld, p),
        col,
    ) by {
        lemma_tma_swizzle_intra16(sw, lin_row, 2 * col);
        assert(lin_row + 2 * col == base_slot + (row_in_tile * tile_k + (col_k + col)) * 2)
            by (nonlinear_arith)
            requires
                lin_row == base_slot + (row_in_tile * tile_k + col_k) * 2,
        ;
    }
}

} // verus!
