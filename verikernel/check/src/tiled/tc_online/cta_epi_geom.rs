//! Shared byte addresses and the output tensor map.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

#[verifier::rlimit(15)]
pub proof fn lemma_epi_half(base: int, r: int, c: int)
    requires
        base >= 0,
        base % 1024 == 0,
        0 <= r < 64,
        0 <= c < 64,
    ensures
        ({
            let a = tc_swz_half_addr(base, r, c);
            let lin = base + 128 * r + 2 * c;
            &&& base <= a && a + 2 <= base + 8192 && a % 2 == 0
            &&& (c % 8 == 0 ==> a % 16 == 0 && a + 16 <= base + 8192)
            &&& a == tc_swz_half_addr(base, r, c - c % 8) + 2 * (c % 8)
            &&& tma_swizzle_addr(a, SwizzleKind::Xor128B) == lin
            &&& tma_swizzle_addr(a + 1, SwizzleKind::Xor128B) == lin + 1
        }),
{
    hide(tma_swizzle_addr);
    let k = SwizzleKind::Xor128B;
    let c0 = c - c % 8;
    let lin = base + 128 * r + 2 * c0;
    assert(lin % 16 == 0);
    lemma_swizzle_row_in_range(k, base, 64, 64, r, c0);
    lemma_swizzle_intra16(k, lin, 2 * (c % 8));
    lemma_swizzle_intra16(k, lin, 2 * (c % 8) + 1);
    lemma_tma_swizzle_involution(k, base + 128 * r + 2 * c);
    lemma_tma_swizzle_involution(k, base + 128 * r + 2 * c + 1);
}

pub proof fn lemma_epi_position(coords: Seq<int>, k: int)
    requires
        coords.len() == 4,
        0 <= k < 4096,
    ensures
        tma_global_pos(seq![64u32, 64u32, 1u32, 1u32], seq![1u32, 1u32, 1u32, 1u32], coords, k)
            =~= seq![coords[3], coords[2], coords[1] + k / 64, coords[0] + k % 64],
{
    let bd = seq![64u32, 64u32, 1u32, 1u32];
    let es = seq![1u32, 1u32, 1u32, 1u32];
    let ts = tma_tile_shape(bd, es);
    assert(tma_axis_count(1, 1) == 1 && tma_axis_count(64, 1) == 64);
    assert forall|i: int| 0 <= i < 4 implies #[trigger] ts[i] == seq![
        1int,
        1int,
        64int,
        64int,
    ][i] by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    assert(ts =~= seq![1int, 1int, 64int, 64int]);
    reveal_with_fuel(size, 5);
    let a = ts.skip(1);
    let b = a.skip(1);
    let c = b.skip(1);
    assert(a =~= seq![1int, 64int, 64int]);
    assert(b =~= seq![64int, 64int]);
    assert(c =~= seq![64int]);
    assert(c.skip(1) =~= Seq::<int>::empty());
    assert(ts.skip(2) =~= b && ts.skip(3) =~= c && ts.skip(4) =~= Seq::<int>::empty());
    assert(size(c.skip(1)) == 1);
    assert(size(c) == 64nat * size(c.skip(1)));
    assert(size(c) == 64);
    assert(size(b) == 64nat * size(c));
    assert(size(a) == 1nat * size(b));
    assert(size(b) == 4096);
    assert(size(a) == 4096 && size(b) == 4096 && size(c) == 64);
    assert(ts[0] == 1 && ts[1] == 1 && ts[2] == 64 && ts[3] == 64);
    assert(size(ts.skip(1)) == 4096 && size(ts.skip(2)) == 4096 && size(ts.skip(3)) == 64 && size(
        ts.skip(4),
    ) == 1);
    assert(coord(ts, k)[0] == 0);
    assert(coord(ts, k)[1] == 0);
    assert(coord(ts, k)[2] == k / 64);
    lemma_fundamental_div_mod_converse(k, 1, k, 0);
    assert(k / (size(ts.skip(4)) as int) == k);
    assert(coord(ts, k)[3] == k % 64);
    assert forall|i: int| 0 <= i < 4 implies #[trigger] coord(ts, k)[i] == seq![
        0int,
        0int,
        k / 64,
        k % 64,
    ][i] by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    assert(coord(ts, k) =~= seq![0int, 0int, k / 64, k % 64]);
    let pos = tma_global_pos(bd, es, coords, k);
    assert forall|j: int| 0 <= j < 4 implies #[trigger] pos[j] == seq![
        coords[3],
        coords[2],
        coords[1] + k / 64,
        coords[0] + k % 64,
    ][j] by {
        assert(j == 0 || j == 1 || j == 2 || j == 3);
        assert(es[3 - j] == 1);
        assert(coord(ts, k)[j] * (es[3 - j] as int) == coord(ts, k)[j]) by (nonlinear_arith)
            requires
                es[3 - j] == 1,
        ;
    }
}

pub open spec fn epi_in_q(ctx: TcCtaCtx, a: int) -> bool {
    ctx.arena_base() <= a < ctx.arena_base() + ctx.geo().q_bytes
}

proof fn lemma_epi_unshuffle(base: int, a: int) -> (rc: (int, int, int))
    requires
        0 <= base,
        base % 1024 == 0,
        base <= a < base + 8192,
    ensures
        0 <= rc.0 < 64,
        0 <= rc.1 < 64,
        0 <= rc.2 < 2,
        a == tc_swz_half_addr(base, rc.0, rc.1) + rc.2,
        tma_swizzle_addr(a, SwizzleKind::Xor128B) == base + 128 * rc.0 + 2 * rc.1 + rc.2,
{
    hide(tma_swizzle_addr);
    let x = a - base;
    let a0 = tc_swz_half_addr(base, x / 128, (x % 128) / 2);
    lemma_epi_half(base, x / 128, (x % 128) / 2);
    let kind = SwizzleKind::Xor128B;
    let lin = tma_swizzle_addr(a, kind);
    if x % 2 == 0 {
        assert(lin == a0);
    } else {
        lemma_swizzle_intra16(kind, a - a % 16, a % 16);
        lemma_swizzle_intra16(kind, a - a % 16, a % 16 - 1);
        assert(lin == a0 + 1);
    }
    let k = lin - base;
    let r = k / 128;
    let c = k % 128 / 2;
    let b = k % 2;
    lemma_epi_half(base, r, c);
    lemma_tma_swizzle_involution(kind, a);
    if b == 1 {
        lemma_swizzle_intra16(kind, lin - lin % 16, lin % 16);
        lemma_swizzle_intra16(kind, lin - lin % 16, lin % 16 - 1);
    }
    (r, c, b)
}

#[verifier::rlimit(20)]
pub proof fn lemma_epi_linear(ctx: TcCtaCtx, a: int) -> (rc: (int, int, int, int, int))
    requires
        ctx.wf(),
        epi_in_q(ctx, a),
    ensures
        ({
            let (w, d, r, c, b) = rc;
            let k = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ctx.arena_base();
            &&& 0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves
            &&& 0 <= r < 64 && 0 <= c < 64 && 0 <= b < 2
            &&& ctx.q_tile_addr(w, d) <= a < ctx.q_tile_addr(w, d) + 8192
            &&& a == tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c) + b
            &&& k / 8192 == w * (ctx.geo().d_halves as int) + d
            &&& (k % 8192) / 2048 == r / 16 && (k % 128) / 32 == c / 16
            &&& (if ctx.geo().d_halves == 2 {
                (k / 8192) / 2
            } else {
                k / 8192
            }) == w
            &&& (if ctx.geo().d_halves == 2 {
                (k / 8192) % 2
            } else {
                0int
            }) == d
        }),
{
    hide(tma_swizzle_addr);
    lemma_epi_geometry(ctx);
    lemma_geo_byte_sizes(ctx);
    let tile = (a - ctx.arena_base()) / 8192;
    let h = ctx.geo().d_halves as int;
    let w = if h == 2 {
        tile / 2
    } else {
        tile
    };
    let d = if h == 2 {
        tile % 2
    } else {
        0int
    };
    if h == 1 {
        assert(ctx.geo().q_bytes == 8192 * ctx.geo().n_wgs);
    } else {
        assert(h == 2 && ctx.geo().q_bytes == 16384 * ctx.geo().n_wgs);
    }
    lemma_q_tile_geom(ctx, w, d);
    lemma_cta_regions_valid(ctx);
    let base = ctx.q_tile_addr(w, d);
    assert(tile == w * h + d) by {
        if h == 1 {
        } else {
            assert(h == 2);
        }
    }
    assert(base <= a < base + 8192);
    let (r, c, b) = lemma_epi_unshuffle(base, a);
    let k = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ctx.arena_base();
    assert(k == tile * 8192 + 128 * r + 2 * c + b);
    assert(k / 8192 == tile);
    assert((k % 8192) / 2048 == r / 16 && (k % 128) / 32 == c / 16);
    (w, d, r, c, b)
}

#[verifier::rlimit(15)]
pub proof fn lemma_epi_written(ctx: TcCtaCtx, e: TcEpiGhost, pos: (int, int, int, int))
    requires
        ctx.wf(),
        0 <= pos.0 < ctx.geo().n_wgs,
        0 <= pos.1 < ctx.geo().d_halves,
        0 <= pos.2 < 64,
        0 <= pos.3 < 64,
    ensures
        ({
            let (w, d, r, c) = pos;
            let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
            let done = d * 4 + c / 16 < e.warps_done[4 * w + r / 16];
            &&& epi_in_q(ctx, a) && epi_in_q(ctx, a + 1)
            &&& epi_written(ctx, e, a) == done && epi_written(ctx, e, a + 1) == done
        }),
{
    hide(tma_swizzle_addr);
    let (w, d, r, c) = pos;
    let h = ctx.geo().d_halves as int;
    lemma_cta_regions_valid(ctx);
    lemma_q_tile_geom(ctx, w, d);
    lemma_epi_half(ctx.q_tile_addr(w, d), r, c);
    let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
    let k = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ctx.arena_base();
    assert(k == (w * h + d) * 8192 + 128 * r + 2 * c);
    assert(tma_swizzle_addr(a + 1, SwizzleKind::Xor128B) - ctx.arena_base() == k + 1);
    assert(k % 8192 == 128 * r + 2 * c && (k + 1) % 8192 == 128 * r + 2 * c + 1);
    assert(k % 128 == 2 * c && (k + 1) % 128 == 2 * c + 1);
    assert(k / 8192 == w * h + d && (k + 1) / 8192 == w * h + d);
    assert((k % 8192) / 2048 == r / 16 && ((k + 1) % 8192) / 2048 == r / 16);
    assert((k % 128) / 32 == c / 16 && ((k + 1) % 128) / 32 == c / 16);

    lemma_prologue_geo_facts(ctx);
    if h == 1 {
        assert(d == 0);
        assert(w * h == w) by (nonlinear_arith)
            requires
                h == 1,
        ;
    } else {
        assert(h == 2);
        assert(w * h == 2 * w) by (nonlinear_arith)
            requires
                h == 2,
        ;
        lemma_fundamental_div_mod_converse(w * h + d, 2, w, d);
    }
}

} // verus!
