//! Physical row providers and the inverse register-to-cell mapping for an output warp.
use super::cta_ctx::*;
use super::cta_epi_geom::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use vstd::prelude::*;

verus! {

pub open spec fn epi_rows(ctx: TcCtaCtx, gw: int, ord: int) -> Seq<int> {
    let base = ctx.q_tile_addr(gw / 4, ord / 4);
    Seq::new(
        32,
        |p: int| tc_swz_half_addr(base, 16 * (gw % 4) + p % 16, 16 * (ord % 4) + 8 * (p / 16)),
    )
}

pub open spec fn epi_wb(rows: Seq<int>) -> Set<int> {
    let fp = warp_mat::footprint(rows);
    fp.union(fp.map(|a: int| a + 1))
}

proof fn lemma_epi_wb_range(rows: Seq<int>, lo: int, hi: int)
    requires
        forall|p: int|
            0 <= p < 32 ==> lo <= (#[trigger] rows[p]) && rows[p] + 16 <= hi && rows[p] % 16 == 0,
    ensures
        forall|a: int| #[trigger] epi_wb(rows).contains(a) ==> lo <= a < hi,
{
    let fp = warp_mat::footprint(rows);
    assert forall|a: int| #[trigger] fp.contains(a) implies lo <= a && a + 2 <= hi by {
        let p = choose|p: int| #[trigger] warp_mat::in_row(rows, p, a);
        assert(rows[p] % 16 == 0);
    }
}

proof fn lemma_epi_row_addresses(rows: Seq<int>, base: int, warp: int, chunk: int)
    requires
        0 <= base,
        base % 1024 == 0,
        0 <= warp < 4,
        0 <= chunk < 4,
        forall|p: int|
            0 <= p < 32 ==> #[trigger] rows[p] == tc_swz_half_addr(
                base,
                16 * warp + p % 16,
                16 * chunk + 8 * (p / 16),
            ),
    ensures
        warp_mat::disjoint_rows(rows),
        forall|p: int|
            0 <= p < 32 ==> (#[trigger] rows[p]) % 16 == 0 && base <= rows[p] && rows[p] + 16
                <= base + 8192,
        forall|a: int| #[trigger] epi_wb(rows).contains(a) ==> base <= a < base + 8192,
{
    hide(tma_swizzle_addr);
    hide(warp_mat::footprint);
    assert forall|p: int| 0 <= p < 32 implies (#[trigger] rows[p]) % 16 == 0 && base <= rows[p]
        && rows[p] + 16 <= base + 8192 by {
        lemma_epi_half(base, 16 * warp + p % 16, 16 * chunk + 8 * (p / 16));
    }
    assert forall|p: int, q: int| 0 <= p < 32 && 0 <= q < 32 && p != q implies (#[trigger] rows[p])
        + 16 <= (#[trigger] rows[q]) || rows[q] + 16 <= rows[p] by {
        let a = base + 128 * (16 * warp + p % 16) + 2 * (16 * chunk + 8 * (p / 16));
        let b = base + 128 * (16 * warp + q % 16) + 2 * (16 * chunk + 8 * (q / 16));
        assert(a != b) by {
            if a == b {
                assert(p % 16 == q % 16 && p / 16 == q / 16);
            }
        }
        lemma_swizzle_rows_disjoint(SwizzleKind::Xor128B, a, b);
    }
    lemma_epi_wb_range(rows, base, base + 8192);
}

pub proof fn lemma_epi_rows(ctx: TcCtaCtx, gw: int, ord: int)
    requires
        ctx.wf(),
        0 <= gw < ctx.n_threads() / 32,
        0 <= ord < 4 * ctx.geo().d_halves,
    ensures
        ({
            let rows = epi_rows(ctx, gw, ord);
            &&& warp_mat::disjoint_rows(rows)
            &&& (forall|p: int|
                0 <= p < 32 ==> {
                    let a = #[trigger] rows[p];
                    &&& a % 16 == 0 && 0 <= a && a + 16 <= 4294967296
                    &&& ctx.arena_base() <= a && a + 16 <= ctx.arena_base() + ctx.geo().q_bytes
                })
            &&& (forall|a: int| #[trigger] epi_wb(rows).contains(a) ==> epi_in_q(ctx, a))
        }),
{
    hide(tma_swizzle_addr);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_q_tile_geom(ctx, gw / 4, ord / 4);
    let base = ctx.q_tile_addr(gw / 4, ord / 4);
    let rows = epi_rows(ctx, gw, ord);
    lemma_epi_row_addresses(rows, base, gw % 4, ord % 4);
    assert(base + 8192 <= 4294967296);
}

pub proof fn lemma_epi_row_byte(ctx: TcCtaCtx, gw: int, ord: int, p: int, off: int)
    requires
        ctx.wf(),
        0 <= gw < ctx.n_threads() / 32,
        0 <= ord < 4 * ctx.geo().d_halves,
        0 <= p < 32,
        0 <= off < 16,
    ensures
        ({
            let a = epi_rows(ctx, gw, ord)[p] + off;
            let r = 16 * (gw % 4) + p % 16;
            let c = 16 * (ord % 4) + 8 * (p / 16) + off / 2;
            let base = ctx.q_tile_addr(gw / 4, ord / 4);
            &&& a == tc_swz_half_addr(base, r, c) + off % 2
            &&& tma_swizzle_addr(a, SwizzleKind::Xor128B) == base + 128 * r + 2 * c + off % 2
        }),
{
    hide(tma_swizzle_addr);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_q_tile_geom(ctx, gw / 4, ord / 4);
    lemma_epi_half(
        ctx.q_tile_addr(gw / 4, ord / 4),
        16 * (gw % 4) + p % 16,
        16 * (ord % 4) + 8 * (p / 16) + off / 2,
    );
}

proof fn lemma_epi_row_contains(rows: Seq<int>, p: int, a: int)
    requires
        0 <= p < 32,
        rows[p] <= a < rows[p] + 16,
        0 <= a < 4294967296,
        a % 2 == 0,
    ensures
        epi_wb(rows).contains(a),
        epi_wb(rows).contains(a + 1),
{
    vstd::set_lib::lemma_int_range(0, 4294967296);
    let fp = warp_mat::footprint(rows);
    assert(warp_mat::in_row(rows, p, a));
    assert(fp.contains(a));
    assert(fp.map(|x: int| x + 1).contains(a + 1));
}

proof fn lemma_epi_from_row(ctx: TcCtaCtx, gw: int, ord: int, pos: (int, int, int, int), p: int)
    requires
        ctx.wf(),
        0 <= gw < ctx.n_threads() / 32,
        0 <= ord < 4 * ctx.geo().d_halves,
        0 <= pos.0 < ctx.geo().n_wgs,
        0 <= pos.1 < ctx.geo().d_halves,
        0 <= pos.2 < 64,
        0 <= pos.3 < 64,
        warp_mat::in_row(
            epi_rows(ctx, gw, ord),
            p,
            tc_swz_half_addr(ctx.q_tile_addr(pos.0, pos.1), pos.2, pos.3),
        ),
    ensures
        gw == 4 * pos.0 + pos.2 / 16,
        ord == 4 * pos.1 + pos.3 / 16,
{
    hide(tma_swizzle_addr);
    let (w, d, r, c) = pos;
    let base = ctx.q_tile_addr(w, d);
    let a = tc_swz_half_addr(base, r, c);
    let rows = epi_rows(ctx, gw, ord);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_q_tile_geom(ctx, w, d);
    lemma_q_tile_geom(ctx, gw / 4, ord / 4);
    lemma_epi_half(base, r, c);
    lemma_epi_row_byte(ctx, gw, ord, p, a - rows[p]);
    let h = ctx.geo().d_halves as int;
    let u = gw / 4;
    let v = ord / 4;
    let off = a - rows[p];
    let r1 = 16 * (gw % 4) + p % 16;
    let c1 = 16 * (ord % 4) + 8 * (p / 16) + off / 2;
    assert(0 <= r1 < 64 && 0 <= c1 < 64);
    assert(base + 128 * r + 2 * c == ctx.q_tile_addr(u, v) + 128 * r1 + 2 * c1 + off % 2);
    assert(w * h + d == u * h + v);
    if h == 1 {
        assert(w * h == w && u * h == u) by (nonlinear_arith)
            requires
                h == 1,
        ;
    } else {
        assert(h == 2);
        assert(w * h == w * 2 && u * h == u * 2) by (nonlinear_arith)
            requires
                h == 2,
        ;
    }
    assert(w == u && d == v);
    assert(r == r1 && c == c1);
}

/// A cell belongs to exactly one warp and one store ordinal.
pub proof fn lemma_epi_footprint(ctx: TcCtaCtx, gw: int, ord: int, pos: (int, int, int, int))
    requires
        ctx.wf(),
        0 <= gw < ctx.n_threads() / 32,
        0 <= ord < 4 * ctx.geo().d_halves,
        0 <= pos.0 < ctx.geo().n_wgs,
        0 <= pos.1 < ctx.geo().d_halves,
        0 <= pos.2 < 64,
        0 <= pos.3 < 64,
    ensures
        ({
            let (w, d, r, c) = pos;
            let hit = gw == 4 * w + r / 16 && ord == 4 * d + c / 16;
            let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
            let wb = epi_wb(epi_rows(ctx, gw, ord));
            &&& wb.contains(a) == hit && wb.contains(a + 1) == hit
        }),
{
    hide(tma_swizzle_addr);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    let (w, d, r, c) = pos;
    let base = ctx.q_tile_addr(w, d);
    let a = tc_swz_half_addr(base, r, c);
    let rows = epi_rows(ctx, gw, ord);
    let fp = warp_mat::footprint(rows);
    lemma_q_tile_geom(ctx, w, d);
    lemma_epi_half(base, r, c);
    assert(0 <= a < 4294967296);
    if gw == 4 * w + r / 16 && ord == 4 * d + c / 16 {
        assert(w == gw / 4 && d == ord / 4 && r / 16 == gw % 4 && c / 16 == ord % 4);
        let p = r % 16 + 16 * ((c % 16) / 8);
        lemma_epi_row_byte(ctx, gw, ord, p, 2 * (c % 8));
        assert(a == rows[p] + 2 * (c % 8));
        lemma_epi_row_contains(rows, p, a);
    } else {
        if fp.contains(a) {
            let p = choose|p: int| #[trigger] warp_mat::in_row(rows, p, a);
            lemma_epi_from_row(ctx, gw, ord, pos, p);
        }
        assert(!fp.contains(a - 1) && !fp.contains(a + 1)) by {
            if fp.contains(a - 1) {
                let p = choose|p: int| #[trigger] warp_mat::in_row(rows, p, a - 1);
            }
            if fp.contains(a + 1) {
                let p = choose|p: int| #[trigger] warp_mat::in_row(rows, p, a + 1);
            }
        }
    }
}

pub proof fn lemma_epi_arena(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        ({
            let r = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
            &&& r.base as int == ctx.arena_base() && r.bytes >= ctx.geo().arena_bytes && r.base
                + r.bytes <= 4294967296
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(async_service_configured);
    reveal(placement::general_shared);
    let ds = ctx.l.shared_regions@;
    let rid = ctx.geo().arena_region;
    let i = choose|i: int| #[trigger]
        placement::names(ds, rid, i) && placement::region_bytes(&ctx.l, ds[i])
            >= ctx.geo().arena_bytes as nat && ds[i].align_bytes >= 1024 && ds[i].align_bytes % 1024
            == 0;
    lemma_unique_region_idx(&ctx.l, rid, i);
    let _ = ctx.place().offsets[i];
}

} // verus!
