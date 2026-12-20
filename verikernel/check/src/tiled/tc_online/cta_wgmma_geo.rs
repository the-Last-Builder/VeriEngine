//! Hopper SMEM arena disjointness, alignment, and
//! exact `sum_cuts == Cut::point(row_dot)` correspondence.
use super::cta_ctx::*;
use super::cta_inv::*;
pub use super::cta_wgmma_dot::*;
pub use super::cta_wgmma_regs::*;
use super::cta_wgmma_seq::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Full Hopper SMEM arena layout: 1024B alignment and strict disjointness across
/// `Q`, every KV ring slot `(K[si], V[si])`, and `V_T`, all strictly inside `arena_region`.
pub proof fn lemma_hopper_arena_disjoint(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        ({
            let geo = ctx.geo();
            let ab = ctx.arena_base();
            let vt = ctx.vt_base();
            let vt_bytes = (geo.feat_dim as int) * 128;
            &&& 0 <= ab && ab % 1024 == 0 && ab + (geo.arena_bytes as int) <= 4294967296
            &&& ab + (geo.q_bytes as int) <= ab + (geo.kv_ring_off as int)
            &&& ab + (geo.kv_ring_off as int) + (geo.stages as int) * (geo.slot_stride as int) <= vt
            &&& vt % 1024 == 0 && vt + vt_bytes <= ab + (geo.arena_bytes as int)
            &&& (forall|w: int, dh: int|
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> {
                    let qa = #[trigger] ctx.q_tile_addr(w, dh);
                    qa % 1024 == 0 && ab <= qa && qa + 8192 <= ab + (geo.q_bytes as int)
                })
            &&& (forall|si: nat, dh: int|
                si < geo.stages && 0 <= dh < geo.d_halves as int ==> {
                    let ka = #[trigger] ctx.k_slot_addr(si, dh);
                    let va = ctx.v_slot_addr(si, dh);
                    &&& ka % 1024 == 0 && va % 1024 == 0
                    &&& ab + (geo.kv_ring_off as int) <= ctx.k_slot_addr(si, 0)
                    &&& ctx.k_slot_addr(si, 0) <= ka && ka + 8192 <= ctx.v_slot_addr(si, 0)
                    &&& ctx.v_slot_addr(si, 0) <= va
                    &&& va + 8192 <= ctx.k_slot_addr(si, 0) + (2 * geo.kv_tile_bytes) as int
                    &&& ctx.k_slot_addr(si, 0) + (geo.slot_stride as int) <= vt
                })
            &&& (forall|s1: nat, s2: nat|
                s1 < geo.stages && s2 < geo.stages && s1 != s2 ==> ctx.k_slot_addr(s1, 0) + (
                geo.slot_stride as int) <= ctx.k_slot_addr(s2, 0) || ctx.k_slot_addr(s2, 0) + (
                geo.slot_stride as int) <= ctx.k_slot_addr(s1, 0))
        }),
{
    lemma_cta_regions_valid(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    let geo = ctx.geo();
    let ab = ctx.arena_base();
    assert(geo.q_bytes == geo.n_wgs * geo.q_wg_bytes && geo.q_wg_bytes == geo.d_halves * 8192);
    assert(geo.kv_half_bytes == 8192 && geo.kv_tile_bytes == geo.d_halves * 8192);
    assert(2 * geo.kv_tile_bytes <= geo.slot_stride && geo.slot_stride % 1024 == 0);
    assert(geo.q_bytes <= geo.kv_ring_off && geo.kv_ring_off % 1024 == 0);
    assert(geo.kv_ring_off + geo.stages * geo.slot_stride <= geo.vt_off && geo.vt_off % 1024 == 0);
    assert(geo.vt_off + geo.feat_dim * 128 <= geo.arena_bytes);
    assert(ctx.vt_base() % 1024 == 0) by {
        lemma_fundamental_div_mod(ab, 1024);
        lemma_fundamental_div_mod(geo.vt_off as int, 1024);
        lemma_mod_multiples_basic(ab / 1024 + (geo.vt_off as int) / 1024, 1024);
    }
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies {
        let qa = #[trigger] ctx.q_tile_addr(w, dh);
        qa % 1024 == 0 && ab <= qa && qa + 8192 <= ab + (geo.q_bytes as int)
    } by {
        lemma_fundamental_div_mod(ab, 1024);
        let qa = ctx.q_tile_addr(w, dh);
        assert(geo.q_wg_bytes == 8192 || geo.q_wg_bytes == 16384);
        assert(ab <= qa && qa + 8192 <= ab + (geo.q_bytes as int)) by (nonlinear_arith)
            requires
                0 <= w < geo.n_wgs as int,
                0 <= dh < geo.d_halves as int,
                geo.q_wg_bytes == geo.d_halves * 8192,
                geo.q_bytes == geo.n_wgs * geo.q_wg_bytes,
                qa == ab + w * (geo.q_wg_bytes as int) + dh * 8192,
        ;
        let qq = ab / 1024 + w * ((geo.q_wg_bytes as int) / 1024) + dh * 8;
        assert(qa == qq * 1024) by (nonlinear_arith)
            requires
                ab == (ab / 1024) * 1024,
                geo.q_wg_bytes == 8192 || geo.q_wg_bytes == 16384,
                qa == ab + w * (geo.q_wg_bytes as int) + dh * 8192,
                qq == ab / 1024 + w * ((geo.q_wg_bytes as int) / 1024) + dh * 8,
        ;
        lemma_mod_multiples_basic(qq, 1024);
    }
    assert forall|si: nat, dh: int| si < geo.stages && 0 <= dh < geo.d_halves as int implies {
        let ka = #[trigger] ctx.k_slot_addr(si, dh);
        let va = ctx.v_slot_addr(si, dh);
        &&& ka % 1024 == 0 && va % 1024 == 0
        &&& ab + (geo.kv_ring_off as int) <= ctx.k_slot_addr(si, 0)
        &&& ctx.k_slot_addr(si, 0) <= ka && ka + 8192 <= ctx.v_slot_addr(si, 0)
        &&& ctx.v_slot_addr(si, 0) <= va
        &&& va + 8192 <= ctx.k_slot_addr(si, 0) + (2 * geo.kv_tile_bytes) as int
        &&& ctx.k_slot_addr(si, 0) + (geo.slot_stride as int) <= ctx.vt_base()
    } by {
        let ka = ctx.k_slot_addr(si, dh);
        let va = ctx.v_slot_addr(si, dh);
        lemma_fundamental_div_mod(ab, 1024);
        lemma_fundamental_div_mod(geo.kv_ring_off as int, 1024);
        lemma_fundamental_div_mod(geo.slot_stride as int, 1024);
        assert(geo.kv_tile_bytes == 8192 || geo.kv_tile_bytes == 16384);
        let qk = ab / 1024 + (geo.kv_ring_off as int) / 1024 + (si as int) * ((
        geo.slot_stride as int) / 1024) + dh * 8;
        let qv = qk + (geo.kv_tile_bytes as int) / 1024;
        assert(ka == qk * 1024 && va == qv * 1024) by (nonlinear_arith)
            requires
                ab == (ab / 1024) * 1024,
                geo.kv_ring_off as int == ((geo.kv_ring_off as int) / 1024) * 1024,
                geo.slot_stride as int == ((geo.slot_stride as int) / 1024) * 1024,
                geo.kv_tile_bytes == 8192 || geo.kv_tile_bytes == 16384,
                geo.kv_half_bytes == 8192,
                ka == ab + (geo.kv_ring_off as int) + (si as int) * (geo.slot_stride as int) + dh
                    * 8192,
                va == ka + (geo.kv_tile_bytes as int),
                qk == ab / 1024 + (geo.kv_ring_off as int) / 1024 + (si as int) * ((
                geo.slot_stride as int) / 1024) + dh * 8,
                qv == qk + (geo.kv_tile_bytes as int) / 1024,
        ;
        lemma_mod_multiples_basic(qk, 1024);
        lemma_mod_multiples_basic(qv, 1024);
        assert(0 <= (si as int) * (geo.slot_stride as int) && (si as int) * (geo.slot_stride as int)
            + (geo.slot_stride as int) <= (geo.stages as int) * (geo.slot_stride as int))
            by (nonlinear_arith)
            requires
                0 <= si < geo.stages,
                geo.slot_stride >= 0,
        ;
    }
    assert forall|s1: nat, s2: nat|
        s1 < geo.stages && s2 < geo.stages && s1 != s2 implies ctx.k_slot_addr(s1, 0) + (
    geo.slot_stride as int) <= ctx.k_slot_addr(s2, 0) || ctx.k_slot_addr(s2, 0) + (
    geo.slot_stride as int) <= ctx.k_slot_addr(s1, 0) by {
        assert((s1 < s2 ==> (s1 as int) * (geo.slot_stride as int) + (geo.slot_stride as int) <= (
        s2 as int) * (geo.slot_stride as int)) && (s2 < s1 ==> (s2 as int) * (
        geo.slot_stride as int) + (geo.slot_stride as int) <= (s1 as int) * (
        geo.slot_stride as int))) by (nonlinear_arith)
            requires
                s1 != s2,
                geo.slot_stride >= 0,
        ;
    }
}

proof fn lemma_two_regions_disjoint(
    l: &CoreLaunch,
    pl: placement::Placement,
    r1: (u32, nat, u32),
    r2: (u32, nat, u32),
)
    requires
        placement::general_admissible(l, pl),
        r1.0 != r2.0 && r1.1 > 0 && r2.1 > 0,
        region_ok(l, r1.0, r1.1, r1.2),
        region_ok(l, r2.0, r2.1, r2.2),
    ensures
        placement::general_binding(l, pl, r1.0) is Some,
        placement::general_binding(l, pl, r2.0) is Some,
        ({
            let b1 = placement::general_binding(l, pl, r1.0)->Some_0;
            let b2 = placement::general_binding(l, pl, r2.0)->Some_0;
            b1.bytes >= r1.1 && b2.bytes >= r2.1 && (b1.base + b1.bytes <= b2.base || b2.base
                + b2.bytes <= b1.base)
        }),
{
    reveal(placement::general_shared);
    let ds = l.shared_regions@;
    let i1 = choose|i: int| #[trigger]
        placement::names(ds, r1.0, i) && placement::region_bytes(l, ds[i]) >= r1.1
            && ds[i].align_bytes >= r1.2 && ds[i].align_bytes % r1.2 == 0;
    let i2 = choose|i: int| #[trigger]
        placement::names(ds, r2.0, i) && placement::region_bytes(l, ds[i]) >= r2.1
            && ds[i].align_bytes >= r2.2 && ds[i].align_bytes % r2.2 == 0;
    assert(i1 != i2);
    assert((choose|i: int| placement::names(ds, r1.0, i)) == i1) by {
        let j = choose|i: int| placement::names(ds, r1.0, i);
        if j < i1 {
            assert(ds[j].region_id != ds[i1].region_id);
        }
        if i1 < j {
            assert(ds[i1].region_id != ds[j].region_id);
        }
    }
    assert((choose|i: int| placement::names(ds, r2.0, i)) == i2) by {
        let j = choose|i: int| placement::names(ds, r2.0, i);
        if j < i2 {
            assert(ds[j].region_id != ds[i2].region_id);
        }
        if i2 < j {
            assert(ds[i2].region_id != ds[j].region_id);
        }
    }
    let b1 = placement::general_binding(l, pl, r1.0)->Some_0;
    let b2 = placement::general_binding(l, pl, r2.0)->Some_0;
    touch((pl.offsets[i1], pl.offsets[i2]));
    assert(b1.base == pl.origin + pl.offsets[i1] && b1.bytes == placement::region_bytes(l, ds[i1]));
    assert(b2.base == pl.origin + pl.offsets[i2] && b2.bytes == placement::region_bytes(l, ds[i2]));
    if i1 < i2 {
        assert(pl.offsets[i1] + b1.bytes <= pl.offsets[i2] || pl.offsets[i2] + b2.bytes
            <= pl.offsets[i1]);
    } else {
        assert(pl.offsets[i2] + b2.bytes <= pl.offsets[i1] || pl.offsets[i1] + b1.bytes
            <= pl.offsets[i2]);
    }
}

/// Every full barrier lies outside the complete array of empty barriers.
pub proof fn lemma_hopper_empty_separate(ctx: TcCtaCtx, cs: nat)
    requires
        ctx.wf(),
        cs < ctx.geo().stages,
    ensures
        ctx.q_bar_addr() != ctx.empty_bar_addr(cs),
        forall|si: nat|
            si < ctx.geo().stages ==> #[trigger] ctx.full_bar_addr(si) != ctx.empty_bar_addr(cs)
                && (si != cs ==> ctx.empty_bar_addr(si) != ctx.empty_bar_addr(cs)),
{
    let g = ctx.geo();
    lemma_cta_regions_valid(ctx);
    super::cta_wgmma_seq::touch(ctx.full_bar_addr(cs));
    assert(placement::general_admissible(&ctx.l, ctx.place()) && g.stages >= 2 && g.full_region
        != g.empty_region && region_ok(&ctx.l, g.full_region, (g.stages as nat) * 8, 8)
        && region_ok(&ctx.l, g.empty_region, (g.stages as nat) * 8, 8)) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(async_service_configured);
    }
    lemma_two_regions_disjoint(
        &ctx.l,
        ctx.place(),
        (g.full_region, (g.stages as nat) * 8, 8),
        (g.empty_region, (g.stages as nat) * 8, 8),
    );
}

/// All barrier spans (`q_bar`, `full_bar(si)`, `empty_bar(si)`) are disjoint from the SMEM arena.
pub proof fn lemma_hopper_bars_disjoint_arena(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let ab = ctx.arena_base();
            let ae = ab + (ctx.geo().arena_bytes as int);
            &&& (ctx.q_bar_addr() + 8 <= ab || ae <= ctx.q_bar_addr())
            &&& (forall|si: nat|
                si < ctx.geo().stages ==> {
                    let fm = #[trigger] ctx.full_bar_addr(si);
                    let em = ctx.empty_bar_addr(si);
                    (fm + 8 <= ab || ae <= fm) && (em + 8 <= ab || ae <= em)
                })
        }),
{
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    assert(g.arena_bytes >= 8192) by (nonlinear_arith)
        requires
            g.n_wgs == 1 || g.n_wgs == 2,
            g.feat_dim == 64 || g.feat_dim == 128,
            g.q_wg_bytes == 64 * g.feat_dim * 2,
            g.q_bytes == g.n_wgs * g.q_wg_bytes,
            g.q_bytes <= g.arena_bytes,
    ;
    assert(placement::general_admissible(&ctx.l, ctx.place()) && g.stages >= 2 && g.q_bar_region
        != g.arena_region && g.full_region != g.arena_region && g.empty_region != g.arena_region
        && region_ok(&ctx.l, g.q_bar_region, 8, 8) && region_ok(
        &ctx.l,
        g.full_region,
        (g.stages as nat) * 8,
        8,
    ) && region_ok(&ctx.l, g.empty_region, (g.stages as nat) * 8, 8) && region_ok(
        &ctx.l,
        g.arena_region,
        g.arena_bytes as nat,
        1024,
    )) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(async_service_configured);
    }
    lemma_two_regions_disjoint(
        &ctx.l,
        ctx.place(),
        (g.q_bar_region, 8, 8),
        (g.arena_region, g.arena_bytes as nat, 1024),
    );
    lemma_two_regions_disjoint(
        &ctx.l,
        ctx.place(),
        (g.full_region, (g.stages as nat) * 8, 8),
        (g.arena_region, g.arena_bytes as nat, 1024),
    );
    lemma_two_regions_disjoint(
        &ctx.l,
        ctx.place(),
        (g.empty_region, (g.stages as nat) * 8, 8),
        (g.arena_region, g.arena_bytes as nat, 1024),
    );
}

/// Every swizzled `V_T` halfword `(d, j)` lies 2B-aligned inside `vt_base + [0 .. feat_dim*128)`.
pub proof fn lemma_vt_cell_in_span(ctx: TcCtaCtx, d: int, j: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64,
    ensures
        ctx.vt_base() <= tc_swz_half_addr(ctx.vt_base(), d, j),
        tc_swz_half_addr(ctx.vt_base(), d, j) + 2 <= ctx.vt_base() + (ctx.geo().feat_dim as int)
            * 128,
        tc_swz_half_addr(ctx.vt_base(), d, j) % 2 == 0,
{
    lemma_cta_regions_valid(ctx);
    lemma_hopper_arena_disjoint(ctx);
    crate::tiled::pipeline_ring::lemma_tma_tile_swizzle_match(
        SwizzleKind::Xor128B,
        ctx.vt_base(),
        d,
        2 * j,
        ctx.geo().feat_dim as int,
        128,
    );
    super::v_transpose_addr::lemma_swizzle_intra16(
        SwizzleKind::Xor128B,
        ctx.vt_base() + 128 * d + 16 * (j / 8),
        2 * (j % 8),
    );
}

/// Lightweight Hopper scalar context facts (zero `members()[t]` / `pow2` / `smem_span_bound` quantifiers).
pub proof fn lemma_hopper_ctx_basics(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        ctx.members().len() == ctx.n_threads(),
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
        ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2,
        ctx.n_threads() == 128 * ctx.geo().n_wgs,
        ctx.geo().feat_dim == 64 * ctx.geo().d_halves,
        ctx.geo().br == 64 * ctx.geo().n_wgs,
        ctx.geo().q_wg_bytes == 64 * ctx.geo().feat_dim * 2,
        ctx.geo().kv_tile_bytes == ctx.geo().d_halves * 8192,
        2 <= ctx.geo().stages <= 8 && ctx.geo().bc == 64 && ctx.geo().kv_half_bytes == 8192,
        ctx.geo().seq_len == ctx.sp().seq_len && ctx.geo().feat_dim == ctx.sp().feat_dim,
        0 <= ctx.q_cta_row0() && ctx.q_cta_row0() + 64 * (ctx.geo().n_wgs as int)
            <= ctx.geo().seq_len as int,
        1 <= ctx.num_iters() && (ctx.num_iters() as int) * 64 <= ctx.geo().seq_len as int,
{
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
}

/// Arena `general_binding` size/alignment fact needed by `lemma_general_wgmma_row_swizzled`.
pub proof fn lemma_hopper_arena_binding(ctx: TcCtaCtx)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        ({
            let r = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
            r.base as int == ctx.arena_base() && r.bytes >= ctx.geo().arena_bytes as nat && r.base
                % 128 == 0
        }),
{
    lemma_cta_regions_valid(ctx);
    let g = ctx.geo();
    assert(g.arena_bytes >= 8192) by (nonlinear_arith)
        requires
            g.n_wgs == 1 || g.n_wgs == 2,
            g.feat_dim == 64 || g.feat_dim == 128,
            g.q_wg_bytes == 64 * g.feat_dim * 2,
            g.q_bytes == g.n_wgs * g.q_wg_bytes,
            g.q_bytes <= g.arena_bytes,
    ;
    assert(placement::general_admissible(&ctx.l, ctx.place()) && g.q_bar_region != g.arena_region
        && region_ok(&ctx.l, g.q_bar_region, 8, 8) && region_ok(
        &ctx.l,
        g.arena_region,
        g.arena_bytes as nat,
        1024,
    )) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(async_service_configured);
    }
    lemma_two_regions_disjoint(
        &ctx.l,
        ctx.place(),
        (g.q_bar_region, 8, 8),
        (g.arena_region, g.arena_bytes as nat, 1024),
    );
    let r = placement::general_binding(&ctx.l, ctx.place(), g.arena_region)->Some_0;
    lemma_fundamental_div_mod(r.base as int, 1024);
    assert(r.base as int == (((r.base as int) / 1024) * 8) * 128) by (nonlinear_arith)
        requires
            r.base as int == ((r.base as int) / 1024) * 1024,
    ;
    lemma_mod_multiples_basic(((r.base as int) / 1024) * 8, 128);
}

} // verus!
