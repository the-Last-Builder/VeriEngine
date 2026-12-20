//! CTA coordinate bounds and shared-memory region disjointness.
use super::cta_ctx::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::bits::*;
use vstd::prelude::*;

verus! {

/// Core CTA coordinate bounds and grouped-head right-shift identity (`head >> g_shift == head / per_group`).
pub proof fn lemma_cta_ctx_coords(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        0 <= ctx.cta_q_tile() < ctx.q_blocks(),
        0 <= ctx.cta_head() < ctx.geo().heads as int,
        0 <= ctx.cta_batch() < ctx.geo().batch as int,
        0 <= ctx.kv_head() < ctx.geo().kv_heads as int,
        ((ctx.cta_head() as u32) >> ctx.geo().g_shift) as int == ctx.kv_head(),
        0 <= ctx.q_cta_row0() < ctx.kv_limit() <= ctx.geo().seq_len as int,
        ctx.kv_limit() == ctx.q_cta_row0() + ctx.geo().br as int,
        ctx.kv_limit() % (ctx.geo().bc as int) == 0,
        1 <= ctx.num_iters() <= ctx.geo().max_kv_iters(),
        ctx.members().len() == ctx.n_threads(),
        forall|t: int|
            #![trigger ctx.members()[t]]
            0 <= t < ctx.n_threads() ==> {
                let m = ctx.members()[t];
                let tc = m.coords;
                &&& m.params_u64 == ctx.base.params_u64
                &&& tc.tid_x as int == t && tc.tid_y == 0 && tc.tid_z == 0
                &&& tc.lane_id as int == t % 32
                &&& tc.cta_x as int == ctx.cta_x()
                &&& tc.cta_y as int == ctx.cta_y()
                &&& tc.cta_z as int == ctx.cta_z()
            },
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    reveal(grid_geometry);
    let g = ctx.geo();
    let qb = ctx.q_blocks();
    let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
    let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
    let gz = grid_extent_at(&ctx.l, &ctx.inp, 2) as int;
    assert(gx == (if g.swap_grid_xy {
        g.heads as int
    } else {
        qb
    }));
    assert(gy == (if g.swap_grid_xy {
        qb
    } else {
        g.heads as int
    }));
    assert(gz == g.batch as int);
    assert(ctx.l.block[0] == g.num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(((g.num_threads as nat) * 1nat) * 1nat == g.num_threads as nat) by (nonlinear_arith);
    assert(block_threads(&ctx.l) == ctx.n_threads());
    assert(grid_ctas(&ctx.l, &ctx.inp) == (gx * gy * gz) as nat);
    assert(grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads());
    let b = ctx.n_threads() as int;
    assert(0 <= ctx.c * b && ctx.c * b + b <= grid_threads(&ctx.l, &ctx.inp) as int)
        by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp) as int,
            b == ctx.n_threads() as int,
            b >= 128,
            grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * ctx.n_threads(),
    ;
    assert(gx > 0 && gy > 0 && gz > 0 && gx <= 2_147_483_647 && gy <= 65_535 && gz <= 65_535);
    assert(0 <= ctx.cta_z() || true);
    let cz = ctx.c / (gx * gy);
    assert(0 <= cz < gz) by (nonlinear_arith)
        requires
            gx >= 1 && gy >= 1 && gz >= 1,
            0 <= ctx.c < gx * gy * gz,
            cz == ctx.c / (gx * gy),
    ;
    let gt0 = ctx.c * b;
    assert(0 <= gt0 < grid_threads(&ctx.l, &ctx.inp) as int);
    lemma_fundamental_div_mod_converse(gt0, b, ctx.c, 0);
    assert((gt0 as nat) / (b as nat) == ctx.c as nat && (gt0 as nat) % (b as nat) == 0);
    assert(ctx.members()[0] == ctx.grid_ctxs()[gt0]);
    assert(ctx.members()[0].coords == thread_coords(&ctx.l, &ctx.inp, gt0 as nat));
    assert(ctx.cta_x() == ctx.c % gx && ctx.cta_y() == (ctx.c / gx) % gy && ctx.cta_z() == cz);
    assert forall|t: int| #![trigger ctx.members()[t]] 0 <= t < ctx.n_threads() implies {
        let m = ctx.members()[t];
        let tc = m.coords;
        &&& m.params_u64 == ctx.base.params_u64
        &&& tc.tid_x as int == t && tc.tid_y == 0 && tc.tid_z == 0
        &&& tc.lane_id as int == t % 32
        &&& tc.cta_x as int == ctx.cta_x()
        &&& tc.cta_y as int == ctx.cta_y()
        &&& tc.cta_z as int == ctx.cta_z()
    } by {
        let gt = ctx.c * b + t;
        lemma_fundamental_div_mod_converse(gt, b, ctx.c, t);
        lemma_small_mod(t as nat, b as nat);
        lemma_basic_div(t, b);
        assert((gt as nat) / (b as nat) == ctx.c as nat && (gt as nat) % (b as nat) == t as nat);
        assert((t as nat) % (b as nat) == t as nat && (t as nat) / (b as nat) == 0 && (b as nat)
            * 1nat == b as nat);
        assert(ctx.members()[t] == ctx.grid_ctxs()[gt]);
        assert(ctx.members()[t].coords == thread_coords(&ctx.l, &ctx.inp, gt as nat));
    }
    let h = ctx.cta_head() as u32;
    let sh = g.g_shift;
    lemma_pow2_pos(sh as nat);
    lemma_pow2_strictly_increases(sh as nat, 31);
    lemma2_to64();
    assert(pow2(31) == 2147483648nat && (1u32 as nat) * pow2(sh as nat) <= u32::MAX as nat);
    lemma_u32_shl_is_mul(1u32, sh);
    assert((1u32 << sh) as int == pow2(sh as nat));
    assert((h >> sh) as int == (h as int) / (pow2(sh as nat) as int)) by {
        lemma_u32_shr_is_div(h, sh);
    }
    assert(ctx.kv_head() == (h as int) / (g.per_group as int));
    assert(g.heads as int == (g.kv_heads as int) * (g.per_group as int));
    assert(0 <= ctx.kv_head() < g.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= ctx.cta_head() < g.heads as int,
            g.per_group > 0,
            g.heads as int == (g.kv_heads as int) * (g.per_group as int),
            ctx.kv_head() == ctx.cta_head() / (g.per_group as int),
    ;
    lemma_fundamental_div_mod(g.seq_len as int, g.br as int);
    assert((g.seq_len as int) % (g.br as int) == 0);
    assert(ctx.q_blocks() * (g.br as int) == g.seq_len as int) by (nonlinear_arith)
        requires
            g.seq_len as int == (g.br as int) * ctx.q_blocks() + (g.seq_len as int) % (g.br as int),
            (g.seq_len as int) % (g.br as int) == 0,
    ;
    assert(qb * (g.br as int) == g.seq_len as int);
    assert((g.br == 64 && g.bc == 64) || (g.br == 128 && g.bc == 64) || (g.br == 64 && g.bc == 32));
    let fac = (g.br / g.bc) as int;
    assert(fac * (g.bc as int) == g.br as int && (fac == 1 || fac == 2));
    assert(ctx.kv_limit() == ((ctx.cta_q_tile() + 1) * fac) * (g.bc as int)) by (nonlinear_arith)
        requires
            ctx.q_cta_row0() == ctx.cta_q_tile() * (g.br as int),
            ctx.kv_limit() == ctx.q_cta_row0() + (g.br as int),
            fac * (g.bc as int) == g.br as int,
    ;
    lemma_fundamental_div_mod_converse(
        ctx.kv_limit(),
        g.bc as int,
        (ctx.cta_q_tile() + 1) * fac,
        0,
    );
    assert(g.seq_len as int == (qb * fac) * (g.bc as int)) by (nonlinear_arith)
        requires
            qb * (g.br as int) == g.seq_len as int,
            fac * (g.bc as int) == g.br as int,
    ;
    lemma_fundamental_div_mod_converse(g.seq_len as int, g.bc as int, qb * fac, 0);
    assert(1 <= ctx.num_iters() <= g.max_kv_iters()) by (nonlinear_arith)
        requires
            0 <= ctx.cta_q_tile() < qb,
            fac == 1 || fac == 2,
            ctx.num_iters() as int == (ctx.cta_q_tile() + 1) * fac,
            g.max_kv_iters() as int == qb * fac,
    ;
}

/// All declared SMEM regions (`q_bar`, `full`, `empty`, `arena`) have valid
/// pairwise-disjoint `general_binding` placements with required alignments.
pub proof fn lemma_cta_regions_valid(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().q_bar_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().full_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().empty_region) is Some,
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        ctx.q_bar_addr() % 8 == 0 && ctx.full_bar_addr(0) % 8 == 0 && ctx.empty_bar_addr(0) % 8
            == 0,
        ctx.arena_base() % 1024 == 0 && ctx.arena_base() % 16 == 0,
        forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger ctx.empty_bar_addr(si)]
            si < ctx.geo().stages ==> {
                let f = ctx.full_bar_addr(si);
                let e = ctx.empty_bar_addr(si);
                &&& f != ctx.q_bar_addr() && e != ctx.q_bar_addr() && f != e
                &&& smem_span_bound(&ctx.l, ctx.place(), f, 8)
                &&& smem_span_bound(&ctx.l, ctx.place(), e, 8)
            },
        smem_span_bound(&ctx.l, ctx.place(), ctx.q_bar_addr(), 8),
        smem_span_bound(&ctx.l, ctx.place(), ctx.arena_base(), ctx.geo().arena_bytes as nat),
        ctx.arena_base() + (ctx.geo().arena_bytes as int) <= 4294967296,
        ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2,
        ctx.geo().num_threads == 128 * ctx.geo().n_wgs,
        ctx.geo().br == 64 * ctx.geo().n_wgs && ctx.geo().seq_len <= 4096,
        ctx.geo().q_wg_bytes == 64 * ctx.geo().feat_dim * 2 && (ctx.geo().feat_dim == 64
            || ctx.geo().feat_dim == 128),
        ctx.geo().q_bytes == ctx.geo().n_wgs * ctx.geo().q_wg_bytes && ctx.geo().q_bytes
            <= ctx.geo().arena_bytes,
        ctx.geo().g_shift < 31 && (ctx.geo().per_group as int) == pow2(ctx.geo().g_shift as nat),
        ctx.q_blocks() * (ctx.geo().br as int) == ctx.geo().seq_len as int,
        forall|t: int|
            #![trigger ctx.members()[t]]
            0 <= t < ctx.n_threads() ==> {
                let pm = ctx.members()[t].params_u64;
                pm.dom().contains(ctx.geo().q_param_id) && pm.dom().contains(ctx.geo().k_param_id)
                    && pm.dom().contains(ctx.geo().v_param_id) && pm.dom().contains(
                    ctx.geo().o_param_id,
                )
            },
{
    lemma_cta_ctx_coords(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    let g = ctx.geo();
    let pl = ctx.place();
    assert(g.per_group as int == pow2(g.g_shift as nat)) by {
        lemma_pow2_strictly_increases(g.g_shift as nat, 31);
        lemma2_to64();
        lemma_u32_shl_is_mul(1u32, g.g_shift);
    }
    lemma_fundamental_div_mod(g.seq_len as int, g.br as int);
    assert((g.seq_len as int) % (g.br as int) == 0);
    assert(ctx.q_blocks() * (g.br as int) == g.seq_len as int) by (nonlinear_arith)
        requires
            g.seq_len as int == (g.br as int) * ctx.q_blocks() + (g.seq_len as int) % (g.br as int),
            (g.seq_len as int) % (g.br as int) == 0,
    ;
    assert(ctx.base.params_u64.dom().contains(g.q_param_id) && ctx.base.params_u64.dom().contains(
        g.k_param_id,
    ) && ctx.base.params_u64.dom().contains(g.v_param_id) && ctx.base.params_u64.dom().contains(
        g.o_param_id,
    )) by {
        reveal(binding);
        reveal(parameters_valid);
        let _ = (
            ctx.l.params@[g.q_param_id as int],
            ctx.l.params@[g.k_param_id as int],
            ctx.l.params@[g.v_param_id as int],
            ctx.l.params@[g.o_param_id as int],
        );
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pm = (#[trigger] ctx.members()[t]).params_u64;
        pm.dom().contains(g.q_param_id) && pm.dom().contains(g.k_param_id) && pm.dom().contains(
            g.v_param_id,
        ) && pm.dom().contains(g.o_param_id)
    } by {
        assert(ctx.members()[t].params_u64 == ctx.base.params_u64);
    }
    assert(placement::general_admissible(&ctx.l, pl)) by {
        reveal(async_service_configured);
    }
    reveal(placement::general_shared);
    let ds = ctx.l.shared_regions@;
    let iq = choose|i: int| #[trigger]
        placement::names(ds, g.q_bar_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= 8
            && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let ifu = choose|i: int| #[trigger]
        placement::names(ds, g.full_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iem = choose|i: int| #[trigger]
        placement::names(ds, g.empty_region, i) && placement::region_bytes(&ctx.l, ds[i]) >= (
        g.stages as nat) * 8 && ds[i].align_bytes >= 8 && ds[i].align_bytes % 8 == 0;
    let iar = choose|i: int| #[trigger]
        placement::names(ds, g.arena_region, i) && placement::region_bytes(&ctx.l, ds[i])
            >= g.arena_bytes as nat && ds[i].align_bytes >= 1024 && ds[i].align_bytes % 1024 == 0;
    assert(iq != ifu && iq != iem && iq != iar && ifu != iem && ifu != iar && iem != iar);
    lemma_unique_region_idx(&ctx.l, g.q_bar_region, iq);
    lemma_unique_region_idx(&ctx.l, g.full_region, ifu);
    lemma_unique_region_idx(&ctx.l, g.empty_region, iem);
    lemma_unique_region_idx(&ctx.l, g.arena_region, iar);
    let rq = placement::general_binding(&ctx.l, pl, g.q_bar_region)->Some_0;
    let rfu = placement::general_binding(&ctx.l, pl, g.full_region)->Some_0;
    let rem = placement::general_binding(&ctx.l, pl, g.empty_region)->Some_0;
    let rar = placement::general_binding(&ctx.l, pl, g.arena_region)->Some_0;
    let _ = (pl.offsets[iq], pl.offsets[ifu], pl.offsets[iem], pl.offsets[iar]);
    assert(rq.base + rq.bytes <= rfu.base || rfu.base + rfu.bytes <= rq.base);
    assert(rq.base + rq.bytes <= rem.base || rem.base + rem.bytes <= rq.base);
    assert(rfu.base + rfu.bytes <= rem.base || rem.base + rem.bytes <= rfu.base);
    assert(rq.base % 8 == 0 && rfu.base % 8 == 0 && rem.base % 8 == 0 && rar.base % 1024 == 0
        && rar.base % 16 == 0) by {
        assert(g.q_wg_bytes == 8192 || g.q_wg_bytes == 16384);
        assert((g.q_bytes as int) == (if g.n_wgs == 1 {
            g.q_wg_bytes as int
        } else {
            2 * (g.q_wg_bytes as int)
        })) by (nonlinear_arith)
            requires
                g.q_bytes == g.n_wgs * g.q_wg_bytes,
                g.n_wgs == 1 || g.n_wgs == 2,
        ;
        assert(g.arena_bytes >= 8192);
        assert(ds[iar].align_bytes == 1024);
        assert(rar.base as int == (pl.origin as int) + (pl.offsets[iar] as int));
        assert((rar.base as int) % 1024 == 0);
        lemma_fundamental_div_mod(rar.base as int, 1024);
        assert((rar.base as int) == (((rar.base as int) / 1024) * 64) * 16) by (nonlinear_arith)
            requires
                rar.base as int == ((rar.base as int) / 1024) * 1024,
        ;
        lemma_mod_multiples_vanish(((rar.base as int) / 1024) * 64, 0, 16);
        let aq = ds[iq].align_bytes as int;
        let af = ds[ifu].align_bytes as int;
        let ae = ds[iem].align_bytes as int;
        assert(rq.base as int == (pl.origin as int) + (pl.offsets[iq] as int));
        assert(rfu.base as int == (pl.origin as int) + (pl.offsets[ifu] as int));
        assert(rem.base as int == (pl.origin as int) + (pl.offsets[iem] as int));
        lemma_fundamental_div_mod(rq.base as int, aq);
        lemma_fundamental_div_mod(aq, 8);
        lemma_fundamental_div_mod(rfu.base as int, af);
        lemma_fundamental_div_mod(af, 8);
        lemma_fundamental_div_mod(rem.base as int, ae);
        lemma_fundamental_div_mod(ae, 8);
        assert((rq.base as int) == (((rq.base as int) / aq) * (aq / 8)) * 8) by (nonlinear_arith)
            requires
                rq.base as int == ((rq.base as int) / aq) * aq,
                aq == (aq / 8) * 8,
        ;
        assert((rfu.base as int) == (((rfu.base as int) / af) * (af / 8)) * 8) by (nonlinear_arith)
            requires
                rfu.base as int == ((rfu.base as int) / af) * af,
                af == (af / 8) * 8,
        ;
        assert((rem.base as int) == (((rem.base as int) / ae) * (ae / 8)) * 8) by (nonlinear_arith)
            requires
                rem.base as int == ((rem.base as int) / ae) * ae,
                ae == (ae / 8) * 8,
        ;
        lemma_mod_multiples_vanish(((rq.base as int) / aq) * (aq / 8), 0, 8);
        lemma_mod_multiples_vanish(((rfu.base as int) / af) * (af / 8), 0, 8);
        lemma_mod_multiples_vanish(((rem.base as int) / ae) * (ae / 8), 0, 8);
    }
}

/// Uniqueness of `choose|i| placement::names(l.shared_regions@, id, i)`.
pub(super) proof fn lemma_unique_region_idx(l: &CoreLaunch, id: u32, idx: int)
    requires
        placement::names(l.shared_regions@, id, idx),
        forall|i: int, j: int|
            0 <= i < j < l.shared_regions@.len() ==> (#[trigger] l.shared_regions@[i]).region_id
                != (#[trigger] l.shared_regions@[j]).region_id,
    ensures
        (choose|i: int| placement::names(l.shared_regions@, id, i)) == idx,
{
    let ds = l.shared_regions@;
    let j = choose|i: int| placement::names(ds, id, i);
    if j < idx {
        assert(ds[j].region_id != ds[idx].region_id);
    }
    if idx < j {
        assert(ds[idx].region_id != ds[j].region_id);
    }
}

} // verus!
