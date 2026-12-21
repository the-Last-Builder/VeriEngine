//! Inverse grid and tile coordinates for the 4D output.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_output_cta(ctx: TcCtaCtx, pos: Shape) -> int {
    let geo = ctx.geo();
    let q = pos[2] / (geo.br as int);
    let tile = if geo.reversed_q {
        ctx.q_blocks() - 1 - q
    } else {
        q
    };
    let x = if geo.swap_grid_xy {
        pos[1]
    } else {
        tile
    };
    let y = if geo.swap_grid_xy {
        tile
    } else {
        pos[1]
    };
    let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
    let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
    (pos[0] * gy + y) * gx + x
}

pub open spec fn tc_owner_of(ctx: TcCtaCtx, ghosts: Seq<TcCtaGhost>, pos: Shape) -> (
    int,
    int,
    int,
) {
    let c = tc_output_cta(ctx, pos);
    let r = pos[2] % (ctx.geo().br as int);
    let d = pos[3];
    let ti = (r / 64) * (ctx.geo().d_halves as int) + d / 64;
    (c, 0int, ghosts[c].epi.store_ev_base[ti] + (r % 64) * 64 + d % 64)
}

pub proof fn lemma_output_shape(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ctx.sp().valid(&ctx.s),
        tc_spec_buffers_ok(&ctx.s, &ctx.sp()),
        ctx.geo().seq_len == ctx.sp().seq_len,
        ctx.geo().feat_dim == ctx.sp().feat_dim,
        buffer_shape(&ctx.s, &ctx.inp, ctx.sp().out_buf as int) =~= seq![
            ctx.geo().batch as int,
            ctx.geo().heads as int,
            ctx.geo().seq_len as int,
            ctx.geo().feat_dim as int,
        ],
        grid_extent_at(&ctx.l, &ctx.inp, 0) as int == (if ctx.geo().swap_grid_xy {
            ctx.geo().heads as int
        } else {
            ctx.q_blocks()
        }),
        grid_extent_at(&ctx.l, &ctx.inp, 1) as int == (if ctx.geo().swap_grid_xy {
            ctx.q_blocks()
        } else {
            ctx.geo().heads as int
        }),
        grid_extent_at(&ctx.l, &ctx.inp, 2) == ctx.geo().batch,
        block_threads(&ctx.l) == ctx.n_threads(),
        ctx.geo().seq_len as int == ctx.q_blocks() * (ctx.geo().br as int),
{
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    let geo = ctx.geo();
    assert(ctx.l.block[0] == geo.num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1);
    assert(((geo.num_threads as nat) * 1nat) * 1nat == geo.num_threads as nat) by (nonlinear_arith);
    assert(buffer_shape(&ctx.s, &ctx.inp, ctx.sp().out_buf as int) =~= seq![
        geo.batch as int,
        geo.heads as int,
        geo.seq_len as int,
        geo.feat_dim as int,
    ]);
    lemma_fundamental_div_mod(geo.seq_len as int, geo.br as int);
    assert(ctx.q_blocks() * (geo.br as int) == geo.seq_len as int) by (nonlinear_arith)
        requires
            geo.seq_len as int == (geo.br as int) * ctx.q_blocks() + (geo.seq_len as int) % (
            geo.br as int),
            (geo.seq_len as int) % (geo.br as int) == 0,
    ;
}

proof fn lemma_grid_index(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
            let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
            &&& 0 < gx && 0 < gy
            &&& ctx.cta_x() == ctx.c % gx && ctx.cta_y() == (ctx.c / gx) % gy
            &&& ctx.cta_z() == ctx.c / (gx * gy)
            &&& ctx.c == (ctx.cta_z() * gy + ctx.cta_y()) * gx + ctx.cta_x()
        }),
{
    reveal(TcCtaCtx::wf);
    reveal(grid_geometry);
    lemma_output_shape(ctx);
    lemma_prologue_geo_facts(ctx);
    let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
    let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
    let b = ctx.n_threads() as int;
    let t = ctx.c * b;
    assert(ctx.l.block[0] == ctx.geo().num_threads && ctx.l.block[1] == 1 && ctx.l.block[2] == 1)
        by {
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    assert(0 <= t && t + b <= grid_threads(&ctx.l, &ctx.inp)) by (nonlinear_arith)
        requires
            0 <= ctx.c < grid_ctas(&ctx.l, &ctx.inp),
            b > 0,
            t == ctx.c * b,
            grid_threads(&ctx.l, &ctx.inp) == grid_ctas(&ctx.l, &ctx.inp) * b,
    ;
    lemma_fundamental_div_mod_converse(t, b, ctx.c, 0);
    assert((t as nat) / (b as nat) == ctx.c as nat);
    assert(ctx.members()[0] == ctx.grid_ctxs()[t]);
    assert(ctx.members()[0].coords == thread_coords(&ctx.l, &ctx.inp, t as nat));
    let gz = grid_extent_at(&ctx.l, &ctx.inp, 2) as int;
    assert(0 < gx <= 2147483647 && 0 < gy <= 65535 && 0 < gz <= 65535);
    let cz = ctx.c / (gx * gy);
    assert(0 <= cz < gz) by (nonlinear_arith)
        requires
            gx >= 1 && gy >= 1 && gz >= 1,
            0 <= ctx.c < gx * gy * gz,
            cz == ctx.c / (gx * gy),
    ;
    assert(ctx.cta_x() == ctx.c % gx && ctx.cta_y() == (ctx.c / gx) % gy && ctx.cta_z() == ctx.c / (
    gx * gy));
    lemma_div_denominator(ctx.c, gx, gy);
    lemma_fundamental_div_mod(ctx.c, gx);
    lemma_fundamental_div_mod(ctx.c / gx, gy);
    assert((ctx.cta_z() * gy + ctx.cta_y()) * gx + ctx.cta_x() == ctx.c) by (nonlinear_arith)
        requires
            ctx.c == gx * (ctx.c / gx) + ctx.cta_x(),
            ctx.c / gx == gy * ctx.cta_z() + ctx.cta_y(),
    ;
}

pub proof fn lemma_owner_forward(ctx: TcCtaCtx, ghosts: Seq<TcCtaGhost>, w: int, dh: int, k: int)
    requires
        ctx.wf(),
        0 <= w < ctx.geo().n_wgs,
        0 <= dh < ctx.geo().d_halves,
        0 <= k < 4096,
    ensures
        ({
            let p = tc_out_pos(ctx, w, dh, k);
            &&& inside(buffer_shape(&ctx.s, &ctx.inp, ctx.sp().out_buf as int), p)
            &&& tc_owner_of(ctx, ghosts, p) == (
                ctx.c,
                0int,
                ghosts[ctx.c].epi.store_ev_base[w * (ctx.geo().d_halves as int) + dh] + k,
            )
        }),
{
    lemma_cta_ctx_coords(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_grid_index(ctx);
    lemma_output_shape(ctx);
    let p = tc_out_pos(ctx, w, dh, k);
    lemma_fundamental_div_mod_converse(
        p[2],
        ctx.geo().br as int,
        ctx.cta_q_tile(),
        64 * w + k / 64,
    );
    assert(tc_output_cta(ctx, p) == ctx.c);
}

pub proof fn lemma_owner_index(ctx: TcCtaCtx, p: Shape)
    requires
        ctx.wf(),
        inside(buffer_shape(&ctx.s, &ctx.inp, ctx.sp().out_buf as int), p),
    ensures
        0 <= tc_output_cta(ctx, p) < grid_ctas(&ctx.l, &ctx.inp),
        ctx.c == tc_output_cta(ctx, p) ==> {
            let w = (p[2] % (ctx.geo().br as int)) / 64;
            let dh = p[3] / 64;
            let k = (p[2] % 64) * 64 + p[3] % 64;
            &&& 0 <= w < ctx.geo().n_wgs && 0 <= dh < ctx.geo().d_halves && 0 <= k < 4096
            &&& tc_out_pos(ctx, w, dh, k) == p
        },
{
    lemma_prologue_geo_facts(ctx);
    lemma_grid_index(ctx);
    lemma_output_shape(ctx);
    let geo = ctx.geo();
    let q = p[2] / (geo.br as int);
    let tile = if geo.reversed_q {
        ctx.q_blocks() - 1 - q
    } else {
        q
    };
    let x = if geo.swap_grid_xy {
        p[1]
    } else {
        tile
    };
    let y = if geo.swap_grid_xy {
        tile
    } else {
        p[1]
    };
    let gx = grid_extent_at(&ctx.l, &ctx.inp, 0) as int;
    let gy = grid_extent_at(&ctx.l, &ctx.inp, 1) as int;
    let z = p[0];
    let c = tc_output_cta(ctx, p);
    assert(0 <= p[0] < geo.batch && 0 <= p[1] < geo.heads && 0 <= p[2] < geo.seq_len && 0 <= p[3]
        < geo.feat_dim);
    if geo.br == 64 {
        assert(geo.seq_len == ctx.q_blocks() * 64);
    } else {
        assert(geo.br == 128 && geo.seq_len == ctx.q_blocks() * 128);
    }
    assert(0 <= q < ctx.q_blocks()) by (nonlinear_arith)
        requires
            0 <= p[2] < geo.seq_len,
            geo.seq_len == ctx.q_blocks() * (geo.br as int),
            geo.br > 0,
            q == p[2] / (geo.br as int),
    ;
    assert(0 <= x < gx && 0 <= y < gy);
    assert(0 <= c < gx * gy * (geo.batch as int)) by (nonlinear_arith)
        requires
            c == (z * gy + y) * gx + x,
            0 <= x < gx,
            0 <= y < gy,
            0 <= z < geo.batch,
    ;
    if ctx.c == c {
        lemma_fundamental_div_mod_converse(c, gx, z * gy + y, x);
        lemma_fundamental_div_mod_converse(c / gx, gy, z, y);
        lemma_div_denominator(c, gx, gy);
        assert(ctx.cta_q_tile() == q);
        let w = (p[2] % (ctx.geo().br as int)) / 64;
        let dh = p[3] / 64;
        let k = (p[2] % 64) * 64 + p[3] % 64;
        lemma_fundamental_div_mod(p[2], geo.br as int);
        assert(ctx.q_cta_row0() == p[2] - p[2] % (geo.br as int)) by (nonlinear_arith)
            requires
                ctx.q_cta_row0() == q * (geo.br as int),
                p[2] == (geo.br as int) * q + p[2] % (geo.br as int),
        ;
        if geo.br == 64 {
        } else {
            assert(geo.br == 128);
        }
        assert(ctx.cta_batch() == p[0] && ctx.cta_head() == p[1]);
        assert(p.len() == 4);
        assert(p[2] % (geo.br as int) == 64 * w + p[2] % 64) by {
            if geo.br == 64 {
                assert(p[2] % (geo.br as int) == p[2] % 64);
            } else {
                assert(geo.br == 128);
                assert(p[2] % (geo.br as int) == p[2] % 128);
            }
        }
        assert(k / 64 == p[2] % 64 && k % 64 == p[3] % 64);
        assert(tc_out_pos(ctx, w, dh, k) =~= p);
    }
}

} // verus!
