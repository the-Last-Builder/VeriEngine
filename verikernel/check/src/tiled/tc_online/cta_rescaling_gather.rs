//! Invert the score fragment layout once the four contributing lanes have finished their local sums.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::error_p_weight::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn weight_lane(t: int, c: int) -> int {
    4 * (t / 4) + (c % 8) / 2
}

pub open spec fn weight_index(rb: int, c: int) -> int {
    4 * (c / 8) + 2 * rb + c % 2
}

pub open spec fn gather_weights(ctx: TcCtaCtx, g: TcCtaGhost, t: int, oi: int) -> TcBf16TileStep {
    let rb = tc_s_row_bit(oi);
    let n = ctx.geo().bc as nat;
    let lo = (g.th[t].iter * n) as int;
    TcBf16TileStep {
        lo,
        hi: lo + n,
        mass_w: Seq::new(n, |c: int| g.th[weight_lane(t, c)].p_f32[weight_index(rb, c)]),
        p_bf16: Seq::new(n, |c: int| g.th[weight_lane(t, c)].p_bf16[weight_index(rb, c)]),
        ..g.th[t].o_tile[oi]
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_gather_layout(ctx: TcCtaCtx, t: int, oi: int, c: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        0 <= c < ctx.geo().bc,
    ensures
        ({
            let u = weight_lane(t, c);
            let i = weight_index(tc_s_row_bit(oi), c);
            &&& u / 4 == t / 4 && 0 <= u < ctx.n_threads()
            &&& 0 <= i < ctx.geo().s_reg_count()
            &&& tc_o_row(ctx, u, i) == tc_o_row(ctx, t, oi)
            &&& tc_s_col(ctx, u, i) == c
            &&& tc_s_row_bit(i) == tc_s_row_bit(oi)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let u = weight_lane(t, c);
    assert(t / 4 == 8 * (t / 32) + t % 32 / 4);
    assert(u / 4 == 8 * (u / 32) + u % 32 / 4);
    assert(u / 32 == t / 32);
    assert(t / 4 == u / 4 && t / 128 == u / 128 && t % 128 / 32 == u % 128 / 32 && t % 32 / 4 == u
        % 32 / 4);
}

pub proof fn lemma_gather_own_weights(ctx: TcCtaCtx, g: TcCtaGhost, t: int, i: int, oi: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        tc_s_row_bit(i) == tc_s_row_bit(oi),
    ensures
        ({
            let tile = gather_weights(ctx, g, t, oi);
            let c = tc_s_col(ctx, t, i);
            &&& 0 <= c < ctx.geo().bc
            &&& tile.mass_w[c] == g.th[t].p_f32[i]
            &&& tile.p_bf16[c] == g.th[t].p_bf16[i]
        }),
{
    lemma_rescaling_plan(ctx);
    let c = tc_s_col(ctx, t, i);
    assert(weight_lane(t, c) == t);
    assert(weight_index(tc_s_row_bit(oi), c) == i);
}

pub proof fn lemma_gather_equal(ctx: TcCtaCtx, g: TcCtaGhost, t: int, u: int, i: int, k: int)
    requires
        t / 4 == u / 4,
        tc_s_row_bit(i) == tc_s_row_bit(k),
    ensures
        gather_weights(ctx, g, t, i).mass_w == gather_weights(ctx, g, u, k).mass_w,
        gather_weights(ctx, g, t, i).p_bf16 == gather_weights(ctx, g, u, k).p_bf16,
{
    assert(gather_weights(ctx, g, t, i).mass_w =~= gather_weights(ctx, g, u, k).mass_w);
    assert(gather_weights(ctx, g, t, i).p_bf16 =~= gather_weights(ctx, g, u, k).p_bf16);
}

pub proof fn lemma_gather_stripe(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, rb: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        rb == 0 || rb == 1,
        g.th[t].iter < ctx.num_iters(),
    ensures
        ({
            let x = rescaling_lane(st, g, t);
            let n = (ctx.geo().bc / 4) as nat;
            let tile = gather_weights(ctx, g, t, 2 * rb);
            let row = tc_o_row(ctx, t, 2 * rb);
            let rv = ctx.row_vecs(
                row,
                tc_o_col(ctx, t, 2 * rb),
                g.row_scores[row - ctx.q_cta_row0()],
            );
            let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
            stripe_mass(v, t % 4, n) == stripe_mass(local_terms(ctx, x, t, rb), t % 4, n)
        }),
{
    lemma_rescaling_plan(ctx);
    let x = rescaling_lane(st, g, t);
    let n = (ctx.geo().bc / 4) as nat;
    let tile = gather_weights(ctx, g, t, 2 * rb);
    let row = tc_o_row(ctx, t, 2 * rb);
    let rv = ctx.row_vecs(row, tc_o_col(ctx, t, 2 * rb), g.row_scores[row - ctx.q_cta_row0()]);
    let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
    let a = local_terms(ctx, x, t, rb);
    assert forall|k: int| 0 <= k < n implies #[trigger] v[stripe_col(t % 4, k)] == a[stripe_col(
        t % 4,
        k,
    )] by {
        let i = 4 * (k / 2) + 2 * rb + k % 2;
        let c = stripe_col(t % 4, k);
        assert(0 <= i < ctx.geo().s_reg_count() && tc_s_col(ctx, t, i) == c);
        lemma_score_bounds(ctx, t, i, g.th[t].iter);
        lemma_gather_own_weights(ctx, g, t, i, 2 * rb);
        assert(0 <= tile.lo + c < ctx.kv_limit());
        assert(rv.samples().term(tile.lo + c, tile.m_new_ideal).mass == tc_weight_ideal(
            ctx,
            row,
            tile.lo + c,
            tile.m_new_ideal,
        ));
        assert(4 * (c / 8) + 2 * rb + c % 2 == i);
    }
    lemma_stripe_equal(v, a, t % 4, n);
}

pub proof fn lemma_output_valid(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        g.th[t].iter < ctx.num_iters(),
    ensures
        output_row(ctx, rescaling_lane(st, g, t), t, oi).valid(),
        (g.th[t].iter + 1) * (ctx.geo().bc as nat) <= ctx.kv_limit() <= ctx.geo().seq_len,
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let row = tc_o_row(ctx, t, oi);
    let d = tc_o_col(ctx, t, oi);
    lemma_score_bounds(ctx, t, 2 * tc_s_row_bit(oi), g.th[t].iter);
    assert(row == tc_o_row(ctx, t, 2 * tc_s_row_bit(oi)));
    assert(0 <= d < ctx.geo().feat_dim);
    lemma_ctx_row_vecs_valid(ctx, st, g, row, d);
}

#[verifier::rlimit(20)]
proof fn lemma_gather_pair(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int, c: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        tc_rescaling_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        g.th[t].iter < ctx.num_iters(),
        0 <= c < ctx.geo().bc,
        st.threads[t].pc == ctx.plan.pcs.sum_shfl0_pc,
        st.threads[weight_lane(t, c)].pc == ctx.plan.pcs.sum_shfl0_pc,
        g.th[t].o_tile[oi].m_new == g.th[t].o_tile[2 * tc_s_row_bit(oi)].m_new,
    ensures
        ({
            let tile = gather_weights(ctx, g, t, oi);
            let rv = output_row(ctx, rescaling_lane(st, g, t), t, oi);
            tc_bf16_weight_pair_ok(rv, tile.lo + c, tile.m_new, tile.p_bf16[c], tile.mass_w[c])
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_gather_layout(ctx, t, oi, c);
    lemma_output_valid(ctx, st, g, t, oi);
    let tile = gather_weights(ctx, g, t, oi);
    let row = tc_o_row(ctx, t, oi);
    let rv = output_row(ctx, rescaling_lane(st, g, t), t, oi);
    let u = weight_lane(t, c);
    let i = weight_index(tc_s_row_bit(oi), c);
    let r = 2 * tc_s_row_bit(oi);
    let p = ctx.plan.pcs;
    let j = tile.lo + c;
    assert(t / 32 == u / 32);
    lemma_rescaling_same_phase(ctx, st, g, t, u);
    assert(g.th[u].iter == g.th[t].iter);
    let x = rescaling_lane(st, g, u);
    let e = weight_exp_input(ctx, x, u, i);
    reveal(tc_rescaling_local_inv);
    assert(tc_rescaling_s1_ok(ctx, st, g, u));
    assert(weight_band(ctx, x, u)) by {
        reveal(lane_ex2_ok);
    }
    assert(weight_element(ctx, x, u, i));
    if ctx.geo().backend == TcBackend::MmaSync {
    } else {
    }
    assert(weight_start(ctx, i) + 3 <= x.th.pc);
    let pf = x.gt.p_f32[i];
    let pb = x.gt.p_bf16[i];
    lemma_score_bounds(ctx, u, i, g.th[u].iter);
    assert(0 <= j < ctx.kv_limit());
    assert(rv.base.active[j] == (j <= row));
    assert(j <= row ==> e.a == rv.base.scores[j]);
    assert(j <= row ==> e.accepts(ctx.l.target_arch, 3, pf));
    lemma_canon_bf16_weight_pair(ctx, rv, row, j, e.b, pf);
    assert(cvt_rn_bf16_f32(ctx.l.target_arch, pf).allows(pb as int));
    assert(tc_bf16_weight_pair_ok(rv, j, e.b, pb, pf));
    reveal(rescaling_history);
    assert(row_max_matches(ctx, st, g, t, u, r));
    let k = g.th[t].iter + 1;
    assert(row_max_at(p, st.threads[t].pc, g.th[t], r, k) is Some);
    assert(Storage::F32.decode(e.b) == Storage::F32.decode(tile.m_new));
    reveal(tc_bf16_weight_pair_ok);
}

pub proof fn lemma_gather_valid(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int, oi: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, st, g),
        tc_rescaling_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= oi < ctx.geo().o_reg_count(),
        g.th[t].iter < ctx.num_iters(),
        st.threads[t].pc == ctx.plan.pcs.sum_shfl0_pc,
        rescaling_rendezvous(ctx, st, t / 32),
        g.th[t].o_tile[oi].m_new == g.th[t].o_tile[2 * tc_s_row_bit(oi)].m_new,
    ensures
        tile_weights_ok(
            output_row(ctx, rescaling_lane(st, g, t), t, oi),
            gather_weights(ctx, g, t, oi),
        ),
{
    lemma_output_valid(ctx, st, g, t, oi);
    lemma_rescaling_plan(ctx);
    let tile = gather_weights(ctx, g, t, oi);
    let rv = output_row(ctx, rescaling_lane(st, g, t), t, oi);
    let n = ctx.geo().bc as nat;
    let it = g.th[t].iter;
    assert(it * n + n == (it + 1) * n) by (nonlinear_arith);
    assert(0 <= tile.lo && tile.hi <= rv.base.seq_len);
    assert(tile.hi - tile.lo == ctx.geo().bc);
    assert forall|c: int| 0 <= c < ctx.geo().bc implies #[trigger] tc_bf16_weight_pair_ok(
        rv,
        tile.lo + c,
        tile.m_new,
        tile.p_bf16[c],
        tile.mass_w[c],
    ) by {
        let u = weight_lane(t, c);
        lemma_gather_layout(ctx, t, oi, c);
        assert(t / 32 == u / 32);
        touch((st.threads[32 * (t / 32) + t % 32], st.threads[32 * (t / 32) + u % 32]));
        lemma_gather_pair(ctx, st, g, t, oi, c);
    }
}

} // verus!
