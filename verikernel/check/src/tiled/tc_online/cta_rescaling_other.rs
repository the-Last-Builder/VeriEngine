//! Only the owner of a score may change that cell. Other live tiles see their original scores.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_rescaling::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_aux::*;
use super::cta_wgmma_seq::*;
use super::error_p_tile_aux::*;
use super::error_p_weight::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use super::types::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_acc_scores(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    ensures
        ({
            let a = output_row(ctx, x, t, i);
            let b = output_row(ctx, y, t, i);
            let acc = x.gt.o_acc[i];
            &&& a.samples() == b.samples()
            &&& (tc_online_acc_inv(a, acc) ==> tc_online_acc_inv(b, acc))
        }),
{
    reveal(tc_online_acc_inv);
}

pub proof fn lemma_tile_scores(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        tc_bf16_tile_valid(output_row(ctx, x, t, i), x.gt.o_acc[i], x.gt.o_tile[i]),
        forall|j: int|
            x.gt.o_tile[i].lo <= j < x.gt.o_tile[i].hi ==> #[trigger] y.row_scores[tc_o_row(
                ctx,
                t,
                i,
            ) - ctx.q_cta_row0()][j] == x.row_scores[tc_o_row(ctx, t, i) - ctx.q_cta_row0()][j],
    ensures
        tc_bf16_tile_valid(output_row(ctx, y, t, i), x.gt.o_acc[i], x.gt.o_tile[i]),
{
    let v = x.gt.o_tile[i];
    let a = output_row(ctx, x, t, i);
    let b = output_row(ctx, y, t, i);
    let f = Storage::F32;
    reveal(tc_bf16_tile_valid);
    assert forall|j: int| 0 <= j < v.hi - v.lo implies #[trigger] tc_bf16_weight_pair_ok(
        b,
        v.lo + j,
        v.m_new,
        v.p_bf16[j],
        v.mass_w[j],
    ) by {
        assert(tc_bf16_weight_pair_ok(a, v.lo + j, v.m_new, v.p_bf16[j], v.mass_w[j]));
        assert(a.base.scores[v.lo + j] == b.base.scores[v.lo + j]);
        reveal(tc_bf16_weight_pair_ok);
    }
    if exists|j: int|
        v.lo <= j < v.hi && #[trigger] b.base.active[j] && f.decode(b.base.scores[j]) == f.decode(
            v.m_new,
        ) {
        let j = choose|j: int|
            v.lo <= j < v.hi && #[trigger] b.base.active[j] && f.decode(b.base.scores[j])
                == f.decode(v.m_new);
        assert(a.base.active[j] && f.decode(a.base.scores[j]) == f.decode(v.m_new));
        assert(f.decode(v.mass_next) >= 1real);
    }
}

pub open spec fn lane_scores_same(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
) -> bool {
    forall|k: int|
        #![trigger tc_s_col(ctx,t,k)]
        0 <= k < ctx.geo().s_reg_count() ==> {
            let r = tc_o_row(ctx, t, k) - ctx.q_cta_row0();
            let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, k);
            y.row_scores[r][j] == x.row_scores[r][j]
        }
}

proof fn lemma_live_tile_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        tc_th_loop_s2_ok(ctx, pre, g, u),
        tile_scores_unchanged(ctx, g, g2, u),
        pre.threads[u] == post.threads[u],
        pre.ideal_regs[u] == post.ideal_regs[u],
        post.packed_regs[u] == pre.packed_regs[u],
        g2.th[u] == g.th[u],
    ensures
        tc_th_loop_s2_ok(ctx, post, g2, u),
{
    let x = rescaling_lane(pre, g, u);
    let y = rescaling_lane(post, g2, u);
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
        let v = #[trigger] g2.th[u].o_tile[i];
        &&& tc_bf16_tile_valid(output_row(ctx, y, u, i), g2.th[u].o_acc[i], v)
        &&& output_row(ctx, x, u, i).samples() == output_row(ctx, y, u, i).samples()
    } by {
        touch(g.th[u].o_tile[i]);
        lemma_tile_scores(ctx, x, y, u, i);
    }
}

pub proof fn lemma_other_thread(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    u: int,
)
    requires
        tc_inv_threads(ctx, pre, g),
        0 <= u < ctx.n_threads(),
        pre.threads[u] == post.threads[u],
        pre.ideal_regs[u] == post.ideal_regs[u],
        post.packed_regs[u] == pre.packed_regs[u],
        g2.th[u] == g.th[u],
        g.q_phase == g2.q_phase,
        g.epi == g2.epi,
        g.slots == g2.slots,
        active_scores_unchanged(ctx, post, g, g2),
        lane_scores_same(ctx, rescaling_lane(pre, g, u), rescaling_lane(post, g2, u), u),
    ensures
        ({
            let p = ctx.plan.pcs;
            let pc = post.threads[u].pc;
            if pc < p.loop_hdr_pc {
                tc_th_prologue_ok(ctx, post, g2, u)
            } else if pc < p.loop_exit_pc {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
            } else {
                tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
            }
        }),
{
    let p = ctx.plan.pcs;
    let pc = pre.threads[u].pc;
    let x = rescaling_lane(pre, g, u);
    let y = rescaling_lane(post, g2, u);
    reveal(tc_inv_threads);
    if pc >= p.loop_hdr_pc {
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies tc_online_acc_inv(
            output_row(ctx, y, u, i),
            #[trigger] g2.th[u].o_acc[i],
        ) by {
            touch(g.th[u].o_acc[i]);
            lemma_acc_scores(ctx, x, y, u, i);
        }
        assert(tc_th_persist_ok(ctx, post, g2, u));
        if pc < p.loop_exit_pc {
            if p.stage2_pc <= pc < p.advance_pc {
                lemma_live_tile_frame(ctx, pre, post, g, g2, u);
            }
            if p.max_shfl0_pc <= pc < p.ex2_pc {
                assert(tc_th_loop_scaled_ok(ctx, pre, g, u));
                assert forall|i: int|
                    #![trigger g2.th[u].s_scaled[i]]
                    0 <= i < ctx.geo().s_reg_count() implies {
                    let row = tc_o_row(ctx, u, i);
                    let j = (g2.th[u].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, u, i);
                    &&& g2.th[u].s_scaled[i] == g2.row_scores[row - ctx.q_cta_row0()][j]
                    &&& (pc < p.rescale_pc + 8 ==> spec_current_f(
                        post.threads[u],
                        ctx.plan.lp.s_regs@[i],
                    ) == Ok(
                        if j <= row {
                            g2.th[u].s_scaled[i]
                        } else {
                            TC_NEG_16 as int
                        },
                    ))
                } by {
                    touch((g.th[u].s_scaled[i], tc_s_col(ctx, u, i)));
                }
                assert(tc_th_loop_scaled_ok(ctx, post, g2, u));
            }
        }
    }
}

} // verus!
