//! Record each result at the instruction that produces it, including shared row scalars.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_s1_frame::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn recorded_tile(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    i: int,
) -> TcBf16TileStep {
    let v = x.gt.o_tile[i];
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let rb = tc_s_row_bit(i);
    let f = ctx.plan.lp.f_sc;
    let n = ctx.geo().bc as nat;
    if d == rb {
        TcBf16TileStep {
            lo: (x.gt.iter * n) as int,
            hi: ((x.gt.iter + 1) * n) as int,
            m_new: spec_current_f(y.th, f[rb])->Ok_0,
            m_new_ideal: ideal_reg(y.th, y.iv, f[rb])->Some_0,
            ..v
        }
    } else if d == 4 + 3 * rb {
        TcBf16TileStep { alpha: spec_current_f(y.th, f[rb + 2])->Ok_0, ..v }
    } else if d == 10 + rb {
        TcBf16TileStep { mass_rescaled: spec_current_f(y.th, running_register(ctx, rb))->Ok_0, ..v }
    } else if d == 12 + i {
        TcBf16TileStep { num_rescaled: spec_current_f(y.th, ctx.plan.regs.o_regs@[i])->Ok_0, ..v }
    } else {
        v
    }
}

pub open spec fn record_rescaling(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> TcCtaGhost {
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g, t);
    if pre.threads[t].pc < ctx.plan.pcs.rescale_pc {
        g
    } else {
        replace_output_tiles(
            g,
            t,
            Seq::new(ctx.geo().o_reg_count(), |i: int| recorded_tile(ctx, x, y, i)),
        )
    }
}

pub proof fn lemma_record_rescaling(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.max_shfl0_pc <= pre.threads[t].pc < ctx.plan.pcs.ex2_pc,
    ensures
        ({
            let g2 = record_rescaling(ctx, pre, post, g, t);
            let a = g.th[t];
            let b = g2.th[t];
            let x = rescaling_lane(pre, g, t);
            let y = rescaling_lane(post, g2, t);
            &&& scalar_ghost_frame(ctx, g, g2, t)
            &&& g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi && g2.q_phase == g.q_phase
            &&& g2.row_scores == g.row_scores
            &&& b == (TcThreadGhost { o_tile: b.o_tile, ..a })
            &&& (forall|i: int|
                0 <= i < ctx.geo().o_reg_count() ==> #[trigger] b.o_tile[i] == recorded_tile(
                    ctx,
                    x,
                    y,
                    i,
                ))
        }),
{
    reveal(tc_inv_shapes);
    let g2 = record_rescaling(ctx, pre, post, g, t);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g2, t);
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] y.gt.o_tile[i]
        == recorded_tile(ctx, x, y, i) by {
        if x.th.pc < ctx.plan.pcs.rescale_pc {
            assert(tc_s_row_bit(i) >= 0);
        }
    }
}

} // verus!
