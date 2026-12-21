//! Finish the last mass addition and enter the BF16 packing band.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_ex2_exec::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::error_p_tile_aux::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn replace_output_tiles(
    g: TcCtaGhost,
    t: int,
    tiles: Seq<TcBf16TileStep>,
) -> TcCtaGhost {
    TcCtaGhost { th: g.th.update(t, TcThreadGhost { o_tile: tiles, ..g.th[t] }), ..g }
}

proof fn lemma_finish_weights(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        rescaling_weight_registers(ctx, x, t),
        lane_weights_match(ctx, x.gt, t),
        y.th == x.th && y.iv == x.iv && y.gt.iter == x.gt.iter && y.gt.p_f32 == x.gt.p_f32
            && y.gt.p_bf16 == x.gt.p_bf16,
        forall|r: int|
            r == 0 || r == 2 ==> (#[trigger] y.gt.o_tile[r]).p_bf16 == x.gt.o_tile[r].p_bf16
                && y.gt.o_tile[r].m_new_ideal == x.gt.o_tile[r].m_new_ideal,
    ensures
        rescaling_weight_registers(ctx, y, t),
        lane_weights_match(ctx, y.gt, t),
{
    touch((y.gt.o_tile[0], y.gt.o_tile[2]));
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] y.gt.p_bf16[i]
        == y.gt.o_tile[2 * tc_s_row_bit(i)].p_bf16[tc_s_col(ctx, t, i)] by {
        touch(x.gt.p_bf16[i]);
    }
}

pub open spec fn rescaled_registers(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    let regs = &ctx.plan.regs;
    &&& spec_current_f(x.th, regs.m0) == Ok(x.gt.o_tile[0].m_new)
    &&& spec_current_f(x.th, regs.m1) == Ok(x.gt.o_tile[2].m_new)
    &&& ideal_reg(x.th, x.iv, regs.m0) == Some(x.gt.o_tile[0].m_new_ideal)
    &&& ideal_reg(x.th, x.iv, regs.m1) == Some(x.gt.o_tile[2].m_new_ideal)
    &&& (forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() ==> {
            let tile = #[trigger] x.gt.o_tile[oi];
            let rv = output_row(ctx, x, t, oi);
            let f = regs.o_regs@[oi];
            &&& spec_current_f(x.th, f) == Ok(tile.num_rescaled)
            &&& ideal_reg(x.th, x.iv, f) == Some(
                rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
            )
        })
}

#[verifier::rlimit(20)]
pub proof fn lemma_finish_outputs(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (g2:
    TcCtaGhost)
    requires
        ctx.wf(),
        0 <= t < g.th.len(),
        st.threads[t].pc == ctx.plan.pcs.pack_pc,
        g.th[t].o_tile.len() == ctx.geo().o_reg_count(),
        g.th[t].o_acc.len() == ctx.geo().o_reg_count(),
        running_rows(ctx, rescaling_lane(st, g, t), t),
        rescaled_registers(ctx, rescaling_lane(st, g, t), t),
        rescaling_weight_registers(ctx, rescaling_lane(st, g, t), t),
    ensures
        g2 == replace_output_tiles(g, t, g2.th[t].o_tile),
        g2.th[t].o_tile.len() == ctx.geo().o_reg_count(),
        tc_rescaling_ex2_ok(ctx, st, g2, t),
        rescaling_outputs(ctx, rescaling_lane(st, g2, t), t),
        forall|oi: int|
            0 <= oi < ctx.geo().o_reg_count() ==> cell_completed(
                output_row(ctx, rescaling_lane(st, g, t), t, oi),
                g.th[t].o_acc[oi],
                g.th[t].o_tile[oi],
                #[trigger] g2.th[t].o_tile[oi],
            ),
{
    hide(rescaled_cell);
    hide(tile_weights_ok);
    hide(tile_mass_ok);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let x = rescaling_lane(st, g, t);
    let n = ctx.geo().o_reg_count();
    assert forall|oi: int| 0 <= oi < n implies cell_ready(
        output_row(ctx, x, t, oi),
        x.gt.o_acc[oi],
        #[trigger] x.gt.o_tile[oi],
    ) by {
        assert(running_cell(ctx, x, t, oi));
    }
    let tiles = lemma_complete_output_tiles(ctx, x, t);
    let out = replace_output_tiles(g, t, tiles);
    let y = rescaling_lane(st, out, t);
    assert(y.gt.o_tile == tiles);
    touch((tiles[0], tiles[2]));
    lemma_finish_weights(ctx, x, y, t);
    assert(rescaling_outputs(ctx, y, t)) by {
        assert forall|oi: int| 0 <= oi < n implies {
            let tile = #[trigger] y.gt.o_tile[oi];
            let r = 2 * tc_s_row_bit(oi);
            let v = x.gt.o_tile[oi];
            let rv = output_row(ctx, y, t, oi);
            &&& tile.mass_next == y.gt.o_tile[r].mass_next && tile.p_bf16 == y.gt.o_tile[r].p_bf16
            &&& tile.m_new == y.gt.o_tile[r].m_new && tile.m_new_ideal == y.gt.o_tile[r].m_new_ideal
            &&& tc_bf16_tile_valid(rv, y.gt.o_acc[oi], tile)
            &&& running_cell(ctx, x, t, oi)
            &&& cell_completed(rv, y.gt.o_acc[oi], v, tile)
        } by {
            assert(running_cell(ctx, x, t, oi));
            touch((tiles[oi], tiles[2 * tc_s_row_bit(oi)]));
        }
    }
    reveal(lane_ex2_ok);
    out
}

proof fn lemma_finish_registers(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    out: (CtaState, TcCtaGhost),
)
    requires
        exponent_ready(ctx, pre, g, t),
        pre.threads[t].pc + 1 == ctx.plan.pcs.pack_pc,
        ({
            let y = rescaling_lane(out.0, out.1, t);
            let w = y.gt.o_tile[2].mass_next;
            &&& out.1 == set_row_mass(ctx, g, t, 1, w)
            &&& running_rows(ctx, y, t)
            &&& f32_write(
                pre,
                out.0,
                t,
                ctx.plan.regs.l1,
                w,
                output_row(ctx, y, t, 2).samples().fold(
                    0,
                    y.gt.o_tile[2].hi,
                    y.gt.o_tile[2].m_new_ideal,
                ).mass,
            )
        }),
    ensures
        rescaled_registers(ctx, rescaling_lane(out.0, out.1, t), t),
        rescaling_weight_registers(ctx, rescaling_lane(out.0, out.1, t), t),
{
    hide(tile_weights_ok);
    hide(rescaled_cell);
    hide(tile_mass_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(out.0, out.1, t);
    let regs = &ctx.plan.regs;
    reveal(lane_ex2_ok);
    assert(rescaling_weight_registers(ctx, x, t));
    touch((y.gt.o_tile[0], y.gt.o_tile[2]));
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
        let tile = #[trigger] y.gt.o_tile[i];
        let rv = output_row(ctx, y, t, i);
        let r = regs.o_regs@[i];
        &&& spec_current_f(y.th, r) == Ok(tile.num_rescaled)
        &&& ideal_reg(y.th, y.iv, r) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        )
    } by {
        assert(running_cell(ctx, y, t, i));
        touch((regs.o_regs@[i], x.gt.o_tile[i]));
        assert(y.gt.o_tile[i].lo == x.gt.o_acc[i].k_done);
    }
    assert(rescaling_weight_registers(ctx, y, t));
}

pub proof fn lemma_last_mass(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        exponent_ready(ctx, pre, g, t),
        pre.threads[t].pc + 1 == ctx.plan.pcs.pack_pc,
    ensures
        scalar_next(ctx, pre, out.0, t),
        retained_weights(g.th[t], out.1.th[t]),
        out.0.threads[t].pc == ctx.plan.pcs.pack_pc,
        out.1 == replace_output_tiles(g, t, out.1.th[t].o_tile),
        out.1.th[t].o_tile.len() == ctx.geo().o_reg_count(),
        tc_rescaling_ex2_ok(ctx, out.0, out.1, t),
        rescaling_outputs(ctx, rescaling_lane(out.0, out.1, t), t),
{
    hide(running_cell);
    lemma_rescaling_plan(ctx);
    let x = rescaling_lane(pre, g, t);
    assert(running_rows(ctx, x, t) && butterfly_sums(ctx, x, t, 1)) by {
        reveal(lane_ex2_ok);
    }
    let (post, mid) = lemma_running_step(ctx, pre, g, t, 1);
    lemma_finish_registers(ctx, pre, g, t, (post, mid));
    reveal(tc_inv_shapes);
    let g2 = lemma_finish_outputs(ctx, post, mid, t);
    lemma_prologue_geo_facts(ctx);
    touch((g2.th[t].o_tile[0], g2.th[t].o_tile[2]));
    assert(g2.th =~= replace_output_tiles(g, t, g2.th[t].o_tile).th);
    (post, g2)
}

} // verus!
