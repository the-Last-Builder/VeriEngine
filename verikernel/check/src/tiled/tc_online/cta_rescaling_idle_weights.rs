//! Protect the preceding tile while a different lane starts the next score fragment.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_rescaling::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_idle::*;
use super::cta_rescaling_other::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_frame::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::error_p_tile_aux::*;
use super::error_p_weight::*;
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

proof fn lemma_idle_weight(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        ctx.plan.pcs.ex2_pc <= x.th.pc <= ctx.plan.pcs.sum_shfl0_pc,
        lane_ex2_ok(ctx, x, t),
    ensures
        lane_ex2_ok(ctx, y, t),
{
    hide(ExpInput::accepts);
    hide(tile_weights_ok);
    hide(rescaling_weight_registers);
    lemma_rescaling_plan(ctx);
    reveal(lane_ex2_ok);
    lemma_idle_joined(ctx, x, y, t, 0);
    lemma_idle_joined(ctx, x, y, t, 1);
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] weight_element(
        ctx,
        y,
        t,
        i,
    ) by {
        assert(weight_element(ctx, x, t, i));
        touch(tc_s_col(ctx, t, i));
        assert(weight_exp_input(ctx, x, t, i) == weight_exp_input(ctx, y, t, i));
    }
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] before_gather(
        ctx,
        y,
        t,
        i,
    ) by {
        assert(before_gather(ctx, x, t, i));
        touch(tc_o_row(ctx, t, i));
        assert(output_row(ctx, x, t, i) == output_row(ctx, y, t, i));
    }
    reveal(rescaling_weight_registers);
    assert(rescaled_registers(ctx, y, t));
    assert(local_terms(ctx, x, t, 0) =~= local_terms(ctx, y, t, 0));
    assert(local_terms(ctx, x, t, 1) =~= local_terms(ctx, y, t, 1));
    assert(lane_sums(ctx, y, t, 0) && lane_sums(ctx, y, t, 1));
    assert(weight_band(ctx, y, t));
}

pub open spec fn same_window(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    i: int,
) -> bool {
    let tile = x.gt.o_tile[i];
    let r = tc_o_row(ctx, t, i) - ctx.q_cta_row0();
    forall|j: int|
        #![trigger x.row_scores[r][j]]
        #![trigger y.row_scores[r][j]]
        tile.lo <= j < tile.hi ==> x.row_scores[r][j] == y.row_scores[r][j]
}

proof fn lemma_idle_hit(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        same_window(ctx, x, y, t, i),
    ensures
        ({
            let v = x.gt.o_tile[i];
            let row = tc_o_row(ctx, t, i);
            let r = row - ctx.q_cta_row0();
            let f = Storage::F32;
            (exists|j: int|
                v.lo <= j < v.hi && j <= row && f.decode(#[trigger] x.row_scores[r][j]) == f.decode(
                    v.m_new,
                )) ==> (exists|j: int|
                v.lo <= j < v.hi && j <= row && f.decode(#[trigger] y.row_scores[r][j]) == f.decode(
                    v.m_new,
                ))
        }),
{
    let v = x.gt.o_tile[i];
    let row = tc_o_row(ctx, t, i);
    let r = row - ctx.q_cta_row0();
    let f = Storage::F32;
    if exists|j: int|
        v.lo <= j < v.hi && j <= row && f.decode(#[trigger] x.row_scores[r][j]) == f.decode(
            v.m_new,
        ) {
        let j = choose|j: int|
            v.lo <= j < v.hi && j <= row && f.decode(#[trigger] x.row_scores[r][j]) == f.decode(
                v.m_new,
            );
        assert(y.row_scores[r][j] == x.row_scores[r][j]);
    }
}

proof fn lemma_idle_running(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        running_cell(ctx, x, t, i),
        ctx.plan.pcs.sum_shfl0_pc < x.th.pc < ctx.plan.pcs.pack_pc,
        output_row(ctx, y, t, i).valid(),
    ensures
        running_cell(ctx, y, t, i),
{
    lemma_rescaling_plan(ctx);
    let v = x.gt.o_tile[i];
    let a = output_row(ctx, x, t, i);
    let b = output_row(ctx, y, t, i);
    let f = Storage::F32;
    touch(tc_o_row(ctx, t, i));
    assert(same_window(ctx, x, y, t, i));
    lemma_idle_hit(ctx, x, y, t, i);
    lemma_acc_scores(ctx, x, y, t, i);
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
        if tile_mass_ok(a, v) {
            assert(f.decode(v.mass_next) >= 1real);
        }
    }
}

proof fn lemma_idle_outputs(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        idle_lane(ctx, x, y, t),
        rescaling_outputs(ctx, x, t),
        ctx.plan.pcs.pack_pc <= x.th.pc < ctx.plan.pcs.stage2_pc,
    ensures
        rescaling_outputs(ctx, y, t),
{
    lemma_rescaling_plan(ctx);

    let regs = &ctx.plan.regs;
    let gt = y.gt;
    let bc = ctx.geo().bc as nat;
    let f = Storage::F32;
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() implies {
        let tile = #[trigger] gt.o_tile[oi];
        let acc = gt.o_acc[oi];
        let rv = output_row(ctx, y, t, oi);
        let row = tc_o_row(ctx, t, oi);
        let r = 2 * tc_s_row_bit(oi);
        let m = if r == 0 {
            regs.m0
        } else {
            regs.m1
        };
        let l = if r == 0 {
            regs.l0
        } else {
            regs.l1
        };
        &&& tile.lo == (gt.iter * bc) as int && tile.hi == ((gt.iter + 1) * bc) as int
        &&& tc_bf16_tile_valid(rv, acc, tile)
        &&& tile.m_new == gt.o_tile[r].m_new && tile.m_new_ideal == gt.o_tile[r].m_new_ideal
        &&& tile.mass_next == gt.o_tile[r].mass_next && tile.p_bf16 == gt.o_tile[r].p_bf16
        &&& spec_current_f(y.th, m) == Ok(tile.m_new)
        &&& spec_current_f(y.th, l) == Ok(tile.mass_next)
        &&& spec_current_f(y.th, regs.o_regs@[oi]) == Ok(tile.num_rescaled)
        &&& ideal_reg(y.th, y.iv, m) == Some(tile.m_new_ideal)
        &&& ideal_reg(y.th, y.iv, l) == Some(rv.samples().fold(0, tile.hi, tile.m_new_ideal).mass)
        &&& ideal_reg(y.th, y.iv, regs.o_regs@[oi]) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        )
        &&& ((acc.mass_ge_one && f.decode(acc.m_word) == f.decode(tile.m_new)) || exists|j: int|
            tile.lo <= j < tile.hi && j <= row && f.decode(
                #[trigger] y.row_scores[row - ctx.q_cta_row0()][j],
            ) == f.decode(tile.m_new))
    } by {
        touch((x.gt.o_tile[oi], tc_o_row(ctx, t, oi)));
        assert(same_window(ctx, x, y, t, oi));
        lemma_idle_hit(ctx, x, y, t, oi);
        lemma_tile_scores(ctx, x, y, t, oi);
    }
}

pub proof fn lemma_idle_ex2(ctx: TcCtaCtx, x: RescalingLane, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, post, g),
        0 <= t < ctx.n_threads(),
        idle_lane(ctx, x, rescaling_lane(post, g, t), t),
        lane_ex2_ok(ctx, x, t),
    ensures
        tc_rescaling_ex2_ok(ctx, post, g, t),
{
    hide(running_cell);
    lemma_rescaling_plan(ctx);
    let y = rescaling_lane(post, g, t);
    let p = ctx.plan.pcs;
    if p.ex2_pc <= x.th.pc <= p.sum_shfl0_pc {
        lemma_idle_weight(ctx, x, y, t);
        return;
    }
    reveal(lane_ex2_ok);
    if p.sum_shfl0_pc < x.th.pc < p.pack_pc {
        assert(tc_th_loop_ok(ctx, post, g, t)) by {
            reveal(tc_inv_threads);
        }
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] running_cell(
            ctx,
            y,
            t,
            i,
        ) by {
            assert(running_cell(ctx, x, t, i));
            lemma_output_valid(ctx, post, g, t, i);
            lemma_idle_running(ctx, x, y, t, i);
        }
        assert(rescaled_registers(ctx, y, t));
    } else if p.pack_pc <= x.th.pc < p.stage2_pc {
        lemma_idle_outputs(ctx, x, y, t);
    }
}

} // verus!
