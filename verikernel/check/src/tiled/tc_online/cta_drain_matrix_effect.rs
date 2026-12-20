//! Ghost updates made by matrix instructions, including the final barrier arrival.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_s2_arr_th::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_history::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_arrival(ctx: TcCtaCtx, g: TcCtaGhost, h: TcCtaGhost, t: int) -> bool {
    let s = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    match g.slots[s as int] {
        TcSlotPhase::Readable { ep, iter, arrived } => {
            let arr = arrived.update(t, true);
            let slot = if tc_unarrived_count(arr) == 0 {
                TcSlotPhase::Empty { ep: ep + 1 }
            } else {
                TcSlotPhase::Readable { ep, iter, arrived: arr }
            };
            &&& arrived.len() == ctx.n_threads() && !arrived[t] && iter == g.th[t].iter
            &&& h.slots == g.slots.update(s as int, slot)
        },
        _ => false,
    }
}

pub open spec fn tc_retired(ctx: TcCtaCtx, g: TcCtaGhost, h: TcCtaGhost, t: int) -> bool {
    forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> {
            let x = g.th[t];
            let out = #[trigger] h.th[t].o_acc[i];
            let row = tc_o_row(ctx, t, i);
            let rv = ctx.row_vecs(row, tc_o_col(ctx, t, i), g.row_scores[row - ctx.q_cta_row0()]);
            &&& out.m_word == x.o_tile[i].m_new && out.m_ideal == x.o_tile[i].m_new_ideal
            &&& if ctx.geo().backend == TcBackend::MmaSync {
                out.mass_ge_one == mma_next_acc(rv, x.o_acc[i], x.o_tile[i]).mass_ge_one
            } else {
                out.mass_ge_one == tile_score_hit(ctx, g, t, i)
            }
        }
}

pub open spec fn tc_product(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    h: TcCtaGhost,
    r: (int, int),
    finish: bool,
) -> bool {
    &&& h.q_phase == g.q_phase && h.epi == g.epi && h.row_scores == g.row_scores
    &&& forall|u: int|
        0 <= u < ctx.n_threads() ==> {
            let x = g.th[u];
            let y = #[trigger] h.th[u];
            if r.0 <= u < r.0 + r.1 {
                &&& x.iter == y.iter && x.slot_laps == y.slot_laps && x.empty_laps == y.empty_laps
                &&& x.p_bf16 == y.p_bf16
                &&& x.o_tile == y.o_tile || tc_tile_frame(ctx, x, y)
                &&& if finish {
                    tc_retired(ctx, g, h, u)
                } else {
                    x.o_acc == y.o_acc
                }
            } else {
                x == y
            }
        }
}

pub open spec fn tc_matrix_effect(
    ctx: TcCtaCtx,
    g: TcCtaGhost,
    h: TcCtaGhost,
    r: (int, int),
    pc: nat,
) -> bool {
    &&& tc_product(ctx, g, h, r, pc + 1 == ctx.plan.pcs.advance_pc)
    &&& (h.vt.iter != g.vt.iter ==> h.vt.iter == g.th[0].iter && r.0 == 0)
    &&& (h.vt.ready && !g.vt.ready ==> r.0 == 0)
    &&& if pc == ctx.plan.pcs.arrive_ce_pc {
        r.1 == 1 && tc_arrival(ctx, g, h, r.0) && h.vt == g.vt
    } else {
        h.slots == g.slots
    }
}

} // verus!
