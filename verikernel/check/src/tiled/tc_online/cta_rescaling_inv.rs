//! Warp phases and the shared invariant from score scaling to Stage-2 entry.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_init::*;
pub use super::cta_rescaling_bands::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scores::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// 8-phase warp-collective synchronization counter across the 8 `ShflSyncBflyF32`
/// instructions (`max_shfl0`, `max_shfl0+2`, `max_shfl1`, `max_shfl1+2`,
/// `sum_shfl0`, `sum_shfl0+2`, `sum_shfl1`, `sum_shfl1+2`).
pub open spec fn tc_warp_phase(pcs: TcPcs, iter: nat, pc: nat) -> nat {
    if pc < pcs.loop_hdr_pc as nat {
        0nat
    } else if pc >= pcs.loop_exit_pc as nat {
        8 * iter
    } else if pc <= pcs.max_shfl0_pc as nat {
        8 * iter
    } else if pc <= (pcs.max_shfl0_pc + 2) as nat {
        8 * iter + 1
    } else if pc <= pcs.max_shfl1_pc as nat {
        8 * iter + 2
    } else if pc <= (pcs.max_shfl1_pc + 2) as nat {
        8 * iter + 3
    } else if pc <= pcs.sum_shfl0_pc as nat {
        8 * iter + 4
    } else if pc <= (pcs.sum_shfl0_pc + 2) as nat {
        8 * iter + 5
    } else if pc <= pcs.sum_shfl1_pc as nat {
        8 * iter + 6
    } else if pc <= (pcs.sum_shfl1_pc + 2) as nat {
        8 * iter + 7
    } else {
        8 * (iter + 1)
    }
}

/// Top-level opaque rescaling local invariant.
#[verifier::opaque]
pub open spec fn tc_rescaling_local_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let pcs = ctx.plan.pcs;
    &&& rescaling_history(ctx, st, g)
    &&& (forall|gw: int, lane: int|
        0 <= gw < (n / 32) as int && 0 <= lane < 32 ==> tc_warp_phase(
            pcs,
            g.th[32 * gw + lane].iter,
            (#[trigger] st.threads[32 * gw + lane]).pc,
        ) == tc_warp_phase(pcs, g.th[32 * gw].iter, st.threads[32 * gw].pc))
    &&& (forall|t: int|
        0 <= t < n ==> #[trigger] tc_rescaling_s1_ok(ctx, st, g, t) && tc_rescaling_max_ok(
            ctx,
            st,
            g,
            t,
        ) && tc_rescaling_ex2_ok(ctx, st, g, t))
}

/// Initial state satisfies `tc_rescaling_local_inv`.
pub proof fn lemma_rescaling_local_init(ctx: TcCtaCtx, g0: TcCtaGhost)
    requires
        ctx.wf(),
        g0 == tc_initial_ghost(ctx, g0.row_scores),
    ensures
        tc_rescaling_local_inv(ctx, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    lemma_history_init(ctx, g0);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] g0.th[t]).iter == 0 by {}
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_rescaling_plan(ctx);
    reveal(lane_s1_ok);
    reveal(lane_max_ok);
    reveal(lane_ex2_ok);
    reveal(tc_rescaling_local_inv);
}

/// Both running maxima are visible once a lane has completed the second maximum.
pub proof fn lemma_rescaling_group_agreement(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.rescale_pc + 1 < st.threads[t].pc < ctx.plan.pcs.advance_pc,
    ensures
        forall|k: int|
            0 <= k < 4 ==> {
                let u = 4 * (t / 4) + k;
                let pc = (#[trigger] st.threads[4 * (t / 4) + k]).pc;
                ctx.plan.pcs.rescale_pc + 1 < pc < ctx.plan.pcs.advance_pc ==> {
                    &&& g.th[t].iter == g.th[u].iter
                    &&& g.th[u].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
                    &&& g.th[u].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
                    &&& (ctx.plan.pcs.sum_shfl0_pc < pc && ctx.plan.pcs.sum_shfl0_pc
                        < st.threads[t].pc ==> {
                        &&& g.th[u].o_tile[0].p_bf16 == g.th[t].o_tile[0].p_bf16
                        &&& g.th[u].o_tile[2].p_bf16 == g.th[t].o_tile[2].p_bf16
                    })
                }
            },
{
    lemma_prologue_geo_facts(ctx);
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    assert forall|k: int| 0 <= k < 4 implies {
        let u = 4 * (t / 4) + k;
        let pc = (#[trigger] st.threads[4 * (t / 4) + k]).pc;
        ctx.plan.pcs.rescale_pc + 1 < pc < ctx.plan.pcs.advance_pc ==> {
            &&& g.th[t].iter == g.th[u].iter
            &&& g.th[u].o_tile[0].m_new_ideal == g.th[t].o_tile[0].m_new_ideal
            &&& g.th[u].o_tile[2].m_new_ideal == g.th[t].o_tile[2].m_new_ideal
            &&& packed_peers(ctx, st, g, t, u)
        }
    } by {
        let u = 4 * (t / 4) + k;
        if ctx.plan.pcs.rescale_pc + 1 < st.threads[u].pc < ctx.plan.pcs.advance_pc {
            lemma_rescaling_plan(ctx);
            assert(t / 32 == u / 32);
            lemma_rescaling_same_phase(ctx, st, g, t, u);
            assert(g.th[t].iter == g.th[u].iter);
            lemma_new_max_agreement(ctx, st, g, t, u);
            assert(packed_peers(ctx, st, g, t, u));
        }
    }
}

/// Match a packed score fragment to any output column on the same live row.
pub proof fn lemma_rescaling_stage2_rows(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
    u: int,
    cell: (int, int),
)
    requires
        ctx.wf(),
        tc_rescaling_local_inv(ctx, st, g),
        0 <= t < ctx.n_threads(),
        0 <= u < ctx.n_threads(),
        0 <= cell.0 < ctx.geo().s_reg_count(),
        0 <= cell.1 < ctx.geo().o_reg_count(),
        ctx.plan.pcs.stage2_pc <= st.threads[t].pc < ctx.plan.pcs.advance_pc,
        ctx.plan.pcs.stage2_pc <= st.threads[u].pc < ctx.plan.pcs.advance_pc,
        tc_o_row(ctx, t, cell.0) == tc_o_row(ctx, u, cell.1),
    ensures
        g.th[t].p_bf16[cell.0] == g.th[u].o_tile[cell.1].p_bf16[tc_s_col(ctx, t, cell.0)],
        g.th[t].o_tile[2 * tc_s_row_bit(cell.0)].m_new_ideal == g.th[u].o_tile[cell.1].m_new_ideal,
{
    lemma_rescaling_plan(ctx);
    lemma_same_row_group(ctx, t, u, cell.0, cell.1);
    lemma_rescaling_same_phase(ctx, st, g, t, u);
    assert(g.th[t].iter == g.th[u].iter);
    reveal(tc_rescaling_local_inv);
    reveal(rescaling_history);
    lemma_new_max_agreement(ctx, st, g, t, u);
    assert(packed_peers(ctx, st, g, u, t));
    assert(mass_witness(ctx, st, g, u, cell.1));
    assert(lane_weights_match(ctx, g.th[t], t));
    if tc_s_row_bit(cell.0) == 0 {
    } else {
    }
}

} // verus!
