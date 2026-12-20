//! Control and register effects of the symbolic prologue.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_ring_frame::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

pub open spec fn tc_prologue_effect(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
) -> bool {
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    let hdr = ctx.pm.loop_hdr_pc;
    &&& b <= hdr
    &&& (b == hdr ==> b == a + 1 && h.slots == g.slots)
    &&& h.vt == g.vt && h.epi == g.epi && h.row_scores == g.row_scores
    &&& (h.q_phase != g.q_phase ==> !(h.q_phase is ReusedForO) && (h.q_phase is Filling
        ==> h.q_phase->Filling_issued <= 4))
    &&& (t != 0 ==> h.slots == g.slots)
    &&& (forall|s: nat|
        s < ctx.geo().stages ==> tc_slot_frame(
            #[trigger] g.slots[s as int],
            h.slots[s as int],
            true,
        ))
    &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> (#[trigger] h.th[u]) == g.th[u])
    &&& h.th[t].iter == g.th[t].iter && h.th[t].slot_laps == g.th[t].slot_laps && h.th[t].empty_laps
        == g.th[t].empty_laps
    &&& (h.th[t].o_acc == g.th[t].o_acc || (b == hdr && h.th[t].iter == 0 && tc_initial_max(
        ctx,
        h.th[t],
    )))
}

pub open spec fn tc_initial_max(ctx: TcCtaCtx, gt: TcThreadGhost) -> bool {
    forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> (#[trigger] gt.o_acc[i]).m_word == 0xc180_0000
            && gt.o_acc[i].m_ideal == Cut::point(-16real)
}

} // verus!
