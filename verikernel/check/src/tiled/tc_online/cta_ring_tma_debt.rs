//! A remaining byte count can be discharged in one bounded barrier change.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
use super::cta_ring_tma_layout::*;
use super::cta_tma_kv::*;
use super::cta_tma_pending::*;
use super::cta_tma_q::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_chunk_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
    ensures
        ({
            let ld = pre.pending_loads[0];
            let chunk = ld.remaining_bytes as u32;
            &&& 0 < chunk && chunk == ld.remaining_bytes
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_load_layout(ctx, pre, g, 0);
    let ld = pre.pending_loads[0];
    let mb = ld.mbar_addr;
    let geo = ctx.geo();
    lemma_pending_rem_pos_of_elem(pre.pending_loads, 0, mb);
    lemma_geo_byte_sizes(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let chunk = ld.remaining_bytes as u32;
    assert(g.q_phase is Filling ==> g.q_phase->Filling_issued <= 4) by {
        reveal(tc_ring_local_inv);
    }
    assert(phase::valid(pre.barriers[mb]) && -32768 <= pre.barriers[mb].debt - chunk <= 32768) by {
        reveal(tc_inv_barriers);
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat| si < geo.stages && mb == ctx.full_bar_addr(si);
            assert(tc_bar_slot_ok(ctx, pre, g, si));
            let issued = g.slots[si as int]->Filling_issued;
            assert(issued * (geo.kv_half_bytes as nat) <= 32768) by {
                assert(issued <= 4);
                vstd::arithmetic::mul::lemma_mul_inequality(
                    issued as int,
                    4,
                    geo.kv_half_bytes as int,
                );

            }
        }
    }
    assert(0 < chunk as nat && (chunk as nat) == ld.remaining_bytes && (chunk as nat) <= 8192
        && pre.barriers.dom().contains(mb) && pre.barriers[mb].generation == ld.generation
        && phase::change(pre.barriers[mb], phase::Change::Complete(chunk)) is Some) by {
        reveal(tc_inv_barriers);
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat| si < geo.stages && mb == ctx.full_bar_addr(si);
            assert(tc_bar_slot_ok(ctx, pre, g, si));
        }
    }
}

} // verus!
