//! Readable slot and shared-memory state at empty-barrier arrival.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_arrive::*;
use super::cta_wgmma_clocks::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_arrival_slot(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        ({
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            hopper_slot(ctx, post, cs, g2.slots[cs as int])
        }),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    let arrived = g.slots[cs as int]->Readable_arrived;
    let last_arr = pre.barriers[em].pending == 1;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    reveal(tc_inv_smem);
    assert(g.slots[cs as int] == (TcSlotPhase::Readable { ep, iter, arrived }));
    assert forall|dh: int|
        #![trigger tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep)]
        0 <= dh < geo.d_halves as int implies tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep)
        && tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, ep) by {
        touch(
            tc_kv_tile_ok(
                ctx,
                pre,
                cs,
                dh,
                false,
                g.slots[cs as int]->Readable_iter,
                g.slots[cs as int]->Readable_ep,
            ),
        );
    }
    let k0 = ctx.k_slot_addr(cs, 0);
    let span = (2 * geo.kv_tile_bytes) as int;
    touch(g.slots[cs as int]);
    assert(tc_slot_readable_reads_ok(ctx, pre, cs, ep, arrived));
    let key = (em, ep);
    assert(post.barrier_phase_vclock.dom().contains(key) && post.barrier_phase_vclock[key].len()
        == n);
    assert forall|u: int| 0 <= u < n implies #[trigger] post.barrier_phase_vclock[key][u]
        >= pre.vclock[t][u] && (pre.barrier_phase_vclock.dom().contains(key)
        ==> post.barrier_phase_vclock[key][u] >= pre.barrier_phase_vclock[key][u]) by {}
    if last_arr {
        assert forall|a: int| k0 <= a < k0 + span implies #[trigger] tc_slot_empty_byte_ok(
            ctx,
            post,
            cs,
            ep + 1,
            a,
        ) by {
            let dh: int = if a < k0 + (geo.kv_tile_bytes as int) {
                (a - k0) / 8192
            } else {
                (a - k0 - (geo.kv_tile_bytes as int)) / 8192
            };
            let is_v = a >= k0 + (geo.kv_tile_bytes as int);
            touch(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep));
            assert(0 <= dh < geo.d_halves as int && tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep)
                && tc_kv_tile_ok(ctx, pre, cs, dh, true, iter, ep));
            assert(tc_kv_tile_base(ctx, cs, dh, is_v) <= a < tc_kv_tile_base(ctx, cs, dh, is_v)
                + 8192);
            assert(pre.smem.dom().contains(a));
            if post.smem_last_reads.dom().contains(a) {
                assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies (
                r as int) < n && post.barrier_phase_vclock[(em, ep)][r as int]
                    >= post.smem_last_reads[a][r] by {
                    assert(pre.smem_last_reads.dom().contains(a)
                        && pre.smem_last_reads[a].dom().contains(r));
                    assert(tc_slot_readable_reads_ok(ctx, pre, cs, ep, arrived));
                    if r != t {
                        assert(arrived[r as int]);
                    }
                }
            }
        }
    } else {
        assert(tc_slot_readable_reads_ok(ctx, post, cs, ep, arrived.update(t, true))) by {
            assert forall|a: int|
                k0 <= a < k0 + span && #[trigger] post.smem_last_reads.dom().contains(
                    a,
                ) implies forall|r: nat| #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && (if arrived.update(
                    t,
                    true,
                )[r as int] {
                    post.barrier_phase_vclock.dom().contains((em, ep))
                        && post.barrier_phase_vclock[(em, ep)].len() == n
                        && post.barrier_phase_vclock[(em, ep)][r as int]
                        >= post.smem_last_reads[a][r]
                } else {
                    post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                }) by {
                assert(pre.smem_last_reads.dom().contains(a));
            }
        }
    }
    if !last_arr {
        assert forall|dh: int| 0 <= dh < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
            ctx,
            post,
            cs,
            dh,
            false,
            iter,
            ep,
        ) && tc_kv_tile_ok(ctx, post, cs, dh, true, iter, ep) by {
            touch(tc_kv_tile_ok(ctx, pre, cs, dh, false, iter, ep));
            lemma_kv_tile_ok_eq(ctx, pre, post, cs, (dh, false), (iter, ep));
            lemma_kv_tile_ok_eq(ctx, pre, post, cs, (dh, true), (iter, ep));
        }
    }
}

pub proof fn lemma_arrival_smem(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        pre.threads[t].pc == ctx.plan.pcs.arrive_ce_pc as nat,
        hopper_arrival(ctx, pre, post, g, g2, t),
        hopper_phase_clocks(pre, ctx.n_threads()),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_past_bar0(ctx, pre, g, t);
    reveal(hopper_arrival);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.arrive_ce_pc as nat;
    let iter = g.th[t].iter;
    let cs = tc_c_slot(geo.stages as nat, iter);
    let em = ctx.empty_bar_addr(cs);
    let ep = g.slots[cs as int]->Readable_ep;
    touch(pre.barrier_phase_vclock.dom().contains((em, ep)));
    assert(pre.barriers.dom().contains(em)) by {
        reveal(tc_inv_barriers);
        touch(ctx.full_bar_addr(cs));
    }
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(cta_state_shapes(pre, n) && cta_state_shapes(post, n) && g.slots.len() == geo.stages)
        by {
        reveal(tc_inv_shapes);
    }
    assert(cs < geo.stages && g.slots[cs as int] is Readable);
    assert forall|u: int, v: int| 0 <= u < n && 0 <= v < n implies post.vclock[u][v]
        >= pre.vclock[u][v] by {}
    lemma_arrival_slot(ctx, pre, post, g, g2, t);
    assert(slot_clocks_preserved(ctx, pre, post, g)) by {
        assert(phase_clocks_mono(pre, post, n)) by {
            assert forall|key: (int, nat)| #[trigger]
                pre.barrier_phase_vclock.dom().contains(key) && pre.barrier_phase_vclock[key].len()
                    == n implies post.barrier_phase_vclock.dom().contains(key)
                && post.barrier_phase_vclock[key].len() == n && forall|r: int|
                0 <= r < n ==> #[trigger] post.barrier_phase_vclock[key][r]
                    >= pre.barrier_phase_vclock[key][r] by {
                if key == (em, ep) {
                }
            }
        }
        assert forall|si: nat|
            si < geo.stages && !((#[trigger] g.slots[si as int]) is Readable) implies forall|e: nat|
         #[trigger]
            post.barrier_phase_vclock[(ctx.empty_bar_addr(si), e)] == pre.barrier_phase_vclock[(
                ctx.empty_bar_addr(si),
                e,
            )] by {
            assert(si != cs && ctx.empty_bar_addr(si) != em);
        }
    }
    lemma_hopper_vclock_mono_smem(ctx, pre, post, g);
    lemma_smem_parts(ctx, post, g);
    lemma_smem_parts(ctx, post, g2);
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        reveal(tc_wgmma_local_inv);
        assert(tc_th_persist_ok(ctx, pre, g, t));
    }
    reveal(hopper_qkv_smem);
    assert forall|si: nat| si < geo.stages implies hopper_slot(
        ctx,
        post,
        si,
        #[trigger] g2.slots[si as int],
    ) by {
        touch(g.slots[si as int]);
        if si != cs {
            assert(g2.slots[si as int] == g.slots[si as int]);
        }
    }
    assert(hopper_qkv_smem(ctx, post, g2.q_phase, g2.epi, g2.slots));
    assert forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g2, d, j) by {
        assert(hopper_vt_cell(ctx, post, g, d, j));
    }
}

} // verus!
