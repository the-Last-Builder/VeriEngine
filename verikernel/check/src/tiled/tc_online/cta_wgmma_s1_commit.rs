//! Pending groups and transpose initialization at Stage-1 commit.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_s1_commit_pending_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi,
        ctx.geo().n_wgs == 2 ==> g2.vt == g.vt,
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == s1_commit_pc(
                ctx,
            ) as nat,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group,
        post.pending_wgmmas == Seq::new(
            pre.pending_wgmmas.len(),
            |i: int|
                if pre.pending_wgmmas[i].warpgroup == wg as nat
                    && pre.pending_wgmmas[i].group_id is None {
                    PendingWgmma {
                        group_id: Some(pre.next_wgmma_group[wg]),
                        ..pre.pending_wgmmas[i]
                    }
                } else {
                    pre.pending_wgmmas[i]
                },
        ),
    ensures
        tc_inv_pending(ctx, post, g2),
{
    hide(tc_hopper_vt_ok);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_regs_disjoint(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    reveal(tc_wgmma_local_inv);
    let geo = ctx.geo();
    lemma_hopper_ctx_basics(ctx);
    assert(g.q_phase is Ready) by {
        reveal(tc_inv_threads);
        touch(pre.threads[128 * wg + 0]);
        assert(tc_th_persist_ok(ctx, pre, g, 128 * wg));
    }
    assert(pre.pending_stores.len() == 0) by {
        if pre.pending_stores.len() > 0 {
            touch(pre.pending_stores[0]);
        }
    }
    let p_c = s1_commit_pc(ctx) as nat;
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
        ctx,
        g2,
        #[trigger] post.pending_loads[i],
    ) by {
        assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
    }
    assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
        ctx,
        g2,
        #[trigger] post.pending_wgmmas[pi],
    ) by {
        let p0 = pre.pending_wgmmas[pi];
        let pw = post.pending_wgmmas[pi];
        assert(tc_pending_wgmma_ok(ctx, g, p0));
        if p0.warpgroup == wg as nat {
            touch(pre.threads[128 * wg + 0]);
            lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, pi);
            let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
            let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == p0;
            let wgc = tc_wgmma_ops_per_iter(geo);
            let iter = g.th[128 * wg].iter;
            let sub0 = tc_wg_sub_epoch(ctx, p_c);
            assert((iter as int) * (wgc as int) == (wgc as int) * (iter as int))
                by (nonlinear_arith);
            lemma_mod_multiples_vanish(iter as int, sub0 as int, wgc as int);
            lemma_small_mod(sub0, wgc);
            assert(tc_hopper_wg_ok(ctx, pre, g, wg));
            touch(wgp[k]);
            lemma_regf32_seq_set_contains(ctx.plan.lp.s_regs@, 0);
            assert(p0.d_reg_ids != regf32_seq_set(ctx.plan.regs.o_regs@)) by {
                reveal(tc_regs_disjoint);
                if p0.d_reg_ids == regf32_seq_set(ctx.plan.regs.o_regs@) {
                    let oi = lemma_regf32_seq_set_in(
                        ctx.plan.regs.o_regs@,
                        ctx.plan.lp.s_regs@[0].id,
                    );
                    touch(ctx.plan.regs.o_regs@[oi]);
                    touch(ctx.plan.lp.s_regs@[0]);
                }
            }
            let cs = choose|cs: nat|
                cs < geo.stages && g.slots[cs as int] is Readable && (forall|r: int| #[trigger]
                    p0.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(wg) <= r && r + 16
                        <= ctx.q_wg_smem_base(wg) + (geo.q_wg_bytes as int)) || (ctx.k_slot_addr(
                        cs,
                        0,
                    ) <= r && r + 16 <= ctx.k_slot_addr(cs, 0) + (geo.kv_tile_bytes as int)));
            assert(cs < geo.stages && g2.slots[cs as int] is Readable && pw.smem_rows
                == p0.smem_rows);
        } else {
            assert(pw == p0);
        }
    }
}

pub(super) proof fn lemma_s1_commit_nwg1_vt(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        ctx.geo().n_wgs == 1,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_smem(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi && g2.th == g.th,
        g2.vt == (TcVtGhost {
            iter: g.th[0].iter,
            warps_done: Seq::new(4nat, |_: int| 0nat),
            fenced: Seq::new(128nat, |_: int| false),
            ready: false,
        }),
        forall|t: int|
            0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == s1_commit_pc(ctx) as nat
                && g.th[t].iter == g.th[0].iter && post.threads[t] == spec_with_pc(
                pre.threads[t],
                s1_commit_pc(ctx) as nat + 1,
            ),
        post.bar_epoch == pre.bar_epoch && post.barriers == pre.barriers,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        forall|t: int, u: int|
            0 <= t < 128 && 0 <= u < 128 ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int|
            0 <= t < 128 && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_smem(ctx, post, g2),
        tc_hopper_global_ok(ctx, post, g2),
        tc_hopper_vt_ok(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    hide(tc_hopper_wg_ok);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    let geo = ctx.geo();
    assert forall|t: int, a: int|
        0 <= t < 128 && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int)
            * 128 implies #[trigger] smem_byte_writable(
        post.vclock[t],
        post.tma_acquired[t],
        post,
        a,
        false,
    ) by {
        assert(!(exists|u: int|
            0 <= u < 128 && ctx.plan.lp.vt_start_pc as nat <= (#[trigger] pre.threads[u]).pc
                <= ctx.plan.lp.wgmma_wait_s2_pc as nat)) by {
            assert forall|u: int| 0 <= u < 128 implies !(ctx.plan.lp.vt_start_pc as nat <= (
            #[trigger] pre.threads[u]).pc <= ctx.plan.lp.wgmma_wait_s2_pc as nat) by {
                assert(pre.threads[u].pc == s1_commit_pc(ctx) as nat);
            }
        }
        assert(smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false));
        lemma_smem_byte_rw_mono(pre, post, t, a, false);
    }
    lemma_hopper_smem_vt_reset(ctx, pre, post, g, g2);
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert(post.threads[0].pc == ctx.plan.lp.vt_start_pc as nat);
        assert forall|t: int| 0 <= t < 128 implies ((#[trigger] post.threads[t]).pc
            < ctx.plan.pcs.loop_exit_pc as nat) == (pre.threads[t].pc
            < ctx.plan.pcs.loop_exit_pc as nat) by {
            assert(pre.threads[t].pc == s1_commit_pc(ctx) as nat);
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g2)) by {
        touch(pre.threads[0]);
        assert(pre.threads[0].pc == s1_commit_pc(ctx) as nat && post.threads[0].pc
            == ctx.plan.lp.vt_start_pc as nat);
        assert(vt_strip_pc(ctx, 0) > ctx.plan.lp.vt_start_pc as int);
        assert forall|t: int| 0 <= t < 128 implies {
            let th = #[trigger] post.threads[t];
            let cs = tc_c_slot(geo.stages as nat, g2.vt.iter);
            &&& th.pc == ctx.plan.lp.vt_start_pc as nat
            &&& g2.th[t].iter == g2.vt.iter && !g2.vt.fenced[t]
            &&& tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, 0)
            &&& tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, 1)
        } by {
            touch(pre.threads[t]);
        }
        assert forall|gw: int| 0 <= gw < 4 implies (#[trigger] g2.vt.warps_done[gw]) == 0nat
            && tc_vt_warp_epoch_of(ctx, post.threads[32 * gw].pc) == 0nat && (forall|l: int|
            0 <= l < 32 ==> tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw + l]).pc)
                == 0nat) by {
            touch(pre.threads[32 * gw]);
            assert(post.threads[32 * gw].pc == ctx.plan.lp.vt_start_pc as nat);
            assert forall|l: int| 0 <= l < 32 implies tc_vt_warp_epoch_of(
                ctx,
                (#[trigger] post.threads[32 * gw + l]).pc,
            ) == 0nat by {
                touch(pre.threads[32 * gw + l]);
                assert(post.threads[32 * gw + l].pc == ctx.plan.lp.vt_start_pc as nat);
            }
        }
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
            let gw = (d / 16) / tc_vt_spw(geo);
            g2.vt.warps_done[gw] == 0nat && !post.smem_unpublished_generic.dom().contains(
                tc_swz_half_addr(ctx.vt_base(), d, j),
            ) && !post.smem_unpublished_generic.dom().contains(
                tc_swz_half_addr(ctx.vt_base(), d, j) + 1,
            )
        } by {
            lemma_vt_cell_in_span(ctx, d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            assert(0 <= gw < 4 && g2.vt.warps_done[gw] == 0nat);
        }
    }
}

} // verus!
