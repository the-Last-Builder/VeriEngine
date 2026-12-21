//! Reusable KV ring-slot TMA load readiness & preservation lemmas shared by
//! both prologue prefetch (`ep == 0`) and loop prefetch (`ep > 0`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_issue::*;
pub use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Pre-condition that slot `info.si` is ready to issue tile `info` (`Empty` or `Filling`).
pub open spec fn tc_kv_slot_pre(g: TcCtaGhost, info: TcKvIssue) -> bool {
    (info.issued() == 0 && g.slots[info.si as int] == (TcSlotPhase::Empty { ep: info.ep })) || (
    info.issued() > 0 && g.slots[info.si as int] == (TcSlotPhase::Filling {
        ep: info.ep,
        iter: info.iter,
        issued: info.issued(),
        expect_done: false,
    }))
}

/// Leader reuse visibility & observation precondition when starting a new epoch (`issued == 0, ep > 0`).
pub open spec fn tc_kv_reuse_ready(ctx: TcCtaCtx, pre: CtaState, info: TcKvIssue) -> bool {
    info.issued() == 0 && info.ep > 0 ==> {
        let em = ctx.empty_bar_addr(info.si);
        let fm = ctx.full_bar_addr(info.si);
        let prev = (info.ep - 1) as nat;
        &&& pre.barrier_phase_vclock.dom().contains((em, prev))
        &&& (forall|u: int|
            0 <= u < ctx.n_threads() ==> #[trigger] pre.vclock[0][u] >= pre.barrier_phase_vclock[(
                em,
                prev,
            )][u])
        &&& tma_has_acquired(pre.tma_acquired[0], fm, prev)
        &&& pre.barriers[em].observed
    }
}

/// Pending issue leaves all higher numbered half-tiles writable.
pub(super) proof fn lemma_unissued_byte(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    info: TcKvIssue,
    d: int,
    a: int,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, st, g),
        tc_kv_slot_pre(g, info),
        info.si < ctx.geo().stages,
        0 <= d < ctx.geo().d_halves,
        ({
            let k = ctx.k_slot_addr(info.si, d);
            let v = ctx.v_slot_addr(info.si, d);
            let hb = ctx.geo().kv_half_bytes as int;
            (k <= a < k + hb && 2 * d >= info.issued()) || (v <= a < v + hb && 2 * d + 1
                >= info.issued())
        }),
    ensures
        tc_slot_empty_byte_ok(ctx, st, info.si, info.ep, a),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_slot_empty_byte_ok);
    let geo = ctx.geo();
    let si = info.si;
    let k = ctx.k_slot_addr(si, d);
    let v = ctx.v_slot_addr(si, d);
    let hb = geo.kv_half_bytes as int;
    lemma_kv_offsets(ctx, si, d);
    reveal(tc_inv_smem);
    match g.slots[si as int] {
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            assert(k0 <= a < k0 + 2 * geo.kv_tile_bytes);
            assert(forall|b: int|
                k0 <= b < k0 + 2 * geo.kv_tile_bytes ==> #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    st,
                    si,
                    ep,
                    b,
                ));
            assert(tc_slot_empty_byte_ok(ctx, st, si, ep, a));
        },
        TcSlotPhase::Filling { ep, issued, .. } => {
            assert(issued == info.issued() && ep == info.ep);
            if k <= a < k + hb && 2 * d >= issued {
                assert(forall|b: int|
                    k <= b < k + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, b));
            } else {
                assert(v <= a < v + hb && 2 * d + 1 >= issued);
                assert(forall|b: int|
                    v <= b < v + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, b));
            }
            assert(tc_slot_empty_byte_ok(ctx, st, si, ep, a));
        },
        _ => {
            assert(false);
        },
    }
}

/// Prove all `TmaLoadG2S` readiness preconditions for KV tile `info` (`ep == 0` or `ep > 0`).
#[verifier::rlimit(25)]
pub proof fn lemma_kv_tma_load_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, info: TcKvIssue)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        info.si < ctx.geo().stages && info.iter < ctx.num_iters() && 0 <= info.dh
            < ctx.geo().d_halves as int,
        tc_c_slot(ctx.geo().stages as nat, info.iter) == info.si && info.iter / (
        ctx.geo().stages as nat) == info.ep,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        tc_kv_slot_pre(g, info) && tc_kv_reuse_ready(ctx, pre, info),
        pre.pending_stores.len() == 0,
    ensures
        ({
            let geo = ctx.geo();
            let ld = info.ld(ctx, pre);
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
            let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
            &&& ld.map_id < ctx.l.tensor_maps@.len()
            &&& tma_param_holds_map(
                &ctx.l,
                ctx.members()[0],
                ld.map_id,
                ctx.members()[0].params_u64[info.param_id(geo)] as int,
            )
            &&& readable_buffer(&ctx.s, m.buf_id as int)
            &&& tma_box_bytes(d, m.box_dims@, m.elem_strides@) == geo.kv_half_bytes as nat
            &&& tma_box_in_bounds(sh, ld.coords, m.box_dims@, m.elem_strides@)
            &&& smem_span_bound(&ctx.l, ctx.place(), ld.smem_addr, geo.kv_half_bytes as nat)
            &&& ld.smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
            &&& smem_free_of_pending_loads(
                pre.pending_loads,
                ld.smem_addr,
                geo.kv_half_bytes as nat,
            )
            &&& smem_free_of_unread_stores(
                pre.pending_stores,
                ld.smem_addr,
                geo.kv_half_bytes as nat,
            )
            &&& smem_free_of_pending_wgmma(
                pre.pending_wgmmas,
                ld.smem_addr,
                geo.kv_half_bytes as nat,
            )
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + (geo.kv_half_bytes as int)
                    ==> #[trigger] smem_byte_writable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
            &&& barrier_visible_to(pre, 0, ctx.full_bar_addr(info.si))
            &&& pre.barriers[ctx.full_bar_addr(info.si)].generation == info.ep
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    assert(cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_kv_slot_geom(ctx, info);
    let geo = ctx.geo();
    let sp = ctx.sp();
    let ld = info.ld(ctx, pre);
    let buf_id = if info.is_v {
        sp.v_buf
    } else {
        sp.k_buf
    };
    assert(tmap_4d_ok(&ctx.l, info.param_id(geo), ld.map_id, buf_id, geo.bc) && readable_buffer(
        &ctx.s,
        buf_id as int,
    ) && (buf_id as int) < ctx.s.domain.buffers@.len() && ctx.s.domain.buffers@[buf_id as int].dtype
        == Storage::Bf16 && buffer_shape(&ctx.s, &ctx.inp, buf_id as int) == seq![
        geo.batch as int,
        geo.kv_heads as int,
        geo.seq_len as int,
        geo.feat_dim as int,
    ]) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
        assert(buffer_shape(&ctx.s, &ctx.inp, buf_id as int) =~= seq![
            geo.batch as int,
            geo.kv_heads as int,
            geo.seq_len as int,
            geo.feat_dim as int,
        ]);
    }
    lemma_tmap_4d_facts(ctx, info.param_id(geo), ld.map_id, buf_id, geo.bc);
    lemma_prefetch_bound(ctx, info.iter as int);
    lemma_box_bounds(buffer_shape(&ctx.s, &ctx.inp, buf_id as int), ld.coords, geo.bc);
    assert(barrier_visible_to(pre, 0, ctx.full_bar_addr(info.si)) && pre.barriers[ctx.full_bar_addr(
        info.si,
    )].generation == info.ep && (info.ep > 0 ==> pre.barrier_phase_vclock.dom().contains(
        (ctx.empty_bar_addr(info.si), (info.ep - 1) as nat),
    ) && (forall|u: int|
        0 <= u < ctx.n_threads() ==> pre.vclock[0][u] >= pre.barrier_phase_vclock[(
            ctx.empty_bar_addr(info.si),
            (info.ep - 1) as nat,
        )][u]) && tma_has_acquired(
        pre.tma_acquired[0],
        ctx.full_bar_addr(info.si),
        (info.ep - 1) as nat,
    )) && (forall|mb: int| #[trigger]
        pre.barriers.dom().contains(mb) ==> mb == ctx.q_bar_addr() || exists|sj: nat|
            sj < geo.stages && (mb == ctx.full_bar_addr(sj) || mb == ctx.empty_bar_addr(sj)))) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, pre, g, 0) && tc_bar_slot_ok(ctx, pre, g, info.si));
    }
    lemma_kv_free(ctx, pre, g, info);
    lemma_geo_byte_sizes(ctx);
    assert(smem_free_of_pending_wgmma(pre.pending_wgmmas, ld.smem_addr, geo.kv_half_bytes as nat))
        by {
        reveal(tc_inv_pending);
        assert forall|pi: int, r: int|
            0 <= pi < pre.pending_wgmmas.len()
                && #[trigger] pre.pending_wgmmas[pi].smem_rows.contains(r) implies !spans_overlap(
            r,
            16nat,
            ld.smem_addr,
            geo.kv_half_bytes as nat,
        ) by {
            let pw = pre.pending_wgmmas[pi];
            assert(tc_pending_wgmma_ok(ctx, g, pw));
            if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                let cs = choose|cs: nat|
                    cs < geo.stages && g.slots[cs as int] is Readable && (forall|r: int| #[trigger]
                        pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(pw.warpgroup as int) <= r
                            && r + 16 <= ctx.q_wg_smem_base(pw.warpgroup as int) + (
                        geo.q_wg_bytes as int)) || (ctx.k_slot_addr(cs, 0) <= r && r + 16
                            <= ctx.k_slot_addr(cs, 0) + (geo.kv_tile_bytes as int)));
                assert(cs != info.si);
                lemma_slots_separate(ctx, cs, info.si);
                lemma_q_tile_geom(ctx, pw.warpgroup as int, (geo.d_halves - 1) as int);
                assert(ctx.q_wg_smem_base(pw.warpgroup as int) + geo.q_wg_bytes <= ctx.arena_base()
                    + geo.q_bytes);
            }
        }
    }
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + (
        geo.kv_half_bytes as int) implies #[trigger] smem_byte_writable(
        pre.vclock[0],
        pre.tma_acquired[0],
        pre,
        a,
        true,
    ) by {
        lemma_unissued_byte(ctx, pre, g, info, info.dh, a);
        assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb
            + 8) by {
            if mb != ctx.q_bar_addr() {
                let sj = choose|sj: nat|
                    sj < geo.stages && (mb == ctx.full_bar_addr(sj) || mb == ctx.empty_bar_addr(
                        sj,
                    ));
                assert(!spans_overlap(
                    ctx.arena_base(),
                    geo.arena_bytes as nat,
                    ctx.full_bar_addr(sj),
                    8,
                ) && !spans_overlap(
                    ctx.arena_base(),
                    geo.arena_bytes as nat,
                    ctx.empty_bar_addr(sj),
                    8,
                ));
            }
        }
    }
}

/// Preserve clauses 1..5 across a KV-tile `TmaLoadG2S` step on thread 0.
pub proof fn lemma_kv_tma_load_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    info: TcKvIssue,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        info.si < ctx.geo().stages && info.iter < ctx.num_iters() && 0 <= info.dh
            < ctx.geo().d_halves as int,
        tc_c_slot(ctx.geo().stages as nat, info.iter) == info.si && info.iter / (
        ctx.geo().stages as nat) == info.ep,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        pre.threads[0].pc + 1 < ctx.plan.pcs.loop_exit_pc as nat,
        (pre.threads[0].pc < ctx.pm.loop_hdr_pc as nat) == (pre.threads[0].pc + 1
            < ctx.pm.loop_hdr_pc as nat),
        (pre.threads[0].pc + 1 > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[0].pc
            > ctx.plan.lp.vt_bar_post_pc as nat),
        (pre.threads[0].pc + 1 >= ctx.plan.lp.vt_start_pc as nat && pre.threads[0].pc + 1
            < ctx.plan.lp.vt_fence_pc as nat) == (pre.threads[0].pc
            >= ctx.plan.lp.vt_start_pc as nat && pre.threads[0].pc
            < ctx.plan.lp.vt_fence_pc as nat),
        tc_kv_slot_pre(g, info) && tc_kv_reuse_ready(ctx, pre, info),
        post == (CtaState {
            threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
            pending_loads: pre.pending_loads.push(info.ld(ctx, pre)),
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            ..pre
        }),
        post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len(),
        pre.pending_stores.len() == 0,
        tc_bar_epoch_of(ctx, g.th[0].iter, pre.threads[0].pc + 1) == tc_bar_epoch_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Block) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Block,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warp) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Warp,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warpgroup)
            == tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc, CollectiveScope::Warpgroup),
    ensures
        g2 == (TcCtaGhost {
            slots: g.slots.update(
                info.si as int,
                TcSlotPhase::Filling {
                    ep: info.ep,
                    iter: info.iter,
                    issued: info.issued() + 1,
                    expect_done: false,
                },
            ),
            ..g
        }),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    // Once output reuse begins, the pending invariant requires an empty load queue.
    assert(!(g.q_phase is ReusedForO));
    super::cta_tma_update::lemma_kv_load_update(ctx, pre, post, g, info)
}

} // verus!
