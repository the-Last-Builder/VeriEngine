//! Isolated SMEM pending-load disjointness, byte-readability, swizzle-row,
//! `int_seq_set` membership, and leader TMA-acquire helpers for Blackwell `LdMatrixX4B16`.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_warp::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Construct the immutable `MmaWarpEnv` for a `TcCtaCtx`.
pub open spec fn mma_warp_env(ctx: TcCtaCtx) -> MmaWarpEnv {
    MmaWarpEnv {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        contexts: ctx.members(),
    }
}

/// Every member of `int_seq_set(xs)` occurs at some index `0 <= p < xs.len()`.
pub proof fn lemma_int_seq_set_contains(xs: Seq<int>, r: int)
    requires
        int_seq_set(xs).contains(r),
    ensures
        exists|p: int| 0 <= p < xs.len() && #[trigger] xs[p] == r,
    decreases xs.len(),
{
    if xs.len() > 0 {
        if xs.last() == r {
            assert(xs[xs.len() - 1] == r);
        } else {
            lemma_int_seq_set_contains(xs.drop_last(), r);
            let p = choose|p: int|
                0 <= p < xs.drop_last().len() && #[trigger] xs.drop_last()[p] == r;
            assert(xs[p] == r);
        }
    }
}

/// Swizzled `Xor128B` tile row bounds and intra-16-byte halfword address identity.
pub proof fn lemma_mma_tile_row_swz(base: int, rows: int, r_idx: int, c0: int)
    requires
        base >= 0 && base % 1024 == 0,
        rows == 32 || rows == 64,
        0 <= r_idx < rows,
        0 <= c0 && c0 % 8 == 0 && c0 + 8 <= 64,
    ensures
        ({
            let a = tc_swz_half_addr(base, r_idx, c0);
            &&& a % 16 == 0
            &&& base <= a && a + 16 <= base + rows * 128
            &&& (forall|c: int|
                0 <= c < 8 ==> (a + 2 * c) == #[trigger] tc_swz_half_addr(base, r_idx, c0 + c))
        }),
{
    lemma_swizzle_row_in_range(SwizzleKind::Xor128B, base, rows, 64, r_idx, c0);
    let lin = base + (r_idx * 64 + c0) * 2;
    assert forall|c: int| 0 <= c < 8 implies (tc_swz_half_addr(base, r_idx, c0) + 2 * c)
        == #[trigger] tc_swz_half_addr(base, r_idx, c0 + c) by {
        lemma_swizzle_intra16(SwizzleKind::Xor128B, lin, 2 * c);
    }
}

/// Project leader Q/KV phase and TMA-acquire facts from `tc_inv_barriers` + `tc_inv_threads`.
pub proof fn lemma_mma_leader_tma_acq(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, gw: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_threads(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= gw < 4,
        mma_in_s1(ctx.plan.pcs, pre.threads[32 * gw].pc) || (mma_in_s2(
            ctx.plan.pcs,
            pre.threads[32 * gw].pc,
        ) && pre.threads[32 * gw].pc < ctx.plan.pcs.arrive_ce_pc as nat),
    ensures
        ({
            let leader = 32 * gw;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[leader].iter);
            &&& g.q_phase is Ready
            &&& cs < ctx.geo().stages && g.slots[cs as int] is Readable
            &&& g.slots[cs as int]->Readable_iter == g.th[leader].iter
            &&& g.slots[cs as int]->Readable_ep == g.th[leader].iter / (ctx.geo().stages as nat)
            &&& tma_has_acquired(pre.tma_acquired[leader], ctx.q_bar_addr(), 0nat)
            &&& tma_has_acquired(
                pre.tma_acquired[leader],
                ctx.full_bar_addr(cs),
                g.slots[cs as int]->Readable_ep,
            )
        }),
{
    lemma_mma_ctx_facts(ctx);
    let leader = 32 * gw;
    let geo = ctx.geo();
    reveal(tc_inv_shapes);
    let cs = tc_c_slot(geo.stages as nat, g.th[leader].iter);
    assert(g.q_phase is Ready) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[leader].pc && pre.threads[leader].pc
            <= ctx.plan.pcs.epi_bar0_pc as nat);
    }
    assert(tc_th_persist_ok(ctx, pre, g, leader) && tc_th_loop_ok(ctx, pre, g, leader)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[leader].pc < ctx.lines().len());
    }
    reveal(tc_inv_barriers);
    assert(g.th[leader].q_waited && g.th[leader].slot_laps[cs as int] == g.th[leader].iter / (
    geo.stages as nat) + 1);
    assert(ctx.full_bar_addr(cs) == ctx.full_bar_addr(0) + 8 * (cs as int));
}

/// Isolated `smem_free_of_pending_loads` proof for a Q or active-slot KV row.
pub proof fn lemma_mma_row_free_of_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    cs: nat,
    in_q: bool,
    row_a: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_pending(ctx, pre, g),
        g.q_phase is Ready && g.slots.len() == ctx.geo().stages as nat && cs < ctx.geo().stages,
        g.slots[cs as int] is Readable,
        if in_q {
            ctx.arena_base() <= row_a && row_a + 16 <= ctx.arena_base() + (ctx.geo().q_bytes as int)
        } else {
            ctx.k_slot_addr(cs, 0) <= row_a && row_a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
            ctx.geo().kv_tile_bytes as int)
        },
    ensures
        smem_free_of_pending_loads(pre.pending_loads, row_a, 16),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_pending);
    let geo = ctx.geo();
    assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
        (#[trigger] pre.pending_loads[i]).smem_addr,
        pre.pending_loads[i].total_bytes,
        row_a,
        16,
    ) by {
        let pl = pre.pending_loads[i];
        assert(tc_pending_load_ok(ctx, g, pl));
        let si = choose|si: nat|
            si < geo.stages && g.slots[si as int] is Filling && pl.mbar_addr
                == #[trigger] ctx.full_bar_addr(si) && pl.total_bytes == geo.kv_half_bytes as nat
                && exists|dh: int|
                0 <= dh < geo.d_halves as int && (pl.smem_addr == ctx.k_slot_addr(si, dh)
                    || pl.smem_addr == ctx.v_slot_addr(si, dh));
        assert(si != cs);
        lemma_mma_slot_disjoint(ctx, si, cs);
    }
}

/// Isolated `smem_byte_readable` proof for a 16-byte row in the Ready Q span (ZERO `tc_cta_inv`).
pub proof fn lemma_mma_q_row_readable(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    row_a: int,
)
    requires
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_smem(ctx, pre, g),
        g.q_phase is Ready,
        0 <= gw < 4 && pre.vclock.len() == 128 && pre.tma_acquired.len() == 128,
        ctx.geo().n_wgs == 1 && (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2),
        ctx.q_tile_addr(0, 0) == ctx.arena_base() && ctx.q_tile_addr(0, 1) == ctx.arena_base()
            + 8192,
        ctx.geo().q_bytes == 8192 * ctx.geo().d_halves,
        ctx.arena_base() <= row_a && row_a + 16 <= ctx.arena_base() + (ctx.geo().q_bytes as int),
        tma_has_acquired(pre.tma_acquired[32 * gw], ctx.q_bar_addr(), 0nat),
    ensures
        ({
            let leader = 32 * gw;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            forall|a: int|
                row_a <= a < row_a + 16 ==> #[trigger] smem_byte_readable(
                    vc_w,
                    acq_w,
                    pre,
                    a,
                    false,
                )
        }),
{
    reveal(tc_inv_smem);
    let leader = 32 * gw;
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    lemma_tma_acq_join_ge(pre.tma_acquired, leader, leader + 32, leader, ctx.q_bar_addr(), 0nat);
    assert(tc_q_tile_ok(ctx, pre, 0, 0));
    if ctx.geo().d_halves == 2 {
        assert(tc_q_tile_ok(ctx, pre, 0, 1));
    }
    assert forall|a: int| row_a <= a < row_a + 16 implies #[trigger] smem_byte_readable(
        vc_w,
        acq_w,
        pre,
        a,
        false,
    ) by {
        assert(pre.smem.dom().contains(a));
    }
}

/// Isolated `smem_byte_readable` proof for a 16-byte row in Readable KV slot `cs` (ZERO `tc_cta_inv`).
pub proof fn lemma_mma_kv_row_readable(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    gw: int,
    cs: nat,
    row_a: int,
)
    requires
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_smem(ctx, pre, g),
        0 <= gw < 4 && pre.vclock.len() == 128 && pre.tma_acquired.len() == 128,
        g.slots.len() == ctx.geo().stages as nat && cs < ctx.geo().stages,
        g.slots[cs as int] is Readable,
        (ctx.geo().d_halves == 1 || ctx.geo().d_halves == 2) && ctx.geo().kv_half_bytes == 4096
            && ctx.geo().kv_tile_bytes == 4096 * ctx.geo().d_halves,
        ctx.v_slot_addr(cs, 0) == ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int),
        ctx.k_slot_addr(cs, 1) == ctx.k_slot_addr(cs, 0) + 4096,
        ctx.v_slot_addr(cs, 1) == ctx.v_slot_addr(cs, 0) + 4096,
        ctx.k_slot_addr(cs, 0) <= row_a && row_a + 16 <= ctx.k_slot_addr(cs, 0) + 2 * (
        ctx.geo().kv_tile_bytes as int),
        tma_has_acquired(
            pre.tma_acquired[32 * gw],
            ctx.full_bar_addr(cs),
            g.slots[cs as int]->Readable_ep,
        ),
    ensures
        ({
            let leader = 32 * gw;
            let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
            let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
            forall|a: int|
                row_a <= a < row_a + 16 ==> #[trigger] smem_byte_readable(
                    vc_w,
                    acq_w,
                    pre,
                    a,
                    false,
                )
        }),
{
    reveal(tc_inv_smem);
    let leader = 32 * gw;
    let vc_w = vclock_join_range(pre.vclock, leader, leader + 32, 128);
    let acq_w = tma_acq_join_range(pre.tma_acquired, leader, leader + 32);
    match g.slots[cs as int] {
        TcSlotPhase::Readable { ep, iter, .. } => {
            lemma_tma_acq_join_ge(
                pre.tma_acquired,
                leader,
                leader + 32,
                leader,
                ctx.full_bar_addr(cs),
                ep,
            );
            assert(tc_kv_tile_ok(ctx, pre, cs, 0, false, iter, ep));
            assert(tc_kv_tile_ok(ctx, pre, cs, 0, true, iter, ep));
            if ctx.geo().d_halves == 2 {
                assert(tc_kv_tile_ok(ctx, pre, cs, 1, false, iter, ep));
                assert(tc_kv_tile_ok(ctx, pre, cs, 1, true, iter, ep));
            }
            assert forall|a: int| row_a <= a < row_a + 16 implies #[trigger] smem_byte_readable(
                vc_w,
                acq_w,
                pre,
                a,
                false,
            ) by {
                assert(pre.smem.dom().contains(a));
            }
        },
        _ => {},
    }
}

/// Extract the exact `arena_region` placement range (`base`, `bytes >= arena_bytes`, `<= 2^32`).
pub proof fn lemma_mma_arena_range(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region) is Some,
        ({
            let r = placement::general_binding(&ctx.l, ctx.place(), ctx.geo().arena_region)->Some_0;
            &&& r.base as int == ctx.arena_base()
            &&& r.base % 1024 == 0 && r.base % 16 == 0
            &&& r.bytes >= ctx.geo().arena_bytes as nat
            &&& r.base + r.bytes <= 4294967296
        }),
{
    lemma_cta_regions_valid(ctx);
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    let g = ctx.geo();
    let pl = ctx.place();
    assert(placement::general_admissible(&ctx.l, pl)) by {
        reveal(async_service_configured);
    }
    reveal(placement::general_shared);
    let ds = ctx.l.shared_regions@;
    let iar = choose|i: int| #[trigger]
        placement::names(ds, g.arena_region, i) && placement::region_bytes(&ctx.l, ds[i])
            >= g.arena_bytes as nat && ds[i].align_bytes >= 1024 && ds[i].align_bytes % 1024 == 0;
    assert((choose|i: int| placement::names(ds, g.arena_region, i)) == iar) by {
        let j = choose|i: int| placement::names(ds, g.arena_region, i);
        if j < iar {
            assert(ds[j].region_id != ds[iar].region_id);
        }
        if iar < j {
            assert(ds[iar].region_id != ds[j].region_id);
        }
    }
    let _ = pl.offsets[iar];
}

/// Reuse the Q tile contents and write metadata once all read clocks are covered.
pub proof fn lemma_mma_q_tile_reads(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, dh: int)
    requires
        tc_q_tile_ok(ctx, pre, w, dh),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write && post.smem_tma_sync == pre.smem_tma_sync,
        forall|a: int|
            ctx.q_tile_addr(w, dh) <= a < ctx.q_tile_addr(w, dh) + 8192
                && #[trigger] post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                    && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r],
    ensures
        tc_q_tile_ok(ctx, post, w, dh),
{
    let base = ctx.q_tile_addr(w, dh);
    assert forall|a: int| base <= a < base + 8192 implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& !post.smem_unpublished_generic.dom().contains(a)
        &&& !post.smem_last_write.dom().contains(a)
        &&& post.smem_tma_sync.get(a) == Some((ctx.q_bar_addr(), 0nat))
        &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r])
    } by {
        assert(pre.smem.dom().contains(a));
    }
}

/// Preserve `tc_kv_tile_ok` whenever SMEM content/metadata maps are unchanged.
pub proof fn lemma_mma_kv_tile_ok_same(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    slot: (nat, int, bool, nat, nat),  // (si, dh, is_v, iter, ep)
)
    requires
        tc_kv_tile_ok(ctx, pre, slot.0, slot.1, slot.2, slot.3, slot.4),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write && post.smem_tma_sync == pre.smem_tma_sync,
    ensures
        tc_kv_tile_ok(ctx, post, slot.0, slot.1, slot.2, slot.3, slot.4),
{
    let (si, dh, is_v, iter, ep) = slot;
    let base = tc_kv_tile_base(ctx, si, dh, is_v);
    let bytes = ctx.geo().kv_half_bytes as int;
    assert forall|a: int| base <= a < base + bytes implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& !post.smem_unpublished_generic.dom().contains(a)
        &&& !post.smem_last_write.dom().contains(a)
        &&& post.smem_tma_sync.get(a) == Some((ctx.full_bar_addr(si), ep))
    } by {
        assert(pre.smem.dom().contains(a));
    }
}

/// The slot clause of `tc_inv_smem`. A filling slot can be queried through either
/// tile or either row address, including when neither half has been issued.
pub open spec fn mma_slot_smem_ok(ctx: TcCtaCtx, st: CtaState, si: nat, slot: TcSlotPhase) -> bool {
    let geo = ctx.geo();
    match slot {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(st, a)
        },
        TcSlotPhase::Readable { ep, iter, arrived } => {
            &&& (forall|dh: int|
                #![trigger tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep)]
                #![trigger tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep)]
                0 <= dh < geo.d_halves as int ==> tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep)
                    && tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
            &&& tc_slot_readable_reads_ok(ctx, st, si, ep, arrived)
        },
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    st,
                    si,
                    ep,
                    a,
                )
        },
        TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
            #![trigger tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep)]
            #![trigger tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep)]
            #![trigger ctx.k_slot_addr(si, dh)]
            #![trigger ctx.v_slot_addr(si, dh)]
            0 <= dh < geo.d_halves as int ==> {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = geo.kv_half_bytes as int;
                &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                    st.pending_loads,
                    kb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep) && (forall|a: int|
                    kb <= a < kb + hb ==> !#[trigger] st.smem_last_reads.dom().contains(a)))
                &&& (2 * dh >= issued as int ==> forall|a: int|
                    kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                    st.pending_loads,
                    vb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep) && (forall|a: int|
                    vb <= a < vb + hb ==> !#[trigger] st.smem_last_reads.dom().contains(a)))
                &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                    vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
            },
    }
}

} // verus!
