//! Reader clock updates for the load and warpgroup retirement steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_smem_frame::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_q_reads(ctx: TcCtaCtx, pre: CtaState, post: CtaState, wh: (int, int), t: int)
    requires
        tc_q_tile_ok(ctx, pre, wh.0, wh.1),
        0 <= t < ctx.n_threads(),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.smem_last_write == pre.smem_last_write
            && post.smem_tma_sync == pre.smem_tma_sync,
        post.vclock == pre.vclock,
        forall|a: int, r: nat| #[trigger]
            post.smem_last_reads.dom().contains(a)
                && #[trigger] post.smem_last_reads[a].dom().contains(r) ==> (r == t
                && post.smem_last_reads[a][r] == pre.vclock[t][t]) || (
            pre.smem_last_reads.dom().contains(a) && pre.smem_last_reads[a].dom().contains(r)
                && post.smem_last_reads[a][r] == pre.smem_last_reads[a][r]),
    ensures
        tc_q_tile_ok(ctx, post, wh.0, wh.1),
{
    let (w, dh) = wh;
    let base = ctx.q_tile_addr(w, dh);
    assert forall|a: int|
        #![trigger post.smem.dom().contains(a)]
        #![trigger post.smem_last_reads.dom().contains(a)]
        base <= a < base + 8192 implies {
        &&& post.smem.dom().contains(a)
        &&& !post.smem_unpublished_generic.dom().contains(a)
        &&& !post.smem_last_write.dom().contains(a)
        &&& post.smem_tma_sync.get(a) == Some((ctx.q_bar_addr(), 0nat))
        &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r])
    } by {
        assert(pre.smem.dom().contains(a));
        if post.smem_last_reads.dom().contains(a) {
            assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies (
            r as int) < ctx.n_threads() && post.vclock[r as int][r as int]
                >= post.smem_last_reads[a][r] by {
                if r != t || post.smem_last_reads[a][r] != pre.vclock[t][t] {
                    assert(pre.smem_last_reads.dom().contains(a)
                        && pre.smem_last_reads[a].dom().contains(r));
                }
            }
        }
    }
}

pub proof fn lemma_hopper_record_reads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    reader: (nat, int),
    rows: Set<int>,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_smem(ctx, pre, g),
        g.q_phase is Ready,
        reader.0 < ctx.geo().stages,
        0 <= reader.1 < ctx.n_threads(),
        match g.slots[reader.0 as int] {
            TcSlotPhase::Readable { arrived, .. } => !arrived[reader.1],
            _ => false,
        },
        post == (CtaState {
            smem_last_reads: record_smem_reads_rows(
                pre.smem_last_reads,
                rows,
                reader.1 as nat,
                pre.vclock[reader.1][reader.1],
            ),
            ..pre
        }),
        forall|r: int| #[trigger]
            rows.contains(r) ==> (ctx.arena_base() <= r && r + 16 <= ctx.arena_base()
                + ctx.geo().q_bytes as int) || (ctx.k_slot_addr(reader.0, 0) <= r && r + 16
                <= ctx.k_slot_addr(reader.0, 0) + (2 * ctx.geo().kv_tile_bytes) as int),
    ensures
        tc_inv_smem(ctx, post, g),
{
    hide(tc_swz_half_addr);
    hide(tc_kv_tile_ok);
    hide(tc_q_tile_ok);
    lemma_smem_parts(ctx, pre, g);
    lemma_smem_parts(ctx, post, g);
    reveal(spec_smem_write_observed);
    reveal(hopper_qkv_smem);
    super::cta_wgmma_geo::lemma_hopper_arena_disjoint(ctx);
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    let geo = ctx.geo();
    let (cs, t) = reader;
    let k0 = ctx.k_slot_addr(cs, 0);
    let span = (2 * geo.kv_tile_bytes) as int;
    assert forall|a: int| #[trigger] byte_in_rows16(rows, a) implies ctx.arena_base() <= a
        < ctx.arena_base() + geo.q_bytes as int || k0 <= a < k0 + span by {
        let r = choose|r: int| #[trigger] rows.contains(r) && r <= a < r + 16;
    }
    assert forall|a: int, r: nat| #[trigger]
        post.smem_last_reads.dom().contains(a) && #[trigger] post.smem_last_reads[a].dom().contains(
            r,
        ) implies (byte_in_rows16(rows, a) && r == t && post.smem_last_reads[a][r]
        == pre.vclock[t][t]) || (pre.smem_last_reads.dom().contains(a)
        && pre.smem_last_reads[a].dom().contains(r) && post.smem_last_reads[a][r]
        == pre.smem_last_reads[a][r]) by {}
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies #[trigger] tc_q_tile_ok(
        ctx,
        post,
        w,
        dh,
    ) by {
        assert(tc_q_tile_ok(ctx, pre, w, dh));
        lemma_q_reads(ctx, pre, post, (w, dh), t);
    }
    assert forall|si: nat| si < geo.stages implies hopper_slot(
        ctx,
        post,
        si,
        #[trigger] g.slots[si as int],
    ) by {
        assert(hopper_slot(ctx, pre, si, g.slots[si as int]));
        let base = ctx.k_slot_addr(si, 0);
        if si != cs {
            assert forall|a: int| base <= a < base + span implies !(#[trigger] byte_in_rows16(
                rows,
                a,
            )) && post.smem_last_reads.get(a) == pre.smem_last_reads.get(a) by {}
        }
        match g.slots[si as int] {
            TcSlotPhase::Readable { ep, iter, arrived } => {
                assert forall|dh: int|
                    0 <= dh < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) by {
                    touch(tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, false), (iter, ep));
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, true), (iter, ep));
                }
                let key = (ctx.empty_bar_addr(si), ep);
                assert forall|a: int|
                    base <= a < base + span && #[trigger] post.smem_last_reads.dom().contains(
                        a,
                    ) implies forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads() && (
                    if arrived[r as int] {
                        post.barrier_phase_vclock.dom().contains(key)
                            && post.barrier_phase_vclock[key].len() == ctx.n_threads()
                            && post.barrier_phase_vclock[key][r as int]
                            >= post.smem_last_reads[a][r]
                    } else {
                        post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
                    }) by {
                    touch(pre.smem_last_reads.dom().contains(a));
                    touch(byte_in_rows16(rows, a));
                }
            },
            TcSlotPhase::Filling { ep, iter, .. } => {
                touch(tc_kv_tile_ok(ctx, pre, si, 0, false, iter, ep));
                touch(tc_kv_tile_ok(ctx, pre, si, 1, false, iter, ep));
                touch(ctx.k_slot_addr(si, 1));
                assert forall|dh: int|
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep)]
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep)]
                    0 <= dh < geo.d_halves as int implies (tc_kv_tile_ok(
                    ctx,
                    pre,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep)) && (tc_kv_tile_ok(
                    ctx,
                    pre,
                    si,
                    dh,
                    true,
                    iter,
                    ep,
                ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep)) by {
                    if tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, false), (iter, ep));
                    }
                    if tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, true), (iter, ep));
                    }
                }
            },
            _ => {},
        }
        if si != cs {
            assert forall|a: int|
                base <= a < base + span && tc_smem_fresh(pre, a) implies #[trigger] tc_smem_fresh(
                post,
                a,
            ) by {
                assert(!byte_in_rows16(rows, a));
            }
            assert forall|a: int, ep: nat|
                base <= a < base + span && tc_slot_empty_byte_ok(
                    ctx,
                    pre,
                    si,
                    ep,
                    a,
                ) implies #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a) by {
                assert(!byte_in_rows16(rows, a));
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a));
            }
        }
    }
    assert forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g, d, j) by {
        super::cta_wgmma_geo::lemma_vt_cell_in_span(ctx, d, j);
        let a = tc_swz_half_addr(ctx.vt_base(), d, j);
        assert(!byte_in_rows16(rows, a) && !byte_in_rows16(rows, a + 1));
        assert(hopper_vt_cell(ctx, pre, g, d, j));
    }
}

} // verus!
