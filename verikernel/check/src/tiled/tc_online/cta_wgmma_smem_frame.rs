//! Monotone `vclock` / `tma_acquired` frame lemma for `tc_inv_smem`
//! (`lemma_hopper_vclock_mono_smem`) when SMEM contents, clocks, and barriers
//! are unchanged.
pub use super::cta_wgmma_smem_regions::*;
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Monotone `vclock` / `tma_acquired` frame for `smem_byte_readable` and `smem_byte_writable`.
pub proof fn lemma_smem_byte_rw_mono(
    pre: CtaState,
    post: CtaState,
    t: int,
    a: int,
    async_proxy: bool,
)
    requires
        0 <= t < pre.vclock.len() && post.vclock.len() == pre.vclock.len()
            && pre.tma_acquired.len() == pre.vclock.len() && post.tma_acquired.len() == pre.vclock.len(),
        post.vclock[t].len() == pre.vclock[t].len(),
        post.smem == pre.smem && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.barriers.dom() == pre.barriers.dom(),
        forall|u: int| 0 <= u < pre.vclock[t].len() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|mb: int| #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
    ensures
        smem_byte_readable(pre.vclock[t], pre.tma_acquired[t], pre, a, async_proxy)
            ==> smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, a, async_proxy),
        smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, async_proxy)
            ==> smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, async_proxy),
{
    if pre.smem_tma_sync.dom().contains(a) {
        touch(pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0));
    }
    if smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, async_proxy) && pre.smem_last_reads.dom().contains(a) {
        assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies
            (r as int) < post.vclock[t].len() && post.vclock[t][r as int] >= post.smem_last_reads[a][r] by {
            assert(pre.smem_last_reads[a].dom().contains(r));
        }
    }
}

pub proof fn lemma_q_tile_ok_mono(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, dh: int)
    requires
        cta_state_shapes(pre, ctx.n_threads()), cta_state_shapes(post, ctx.n_threads()),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync,
        forall|r: int| 0 <= r < ctx.n_threads() ==> post.vclock[r][r] >= pre.vclock[r][r],
        tc_q_tile_ok(ctx, pre, w, dh),
    ensures
        tc_q_tile_ok(ctx, post, w, dh),
{
    let base = ctx.q_tile_addr(w, dh);
    assert forall|r: int, c: int| #![trigger tc_swz_half_addr(base, r, c)]
        0 <= r < 64 && 0 <= c < 64 implies smem_halves(post.smem).dom().contains(tc_swz_half_addr(base, r, c)) by {
        touch(tc_swz_half_addr(base, r, c));
    }
    assert forall|a: int| base <= a < base + 8192 implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& !post.smem_unpublished_generic.dom().contains(a)
        &&& !post.smem_last_write.dom().contains(a)
        &&& post.smem_tma_sync.get(a) == Some((ctx.q_bar_addr(), 0nat))
        &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) ==>
            (r as int) < ctx.n_threads() && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r])
    } by {
        assert(pre.smem.dom().contains(a));
        if post.smem_last_reads.dom().contains(a) {
            assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies
                (r as int) < ctx.n_threads() && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r] by {
                assert(pre.smem_last_reads[a].dom().contains(r));
            }
        }
    }
}

pub proof fn lemma_kv_tile_ok_eq(ctx: TcCtaCtx, pre: CtaState, post: CtaState, si: nat, dh_v: (int, bool), it_ep: (nat, nat))
    requires
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.smem_last_write == pre.smem_last_write && post.smem_tma_sync == pre.smem_tma_sync,
        tc_kv_tile_ok(ctx, pre, si, dh_v.0, dh_v.1, it_ep.0, it_ep.1),
    ensures
        tc_kv_tile_ok(ctx, post, si, dh_v.0, dh_v.1, it_ep.0, it_ep.1),
{
    let base = tc_kv_tile_base(ctx, si, dh_v.0, dh_v.1);
    assert forall|r: int, c: int| #![trigger tc_swz_half_addr(base, r, c)]
        0 <= r < ctx.geo().bc as int && 0 <= c < 64 implies smem_halves(post.smem).dom().contains(tc_swz_half_addr(base, r, c)) by {
        touch(tc_swz_half_addr(base, r, c));
    }
    assert forall|a: int| base <= a < base + (ctx.geo().kv_half_bytes as int) implies #[trigger] post.smem.dom().contains(a) by {
        assert(pre.smem.dom().contains(a));
    }
}

/// A published phase clock keeps all reader timestamps that were already visible.
pub open spec fn phase_clocks_mono(pre: CtaState, post: CtaState, n: nat) -> bool {
    forall|key: (int, nat)| #[trigger] pre.barrier_phase_vclock.dom().contains(key)
        && pre.barrier_phase_vclock[key].len() == n ==>
        post.barrier_phase_vclock.dom().contains(key) && post.barrier_phase_vclock[key].len() == n
        && forall|r: int| 0 <= r < n ==> #[trigger] post.barrier_phase_vclock[key][r] >= pre.barrier_phase_vclock[key][r]
}

/// Empty and filling slots still use the preceding empty phase.
pub open spec fn slot_clocks_preserved(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> bool {
    post.barrier_phase_vclock == pre.barrier_phase_vclock || (
        phase_clocks_mono(pre, post, ctx.n_threads()) &&
        forall|si: nat| si < ctx.geo().stages && !((#[trigger] g.slots[si as int]) is Readable) ==>
            forall|ep: nat| #[trigger] post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)] == pre.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)]
    )
}

pub proof fn lemma_slot_reads_mono(ctx: TcCtaCtx, pre: CtaState, post: CtaState, si: nat, ep: nat, arrived: Seq<bool>)
    requires
        cta_state_shapes(pre, ctx.n_threads()), cta_state_shapes(post, ctx.n_threads()),
        post.smem_last_reads == pre.smem_last_reads && phase_clocks_mono(pre, post, ctx.n_threads()),
        forall|r: int| 0 <= r < ctx.n_threads() ==> post.vclock[r][r] >= pre.vclock[r][r],
        tc_slot_readable_reads_ok(ctx, pre, si, ep, arrived),
    ensures
        tc_slot_readable_reads_ok(ctx, post, si, ep, arrived),
{
    let k0 = ctx.k_slot_addr(si, 0);
    let span = (2 * ctx.geo().kv_tile_bytes) as int;
    assert forall|a: int| k0 <= a < k0 + span && #[trigger] post.smem_last_reads.dom().contains(a) implies
        forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads() && (
            if arrived[r as int] {
                post.barrier_phase_vclock.dom().contains((ctx.empty_bar_addr(si), ep))
                    && post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)].len() == ctx.n_threads()
                    && post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)][r as int] >= post.smem_last_reads[a][r]
            } else {
                post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
            }) by {
        assert(pre.smem_last_reads.dom().contains(a));
        assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies
            (r as int) < ctx.n_threads() && (if arrived[r as int] {
                post.barrier_phase_vclock.dom().contains((ctx.empty_bar_addr(si), ep))
                    && post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)].len() == ctx.n_threads()
                    && post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)][r as int] >= post.smem_last_reads[a][r]
            } else {
                post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]
            }) by {
            assert(pre.smem_last_reads[a].dom().contains(r));
        }
    }
}

pub proof fn lemma_slot_empty_eq(ctx: TcCtaCtx, pre: CtaState, post: CtaState, si: nat, ep: nat, a: int)
    requires
        post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync,
        post.barrier_phase_vclock[(ctx.empty_bar_addr(si), (ep - 1) as nat)] == pre.barrier_phase_vclock[(ctx.empty_bar_addr(si), (ep - 1) as nat)],
        tc_slot_empty_byte_ok(ctx, pre, si, ep, a),
    ensures
        tc_slot_empty_byte_ok(ctx, post, si, ep, a),
{}

pub proof fn lemma_smem_fresh_eq(pre: CtaState, post: CtaState, a: int)
    requires
        post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync,
        tc_smem_fresh(pre, a),
    ensures
        tc_smem_fresh(post, a),
{}

pub proof fn lemma_hopper_qkv_mono(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g), cta_state_shapes(post, ctx.n_threads()),
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync
            && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.pending_loads == pre.pending_loads && post.barriers.dom() == pre.barriers.dom()
            && slot_clocks_preserved(ctx, pre, post, g),
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
    ensures
        hopper_qkv_smem(ctx, post, g.q_phase, g.epi, g.slots),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_smem_fresh);
    hide(tc_slot_empty_byte_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_swz_half_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    reveal(tc_inv_shapes);
    lemma_smem_parts(ctx, pre, g);
    reveal(hopper_qkv_smem);
    let geo = ctx.geo();
    if g.q_phase is Uninit || g.q_phase is Init {
        assert forall|a: int| ctx.arena_base() <= a < ctx.arena_base() + geo.q_bytes as int implies
            #[trigger] tc_smem_fresh(post, a) by {
            lemma_smem_fresh_eq(pre, post, a);
        }
    }
    assert forall|w: int, dh: int| #![trigger tc_q_tile_ok(ctx, post, w, dh)] #![trigger ctx.q_tile_addr(w, dh)]
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies {
        let base = ctx.q_tile_addr(w, dh);
        &&& (tc_q_tile_ok(ctx, pre, w, dh) ==> tc_q_tile_ok(ctx, post, w, dh))
        &&& (g.q_phase is Filling && w * (geo.d_halves as int) + dh >= g.q_phase->Filling_issued as int ==>
            forall|a: int| base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(post, a))
    } by {
        touch(tc_q_tile_ok(ctx, pre, w, dh));
        if tc_q_tile_ok(ctx, pre, w, dh) { lemma_q_tile_ok_mono(ctx, pre, post, w, dh); }
        if let TcQPhase::Filling { issued, .. } = g.q_phase {
            if w * (geo.d_halves as int) + dh >= issued as int {
                assert forall|a: int| ctx.q_tile_addr(w, dh) <= a < ctx.q_tile_addr(w, dh) + 8192 implies
                    #[trigger] tc_smem_fresh(post, a) by {
                    lemma_smem_fresh_eq(pre, post, a);
                }
            }
        }
    }
    if g.q_phase is ReusedForO {
        assert forall|w: int, dh: int, r: int, c: int|
            #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c < 64 implies {
                let gw = 4 * w + r / 16;
                let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
                if dh * 4 + c / 16 < g.epi.warps_done[gw] as int {
                    g.epi.bar1_done ==> smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, phys, true)
                        && smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, phys + 1, true)
                } else {
                    forall|lane: int| 0 <= lane < 32 ==>
                        smem_byte_writable(#[trigger] post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
                        && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false)
                }
            } by {
            let gw = 4 * w + r / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if dh * 4 + c / 16 < g.epi.warps_done[gw] as int {
                if g.epi.bar1_done {
                    lemma_smem_byte_rw_mono(pre, post, 0, phys, true);
                    lemma_smem_byte_rw_mono(pre, post, 0, phys + 1, true);
                }
            } else {
                assert forall|lane: int| 0 <= lane < 32 implies
                    smem_byte_writable(#[trigger] post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
                    && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false) by {
                    let u = 32 * gw + lane;
                    assert(pre.vclock[32 * gw + lane] == pre.vclock[u]);
                    lemma_smem_byte_rw_mono(pre, post, u, phys, false);
                    lemma_smem_byte_rw_mono(pre, post, u, phys + 1, false);
                }
            }
        }
    }
    assert forall|si: nat| si < geo.stages implies hopper_slot(ctx, post, si, #[trigger] g.slots[si as int]) by {
        assert(hopper_slot(ctx, pre, si, g.slots[si as int]));
        if !(g.slots[si as int] is Readable) {
            assert forall|ep: nat| #[trigger] post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)] == pre.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)] by {}
        }
        match g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                assert forall|a: int| ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2 * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(post, a) by {
                    assert(tc_smem_fresh(pre, a));
                    lemma_smem_fresh_eq(pre, post, a);
                }
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                lemma_slot_reads_mono(ctx, pre, post, si, ep, arrived);
                touch(tc_kv_tile_ok(ctx, post, si, 0, false, iter, ep));
                touch(tc_kv_tile_ok(ctx, post, si, 1, false, iter, ep));
                assert forall|dh: int| 0 <= dh < geo.d_halves as int implies
                    #[trigger] tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep)
                        && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) by {
                    assert(tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, false), (iter, ep));
                    lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh, true), (iter, ep));
                }
            },
            TcSlotPhase::Empty { ep } => {
                assert forall|a: int| ctx.k_slot_addr(si, 0) <= a < ctx.k_slot_addr(si, 0) + (2 * geo.kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                    lemma_slot_empty_eq(ctx, pre, post, si, ep, a);
                }
            },
            TcSlotPhase::Filling { ep: e2, iter: i2, issued, .. } => {
                touch(tc_kv_tile_ok(ctx, pre, si, 0, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, pre, si, 1, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, post, si, 0, false, i2, e2));
                touch(tc_kv_tile_ok(ctx, post, si, 1, false, i2, e2));
                assert forall|dh2: int| #![trigger ctx.k_slot_addr(si, dh2)] #![trigger ctx.v_slot_addr(si, dh2)]
                    #![trigger tc_kv_tile_ok(ctx, post, si, dh2, false, i2, e2)]
                    0 <= dh2 < geo.d_halves as int implies {
                    let kb = ctx.k_slot_addr(si, dh2);
                    let vb = ctx.v_slot_addr(si, dh2);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh2 < issued as int && smem_free_of_pending_loads(post.pending_loads, kb, hb as nat) ==> tc_kv_tile_ok(ctx, post, si, dh2, false, i2, e2))
                    &&& (2 * dh2 >= issued as int ==> forall|a: int| kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, e2, a))
                    &&& (2 * dh2 + 1 < issued as int && smem_free_of_pending_loads(post.pending_loads, vb, hb as nat) ==> tc_kv_tile_ok(ctx, post, si, dh2, true, i2, e2))
                    &&& (2 * dh2 + 1 >= issued as int ==> forall|a: int| vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, e2, a))
                } by {
                    touch(ctx.k_slot_addr(si, dh2));
                    touch(tc_kv_tile_ok(ctx, pre, si, dh2, false, i2, e2));
                    let kb = ctx.k_slot_addr(si, dh2);
                    let vb = ctx.v_slot_addr(si, dh2);
                    let hb = geo.kv_half_bytes as int;
                    if 2 * dh2 < issued && smem_free_of_pending_loads(post.pending_loads, kb, hb as nat) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh2, false), (i2, e2));
                    }
                    if 2 * dh2 + 1 < issued && smem_free_of_pending_loads(post.pending_loads, vb, hb as nat) {
                        lemma_kv_tile_ok_eq(ctx, pre, post, si, (dh2, true), (i2, e2));
                    }
                    if 2 * dh2 >= issued as int { assert forall|a: int| kb <= a < kb + hb implies #[trigger] tc_slot_empty_byte_ok(ctx, post, si, e2, a) by { lemma_slot_empty_eq(ctx, pre, post, si, e2, a); } }
                    if 2 * dh2 + 1 >= issued as int { assert forall|a: int| vb <= a < vb + hb implies #[trigger] tc_slot_empty_byte_ok(ctx, post, si, e2, a) by { lemma_slot_empty_eq(ctx, pre, post, si, e2, a); } }
                }
            },
        }
    }
}

/// Reusable `tc_inv_smem` preservation under monotone `vclock` / `tma_acquired` when
/// `smem*`, `pending_loads`, `barriers`, and `barrier_phase_vclock` are unchanged.
pub proof fn lemma_hopper_vclock_mono_smem(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g), cta_state_shapes(post, ctx.n_threads()),
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync
            && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.pending_loads == pre.pending_loads && post.barriers.dom() == pre.barriers.dom()
            && slot_clocks_preserved(ctx, pre, post, g),
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        forall|t: int| 0 <= t < ctx.n_threads() ==>
            ((#[trigger] post.threads[t]).pc > ctx.plan.lp.vt_bar_post_pc as nat)
                == (pre.threads[t].pc > ctx.plan.lp.vt_bar_post_pc as nat)
            && ((ctx.plan.lp.vt_start_pc as nat <= post.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)
                ==> (ctx.plan.lp.vt_start_pc as nat <= pre.threads[t].pc < ctx.plan.lp.vt_fence_pc as nat)),
    ensures
        tc_inv_smem(ctx, post, g),
{
    hide(tc_swz_half_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    reveal(tc_inv_shapes);
    lemma_smem_parts(ctx, pre, g);
    lemma_smem_parts(ctx, post, g);
    lemma_hopper_qkv_mono(ctx, pre, post, g);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < n && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o, a)
    } by {
        reveal(spec_smem_write_observed);
        assert(pre.smem_unpublished_generic.dom().contains(a));
        let o = pre.smem_unpublished_generic[a] as int;
        let (w, clk) = pre.smem_last_write[a];
        assert(0 <= o < n && 0 <= (w as int) < n && pre.vclock[o].len() == n && post.vclock[o][w as int] >= pre.vclock[o][w as int]);
    }
    assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g, d, j) by {
            assert(hopper_vt_cell(ctx, pre, g, d, j)) by { touch(tc_swz_half_addr(ctx.vt_base(), d, j)); }
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            if g.vt.ready || ((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16) < g.vt.warps_done[gw] as int {
                if g.vt.ready {
                    assert forall|u: int| 0 <= u < n && #[trigger] post.threads[u].pc > lp.vt_bar_post_pc as nat
                        && g.th[u].iter == g.vt.iter implies smem_byte_readable(post.vclock[u], post.tma_acquired[u], post, phys, true)
                        && smem_byte_readable(post.vclock[u], post.tma_acquired[u], post, phys + 1, true) by {
                        assert(pre.threads[u].pc > lp.vt_bar_post_pc as nat);
                        lemma_smem_byte_rw_mono(pre, post, u, phys, true);
                        lemma_smem_byte_rw_mono(pre, post, u, phys + 1, true);
                    }
                }
            } else {
                assert forall|lane: int| 0 <= lane < 32
                    && (#[trigger] post.threads[32 * gw + lane]).pc >= lp.vt_start_pc as nat
                    && post.threads[32 * gw + lane].pc < lp.vt_fence_pc as nat
                    && g.th[32 * gw + lane].iter == g.vt.iter implies
                        smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
                        && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false) by {
                    let u = 32 * gw + lane;
                    assert(pre.threads[u].pc >= lp.vt_start_pc as nat && pre.threads[u].pc < lp.vt_fence_pc as nat
                        && pre.vclock[32 * gw + lane] == pre.vclock[u]);
                    lemma_smem_byte_rw_mono(pre, post, u, phys, false);
                    lemma_smem_byte_rw_mono(pre, post, u, phys + 1, false);
                }
            }
        }
}

/// Ghost-only transfer of `tc_inv_smem` when `q_phase`, `slots`, `vt`, `epi`, and `th[t].iter` match.
pub proof fn lemma_smem_ghost_eq(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_smem(ctx, st, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] g2.th[t]).iter == g.th[t].iter,
    ensures
        tc_inv_smem(ctx, st, g2),
{
    hide(tc_swz_half_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    lemma_hopper_pcs_order(ctx);
    super::cta_wgmma_geo::lemma_hopper_ctx_basics(ctx);
    lemma_smem_parts(ctx, st, g);
    lemma_smem_parts(ctx, st, g2);
    let geo = ctx.geo();
    assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, st, g2, d, j) by {
            touch(tc_swz_half_addr(ctx.vt_base(), d, j));
            assert(hopper_vt_cell(ctx, st, g, d, j));
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            if g2.vt.ready || ((d / 16) % tc_vt_spw(geo)) * 4 + (j / 16) < g2.vt.warps_done[gw] as int {
                if g2.vt.ready {
                    assert forall|u: int| 0 <= u < ctx.n_threads() && #[trigger] st.threads[u].pc > ctx.plan.lp.vt_bar_post_pc as nat
                        && g2.th[u].iter == g2.vt.iter implies smem_byte_readable(st.vclock[u], st.tma_acquired[u], st, phys, true)
                        && smem_byte_readable(st.vclock[u], st.tma_acquired[u], st, phys + 1, true) by {
                        touch(g2.th[u]);
                        touch(st.threads[u]);
                    }
                }
            } else {
                assert forall|lane: int| 0 <= lane < 32
                    && st.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                    && st.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                    && g2.th[32 * gw + lane].iter == g2.vt.iter implies
                        smem_byte_writable(#[trigger] st.vclock[32 * gw + lane], st.tma_acquired[32 * gw + lane], st, phys, false)
                        && smem_byte_writable(st.vclock[32 * gw + lane], st.tma_acquired[32 * gw + lane], st, phys + 1, false) by {
                    assert(0 <= 32 * gw + lane < ctx.n_threads());
                    touch(g2.th[32 * gw + lane]);
                    touch(st.vclock[32 * gw + lane]);
                }
            }
        }
}

} // verus!
