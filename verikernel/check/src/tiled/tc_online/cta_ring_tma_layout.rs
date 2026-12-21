//! Global and shared memory bounds for a pending tensor map load.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_tma_kv::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn lemma_load_map(ctx: TcCtaCtx, ld: PendingTmaLoad)
    requires
        ctx.wf(),
        if ld.mbar_addr == ctx.q_bar_addr() {
            ld.map_id == ctx.geo().q_map_id
        } else {
            ld.map_id == ctx.geo().k_map_id || ld.map_id == ctx.geo().v_map_id
        },
    ensures
        ({
            let geo = ctx.geo();
            let sp = ctx.sp();
            let q = ld.mbar_addr == ctx.q_bar_addr();
            let rows = if q {
                64u32
            } else {
                geo.bc
            };
            let buf = if q {
                sp.q_buf
            } else if ld.map_id == geo.k_map_id {
                sp.k_buf
            } else {
                sp.v_buf
            };
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            &&& (!q && ld.map_id == geo.v_map_id ==> m.buf_id == sp.v_buf)
            &&& (!q && ld.map_id == geo.k_map_id ==> m.buf_id == sp.k_buf)
            &&& sp.seq_len == geo.seq_len && sp.feat_dim == geo.feat_dim
            &&& ld.map_id < ctx.l.tensor_maps@.len() && m.buf_id == buf
            &&& m.swizzle == SwizzleKind::Xor128B && m.box_dims@ == seq![64u32, rows, 1u32, 1u32]
            &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
            &&& buf < ctx.s.domain.buffers@.len() && readable_buffer(&ctx.s, buf as int)
            &&& buffer_dtype_at(&ctx.s, buf as int) == Storage::Bf16
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == 64 * rows
        }),
{
    hide(tma_tile_shape);
    hide(tma_box_elements);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let sp = ctx.sp();
    let mb = ld.mbar_addr;
    let (rows, buf_id, param_id) = if mb == ctx.q_bar_addr() {
        (64u32, sp.q_buf, geo.q_param_id)
    } else if ld.map_id == geo.k_map_id {
        (geo.bc, sp.k_buf, geo.k_param_id)
    } else {
        (geo.bc, sp.v_buf, geo.v_param_id)
    };
    assert(tmap_4d_ok(&ctx.l, param_id, ld.map_id, buf_id, rows) && buf_id
        < ctx.s.domain.buffers@.len() && readable_buffer(&ctx.s, buf_id as int)
        && ctx.s.domain.buffers@[buf_id as int].dtype == Storage::Bf16 && sp.seq_len == geo.seq_len
        && sp.feat_dim == geo.feat_dim) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
    }
    if mb != ctx.q_bar_addr() && ld.map_id == geo.v_map_id {
        assert(tmap_4d_ok(&ctx.l, geo.v_param_id, geo.v_map_id, sp.v_buf, geo.bc)) by {
            reveal(TcCtaCtx::wf);
            reveal(tc_plan_valid);
            reveal(TcGeo::valid);
        }
    }
    lemma_tmap_4d_facts(ctx, param_id, ld.map_id, buf_id, rows);
}

/// A pending load names a live transaction and one complete, aligned tile.
#[verifier::rlimit(20)]
pub(super) proof fn lemma_load_layout(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, idx: int)
    requires
        ctx.wf(),
        tc_inv_pending(ctx, pre, g),
        tc_inv_barriers(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
        ({
            let ld = pre.pending_loads[idx];
            let geo = ctx.geo();
            let sp = ctx.sp();
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let q = ld.mbar_addr == ctx.q_bar_addr();
            let rows = if q {
                64u32
            } else {
                geo.bc
            };
            let buf = if q {
                sp.q_buf
            } else if ld.map_id == geo.k_map_id {
                sp.k_buf
            } else {
                sp.v_buf
            };
            let h = if q {
                ctx.cta_head()
            } else {
                ctx.kv_head()
            };
            &&& tc_pending_load_ok(ctx, g, ld)
            &&& ld.issuer == 0 && 0 < ld.remaining_bytes <= ld.total_bytes
            &&& (!q && ld.map_id == geo.v_map_id ==> m.buf_id == sp.v_buf)
            &&& (!q && ld.map_id == geo.k_map_id ==> m.buf_id == sp.k_buf)
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& (q ==> g.q_phase is Filling && ld.generation == 0 && ld.map_id == geo.q_map_id)
            &&& (!q ==> exists|s: nat|
                s < geo.stages && ld.mbar_addr == #[trigger] ctx.full_bar_addr(s))
            &&& (!q ==> forall|s: nat|
                s < geo.stages && ld.mbar_addr == #[trigger] ctx.full_bar_addr(s)
                    ==> g.slots[s as int] is Filling && g.slots[s as int]->Filling_ep
                    == ld.generation && ld.coords[1] == g.slots[s as int]->Filling_iter * (
                geo.bc as nat))
            &&& (rows == 32 || rows == 64) && ld.total_bytes == 128 * rows
            &&& ctx.arena_base() <= ld.smem_addr && ld.smem_addr % 1024 == 0
            &&& ld.smem_addr + ld.total_bytes <= ctx.arena_base() + geo.arena_bytes
            &&& (geo.backend == TcBackend::Wgmma ==> ld.smem_addr + ld.total_bytes <= ctx.vt_base())
            &&& (q ==> ld.smem_addr + ld.total_bytes <= ctx.arena_base() + geo.q_bytes)
            &&& (!q ==> ctx.arena_base() + geo.q_bytes <= ld.smem_addr)
            &&& ld.coords == seq![ld.coords[0], ld.coords[1], h, ctx.cta_batch()]
            &&& 0 <= ld.coords[0] && ld.coords[0] + 64 <= sp.feat_dim
            &&& 0 <= ld.coords[1] && ld.coords[1] + rows <= sp.seq_len
            &&& ld.map_id < ctx.l.tensor_maps@.len() && m.buf_id == buf
            &&& m.swizzle == SwizzleKind::Xor128B && m.box_dims@ == seq![64u32, rows, 1u32, 1u32]
            &&& m.elem_strides@ == seq![1u32, 1u32, 1u32, 1u32]
            &&& buf < ctx.s.domain.buffers@.len() && readable_buffer(&ctx.s, buf as int)
            &&& buffer_dtype_at(&ctx.s, buf as int) == Storage::Bf16
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == 64 * rows
        }),
{
    hide(tma_tile_shape);
    hide(tma_box_elements);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let ld = pre.pending_loads[idx];
    let geo = ctx.geo();
    let mb = ld.mbar_addr;
    assert(tc_pending_load_ok(ctx, g, ld)) by {
        reveal(tc_inv_pending);
    }
    if mb == ctx.q_bar_addr() {
        assert(g.q_phase is Filling && ld.map_id == geo.q_map_id) by {
            assert forall|si: nat| si < geo.stages implies mb != #[trigger] ctx.full_bar_addr(
                si,
            ) by {}
        }
        assert(pre.barriers.dom().contains(mb) && pre.barriers[mb].generation == 0) by {
            reveal(tc_inv_barriers);
        }
        let issued = g.q_phase->Filling_issued;
        let (w, dh) = choose|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < issued as int && ld.smem_addr == ctx.q_tile_addr(w, dh) && ld.coords == seq![
                64 * dh,
                ctx.q_cta_row0() + 64 * w,
                ctx.cta_head(),
                ctx.cta_batch(),
            ];
        lemma_q_tile_geom(ctx, w, dh);
        assert(ld.coords[1] + 64 <= geo.seq_len);
        assert(ld.coords[0] + 64 <= geo.feat_dim) by {
            if geo.d_halves == 1 {
            } else {
            }
        }
        vstd::arithmetic::mul::lemma_mul_nonnegative(geo.stages as int, geo.slot_stride as int);
    } else {
        let (si, ep, iter, issued, ed, dh) = choose|
            si: nat,
            ep: nat,
            iter: nat,
            issued: nat,
            ed: bool,
            dh: int,
        |
            si < geo.stages && 0 <= dh < geo.d_halves as int && g.slots[si as int] == (
            TcSlotPhase::Filling { ep, iter, issued, expect_done: ed }) && ld.mbar_addr
                == ctx.full_bar_addr(si) && ld.generation == ep && ld.total_bytes
                == geo.kv_half_bytes as nat && ld.coords == seq![
                64 * dh,
                (iter as int) * (geo.bc as int),
                ctx.kv_head(),
                ctx.cta_batch(),
            ] && ((ld.map_id == geo.k_map_id && 2 * dh < issued as int && ld.smem_addr
                == ctx.k_slot_addr(si, dh)) || (ld.map_id == geo.v_map_id && 2 * dh + 1
                < issued as int && ld.smem_addr == ctx.v_slot_addr(si, dh)));
        lemma_kv_slot_geom(
            ctx,
            TcKvIssue { si, ep, iter, dh, is_v: ld.smem_addr == ctx.v_slot_addr(si, dh) },
        );

        assert(tc_bar_slot_ok(ctx, pre, g, si)) by {
            reveal(tc_inv_barriers);
        }
        assert(pre.barriers.dom().contains(mb) && pre.barriers[mb].generation == ep);
        lemma_prefetch_bound(ctx, iter as int);
        assert(ld.coords[1] + geo.bc <= geo.seq_len);
        assert(0 <= ld.coords[1]);
        assert(ld.coords[0] + 64 <= geo.feat_dim) by {
            if geo.d_halves == 1 {
            } else {
            }
        }
        assert forall|s: nat| s < geo.stages && mb == #[trigger] ctx.full_bar_addr(s) implies s
            == si by {}
        assert(exists|s: nat| s < geo.stages && mb == #[trigger] ctx.full_bar_addr(s));

    }
    let h = if mb == ctx.q_bar_addr() {
        ctx.cta_head()
    } else {
        ctx.kv_head()
    };
    assert(ld.coords =~= seq![ld.coords[0], ld.coords[1], h, ctx.cta_batch()]);
    assert(ld.map_id == geo.q_map_id || ld.map_id == geo.k_map_id || ld.map_id == geo.v_map_id);
    lemma_load_map(ctx, ld);
}

} // verus!
