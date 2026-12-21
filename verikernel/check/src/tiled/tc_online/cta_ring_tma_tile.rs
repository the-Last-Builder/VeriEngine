//! Completed transfer bytes, typed values and synchronization records.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_q::*;
use super::cta_tma_tiles::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Prove `tc_q_tile_ok` or `tc_kv_tile_ok` holds on `post` immediately after `cta_step_tma_service` completes `ld`.
#[verifier::rlimit(25)]
pub proof fn lemma_tma_tile_written_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        tc_inv_pending(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
        pre.threads[0].mem == ctx.mem && pre.global_ideal.dom().is_empty(),
    ensures
        ({
            let ld = pre.pending_loads[idx];
            let geo = ctx.geo();
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int)
                    ==> #[trigger] post.smem.dom().contains(a)
                    && !post.smem_unpublished_generic.dom().contains(a)
                    && !post.smem_last_write.dom().contains(a)
                    && !post.smem_last_reads.dom().contains(a) && post.smem_tma_sync.get(a) == Some(
                    (ld.mbar_addr, ld.generation),
                ))
            &&& (forall|w: int, dh: int|
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && ld.mbar_addr
                    == ctx.q_bar_addr() && ld.smem_addr == #[trigger] ctx.q_tile_addr(w, dh)
                    ==> tc_q_tile_ok(ctx, post, w, dh))
            &&& (forall|si: nat, ep: nat, iter: nat, dh: int, is_v: bool|
                si < geo.stages && iter < ctx.num_iters() && 0 <= dh < geo.d_halves as int
                    && ld.mbar_addr == ctx.full_bar_addr(si) && ld.generation == ep && ld.map_id
                    == (if is_v {
                    geo.v_map_id
                } else {
                    geo.k_map_id
                }) && ld.smem_addr == tc_kv_tile_base(ctx, si, dh, is_v) && ld.coords == seq![
                    64 * dh,
                    (iter as int) * (geo.bc as int),
                    ctx.kv_head(),
                    ctx.cta_batch(),
                ] ==> tc_kv_tile_ok(ctx, post, si, dh, is_v, iter, ep))
        }),
{
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    hide(tma_tile_shape);
    hide(inside);
    hide(tc_pending_load_ok);
    hide(cell_address);
    hide(cell_ideal_value);
    lemma_prologue_geo_facts(ctx);
    lemma_geo_byte_sizes(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    let chunk = pre.pending_loads[idx].remaining_bytes as u32;
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, chunk, reads);
    let ld = pre.pending_loads[idx];
    let geo = ctx.geo();
    let sp = ctx.sp();
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let (rows, buf_id, heads, h, row0, col0, param_id) = if ld.mbar_addr == ctx.q_bar_addr() {
        (
            64u32,
            sp.q_buf,
            sp.heads as int,
            ctx.cta_head(),
            ld.coords[1],
            ld.coords[0],
            geo.q_param_id,
        )
    } else if ld.map_id == geo.k_map_id {
        (
            geo.bc,
            sp.k_buf,
            sp.kv_heads as int,
            ctx.kv_head(),
            ld.coords[1],
            ld.coords[0],
            geo.k_param_id,
        )
    } else {
        (
            geo.bc,
            sp.v_buf,
            sp.kv_heads as int,
            ctx.kv_head(),
            ld.coords[1],
            ld.coords[0],
            geo.v_param_id,
        )
    };
    assert(ld.mbar_addr == ctx.q_bar_addr() ==> forall|w: int, dh: int|
        0 <= w < geo.n_wgs && 0 <= dh < geo.d_halves && ld.smem_addr == #[trigger] ctx.q_tile_addr(
            w,
            dh,
        ) ==> ld.coords[0] == 64 * dh && ld.coords[1] == ctx.q_cta_row0() + 64 * w) by {
        reveal(tc_pending_load_ok);
        if ld.mbar_addr == ctx.q_bar_addr() {
            let (w, dh) = choose|w: int, dh: int|
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (
                geo.d_halves as int) + dh < g.q_phase->Filling_issued as int && ld.smem_addr
                    == ctx.q_tile_addr(w, dh) && ld.coords == seq![
                    64 * dh,
                    ctx.q_cta_row0() + 64 * w,
                    ctx.cta_head(),
                    ctx.cta_batch(),
                ];
            lemma_q_tile_geom(ctx, w, dh);
            assert forall|a: int, d: int|
                0 <= a < geo.n_wgs && 0 <= d < geo.d_halves && ld.smem_addr
                    == #[trigger] ctx.q_tile_addr(a, d) implies w == a && dh == d by {
                lemma_q_tile_geom(ctx, a, d);
                if geo.d_halves == 1 {
                } else {
                }
            }
        }
    }
    assert(ld.remaining_bytes <= 8192 && chunk == ld.remaining_bytes);
    assert(element::width(Storage::Bf16) == 2);
    assert forall|r: int, c: int|
        #![trigger tc_swz_half_addr(ld.smem_addr, r, c)]
        0 <= r < rows as int && 0 <= c < 64 implies {
        let phys = tc_swz_half_addr(ld.smem_addr, r, c);
        let pos = seq![ctx.cta_batch(), h, row0 + r, col0 + c];
        let bits = old_bits(&ctx.inp, buf_id as int, pos);
        &&& 0 <= bits < 65536
        &&& (ld.mbar_addr == ctx.q_bar_addr() ==> bits as u16 == ctx.q_half(row0 + r, col0 + c))
        &&& (ld.mbar_addr != ctx.q_bar_addr() && ld.map_id == geo.k_map_id ==> bits as u16
            == ctx.k_half(row0 + r, col0 + c))
        &&& (ld.mbar_addr != ctx.q_bar_addr() && ld.map_id == geo.v_map_id ==> bits as u16
            == ctx.v_half(row0 + r, col0 + c))
        &&& smem_halves(post.smem).dom().contains(phys)
        &&& smem_halves(post.smem)[phys] == bits as u16
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
            Cut::point(Storage::Bf16.decode(bits)),
        )
        &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
    } by {
        lemma_tma_4d_elem_geom(rows, (col0, row0, h, ctx.cta_batch()), ld.smem_addr, (r, c));
        lemma_qkv_mem_cell(ctx, pre, buf_id, heads, h, (row0 + r, col0 + c));
        let ei = 64 * r + c;
        assert(tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei) == seq![
            ctx.cta_batch(),
            h,
            row0 + r,
            col0 + c,
        ]);
        let phys = tc_swz_half_addr(ld.smem_addr, r, c);
        let pos = seq![ctx.cta_batch(), h, row0 + r, col0 + c];
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.members()[0], buf_id, pos);
        assert(post.smem.get(phys) == Some(ctx.mem[ga]));
        assert(post.smem.get(phys + 1) == Some(ctx.mem[ga + 1]));

    }
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + (
        ld.total_bytes as int) implies #[trigger] post.smem.dom().contains(a)
        && !post.smem_unpublished_generic.dom().contains(a) && !post.smem_last_write.dom().contains(
        a,
    ) && !post.smem_last_reads.dom().contains(a) && post.smem_tma_sync.get(a) == Some(
        (ld.mbar_addr, ld.generation),
    ) by {
        let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
        lemma_tma_swizzle_involution(SwizzleKind::Xor128B, a);
        lemma_xor128_same_row(a);
        assert(ld.smem_addr <= lin < ld.smem_addr + (rows as int) * 128);
        let off = lin - ld.smem_addr;
        let r = off / 128;
        let c = (off % 128) / 2;
        lemma_tma_4d_elem_geom(rows, (col0, row0, h, ctx.cta_batch()), ld.smem_addr, (r, c));
        let phys = tc_swz_half_addr(ld.smem_addr, r, c);
        assert(lin == ld.smem_addr + 2 * (64 * r + c) || lin == ld.smem_addr + 2 * (64 * r + c)
            + 1);
        if lin == ld.smem_addr + 2 * (64 * r + c) + 1 {
            lemma_tma_swizzle_involution(SwizzleKind::Xor128B, phys + 1);
        }
        assert(a == phys || a == phys + 1);
    }
}

} // verus!
