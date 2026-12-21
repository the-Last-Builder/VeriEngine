//! Canonical `cta_step_tma_service` progress witness: whenever
//! `pre.pending_loads.len() > 0`, the TMA engine can atomically complete
//! `pre.pending_loads[0]` in a single step (`chunk == remaining_bytes`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
use super::cta_ring_tma_debt::*;
use super::cta_ring_tma_element::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_tma_kv::*;
use super::cta_tma_q::*;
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

proof fn lemma_service_elements(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    post: CtaState,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
        (reads, post.smem, post.smem_ideal) == tc_service_data(ctx, pre),
    ensures
        ({
            let ld = pre.pending_loads[0];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let buf_id = m.buf_id;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let c0 = ctx.members()[0];
            let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
            &&& (forall|ei: int|
                0 <= ei < elems as int ==> {
                    let pos = #[trigger] tma_global_pos(
                        m.box_dims@,
                        m.elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, SwizzleKind::Xor128B);
                    let ga = cell_address(&ctx.s, &ctx.inp, c0, buf_id, pos);
                    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
                    &&& inside(sh, pos) && spec_bytes_initialized(ctx.mem, ga, 2)
                    &&& (forall|a: int|
                        phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(
                            ctx.mem[ga + (a - phys)],
                        ))
                    &&& post.smem_ideal.get(phys) == Some(
                        (
                            Storage::Bf16,
                            cell_ideal_value(
                                &ctx.s,
                                &ctx.inp,
                                c0,
                                ctx.mem,
                                pre.global_ideal,
                                buf_id,
                                pos,
                            ),
                        ),
                    )
                    &&& exists|ri: int|
                        0 <= ri < reads.len() && #[trigger] reads[ri] == (MemoryEvent {
                            step_index: pre.events[0].len() + ri as nat,
                            pc: ld.issue_pc,
                            is_write: false,
                            addr: ga,
                            width: 2nat,
                            bytes: Seq::new(2nat, |j: int| ctx.mem[ga + j]),
                        })
                    &&& reads[ei] == (MemoryEvent {
                        step_index: pre.events[0].len() + ei as nat,
                        pc: ld.issue_pc,
                        is_write: false,
                        addr: ga,
                        width: 2nat,
                        bytes: Seq::new(2nat, |j: int| ctx.mem[ga + j]),
                    })
                })
        }),
{
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    hide(tma_box_elements);
    hide(inside);
    hide(tc_pending_load_ok);
    hide(cell_address);
    hide(cell_ideal_value);
    hide(tc_service_data);
    lemma_load_layout(ctx, pre, g, 0);
    let ld = pre.pending_loads[0];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let buf_id = m.buf_id;
    let c0 = ctx.members()[0];
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
    assert(reads.len() == elems) by {
        reveal(tc_service_data);
    }
    assert(ld.total_bytes == 2 * elems && element::width(Storage::Bf16) == 2);
    assert forall|ei: int| 0 <= ei < elems as int implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, SwizzleKind::Xor128B);
        let ga = cell_address(&ctx.s, &ctx.inp, c0, buf_id, pos);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& inside(sh, pos) && spec_bytes_initialized(ctx.mem, ga, 2)
        &&& (forall|a: int|
            phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(
                ctx.mem[ga + (a - phys)],
            ))
        &&& post.smem_ideal.get(phys) == Some(
            (
                Storage::Bf16,
                cell_ideal_value(&ctx.s, &ctx.inp, c0, ctx.mem, pre.global_ideal, buf_id, pos),
            ),
        )
        &&& exists|ri: int|
            0 <= ri < reads.len() && #[trigger] reads[ri] == (MemoryEvent {
                step_index: pre.events[0].len() + ri as nat,
                pc: ld.issue_pc,
                is_write: false,
                addr: ga,
                width: 2nat,
                bytes: Seq::new(2nat, |j: int| ctx.mem[ga + j]),
            })
        &&& reads[ei] == (MemoryEvent {
            step_index: pre.events[0].len() + ei as nat,
            pc: ld.issue_pc,
            is_write: false,
            addr: ga,
            width: 2nat,
            bytes: Seq::new(2nat, |j: int| ctx.mem[ga + j]),
        })
    } by {
        lemma_service_element(ctx, pre, g, post, reads, ei);
    }

}

proof fn lemma_service_reads(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    post: CtaState,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
        (reads, post.smem, post.smem_ideal) == tc_service_data(ctx, pre),
    ensures
        ({
            let ld = pre.pending_loads[0];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let buf_id = m.buf_id;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let c0 = ctx.members()[0];
            let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
            &&& (forall|ri: int|
                0 <= ri < reads.len() ==> {
                    let e = #[trigger] reads[ri];
                    !e.is_write && e.bytes == Seq::new(2nat, |j: int| ctx.mem[e.addr + j])
                        && exists|ei: int|
                        0 <= ei < elems as int && inside(
                            sh,
                            #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        ) && event_at(
                            &ctx.s,
                            &ctx.inp,
                            c0,
                            e,
                            buf_id,
                            tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        )
                })
        }),
{
    hide(tma_global_pos);
    hide(tma_box_elements);
    hide(inside);
    hide(tc_pending_load_ok);
    hide(cell_address);
    hide(cell_ideal_value);
    hide(tc_service_data);
    lemma_load_layout(ctx, pre, g, 0);
    let ld = pre.pending_loads[0];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let buf_id = m.buf_id;
    let c0 = ctx.members()[0];
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
    assert(reads.len() == elems) by {
        reveal(tc_service_data);
    }
    assert(ld.total_bytes == 2 * elems && element::width(Storage::Bf16) == 2);
    assert forall|ri: int| 0 <= ri < reads.len() implies {
        let e = #[trigger] reads[ri];
        !e.is_write && e.bytes == Seq::new(2nat, |j: int| ctx.mem[e.addr + j]) && exists|ei: int|
            0 <= ei < elems as int && inside(
                sh,
                #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            ) && event_at(
                &ctx.s,
                &ctx.inp,
                c0,
                e,
                buf_id,
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            )
    } by {
        lemma_service_element(ctx, pre, g, post, reads, ri);
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ri);
        assert(inside(sh, pos) && event_at(&ctx.s, &ctx.inp, c0, reads[ri], buf_id, pos));
    }

}

proof fn lemma_service_domain(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    post: CtaState,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
        (reads, post.smem, post.smem_ideal) == tc_service_data(ctx, pre),
    ensures
        ({
            let ld = pre.pending_loads[0];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let buf_id = m.buf_id;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let c0 = ctx.members()[0];
            let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                    0 <= ei < elems as int ==> a != #[trigger] tma_swizzle_addr(
                        ld.smem_addr + ei * 2,
                        SwizzleKind::Xor128B,
                    )) ==> (#[trigger] post.smem_ideal.get(a)) is None)
            &&& (forall|a: int|
                !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (#[trigger] post.smem.get(
                    a,
                )) == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a))
        }),
{
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    hide(tma_box_elements);
    hide(tc_pending_load_ok);
    lemma_load_layout(ctx, pre, g, 0);
    let ld = pre.pending_loads[0];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert(reads.len() == elems) by {
        reveal(tc_service_data);
    }
    assert(ld.total_bytes == 2 * elems && element::width(Storage::Bf16) == 2);
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
            0 <= ei < elems as int ==> a != #[trigger] tma_swizzle_addr(
                ld.smem_addr + ei * 2,
                SwizzleKind::Xor128B,
            )) implies (#[trigger] post.smem_ideal.get(a)) is None by {
        if a % 2 == 0 {
            let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
            lemma_tma_swizzle_involution(SwizzleKind::Xor128B, a);
            lemma_xor128_same_row(a);
            assert(ld.smem_addr <= lin < ld.smem_addr + ld.total_bytes && lin % 2 == 0);
            let ei = (lin - ld.smem_addr) / 2;
            assert(0 <= ei < elems as int && a == tma_swizzle_addr(
                ld.smem_addr + ei * 2,
                SwizzleKind::Xor128B,
            ));
        }
    }
    assert forall|a: int| !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) implies (
    #[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(
        a,
    ) by {}
}

/// Construct a canonical single-chunk completion witness for `pre.pending_loads[0]`.
#[verifier::rlimit(20)]
pub proof fn lemma_tma_service_exists(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (step: (
    CtaState,
    u32,
    Seq<MemoryEvent>,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
    ensures
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            step.0,
            0,
            step.1,
            step.2,
        ),
        step.1 as nat == pre.pending_loads[0].remaining_bytes,
{
    hide(tc_service_data);
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    hide(tma_tile_shape);
    hide(inside);
    hide(tc_pending_load_ok);
    hide(cell_address);
    hide(cell_ideal_value);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_pending_load_clean_mem(ctx, pre, g);
    let ld = pre.pending_loads[0];
    assert(tc_pending_load_ok(ctx, g, ld) && cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(tc_inv_pending);
        reveal(tc_inv_shapes);
    }
    lemma_load_layout(ctx, pre, g, 0);
    let mb = ld.mbar_addr;
    let chunk = ld.remaining_bytes as u32;
    lemma_chunk_ready(ctx, pre, g);
    let (reads, next_smem, next_ideal) = tc_service_data(ctx, pre);
    let span = vstd::set_lib::set_int_range(ld.smem_addr, ld.smem_addr + ld.total_bytes);
    let next_b = phase::change(pre.barriers[mb], phase::Change::Complete(chunk))->Some_0;
    let post = CtaState {
        events: pre.events.update(0, pre.events[0] + reads),
        smem: next_smem,
        smem_ideal: next_ideal,
        smem_last_write: Map::new(
            pre.smem_last_write.dom().difference(span),
            |a: int| pre.smem_last_write[a],
        ),
        smem_last_reads: Map::new(
            pre.smem_last_reads.dom().difference(span),
            |a: int| pre.smem_last_reads[a],
        ),
        smem_tma_sync: Map::new(
            pre.smem_tma_sync.dom().union(span),
            |a: int|
                if span.contains(a) {
                    (mb, ld.generation)
                } else {
                    pre.smem_tma_sync[a]
                },
        ),
        smem_unpublished_generic: Map::new(
            pre.smem_unpublished_generic.dom().difference(span),
            |a: int| pre.smem_unpublished_generic[a],
        ),
        barriers: pre.barriers.insert(mb, next_b),
        pending_loads: pre.pending_loads.remove(0),
        ..pre
    };
    lemma_service_elements(ctx, pre, g, post, reads);
    lemma_service_reads(ctx, pre, g, post, reads);
    lemma_service_domain(ctx, pre, g, post, reads);
    assert(element::width(Storage::Bf16) == 2);
    reveal(cta_step_tma_service);
    (post, chunk, reads)
}

} // verus!
