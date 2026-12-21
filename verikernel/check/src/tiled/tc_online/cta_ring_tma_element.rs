//! Concrete service data and the two bytes contributed by each element.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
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

pub open spec fn tc_service_data(ctx: TcCtaCtx, pre: CtaState) -> (
    Seq<MemoryEvent>,
    Map<int, int>,
    Map<int, (Storage, verimath_model::analysis::Cut)>,
) {
    let ld = pre.pending_loads[0];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let buf_id = m.buf_id;
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let c0 = ctx.members()[0];
    let reads = Seq::new(
        elems,
        |ei: int|
            {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                let ga = cell_address(&ctx.s, &ctx.inp, c0, buf_id, pos);
                MemoryEvent {
                    step_index: pre.events[0].len() + ei as nat,
                    pc: ld.issue_pc,
                    is_write: false,
                    addr: ga,
                    width: 2nat,
                    bytes: Seq::new(2nat, |j: int| ctx.mem[ga + j]),
                }
            },
    );
    let span = vstd::set_lib::set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    let even_span = span.filter(|a: int| a % 2 == 0);
    let next_smem = Map::new(
        pre.smem.dom().union(span),
        |a: int|
            if span.contains(a) {
                let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
                let ei = (lin - ld.smem_addr) / 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                ctx.mem[cell_address(&ctx.s, &ctx.inp, c0, buf_id, pos) + (lin - ld.smem_addr) % 2]
            } else {
                pre.smem[a]
            },
    );
    let next_ideal = Map::new(
        pre.smem_ideal.dom().difference(span).union(even_span),
        |a: int|
            if even_span.contains(a) {
                let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
                let ei = (lin - ld.smem_addr) / 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                (
                    Storage::Bf16,
                    cell_ideal_value(&ctx.s, &ctx.inp, c0, ctx.mem, pre.global_ideal, buf_id, pos),
                )
            } else {
                pre.smem_ideal[a]
            },
    );
    (reads, next_smem, next_ideal)
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_service_element(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    post: CtaState,
    reads: Seq<MemoryEvent>,
    ei: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        pre.pending_loads.len() > 0,
        (reads, post.smem, post.smem_ideal) == tc_service_data(ctx, pre),
        ({
            let m = ctx.l.tensor_maps@[pre.pending_loads[0].map_id as int];
            0 <= ei < tma_box_elements(m.box_dims@, m.elem_strides@)
        }),
    ensures
        ({
            let ld = pre.pending_loads[0];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let buf_id = m.buf_id;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let c0 = ctx.members()[0];
            let sh = buffer_shape(&ctx.s, &ctx.inp, buf_id as int);
            {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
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
            }
        }),
{
    hide(tma_global_pos);
    hide(tma_swizzle_addr);
    hide(tma_tile_shape);
    hide(tma_box_elements);
    hide(inside);
    hide(tc_pending_load_ok);
    hide(cell_address);
    hide(cell_ideal_value);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_pending_load_clean_mem(ctx, pre, g);
    let ld = pre.pending_loads[0];
    let geo = ctx.geo();
    let sp = ctx.sp();
    assert(tc_pending_load_ok(ctx, g, ld) && cta_state_shapes(pre, ctx.n_threads())) by {
        reveal(tc_inv_pending);
        reveal(tc_inv_shapes);
    }
    lemma_load_layout(ctx, pre, g, 0);
    let mb = ld.mbar_addr;

    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let (rows, buf_id, heads, h, param_id) = if mb == ctx.q_bar_addr() {
        (64u32, sp.q_buf, sp.heads as int, ctx.cta_head(), geo.q_param_id)
    } else if ld.map_id == geo.k_map_id {
        (geo.bc, sp.k_buf, sp.kv_heads as int, ctx.kv_head(), geo.k_param_id)
    } else {
        (geo.bc, sp.v_buf, sp.kv_heads as int, ctx.kv_head(), geo.v_param_id)
    };
    let elems = (64 * (rows as int)) as nat;
    let c0 = ctx.members()[0];
    let span = vstd::set_lib::set_int_range(ld.smem_addr, ld.smem_addr + ld.total_bytes);
    let even_span = span.filter(|a: int| a % 2 == 0);
    assert(element::width(Storage::Bf16) == 2 && tma_box_elements(m.box_dims@, m.elem_strides@)
        == elems as int) by {
        lemma_tma_4d_elem_geom(
            rows,
            (ld.coords[0], ld.coords[1], h, ctx.cta_batch()),
            ld.smem_addr,
            (0, 0),
        );
    }

    assert(reads[ei].step_index == pre.events[0].len() + ei);
    let r = ei / 64;
    let c = ei % 64;
    lemma_tma_4d_elem_geom(
        rows,
        (ld.coords[0], ld.coords[1], h, ctx.cta_batch()),
        ld.smem_addr,
        (r, c),
    );
    lemma_qkv_mem_cell(ctx, pre, buf_id, heads, h, (ld.coords[1] + r, ld.coords[0] + c));
    let phys = tc_swz_half_addr(ld.smem_addr, r, c);
    assert(ei == 64 * r + c);
    assert(tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei) == seq![
        ctx.cta_batch(),
        h,
        ld.coords[1] + r,
        ld.coords[0] + c,
    ]);
    assert(span.contains(phys) && span.contains(phys + 1) && even_span.contains(phys));
    assert(tma_swizzle_addr(phys, SwizzleKind::Xor128B) == ld.smem_addr + ei * 2
        && tma_swizzle_addr(phys + 1, SwizzleKind::Xor128B) == ld.smem_addr + ei * 2 + 1);
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    let ga = cell_address(&ctx.s, &ctx.inp, c0, buf_id, pos);
    assert(post.smem.get(phys) == Some(ctx.mem[ga]));
    assert(post.smem.get(phys + 1) == Some(ctx.mem[ga + 1]));
    assert(post.smem_ideal.get(phys) == Some(
        (
            Storage::Bf16,
            cell_ideal_value(&ctx.s, &ctx.inp, c0, ctx.mem, pre.global_ideal, buf_id, pos),
        ),
    ));

}

} // verus!
