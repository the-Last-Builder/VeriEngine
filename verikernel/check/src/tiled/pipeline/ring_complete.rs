//! Constructive one-chunk completion existence proof for `cta_step_tma_service`
//! (used by `cta_extension` progress proofs).
use super::ring_service::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

proof fn lemma_tma_complete_pos(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    is_a: bool,
    rows: u32,
    buf: u32,
    batch_c: int,
    row_c: int,
    k_c: int,
    coords: Seq<int>,
    ei: int,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        binding(s, l, inp, ctx0, mem),
        rows == (if is_a {
            rl.tile_m
        } else {
            rl.tile_n
        }),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
        coords =~= if rl.batch_dim is Some {
            seq![k_c, row_c, batch_c]
        } else {
            seq![k_c, row_c]
        },
        0 <= k_c && k_c + (rl.tile_k as int) <= cs.k_dim.eval(inp),
        0 <= row_c && row_c + (rows as int) <= (if is_a {
            cs.m_dim.eval(inp)
        } else {
            cs.n_dim.eval(inp)
        }),
        match rl.batch_dim {
            None => true,
            Some((_, bd)) => 0 <= batch_c < bd.eval(inp),
        },
        0 <= ei < (rows as int) * (rl.tile_k as int),
    ensures
        ({
            let m = l.tensor_maps@[(if is_a {
                rl.a_map_id
            } else {
                rl.b_map_id
            }) as int];
            let pos = tma_global_pos(m.box_dims@, m.elem_strides@, coords, ei);
            let ga = cell_address(s, inp, ctx0, buf, pos);
            &&& inside(buffer_shape(s, inp, buf as int), pos)
            &&& spec_bytes_initialized(mem, ga, 2)
        }),
{
    reveal(binding);
    let is_3d = rl.batch_dim is Some;
    let m = l.tensor_maps@[(if is_a {
        rl.a_map_id
    } else {
        rl.b_map_id
    }) as int];
    assert(m.box_dims@ =~= if is_3d {
        seq![rl.tile_k, rows, 1u32]
    } else {
        seq![rl.tile_k, rows]
    });
    assert(m.elem_strides@ =~= if is_3d {
        seq![1u32, 1u32, 1u32]
    } else {
        seq![1u32, 1u32]
    });
    let row = ei / (rl.tile_k as int);
    let kk = ei % (rl.tile_k as int);
    lemma_fundamental_div_mod(ei, rl.tile_k as int);
    lemma_mod_bound(ei, rl.tile_k as int);
    assert(0 <= row < rows as int) by (nonlinear_arith)
        requires
            0 <= ei < (rows as int) * (rl.tile_k as int),
            ei == (rl.tile_k as int) * row + kk,
            0 <= kk < rl.tile_k as int,
    ;
    lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, batch_c, row_c, k_c, row, kk);
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, coords, ei);
    assert(inside(buffer_shape(s, inp, buf as int), pos));
    assert(cell(s, inp, buf, pos) && readable_buffer(s, buf as int));
}

proof fn lemma_tma_complete_phys(sw: SwizzleKind, smem_addr: int, rows: int, tile_k: int, ei: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        smem_addr >= 0 && smem_addr % tma_base_align(sw) == 0,
        rows > 0 && tile_k >= 16,
        tma_box_row_bytes_valid(sw, 2 * tile_k),
        0 <= ei < rows * tile_k,
    ensures
        ({
            let phys = swz_byte(smem_addr + ei * 2, sw);
            &&& smem_addr <= phys && phys + 2 <= smem_addr + 2 * rows * tile_k
            &&& phys % 2 == 0
            &&& swz_byte(phys, sw) == smem_addr + ei * 2
            &&& swz_byte(phys + 1, sw) == smem_addr + ei * 2 + 1
            &&& (swz_byte(phys, sw) - smem_addr) / 2 == ei
            &&& (swz_byte(phys, sw) - smem_addr) % 2 == 0
            &&& (swz_byte(phys + 1, sw) - smem_addr) / 2 == ei
            &&& (swz_byte(phys + 1, sw) - smem_addr) % 2 == 1
        }),
{
    assert(smem_addr % 16 == 0) by {
        match sw {
            SwizzleKind::Linear => {
                lemma_fundamental_div_mod(smem_addr, 128);
            },
            SwizzleKind::Xor32B => {
                lemma_fundamental_div_mod(smem_addr, 256);
            },
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(smem_addr, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(smem_addr, 1024);
            },
            SwizzleKind::Pad16B => {},
        }
    }
    let x = smem_addr + 2 * ei;
    assert(smem_addr <= x < smem_addr + 2 * rows * tile_k && ei * 2 == 2 * ei) by (nonlinear_arith)
        requires
            0 <= ei < rows * tile_k,
            x == smem_addr + 2 * ei,
    ;
    let (_, _, row, kk) = lemma_tile_idx_decomp(smem_addr, rows, tile_k, x);
    let phys = swz_byte(x, sw);
    lemma_swz_byte_in_tile_range(sw, smem_addr, row, 2 * kk, rows, 2 * tile_k);
    lemma_swz_byte_parity(sw, x, 1);
    lemma_swz_byte_involution(sw, x);
    lemma_swz_byte_involution(sw, x + 1);
    let _ = lemma_swz_byte_inv_core(sw, smem_addr, rows, tile_k, phys);
    lemma_fundamental_div_mod_converse(2 * ei, 2, ei, 0);
    lemma_fundamental_div_mod_converse(2 * ei + 1, 2, ei, 1);
}

#[verifier::opaque]
spec fn complete_next_smem(
    s: &OpSpec,
    m: CoreTensorMapDecl,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre_smem: Map<int, int>,
    ld: PendingTmaLoad,
) -> Map<int, int> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(
        pre_smem.dom().union(span),
        |a: int|
            if ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int) {
                let lin = swz_byte(a, m.swizzle);
                let ei = (lin - ld.smem_addr) / 2;
                let off = (lin - ld.smem_addr) % 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                mem[cell_address(s, inp, ctx0, m.buf_id, pos) + off]
            } else {
                pre_smem[a]
            },
    )
}

#[verifier::opaque]
spec fn complete_next_smem_ideal(
    s: &OpSpec,
    m: CoreTensorMapDecl,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre_ideal: Map<int, (Storage, Cut)>,
    global_ideal: Map<int, Cut>,
    ld: PendingTmaLoad,
) -> Map<int, (Storage, Cut)> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(
        pre_ideal.dom().difference(span).union(span.filter(|a: int| a % 2 == 0)),
        |a: int|
            if ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int) {
                let lin = swz_byte(a, m.swizzle);
                let ei = (lin - ld.smem_addr) / 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                (Storage::Bf16, cell_ideal_value(s, inp, ctx0, mem, global_ideal, m.buf_id, pos))
            } else {
                pre_ideal[a]
            },
    )
}

proof fn lemma_tma_complete_non_elem_none(
    s: &OpSpec,
    m: CoreTensorMapDecl,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre_ideal: Map<int, (Storage, Cut)>,
    global_ideal: Map<int, Cut>,
    ld: PendingTmaLoad,
    rows: int,
    tile_k: int,
    elems: nat,
)
    requires
        !matches!(m.swizzle, SwizzleKind::Pad16B),
        ld.smem_addr >= 0 && ld.smem_addr % tma_base_align(m.swizzle) == 0,
        rows > 0 && tile_k >= 16,
        tma_box_row_bytes_valid(m.swizzle, 2 * tile_k),
        elems == (rows * tile_k) as nat,
        ld.total_bytes == 2 * elems,
    ensures
        ({
            let ns_ideal = complete_next_smem_ideal(
                s,
                m,
                inp,
                ctx0,
                mem,
                pre_ideal,
                global_ideal,
                ld,
            );
            forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                    0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                        ld.smem_addr + ei * 2,
                        m.swizzle,
                    )) ==> (#[trigger] ns_ideal.get(a)) is None
        }),
{
    reveal(complete_next_smem_ideal);
    let ns_ideal = complete_next_smem_ideal(s, m, inp, ctx0, mem, pre_ideal, global_ideal, ld);
    assert(ld.total_bytes as int == 2 * rows * tile_k) by (nonlinear_arith)
        requires
            ld.total_bytes == 2 * elems,
            elems == (rows * tile_k) as nat,
            rows > 0 && tile_k >= 16,
    ;
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                ld.smem_addr + ei * 2,
                m.swizzle,
            )) implies (#[trigger] ns_ideal.get(a)) is None by {
        let _ = lemma_swz_byte_inv_core(m.swizzle, ld.smem_addr, rows, tile_k, a);
        if a % 2 == 0 {
            let ei = (swz_byte(a, m.swizzle) - ld.smem_addr) / 2;
            lemma_swz_byte_def(ld.smem_addr + ei * 2, m.swizzle);
            assert(ei * 2 == 2 * ei);
            assert(a == tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle));
            assert(false);
        }
    }
}

proof fn lemma_tma_complete_one_elem_smem(
    s: &OpSpec,
    m: CoreTensorMapDecl,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre_smem: Map<int, int>,
    pre_ideal: Map<int, (Storage, Cut)>,
    global_ideal: Map<int, Cut>,
    ld: PendingTmaLoad,
    rows: int,
    tile_k: int,
    elems: nat,
    ei: int,
)
    requires
        !matches!(m.swizzle, SwizzleKind::Pad16B),
        ld.smem_addr >= 0 && ld.smem_addr % tma_base_align(m.swizzle) == 0,
        rows > 0 && tile_k >= 16,
        tma_box_row_bytes_valid(m.swizzle, 2 * tile_k),
        elems == (rows * tile_k) as nat,
        ld.total_bytes == 2 * elems,
        0 <= ei < elems,
    ensures
        ({
            let ns = complete_next_smem(s, m, inp, ctx0, mem, pre_smem, ld);
            let nsi = complete_next_smem_ideal(s, m, inp, ctx0, mem, pre_ideal, global_ideal, ld);
            let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
            let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
            let ga = cell_address(s, inp, ctx0, m.buf_id, pos);
            &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
            &&& (forall|a: int|
                phys <= a < phys + 2 ==> (#[trigger] ns.get(a)) == Some(mem[ga + (a - phys)]))
            &&& nsi.get(phys) == Some(
                (Storage::Bf16, cell_ideal_value(s, inp, ctx0, mem, global_ideal, m.buf_id, pos)),
            )
        }),
{
    reveal(complete_next_smem);
    reveal(complete_next_smem_ideal);
    assert(ld.total_bytes as int == 2 * rows * tile_k) by (nonlinear_arith)
        requires
            ld.total_bytes == 2 * elems,
            elems == (rows * tile_k) as nat,
            rows > 0 && tile_k >= 16,
    ;
    lemma_tma_complete_phys(m.swizzle, ld.smem_addr, rows, tile_k, ei);
    lemma_swz_byte_def(ld.smem_addr + ei * 2, m.swizzle);
}

proof fn lemma_tma_complete_outside(
    s: &OpSpec,
    m: CoreTensorMapDecl,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre_smem: Map<int, int>,
    pre_ideal: Map<int, (Storage, Cut)>,
    global_ideal: Map<int, Cut>,
    ld: PendingTmaLoad,
)
    ensures
        ({
            let ns = complete_next_smem(s, m, inp, ctx0, mem, pre_smem, ld);
            let nsi = complete_next_smem_ideal(s, m, inp, ctx0, mem, pre_ideal, global_ideal, ld);
            forall|a: int|
                !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (#[trigger] ns.get(a))
                    == pre_smem.get(a) && nsi.get(a) == pre_ideal.get(a)
        }),
{
    reveal(complete_next_smem);
    reveal(complete_next_smem_ideal);
}

spec fn tma_complete_elem_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    reads: Seq<MemoryEvent>,
    ei: int,
) -> bool {
    let ld = pre.pending_loads[0];
    let m = l.tensor_maps@[ld.map_id as int];
    let buf = m.buf_id;
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
    let ga = cell_address(s, inp, ctx0, buf, pos);
    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
    &&& inside(buffer_shape(s, inp, buf as int), pos)
    &&& spec_bytes_initialized(mem, ga, 2)
    &&& (forall|a: int|
        phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(mem[ga + (a - phys)]))
    &&& post.smem_ideal.get(phys) == Some(
        (Storage::Bf16, cell_ideal_value(s, inp, ctx0, mem, pre.global_ideal, buf, pos)),
    )
    &&& exists|ri: int|
        0 <= ri < reads.len() && (#[trigger] reads[ri]) == (MemoryEvent {
            step_index: pre.events[0].len() + ri as nat,
            pc: ld.issue_pc,
            is_write: false,
            addr: ga,
            width: 2,
            bytes: Seq::new(2, |j: int| mem[ga + j]),
        })
}

/// Pure `cta_step_tma_service` packaging lemma (zero `Map::new` or `swz_byte` inside).
proof fn lemma_tma_service_cta_pack(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    chunk: u32,
    reads: Seq<MemoryEvent>,
    next_b: phase::Phase,
    elems: nat,
)
    requires
        contexts.len() > 0 && pre.threads.len() == contexts.len() && pre.events.len()
            == contexts.len(),
        pre.pending_loads.len() > 0 && pre.threads[0].mem == mem,
        ({
            let ld = pre.pending_loads[0];
            let m = l.tensor_maps@[ld.map_id as int];
            let buf = m.buf_id;
            let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
            &&& ld.issuer == 0 && (ld.map_id as int) < l.tensor_maps@.len()
            &&& buffer_dtype_at(s, buf as int) == Storage::Bf16
            &&& chunk as nat == ld.remaining_bytes && 0 < chunk <= ld.total_bytes
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) == Some(
                next_b,
            )
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == elems
            &&& post == (CtaState {
                events: pre.events.update(0, pre.events[0] + reads),
                smem: post.smem,
                smem_ideal: post.smem_ideal,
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
                            (ld.mbar_addr, ld.generation)
                        } else {
                            pre.smem_tma_sync[a]
                        },
                ),
                smem_unpublished_generic: Map::new(
                    pre.smem_unpublished_generic.dom().difference(span),
                    |a: int| pre.smem_unpublished_generic[a],
                ),
                barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                pending_loads: pre.pending_loads.remove(0),
                ..pre
            })
        }),
        forall|a: int|
            !(pre.pending_loads[0].smem_addr <= a < pre.pending_loads[0].smem_addr
                + pre.pending_loads[0].total_bytes) ==> (#[trigger] post.smem.get(a))
                == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a),
        forall|a: int|
            pre.pending_loads[0].smem_addr <= a < pre.pending_loads[0].smem_addr
                + pre.pending_loads[0].total_bytes && (forall|ei: int|
                0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                    pre.pending_loads[0].smem_addr + ei * 2,
                    l.tensor_maps@[pre.pending_loads[0].map_id as int].swizzle,
                )) ==> (#[trigger] post.smem_ideal.get(a)) is None,
        forall|ei: int|
            0 <= ei < elems ==> #[trigger] tma_complete_elem_ok(
                s,
                l,
                inp,
                contexts[0],
                mem,
                pre,
                post,
                reads,
                ei,
            ),
        forall|ri: int|
            0 <= ri < reads.len() ==> {
                let ld = pre.pending_loads[0];
                let m = l.tensor_maps@[ld.map_id as int];
                let buf = m.buf_id;
                let e = #[trigger] reads[ri];
                !e.is_write && e.bytes == Seq::new(2, |j: int| mem[e.addr + j]) && exists|ei: int|
                    #![trigger tma_global_pos(l.tensor_maps@[pre.pending_loads[0].map_id as int].box_dims@, l.tensor_maps@[pre.pending_loads[0].map_id as int].elem_strides@, pre.pending_loads[0].coords, ei)]
                    0 <= ei < elems && inside(
                        buffer_shape(s, inp, buf as int),
                        tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                    ) && event_at(
                        s,
                        inp,
                        contexts[0],
                        e,
                        buf,
                        tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                    )
            },
    ensures
        cta_step_tma_service(s, l, inp, contexts, pre, post, 0, chunk, reads),
{
    let ld = pre.pending_loads[0];
    let m = l.tensor_maps@[ld.map_id as int];
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    assert(verikernel_model::effects::element::width(Storage::Bf16) == 2nat);
    assert(post.smem_last_write =~= Map::new(
        pre.smem_last_write.dom().difference(span),
        |a: int| pre.smem_last_write[a],
    )) by {};
    assert(post.smem_last_reads =~= Map::new(
        pre.smem_last_reads.dom().difference(span),
        |a: int| pre.smem_last_reads[a],
    )) by {};
    assert(post.smem_tma_sync =~= Map::new(
        pre.smem_tma_sync.dom().union(span),
        |a: int|
            if span.contains(a) {
                (ld.mbar_addr, ld.generation)
            } else {
                pre.smem_tma_sync[a]
            },
    )) by {};
    assert(post.smem_unpublished_generic =~= Map::new(
        pre.smem_unpublished_generic.dom().difference(span),
        |a: int| pre.smem_unpublished_generic[a],
    )) by {};
    assert forall|ei: int| 0 <= ei < elems implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
        let ga = cell_address(s, inp, contexts[0], m.buf_id, pos);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& inside(buffer_shape(s, inp, m.buf_id as int), pos)
        &&& spec_bytes_initialized(mem, ga, 2)
        &&& (forall|a: int|
            phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(mem[ga + (a - phys)]))
        &&& post.smem_ideal.get(phys) == Some(
            (
                Storage::Bf16,
                cell_ideal_value(s, inp, contexts[0], mem, pre.global_ideal, m.buf_id, pos),
            ),
        )
        &&& exists|ri: int|
            0 <= ri < reads.len() && (#[trigger] reads[ri]) == (MemoryEvent {
                step_index: pre.events[0].len() + ri as nat,
                pc: ld.issue_pc,
                is_write: false,
                addr: ga,
                width: 2,
                bytes: Seq::new(2, |j: int| mem[ga + j]),
            })
    } by {
        assert(tma_complete_elem_ok(s, l, inp, contexts[0], mem, pre, post, reads, ei));
    }
    reveal(cta_step_tma_service);
}

/// Constructive one-chunk completion of `pre.pending_loads[0]` for `cta_extension` progress.
pub proof fn lemma_tma_service_complete_exists(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
) -> (res: (CtaState, u32, Seq<MemoryEvent>))
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        binding(s, l, inp, contexts[0], mem),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        pre.events.len() == rl.num_threads as nat,
        pre.pending_loads.len() > 0,
        pre.threads[0].mem == mem,
        (num_iters as int) * (rl.tile_k as int) <= cs.k_dim.eval(inp),
        0 <= rl.m_axis.eval(contexts[0]) && (rl.m_axis.eval(contexts[0]) + 1) * (rl.tile_m as int)
            <= cs.m_dim.eval(inp),
        0 <= rl.n_axis.eval(contexts[0]) && (rl.n_axis.eval(contexts[0]) + 1) * (rl.tile_n as int)
            <= cs.n_dim.eval(inp),
        match rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(contexts[0]) < bd.eval(inp),
        },
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
        ),
    ensures
        ({
            let (post, chunk, reads) = res;
            &&& cta_step_tma_service(s, l, inp, contexts, pre, post, 0, chunk, reads)
            &&& post.pending_loads.len() + 1 == pre.pending_loads.len()
        }),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    assert(k_col < num_iters) by {
        reveal(ring_active_tiles);
    }
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let ld = pre.pending_loads[0];
    let is_a = ld.smem_addr == slot_a_addr(l, place, rl, s_cur);
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    let rows: u32 = if is_a {
        rl.tile_m
    } else {
        rl.tile_n
    };
    let sw = if is_a {
        rl.swizzle_a
    } else {
        rl.swizzle_b
    };
    let buf = if is_a {
        rl.lhs_buf
    } else {
        rl.rhs_buf
    };
    let is_3d = rl.batch_dim is Some;
    let m = l.tensor_maps@[ld.map_id as int];
    let chunk = ld.remaining_bytes as u32;
    assert(pre.barriers.dom().contains(ld.mbar_addr)) by {
        reveal(ring_bar_vis);
        reveal(ring_active_tiles);
    }
    assert(ld.issuer == 0 && ld.mbar_addr == full_bar_addr(l, place, rl, s_cur) && ld.generation
        == lap && 0 < ld.remaining_bytes <= ld.total_bytes && (if is_a {
        ta.a_state == 1 && ld.map_id == rl.a_map_id && ld.total_bytes == rl.a_bytes as nat
    } else {
        ta.b_state == 1 && ld.map_id == rl.b_map_id && ld.smem_addr == slot_b_addr(
            l,
            place,
            rl,
            s_cur,
        ) && ld.total_bytes == rl.b_bytes as nat
    })) by {
        reveal(ring_active_tiles);
    }
    let b = pre.barriers[ld.mbar_addr];
    assert(b.address == ld.mbar_addr && b.expected == 1 && b.generation == lap && phase::valid(b)
        && phase::in_range(-(chunk as int)) && phase::in_range(b.debt - (chunk as int))) by {
        reveal(ring_full_bars);
        reveal(ring_active_tiles);
    }
    let next_b = phase::change(b, phase::Change::Complete(chunk))->Some_0;
    assert(phase::change(b, phase::Change::Complete(chunk)) == Some(next_b));
    let batch_c = match rl.batch_dim {
        None => 0int,
        Some((ba, _)) => ba.eval(contexts[0]),
    };
    let axis_v = (if is_a {
        rl.m_axis
    } else {
        rl.n_axis
    }).eval(contexts[0]);
    let row_c = axis_v * (rows as int);
    let k_c = (k_col as int) * (rl.tile_k as int);
    let elems = (rows as nat) * (rl.tile_k as nat);
    lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, batch_c, row_c, k_c, 0, 0);
    assert(m.box_dims@ =~= if is_3d {
        seq![rl.tile_k, rows, 1u32]
    } else {
        seq![rl.tile_k, rows]
    });
    assert(m.elem_strides@ =~= if is_3d {
        seq![1u32, 1u32, 1u32]
    } else {
        seq![1u32, 1u32]
    });
    assert(ld.coords =~= if is_3d {
        seq![k_c, row_c, batch_c]
    } else {
        seq![k_c, row_c]
    }) by {
        reveal(ring_active_tiles);
    }
    assert(row_c >= 0 && row_c + (rows as int) == (axis_v + 1) * (rows as int)) by (nonlinear_arith)
        requires
            axis_v >= 0 && rows >= 8,
            row_c == axis_v * (rows as int),
    ;
    assert(k_c >= 0 && k_c + (rl.tile_k as int) <= cs.k_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= k_col < num_iters,
            (num_iters as int) * (rl.tile_k as int) <= cs.k_dim.eval(inp),
            k_c == (k_col as int) * (rl.tile_k as int),
            rl.tile_k >= 16,
    ;
    assert(ld.total_bytes == 2 * elems) by (nonlinear_arith)
        requires
            ld.total_bytes == 2 * (rows as nat) * (rl.tile_k as nat),
            elems == (rows as nat) * (rl.tile_k as nat),
    ;
    lemma_tma_service_complete_build(
        s,
        l,
        cs,
        inp,
        contexts,
        mem,
        pre,
        rl,
        is_a,
        rows,
        buf,
        batch_c,
        row_c,
        k_c,
        elems,
        chunk,
        next_b,
    )
}

proof fn lemma_tma_service_complete_build(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    is_a: bool,
    rows: u32,
    buf: u32,
    batch_c: int,
    row_c: int,
    k_c: int,
    elems: nat,
    chunk: u32,
    next_b: phase::Phase,
) -> (res: (CtaState, u32, Seq<MemoryEvent>))
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        binding(s, l, inp, contexts[0], mem),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        pre.events.len() == rl.num_threads as nat,
        pre.pending_loads.len() > 0,
        pre.threads[0].mem == mem,
        rows == (if is_a {
            rl.tile_m
        } else {
            rl.tile_n
        }),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
        elems == (rows as nat) * (rl.tile_k as nat),
        row_c >= 0 && row_c + (rows as int) <= (if is_a {
            cs.m_dim
        } else {
            cs.n_dim
        }).eval(inp),
        k_c >= 0 && k_c + (rl.tile_k as int) <= cs.k_dim.eval(inp),
        match rl.batch_dim {
            None => true,
            Some((_, bd)) => 0 <= batch_c < bd.eval(inp),
        },
        ({
            let ld = pre.pending_loads[0];
            let m = l.tensor_maps@[ld.map_id as int];
            &&& ld.issuer == 0
            &&& ld.map_id == (if is_a {
                rl.a_map_id
            } else {
                rl.b_map_id
            })
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& ld.remaining_bytes == chunk as nat && 0 < chunk as nat <= ld.total_bytes
            &&& ld.total_bytes == 2 * elems
            &&& ld.smem_addr >= 0
            &&& ld.smem_addr % tma_base_align(m.swizzle) == 0
            &&& ld.coords == (if rl.batch_dim is Some {
                seq![k_c, row_c, batch_c]
            } else {
                seq![k_c, row_c]
            })
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) == Some(
                next_b,
            )
        }),
    ensures
        ({
            let (post, out_chunk, reads) = res;
            &&& cta_step_tma_service(s, l, inp, contexts, pre, post, 0, out_chunk, reads)
            &&& post.pending_loads.len() + 1 == pre.pending_loads.len()
        }),
{
    hide(binding);
    hide(ContractionSpec::valid);
    hide(RingLayout::valid);
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    let ld = pre.pending_loads[0];
    let m = l.tensor_maps@[ld.map_id as int];
    assert(rl.num_threads > 0 && (ld.map_id as int) < l.tensor_maps@.len() && m.buf_id == buf
        && buffer_dtype_at(s, buf as int) == Storage::Bf16
        && !matches!(m.swizzle, SwizzleKind::Pad16B) && rows > 0 && rl.tile_k >= 16
        && tma_box_row_bytes_valid(m.swizzle, 2 * (rl.tile_k as int)) && tma_box_elements(
        m.box_dims@,
        m.elem_strides@,
    ) == elems) by {
        reveal(RingLayout::valid);
        reveal(ContractionSpec::valid);
        let is_3d = rl.batch_dim is Some;
        assert(m.box_dims@ =~= if is_3d {
            seq![rl.tile_k, rows, 1u32]
        } else {
            seq![rl.tile_k, rows]
        });
        assert(m.elem_strides@ =~= if is_3d {
            seq![1u32, 1u32, 1u32]
        } else {
            seq![1u32, 1u32]
        });
        lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, batch_c, row_c, k_c, 0, 0);
    }
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    let next_smem = complete_next_smem(s, m, inp, contexts[0], mem, pre.smem, ld);
    let next_smem_ideal = complete_next_smem_ideal(
        s,
        m,
        inp,
        contexts[0],
        mem,
        pre.smem_ideal,
        pre.global_ideal,
        ld,
    );
    let reads = Seq::new(
        elems,
        |ei: int|
            {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                let ga = cell_address(s, inp, contexts[0], buf, pos);
                MemoryEvent {
                    step_index: pre.events[0].len() + ei as nat,
                    pc: ld.issue_pc,
                    is_write: false,
                    addr: ga,
                    width: 2,
                    bytes: Seq::new(2, |j: int| mem[ga + j]),
                }
            },
    );
    let post = CtaState {
        events: pre.events.update(0, pre.events[0] + reads),
        smem: next_smem,
        smem_ideal: next_smem_ideal,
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
                    (ld.mbar_addr, ld.generation)
                } else {
                    pre.smem_tma_sync[a]
                },
        ),
        smem_unpublished_generic: Map::new(
            pre.smem_unpublished_generic.dom().difference(span),
            |a: int| pre.smem_unpublished_generic[a],
        ),
        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
        pending_loads: pre.pending_loads.remove(0),
        ..pre
    };
    lemma_tma_complete_outside(
        s,
        m,
        inp,
        contexts[0],
        mem,
        pre.smem,
        pre.smem_ideal,
        pre.global_ideal,
        ld,
    );
    lemma_tma_complete_non_elem_none(
        s,
        m,
        inp,
        contexts[0],
        mem,
        pre.smem_ideal,
        pre.global_ideal,
        ld,
        rows as int,
        rl.tile_k as int,
        elems,
    );
    assert forall|ei: int| 0 <= ei < elems implies #[trigger] tma_complete_elem_ok(
        s,
        l,
        inp,
        contexts[0],
        mem,
        pre,
        post,
        reads,
        ei,
    ) by {
        lemma_tma_complete_pos(
            s,
            l,
            cs,
            inp,
            contexts[0],
            mem,
            rl,
            is_a,
            rows,
            buf,
            batch_c,
            row_c,
            k_c,
            ld.coords,
            ei,
        );
        lemma_tma_complete_one_elem_smem(
            s,
            m,
            inp,
            contexts[0],
            mem,
            pre.smem,
            pre.smem_ideal,
            pre.global_ideal,
            ld,
            rows as int,
            rl.tile_k as int,
            elems,
            ei,
        );
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let ga = cell_address(s, inp, contexts[0], buf, pos);
        assert(reads[ei] == (MemoryEvent {
            step_index: pre.events[0].len() + ei as nat,
            pc: ld.issue_pc,
            is_write: false,
            addr: ga,
            width: 2,
            bytes: Seq::new(2, |j: int| mem[ga + j]),
        }));
    }
    assert forall|ri: int| 0 <= ri < reads.len() implies {
        let e = #[trigger] reads[ri];
        !e.is_write && e.bytes == Seq::new(2, |j: int| mem[e.addr + j]) && exists|ei: int|
            0 <= ei < elems && inside(
                buffer_shape(s, inp, buf as int),
                #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            ) && event_at(
                s,
                inp,
                contexts[0],
                e,
                buf,
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            )
    } by {
        let ei = ri;
        assert(tma_complete_elem_ok(s, l, inp, contexts[0], mem, pre, post, reads, ei));
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        assert(inside(buffer_shape(s, inp, buf as int), pos));
        assert(event_at(s, inp, contexts[0], reads[ri], buf, pos));
    }
    lemma_tma_service_cta_pack(s, l, inp, contexts, mem, pre, post, chunk, reads, next_b, elems);
    (post, chunk, reads)
}

} // verus!
