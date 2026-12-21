//! Constructive one-chunk completion existence proof for `cta_step_tma_service`
//! on `pre.pending_loads[0]` (used by canonical-drain `cta_extension` progress).
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_expect::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_service::*;
use super::v_transpose_addr::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::global_effects::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Global byte address for TMA element `ei` in a `rows x 64` tile.
spec fn pf_tma_elem_ga(rc: PfRingCtx, buf: u32, r_base: int, k_tile: nat, ei: int) -> int {
    cell_address(
        &rc.s,
        &rc.inp,
        rc.ctx0,
        buf,
        seq![r_base + ei / 64, (k_tile as int) * 64 + ei % 64],
    )
}

/// Isolated single-element swizzle & bounds proof (zero `Map::new` in scope).
proof fn lemma_pf_tma_build_one_elem(
    rc: PfRingCtx,
    rows: u32,
    r_base: int,
    k_tile: nat,
    buf_lim: (u32, int),
    ei: int,
)
    requires
        binding(&rc.s, &rc.l, &rc.inp, rc.ctx0, rc.mem),
        rows > 0 && 0 <= ei < (rows as nat) * 64,
        r_base >= 0 && r_base + (rows as int) <= buf_lim.1,
        (k_tile as int) * 64 + 64 <= (rc.lay.k_val as int),
        readable_buffer(&rc.s, buf_lim.0 as int),
        buffer_dtype_at(&rc.s, buf_lim.0 as int) == Storage::Bf16,
        buffer_shape(&rc.s, &rc.inp, buf_lim.0 as int) == seq![buf_lim.1, rc.lay.k_val as int],
    ensures
        ({
            let r = ei / 64;
            let c = ei % 64;
            let pos = seq![r_base + r, (k_tile as int) * 64 + c];
            &&& tma_box_elements(seq![64u32, rows], seq![1u32, 1u32]) == (rows as nat) * 64
            &&& tma_global_pos(
                seq![64u32, rows],
                seq![1u32, 1u32],
                seq![(k_tile as int) * 64, r_base],
                ei,
            ) == pos
            &&& inside(buffer_shape(&rc.s, &rc.inp, buf_lim.0 as int), pos)
            &&& spec_bytes_initialized(
                rc.mem,
                cell_address(&rc.s, &rc.inp, rc.ctx0, buf_lim.0, pos),
                2,
            )
        }),
{
    let r = ei / 64;
    let c = ei % 64;
    lemma_pf_box_elem_pos(rows, r_base, (k_tile as int) * 64, r, c);
    let pos = seq![r_base + r, (k_tile as int) * 64 + c];
    assert(inside(buffer_shape(&rc.s, &rc.inp, buf_lim.0 as int), pos));
    assert(spec_bytes_initialized(rc.mem, cell_address(&rc.s, &rc.inp, rc.ctx0, buf_lim.0, pos), 2))
        by {
        reveal(binding);
        assert(cell(&rc.s, &rc.inp, buf_lim.0, pos));
    }
}

/// Both bytes stay in the same aligned 16-byte segment under the swizzle.
proof fn lemma_pf_tma_swz_bytes(base: int, rows: int, r: int, c: int)
    requires
        base >= 0 && base % 1024 == 0,
        0 <= r < rows && 0 <= c < 64,
    ensures
        ({
            let lin = base + (r * 64 + c) * 2;
            let phys = tma_swizzle_addr(lin, SwizzleKind::Xor128B);
            &&& base <= phys && phys + 2 <= base + rows * 128 && phys % 2 == 0
            &&& phys + 1 == tma_swizzle_addr(lin + 1, SwizzleKind::Xor128B)
        }),
{
    hide(tma_swizzle_addr);
    let kind = SwizzleKind::Xor128B;
    let c0 = 8 * (c / 8);
    let start = base + (r * 64 + c0) * 2;
    let offset = 2 * (c % 8);
    lemma_swizzle_row_in_range(kind, base, rows, 64, r, c0);
    lemma_swizzle_intra16(kind, start, offset);
    lemma_swizzle_intra16(kind, start, offset + 1);
    assert(start + offset == base + (r * 64 + c) * 2);
    assert(tma_swizzle_addr(start, kind) % 2 == 0);
}

/// Swizzling each byte of one element twice restores its linear address.
proof fn lemma_pf_tma_swz_pair(base: int, rows: u32, ei: int)
    requires
        base >= 0 && base % 1024 == 0 && rows > 0 && 0 <= ei < (rows as nat) * 64,
    ensures
        ({
            let lin = base + ei * 2;
            let phys = tma_swizzle_addr(lin, SwizzleKind::Xor128B);
            &&& base <= phys && phys + 2 <= base + (rows as int) * 128 && phys % 2 == 0
            &&& phys + 1 == tma_swizzle_addr(lin + 1, SwizzleKind::Xor128B)
            &&& tma_swizzle_addr(phys, SwizzleKind::Xor128B) == lin
            &&& tma_swizzle_addr(phys + 1, SwizzleKind::Xor128B) == lin + 1
        }),
{
    hide(tma_swizzle_addr);
    let lin = base + ei * 2;
    lemma_pf_tma_swz_bytes(base, rows as int, ei / 64, ei % 64);
    assert(tma_swizzle_addr(lin, SwizzleKind::Xor128B) + 1 == tma_swizzle_addr(
        lin + 1,
        SwizzleKind::Xor128B,
    ));
    lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin);
    lemma_tma_swizzle_involution(SwizzleKind::Xor128B, lin + 1);
}

/// An even byte address inside the tile starts a two-byte element.
proof fn lemma_pf_tma_pair_index(base: int, rows: u32, a: int) -> (i: int)
    requires
        base % 2 == 0 && a % 2 == 0,
        base <= a < base + (rows as int) * 128,
    ensures
        0 <= i < (rows as nat) * 64,
        base + i * 2 == a,
{
    assert((a - base) % 2 == 0);
    (a - base) / 2
}

/// Every even physical address in the tile has a linear element index.
proof fn lemma_pf_tma_swz_surj_even(base: int, rows: u32, a: int) -> (ei: int)
    requires
        base >= 0 && base % 1024 == 0 && rows > 0,
        base <= a < base + (rows as int) * 128 && a % 2 == 0,
    ensures
        0 <= ei < (rows as nat) * 64,
        a == tma_swizzle_addr(base + ei * 2, SwizzleKind::Xor128B),
{
    hide(tma_swizzle_addr);
    let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B);
    assert(base % 2 == 0);
    let i = lemma_pf_tma_pair_index(base, rows, a);
    lemma_pf_tma_swz_pair(base, rows, i);
    lemma_pf_tma_pair_index(base, rows, lin)
}

/// Isolated `Map::new` construction of `(post, reads)` for `pre.pending_loads[0]`.
proof fn lemma_pf_tma_service_build(
    se: PfStepEnv,
    pre: CtaState,
    k_tile: nat,
    is_b: bool,
    chunk: u32,
) -> (res: (CtaState, Seq<MemoryEvent>))
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads.len() > 0 && pre.pending_loads.len() > 0 && pre.threads[0].mem == se.rc.mem,
        k_tile < pf_num_iters(se.rc.lay),
        ({
            let rc = se.rc;
            let ld = pre.pending_loads[0];
            let r_base: int = if is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            &&& ld.issuer == 0 && chunk as nat == ld.remaining_bytes && 0 < chunk <= ld.total_bytes
            &&& ld.map_id == (if is_b {
                rc.lay.b_map_id
            } else {
                rc.lay.a_map_id
            })
            &&& ld.total_bytes == (if is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            })
            &&& ld.coords == seq![(k_tile as int) * 64, r_base]
            &&& ld.smem_addr >= 0 && ld.smem_addr % 1024 == 0
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
        }),
    ensures
        cta_state_shapes(res.0, se.contexts.len()),
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            pre,
            res.0,
            0,
            chunk,
            res.1,
        ),
{
    hide(tma_swizzle_addr);
    let rc = se.rc;
    let ld = pre.pending_loads[0];
    let rows: u32 = if is_b {
        rc.lay.tile_n
    } else {
        rc.lay.tile_m
    };
    let r_base: int = if is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    };
    let buf: u32 = if is_b {
        rc.lay.rhs_buf
    } else {
        rc.lay.lhs_buf
    };
    let lim: int = if is_b {
        rc.lay.n_val as int
    } else {
        rc.lay.m_val as int
    };
    let elems: nat = (rows as nat) * 64;
    assert({
        let m = rc.l.tensor_maps@[ld.map_id as int];
        &&& (ld.map_id as int) < rc.l.tensor_maps@.len() && rows > 0 && rc.lay.tile_k == 64
        &&& pf_num_iters(rc.lay) == (rc.lay.k_val as nat) / 64
        &&& lim % (rows as int) == 0 && (rc.lay.k_val as int) % 64 == 0 && ld.total_bytes == elems
            * 2
        &&& m.buf_id == buf && m.swizzle == SwizzleKind::Xor128B
        &&& m.box_dims@ == seq![64u32, rows] && m.elem_strides@ == seq![1u32, 1u32]
        &&& buffer_dtype_at(&rc.s, buf as int) == Storage::Bf16 && readable_buffer(
            &rc.s,
            buf as int,
        )
        &&& buffer_shape(&rc.s, &rc.inp, buf as int) == seq![lim, rc.lay.k_val as int]
    }) by {
        reveal(PrefetchLayout::valid);
        reveal(binding);
        assert(eval_dims(rc.cs.batch_dims@, &rc.inp) =~= Seq::<int>::empty());
    }
    assert(r_base >= 0 && r_base + (rows as int) <= lim && (k_tile as int) * 64 + 64 <= (
    rc.lay.k_val as int)) by (nonlinear_arith)
        requires
            rows > 0 && lim % (rows as int) == 0 && (rc.lay.k_val as int) % 64 == 0,
            0 <= (if is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) < lim / (rows as int),
            r_base == (if is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) * (rows as int),
            0 <= k_tile < (rc.lay.k_val as nat) / 64,
    ;
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    let reads = Seq::new(
        elems,
        |ei: int|
            {
                let ga = pf_tma_elem_ga(rc, buf, r_base, k_tile, ei);
                MemoryEvent {
                    step_index: pre.events[0].len() + ei as nat,
                    pc: ld.issue_pc,
                    is_write: false,
                    addr: ga,
                    width: 2,
                    bytes: Seq::new(2, |j: int| rc.mem[ga + j]),
                }
            },
    );
    let next_smem = Map::new(
        pre.smem.dom().union(span),
        |a: int|
            if span.contains(a) {
                let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ld.smem_addr;
                let ga = pf_tma_elem_ga(rc, buf, r_base, k_tile, lin / 2);
                rc.mem[ga + lin % 2]
            } else {
                pre.smem[a]
            },
    );
    let next_ideal = Map::new(
        pre.smem_ideal.dom().difference(span).union(span.filter(|a: int| a % 2 == 0)),
        |a: int|
            if span.contains(a) && a % 2 == 0 {
                let lin = tma_swizzle_addr(a, SwizzleKind::Xor128B) - ld.smem_addr;
                let ei = lin / 2;
                let pos = seq![r_base + ei / 64, (k_tile as int) * 64 + ei % 64];
                (
                    Storage::Bf16,
                    cell_ideal_value(&rc.s, &rc.inp, rc.ctx0, rc.mem, pre.global_ideal, buf, pos),
                )
            } else {
                pre.smem_ideal[a]
            },
    );
    let next_b = phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk))->Some_0;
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
    assert(tma_box_elements(seq![64u32, rows], seq![1u32, 1u32]) == elems) by {
        lemma_pf_tma_build_one_elem(rc, rows, r_base, k_tile, (buf, lim), 0);
    }
    assert forall|ei: int| 0 <= ei < elems implies #[trigger] pf_tma_elem_ok(
        rc,
        pre,
        post,
        reads,
        ei,
    ) by {
        lemma_pf_tma_build_one_elem(rc, rows, r_base, k_tile, (buf, lim), ei);
        lemma_pf_tma_swz_pair(ld.smem_addr, rows, ei);
    }
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                ld.smem_addr + ei * 2,
                SwizzleKind::Xor128B,
            )) implies (#[trigger] post.smem_ideal.get(a)) is None by {
        if a % 2 == 0 {
            let ei = lemma_pf_tma_swz_surj_even(ld.smem_addr, rows, a);
            assert(a == tma_swizzle_addr(ld.smem_addr + ei * 2, SwizzleKind::Xor128B));
        }
    }
    lemma_pf_tma_service_cta_pack(se, pre, post, reads, chunk, elems);
    assert(cta_state_shapes(post, se.contexts.len()));
    (post, reads)
}

/// Canonical one-chunk full completion of `pre.pending_loads[0]` for `cta_extension` progress.
pub proof fn lemma_pf_tma_service_exists(se: PfStepEnv, rs: PfRingState, pre: CtaState) -> (res: (
    CtaState,
    PfRingState,
))
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        pre.global_ideal == Map::<int, Cut>::empty(),
        pre.threads.len() > 0 && pre.threads[0].mem == se.rc.mem,
        pre.pending_loads.len() > 0,
    ensures
        ({
            let (post, rs2) = res;
            &&& cta_step(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
            )
            &&& pf_ring_inv(se.rc, rs2, post)
            &&& post.pending_loads.len() + 1 == pre.pending_loads.len()
        }),
{
    let rc = se.rc;
    let stgs = rc.lay.stages as nat;
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let (si, is_b) = lemma_pf_pending_owner(rc, rs, pre, 0);
    lemma_pf_slot_rem_bounds(rc, rs, pre, si);
    let ld = pre.pending_loads[0];
    let sl = rs.slots[si as int];
    let k_tile = sl.lap * stgs + si;
    assert(k_tile < pf_num_iters(rc.lay) && sl.a_st <= 2 && sl.b_st <= 2) by {
        reveal(pf_ring_slots_tiles);
    }
    let chunk: u32 = ld.remaining_bytes as u32;
    assert(chunk <= 1048575 && ld.smem_addr >= 0 && ld.smem_addr % 1024 == 0
        && pre.barriers.dom().contains(ld.mbar_addr) && pre.barriers[ld.mbar_addr].generation
        == ld.generation && phase::change(
        pre.barriers[ld.mbar_addr],
        phase::Change::Complete(chunk),
    ) is Some) by {
        reveal(PrefetchLayout::valid);
        reveal(pf_ring_bar_vis);
        reveal(pf_ring_full_bars);
    }
    let (post, reads) = lemma_pf_tma_service_build(se, pre, k_tile, is_b, chunk);
    assert(cta_step_tma_service(&rc.s, &rc.l, &rc.inp, se.contexts, pre, post, 0, chunk, reads));
    assert(cta_step(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
    )) by {
        reveal(cta_step);
    }
    let rs2 = lemma_pf_tma_service_preserve(se, rs, pre, post, 0, chunk);
    (post, rs2)
}

} // verus!
