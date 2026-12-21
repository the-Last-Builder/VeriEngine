//! Isolated tile-completion and slot-owner lemmas for `cta_step_tma_service`,
//! split from `prefetch_ring_service.rs` for fast SMT and `<= 500` LOC hygiene.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_tma::*;
use super::prefetch_tiles::*;
use super::v_transpose_addr::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The pending load, chunk, ring slot and operand selected for service.
pub ghost struct PfSvcStep {
    pub idx: int,
    pub chunk: u32,
    pub si: nat,
    pub is_b: bool,
}

/// Resulting ring state after servicing `sv` on `pre`.
pub(super) open spec fn pf_svc_next_rs(
    rs: PfRingState,
    pre: CtaState,
    sv: PfSvcStep,
) -> PfRingState {
    let ld = pre.pending_loads[sv.idx];
    let sl = rs.slots[sv.si as int];
    let rem = (ld.remaining_bytes - sv.chunk as nat) as nat;
    let sl2 = if rem > 0 {
        sl
    } else if !sv.is_b {
        PfSlot { a_st: 2nat, ..sl }
    } else {
        PfSlot { b_st: 2nat, ..sl }
    };
    if rem > 0 {
        rs
    } else {
        PfRingState { slots: rs.slots.update(sv.si as int, sl2), ..rs }
    }
}

/// Opaque element-write postconditions on `rem == 0` (only revealed by `one_cell`).
#[verifier::opaque]
pub(super) open spec fn pf_svc_elems_ok(
    rc: PfRingCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
) -> bool {
    let ld = pre.pending_loads[idx];
    let m = rc.l.tensor_maps@[ld.map_id as int];
    let d = buffer_dtype_at(&rc.s, m.buf_id as int);
    let w = element::width(d);
    let sh = buffer_shape(&rc.s, &rc.inp, m.buf_id as int);
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    &&& (forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                ld.smem_addr + ei * (w as int),
                m.swizzle,
            )) ==> (#[trigger] post.smem_ideal.get(a)) is None)
    &&& (forall|ei: int|
        0 <= ei < elems ==> {
            let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
            let phys = tma_swizzle_addr(ld.smem_addr + ei * (w as int), m.swizzle);
            &&& ld.smem_addr <= phys && phys + w <= ld.smem_addr + ld.total_bytes
            &&& (inside(sh, pos) ==> {
                let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, m.buf_id, pos);
                &&& (forall|a: int|
                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                        rc.mem[ga + (a - phys)],
                    ))
                &&& post.smem_ideal.get(phys) == Some(
                    (
                        d,
                        cell_ideal_value(
                            &rc.s,
                            &rc.inp,
                            rc.ctx0,
                            rc.mem,
                            pre.global_ideal,
                            m.buf_id,
                            pos,
                        ),
                    ),
                )
            })
        })
}

/// Helper: uniquely identify the `(si, is_b)` slot owned by `st.pending_loads[idx]`.
pub proof fn lemma_pf_pending_owner(rc: PfRingCtx, rs: PfRingState, st: CtaState, idx: int) -> (res:
    (nat, bool))
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, st),
        0 <= idx < st.pending_loads.len(),
    ensures
        ({
            let (si, is_b) = res;
            let ld = st.pending_loads[idx];
            let sl = rs.slots[si as int];
            let k_tile = sl.lap * (rc.lay.stages as nat) + si;
            &&& si < rc.lay.stages as nat
            &&& sl.active
            &&& ld.issuer == 0 && 0 < ld.remaining_bytes <= ld.total_bytes
            &&& ld.mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, si)
            &&& ld.generation == sl.lap
            &&& if !is_b {
                sl.a_st == 1 && ld.map_id == rc.lay.a_map_id && ld.smem_addr == pf_slot_a(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    si,
                ) && ld.total_bytes == rc.lay.a_bytes as nat && ld.coords == seq![
                    (k_tile as int) * 64,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                ]
            } else {
                sl.b_st == 1 && ld.map_id == rc.lay.b_map_id && ld.smem_addr == pf_slot_b(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    si,
                ) && ld.total_bytes == rc.lay.b_bytes as nat && ld.coords == seq![
                    (k_tile as int) * 64,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                ]
            }
            &&& pf_pending_rem_at(st.pending_loads, ld.smem_addr) == ld.remaining_bytes
        }),
{
    reveal(pf_ring_slots_tiles);
    let ld = st.pending_loads[idx];
    let stgs = rc.lay.stages as nat;
    let si = choose|si: nat|
        si < stgs && rs.slots[si as int].active && ld.mbar_addr == pf_full_bar(
            &rc.l,
            rc.place,
            rc.lay,
            si,
        ) && ld.generation == rs.slots[si as int].lap && ((rs.slots[si as int].a_st == 1
            && ld.map_id == rc.lay.a_map_id && ld.smem_addr == pf_slot_a(
            &rc.l,
            rc.place,
            rc.lay,
            si,
        ) && ld.total_bytes == rc.lay.a_bytes as nat && ld.coords == seq![
            ((rs.slots[si as int].lap * stgs + si) as int) * 64,
            (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
        ]) || (rs.slots[si as int].b_st == 1 && ld.map_id == rc.lay.b_map_id && ld.smem_addr
            == pf_slot_b(&rc.l, rc.place, rc.lay, si) && ld.total_bytes == rc.lay.b_bytes as nat
            && ld.coords == seq![
            ((rs.slots[si as int].lap * stgs + si) as int) * 64,
            (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
        ]));
    let is_b = ld.smem_addr == pf_slot_b(&rc.l, rc.place, rc.lay, si);
    lemma_pf_slot_spans_disjoint(rc, si, false, si, true);
    lemma_pf_pending_remove(st.pending_loads, idx, ld.smem_addr);
    assert(pf_pending_cnt_at(st.pending_loads.remove(idx), ld.smem_addr) == 0);
    lemma_pf_pending_cnt_zero_rem(st.pending_loads.remove(idx), ld.smem_addr);
    (si, is_b)
}

/// Helper: 2D `Xor128B` BF16 box `tma_global_pos` matches `(row_base + r, k_base + c)`.
pub proof fn lemma_pf_box_elem_pos(rows: u32, row_base: int, k_base: int, r: int, c: int)
    requires
        rows > 0 && 0 <= r < rows && 0 <= c < 64,
    ensures
        tma_box_elements(seq![64u32, rows], seq![1u32, 1u32]) == (rows as nat) * 64,
        tma_global_pos(seq![64u32, rows], seq![1u32, 1u32], seq![k_base, row_base], r * 64 + c)
            == seq![row_base + r, k_base + c],
{
    let bd = seq![64u32, rows];
    let es = seq![1u32, 1u32];
    let sh = tma_tile_shape(bd, es);
    let ei = r * 64 + c;
    lemma_fundamental_div_mod_converse(ei, 64, r, c);
    assert(tma_axis_count(64u32, 1u32) == 64nat && tma_axis_count(rows, 1u32) == rows as nat);
    assert(sh.len() == 2 && sh[0] == rows as int && sh[1] == 64int);
    assert(sh =~= seq![rows as int, 64int]);
    reveal_with_fuel(size, 4);
    assert(sh.skip(1) =~= seq![64int]);
    assert(sh.skip(2) =~= Seq::<int>::empty());
    assert(size(sh) == (rows as nat) * 64 && size(sh.skip(1)) == 64nat && size(sh.skip(2)) == 1nat);
    lemma_small_mod(r as nat, rows as nat);
    let rel = coord(sh, ei);
    assert(rel.len() == 2);
    assert(rel[0] == (ei / 64) % (rows as int) && rel[0] == r);
    assert(rel[1] == (ei / 1) % 64 && rel[1] == c);
    let gp = tma_global_pos(bd, es, seq![k_base, row_base], ei);
    assert(gp.len() == 2 && gp[0] == row_base + r && gp[1] == k_base + c);
    assert(gp =~= seq![row_base + r, k_base + c]);
}

/// Isolated single-cell SMEM half & ideal proof (zero `PrefetchLayout::valid` or `pf_ring_*` inside).
proof fn lemma_pf_tma_service_one_cell(
    rc: PfRingCtx,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
    k_tile: nat,
    rk: (int, int),
)
    requires
        binding(&rc.s, &rc.l, &rc.inp, rc.ctx0, rc.mem),
        pre.global_ideal == Map::<int, Cut>::empty(),
        0 <= sv.idx < pre.pending_loads.len(),
        pf_svc_elems_ok(rc, pre, post, sv.idx),
        (pre.pending_loads[sv.idx].map_id as int) < rc.l.tensor_maps@.len(),
        ({
            let ld = pre.pending_loads[sv.idx];
            let rows: u32 = if sv.is_b {
                rc.lay.tile_n
            } else {
                rc.lay.tile_m
            };
            let r_base: int = if sv.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            let buf: u32 = if sv.is_b {
                rc.lay.rhs_buf
            } else {
                rc.lay.lhs_buf
            };
            let lim: int = if sv.is_b {
                rc.lay.n_val as int
            } else {
                rc.lay.m_val as int
            };
            let m = rc.l.tensor_maps@[ld.map_id as int];
            &&& rows > 0 && 0 <= rk.0 < rows && 0 <= rk.1 < 64
            &&& r_base >= 0 && r_base + (rows as int) <= lim
            &&& (k_tile as int) * 64 + 64 <= (rc.lay.k_val as int)
            &&& ld.coords == seq![(k_tile as int) * 64, r_base]
            &&& ld.smem_addr >= 0 && ld.smem_addr % 1024 == 0 && ld.smem_addr + ld.total_bytes
                <= 4294967296
            &&& m.swizzle == SwizzleKind::Xor128B && m.box_dims@ == seq![64u32, rows]
            &&& m.elem_strides@ == seq![1u32, 1u32] && m.buf_id == buf
            &&& buffer_dtype_at(&rc.s, buf as int) == Storage::Bf16
            &&& readable_buffer(&rc.s, buf as int)
            &&& buffer_shape(&rc.s, &rc.inp, buf as int) == seq![lim, rc.lay.k_val as int]
        }),
    ensures
        ({
            let ld = pre.pending_loads[sv.idx];
            let r_base: int = if sv.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            let buf: u32 = if sv.is_b {
                rc.lay.rhs_buf
            } else {
                rc.lay.lhs_buf
            };
            let phys = tma_swizzle_addr(
                ld.smem_addr + (rk.0 * 64 + rk.1) * 2,
                SwizzleKind::Xor128B,
            );
            let pos = seq![r_base + rk.0, (k_tile as int) * 64 + rk.1];
            let bits = tensor_bits(&rc.inp, buf as int, pos);
            let halves = smem_halves(post.smem);
            &&& halves.dom().contains(phys)
            &&& halves[phys] as int == bits
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(bits)),
            )
        }),
{
    hide(tma_swizzle_addr);
    let ld = pre.pending_loads[sv.idx];
    let rows: u32 = if sv.is_b {
        rc.lay.tile_n
    } else {
        rc.lay.tile_m
    };
    let r_base: int = if sv.is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    };
    let buf: u32 = if sv.is_b {
        rc.lay.rhs_buf
    } else {
        rc.lay.lhs_buf
    };
    let r = rk.0;
    let k = rk.1;
    assert(rows > 0 && 0 <= r < rows && 0 <= k < 64);
    let ei = r * 64 + k;
    let lin = ld.smem_addr + ei * 2;
    let phys = tma_swizzle_addr(lin, SwizzleKind::Xor128B);
    let pos = seq![r_base + r, (k_tile as int) * 64 + k];
    let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, buf, pos);
    lemma_pf_box_elem_pos(rows, r_base, (k_tile as int) * 64, r, k);
    assert(inside(buffer_shape(&rc.s, &rc.inp, buf as int), pos));
    lemma_pf_input_bytes(rc, buf, pos);
    reveal(pf_svc_elems_ok);
    let m = rc.l.tensor_maps@[ld.map_id as int];
    assert(tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei) == pos);
    assert(post.smem.get(phys) == Some(rc.mem[ga]) && post.smem.get(phys + 1) == Some(
        rc.mem[ga + 1],
    ));
    lemma_swizzle_intra16(SwizzleKind::Xor128B, (lin / 16) * 16, lin % 16);
    assert(phys % 2 == 0 && 0 <= phys && phys + 2 <= 4294967296);
    assert(post.smem_ideal.get(phys) == Some(
        (
            Storage::Bf16,
            cell_ideal_value(&rc.s, &rc.inp, rc.ctx0, rc.mem, pre.global_ideal, buf, pos),
        ),
    ));
}

/// Obtain the little-endian half from the input binding independently of the service maps.
proof fn lemma_pf_input_bytes(rc: PfRingCtx, buf: u32, pos: Shape)
    requires
        binding(&rc.s, &rc.l, &rc.inp, rc.ctx0, rc.mem),
        readable_buffer(&rc.s, buf as int),
        buffer_dtype_at(&rc.s, buf as int) == Storage::Bf16,
        inside(buffer_shape(&rc.s, &rc.inp, buf as int), pos),
    ensures
        ({
            let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, buf, pos);
            &&& element::load(Storage::Bf16, rc.mem, ga) == tensor_bits(&rc.inp, buf as int, pos)
            &&& rc.mem.dom().contains(ga) && rc.mem.dom().contains(ga + 1)
            &&& 0 <= rc.mem[ga] < 256 && 0 <= rc.mem[ga + 1] < 256
            &&& element::load(Storage::Bf16, rc.mem, ga) == rc.mem[ga] + 256 * rc.mem[ga + 1]
        }),
{
    let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, buf, pos);
    reveal(binding);
    assert(cell(&rc.s, &rc.inp, buf, pos));
    assert(spec_bytes_initialized(rc.mem, ga, 2));
    reveal_with_fuel(spec_bytes_initialized, 3);
}

/// Isolated proof that `rem == 0` establishes `pf_tile_a_loaded` or `pf_tile_b_loaded`.
pub(super) proof fn lemma_pf_tma_service_tile_loaded(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, pre),
        pre.global_ideal == Map::<int, Cut>::empty(),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_elems_ok(rc, pre, post, sv.idx),
    ensures
        ({
            let k_tile = rs.slots[sv.si as int].lap * (rc.lay.stages as nat) + sv.si;
            &&& (!sv.is_b ==> pf_tile_a_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                post,
            ))
            &&& (sv.is_b ==> pf_tile_b_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                post,
            ))
        }),
{
    hide(tma_swizzle_addr);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    let stgs = rc.lay.stages as nat;
    let ld = pre.pending_loads[sv.idx];
    let sl = rs.slots[sv.si as int];
    let k_tile = sl.lap * stgs + sv.si;
    assert(k_tile < pf_num_iters(rc.lay)) by {
        reveal(pf_ring_slots_tiles);
    }
    lemma_fundamental_div_mod_converse(k_tile as int, stgs as int, sl.lap as int, sv.si as int);
    let rows: u32 = if sv.is_b {
        rc.lay.tile_n
    } else {
        rc.lay.tile_m
    };
    let r_base: int = if sv.is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    };
    let buf: u32 = if sv.is_b {
        rc.lay.rhs_buf
    } else {
        rc.lay.lhs_buf
    };
    let lim: int = if sv.is_b {
        rc.lay.n_val as int
    } else {
        rc.lay.m_val as int
    };
    assert({
        let m = rc.l.tensor_maps@[ld.map_id as int];
        &&& (ld.map_id as int) < rc.l.tensor_maps@.len()
        &&& stgs >= 2 && rows > 0 && rc.lay.tile_k == 64 && pf_num_iters(rc.lay) == (
        rc.lay.k_val as nat) / 64
        &&& lim % (rows as int) == 0 && (rc.lay.k_val as int) % 64 == 0
        &&& m.swizzle == SwizzleKind::Xor128B && m.box_dims@ == seq![64u32, rows]
        &&& m.elem_strides@ == seq![1u32, 1u32] && m.buf_id == buf
        &&& buffer_dtype_at(&rc.s, buf as int) == Storage::Bf16 && readable_buffer(
            &rc.s,
            buf as int,
        )
        &&& buffer_shape(&rc.s, &rc.inp, buf as int) == seq![lim, rc.lay.k_val as int]
        &&& ld.smem_addr >= 0 && ld.smem_addr % 1024 == 0 && ld.smem_addr + ld.total_bytes
            <= 4294967296
    }) by {
        reveal(PrefetchLayout::valid);
        reveal(binding);
        assert(eval_dims(rc.cs.batch_dims@, &rc.inp) =~= Seq::<int>::empty());
    }
    assert(r_base >= 0 && r_base + (rows as int) <= lim && (k_tile as int) * 64 + 64 <= (
    rc.lay.k_val as int)) by (nonlinear_arith)
        requires
            rows > 0 && lim % (rows as int) == 0 && (rc.lay.k_val as int) % 64 == 0,
            0 <= (if sv.is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) < lim / (rows as int),
            r_base == (if sv.is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) * (rows as int),
            0 <= k_tile < (rc.lay.k_val as nat) / 64,
    ;
    let halves = smem_halves(post.smem);
    assert forall|r: int, k: int| 0 <= r < rows as int && 0 <= k < 64 implies {
        let phys = #[trigger] tma_swizzle_addr(
            ld.smem_addr + (r * 64 + k) * 2,
            SwizzleKind::Xor128B,
        );
        let pos = seq![r_base + r, (k_tile as int) * 64 + k];
        let bits = tensor_bits(&rc.inp, buf as int, pos);
        &&& halves.dom().contains(phys) && halves[phys] as int == bits
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
            Cut::point(Storage::Bf16.decode(bits)),
        )
    } by {
        lemma_pf_tma_service_one_cell(rc, pre, post, sv, k_tile, (r, k));
    }
    if !sv.is_b {
        reveal(pf_tile_a_loaded);
    } else {
        reveal(pf_tile_b_loaded);
    }
}

} // verus!
