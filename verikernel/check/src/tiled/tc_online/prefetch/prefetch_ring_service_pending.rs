//! Pending load ownership, remaining bytes, and completion of a TMA load.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_service::*;
use super::prefetch_ring_tma::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Helper: any element `pl[i]` contributes `>= 1` to `pf_pending_cnt_at(pl, pl[i].smem_addr)`,
/// and when the count is `1`, `pf_pending_rem_at` equals `pl[i].remaining_bytes`.
pub proof fn lemma_pf_pending_elem_count_rem(pl: Seq<PendingTmaLoad>, i: int)
    requires
        0 <= i < pl.len(),
    ensures
        pf_pending_cnt_at(pl, pl[i].smem_addr) >= 1,
        pf_pending_cnt_at(pl, pl[i].smem_addr) == 1 ==> pf_pending_rem_at(pl, pl[i].smem_addr)
            == pl[i].remaining_bytes,
    decreases pl.len(),
{
    let prev = pl.drop_last();
    let addr = pl[i].smem_addr;
    if i == pl.len() - 1 {
        if pf_pending_cnt_at(pl, addr) == 1 {
            assert(pf_pending_cnt_at(prev, addr) == 0);
            lemma_pf_pending_cnt_zero_rem(prev, addr);
        }
    } else {
        assert(prev[i] == pl[i]);
        lemma_pf_pending_elem_count_rem(prev, i);
        if pf_pending_cnt_at(pl, addr) == 1 {
            assert(pl.last().smem_addr != addr && pf_pending_cnt_at(prev, addr) == 1);
        }
    }
}

/// Isolated `forall|i: int|` pending-loads correspondence helper for `lemma_pf_tma_service_slots`.
pub(super) proof fn lemma_pf_tma_service_pending_list(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, pre),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
    ensures
        ({
            let stgs = rc.lay.stages as nat;
            let rs2 = pf_svc_next_rs(rs, pre, sv);
            forall|i: int|
                #![trigger post.pending_loads[i]]
                0 <= i < post.pending_loads.len() ==> {
                    let ldi = post.pending_loads[i];
                    &&& ldi.issuer == 0 && 0 < ldi.remaining_bytes <= ldi.total_bytes
                    &&& exists|sj: nat|
                        #![trigger pf_full_bar(&rc.l, rc.place, rc.lay, sj)]
                        {
                            let slj = rs2.slots[sj as int];
                            let kj = slj.lap * stgs + sj;
                            &&& sj < stgs && slj.active && ldi.mbar_addr == pf_full_bar(
                                &rc.l,
                                rc.place,
                                rc.lay,
                                sj,
                            ) && ldi.generation == slj.lap
                            &&& ((slj.a_st == 1 && ldi.map_id == rc.lay.a_map_id && ldi.smem_addr
                                == pf_slot_a(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                                == rc.lay.a_bytes as nat && ldi.coords == seq![
                                (kj as int) * 64,
                                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                            ]) || (slj.b_st == 1 && ldi.map_id == rc.lay.b_map_id && ldi.smem_addr
                                == pf_slot_b(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                                == rc.lay.b_bytes as nat && ldi.coords == seq![
                                (kj as int) * 64,
                                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                            ]))
                        }
                }
        }),
{
    let stgs = rc.lay.stages as nat;
    let ld = pre.pending_loads[sv.idx];
    let rem = (ld.remaining_bytes - sv.chunk as nat) as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    reveal(pf_ring_slots_tiles);
    assert forall|i: int|
        #![trigger post.pending_loads[i]]
        0 <= i < post.pending_loads.len() implies {
        let ldi = post.pending_loads[i];
        &&& ldi.issuer == 0 && 0 < ldi.remaining_bytes <= ldi.total_bytes
        &&& exists|sj: nat|
            #![trigger pf_full_bar(&rc.l, rc.place, rc.lay, sj)]
            {
                let slj = rs2.slots[sj as int];
                let kj = slj.lap * stgs + sj;
                &&& sj < stgs && slj.active && ldi.mbar_addr == pf_full_bar(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    sj,
                ) && ldi.generation == slj.lap
                &&& ((slj.a_st == 1 && ldi.map_id == rc.lay.a_map_id && ldi.smem_addr == pf_slot_a(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    sj,
                ) && ldi.total_bytes == rc.lay.a_bytes as nat && ldi.coords == seq![
                    (kj as int) * 64,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                ]) || (slj.b_st == 1 && ldi.map_id == rc.lay.b_map_id && ldi.smem_addr == pf_slot_b(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    sj,
                ) && ldi.total_bytes == rc.lay.b_bytes as nat && ldi.coords == seq![
                    (kj as int) * 64,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                ]))
            }
    } by {
        let old_i = if rem > 0 || i < sv.idx {
            i
        } else {
            i + 1
        };
        let (sj, jb) = lemma_pf_pending_owner(rc, rs, pre, old_i);
        let ldi = post.pending_loads[i];
        let old_ld = pre.pending_loads[old_i];
        assert(ldi.issuer == old_ld.issuer && ldi.mbar_addr == old_ld.mbar_addr && ldi.generation
            == old_ld.generation && ldi.map_id == old_ld.map_id && ldi.smem_addr == old_ld.smem_addr
            && ldi.total_bytes == old_ld.total_bytes && ldi.coords == old_ld.coords && 0
            < ldi.remaining_bytes <= ldi.total_bytes);
        if rem == 0 && sj == sv.si && jb == sv.is_b {
            lemma_pf_pending_remove(pre.pending_loads, sv.idx, ld.smem_addr);
            lemma_pf_pending_elem_count_rem(post.pending_loads, i);
            assert(false);
        }
        assert(rs2.slots[sj as int].active && rs2.slots[sj as int].lap == rs.slots[sj as int].lap);
        assert(if !jb {
            rs2.slots[sj as int].a_st == 1
        } else {
            rs2.slots[sj as int].b_st == 1
        });
        assert(pf_full_bar(&rc.l, rc.place, rc.lay, sj) == ldi.mbar_addr);
    }
}

/// Isolated `pf_pending_cnt_at` + `pf_pending_rem_at` update for all ring slots (zero ring reveals).
pub(super) proof fn lemma_pf_tma_service_counts_rem(
    rc: PfRingCtx,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
    ensures
        ({
            let rem = (pre.pending_loads[sv.idx].remaining_bytes - sv.chunk as nat) as nat;
            forall|sj: nat|
                #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
                #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
                sj < rc.lay.stages as nat ==> {
                    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
                    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
                    &&& pf_pending_cnt_at(post.pending_loads, sa) + (if rem == 0 && sj == sv.si
                        && !sv.is_b {
                        1nat
                    } else {
                        0nat
                    }) == pf_pending_cnt_at(pre.pending_loads, sa)
                    &&& pf_pending_cnt_at(post.pending_loads, sb) + (if rem == 0 && sj == sv.si
                        && sv.is_b {
                        1nat
                    } else {
                        0nat
                    }) == pf_pending_cnt_at(pre.pending_loads, sb)
                    &&& pf_pending_rem_at(post.pending_loads, sa) + (if sj == sv.si && !sv.is_b {
                        sv.chunk as nat
                    } else {
                        0nat
                    }) == pf_pending_rem_at(pre.pending_loads, sa)
                    &&& pf_pending_rem_at(post.pending_loads, sb) + (if sj == sv.si && sv.is_b {
                        sv.chunk as nat
                    } else {
                        0nat
                    }) == pf_pending_rem_at(pre.pending_loads, sb)
                }
        }),
{
    let ld = pre.pending_loads[sv.idx];
    let rem = (ld.remaining_bytes - sv.chunk as nat) as nat;
    assert forall|sj: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
        sj < rc.lay.stages as nat implies {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        &&& pf_pending_cnt_at(post.pending_loads, sa) + (if rem == 0 && sj == sv.si && !sv.is_b {
            1nat
        } else {
            0nat
        }) == pf_pending_cnt_at(pre.pending_loads, sa)
        &&& pf_pending_cnt_at(post.pending_loads, sb) + (if rem == 0 && sj == sv.si && sv.is_b {
            1nat
        } else {
            0nat
        }) == pf_pending_cnt_at(pre.pending_loads, sb)
        &&& pf_pending_rem_at(post.pending_loads, sa) + (if sj == sv.si && !sv.is_b {
            sv.chunk as nat
        } else {
            0nat
        }) == pf_pending_rem_at(pre.pending_loads, sa)
        &&& pf_pending_rem_at(post.pending_loads, sb) + (if sj == sv.si && sv.is_b {
            sv.chunk as nat
        } else {
            0nat
        }) == pf_pending_rem_at(pre.pending_loads, sb)
    } by {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        if sj != sv.si || sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, false, sv.si, sv.is_b);
        }
        if sj != sv.si || !sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, true, sv.si, sv.is_b);
        }
        if rem > 0 {
            let ld2 = PendingTmaLoad { remaining_bytes: rem, ..ld };
            lemma_pf_pending_update(pre.pending_loads, sv.idx, ld2, sa);
            lemma_pf_pending_update(pre.pending_loads, sv.idx, ld2, sb);
        } else {
            lemma_pf_pending_remove(pre.pending_loads, sv.idx, sa);
            lemma_pf_pending_remove(pre.pending_loads, sv.idx, sb);
        }
    }
}

/// Element-level witness predicate for `lemma_pf_tma_service_cta_pack`.
pub(super) open spec fn pf_tma_elem_ok(
    rc: PfRingCtx,
    pre: CtaState,
    post: CtaState,
    reads: Seq<MemoryEvent>,
    ei: int,
) -> bool {
    let ld = pre.pending_loads[0];
    let m = rc.l.tensor_maps@[ld.map_id as int];
    let buf = m.buf_id;
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
    let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, buf, pos);
    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
    &&& inside(buffer_shape(&rc.s, &rc.inp, buf as int), pos)
    &&& spec_bytes_initialized(rc.mem, ga, 2)
    &&& (forall|a: int|
        phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(rc.mem[ga + (a - phys)]))
    &&& post.smem_ideal.get(phys) == Some(
        (
            Storage::Bf16,
            cell_ideal_value(&rc.s, &rc.inp, rc.ctx0, rc.mem, pre.global_ideal, buf, pos),
        ),
    )
    &&& 0 <= ei < reads.len()
    &&& reads[ei] == (MemoryEvent {
        step_index: pre.events[0].len() + ei as nat,
        pc: ld.issue_pc,
        is_write: false,
        addr: ga,
        width: 2,
        bytes: Seq::new(2, |j: int| rc.mem[ga + j]),
    })
}

/// Turn the completed load and its read events into a CTA service step.
pub(super) proof fn lemma_pf_tma_service_cta_pack(
    se: PfStepEnv,
    pre: CtaState,
    post: CtaState,
    reads: Seq<MemoryEvent>,
    chunk: u32,
    elems: nat,
)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads.len() > 0 && pre.pending_loads.len() > 0 && pre.threads[0].mem == se.rc.mem,
        ({
            let rc = se.rc;
            let ld = pre.pending_loads[0];
            let m = rc.l.tensor_maps@[ld.map_id as int];
            let buf = m.buf_id;
            let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
            &&& ld.issuer == 0 && (ld.map_id as int) < rc.l.tensor_maps@.len()
            &&& buffer_dtype_at(&rc.s, buf as int) == Storage::Bf16
            &&& chunk as nat == ld.remaining_bytes && 0 < chunk <= ld.total_bytes
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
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
                barriers: pre.barriers.insert(
                    ld.mbar_addr,
                    phase::change(
                        pre.barriers[ld.mbar_addr],
                        phase::Change::Complete(chunk),
                    )->Some_0,
                ),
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
                    se.rc.l.tensor_maps@[pre.pending_loads[0].map_id as int].swizzle,
                )) ==> (#[trigger] post.smem_ideal.get(a)) is None,
        forall|ei: int| 0 <= ei < elems ==> #[trigger] pf_tma_elem_ok(se.rc, pre, post, reads, ei),
        reads.len() == elems,
    ensures
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            pre,
            post,
            0,
            chunk,
            reads,
        ),
{
    reveal(cta_step_tma_service);
    let rc = se.rc;
    let ld = pre.pending_loads[0];
    let m = rc.l.tensor_maps@[ld.map_id as int];
    assert forall|ei: int| 0 <= ei < elems implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
        let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, m.buf_id, pos);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& inside(buffer_shape(&rc.s, &rc.inp, m.buf_id as int), pos)
        &&& spec_bytes_initialized(rc.mem, ga, 2)
        &&& (forall|a: int|
            phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(rc.mem[ga + (a - phys)]))
        &&& post.smem_ideal.get(phys) == Some(
            (
                Storage::Bf16,
                cell_ideal_value(&rc.s, &rc.inp, rc.ctx0, rc.mem, pre.global_ideal, m.buf_id, pos),
            ),
        )
        &&& exists|ri: int|
            0 <= ri < reads.len() && (#[trigger] reads[ri]) == (MemoryEvent {
                step_index: pre.events[0].len() + ri as nat,
                pc: ld.issue_pc,
                is_write: false,
                addr: ga,
                width: 2,
                bytes: Seq::new(2, |j: int| rc.mem[ga + j]),
            })
    } by {
        assert(pf_tma_elem_ok(rc, pre, post, reads, ei));
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let ga = cell_address(&rc.s, &rc.inp, rc.ctx0, m.buf_id, pos);
        assert(reads[ei] == (MemoryEvent {
            step_index: pre.events[0].len() + ei as nat,
            pc: ld.issue_pc,
            is_write: false,
            addr: ga,
            width: 2,
            bytes: Seq::new(2, |j: int| rc.mem[ga + j]),
        }));
    }
    assert forall|ri: int| 0 <= ri < reads.len() implies {
        let e = #[trigger] reads[ri];
        !e.is_write && e.bytes == Seq::new(2, |j: int| rc.mem[e.addr + j]) && exists|ei: int|
            0 <= ei < elems && inside(
                buffer_shape(&rc.s, &rc.inp, m.buf_id as int),
                #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            ) && event_at(
                &rc.s,
                &rc.inp,
                rc.ctx0,
                e,
                m.buf_id,
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            )
    } by {
        assert(pf_tma_elem_ok(rc, pre, post, reads, ri));
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ri);
        assert(event_at(&rc.s, &rc.inp, rc.ctx0, reads[ri], m.buf_id, pos));
    }
}

} // verus!
