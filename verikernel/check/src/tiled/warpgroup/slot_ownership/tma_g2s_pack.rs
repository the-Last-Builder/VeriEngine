//! Isolated `cta_step_tma_service` unpack/pack boundary helpers and opaque G2S post-service
//! shared-memory builders (zero `wg_*_inv` in scope; single-trigger quantifiers to avoid Z3 churn).
use super::super::WgCtx;
use verikernel_model::effects::element;
use verikernel_model::launch::CoreTensorMapDecl;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Opaque post-service `smem` map for a completed G2S load (prevents `Map::new` quantifier churn).
#[verifier::opaque]
pub open spec fn g2s_next_smem(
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
            if span.contains(a) {
                let lin = tma_swizzle_addr(a, m.swizzle);
                let ei = (lin - ld.smem_addr) / 2;
                let off = (lin - ld.smem_addr) % 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                mem[cell_address(s, inp, ctx0, m.buf_id, pos) + off]
            } else {
                pre_smem[a]
            },
    )
}

/// Opaque post-service `smem_ideal` map for a completed G2S load.
#[verifier::opaque]
pub open spec fn g2s_next_smem_ideal(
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
            if span.contains(a) {
                let lin = tma_swizzle_addr(a, m.swizzle);
                let ei = (lin - ld.smem_addr) / 2;
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                (Storage::Bf16, cell_ideal_value(s, inp, ctx0, mem, global_ideal, m.buf_id, pos))
            } else {
                pre_ideal[a]
            },
    )
}

/// Pure scalar/structural state-update summary of `cta_step_tma_service` (zero SMEM quantifiers).
pub open spec fn g2s_service_raw_post(
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
) -> bool {
    0 <= idx < pre.pending_loads.len() && {
        let ld = pre.pending_loads[idx];
        let rem = (ld.remaining_bytes - chunk as nat) as nat;
        let rem_zero = rem == 0;
        let next_b = phase::change(
            pre.barriers[ld.mbar_addr],
            phase::Change::Complete(chunk),
        )->Some_0;
        &&& 0 < chunk <= ld.remaining_bytes
        &&& pre.barriers.dom().contains(ld.mbar_addr)
        &&& pre.barriers[ld.mbar_addr].generation == ld.generation
        &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
        &&& rem_zero == (post.pending_loads.len() < pre.pending_loads.len())
        &&& post.barriers == pre.barriers.insert(ld.mbar_addr, next_b)
        &&& post.pending_loads == if rem_zero {
            pre.pending_loads.remove(idx)
        } else {
            pre.pending_loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld })
        }
        &&& post.threads == pre.threads
        &&& post.ideal_regs == pre.ideal_regs
        &&& post.packed_regs == pre.packed_regs
        &&& post.barrier_init_owner == pre.barrier_init_owner
        &&& post.barrier_released == pre.barrier_released
        &&& post.barrier_release_clock == pre.barrier_release_clock
        &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
        &&& post.barrier_phase_tma == pre.barrier_phase_tma
        &&& post.consumer_cursor == pre.consumer_cursor
        &&& post.vclock == pre.vclock
        &&& post.tma_acquired == pre.tma_acquired
        &&& post.pending_stores == pre.pending_stores
        &&& post.next_bulk_group == pre.next_bulk_group
        &&& post.pending_wgmmas == pre.pending_wgmmas
        &&& post.next_wgmma_group == pre.next_wgmma_group
        &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
        &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f
        &&& post.wgmma_unfenced_r == pre.wgmma_unfenced_r
        &&& post.mma_ordinal == pre.mma_ordinal
        &&& post.wgmma_ordinal == pre.wgmma_ordinal
        &&& post.bar_epoch == pre.bar_epoch
        &&& post.block_branch_history == pre.block_branch_history
        &&& post.warp_branch_history == pre.warp_branch_history
        &&& post.wg_branch_history == pre.wg_branch_history
        &&& post.global_ideal == pre.global_ideal
        &&& post.wg_reg_cap == pre.wg_reg_cap
        &&& (!rem_zero ==> (post.events == pre.events && post.smem == pre.smem && post.smem_ideal
            == pre.smem_ideal && post.smem_last_write == pre.smem_last_write && post.smem_last_reads
            == pre.smem_last_reads && post.smem_tma_sync == pre.smem_tma_sync
            && post.smem_unpublished_generic == pre.smem_unpublished_generic))
        &&& (rem_zero ==> post.events == pre.events.update(
            ld.issuer as int,
            pre.events[ld.issuer as int] + reads,
        ))
    }
}

/// Isolated `cta_step_tma_service` structural unpacker (zero `wg_*_inv`, zero SMEM quantifiers).
pub proof fn lemma_unpack_tma_service_raw(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, chunk, reads),
    ensures
        g2s_service_raw_post(pre, post, idx, chunk, reads),
{
    reveal(cta_step_tma_service);
}

/// Isolated `cta_step_tma_service` SMEM-metadata framing for `rem == 0` (single-trigger per map).
pub proof fn lemma_unpack_tma_service_smem_meta(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].remaining_bytes <= 1048575,
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
    ensures
        ({
            let ld = pre.pending_loads[idx];
            let lo = ld.smem_addr;
            let hi = ld.smem_addr + (ld.total_bytes as int);
            &&& (forall|a: int|
                !(lo <= a < hi) ==> #[trigger] post.smem.dom().contains(a)
                    == pre.smem.dom().contains(a))
            &&& (forall|a: int|
                !(lo <= a < hi) && pre.smem.dom().contains(a) ==> (#[trigger] post.smem[a])
                    == pre.smem[a])
            &&& (forall|a: int|
                !(lo <= a < hi) ==> #[trigger] post.smem_ideal.dom().contains(a)
                    == pre.smem_ideal.dom().contains(a))
            &&& (forall|a: int|
                !(lo <= a < hi) && pre.smem_ideal.dom().contains(a) ==> (
                #[trigger] post.smem_ideal[a]) == pre.smem_ideal[a])
            &&& (forall|a: int| #[trigger]
                post.smem_last_write.dom().contains(a) == (!(lo <= a < hi)
                    && pre.smem_last_write.dom().contains(a)))
            &&& (forall|a: int|
                !(lo <= a < hi) && pre.smem_last_write.dom().contains(a) ==> (
                #[trigger] post.smem_last_write[a]) == pre.smem_last_write[a])
            &&& (forall|a: int| #[trigger]
                post.smem_last_reads.dom().contains(a) == (!(lo <= a < hi)
                    && pre.smem_last_reads.dom().contains(a)))
            &&& (forall|a: int|
                !(lo <= a < hi) && pre.smem_last_reads.dom().contains(a) ==> (
                #[trigger] post.smem_last_reads[a]) == pre.smem_last_reads[a])
            &&& (forall|a: int| #[trigger]
                post.smem_unpublished_generic.dom().contains(a) == (!(lo <= a < hi)
                    && pre.smem_unpublished_generic.dom().contains(a)))
            &&& (forall|a: int|
                !(lo <= a < hi) && pre.smem_unpublished_generic.dom().contains(a) ==> (
                #[trigger] post.smem_unpublished_generic[a]) == pre.smem_unpublished_generic[a])
            &&& (forall|a: int| #[trigger]
                post.smem_tma_sync.dom().contains(a) == ((lo <= a < hi)
                    || pre.smem_tma_sync.dom().contains(a)))
            &&& (forall|a: int|
                (lo <= a < hi || pre.smem_tma_sync.dom().contains(a)) ==> (
                #[trigger] post.smem_tma_sync[a]) == if lo <= a < hi {
                    (ld.mbar_addr, ld.generation)
                } else {
                    pre.smem_tma_sync[a]
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    reveal(cta_step_tma_service);
    let ld = pre.pending_loads[idx];
    let lo = ld.smem_addr;
    let hi = ld.smem_addr + (ld.total_bytes as int);
    assert forall|a: int| !(lo <= a < hi) implies #[trigger] post.smem.dom().contains(a)
        == pre.smem.dom().contains(a) by {
        assert(post.smem.get(a) == pre.smem.get(a));
    };
    assert forall|a: int| !(lo <= a < hi) && pre.smem.dom().contains(a) implies (
    #[trigger] post.smem[a]) == pre.smem[a] by {
        assert(post.smem.get(a) == pre.smem.get(a));
    };
    assert forall|a: int| !(lo <= a < hi) implies #[trigger] post.smem_ideal.dom().contains(a)
        == pre.smem_ideal.dom().contains(a) by {
        let _ = post.smem.get(a);
        assert(post.smem_ideal.get(a) == pre.smem_ideal.get(a));
    };
    assert forall|a: int| !(lo <= a < hi) && pre.smem_ideal.dom().contains(a) implies (
    #[trigger] post.smem_ideal[a]) == pre.smem_ideal[a] by {
        let _ = post.smem.get(a);
        assert(post.smem_ideal.get(a) == pre.smem_ideal.get(a));
    };
}

/// Isolated `cta_step_tma_service` element-wise unpacker for `rem == 0` (zero `wg_*_inv`).
pub proof fn lemma_unpack_tma_service_rem0(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].remaining_bytes <= 1048575,
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
        pre.pending_loads[idx].issuer == 0,
        buffer_dtype_at(
            &ctx.s,
            ctx.l.tensor_maps@[pre.pending_loads[idx].map_id as int].buf_id as int,
        ) == Storage::Bf16,
    ensures
        ({
            let ld = pre.pending_loads[idx];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let b = m.buf_id;
            let sh = buffer_shape(&ctx.s, &ctx.inp, b as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let src_mem = pre.threads[0].mem;
            &&& post.events == pre.events.update(0, pre.events[0] + reads)
            &&& (forall|ei: int|
                0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(
                        m.box_dims@,
                        m.elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
                    inside(sh, pos) ==> {
                        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), b, pos);
                        &&& post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1)
                        &&& post.smem[phys] == src_mem[ga]
                        &&& post.smem[phys + 1] == src_mem[ga + 1]
                        &&& post.smem_ideal.get(phys) == Some(
                            (
                                Storage::Bf16,
                                cell_ideal_value(
                                    &ctx.s,
                                    &ctx.inp,
                                    ctx.ctx0(),
                                    src_mem,
                                    pre.global_ideal,
                                    b,
                                    pos,
                                ),
                            ),
                        )
                    }
                })
            &&& (forall|ri: int|
                0 <= ri < reads.len() ==> {
                    let e = #[trigger] reads[ri];
                    &&& !e.is_write
                    &&& e.bytes.len() == 2
                    &&& e.bytes[0] == src_mem[e.addr]
                    &&& e.bytes[1] == src_mem[e.addr + 1]
                    &&& exists|ei: int|
                        0 <= ei < elems && inside(
                            sh,
                            #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        ) && event_at(
                            &ctx.s,
                            &ctx.inp,
                            ctx.ctx0(),
                            e,
                            b,
                            tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        )
                })
        }),
{
    hide(tma_global_pos);
    broadcast use super::tma_helpers::axiom_seq_new_2;

    reveal(cta_step_tma_service);
    assert(element::width(Storage::Bf16) == 2nat);
    let ld = pre.pending_loads[idx];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let b = m.buf_id;
    let sh = buffer_shape(&ctx.s, &ctx.inp, b as int);
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let src_mem = pre.threads[0].mem;
    assert forall|ei: int| 0 <= ei < elems implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
        inside(sh, pos) ==> {
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), b, pos);
            post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1) && post.smem[phys]
                == src_mem[ga] && post.smem[phys + 1] == src_mem[ga + 1]
        }
    } by {
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
        if inside(sh, pos) {
            assert(post.smem.get(phys) is Some && post.smem.get(phys + 1) is Some);
        }
    };
}

/// Post-service `smem_last_write` map for a completed G2S load (`rem == 0`).
pub open spec fn g2s_rem0_last_write(pre: CtaState, ld: PendingTmaLoad) -> Map<int, (nat, nat)> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(pre.smem_last_write.dom().difference(span), |a: int| pre.smem_last_write[a])
}

/// Post-service `smem_last_reads` map for a completed G2S load (`rem == 0`).
pub open spec fn g2s_rem0_last_reads(pre: CtaState, ld: PendingTmaLoad) -> Map<int, Map<nat, nat>> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(pre.smem_last_reads.dom().difference(span), |a: int| pre.smem_last_reads[a])
}

/// Post-service `smem_tma_sync` map for a completed G2S load (`rem == 0`).
pub open spec fn g2s_rem0_tma_sync(pre: CtaState, ld: PendingTmaLoad) -> Map<int, (int, nat)> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(
        pre.smem_tma_sync.dom().union(span),
        |a: int|
            if span.contains(a) {
                (ld.mbar_addr, ld.generation)
            } else {
                pre.smem_tma_sync[a]
            },
    )
}

/// Post-service `smem_unpublished_generic` map for a completed G2S load (`rem == 0`).
pub open spec fn g2s_rem0_unpub(pre: CtaState, ld: PendingTmaLoad) -> Map<int, nat> {
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    Map::new(
        pre.smem_unpublished_generic.dom().difference(span),
        |a: int| pre.smem_unpublished_generic[a],
    )
}

/// Per-element post-service witness predicate (mirrors `ring_complete::tma_complete_elem_ok`).
pub open spec fn g2s_complete_elem_ok(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    reads: Seq<MemoryEvent>,
    ei: int,
) -> bool {
    let ld = pre.pending_loads[idx];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let b = m.buf_id;
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), b, pos);
    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
    &&& inside(buffer_shape(&ctx.s, &ctx.inp, b as int), pos)
    &&& spec_bytes_initialized(ctx.mem, ga, 2)
    &&& (forall|a: int|
        phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(ctx.mem[ga + (a - phys)]))
    &&& post.smem_ideal.get(phys) == Some(
        (
            Storage::Bf16,
            cell_ideal_value(&ctx.s, &ctx.inp, ctx.ctx0(), ctx.mem, pre.global_ideal, b, pos),
        ),
    )
    &&& exists|ri: int|
        0 <= ri < reads.len() && {
            let e = #[trigger] reads[ri];
            &&& e.step_index == pre.events[0].len() + ri as nat
            &&& e.pc == ld.issue_pc && !e.is_write && e.addr == ga && e.width == 2
            &&& e.bytes.len() == 2 && e.bytes[0] == ctx.mem[ga] && e.bytes[1] == ctx.mem[ga + 1]
        }
}

/// Isolated `cta_step_tma_service` packer for `rem == 0` (mirrors `ring_complete::lemma_tma_service_cta_pack`).
pub proof fn lemma_pack_tma_service_rem0(
    ctx: WgCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    reads: Seq<MemoryEvent>,
)
    requires
        ctx.members.len() > 0 && pre.threads.len() == ctx.members.len() && pre.events.len()
            == ctx.members.len(),
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].issuer == 0,
        (pre.pending_loads[idx].map_id as int) < ctx.l.tensor_maps@.len(),
        0 < pre.pending_loads[idx].remaining_bytes <= pre.pending_loads[idx].total_bytes,
        pre.pending_loads[idx].remaining_bytes <= 1048575,
        pre.threads[0].mem == ctx.mem,
        buffer_dtype_at(
            &ctx.s,
            ctx.l.tensor_maps@[pre.pending_loads[idx].map_id as int].buf_id as int,
        ) == Storage::Bf16,
        pre.barriers.dom().contains(pre.pending_loads[idx].mbar_addr),
        pre.barriers[pre.pending_loads[idx].mbar_addr].generation
            == pre.pending_loads[idx].generation,
        phase::change(
            pre.barriers[pre.pending_loads[idx].mbar_addr],
            phase::Change::Complete(pre.pending_loads[idx].remaining_bytes as u32),
        ) is Some,
        post == (CtaState {
            events: pre.events.update(0, pre.events[0] + reads),
            smem: post.smem,
            smem_ideal: post.smem_ideal,
            smem_last_write: g2s_rem0_last_write(pre, pre.pending_loads[idx]),
            smem_last_reads: g2s_rem0_last_reads(pre, pre.pending_loads[idx]),
            smem_tma_sync: g2s_rem0_tma_sync(pre, pre.pending_loads[idx]),
            smem_unpublished_generic: g2s_rem0_unpub(pre, pre.pending_loads[idx]),
            barriers: pre.barriers.insert(
                pre.pending_loads[idx].mbar_addr,
                phase::change(
                    pre.barriers[pre.pending_loads[idx].mbar_addr],
                    phase::Change::Complete(pre.pending_loads[idx].remaining_bytes as u32),
                )->Some_0,
            ),
            pending_loads: pre.pending_loads.remove(idx),
            ..pre
        }),
        forall|a: int|
            !(pre.pending_loads[idx].smem_addr <= a < pre.pending_loads[idx].smem_addr
                + pre.pending_loads[idx].total_bytes) ==> (#[trigger] post.smem.get(a))
                == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a),
        ({
            let ld = pre.pending_loads[idx];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                    0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                        ld.smem_addr + ei * 2,
                        m.swizzle,
                    )) ==> (#[trigger] post.smem_ideal.get(a)) is None
        }),
        ({
            let ld = pre.pending_loads[idx];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|ei: int|
                0 <= ei < elems ==> #[trigger] g2s_complete_elem_ok(ctx, pre, post, idx, reads, ei)
        }),
        ({
            let ld = pre.pending_loads[idx];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let b = m.buf_id;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|ri: int|
                0 <= ri < reads.len() ==> {
                    let e = #[trigger] reads[ri];
                    !e.is_write && e.bytes.len() == 2 && e.bytes[0] == ctx.mem[e.addr] && e.bytes[1]
                        == ctx.mem[e.addr + 1] && exists|ei: int|
                        #![trigger tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei)]
                        0 <= ei < elems && inside(
                            buffer_shape(&ctx.s, &ctx.inp, b as int),
                            tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        ) && event_at(
                            &ctx.s,
                            &ctx.inp,
                            ctx.ctx0(),
                            e,
                            b,
                            tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                        )
                }
        }),
    ensures
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            reads,
        ),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    reveal(cta_step_tma_service);
    let ld = pre.pending_loads[idx];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    assert(element::width(Storage::Bf16) == 2nat);
    assert(post.smem_last_write =~= Map::new(
        pre.smem_last_write.dom().difference(span),
        |a: int| pre.smem_last_write[a],
    ));
    assert(post.smem_last_reads =~= Map::new(
        pre.smem_last_reads.dom().difference(span),
        |a: int| pre.smem_last_reads[a],
    ));
    assert(post.smem_tma_sync =~= Map::new(
        pre.smem_tma_sync.dom().union(span),
        |a: int|
            if span.contains(a) {
                (ld.mbar_addr, ld.generation)
            } else {
                pre.smem_tma_sync[a]
            },
    ));
    assert(post.smem_unpublished_generic =~= Map::new(
        pre.smem_unpublished_generic.dom().difference(span),
        |a: int| pre.smem_unpublished_generic[a],
    ));
    assert forall|ei: int| 0 <= ei < elems implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), m.buf_id, pos);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& inside(buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int), pos)
        &&& spec_bytes_initialized(ctx.mem, ga, 2)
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
                    ctx.ctx0(),
                    ctx.mem,
                    pre.global_ideal,
                    m.buf_id,
                    pos,
                ),
            ),
        )
        &&& exists|ri: int|
            0 <= ri < reads.len() && (#[trigger] reads[ri]) == (MemoryEvent {
                step_index: pre.events[0].len() + ri as nat,
                pc: ld.issue_pc,
                is_write: false,
                addr: ga,
                width: 2,
                bytes: Seq::new(2, |j: int| ctx.mem[ga + j]),
            })
    } by {
        assert(g2s_complete_elem_ok(ctx, pre, post, idx, reads, ei));
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), m.buf_id, pos);
        let ri = choose|ri: int|
            0 <= ri < reads.len() && {
                let e = #[trigger] reads[ri];
                &&& e.step_index == pre.events[0].len() + ri as nat
                &&& e.pc == ld.issue_pc && !e.is_write && e.addr == ga && e.width == 2
                &&& e.bytes.len() == 2 && e.bytes[0] == ctx.mem[ga] && e.bytes[1] == ctx.mem[ga + 1]
            };
        assert(reads[ri].bytes =~= Seq::new(2, |j: int| ctx.mem[ga + j]));
        assert(reads[ri] == (MemoryEvent {
            step_index: pre.events[0].len() + ri as nat,
            pc: ld.issue_pc,
            is_write: false,
            addr: ga,
            width: 2,
            bytes: Seq::new(2, |j: int| ctx.mem[ga + j]),
        }));
    };
    assert forall|ri: int| 0 <= ri < reads.len() implies {
        let e = #[trigger] reads[ri];
        !e.is_write && e.bytes == Seq::new(2, |j: int| ctx.mem[e.addr + j])
    } by {
        assert(reads[ri].bytes =~= Seq::new(2, |j: int| ctx.mem[reads[ri].addr + j]));
    };
}

} // verus!
