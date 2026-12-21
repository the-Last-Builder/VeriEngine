//! Isolated `cta_step_tma_store_read` and `cta_step_tma_retire` extraction and
//! existence proofs (with `cta_threads_well_formed` preservation) for 2D and 4D
//! `Xor128B` `TmaEpiBox` epilogues.
use super::tma_epi_cvt::*;
use super::tma_epi_store::*;
use super::tma_epi_types::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::global_effects::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Helper: applying well-formed byte-bounded write events preserves `spec_mem_well_formed`.
proof fn lemma_apply_events_mem_wf(mem: Map<int, int>, evs: Seq<MemoryEvent>)
    requires
        spec_mem_well_formed(mem),
        forall|k: int| 0 <= k < evs.len() ==> valid_event_data(#[trigger] evs[k]),
    ensures
        spec_mem_well_formed(apply_events_to_mem(mem, evs)),
    decreases evs.len(),
{
    if evs.len() > 0 {
        let prev = evs.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies valid_event_data(#[trigger] prev[k]) by {
            assert(prev[k] == evs[k]);
        }
        lemma_apply_events_mem_wf(mem, prev);
        let e = evs.last();
        assert(e == evs[evs.len() - 1]);
        let after = apply_events_to_mem(mem, evs);
        assert forall|a: int| #[trigger] after.dom().contains(a) implies 0 <= a
            < 18446744073709551616 && 0 <= after[a] < 256 by {
            if e.is_write && e.addr <= a < e.addr + e.width {
                assert(0 <= e.bytes[a - e.addr] < 256);
            }
        }
    }
}

/// Existence of `cta_step_tma_store_read` for one `TmaEpiBox` store:
/// snapshots exact BF16 byte pairs and ideal `Cut`s for every cell `(k / 64, k % 64)`.
pub proof fn lemma_tma_epi_store_read_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    idx: int,
    d: TmaEpiBoxData,
) -> (res: (CtaState, Seq<Seq<int>>, Seq<Cut>))
    requires
        d.box_b.valid(),
        cta_state_shapes(pre, ctx.contexts.len()),
        0 <= idx < pre.pending_stores.len(),
        ({
            let st = pre.pending_stores[idx];
            &&& !st.smem_read_done
            &&& (st.map_id as int) < ctx.l.tensor_maps@.len()
            &&& d.box_b.matches_map(ctx.l.tensor_maps@[st.map_id as int], st.coords)
            &&& buffer_dtype_at(&ctx.s, ctx.l.tensor_maps@[st.map_id as int].buf_id as int) is Bf16
            &&& st.smem_addr == d.box_b.smem_base
            &&& st.total_bytes == d.box_b.box_bytes() as nat
        }),
        tma_epi_box_smem_ok(pre, d),
    ensures
        ({
            let (post, snap_b, snap_i) = res;
            &&& cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, snap_b, snap_i)
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place,
                ctx.lines,
                ctx.contexts,
                pre,
                post,
            )
            &&& snap_b.len() == d.box_b.box_elems() && snap_i.len() == d.box_b.box_elems()
            &&& (forall|k: int|
                0 <= k < d.box_b.box_elems() ==> {
                    let hv = (d.halves)(k / 64, k % 64);
                    (#[trigger] snap_b[k]) == seq![(hv % 256) as int, (hv / 256) as int]
                        && snap_i[k] == (d.ideals)(k / 64, k % 64)
                })
            &&& post.pending_stores == pre.pending_stores.update(
                idx,
                PendingTmaStore {
                    smem_read_done: true,
                    snapshot_bytes: snap_b,
                    snapshot_ideals: snap_i,
                    ..pre.pending_stores[idx]
                },
            )
        }),
{
    hide(tma_swizzle_addr);
    reveal(tma_epi_box_smem_ok);
    let b = d.box_b;
    let st = pre.pending_stores[idx];
    let m = ctx.l.tensor_maps@[st.map_id as int];
    lemma_tma_epi_global_pos(b, m, st.coords, 0);
    let snap_b = Seq::new(
        b.box_elems() as nat,
        |k: int|
            {
                let hv = (d.halves)(k / 64, k % 64);
                seq![(hv % 256) as int, (hv / 256) as int]
            },
    );
    let snap_i = Seq::new(b.box_elems() as nat, |k: int| (d.ideals)(k / 64, k % 64));
    assert forall|k: int|
        #![trigger snap_b[k]]
        #![trigger snap_i[k]]
        #![trigger tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle)]
        0 <= k < b.box_elems() implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        &&& st.smem_addr <= phys && phys + 2 <= st.smem_addr + st.total_bytes
        &&& spec_bytes_initialized(pre.smem, phys, 2)
        &&& snap_b[k] == Seq::new(2, |j: int| pre.smem[phys + j])
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(snap_i[k])
    } by {
        let r = k / 64;
        let c = k % 64;
        lemma_tma_epi_cell_in_box(b, r, c);
        let ma = b.cell_addr(r, c);
        assert(ma == tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle));
        reveal_with_fuel(spec_bytes_initialized, 3);
        assert(snap_b[k] =~= Seq::new(2, |j: int| pre.smem[ma + j]));
    }
    let post = CtaState {
        pending_stores: pre.pending_stores.update(
            idx,
            PendingTmaStore {
                smem_read_done: true,
                snapshot_bytes: snap_b,
                snapshot_ideals: snap_i,
                ..st
            },
        ),
        ..pre
    };
    assert(cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, snap_b, snap_i)) by {
        reveal(cta_step_tma_store_read);
    }
    reveal(cta_step);
    (post, snap_b, snap_i)
}

/// Extraction of any `cta_step_tma_store_read` on a `tma_epi_box_smem_ok` box.
pub proof fn lemma_tma_epi_store_read_extract(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    d: TmaEpiBoxData,
)
    requires
        d.box_b.valid(),
        cta_state_shapes(pre, ctx.contexts.len()),
        0 <= idx < pre.pending_stores.len(),
        ({
            let st = pre.pending_stores[idx];
            &&& (st.map_id as int) < ctx.l.tensor_maps@.len()
            &&& d.box_b.matches_map(ctx.l.tensor_maps@[st.map_id as int], st.coords)
            &&& buffer_dtype_at(&ctx.s, ctx.l.tensor_maps@[st.map_id as int].buf_id as int) is Bf16
            &&& st.smem_addr == d.box_b.smem_base
            &&& st.total_bytes == d.box_b.box_bytes() as nat
        }),
        tma_epi_box_smem_ok(pre, d),
        exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
            cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si),
    ensures
        ({
            let st = post.pending_stores[idx];
            &&& post.pending_stores.len() == pre.pending_stores.len()
            &&& st.smem_read_done
            &&& st.snapshot_bytes.len() == d.box_b.box_elems()
            &&& st.snapshot_ideals.len() == d.box_b.box_elems()
            &&& (forall|k: int|
                0 <= k < d.box_b.box_elems() ==> {
                    let hv = (d.halves)(k / 64, k % 64);
                    (#[trigger] st.snapshot_bytes[k]) == seq![(hv % 256) as int, (hv / 256) as int]
                        && st.snapshot_ideals[k] == (d.ideals)(k / 64, k % 64)
                })
            &&& (forall|j: int|
                0 <= j < pre.pending_stores.len() && j != idx ==> post.pending_stores[j]
                    == pre.pending_stores[j])
            &&& post.threads == pre.threads && post.events == pre.events
            &&& post.global_ideal == pre.global_ideal && post.smem == pre.smem
            &&& post.smem_ideal == pre.smem_ideal && post.vclock == pre.vclock
            &&& post.pending_wgmmas == pre.pending_wgmmas
        }),
{
    let (sb, si) = choose|sb: Seq<Seq<int>>, si: Seq<Cut>|
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
    assert(!pre.pending_stores[idx].smem_read_done) by {
        reveal(cta_step_tma_store_read);
    }
    let (other, bytes, ideals) = lemma_tma_epi_store_read_exists(ctx, pre, idx, d);
    reveal(cta_step_tma_store_read);
    assert forall|k: int| #![trigger sb[k]] #![trigger si[k]] 0 <= k < sb.len() implies (
        sb[k],
        si[k],
    ) == (bytes[k], ideals[k]) by {}
    assert(sb =~= bytes);
    assert(si =~= ideals);
}

/// Extraction of any `cta_step_tma_retire` (with `cta_threads_well_formed` preservation).
pub proof fn lemma_tma_epi_store_retire_extract(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
    b: TmaEpiBox,
)
    requires
        b.valid(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_threads_well_formed(pre),
        0 <= idx < pre.pending_stores.len(),
        ({
            let st = pre.pending_stores[idx];
            &&& (st.issuer as int) < ctx.contexts.len()
            &&& (st.map_id as int) < ctx.l.tensor_maps@.len()
            &&& b.matches_map(ctx.l.tensor_maps@[st.map_id as int], st.coords)
            &&& buffer_dtype_at(&ctx.s, ctx.l.tensor_maps@[st.map_id as int].buf_id as int) is Bf16
            &&& st.snapshot_bytes.len() == b.box_elems()
            &&& (forall|k: int|
                0 <= k < b.box_elems() ==> {
                    let ga = cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.contexts[st.issuer as int],
                        ctx.l.tensor_maps@[st.map_id as int].buf_id,
                        #[trigger] b.global_pos(k / 64, k % 64),
                    );
                    0 <= ga && ga + 2 <= 18446744073709551616
                })
            &&& (forall|k: int|
                0 <= k < b.box_elems() ==> st.snapshot_bytes[k].len() == 2 && 0
                    <= st.snapshot_bytes[k][0] < 256 && 0 <= st.snapshot_bytes[k][1] < 256)
        }),
        exists|written: Seq<MemoryEvent>|
            cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.contexts, pre, post, idx, written),
    ensures
        ({
            let st = pre.pending_stores[idx];
            let m = ctx.l.tensor_maps@[st.map_id as int];
            let issuer = st.issuer as int;
            let old_len = pre.events[issuer].len();
            &&& cta_threads_well_formed(post)
            &&& post.pending_stores == pre.pending_stores.remove(idx)
            &&& post.events[issuer].len() == old_len + b.box_elems()
            &&& (forall|j: int|
                0 <= j < old_len ==> post.events[issuer][j] == pre.events[issuer][j])
            &&& (forall|k: int|
                #![trigger post.events[issuer][old_len as int + k]]
                #![trigger st.snapshot_bytes[k]]
                0 <= k < b.box_elems() ==> {
                    let pos = b.global_pos(k / 64, k % 64);
                    let ga = cell_address(&ctx.s, &ctx.inp, ctx.contexts[issuer], m.buf_id, pos);
                    let e = post.events[issuer][old_len as int + k];
                    &&& e == (MemoryEvent {
                        step_index: old_len + k as nat,
                        pc: st.issue_pc,
                        is_write: true,
                        addr: ga,
                        width: 2,
                        bytes: st.snapshot_bytes[k],
                    })
                    &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
                })
            &&& (forall|a: int|
                (forall|k: int|
                    0 <= k < b.box_elems() ==> a != cell_address(
                        &ctx.s,
                        &ctx.inp,
                        ctx.contexts[issuer],
                        m.buf_id,
                        #[trigger] b.global_pos(k / 64, k % 64),
                    )) ==> post.global_ideal.get(a) == pre.global_ideal.get(a))
            &&& (forall|u: int|
                0 <= u < ctx.contexts.len() && u != issuer ==> post.events[u] == pre.events[u]
                    && post.threads[u] == pre.threads[u])
            &&& post.threads[issuer].pc == pre.threads[issuer].pc
            &&& post.threads[issuer].r == pre.threads[issuer].r
            &&& post.threads[issuer].rd == pre.threads[issuer].rd
            &&& post.threads[issuer].p == pre.threads[issuer].p
            &&& post.threads[issuer].f == pre.threads[issuer].f
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.vclock == pre.vclock && post.barriers == pre.barriers
            &&& post.pending_loads == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas
        }),
{
    reveal(cta_step_tma_retire);
    let written = choose|written: Seq<MemoryEvent>|
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.contexts, pre, post, idx, written);
    let st = pre.pending_stores[idx];
    let m = ctx.l.tensor_maps@[st.map_id as int];
    let issuer = st.issuer as int;
    lemma_tma_epi_global_pos(b, m, st.coords, 0);
    assert forall|k: int|
        #![trigger post.events[issuer][pre.events[issuer].len() as int + k]]
        #![trigger st.snapshot_bytes[k]]
        0 <= k < b.box_elems() implies {
        let pos = b.global_pos(k / 64, k % 64);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.contexts[issuer], m.buf_id, pos);
        let e = post.events[issuer][pre.events[issuer].len() as int + k];
        &&& written[k] == e
        &&& e == (MemoryEvent {
            step_index: pre.events[issuer].len() + k as nat,
            pc: st.issue_pc,
            is_write: true,
            addr: ga,
            width: 2,
            bytes: st.snapshot_bytes[k],
        })
        &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
    } by {
        lemma_tma_epi_global_pos(b, m, st.coords, k);
        assert(post.events[issuer][pre.events[issuer].len() as int + k] == written[k]);
    }
    assert forall|a: int|
        (forall|k: int|
            0 <= k < b.box_elems() ==> a != cell_address(
                &ctx.s,
                &ctx.inp,
                ctx.contexts[issuer],
                m.buf_id,
                #[trigger] b.global_pos(k / 64, k % 64),
            )) implies post.global_ideal.get(a) == pre.global_ideal.get(a) by {
        assert forall|k: int| 0 <= k < written.len() implies (#[trigger] written[k]).addr != a by {
            lemma_tma_epi_global_pos(b, m, st.coords, k);
        }
    }
    assert forall|k: int| 0 <= k < written.len() implies valid_event_data(
        #[trigger] written[k],
    ) by {
        lemma_tma_epi_global_pos(b, m, st.coords, k);
        assert(written[k].bytes == st.snapshot_bytes[k]);
        assert forall|j: int| 0 <= j < 2 implies 0 <= #[trigger] written[k].bytes[j] < 256 by {}
    }
    assert(spec_state_well_formed(pre.threads[issuer]));
    lemma_apply_events_mem_wf(pre.threads[issuer].mem, written);
    assert forall|u: int| 0 <= u < post.threads.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
}

/// Existence of `cta_step_tma_retire` for one snapshotted, committed `TmaEpiBox` store
/// whose global cell addresses are pairwise distinct.
pub proof fn lemma_tma_epi_store_retire_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    idx: int,
    b: TmaEpiBox,
) -> (res: (CtaState, Seq<MemoryEvent>))
    requires
        b.valid(),
        cta_state_shapes(pre, ctx.contexts.len()),
        0 <= idx < pre.pending_stores.len(),
        (pre.pending_stores[idx].map_id as int) < ctx.l.tensor_maps@.len(),
        ({
            let st = pre.pending_stores[idx];
            let m = ctx.l.tensor_maps@[st.map_id as int];
            &&& st.smem_read_done
            &&& st.group_id is Some
            &&& (st.issuer as int) < ctx.contexts.len()
            &&& b.matches_map(m, st.coords)
            &&& buffer_dtype_at(&ctx.s, m.buf_id as int) is Bf16
            &&& st.snapshot_bytes.len() == b.box_elems()
            &&& st.snapshot_ideals.len() == b.box_elems()
            &&& (forall|k1: int, k2: int|
                0 <= k1 < b.box_elems() && 0 <= k2 < b.box_elems() && k1 != k2 ==> cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.contexts[st.issuer as int],
                    m.buf_id,
                    #[trigger] b.global_pos(k1 / 64, k1 % 64),
                ) != cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.contexts[st.issuer as int],
                    m.buf_id,
                    #[trigger] b.global_pos(k2 / 64, k2 % 64),
                ))
        }),
    ensures
        ({
            let (post, written) = res;
            &&& cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.contexts, pre, post, idx, written)
            &&& cta_step(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place,
                ctx.lines,
                ctx.contexts,
                pre,
                post,
            )
            &&& post.pending_stores == pre.pending_stores.remove(idx)
        }),
{
    let st = pre.pending_stores[idx];
    let m = ctx.l.tensor_maps@[st.map_id as int];
    let issuer = st.issuer as int;
    let old_len = pre.events[issuer].len();
    lemma_tma_epi_global_pos(b, m, st.coords, 0);
    let written = Seq::new(
        b.box_elems() as nat,
        |k: int|
            {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
                MemoryEvent {
                    step_index: old_len + k as nat,
                    pc: st.issue_pc,
                    is_write: true,
                    addr: cell_address(&ctx.s, &ctx.inp, ctx.contexts[issuer], m.buf_id, pos),
                    width: 2,
                    bytes: st.snapshot_bytes[k],
                }
            },
    );
    let addr_set = set_int_range(0, written.len() as int).map(|k: int| written[k].addr);
    let next_gi = Map::new(
        pre.global_ideal.dom().union(addr_set),
        |a: int|
            if addr_set.contains(a) {
                let k = choose|k: int| 0 <= k < written.len() && (#[trigger] written[k]).addr == a;
                st.snapshot_ideals[k]
            } else {
                pre.global_ideal[a]
            },
    );
    assert forall|k: int| 0 <= k < b.box_elems() implies next_gi.get(written[k].addr) == Some(
        st.snapshot_ideals[k],
    ) by {
        assert(set_int_range(0, written.len() as int).contains(k));
        assert(addr_set.contains(written[k].addr));
        let k2 = choose|j: int|
            0 <= j < written.len() && (#[trigger] written[j]).addr == written[k].addr;
        if k2 != k {
            lemma_tma_epi_global_pos(b, m, st.coords, k);
            lemma_tma_epi_global_pos(b, m, st.coords, k2);
            assert(false);
        }
    }
    let post = CtaState {
        threads: pre.threads.update(
            issuer,
            ThreadState {
                mem: apply_events_to_mem(pre.threads[issuer].mem, written),
                ..pre.threads[issuer]
            },
        ),
        events: pre.events.update(issuer, pre.events[issuer] + written),
        pending_stores: pre.pending_stores.remove(idx),
        global_ideal: next_gi,
        ..pre
    };
    assert forall|a: int|
        (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) implies (
    #[trigger] next_gi.get(a)) == pre.global_ideal.get(a) by {
        assert(!addr_set.contains(a));
    }
    assert(cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.contexts, pre, post, idx, written))
        by {
        reveal(cta_step_tma_retire);
    }
    reveal(cta_step);
    (post, written)
}

} // verus!
