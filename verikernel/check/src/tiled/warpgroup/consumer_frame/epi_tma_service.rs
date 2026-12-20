//! Model-level async TMA S2G read/retire witness packers (`cta_step_tma_store_read`,
//! `cta_step_tma_retire`) and `cta_threads_well_formed` preservation across store steps.
use super::epi_geom::*;
use super::epi_tma_issue::WgS2gCtx;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::effects::element;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Opaque readiness of every BF16 element in the swizzled epilogue tile for TMA S2G read.
#[verifier::opaque]
pub open spec fn epi_smem_ready(gm: WgEpiGeom, pre: CtaState) -> bool {
    forall|row: int, col: int|
        0 <= row < gm.tile_m() && 0 <= col < gm.tile_n ==> {
            let phys = #[trigger] gm.elem_phys(row, col);
            &&& pre.smem.dom().contains(phys) && 0 <= pre.smem[phys] < 256
            &&& pre.smem.dom().contains(phys + 1) && 0 <= pre.smem[phys + 1] < 256
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) is Some
        }
}

proof fn lemma_bytes_init_2(smem: Map<int, int>, phys: int)
    requires
        smem.dom().contains(phys) && 0 <= smem[phys] < 256,
        smem.dom().contains(phys + 1) && 0 <= smem[phys + 1] < 256,
    ensures
        spec_bytes_initialized(smem, phys, 2),
{
    reveal_with_fuel(spec_bytes_initialized, 3);
}

proof fn lemma_epi_store_read_one(sc: WgS2gCtx, pre: CtaState, k: int)
    requires
        sc.geom.valid(),
        0 <= k < sc.geom.tile_m() * sc.geom.tile_n,
        epi_smem_ready(sc.geom, pre),
    ensures
        ({
            let phys = tma_swizzle_addr(sc.geom.epi_base + k * 2, sc.geom.sw);
            &&& sc.geom.epi_base <= phys && phys + 2 <= sc.geom.epi_base + sc.geom.epi_bytes()
            &&& spec_bytes_initialized(pre.smem, phys, 2)
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) is Some
        }),
{
    reveal(epi_smem_ready);
    let (row, col) = lemma_epi_linear_elem(sc.geom, k);
    let phys = sc.geom.elem_phys(row, col);
    assert(phys == tma_swizzle_addr(sc.geom.epi_base + k * 2, sc.geom.sw));
    lemma_bytes_init_2(pre.smem, phys);
}

/// Pure `cta_step_tma_store_read` closer isolated from geometry and `tma_swizzle_addr`.
proof fn lemma_tma_store_read_close(
    sc: WgS2gCtx,
    pre: CtaState,
    post: CtaState,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        pre.pending_stores.len() == 1,
        (sc.map_id as int) < sc.l.tensor_maps@.len(),
        ({
            let st = pre.pending_stores[0];
            let m = sc.l.tensor_maps@[sc.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& st.map_id == sc.map_id && !st.smem_read_done
            &&& buffer_dtype_at(&sc.s, m.buf_id as int) == Storage::Bf16
            &&& sb.len() == elems && si.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> {
                    let phys = #[trigger] tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
                    &&& st.smem_addr <= phys && phys + 2 <= st.smem_addr + st.total_bytes
                    &&& spec_bytes_initialized(pre.smem, phys, 2)
                    &&& pre.smem.dom().contains(phys) && pre.smem.dom().contains(phys + 1)
                })
            &&& (forall|k: int|
                0 <= k < elems ==> {
                    let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
                    (#[trigger] sb[k]) == seq![pre.smem[phys], pre.smem[phys + 1]]
                })
            &&& (forall|k: int|
                0 <= k < elems ==> {
                    let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
                    smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(#[trigger] si[k])
                })
            &&& post == (CtaState {
                pending_stores: pre.pending_stores.update(
                    0,
                    PendingTmaStore {
                        smem_read_done: true,
                        snapshot_bytes: sb,
                        snapshot_ideals: si,
                        ..st
                    },
                ),
                ..pre
            })
        }),
    ensures
        cta_step_tma_store_read(&sc.s, &sc.l, pre, post, 0, sb, si),
{
    let st = pre.pending_stores[0];
    let m = sc.l.tensor_maps@[sc.map_id as int];
    let w = element::width(Storage::Bf16);
    assert(w == 2nat);
    assert forall|f: spec_fn(int) -> int| (#[trigger] Seq::new(2nat, f)) == seq![f(0), f(1)] by {
        assert(Seq::new(2nat, f) =~= seq![f(0), f(1)]);
    }
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert forall|k: int| 0 <= k < elems implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        &&& st.smem_addr <= phys && phys + 2 <= st.smem_addr + st.total_bytes
        &&& spec_bytes_initialized(pre.smem, phys, 2)
        &&& (#[trigger] sb[k]) == seq![pre.smem[phys + 0], pre.smem[phys + 1]]
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(#[trigger] si[k])
    } by {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        assert(phys + 0 == phys);
        let _ = sb[k];
        let _ = si[k];
    }
    reveal(cta_step_tma_store_read);
}

/// Constructive witness for `cta_step_tma_store_read` when `pending_stores == [st]` with `!st.smem_read_done`.
pub proof fn lemma_epi_tma_store_read_pack(sc: WgS2gCtx, pre: CtaState) -> (post: CtaState)
    requires
        sc.geom.valid(),
        cta_state_shapes(pre, sc.members.len()),
        pre.pending_stores.len() == 1,
        (sc.map_id as int) < sc.l.tensor_maps@.len(),
        ({
            let st = pre.pending_stores[0];
            let m = sc.l.tensor_maps@[sc.map_id as int];
            &&& st.map_id == sc.map_id && !st.smem_read_done
            &&& st.smem_addr == sc.geom.epi_base && st.total_bytes == sc.geom.epi_bytes() as nat
            &&& buffer_dtype_at(&sc.s, m.buf_id as int) == Storage::Bf16
            &&& m.swizzle == sc.geom.sw
            &&& m.box_dims@ =~= seq![sc.geom.tile_n as u32, sc.geom.tile_m() as u32]
            &&& m.elem_strides@ =~= seq![1u32, 1u32]
        }),
        epi_smem_ready(sc.geom, pre),
    ensures
        exists|sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
            cta_step_tma_store_read(&sc.s, &sc.l, pre, post, 0, sb, si),
{
    let st = pre.pending_stores[0];
    let m = sc.l.tensor_maps@[sc.map_id as int];
    lemma_tma_box_2d_3d(false, sc.geom.tile_m() as u32, sc.geom.tile_n as u32, 0, 0, 0, 0, 0);
    let elems = (sc.geom.tile_m() as nat) * (sc.geom.tile_n as nat);
    assert(tma_box_elements(m.box_dims@, m.elem_strides@) == elems);
    let sb = Seq::new(
        elems,
        |k: int|
            {
                let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
                seq![pre.smem[phys], pre.smem[phys + 1]]
            },
    );
    let si = Seq::new(
        elems,
        |k: int|
            {
                let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
                smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys)->Some_0
            },
    );
    assert forall|k: int| 0 <= k < elems implies {
        let phys = #[trigger] tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        &&& st.smem_addr <= phys && phys + 2 <= st.smem_addr + st.total_bytes
        &&& spec_bytes_initialized(pre.smem, phys, 2)
        &&& pre.smem.dom().contains(phys) && pre.smem.dom().contains(phys + 1)
    } by {
        lemma_epi_store_read_one(sc, pre, k);
        reveal_with_fuel(spec_bytes_initialized, 3);
    }
    assert forall|k: int| 0 <= k < elems implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        (#[trigger] sb[k]) == seq![pre.smem[phys], pre.smem[phys + 1]]
    } by {}
    assert forall|k: int| 0 <= k < elems implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(#[trigger] si[k])
    } by {
        lemma_epi_store_read_one(sc, pre, k);
    }
    let post = CtaState {
        pending_stores: pre.pending_stores.update(
            0,
            PendingTmaStore { smem_read_done: true, snapshot_bytes: sb, snapshot_ideals: si, ..st },
        ),
        ..pre
    };
    lemma_tma_store_read_close(sc, pre, post, sb, si);
    post
}

/// Constructive witness for `cta_step_tma_retire` when `pending_stores == [st]` is committed & read.
pub proof fn lemma_epi_tma_retire_pack(sc: WgS2gCtx, pre: CtaState) -> (post: CtaState)
    requires
        sc.geom.valid(),
        cta_state_shapes(pre, sc.members.len()),
        128 < sc.members.len(),
        pre.pending_stores.len() == 1,
        ({
            let st = pre.pending_stores[0];
            let m = sc.l.tensor_maps@[sc.map_id as int];
            &&& st.issuer == 128nat && st.map_id == sc.map_id
            &&& st.smem_read_done && st.group_id is Some
            &&& (sc.map_id as int) < sc.l.tensor_maps@.len()
            &&& buffer_dtype_at(&sc.s, m.buf_id as int) == Storage::Bf16
            &&& m.box_dims@ =~= seq![sc.geom.tile_n as u32, sc.geom.tile_m() as u32]
            &&& m.elem_strides@ =~= seq![1u32, 1u32]
            &&& st.coords.len() == 2
            &&& st.snapshot_bytes.len() == (sc.geom.tile_m() as nat) * (sc.geom.tile_n as nat)
            &&& st.snapshot_ideals.len() == (sc.geom.tile_m() as nat) * (sc.geom.tile_n as nat)
            &&& (forall|k1: int, k2: int|
                0 <= k1 < k2 < st.snapshot_bytes.len() ==> cell_address(
                    &sc.s,
                    &sc.inp,
                    sc.members[128],
                    m.buf_id,
                    #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k1),
                ) != cell_address(
                    &sc.s,
                    &sc.inp,
                    sc.members[128],
                    m.buf_id,
                    #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k2),
                ))
        }),
    ensures
        exists|written: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_retire(&sc.s, &sc.l, &sc.inp, sc.members, pre, post, 0, written),
{
    let st = pre.pending_stores[0];
    let m = sc.l.tensor_maps@[sc.map_id as int];
    let ctx = sc.members[128];
    lemma_tma_box_2d_3d(false, sc.geom.tile_m() as u32, sc.geom.tile_n as u32, 0, 0, 0, 0, 0);
    let elems = (sc.geom.tile_m() as nat) * (sc.geom.tile_n as nat);
    assert(tma_box_elements(m.box_dims@, m.elem_strides@) == elems);
    let written = Seq::new(
        elems,
        |k: int|
            MemoryEvent {
                step_index: pre.events[128].len() + k as nat,
                pc: st.issue_pc,
                is_write: true,
                addr: cell_address(
                    &sc.s,
                    &sc.inp,
                    ctx,
                    m.buf_id,
                    tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k),
                ),
                width: 2nat,
                bytes: st.snapshot_bytes[k],
            },
    );
    let dom_addrs = vstd::set_lib::set_int_range(0, elems as int).map(|k: int| written[k].addr);
    let written_addrs = Map::new(
        dom_addrs,
        |a: int|
            {
                let k = choose|k: int| 0 <= k < elems && (#[trigger] written[k]).addr == a;
                st.snapshot_ideals[k]
            },
    );
    let post = CtaState {
        threads: pre.threads.update(
            128,
            ThreadState {
                mem: apply_events_to_mem(pre.threads[128].mem, written),
                ..pre.threads[128]
            },
        ),
        events: pre.events.update(128, pre.events[128] + written),
        pending_stores: pre.pending_stores.remove(0),
        global_ideal: pre.global_ideal.union_prefer_right(written_addrs),
        ..pre
    };
    assert(cta_step_tma_retire(&sc.s, &sc.l, &sc.inp, sc.members, pre, post, 0, written)) by {
        reveal(cta_step_tma_retire);
        assert forall|k: int| 0 <= k < elems implies post.global_ideal.get(
            (#[trigger] written[k]).addr,
        ) == Some(st.snapshot_ideals[k]) by {
            let a = written[k].addr;
            vstd::set_lib::lemma_int_range(0, elems as int);
            assert(vstd::set_lib::set_int_range(0, elems as int).contains(k));
            assert(written_addrs.dom().contains(a));
            let k0 = choose|j: int| 0 <= j < elems && (#[trigger] written[j]).addr == a;
            assert(k0 == k);
        }
    }
    post
}

/// Preserves `spec_mem_well_formed` across `apply_events_to_mem` when every write is in-bounds with bytes in `0..256`.
proof fn lemma_apply_events_mem_wf(mem: Map<int, int>, events: Seq<MemoryEvent>)
    requires
        spec_mem_well_formed(mem),
        forall|k: int|
            0 <= k < events.len() && (#[trigger] events[k]).is_write ==> {
                &&& 0 <= events[k].addr && events[k].addr + (events[k].width as int)
                    <= 18446744073709551616
                &&& events[k].bytes.len() == events[k].width
                &&& (forall|j: int|
                    0 <= j < events[k].bytes.len() ==> 0 <= #[trigger] events[k].bytes[j] < 256)
            },
    ensures
        spec_mem_well_formed(apply_events_to_mem(mem, events)),
    decreases events.len(),
{
    if events.len() > 0 {
        let prev = events.drop_last();
        assert forall|k: int| 0 <= k < prev.len() && (#[trigger] prev[k]).is_write implies {
            &&& 0 <= prev[k].addr && prev[k].addr + (prev[k].width as int) <= 18446744073709551616
            &&& prev[k].bytes.len() == prev[k].width
            &&& (forall|j: int|
                0 <= j < prev[k].bytes.len() ==> 0 <= #[trigger] prev[k].bytes[j] < 256)
        } by {
            assert(prev[k] == events[k]);
        }
        lemma_apply_events_mem_wf(mem, prev);
        let e = events.last();
        assert(e == events[events.len() - 1]);
        let prev_mem = apply_events_to_mem(mem, prev);
        let post_mem = apply_event_to_mem(prev_mem, e);
        assert forall|a: int| #[trigger] post_mem.dom().contains(a) implies 0 <= a && a
            < 18446744073709551616 && 0 <= post_mem[a] < 256 by {
            if e.is_write {
                vstd::set_lib::lemma_int_range(e.addr, e.addr + (e.width as int));
                if e.addr <= a < e.addr + (e.width as int) {
                    assert(post_mem[a] == e.bytes[a - e.addr]);
                } else {
                    assert(prev_mem.dom().contains(a) && post_mem[a] == prev_mem[a]);
                }
            }
        }
    }
}

/// Extends `cta_threads_well_formed` across `cta_step_tma_store_read` and `cta_step_tma_retire`.
pub proof fn lemma_tma_store_steps_preserve_wf(
    sc: WgS2gCtx,
    pre: CtaState,
    post: CtaState,
    idx: int,
)
    requires
        cta_state_shapes(pre, sc.members.len()),
        cta_threads_well_formed(pre),
        0 <= idx < pre.pending_stores.len(),
        pre.pending_stores[idx].issuer < sc.members.len(),
        (pre.pending_stores[idx].map_id as int) < sc.l.tensor_maps@.len(),
        (exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
            cta_step_tma_store_read(&sc.s, &sc.l, pre, post, idx, sb, si)) || ((forall|
            k: int,
            j: int,
        |
            0 <= k < pre.pending_stores[idx].snapshot_bytes.len() && 0 <= j
                < pre.pending_stores[idx].snapshot_bytes[k].len() ==> 0
                <= #[trigger] pre.pending_stores[idx].snapshot_bytes[k][j] < 256) && (forall|k: int|

            0 <= k < pre.pending_stores[idx].snapshot_bytes.len() ==> {
                let m = sc.l.tensor_maps@[pre.pending_stores[idx].map_id as int];
                let w = element::width(buffer_dtype_at(&sc.s, m.buf_id as int));
                let ga = cell_address(
                    &sc.s,
                    &sc.inp,
                    sc.members[pre.pending_stores[idx].issuer as int],
                    m.buf_id,
                    tma_global_pos(m.box_dims@, m.elem_strides@, pre.pending_stores[idx].coords, k),
                );
                &&& (#[trigger] pre.pending_stores[idx].snapshot_bytes[k]).len() == w
                &&& 0 <= ga && ga + (w as int) <= 18446744073709551616
            }) && exists|written: Seq<MemoryEvent>|
            cta_step_tma_retire(&sc.s, &sc.l, &sc.inp, sc.members, pre, post, idx, written)),
    ensures
        cta_threads_well_formed(post),
{
    reveal(cta_threads_well_formed);
    if exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
        cta_step_tma_store_read(&sc.s, &sc.l, pre, post, idx, sb, si) {
        reveal(cta_step_tma_store_read);
    } else {
        let written = choose|written: Seq<MemoryEvent>|
            cta_step_tma_retire(&sc.s, &sc.l, &sc.inp, sc.members, pre, post, idx, written);
        reveal(cta_step_tma_retire);
        let issuer = pre.pending_stores[idx].issuer as int;
        assert(spec_state_well_formed(pre.threads[issuer]));
        lemma_apply_events_mem_wf(pre.threads[issuer].mem, written);
        assert forall|t: int| 0 <= t < post.threads.len() implies #[trigger] spec_state_well_formed(
            post.threads[t],
        ) by {
            if t != issuer {
                assert(post.threads[t] == pre.threads[t]);
            }
        }
    }
}

} // verus!
