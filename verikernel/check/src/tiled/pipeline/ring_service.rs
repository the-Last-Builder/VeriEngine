//! Asynchronous TMA G2S byte-credit service (`cta_step_tma_service`) invariant
//! preservation lemma.
use super::ring_state::*;
use super::sym_val::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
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

pub use super::ring_swizzle::*;

verus! {

proof fn lemma_tma_service_unpack(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        0 <= idx < pre.pending_loads.len(),
        ({
            let ld = pre.pending_loads[idx];
            let m = l.tensor_maps@[ld.map_id as int];
            let b = m.buf_id;
            let d = buffer_dtype_at(s, b as int);
            let w = element::width(d);
            let sh = buffer_shape(s, inp, b as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let src_mem = pre.threads[ld.issuer as int].mem;
            let ctx = contexts[ld.issuer as int];
            let rem = (ld.remaining_bytes - chunk as nat) as nat;
            &&& 0 < chunk <= ld.remaining_bytes
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
            &&& ({
                let next_b = phase::change(
                    pre.barriers[ld.mbar_addr],
                    phase::Change::Complete(chunk),
                )->Some_0;
                if rem > 0 {
                    &&& reads.len() == 0
                    &&& post == (CtaState {
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: pre.pending_loads.update(
                            idx,
                            PendingTmaLoad { remaining_bytes: rem, ..ld },
                        ),
                        ..pre
                    })
                } else {
                    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
                    let next_last_write = Map::new(
                        pre.smem_last_write.dom().difference(span),
                        |a: int| pre.smem_last_write[a],
                    );
                    let next_last_reads = Map::new(
                        pre.smem_last_reads.dom().difference(span),
                        |a: int| pre.smem_last_reads[a],
                    );
                    let next_unpub = Map::new(
                        pre.smem_unpublished_generic.dom().difference(span),
                        |a: int| pre.smem_unpublished_generic[a],
                    );
                    let next_tma_sync = Map::new(
                        pre.smem_tma_sync.dom().union(span),
                        |a: int|
                            if span.contains(a) {
                                (ld.mbar_addr, ld.generation)
                            } else {
                                pre.smem_tma_sync[a]
                            },
                    );
                    &&& post == (CtaState {
                        events: pre.events.update(
                            ld.issuer as int,
                            pre.events[ld.issuer as int] + reads,
                        ),
                        smem: post.smem,
                        smem_ideal: post.smem_ideal,
                        smem_last_write: next_last_write,
                        smem_last_reads: next_last_reads,
                        smem_tma_sync: next_tma_sync,
                        smem_unpublished_generic: next_unpub,
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: pre.pending_loads.remove(idx),
                        ..pre
                    })
                    &&& (forall|a: int|
                        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (
                        #[trigger] post.smem.get(a)) == pre.smem.get(a) && post.smem_ideal.get(a)
                            == pre.smem_ideal.get(a))
                    &&& (forall|ei: int|
                        0 <= ei < elems ==> {
                            let pos = #[trigger] tma_global_pos(
                                m.box_dims@,
                                m.elem_strides@,
                                ld.coords,
                                ei,
                            );
                            let phys = tma_swizzle_addr(ld.smem_addr + ei * (w as int), m.swizzle);
                            &&& ld.smem_addr <= phys && phys + w <= ld.smem_addr + ld.total_bytes
                            &&& (inside(sh, pos) ==> {
                                let ga = cell_address(s, inp, ctx, b, pos);
                                &&& (forall|a: int|
                                    phys <= a < phys + w ==> (#[trigger] post.smem.get(a)) == Some(
                                        src_mem[ga + (a - phys)],
                                    ))
                                &&& post.smem_ideal.get(phys) == Some(
                                    (
                                        d,
                                        cell_ideal_value(
                                            s,
                                            inp,
                                            ctx,
                                            src_mem,
                                            pre.global_ideal,
                                            b,
                                            pos,
                                        ),
                                    ),
                                )
                            })
                        })
                    &&& (forall|ri: int|
                        0 <= ri < reads.len() ==> {
                            let e = #[trigger] reads[ri];
                            !e.is_write && e.bytes == Seq::new(w, |j: int| src_mem[e.addr + j])
                                && exists|ei: int|
                                0 <= ei < elems && inside(
                                    sh,
                                    #[trigger] tma_global_pos(
                                        m.box_dims@,
                                        m.elem_strides@,
                                        ld.coords,
                                        ei,
                                    ),
                                ) && event_at(
                                    s,
                                    inp,
                                    ctx,
                                    e,
                                    b,
                                    tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                                )
                        })
                }
            })
        }),
{
    reveal(cta_step_tma_service);
}

/// Named predicate for a permitted input TMA read event (avoids duplicate inner `exists`).
pub open spec fn valid_tma_read_event(
    s: &OpSpec,
    cs: &ContractionSpec,
    inp: &InputState,
    ctx0: ThreadContext,
    e: MemoryEvent,
) -> bool {
    !e.is_write && valid_event_data(e) && exists|rb: u32, rp: Shape|
        rb != cs.out_buf && readable_buffer(s, rb as int) && event_at(s, inp, ctx0, e, rb, rp)
}

proof fn lemma_tma_service_reads_valid(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
    buf: u32,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        binding(s, l, inp, contexts[0], mem),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        pre.threads[0].mem == mem,
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].issuer == 0,
        pre.pending_loads[idx].remaining_bytes == chunk as nat,
        pre.pending_loads[idx].map_id < l.tensor_maps@.len(),
        l.tensor_maps@[pre.pending_loads[idx].map_id as int].buf_id == buf,
        buf == rl.lhs_buf || buf == rl.rhs_buf,
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        forall|ri: int|
            0 <= ri < reads.len() ==> valid_tma_read_event(
                s,
                cs,
                inp,
                contexts[0],
                #[trigger] reads[ri],
            ),
{
    lemma_tma_service_unpack(s, l, inp, contexts, pre, post, idx, chunk, reads);
    reveal(binding);
    let ld = pre.pending_loads[idx];
    let m = l.tensor_maps@[ld.map_id as int];
    assert forall|ri: int| 0 <= ri < reads.len() implies valid_tma_read_event(
        s,
        cs,
        inp,
        contexts[0],
        #[trigger] reads[ri],
    ) by {
        let e = reads[ri];
        let ei = choose|ei: int|
            0 <= ei < tma_box_elements(m.box_dims@, m.elem_strides@) && inside(
                buffer_shape(s, inp, buf as int),
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            ) && event_at(
                s,
                inp,
                contexts[0],
                e,
                buf,
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
            );
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        assert(cell(s, inp, buf, pos) && readable_buffer(s, buf as int));
        assert(buffer_interval(s, l, inp, contexts[0], buf));
        lemma_offset_bound(buffer_shape(s, inp, buf as int), pos);
        assert(0 <= e.addr && e.addr + 2 <= 18446744073709551616);
        assert(spec_bytes_initialized(mem, e.addr, 2));
        reveal_with_fuel(spec_bytes_initialized, 3);
        assert(e.width == 2 && e.bytes.len() == 2);
        assert(0 <= mem[e.addr] < 256 && 0 <= mem[e.addr + 1] < 256);
        assert(0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256);
    }
}

/// Single-byte `post.smem.dom().contains(a)` step for `rem == 0`.
proof fn lemma_tma_rem0_one_dom(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    post: CtaState,
    rl: RingLayout,
    is_a: bool,
    map_id: u32,
    rows: u32,
    sw: SwizzleKind,
    buf: u32,
    batch_c: int,
    row_c: int,
    k_c: int,
    ld: PendingTmaLoad,
    a: int,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        input_valid(s, inp),
        map_id == (if is_a {
            rl.a_map_id
        } else {
            rl.b_map_id
        }),
        rows == (if is_a {
            rl.tile_m
        } else {
            rl.tile_n
        }),
        sw == (if is_a {
            rl.swizzle_a
        } else {
            rl.swizzle_b
        }),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
        ld.smem_addr >= 0 && ld.smem_addr % tma_base_align(sw) == 0,
        ld.total_bytes == 2 * (rows as nat) * (rl.tile_k as nat),
        ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int),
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
        ld.coords =~= if rl.batch_dim is Some {
            seq![k_c, row_c, batch_c]
        } else {
            seq![k_c, row_c]
        },
        ({
            let m = l.tensor_maps@[map_id as int];
            let sh = buffer_shape(s, inp, buf as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            forall|ei: int|
                0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(
                        l.tensor_maps@[map_id as int].box_dims@,
                        l.tensor_maps@[map_id as int].elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = swz_byte(ld.smem_addr + ei * 2, sw);
                    inside(sh, pos) ==> forall|x: int|
                        phys <= x < phys + 2 ==> (#[trigger] post.smem.get(x)) == Some(
                            mem[cell_address(s, inp, ctx0, buf, pos) + (x - phys)],
                        )
                }
        }),
    ensures
        post.smem.dom().contains(a),
{
    let is_3d = rl.batch_dim is Some;
    let m = l.tensor_maps@[map_id as int];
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
    let (row, kk) = lemma_swz_byte_inv_core(sw, ld.smem_addr, rows as int, rl.tile_k as int, a);
    let lin = swz_byte(a, sw);
    let ei = (lin - ld.smem_addr) / 2;
    lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, batch_c, row_c, k_c, row, kk);
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    assert(inside(buffer_shape(s, inp, buf as int), pos));
    assert(ei * 2 == 2 * ei);
    let phys = swz_byte(ld.smem_addr + ei * 2, sw);
    assert(phys <= a < phys + 2 && post.smem.get(a) is Some);
}

proof fn lemma_swz_even_addr(sw: SwizzleKind, base: int, ei: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0 && base % tma_base_align(sw) == 0,
        ei >= 0,
    ensures
        swz_byte(base + ei * 2, sw) % 2 == 0,
{
    assert(base % 2 == 0) by {
        match sw {
            SwizzleKind::Linear => {
                lemma_fundamental_div_mod(base, 128);
            },
            SwizzleKind::Xor32B => {
                lemma_fundamental_div_mod(base, 256);
            },
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(base, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(base, 1024);
            },
            SwizzleKind::Pad16B => {},
        }
    }
    lemma_fundamental_div_mod(base, 2);
    lemma_mod_multiples_basic(base / 2 + ei, 2);
    assert(ei * 2 == 2 * ei);
    lemma_swz_byte_parity(sw, base + ei * 2, 0);
}

proof fn lemma_cs_input_buf_shape(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    rl: RingLayout,
    is_a: bool,
    buf: u32,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
    ensures
        buffer_dtype_at(s, buf as int) == Storage::Bf16,
        buffer_shape(s, inp, buf as int) =~= match rl.batch_dim {
            None => seq![
                if is_a {
                    cs.m_dim.eval(inp)
                } else {
                    cs.n_dim.eval(inp)
                },
                cs.k_dim.eval(inp),
            ],
            Some((_, bd)) => seq![
                bd.eval(inp),
                if is_a {
                    cs.m_dim.eval(inp)
                } else {
                    cs.n_dim.eval(inp)
                },
                cs.k_dim.eval(inp),
            ],
        },
{
    match rl.batch_dim {
        None => assert(cs.batch_dims@.len() == 0),
        Some((_, bd)) => {
            assert(cs.batch_dims@.len() == 1 && cs.batch_dims@[0] == bd);
            assert(eval_dims(cs.batch_dims@, inp) =~= seq![bd.eval(inp)]);
        },
    }
}

/// Single-cell `(r, kk)` proof for `rem == 0`.
proof fn lemma_tma_rem0_one_cell(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    k_col: nat,
    is_a: bool,
    map_id: u32,
    rows: u32,
    sw: SwizzleKind,
    buf: u32,
    batch_c: int,
    row_c: int,
    k_c: int,
    ld: PendingTmaLoad,
    r: int,
    kk: int,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        input_valid(s, inp),
        map_id == (if is_a {
            rl.a_map_id
        } else {
            rl.b_map_id
        }),
        rows == (if is_a {
            rl.tile_m
        } else {
            rl.tile_n
        }),
        sw == (if is_a {
            rl.swizzle_a
        } else {
            rl.swizzle_b
        }),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
        ld.smem_addr >= 0 && ld.smem_addr % tma_base_align(sw) == 0,
        ld.total_bytes == 2 * (rows as nat) * (rl.tile_k as nat),
        k_c == (k_col as int) * (rl.tile_k as int),
        row_c == (if is_a {
            rl.m_axis
        } else {
            rl.n_axis
        }).eval(ctx0) * (rows as int),
        batch_c == match rl.batch_dim {
            None => 0int,
            Some((ba, _)) => ba.eval(ctx0),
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
        ld.coords =~= if rl.batch_dim is Some {
            seq![k_c, row_c, batch_c]
        } else {
            seq![k_c, row_c]
        },
        0 <= r < rows as int && 0 <= kk < rl.tile_k as int,
        ({
            let m = l.tensor_maps@[map_id as int];
            let sh = buffer_shape(s, inp, buf as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& (forall|pos: Shape|
                inside(sh, pos) ==> !pre.global_ideal.dom().contains(
                    cell_address(s, inp, ctx0, buf, pos),
                ))
            &&& (forall|ei: int|
                0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(
                        l.tensor_maps@[map_id as int].box_dims@,
                        l.tensor_maps@[map_id as int].elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = swz_byte(ld.smem_addr + ei * 2, sw);
                    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
                    &&& (inside(sh, pos) ==> {
                        let ga = cell_address(s, inp, ctx0, buf, pos);
                        &&& (forall|a: int|
                            phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(
                                mem[ga + (a - phys)],
                            ))
                        &&& post.smem_ideal.get(phys) == Some(
                            (
                                Storage::Bf16,
                                cell_ideal_value(s, inp, ctx0, mem, pre.global_ideal, buf, pos),
                            ),
                        )
                    })
                })
        }),
    ensures
        ({
            let pos = if is_a {
                lhs_global_pos(ctx0, rl, k_col, r, kk)
            } else {
                rhs_global_pos(ctx0, rl, k_col, r, kk)
            };
            let ga = cell_address(s, inp, ctx0, buf, pos);
            let phys = swz_byte(ld.smem_addr + (r * (rl.tile_k as int) + kk) * 2, sw);
            &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + (ld.total_bytes as int)
            &&& phys % 2 == 0
            &&& post.smem.get(phys) == Some(mem[ga])
            &&& post.smem.get(phys + 1) == Some(mem[ga + 1])
            &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
            )
        }),
{
    hide(input_valid);
    hide(ContractionSpec::valid);
    hide(RingLayout::valid);
    hide(cell_ideal_value);
    hide(smem_ideal_typed);
    hide(tma_global_pos);
    let is_3d = rl.batch_dim is Some;
    let m = l.tensor_maps@[map_id as int];
    assert(m.box_dims@ =~= if is_3d {
        seq![rl.tile_k, rows, 1u32]
    } else {
        seq![rl.tile_k, rows]
    } && m.elem_strides@ =~= if is_3d {
        seq![1u32, 1u32, 1u32]
    } else {
        seq![1u32, 1u32]
    } && !matches!(sw, SwizzleKind::Pad16B) && rows > 0 && rl.tile_k > 0) by {
        reveal(RingLayout::valid);
    }
    lemma_cs_input_buf_shape(s, l, cs, inp, rl, is_a, buf);
    lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, batch_c, row_c, k_c, r, kk);
    let ei = r * (rl.tile_k as int) + kk;
    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
    assert(pos =~= if is_a {
        lhs_global_pos(ctx0, rl, k_col, r, kk)
    } else {
        rhs_global_pos(ctx0, rl, k_col, r, kk)
    });
    assert(inside(buffer_shape(s, inp, buf as int), pos));
    let phys = swz_byte(ld.smem_addr + ei * 2, sw);
    lemma_swz_even_addr(sw, ld.smem_addr, ei);
    let ga = cell_address(s, inp, ctx0, buf, pos);
    assert(!pre.global_ideal.dom().contains(ga));
    assert(post.smem.get(phys) == Some(mem[ga]));
    assert(post.smem.get(phys + 1) == Some(mem[ga + 1]));
    assert(smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
        Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
    )) by {
        reveal(cell_ideal_value);
        reveal(smem_ideal_typed);
    }
}

/// Pure `tile_a_loaded` / `tile_b_loaded` proof from the unpacked `rem == 0` TMA writes
/// (isolated from `ring_active_tiles` and `cta_step_tma_service`, trigger-clean).
proof fn lemma_tma_service_rem0_tile(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    is_a: bool,
    map_id: u32,
    rows: u32,
    sw: SwizzleKind,
    buf: u32,
    ld: PendingTmaLoad,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        input_valid(s, inp),
        placement::general_admissible(l, place),
        k_col < num_iters,
        map_id == (if is_a {
            rl.a_map_id
        } else {
            rl.b_map_id
        }),
        rows == (if is_a {
            rl.tile_m
        } else {
            rl.tile_n
        }),
        sw == (if is_a {
            rl.swizzle_a
        } else {
            rl.swizzle_b
        }),
        buf == (if is_a {
            rl.lhs_buf
        } else {
            rl.rhs_buf
        }),
        (num_iters as int) * (rl.tile_k as int) <= cs.k_dim.eval(inp),
        0 <= rl.m_axis.eval(ctx0) && (rl.m_axis.eval(ctx0) + 1) * (rl.tile_m as int)
            <= cs.m_dim.eval(inp),
        0 <= rl.n_axis.eval(ctx0) && (rl.n_axis.eval(ctx0) + 1) * (rl.tile_n as int)
            <= cs.n_dim.eval(inp),
        match rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(ctx0) < bd.eval(inp),
        },
        ({
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let m = l.tensor_maps@[map_id as int];
            let sh = buffer_shape(s, inp, buf as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& ld.map_id == map_id
            &&& ld.mbar_addr == full_bar_addr(l, place, rl, s_cur)
            &&& ld.generation == lap
            &&& ld.smem_addr == (if is_a {
                slot_a_addr(l, place, rl, s_cur)
            } else {
                slot_b_addr(l, place, rl, s_cur)
            })
            &&& ld.total_bytes == (if is_a {
                rl.a_bytes as nat
            } else {
                rl.b_bytes as nat
            })
            &&& ld.coords == match rl.batch_dim {
                None => seq![
                    (k_col as int) * (rl.tile_k as int),
                    (if is_a {
                        rl.m_axis
                    } else {
                        rl.n_axis
                    }).eval(ctx0) * (rows as int),
                ],
                Some((ba, _)) => seq![
                    (k_col as int) * (rl.tile_k as int),
                    (if is_a {
                        rl.m_axis
                    } else {
                        rl.n_axis
                    }).eval(ctx0) * (rows as int),
                    ba.eval(ctx0),
                ],
            }
            &&& post.smem_last_write == Map::<int, (nat, nat)>::empty()
            &&& post.smem_unpublished_generic == Map::<int, nat>::empty()
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int)
                    ==> !post.smem_last_reads.dom().contains(a) && post.smem_tma_sync.get(a)
                    == Some((ld.mbar_addr, ld.generation)))
            &&& (forall|pos: Shape|
                inside(sh, pos) ==> !pre.global_ideal.dom().contains(
                    cell_address(s, inp, ctx0, buf, pos),
                ))
            &&& (forall|ei: int|
                0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(
                        l.tensor_maps@[map_id as int].box_dims@,
                        l.tensor_maps@[map_id as int].elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, sw);
                    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
                    &&& (inside(sh, pos) ==> {
                        let ga = cell_address(s, inp, ctx0, buf, pos);
                        &&& (forall|a: int|
                            phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(
                                mem[ga + (a - phys)],
                            ))
                        &&& post.smem_ideal.get(phys) == Some(
                            (
                                Storage::Bf16,
                                cell_ideal_value(s, inp, ctx0, mem, pre.global_ideal, buf, pos),
                            ),
                        )
                    })
                })
        }),
    ensures
        is_a ==> tile_a_loaded(s, l, inp, place, ctx0, mem, rl, k_col, post),
        !is_a ==> tile_b_loaded(s, l, inp, place, ctx0, mem, rl, k_col, post),
{
    hide(input_valid);
    hide(ContractionSpec::valid);
    hide(RingLayout::valid);
    hide(tma_swizzle_addr);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    assert(rl.stages >= 2 && rl.tile_k >= 16 && rows >= 8 && !matches!(sw, SwizzleKind::Pad16B)
        && ld.total_bytes == 2 * (rows as nat) * (rl.tile_k as nat)) by {
        reveal(RingLayout::valid);
    }
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let is_3d = rl.batch_dim is Some;
    let m = l.tensor_maps@[map_id as int];
    let batch_c = match rl.batch_dim {
        None => 0int,
        Some((ba, _)) => ba.eval(ctx0),
    };
    let axis_v = (if is_a {
        rl.m_axis
    } else {
        rl.n_axis
    }).eval(ctx0);
    let row_c = axis_v * (rows as int);
    let k_c = (k_col as int) * (rl.tile_k as int);
    assert(k_c >= 0 && k_c + (rl.tile_k as int) <= cs.k_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= k_col < num_iters,
            (num_iters as int) * (rl.tile_k as int) <= cs.k_dim.eval(inp),
            k_c == (k_col as int) * (rl.tile_k as int),
            rl.tile_k >= 16,
    ;
    assert(row_c >= 0 && row_c + (rows as int) == (axis_v + 1) * (rows as int)) by (nonlinear_arith)
        requires
            axis_v >= 0 && rows >= 8,
            row_c == axis_v * (rows as int),
    ;
    assert(ld.coords =~= if is_3d {
        seq![k_c, row_c, batch_c]
    } else {
        seq![k_c, row_c]
    });
    assert forall|ei: int| 0 <= ei < tma_box_elements(m.box_dims@, m.elem_strides@) implies {
        let pos = #[trigger] tma_global_pos(
            l.tensor_maps@[map_id as int].box_dims@,
            l.tensor_maps@[map_id as int].elem_strides@,
            ld.coords,
            ei,
        );
        let phys = swz_byte(ld.smem_addr + ei * 2, sw);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& (inside(buffer_shape(s, inp, buf as int), pos) ==> {
            let ga = cell_address(s, inp, ctx0, buf, pos);
            &&& (forall|a: int|
                phys <= a < phys + 2 ==> (#[trigger] post.smem.get(a)) == Some(
                    mem[ga + (a - phys)],
                ))
            &&& post.smem_ideal.get(phys) == Some(
                (Storage::Bf16, cell_ideal_value(s, inp, ctx0, mem, pre.global_ideal, buf, pos)),
            )
        })
    } by {
        lemma_swz_byte_def(ld.smem_addr + ei * 2, sw);
    }
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + (
        ld.total_bytes as int) implies #[trigger] post.smem.dom().contains(a) by {
        lemma_tma_rem0_one_dom(
            s,
            l,
            cs,
            inp,
            ctx0,
            mem,
            post,
            rl,
            is_a,
            map_id,
            rows,
            sw,
            buf,
            batch_c,
            row_c,
            k_c,
            ld,
            a,
        );
    }
    assert forall|r: int, kk: int| 0 <= r < rows as int && 0 <= kk < rl.tile_k as int implies {
        let pos = if is_a {
            lhs_global_pos(ctx0, rl, k_col, r, kk)
        } else {
            rhs_global_pos(ctx0, rl, k_col, r, kk)
        };
        let ga = cell_address(s, inp, ctx0, buf, pos);
        let phys = #[trigger] tma_swizzle_addr(
            ld.smem_addr + (r * (rl.tile_k as int) + kk) * 2,
            sw,
        );
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + (ld.total_bytes as int)
        &&& phys % 2 == 0
        &&& post.smem.get(phys) == Some(mem[ga])
        &&& post.smem.get(phys + 1) == Some(mem[ga + 1])
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
            Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
        )
    } by {
        lemma_tma_rem0_one_cell(
            s,
            l,
            cs,
            inp,
            ctx0,
            mem,
            pre,
            post,
            rl,
            k_col,
            is_a,
            map_id,
            rows,
            sw,
            buf,
            batch_c,
            row_c,
            k_c,
            ld,
            r,
            kk,
        );
        lemma_swz_byte_def(ld.smem_addr + (r * (rl.tile_k as int) + kk) * 2, sw);
    }
}

/// Prove `ring_active_tiles` on `rem == 0`.
proof fn lemma_tma_service_rem0_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        input_valid(s, inp),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        pre.threads[0].mem == mem,
        cta_state_shapes(pre, rl.num_threads as nat),
        cta_state_shapes(post, rl.num_threads as nat),
        k_col < num_iters,
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].remaining_bytes == chunk as nat,
        post.barriers.dom() =~= pre.barriers.dom(),
        forall|pos: Shape|
            inside(buffer_shape(s, inp, rl.lhs_buf as int), pos)
                ==> !pre.global_ideal.dom().contains(
                cell_address(s, inp, contexts[0], rl.lhs_buf, pos),
            ),
        forall|pos: Shape|
            inside(buffer_shape(s, inp, rl.rhs_buf as int), pos)
                ==> !pre.global_ideal.dom().contains(
                cell_address(s, inp, contexts[0], rl.rhs_buf, pos),
            ),
        (num_iters as int) * (rl.tile_k as int) <= cs.k_dim.eval(inp),
        0 <= rl.m_axis.eval(contexts[0]) && (rl.m_axis.eval(contexts[0]) + 1) * (rl.tile_m as int)
            <= cs.m_dim.eval(inp),
        0 <= rl.n_axis.eval(contexts[0]) && (rl.n_axis.eval(contexts[0]) + 1) * (rl.tile_n as int)
            <= cs.n_dim.eval(inp),
        match rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(contexts[0]) < bd.eval(inp),
        },
        pre.smem_last_write == Map::<int, (nat, nat)>::empty(),
        pre.smem_unpublished_generic == Map::<int, nat>::empty(),
        ring_active_tiles(s, l, inp, place, contexts[0], mem, rl, num_iters, k_col, ta, pre),
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        ({
            let is_a = pre.pending_loads[idx].smem_addr == slot_a_addr(
                l,
                place,
                rl,
                k_col % (rl.stages as nat),
            );
            let next_ta = if is_a {
                TmaActive { a_state: 2, ..ta }
            } else {
                TmaActive { b_state: 2, ..ta }
            };
            ring_active_tiles(
                s,
                l,
                inp,
                place,
                contexts[0],
                mem,
                rl,
                num_iters,
                k_col,
                next_ta,
                post,
            )
        }),
{
    lemma_tma_service_unpack(s, l, inp, contexts, pre, post, idx, chunk, reads);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let ld = pre.pending_loads[idx];
    let is_a = ld.smem_addr == slot_a_addr(l, place, rl, s_cur);
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    let next_ta = if is_a {
        TmaActive { a_state: 2, ..ta }
    } else {
        TmaActive { b_state: 2, ..ta }
    };
    reveal(ring_active_tiles);
    assert(post.smem_last_write =~= Map::<int, (nat, nat)>::empty());
    assert(post.smem_unpublished_generic =~= Map::<int, nat>::empty());
    let map_id = if is_a {
        rl.a_map_id
    } else {
        rl.b_map_id
    };
    let rows = if is_a {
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
    lemma_tma_service_rem0_tile(
        s,
        l,
        cs,
        inp,
        place,
        contexts[0],
        mem,
        pre,
        post,
        rl,
        num_iters,
        k_col,
        is_a,
        map_id,
        rows,
        sw,
        buf,
        ld,
    );
    if is_a && ta.b_state == 2 {
        assert(tile_b_loaded(s, l, inp, place, contexts[0], mem, rl, k_col, post)) by {
            let base_b = slot_b_addr(l, place, rl, s_cur);
            assert forall|a: int| base_b <= a < base_b + (rl.b_bytes as int) implies post.smem.get(
                a,
            ) == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                && !post.smem_last_reads.dom().contains(a) by {
                assert(!(ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int)));
            }
            assert forall|col: int, kk: int|
                0 <= col < rl.tile_n as int && 0 <= kk < rl.tile_k as int implies {
                let pos = rhs_global_pos(contexts[0], rl, k_col, col, kk);
                let ga = cell_address(s, inp, contexts[0], rl.rhs_buf, pos);
                let phys = #[trigger] tma_swizzle_addr(
                    base_b + (col * (rl.tile_k as int) + kk) * 2,
                    rl.swizzle_b,
                );
                &&& base_b <= phys && phys + 2 <= base_b + (rl.b_bytes as int)
                &&& phys % 2 == 0
                &&& post.smem.get(phys) == Some(mem[ga])
                &&& post.smem.get(phys + 1) == Some(mem[ga + 1])
                &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                    Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
                )
            } by {
                let phys = tma_swizzle_addr(
                    base_b + (col * (rl.tile_k as int) + kk) * 2,
                    rl.swizzle_b,
                );
                assert(base_b <= phys && phys + 2 <= base_b + (rl.b_bytes as int));
            }
        }
    }
    if !is_a && ta.a_state == 2 {
        assert(tile_a_loaded(s, l, inp, place, contexts[0], mem, rl, k_col, post)) by {
            let base_a = slot_a_addr(l, place, rl, s_cur);
            assert forall|a: int| base_a <= a < base_a + (rl.a_bytes as int) implies post.smem.get(
                a,
            ) == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                && !post.smem_last_reads.dom().contains(a) by {
                assert(!(ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int)));
            }
            assert forall|row: int, kk: int|
                0 <= row < rl.tile_m as int && 0 <= kk < rl.tile_k as int implies {
                let pos = lhs_global_pos(contexts[0], rl, k_col, row, kk);
                let ga = cell_address(s, inp, contexts[0], rl.lhs_buf, pos);
                let phys = #[trigger] tma_swizzle_addr(
                    base_a + (row * (rl.tile_k as int) + kk) * 2,
                    rl.swizzle_a,
                );
                &&& base_a <= phys && phys + 2 <= base_a + (rl.a_bytes as int)
                &&& phys % 2 == 0
                &&& post.smem.get(phys) == Some(mem[ga])
                &&& post.smem.get(phys + 1) == Some(mem[ga + 1])
                &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                    Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
                )
            } by {
                let phys = tma_swizzle_addr(
                    base_a + (row * (rl.tile_k as int) + kk) * 2,
                    rl.swizzle_a,
                );
                assert(base_a <= phys && phys + 2 <= base_a + (rl.a_bytes as int));
            }
        }
    }
    assert forall|a: int|
        slot_a_addr(l, place, rl, s_cur) <= a < slot_a_addr(l, place, rl, s_cur) + (
        rl.a_bytes as int) && next_ta.a_state == 0 implies smem_byte_writable(
        post.vclock[0],
        post.tma_acquired[0],
        post,
        a,
        true,
    ) by {
        assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
    }
    assert forall|a: int|
        slot_b_addr(l, place, rl, s_cur) <= a < slot_b_addr(l, place, rl, s_cur) + (
        rl.b_bytes as int) && next_ta.b_state == 0 implies smem_byte_writable(
        post.vclock[0],
        post.tma_acquired[0],
        post,
        a,
        true,
    ) by {
        assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
    }
}

/// Prove `ring_slot_tracking` after a `rem == 0` TMA service completion.
proof fn lemma_tma_service_rem0_tracking(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        k_col < num_iters,
        0 <= idx < pre.pending_loads.len(),
        pre.pending_loads[idx].remaining_bytes == chunk as nat,
        ({
            let s_cur = k_col % (rl.stages as nat);
            let lap = k_col / (rl.stages as nat);
            let ld = pre.pending_loads[idx];
            &&& ld.mbar_addr == full_bar_addr(l, place, rl, s_cur)
            &&& ld.generation == lap
            &&& ((ld.smem_addr == slot_a_addr(l, place, rl, s_cur) && ld.total_bytes
                == rl.a_bytes as nat) || (ld.smem_addr == slot_b_addr(l, place, rl, s_cur)
                && ld.total_bytes == rl.b_bytes as nat))
        }),
        ring_slot_tracking(l, place, rl, num_iters, k_col, ta, rem_arrive, col_end_vc, pre),
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        ({
            let is_a = pre.pending_loads[idx].smem_addr == slot_a_addr(
                l,
                place,
                rl,
                k_col % (rl.stages as nat),
            );
            let next_ta = if is_a {
                TmaActive { a_state: 2, ..ta }
            } else {
                TmaActive { b_state: 2, ..ta }
            };
            ring_slot_tracking(
                l,
                place,
                rl,
                num_iters,
                k_col,
                next_ta,
                rem_arrive,
                col_end_vc,
                post,
            )
        }),
{
    lemma_tma_service_unpack(s, l, inp, contexts, pre, post, idx, chunk, reads);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let n = rl.num_threads as nat;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let ld = pre.pending_loads[idx];
    let is_a = ld.smem_addr == slot_a_addr(l, place, rl, s_cur);
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    let next_ta = if is_a {
        TmaActive { a_state: 2, ..ta }
    } else {
        TmaActive { b_state: 2, ..ta }
    };
    reveal(ring_slot_tracking);
    assert forall|si: nat, a: int|
        #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
        #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
        si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
        rl.a_bytes as int) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
        rl.b_bytes as int)) implies {
        let done = slot_laps_done(k_col, stgs, si);
        let in_a = slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
        rl.a_bytes as int);
        let in_b = slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
        rl.b_bytes as int);
        let cur_loaded = si == s_cur && ((in_a && next_ta.a_state == 2) || (in_b && next_ta.b_state
            == 2));
        &&& (post.smem_tma_sync.dom().contains(a) ==> {
            let (mb, ep) = post.smem_tma_sync[a];
            mb == full_bar_addr(l, place, rl, si) && (ep < done || (cur_loaded && ep == done))
        })
        &&& (done == 0 && !cur_loaded ==> !post.smem_tma_sync.dom().contains(a)
            && !post.smem_last_reads.dom().contains(a))
        &&& (cur_loaded ==> !post.smem_last_reads.dom().contains(a))
        &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if k_col > 0 && si == ((
            k_col - 1) as nat) % stgs && rem_arrive > 0 {
                post.smem_last_reads[a][r] <= col_end_vc[r as int]
            } else {
                done > 0 && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                    empty_bar_addr(l, place, rl, si),
                    (done - 1) as nat,
                )][r as int]
            })
    } by {
        lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, si);
        let _ = pre.smem_tma_sync.dom().contains(a);
        let _ = pre.smem_last_reads.dom().contains(a);
    }
}

proof fn lemma_tma_service_unpack_lite(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        0 <= idx < pre.pending_loads.len(),
        ({
            let ld = pre.pending_loads[idx];
            let rem = (ld.remaining_bytes - chunk as nat) as nat;
            &&& 0 < chunk <= ld.remaining_bytes
            &&& pre.barriers.dom().contains(ld.mbar_addr)
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
            &&& ({
                let next_b = phase::change(
                    pre.barriers[ld.mbar_addr],
                    phase::Change::Complete(chunk),
                )->Some_0;
                if rem > 0 {
                    &&& reads.len() == 0
                    &&& post == (CtaState {
                        barriers: pre.barriers.insert(ld.mbar_addr, next_b),
                        pending_loads: pre.pending_loads.update(
                            idx,
                            PendingTmaLoad { remaining_bytes: rem, ..ld },
                        ),
                        ..pre
                    })
                } else {
                    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
                    &&& post == (CtaState {
                        events: pre.events.update(
                            ld.issuer as int,
                            pre.events[ld.issuer as int] + reads,
                        ),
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
                        pending_loads: pre.pending_loads.remove(idx),
                        ..pre
                    })
                }
            })
        }),
{
    reveal(cta_step_tma_service);
}

/// Arbitrary TMA byte-credit service chunk preserves `ring_post_barsync_inv`, establishes
/// `tile_a_loaded` / `tile_b_loaded` upon completion (`rem == 0`), and emits only
/// permitted input reads on `lhs_buf` or `rhs_buf`.
pub proof fn lemma_tma_service_preserve(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    post: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
) -> (next_ta: TmaActive)
    requires
        rl.valid(s, l, cs),
        cs.valid(s),
        binding(s, l, inp, contexts[0], mem),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        pre.threads[0].mem == mem,
        forall|pos: Shape|
            inside(buffer_shape(s, inp, rl.lhs_buf as int), pos)
                ==> !pre.global_ideal.dom().contains(
                cell_address(s, inp, contexts[0], rl.lhs_buf, pos),
            ),
        forall|pos: Shape|
            inside(buffer_shape(s, inp, rl.rhs_buf as int), pos)
                ==> !pre.global_ideal.dom().contains(
                cell_address(s, inp, contexts[0], rl.rhs_buf, pos),
            ),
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
        cta_step_tma_service(s, l, inp, contexts, pre, post, idx, chunk, reads),
    ensures
        k_col < num_iters,
        next_ta == (if post.pending_loads.len() == pre.pending_loads.len() {
            ta
        } else if pre.pending_loads[idx].smem_addr == slot_a_addr(
            l,
            place,
            rl,
            k_col % (rl.stages as nat),
        ) {
            TmaActive { a_state: 2, ..ta }
        } else {
            TmaActive { b_state: 2, ..ta }
        }),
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
            next_ta,
            rem_arrive,
            col_end_vc,
            post,
        ),
        post.threads == pre.threads && post.ideal_regs == pre.ideal_regs && post.global_ideal
            == pre.global_ideal && post.packed_regs == pre.packed_regs && post.consumer_cursor
            == pre.consumer_cursor && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired && post.bar_epoch == pre.bar_epoch && post.pending_wgmmas
            == pre.pending_wgmmas && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
            && post.wgmma_unfenced_r == pre.wgmma_unfenced_r && post.wgmma_ordinal
            == pre.wgmma_ordinal && post.next_wgmma_group == pre.next_wgmma_group
            && post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        post.events[0] == pre.events[0] + reads,
        forall|u: int| 1 <= u < contexts.len() ==> post.events[u] == pre.events[u],
        forall|ri: int|
            0 <= ri < reads.len() ==> valid_tma_read_event(
                s,
                cs,
                inp,
                contexts[0],
                #[trigger] reads[ri],
            ),
{
    lemma_tma_service_unpack_lite(s, l, inp, contexts, pre, post, idx, chunk, reads);
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    let n = rl.num_threads as nat;
    assert(pre.pending_loads.len() > 0 && k_col < num_iters) by {
        reveal(ring_active_tiles);
    }
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let ld = pre.pending_loads[idx];
    let is_a = ld.smem_addr == slot_a_addr(l, place, rl, s_cur);
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    let mf = full_bar_addr(l, place, rl, s_cur);
    assert(ld.issuer == 0 && ld.mbar_addr == mf && ld.generation == lap && 0 < ld.remaining_bytes
        <= ld.total_bytes && (if is_a {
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
    let rem = (ld.remaining_bytes - chunk as nat) as nat;
    let next_ta = if rem > 0 {
        ta
    } else if is_a {
        TmaActive { a_state: 2, ..ta }
    } else {
        TmaActive { b_state: 2, ..ta }
    };
    assert(post.barriers.dom() =~= pre.barriers.dom()) by {
        reveal(ring_bar_vis);
    }
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    assert(ring_full_bars(l, place, rl, num_iters, k_col, next_ta, post)) by {
        reveal(ring_full_bars);
        reveal(ring_active_tiles);
        assert forall|si: nat|
            si < stgs && si != s_cur implies post.barriers[#[trigger] full_bar_addr(
            l,
            place,
            rl,
            si,
        )] == pre.barriers[full_bar_addr(l, place, rl, si)] by {
            lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, s_cur, si);
        }
    }
    assert forall|si: nat| si < stgs implies post.barriers[#[trigger] empty_bar_addr(
        l,
        place,
        rl,
        si,
    )] == pre.barriers[empty_bar_addr(l, place, rl, si)] by {
        lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, s_cur, si);
    }
    lemma_ring_empty_bars_frame(l, place, rl, num_iters, k_col, ta, rem_arrive, pre, post);
    assert(ring_empty_bars(l, place, rl, num_iters, k_col, next_ta, rem_arrive, post)) by {
        reveal(ring_empty_bars);
    }
    if rem > 0 {
        assert(ring_active_tiles(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            k_col,
            next_ta,
            post,
        )) by {
            reveal(ring_active_tiles);
            lemma_tile_loaded_frame(s, l, inp, place, contexts[0], mem, rl, k_col, pre, post);
            assert forall|a: int|
                slot_a_addr(l, place, rl, s_cur) <= a < slot_a_addr(l, place, rl, s_cur) + (
                rl.a_bytes as int) && ta.a_state == 0 implies smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
            }
            assert forall|a: int|
                slot_b_addr(l, place, rl, s_cur) <= a < slot_b_addr(l, place, rl, s_cur) + (
                rl.b_bytes as int) && ta.b_state == 0 implies smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
            }
        }
        lemma_ring_slot_tracking_frame(
            l,
            place,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
            post,
        );
        assert(post.events[0] =~= pre.events[0] + reads);
        assert(reads.len() == 0);
    } else {
        assert(post.smem_last_write =~= Map::<int, (nat, nat)>::empty());
        assert(post.smem_unpublished_generic =~= Map::<int, nat>::empty());
        assert(input_valid(s, inp)) by {
            reveal(binding);
        }
        lemma_tma_service_rem0_inv(
            s,
            l,
            cs,
            inp,
            place,
            contexts,
            mem,
            pre,
            post,
            rl,
            num_iters,
            k_col,
            ta,
            idx,
            chunk,
            reads,
        );
        lemma_tma_service_reads_valid(
            s,
            l,
            cs,
            inp,
            contexts,
            mem,
            pre,
            post,
            rl,
            idx,
            chunk,
            reads,
            if is_a {
                rl.lhs_buf
            } else {
                rl.rhs_buf
            },
        );
        lemma_tma_service_rem0_tracking(
            s,
            l,
            cs,
            inp,
            place,
            contexts,
            pre,
            post,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            idx,
            chunk,
            reads,
        );
    }
    next_ta
}

} // verus!
