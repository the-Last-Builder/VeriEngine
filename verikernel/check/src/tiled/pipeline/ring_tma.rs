//! Producer thread-0 `TmaLoadG2S` and `MbarrierArriveExpectTx` transition lemmas
//! preserving `ring_post_barsync_inv`.
use super::ring_state::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_tma_load_issue_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    map_id: u32,
    desc_rd: Reg64,
    dst_smem: Reg32,
    coords: Seq<Reg32>,
    mbar: MbarTarget,
    smem_addr: int,
    bytes: nat,
    mb: int,
    cvals: Seq<int>,
    post: CtaState,
)
    requires
        contexts.len() > 0,
        cta_state_shapes(pre, contexts.len()),
        pre.threads[0].pc < lines.len(),
        match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S {
                    map_id: m2,
                    desc_rd: d2,
                    dst_smem: ds2,
                    coords: cs2,
                    mbar: mb2,
                },
            } => m2 == map_id && d2 == desc_rd && ds2 == dst_smem && cs2@ == coords && mb2 == mbar,
            _ => false,
        },
        map_id < l.tensor_maps@.len(),
        pre.pending_stores.len() == 0 && pre.pending_wgmmas.len() == 0,
        ({
            let th = pre.threads[0];
            let m = l.tensor_maps@[map_id as int];
            let d = buffer_dtype_at(s, m.buf_id as int);
            let sh = buffer_shape(s, inp, m.buf_id as int);
            &&& spec_current_rd(th, desc_rd) is Ok
            &&& tma_param_holds_map(l, contexts[0], map_id, spec_current_rd(th, desc_rd)->Ok_0)
            &&& spec_current_r(th, dst_smem) == Ok(smem_addr)
            &&& resolve_mbar_target(l, place, th, mbar) == Some(mb)
            &&& readable_buffer(s, m.buf_id as int)
            &&& tma_box_bytes(d, m.box_dims@, m.elem_strides@) == bytes
            &&& (forall|k: int|
                0 <= k < coords.len() ==> spec_current_r(th, #[trigger] coords[k]) is Ok)
            &&& cvals == Seq::new(
                coords.len(),
                |k: int| tma_signed_coord(spec_current_r(th, coords[k])->Ok_0),
            )
            &&& tma_box_in_bounds(sh, cvals, m.box_dims@, m.elem_strides@)
            &&& smem_span_bound(l, place, smem_addr, bytes)
            &&& smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
            &&& (forall|a: int|
                smem_addr <= a < smem_addr + bytes ==> #[trigger] smem_byte_writable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
            &&& barrier_visible_to(pre, 0, mb)
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
                pending_loads: pre.pending_loads.push(
                    PendingTmaLoad {
                        issuer: 0,
                        issue_pc: th.pc,
                        map_id,
                        smem_addr,
                        total_bytes: bytes,
                        remaining_bytes: bytes,
                        mbar_addr: mb,
                        generation: pre.barriers[mb].generation,
                        coords: cvals,
                    },
                ),
                wgmma_unfenced_r: mark_unfenced_r(
                    pre.wgmma_unfenced_r,
                    0,
                    lines[th.pc as int]->Inst_inst,
                ),
                ..pre
            })
        }),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, 0) ==> p2 == post,
{
    reveal(cta_step_single_thread);
}

proof fn lemma_mbar_expect_tx_cta(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    target: MbarTarget,
    tx_bytes: u32,
    mf: int,
    next_b: phase::Phase,
    post: CtaState,
)
    requires
        contexts.len() > 0,
        cta_state_shapes(pre, contexts.len()),
        pre.threads[0].pc < lines.len(),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
        }),
        tx_bytes <= 1048575,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            0,
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
        ),
        resolve_mbar_target(l, place, pre.threads[0], target) == Some(mf),
        barrier_visible_to(pre, 0, mf),
        phase::change(pre.barriers[mf], phase::Change::Arrive(tx_bytes)) == Some(next_b),
        ({
            let n = contexts.len();
            let key = (mf, pre.barriers[mf].generation);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            let th = pre.threads[0];
            let inst = KernelInst::MbarrierArriveExpectTx { target, tx_bytes };
            post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
                barriers: pre.barriers.insert(mf, next_b),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[0]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[0]),
                ),
                vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
                ..pre
            })
        }),
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, 0) ==> p2 == post,
{
    reveal(cta_step_single_thread);
}

proof fn lemma_tma_load_issue_inv(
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
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    is_a: bool,
    issue_pc: nat,
    cvals: Seq<int>,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        k_col < num_iters,
        ta.waited_empty,
        if is_a {
            ta.a_state == 0
        } else {
            ta.b_state == 0
        },
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
        ),
        cta_state_shapes(post, rl.num_threads as nat),
        ({
            let stgs = rl.stages as nat;
            let s_cur = k_col % stgs;
            let lap = k_col / stgs;
            let smem_addr = if is_a {
                slot_a_addr(l, place, rl, s_cur)
            } else {
                slot_b_addr(l, place, rl, s_cur)
            };
            let bytes: nat = if is_a {
                rl.a_bytes as nat
            } else {
                rl.b_bytes as nat
            };
            let mb = full_bar_addr(l, place, rl, s_cur);
            let map_id = if is_a {
                rl.a_map_id
            } else {
                rl.b_map_id
            };
            &&& cvals == match rl.batch_dim {
                None => seq![
                    (k_col as int) * (rl.tile_k as int),
                    (if is_a {
                        rl.m_axis
                    } else {
                        rl.n_axis
                    }).eval(ctx0) * ((if is_a {
                        rl.tile_m
                    } else {
                        rl.tile_n
                    }) as int),
                ],
                Some((ba, _)) => seq![
                    (k_col as int) * (rl.tile_k as int),
                    (if is_a {
                        rl.m_axis
                    } else {
                        rl.n_axis
                    }).eval(ctx0) * ((if is_a {
                        rl.tile_m
                    } else {
                        rl.tile_n
                    }) as int),
                    ba.eval(ctx0),
                ],
            }
            &&& post.pending_loads == pre.pending_loads.push(
                PendingTmaLoad {
                    issuer: 0,
                    issue_pc,
                    map_id,
                    smem_addr,
                    total_bytes: bytes,
                    remaining_bytes: bytes,
                    mbar_addr: mb,
                    generation: lap,
                    coords: cvals,
                },
            )
            &&& post.pending_stores == pre.pending_stores
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write
            &&& post.smem_last_reads == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.barriers == pre.barriers
            &&& post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
            &&& post.barrier_phase_tma == pre.barrier_phase_tma
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
        }),
    ensures
        ({
            let next_ta = if is_a {
                TmaActive { a_state: 1, ..ta }
            } else {
                TmaActive { b_state: 1, ..ta }
            };
            ring_post_barsync_inv(
                s,
                l,
                inp,
                place,
                ctx0,
                mem,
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
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    let next_ta = if is_a {
        TmaActive { a_state: 1, ..ta }
    } else {
        TmaActive { b_state: 1, ..ta }
    };
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
            == rl.num_threads as nat) by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    assert(ring_full_bars(l, place, rl, num_iters, k_col, next_ta, post)) by {
        reveal(ring_full_bars);
        reveal(ring_active_tiles);
    }
    assert(ring_empty_bars(l, place, rl, num_iters, k_col, next_ta, rem_arrive, post)) by {
        reveal(ring_empty_bars);
    }
    assert(ring_active_tiles(s, l, inp, place, ctx0, mem, rl, num_iters, k_col, next_ta, post)) by {
        reveal(ring_active_tiles);
        lemma_tile_loaded_frame(s, l, inp, place, ctx0, mem, rl, k_col, pre, post);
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
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        k_col,
        next_ta,
        rem_arrive,
        col_end_vc,
        post,
    )) by {
        reveal(ring_slot_tracking);
    }
}

/// Producer thread 0 issues `TmaLoadG2S` for either Tile A (`is_a == true`) or Tile B (`is_a == false`).
pub proof fn lemma_tma_load_issue_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    is_a: bool,
    map_id: u32,
    desc_rd: Reg64,
    dst_smem: Reg32,
    coords: Seq<Reg32>,
    mbar: MbarTarget,
) -> (post: CtaState)
    requires
        rl.valid(s, l, cs),
        input_valid(s, inp),
        parameters_valid(s, l),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        k_col < num_iters,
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
        ta.waited_empty,
        if is_a {
            ta.a_state == 0
        } else {
            ta.b_state == 0
        },
        pre.pending_wgmmas.len() == 0,
        pre.threads[0].pc < lines.len(),
        match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S {
                    map_id: m2,
                    desc_rd: d2,
                    dst_smem: ds2,
                    coords: cs2,
                    mbar: mb2,
                },
            } => m2 == map_id && d2 == desc_rd && ds2 == dst_smem && cs2@ == coords && mb2 == mbar,
            _ => false,
        },
        map_id == (if is_a {
            rl.a_map_id
        } else {
            rl.b_map_id
        }),
        contexts[0].params_u64.dom().contains(
            if is_a {
                rl.a_param_id
            } else {
                rl.b_param_id
            },
        ),
        spec_current_rd(pre.threads[0], desc_rd) == Ok(
            contexts[0].params_u64[if is_a {
                rl.a_param_id
            } else {
                rl.b_param_id
            }] as int,
        ),
        spec_current_r(pre.threads[0], dst_smem) == Ok(
            if is_a {
                slot_a_addr(l, place, rl, k_col % (rl.stages as nat))
            } else {
                slot_b_addr(l, place, rl, k_col % (rl.stages as nat))
            },
        ),
        resolve_mbar_target(l, place, pre.threads[0], mbar) == Some(
            full_bar_addr(l, place, rl, k_col % (rl.stages as nat)),
        ),
        coords.len() == (if rl.batch_dim is Some {
            3nat
        } else {
            2nat
        }),
        spec_current_r(pre.threads[0], coords[0]) == Ok((k_col as int) * (rl.tile_k as int)),
        spec_current_r(pre.threads[0], coords[1]) == Ok(
            if is_a {
                rl.m_axis.eval(contexts[0]) * (rl.tile_m as int)
            } else {
                rl.n_axis.eval(contexts[0]) * (rl.tile_n as int)
            },
        ),
        match rl.batch_dim {
            None => true,
            Some((ba, _)) => spec_current_r(pre.threads[0], coords[2]) == Ok(ba.eval(contexts[0])),
        },
        (k_col as int) * (rl.tile_k as int) < 2147483648,
        rl.m_axis.eval(contexts[0]) * (rl.tile_m as int) < 2147483648,
        rl.n_axis.eval(contexts[0]) * (rl.tile_n as int) < 2147483648,
        match rl.batch_dim {
            None => true,
            Some((ba, _)) => ba.eval(contexts[0]) < 2147483648,
        },
    ensures
        ({
            let next_ta = if is_a {
                TmaActive { a_state: 1, ..ta }
            } else {
                TmaActive { b_state: 1, ..ta }
            };
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0)
            &&& post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)
            &&& (forall|u: int| 1 <= u < contexts.len() ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs && post.global_ideal
                == pre.global_ideal && post.consumer_cursor == pre.consumer_cursor && post.vclock
                == pre.vclock && post.tma_acquired == pre.tma_acquired
            &&& ring_post_barsync_inv(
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
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, 0) ==> p2
                    == post)
        }),
{
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    lemma_slot_spans_disjoint(s, l, cs, place, rl, s_cur, s_cur);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let th = pre.threads[0];
    let ctx0 = contexts[0];
    let smem_addr = if is_a {
        slot_a_addr(l, place, rl, s_cur)
    } else {
        slot_b_addr(l, place, rl, s_cur)
    };
    let bytes: nat = if is_a {
        rl.a_bytes as nat
    } else {
        rl.b_bytes as nat
    };
    let mb = full_bar_addr(l, place, rl, s_cur);
    let m = l.tensor_maps@[map_id as int];
    let rows = if is_a {
        rl.tile_m
    } else {
        rl.tile_n
    };
    let is_3d = rl.batch_dim is Some;
    lemma_tma_box_2d_3d(is_3d, rows, rl.tile_k, 0, 0, 0, 0, 0);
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
    assert(tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@) == bytes);
    let cvals = Seq::new(
        coords.len(),
        |k: int| tma_signed_coord(spec_current_r(th, coords[k])->Ok_0),
    );
    assert(cvals =~= match rl.batch_dim {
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
    });
    assert((k_col as int) * (rl.tile_k as int) + (rl.tile_k as int) <= (num_iters as int) * (
    rl.tile_k as int)) by (nonlinear_arith)
        requires
            0 <= k_col < num_iters,
            rl.tile_k >= 16,
    ;
    assert(((if is_a {
        rl.m_axis
    } else {
        rl.n_axis
    }).eval(ctx0) + 1) * (rows as int) == (if is_a {
        rl.m_axis
    } else {
        rl.n_axis
    }).eval(ctx0) * (rows as int) + (rows as int)) by (nonlinear_arith);
    assert(tma_box_in_bounds(
        buffer_shape(s, inp, m.buf_id as int),
        cvals,
        m.box_dims@,
        m.elem_strides@,
    ));
    let pid = if is_a {
        rl.a_param_id
    } else {
        rl.b_param_id
    };
    assert(l.params@[pid as int].kind == (CoreParamKind::TensorMap { map_id }));
    assert(tma_param_holds_map(l, ctx0, map_id, spec_current_rd(th, desc_rd)->Ok_0));
    let _ = placement::general_binding(l, place, rl.arena_region);
    assert(smem_span_bound(l, place, smem_addr, bytes));
    assert(slot_a_addr(l, place, rl, s_cur) < slot_b_addr(l, place, rl, s_cur));
    assert(pre.barriers.dom().contains(mb) && barrier_visible_to(pre, 0, mb)) by {
        reveal(ring_bar_vis);
    }
    assert(pre.barriers[mb].generation == lap) by {
        reveal(ring_full_bars);
        reveal(ring_active_tiles);
    }
    assert(smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes) && forall|a: int|
        smem_addr <= a < smem_addr + bytes ==> #[trigger] smem_byte_writable(
            pre.vclock[0],
            pre.tma_acquired[0],
            pre,
            a,
            true,
        )) by {
        reveal(ring_active_tiles);
    }
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        pending_loads: pre.pending_loads.push(
            PendingTmaLoad {
                issuer: 0,
                issue_pc: th.pc,
                map_id,
                smem_addr,
                total_bytes: bytes,
                remaining_bytes: bytes,
                mbar_addr: mb,
                generation: pre.barriers[mb].generation,
                coords: cvals,
            },
        ),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    lemma_tma_load_issue_cta(
        s,
        l,
        inp,
        place,
        lines,
        contexts,
        pre,
        map_id,
        desc_rd,
        dst_smem,
        coords,
        mbar,
        smem_addr,
        bytes,
        mb,
        cvals,
        post,
    );
    lemma_tma_load_issue_inv(
        s,
        l,
        cs,
        inp,
        place,
        ctx0,
        mem,
        pre,
        post,
        rl,
        num_iters,
        k_col,
        ta,
        rem_arrive,
        col_end_vc,
        is_a,
        th.pc,
        cvals,
    );
    post
}

/// Producer thread 0 executes `MbarrierArriveExpectTx(full[s_cur], rl.a_bytes + rl.b_bytes)`.
pub proof fn lemma_mbar_expect_tx_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    target: MbarTarget,
    tx_bytes: u32,
) -> (post: CtaState)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        contexts.len() == rl.num_threads as nat,
        pre.threads.len() == rl.num_threads as nat,
        k_col < num_iters,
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
        ta.waited_empty && !ta.expect_done,
        pre.threads[0].pc < lines.len(),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
        }),
        tx_bytes as int == (rl.a_bytes as int) + (rl.b_bytes as int),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            0,
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes },
        ),
        resolve_mbar_target(l, place, pre.threads[0], target) == Some(
            full_bar_addr(l, place, rl, k_col % (rl.stages as nat)),
        ),
    ensures
        ({
            let next_ta = TmaActive { expect_done: true, ..ta };
            &&& cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0)
            &&& post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)
            &&& (forall|u: int| 1 <= u < contexts.len() ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs && post.global_ideal
                == pre.global_ideal && post.consumer_cursor == pre.consumer_cursor
            &&& (forall|u: int| 0 <= u < contexts.len() ==> post.vclock[0][u] >= pre.vclock[0][u])
            &&& post.tma_acquired == pre.tma_acquired
            &&& ring_post_barsync_inv(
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
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, contexts, pre, p2, 0) ==> p2
                    == post)
        }),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    lemma_ring_bytes_bound(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    let n = contexts.len();
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    let mf = full_bar_addr(l, place, rl, s_cur);
    let rem_a: nat = if ta.a_state == 0 {
        rl.a_bytes as nat
    } else if ta.a_state == 2 {
        0nat
    } else if pre.pending_loads.len() >= 1 && pre.pending_loads[0].smem_addr == slot_a_addr(
        l,
        place,
        rl,
        s_cur,
    ) {
        pre.pending_loads[0].remaining_bytes
    } else {
        pre.pending_loads[1].remaining_bytes
    };
    let rem_b: nat = if ta.b_state == 0 {
        rl.b_bytes as nat
    } else if ta.b_state == 2 {
        0nat
    } else if pre.pending_loads.len() >= 1 && pre.pending_loads[0].smem_addr == slot_b_addr(
        l,
        place,
        rl,
        s_cur,
    ) {
        pre.pending_loads[0].remaining_bytes
    } else {
        pre.pending_loads[1].remaining_bytes
    };
    assert(pre.barriers.dom().contains(mf) && barrier_visible_to(pre, 0, mf) && (
    pre.barrier_phase_vclock.dom().contains((mf, lap)) ==> pre.barrier_phase_vclock[(mf, lap)].len()
        == n)) by {
        reveal(ring_bar_vis);
    }
    assert(rem_a <= rl.a_bytes as nat && rem_b <= rl.b_bytes as nat && (ta.a_state != 2 ==> rem_a
        > 0) && (ta.b_state != 2 ==> rem_b > 0)) by {
        reveal(ring_active_tiles);
    }
    assert(pre.barriers[mf].address == mf && pre.barriers[mf].expected == 1
        && pre.barriers[mf].generation == lap && pre.barriers[mf].observed
        && pre.barriers[mf].pending == 1 && pre.barriers[mf].debt == -(((rl.a_bytes as int) - (
    rem_a as int)) + ((rl.b_bytes as int) - (rem_b as int)))) by {
        reveal(ring_full_bars);
    }
    let b = pre.barriers[mf];
    assert(phase::valid(b) && phase::in_range(tx_bytes as int) && phase::in_range(
        b.debt + tx_bytes as int,
    ) && b.debt + tx_bytes as int == (rem_a as int) + (rem_b as int));
    let next_b = phase::change(b, phase::Change::Arrive(tx_bytes))->Some_0;
    assert(phase::change(b, phase::Change::Arrive(tx_bytes)) == Some(next_b));
    let key = (mf, b.generation);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        Seq::new(n, |_: int| 0nat)
    };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let th = pre.threads[0];
    let inst = KernelInst::MbarrierArriveExpectTx { target, tx_bytes };
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(mf, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[0]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[0]),
        ),
        vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    lemma_mbar_expect_tx_cta(
        s,
        l,
        inp,
        place,
        lines,
        contexts,
        pre,
        target,
        tx_bytes,
        mf,
        next_b,
        post,
    );
    let next_ta = TmaActive { expect_done: true, ..ta };
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    assert(ring_full_bars(l, place, rl, num_iters, k_col, next_ta, post)) by {
        reveal(ring_full_bars);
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
    assert forall|si: nat, g: nat|
        #![trigger post.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g))]
        #![trigger post.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g))]
        si < stgs implies post.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g))
        == pre.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g))
        && post.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g))
        == pre.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g)) by {
        lemma_ring_bar_addrs_distinct(s, l, cs, place, rl, s_cur, si);
    }
    lemma_ring_empty_bars_frame(l, place, rl, num_iters, k_col, ta, rem_arrive, pre, post);
    assert(ring_empty_bars(l, place, rl, num_iters, k_col, next_ta, rem_arrive, post)) by {
        reveal(ring_empty_bars);
    }
    lemma_ring_active_tiles_mono(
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
        pre,
        post,
    );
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
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        k_col,
        next_ta,
        rem_arrive,
        col_end_vc,
        post,
    )) by {
        reveal(ring_slot_tracking);
    }
    post
}

} // verus!
