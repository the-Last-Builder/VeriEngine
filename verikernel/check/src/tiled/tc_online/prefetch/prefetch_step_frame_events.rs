//! Thread bindings and event ownership across steps that preserve events or append TMA reads.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Project `plan.env.valid_at(...)` for thread `t` from `pf_step_env_ok` + `geo_valid`.
pub proof fn lemma_pf_env_valid_at(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    t: int,
)
    requires
        pf_step_env_ok(se),
        plan.geo_valid(&se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        0 <= t < se.contexts.len(),
        t < g.th_iter.len() && g.th_iter[t] <= pf_num_iters(se.rc.lay),
    ensures
        plan.env.valid_at(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.contexts[t],
            pf_eval_ctx(se.rc, g, t),
        ),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(Storage::decode);
    hide(Cut::point);
    let rc = se.rc;
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(PrefetchPlan::geo_valid);
    reveal(PrefetchLayout::valid);
    assert(placement::general_admissible(&rc.l, rc.place));
    let ctx = se.contexts[t];
    assert(ctx.coords.tid_x == t as nat && ctx.coords.lane_id == (t % 32) as nat);
    assert(ctx.coords.cta_y < rc.lay.m_val / rc.lay.tile_m);
    assert(ctx.coords.cta_x < rc.lay.n_val / rc.lay.tile_n);
    lemma_fundamental_div_mod(rc.lay.k_val as int, 64);
    assert(g.th_iter[t] * 64 <= rc.lay.k_val as nat);
    assert((ctx.coords.cta_y as int) * (rc.lay.tile_m as int) + (rc.lay.tile_m as int)
        <= rc.lay.m_val as int) by (nonlinear_arith)
        requires
            0 <= ctx.coords.cta_y < rc.lay.m_val / rc.lay.tile_m,
            rc.lay.tile_m > 0,
            rc.lay.m_val % rc.lay.tile_m == 0,
    ;
    assert((ctx.coords.cta_x as int) * (rc.lay.tile_n as int) + (rc.lay.tile_n as int)
        <= rc.lay.n_val as int) by (nonlinear_arith)
        requires
            0 <= ctx.coords.cta_x < rc.lay.n_val / rc.lay.tile_n,
            rc.lay.tile_n > 0,
            rc.lay.n_val % rc.lay.tile_n == 0,
    ;
    reveal(binding);
    reveal(parameters_valid);
    assert forall|pid: int|
        0 <= pid < rc.l.params@.len() && (
        #[trigger] rc.l.params@[pid]).kind is TensorMap implies ctx.params_u64.dom().contains(
        pid as u32,
    ) by {
        assert(rc.ctx0.params_u64.dom().contains(pid as u32));
    }
    if rc.lay.num_threads == 32 {
        let ob = rc.lay.out_buf;
        assert(ob < rc.s.domain.buffers@.len());
        assert(rc.l.params@[ob as int].kind == (CoreParamKind::Ptr { buf_id: ob }));
        assert(rc.ctx0.params_u64.dom().contains(ob));
        assert(ctx.params_u64.dom().contains(ob));
        assert(buffer_interval(&rc.s, &rc.l, &rc.inp, rc.ctx0, ob));
        assert(buffer_dtype_at(&rc.s, ob as int) == Storage::Bf16);
        assert(buffer_shape(&rc.s, &rc.inp, ob as int) == seq![
            rc.lay.m_val as int,
            rc.lay.n_val as int,
        ]);
        assert(element::width(Storage::Bf16) == 2);
        assert(size(seq![rc.lay.m_val as int, rc.lay.n_val as int]) == (rc.lay.m_val as nat) * (
        rc.lay.n_val as nat)) by {
            reveal_with_fuel(size, 4);
        }
        assert(buffer_end(&rc.s, &rc.inp, rc.ctx0, ob) <= 18446744073709551616int);
        assert(2 * ((rc.lay.m_val as int) * (rc.lay.n_val as int)) == 2 * (rc.lay.m_val as int) * (
        rc.lay.n_val as int)) by (nonlinear_arith);
        assert(element::address(
            Storage::Bf16,
            rc.ctx0.params_u64[ob] as int,
            (rc.lay.m_val as int) * (rc.lay.n_val as int),
        ) == (ctx.params_u64[ob] as int) + 2 * (rc.lay.m_val as int) * (rc.lay.n_val as int));
        assert((ctx.params_u64[ob] as int) + 2 * (rc.lay.m_val as int) * (rc.lay.n_val as int)
            <= 18446744073709551616int);
    }
}

/// Frame `pf_events_inv` when `events`, `global_ideal`, `threads[t].mem`, and store ghosts are unchanged.
pub proof fn lemma_pf_events_frame(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_events_inv(se, plan, gp.g, sp.pre),
        sp.post.events == sp.pre.events,
        sp.post.global_ideal == sp.pre.global_ideal,
        gp.g2.epi_store_retired == gp.g.epi_store_retired,
        gp.g2.epi_store_ev_base == gp.g.epi_store_ev_base,
        gp.g2.scalar_stored == gp.g.scalar_stored,
        gp.g2.scalar_ev_idx == gp.g.scalar_ev_idx,
        forall|t: int|
            0 <= t < se.rc.lay.num_threads ==> (#[trigger] sp.post.threads[t]).mem
                == sp.pre.threads[t].mem,
        sp.post.pending_loads.len() > 0 ==> (forall|blk: int|
            0 <= blk < se.rc.lay.n_blks ==> !gp.g2.epi_store_retired[blk]) && (forall|t: int|
            0 <= t < se.rc.lay.num_threads ==> gp.g2.scalar_stored[t] == 0),
    ensures
        pf_events_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_events_inv);
}

/// Raw unpack of `cta_step_tma_service` events & frame fields (NEVER expands `event_at`/`tma_global_pos`).
proof fn lemma_pf_tma_service_raw_reads(
    se: PfStepEnv,
    sp: PfStepPair,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_state_shapes(sp.pre, se.contexts.len()),
        se.contexts.len() > 0 && se.contexts[0] == se.rc.ctx0,
        0 <= idx < sp.pre.pending_loads.len(),
        sp.pre.pending_loads[idx].issuer == 0,
        (sp.pre.pending_loads[idx].map_id as int) < se.rc.l.tensor_maps@.len(),
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            idx,
            chunk,
            reads,
        ),
    ensures
        cta_state_shapes(sp.post, se.contexts.len()),
        sp.post.events == sp.pre.events.update(0, sp.pre.events[0] + reads),
        sp.post.global_ideal == sp.pre.global_ideal,
        sp.post.threads == sp.pre.threads,
        sp.post.bar_epoch == sp.pre.bar_epoch,
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.barrier_phase_vclock == sp.pre.barrier_phase_vclock,
        sp.post.block_branch_history == sp.pre.block_branch_history,
        sp.post.warp_branch_history == sp.pre.warp_branch_history,
        sp.post.wg_branch_history == sp.pre.wg_branch_history,
        sp.post.wgmma_seen_fence == sp.pre.wgmma_seen_fence,
        sp.post.wgmma_unfenced_f == sp.pre.wgmma_unfenced_f,
        sp.post.next_wgmma_group == sp.pre.next_wgmma_group,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        ({
            let ld = sp.pre.pending_loads[idx];
            let m = se.rc.l.tensor_maps@[ld.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let w = element::width(buffer_dtype_at(&se.rc.s, m.buf_id as int));
            forall|ri: int|
                0 <= ri < reads.len() ==> {
                    let e = #[trigger] reads[ri];
                    &&& !e.is_write && e.bytes == Seq::new(
                        w,
                        |j: int| sp.pre.threads[0].mem[e.addr + j],
                    )
                    &&& exists|k_e: int|
                        0 <= k_e < elems && inside(
                            buffer_shape(&se.rc.s, &se.rc.inp, m.buf_id as int),
                            #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, k_e),
                        ) && event_at(
                            &se.rc.s,
                            &se.rc.inp,
                            se.contexts[0],
                            e,
                            m.buf_id,
                            tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, k_e),
                        )
                }
        }),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    reveal(cta_step_tma_service);
    let ld = sp.pre.pending_loads[idx];
    if ld.remaining_bytes > chunk as nat {
        assert(sp.pre.events[0] + reads =~= sp.pre.events[0]);
        assert(sp.pre.events.update(0, sp.pre.events[0]) =~= sp.pre.events);
    }
}

/// Helper: convert raw TMA service read events into `pf_events_inv` format (never reveals `cta_step_tma_service`).
pub(super) proof fn lemma_pf_tma_service_reads_ok(
    se: PfStepEnv,
    sp: PfStepPair,
    idx: int,
    chunk: u32,
    reads: Seq<MemoryEvent>,
)
    requires
        cta_state_shapes(sp.pre, se.contexts.len()),
        se.contexts.len() > 0 && se.contexts[0] == se.rc.ctx0,
        sp.pre.threads[0].mem == se.rc.mem,
        binding(&se.rc.s, &se.rc.l, &se.rc.inp, se.rc.ctx0, se.rc.mem),
        0 <= idx < sp.pre.pending_loads.len(),
        sp.pre.pending_loads[idx].issuer == 0,
        (sp.pre.pending_loads[idx].map_id as int) < se.rc.l.tensor_maps@.len(),
        ({
            let b = se.rc.l.tensor_maps@[sp.pre.pending_loads[idx].map_id as int].buf_id;
            b != se.rc.lay.out_buf && readable_buffer(&se.rc.s, b as int) && buffer_dtype_at(
                &se.rc.s,
                b as int,
            ) == Storage::Bf16
        }),
        cta_step_tma_service(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.contexts,
            sp.pre,
            sp.post,
            idx,
            chunk,
            reads,
        ),
    ensures
        cta_state_shapes(sp.post, se.contexts.len()),
        sp.post.events == sp.pre.events.update(0, sp.pre.events[0] + reads),
        sp.post.global_ideal == sp.pre.global_ideal,
        sp.post.threads == sp.pre.threads,
        sp.post.bar_epoch == sp.pre.bar_epoch,
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.barrier_phase_vclock == sp.pre.barrier_phase_vclock,
        sp.post.block_branch_history == sp.pre.block_branch_history,
        sp.post.warp_branch_history == sp.pre.warp_branch_history,
        sp.post.wg_branch_history == sp.pre.wg_branch_history,
        sp.post.wgmma_seen_fence == sp.pre.wgmma_seen_fence,
        sp.post.wgmma_unfenced_f == sp.pre.wgmma_unfenced_f,
        sp.post.next_wgmma_group == sp.pre.next_wgmma_group,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        forall|ri: int|
            0 <= ri < reads.len() ==> {
                let e = #[trigger] reads[ri];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != se.rc.lay.out_buf && readable_buffer(&se.rc.s, rb as int) && event_at(
                        &se.rc.s,
                        &se.rc.inp,
                        se.rc.ctx0,
                        e,
                        rb,
                        rp,
                    )
            },
{
    lemma_pf_tma_service_raw_reads(se, sp, idx, chunk, reads);
    let rc = se.rc;
    let ld = sp.pre.pending_loads[idx];
    let m = rc.l.tensor_maps@[ld.map_id as int];
    let b = m.buf_id;
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    reveal(binding);
    assert forall|ri: int| 0 <= ri < reads.len() implies {
        let e = #[trigger] reads[ri];
        &&& valid_event_data(e) && !e.is_write
        &&& exists|rb: u32, rp: Shape|
            rb != rc.lay.out_buf && readable_buffer(&rc.s, rb as int) && event_at(
                &rc.s,
                &rc.inp,
                rc.ctx0,
                e,
                rb,
                rp,
            )
    } by {
        let e = reads[ri];
        let k_e = choose|k_e: int|
            0 <= k_e < elems && inside(
                buffer_shape(&rc.s, &rc.inp, b as int),
                #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, k_e),
            ) && event_at(
                &rc.s,
                &rc.inp,
                se.contexts[0],
                e,
                b,
                tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, k_e),
            );
        let rp = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, k_e);
        assert(event_at(&rc.s, &rc.inp, rc.ctx0, e, b, rp));
        assert(cell(&rc.s, &rc.inp, b, rp));
        assert(spec_bytes_initialized(rc.mem, e.addr, 2));
        reveal_with_fuel(spec_bytes_initialized, 3);
        assert(rc.mem.dom().contains(e.addr) && rc.mem.dom().contains(e.addr + 1));
        assert(e.width == 2 && e.bytes.len() == 2);
        assert(0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256);
    }
}

/// Helper: preserve `pf_events_inv` across `cta_step_tma_service` (only reveals `pf_events_inv`).
pub(super) proof fn lemma_pf_tma_service_events(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    reads: Seq<MemoryEvent>,
)
    requires
        pf_step_env_ok(se),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_events_inv(se, plan, gp.g, sp.pre),
        gp.g2.epi_store_retired == gp.g.epi_store_retired && gp.g2.epi_store_ev_base
            == gp.g.epi_store_ev_base,
        gp.g2.scalar_stored == gp.g.scalar_stored && gp.g2.scalar_ev_idx == gp.g.scalar_ev_idx,
        sp.pre.events.len() == se.rc.lay.num_threads as nat && se.rc.lay.num_threads > 0,
        sp.pre.pending_loads.len() > 0,
        sp.post.events == sp.pre.events.update(0, sp.pre.events[0] + reads),
        sp.post.global_ideal == sp.pre.global_ideal,
        sp.post.threads == sp.pre.threads,
        forall|ri: int|
            0 <= ri < reads.len() ==> {
                let e = #[trigger] reads[ri];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != se.rc.lay.out_buf && readable_buffer(&se.rc.s, rb as int) && event_at(
                        &se.rc.s,
                        &se.rc.inp,
                        se.rc.ctx0,
                        e,
                        rb,
                        rp,
                    )
            },
    ensures
        pf_events_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_events_inv);
    let g = gp.g2;
    let n = se.rc.lay.num_threads as nat;
    assert forall|t: int, ei: int| 0 <= t < n && 0 <= ei < sp.post.events[t].len() implies {
        let e = #[trigger] sp.post.events[t][ei];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|rb: u32, rp: Shape|
                rb != se.rc.lay.out_buf && readable_buffer(&se.rc.s, rb as int) && event_at(
                    &se.rc.s,
                    &se.rc.inp,
                    se.rc.ctx0,
                    e,
                    rb,
                    rp,
                )
        } else {
            match plan.flavor {
                PrefetchFlavor::WgmmaTmaEpi { .. } => t == 0 && exists|blk: int|
                    0 <= blk < se.rc.lay.n_blks && (#[trigger] g.epi_store_retired[blk])
                        && g.epi_store_ev_base[blk] <= ei < g.epi_store_ev_base[blk] + 4096,
                PrefetchFlavor::MmaScalarEpi { .. } => exists|k: int|
                    0 <= k < g.scalar_stored[t] && (#[trigger] g.scalar_ev_idx[t][k]) == ei,
            }
        }
    } by {
        if t == 0 && ei >= sp.pre.events[0].len() {
            let ri = ei - sp.pre.events[0].len();
            assert(sp.post.events[0] == sp.pre.events[0] + reads);
            assert(sp.post.events[0][ei] == reads[ri]);
        } else {
            assert(sp.post.events[t][ei] == sp.pre.events[t][ei]);
        }
    }
}

} // verus!
