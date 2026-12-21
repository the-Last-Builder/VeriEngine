//! Tensor map bounds and single-thread execution of a producer TMA load.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Helper: 2D `Xor128B` BF16 box byte size equals `128 * rows`.
proof fn lemma_pf_box_bytes(rows: u32)
    requires
        rows > 0,
    ensures
        tma_box_bytes(Storage::Bf16, seq![64u32, rows], seq![1u32, 1u32]) == (rows as nat) * 128,
{
    assert(element::width(Storage::Bf16) == 2nat);
    let sh = tma_tile_shape(seq![64u32, rows], seq![1u32, 1u32]);
    assert(tma_axis_count(64u32, 1u32) == 64nat && tma_axis_count(rows, 1u32) == rows as nat);
    assert(sh.len() == 2 && sh[0] == rows as int && sh[1] == 64int);
    assert(sh =~= seq![rows as int, 64int]);
    reveal_with_fuel(size, 4);
    assert(sh.skip(1) =~= seq![64int] && sh.skip(2) =~= Seq::<int>::empty());
    assert(size(sh) == (rows as nat) * 64);
}

/// Isolated layout/bounds helper for `TmaLoadG2S` so `cta_step_single_thread` never sees `PrefetchLayout::valid`.
#[verifier::rlimit(30)]
proof fn lemma_pf_tma_load_bounds(rc: PfRingCtx, site: PfTmaIssueSite, k0: int)
    requires
        pf_ring_ctx_ok(rc),
        site.si < rc.lay.stages as nat,
        0 <= k0 && k0 + 64 <= rc.lay.k_val as int,
        site.map_id == (if site.is_b {
            rc.lay.b_map_id
        } else {
            rc.lay.a_map_id
        }),
    ensures
        ({
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
            let bytes: nat = if site.is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            let exp_param = if site.is_b {
                rc.lay.b_param_id
            } else {
                rc.lay.a_param_id
            };
            let c1 = if site.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            let m = rc.l.tensor_maps@[site.map_id as int];
            let sh = buffer_shape(&rc.s, &rc.inp, m.buf_id as int);
            &&& (site.map_id as int) < rc.l.tensor_maps@.len()
            &&& (m.buf_id as int) < rc.s.domain.buffers@.len()
            &&& m.box_dims@.len() == 2 && m.elem_strides@.len() == 2
            &&& m.swizzle == SwizzleKind::Xor128B
            &&& tma_param_holds_map(
                &rc.l,
                rc.ctx0,
                site.map_id,
                rc.ctx0.params_u64[exp_param] as int,
            )
            &&& readable_buffer(&rc.s, m.buf_id as int)
            &&& buffer_dtype_at(&rc.s, m.buf_id as int) is Bf16
            &&& 0 <= k0 < 2147483648 && 0 <= c1 < 2147483648
            &&& tma_box_in_bounds(sh, seq![k0, c1], m.box_dims@, m.elem_strides@)
            &&& tma_box_bytes(Storage::Bf16, m.box_dims@, m.elem_strides@) == bytes
            &&& smem_span_bound(&rc.l, rc.place, smem_addr, bytes)
            &&& smem_addr % 1024 == 0
        }),
{
    reveal(PrefetchLayout::valid);
    reveal(binding);
    let rows = if site.is_b {
        rc.lay.tile_n
    } else {
        rc.lay.tile_m
    };
    lemma_pf_box_bytes(rows);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let c1 = if site.is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    };
    let lim = if site.is_b {
        rc.lay.n_val as int
    } else {
        rc.lay.m_val as int
    };
    let tile = rows as int;
    assert(c1 >= 0 && c1 + tile <= lim) by (nonlinear_arith)
        requires
            tile > 0 && lim % tile == 0,
            0 <= (if site.is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) < lim / tile,
            c1 == (if site.is_b {
                rc.ctx0.coords.cta_x as int
            } else {
                rc.ctx0.coords.cta_y as int
            }) * tile,
    ;
    let m = rc.l.tensor_maps@[site.map_id as int];
    let exp_param = if site.is_b {
        rc.lay.b_param_id
    } else {
        rc.lay.a_param_id
    };
    assert(rc.l.params@[exp_param as int].kind == CoreParamKind::TensorMap { map_id: site.map_id });
    assert(tma_param_holds_map(&rc.l, rc.ctx0, site.map_id, rc.ctx0.params_u64[exp_param] as int));
    let sh = buffer_shape(&rc.s, &rc.inp, m.buf_id as int);
    assert(input_valid(&rc.s, &rc.inp));
    assert(crate::tiled::contraction_eval::eval_dims(rc.cs.batch_dims@, &rc.inp) =~= Seq::<
        int,
    >::empty());
    assert(sh.len() == 2 && sh[0] == lim && sh[1] == rc.lay.k_val as int);
    assert(m.box_dims@[0] == 64u32 && m.elem_strides@[0] == 1u32 && m.box_dims@[1] == rows
        && m.elem_strides@[1] == 1u32);
    assert(tma_axis_count(m.box_dims@[0], m.elem_strides@[0]) == 64nat && tma_axis_count(
        m.box_dims@[1],
        m.elem_strides@[1],
    ) == rows as nat);
    let coords = seq![k0, c1];
    assert(rows >= 32);
    assert forall|d: int| 0 <= d < 2 implies {
        let cnt = tma_axis_count(m.box_dims@[d], m.elem_strides@[d]) as int;
        cnt >= 1 && 0 <= #[trigger] coords[d] && coords[d] + (cnt - 1) * (m.elem_strides@[d] as int)
            < sh[1 - d]
    } by {
        let cnt = tma_axis_count(m.box_dims@[d], m.elem_strides@[d]) as int;
        if d == 0 {
            assert(coords[0] == k0 && sh[1] == rc.lay.k_val as int && m.elem_strides@[0] == 1 && cnt
                == 64);
            assert((cnt - 1) * (m.elem_strides@[0] as int) == 63);
        } else {
            assert(d == 1 && coords[1] == c1 && sh[0] == lim && m.elem_strides@[1] == 1 && cnt
                == rows as int);
            assert((cnt - 1) * (m.elem_strides@[1] as int) == (rows as int) - 1);
        }
    }
    assert(tma_box_in_bounds(sh, coords, m.box_dims@, m.elem_strides@));
}

/// Isolated `cta_step_single_thread` + `cta_step` check for `TmaLoadG2S`.
pub proof fn lemma_pf_tma_load_step_check(
    se: PfStepEnv,
    pre: CtaState,
    post: CtaState,
    site: PfTmaIssueSite,
    ld: PendingTmaLoad,
)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        cta_state_shapes(post, se.contexts.len()),
        pre.pending_stores.len() == 0 && pre.pending_wgmmas.len() == 0,
        site.si < se.rc.lay.stages as nat,
        ({
            let rc = se.rc;
            let th = pre.threads[0];
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
            let bytes: nat = if site.is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            let mb = pf_full_bar(&rc.l, rc.place, rc.lay, site.si);
            let exp_map = if site.is_b {
                rc.lay.b_map_id
            } else {
                rc.lay.a_map_id
            };
            let exp_param = if site.is_b {
                rc.lay.b_param_id
            } else {
                rc.lay.a_param_id
            };
            let c1 = if site.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            &&& th.pc < se.lines.len()
            &&& (se.lines[th.pc as int] matches FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } && map_id == site.map_id && desc_rd == site.desc_rd && dst_smem == site.dst_smem
                && coords@ == seq![site.coord_k, site.coord_mn] && mbar == site.mbar)
            &&& site.map_id == exp_map
            &&& spec_current_rd(th, site.desc_rd) == Ok(rc.ctx0.params_u64[exp_param] as int)
            &&& spec_current_r(th, site.dst_smem) == Ok(smem_addr)
            &&& spec_current_r(th, site.coord_k) == Ok(ld.coords[0])
            &&& spec_current_r(th, site.coord_mn) == Ok(c1)
            &&& 0 <= ld.coords[0] && ld.coords[0] + 64 <= (rc.lay.k_val as int)
            &&& resolve_mbar_target(&rc.l, rc.place, th, site.mbar) == Some(mb)
            &&& barrier_visible_to(pre, 0, mb)
            &&& smem_free_of_pending_loads(pre.pending_loads, smem_addr, bytes)
            &&& (forall|a: int|
                smem_addr <= a < smem_addr + (bytes as int) ==> #[trigger] smem_byte_writable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
            &&& ld == (PendingTmaLoad {
                issuer: 0,
                issue_pc: th.pc,
                map_id: site.map_id,
                smem_addr,
                total_bytes: bytes,
                remaining_bytes: bytes,
                mbar_addr: mb,
                generation: pre.barriers[mb].generation,
                coords: seq![ld.coords[0], c1],
            })
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
                pending_loads: pre.pending_loads.push(ld),
                wgmma_unfenced_r: mark_unfenced_r(
                    pre.wgmma_unfenced_r,
                    0,
                    se.lines[th.pc as int]->Inst_inst,
                ),
                ..pre
            })
        }),
    ensures
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            0,
        ),
        cta_step(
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
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p2,
                0,
            ) ==> p2 == post,
{
    let rc = se.rc;
    let th = pre.threads[0];
    lemma_pf_tma_load_bounds(rc, site, ld.coords[0]);
    assert(cta_step_single_thread(
        &rc.s,
        &rc.l,
        &rc.inp,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
        0,
    ) && forall|p2: CtaState| #[trigger]
        cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, p2, 0)
            ==> p2 == post) by {
        reveal(cta_step_single_thread);
        reveal(PrefetchLayout::valid);
        assert(!(spec_step(se.lines, se.contexts[0], th) is Next));
        let exp_param = if site.is_b {
            rc.lay.b_param_id
        } else {
            rc.lay.a_param_id
        };
        assert(se.contexts[0].params_u64 == rc.ctx0.params_u64);
        assert(rc.l.params@[exp_param as int].kind == (CoreParamKind::TensorMap {
            map_id: site.map_id,
        }));
        assert(tma_param_holds_map(
            &rc.l,
            se.contexts[0],
            site.map_id,
            rc.ctx0.params_u64[exp_param] as int,
        ));
        let coords = se.lines[th.pc as int]->Inst_inst->TmaLoadG2S_coords;
        assert(Seq::new(
            coords@.len(),
            |k: int| tma_signed_coord(spec_current_r(th, coords@[k])->Ok_0),
        ) =~= ld.coords);
        assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, se.lines[th.pc as int]->Inst_inst));
    }
    assert(se.contexts.len() == 128 || se.contexts.len() == 32) by {
        reveal(PrefetchLayout::valid);
    }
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
}

} // verus!
