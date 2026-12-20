//! Producer TMA load issue and disjoint ring slot spans.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
pub use super::prefetch_ring_tma_push::*;
pub use super::prefetch_ring_tma_step::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Operands for a single `TmaLoadG2S` instruction.
pub ghost struct PfTmaIssueSite {
    pub si: nat,
    pub is_b: bool,
    pub map_id: u32,
    pub desc_rd: Reg64,
    pub dst_smem: Reg32,
    pub coord_k: Reg32,
    pub coord_mn: Reg32,
    pub mbar: MbarTarget,
}

/// Pairwise disjointness of distinct `(slot, is_b)` spans across all `stages` slots.
pub proof fn lemma_pf_slot_spans_disjoint(
    rc: PfRingCtx,
    si1: nat,
    is_b1: bool,
    si2: nat,
    is_b2: bool,
)
    requires
        pf_ring_ctx_ok(rc),
        si1 < rc.lay.stages as nat && si2 < rc.lay.stages as nat,
        si1 != si2 || is_b1 != is_b2,
    ensures
        ({
            let a1 = if is_b1 {
                pf_slot_b(&rc.l, rc.place, rc.lay, si1)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, si1)
            };
            let b1 = if is_b1 {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            let a2 = if is_b2 {
                pf_slot_b(&rc.l, rc.place, rc.lay, si2)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, si2)
            };
            let b2 = if is_b2 {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            !spans_overlap(a1, b1, a2, b2) && a1 != a2
        }),
{
    reveal(PrefetchLayout::valid);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let sa1 = pf_slot_a(&rc.l, rc.place, rc.lay, si1);
    let sb1 = pf_slot_b(&rc.l, rc.place, rc.lay, si1);
    let sa2 = pf_slot_a(&rc.l, rc.place, rc.lay, si2);
    let sb2 = pf_slot_b(&rc.l, rc.place, rc.lay, si2);
    assert(rc.lay.a_bytes > 0 && rc.lay.b_bytes > 0);
    assert(sa1 + (rc.lay.a_bytes as int) <= sb1 && sb1 + (rc.lay.b_bytes as int) <= sa1 + (
    rc.lay.slot_stride as int));
    assert(sa2 + (rc.lay.a_bytes as int) <= sb2 && sb2 + (rc.lay.b_bytes as int) <= sa2 + (
    rc.lay.slot_stride as int));
    if si1 < si2 {
        assert((si1 as int) * (rc.lay.slot_stride as int) + (rc.lay.slot_stride as int) <= (
        si2 as int) * (rc.lay.slot_stride as int)) by (nonlinear_arith)
            requires
                si1 < si2,
                rc.lay.slot_stride > 0,
        ;
        assert(sa1 + (rc.lay.slot_stride as int) <= sa2);
    } else if si2 < si1 {
        assert((si2 as int) * (rc.lay.slot_stride as int) + (rc.lay.slot_stride as int) <= (
        si1 as int) * (rc.lay.slot_stride as int)) by (nonlinear_arith)
            requires
                si2 < si1,
                rc.lay.slot_stride > 0,
        ;
        assert(sa2 + (rc.lay.slot_stride as int) <= sa1);
    }
}

/// Slot span `(si, is_b)` is free of `st.pending_loads` when slot tile hasn't been issued yet.
proof fn lemma_pf_slot_free_of_pending(
    rc: PfRingCtx,
    rs: PfRingState,
    st: CtaState,
    si: nat,
    is_b: bool,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, st),
        si < rc.lay.stages as nat,
        if is_b {
            !rs.slots[si as int].active || rs.slots[si as int].b_st == 0
        } else {
            !rs.slots[si as int].active || rs.slots[si as int].a_st == 0
        },
    ensures
        smem_free_of_pending_loads(
            st.pending_loads,
            if is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, si)
            },
            if is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            },
        ),
{
    reveal(pf_ring_slots_tiles);
    let addr = if is_b {
        pf_slot_b(&rc.l, rc.place, rc.lay, si)
    } else {
        pf_slot_a(&rc.l, rc.place, rc.lay, si)
    };
    let bytes = if is_b {
        rc.lay.b_bytes as nat
    } else {
        rc.lay.a_bytes as nat
    };
    assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
        (#[trigger] st.pending_loads[i]).smem_addr,
        st.pending_loads[i].total_bytes,
        addr,
        bytes,
    ) by {
        let ld = st.pending_loads[i];
        let sj = choose|sj: nat|
            sj < rc.lay.stages as nat && rs.slots[sj as int].active && ld.mbar_addr == pf_full_bar(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) && ld.generation == rs.slots[sj as int].lap && ((rs.slots[sj as int].a_st == 1
                && ld.map_id == rc.lay.a_map_id && ld.smem_addr == pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) && ld.total_bytes == rc.lay.a_bytes as nat) || (rs.slots[sj as int].b_st == 1
                && ld.map_id == rc.lay.b_map_id && ld.smem_addr == pf_slot_b(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) && ld.total_bytes == rc.lay.b_bytes as nat));
        lemma_pf_slot_spans_disjoint(rc, sj, false, sj, true);
        let ld_is_b = ld.smem_addr == pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        if sj == si && ld_is_b == is_b {
            assert(false);
        }
        lemma_pf_slot_spans_disjoint(rc, sj, ld_is_b, si, is_b);
    }
}

/// Thread-0 `TmaLoadG2S` issue on slot `site.si` (`A` or `B`) for the prologue and loop producer.
pub proof fn lemma_pf_step_tma_load(
    se: PfStepEnv,
    rs: PfRingState,
    pre: CtaState,
    site: PfTmaIssueSite,
) -> (res: (CtaState, PfRingState))
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        pre.pending_stores.len() == 0 && pre.pending_wgmmas.len() == 0,
        site.si < se.rc.lay.stages as nat,
        ({
            let rc = se.rc;
            let sl = rs.slots[site.si as int];
            let k_tile = sl.lap * (rc.lay.stages as nat) + site.si;
            let th = pre.threads[0];
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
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
            &&& sl.waited_empty && k_tile < pf_num_iters(rc.lay)
            &&& (!site.is_b ==> !sl.active && sl.a_st == 0 && sl.b_st == 0 && !sl.expect_done)
            &&& (site.is_b ==> sl.active && sl.a_st >= 1 && sl.b_st == 0 && !sl.expect_done)
            &&& th.pc < se.lines.len()
            &&& (se.lines[th.pc as int] matches FlatPtxLine::Inst {
                inst: KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar },
            } && map_id == site.map_id && desc_rd == site.desc_rd && dst_smem == site.dst_smem
                && coords@ == seq![site.coord_k, site.coord_mn] && mbar == site.mbar)
            &&& site.map_id == exp_map
            &&& spec_current_rd(th, site.desc_rd) == Ok(rc.ctx0.params_u64[exp_param] as int)
            &&& spec_current_r(th, site.dst_smem) == Ok(smem_addr)
            &&& spec_current_r(th, site.coord_k) == Ok((k_tile as int) * 64)
            &&& spec_current_r(th, site.coord_mn) == Ok(c1)
            &&& resolve_mbar_target(&rc.l, rc.place, th, site.mbar) == Some(
                pf_full_bar(&rc.l, rc.place, rc.lay, site.si),
            )
        }),
    ensures
        ({
            let (post, rs2) = res;
            let sl = rs.slots[site.si as int];
            let sl2 = if !site.is_b {
                PfSlot { active: true, a_st: 1nat, ..sl }
            } else {
                PfSlot { b_st: 1nat, ..sl }
            };
            &&& rs2 == (PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs })
            &&& cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
                0,
            )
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
            &&& (forall|p2: CtaState| #[trigger]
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
                ) ==> p2 == post)
            &&& pf_ring_inv(se.rc, rs2, post)
            &&& post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)
            &&& (forall|u: int| 1 <= u < se.contexts.len() ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal && post.vclock == pre.vclock
        }),
{
    reveal(PrefetchLayout::valid);
    let rc = se.rc;
    lemma_pf_slot_free_of_pending(rc, rs, pre, site.si, site.is_b);
    let sl = rs.slots[site.si as int];
    let k_tile = sl.lap * (rc.lay.stages as nat) + site.si;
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
    let c1v = if site.is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    };
    assert(barrier_visible_to(pre, 0, mb) && pre.barriers[mb].generation == sl.lap) by {
        reveal(pf_ring_bar_vis);
        reveal(pf_ring_full_bars);
    }
    assert(forall|a: int|
        smem_addr <= a < smem_addr + (bytes as int) ==> #[trigger] smem_byte_writable(
            pre.vclock[0],
            pre.tma_acquired[0],
            pre,
            a,
            true,
        )) by {
        reveal(pf_ring_slots_tiles);
    }
    let ld = PendingTmaLoad {
        issuer: 0,
        issue_pc: th.pc,
        map_id: site.map_id,
        smem_addr,
        total_bytes: bytes,
        remaining_bytes: bytes,
        mbar_addr: mb,
        generation: sl.lap,
        coords: seq![(k_tile as int) * 64, c1v],
    };
    let sl2 = if !site.is_b {
        PfSlot { active: true, a_st: 1nat, ..sl }
    } else {
        PfSlot { b_st: 1nat, ..sl }
    };
    let rs2 = PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs };
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        pending_loads: pre.pending_loads.push(ld),
        wgmma_unfenced_r: mark_unfenced_r(
            pre.wgmma_unfenced_r,
            0,
            se.lines[th.pc as int]->Inst_inst,
        ),
        ..pre
    };
    assert(cta_state_shapes(post, se.contexts.len()));
    lemma_pf_ring_inv_tma_push(rc, rs, pre, post, site, ld);
    lemma_pf_tma_load_step_check(se, pre, post, site, ld);
    (post, rs2)
}

} // verus!
