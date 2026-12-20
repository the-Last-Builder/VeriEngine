//! Constructive one-chunk completion witness for `cta_step_tma_service`
//! (`lemma_tma_service_build_witness`) (`<= 6` args/fn).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::tma_g2s_facts::*;
use super::tma_g2s_pack::*;
use super::tma_g2s_slot_self::*;
use super::tma_helpers::*;
use crate::tiled::contraction_eval::ContractionSpec;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Isolated barrier phase-completion admissibility for `pre.pending_loads[idx]`
/// (takes ONLY `wg_slots_inv` and scalar facts -- zero `wg_cta_inv` or `wg_plan_valid`).
proof fn lemma_g2s_complete_phase_ok(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
    si: nat,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        g.bar_done && si < plan.layout.stages as nat && g.slots.len() == plan.layout.stages as nat,
        ({
            let lay = plan.layout;
            let ld = pre.pending_loads[idx];
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& sa != sb
            &&& (forall|s0: nat|
                s0 < lay.stages as nat && s0 != si ==> (#[trigger] lay.slot_a_addr(
                    &ctx.l,
                    ctx.place(),
                    s0,
                )) != sa && lay.slot_a_addr(&ctx.l, ctx.place(), s0) != sb && lay.slot_b_addr(
                    &ctx.l,
                    ctx.place(),
                    s0,
                ) != sa && lay.slot_b_addr(&ctx.l, ctx.place(), s0) != sb)
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& 0 < ld.remaining_bytes <= ld.total_bytes
            &&& (lay.a_bytes as int) + (lay.b_bytes as int) <= 1048575
            &&& match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    &&& ld.generation == epoch
                    &&& ((ld.smem_addr == sa && a_issued && !a_done && ld.total_bytes
                        == lay.a_bytes as nat) || (ld.smem_addr == sb && b_issued && !b_done
                        && ld.total_bytes == lay.b_bytes as nat))
                },
                _ => false,
            }
        }),
    ensures
        ({
            let ld = pre.pending_loads[idx];
            &&& pre.barriers[ld.mbar_addr].generation == ld.generation
            &&& phase::change(
                pre.barriers[ld.mbar_addr],
                phase::Change::Complete(ld.remaining_bytes as u32),
            ) is Some
        }),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    reveal(wg_slots_inv);
    let lay = plan.layout;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let is_a = pre.pending_loads[idx].smem_addr == sa;
    match g.slots[si as int] {
        SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } => {
            let ia = if is_a {
                idx
            } else if a_issued && !a_done {
                choose|i: int|
                    0 <= i < pre.pending_loads.len() && (#[trigger] pre.pending_loads[i]).smem_addr
                        == sa
            } else {
                0int
            };
            let ib = if !is_a {
                idx
            } else if b_issued && !b_done {
                choose|i: int|
                    0 <= i < pre.pending_loads.len() && (#[trigger] pre.pending_loads[i]).smem_addr
                        == sb
            } else {
                0int
            };
            let _ = (pre.pending_loads[ia], pre.pending_loads[ib]);
            if !is_a && a_issued && !a_done {
                let s0 = choose|s0: nat|
                    #![trigger g.slots[s0 as int]]
                    s0 < lay.stages as nat && match g.slots[s0 as int] {
                        SlotPhase::Filling {
                            a_issued: ai,
                            b_issued: bi,
                            a_done: ad,
                            b_done: bd,
                            ..
                        } => {
                            0 < pre.pending_loads[ia].remaining_bytes
                                <= pre.pending_loads[ia].total_bytes && ((ai && !ad
                                && pre.pending_loads[ia].smem_addr == lay.slot_a_addr(
                                &ctx.l,
                                ctx.place(),
                                s0,
                            ) && pre.pending_loads[ia].total_bytes == lay.a_bytes as nat) || (bi
                                && !bd && pre.pending_loads[ia].smem_addr == lay.slot_b_addr(
                                &ctx.l,
                                ctx.place(),
                                s0,
                            ) && pre.pending_loads[ia].total_bytes == lay.b_bytes as nat))
                        },
                        _ => false,
                    };
                let _ = lay.slot_a_addr(&ctx.l, ctx.place(), s0);
                assert(s0 == si && pre.pending_loads[ia].remaining_bytes <= lay.a_bytes as nat);
            }
            if is_a && b_issued && !b_done {
                let s0 = choose|s0: nat|
                    #![trigger g.slots[s0 as int]]
                    s0 < lay.stages as nat && match g.slots[s0 as int] {
                        SlotPhase::Filling {
                            a_issued: ai,
                            b_issued: bi,
                            a_done: ad,
                            b_done: bd,
                            ..
                        } => {
                            0 < pre.pending_loads[ib].remaining_bytes
                                <= pre.pending_loads[ib].total_bytes && ((ai && !ad
                                && pre.pending_loads[ib].smem_addr == lay.slot_a_addr(
                                &ctx.l,
                                ctx.place(),
                                s0,
                            ) && pre.pending_loads[ib].total_bytes == lay.a_bytes as nat) || (bi
                                && !bd && pre.pending_loads[ib].smem_addr == lay.slot_b_addr(
                                &ctx.l,
                                ctx.place(),
                                s0,
                            ) && pre.pending_loads[ib].total_bytes == lay.b_bytes as nat))
                        },
                        _ => false,
                    };
                let _ = lay.slot_a_addr(&ctx.l, ctx.place(), s0);
                assert(s0 == si && pre.pending_loads[ib].remaining_bytes <= lay.b_bytes as nat);
            }
            let _ = fm;
        },
        _ => {},
    }
}

/// Element-wise verification for the constructive G2S `rem == 0` witness maps (`g2s_next_smem*`).
proof fn lemma_g2s_witness_elems(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, idx: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
        ({
            let ld = pre.pending_loads[idx];
            let m = ctx.l.tensor_maps@[ld.map_id as int];
            let b = m.buf_id;
            let sh = buffer_shape(&ctx.s, &ctx.inp, b as int);
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            let ns = g2s_next_smem(&ctx.s, m, &ctx.inp, ctx.ctx0(), ctx.mem, pre.smem, ld);
            let ni = g2s_next_smem_ideal(
                &ctx.s,
                m,
                &ctx.inp,
                ctx.ctx0(),
                ctx.mem,
                pre.smem_ideal,
                pre.global_ideal,
                ld,
            );
            &&& (forall|a: int|
                !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (#[trigger] ns.get(a))
                    == pre.smem.get(a) && ni.get(a) == pre.smem_ideal.get(a))
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
                    0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                        ld.smem_addr + ei * 2,
                        m.swizzle,
                    )) ==> (#[trigger] ni.get(a)) is None)
            &&& (forall|ei: int|
                0 <= ei < elems ==> {
                    let pos = #[trigger] tma_global_pos(
                        m.box_dims@,
                        m.elem_strides@,
                        ld.coords,
                        ei,
                    );
                    let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, m.swizzle);
                    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), b, pos);
                    &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
                    &&& inside(sh, pos) && cell(&ctx.s, &ctx.inp, b, pos)
                    &&& spec_bytes_initialized(ctx.mem, ga, 2)
                    &&& (forall|a: int|
                        phys <= a < phys + 2 ==> (#[trigger] ns.get(a)) == Some(
                            ctx.mem[ga + (a - phys)],
                        ))
                    &&& ni.get(phys) == Some(
                        (
                            Storage::Bf16,
                            cell_ideal_value(
                                &ctx.s,
                                &ctx.inp,
                                ctx.ctx0(),
                                ctx.mem,
                                pre.global_ideal,
                                b,
                                pos,
                            ),
                        ),
                    )
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    let (si, is_a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let rows: u32 = if is_a {
        lay.tile_m
    } else {
        lay.tile_n
    };
    let sw = if is_a {
        lay.swizzle_a
    } else {
        lay.swizzle_b
    };
    let buf = if is_a {
        lay.lhs_buf
    } else {
        lay.rhs_buf
    };
    let dim0: int = if is_a {
        lay.m_val as int
    } else {
        lay.n_val as int
    };
    let row_c: int = if is_a {
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int)
    } else {
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int)
    };
    let elems = (rows as nat) * (lay.tile_k as nat);
    assert(ld.total_bytes as int == 2 * (elems as int)) by (nonlinear_arith)
        requires
            elems == (rows as nat) * (lay.tile_k as nat),
            ld.total_bytes as int == 2 * (rows as int) * (lay.tile_k as int),
    ;
    lemma_tma_2d_box_in_bounds(
        dim0,
        lay.k_val as int,
        ((ep * stgs + si) as int) * (lay.tile_k as int),
        row_c,
        lay.tile_k,
        rows,
    );
    lemma_fundamental_div_mod(ld.smem_addr, 128);
    let ns = g2s_next_smem(&ctx.s, m, &ctx.inp, ctx.ctx0(), ctx.mem, pre.smem, ld);
    let ni = g2s_next_smem_ideal(
        &ctx.s,
        m,
        &ctx.inp,
        ctx.ctx0(),
        ctx.mem,
        pre.smem_ideal,
        pre.global_ideal,
        ld,
    );
    assert(forall|a: int|
        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> (#[trigger] ns.get(a))
            == pre.smem.get(a) && ni.get(a) == pre.smem_ideal.get(a)) by {
        reveal(g2s_next_smem);
        reveal(g2s_next_smem_ideal);
    };
    assert forall|a: int|
        ld.smem_addr <= a < ld.smem_addr + ld.total_bytes && (forall|ei: int|
            0 <= ei < elems ==> a != #[trigger] tma_swizzle_addr(
                ld.smem_addr + ei * 2,
                sw,
            )) implies (#[trigger] ni.get(a)) is None by {
        reveal(g2s_next_smem_ideal);
        lemma_tma_swizzle_block128_bijection(sw, ld.smem_addr, ld.total_bytes as int, a);
        if a % 2 == 0 {
            let lin = tma_swizzle_addr(a, sw);
            assert((lin - ld.smem_addr) % 2 == 0);
            let ei = (lin - ld.smem_addr) / 2;
            lemma_fundamental_div_mod(lin - ld.smem_addr, 2);
            assert(lin == ld.smem_addr + ei * 2 && 0 <= ei < elems);
            assert(a == tma_swizzle_addr(ld.smem_addr + ei * 2, sw));
            assert(false);
        }
    };
    assert((buf as int) < ctx.s.domain.buffers@.len()) by {
        reveal(wg_plan_valid);
        reveal(wg_prelude_valid);
        reveal(ContractionSpec::valid);
    };
    assert forall|ei: int| 0 <= ei < elems implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, sw);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + ld.total_bytes
        &&& inside(buffer_shape(&ctx.s, &ctx.inp, buf as int), pos) && cell(
            &ctx.s,
            &ctx.inp,
            buf,
            pos,
        )
        &&& spec_bytes_initialized(ctx.mem, ga, 2)
        &&& (forall|a: int|
            phys <= a < phys + 2 ==> (#[trigger] ns.get(a)) == Some(ctx.mem[ga + (a - phys)]))
        &&& ni.get(phys) == Some(
            (
                Storage::Bf16,
                cell_ideal_value(&ctx.s, &ctx.inp, ctx.ctx0(), ctx.mem, pre.global_ideal, buf, pos),
            ),
        )
    } by {
        reveal(g2s_next_smem);
        reveal(g2s_next_smem_ideal);
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        assert((ld.smem_addr + ei * 2) % 2 == 0);
        lemma_tma_swizzle_block128_bijection(
            sw,
            ld.smem_addr,
            ld.total_bytes as int,
            ld.smem_addr + ei * 2,
        );
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, sw);
        lemma_tma_swizzle_block128_bijection(sw, ld.smem_addr, ld.total_bytes as int, phys);
        assert(tma_swizzle_addr(phys, sw) == ld.smem_addr + ei * 2);
        assert(tma_swizzle_addr(phys + 1, sw) == ld.smem_addr + ei * 2 + 1);
        lemma_buf_disjoint_from_global_ideal(ctx, plan, pre, g, buf, pos);
        lemma_fundamental_div_mod_converse(2 * ei, 2, ei, 0);
        lemma_fundamental_div_mod_converse(2 * ei + 1, 2, ei, 1);
    };
}

/// Constructive one-chunk completion witness for `cta_step_tma_service` on `pre.pending_loads[idx]`.
pub proof fn lemma_tma_service_build_witness(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, Seq<MemoryEvent>))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            res.0,
            idx,
            pre.pending_loads[idx].remaining_bytes as u32,
            res.1,
        ),
        res.0.pending_loads.len() < pre.pending_loads.len(),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    broadcast use super::tma_helpers::axiom_seq_new_2;

    let (si, is_a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_wg_n_threads(ctx, plan);
    lemma_g2s_self_slot_disjoint(ctx, plan, si);
    let lay = plan.layout;
    let ld = pre.pending_loads[idx];
    let fm = ld.mbar_addr;
    assert(g.slots.len() == lay.stages as nat && wg_slots_inv(ctx, plan, pre, g)
        && pre.threads[0].mem == ctx.mem && pre.threads.len() == ctx.members.len()
        && pre.events.len() == ctx.members.len() && ctx.members.len() > 0
        && pre.barriers.dom().contains(fm)) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_slots_inv);
    };
    assert forall|s0: nat| s0 < lay.stages as nat && s0 != si implies (#[trigger] lay.slot_a_addr(
        &ctx.l,
        ctx.place(),
        s0,
    )) != lay.slot_a_addr(&ctx.l, ctx.place(), si) && lay.slot_a_addr(&ctx.l, ctx.place(), s0)
        != lay.slot_b_addr(&ctx.l, ctx.place(), si) && lay.slot_b_addr(&ctx.l, ctx.place(), s0)
        != lay.slot_a_addr(&ctx.l, ctx.place(), si) && lay.slot_b_addr(&ctx.l, ctx.place(), s0)
        != lay.slot_b_addr(&ctx.l, ctx.place(), si) by {
        lemma_g2s_other_slot_disjoint(ctx, plan, si, s0);
    };
    lemma_g2s_complete_phase_ok(ctx, plan, pre, g, idx, si);
    lemma_g2s_witness_elems(ctx, plan, pre, g, idx);
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let buf = if is_a {
        lay.lhs_buf
    } else {
        lay.rhs_buf
    };
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let chunk = ld.remaining_bytes as u32;
    let next_b = phase::change(pre.barriers[fm], phase::Change::Complete(chunk))->Some_0;
    let span = set_int_range(ld.smem_addr, ld.smem_addr + (ld.total_bytes as int));
    let reads = Seq::new(
        elems,
        |ei: int|
            {
                let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
                let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
                MemoryEvent {
                    step_index: pre.events[0].len() + ei as nat,
                    pc: ld.issue_pc,
                    is_write: false,
                    addr: ga,
                    width: 2,
                    bytes: Seq::new(2, |j: int| ctx.mem[ga + j]),
                }
            },
    );
    let post = CtaState {
        events: pre.events.update(0, pre.events[0] + reads),
        smem: g2s_next_smem(&ctx.s, m, &ctx.inp, ctx.ctx0(), ctx.mem, pre.smem, ld),
        smem_ideal: g2s_next_smem_ideal(
            &ctx.s,
            m,
            &ctx.inp,
            ctx.ctx0(),
            ctx.mem,
            pre.smem_ideal,
            pre.global_ideal,
            ld,
        ),
        smem_last_write: g2s_rem0_last_write(pre, ld),
        smem_last_reads: g2s_rem0_last_reads(pre, ld),
        smem_tma_sync: g2s_rem0_tma_sync(pre, ld),
        smem_unpublished_generic: g2s_rem0_unpub(pre, ld),
        barriers: pre.barriers.insert(fm, next_b),
        pending_loads: pre.pending_loads.remove(idx),
        ..pre
    };
    assert forall|ei: int| 0 <= ei < elems implies #[trigger] g2s_complete_elem_ok(
        ctx,
        pre,
        post,
        idx,
        reads,
        ei,
    ) by {
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
        let e = reads[ei];
        assert(e.step_index == pre.events[0].len() + ei as nat && e.pc == ld.issue_pc && !e.is_write
            && e.addr == ga && e.width == 2 && e.bytes.len() == 2 && e.bytes[0] == ctx.mem[ga]
            && e.bytes[1] == ctx.mem[ga + 1]);
    };
    let b = m.buf_id;
    assert forall|ri: int| 0 <= ri < reads.len() implies {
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
    } by {
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ri);
        assert(verikernel_model::effects::element::width(Storage::Bf16) == 2nat);
        assert(inside(buffer_shape(&ctx.s, &ctx.inp, b as int), pos));
        assert(event_at(&ctx.s, &ctx.inp, ctx.ctx0(), reads[ri], b, pos));
    };
    lemma_pack_tma_service_rem0(ctx, pre, post, idx, reads);
    (post, reads)
}

} // verus!
