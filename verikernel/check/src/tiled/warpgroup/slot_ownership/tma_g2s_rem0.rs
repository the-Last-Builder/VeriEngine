//! Async TMA G2S `rem == 0` tile loading, disjoint-tile framing, and producer
//! read-event validity (`lemma_tma_service_rem0_tile`) (`<= 6` args/fn).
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
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::launch::placement;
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

/// Establish `post.smem.dom().contains(a)` for every byte in the completed G2S load span.
proof fn lemma_rem0_span_in_dom(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (nat, bool, nat))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        exists|reads: Seq<MemoryEvent>| #[trigger]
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
            let (si, is_a, ep) = res;
            let lay = plan.layout;
            let ld = pre.pending_loads[idx];
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            &&& si < lay.stages as nat && ep == ld.generation && ld.mbar_addr == fm
            &&& is_a == (ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si))
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int) ==> {
                    &&& #[trigger] post.smem.dom().contains(a)
                    &&& !post.smem_unpublished_generic.dom().contains(a)
                    &&& !post.smem_last_write.dom().contains(a)
                    &&& post.smem_tma_sync.get(a) == Some((fm, ep))
                })
        }),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    let (si, is_a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_g2s_self_slot_disjoint(ctx, plan, si);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let reads = choose|reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            ld.remaining_bytes as u32,
            reads,
        );
    lemma_unpack_tma_service_smem_meta(ctx, pre, post, idx, reads);
    lemma_unpack_tma_service_rem0(ctx, pre, post, idx, reads);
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
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let k = ep * stgs + si;
    lemma_tma_2d_box_in_bounds(
        dim0,
        lay.k_val as int,
        (k as int) * (lay.tile_k as int),
        row_c,
        lay.tile_k,
        rows,
    );
    let elems = (rows as nat) * (lay.tile_k as nat);
    assert(tma_box_elements(m.box_dims@, m.elem_strides@) == elems);
    assert forall|a: int| ld.smem_addr <= a < ld.smem_addr + (ld.total_bytes as int) implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& !post.smem_unpublished_generic.dom().contains(a)
        &&& !post.smem_last_write.dom().contains(a)
        &&& post.smem_tma_sync.get(a) == Some((ld.mbar_addr, ld.generation))
    } by {
        assert(post.smem_tma_sync.dom().contains(a) && post.smem_tma_sync[a] == (
            ld.mbar_addr,
            ld.generation,
        ));
        lemma_tma_swizzle_block128_bijection(sw, ld.smem_addr, ld.total_bytes as int, a);
        let lin = tma_swizzle_addr(a, sw);
        let ei = (lin - ld.smem_addr) / 2;
        let off = (lin - ld.smem_addr) % 2;
        lemma_fundamental_div_mod(lin - ld.smem_addr, 2);
        lemma_mod_bound(lin - ld.smem_addr, 2);
        lemma_fundamental_div_mod(ld.smem_addr, 128);
        assert(0 <= ei < elems && (ld.smem_addr + ei * 2) % 2 == 0) by (nonlinear_arith)
            requires
                ld.smem_addr <= lin < ld.smem_addr + (ld.total_bytes as int),
                ld.total_bytes as int == 2 * (rows as int) * (lay.tile_k as int),
                elems == (rows as nat) * (lay.tile_k as nat),
                lin - ld.smem_addr == 2 * ei + off,
                0 <= off < 2,
                ld.smem_addr == 128 * (ld.smem_addr / 128),
        ;
        lemma_tma_swizzle_block128_bijection(
            sw,
            ld.smem_addr,
            ld.total_bytes as int,
            ld.smem_addr + ei * 2,
        );
        let phys = tma_swizzle_addr(ld.smem_addr + ei * 2, sw);
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        assert(inside(buffer_shape(&ctx.s, &ctx.inp, buf as int), pos));
        assert(post.smem.dom().contains(phys) && post.smem.dom().contains(phys + 1));
        if off == 0 {
            assert(phys == a);
        } else {
            assert(phys + 1 == tma_swizzle_addr(ld.smem_addr + ei * 2 + 1, sw));
            assert(phys + 1 == a);
        }
    };
    (si, is_a, ep)
}

/// Establish cell-level bytes and ideal values for `wg_tile_a_loaded` / `wg_tile_b_loaded`.
proof fn lemma_rem0_loaded_tile(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (nat, bool, nat))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        exists|reads: Seq<MemoryEvent>| #[trigger]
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
            let (si, is_a, ep) = res;
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            let ld = pre.pending_loads[idx];
            let k = ep * stgs + si;
            &&& si < stgs && ep == ld.generation
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& is_a == (ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si))
            &&& if is_a {
                wg_tile_a_loaded(ctx, plan, k, post)
            } else {
                wg_tile_b_loaded(ctx, plan, k, post)
            }
        }),
{
    hide(tma_swizzle_addr);
    hide(cell_ideal_value);
    hide(tma_global_pos);
    hide(buffer_shape);
    lemma_wg_n_threads(ctx, plan);
    let (si0, is_a0, ep0) = lemma_rem0_span_in_dom(ctx, plan, pre, post, g, idx);
    let (si, is_a, ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_g2s_self_slot_disjoint(ctx, plan, si);
    assert(si == si0 && is_a == is_a0 && ep == ep0) by {
        if si != si0 {
            lemma_g2s_other_slot_disjoint(ctx, plan, si, si0);
        }
    };
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let reads = choose|reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            ld.remaining_bytes as u32,
            reads,
        );
    lemma_unpack_tma_service_rem0(ctx, pre, post, idx, reads);
    assert(pre.threads[0].mem == ctx.mem) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    };
    let k = ep * stgs + si;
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
    let tk = lay.tile_k as int;
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    lemma_tma_2d_box_in_bounds(dim0, lay.k_val as int, (k as int) * tk, row_c, lay.tile_k, rows);
    lemma_fundamental_div_mod_converse(k as int, stgs as int, ep as int, si as int);
    lemma_fundamental_div_mod(ld.smem_addr, 128);
    assert forall|r: int, kk: int| 0 <= r < (rows as int) && 0 <= kk < tk implies {
        let pos = seq![row_c + r, (k as int) * tk + kk];
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
        let phys = #[trigger] tma_swizzle_addr(ld.smem_addr + (r * tk + kk) * 2, sw);
        &&& ld.smem_addr <= phys && phys + 2 <= ld.smem_addr + (ld.total_bytes as int)
        &&& phys % 2 == 0
        &&& post.smem.get(phys) == Some(ctx.mem[ga])
        &&& post.smem.get(phys + 1) == Some(ctx.mem[ga + 1])
        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
            Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, ctx.mem, ga))),
        )
    } by {
        let ei = r * tk + kk;
        assert(0 <= ei < (rows as int) * tk) by (nonlinear_arith)
            requires
                0 <= r < rows as int,
                0 <= kk < tk,
                ei == r * tk + kk,
        ;
        lemma_fundamental_div_mod_converse(ei, tk, r, kk);
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
        assert(pos =~= seq![row_c + r, (k as int) * tk + kk]);
        assert(inside(buffer_shape(&ctx.s, &ctx.inp, buf as int), pos));
        lemma_tma_swizzle_block128_bijection(
            sw,
            ld.smem_addr,
            ld.total_bytes as int,
            ld.smem_addr + ei * 2,
        );
        lemma_buf_disjoint_from_global_ideal(ctx, plan, pre, g, buf, pos);
    };
    if is_a {
        reveal(wg_tile_a_loaded);
    } else {
        reveal(wg_tile_b_loaded);
    }
    (si, is_a, ep)
}

/// Preserve all disjoint previously-loaded A/B tiles across a `rem == 0` TMA service step.
proof fn lemma_rem0_disjoint_tiles(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        exists|reads: Seq<MemoryEvent>| #[trigger]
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
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            let ld = pre.pending_loads[idx];
            &&& (forall|k_o: nat|
                ld.smem_addr != lay.slot_a_addr(&ctx.l, ctx.place(), k_o % stgs)
                    && #[trigger] wg_tile_a_loaded(ctx, plan, k_o, pre) ==> wg_tile_a_loaded(
                    ctx,
                    plan,
                    k_o,
                    post,
                ))
            &&& (forall|k_o: nat|
                ld.smem_addr != lay.slot_b_addr(&ctx.l, ctx.place(), k_o % stgs)
                    && #[trigger] wg_tile_b_loaded(ctx, plan, k_o, pre) ==> wg_tile_b_loaded(
                    ctx,
                    plan,
                    k_o,
                    post,
                ))
        }),
{
    hide(tma_swizzle_addr);
    let (si, is_a, _ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    let reads = choose|reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            ld.remaining_bytes as u32,
            reads,
        );
    lemma_unpack_tma_service_smem_meta(ctx, pre, post, idx, reads);
    assert forall|k_o: nat|
        ld.smem_addr != lay.slot_a_addr(&ctx.l, ctx.place(), k_o % stgs)
            && #[trigger] wg_tile_a_loaded(ctx, plan, k_o, pre) implies wg_tile_a_loaded(
        ctx,
        plan,
        k_o,
        post,
    ) by {
        reveal(wg_tile_a_loaded);
        let so = k_o % stgs;
        lemma_mod_bound(k_o as int, stgs as int);
        if so == si {
            lemma_g2s_self_slot_disjoint(ctx, plan, si);
        } else {
            lemma_g2s_other_slot_disjoint(ctx, plan, si, so);
        }
        assert(!is_a || so != si);
        let sa_o = lay.slot_a_addr(&ctx.l, ctx.place(), so);
        assert forall|a: int| sa_o <= a < sa_o + (lay.a_bytes as int) implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& !post.smem_last_write.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
        } by {
            let _ = (
                post.smem.dom().contains(a),
                post.smem_last_write.dom().contains(a),
                post.smem_unpublished_generic.dom().contains(a),
                post.smem_tma_sync.dom().contains(a),
            );
            if post.smem_tma_sync.dom().contains(a) {
                assert(post.smem_tma_sync[a] == pre.smem_tma_sync[a]);
            }
        };
        assert forall|r: int, kk: int|
            0 <= r < (lay.tile_m as int) && 0 <= kk < (lay.tile_k as int) implies {
            let phys = #[trigger] tma_swizzle_addr(
                lay.slot_a_addr(&ctx.l, ctx.place(), so) + (r * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_a,
            );
            post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1) == pre.smem.get(
                phys + 1,
            ) && post.smem_ideal.get(phys) == pre.smem_ideal.get(phys)
        } by {
            let phys = tma_swizzle_addr(
                lay.slot_a_addr(&ctx.l, ctx.place(), so) + (r * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_a,
            );
            let _ = (post.smem.dom().contains(phys), post.smem.dom().contains(phys + 1));
            let _ = post.smem_ideal.dom().contains(phys);
        };
    };
    assert forall|k_o: nat|
        ld.smem_addr != lay.slot_b_addr(&ctx.l, ctx.place(), k_o % stgs)
            && #[trigger] wg_tile_b_loaded(ctx, plan, k_o, pre) implies wg_tile_b_loaded(
        ctx,
        plan,
        k_o,
        post,
    ) by {
        reveal(wg_tile_b_loaded);
        let so = k_o % stgs;
        lemma_mod_bound(k_o as int, stgs as int);
        if so == si {
            lemma_g2s_self_slot_disjoint(ctx, plan, si);
        } else {
            lemma_g2s_other_slot_disjoint(ctx, plan, si, so);
        }
        assert(is_a || so != si);
        let sb_o = lay.slot_b_addr(&ctx.l, ctx.place(), so);
        assert forall|a: int| sb_o <= a < sb_o + (lay.b_bytes as int) implies {
            &&& #[trigger] post.smem.dom().contains(a)
            &&& !post.smem_last_write.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
        } by {
            let _ = (
                post.smem.dom().contains(a),
                post.smem_last_write.dom().contains(a),
                post.smem_unpublished_generic.dom().contains(a),
                post.smem_tma_sync.dom().contains(a),
            );
            if post.smem_tma_sync.dom().contains(a) {
                assert(post.smem_tma_sync[a] == pre.smem_tma_sync[a]);
            }
        };
        assert forall|c: int, kk: int|
            0 <= c < (lay.tile_n as int) && 0 <= kk < (lay.tile_k as int) implies {
            let phys = #[trigger] tma_swizzle_addr(
                lay.slot_b_addr(&ctx.l, ctx.place(), so) + (c * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_b,
            );
            post.smem.get(phys) == pre.smem.get(phys) && post.smem.get(phys + 1) == pre.smem.get(
                phys + 1,
            ) && post.smem_ideal.get(phys) == pre.smem_ideal.get(phys)
        } by {
            let phys = tma_swizzle_addr(
                lay.slot_b_addr(&ctx.l, ctx.place(), so) + (c * (lay.tile_k as int) + kk) * 2,
                lay.swizzle_b,
            );
            let _ = (post.smem.dom().contains(phys), post.smem.dom().contains(phys + 1));
            let _ = post.smem_ideal.dom().contains(phys);
        };
    };
}

/// Preserve producer read-event validity (`post.events[0]`) across a `rem == 0` TMA service step.
proof fn lemma_rem0_events_valid(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        exists|reads: Seq<MemoryEvent>| #[trigger]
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
        forall|i: int|
            0 <= i < post.events[0].len() ==> {
                let e = #[trigger] post.events[0][i];
                &&& valid_event_data(e) && !e.is_write
                &&& exists|rb: u32, rp: Shape|
                    rb != plan.layout.out_buf && readable_buffer(&ctx.s, rb as int)
                        && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
            },
{
    hide(tma_global_pos);
    hide(buffer_shape);
    let (_si, is_a, _ep) = lemma_g2s_load_facts(ctx, plan, pre, g, idx);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let ld = pre.pending_loads[idx];
    let reads = choose|reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members,
            pre,
            post,
            idx,
            ld.remaining_bytes as u32,
            reads,
        );
    lemma_unpack_tma_service_rem0(ctx, pre, post, idx, reads);
    assert(pre.threads[0].mem == ctx.mem && 0 < pre.events.len()) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    };
    let buf = if is_a {
        lay.lhs_buf
    } else {
        lay.rhs_buf
    };
    let m = ctx.l.tensor_maps@[ld.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf as int);
    assert(element::width(Storage::Bf16) == 2nat);
    assert forall|i: int| 0 <= i < post.events[0].len() implies {
        let e = #[trigger] post.events[0][i];
        &&& valid_event_data(e) && !e.is_write
        &&& exists|rb: u32, rp: Shape|
            rb != lay.out_buf && readable_buffer(&ctx.s, rb as int) && #[trigger] event_at(
                &ctx.s,
                &ctx.inp,
                ctx.ctx0(),
                e,
                rb,
                rp,
            )
    } by {
        if i < pre.events[0].len() {
            reveal(wg_cta_inv);
            reveal(wg_epi_inv);
            assert(post.events[0][i] == pre.events[0][i]);
        } else {
            let e = reads[i - pre.events[0].len()];
            let ei = choose|ei: int|
                0 <= ei < elems && inside(
                    sh,
                    #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                ) && event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.ctx0(),
                    e,
                    buf,
                    tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei),
                );
            let pos = tma_global_pos(m.box_dims@, m.elem_strides@, ld.coords, ei);
            lemma_buf_disjoint_from_global_ideal(ctx, plan, pre, g, buf, pos);
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
            assert(e.addr == ga && e.width == 2nat && e.bytes.len() == 2);
            assert(e.bytes[0] == ctx.mem[ga] && e.bytes[1] == ctx.mem[ga + 1]);
            assert(verikernel_model::spec_mem_well_formed(ctx.mem)) by {
                reveal(wg_cta_inv);
                reveal(wg_prologue_inv);
                assert(verikernel_model::spec_state_well_formed(pre.threads[0]));
            };
            reveal_with_fuel(spec_bytes_initialized, 3);
            assert(0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256);
            assert(event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, buf, pos));
        }
    };
}

/// Combined `rem == 0` tile, disjoint-tile framing, and producer read-event preservation.
pub proof fn lemma_tma_service_rem0_tile(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (nat, bool, nat))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
        exists|reads: Seq<MemoryEvent>| #[trigger]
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
            let (si, is_a, ep) = res;
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            let ld = pre.pending_loads[idx];
            let k = ep * stgs + si;
            &&& si < stgs && ep == ld.generation
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& is_a == (ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si))
            &&& (if is_a {
                wg_tile_a_loaded(ctx, plan, k, post)
            } else {
                wg_tile_b_loaded(ctx, plan, k, post)
            })
            &&& (forall|k_o: nat|
                ld.smem_addr != lay.slot_a_addr(&ctx.l, ctx.place(), k_o % stgs)
                    && #[trigger] wg_tile_a_loaded(ctx, plan, k_o, pre) ==> wg_tile_a_loaded(
                    ctx,
                    plan,
                    k_o,
                    post,
                ))
            &&& (forall|k_o: nat|
                ld.smem_addr != lay.slot_b_addr(&ctx.l, ctx.place(), k_o % stgs)
                    && #[trigger] wg_tile_b_loaded(ctx, plan, k_o, pre) ==> wg_tile_b_loaded(
                    ctx,
                    plan,
                    k_o,
                    post,
                ))
            &&& (forall|i: int|
                0 <= i < post.events[0].len() ==> {
                    let e = #[trigger] post.events[0][i];
                    &&& valid_event_data(e) && !e.is_write
                    &&& exists|rb: u32, rp: Shape|
                        rb != lay.out_buf && readable_buffer(&ctx.s, rb as int)
                            && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.ctx0(), e, rb, rp)
                })
        }),
{
    let res = lemma_rem0_loaded_tile(ctx, plan, pre, post, g, idx);
    lemma_rem0_disjoint_tiles(ctx, plan, pre, post, g, idx);
    lemma_rem0_events_valid(ctx, plan, pre, post, g, idx);
    res
}

} // verus!
