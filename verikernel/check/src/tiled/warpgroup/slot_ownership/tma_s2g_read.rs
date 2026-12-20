//! Async TMA S2G Phase-1 shared-memory snapshot preservation and step-existence
//! (`lemma_s2g_issued_all_warps_done`, `lemma_epi_tma_read_impl`,
//! `lemma_pending_store_can_read_impl`).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::producer_frame::pcs_facts::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::frame_helpers::*;
use super::tma_helpers::*;
use crate::tiled::contraction_eval::contraction_exact_cut;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verikernel_model::spec_bytes_initialized;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::buffer_dtype_at;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Per-element S2G Phase-1 snapshot condition (single-predicate trigger avoids `(sb[k], si[k])` mismatch).
spec fn s2g_read_elem_ok(
    l: &CoreLaunch,
    pre: CtaState,
    idx: int,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
    k: int,
) -> bool {
    let st = pre.pending_stores[idx];
    let m = l.tensor_maps@[st.map_id as int];
    let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
    &&& st.smem_addr <= phys && phys + 2 <= st.smem_addr + st.total_bytes
    &&& spec_bytes_initialized(pre.smem, phys, 2)
    &&& sb[k].len() == 2 && sb[k][0] == pre.smem[phys] && sb[k][1] == pre.smem[phys + 1]
    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(si[k])
}

/// Isolated `cta_step_tma_store_read` unpacker (zero `wg_*_inv` in scope).
proof fn lemma_unpack_s2g_read(
    s: &OpSpec,
    l: &CoreLaunch,
    pre: CtaState,
    post: CtaState,
    idx: int,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        cta_step_tma_store_read(s, l, pre, post, idx, sb, si),
        0 <= idx < pre.pending_stores.len(),
        (pre.pending_stores[idx].map_id as int) < l.tensor_maps@.len(),
        buffer_dtype_at(s, l.tensor_maps@[pre.pending_stores[idx].map_id as int].buf_id as int)
            == Storage::Bf16,
    ensures
        ({
            let st = pre.pending_stores[idx];
            let m = l.tensor_maps@[st.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& !st.smem_read_done
            &&& sb.len() == elems && si.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> #[trigger] s2g_read_elem_ok(l, pre, idx, sb, si, k))
            &&& post == (CtaState {
                pending_stores: pre.pending_stores.update(
                    idx,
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
{
    hide(tma_swizzle_addr);
    broadcast use super::tma_helpers::axiom_seq_new_2;

    reveal(cta_step_tma_store_read);
    assert(verikernel_model::effects::element::width(Storage::Bf16) == 2nat);
    let st = pre.pending_stores[idx];
    let m = l.tensor_maps@[st.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert forall|k: int| 0 <= k < elems implies #[trigger] s2g_read_elem_ok(
        l,
        pre,
        idx,
        sb,
        si,
        k,
    ) by {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        let _ = (sb[k], si[k]);
        assert(sb[k] == Seq::new(2, |j: int| pre.smem[phys + j]));
        assert(sb[k][0] == pre.smem[phys] && sb[k][1] == pre.smem[phys + 1]);
    };
}

/// Isolated `cta_step_tma_store_read` packer (exact `Seq::new` congruence, zero `broadcast use`).
proof fn lemma_pack_s2g_read(
    s: &OpSpec,
    l: &CoreLaunch,
    pre: CtaState,
    post: CtaState,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        pre.pending_stores.len() == 1,
        !pre.pending_stores[0].smem_read_done,
        (pre.pending_stores[0].map_id as int) < l.tensor_maps@.len(),
        ({
            let st = pre.pending_stores[0];
            let m = l.tensor_maps@[st.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& buffer_dtype_at(s, m.buf_id as int) == Storage::Bf16
            &&& sb.len() == elems && si.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> #[trigger] s2g_read_elem_ok(l, pre, 0, sb, si, k))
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
        cta_step_tma_store_read(s, l, pre, post, 0, sb, si),
{
    hide(tma_swizzle_addr);
    broadcast use super::tma_helpers::axiom_seq_new_2;

    reveal(cta_step_tma_store_read);
    let st = pre.pending_stores[0];
    let m = l.tensor_maps@[st.map_id as int];
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    let w = verikernel_model::effects::element::width(Storage::Bf16);
    assert(w == 2nat);
    assert forall|k: int| 0 <= k < elems implies {
        let phys = #[trigger] tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
        st.smem_addr <= phys && phys + w <= st.smem_addr + st.total_bytes && spec_bytes_initialized(
            pre.smem,
            phys,
            w,
        )
    } by {
        assert(s2g_read_elem_ok(l, pre, 0, sb, si, k));
    };
    assert forall|k: int| 0 <= k < elems implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
        (#[trigger] sb[k]) == seq![pre.smem[phys], pre.smem[phys + 1]]
    } by {
        let phys = tma_swizzle_addr(st.smem_addr + k * 2, m.swizzle);
        assert(s2g_read_elem_ok(l, pre, 0, sb, si, k));
        assert(sb[k] =~= seq![pre.smem[phys], pre.smem[phys + 1]]);
    };
    assert forall|k: int| 0 <= k < elems implies {
        let phys = tma_swizzle_addr(st.smem_addr + k * (w as int), m.swizzle);
        smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(#[trigger] si[k])
    } by {
        assert(s2g_read_elem_ok(l, pre, 0, sb, si, k));
    };
}

/// When `st.pending_stores.len() > 0` under `wg_cta_inv`, every consumer warp
/// has completed all `stmatrix` chunks (`warps_done[cw] == tile_n / 16`).
pub proof fn lemma_s2g_issued_all_warps_done(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        st.pending_stores.len() > 0,
    ensures
        g.bar_done,
        plan.epilogue is TmaStoreS2g,
        g.epi.s2g_issued && !g.epi.s2g_retired,
        st.pending_stores.len() == 1,
        forall|cw: int|
            0 <= cw < 4 * (plan.layout.cons_wgs as int) ==> (#[trigger] g.epi.warps_done[cw]) == (
            plan.layout.tile_n as nat) / 16,
{
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_epi_pc_facts(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let cth = lay.cons_threads();
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g {
            epi_bar_region,
            stmatrix_sites,
            arr_pc,
            wait_pc,
            wait_bra_pc,
            s2g_pc,
            ..
        } => {
            assert(g.bar_done && g.epi.s2g_issued && !g.epi.s2g_retired && st.pending_stores.len()
                == 1);
            assert(st.threads[128].pc > s2g_pc && st.threads[128].pc <= plan.pcs.ret_pc);
            assert(wg_passed_wait(
                ctx.lines(),
                wait_pc,
                wait_bra_pc,
                plan.pcs.ret_pc,
                st.threads[128],
            ));
            let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
            assert(st.barriers[eb].generation == 1);
            assert(wg_count_false(g.epi.epi_arrived) == 0);
            lemma_wg_count_false_zero_all_true(g.epi.epi_arrived);
            assert forall|cw: int| 0 <= cw < 4 * (lay.cons_wgs as int) implies (
            #[trigger] g.epi.warps_done[cw]) == (lay.tile_n as nat) / 16 by {
                let ct = 32 * cw;
                assert(0 <= ct < cth) by (nonlinear_arith)
                    requires
                        0 <= cw < 4 * (lay.cons_wgs as int),
                        ct == 32 * cw,
                        cth == (lay.cons_wgs as nat) * 128,
                ;
                assert(g.epi.epi_arrived[ct]);
                let _ = st.threads[128 + ct];
                assert(st.threads[128 + 32 * cw + 0].pc > arr_pc);
                assert(stmatrix_sites@.len() == (lay.tile_n as nat) / 16);
                let wd = g.epi.warps_done[cw];
                if wd < stmatrix_sites@.len() {
                    let _ = stmatrix_sites@[wd as int];
                    assert(st.threads[128 + 32 * cw + 0].pc > stmatrix_sites@[wd as int].pc);
                }
            };
        },
    }
}

/// Isolated `TmaStoreS2g` box & dtype facts (avoids revealing `wg_plan_valid` inside step proofs).
proof fn lemma_s2g_box_facts(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let lay = plan.layout;
            let c_map_id = plan.epilogue->TmaStoreS2g_c_map_id;
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            &&& (c_map_id as int) < ctx.l.tensor_maps@.len()
            &&& ctx.l.tensor_maps@[c_map_id as int].buf_id == lay.out_buf
            &&& ctx.l.tensor_maps@[c_map_id as int].swizzle == epi_swizzle
            &&& ctx.l.tensor_maps@[c_map_id as int].box_dims@ == seq![lay.tile_n, lay.tile_m]
            &&& ctx.l.tensor_maps@[c_map_id as int].elem_strides@ == seq![1u32, 1u32]
            &&& buffer_dtype_at(&ctx.s, lay.out_buf as int) == Storage::Bf16
            &&& lay.out_dtype is Bf16
            &&& tma_box_elements(seq![lay.tile_n, lay.tile_m], seq![1u32, 1u32]) == (
            lay.tile_m as nat) * (lay.tile_n as nat)
            &&& lay.tile_m == 64 * lay.cons_wgs && (lay.tile_n == 32 || lay.tile_n == 64)
            &&& lay.cons_wgs >= 1
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_prelude_valid);
    reveal(crate::tiled::contraction_eval::ContractionSpec::valid);
    reveal(super::super::sym::WgEvalEnv::valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    assert(lay.tile_m as int <= lay.m_val as int && lay.tile_n as int <= lay.n_val as int)
        by (nonlinear_arith)
        requires
            ((ctx.ctx0().coords.cta_y as int) + 1) * (lay.tile_m as int) <= (lay.m_val as int),
            ((ctx.ctx0().coords.cta_x as int) + 1) * (lay.tile_n as int) <= (lay.n_val as int),
            ctx.ctx0().coords.cta_y >= 0,
            ctx.ctx0().coords.cta_x >= 0,
            lay.tile_m >= 64,
            lay.tile_n >= 32,
    ;
    lemma_tma_2d_box_in_bounds(lay.m_val as int, lay.n_val as int, 0, 0, lay.tile_n, lay.tile_m);
}

/// Isolated `wg_epi_inv` preservation across `cta_step_tma_store_read` (no `cta_step_*` reveal).
proof fn lemma_s2g_read_epi_inv(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_epi_inv(ctx, plan, pre, g),
        g.bar_done && plan.epilogue is TmaStoreS2g && pre.pending_stores.len() == 1,
        forall|cw: int|
            0 <= cw < 4 * (plan.layout.cons_wgs as int) ==> (#[trigger] g.epi.warps_done[cw]) == (
            plan.layout.tile_n as nat) / 16,
        ({
            let lay = plan.layout;
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            plan.epilogue->TmaStoreS2g_epi_off as int);
            let esw = plan.epilogue->TmaStoreS2g_epi_swizzle;
            let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
            let sb = post.pending_stores[0].snapshot_bytes;
            let si = post.pending_stores[0].snapshot_ideals;
            &&& post == (CtaState {
                pending_stores: pre.pending_stores.update(
                    0,
                    PendingTmaStore {
                        smem_read_done: true,
                        snapshot_bytes: sb,
                        snapshot_ideals: si,
                        ..pre.pending_stores[0]
                    },
                ),
                ..pre
            })
            &&& sb.len() == elems && si.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> {
                    let phys = tma_swizzle_addr(eaddr + k * 2, esw);
                    &&& (#[trigger] sb[k]).len() == 2
                    &&& sb[k][0] == pre.smem[phys] && sb[k][1] == pre.smem[phys + 1]
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(
                        #[trigger] si[k],
                    )
                })
        }),
    ensures
        wg_epi_inv(
            ctx,
            plan,
            post,
            WgGhost { epi: EpiGhost { s2g_read_done: true, ..g.epi }, ..g },
        ),
{
    hide(tma_swizzle_addr);
    hide(contraction_exact_cut);
    hide(wg_out_bytes_ok);
    lemma_wg_n_threads(ctx, plan);
    lemma_s2g_box_facts(ctx, plan);
    reveal(wg_epi_inv);
    reveal(spec_smem_write_observed);
    let lay = plan.layout;
    let tn = lay.tile_n as int;
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
    plan.epilogue->TmaStoreS2g_epi_off as int);
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    let esw = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let sb = post.pending_stores[0].snapshot_bytes;
    let si = post.pending_stores[0].snapshot_ideals;
    let eb = region_base_addr(
        &ctx.l,
        ctx.place(),
        plan.epilogue->TmaStoreS2g_epi_bar_region,
    )->Some_0;
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int)
            && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a];
        128 <= (o as int) < ctx.n_threads() && !g.epi.fenced[(o as int) - 128]
            && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(post, o as int, a)
    } by {
        let _ = pre.smem_tma_sync.dom().contains(a);
    };
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_reads.dom().contains(
            a,
        ) implies false by {
        let _ = pre.smem_tma_sync.dom().contains(a);
    };
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int) && #[trigger] post.smem_last_write.dom().contains(
            a,
        ) implies {
        let (w, clk) = post.smem_last_write[a];
        128 <= (w as int) < ctx.n_threads() && clk <= post.vclock[w as int][w as int] && (
        g.epi.epi_arrived[(w as int) - 128] ==> post.barrier_phase_vclock.dom().contains((eb, 0nat))
            && clk <= post.barrier_phase_vclock[(eb, 0nat)][w as int])
    } by {
        let _ = pre.smem_tma_sync.dom().contains(a);
    };
    assert forall|k: int|
        #![trigger post.pending_stores[0].snapshot_bytes[k]]
        #![trigger post.pending_stores[0].snapshot_ideals[k]]
        0 <= k < elems implies {
        let (r_loc, c_loc) = (k / tn, k % tn);
        let (row, col) = (
            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + r_loc,
            (ctx.ctx0().coords.cta_x as int) * tn + c_loc,
        );
        &&& wg_out_bytes_ok(ctx, plan, row, col, post.pending_stores[0].snapshot_bytes[k])
        &&& post.pending_stores[0].snapshot_ideals[k] == contraction_exact_cut(
            &ctx.inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            Seq::empty(),
            row,
            col,
            lay.k_val as nat,
        )
    } by {
        let r_loc = k / tn;
        let c_loc = k % tn;
        lemma_fundamental_div_mod(k, tn);
        lemma_mod_bound(k, tn);
        assert(0 <= r_loc < lay.tile_m as int) by (nonlinear_arith)
            requires
                0 <= k < (lay.tile_m as int) * tn,
                k == tn * r_loc + c_loc,
                0 <= c_loc < tn,
                tn > 0,
        ;
        assert(0 <= r_loc / 16 < 4 * (lay.cons_wgs as int) && c_loc / 16 < tn / 16)
            by (nonlinear_arith)
            requires
                0 <= r_loc < 64 * (lay.cons_wgs as int),
                0 <= c_loc < tn,
                tn == 32 || tn == 64,
        ;
        let phys = tma_swizzle_addr(eaddr + (r_loc * tn + c_loc) * 2, esw);
        assert(eaddr + k * 2 == eaddr + (r_loc * tn + c_loc) * 2);
        assert((c_loc / 16) < g.epi.warps_done[r_loc / 16]);
        let _ = (sb[k], si[k]);
        assert(sb[k] =~= seq![pre.smem[phys], pre.smem[phys + 1]]);
    };
}

/// Async TMA S2G Phase-1 shared-memory read snapshot preserves `wg_cta_inv`.
pub proof fn lemma_epi_tma_read_impl(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
            cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    let (sb, si) = choose|sb: Seq<Seq<int>>, si: Seq<Cut>|
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
    assert(0 <= idx < pre.pending_stores.len()) by {
        reveal(cta_step_tma_store_read);
    };
    lemma_s2g_issued_all_warps_done(ctx, plan, pre, g);
    lemma_s2g_box_facts(ctx, plan);
    lemma_wg_n_threads(ctx, plan);
    assert(idx == 0 && pre.pending_stores[0].map_id == plan.epilogue->TmaStoreS2g_c_map_id
        && pre.pending_stores[0].smem_addr == region_base_addr(
        &ctx.l,
        ctx.place(),
        plan.layout.arena_region,
    )->Some_0 + (plan.epilogue->TmaStoreS2g_epi_off as int)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
    };
    lemma_unpack_s2g_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
    let lay = plan.layout;
    let g2 = WgGhost { epi: EpiGhost { s2g_read_done: true, ..g.epi }, ..g };
    reveal(wg_cta_inv);
    assert(wg_prologue_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        lemma_wg_barrier_vis_frame(pre, post, ctx.n_threads());
    };
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_slots_inv(ctx, plan, post, g2)) by {
        lemma_wg_slots_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_prod_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t])
            == pre.threads[t] by {};
        let _ = pre.threads[0];
        let _ = post.threads[0];
    };
    assert(g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == lay.stages as nat) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        lemma_wg_cons_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(post.pending_stores.len() == 1 && post.pending_stores[0].smem_read_done
        && post.pending_stores[0].snapshot_bytes == sb && post.pending_stores[0].snapshot_ideals
        == si);
    assert forall|k: int| 0 <= k < (lay.tile_m as nat) * (lay.tile_n as nat) implies {
        let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
        plan.epilogue->TmaStoreS2g_epi_off as int);
        let phys = tma_swizzle_addr(eaddr + k * 2, plan.epilogue->TmaStoreS2g_epi_swizzle);
        &&& (#[trigger] post.pending_stores[0].snapshot_bytes[k]).len() == 2
        &&& post.pending_stores[0].snapshot_bytes[k][0] == pre.smem[phys]
        &&& post.pending_stores[0].snapshot_bytes[k][1] == pre.smem[phys + 1]
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys) == Some(
            post.pending_stores[0].snapshot_ideals[k],
        )
    } by {
        assert(s2g_read_elem_ok(&ctx.l, pre, 0, sb, si, k));
    };
    lemma_s2g_read_epi_inv(ctx, plan, pre, post, g);
    g2
}

/// Element-wise verification for the constructive S2G Phase-1 snapshot `(sb, si)`.
proof fn lemma_s2g_read_witness_elems(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    sb: Seq<Seq<int>>,
    si: Seq<Cut>,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        pre.pending_stores.len() == 1,
        !pre.pending_stores[0].smem_read_done,
        plan.epilogue is TmaStoreS2g,
        g.bar_done,
        g.epi.s2g_issued && !g.epi.s2g_retired,
        forall|cw: int|
            0 <= cw < 4 * (plan.layout.cons_wgs as int) ==> (#[trigger] g.epi.warps_done[cw]) == (
            plan.layout.tile_n as nat) / 16,
        ({
            let lay = plan.layout;
            let tn = lay.tile_n as int;
            let tm = lay.tile_m as int;
            let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            plan.epilogue->TmaStoreS2g_epi_off as int);
            let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
            &&& sb == Seq::new(
                elems,
                |k: int|
                    {
                        let phys = tma_swizzle_addr(eaddr + k * 2, epi_swizzle);
                        Seq::new(2, |j: int| pre.smem[phys + j])
                    },
            )
            &&& si == Seq::new(
                elems,
                |k: int|
                    {
                        let (r_loc, c_loc) = (k / tn, k % tn);
                        contraction_exact_cut(
                            &ctx.inp,
                            lay.lhs_buf as int,
                            lay.rhs_buf as int,
                            Seq::empty(),
                            (ctx.ctx0().coords.cta_y as int) * tm + r_loc,
                            (ctx.ctx0().coords.cta_x as int) * tn + c_loc,
                            lay.k_val as nat,
                        )
                    },
            )
        }),
    ensures
        ({
            let st = pre.pending_stores[0];
            let m = ctx.l.tensor_maps@[st.map_id as int];
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& (st.map_id as int) < ctx.l.tensor_maps@.len()
            &&& buffer_dtype_at(&ctx.s, m.buf_id as int) == Storage::Bf16
            &&& sb.len() == elems && si.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> #[trigger] s2g_read_elem_ok(&ctx.l, pre, 0, sb, si, k))
        }),
{
    hide(tma_swizzle_addr);
    hide(contraction_exact_cut);
    lemma_s2g_box_facts(ctx, plan);
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    let lay = plan.layout;
    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    let st = pre.pending_stores[0];
    let m = ctx.l.tensor_maps@[st.map_id as int];
    assert(st.map_id == plan.epilogue->TmaStoreS2g_c_map_id && st.smem_addr == eaddr
        && st.total_bytes == plan.epilogue->TmaStoreS2g_epi_bytes as nat && m.swizzle
        == epi_swizzle);
    assert forall|k: int| 0 <= k < elems implies #[trigger] s2g_read_elem_ok(
        &ctx.l,
        pre,
        0,
        sb,
        si,
        k,
    ) by {
        let (r_loc, c_loc) = (k / tn, k % tn);
        lemma_fundamental_div_mod(k, tn);
        lemma_mod_bound(k, tn);
        assert(0 <= r_loc < tm && k == r_loc * tn + c_loc) by (nonlinear_arith)
            requires
                0 <= k < tm * tn,
                k == tn * r_loc + c_loc,
                0 <= c_loc < tn,
                tn > 0,
        ;
        assert(0 <= r_loc / 16 < 4 * (lay.cons_wgs as int) && c_loc / 16 < tn / 16)
            by (nonlinear_arith)
            requires
                0 <= r_loc < 64 * (lay.cons_wgs as int),
                0 <= c_loc < tn,
                tn == 32 || tn == 64,
        ;
        let phys = tma_swizzle_addr(eaddr + (r_loc * tn + c_loc) * 2, epi_swizzle);
        assert(eaddr + k * 2 == eaddr + (r_loc * tn + c_loc) * 2);
        assert(c_loc / 16 < g.epi.warps_done[r_loc / 16]);
        assert(eaddr <= phys && phys + 2 <= eaddr + (st.total_bytes as int));
        assert(pre.smem.dom().contains(phys) && pre.smem.dom().contains(phys + 1));
        let bs = seq![pre.smem[phys], pre.smem[phys + 1]];
        assert(wg_out_bytes_ok(
            ctx,
            plan,
            (ctx.ctx0().coords.cta_y as int) * tm + r_loc,
            (ctx.ctx0().coords.cta_x as int) * tn + c_loc,
            bs,
        ));
        assert(bs[0] == pre.smem[phys] && bs[1] == pre.smem[phys + 1]);
        assert(0 <= pre.smem[phys] < 256 && 0 <= pre.smem[phys + 1] < 256);
        assert(sb[k].len() == 2 && sb[k][0] == pre.smem[phys] && sb[k][1] == pre.smem[phys + 1]);
        reveal_with_fuel(spec_bytes_initialized, 3);
    };
}

/// Step-existence helper for `canonical_drain`: any unread pending TMA S2G store can complete Phase 1.
pub proof fn lemma_pending_store_can_read_impl(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_stores.len(),
        !pre.pending_stores[idx].smem_read_done,
    ensures
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            res.0,
        ),
        wg_cta_inv(ctx, plan, res.0, res.1),
        res.0.pending_stores[idx].smem_read_done,
{
    lemma_s2g_issued_all_warps_done(ctx, plan, pre, g);
    lemma_s2g_box_facts(ctx, plan);
    let lay = plan.layout;
    let tn = lay.tile_n as int;
    let tm = lay.tile_m as int;
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let epi_off = plan.epilogue->TmaStoreS2g_epi_off;
    let epi_swizzle = plan.epilogue->TmaStoreS2g_epi_swizzle;
    let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (epi_off as int);
    let sb = Seq::new(
        elems,
        |k: int|
            {
                let phys = tma_swizzle_addr(eaddr + k * 2, epi_swizzle);
                Seq::new(2, |j: int| pre.smem[phys + j])
            },
    );
    let si = Seq::new(
        elems,
        |k: int|
            {
                let (r_loc, c_loc) = (k / tn, k % tn);
                contraction_exact_cut(
                    &ctx.inp,
                    lay.lhs_buf as int,
                    lay.rhs_buf as int,
                    Seq::empty(),
                    (ctx.ctx0().coords.cta_y as int) * tm + r_loc,
                    (ctx.ctx0().coords.cta_x as int) * tn + c_loc,
                    lay.k_val as nat,
                )
            },
    );
    let post = CtaState {
        pending_stores: pre.pending_stores.update(
            0,
            PendingTmaStore {
                smem_read_done: true,
                snapshot_bytes: sb,
                snapshot_ideals: si,
                ..pre.pending_stores[0]
            },
        ),
        ..pre
    };
    lemma_s2g_read_witness_elems(ctx, plan, pre, g, sb, si);
    lemma_pack_s2g_read(&ctx.s, &ctx.l, pre, post, sb, si);
    let g2 = lemma_epi_tma_read_impl(ctx, plan, pre, post, g, 0);
    assert(idx == 0);
    assert(cta_step(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.svc,
        ctx.c,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        pre,
        post,
    )) by {
        reveal(cta_step);
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        assert(cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, 0, sb, si));
    };
    (post, g2)
}

} // verus!
