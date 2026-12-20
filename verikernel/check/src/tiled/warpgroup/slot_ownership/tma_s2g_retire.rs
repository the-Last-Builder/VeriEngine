//! Async TMA S2G Phase-2 global-memory retirement preservation and step-existence
//! (`lemma_epi_tma_retire_impl`, `lemma_pending_store_can_retire_impl`).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::frame_helpers::*;
use super::tma_helpers::*;
use super::tma_s2g_read::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Prefix map inserting `written[j].addr -> ideals[j]` for `0 <= j < k`.
spec fn retire_gi_prefix(written: Seq<MemoryEvent>, ideals: Seq<Cut>, k: nat) -> Map<int, Cut>
    decreases k,
{
    if k == 0 {
        Map::empty()
    } else {
        retire_gi_prefix(written, ideals, (k - 1) as nat).insert(
            written[(k - 1) as int].addr,
            ideals[(k - 1) as int],
        )
    }
}

/// Exact domain and lookup characterization of `retire_gi_prefix` when addresses are distinct.
proof fn lemma_retire_gi_prefix_props(written: Seq<MemoryEvent>, ideals: Seq<Cut>, k: nat)
    requires
        k <= written.len() && k <= ideals.len(),
        forall|i: int, j: int|
            0 <= i < k && 0 <= j < k && (#[trigger] written[i]).addr == (#[trigger] written[j]).addr
                ==> i == j,
    ensures
        ({
            let m = retire_gi_prefix(written, ideals, k);
            &&& (forall|a: int| #[trigger]
                m.dom().contains(a) <==> exists|j: int|
                    0 <= j < k && (#[trigger] written[j]).addr == a)
            &&& (forall|j: int|
                0 <= j < k ==> m.get((#[trigger] written[j]).addr) == Some(ideals[j]))
        }),
    decreases k,
{
    if k > 0 {
        lemma_retire_gi_prefix_props(written, ideals, (k - 1) as nat);
        let prev = retire_gi_prefix(written, ideals, (k - 1) as nat);
        let m = retire_gi_prefix(written, ideals, k);
        let last = (k - 1) as int;
        assert forall|a: int| #[trigger]
            m.dom().contains(a) <==> exists|j: int|
                0 <= j < k && (#[trigger] written[j]).addr == a by {
            if a == written[last].addr {
                assert(0 <= last < k);
            } else if m.dom().contains(a) {
                assert(prev.dom().contains(a));
                let j = choose|j: int| 0 <= j < last && (#[trigger] written[j]).addr == a;
                assert(0 <= j < k);
            } else if exists|j: int| 0 <= j < k && (#[trigger] written[j]).addr == a {
                let j = choose|j: int| 0 <= j < k && (#[trigger] written[j]).addr == a;
                assert(j < last);
            }
        };
        assert forall|j: int| 0 <= j < k implies m.get((#[trigger] written[j]).addr) == Some(
            ideals[j],
        ) by {
            if j < last {
                assert(written[j].addr != written[last].addr);
            }
        };
    }
}

/// Applying well-formed write events preserves `spec_mem_well_formed`.
proof fn lemma_apply_events_mem_wf(mem: Map<int, int>, events: Seq<MemoryEvent>)
    requires
        spec_mem_well_formed(mem),
        forall|k: int|
            0 <= k < events.len() && (#[trigger] events[k]).is_write ==> {
                &&& 0 <= events[k].addr && events[k].addr + (events[k].width as int)
                    <= 18446744073709551616
                &&& events[k].bytes.len() == events[k].width
                &&& forall|j: int|
                    0 <= j < events[k].width ==> 0 <= #[trigger] events[k].bytes[j] < 256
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
            &&& forall|j: int| 0 <= j < prev[k].width ==> 0 <= #[trigger] prev[k].bytes[j] < 256
        } by {
            assert(prev[k] == events[k]);
        };
        lemma_apply_events_mem_wf(mem, prev);
        let m0 = apply_events_to_mem(mem, prev);
        let e = events.last();
        assert(e == events[events.len() - 1]);
        if e.is_write {
            let m1 = apply_event_to_mem(m0, e);
            assert forall|a: int| #[trigger] m1.dom().contains(a) implies 0 <= a && a
                < 18446744073709551616 && 0 <= m1[a] && m1[a] < 256 by {
                if e.addr <= a < e.addr + (e.width as int) {
                    let _ = e.bytes[a - e.addr];
                }
            };
        }
    }
}

/// Isolated `cta_step_tma_retire` unpacker (zero `wg_*_inv` in scope).
proof fn lemma_unpack_s2g_retire(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    members: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    idx: int,
    written: Seq<MemoryEvent>,
)
    requires
        cta_step_tma_retire(s, l, inp, members, pre, post, idx, written),
    ensures
        0 <= idx < pre.pending_stores.len(),
        ({
            let st = pre.pending_stores[idx];
            let m = l.tensor_maps@[st.map_id as int];
            let b = m.buf_id;
            let d = buffer_dtype_at(s, b as int);
            let w = verikernel_model::effects::element::width(d);
            let issuer = st.issuer as int;
            let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
            &&& st.smem_read_done && st.group_id is Some
            &&& written.len() == elems
            &&& (forall|k: int|
                0 <= k < elems ==> {
                    let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
                    let ga = cell_address(s, inp, members[issuer], b, pos);
                    &&& (#[trigger] written[k]) == (MemoryEvent {
                        step_index: pre.events[issuer].len() + k as nat,
                        pc: st.issue_pc,
                        is_write: true,
                        addr: ga,
                        width: w,
                        bytes: st.snapshot_bytes[k],
                    })
                    &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
                })
            &&& (forall|a: int|
                (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) ==> (
                #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a))
            &&& post == (CtaState {
                threads: pre.threads.update(
                    issuer,
                    ThreadState {
                        mem: apply_events_to_mem(pre.threads[issuer].mem, written),
                        ..pre.threads[issuer]
                    },
                ),
                events: pre.events.update(issuer, pre.events[issuer] + written),
                pending_stores: pre.pending_stores.remove(idx),
                global_ideal: post.global_ideal,
                ..pre
            })
        }),
{
    reveal(cta_step_tma_retire);
    let st = pre.pending_stores[idx];
    let m = l.tensor_maps@[st.map_id as int];
    let b = m.buf_id;
    let d = buffer_dtype_at(s, b as int);
    let w = verikernel_model::effects::element::width(d);
    let issuer = st.issuer as int;
    let elems = tma_box_elements(m.box_dims@, m.elem_strides@);
    assert forall|k: int| 0 <= k < elems implies {
        let pos = tma_global_pos(m.box_dims@, m.elem_strides@, st.coords, k);
        let ga = cell_address(s, inp, members[issuer], b, pos);
        &&& (#[trigger] written[k]) == (MemoryEvent {
            step_index: pre.events[issuer].len() + k as nat,
            pc: st.issue_pc,
            is_write: true,
            addr: ga,
            width: w,
            bytes: st.snapshot_bytes[k],
        })
        &&& post.global_ideal.get(ga) == Some(st.snapshot_ideals[k])
    } by {
        let _ = written[k];
    };
    assert forall|a: int|
        (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) implies (
    #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a) by {
        let _ = post.global_ideal.get(a);
    };
}

/// Canonical 2D TMA S2G coordinates `[cta_x * tile_n, cta_y * tile_m]` (avoids array-literal triggers).
spec fn s2g_coords(ctx: WgCtx, lay: super::super::WgLayout) -> Seq<int> {
    seq![
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
    ]
}

/// Isolated `TmaStoreS2g` output box, address-bounds, and `members[128]` facts.
proof fn lemma_s2g_retire_static_facts(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let lay = plan.layout;
            let tm = lay.tile_m as int;
            let tn = lay.tile_n as int;
            let c0 = (ctx.ctx0().coords.cta_x as int) * tn;
            let c1 = (ctx.ctx0().coords.cta_y as int) * tm;
            let c_map_id = plan.epilogue->TmaStoreS2g_c_map_id;
            let m = ctx.l.tensor_maps@[c_map_id as int];
            &&& (c_map_id as int) < ctx.l.tensor_maps@.len()
            &&& m.buf_id == lay.out_buf
            &&& m.box_dims@ == seq![lay.tile_n, lay.tile_m]
            &&& m.elem_strides@ == seq![1u32, 1u32]
            &&& buffer_dtype_at(&ctx.s, lay.out_buf as int) == Storage::Bf16
            &&& buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) == seq![
                lay.m_val as int,
                lay.n_val as int,
            ]
            &&& ctx.members[128].params_u64 == ctx.ctx0().params_u64
            &&& 0 <= c1 && c1 + tm <= (lay.m_val as int)
            &&& 0 <= c0 && c0 + tn <= (lay.n_val as int)
            &&& (ctx.ctx0().params_u64[lay.out_buf] as int) + 2 * (lay.m_val as int) * (
            lay.n_val as int) <= 18446744073709551616
            &&& tma_box_elements(m.box_dims@, m.elem_strides@) == (lay.tile_m as nat) * (
            lay.tile_n as nat)
            &&& (forall|k: int|
                0 <= k < tm * tn ==> {
                    let pos = #[trigger] tma_global_pos(
                        m.box_dims@,
                        m.elem_strides@,
                        s2g_coords(ctx, lay),
                        k,
                    );
                    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, pos);
                    &&& pos == seq![c1 + k / tn, c0 + k % tn]
                    &&& 0 <= ga && ga + 2 <= 18446744073709551616
                })
        }),
{
    lemma_wg_n_threads(ctx, plan);
    reveal(WgCtx::wf);
    reveal(binding);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_prelude_valid);
    reveal(crate::tiled::contraction_eval::ContractionSpec::valid);
    reveal(super::super::sym::WgEvalEnv::valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_wg_plan_env_valid(ctx, plan, 128, 0);
    let lay = plan.layout;
    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
    let (c0, c1) = ((ctx.ctx0().coords.cta_x as int) * tn, (ctx.ctx0().coords.cta_y as int) * tm);
    assert(ctx.ctx0().params_u64 == ctx.base.params_u64 && ctx.members[128].params_u64
        == ctx.base.params_u64);
    assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, lay.out_buf));
    assert(verikernel_model::effects::element::width(Storage::Bf16) == 2nat);
    assert(0 <= c1 && c1 + tm <= (lay.m_val as int) && 0 <= c0 && c0 + tn <= (lay.n_val as int))
        by (nonlinear_arith)
        requires
            ctx.ctx0().coords.cta_y >= 0 && ctx.ctx0().coords.cta_x >= 0,
            tm >= 64 && tn >= 32,
            c1 == (ctx.ctx0().coords.cta_y as int) * tm,
            c0 == (ctx.ctx0().coords.cta_x as int) * tn,
            ((ctx.ctx0().coords.cta_y as int) + 1) * tm <= lay.m_val as int,
            ((ctx.ctx0().coords.cta_x as int) + 1) * tn <= lay.n_val as int,
    ;
    lemma_tma_2d_box_in_bounds(lay.m_val as int, lay.n_val as int, c0, c1, lay.tile_n, lay.tile_m);
    let m = ctx.l.tensor_maps@[plan.epilogue->TmaStoreS2g_c_map_id as int];
    let sh = seq![lay.m_val as int, lay.n_val as int];
    assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= sh);
    assert(s2g_coords(ctx, lay) =~= seq![c0, c1]);
    reveal_with_fuel(verimath_model::opspec::tensor::size, 3);
    assert(sh.skip(1) =~= seq![lay.n_val as int] && sh.skip(1).skip(1) =~= Seq::<int>::empty());
    assert(verimath_model::opspec::tensor::size(sh) == (lay.m_val as nat) * (lay.n_val as nat))
        by (nonlinear_arith)
        requires
            verimath_model::opspec::tensor::size(sh) == (lay.m_val as nat) * ((lay.n_val as nat)
                * 1nat),
    ;
    assert((ctx.ctx0().params_u64[lay.out_buf] as int) + 2 * (lay.m_val as int) * (lay.n_val as int)
        <= 18446744073709551616) by (nonlinear_arith)
        requires
            (ctx.ctx0().params_u64[lay.out_buf] as int) + (verimath_model::opspec::tensor::size(
                sh,
            ) as int) * 2 <= 18446744073709551616,
            verimath_model::opspec::tensor::size(sh) == (lay.m_val as nat) * (lay.n_val as nat),
    ;
    assert forall|k: int| 0 <= k < tm * tn implies {
        let pos = #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, s2g_coords(ctx, lay), k);
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, pos);
        &&& pos == seq![c1 + k / tn, c0 + k % tn]
        &&& 0 <= ga && ga + 2 <= 18446744073709551616
    } by {
        let (r, c) = (k / tn, k % tn);
        lemma_fundamental_div_mod(k, tn);
        lemma_mod_bound(k, tn);
        assert(0 <= r < tm) by (nonlinear_arith)
            requires
                0 <= k < tm * tn,
                k == tn * r + c,
                0 <= c < tn,
                tn > 0,
        ;
        let _ = tma_global_pos(seq![lay.tile_n, lay.tile_m], seq![1u32, 1u32], seq![c0, c1], k);
        lemma_offset_2d(lay.m_val as int, lay.n_val as int, c1 + r, c0 + c);
        assert(0 <= (c1 + r) * (lay.n_val as int) + (c0 + c) < (lay.m_val as int) * (
        lay.n_val as int)) by (nonlinear_arith)
            requires
                0 <= c1 + r < lay.m_val as int,
                0 <= c0 + c < lay.n_val as int,
        ;
    };
}

/// Isolated `wg_epi_inv` preservation across `cta_step_tma_retire` (avoids rlimit in caller).
proof fn lemma_s2g_retire_epi_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    written: Seq<MemoryEvent>,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_epi_inv(ctx, plan, pre, g),
        pre.threads.len() == ctx.n_threads() && pre.events.len() == ctx.n_threads(),
        g.bar_done && plan.epilogue is TmaStoreS2g && pre.pending_stores.len() == 1,
        pre.pending_stores[0].smem_read_done && pre.pending_stores[0].group_id is Some,
        pre.events[128].len() == 0 && pre.global_ideal == Map::<int, Cut>::empty(),
        written.len() == (plan.layout.tile_m as nat) * (plan.layout.tile_n as nat),
        post == (CtaState {
            threads: pre.threads.update(
                128,
                ThreadState {
                    mem: apply_events_to_mem(pre.threads[128].mem, written),
                    ..pre.threads[128]
                },
            ),
            events: pre.events.update(128, pre.events[128] + written),
            pending_stores: pre.pending_stores.remove(0),
            global_ideal: post.global_ideal,
            ..pre
        }),
        forall|a: int|
            (forall|k: int| 0 <= k < written.len() ==> (#[trigger] written[k]).addr != a) ==> (
            #[trigger] post.global_ideal.get(a)) == pre.global_ideal.get(a),
        forall|k: int|
            0 <= k < written.len() ==> {
                let lay = plan.layout;
                let tn = lay.tile_n as int;
                let (c0, c1) = (
                    (ctx.ctx0().coords.cta_x as int) * tn,
                    (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                );
                let (r_loc, c_loc) = (k / tn, k % tn);
                let (row, col) = (c1 + r_loc, c0 + c_loc);
                let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
                let e = #[trigger] written[k];
                &&& e.is_write && e.addr == addr && e.width == 2
                &&& wg_out_bytes_ok(ctx, plan, row, col, e.bytes)
                &&& post.global_ideal.get(addr) == Some(
                    contraction_exact_cut(
                        &ctx.inp,
                        lay.lhs_buf as int,
                        lay.rhs_buf as int,
                        Seq::empty(),
                        row,
                        col,
                        lay.k_val as nat,
                    ),
                )
            },
    ensures
        wg_epi_inv(ctx, plan, post, WgGhost { epi: EpiGhost { s2g_retired: true, ..g.epi }, ..g }),
{
    hide(tma_swizzle_addr);
    hide(contraction_exact_cut);
    hide(wg_out_bytes_ok);
    hide(wg_count_false);
    hide(wg_cell_coord);
    hide(wg_cursor_val);
    hide(wg_wait_pred);
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_epi_inv);
    reveal(spec_smem_write_observed);
    let lay = plan.layout;
    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let (c0, c1) = ((ctx.ctx0().coords.cta_x as int) * tn, (ctx.ctx0().coords.cta_y as int) * tm);
    let eaddr = crate::tiled::pipeline::sym_val::region_base_addr(
        &ctx.l,
        ctx.place(),
        lay.arena_region,
    )->Some_0 + (plan.epilogue->TmaStoreS2g_epi_off as int);
    let epi_bytes = plan.epilogue->TmaStoreS2g_epi_bytes;
    assert forall|a: int|
        eaddr <= a < eaddr + (epi_bytes as int)
            && #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a];
        spec_smem_write_observed(post, o as int, a)
    } by {
        let _ = pre.smem_tma_sync.dom().contains(a);
        assert(spec_smem_write_observed(pre, pre.smem_unpublished_generic[a] as int, a));
    };
    assert(pre.threads.len() == ctx.n_threads() && pre.events.len() == ctx.n_threads()) by {
        assert(ctx.n_threads() >= 129);
    };
    assert(g.epi.s2g_read_done && g.epi.s2g_committed);
    assert(post.events[128] =~= written && post.pending_stores.len() == 0);
    assert(written.len() == (tm * tn) as nat) by (nonlinear_arith)
        requires
            written.len() == (lay.tile_m as nat) * (lay.tile_n as nat),
            tm == lay.tile_m as int && tn == lay.tile_n as int && tm >= 0 && tn >= 0,
    ;
    assert forall|a: int| #[trigger] post.global_ideal.dom().contains(a) implies exists|
        r_loc: int,
        c_loc: int,
    |
        0 <= r_loc < tm && 0 <= c_loc < tn && a == #[trigger] wg_out_cell_addr(
            ctx,
            plan,
            r_loc,
            c_loc,
        ) by {
        assert(post.global_ideal.get(a) != pre.global_ideal.get(a));
        assert(exists|k: int| 0 <= k < written.len() && (#[trigger] written[k]).addr == a);
        let k = choose|k: int| 0 <= k < written.len() && (#[trigger] written[k]).addr == a;
        let (r_loc, c_loc) = (k / tn, k % tn);
        lemma_fundamental_div_mod(k, tn);
        lemma_mod_bound(k, tn);
        assert(0 <= r_loc < tm) by (nonlinear_arith)
            requires
                0 <= k < tm * tn,
                k == tn * r_loc + c_loc,
                0 <= c_loc < tn,
                tn > 0,
        ;
        assert(a == wg_out_cell_addr(ctx, plan, r_loc, c_loc));
    };
    assert forall|k: int| 0 <= k < elems implies {
        let (r_loc, c_loc) = (k / tn, k % tn);
        let (row, col) = (c1 + r_loc, c0 + c_loc);
        let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
        let ev = #[trigger] post.events[128][k];
        &&& ev.is_write && ev.addr == addr && ev.width == 2
        &&& wg_out_bytes_ok(ctx, plan, row, col, ev.bytes)
        &&& post.global_ideal.get(addr) == Some(
            contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            ),
        )
    } by {
        assert(post.events[128][k] == written[k]);
    };
    assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies {
        let th = post.threads[128 + ct];
        th.pc == pre.threads[128 + ct].pc && th.r == pre.threads[128 + ct].r && th.p
            == pre.threads[128 + ct].p
    } by {
        let _ = pre.threads[128 + ct];
    };
    assert forall|cw: int, lane: int|
        0 <= cw < 4 * (lay.cons_wgs as int) && 0 <= lane < 32 implies (#[trigger] post.threads[128
        + 32 * cw + lane]).pc == pre.threads[128 + 32 * cw + lane].pc by {
        assert(0 <= 128 + 32 * cw + lane < ctx.n_threads()) by (nonlinear_arith)
            requires
                0 <= cw < 4 * (lay.cons_wgs as int),
                0 <= lane < 32,
                ctx.n_threads() == (1 + lay.cons_wgs as nat) * 128,
        ;
        let _ = pre.threads[128 + 32 * cw + lane];
    };
}

/// Async TMA S2G Phase-2 global-memory retirement preserves `wg_cta_inv`.
pub proof fn lemma_epi_tma_retire_impl(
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
        exists|written: Seq<MemoryEvent>|
            cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    hide(tma_swizzle_addr);
    hide(contraction_exact_cut);
    let written = choose|written: Seq<MemoryEvent>|
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written);
    lemma_unpack_s2g_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written);
    lemma_s2g_issued_all_warps_done(ctx, plan, pre, g);
    lemma_s2g_retire_static_facts(ctx, plan);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let (c0, c1) = ((ctx.ctx0().coords.cta_x as int) * tn, (ctx.ctx0().coords.cta_y as int) * tm);
    let g2 = WgGhost { epi: EpiGhost { s2g_retired: true, ..g.epi }, ..g };
    reveal(wg_cta_inv);
    assert(pre.threads.len() == ctx.n_threads() && pre.events.len() == ctx.n_threads()) by {
        reveal(wg_prologue_inv);
    };
    assert(pre.pending_stores[0].issuer == 128 && pre.pending_stores[0].map_id
        == plan.epilogue->TmaStoreS2g_c_map_id && pre.pending_stores[0].coords == seq![c0, c1]
        && pre.events[128].len() == 0 && pre.global_ideal == Map::<int, Cut>::empty() && forall|
        k: int,
    |
        0 <= k < elems ==> {
            let e = #[trigger] written[k];
            let (r_loc, c_loc) = (k / tn, k % tn);
            let (row, col) = (c1 + r_loc, c0 + c_loc);
            let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
            &&& e.is_write && e.addr == addr && e.width == 2
            &&& 0 <= e.addr && e.addr + 2 <= 18446744073709551616
            &&& wg_out_bytes_ok(ctx, plan, row, col, e.bytes)
            &&& post.global_ideal.get(addr) == Some(
                contraction_exact_cut(
                    &ctx.inp,
                    lay.lhs_buf as int,
                    lay.rhs_buf as int,
                    Seq::empty(),
                    row,
                    col,
                    lay.k_val as nat,
                ),
            )
        }) by {
        reveal(wg_epi_inv);
        let ps = pre.pending_stores[0];
        assert forall|k: int| 0 <= k < elems implies {
            let e = #[trigger] written[k];
            let (r_loc, c_loc) = (k / tn, k % tn);
            let (row, col) = (c1 + r_loc, c0 + c_loc);
            let addr = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![row, col]);
            &&& e.is_write && e.addr == addr && e.width == 2
            &&& 0 <= e.addr && e.addr + 2 <= 18446744073709551616
            &&& wg_out_bytes_ok(ctx, plan, row, col, e.bytes)
            &&& post.global_ideal.get(addr) == Some(
                contraction_exact_cut(
                    &ctx.inp,
                    lay.lhs_buf as int,
                    lay.rhs_buf as int,
                    Seq::empty(),
                    row,
                    col,
                    lay.k_val as nat,
                ),
            )
        } by {
            assert(ps.coords =~= s2g_coords(ctx, lay));
            let m = ctx.l.tensor_maps@[plan.epilogue->TmaStoreS2g_c_map_id as int];
            let _ = tma_global_pos(m.box_dims@, m.elem_strides@, s2g_coords(ctx, lay), k);
            let _ = ps.snapshot_bytes[k];
        };
    };
    assert(wg_prologue_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        lemma_wg_barrier_vis_frame(pre, post, ctx.n_threads());
        assert(verikernel_model::spec_state_well_formed(pre.threads[128]));
        assert forall|k: int| 0 <= k < written.len() implies {
            let e = #[trigger] written[k];
            0 <= e.addr && e.addr + (e.width as int) <= 18446744073709551616 && e.bytes.len()
                == e.width && forall|j: int| 0 <= j < e.width ==> 0 <= #[trigger] e.bytes[j] < 256
        } by {
            let e = written[k];
            assert(lay.out_dtype is Bf16 && lay.elem_bytes() == 2) by {
                reveal(wg_plan_valid);
                reveal(wg_layout_valid);
            };
        };
        lemma_apply_events_mem_wf(pre.threads[128].mem, written);
        assert forall|t: int|
            0 <= t < post.threads.len() implies #[trigger] verikernel_model::spec_state_well_formed(
            post.threads[t],
        ) by {
            assert(verikernel_model::spec_state_well_formed(pre.threads[t]));
        };
        assert forall|t: int| 0 <= t < ctx.n_threads() implies {
            let th = #[trigger] post.threads[t];
            th.pc < ctx.lines().len() && th.pc > plan.pcs.bar_sync_pc && (t < 128 ==> th.mem
                == ctx.mem) && post.bar_epoch[t] == 1nat && post.block_branch_history[t] == Seq::<
                (nat, bool),
            >::empty()
        } by {
            let _ = pre.threads[t];
        };
    };
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_slots_inv(ctx, plan, post, g2)) by {
        assert(post.threads[0] == pre.threads[0]);
        assert(wg_prod_issued_k(plan.pcs, g2, post, 0) == wg_prod_issued_k(plan.pcs, g, pre, 0));
        assert forall|ct: int| 0 <= ct < lay.cons_threads() implies wg_cons_done_k(
            plan.pcs,
            g2,
            post,
            ct,
        ) == wg_cons_done_k(plan.pcs, g, pre, ct) && post.vclock[128 + ct][128 + ct]
            >= pre.vclock[128 + ct][128 + ct] by {
            assert(post.threads[128 + ct].pc == pre.threads[128 + ct].pc);
        };
        lemma_wg_slots_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_prod_inv(ctx, plan, post, g2)) by {
        reveal(wg_prologue_inv);
        reveal(wg_prod_inv);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] post.threads[t])
            == pre.threads[t] by {
            let _ = pre.threads[t];
        };
        let _ = (pre.threads[0], post.threads[0]);
    };
    assert(g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == lay.stages as nat) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert forall|ct: int|
            #![trigger post.threads[128 + ct]]
            0 <= ct < lay.cons_threads() implies {
            let t = 128 + ct;
            post.threads[t].pc == pre.threads[t].pc && post.threads[t].r == pre.threads[t].r
                && post.threads[t].rd == pre.threads[t].rd && post.threads[t].f == pre.threads[t].f
                && post.threads[t].p == pre.threads[t].p
        } by {};
        lemma_wg_cons_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    lemma_s2g_retire_epi_inv(ctx, plan, pre, post, g, written);
    g2
}

/// Step-existence helper for `canonical_drain`: any committed read-done TMA S2G store can retire.
pub proof fn lemma_pending_store_can_retire_impl(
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
        pre.pending_stores[idx].smem_read_done,
        pre.pending_stores[idx].group_id is Some,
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
        res.0.pending_stores.len() < pre.pending_stores.len(),
{
    lemma_s2g_issued_all_warps_done(ctx, plan, pre, g);
    lemma_s2g_retire_static_facts(ctx, plan);
    lemma_wg_n_threads(ctx, plan);
    let lay = plan.layout;
    let (tm, tn) = (lay.tile_m as int, lay.tile_n as int);
    let elems = (lay.tile_m as nat) * (lay.tile_n as nat);
    let ps = pre.pending_stores[0];
    let (c0, c1) = ((ctx.ctx0().coords.cta_x as int) * tn, (ctx.ctx0().coords.cta_y as int) * tm);
    assert(pre.threads.len() == ctx.n_threads() && pre.events.len() == ctx.n_threads()) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    };
    let written = Seq::new(
        elems,
        |k: int|
            {
                let pos = seq![c1 + k / tn, c0 + k % tn];
                let ga = cell_address(&ctx.s, &ctx.inp, ctx.members[128], lay.out_buf, pos);
                MemoryEvent {
                    step_index: pre.events[128].len() + k as nat,
                    pc: ps.issue_pc,
                    is_write: true,
                    addr: ga,
                    width: 2,
                    bytes: ps.snapshot_bytes[k],
                }
            },
    );
    let next_gi = retire_gi_prefix(written, ps.snapshot_ideals, elems);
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
        global_ideal: next_gi,
        ..pre
    };
    assert(cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, 0, written)) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        reveal(cta_step_tma_retire);
        assert forall|k1: int, k2: int|
            0 <= k1 < elems && 0 <= k2 < elems && (#[trigger] written[k1]).addr == (
            #[trigger] written[k2]).addr implies k1 == k2 by {
            let (r1, cl1) = (k1 / tn, k1 % tn);
            let (r2, cl2) = (k2 / tn, k2 % tn);
            lemma_fundamental_div_mod(k1, tn);
            lemma_mod_bound(k1, tn);
            lemma_fundamental_div_mod(k2, tn);
            lemma_mod_bound(k2, tn);
            let sh = seq![lay.m_val as int, lay.n_val as int];
            let p1 = seq![c1 + r1, c0 + cl1];
            let p2 = seq![c1 + r2, c0 + cl2];
            lemma_offset_2d(lay.m_val as int, lay.n_val as int, c1 + r1, c0 + cl1);
            lemma_offset_2d(lay.m_val as int, lay.n_val as int, c1 + r2, c0 + cl2);
            assert(written[k1].addr == (ctx.members[128].params_u64[lay.out_buf] as int) + 2
                * offset(sh, p1));
            assert(written[k2].addr == (ctx.members[128].params_u64[lay.out_buf] as int) + 2
                * offset(sh, p2));
            lemma_flatten_2d_injective(c1 + r1, c0 + cl1, c1 + r2, c0 + cl2, lay.n_val as int);
        };
        lemma_retire_gi_prefix_props(written, ps.snapshot_ideals, elems);
        let m = ctx.l.tensor_maps@[plan.epilogue->TmaStoreS2g_c_map_id as int];
        assert forall|k: int| 0 <= k < elems implies {
            let pos = #[trigger] tma_global_pos(
                m.box_dims@,
                m.elem_strides@,
                s2g_coords(ctx, lay),
                k,
            );
            pos == seq![c1 + k / tn, c0 + k % tn]
        } by {
            let _ = tma_global_pos(m.box_dims@, m.elem_strides@, s2g_coords(ctx, lay), k);
        };
    };
    let g2 = lemma_epi_tma_retire_impl(ctx, plan, pre, post, g, 0);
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
        assert(cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, 0, written));
    };
    (post, g2)
}

} // verus!
