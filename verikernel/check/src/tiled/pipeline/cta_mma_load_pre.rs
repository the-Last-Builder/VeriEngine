//! Pre-step row-address, readability, and halfword-element facts for single-warp
//! `LdMatrixX4B16` transitions in `MmaSync` multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_addr::*;
use super::cta_mma_inv::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Named trigger predicate (zero `if` arguments) for one swizzled halfword of `loads[li]`.
pub open spec fn mma_load_col_swz_ok(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    n_panels: u32,
    ld: MmaLoadSite,
    k_col: nat,
    li: int,
    r_q: int,
    q: int,
    col: int,
) -> bool {
    let k_prev: nat = if li == 0 {
        k_col
    } else {
        (k_col - 1) as nat
    };
    let s_prev = k_prev % (rl.stages as nat);
    let sw = if ld.is_a {
        rl.swizzle_a
    } else {
        rl.swizzle_b
    };
    let base_slot = if ld.is_a {
        slot_a_addr(l, place, rl, s_prev)
    } else {
        slot_b_addr(l, place, rl, s_prev)
    };
    let tile_rows = if ld.is_a {
        rl.tile_m as int
    } else {
        rl.tile_n as int
    };
    mma_row_col_ok(sw, base_slot, tile_rows, rl.tile_k as int, n_panels, ld, q, r_q, col)
}

/// Single-lane (`q in 0..32`) row-address, alignment, range, and 8-halfword swizzle lemma.
proof fn lemma_mma_load_pre_one_row(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    li: int,
    q: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= q < 32,
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            &&& pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, pre, g)
            &&& g.phase == 1 && (li > 0 ==> g.k_col > 0) && g.t_iter[q] == k_prev
            &&& match &plan.compute {
                ComputeSites::Mma { loads, .. } => 0 <= li < loads@.len() && pre.threads[q].pc
                    == loads@[li].pc as nat,
                _ => false,
            }
        }),
    ensures
        ({
            let place = (svc.placements)(c);
            let n_panels = plan.kind->MmaSync_n_panels;
            let ld = plan.compute->Mma_loads@[li];
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            let s_prev = k_prev % (plan.rl.stages as nat);
            let sw = if ld.is_a {
                plan.rl.swizzle_a
            } else {
                plan.rl.swizzle_b
            };
            let base_slot = if ld.is_a {
                slot_a_addr(l, place, plan.rl, s_prev)
            } else {
                slot_b_addr(l, place, plan.rl, s_prev)
            };
            let tile_rows = if ld.is_a {
                plan.rl.tile_m as int
            } else {
                plan.rl.tile_n as int
            };
            let tile_bytes = if ld.is_a {
                plan.rl.a_bytes as int
            } else {
                plan.rl.b_bytes as int
            };
            let range = placement::general_binding(l, place, plan.rl.arena_region)->Some_0;
            let w_ws = mma_warp0_ws(pre);
            let r = warp_mat::rows(w_ws, ld.addr_r);
            let rk = if !ld.is_a && n_panels == 1 {
                LocalMatRow::Lane8
            } else {
                LocalMatRow::Lane16
            };
            let row_in_tile = if rk is Lane8 {
                q % 8
            } else {
                16 * (ld.panel as int) + (q % 16)
            };
            let col_k = 16 * (ld.ks as int) + (if q >= 16 {
                8int
            } else {
                0int
            });
            &&& spec_current_r(w_ws.threads[q], ld.addr_r) == Ok(r[q])
            &&& r[q] == tma_swizzle_addr(
                base_slot + (row_in_tile * (plan.rl.tile_k as int) + col_k) * 2,
                sw,
            )
            &&& r[q] % 16 == 0
            &&& range.base <= r[q] && r[q] + 16 <= range.base + range.bytes
            &&& base_slot <= r[q] && r[q] + 16 <= base_slot + tile_bytes
            &&& (forall|col: int|
                0 <= col < 8 ==> #[trigger] mma_load_col_swz_ok(
                    l,
                    place,
                    plan.rl,
                    n_panels,
                    ld,
                    g.k_col,
                    li,
                    r[q],
                    q,
                    col,
                ))
        }),
{
    hide(tma_swizzle_addr);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let (m_panels, n_panels, k_steps) = (
        plan.kind->MmaSync_m_panels,
        plan.kind->MmaSync_n_panels,
        plan.kind->MmaSync_k_steps,
    );
    let loads = plan.compute->Mma_loads@;
    let ld = loads[li];
    let stgs = plan.rl.stages as nat;
    let k_prev: nat = if li == 0 {
        g.k_col
    } else {
        (g.k_col - 1) as nat
    };
    let s_prev = k_prev % stgs;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, q);
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s) && input_valid(s, inp)) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
    }
    lemma_mod_bound(k_prev as int, stgs as int);
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    lemma_ring_bytes_bound(s, l, &plan.cs, place, plan.rl);
    lemma_slot_spans_disjoint(s, l, &plan.cs, place, plan.rl, s_prev, s_prev);
    assert((if ld.is_a {
        (ld.panel as nat) < m_panels as nat
    } else {
        (ld.panel as nat) < (if n_panels == 1 {
            1nat
        } else {
            (n_panels / 2) as nat
        })
    }) && (ld.ks as nat) < k_steps as nat && (ld.addr_r.id as int)
        < plan.sym_at@[ld.pc as int].r@.len() && plan.sym_at@[ld.pc as int].r@[ld.addr_r.id as int]
        == (SymU32::SmemSwzAddr {
        region: plan.rl.arena_region,
        slot_stride: plan.rl.slot_stride,
        tile_off: ((if ld.is_a {
            plan.rl.a_off
        } else {
            plan.rl.b_off
        }) as int + (ld.panel as int) * 32 * (plan.rl.tile_k as int)) as u32,
        row_kind: if ld.is_a {
            LocalMatRow::Lane16
        } else if n_panels == 1 {
            LocalMatRow::Lane8
        } else {
            LocalMatRow::Lane16
        },
        row_bytes: (2 * (plan.rl.tile_k as int)) as u32,
        col_off: (32 * (ld.ks as int)) as u32,
        swizzle: if ld.is_a {
            plan.rl.swizzle_a
        } else {
            plan.rl.swizzle_b
        },
    })) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        let _ = loads[li];
    }
    let sw = if ld.is_a {
        plan.rl.swizzle_a
    } else {
        plan.rl.swizzle_b
    };
    let base_slot = if ld.is_a {
        slot_a_addr(l, place, plan.rl, s_prev)
    } else {
        slot_b_addr(l, place, plan.rl, s_prev)
    };
    let tile_rows = if ld.is_a {
        plan.rl.tile_m as int
    } else {
        plan.rl.tile_n as int
    };
    let tile_bytes = if ld.is_a {
        plan.rl.a_bytes as int
    } else {
        plan.rl.b_bytes as int
    };
    let ecq = thread_eval_ctx(l, inp, plan, g, q);
    let ivq = IdealValues { regs: pre.ideal_regs[q], words: pre.global_ideal };
    assert(cta_state_shapes(pre, 32) && plan.sym_at@[ld.pc as int].agrees(
        s,
        l,
        inp,
        place,
        members[q],
        ecq,
        pre.threads[q],
        ivq,
    )) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[q];
    }
    let off_base = if ld.is_a {
        plan.rl.a_off
    } else {
        plan.rl.b_off
    };
    assert((off_base as int) + (ld.panel as int) * 32 * (plan.rl.tile_k as int) <= 524288)
        by (nonlinear_arith)
        requires
            (off_base as int) + tile_bytes <= (plan.rl.slot_stride as int) && (
            plan.rl.slot_stride as int) <= 524288,
            tile_bytes == 2 * tile_rows * (plan.rl.tile_k as int),
            plan.rl.tile_k == 16 * k_steps && k_steps >= 1,
            if ld.is_a {
                0 <= (ld.panel as int) && (ld.panel as int) * 16 < tile_rows
            } else if n_panels == 1 {
                ld.panel == 0 && tile_rows == 8
            } else {
                0 <= (ld.panel as int) && (ld.panel as int) * 16 < tile_rows
            },
    ;
    let sym_v = plan.sym_at@[ld.pc as int].r@[ld.addr_r.id as int];
    let v = eval_sym_u32(s, l, inp, place, members[q], ecq, sym_v)->Some_0;
    assert(eval_sym_u32(s, l, inp, place, members[q], ecq, sym_v) == Some(v));
    lemma_agrees_r(
        &plan.sym_at@[ld.pc as int],
        s,
        l,
        inp,
        place,
        members[q],
        ecq,
        pre.threads[q],
        ivq,
        ld.addr_r,
        v,
    );
    lemma_mma_load_row_addr(
        sw,
        base_slot,
        tile_rows,
        plan.rl.tile_k as int,
        tile_bytes,
        n_panels,
        k_steps,
        ld,
        q,
    );
    let range = placement::general_binding(l, place, plan.rl.arena_region)->Some_0;
    assert(range.base <= base_slot && base_slot + tile_bytes <= range.base + range.bytes)
        by (nonlinear_arith)
        requires
            0 <= (s_prev as int) < (plan.rl.stages as int),
            (plan.rl.stages as int) * (plan.rl.slot_stride as int) <= range.bytes as int,
            0 <= (off_base as int) && (off_base as int) + tile_bytes <= (
            plan.rl.slot_stride as int),
            base_slot == (range.base as int) + (s_prev as int) * (plan.rl.slot_stride as int) + (
            off_base as int),
    ;
    let w_ws = mma_warp0_ws(pre);
    let r = warp_mat::rows(w_ws, ld.addr_r);
    assert(members[q].coords.lane_id as int == q && ecq.iter == k_prev && ecq.stages == stgs);
    assert(v == mma_row_addr_expr(sw, base_slot, plan.rl.tile_k as int, n_panels, ld, q));
    assert(w_ws.threads[q] == pre.threads[q] && spec_current_r(w_ws.threads[q], ld.addr_r) == Ok(v)
        && r[q] == v);
    assert forall|col: int| 0 <= col < 8 implies #[trigger] mma_load_col_swz_ok(
        l,
        place,
        plan.rl,
        n_panels,
        ld,
        g.k_col,
        li,
        r[q],
        q,
        col,
    ) by {
        assert(mma_row_col_ok(
            sw,
            base_slot,
            tile_rows,
            plan.rl.tile_k as int,
            n_panels,
            ld,
            q,
            mma_row_addr_expr(sw, base_slot, plan.rl.tile_k as int, n_panels, ld, q),
            col,
        ));
    }
}

/// Isolated `warp_mat::valid_rows` and `footprint` helper without `PipelinePlan`/`binding` in scope.
proof fn lemma_warp_mat_valid_and_footprint(
    range: warp_mat::SharedRange,
    base_slot: int,
    tile_bytes: int,
    w_ws: rounds::WarpState,
    addr_r: Reg32,
    smem: Map<int, int>,
)
    requires
        w_ws.threads.len() == 32,
        range.base + range.bytes <= 4294967296,
        range.base <= base_slot && base_slot + tile_bytes <= range.base + range.bytes,
        forall|a: int|
            base_slot <= a < base_slot + tile_bytes ==> #[trigger] smem.dom().contains(a),
        ({
            let r = warp_mat::rows(w_ws, addr_r);
            forall|q: int|
                0 <= q < 32 ==> {
                    &&& spec_current_r(w_ws.threads[q], addr_r) == Ok(#[trigger] r[q])
                    &&& r[q] % 16 == 0
                    &&& range.base <= r[q] && r[q] + 16 <= range.base + range.bytes
                    &&& base_slot <= r[q] && r[q] + 16 <= base_slot + tile_bytes
                }
        }),
    ensures
        warp_mat::valid_rows(range, w_ws, addr_r),
        warp_mat::footprint(warp_mat::rows(w_ws, addr_r)).subset_of(smem_halves(smem).dom()),
{
    let r = warp_mat::rows(w_ws, addr_r);
    let halves = smem_halves(smem);
    assert(warp_mat::valid_rows(range, w_ws, addr_r)) by {
        assert forall|q: int| 0 <= q < 32 implies spec_current_r(w_ws.threads[q], addr_r) == Ok(
            r[q],
        ) && r[q] % 16 == 0 && range.base <= r[q] && r[q] + 16 <= range.base + range.bytes by {
            let _ = r[q];
        }
    }
    assert(warp_mat::footprint(r).subset_of(halves.dom())) by {
        assert forall|a: int| #[trigger]
            warp_mat::footprint(r).contains(a) implies halves.dom().contains(a) by {
            let q = choose|q: int| warp_mat::in_row(r, q, a);
            let _ = r[q];
            assert(base_slot <= a && a + 2 <= base_slot + tile_bytes && a + 2 <= 4294967296);
            assert(smem.dom().contains(a) && smem.dom().contains(a + 1));
        }
    }
}

/// Part 1 of `LdMatrixX4B16` pre-step facts: ring phase, tile data, row addresses,
/// shared-memory bounds, and readability for all 32 warp lanes.
pub proof fn lemma_mma_load_pre_rows(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    li: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& match &plan.compute {
                ComputeSites::Mma { loads, .. } => 0 <= li < loads@.len() && (forall|lane: int|
                    0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == loads@[li].pc as nat),
                _ => false,
            }
        }),
    ensures
        g.phase == 1,
        ({
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            let s_prev = k_prev % (plan.rl.stages as nat);
            &&& (li == 0 ==> g.k_col < num_iters && tma_active_done(g.ta) && g.rem_arrive == 0
                && pre.barriers[full_bar_addr(l, place, plan.rl, s_prev)].observed)
            &&& (li > 0 ==> 0 < g.k_col <= num_iters && g.ta == tma_active_idle() && g.rem_arrive
                == 32 && g.t_iter[0] == k_prev)
            &&& k_prev < num_iters
        }),
        ({
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] g.t_iter[lane]) == k_prev
                    && pre.warp_branch_history[lane] == pre.warp_branch_history[0] && (li > 0
                    ==> !g.t_arrived[lane])
        }),
        ({
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            prev_tiles_data_ok(s, l, inp, place, members[0], mem, plan.rl, k_prev, pre)
        }),
        ({
            let place = (svc.placements)(c);
            let ld = plan.compute->Mma_loads@[li];
            let w_ws = mma_warp0_ws(pre);
            let r = warp_mat::rows(w_ws, ld.addr_r);
            &&& placement::general_binding(l, place, plan.rl.arena_region) is Some
            &&& warp_mat::valid_rows(
                placement::general_binding(l, place, plan.rl.arena_region)->Some_0,
                w_ws,
                ld.addr_r,
            )
            &&& warp_mat::destinations(w_ws, ld.dst_r4)
            &&& warp_mat::footprint(r).subset_of(smem_halves(pre.smem).dom())
        }),
        ({
            let place = (svc.placements)(c);
            let n_panels = plan.kind->MmaSync_n_panels;
            let ld = plan.compute->Mma_loads@[li];
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            let s_prev = k_prev % (plan.rl.stages as nat);
            let base_slot = if ld.is_a {
                slot_a_addr(l, place, plan.rl, s_prev)
            } else {
                slot_b_addr(l, place, plan.rl, s_prev)
            };
            let tile_bytes: nat = if ld.is_a {
                plan.rl.a_bytes as nat
            } else {
                plan.rl.b_bytes as nat
            };
            let w_ws = mma_warp0_ws(pre);
            let r = warp_mat::rows(w_ws, ld.addr_r);
            let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
            let acq_w = tma_acq_join_range(pre.tma_acquired, 0, 32);
            forall|q: int|
                0 <= q < 32 ==> {
                    &&& base_slot <= #[trigger] r[q] && r[q] + 16 <= base_slot + tile_bytes
                    &&& smem_free_of_pending_loads(pre.pending_loads, r[q], 16)
                    &&& (forall|a: int|
                        r[q] <= a < r[q] + 16 ==> #[trigger] smem_byte_readable(
                            vc_w,
                            acq_w,
                            pre,
                            a,
                            false,
                        ))
                    &&& (forall|col: int|
                        0 <= col < 8 ==> #[trigger] mma_load_col_swz_ok(
                            l,
                            place,
                            plan.rl,
                            n_panels,
                            ld,
                            g.k_col,
                            li,
                            r[q],
                            q,
                            col,
                        ))
                }
        }),
{
    hide(tma_swizzle_addr);
    hide(eval_sym_u32);
    hide(Storage::decode);
    hide(Cut::point);
    hide(kernel_lines);
    hide(smem_byte_readable);
    hide(smem_halves);
    hide(mma_load_col_swz_ok);
    hide(warp_mat::valid_rows);
    hide(warp_mat::footprint);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let n_panels = plan.kind->MmaSync_n_panels;
    let loads = plan.compute->Mma_loads@;
    let ld = loads[li];
    let stgs = plan.rl.stages as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(members.len() == 32 && placement::general_admissible(l, place)) by {
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    }
    assert(plan.rl.valid(s, l, &plan.cs)) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    lemma_ring_bytes_bound(s, l, &plan.cs, place, plan.rl);
    assert(plan.barsync_pc < plan.loop_br_pc && plan.loop_br_pc < plan.wait_full_pc
        && plan.wait_full_pc + 1 < loads[0].pc && col_advance_pc(plan) == loads[0].pc && loads[0].pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.wait_full_pc + 1 < ld.pc && ld.pc < plan.arrive_empty_pc && (li
        > 0 ==> loads[0].pc < ld.pc) && ld.dst_r4[0].id != ld.dst_r4[1].id && ld.dst_r4[0].id
        != ld.dst_r4[2].id && ld.dst_r4[0].id != ld.dst_r4[3].id && ld.dst_r4[1].id
        != ld.dst_r4[2].id && ld.dst_r4[1].id != ld.dst_r4[3].id && ld.dst_r4[2].id
        != ld.dst_r4[3].id && (forall|j: int|
        0 <= j < 4 ==> (ld.dst_r4[j].id as int) < plan.sym_at@[ld.pc as int].r@.len())) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = loads[li];
    }
    assert(g.phase == 1) by {
        reveal(pipe_ghost_ok);
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[0];
        }
    }
    let k_prev: nat = if li == 0 {
        g.k_col
    } else {
        (g.k_col - 1) as nat
    };
    let s_prev = k_prev % stgs;
    let lap_prev = k_prev / stgs;
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.t_iter[lane]) == k_prev
        && pre.warp_branch_history[lane] == pre.warp_branch_history[0] && (li > 0
        ==> !g.t_arrived[lane]) && tma_has_acquired(
        pre.tma_acquired[lane],
        full_bar_addr(l, place, plan.rl, s_prev),
        lap_prev,
    ) by {
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
        let _ = pre.threads[lane];
        assert(pre.threads[0].pc == ld.pc as nat && pre.threads[lane].pc == ld.pc as nat);
        assert(g.t_iter[0] == k_prev && g.t_iter[lane] == k_prev);
        assert(pre.warp_branch_history[lane] == pre.warp_branch_history[0]);
        assert(li > 0 ==> !g.t_arrived[lane]);
        assert(thread_passed_wait_full(lines, plan, pre, lane));
        assert(tma_has_acquired(
            pre.tma_acquired[lane],
            full_bar_addr(l, place, plan.rl, s_prev),
            lap_prev,
        ));
    }
    assert forall|lane: int| 0 <= lane < 32 implies #[trigger] pre.warp_branch_history[lane]
        == pre.warp_branch_history[0] by {
        let _ = g.t_iter[lane];
    }
    assert forall|lane: int| 0 <= lane < 32 && li > 0 implies !#[trigger] g.t_arrived[lane] by {
        let _ = g.t_iter[lane];
    }
    assert(k_prev < num_iters && (li == 0 ==> g.k_col < num_iters && tma_active_done(g.ta)
        && g.rem_arrive == 0 && pre.barriers[full_bar_addr(l, place, plan.rl, s_prev)].observed)
        && (li > 0 ==> 0 < g.k_col <= num_iters && g.ta == tma_active_idle() && g.rem_arrive == 32
        && g.t_iter[0] == k_prev)) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
        let _ = g.t_iter[0];
        assert(thread_passed_wait_full(lines, plan, pre, 0));
        if li == 0 {
            assert(g.t_iter[0] == g.k_col);
            assert(g.k_col < num_iters && tma_active_done(g.ta) && pre.barriers[full_bar_addr(
                l,
                place,
                plan.rl,
                s_prev,
            )].observed);
            if g.k_col > 0 {
                assert forall|lane: int| 0 <= lane < 32 implies g.t_arrived[lane] by {
                    let _ = pre.threads[lane];
                }
                lemma_count_unarrived_all_true(g.t_arrived, 32);
            }
            assert(g.rem_arrive == 0);
        } else {
            assert(0 < g.k_col <= num_iters && g.t_iter[0] == k_prev && k_prev < g.k_col);
            assert(g.ta == tma_active_idle());
            assert forall|lane: int| 0 <= lane < 32 implies !g.t_arrived[lane] by {
                let _ = g.t_iter[lane];
            }
            lemma_count_unarrived_all_false(g.t_arrived, 32);
            assert(g.rem_arrive == 32);
        }
    }
    lemma_mod_bound(k_prev as int, stgs as int);
    lemma_slot_laps_step(k_prev, stgs, s_prev);
    lemma_slot_spans_disjoint(s, l, &plan.cs, place, plan.rl, s_prev, s_prev);
    assert(prev_tiles_data_ok(s, l, inp, place, members[0], mem, plan.rl, k_prev, pre)) by {
        if li == 0 {
            reveal(pipe_phase1_ok);
            reveal(ring_active_tiles);
            reveal(prev_tiles_data_ok);
        }
    }
    let sw = if ld.is_a {
        plan.rl.swizzle_a
    } else {
        plan.rl.swizzle_b
    };
    let base_slot = if ld.is_a {
        slot_a_addr(l, place, plan.rl, s_prev)
    } else {
        slot_b_addr(l, place, plan.rl, s_prev)
    };
    let tile_rows = if ld.is_a {
        plan.rl.tile_m as int
    } else {
        plan.rl.tile_n as int
    };
    let tile_bytes = if ld.is_a {
        plan.rl.a_bytes as int
    } else {
        plan.rl.b_bytes as int
    };
    let range = placement::general_binding(l, place, plan.rl.arena_region)->Some_0;
    let w_ws = mma_warp0_ws(pre);
    let r = warp_mat::rows(w_ws, ld.addr_r);
    let halves = smem_halves(pre.smem);
    let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
    let acq_w = tma_acq_join_range(pre.tma_acquired, 0, 32);
    assert(range.base + range.bytes <= 4294967296) by {
        reveal(placement::general_shared);
        let i = choose|i: int| placement::names(l.shared_regions@, plan.rl.arena_region, i);
        let _ = place.offsets[i];
    }
    assert(cta_state_shapes(pre, 32) && pre.pending_loads.len() == 0 && pre.smem_last_write
        == Map::<int, (nat, nat)>::empty()) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
    }
    lemma_tma_acq_join_ge(
        pre.tma_acquired,
        0,
        32,
        0,
        full_bar_addr(l, place, plan.rl, s_prev),
        lap_prev,
    );
    assert(warp_mat::destinations(w_ws, ld.dst_r4)) by {
        reveal(pipe_ghost_ok);
        reveal(SymRegFile::agrees);
        assert forall|lane: int| 0 <= lane < 32 implies {
            let n = (#[trigger] w_ws.threads[lane]).r.len();
            ld.dst_r4[0].id < n && ld.dst_r4[1].id < n && ld.dst_r4[2].id < n && ld.dst_r4[3].id < n
        } by {
            let _ = pre.threads[lane];
            assert(w_ws.threads[lane] == pre.threads[lane]);
        }
    }
    assert forall|a: int|
        base_slot <= a < base_slot + tile_bytes implies #[trigger] smem_byte_readable(
        vc_w,
        acq_w,
        pre,
        a,
        false,
    ) by {
        reveal(smem_byte_readable);
        reveal(prev_tiles_data_ok);
        reveal(pipe_phase1_ok);
        reveal(ring_slot_tracking);
        let _ = slot_a_addr(l, place, plan.rl, s_prev);
        let _ = pre.smem_tma_sync.dom().contains(a);
        if pre.smem_tma_sync.dom().contains(a) {
            let (mb, ep) = pre.smem_tma_sync[a];
            assert(mb == full_bar_addr(l, place, plan.rl, s_prev));
            if li == 0 {
                assert(ep <= lap_prev);
            } else {
                assert(ep < slot_laps_done(g.k_col, stgs, s_prev) && slot_laps_done(
                    g.k_col,
                    stgs,
                    s_prev,
                ) == lap_prev + 1);
            }
        }
    }
    assert(range.base <= base_slot && base_slot + tile_bytes <= range.base + range.bytes)
        by (nonlinear_arith)
        requires
            0 <= (s_prev as int) < (stgs as int),
            (stgs as int) * (plan.rl.slot_stride as int) <= range.bytes as int,
            if ld.is_a {
                0 <= (plan.rl.a_off as int) && (plan.rl.a_off as int) + tile_bytes <= (
                plan.rl.slot_stride as int) && base_slot == (range.base as int) + (s_prev as int)
                    * (plan.rl.slot_stride as int) + (plan.rl.a_off as int)
            } else {
                0 <= (plan.rl.b_off as int) && (plan.rl.b_off as int) + tile_bytes <= (
                plan.rl.slot_stride as int) && base_slot == (range.base as int) + (s_prev as int)
                    * (plan.rl.slot_stride as int) + (plan.rl.b_off as int)
            },
    ;
    assert forall|q: int| #![trigger r[q]] 0 <= q < 32 implies {
        &&& spec_current_r(w_ws.threads[q], ld.addr_r) == Ok(r[q])
        &&& r[q] % 16 == 0
        &&& range.base <= r[q] && r[q] + 16 <= range.base + range.bytes
        &&& base_slot <= r[q] && r[q] + 16 <= base_slot + tile_bytes
        &&& smem_free_of_pending_loads(pre.pending_loads, r[q], 16)
        &&& (forall|a: int|
            r[q] <= a < r[q] + 16 ==> #[trigger] smem_byte_readable(vc_w, acq_w, pre, a, false))
        &&& (forall|col: int|
            0 <= col < 8 ==> #[trigger] mma_load_col_swz_ok(
                l,
                place,
                plan.rl,
                n_panels,
                ld,
                g.k_col,
                li,
                r[q],
                q,
                col,
            ))
    } by {
        lemma_mma_load_pre_one_row(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li, q);
        assert forall|a: int| r[q] <= a < r[q] + 16 implies #[trigger] smem_byte_readable(
            vc_w,
            acq_w,
            pre,
            a,
            false,
        ) by {}
        assert forall|col: int| 0 <= col < 8 implies #[trigger] mma_load_col_swz_ok(
            l,
            place,
            plan.rl,
            n_panels,
            ld,
            g.k_col,
            li,
            r[q],
            q,
            col,
        ) by {}
    }
    assert forall|a: int|
        base_slot <= a < base_slot + tile_bytes implies #[trigger] pre.smem.dom().contains(a) by {
        reveal(prev_tiles_data_ok);
    }
    lemma_warp_mat_valid_and_footprint(range, base_slot, tile_bytes, w_ws, ld.addr_r, pre.smem);
}

/// Isolated input-binding lemma: `mem[ga]` and `mem[ga + 1]` decode to `old_bits(inp, buf, pos)`.
proof fn lemma_mma_load_elem_mem_bytes(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    k_prev: nat,
    is_a: bool,
    line: int,
    kk: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        k_prev < (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
        0 <= line < (if is_a {
            plan.rl.tile_m as int
        } else {
            plan.rl.tile_n as int
        }),
        0 <= kk < plan.rl.tile_k as int,
    ensures
        ({
            let ctx0 = cta_members(l, grid_contexts(l, inp, base, choices), c)[0];
            let buf = if is_a {
                plan.rl.lhs_buf
            } else {
                plan.rl.rhs_buf
            };
            let pos = if is_a {
                lhs_global_pos(ctx0, plan.rl, k_prev, line, kk)
            } else {
                rhs_global_pos(ctx0, plan.rl, k_prev, line, kk)
            };
            let ga = cell_address(s, inp, ctx0, buf, pos);
            let b = old_bits(inp, buf as int, pos);
            &&& 0 <= mem[ga] < 256 && 0 <= mem[ga + 1] < 256
            &&& 0 <= b < 65536
            &&& mem[ga] + 256 * mem[ga + 1] == b
        }),
{
    hide(kernel_lines);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s) && input_valid(s, inp) && (
    num_iters as int) * (plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp)) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
        assert((num_iters as int) * (plan.rl.tile_k as int) == (plan.rl.tile_k as int) * (
        num_iters as int)) by (nonlinear_arith);
    }
    let buf = if is_a {
        plan.rl.lhs_buf
    } else {
        plan.rl.rhs_buf
    };
    let pos = if is_a {
        lhs_global_pos(members[0], plan.rl, k_prev, line, kk)
    } else {
        rhs_global_pos(members[0], plan.rl, k_prev, line, kk)
    };
    let ga = cell_address(s, inp, members[0], buf, pos);
    assert(0 <= (k_prev as int) * (plan.rl.tile_k as int) + kk < plan.cs.k_dim.eval(inp))
        by (nonlinear_arith)
        requires
            0 <= k_prev < num_iters,
            (num_iters as int) * (plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp),
            0 <= kk < plan.rl.tile_k as int,
    ;
    let m_row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + line;
    let n_col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + line;
    assert(is_a ==> 0 <= m_row < plan.cs.m_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= plan.rl.m_axis.eval(members[0]),
            (plan.rl.m_axis.eval(members[0]) + 1) * (plan.rl.tile_m as int) <= plan.cs.m_dim.eval(
                inp,
            ),
            is_a ==> 0 <= line < plan.rl.tile_m as int,
            m_row == plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + line,
    ;
    assert(!is_a ==> 0 <= n_col < plan.cs.n_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= plan.rl.n_axis.eval(members[0]),
            (plan.rl.n_axis.eval(members[0]) + 1) * (plan.rl.tile_n as int) <= plan.cs.n_dim.eval(
                inp,
            ),
            !is_a ==> 0 <= line < plan.rl.tile_n as int,
            n_col == plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + line,
    ;
    reveal(binding);
    assert(cell(s, inp, buf, pos) && readable_buffer(s, buf as int)) by {
        let bsh = eval_dims(plan.cs.batch_dims@, inp);
        match plan.rl.batch_dim {
            None => assert(bsh =~= Seq::<int>::empty()),
            Some((_, bd)) => assert(bsh =~= seq![bd.eval(inp)]),
        }
        assert(inside(buffer_shape(s, inp, buf as int), pos));
    }
    assert(element::load(Storage::Bf16, mem, ga) == old_bits(inp, buf as int, pos));
    assert(spec_bytes_initialized(mem, ga, 2) && mem.dom().contains(ga) && mem.dom().contains(
        ga + 1,
    )) by {
        reveal_with_fuel(spec_bytes_initialized, 3);
    }
    assert(0 <= mem[ga] < 256 && 0 <= mem[ga + 1] < 256);
}

/// Part 2 of `LdMatrixX4B16` pre-step facts: exact halfword values and ideals at `(lane, j, h)`.
pub proof fn lemma_mma_load_pre_elems(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    li: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, pre, g)
            &&& match &plan.compute {
                ComputeSites::Mma { loads, .. } => 0 <= li < loads@.len() && (forall|lane: int|
                    0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == loads@[li].pc as nat),
                _ => false,
            }
        }),
    ensures
        ({
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let n_panels = plan.kind->MmaSync_n_panels;
            let ld = plan.compute->Mma_loads@[li];
            let k_prev: nat = if li == 0 {
                g.k_col
            } else {
                (g.k_col - 1) as nat
            };
            let w_ws = mma_warp0_ws(pre);
            let r = warp_mat::rows(w_ws, ld.addr_r);
            let halves = smem_halves(pre.smem);
            forall|lane: int, j: int, h: int|
                0 <= lane < 32 && 0 <= j < 4 && 0 <= h < 2 ==> {
                    let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, j, h);
                    let (line, kk) = mma_load_elem(n_panels, ld, lane, j, h);
                    let buf = if ld.is_a {
                        plan.rl.lhs_buf
                    } else {
                        plan.rl.rhs_buf
                    };
                    let pos = if ld.is_a {
                        lhs_global_pos(members[0], plan.rl, k_prev, line, kk)
                    } else {
                        rhs_global_pos(members[0], plan.rl, k_prev, line, kk)
                    };
                    let b = old_bits(inp, buf as int, pos);
                    &&& 0 <= b < 65536
                    &&& halves.dom().contains(ma)
                    &&& halves[ma] as int == b
                    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) == Some(
                        Cut::point(Storage::Bf16.decode(b)),
                    )
                }
        }),
{
    hide(tma_swizzle_addr);
    hide(Storage::decode);
    hide(Cut::point);
    hide(old_bits);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let n_panels = plan.kind->MmaSync_n_panels;
    let ld = plan.compute->Mma_loads@[li];
    let k_prev: nat = if li == 0 {
        g.k_col
    } else {
        (g.k_col - 1) as nat
    };
    let s_prev = k_prev % (plan.rl.stages as nat);
    lemma_mma_load_pre_rows(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    let sw = if ld.is_a {
        plan.rl.swizzle_a
    } else {
        plan.rl.swizzle_b
    };
    let base_slot = if ld.is_a {
        slot_a_addr(l, place, plan.rl, s_prev)
    } else {
        slot_b_addr(l, place, plan.rl, s_prev)
    };
    let tile_rows = if ld.is_a {
        plan.rl.tile_m as int
    } else {
        plan.rl.tile_n as int
    };
    let w_ws = mma_warp0_ws(pre);
    let r = warp_mat::rows(w_ws, ld.addr_r);
    let halves = smem_halves(pre.smem);
    assert forall|lane: int, j: int, h: int| 0 <= lane < 32 && 0 <= j < 4 && 0 <= h < 2 implies {
        let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, j, h);
        let (line, kk) = mma_load_elem(n_panels, ld, lane, j, h);
        let buf = if ld.is_a {
            plan.rl.lhs_buf
        } else {
            plan.rl.rhs_buf
        };
        let pos = if ld.is_a {
            lhs_global_pos(members[0], plan.rl, k_prev, line, kk)
        } else {
            rhs_global_pos(members[0], plan.rl, k_prev, line, kk)
        };
        let b = old_bits(inp, buf as int, pos);
        &&& 0 <= b < 65536
        &&& halves.dom().contains(ma)
        &&& halves[ma] as int == b
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) == Some(
            Cut::point(Storage::Bf16.decode(b)),
        )
    } by {
        reveal(prev_tiles_data_ok);
        let g_idx = lane / 4;
        let t_idx = 2 * (lane % 4) + h;
        let q = 8 * j + g_idx;
        assert(0 <= q < 32 && 0 <= t_idx < 8);
        assert((q >= 16) <==> (j / 2 == 1));
        assert(q % 8 == g_idx && q % 16 == 8 * (j % 2) + g_idx);
        let rk = if !ld.is_a && n_panels == 1 {
            LocalMatRow::Lane8
        } else {
            LocalMatRow::Lane16
        };
        let row_in_tile = if rk is Lane8 {
            q % 8
        } else {
            16 * (ld.panel as int) + (q % 16)
        };
        let col_k = 16 * (ld.ks as int) + (if q >= 16 {
            8int
        } else {
            0int
        });
        let (line, kk) = mma_load_elem(n_panels, ld, lane, j, h);
        assert(line == row_in_tile && kk == col_k + t_idx);
        let _ = r[q];
        assert(mma_load_col_swz_ok(l, place, plan.rl, n_panels, ld, g.k_col, li, r[q], q, t_idx));
        let ma = warp_mat::matrix_addr(r, false, lane, j, h);
        assert(ma == r[q] + 2 * t_idx);
        assert(ma == tma_swizzle_addr(base_slot + (line * (plan.rl.tile_k as int) + kk) * 2, sw));
        let buf = if ld.is_a {
            plan.rl.lhs_buf
        } else {
            plan.rl.rhs_buf
        };
        let pos = if ld.is_a {
            lhs_global_pos(members[0], plan.rl, k_prev, line, kk)
        } else {
            rhs_global_pos(members[0], plan.rl, k_prev, line, kk)
        };
        let ga = cell_address(s, inp, members[0], buf, pos);
        assert(pre.smem.get(ma) == Some(mem[ga]) && pre.smem.get(ma + 1) == Some(mem[ga + 1]));
        assert(0 <= line < tile_rows && 0 <= kk < plan.rl.tile_k as int);
        lemma_mma_load_elem_mem_bytes(
            s,
            p,
            l,
            inp,
            base,
            mem,
            choices,
            svc,
            plan,
            c,
            k_prev,
            ld.is_a,
            line,
            kk,
        );
        assert(halves.dom().contains(ma) && halves[ma] as int == mem[ga] + 256 * mem[ga + 1]);
    }
}

} // verus!
