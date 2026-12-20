//! Single-warp (`32`-thread) `LdMatrixX4B16` step existence and full invariant
//! preservation (`pipe_common_inv && mma_extra_inv`) for `MmaSync` pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_inv::*;
use super::cta_mma_load_pre::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Pure frame lemma for `warp_mat::loaded`: preserves all non-destination `%r` slots and banks.
proof fn lemma_warp_mat_loaded_frame(
    th: ThreadState,
    halves: Map<int, u16>,
    r: Seq<int>,
    dst_r4: [Reg32; 4],
    trans: bool,
    lane: int,
)
    requires
        0 <= lane < 32,
        dst_r4[0].id < th.r.len() && dst_r4[1].id < th.r.len() && dst_r4[2].id < th.r.len()
            && dst_r4[3].id < th.r.len(),
    ensures
        ({
            let th2 = warp_mat::loaded(th, halves, r, dst_r4, trans, lane);
            &&& th2.pc == th.pc + 1
            &&& th2.mem == th.mem && th2.rd == th.rd && th2.p == th.p && th2.f == th.f && th2.h
                == th.h
            &&& th2.r.len() == th.r.len()
            &&& (forall|k: int|
                0 <= k < th.r.len() && k != dst_r4[0].id && k != dst_r4[1].id && k != dst_r4[2].id
                    && k != dst_r4[3].id ==> th2.r[k] == th.r[k])
            &&& (dst_r4[0].id != dst_r4[1].id && dst_r4[0].id != dst_r4[2].id && dst_r4[0].id
                != dst_r4[3].id && dst_r4[1].id != dst_r4[2].id && dst_r4[1].id != dst_r4[3].id
                && dst_r4[2].id != dst_r4[3].id ==> forall|j: int|
                0 <= j < 4 ==> th2.r[(#[trigger] dst_r4[j]).id as int] == Some(
                    warp_mat::packed(halves, r, trans, lane, j),
                ))
        }),
{
}

/// Constructive existence of a valid `cta_step_warp` for `LdMatrixX4B16` at `loads[li]`.
pub proof fn lemma_mma_step_load_exists(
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
) -> (post: CtaState)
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
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let ld = plan.compute->Mma_loads@[li];
            &&& cta_state_shapes(post, 32)
            &&& cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, ld.pc as nat)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[lane]).pc == ld.pc as nat + 1)
        }),
{
    hide(warp_mat::loaded);
    hide(warp_mat::valid_rows);
    hide(warp_mat::rows);
    hide(warp_mat::footprint);
    hide(warp_mat::matrix_addr);
    hide(warp_mat::destinations);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(smem_byte_readable);
    hide(smem_free_of_pending_loads);
    hide(record_smem_reads_rows);
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let ld = plan.compute->Mma_loads@[li];
    lemma_mma_load_pre_rows(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    lemma_mma_load_pre_elems(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 32) && (ld.pc as int) < lines.len() && ld.dst_r4[0].id
        != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id && ld.dst_r4[0].id
        != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id && ld.dst_r4[1].id
        != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id && lines[ld.pc as int] == (
    FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: ld.dst_r4, addr_r: ld.addr_r, trans: false },
    })) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        let _ = plan.compute->Mma_loads@[li];
    }
    let inst = lines[ld.pc as int]->Inst_inst;
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let r = warp_mat::rows(w_ws, ld.addr_r);
    let halves = smem_halves(pre.smem);
    let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
    let acq_w = tma_acq_join_range(pre.tma_acquired, 0, 32);
    let clk_w = vc_w[0] + 1;
    let vc_after = vc_w.update(0, clk_w);
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    let next_threads = Seq::new(
        32,
        |lane: int| warp_mat::loaded(w_pre[lane], halves, r, ld.dst_r4, false, lane),
    );
    assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] next_threads[lane]).pc
        == ld.pc as nat + 1 by {
        reveal(warp_mat::loaded);
        assert(w_pre[lane] == pre.threads[lane]);
    }
    let d = ld.dst_r4;
    let next_packed = Seq::new(
        32,
        |lane: int|
            pre.packed_regs[lane].insert(
                (d[0].id, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 0, 0),
                )->Some_0,
            ).insert(
                (d[0].id, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 0, 1),
                )->Some_0,
            ).insert(
                (d[1].id, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 1, 0),
                )->Some_0,
            ).insert(
                (d[1].id, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 1, 1),
                )->Some_0,
            ).insert(
                (d[2].id, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 2, 0),
                )->Some_0,
            ).insert(
                (d[2].id, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 2, 1),
                )->Some_0,
            ).insert(
                (d[3].id, 0int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 3, 0),
                )->Some_0,
            ).insert(
                (d[3].id, 1int),
                smem_ideal_typed(
                    Storage::Bf16,
                    pre.smem_ideal,
                    warp_mat::matrix_addr(r, false, lane, 3, 1),
                )->Some_0,
            ),
    );
    let post = CtaState {
        threads: next_threads,
        packed_regs: next_packed,
        smem_last_reads: record_smem_reads_rows(pre.smem_last_reads, int_seq_set(r), 0nat, clk_w),
        vclock: Seq::new(32, |_: int| vc_after),
        tma_acquired: Seq::new(32, |_: int| acq_w),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, 0, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    assert(cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, ld.pc as nat)) by {
        let w_iv_step = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: pre.ideal_regs[32 * 0 + lane], words: pre.global_ideal },
        );
        assert(w_ws.ideals =~= w_iv_step);
        assert(w_ws == rounds::WarpState {
            threads: pre.threads.subrange(32 * 0int, 32 * 0int + 32),
            ideals: w_iv_step,
            traces: pre.events.subrange(32 * 0int, 32 * 0int + 32),
        });
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == ld.pc as nat
            && pre.warp_branch_history[32 * 0 + lane] == pre.warp_branch_history[32 * 0int] by {
            let _ = g.t_iter[lane];
            assert(32 * 0 + lane == lane && 32 * 0int == 0);
            assert(w_pre[lane] == pre.threads[lane]);
        }
        assert forall|t: int| 0 <= t < 32 implies #[trigger] wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            inst,
        ) by {
            assert(pre.pending_wgmmas.len() == 0);
        }
        assert forall|lane: int, i: int, h: int|
            0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
            let ma = #[trigger] warp_mat::matrix_addr(r, false, lane, i, h);
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some
            &&& post.packed_regs[lane].get((d[i].id, h)) == smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                ma,
            )
        } by {
            let ma = warp_mat::matrix_addr(r, false, lane, i, h);
            assert(smem_ideal_typed(Storage::Bf16, pre.smem_ideal, ma) is Some);
            if i == 0 && h == 0 {
            } else if i == 0 && h == 1 {
            } else if i == 1 && h == 0 {
            } else if i == 1 && h == 1 {
            } else if i == 2 && h == 0 {
            } else if i == 2 && h == 1 {
            } else if i == 3 && h == 0 {
            } else {
                assert(i == 3 && h == 1);
            }
        }
        assert forall|lane: int, k: (u32, int)|
            0 <= lane < 32 && k.0 != d[0].id && k.0 != d[1].id && k.0 != d[2].id && k.0
                != d[3].id implies (#[trigger] post.packed_regs[lane].get(k))
            == pre.packed_regs[lane].get(k) by {}
        reveal(cta_step_warp);
        let _ = placement::general_binding(l, place, plan.rl.arena_region);
        assert(post.threads.subrange(0, 32) =~= next_threads);
        assert(post.vclock =~= Seq::new(
            32,
            |t: int|
                if 0 <= t < 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ));
        assert(post.tma_acquired =~= Seq::new(
            32,
            |t: int|
                if 0 <= t < 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                },
        ));
    }
    post
}

/// Isolated symbolic-agreement preservation across `LdMatrixX4B16` for one lane.
proof fn lemma_ldmatrix_sym_agrees(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    sym: SymRegFile,
    nsym: SymRegFile,
    dst_r4: [Reg32; 4],
    pre_th: ThreadState,
    post_th: ThreadState,
    iv: IdealValues,
)
    requires
        sym.agrees(s, l, inp, place, ctx, ec, pre_th, iv),
        nsym.r@.len() == sym.r@.len(),
        nsym.rd@ == sym.rd@ && nsym.p@ == sym.p@ && nsym.f@ == sym.f@,
        forall|r: int|
            0 <= r < sym.r@.len() ==> #[trigger] ldmatrix_r_slot_ok(sym, nsym, dst_r4, r),
        post_th.mem == pre_th.mem && post_th.rd == pre_th.rd && post_th.p == pre_th.p && post_th.f
            == pre_th.f && post_th.h == pre_th.h,
        post_th.r.len() == pre_th.r.len(),
        forall|k: int|
            0 <= k < pre_th.r.len() && k != dst_r4[0].id && k != dst_r4[1].id && k != dst_r4[2].id
                && k != dst_r4[3].id ==> post_th.r[k] == pre_th.r[k],
    ensures
        nsym.agrees(s, l, inp, place, ctx, ec, post_th, iv),
{
    hide(Storage::decode);
    hide(Cut::point);
    reveal(SymRegFile::agrees);
    assert forall|k: int| 0 <= k < nsym.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] nsym.r@[k],
    ) {
        Some(v) => 0 <= v < 4294967296 && post_th.r[k] == Some(v),
        None => true,
    } by {
        assert(ldmatrix_r_slot_ok(sym, nsym, dst_r4, k));
        let _ = sym.r@[k];
    }
    assert forall|k: int| 0 <= k < nsym.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] nsym.rd@[k],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && post_th.rd[k] == Some(v),
        None => true,
    } by {
        let _ = sym.rd@[k];
    }
    assert forall|k: int| 0 <= k < nsym.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] nsym.p@[k],
    ) {
        Some(b) => post_th.p[k] == Some(b),
        None => true,
    } by {
        let _ = sym.p@[k];
    }
    assert forall|k: int| 0 <= k < nsym.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] nsym.f@[k],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && post_th.f[k]
            == Some(bits) && ideal_reg(post_th, iv, RegF32 { id: k as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, nsym.f@[k]) ==> iv.regs.get(k as u32) == Some(cut)),
        None => true,
    } by {
        let _ = sym.f@[k];
    }
}

/// Helper: prove `pipe_ghost_ok` after any `cta_step_warp` on `loads[li]`.
proof fn lemma_mma_load_post_ghost(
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
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    li: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_state_shapes(post, 32),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let loads = plan.compute->Mma_loads@;
            let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
            let vc_after = vc_w.update(0, vc_w[0] + 1);
            &&& 0 <= li < loads.len()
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
            &&& cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, loads[li].pc as nat)
            &&& g2 == (if li == 0 {
                PipeGhost {
                    k_col: g.k_col + 1,
                    ta: tma_active_idle(),
                    rem_arrive: 32,
                    col_end_vc: vc_after,
                    t_arrived: Seq::new(32, |_: int| false),
                    ..g
                }
            } else {
                PipeGhost { col_end_vc: vc_after, ..g }
            })
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)
        }),
{
    hide(warp_mat::loaded);
    hide(warp_mat::rows);
    hide(smem_halves);
    hide(Storage::decode);
    hide(Cut::point);
    hide(kernel_lines);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let loads = plan.compute->Mma_loads@;
    let ld = loads[li];
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 32) && plan.compute is Mma) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::compute_valid);
    }
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    assert(plan.barsync_pc < plan.loop_br_pc && plan.loop_br_pc < plan.wait_full_pc
        && plan.wait_full_pc + 1 < loads[0].pc && col_advance_pc(plan) == loads[0].pc
        && plan.wait_full_pc + 1 < ld.pc && ld.pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && plan.store_sites@.len()
        == plan.kind.num_acc() && ld.pc != compute_last_pc(plan) && (forall|j: int|
        0 <= j < 4 ==> (ld.dst_r4[j].id as int) < plan.sym_at@[ld.pc as int].r@.len())
        && lines[ld.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: ld.dst_r4, addr_r: ld.addr_r, trans: false },
    }) && plan.sym_at@[(ld.pc + 1) as int].r@.len() == plan.sym_at@[ld.pc as int].r@.len()
        && plan.sym_at@[(ld.pc + 1) as int].rd@ == plan.sym_at@[ld.pc as int].rd@ && plan.sym_at@[(
    ld.pc + 1) as int].p@ == plan.sym_at@[ld.pc as int].p@ && plan.sym_at@[(ld.pc + 1) as int].f@
        == plan.sym_at@[ld.pc as int].f@ && (forall|r: int|
        0 <= r < plan.sym_at@[ld.pc as int].r@.len() ==> #[trigger] ldmatrix_r_slot_ok(
            plan.sym_at@[ld.pc as int],
            plan.sym_at@[(ld.pc + 1) as int],
            ld.dst_r4,
            r,
        ))) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_steps_disjoint);
        let _ = loads[li];
        let steps = plan.compute->Mma_steps@;
        assert(steps.len() > 0) by (nonlinear_arith)
            requires
                match plan.kind {
                    PipelineKind::MmaSync { m_panels, n_panels, k_steps } => (m_panels == 1
                        || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4) && (
                    k_steps == 1 || k_steps == 2 || k_steps == 4) && steps.len() == (
                    m_panels as nat) * (n_panels as nat) * (k_steps as nat),
                    _ => false,
                },
        ;
        let _ = steps[steps.len() - 1];
    }
    let w_ws = mma_warp0_ws(pre);
    let r = warp_mat::rows(w_ws, ld.addr_r);
    assert(post.pending_stores == pre.pending_stores && post.ideal_regs == pre.ideal_regs
        && post.global_ideal == pre.global_ideal && (forall|u: int|
        0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == ld.pc as nat && post.threads[u]
            == warp_mat::loaded(pre.threads[u], smem_halves(pre.smem), r, ld.dst_r4, false, u)))
        by {
        reveal(cta_step_warp);
        reveal(warp_mat::rows);
        assert forall|u: int| 0 <= u < 32 implies (#[trigger] pre.threads[u]).pc == ld.pc as nat
            && post.threads[u] == warp_mat::loaded(
            pre.threads[u],
            smem_halves(pre.smem),
            r,
            ld.dst_r4,
            false,
            u,
        ) by {
            assert(pre.threads.subrange(0, 32)[u] == pre.threads[u]);
            assert(post.threads.subrange(0, 32)[u] == post.threads[u]);
        }
        assert(post.ideal_regs =~= pre.ideal_regs) by {
            assert forall|u: int| 0 <= u < 32 implies post.ideal_regs[u] == pre.ideal_regs[u] by {
                assert(post.threads.subrange(0, 32)[u] == post.threads[u]);
                assert(post.ideal_regs[32 * 0 + u] == pre.ideal_regs[32 * 0 + u]);
            }
        }
    }
    assert(g.phase == 1 && (li == 0 ==> g.k_col < num_iters)) by {
        reveal(pipe_ghost_ok);
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[0];
        }
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
    }
    reveal(pipe_ghost_ok);
    assert forall|u: int| 0 <= u < 32 implies pipe_ghost_thread_ok(
        s,
        l,
        inp,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        post,
        #[trigger] post.threads[u],
        g2,
        u,
    ) by {
        let _ = pre.threads[u];
        let ec = thread_eval_ctx(l, inp, plan, g2, u);
        let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
        assert(ec == thread_eval_ctx(l, inp, plan, g, u));
        lemma_agrees_shapes(
            &plan.sym_at@[ld.pc as int],
            s,
            l,
            inp,
            place,
            members[u],
            ec,
            pre.threads[u],
            iv,
        );
        lemma_warp_mat_loaded_frame(pre.threads[u], smem_halves(pre.smem), r, ld.dst_r4, false, u);
        assert forall|ai: int| 0 <= ai < plan.kind.num_acc() implies #[trigger] acc_elem_ok(
            plan,
            inp,
            members[0],
            g2,
            u,
            ai,
        ) by {
            assert(acc_elem_ok(plan, inp, members[0], g, u, ai));
        }
        lemma_ldmatrix_sym_agrees(
            s,
            l,
            inp,
            place,
            members[u],
            ec,
            plan.sym_at@[ld.pc as int],
            plan.sym_at@[(ld.pc + 1) as int],
            ld.dst_r4,
            pre.threads[u],
            post.threads[u],
            iv,
        );
    }
}

/// Helper: prove `pipe_common_inv` after any `cta_step_warp` on `loads[li]`.
proof fn lemma_mma_load_post_common(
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
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    li: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_state_shapes(post, 32),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let loads = plan.compute->Mma_loads@;
            let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
            let vc_after = vc_w.update(0, vc_w[0] + 1);
            &&& 0 <= li < loads.len()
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
            &&& cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, loads[li].pc as nat)
            &&& g2 == (if li == 0 {
                PipeGhost {
                    k_col: g.k_col + 1,
                    ta: tma_active_idle(),
                    rem_arrive: 32,
                    col_end_vc: vc_after,
                    t_arrived: Seq::new(32, |_: int| false),
                    ..g
                }
            } else {
                PipeGhost { col_end_vc: vc_after, ..g }
            })
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, post, g2)
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let loads = plan.compute->Mma_loads@;
    let ld = loads[li];
    let stgs = plan.rl.stages as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    lemma_mma_load_post_ghost(s, p, l, inp, base, mem, choices, svc, plan, c, pre, post, g, g2, li);
    assert(cta_state_shapes(pre, 32) && plan.compute is Mma && stgs >= 2) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::compute_valid);
    }
    assert(forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == ld.pc as nat)
        by {
        reveal(cta_step_warp);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[lane]).pc
            == ld.pc as nat by {
            assert(pre.threads.subrange(0, 32)[lane] == pre.threads[lane]);
        }
    }
    lemma_mma_load_pre_rows(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    let k_prev: nat = if li == 0 {
        g.k_col
    } else {
        (g.k_col - 1) as nat
    };
    let s_prev = k_prev % stgs;
    let lap_prev = k_prev / stgs;
    lemma_mod_bound(k_prev as int, stgs as int);
    assert(plan.rl.valid(s, l, &plan.cs) && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc
        < plan.loop_br_pc && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1
        < plan.wait_empty_pc && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1
        < plan.wait_full_pc && plan.wait_full_pc + 1 < loads[0].pc && col_advance_pc(plan)
        == loads[0].pc && loads[0].pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len() && plan.store_sites@.len()
        == plan.kind.num_acc() && plan.wait_full_pc + 1 < ld.pc && ld.pc < plan.arrive_empty_pc && (
    li > 0 ==> loads[0].pc < ld.pc) && lines[ld.pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: ld.dst_r4, addr_r: ld.addr_r, trans: false },
    })) by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = loads[li];
    }
    let w_ws = mma_warp0_ws(pre);
    let r = warp_mat::rows(w_ws, ld.addr_r);
    let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
    let clk_w = vc_w[0] + 1;
    let vc_after = vc_w.update(0, clk_w);
    let acq_w = tma_acq_join_range(pre.tma_acquired, 0, 32);
    assert(forall|u: int, v: int|
        0 <= u < 32 && 0 <= v < 32 ==> vc_after[v] >= pre.vclock[u][v] && post.vclock[u] == vc_after
            && post.tma_acquired[u] == acq_w) by {
        reveal(cta_step_warp);
        reveal(pipe_ghost_ok);
        assert forall|u: int, v: int| 0 <= u < 32 && 0 <= v < 32 implies vc_after[v]
            >= pre.vclock[u][v] by {
            lemma_vclock_join_ge(pre.vclock, 0, 32, 32, u, v);
        }
    }
    assert(forall|row_a: int| #[trigger]
        int_seq_set(r).contains(row_a) ==> {
            let sa = slot_a_addr(l, place, plan.rl, s_prev);
            let sb = slot_b_addr(l, place, plan.rl, s_prev);
            (sa <= row_a && row_a + 16 <= sa + plan.rl.a_bytes) || (sb <= row_a && row_a + 16 <= sb
                + plan.rl.b_bytes)
        }) by {
        assert forall|row_a: int| #[trigger] int_seq_set(r).contains(row_a) implies {
            let sa = slot_a_addr(l, place, plan.rl, s_prev);
            let sb = slot_b_addr(l, place, plan.rl, s_prev);
            (sa <= row_a && row_a + 16 <= sa + plan.rl.a_bytes) || (sb <= row_a && row_a + 16 <= sb
                + plan.rl.b_bytes)
        } by {
            lemma_int_seq_set_elem(r, row_a);
        }
    }
    if li == 0 {
        reveal(pipe_phase1_ok);
        reveal(cta_step_warp);
        lemma_ring_advance_col(
            s,
            l,
            &plan.cs,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.col_end_vc,
            pre,
            post,
            int_seq_set(r),
            vc_after,
            clk_w,
        );
    } else {
        reveal(pipe_phase1_ok);
        reveal(cta_step_warp);
        assert forall|u: int| 0 <= u < 32 implies vc_after[u] >= g.col_end_vc[u] by {
            let _ = pre.threads[0];
            assert(pre.vclock[0][u] >= g.col_end_vc[u]);
        }
        lemma_ring_record_extra_reads(
            s,
            l,
            &plan.cs,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g.col_end_vc,
            pre,
            post,
            int_seq_set(r),
            vc_after,
            clk_w,
        );
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        reveal(cta_step_warp);
        if li == 0 {
            lemma_count_unarrived_all_false(g2.t_arrived, 32);
        }
        let _ = pre.threads[0];
        assert(thread_passed_wait_full(lines, plan, pre, 0));
        lemma_tma_acq_join_ge(
            pre.tma_acquired,
            0,
            32,
            0,
            full_bar_addr(l, place, plan.rl, s_prev),
            lap_prev,
        );
        assert forall|u: int| 0 <= u < 32 implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
            assert(post.threads.subrange(0, 32)[u] == post.threads[u]);
            assert(post.threads[u].pc == ld.pc as nat + 1);
            assert(thread_passed_wait_full(lines, plan, pre, u));
            assert(thread_passed_wait_full(lines, plan, post, u));
        }
    }
    assert(pre.threads.len() == 32 && post.events == pre.events && post.global_ideal
        == pre.global_ideal && (forall|u: int|
        0 <= u < 32 ==> pre.threads[u].pc <= plan.loop_exit_pc && post.threads[u].pc
            <= plan.loop_exit_pc)) by {
        reveal(pipe_ghost_ok);
        reveal(cta_step_warp);
        assert forall|u: int| 0 <= u < 32 implies post.threads[u].pc <= plan.loop_exit_pc by {
            assert(post.threads.subrange(0, 32)[u] == post.threads[u]);
        }
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
}

/// Preservation of `pipe_common_inv && mma_extra_inv` across any `cta_step_warp` on `loads[li]`.
pub proof fn lemma_mma_step_load_preserve(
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
    post: CtaState,
    g: PipeGhost,
    li: int,
) -> (g2: PipeGhost)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_state_shapes(post, 32),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& match &plan.compute {
                ComputeSites::Mma { loads, .. } => 0 <= li < loads@.len() && cta_step_warp(
                    l,
                    svc,
                    c,
                    place,
                    lines,
                    members,
                    pre,
                    post,
                    0,
                    loads@[li].pc as nat,
                ),
                _ => false,
            }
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
        }),
    ensures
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
                post,
                g2,
            )
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, post, g2)
            &&& g2.t_iter == g.t_iter
            &&& post.pending_loads == pre.pending_loads
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let ld = loads[li];
    let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
    let vc_after = vc_w.update(0, vc_w[0] + 1);
    let g2 = if li == 0 {
        PipeGhost {
            k_col: g.k_col + 1,
            ta: tma_active_idle(),
            rem_arrive: 32,
            col_end_vc: vc_after,
            t_arrived: Seq::new(32, |_: int| false),
            ..g
        }
    } else {
        PipeGhost { col_end_vc: vc_after, ..g }
    };
    lemma_mma_load_post_common(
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
        pre,
        post,
        g,
        g2,
        li,
    );
    assert(cta_state_shapes(pre, 32) && plan.compute is Mma) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::compute_valid);
    }
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    assert(forall|lane: int| 0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == ld.pc as nat)
        by {
        reveal(cta_step_warp);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.threads[lane]).pc
            == ld.pc as nat by {
            assert(pre.threads.subrange(0, 32)[lane] == pre.threads[lane]);
        }
    }
    lemma_mma_load_pre_rows(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    lemma_mma_load_pre_elems(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, li);
    assert(plan.wait_full_pc + 1 < ld.pc && ld.pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_exit_pc && (li > 0 ==> loads[0].pc < ld.pc) && mma_loads_sorted(loads)
        && mma_steps_sorted(steps) && mma_loads_steps_disjoint(loads, steps) && ld.dst_r4[0].id
        != ld.dst_r4[1].id && ld.dst_r4[0].id != ld.dst_r4[2].id && ld.dst_r4[0].id
        != ld.dst_r4[3].id && ld.dst_r4[1].id != ld.dst_r4[2].id && ld.dst_r4[1].id
        != ld.dst_r4[3].id && ld.dst_r4[2].id != ld.dst_r4[3].id && lines[ld.pc as int] == (
    FlatPtxLine::Inst {
        inst: KernelInst::LdMatrixX4B16 { dst_r4: ld.dst_r4, addr_r: ld.addr_r, trans: false },
    })) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = loads[li];
    }
    assert(post.pending_wgmmas.len() == 0 && post.pending_loads == pre.pending_loads && post.smem
        == pre.smem && post.smem_ideal == pre.smem_ideal && (forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] post.threads[lane]).pc == ld.pc as nat + 1)) by {
        reveal(cta_step_warp);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] post.threads[lane]).pc
            == ld.pc as nat + 1 by {
            assert(post.threads.subrange(0, 32)[lane] == post.threads[lane]);
        }
    }
    assert(mma_lockstep_ok(plan, post, g2)) by {
        reveal(mma_lockstep_ok);
    }
    assert(prev_tiles_data_ok(
        s,
        l,
        inp,
        place,
        members[0],
        mem,
        plan.rl,
        (g2.k_col - 1) as nat,
        post,
    )) by {
        reveal(prev_tiles_data_ok);
    }
    assert(mma_regs_ok(inp, lines, members[0], plan, post, g2)) by {
        reveal(mma_regs_ok);
        reveal(mma_loads_sorted);
        reveal(cta_step_warp);
        let k_prev = (g2.k_col - 1) as nat;
        let w_ws = mma_warp0_ws(pre);
        let r = warp_mat::rows(w_ws, ld.addr_r);
        let halves = smem_halves(pre.smem);
        assert forall|lane: int, li2: int, j: int|
            0 <= lane < 32 && 0 <= li2 < loads.len() && 0 <= j
                < 4 implies #[trigger] mma_reg_slot_ok(
            inp,
            lines,
            members[0],
            plan,
            post,
            g2,
            lane,
            li2,
            j,
        ) by {
            let ld2 = loads[li2];
            let rid = ld2.dst_r4[j].id;
            if g2.t_iter[lane] == k_prev && (loads[0].pc as nat) < post.threads[lane].pc <= (
            steps.last().pc as nat) && mma_load_reg_live(
                lines,
                ld2.pc,
                post.threads[lane].pc,
                rid,
            ) {
                assert(post.threads.subrange(0, 32)[lane] == post.threads[lane]);
                if li2 == li {
                    let ma0 = warp_mat::matrix_addr(r, false, lane, j, 0);
                    let ma1 = warp_mat::matrix_addr(r, false, lane, j, 1);
                    let _ = ma0;
                    let _ = ma1;
                    assert(post.threads[lane] == warp_mat::loaded(
                        pre.threads[lane],
                        halves,
                        r,
                        ld.dst_r4,
                        false,
                        lane,
                    ));
                    assert(post.threads[lane].r[rid as int] == Some(
                        warp_mat::packed(halves, r, false, lane, j),
                    ));
                    assert(post.packed_regs[lane].get((rid, 0int)) == smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        ma0,
                    ));
                    assert(post.packed_regs[lane].get((rid, 1int)) == smem_ideal_typed(
                        Storage::Bf16,
                        pre.smem_ideal,
                        ma1,
                    ));
                } else {
                    assert(li2 < li);
                    assert(ld2.pc < ld.pc);
                    assert(!line_writes_r(lines[ld.pc as int], rid));
                    assert(rid != ld.dst_r4[0].id && rid != ld.dst_r4[1].id && rid
                        != ld.dst_r4[2].id && rid != ld.dst_r4[3].id);
                    assert(mma_reg_slot_ok(inp, lines, members[0], plan, pre, g, lane, li2, j));
                    assert(post.threads[lane].r[rid as int] == pre.threads[lane].r[rid as int]);
                    assert(post.packed_regs[lane].get((rid, 0int)) == pre.packed_regs[lane].get(
                        (rid, 0int),
                    ));
                    assert(post.packed_regs[lane].get((rid, 1int)) == pre.packed_regs[lane].get(
                        (rid, 1int),
                    ));
                }
            }
        }
    }
    assert(mma_acc_steps_ok(plan, post, g2)) by {
        reveal(mma_acc_steps_ok);
        reveal(mma_loads_steps_disjoint);
        let (m_panels, n_panels) = match plan.kind {
            PipelineKind::MmaSync { m_panels, n_panels, .. } => (m_panels, n_panels),
            _ => (1u32, 1u32),
        };
        assert forall|lane: int, mp: int, np: int, j: int|
            0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
                < 4 implies #[trigger] mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j) by {
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, mp, np, j));
            lemma_panel_steps_step_pc(
                steps,
                steps.len() as int,
                ld.pc as nat,
                mp as u32,
                np as u32,
                None,
            );
        }
    }
    g2
}

} // verus!
