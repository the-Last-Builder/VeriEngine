//! Phase-0 synchronization transitions (`MbarrierInit`, `FenceMbarrierInitReleaseCluster`,
//! `BarSync`) and shared symbolic barrier/parity resolution helpers.
use super::cta_common::*;
use super::cta_inv::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_val::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Resolve `MbarTarget` via `mbar_target_matches` and `SymRegFile::agrees`.
pub proof fn lemma_mbar_target_resolves(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    sym: SymRegFile,
    th: ThreadState,
    iv: IdealValues,
    target: MbarTarget,
    region: u32,
    slot_stride: u32,
    const_off: u32,
)
    requires
        sym.agrees(s, l, inp, place, ctx, ec, th, iv),
        mbar_target_matches(sym, target, region, slot_stride, const_off),
        placement::general_binding(l, place, region) is Some,
        ec.stages >= 2,
        ({
            let r = placement::general_binding(l, place, region)->Some_0;
            let slot = (ec.iter % ec.stages) as int;
            let off = slot * (slot_stride as int) + (const_off as int);
            r.base % 8 == 0 && off >= 0 && off % 8 == 0 && off + 8 <= r.bytes as int
        }),
    ensures
        ({
            let base = placement::general_binding(l, place, region)->Some_0.base as int;
            let slot = (ec.iter % ec.stages) as int;
            resolve_mbar_target(l, place, th, target) == Some(
                base + slot * (slot_stride as int) + (const_off as int),
            )
        }),
{
    reveal(SymRegFile::agrees);
    let r = placement::general_binding(l, place, region)->Some_0;
    let slot = (ec.iter % ec.stages) as int;
    match target {
        MbarTarget::AddrReg { addr } => {
            let _ = sym.r@[addr.id as int];
            let off = slot * (slot_stride as int) + (const_off as int);
            let a = (r.base as int) + off;
            assert(a % 8 == 0) by (nonlinear_arith)
                requires
                    r.base % 8 == 0,
                    off % 8 == 0,
                    a == (r.base as int) + off,
            ;
            assert(r.base <= a && a + 8 <= r.base + r.bytes);
            assert(placement::general_binding(l, place, region) == Some(r));
        },
        MbarTarget::StaticRegion { .. } => {
            assert(slot * 0 == 0) by (nonlinear_arith);
        },
    }
}

/// Resolve `ParityOperand` via `parity_matches` and `SymRegFile::agrees`.
pub proof fn lemma_parity_resolves(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    sym: SymRegFile,
    th: ThreadState,
    iv: IdealValues,
    par: ParityOperand,
    want: SymU32,
)
    requires
        sym.agrees(s, l, inp, place, ctx, ec, th, iv),
        parity_matches(sym, par, want),
        ec.stages >= 2,
        want is RingParity || want is RingParityFlip,
    ensures
        ({
            let pbit = ((ec.iter / ec.stages) % 2) as int;
            transaction::resolve_parity(th, par) == Some(
                if want is RingParity {
                    pbit
                } else {
                    1 - pbit
                },
            )
        }),
{
    reveal(SymRegFile::agrees);
    match par {
        ParityOperand::Reg { reg } => {
            let _ = sym.r@[reg.id as int];
        },
        ParityOperand::Imm { .. } => {},
    }
}

/// Preserve `SymRegFile::agrees` across `MbarrierWaitParity` predicate update.
pub proof fn lemma_sym_agrees_wait_pred(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    ec: SymEvalCtx,
    pre_sym: SymRegFile,
    post_sym: SymRegFile,
    th: ThreadState,
    iv: IdealValues,
    pred: Pred,
    ready: bool,
)
    requires
        pre_sym.agrees(s, l, inp, place, ctx, ec, th, iv),
        (pred.id as int) < pre_sym.p@.len(),
        post_sym.r@ == pre_sym.r@ && post_sym.rd@ == pre_sym.rd@ && post_sym.f@ == pre_sym.f@,
        post_sym.p@.len() == pre_sym.p@.len(),
        forall|k: int|
            0 <= k < pre_sym.p@.len() ==> #[trigger] wait_pred_slot_ok(
                pre_sym,
                post_sym,
                pred.id,
                k,
            ),
    ensures
        post_sym.agrees(
            s,
            l,
            inp,
            place,
            ctx,
            ec,
            spec_with_pc(spec_set_p(th, pred.id, ready), th.pc + 1),
            iv,
        ),
{
    reveal(SymRegFile::agrees);
    let th2 = spec_with_pc(spec_set_p(th, pred.id, ready), th.pc + 1);
    assert forall|i: int| 0 <= i < post_sym.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] post_sym.r@[i],
    ) {
        Some(v) => 0 <= v < 4294967296 && th2.r[i] == Some(v),
        None => true,
    } by {
        let _ = pre_sym.r@[i];
    }
    assert forall|i: int| 0 <= i < post_sym.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec,
        #[trigger] post_sym.rd@[i],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && th2.rd[i] == Some(v),
        None => true,
    } by {
        let _ = pre_sym.rd@[i];
    }
    assert forall|i: int| 0 <= i < post_sym.p@.len() implies match eval_sym_pred(
        ctx,
        ec,
        #[trigger] post_sym.p@[i],
    ) {
        Some(b) => th2.p[i] == Some(b),
        None => true,
    } by {
        assert(wait_pred_slot_ok(pre_sym, post_sym, pred.id, i));
        let _ = pre_sym.p@[i];
    }
    assert forall|i: int| 0 <= i < post_sym.f@.len() implies match eval_sym_f32(
        ec,
        #[trigger] post_sym.f@[i],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th2.f[i]
            == Some(bits) && ideal_reg(th2, iv, RegF32 { id: i as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec, post_sym.f@[i]) ==> iv.regs.get(i as u32) == Some(cut)),
        None => true,
    } by {
        let _ = pre_sym.f@[i];
    }
}

/// Extract unchanged frame fields from `cta_step_single_thread` on sync / TMA instructions.
pub proof fn lemma_sync_inst_frame_fields(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        0 <= t < contexts.len(),
        cta_state_shapes(pre, contexts.len()),
        pre.threads[t].pc < lines.len(),
        match lines[pre.threads[t].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { .. }
                | KernelInst::MbarrierWaitParity { .. }
                | KernelInst::MbarrierArrive { .. }
                | KernelInst::MbarrierArriveExpectTx { .. }
                | KernelInst::TmaLoadG2S { .. }
                | KernelInst::FenceMbarrierInitReleaseCluster,
            } => true,
            _ => false,
        },
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, t),
    ensures
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal && post.events
            == pre.events,
        match lines[pre.threads[t].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::TmaLoadG2S { .. } } => true,
            _ => post.pending_loads == pre.pending_loads,
        },
        match lines[pre.threads[t].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { .. } } => post.barrier_phase_vclock
                == pre.barrier_phase_vclock && post.consumer_cursor == pre.consumer_cursor,
            _ => true,
        },
        post.pending_stores == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas,
        post.wgmma_seen_fence == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs,
        post.bar_epoch == pre.bar_epoch,
        post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history,
        forall|u: int|
            0 <= u < contexts.len() && u != t ==> post.vclock[u] == pre.vclock[u]
                && post.tma_acquired[u] == pre.tma_acquired[u] && post.consumer_cursor[u]
                == pre.consumer_cursor[u],
        forall|addr: int| #[trigger]
            pre.barriers.dom().contains(addr) && pre.barriers[addr].observed
                ==> post.barriers.dom().contains(addr) && (match lines[pre.threads[t].pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierWaitParity { .. },
                } => post.barriers[addr].observed,
                _ => true,
            }),
{
    reveal(cta_step_single_thread);
}

/// Phase-0 leader `MbarrierInit` step (`plan.init_sites@[site_idx]`) preserving `pipe_common_inv`.
pub proof fn lemma_pipe_step_init_bar(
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
    site_idx: int,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 0,
        0 <= site_idx < plan.init_sites@.len(),
        pre.threads[0].pc == plan.init_sites@[site_idx].pc as nat,
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, 0)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2 == post)
            &&& post.threads[0].pc == pre.threads[0].pc + 1
            &&& (forall|u: int|
                1 <= u < plan.rl.num_threads as int ==> post.threads[u] == pre.threads[u])
            &&& post.pending_loads == pre.pending_loads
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
            &&& g2.phase == 0 && g2.t_iter == g.t_iter && g2.acc_steps == g.acc_steps
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let st = plan.init_sites@[site_idx];
    let si = st.slot as nat;
    let reg = if st.is_full {
        plan.rl.full_region
    } else {
        plan.rl.empty_region
    };
    let expected = if st.is_full {
        1u32
    } else {
        plan.rl.num_threads
    };
    let addr = if st.is_full {
        full_bar_addr(l, place, plan.rl, si)
    } else {
        empty_bar_addr(l, place, plan.rl, si)
    };
    assert(plan.rl.valid(s, l, &plan.cs) && plan.rl.stages >= 2 && plan.rl.num_threads <= 128) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    assert(plan.init_br_pc < st.pc < plan.init_fence_pc && plan.init_fence_pc < plan.init_join_pc
        && plan.init_join_pc < plan.barsync_pc && plan.barsync_pc < plan.wait_full_pc
        && plan.wait_full_pc < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc
        + 1 == lines.len() && si < plan.rl.stages as nat && lines[st.pc as int] == (
    FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit { target: st.target, expected_arrivals: expected },
    }) && mbar_target_matches(
        plan.sym_at@[st.pc as int],
        st.target,
        reg,
        0,
        ((st.slot as int) * 8) as u32,
    ) && sym_subsumes(plan.sym_at@[st.pc as int], plan.sym_at@[(st.pc + 1) as int])
        && init_sites_sorted(plan.init_sites@) && plan.store_sites@.len() == plan.kind.num_acc())
        by {
        reveal(PipelinePlan::sites_valid);
    }
    lemma_init_sites_sorted_elim(plan.init_sites@);
    let ec0 = thread_eval_ctx(l, inp, plan, g, 0);
    let iv0 = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    assert(cta_state_shapes(pre, plan.rl.num_threads as nat) && plan.sym_at@[st.pc as int].agrees(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        pre.threads[0],
        iv0,
    )) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
    }
    lemma_mbar_target_resolves(
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        plan.sym_at@[st.pc as int],
        pre.threads[0],
        iv0,
        st.target,
        reg,
        0,
        ((st.slot as int) * 8) as u32,
    );
    assert(resolve_mbar_target(l, place, pre.threads[0], st.target) == Some(addr));
    assert(!pre.barriers.dom().contains(addr) && !g.init_fenced) by {
        reveal(pipe_phase0_threads_ok);
        reveal(pipe_phase0_bars_ok);
        let _ = pre.threads[0];
        if pre.barriers.dom().contains(addr) {
            let si2 = choose|si2: nat|
                si2 < plan.rl.stages as nat && ((g.init_full.contains(si2) && addr == full_bar_addr(
                    l,
                    place,
                    plan.rl,
                    si2,
                )) || (g.init_empty.contains(si2) && addr == empty_bar_addr(
                    l,
                    place,
                    plan.rl,
                    si2,
                )));
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, si2);
            if st.is_full {
                assert(si2 == si && g.init_full.contains(si));
                assert(phase0_init_full_ok(plan, pre.threads[0].pc, g, si));
                let j = choose|j: int|
                    0 <= j < plan.init_sites@.len() && (#[trigger] plan.init_sites@[j]).is_full
                        && plan.init_sites@[j].slot == si as u32 && (plan.init_sites@[j].pc as nat)
                        < pre.threads[0].pc;
                assert(j < site_idx || site_idx < j);
            } else {
                assert(si2 == si && g.init_empty.contains(si));
                assert(phase0_init_empty_ok(plan, pre.threads[0].pc, g, si));
                let j = choose|j: int|
                    0 <= j < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[j]).is_full
                        && plan.init_sites@[j].slot == si as u32 && (plan.init_sites@[j].pc as nat)
                        < pre.threads[0].pc;
                assert(j < site_idx || site_idx < j);
            }
        }
    }
    let post = {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_bars_ok);
        lemma_ring_init_mbar_step(
            s,
            l,
            &plan.cs,
            inp,
            place,
            lines,
            members,
            pre,
            plan.rl,
            addr,
            expected,
            st.target,
        )
    };
    assert(forall|p2: CtaState| #[trigger]
        cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2 == post) by {
        reveal(cta_step_single_thread);
    }
    lemma_sync_inst_frame_fields(s, l, inp, place, lines, members, pre, post, 0);
    let g2 = if st.is_full {
        PipeGhost { init_full: g.init_full.insert(si), ..g }
    } else {
        PipeGhost { init_empty: g.init_empty.insert(si), ..g }
    };
    lemma_sym_agrees_with_pc(
        plan.sym_at@[st.pc as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        pre.threads[0],
        (st.pc + 1) as nat,
        iv0,
    );
    lemma_sym_subsumes_agrees(
        plan.sym_at@[st.pc as int],
        plan.sym_at@[(st.pc + 1) as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        post.threads[0],
        iv0,
    );
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < plan.rl.num_threads as int implies pipe_ghost_thread_ok(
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
            assert(thread_eval_ctx(l, inp, plan, g2, u) == thread_eval_ctx(l, inp, plan, g, u));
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
        }
    }
    assert(pipe_phase0_threads_ok(plan, post, g2)) by {
        reveal(pipe_phase0_threads_ok);
        let n = plan.rl.num_threads as nat;
        let stgs = plan.rl.stages as nat;
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < n implies pipe_phase0_thread_ok(
            plan,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
        }
        assert forall|s2: nat| s2 < stgs implies #[trigger] phase0_init_full_ok(
            plan,
            post.threads[0].pc,
            g2,
            s2,
        ) by {
            assert(phase0_init_full_ok(plan, pre.threads[0].pc, g, s2));
            if st.is_full && s2 == si {
                assert(plan.init_sites@[site_idx].pc < post.threads[0].pc);
            } else {
                if g2.init_full.contains(s2) {
                    let j = choose|j: int|
                        0 <= j < plan.init_sites@.len() && (#[trigger] plan.init_sites@[j]).is_full
                            && plan.init_sites@[j].slot == s2 as u32 && (
                        plan.init_sites@[j].pc as nat) < pre.threads[0].pc;
                    assert((plan.init_sites@[j].pc as nat) < post.threads[0].pc);
                }
                if exists|j: int|
                    0 <= j < plan.init_sites@.len() && (#[trigger] plan.init_sites@[j]).is_full
                        && plan.init_sites@[j].slot == s2 as u32 && (plan.init_sites@[j].pc as nat)
                        < post.threads[0].pc {
                    let j = choose|j: int|
                        0 <= j < plan.init_sites@.len() && (#[trigger] plan.init_sites@[j]).is_full
                            && plan.init_sites@[j].slot == s2 as u32 && (
                        plan.init_sites@[j].pc as nat) < post.threads[0].pc;
                    assert(j != site_idx);
                    assert((plan.init_sites@[j].pc as nat) < pre.threads[0].pc);
                }
            }
        }
        assert forall|s2: nat| s2 < stgs implies #[trigger] phase0_init_empty_ok(
            plan,
            post.threads[0].pc,
            g2,
            s2,
        ) by {
            assert(phase0_init_empty_ok(plan, pre.threads[0].pc, g, s2));
            if !st.is_full && s2 == si {
                assert(plan.init_sites@[site_idx].pc < post.threads[0].pc);
            } else {
                if g2.init_empty.contains(s2) {
                    let j = choose|j: int|
                        0 <= j < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[j]).is_full
                            && plan.init_sites@[j].slot == s2 as u32 && (
                        plan.init_sites@[j].pc as nat) < pre.threads[0].pc;
                    assert((plan.init_sites@[j].pc as nat) < post.threads[0].pc);
                }
                if exists|j: int|
                    0 <= j < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[j]).is_full
                        && plan.init_sites@[j].slot == s2 as u32 && (plan.init_sites@[j].pc as nat)
                        < post.threads[0].pc {
                    let j = choose|j: int|
                        0 <= j < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[j]).is_full
                            && plan.init_sites@[j].slot == s2 as u32 && (
                        plan.init_sites@[j].pc as nat) < post.threads[0].pc;
                    assert(j != site_idx);
                    assert((plan.init_sites@[j].pc as nat) < pre.threads[0].pc);
                }
            }
        }
    }
    assert(pipe_phase0_bars_ok(l, place, plan, post, g2)) by {
        reveal(pipe_phase0_bars_ok);
        let stgs = plan.rl.stages as nat;
        assert forall|a: int| #[trigger]
            post.barriers.dom().contains(a) <==> exists|s2: nat|
                s2 < stgs && ((g2.init_full.contains(s2) && a == full_bar_addr(
                    l,
                    place,
                    plan.rl,
                    s2,
                )) || (g2.init_empty.contains(s2) && a == empty_bar_addr(
                    l,
                    place,
                    plan.rl,
                    s2,
                ))) by {
            if a == addr {
                assert(si < stgs && ((g2.init_full.contains(si) && a == full_bar_addr(
                    l,
                    place,
                    plan.rl,
                    si,
                )) || (g2.init_empty.contains(si) && a == empty_bar_addr(l, place, plan.rl, si))));
            } else {
                if pre.barriers.dom().contains(a) {
                    let s2 = choose|s2: nat|
                        s2 < stgs && ((g.init_full.contains(s2) && a == full_bar_addr(
                            l,
                            place,
                            plan.rl,
                            s2,
                        )) || (g.init_empty.contains(s2) && a == empty_bar_addr(
                            l,
                            place,
                            plan.rl,
                            s2,
                        )));
                    assert(s2 < stgs && ((g2.init_full.contains(s2) && a == full_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    )) || (g2.init_empty.contains(s2) && a == empty_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    ))));
                }
                if exists|s2: nat|
                    s2 < stgs && ((g2.init_full.contains(s2) && a == full_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    )) || (g2.init_empty.contains(s2) && a == empty_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    ))) {
                    let s2 = choose|s2: nat|
                        s2 < stgs && ((g2.init_full.contains(s2) && a == full_bar_addr(
                            l,
                            place,
                            plan.rl,
                            s2,
                        )) || (g2.init_empty.contains(s2) && a == empty_bar_addr(
                            l,
                            place,
                            plan.rl,
                            s2,
                        )));
                    assert(s2 < stgs && ((g.init_full.contains(s2) && a == full_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    )) || (g.init_empty.contains(s2) && a == empty_bar_addr(
                        l,
                        place,
                        plan.rl,
                        s2,
                    ))));
                }
            }
        }
        assert forall|s2: nat| s2 < stgs && g2.init_full.contains(s2) implies {
            let mf = #[trigger] full_bar_addr(l, place, plan.rl, s2);
            post.barriers[mf] == phase::start(mf, 1) && post.barrier_init_owner.dom().contains(mf)
                && post.barrier_init_owner[mf] == 0 && post.barrier_released.dom().contains(mf)
                && !post.barrier_released[mf]
        } by {
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, s2);
        }
        assert forall|s2: nat| s2 < stgs && g2.init_empty.contains(s2) implies {
            let me = #[trigger] empty_bar_addr(l, place, plan.rl, s2);
            post.barriers[me] == phase::start(me, plan.rl.num_threads as nat)
                && post.barrier_init_owner.dom().contains(me) && post.barrier_init_owner[me] == 0
                && post.barrier_released.dom().contains(me) && !post.barrier_released[me]
        } by {
            lemma_ring_bar_addrs_distinct(s, l, &plan.cs, place, plan.rl, si, s2);
        }
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

/// Phase-0 leader `FenceMbarrierInitReleaseCluster` step preserving `pipe_common_inv`.
pub proof fn lemma_pipe_step_init_fence(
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
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 0,
        pre.threads[0].pc == plan.init_fence_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step_single_thread(s, l, inp, place, lines, members, pre, post, 0)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2 == post)
            &&& post.threads[0].pc == pre.threads[0].pc + 1
            &&& (forall|u: int|
                1 <= u < plan.rl.num_threads as int ==> post.threads[u] == pre.threads[u])
            &&& post.pending_loads == pre.pending_loads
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
            &&& g2.phase == 0 && g2.init_fenced && g2.t_iter == g.t_iter && g2.acc_steps
                == g.acc_steps
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let fpc = plan.init_fence_pc;
    assert(plan.rl.valid(s, l, &plan.cs) && plan.rl.stages >= 2) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(pre.threads.len() == plan.rl.num_threads as nat && pre.vclock.len()
        == plan.rl.num_threads as nat && pre.vclock[0].len() == plan.rl.num_threads as nat) by {
        reveal(pipe_ghost_ok);
    }
    assert(plan.init_br_pc < fpc && fpc < plan.init_join_pc && plan.init_join_pc < plan.barsync_pc
        && plan.barsync_pc < plan.wait_full_pc && plan.wait_full_pc < plan.loop_exit_pc
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len() && lines[fpc as int]
        == (FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster })
        && sym_subsumes(plan.sym_at@[fpc as int], plan.sym_at@[(fpc + 1) as int])
        && plan.store_sites@.len() == plan.kind.num_acc() && (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc < fpc)) by {
        reveal(PipelinePlan::sites_valid);
    }
    let th0 = pre.threads[0];
    let clk = pre.vclock[0][0] + 1;
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th0, th0.pc + 1)),
        barrier_released: next_barrier_released(pre, 0),
        barrier_release_clock: next_barrier_release_clock(pre, 0, clk),
        vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
        ..pre
    };
    let g2 = PipeGhost { init_fenced: true, ..g };
    assert(cta_step_single_thread(s, l, inp, place, lines, members, pre, post, 0) && forall|
        p2: CtaState,
    | #[trigger]
        cta_step_single_thread(s, l, inp, place, lines, members, pre, p2, 0) ==> p2 == post) by {
        reveal(cta_step_single_thread);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_bars_ok);
    }
    let ec0 = thread_eval_ctx(l, inp, plan, g, 0);
    let iv0 = IdealValues { regs: pre.ideal_regs[0], words: pre.global_ideal };
    assert(plan.sym_at@[fpc as int].agrees(s, l, inp, place, members[0], ec0, th0, iv0)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
    }
    lemma_sym_agrees_with_pc(
        plan.sym_at@[fpc as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        th0,
        (fpc + 1) as nat,
        iv0,
    );
    lemma_sym_subsumes_agrees(
        plan.sym_at@[fpc as int],
        plan.sym_at@[(fpc + 1) as int],
        s,
        l,
        inp,
        place,
        members[0],
        ec0,
        post.threads[0],
        iv0,
    );
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < plan.rl.num_threads as int implies pipe_ghost_thread_ok(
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
            assert(thread_eval_ctx(l, inp, plan, g2, u) == thread_eval_ctx(l, inp, plan, g, u));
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
        }
    }
    assert(pipe_phase0_threads_ok(plan, post, g2)) by {
        reveal(pipe_phase0_threads_ok);
        let n = plan.rl.num_threads as nat;
        let stgs = plan.rl.stages as nat;
        let _ = pre.threads[0];
        assert forall|u: int| 0 <= u < n implies pipe_phase0_thread_ok(
            plan,
            post,
            #[trigger] post.threads[u],
            g2,
            u,
        ) by {
            let _ = pre.threads[u];
        }
        assert forall|si: nat| si < stgs implies #[trigger] phase0_init_full_ok(
            plan,
            post.threads[0].pc,
            g2,
            si,
        ) by {
            assert(phase0_init_full_ok(plan, pre.threads[0].pc, g, si));
            if g2.init_full.contains(si) {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < pre.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < post.threads[0].pc);
            }
            if exists|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                    && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                    < post.threads[0].pc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < post.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < fpc as nat);
            }
        }
        assert forall|si: nat| si < stgs implies #[trigger] phase0_init_empty_ok(
            plan,
            post.threads[0].pc,
            g2,
            si,
        ) by {
            assert(phase0_init_empty_ok(plan, pre.threads[0].pc, g, si));
            if g2.init_empty.contains(si) {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < pre.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < post.threads[0].pc);
            }
            if exists|i: int|
                0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                    && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                    < post.threads[0].pc {
                let i = choose|i: int|
                    0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_full
                        && plan.init_sites@[i].slot == si as u32 && (plan.init_sites@[i].pc as nat)
                        < post.threads[0].pc;
                assert((plan.init_sites@[i].pc as nat) < fpc as nat);
            }
        }
    }
    assert(pipe_phase0_bars_ok(l, place, plan, post, g2)) by {
        reveal(pipe_phase0_bars_ok);
        let stgs = plan.rl.stages as nat;
        assert(post.vclock[0][0] == clk);
        assert forall|si: nat| si < stgs && g2.init_full.contains(si) implies {
            let mf = #[trigger] full_bar_addr(l, place, plan.rl, si);
            &&& post.barriers[mf] == phase::start(mf, 1)
            &&& post.barrier_init_owner.dom().contains(mf) && post.barrier_init_owner[mf] == 0
            &&& post.barrier_released.dom().contains(mf) && post.barrier_released[mf]
            &&& post.barrier_release_clock.dom().contains(mf) && post.barrier_release_clock[mf]
                <= post.vclock[0][0]
        } by {
            let mf = full_bar_addr(l, place, plan.rl, si);
            assert(pre.barriers.dom().contains(mf));
        }
        assert forall|si: nat| si < stgs && g2.init_empty.contains(si) implies {
            let me = #[trigger] empty_bar_addr(l, place, plan.rl, si);
            &&& post.barriers[me] == phase::start(me, plan.rl.num_threads as nat)
            &&& post.barrier_init_owner.dom().contains(me) && post.barrier_init_owner[me] == 0
            &&& post.barrier_released.dom().contains(me) && post.barrier_released[me]
            &&& post.barrier_release_clock.dom().contains(me) && post.barrier_release_clock[me]
                <= post.vclock[0][0]
        } by {
            let me = empty_bar_addr(l, place, plan.rl, si);
            assert(pre.barriers.dom().contains(me));
        }
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

/// Helper: `BarSync` CTA step uniqueness & unchanged pending/packed fields (isolates `cta_step` reveals).
proof fn lemma_barsync_step_unique(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
)
    requires
        members.len() == plan.rl.num_threads as nat,
        plan.rl.num_threads >= 32,
        plan.barsync_pc < lines.len(),
        lines[plan.barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        cta_state_shapes(pre, plan.rl.num_threads as nat),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
        forall|u: int|
            0 <= u < plan.rl.num_threads as int ==> (#[trigger] pre.threads[u]).pc
                == plan.barsync_pc as nat,
        cta_step(s, l, inp, svc, c, place, lines, members, pre, post),
    ensures
        forall|p2: CtaState| #[trigger]
            cta_step(s, l, inp, svc, c, place, lines, members, pre, p2) ==> p2 == post,
        post.pending_loads == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas
            && post.wgmma_seen_fence == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
            && post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            && post.consumer_cursor == pre.consumer_cursor && (forall|u: int|
            0 <= u < plan.rl.num_threads as int ==> post.bar_epoch[u] == pre.bar_epoch[u] + 1
                && post.threads[u].pc == (plan.barsync_pc + 1) as nat),
{
    reveal(cta_step);
    reveal(cta_step_single_thread);
    reveal(cta_step_warp);
    reveal(cta_step_warpgroup);
    reveal(cta_step_tma_service);
    reveal(cta_step_tma_store_read);
    reveal(cta_step_tma_retire);
    let _ = pre.threads[0];
    assert forall|p2: CtaState| #[trigger]
        cta_step(s, l, inp, svc, c, place, lines, members, pre, p2) implies p2 == post by {
        assert(p2.threads =~= post.threads);
        assert(p2.vclock =~= post.vclock);
        assert(p2.tma_acquired =~= post.tma_acquired);
        assert(p2.bar_epoch =~= post.bar_epoch);
    }
}

/// Phase-0 -> Phase-1 CTA `BarSync` transition establishing `pipe_phase1_ok` and `ring_post_barsync_inv`.
pub proof fn lemma_pipe_step_barsync(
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
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            (svc.placements)(c),
            kernel_lines(p),
            cta_members(l, grid_contexts(l, inp, base, choices), c),
            mem,
            plan,
            (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
            pre,
            g,
        ),
        g.phase == 0,
        forall|u: int|
            0 <= u < plan.rl.num_threads as int ==> (#[trigger] pre.threads[u]).pc
                == plan.barsync_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
            &&& (forall|p2: CtaState| #[trigger]
                cta_step(s, l, inp, svc, c, place, lines, members, pre, p2) ==> p2 == post)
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
            &&& (forall|u: int|
                0 <= u < plan.rl.num_threads as int ==> post.threads[u].pc == (plan.barsync_pc
                    + 1) as nat)
            &&& post.pending_loads.len() == 0
            &&& g2.phase == 1 && g2.k_col == 0 && g2.t_iter == g.t_iter && g2.acc_steps
                == g.acc_steps
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence && post.packed_regs == pre.packed_regs
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    let bpc = plan.barsync_pc;
    let n = plan.rl.num_threads as nat;
    let stgs = plan.rl.stages as nat;
    assert(plan.rl.valid(s, l, &plan.cs) && stgs >= 2) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(plan.init_fence_pc < bpc && bpc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_back_pc < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc
        + 1 == lines.len() && lines[bpc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
        && sym_subsumes(plan.sym_at@[bpc as int], plan.next_sym_after(bpc)) && sym_entry_compat(
        plan.pre_loop_sym,
        plan.sym_at@[plan.loop_hdr_pc as int],
    ) && plan.store_sites@.len() == plan.kind.num_acc() && (forall|i: int|
        0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc < bpc) && (forall|
        si: u32,
        is_full: bool,
    |
        (si as nat) < stgs ==> #[trigger] has_init_site(plan.init_sites@, si, is_full))) by {
        reveal(PipelinePlan::sites_valid);
    }
    assert(g.init_fenced && forall|si: nat|
        si < stgs ==> g.init_full.contains(si) && g.init_empty.contains(si)) by {
        reveal(pipe_phase0_threads_ok);
        reveal(has_init_site);
        let _ = pre.threads[0];
        assert forall|si: nat| si < stgs implies g.init_full.contains(si) && g.init_empty.contains(
            si,
        ) by {
            assert(has_init_site(plan.init_sites@, si as u32, true));
            assert(has_init_site(plan.init_sites@, si as u32, false));
            assert(phase0_init_full_ok(plan, pre.threads[0].pc, g, si));
            assert(phase0_init_empty_ok(plan, pre.threads[0].pc, g, si));
        }
    }
    let post = {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        reveal(pipe_phase0_bars_ok);
        let _ = pre.threads[0];
        lemma_barsync_establishes_ring_inv(
            s,
            l,
            &plan.cs,
            inp,
            svc,
            c,
            place,
            lines,
            members,
            mem,
            pre,
            plan.rl,
            num_iters,
            bpc as nat,
        )
    };
    assert(cta_state_shapes(pre, n) && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0
        && pre.pending_wgmmas.len() == 0) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_bars_ok);
    }
    lemma_barsync_step_unique(s, l, inp, svc, c, place, lines, members, plan, pre, post, g);
    let g2 = PipeGhost { phase: 1, col_end_vc: post.vclock[0], ..g };
    assert(pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, post, g2)) by {
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        assert forall|u: int| 0 <= u < n implies pipe_ghost_thread_ok(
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
            assert(ec == thread_eval_ctx(l, inp, plan, g, u));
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
            let iv = IdealValues { regs: post.ideal_regs[u], words: post.global_ideal };
            lemma_sym_agrees_with_pc(
                plan.sym_at@[bpc as int],
                s,
                l,
                inp,
                place,
                members[u],
                ec,
                pre.threads[u],
                (bpc + 1) as nat,
                iv,
            );
            lemma_sym_subsumes_agrees(
                plan.sym_at@[bpc as int],
                plan.next_sym_after(bpc),
                s,
                l,
                inp,
                place,
                members[u],
                ec,
                post.threads[u],
                iv,
            );
            if bpc + 1 == plan.loop_hdr_pc {
                lemma_sym_entry_agrees(
                    plan.pre_loop_sym,
                    plan.sym_at@[plan.loop_hdr_pc as int],
                    s,
                    l,
                    inp,
                    place,
                    members[u],
                    ec,
                    post.threads[u],
                    iv,
                );
            }
        }
    }
    assert(plan.wait_full_pc + 1 < col_advance_pc(plan) && col_advance_pc(plan)
        <= plan.arrive_empty_pc && plan.wait_full_pc + 1 < compute_last_pc(plan) && compute_last_pc(
        plan,
    ) < plan.arrive_empty_pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        reveal(pipe_phase0_threads_ok);
        assert forall|u: int| 0 <= u < n implies pipe_phase1_thread_ok(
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
            assert(post.threads[u].pc == bpc + 1 && bpc + 1 <= plan.loop_hdr_pc);
            assert(expected_branch_hist(plan.loop_br_pc, 0, false, false, !(plan.kind is WgmmaSs))
                == Seq::<(nat, bool)>::empty());
            assert(expected_branch_hist(plan.loop_br_pc, 0, false, false, plan.kind is WgmmaSs)
                == Seq::<(nat, bool)>::empty());
            assert forall|si: nat| si < stgs implies slot_laps_done(0nat, stgs, si) == 0nat by {}
        }
    }
    assert(pre.threads.len() == n && post.threads.len() == n) by {
        reveal(pipe_ghost_ok);
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
    (post, g2)
}

} // verus!
