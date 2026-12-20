//! Operational model of barriers, empty-slot arrivals and proxy fences.
use super::cta_exec_ctrl::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Deterministic `FenceProxyAsyncSharedCta` step on thread `t`.
pub proof fn lemma_model_fence_proxy(env: CtaStepEnv, pre: CtaState, t: int) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len() && pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        ({
            let clk = pre.vclock[t][t] + 1;
            post == (CtaState {
                threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
                smem_last_write: spec_fence_next_last_write(pre, t, clk),
                smem_unpublished_generic: spec_fence_next_unpub(pre, t),
                barrier_released: next_barrier_released(pre, t),
                barrier_release_clock: next_barrier_release_clock(pre, t, clk),
                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                ..pre
            })
        }),
{
    reveal(cta_step_single_thread);
    let th = pre.threads[t];
    let clk = pre.vclock[t][t] + 1;
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        smem_last_write: spec_fence_next_last_write(pre, t, clk),
        smem_unpublished_generic: spec_fence_next_unpub(pre, t),
        barrier_released: next_barrier_released(pre, t),
        barrier_release_clock: next_barrier_release_clock(pre, t, clk),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        ..pre
    };
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::FenceProxyAsyncSharedCta));
    post
}

/// Deterministic `MbarrierArrive { target: AddrReg }` step on thread `t`.
pub proof fn lemma_model_mbar_arrive(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    addr_r: Reg32,
    addr: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len() && pre.threads[t].pc < env.lines.len(),
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr: addr_r } },
        }),
        spec_current_r(pre.threads[t], addr_r) == Ok(addr),
        addr % 8 == 0 && smem_span_bound(&env.l, env.place, addr, 8),
        barrier_visible_to(pre, t, addr),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
        phase::valid(pre.barriers[addr]) && pre.barriers[addr].observed
            && pre.barriers[addr].pending >= 1 && pre.barriers[addr].debt == 0,
    ensures
        env.step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] env.step_single(pre, p2, t) ==> p2 == post,
        ({
            let n = env.contexts.len();
            let b = pre.barriers[addr];
            let key = (addr, b.generation);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            let next_b = if b.pending == 1 {
                phase::Phase {
                    generation: b.generation + 1,
                    pending: b.expected,
                    debt: 0,
                    observed: false,
                    ..b
                }
            } else {
                phase::Phase { pending: (b.pending - 1) as nat, debt: 0, ..b }
            };
            post == (CtaState {
                threads: pre.threads.update(t, spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)),
                barriers: pre.barriers.insert(addr, next_b),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[t]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[t]),
                ),
                vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
                wgmma_unfenced_r: mark_unfenced_r(
                    pre.wgmma_unfenced_r,
                    t,
                    env.lines[pre.threads[t].pc as int]->Inst_inst,
                ),
                ..pre
            })
        }),
{
    reveal(cta_step_single_thread);
    let n = env.contexts.len();
    let th = pre.threads[t];
    let inst = env.lines[th.pc as int]->Inst_inst;
    assert(resolve_mbar_target(&env.l, env.place, th, MbarTarget::AddrReg { addr: addr_r }) == Some(
        addr,
    ));
    let b = pre.barriers[addr];
    let key = (addr, b.generation);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        Seq::new(n, |_: int| 0nat)
    };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let next_b = phase::change(b, phase::Change::Arrive(0))->Some_0;
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[t]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[t]),
        ),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    assert forall|f: spec_fn(int) -> nat|
        (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == 0nat) implies (#[trigger] Seq::new(n, f))
        == Seq::new(n, |_: int| 0nat) by {
        assert(Seq::new(n, f) =~= Seq::new(n, |_: int| 0nat));
    }
    post
}

/// Constructive `BarSync` step (`cta_step` branch (b)) and vector-clock/TMA dominance.
pub proof fn lemma_model_bar_sync(
    env: CtaStepEnv,
    svc: AsyncService,
    c: int,
    pre: CtaState,
    pc: nat,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        env.contexts.len() > 0 && pc < env.lines.len(),
        env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < env.contexts.len() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
    ensures
        cta_step(&env.s, &env.l, &env.inp, svc, c, env.place, env.lines, env.contexts, pre, post),
        cta_state_shapes(post, env.contexts.len()),
        ({
            let n = env.contexts.len();
            let mvc = vclock_join_range(pre.vclock, 0, n as int, n);
            let macq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
            &&& post == (CtaState {
                threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
                vclock: Seq::new(n, |t: int| vclock_tick(mvc, t)),
                tma_acquired: Seq::new(n, |_: int| macq),
                bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
                ..pre
            })
            &&& (forall|t: int, u: int, v: int|
                #![trigger post.vclock[t][v], pre.vclock[u][v]]
                0 <= t < n && 0 <= u < n && 0 <= v < n ==> post.vclock[t][v] >= pre.vclock[u][v])
            &&& (forall|t: int, u: int, mb: int|
                #![trigger post.tma_acquired[t], pre.tma_acquired[u].dom().contains(mb)]
                0 <= t < n && 0 <= u < n && pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                    >= pre.tma_acquired[u][mb])
        }),
{
    reveal(cta_step);
    let n = env.contexts.len();
    let mvc = vclock_join_range(pre.vclock, 0, n as int, n);
    let macq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, 0, 0);
    let post = CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(mvc, t)),
        tma_acquired: Seq::new(n, |_: int| macq),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    };
    assert forall|t: int, u: int, v: int|
        #![trigger post.vclock[t][v], pre.vclock[u][v]]
        0 <= t < n && 0 <= u < n && 0 <= v < n implies post.vclock[t][v] >= pre.vclock[u][v] by {
        lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, u, v);
    }
    assert forall|t: int, u: int, mb: int|
        #![trigger post.tma_acquired[t], pre.tma_acquired[u].dom().contains(mb)]
        0 <= t < n && 0 <= u < n && pre.tma_acquired[u].dom().contains(
            mb,
        ) implies post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
        >= pre.tma_acquired[u][mb] by {
        lemma_tma_acq_join_dom_ge(pre.tma_acquired, 0, n as int, u, mb);
    }
    assert(env.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }));
    post
}

} // verus!
