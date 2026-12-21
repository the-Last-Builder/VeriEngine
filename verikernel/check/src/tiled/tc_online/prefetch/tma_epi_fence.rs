//! Shared-memory publication and barrier readability for TMA epilogues.
use super::tma_epi_cvt::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Publication of byte `a` by `owner_warp` among threads in `[lo_tid, hi_tid)`.
#[verifier::opaque]
pub open spec fn tma_epi_byte_causal_ok(
    st: CtaState,
    lo_tid: int,
    hi_tid: int,
    fenced: Set<int>,
    owner_warp: int,
    a: int,
) -> bool {
    &&& 0 <= lo_tid <= 32 * owner_warp && 32 * owner_warp + 32 <= hi_tid <= st.vclock.len()
    &&& st.smem.dom().contains(a)
    &&& !st.smem_tma_sync.dom().contains(a)
    &&& st.smem_last_write.dom().contains(a)
    &&& {
        let (w, clk) = st.smem_last_write[a];
        &&& lo_tid <= (w as int) < hi_tid
        &&& clk <= st.vclock[w as int][w as int]
        &&& (st.smem_unpublished_generic.dom().contains(a) ==> {
            &&& (w as int) == 32 * owner_warp
            &&& forall|u: int|
                32 * owner_warp <= u < 32 * owner_warp + 32 ==> (#[trigger] st.vclock[u])[w as int]
                    >= clk && !fenced.contains(u)
        })
    }
}

/// Establish publication after the warp store, before any issuing thread fences.
pub proof fn lemma_tma_epi_causal_from_stmatrix(
    st: CtaState,
    lo_tid: int,
    hi_tid: int,
    fenced: Set<int>,
    owner_warp: int,
    a: int,
)
    requires
        0 <= lo_tid <= 32 * owner_warp && 32 * owner_warp + 32 <= hi_tid <= st.vclock.len(),
        cta_state_shapes(st, st.vclock.len()),
        st.smem.dom().contains(a),
        !st.smem_tma_sync.dom().contains(a),
        st.smem_last_write.get(a) == Some(
            ((32 * owner_warp) as nat, st.vclock[32 * owner_warp][32 * owner_warp]),
        ),
        forall|u: int|
            32 * owner_warp <= u < 32 * owner_warp + 32 ==> (#[trigger] st.vclock[u])[32
                * owner_warp] >= st.vclock[32 * owner_warp][32 * owner_warp] && !fenced.contains(u),
    ensures
        tma_epi_byte_causal_ok(st, lo_tid, hi_tid, fenced, owner_warp, a),
{
    reveal(tma_epi_byte_causal_ok);
    assert(st.smem_last_write.dom().contains(a));
    let (w, clk) = st.smem_last_write[a];
    assert(w as int == 32 * owner_warp);
    assert forall|u: int| 32 * owner_warp <= u < 32 * owner_warp + 32 implies (
    #[trigger] st.vclock[u])[w as int] >= clk && !fenced.contains(u) by {
        assert(st.vclock[u][32 * owner_warp] >= clk);
    }
}

/// Preserve publication when byte metadata is unchanged and clocks advance monotonically.
pub proof fn lemma_tma_epi_causal_mono(
    pre: CtaState,
    post: CtaState,
    lo_tid: int,
    hi_tid: int,
    fenced: Set<int>,
    owner_warp: int,
)
    requires
        cta_state_shapes(pre, pre.vclock.len()),
        cta_state_shapes(post, pre.vclock.len()),
        forall|u: int, r: int|
            0 <= u < pre.vclock.len() && 0 <= r < pre.vclock.len() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        forall|a: int|
            tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a) && post.smem.get(a)
                == pre.smem.get(a) && post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a) ==> tma_epi_byte_causal_ok(
                post,
                lo_tid,
                hi_tid,
                fenced,
                owner_warp,
                a,
            ),
{
    assert forall|a: int|
        tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a) && post.smem.get(a)
            == pre.smem.get(a) && post.smem_last_write.get(a) == pre.smem_last_write.get(a)
            && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
            && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a) implies tma_epi_byte_causal_ok(
        post,
        lo_tid,
        hi_tid,
        fenced,
        owner_warp,
        a,
    ) by {
        reveal(tma_epi_byte_causal_ok);
    }
}

/// A proxy fence preserves publication for every byte and adds `t` to `fenced`.
pub proof fn lemma_cta_step_fence_proxy_async(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    t: int,
    lo_tid: int,
    hi_tid: int,
)
    requires
        0 <= lo_tid <= t < hi_tid <= ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        pre.threads[t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            t,
        ),
    ensures
        post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
        forall|u: int| 0 <= u < ctx.contexts.len() && u != t ==> post.threads[u] == pre.threads[u],
        forall|u: int, r: int|
            0 <= u < ctx.contexts.len() && 0 <= r < ctx.contexts.len() ==> post.vclock[u][r]
                >= pre.vclock[u][r],
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_tma_sync
            == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads && post.tma_acquired
            == pre.tma_acquired && post.barriers == pre.barriers && post.events == pre.events
            && post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            && post.global_ideal == pre.global_ideal && post.pending_loads == pre.pending_loads
            && post.pending_stores == pre.pending_stores && post.pending_wgmmas
            == pre.pending_wgmmas && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma,
        forall|a: int, fenced: Set<int>, owner_warp: int| #[trigger]
            tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a)
                ==> tma_epi_byte_causal_ok(post, lo_tid, hi_tid, fenced.insert(t), owner_warp, a),
{
    reveal(cta_step_single_thread);
    reveal(spec_fence_next_unpub);
    reveal(spec_fence_next_last_write);
    reveal(spec_smem_write_observed);
    let clk = pre.vclock[t][t] + 1;
    assert(post.vclock[t][t] == clk);
    assert forall|u: int, r: int|
        0 <= u < ctx.contexts.len() && 0 <= r
            < ctx.contexts.len() implies #[trigger] post.vclock[u][r] >= pre.vclock[u][r] by {
        if u != t {
            assert(post.vclock[u] == pre.vclock[u]);
        }
    }
    assert forall|a: int, fenced: Set<int>, owner_warp: int| #[trigger]
        tma_epi_byte_causal_ok(
            pre,
            lo_tid,
            hi_tid,
            fenced,
            owner_warp,
            a,
        ) implies tma_epi_byte_causal_ok(post, lo_tid, hi_tid, fenced.insert(t), owner_warp, a) by {
        reveal(tma_epi_byte_causal_ok);
        if pre.smem_unpublished_generic.dom().contains(a) && spec_smem_write_observed(pre, t, a) {
            assert(!post.smem_unpublished_generic.dom().contains(a));
            assert(post.smem_last_write[a] == (t as nat, clk));
        } else {
            assert(post.smem_last_write[a] == pre.smem_last_write[a]);
            if post.smem_unpublished_generic.dom().contains(a) {
                assert(pre.smem_unpublished_generic.dom().contains(a));
                assert(!spec_smem_write_observed(pre, t, a));
                if 32 * owner_warp <= t < 32 * owner_warp + 32 {
                    let (w, wclk) = pre.smem_last_write[a];
                    assert(pre.vclock[t][w as int] >= wclk);
                    assert(spec_smem_write_observed(pre, t, a));
                }
                let (w, wclk) = pre.smem_last_write[a];
                assert forall|u: int| 32 * owner_warp <= u < 32 * owner_warp + 32 implies (
                #[trigger] post.vclock[u])[w as int] >= wclk && !fenced.insert(t).contains(u) by {
                    assert(u != t && post.vclock[u] == pre.vclock[u]);
                }
            }
        }
    }
}

/// Existence / safety of one `FenceProxyAsyncSharedCta` step.
pub proof fn lemma_cta_step_fence_proxy_async_exists(
    ctx: TmaEpiCtx,
    pre: CtaState,
    t: int,
) -> (post: CtaState)
    requires
        0 <= t < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        pre.threads[t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        }),
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            t,
        ),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
        ),
{
    reveal(cta_step_single_thread);
    reveal(cta_step);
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
    assert(cta_state_shapes(post, ctx.contexts.len()));
    assert(cta_step_single_thread(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        pre,
        post,
        t,
    ));
    post
}

/// After all threads fence and cross `BarSync`, any leader can read the published byte.
pub proof fn lemma_tma_epi_barsync_readable(
    pre: CtaState,
    post: CtaState,
    fenced: Set<int>,
    leader: int,
    owner_warp: int,
    a: int,
)
    requires
        cta_state_shapes(pre, pre.vclock.len()),
        cta_state_shapes(post, pre.vclock.len()),
        0 <= leader < pre.vclock.len(),
        forall|u: int| 0 <= u < pre.vclock.len() ==> fenced.contains(u),
        tma_epi_byte_causal_ok(pre, 0, pre.vclock.len() as int, fenced, owner_warp, a),
        post.smem == pre.smem && post.smem_last_write == pre.smem_last_write
            && post.smem_unpublished_generic == pre.smem_unpublished_generic && post.smem_tma_sync
            == pre.smem_tma_sync,
        post.vclock[leader] == vclock_tick(
            vclock_join_range(pre.vclock, 0, pre.vclock.len() as int, pre.vclock.len()),
            leader,
        ),
    ensures
        smem_byte_readable(post.vclock[leader], post.tma_acquired[leader], post, a, true),
{
    reveal(tma_epi_byte_causal_ok);
    let n = pre.vclock.len();
    let (w, clk) = pre.smem_last_write[a];
    assert(!pre.smem_unpublished_generic.dom().contains(a)) by {
        assert(fenced.contains(32 * owner_warp));
    }
    lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, w as int, w as int);
}

/// At generation zero, arrival records the clock of thread `t` in the barrier phase.
pub proof fn lemma_tma_epi_mbar_arrive_step(
    ctx: TmaEpiCtx,
    pre: CtaState,
    post: CtaState,
    t: int,
    target: MbarTarget,
    epi_addr: int,
)
    requires
        0 <= t < ctx.contexts.len(),
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        pre.threads[t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target },
        }),
        resolve_mbar_target(&ctx.l, ctx.place, pre.threads[t], target) == Some(epi_addr),
        pre.barriers.dom().contains(epi_addr),
        pre.barriers[epi_addr].generation == 0,
        pre.barrier_phase_vclock.dom().contains((epi_addr, 0nat)) ==> pre.barrier_phase_vclock[(
            epi_addr,
            0nat,
        )].len() == ctx.contexts.len(),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            t,
        ),
    ensures
        ({
            let key = (epi_addr, 0nat);
            &&& post.barrier_phase_vclock.dom().contains(key)
            &&& post.barrier_phase_vclock[key].len() == ctx.contexts.len()
            &&& post.barrier_phase_vclock[key][t] >= pre.vclock[t][t]
            &&& (pre.barrier_phase_vclock.dom().contains(key) ==> forall|u: int|
                0 <= u < ctx.contexts.len() ==> post.barrier_phase_vclock[key][u]
                    >= pre.barrier_phase_vclock[key][u])
            &&& post.barriers[epi_addr] == phase::change(
                pre.barriers[epi_addr],
                phase::Change::Arrive(0),
            )->Some_0
            &&& (forall|mb: int| mb != epi_addr ==> post.barriers.get(mb) == pre.barriers.get(mb))
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)
            &&& (forall|u: int|
                0 <= u < ctx.contexts.len() && u != t ==> post.threads[u] == pre.threads[u])
            &&& (forall|u: int, r: int|
                0 <= u < ctx.contexts.len() && 0 <= r < ctx.contexts.len() ==> post.vclock[u][r]
                    >= pre.vclock[u][r])
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
            &&& post.smem_tma_sync == pre.smem_tma_sync
        }),
{
    reveal(cta_step_single_thread);
}

/// A parity-zero wait makes fenced bytes readable when the barrier covers all writer clocks.
pub proof fn lemma_tma_epi_mbar_wait_readable(
    pre: CtaState,
    post: CtaState,
    lo_tid: int,
    hi_tid: int,
    fenced: Set<int>,
    epi_addr: int,
)
    requires
        cta_state_shapes(pre, pre.vclock.len()),
        cta_state_shapes(post, pre.vclock.len()),
        0 <= lo_tid < hi_tid <= pre.vclock.len(),
        forall|u: int| lo_tid <= u < hi_tid ==> fenced.contains(u),
        pre.barrier_phase_vclock.dom().contains((epi_addr, 0nat)),
        pre.barrier_phase_vclock[(epi_addr, 0nat)].len() == pre.vclock.len(),
        forall|u: int|
            lo_tid <= u < hi_tid ==> pre.barrier_phase_vclock[(epi_addr, 0nat)][u]
                >= pre.vclock[u][u],
        post.smem == pre.smem && post.smem_last_write == pre.smem_last_write
            && post.smem_unpublished_generic == pre.smem_unpublished_generic && post.smem_tma_sync
            == pre.smem_tma_sync,
    ensures
        forall|leader: int, owner_warp: int, a: int|
            0 <= leader < pre.vclock.len() && (#[trigger] post.vclock[leader]) == vclock_tick(
                vclock_max_two(pre.vclock[leader], pre.barrier_phase_vclock[(epi_addr, 0nat)]),
                leader,
            ) && #[trigger] tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a)
                ==> smem_byte_readable(
                post.vclock[leader],
                post.tma_acquired[leader],
                post,
                a,
                true,
            ),
{
    assert forall|leader: int, owner_warp: int, a: int|
        0 <= leader < pre.vclock.len() && (#[trigger] post.vclock[leader]) == vclock_tick(
            vclock_max_two(pre.vclock[leader], pre.barrier_phase_vclock[(epi_addr, 0nat)]),
            leader,
        ) && #[trigger] tma_epi_byte_causal_ok(
            pre,
            lo_tid,
            hi_tid,
            fenced,
            owner_warp,
            a,
        ) implies smem_byte_readable(
        post.vclock[leader],
        post.tma_acquired[leader],
        post,
        a,
        true,
    ) by {
        reveal(tma_epi_byte_causal_ok);
        let (w, clk) = pre.smem_last_write[a];
        assert(!pre.smem_unpublished_generic.dom().contains(a)) by {
            assert(fenced.contains(32 * owner_warp));
        }
        assert(pre.barrier_phase_vclock[(epi_addr, 0nat)][w as int] >= clk);
        assert(post.vclock[leader][w as int] >= clk);
    }
}

/// The recorded write clock suffices even if writers advance their clocks after arrival.
pub proof fn lemma_tma_epi_mbar_wait_readable_arrived(
    pre: CtaState,
    post: CtaState,
    lo_tid: int,
    hi_tid: int,
    fenced: Set<int>,
    epi_addr: int,
)
    requires
        cta_state_shapes(pre, pre.vclock.len()),
        cta_state_shapes(post, pre.vclock.len()),
        0 <= lo_tid < hi_tid <= pre.vclock.len(),
        forall|u: int| lo_tid <= u < hi_tid ==> fenced.contains(u),
        pre.barrier_phase_vclock.dom().contains((epi_addr, 0nat)),
        pre.barrier_phase_vclock[(epi_addr, 0nat)].len() == pre.vclock.len(),
        forall|owner_warp: int, a: int| #[trigger]
            tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a) ==> {
                let (w, clk) = pre.smem_last_write[a];
                pre.barrier_phase_vclock[(epi_addr, 0nat)][w as int] >= clk
            },
        post.smem == pre.smem && post.smem_last_write == pre.smem_last_write
            && post.smem_unpublished_generic == pre.smem_unpublished_generic && post.smem_tma_sync
            == pre.smem_tma_sync,
    ensures
        forall|leader: int, owner_warp: int, a: int|
            0 <= leader < pre.vclock.len() && (#[trigger] post.vclock[leader]) == vclock_tick(
                vclock_max_two(pre.vclock[leader], pre.barrier_phase_vclock[(epi_addr, 0nat)]),
                leader,
            ) && #[trigger] tma_epi_byte_causal_ok(pre, lo_tid, hi_tid, fenced, owner_warp, a)
                ==> smem_byte_readable(
                post.vclock[leader],
                post.tma_acquired[leader],
                post,
                a,
                true,
            ),
{
    assert forall|leader: int, owner_warp: int, a: int|
        0 <= leader < pre.vclock.len() && (#[trigger] post.vclock[leader]) == vclock_tick(
            vclock_max_two(pre.vclock[leader], pre.barrier_phase_vclock[(epi_addr, 0nat)]),
            leader,
        ) && #[trigger] tma_epi_byte_causal_ok(
            pre,
            lo_tid,
            hi_tid,
            fenced,
            owner_warp,
            a,
        ) implies smem_byte_readable(
        post.vclock[leader],
        post.tma_acquired[leader],
        post,
        a,
        true,
    ) by {
        assert({
            let (w, clk) = pre.smem_last_write[a];
            pre.barrier_phase_vclock[(epi_addr, 0nat)][w as int] >= clk
        });
        reveal(tma_epi_byte_causal_ok);
        let (w, clk) = pre.smem_last_write[a];
        assert(!pre.smem_unpublished_generic.dom().contains(a)) by {
            assert(fenced.contains(32 * owner_warp));
        }
        assert(post.vclock[leader][w as int] >= clk);
    }
}

} // verus!
