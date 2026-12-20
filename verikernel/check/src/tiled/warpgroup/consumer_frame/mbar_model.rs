//! Model-level single-thread `MbarrierWaitParity` and `MbarrierArrive` step lemmas
//! (existence, uniqueness, `cta_state_shapes`, `cta_threads_well_formed`, and vclock/TMA monotonicity).
use super::epi_geom::WgCvtCtx;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use vstd::prelude::*;

verus! {

/// Bundled `MbarrierWaitParity` parameters (`<= 5` args per lemma).
pub ghost struct WgMbarWaitArgs {
    pub t: int,
    pub target: MbarTarget,
    pub parity: ParityOperand,
    pub pred: Pred,
    pub addr: int,
    pub bit: int,
    pub cur: nat,
    pub init_empty_poll: bool,
    pub ready_allowed: bool,
}

/// Bundled `MbarrierArrive` parameters (`<= 5` args per lemma).
pub ghost struct WgMbarArriveArgs {
    pub t: int,
    pub target: MbarTarget,
    pub addr: int,
    pub next_b: phase::Phase,
}

/// Pure `cta_step_single_thread` isolation for `MbarrierWaitParity`.
proof fn lemma_mbar_wait_cta_only(ctx: WgCvtCtx, pre: CtaState, a: WgMbarWaitArgs)
    requires
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            },
        }),
        a.pred.id < pre.threads[a.t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::MbarrierWaitParity { target: a.target, parity: a.parity, pred: a.pred },
        ),
        resolve_mbar_target(&ctx.l, ctx.place, pre.threads[a.t], a.target) == Some(a.addr),
        transaction::resolve_parity(pre.threads[a.t], a.parity) == Some(a.bit),
        barrier_visible_to(pre, a.t, a.addr),
        a.cur == (if pre.consumer_cursor[a.t].dom().contains(a.addr) {
            pre.consumer_cursor[a.t][a.addr]
        } else {
            0nat
        }),
        a.init_empty_poll == (a.cur == 0 && pre.barriers[a.addr].generation == 0 && a.bit == 1),
        a.init_empty_poll || phase::waiting_for(pre.barriers[a.addr], a.cur, a.bit),
        phase::parity_passes(pre.barriers[a.addr], a.bit) == a.ready_allowed,
    ensures
        ({
            let inst = KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            };
            let th = pre.threads[a.t];
            let b = pre.barriers[a.addr];
            let ps = mbar_wait_post(
                pre,
                a.t,
                th,
                a.pred,
                a.addr,
                b,
                a.cur,
                a.init_empty_poll,
                inst,
                false,
            );
            let pr = mbar_wait_post(
                pre,
                a.t,
                th,
                a.pred,
                a.addr,
                b,
                a.cur,
                a.init_empty_poll,
                inst,
                true,
            );
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                ps,
                a.t,
            )
            &&& (a.ready_allowed ==> cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                pr,
                a.t,
            ))
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place,
                    ctx.lines,
                    ctx.members,
                    pre,
                    p2,
                    a.t,
                ) ==> p2 == ps || (a.ready_allowed && p2 == pr))
        }),
{
    reveal(cta_step_single_thread);
}

/// Exact characterization of `cta_step_single_thread` for `MbarrierWaitParity` (spin & ready).
pub proof fn lemma_wg_mbar_wait_model(ctx: WgCvtCtx, pre: CtaState, a: WgMbarWaitArgs) -> (res: (
    CtaState,
    CtaState,
))
    requires
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        cta_threads_well_formed(pre),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            },
        }),
        a.pred.id < pre.threads[a.t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::MbarrierWaitParity { target: a.target, parity: a.parity, pred: a.pred },
        ),
        resolve_mbar_target(&ctx.l, ctx.place, pre.threads[a.t], a.target) == Some(a.addr),
        transaction::resolve_parity(pre.threads[a.t], a.parity) == Some(a.bit),
        barrier_visible_to(pre, a.t, a.addr),
        a.cur == (if pre.consumer_cursor[a.t].dom().contains(a.addr) {
            pre.consumer_cursor[a.t][a.addr]
        } else {
            0nat
        }),
        a.init_empty_poll == (a.cur == 0 && pre.barriers[a.addr].generation == 0 && a.bit == 1),
        a.init_empty_poll || phase::waiting_for(pre.barriers[a.addr], a.cur, a.bit),
        phase::parity_passes(pre.barriers[a.addr], a.bit) == a.ready_allowed,
        pre.barrier_phase_vclock.dom().contains((a.addr, a.cur)) ==> pre.barrier_phase_vclock[(
            a.addr,
            a.cur,
        )].len() == ctx.members.len(),
    ensures
        ({
            let (ps, pr) = res;
            let inst = KernelInst::MbarrierWaitParity {
                target: a.target,
                parity: a.parity,
                pred: a.pred,
            };
            let th = pre.threads[a.t];
            let b = pre.barriers[a.addr];
            let n = ctx.members.len();
            &&& ps == mbar_wait_post(
                pre,
                a.t,
                th,
                a.pred,
                a.addr,
                b,
                a.cur,
                a.init_empty_poll,
                inst,
                false,
            )
            &&& pr == mbar_wait_post(
                pre,
                a.t,
                th,
                a.pred,
                a.addr,
                b,
                a.cur,
                a.init_empty_poll,
                inst,
                true,
            )
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                ps,
                a.t,
            )
            &&& (a.ready_allowed ==> cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                pr,
                a.t,
            ))
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place,
                    ctx.lines,
                    ctx.members,
                    pre,
                    p2,
                    a.t,
                ) ==> p2 == ps || (a.ready_allowed && p2 == pr))
            &&& cta_state_shapes(ps, n) && cta_threads_well_formed(ps)
            &&& cta_state_shapes(pr, n) && cta_threads_well_formed(pr)
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> ps.vclock[u][r] >= pre.vclock[u][r] && pr.vclock[u][r]
                    >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int|
                0 <= u < n && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> ps.tma_acquired[u].dom().contains(mb) && ps.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb] && pr.tma_acquired[u].dom().contains(mb)
                    && pr.tma_acquired[u][mb] >= pre.tma_acquired[u][mb])
            &&& (!a.init_empty_poll ==> {
                &&& tma_has_acquired(pr.tma_acquired[a.t], a.addr, a.cur)
                &&& (pre.barrier_phase_vclock.dom().contains((a.addr, a.cur)) ==> (forall|r: int|
                    0 <= r < n ==> (#[trigger] pr.vclock[a.t][r]) >= pre.barrier_phase_vclock[(
                        a.addr,
                        a.cur,
                    )][r]))
                &&& (pre.barrier_phase_tma.dom().contains((a.addr, a.cur)) ==> (forall|mb: int|
                 #[trigger]
                    pre.barrier_phase_tma[(a.addr, a.cur)].dom().contains(mb)
                        ==> pr.tma_acquired[a.t].dom().contains(mb) && pr.tma_acquired[a.t][mb]
                        >= pre.barrier_phase_tma[(a.addr, a.cur)][mb]))
            })
        }),
{
    lemma_mbar_wait_cta_only(ctx, pre, a);
    let inst = KernelInst::MbarrierWaitParity { target: a.target, parity: a.parity, pred: a.pred };
    let th = pre.threads[a.t];
    let b = pre.barriers[a.addr];
    let ps = mbar_wait_post(pre, a.t, th, a.pred, a.addr, b, a.cur, a.init_empty_poll, inst, false);
    let pr = mbar_wait_post(pre, a.t, th, a.pred, a.addr, b, a.cur, a.init_empty_poll, inst, true);
    assert(spec_state_well_formed(pre.threads[a.t]));
    assert forall|u: int| 0 <= u < ctx.members.len() implies #[trigger] spec_state_well_formed(
        ps.threads[u],
    ) && spec_state_well_formed(pr.threads[u]) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
    (ps, pr)
}

/// Pure `cta_step_single_thread` isolation for `MbarrierArrive`.
proof fn lemma_mbar_arrive_cta_only(
    ctx: WgCvtCtx,
    pre: CtaState,
    post: CtaState,
    a: WgMbarArriveArgs,
)
    requires
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: a.target },
        }),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::MbarrierArrive { target: a.target },
        ),
        resolve_mbar_target(&ctx.l, ctx.place, pre.threads[a.t], a.target) == Some(a.addr),
        barrier_visible_to(pre, a.t, a.addr),
        phase::change(pre.barriers[a.addr], phase::Change::Arrive(0)) == Some(a.next_b),
        ({
            let n = ctx.members.len();
            let key = (a.addr, pre.barriers[a.addr].generation);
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
            let th = pre.threads[a.t];
            let inst = KernelInst::MbarrierArrive { target: a.target };
            post == (CtaState {
                threads: pre.threads.update(a.t, spec_with_pc(th, th.pc + 1)),
                barriers: pre.barriers.insert(a.addr, a.next_b),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[a.t]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[a.t]),
                ),
                vclock: pre.vclock.update(a.t, vclock_tick(pre.vclock[a.t], a.t)),
                wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, a.t, inst),
                ..pre
            })
        }),
    ensures
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place,
            ctx.lines,
            ctx.members,
            pre,
            post,
            a.t,
        ),
        forall|p2: CtaState| #[trigger]
            cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                p2,
                a.t,
            ) ==> p2 == post,
{
    let n = ctx.members.len();
    let z = Seq::new(n, |_: int| 0nat);
    assert forall|f: spec_fn(int) -> nat|
        (forall|k: int| 0 <= k < n ==> #[trigger] f(k) == 0nat) implies (#[trigger] Seq::new(n, f))
        == z by {
        assert(Seq::new(n, f) =~= z);
    }
    reveal(cta_step_single_thread);
}

/// Exact characterization of `cta_step_single_thread` for `MbarrierArrive`.
pub proof fn lemma_wg_mbar_arrive_model(ctx: WgCvtCtx, pre: CtaState, a: WgMbarArriveArgs) -> (post:
    CtaState)
    requires
        0 <= a.t < ctx.members.len(),
        cta_state_shapes(pre, ctx.members.len()),
        cta_threads_well_formed(pre),
        pre.threads[a.t].pc < ctx.lines.len(),
        ctx.lines[pre.threads[a.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target: a.target },
        }),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            a.t,
            KernelInst::MbarrierArrive { target: a.target },
        ),
        resolve_mbar_target(&ctx.l, ctx.place, pre.threads[a.t], a.target) == Some(a.addr),
        barrier_visible_to(pre, a.t, a.addr),
        phase::change(pre.barriers[a.addr], phase::Change::Arrive(0)) == Some(a.next_b),
        ({
            let key = (a.addr, pre.barriers[a.addr].generation);
            pre.barrier_phase_vclock.dom().contains(key) ==> pre.barrier_phase_vclock[key].len()
                == ctx.members.len()
        }),
    ensures
        ({
            let n = ctx.members.len();
            let key = (a.addr, pre.barriers[a.addr].generation);
            let th = pre.threads[a.t];
            let inst = KernelInst::MbarrierArrive { target: a.target };
            &&& cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place,
                ctx.lines,
                ctx.members,
                pre,
                post,
                a.t,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &ctx.s,
                    &ctx.l,
                    &ctx.inp,
                    ctx.place,
                    ctx.lines,
                    ctx.members,
                    pre,
                    p2,
                    a.t,
                ) ==> p2 == post)
            &&& cta_state_shapes(post, n) && cta_threads_well_formed(post)
            &&& post.threads == pre.threads.update(a.t, spec_with_pc(th, th.pc + 1))
            &&& post.barriers == pre.barriers.insert(a.addr, a.next_b)
            &&& post.vclock == pre.vclock.update(a.t, vclock_tick(pre.vclock[a.t], a.t))
            &&& post.wgmma_unfenced_r == mark_unfenced_r(pre.wgmma_unfenced_r, a.t, inst)
            &&& post == (CtaState {
                threads: post.threads,
                barriers: post.barriers,
                barrier_phase_vclock: post.barrier_phase_vclock,
                barrier_phase_tma: post.barrier_phase_tma,
                vclock: post.vclock,
                wgmma_unfenced_r: post.wgmma_unfenced_r,
                ..pre
            })
            &&& (forall|k: (int, nat)|
                k != key ==> #[trigger] post.barrier_phase_vclock.get(k)
                    == pre.barrier_phase_vclock.get(k) && post.barrier_phase_tma.get(k)
                    == pre.barrier_phase_tma.get(k))
            &&& post.barrier_phase_vclock.dom().contains(key)
            &&& post.barrier_phase_vclock[key].len() == n
            &&& (forall|r: int|
                0 <= r < n ==> (#[trigger] post.barrier_phase_vclock[key][r]) >= pre.vclock[a.t][r]
                    && (pre.barrier_phase_vclock.dom().contains(key)
                    ==> post.barrier_phase_vclock[key][r] >= pre.barrier_phase_vclock[key][r]))
            &&& post.barrier_phase_tma.dom().contains(key)
            &&& (forall|mb: int| #[trigger]
                pre.tma_acquired[a.t].dom().contains(mb)
                    ==> post.barrier_phase_tma[key].dom().contains(mb)
                    && post.barrier_phase_tma[key][mb] >= pre.tma_acquired[a.t][mb])
            &&& (forall|mb: int|
                pre.barrier_phase_tma.dom().contains(key)
                    && #[trigger] pre.barrier_phase_tma[key].dom().contains(mb)
                    ==> post.barrier_phase_tma[key].dom().contains(mb)
                    && post.barrier_phase_tma[key][mb] >= pre.barrier_phase_tma[key][mb])
            &&& (forall|u: int, r: int|
                0 <= u < n && 0 <= r < n ==> post.vclock[u][r] >= pre.vclock[u][r])
        }),
{
    let n = ctx.members.len();
    let key = (a.addr, pre.barriers[a.addr].generation);
    let th = pre.threads[a.t];
    let inst = KernelInst::MbarrierArrive { target: a.target };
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
    let post = CtaState {
        threads: pre.threads.update(a.t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(a.addr, a.next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[a.t]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[a.t]),
        ),
        vclock: pre.vclock.update(a.t, vclock_tick(pre.vclock[a.t], a.t)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, a.t, inst),
        ..pre
    };
    lemma_mbar_arrive_cta_only(ctx, pre, post, a);
    assert(spec_state_well_formed(pre.threads[a.t]));
    assert forall|u: int| 0 <= u < n implies #[trigger] spec_state_well_formed(post.threads[u]) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
    post
}

} // verus!
