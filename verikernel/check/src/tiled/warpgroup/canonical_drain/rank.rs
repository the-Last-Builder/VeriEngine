//! The ring counts completed arrivals. Between arrivals, rotate loop PCs at the
//! arrival instruction so a backedge also reduces the remaining instruction count.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn cell_rank(plan: WgPlan, b: phase::Phase) -> nat {
    (4096 * (plan.layout.trips() + 1 - b.generation) + b.pending) as nat
}

pub open spec fn bar_rank(ctx: WgCtx, plan: WgPlan, st: CtaState, i: nat) -> nat
    decreases i,
{
    if i == 0 {
        0
    } else {
        let s = (i - 1) as nat;
        let fm = plan.layout.full_bar_addr(&ctx.l, ctx.place(), s);
        let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), s);
        cell_rank(plan, st.barriers[fm]) + cell_rank(plan, st.barriers[em]) + bar_rank(
            ctx,
            plan,
            st,
            s,
        )
    }
}

pub open spec fn retry(ctx: WgCtx, plan: WgPlan, th: ThreadState) -> bool {
    let pcs = plan.pcs;
    (th.pc == pcs.prod_wait_bra_pc && th.p[wg_wait_pred(ctx.lines(), pcs.prod_wait_pc).id as int]
        == Some(false)) || (th.pc == pcs.cons_wait_bra_pc && th.p[wg_wait_pred(
        ctx.lines(),
        pcs.cons_wait_pc,
    ).id as int] == Some(false)) || match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { wait_bra_pc, wait_pc, .. } => th.pc == wait_bra_pc
            && th.p[wg_wait_pred(ctx.lines(), wait_pc).id as int] == Some(false),
        _ => false,
    }
}

pub open spec fn thread_rank(ctx: WgCtx, plan: WgPlan, st: CtaState, t: int) -> nat {
    let th = st.threads[t];
    let pcs = plan.pcs;
    let pc = th.pc;
    let (hdr, arr, back) = if t < 128 {
        (pcs.prod_hdr_pc, pcs.prod_tx_pc, pcs.prod_back_bra_pc)
    } else {
        (pcs.cons_hdr_pc, pcs.cons_arr_empty_pc, pcs.cons_back_bra_pc)
    };
    let width = pcs.ret_pc as int + 4;
    let band = if pc < hdr || arr < pc <= back {
        3int
    } else if pc <= arr {
        2int
    } else {
        1int
    };
    (band * width - pc + if retry(ctx, plan, th) {
        3int
    } else {
        0int
    }) as nat
}

pub open spec fn pc_rank(ctx: WgCtx, plan: WgPlan, st: CtaState, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        thread_rank(ctx, plan, st, n - 1) + pc_rank(ctx, plan, st, (n - 1) as nat)
    }
}

pub open spec fn store_rank(st: CtaState) -> nat {
    if st.pending_stores.len() == 0 {
        0
    } else if st.pending_stores[0].smem_read_done {
        1
    } else {
        2
    }
}

pub open spec fn credit(ctx: WgCtx, plan: WgPlan, st: CtaState) -> nat {
    bar_rank(ctx, plan, st, plan.layout.stages as nat) + match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => cell_rank(
            plan,
            st.barriers[region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0],
        ),
        _ => 0nat,
    }
}

pub open spec fn rank(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> (
    nat,
    nat,
    nat,
    nat,
    nat,
) {
    (
        if g.bar_done {
            0nat
        } else {
            1nat
        },
        if g.bar_done {
            credit(ctx, plan, st)
        } else {
            0nat
        },
        pc_rank(ctx, plan, st, ctx.n_threads()),
        st.pending_loads.len(),
        store_rank(st),
    )
}

pub open spec fn less(a: (nat, nat, nat, nat, nat), b: (nat, nat, nat, nat, nat)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && (a.1 < b.1 || (a.1 == b.1 && (a.2 < b.2 || (a.2 == b.2 && (a.3 < b.3
        || (a.3 == b.3 && a.4 < b.4)))))))
}

pub open spec fn step(ctx: WgCtx, pre: CtaState, post: CtaState) -> bool {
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
        post,
    )
}

pub open spec fn advances(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    post: CtaState,
    g2: WgGhost,
) -> bool {
    &&& step(ctx, pre, post) && wg_cta_inv(ctx, plan, post, g2)
    &&& less(rank(ctx, plan, post, g2), rank(ctx, plan, pre, g))
}

pub proof fn lemma_pc_sum(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, n: nat, t: int)
    requires
        forall|u: int|
            0 <= u < n ==> #[trigger] thread_rank(ctx, plan, post, u) <= thread_rank(
                ctx,
                plan,
                pre,
                u,
            ),
        0 <= t < n ==> thread_rank(ctx, plan, post, t) < thread_rank(ctx, plan, pre, t),
    ensures
        pc_rank(ctx, plan, post, n) <= pc_rank(ctx, plan, pre, n),
        0 <= t < n ==> pc_rank(ctx, plan, post, n) < pc_rank(ctx, plan, pre, n),
    decreases n,
{
    if n > 0 {
        lemma_pc_sum(ctx, plan, pre, post, (n - 1) as nat, t);
        assert(thread_rank(ctx, plan, post, n - 1) <= thread_rank(ctx, plan, pre, n - 1));
    }
}

pub proof fn lemma_same_pc(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState)
    requires
        forall|i: int|
            0 <= i < ctx.n_threads() ==> (#[trigger] post.threads[i]).pc == pre.threads[i].pc
                && post.threads[i].p == pre.threads[i].p,
    ensures
        pc_rank(ctx, plan, post, ctx.n_threads()) == pc_rank(ctx, plan, pre, ctx.n_threads()),
{
    assert forall|i: int| 0 <= i < ctx.n_threads() implies #[trigger] thread_rank(
        ctx,
        plan,
        post,
        i,
    ) == thread_rank(ctx, plan, pre, i) by {
        assert(post.threads[i].p == pre.threads[i].p);
    }
    lemma_pc_sum(ctx, plan, pre, post, ctx.n_threads(), -1);
    lemma_pc_sum(ctx, plan, post, pre, ctx.n_threads(), -1);
}

pub open spec fn ring_address(ctx: WgCtx, plan: WgPlan, a: int, i: nat) -> bool {
    exists|si: nat|
        #![trigger plan.layout.full_bar_addr(&ctx.l,ctx.place(),si)]
        #![trigger plan.layout.empty_bar_addr(&ctx.l,ctx.place(),si)]
        si < i && (a == plan.layout.full_bar_addr(&ctx.l, ctx.place(), si) || a
            == plan.layout.empty_bar_addr(&ctx.l, ctx.place(), si))
}

pub proof fn lemma_bar_sum(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, i: nat, a: int)
    requires
        forall|mb: int|
            ring_address(ctx, plan, mb, i) ==> cell_rank(plan, #[trigger] post.barriers[mb])
                <= cell_rank(plan, pre.barriers[mb]),
    ensures
        bar_rank(ctx, plan, post, i) <= bar_rank(ctx, plan, pre, i),
        ring_address(ctx, plan, a, i) && cell_rank(plan, post.barriers[a]) < cell_rank(
            plan,
            pre.barriers[a],
        ) ==> bar_rank(ctx, plan, post, i) < bar_rank(ctx, plan, pre, i),
    decreases i,
{
    if i > 0 {
        let s = (i - 1) as nat;
        let fm = plan.layout.full_bar_addr(&ctx.l, ctx.place(), s);
        let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), s);
        assert(ring_address(ctx, plan, fm, i) && ring_address(ctx, plan, em, i));
        assert(cell_rank(plan, post.barriers[fm]) <= cell_rank(plan, pre.barriers[fm]));
        assert(cell_rank(plan, post.barriers[em]) <= cell_rank(plan, pre.barriers[em]));
        assert forall|mb: int| ring_address(ctx, plan, mb, s) implies cell_rank(
            plan,
            #[trigger] post.barriers[mb],
        ) <= cell_rank(plan, pre.barriers[mb]) by {
            let j = choose|j: nat|
                j < s && (mb == plan.layout.full_bar_addr(&ctx.l, ctx.place(), j) || mb
                    == plan.layout.empty_bar_addr(&ctx.l, ctx.place(), j));
            assert(ring_address(ctx, plan, mb, i));
        }
        lemma_bar_sum(ctx, plan, pre, post, s, a);
        if ring_address(ctx, plan, a, i) && a != fm && a != em {
            let j = choose|j: nat|
                j < i && (a == plan.layout.full_bar_addr(&ctx.l, ctx.place(), j) || a
                    == plan.layout.empty_bar_addr(&ctx.l, ctx.place(), j));
            assert(j < s && ring_address(ctx, plan, a, s));
        }
    }
}

pub proof fn lemma_change_rank(plan: WgPlan, b: phase::Phase, d: phase::Change, b2: phase::Phase)
    requires
        phase::change(b, d) == Some(b2),
        b.expected <= 2048,
        b.generation <= plan.layout.trips(),
    ensures
        cell_rank(plan, b2) <= cell_rank(plan, b),
        d is Arrive ==> cell_rank(plan, b2) < cell_rank(plan, b),
{
}

} // verus!
