//! The elected leader initializes each barrier before releasing the set at the fence.
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_sound::*;
use super::super::WgEpiloguePlan;
use super::barriers::*;
use super::frame::*;
use super::pcs_facts::*;
use super::step::*;
use super::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::ir::MbarTarget;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;

verus! {

spec fn init_at(s: Step, addr: int, count: nat) -> bool {
    match s.line() {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals },
        } => resolve_mbar_target(&s.ctx.l, s.ctx.place(), s.pre.threads[0], target) == Some(addr)
            && expected_arrivals == count,
        _ => false,
    }
}

spec fn ring_addr(ctx: WgCtx, plan: WgPlan, i: int) -> int {
    let site = plan.pcs.init_sites@[i];
    if site.is_full {
        plan.layout.full_bar_addr(&ctx.l, ctx.place(), site.stage as nat)
    } else {
        plan.layout.empty_bar_addr(&ctx.l, ctx.place(), site.stage as nat)
    }
}

proof fn lemma_site(s: Step, i: int)
    requires
        s.valid(),
        !s.g.bar_done,
        0 <= i < s.plan.pcs.init_sites@.len(),
        s.plan.pcs.init_sites@[i].pc == s.pc(),
    ensures
        init_at(
            s,
            ring_addr(s.ctx, s.plan, i),
            if s.plan.pcs.init_sites@[i].is_full {
                1nat
            } else {
                s.plan.layout.cons_threads()
            },
        ),
        barrier_addr(s.ctx, s.plan, ring_addr(s.ctx, s.plan, i)),
        s.plan.sym_at@[s.pc() + 1] == s.plan.sym_at@[s.pc()],
        !s.pre.barriers.dom().contains(ring_addr(s.ctx, s.plan, i)),
{
    let (ctx, plan) = (s.ctx, s.plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, i);
    lemma_wg_n_threads(ctx, plan);
    lemma_thread(s);
    let site = plan.pcs.init_sites@[i];
    assert(site.stage < plan.layout.stages && plan.layout.stages < 4096 && plan.layout.cons_wgs
        <= 16) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    };
    lemma_ring_bar(ctx, plan, site.stage as nat);
    vstd::arithmetic::div_mod::lemma_small_mod(0, plan.layout.stages as nat);
    assert(s.env().cur_slot() == 0);
    if let FlatPtxLine::Inst {
        inst: KernelInst::MbarrierInit { target: MbarTarget::AddrReg { addr }, .. },
    } = s.line() {
        lemma_matches_get_r(plan.sym_at@[s.pc()], s.env(), s.pre.threads[0], addr);
        let sym = plan.sym_at@[s.pc()].r[addr.id as int];
        assert(sym.eval(s.env()) == Some(ring_addr(ctx, plan, i))) by {
            if site.is_full {
            } else {
            }
        };
        assert(spec_current_r(s.pre.threads[0], addr) == Ok(ring_addr(ctx, plan, i)));
    }
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
}

proof fn lemma_epi_site(s: Step, id: u32)
    requires
        s.valid(),
        !s.g.bar_done,
        s.plan.epilogue is TmaStoreS2g,
        id == s.plan.epilogue->TmaStoreS2g_epi_bar_region,
        s.pc() == s.plan.epilogue->TmaStoreS2g_epi_bar_init_pc as int,
    ensures
        init_at(
            s,
            region_base_addr(&s.ctx.l, s.ctx.place(), id)->Some_0,
            s.plan.layout.cons_threads(),
        ),
        s.plan.sym_at@[s.pc() + 1] == s.plan.sym_at@[s.pc()],
        !s.pre.barriers.dom().contains(region_base_addr(&s.ctx.l, s.ctx.place(), id)->Some_0),
{
    let (ctx, plan) = (s.ctx, s.plan);
    lemma_wg_epi_pc_facts(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_thread(s);
    lemma_epi_bar(ctx, plan, id);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
}

spec fn init_post(s: Step, post: CtaState, addr: int, count: nat) -> bool {
    let pre = s.pre;
    let th = pre.threads[0];
    &&& init_at(s, addr, count)
    &&& barrier_addr(s.ctx, s.plan, addr)
    &&& !pre.barriers.dom().contains(addr)
    &&& post == (CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, phase::start(addr, count)),
        barrier_init_owner: pre.barrier_init_owner.insert(addr, 0nat),
        barrier_released: pre.barrier_released.insert(addr, false),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, s.line()->Inst_inst),
        ..pre
    })
}

proof fn lemma_init(s: Step, addr: int, count: nat) -> (post: CtaState)
    requires
        s.valid(),
        !s.g.bar_done,
        s.t == 0,
        init_at(s, addr, count),
        0 < count <= 1048575,
        barrier_addr(s.ctx, s.plan, addr),
        !s.pre.barriers.dom().contains(addr),
    ensures
        s.runs(post),
        init_post(s, post, addr, count),
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    lemma_thread(s);
    lemma_bar_addr(ctx, plan, addr);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    assert forall|a: int| #[trigger] pre.barriers.dom().contains(a) implies !spans_overlap(
        a,
        8,
        addr,
        8,
    ) by {
        lemma_bar_addr(ctx, plan, a);
        assert(a != addr);
    };
    let th = pre.threads[0];
    reveal(cta_step_single_thread);
    CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, phase::start(addr, count)),
        barrier_init_owner: pre.barrier_init_owner.insert(addr, 0nat),
        barrier_released: pre.barrier_released.insert(addr, false),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, s.line()->Inst_inst),
        ..pre
    }
}

spec fn fence_post(pre: CtaState) -> CtaState {
    let th = pre.threads[0];
    CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barrier_released: next_barrier_released(pre, 0),
        barrier_release_clock: next_barrier_release_clock(pre, 0, pre.vclock[0][0] + 1),
        vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
        ..pre
    }
}

proof fn lemma_special(s: Step) -> (post: CtaState)
    requires
        s.valid(),
        s.local(),
        !s.g.bar_done,
        !s.regular(),
    ensures
        s.runs(post),
        s.t == 0,
        s.next_matches(post),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
        s.plan.pcs.init_bra_pc < s.pc() <= s.plan.pcs.init_fence_pc,
        if s.pc() == s.plan.pcs.init_fence_pc {
            post == fence_post(s.pre)
        } else {
            exists|a: int, c: nat| #[trigger] init_post(s, post, a, c)
        },
{
    let (ctx, plan, pre) = (s.ctx, s.plan, s.pre);
    let p = plan.pcs;
    lemma_thread(s);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    assert(0 < plan.layout.cons_threads() <= 1048575) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    };
    let post = if s.pc() == p.init_fence_pc {
        let next = fence_post(pre);
        assert(s.runs(next)) by {
            reveal(cta_step_single_thread);
        };
        lemma_matches_subsumes(
            plan.sym_at@[s.pc()],
            plan.sym_at@[s.pc() + 1],
            s.env(),
            pre.threads[0],
        );
        next
    } else if wg_is_ring_init_pc(plan, s.pc()) {
        let i = choose|i: int|
            0 <= i < p.init_sites@.len() && (#[trigger] p.init_sites@[i]).pc == s.pc();
        lemma_site(s, i);
        let a = ring_addr(ctx, plan, i);
        let c = if p.init_sites@[i].is_full {
            1nat
        } else {
            plan.layout.cons_threads()
        };
        let next = lemma_init(s, a, c);
        assert(init_post(s, next, a, c));
        next
    } else {
        let id = plan.epilogue->TmaStoreS2g_epi_bar_region;
        lemma_epi_site(s, id);
        let a = region_base_addr(&ctx.l, ctx.place(), id)->Some_0;
        let next = lemma_init(s, a, plan.layout.cons_threads());
        assert(init_post(s, next, a, plan.layout.cons_threads()));
        next
    };
    assert(plan.sym_at@[s.pc() + 1].matches_thread(s.env(), pre.threads[0]));
    assert(post.threads[0] == spec_with_pc(pre.threads[0], (s.pc() + 1) as nat));
    reveal(WgSymFile::matches_thread);
    post
}

proof fn lemma_init_address(s: Step, a: int, c: nat)
    requires
        s.valid(),
        s.local(),
        !s.g.bar_done,
        !s.regular(),
        s.pc() != s.plan.pcs.init_fence_pc,
        init_at(s, a, c),
    ensures
        forall|i: int|
            0 <= i < s.plan.pcs.init_sites@.len() && #[trigger] ring_addr(s.ctx, s.plan, i) == a
                ==> s.plan.pcs.init_sites@[i].pc == s.pc(),
        match s.plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_bar_init_pc, .. } => a
                == region_base_addr(&s.ctx.l, s.ctx.place(), epi_bar_region)->Some_0 ==> s.pc()
                == epi_bar_init_pc as int,
            _ => true,
        },
{
    let (ctx, plan) = (s.ctx, s.plan);
    let p = plan.pcs;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_thread(s);
    assert(verikernel_model::launch::placement::general_admissible(&ctx.l, ctx.place())) by {
        reveal(WgCtx::wf);
    };
    super::super::plan_geo::lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    if wg_is_ring_init_pc(plan, s.pc()) {
        let j = choose|j: int|
            0 <= j < p.init_sites@.len() && (#[trigger] p.init_sites@[j]).pc == s.pc();
        lemma_site(s, j);
        lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, j);
        assert(a == ring_addr(ctx, plan, j));
        assert forall|i: int|
            0 <= i < p.init_sites@.len() && #[trigger] ring_addr(ctx, plan, i)
                == a implies p.init_sites@[i].pc == s.pc() by {
            lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, i);
            assert(p.init_sites@[j].is_full == p.init_sites@[i].is_full);
            assert(i == j);
        };
    } else {
        lemma_epi_site(s, plan.epilogue->TmaStoreS2g_epi_bar_region);
        assert forall|i: int| 0 <= i < p.init_sites@.len() implies #[trigger] ring_addr(
            ctx,
            plan,
            i,
        ) != a by {
            lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, i);
        };
    }
}

pub proof fn lemma_prologue(s: Step) -> (post: CtaState)
    requires
        s.valid(),
        s.local(),
        !s.g.bar_done,
    ensures
        s.runs(post),
        wg_cta_inv(s.ctx, s.plan, post, s.g),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
{
    let (ctx, plan, pre, g, t) = (s.ctx, s.plan, s.pre, s.g, s.t);
    let p = plan.pcs;
    lemma_thread(s);
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_epi_pc_facts(&ctx.s, &ctx.p, &ctx.l, plan);
    let post = if s.regular() {
        super::regular::lemma_regular_step(s)
    } else {
        lemma_special(s)
    };
    lemma_thread_shape(s, post);
    reveal(wg_cta_inv);
    if !s.regular() && s.pc() != p.init_fence_pc {
        let (a, c) = choose|a: int, c: nat| #[trigger] init_post(s, post, a, c);
        assert(init_post(s, post, a, c));
        lemma_init_address(s, a, c);
    }
    assert(s.framed(post, g));
    assert(wg_prod_inv(ctx, plan, post, g)) by {
        reveal(wg_prod_inv);
    };
    assert(wg_slots_inv(ctx, plan, post, g)) by {
        reveal(wg_slots_inv);
    };
    assert(wg_prologue_inv(ctx, plan, post, g)) by {
        reveal(wg_prologue_inv);
        assert(post.threads[t].pc == s.next_pc());
        assert(post.threads[t].mem == ctx.mem);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies {
            let th = #[trigger] post.threads[u];
            &&& th.pc <= p.bar_sync_pc
            &&& (u > 0 ==> th.pc <= p.init_bra_pc || th.pc == p.init_join_pc || th.pc
                == p.bar_sync_pc)
            &&& plan.sym_at@[th.pc as int].matches_thread(
                super::super::plan_geo::wg_eval_env(ctx, plan, u, 0),
                th,
            )
            &&& th.mem == ctx.mem && spec_state_reg_counts_match(th, &ctx.p)
        } by {
            assert(pre.threads[u].pc < ctx.lines().len());
        };
        assert forall|i: int| 0 <= i < p.init_sites@.len() implies {
            let site = #[trigger] p.init_sites@[i];
            let a = ring_addr(ctx, plan, i);
            let c = if site.is_full {
                1nat
            } else {
                plan.layout.cons_threads()
            };
            if post.threads[0].pc > site.pc {
                &&& post.barriers.get(a) == Some(phase::start(a, c))
                &&& post.barrier_init_owner.get(a) == Some(0nat)
                &&& post.barrier_released.get(a) == Some(post.threads[0].pc > p.init_fence_pc)
                &&& (post.threads[0].pc > p.init_fence_pc
                    ==> post.barrier_release_clock.dom().contains(a)
                    && post.barrier_release_clock[a] <= post.vclock[0][0])
            } else {
                !post.barriers.dom().contains(a)
            }
        } by {
            lemma_wg_init_site_at(&ctx.s, &ctx.p, &ctx.l, plan, i);
            if s.pc() == p.init_sites@[i].pc {
                lemma_site(s, i);
            }
            if !s.regular() && s.pc() != p.init_fence_pc {
                let (a, c) = choose|a: int, c: nat| #[trigger] init_post(s, post, a, c);
                if a == ring_addr(ctx, plan, i) {
                    lemma_init_address(s, a, c);
                    assert(p.init_sites@[i].pc == s.pc());
                }
            }
        };
        if let WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_bar_init_pc, .. } = plan.epilogue {
            if s.pc() == epi_bar_init_pc {
                lemma_epi_site(s, epi_bar_region);
            }
        }
    };
    lemma_finish(s, post, g);
    post
}

} // verus!
