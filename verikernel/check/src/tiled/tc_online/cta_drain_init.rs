//! The first thread can initialize every barrier before releasing the block.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_exec_int::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_wait::*;
use super::cta_sym_aux::*;
use super::plan_pat::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

proof fn lemma_init_address(ctx: TcCtaCtx, a: int)
    requires
        ctx.wf(),
        a == ctx.q_bar_addr() || (exists|s: nat|
            s < ctx.geo().stages && (a == ctx.full_bar_addr(s) || a == ctx.empty_bar_addr(s))),
    ensures
        a % 8 == 0,
        !spans_overlap(ctx.arena_base(), ctx.geo().arena_bytes as nat, a, 8),
{
    lemma_cta_regions_valid(ctx);
    lemma_bar_addrs_disjoint(ctx);
    if a != ctx.q_bar_addr() {
        let s = choose|s: nat|
            s < ctx.geo().stages && (a == ctx.full_bar_addr(s) || a == ctx.empty_bar_addr(s));
        assert(ctx.full_bar_addr(s) == ctx.full_bar_addr(0) + 8 * s);
        assert(ctx.empty_bar_addr(s) == ctx.empty_bar_addr(0) + 8 * s);
    }
}

proof fn lemma_init_free(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, a: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        a == ctx.q_bar_addr() || (exists|s: nat|
            s < ctx.geo().stages && (a == ctx.full_bar_addr(s) || a == ctx.empty_bar_addr(s))),
        !st.barriers.dom().contains(a),
    ensures
        forall|b: int| #[trigger] st.barriers.dom().contains(b) ==> !spans_overlap(b, 8, a, 8),
        forall|b: int| a <= b < a + 8 ==> !(#[trigger] st.smem.dom().contains(b)),
{
    lemma_init_address(ctx, a);
    reveal(tc_inv_barriers);
    reveal(tc_inv_smem);
    assert forall|b: int| #[trigger] st.barriers.dom().contains(b) implies !spans_overlap(
        b,
        8,
        a,
        8,
    ) by {
        lemma_init_address(ctx, b);
        assert(a != b);
    }
}

proof fn lemma_init_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, a: int, count: u32) -> (post:
    CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        st.pending_wgmmas.len() == 0,
        0 < count <= 1048575,
        !(g.q_phase is Filling) && !(g.q_phase is ReusedForO),
        forall|s: nat| s < ctx.geo().stages ==> !((#[trigger] g.slots[s as int]) is Filling),
        a == ctx.q_bar_addr() || (exists|s: nat|
            s < ctx.geo().stages && (a == ctx.full_bar_addr(s) || a == ctx.empty_bar_addr(s))),
        !st.barriers.dom().contains(a),
        match ctx.lines()[st.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target, expected_arrivals },
            } => resolve_mbar_target(&ctx.l, ctx.place(), st.threads[0], target) == Some(a)
                && expected_arrivals == count,
            _ => false,
        },
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    lemma_init_free(ctx, st, g, a);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    if st.pending_loads.len() > 0 {
        assert(tc_pending_load_ok(ctx, g, st.pending_loads[0]));
    }
    if st.pending_stores.len() > 0 {
        assert(tc_pending_store_ok(ctx, g, st.pending_stores[0]));
    }
    assert(st.pending_loads.len() == 0 && st.pending_stores.len() == 0);
    let th = st.threads[0];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let post = CtaState {
        threads: st.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: st.barriers.insert(a, phase::start(a, count as nat)),
        barrier_init_owner: st.barrier_init_owner.insert(a, 0nat),
        barrier_released: st.barrier_released.insert(a, false),
        wgmma_unfenced_r: mark_unfenced_r(st.wgmma_unfenced_r, 0, inst),
        ..st
    };
    reveal(cta_step_single_thread);
    post
}

proof fn lemma_init_pair(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, s: nat, full: bool) -> (post:
    CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        st.pending_wgmmas.len() == 0,
        g.q_phase is Init,
        s < ctx.geo().stages,
        forall|i: nat| i < ctx.geo().stages ==> !((#[trigger] g.slots[i as int]) is Filling),
        if full {
            g.slots[s as int] is Uninit
        } else {
            g.slots[s as int] is HalfInit
        },
        match ctx.lines()[st.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit {
                    target: MbarTarget::AddrReg { addr },
                    expected_arrivals,
                },
            } => spec_current_r(st.threads[0], addr) == Ok(
                if full {
                    ctx.full_bar_addr(s)
                } else {
                    ctx.empty_bar_addr(s)
                },
            ) && expected_arrivals == (if full {
                1u32
            } else {
                ctx.geo().num_threads
            }),
            _ => false,
        },
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    hide(tc_phase_ok);
    hide(tc_unpub_ok);
    hide(tc_bar_thread_ok);
    hide(verikernel_model::launch::placement::general_binding);
    lemma_cta_regions_valid(ctx);
    let a = if full {
        ctx.full_bar_addr(s)
    } else {
        ctx.empty_bar_addr(s)
    };
    assert(!st.barriers.dom().contains(a)) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, st, g, s));
    }
    assert(a % 8 == 0 && smem_span_bound(&ctx.l, ctx.place(), a, 8));
    lemma_init_next(
        ctx,
        st,
        g,
        a,
        if full {
            1u32
        } else {
            ctx.geo().num_threads
        },
    )
}

#[verifier::rlimit(40)]
pub proof fn lemma_tc_init_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.pm.init_if_pc < st.threads[0].pc < ctx.pm.bar0_pc - 1,
    ensures
        tc_step_env(ctx).step_single(st, post, 0),
        post.threads[0].pc == st.threads[0].pc + 1,
{
    hide(tc_phase_ok);
    hide(tc_unpub_ok);
    hide(tc_bar_slot_ok);
    hide(tc_bar_thread_ok);
    hide(spec_step);
    hide(super::plan_types::persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_init_block_plan(ctx);
    assert(st.threads.len() == ctx.n_threads()) by {
        reveal(tc_inv_shapes);
    }
    lemma_init_leader_pre_facts(ctx, st, g);
    let th = st.threads[0];
    let pc = th.pc as int;
    let pm = ctx.pm;
    let start = pm.init_if_pc as int + 2;
    reveal(init_ring_bars_at);
    if pc == pm.bar0_pc - 2 {
        assert(ctx.lines()[pc] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        }));
        let post = CtaState {
            threads: st.threads.update(0, spec_with_pc(th, th.pc + 1)),
            barrier_released: next_barrier_released(st, 0),
            barrier_release_clock: next_barrier_release_clock(st, 0, st.vclock[0][0] + 1),
            vclock: st.vclock.update(0, vclock_tick(st.vclock[0], 0)),
            ..st
        };
        assert(tc_step_env(ctx).step_single(st, post, 0)) by {
            reveal(cta_step_single_thread);
        }
        post
    } else if pc < start {
        lemma_qbar_binding(ctx);
        lemma_q_bar_span(ctx);
        assert(!st.barriers.dom().contains(ctx.q_bar_addr())) by {
            assert(g.q_phase is Uninit);
            reveal(tc_inv_barriers);
        }
        lemma_init_next(ctx, st, g, ctx.q_bar_addr(), 1)
    } else if pc < start + 2 {
        lemma_init_pair(ctx, st, g, 0, pc == start)
    } else {
        let off = pc - (start + 2);
        let s = 1 + off / 4;
        let part = off % 4;
        assert(1 <= s < ctx.geo().stages && (s * 8) as u32 as int == s * 8);
        assert(pc == start + 2 + 4 * (s - 1) + part);
        let _ = ctx.lines()[start + 2 + 4 * (s - 1)];
        if part == 0 || part == 2 {
            assert(ctx.lines()[pc]->Inst_inst is AddU32);
            let base = if part == 0 {
                ctx.full_bar_addr(0)
            } else {
                ctx.empty_bar_addr(0)
            };
            lemma_exec_u32_alu(tc_step_env(ctx), st, 0, pm.init_addr_r, (base + s * 8) % 4294967296)
        } else {
            assert(ctx.lines()[pc]->Inst_inst is MbarrierInit);
            lemma_init_pair(ctx, st, g, s as nat, part == 1)
        }
    }
}

} // verus!
