//! Terminal-PC characterization and finite progress (`cta_extension`) theorem
//! for `MmaSync` multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_ctrl::*;
use super::cta_mma_inv::*;
use super::cta_mma_load::*;
use super::cta_mma_rank::*;
use super::cta_mma_sync::*;
use super::cta_sync_init::*;
use super::cta_sync_ring::*;
use super::cta_wf::*;
use super::plan::*;
use super::ring_complete::*;
use super::ring_layout::*;
use super::ring_state::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Terminal state equivalence: `cta_terminal` iff all 32 threads are at `ret_pc` with empty TMA loads.
pub proof fn lemma_mma_terminal_equiv(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    place: Placement,
    members: Seq<ThreadContext>,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    num_iters: nat,
    st: CtaState,
    g: PipeGhost,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        pipe_common_inv(
            s,
            l,
            inp,
            base,
            place,
            kernel_lines(p),
            members,
            mem,
            plan,
            num_iters,
            st,
            g,
        ),
        st.pending_wgmmas.len() == 0,
    ensures
        cta_terminal(kernel_lines(p), st) ==> (forall|t: int|
            0 <= t < 32 ==> (#[trigger] st.threads[t]).pc == plan.ret_pc as nat),
        (st.pending_loads.len() == 0 && (forall|t: int|
            0 <= t < 32 ==> (#[trigger] st.threads[t]).pc == plan.ret_pc as nat)) ==> cta_terminal(
            kernel_lines(p),
            st,
        ),
{
    let lines = kernel_lines(p);
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.barsync_pc < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1
        == lines.len() && lines[plan.ret_pc as int] is Ret) by {
        reveal(PipelinePlan::sites_valid);
    }
    reveal(pipe_ghost_ok);
    if cta_terminal(lines, st) {
        assert forall|t: int| 0 <= t < 32 implies (#[trigger] st.threads[t]).pc
            == plan.ret_pc as nat by {
            assert(st.threads[t].pc < lines.len() && lines[st.threads[t].pc as int] is Ret);
            lemma_mma_classify_pc(plan, s, p, l, st.threads[t].pc);
        }
    }
    if st.pending_loads.len() == 0 && (forall|t: int|
        0 <= t < 32 ==> (#[trigger] st.threads[t]).pc == plan.ret_pc as nat) {
        assert(g.phase == 1) by {
            if g.phase == 0 {
                reveal(pipe_phase0_threads_ok);
                let _ = st.threads[0];
            }
        }
        reveal(pipe_phase1_ok);
        assert(g.k_col == num_iters && g.rem_arrive == 0) by {
            let _ = st.threads[0];
            if g.k_col > 0 {
                assert forall|t: int| 0 <= t < 32 implies g.t_arrived[t] by {
                    let _ = st.threads[t];
                }
                lemma_count_unarrived_all_true(g.t_arrived, 32);
            }
        }
        reveal(ring_bar_vis);
        reveal(ring_full_bars);
        reveal(ring_empty_bars);
        assert forall|addr: int| #[trigger] st.barriers.dom().contains(addr) implies {
            let b = st.barriers[addr];
            b.debt == 0 && b.pending == b.expected
        } by {
            let si = choose|si: nat|
                si < plan.rl.stages as nat && (addr == full_bar_addr(l, place, plan.rl, si) || addr
                    == empty_bar_addr(l, place, plan.rl, si));
            let _ = full_bar_addr(l, place, plan.rl, si);
            let _ = empty_bar_addr(l, place, plan.rl, si);
        }
    }
}

proof fn lemma_mma_progress_tma(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(pre),
        pre.pending_loads.len() > 0,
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
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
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
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 32) && g.phase == 1 && g.t_iter.len() == 32
        && pre.pending_stores.len() == 0 && plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s)
        && pre.threads[0].mem == mem && (num_iters as int) * (plan.rl.tile_k as int)
        <= plan.cs.k_dim.eval(inp)) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        reveal(pipe_ghost_ok);
        if g.phase == 0 {
            reveal(pipe_phase0_bars_ok);
        }
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
        let _ = pre.threads[0];
        lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
        assert((num_iters as int) * (plan.rl.tile_k as int) == (plan.rl.tile_k as int) * (
        num_iters as int)) by (nonlinear_arith);
    }
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
        && plan.ret_pc + 1 == lines.len()) by {
        reveal(PipelinePlan::sites_valid);
    }
    let (post, chunk, reads) = {
        reveal(pipe_phase1_ok);
        lemma_tma_service_complete_exists(
            s,
            l,
            &plan.cs,
            inp,
            place,
            members,
            mem,
            pre,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
        )
    };
    lemma_tma_service_step_frame(s, l, inp, members, pre, post, 0, chunk, reads);
    assert(post.warp_branch_history == pre.warp_branch_history && post.ideal_regs == pre.ideal_regs
        && post.global_ideal == pre.global_ideal) by {
        reveal(cta_step_tma_service);
    }
    let g_raw = lemma_pipe_step_tma_service(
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
        0,
        chunk,
        reads,
    );
    let g2 = lemma_mma_keep_acc_ghost(
        s,
        p,
        l,
        inp,
        base,
        place,
        members,
        mem,
        plan,
        num_iters,
        pre,
        post,
        g,
        g_raw,
        -1,
    );
    lemma_mma_extra_preserve_tma(
        s,
        p,
        l,
        inp,
        place,
        members[0],
        mem,
        plan,
        num_iters,
        pre,
        post,
        g,
        g2,
    );
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post)) by {
        reveal(pipe_ghost_ok);
        reveal(cta_step);
    }
    lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
    lemma_mma_warp_rank_dec(lines, plan, num_iters, pre, post, g, g2, true);
    (post, g2)
}

proof fn lemma_mma_progress_compute(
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
    c_pc: usize,
) -> (res: (CtaState, PipeGhost))
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(pre),
        is_compute_pc(&plan.compute, c_pc),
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
            &&& (forall|u: int| 0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == c_pc as nat)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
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
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(plan.compute is Mma) by {
        reveal(PipelinePlan::compute_valid);
    }
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    assert(cta_state_shapes(pre, 32) && g.t_iter.len() == 32 && pre.pending_stores.len() == 0
        && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < c_pc && c_pc < plan.arrive_empty_pc && plan.arrive_empty_pc
        < plan.loop_back_pc && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc
        < plan.ret_pc && plan.ret_pc + 1 == lines.len()) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    let (post, g2): (CtaState, PipeGhost) = if exists|li: int|
        0 <= li < loads.len() && loads[li].pc == c_pc {
        let li = choose|li: int| 0 <= li < loads.len() && loads[li].pc == c_pc;
        let post = lemma_mma_step_load_exists(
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
            g,
            li,
        );
        let g2 = lemma_mma_step_load_preserve(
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
            li,
        );
        (post, g2)
    } else {
        let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == c_pc;
        lemma_mma_step_sync(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, si)
    };
    assert(cta_step(s, l, inp, svc, c, place, lines, members, pre, post) && post.threads.len() == 32
        && g2.t_iter == g.t_iter && post.pending_loads == pre.pending_loads && forall|u: int|
        0 <= u < 32 ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc + 1) by {
        reveal(cta_step);
        reveal(cta_step_warp);
        reveal(pipe_ghost_ok);
        assert forall|u: int| 0 <= u < 32 implies (#[trigger] post.threads[u]).pc
            == pre.threads[u].pc + 1 by {
            let _ = pre.threads[u];
        }
    }
    lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
    lemma_mma_warp_rank_dec(lines, plan, num_iters, pre, post, g, g2, false);
    (post, g2)
}

proof fn lemma_mma_progress_barsync(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(pre),
        g.phase == 0,
        pre.pending_loads.len() == 0,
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
            &&& (forall|u: int|
                0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == plan.barsync_pc as nat)
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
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
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    hide(thread_rem_rank);
    hide(sum_thread_ranks);
    hide(cta_progress_rank);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 32) && g.t_iter.len() == 32 && pre.pending_stores.len() == 0
        && plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc
        && plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc
        && plan.ret_pc + 1 == lines.len() && lines[plan.barsync_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BarSync,
    })) by {
        reveal(pipe_ghost_ok);
        reveal(PipelinePlan::sites_valid);
    }
    let (post, g2) = lemma_pipe_step_barsync(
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
        g,
    );
    assert(post.pending_wgmmas.len() == 0 && post.threads.len() == 32 && post.pending_loads
        == pre.pending_loads && g2.t_iter.len() == 32 && g2.acc_steps.len() == 32 && g2.t_iter
        == g.t_iter && forall|u: int|
        0 <= u < 32 ==> (#[trigger] post.threads[u]).pc == plan.barsync_pc as nat + 1
            && g2.t_iter[u] == 0 && g.t_iter[u] == 0 && g2.acc_steps[u].len() == plan.kind.num_acc()
            && (forall|ai: int| 0 <= ai < plan.kind.num_acc() ==> g2.acc_steps[u][ai] == 0)) by {
        reveal(cta_step);
        reveal(cta_step_single_thread);
        reveal(cta_step_tma_service);
        reveal(cta_step_tma_store_read);
        reveal(cta_step_tma_retire);
        reveal(cta_step_warp);
        reveal(cta_step_warpgroup);
        reveal(pipe_ghost_ok);
        reveal(pipe_phase0_threads_ok);
        reveal(pipe_phase1_ok);
        assert forall|u: int| 0 <= u < 32 implies (#[trigger] post.threads[u]).pc
            == plan.barsync_pc as nat + 1 && g2.t_iter[u] == 0 && g.t_iter[u] == 0
            && g2.acc_steps[u].len() == plan.kind.num_acc() && (forall|ai: int|
            0 <= ai < plan.kind.num_acc() ==> g2.acc_steps[u][ai] == 0) by {
            let _ = pre.threads[u];
            let _ = post.threads[u];
        }
        assert forall|u: int| 0 <= u < 32 implies g2.t_iter[u] == g.t_iter[u] by {
            let _ = post.threads[u];
        }
        assert(g2.t_iter =~= g.t_iter);
    }
    lemma_mma_extra_barsync(s, p, l, inp, place, members[0], mem, plan, pre, post, g, g2);
    lemma_cta_step_preserves_well_formed(s, l, inp, svc, c, place, lines, members, pre, post);
    lemma_mma_warp_rank_dec(lines, plan, num_iters, pre, post, g, g2, false);
    (post, g2)
}

proof fn lemma_mma_progress_step(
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
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(pre),
        !cta_terminal(kernel_lines(p), pre),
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
        }),
    ensures
        ({
            let (post, g2) = res;
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& cta_step(s, l, inp, svc, c, place, lines, members, pre, post)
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
            &&& cta_threads_well_formed(post)
            &&& cta_progress_rank(lines, plan, num_iters, post, g2) < cta_progress_rank(
                lines,
                plan,
                num_iters,
                pre,
                g,
            )
        }),
{
    hide(thread_rem_rank);
    hide(sum_thread_ranks);
    hide(cta_progress_rank);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    assert(plan.compute is Mma && plan.compute->Mma_loads@.len() > 0
        && plan.compute->Mma_steps@.len() > 0) by {
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(cta_state_shapes(pre, 32) && g.phase <= 1 && g.t_iter.len() == 32
        && pre.pending_stores.len() == 0) by {
        reveal(pipe_ghost_ok);
    }
    assert(plan.barsync_pc < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc
        && plan.loop_br_pc < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc
        && plan.wait_empty_pc + 1 < plan.prod_sites[0].pc && plan.prod_sites[0].pc
        < plan.prod_sites[1].pc && plan.prod_sites[1].pc < plan.prod_sites[2].pc
        && plan.prod_sites[2].pc < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc
        && plan.wait_full_pc + 1 < loads[0].pc && loads[0].pc < plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc == plan.loop_back_pc + 1
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.prod_sites[0].op != plan.prod_sites[1].op && plan.prod_sites[0].op
        != plan.prod_sites[2].op && plan.prod_sites[1].op != plan.prod_sites[2].op && (forall|
        i: int,
    |
        0 <= i < loads.len() ==> plan.wait_full_pc + 1 < (#[trigger] loads[i]).pc
            < plan.arrive_empty_pc) && (forall|i: int|
        0 <= i < steps.len() ==> plan.wait_full_pc + 1 < (#[trigger] steps[i]).pc
            < plan.arrive_empty_pc)) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    if pre.pending_loads.len() > 0 {
        lemma_mma_progress_tma(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
    } else if g.phase == 0 {
        if exists|t: int| 0 <= t < 32 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat {
            let t = choose|t: int|
                0 <= t < 32 && (#[trigger] pre.threads[t]).pc < plan.barsync_pc as nat;
            lemma_mma_progress_step_single(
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
                g,
                t,
            )
        } else {
            assert(forall|u: int|
                0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == plan.barsync_pc as nat) by {
                reveal(pipe_phase0_threads_ok);
                assert forall|u: int| 0 <= u < 32 implies (#[trigger] pre.threads[u]).pc
                    == plan.barsync_pc as nat by {
                    let _ = pre.threads[u];
                }
            }
            lemma_mma_progress_barsync(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g)
        }
    } else if exists|t: int| 0 <= t < 32 && g.t_iter[t] < g.k_col {
        if exists|t: int|
            0 <= t < 32 && g.t_iter[t] < g.k_col && !is_compute_pc(
                &plan.compute,
                (#[trigger] pre.threads[t]).pc as usize,
            ) {
            let t = choose|t: int|
                0 <= t < 32 && g.t_iter[t] < g.k_col && !is_compute_pc(
                    &plan.compute,
                    (#[trigger] pre.threads[t]).pc as usize,
                );
            assert((loads[0].pc as nat) < pre.threads[t].pc <= (plan.loop_back_pc as nat)) by {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
            }
            lemma_mma_progress_step_single(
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
                g,
                t,
            )
        } else {
            let t = choose|t: int| 0 <= t < 32 && g.t_iter[t] < g.k_col;
            let c_pc = pre.threads[t].pc as usize;
            assert((loads[0].pc as nat) < pre.threads[t].pc <= (plan.loop_back_pc as nat)
                && is_compute_pc(&plan.compute, c_pc)) by {
                reveal(pipe_phase1_ok);
                let _ = pre.threads[t];
            }
            lemma_mma_lockstep_converge(
                plan,
                s,
                p,
                l,
                inp,
                place,
                members[0],
                mem,
                num_iters,
                pre,
                g,
                t,
                c_pc,
            );
            assert(forall|u: int| 0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == c_pc as nat)
                by {
                assert forall|u: int| 0 <= u < 32 implies (#[trigger] pre.threads[u]).pc
                    == c_pc as nat by {
                    if pre.threads[u].pc < c_pc as nat {
                        assert(!is_compute_pc(&plan.compute, pre.threads[u].pc as usize));
                        assert(false);
                    }
                }
            }
            lemma_mma_progress_compute(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, c_pc)
        }
    } else if g.k_col < num_iters && !tma_active_done(g.ta) {
        assert(pre.threads[0].pc < plan.wait_full_pc as nat && pre.threads[0].pc
            > plan.barsync_pc as nat) by {
            reveal(pipe_phase1_ok);
            reveal(ring_active_tiles);
            let _ = pre.threads[0];
            let _ = plan.prod_sites@[0];
            let _ = plan.prod_sites@[1];
            let _ = plan.prod_sites@[2];
        }
        lemma_mma_progress_step_single(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, 0)
    } else if exists|t: int|
        0 <= t < 32 && (#[trigger] pre.threads[t]).pc != plan.ret_pc as nat && pre.threads[t].pc
            != loads[0].pc as nat {
        let t = choose|t: int|
            0 <= t < 32 && (#[trigger] pre.threads[t]).pc != plan.ret_pc as nat && pre.threads[t].pc
                != loads[0].pc as nat;
        assert(pre.threads[t].pc > plan.barsync_pc as nat && (pre.threads[t].pc < loads[0].pc as nat
            || pre.threads[t].pc >= plan.loop_exit_pc as nat) && !is_compute_pc(
            &plan.compute,
            pre.threads[t].pc as usize,
        ) && (pre.threads[t].pc == plan.wait_full_pc as nat ==> tma_active_done(g.ta))) by {
            reveal(pipe_ghost_ok);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t];
            assert(pre.threads[t].pc < lines.len() && (pre.threads[t].pc as usize) as nat
                == pre.threads[t].pc);
            if pre.threads[t].pc == plan.wait_full_pc as nat {
                assert(g.t_iter[t] < num_iters && g.t_iter[t] <= g.k_col && !(g.t_iter[t]
                    < g.k_col));
            }
            if pre.threads[t].pc < loads[0].pc as nat {
                reveal(PipelinePlan::compute_valid);
                reveal(mma_loads_sorted);
                reveal(mma_compute_sites_ok);
                if is_compute_pc(&plan.compute, pre.threads[t].pc as usize) {
                    if exists|i: int|
                        0 <= i < loads.len() && loads[i].pc == pre.threads[t].pc as usize {
                        let i = choose|i: int|
                            0 <= i < loads.len() && loads[i].pc == pre.threads[t].pc as usize;
                        if i > 0 {
                            assert(loads[0].pc < loads[i].pc);
                        }
                        assert(loads[0].pc <= loads[i].pc);
                    } else {
                        let i = choose|i: int|
                            0 <= i < steps.len() && steps[i].pc == pre.threads[t].pc as usize;
                        let a_ld = loads[steps[i].a_load_idx as int];
                        if steps[i].a_load_idx > 0 {
                            assert(loads[0].pc < a_ld.pc);
                        }
                        assert(loads[0].pc <= a_ld.pc < steps[i].pc);
                    }
                }
            }
        }
        lemma_mma_progress_step_single(s, p, l, inp, base, mem, choices, svc, plan, c, pre, g, t)
    } else {
        lemma_mma_terminal_equiv(s, p, l, inp, base, place, members, mem, plan, num_iters, pre, g);
        assert(forall|u: int| 0 <= u < 32 ==> (#[trigger] pre.threads[u]).pc == loads[0].pc as nat)
            by {
            let t0 = choose|t: int|
                0 <= t < 32 && (#[trigger] pre.threads[t]).pc != plan.ret_pc as nat;
            assert(pre.threads[t0].pc == loads[0].pc as nat);
            reveal(pipe_phase1_ok);
            let _ = pre.threads[t0];
            assert(g.k_col < num_iters);
            assert forall|u: int| 0 <= u < 32 implies (#[trigger] pre.threads[u]).pc
                == loads[0].pc as nat by {
                let _ = pre.threads[u];
            }
        }
        lemma_mma_progress_compute(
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
            g,
            loads[0].pc,
        )
    }
}

/// Finite progress (`cta_extension`) from any reachable `MmaSync` CTA state.
pub proof fn lemma_mma_progress(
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
    st: CtaState,
    g: PipeGhost,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is MmaSync,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        cta_threads_well_formed(st),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(s, l, inp, base, place, lines, members, mem, plan, num_iters, st, g)
            &&& mma_extra_inv(s, l, inp, place, lines, members[0], mem, plan, st, g)
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            exists|ext: Seq<CtaState>| #[trigger]
                cta_extension(s, l, inp, svc, c, place, lines, members, st, ext)
        }),
    decreases
            cta_progress_rank(
                kernel_lines(p),
                plan,
                (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat,
                st,
                g,
            ),
{
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    if cta_terminal(lines, st) {
        let ext = seq![st];
        assert(cta_extension(s, l, inp, svc, c, place, lines, members, st, ext));
    } else {
        let (next, g2) = lemma_mma_progress_step(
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
            st,
            g,
        );
        lemma_mma_progress(s, p, l, inp, base, mem, choices, svc, plan, c, next, g2);
        let tail = choose|ext: Seq<CtaState>| #[trigger]
            cta_extension(s, l, inp, svc, c, place, lines, members, next, ext);
        let ext = seq![st] + tail;
        assert(cta_extension(s, l, inp, svc, c, place, lines, members, st, ext)) by {
            assert(ext[0] == st && ext.last() == tail.last());
            assert forall|k: int| 0 <= k && k + 1 < ext.len() implies cta_step(
                s,
                l,
                inp,
                svc,
                c,
                place,
                lines,
                members,
                #[trigger] ext[k],
                ext[k + 1],
            ) by {
                if k == 0 {
                    assert(ext[0] == st && ext[1] == next);
                } else {
                    assert(ext[k] == tail[k - 1] && ext[k + 1] == tail[k]);
                }
            }
        }
    }
}

} // verus!
