//! Consumer WG `1..W` control-flow (`Label`/`Branch`/`BranchIf`) step preservation
//! for `wg_cta_inv` (`split_bra`, loop control, `cons_exit_label`, `done_label`).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgLayout, WgPlan};
use super::cons_frame_inv::*;
use super::pure_step_uniq::*;
use crate::tiled::pipeline::cta_inv::expected_branch_hist;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_no_packed_pure_range(
    lay: WgLayout,
    epi_off: u32,
    c_pid: Option<u32>,
    lines: Seq<FlatPtxLine>,
    sym: Seq<WgSymFile>,
    lo: int,
    hi: int,
)
    requires
        0 <= lo <= hi < sym.len(),
        sym.len() == lines.len(),
        wg_pure_range_ok(lay, epi_off, c_pid, lines, sym, lo, hi),
        forall|rid: int| 0 <= rid < sym[lo].r.len() ==> !(#[trigger] sym[lo].r[rid] is PackedBf16),
    ensures
        forall|rid: int| 0 <= rid < sym[hi].r.len() ==> !(#[trigger] sym[hi].r[rid] is PackedBf16),
    decreases hi - lo,
{
    if lo < hi {
        reveal(wg_step_sym_u32_alu);
        assert(wg_step_sym_inst(lay, epi_off, c_pid, sym[lo], lines[lo]->Inst_inst, sym[lo + 1]));
        assert forall|rid: int| 0 <= rid < sym[lo + 1].r.len() implies !(#[trigger] sym[lo + 1].r[rid] is PackedBf16) by {}
        lemma_no_packed_pure_range(lay, epi_off, c_pid, lines, sym, lo + 1, hi);
    }
}

/// Pure proof that `plan.sym_at@[cons_exit_label_pc]` contains no `PackedBf16` entries.
proof fn lemma_no_packed_before_exit(ctx: WgCtx, plan: WgPlan)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        forall|rid: int| 0 <= rid < plan.sym_at@[plan.pcs.cons_exit_label_pc as int].r.len()
            ==> !(#[trigger] plan.sym_at@[plan.pcs.cons_exit_label_pc as int].r[rid] is PackedBf16),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let sym = plan.sym_at@;
    let epi_off = wg_plan_epi_off(plan);
    let c_pid = wg_plan_c_param_id(plan);
    assert(forall|rid: int| 0 <= rid < sym[0].r.len() ==> !(#[trigger] sym[0].r[rid] is PackedBf16));
    lemma_no_packed_pure_range(lay, epi_off, c_pid, lines, sym, 0, pcs.init_bra_pc as int);
    lemma_no_packed_pure_range(lay, epi_off, c_pid, lines, sym, pcs.bar_sync_pc as int + 1, pcs.split_bra_pc as int);
    lemma_no_packed_pure_range(lay, epi_off, c_pid, lines, sym, pcs.cons_inc_pc as int + 1, pcs.cons_hdr_pc as int);
    lemma_no_packed_pure_range(lay, epi_off, c_pid, lines, sym, pcs.cons_hdr_pc as int + 1, pcs.cons_cond_bra_pc as int);
}

/// Extract control-flow metadata at consumer `Label`/`Branch`/`BranchIf` PCs (zero `wg_cta_inv`).
proof fn lemma_cons_ctrl_pc_info(ctx: WgCtx, plan: WgPlan, pc: int)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        ({
            let pcs = plan.pcs;
            pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc
                || pc == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc
                || pc == pcs.cons_wait_bra_pc || pc == pcs.cons_back_bra_pc
                || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc
        }),
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            let sym = plan.sym_at@;
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc
                < pcs.cons_wait_pc < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
                < pcs.cons_commit_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
                < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc < pcs.done_label_pc
                < pcs.ret_pc < lines.len()
            &&& pcs.cons_label_pc + 1 == pcs.cons_inc_pc
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc
            &&& pcs.done_label_pc + 1 == pcs.ret_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int| 0 <= ks < lay.k_steps as int
                ==> pcs.cons_wgmma_fence_pc < (#[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& (pc < pcs.done_label_pc as int ==> wg_sym_file_wf(lay, wg_plan_epi_off(plan), sym[pc]))
            &&& (pc == pcs.split_bra_pc as int ==> match lines[pc] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pc].p.len() && sym[pc].p[pred.id as int] == WgSymPred::IsProd
                        && spec_find_label(lines, target_label) == Some(pcs.cons_label_pc as nat)
                        && sym[pcs.cons_label_pc as int] == sym[pc]
                        && !branch_controls_scope(lines, pc, CollectiveScope::Block),
                _ => false,
            })
            &&& (pc == pcs.cons_label_pc as int ==> lines[pc] is Label && sym[pcs.cons_inc_pc as int] == sym[pc] && pcs.cons_label_pc + 1 == pcs.cons_inc_pc)
            &&& (pc == pcs.cons_hdr_pc as int ==> lines[pc] is Label && sym[pc + 1] == sym[pc])
            &&& (pc == pcs.cons_cond_bra_pc as int ==> match lines[pc] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    (pred.id as int) < sym[pc].p.len() && sym[pc].p[pred.id as int] == WgSymPred::KCond
                        && spec_find_label(lines, target_label) == Some(pcs.cons_exit_label_pc as nat)
                        && sym[pc + 1] == sym[pc] && wg_sym_subsumes(sym[pc], sym[pcs.cons_exit_label_pc as int])
                        && !branch_controls_scope(lines, pc, CollectiveScope::Block),
                _ => false,
            })
            &&& (pc == pcs.cons_wait_label_pc as int ==> lines[pc] is Label && sym[pcs.cons_wait_pc as int] == sym[pc] && pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc)
            &&& (pc == pcs.cons_wait_bra_pc as int ==> match lines[pc] {
                FlatPtxLine::BranchIf { pred, negated: true, target_label } =>
                    pred == wg_wait_pred(lines, pcs.cons_wait_pc)
                        && (pred.id as int) < sym[pc].p.len()
                        && spec_find_label(lines, target_label) == Some(pcs.cons_wait_label_pc as nat)
                        && wg_sym_subsumes(sym[pc], sym[pcs.cons_wait_label_pc as int])
                        && sym[pc + 1] == sym[pc]
                        && !branch_controls_scope(lines, pc, CollectiveScope::Block)
                        && !branch_controls_scope(lines, pc, CollectiveScope::Warp)
                        && !branch_controls_scope(lines, pc, CollectiveScope::Warpgroup),
                _ => false,
            })
            &&& (pc == pcs.cons_back_bra_pc as int ==> match lines[pc] {
                FlatPtxLine::Branch { target_label } =>
                    spec_find_label(lines, target_label) == Some(pcs.cons_hdr_pc as nat)
                        && wg_loop_backedge_ok(sym[pc], sym[pcs.cons_hdr_pc as int]),
                _ => false,
            })
            &&& (pc == pcs.cons_exit_label_pc as int ==> lines[pc] is Label && sym[pc + 1] == sym[pc]
                && (forall|rid: int| 0 <= rid < sym[pc].r.len() ==> !(#[trigger] sym[pc].r[rid] is PackedBf16)))
            &&& (pc == pcs.done_label_pc as int ==> lines[pc] is Label && pcs.done_label_pc + 1 == pcs.ret_pc)
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
    if pc == plan.pcs.cons_exit_label_pc as int {
        lemma_no_packed_before_exit(ctx, plan);
    }
}

/// Extract epilogue PC ordering bounds for `cons_exit_label_pc`/`done_label_pc` (zero `wg_epi_inv`).
proof fn lemma_cons_ctrl_epi_pcs(ctx: WgCtx, plan: WgPlan)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        plan.pcs.cons_exit_label_pc < plan.pcs.done_label_pc,
        plan.pcs.done_label_pc + 1 == plan.pcs.ret_pc,
        (plan.pcs.cons_exit_label_pc as int) + 1 < plan.sym_at@.len(),
        plan.layout.cons_wgs >= 1,
        match plan.epilogue {
            WgEpiloguePlan::GlobalStore { stores } =>
                forall|k: int| 0 <= k < stores@.len() ==> plan.pcs.cons_exit_label_pc + 1 <= (#[trigger] stores@[k]).pc < plan.pcs.done_label_pc,
            WgEpiloguePlan::TmaStoreS2g {
                stmatrix_sites, fence_pc, arr_pc, wait_pc, wait_bra_pc, s2g_pc, commit_pc, bulk_wait_pc, ..
            } => {
                &&& (forall|ch: int| 0 <= ch < stmatrix_sites@.len()
                    ==> plan.pcs.cons_exit_label_pc + 1 <= (#[trigger] stmatrix_sites@[ch]).pc < fence_pc)
                &&& plan.pcs.cons_exit_label_pc + 1 <= fence_pc < arr_pc < wait_pc < wait_bra_pc
                    < s2g_pc < commit_pc < bulk_wait_pc < plan.pcs.done_label_pc
            },
        },
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
}

/// Isolated `wg_cons_inv` preservation for consumer loop control-flow steps.
proof fn lemma_cons_ctrl_cons_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    t: int,
)
    requires
        wg_cons_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2 && plan.layout.cons_wgs >= 1,
        g.bar_done && g2.bar_done && g2.wgmma_k == g.wgmma_k && g2.wgmma_committed == g.wgmma_committed
            && g2.acc_words == g.acc_words && g2.wg_reg_done == g.wg_reg_done && g2.slots == g.slots,
        128 <= t < ctx.n_threads() && ctx.n_threads() == 128 + plan.layout.cons_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.warp_branch_history.len() == ctx.n_threads() && pre.wg_branch_history.len() == ctx.n_threads(),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            let ct = t - 128;
            let pc = pre.threads[t].pc as int;
            let k = g.cons_iter[ct];
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc
                < pcs.cons_wait_pc < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
                < pcs.cons_commit_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
                < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc < pcs.done_label_pc
                < pcs.ret_pc < lines.len()
            &&& pcs.cons_label_pc + 1 == pcs.cons_inc_pc
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc
            &&& pcs.done_label_pc + 1 == pcs.ret_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int| 0 <= ks < lay.k_steps as int
                ==> pcs.cons_wgmma_fence_pc < (#[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& (pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc
                || pc == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc
                || pc == pcs.cons_wait_bra_pc || pc == pcs.cons_back_bra_pc
                || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc)
            &&& (pc == pcs.split_bra_pc as int ==> post.threads[t].pc == pcs.cons_label_pc as nat
                && post.warp_branch_history == (if branch_controls_scope(lines, pc, CollectiveScope::Warp) {
                    pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc as nat, true)))
                } else { pre.warp_branch_history })
                && post.wg_branch_history == (if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) {
                    pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc as nat, true)))
                } else { pre.wg_branch_history }))
            &&& (pc == pcs.cons_cond_bra_pc as int ==> {
                let taken = k == lay.trips();
                &&& post.threads[t].pc == (if taken { pcs.cons_exit_label_pc as nat } else { (pc + 1) as nat })
                &&& post.warp_branch_history == (if branch_controls_scope(lines, pc, CollectiveScope::Warp) {
                    pre.warp_branch_history.update(t, pre.warp_branch_history[t].push((pc as nat, taken)))
                } else { pre.warp_branch_history })
                &&& post.wg_branch_history == (if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) {
                    pre.wg_branch_history.update(t, pre.wg_branch_history[t].push((pc as nat, taken)))
                } else { pre.wg_branch_history })
            })
            &&& (pc == pcs.cons_wait_bra_pc as int ==> {
                let wp = wg_wait_pred(lines, pcs.cons_wait_pc);
                &&& (wp.id as int) < pre.threads[t].p.len() && pre.threads[t].p[wp.id as int] is Some
                &&& post.threads[t].pc == (if pre.threads[t].p[wp.id as int] == Some(true) { (pc + 1) as nat } else { pcs.cons_wait_label_pc as nat })
                &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            })
            &&& (pc == pcs.cons_back_bra_pc as int ==> post.threads[t].pc == pcs.cons_hdr_pc as nat
                && g2.cons_iter == g.cons_iter.update(ct, k + 1)
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history)
            &&& (pc != pcs.cons_back_bra_pc as int ==> g2.cons_iter == g.cons_iter)
            &&& ((pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc == pcs.cons_wait_label_pc
                || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc) ==>
                post.threads[t].pc == (pc + 1) as nat
                && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history)
            &&& (post.threads[t].pc < pcs.done_label_pc ==> plan.sym_at@[post.threads[t].pc as int].matches_thread(wg_eval_env(ctx, plan, t, g2.cons_iter[ct]), post.threads[t]))
            &&& post.threads[t].f == pre.threads[t].f && post.threads[t].p == pre.threads[t].p
            &&& (forall|ct2: int| 0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.threads[128 + ct2] == pre.threads[128 + ct2])
            &&& post.consumer_cursor == pre.consumer_cursor && post.barriers == pre.barriers && post.tma_acquired == pre.tma_acquired
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.next_wgmma_group == pre.next_wgmma_group
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let ct = t - 128;
    let pc = pre.threads[t].pc as int;
    let k = g.cons_iter[ct];
    assert(g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct2: int| 0 <= ct2 < lay.cons_threads() ==> (#[trigger] g.acc_words[ct2]).len() == lay.num_acc())
        && (forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs())) by {
        reveal(wg_cons_inv);
    }
    assert forall|cwg2: int| #![trigger g2.wgmma_k[cwg2]] 0 <= cwg2 < lay.cons_wgs as int implies
        wg_cons_wg_ok(ctx, plan, post, g2, cwg2) by {
        assert forall|lt: int| 0 <= lt < 128 implies {
            let pth = pre.threads[128 * (1 + cwg2) + lt];
            let qth = #[trigger] post.threads[128 * (1 + cwg2) + lt];
            &&& ((pcs.cons_wgmma_fence_pc < qth.pc && qth.pc <= pcs.cons_wgmma_wait_pc)
                <==> (pcs.cons_wgmma_fence_pc < pth.pc && pth.pc <= pcs.cons_wgmma_wait_pc))
            &&& (pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc
                && pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc
                ==> qth == pth && g2.cons_iter[128 * cwg2 + lt] == g.cons_iter[128 * cwg2 + lt])
        } by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2 < pre.threads.len());
            if ct2 == ct {
                assert(128 + ct == t);
                if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc
                    && pre.threads[128 * (1 + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
                    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
                    if g.wgmma_k[cwg2] > 0 {
                        assert(pcs.cons_wgmma_fence_pc < pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int - 1]);
                    }
                    if g.wgmma_k[cwg2] < lay.k_steps as nat {
                        assert(pcs.cons_wgmma_pcs@[g.wgmma_k[cwg2] as int] < pcs.cons_commit_pc);
                    }
                    assert(pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2) + lt].pc <= pcs.cons_wgmma_wait_pc);
                }
            }
        }
        assert forall|lt: int| 0 <= lt < 128 implies
            (#[trigger] wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg2 + lt)) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg2 + lt) by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2 < pre.threads.len());
            if ct2 != ct { assert(post.threads[128 + ct2] == pre.threads[128 + ct2]); }
        }
        lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg2);
    }
    assert(post.threads[t].pc != pcs.cons_wait_bra_pc as nat);
    assert forall|ct2: int| #![trigger post.threads[128 + ct2]] 0 <= ct2 < lay.cons_threads() implies
        wg_cons_thread_ok(ctx, plan, post, g2, ct2) by {
        reveal(wg_cons_inv);
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 == ct {
            assert(128 + ct == t && pre.threads[128 + ct] == pre.threads[t]);
            if pc == pcs.split_bra_pc as int {
                reveal(expected_branch_hist);
                assert(expected_branch_hist(pcs.cons_cond_bra_pc, 0, false, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warp)) =~= Seq::empty());
                assert(expected_branch_hist(pcs.cons_cond_bra_pc, 0, false, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warpgroup)) =~= Seq::empty());
                if branch_controls_scope(lines, pc, CollectiveScope::Warp) {
                    assert(Seq::<(nat, bool)>::empty().push((pc as nat, true)) =~= seq![(pc as nat, true)]);
                    assert(seq![(pc as nat, true)] + Seq::<(nat, bool)>::empty() =~= seq![(pc as nat, true)]);
                } else { assert(Seq::<(nat, bool)>::empty() + Seq::<(nat, bool)>::empty() =~= Seq::empty()); }
                if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) {
                    assert(Seq::<(nat, bool)>::empty().push((pc as nat, true)) =~= seq![(pc as nat, true)]);
                    assert(seq![(pc as nat, true)] + Seq::<(nat, bool)>::empty() =~= seq![(pc as nat, true)]);
                } else { assert(Seq::<(nat, bool)>::empty() + Seq::<(nat, bool)>::empty() =~= Seq::empty()); }
            }
            if pc == pcs.cons_cond_bra_pc as int {
                reveal(expected_branch_hist);
                let pw = if branch_controls_scope(lines, pcs.split_bra_pc as int, CollectiveScope::Warp) { seq![(pcs.split_bra_pc as nat, true)] } else { Seq::empty() };
                let pwg = if branch_controls_scope(lines, pcs.split_bra_pc as int, CollectiveScope::Warpgroup) { seq![(pcs.split_bra_pc as nat, true)] } else { Seq::empty() };
                let taken = k == lay.trips();
                let bw = expected_branch_hist(pcs.cons_cond_bra_pc, k, false, false, branch_controls_scope(lines, pc, CollectiveScope::Warp));
                let nw = expected_branch_hist(pcs.cons_cond_bra_pc, k, !taken, taken, branch_controls_scope(lines, pc, CollectiveScope::Warp));
                if branch_controls_scope(lines, pc, CollectiveScope::Warp) { assert((pw + bw).push((pc as nat, taken)) =~= pw + nw); }
                let bwg = expected_branch_hist(pcs.cons_cond_bra_pc, k, false, false, branch_controls_scope(lines, pc, CollectiveScope::Warpgroup));
                let nwg = expected_branch_hist(pcs.cons_cond_bra_pc, k, !taken, taken, branch_controls_scope(lines, pc, CollectiveScope::Warpgroup));
                if branch_controls_scope(lines, pc, CollectiveScope::Warpgroup) { assert((pwg + bwg).push((pc as nat, taken)) =~= pwg + nwg); }
            }
            if pc == pcs.cons_back_bra_pc as int {
                reveal(expected_branch_hist);
                assert(expected_branch_hist(pcs.cons_cond_bra_pc, k, true, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warp))
                    =~= expected_branch_hist(pcs.cons_cond_bra_pc, k + 1, false, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warp)));
                assert(expected_branch_hist(pcs.cons_cond_bra_pc, k, true, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warpgroup))
                    =~= expected_branch_hist(pcs.cons_cond_bra_pc, k + 1, false, false, branch_controls_scope(lines, pcs.cons_cond_bra_pc as int, CollectiveScope::Warpgroup)));
                assert forall|si: nat| si < lay.stages as nat implies {
                    let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    wg_cursor_val(post.consumer_cursor[t], fm) == slot_laps_done(k + 1, lay.stages as nat, si)
                } by { lemma_slot_laps_step(k, lay.stages as nat, si); }
            }
            assert(wg_cons_steps(plan, post, g2, ct) == wg_cons_steps(plan, pre, g, ct));
            assert forall|a: int| 0 <= a < lay.num_acc() && post.threads[t].pc >= pcs.cons_hdr_pc implies {
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv_post = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                let iv_pre = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                ideal_reg(post.threads[t], iv_post, reg) == ideal_reg(pre.threads[t], iv_pre, reg)
            } by {}
        } else {
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g2);
}

/// Consumer control-flow steps (`Label` at `cons_label`/`cons_hdr`/`cons_wait_label`/
/// `cons_exit_label`/`done_label`; `BranchIf` at `split_bra`/`cons_cond_bra`/`cons_wait_bra`;
/// `Branch` at `cons_back_bra`) preserve `wg_cta_inv`.
pub proof fn lemma_cons_loop_ctrl_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        ({
            let pcs = plan.pcs;
            let pc = pre.threads[t].pc;
            &&& (pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc
                || pc == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc
                || pc == pcs.cons_wait_bra_pc || pc == pcs.cons_back_bra_pc
                || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc)
            &&& cta_step_single_thread(&ctx.s, &ctx.l, &ctx.inp, ctx.place(), ctx.lines(), ctx.members, pre, post, t)
        }),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let pcs = plan.pcs;
    let lines = ctx.lines();
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let pc = pre.threads[t].pc as int;
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_ctrl_pc_info(ctx, plan, pc);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g)
        && wg_slots_inv(ctx, plan, pre, g) && wg_prod_inv(ctx, plan, pre, g)
        && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by {
        reveal(wg_cta_inv);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)) by {
        reveal(wg_prologue_inv);
    }
    assert(k <= lay.trips() && g.cons_iter.len() == lay.cons_threads()
        && (pc < pcs.done_label_pc as int ==> plan.sym_at@[pc].matches_thread(wg_eval_env(ctx, plan, t, k), pre.threads[t]))) by {
        reveal(wg_cons_inv);
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t);
        assert(pre.threads[128 + ct].pc == pc as nat);
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_c_param_in_dom(ctx, plan, t);
    let env = wg_eval_env(ctx, plan, t, k);
    let sc = WgSymStepCtx {
        s: ctx.s, l: ctx.l, inp: ctx.inp, place: ctx.place(),
        lines, contexts: ctx.members, env, c_param_id: wg_plan_c_param_id(plan), t,
    };
    let sym_here = if pc == pcs.done_label_pc as int {
        WgSymFile {
            r: Seq::new(pre.threads[t].r.len(), |_: int| WgSymU32::Unknown),
            rd: Seq::new(pre.threads[t].rd.len(), |_: int| WgSymU64::Unknown),
            p: Seq::new(pre.threads[t].p.len(), |_: int| WgSymPred::Unknown),
        }
    } else {
        plan.sym_at@[pc]
    };
    if pc == pcs.done_label_pc as int || pc == pcs.split_bra_pc as int || pc == pcs.cons_cond_bra_pc as int {
        reveal(WgSymFile::matches_thread);
        if pc == pcs.split_bra_pc as int || pc == pcs.cons_cond_bra_pc as int {
            match lines[pc] {
                FlatPtxLine::BranchIf { pred, .. } => {
                    assert(sym_here.p[pred.id as int].eval(env) is Some);
                    assert(pre.threads[t].p[pred.id as int] is Some);
                },
                _ => {},
            }
        }
    }
    if pc == pcs.cons_wait_bra_pc as int {
        assert(match lines[pc] {
            FlatPtxLine::BranchIf { pred, .. } =>
                (pred.id as int) < pre.threads[t].p.len() && pre.threads[t].p[pred.id as int] is Some,
            _ => false,
        }) by {
            reveal(WgSymFile::matches_thread);
            reveal(cta_step_single_thread);
        }
    }
    let canon = lemma_wg_ctrl_step_model(sc, pre, sym_here);
    assert(post == canon);
    assert(post.block_branch_history == pre.block_branch_history);
    let g2 = if pc == pcs.cons_back_bra_pc as int {
        WgGhost { cons_iter: g.cons_iter.update(ct, k + 1), ..g }
    } else {
        g
    };
    assert(g.wg_reg_done.len() > 0 && g.slots.len() == lay.stages as nat) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    assert forall|ct2: int| 0 <= ct2 < lay.cons_threads() implies
        #[trigger] wg_cons_done_k(pcs, g2, post, ct2) == wg_cons_done_k(pcs, g, pre, ct2) by {
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 != ct {
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
        } else {
            assert(128 + ct == t);
            if pc == pcs.cons_back_bra_pc as int {
                assert(pre.threads[t].pc == pcs.cons_back_bra_pc as nat && post.threads[t].pc == pcs.cons_hdr_pc as nat);
            } else {
                assert(post.threads[t].pc <= pcs.cons_arr_empty_pc as nat || post.threads[t].pc > pcs.cons_back_bra_pc as nat);
            }
        }
    }
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    if pc == pcs.cons_exit_label_pc as int || pc == pcs.done_label_pc as int {
        lemma_cons_ctrl_epi_pcs(ctx, plan);
        assert(post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)) by {
            assert(post.threads[t].scalar_ordinal == pre.threads[t].scalar_ordinal) by {
                reveal(cta_step_single_thread);
            }
        }
        lemma_cons_ctrl_epi_boundary(ctx, plan, pre, post, g, g2, t);
    } else {
        lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    }
    if pc == pcs.cons_cond_bra_pc as int && k == lay.trips() {
        lemma_matches_subsumes(plan.sym_at@[pc], plan.sym_at@[pcs.cons_exit_label_pc as int], env, post.threads[t]);
    } else if pc == pcs.cons_wait_bra_pc as int && post.threads[t].pc == pcs.cons_wait_label_pc as nat {
        lemma_matches_subsumes(plan.sym_at@[pc], plan.sym_at@[pcs.cons_wait_label_pc as int], env, post.threads[t]);
    } else if pc == pcs.cons_back_bra_pc as int {
        let env2 = wg_eval_env(ctx, plan, t, k + 1);
        lemma_wg_loop_backedge_matches(plan.sym_at@[pc], plan.sym_at@[pcs.cons_hdr_pc as int], env, env2, post.threads[t]);
    }
    lemma_cons_ctrl_cons_inv(ctx, plan, pre, post, g, g2, t);
    assert(wg_cta_inv(ctx, plan, post, g2)) by { reveal(wg_cta_inv); }
    g2
}

} // verus!
