//! Consumer warpgroup collective step preservation for `SetMaxNReg(inc)`, `WgmmaFence`,
//! and `WgmmaCommitGroup` (`<= 6` args/fn, zero `WgPlan` bloat in model calls).
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_epi::*;
use super::cons_frame_inv::*;
use super::cons_frame_slots::*;
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::wgmma_queue::*;
use super::wgmma_reg_model::*;
use super::wgmma_sync_model::*;
use crate::concurrency::reg_budget::*;
use crate::tiled::pipeline::cta_inv::expected_branch_hist;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Shared PC ordering and register-split bounds extracted once from `wg_plan_valid`.
pub proof fn lemma_cons_wg_pc_order(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures ({
        let lay = plan.layout;
        let pcs = plan.pcs;
        &&& ctx.n_threads() == lay.num_threads as nat
        &&& 1 <= lay.cons_wgs <= 16 && lay.num_threads == (1 + lay.cons_wgs) * 128
        &&& lay.tile_m == 64 * lay.cons_wgs && (lay.tile_n == 32 || lay.tile_n == 64)
        &&& 1 <= lay.k_steps <= 4 && lay.tile_k == 16 * lay.k_steps && 2 <= lay.stages < 4096
        &&& lay.trips() >= 1 && plan.sym_at@.len() == ctx.lines().len()
        &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
            < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc
            < pcs.cons_wait_pc < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
            < pcs.cons_commit_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
            < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc < pcs.done_label_pc
            < pcs.ret_pc < ctx.lines().len()
        &&& pcs.cons_commit_pc + 1 == pcs.cons_wgmma_wait_pc
        &&& pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc
        &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
        &&& (forall|ks: int| 0 <= ks < lay.k_steps as int
            ==> pcs.cons_wgmma_fence_pc < (#[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
        &&& lay.prod_regs < lay.base_regs < lay.cons_regs
        &&& ctx.l.target_arch.spec_supports_setmaxnreg() && ctx.l.target_arch.spec_supports_wgmma()
        &&& ctx.l.maxnreg == Some(lay.base_regs)
        &&& 24 <= lay.prod_regs <= 256 && lay.prod_regs % 8 == 0
        &&& 24 <= lay.base_regs <= 256 && lay.base_regs % 8 == 0
        &&& 24 <= lay.cons_regs <= 256 && lay.cons_regs % 8 == 0
        &&& pcs.cons_acc_regs@.len() == (lay.tile_n as int) / 2
    }),
{
    lemma_wg_layout_dims(ctx, plan);
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
}

/// Inductive CTA register-sum upper bound once WG `0` has executed `SetMaxNReg(dec)`.
pub proof fn lemma_wg_reg_sum_bound(cap: Map<nat, nat>, k: nat, base: nat, prod_regs: nat, cons_regs: nat)
    requires
        1 <= k, prod_regs <= base <= cons_regs, cap.get(0nat) == Some(prod_regs),
        forall|wg: nat| 1 <= wg < k ==> #[trigger] spec_wg_regs(cap, wg, base) <= cons_regs,
    ensures
        spec_cta_wg_reg_sum(cap, k, base) <= 128 * prod_regs + 128 * ((k - 1) as nat) * cons_regs,
    decreases k,
{
    reveal_with_fuel(spec_cta_wg_reg_sum, 2);
    reveal(spec_wg_regs);
    if k == 1 {
        assert(spec_cta_wg_reg_sum(cap, 0nat, base) == 0nat && spec_wg_regs(cap, 0nat, base) == prod_regs);
    } else {
        let k1 = (k - 1) as nat;
        lemma_wg_reg_sum_bound(cap, k1, base, prod_regs, cons_regs);
        assert(128 * cons_regs + (128 * prod_regs + 128 * ((k1 - 1) as nat) * cons_regs)
            == 128 * prod_regs + 128 * k1 * cons_regs) by (nonlinear_arith) requires k1 >= 1;
    }
}

/// Build `WgWgmmaDesc` for non-issue warpgroup collective instructions.
pub open spec fn wg_sync_desc(ctx: WgCtx, wg: int, spc: nat) -> WgWgmmaDesc {
    WgWgmmaDesc {
        l: ctx.l, svc: ctx.svc, c: ctx.c, place: ctx.place(), lines: ctx.lines(),
        g: wg, spc, d_regs: Seq::empty(), desc_a: Reg64 { id: 0 }, desc_b: Reg64 { id: 0 }, n_dim: 0,
    }
}

/// Shared `cta_threads_well_formed` preservation when only `pc` changes on threads.
pub proof fn lemma_wg_pc_advance_wf(pre: CtaState, post: CtaState, n: nat)
    requires
        cta_state_shapes(pre, n) && cta_threads_well_formed(pre) && cta_state_shapes(post, n),
        pending_wgmmas_words_bounded(post.pending_wgmmas),
        forall|t: int| 0 <= t < n ==> post.threads[t] == pre.threads[t]
            || post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1),
    ensures
        cta_threads_well_formed(post),
{
    assert forall|t: int| 0 <= t < n implies #[trigger] spec_state_well_formed(post.threads[t]) by {
        assert(spec_state_well_formed(pre.threads[t]));
        assert(post.threads[t].r == pre.threads[t].r && post.threads[t].rd == pre.threads[t].rd
            && post.threads[t].f == pre.threads[t].f && post.threads[t].h == pre.threads[t].h
            && post.threads[t].p == pre.threads[t].p && post.threads[t].mem == pre.threads[t].mem);
    }
}

/// Helper: any register at index `i` of `regs` is contained in `regf32_seq_set(regs)`.
pub proof fn lemma_regf32_seq_set_contains(regs: Seq<RegF32>, i: int)
    requires 0 <= i < regs.len(),
    ensures regf32_seq_set(regs).contains(regs[i].id),
    decreases regs.len(),
{
    if i < regs.len() - 1 {
        lemma_regf32_seq_set_contains(regs.drop_last(), i);
    }
}

/// Helper: membership in `regf32_seq_set(regs)` gives an index `i` with `regs[i].id == id`.
pub proof fn lemma_regf32_seq_set_index(regs: Seq<RegF32>, id: u32)
    requires regf32_seq_set(regs).contains(id),
    ensures exists|i: int| 0 <= i < regs.len() && (#[trigger] regs[i]).id == id,
    decreases regs.len(),
{
    if regs.len() > 0 {
        if regs.last().id == id {
            assert(regs[regs.len() - 1].id == id);
        } else {
            lemma_regf32_seq_set_index(regs.drop_last(), id);
            let i = choose|i: int| 0 <= i < regs.drop_last().len() && (#[trigger] regs.drop_last()[i]).id == id;
            assert(regs[i].id == id);
        }
    }
}

/// Helper: any element of `s` satisfying `pred` appears at some index of `s.filter(pred)`.
pub proof fn lemma_filter_elem_in_seq<T>(s: Seq<T>, pred: spec_fn(T) -> bool, idx: int)
    requires 0 <= idx < s.len(), pred(s[idx]),
    ensures exists|k: int| 0 <= k < s.filter(pred).len() && (#[trigger] s.filter(pred)[k]) == s[idx],
    decreases s.len(),
{
    reveal(Seq::filter);
    if idx == s.len() - 1 {
        assert(s.last() == s[idx] && s.filter(pred)[s.filter(pred).len() - 1] == s[idx]);
    } else {
        lemma_filter_elem_in_seq(s.drop_last(), pred, idx);
        let k = choose|k: int| 0 <= k < s.drop_last().filter(pred).len() && (#[trigger] s.drop_last().filter(pred)[k]) == s.drop_last()[idx];
        assert(s.filter(pred)[k] == s[idx]);
    }
}

/// `SetMaxNReg(inc)` existence once WG 0 has released registers (`g.wg_reg_done[0] == true`),
/// and blocking wait-safety (`spec_setmaxnreg_inc_wait_safe`) for any `wg_cta_inv` state.
pub proof fn lemma_cons_setmaxnreg_inc_ready(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg + lt]).pc == plan.pcs.cons_inc_pc,
    ensures
        spec_setmaxnreg_inc_wait_safe(&ctx.l, ctx.lines(), pre, ctx.n_threads(), wg, plan.pcs.cons_inc_pc as nat),
        g.wg_reg_done[0] ==> exists|post: CtaState| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, plan.pcs.cons_inc_pc as nat),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let d = wg_sync_desc(ctx, wg, pcs.cons_inc_pc as nat);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && pre.threads.len() % 128 == 0 && !pre.wg_reg_cap.dom().contains(wg as nat)
        && g.wg_reg_done.len() == lay.n_wgs()
        && (forall|t: int| 128 * wg <= t < 128 * wg + 128 ==> (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[128 * wg])) by {
        reveal(wg_prologue_inv); reveal(wg_reg_inv); reveal(wg_cons_inv);
        assert(128 + 128 * (wg - 1) == 128 * wg && pre.threads[128 * wg + 0] == pre.threads[128 * wg]);
        let _ = pre.threads[128 + 128 * (wg - 1)];
        assert forall|t: int| 128 * wg <= t < 128 * wg + 128 implies (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[128 * wg] by {
            let lt = t - 128 * wg;
            assert(pre.threads[128 * wg + lt] == pre.threads[t] && pre.threads[128 * wg + 0] == pre.threads[128 * wg]);
            assert(128 + (128 * (wg - 1) + lt) == t && 128 + (128 * (wg - 1)) == 128 * wg);
            assert(pre.threads[128 + (128 * (wg - 1) + lt)].pc == pcs.cons_inc_pc);
            assert(pre.threads[128 + (128 * (wg - 1))].pc == pcs.cons_inc_pc);
            assert(g.cons_iter[128 * (wg - 1) + lt] == 0 && g.cons_iter[128 * (wg - 1)] == 0);
            reveal(expected_branch_hist);
        }
    }
    assert(ctx.lines()[pcs.cons_inc_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true } })) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    lemma_wg_model_setmaxnreg_inc(d, pre, lay.cons_regs);
    if g.wg_reg_done[0] {
        let next_cap = pre.wg_reg_cap.insert(wg as nat, lay.cons_regs as nat);
        assert(next_cap.get(0nat) == Some(lay.prod_regs as nat)
            && (forall|w2: nat| 1 <= w2 < lay.n_wgs() ==> #[trigger] spec_wg_regs(next_cap, w2, lay.base_regs as nat) <= lay.cons_regs as nat)) by {
            reveal(wg_reg_inv); reveal(spec_wg_regs);
        }
        lemma_wg_reg_sum_bound(next_cap, lay.n_wgs(), lay.base_regs as nat, lay.prod_regs as nat, lay.cons_regs as nat);
        assert((ctx.n_threads() / 128) as nat == lay.n_wgs());
        assert(128 * (lay.prod_regs as nat) + 128 * (lay.cons_wgs as nat) * (lay.cons_regs as nat) <= lay.n_wgs() * 128 * (lay.base_regs as nat)
            && lay.n_wgs() * 128 * (lay.base_regs as nat) <= spec_cta_reg_budget(ctx.l.target_arch)) by {
            reveal(wg_plan_valid); reveal(wg_layout_valid);
            assert(128 * (lay.prod_regs as int) + 128 * (lay.cons_wgs as int) * (lay.cons_regs as int)
                <= (1 + (lay.cons_wgs as int)) * 128 * (lay.base_regs as int)) by (nonlinear_arith)
                requires (lay.cons_wgs as int) * ((lay.cons_regs - lay.base_regs) as int) <= ((lay.base_regs - lay.prod_regs) as int),
                    lay.prod_regs < lay.base_regs && lay.base_regs < lay.cons_regs;
            assert(lay.n_wgs() * 128 * (lay.base_regs as nat) == (spec_split_initial_cta_regs(lay.reg_split(&ctx.l)) as nat)) by (nonlinear_arith)
                requires lay.n_wgs() == (1 + lay.cons_wgs) as nat;
        }
    }
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `SetMaxNReg { regs: cons_regs, is_inc: true }`.
#[verifier::rlimit(40)]
pub proof fn lemma_cons_setmaxnreg_inc_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost, wg: int) -> (g2: WgGhost)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, plan.pcs.cons_inc_pc as nat),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2 == (WgGhost { wg_reg_done: g.wg_reg_done.update(wg, true), ..g }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let d = wg_sync_desc(ctx, wg, pcs.cons_inc_pc as nat);
    let leader = 128 * wg;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g)
        && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && pre.threads.len() % 128 == 0 && !pre.wg_reg_cap.dom().contains(wg as nat)
        && g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == lay.stages as nat
        && g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
        && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv); reveal(wg_reg_inv); reveal(wg_slots_inv); reveal(wg_cons_inv); reveal(cta_step_warpgroup);
        assert(128 + 128 * (wg - 1) == leader && pre.threads.subrange(leader, leader + 128)[0] == pre.threads[leader]);
        let _ = pre.threads[128 + 128 * (wg - 1)];
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc == pcs.cons_inc_pc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            let lt = t - leader;
            assert(pre.threads.subrange(leader, leader + 128)[lt] == pre.threads[t]);
            assert(128 + (128 * (wg - 1) + lt) == t && 128 + (128 * (wg - 1)) == leader);
            assert(pre.threads[128 + (128 * (wg - 1) + lt)].pc == pcs.cons_inc_pc);
            assert(pre.threads[128 + (128 * (wg - 1))].pc == pcs.cons_inc_pc);
            assert(g.cons_iter[128 * (wg - 1) + lt] == 0 && g.cons_iter[128 * (wg - 1)] == 0);
            reveal(expected_branch_hist);
        }
    }
    assert(ctx.lines()[pcs.cons_inc_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::SetMaxNReg { regs: lay.cons_regs, is_inc: true } })
        && plan.sym_at@[pcs.cons_inc_pc as int + 1] == plan.sym_at@[pcs.cons_inc_pc as int]) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    lemma_wg_model_setmaxnreg_inc(d, pre, lay.cons_regs);
    assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc));
    let g2 = WgGhost { wg_reg_done: g.wg_reg_done.update(wg, true), ..g };
    assert(cta_state_shapes(post, ctx.n_threads()) && cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv); reveal(cta_step_warpgroup); reveal(spec_wg_regs); reveal(spec_wgmma_reg_cap_ok);
        assert((ctx.n_threads() / 128) as nat == lay.n_wgs() && lay.cons_regs as int >= (lay.tile_n as int) / 2);
        assert forall|w2: nat| 1 <= w2 < lay.n_wgs() && g2.wg_reg_done[w2 as int] implies
            (#[trigger] post.wg_reg_cap[w2]) == lay.cons_regs as nat
                && spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), post.wg_reg_cap, w2, lay.tile_n as int) by {
            if w2 != wg as nat { assert(post.wg_reg_cap[w2] == pre.wg_reg_cap[w2]); }
        }
    }
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
            reveal(wg_cons_inv);
            let _ = pre.threads[128 + ct];
            assert((1 + ct / 128 == wg) <==> (leader <= 128 + ct < leader + 128));
            if leader <= 128 + ct < leader + 128 {
                reveal(WgSymFile::matches_thread);
                reveal_with_fuel(expected_branch_hist, 2);
                assert(g2.wg_reg_done[wg] && post.threads[128 + ct].pc == pcs.cons_inc_pc + 1);
            } else {
                assert(g2.wg_reg_done[1 + ct / 128] == g.wg_reg_done[1 + ct / 128]);
            }
        }
        assert forall|cwg: int| #![trigger g2.wgmma_k[cwg]] 0 <= cwg < lay.cons_wgs as int implies
            wg_cons_wg_ok(ctx, plan, post, g2, cwg) by { lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg); }
        assert(forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs()) by {
            reveal(wg_cons_inv);
        }
        lemma_wg_cons_inv_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

/// Isolated `wg_cons_inv` proof for `WgmmaFence` (separated from `lemma_wg_model_fence`).
proof fn lemma_cons_wgmma_fence_cons(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cons_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        cta_state_shapes(pre, ctx.n_threads()), cta_state_shapes(post, ctx.n_threads()),
        ({
            let leader = 128 * wg;
            let spc = plan.pcs.cons_wgmma_fence_pc as nat;
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.barriers == pre.barriers && post.consumer_cursor == pre.consumer_cursor
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            &&& post.wgmma_seen_fence == pre.wgmma_seen_fence.update(wg, true)
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f.update(wg, Set::empty())
            &&& (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc)
            &&& (forall|t: int| 0 <= t < ctx.n_threads() ==> post.threads[t] == (if leader <= t < leader + 128 { spec_with_pc(pre.threads[t], spc + 1) } else { pre.threads[t] }))
            &&& (forall|u: int, mb: int| 0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb] >= pre.tma_acquired[u][mb])
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_wgmma_fence_pc as nat;
    assert(pre.wgmma_seen_fence.len() == lay.n_wgs() && pre.wgmma_unfenced_f.len() == lay.n_wgs()
        && g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())) by {
        reveal(wg_cons_inv);
    }
    assert(plan.sym_at@[spc as int + 1] == plan.sym_at@[spc as int] && pcs.cons_wgmma_pcs@[0] > spc) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[0];
    }
    assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
        wg_cons_thread_ok(ctx, plan, post, g, ct) by {
        reveal(wg_cons_inv);
        let _ = pre.threads[128 + ct];
        if leader <= 128 + ct < leader + 128 {
            reveal(WgSymFile::matches_thread); reveal(expected_branch_hist);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), g.cons_iter[ct] % (lay.stages as nat));
            assert(tma_has_acquired(post.tma_acquired[128 + ct], fm, g.cons_iter[ct] / (lay.stages as nat)));
        }
    }
    assert forall|cwg: int| #![trigger g.wgmma_k[cwg]] 0 <= cwg < lay.cons_wgs as int implies
        wg_cons_wg_ok(ctx, plan, post, g, cwg) by {
        if cwg != cwg0 {
            lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g, cwg);
        } else {
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg0);
            assert(g.cons_iter.len() == lay.cons_threads()) by { reveal(wg_cons_inv); }
            assert(post.threads[128 * wg] == post.threads[leader + 0] && post.threads[leader + 0].pc == spc + 1
                && post.threads[128 * (1 + cwg0) + 0].pc == spc + 1
                && g.wgmma_k[cwg0] == 0 && !g.wgmma_committed[cwg0]
                && post.wgmma_seen_fence[wg] && post.wgmma_unfenced_f[wg] == Set::<u32>::empty()
                && post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg as nat).len() == 0);
            assert forall|lt: int| 0 <= lt < 128 implies
                #[trigger] wg_cons_wgmma_iter(pcs, g, post, 128 * cwg0 + lt) == wg_cons_wgmma_iter(pcs, g, post, 128 * cwg0)
                && g.cons_iter[128 * cwg0 + lt] == g.cons_iter[128 * cwg0]
                && pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg0) + lt].pc <= pcs.cons_wgmma_pcs@[0]
                && post.threads[128 * (1 + cwg0) + lt].pc < pcs.cons_wgmma_wait_pc by {
                assert(wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg0 + lt) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg0));
                assert(pre.threads[leader + lt].pc == spc && pre.threads[leader].pc == spc);
                assert(post.threads[leader + lt].pc == spc + 1 && 128 * (1 + cwg0) + lt == leader + lt);
            }
        }
    }
    assert(forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs()) by {
        reveal(wg_cons_inv);
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g);
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaFence`.
pub proof fn lemma_cons_wgmma_fence_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, plan.pcs.cons_wgmma_fence_pc as nat),
    ensures
        wg_cta_inv(ctx, plan, post, g),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let leader = 128 * wg;
    let spc = plan.pcs.cons_wgmma_fence_pc as nat;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g)
        && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads())
        && g.wg_reg_done.len() == plan.layout.n_wgs() && g.slots.len() == plan.layout.stages as nat
        && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv); reveal(wg_reg_inv); reveal(wg_slots_inv); reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence })) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    let p_det = lemma_wg_model_fence(wg_sync_desc(ctx, wg, spc), pre);
    assert(post == p_det);
    assert(cta_threads_well_formed(post)) by { reveal(wg_prologue_inv); lemma_wg_pc_advance_wf(pre, post, ctx.n_threads()); }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g);
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g);
    lemma_cons_wgmma_fence_cons(ctx, plan, pre, post, g, wg);
    reveal(wg_cta_inv);
}

/// Preservation of `wg_cta_inv` across Consumer WG `wg`'s `WgmmaCommitGroup`.
pub proof fn lemma_cons_wgmma_commit_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost, wg: int) -> (g2: WgGhost)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, pre, g),
        g.bar_done, 1 <= wg < plan.layout.n_wgs(),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, plan.pcs.cons_commit_pc as nat),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
        g2 == (WgGhost { wgmma_committed: g.wgmma_committed.update(wg - 1, true), ..g }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let cwg0 = wg - 1;
    let leader = 128 * wg;
    let spc = pcs.cons_commit_pc as nat;
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g)
        && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(ctx, plan, pre, g)) by { reveal(wg_cta_inv); }
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == lay.stages as nat
        && g.cons_iter.len() == lay.cons_threads() && g.wgmma_k.len() == lay.cons_wgs as nat
        && g.wgmma_committed.len() == lay.cons_wgs as nat && g.acc_words.len() == lay.cons_threads()
        && (forall|ct: int| 0 <= ct < lay.cons_threads() ==> (#[trigger] g.acc_words[ct]).len() == lay.num_acc())
        && (forall|t: int| leader <= t < leader + 128 ==> (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader])) by {
        reveal(wg_prologue_inv); reveal(wg_reg_inv); reveal(wg_slots_inv); reveal(wg_cons_inv); reveal(cta_step_warpgroup);
        assert forall|t: int| leader <= t < leader + 128 implies (#[trigger] pre.threads[t]).pc == spc
            && pre.wg_branch_history[t] == pre.wg_branch_history[leader] by {
            assert(pre.threads.subrange(leader, leader + 128)[t - leader] == pre.threads[t]);
        }
    }
    assert(ctx.lines()[spc as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup })
        && plan.sym_at@[pcs.cons_wgmma_wait_pc as int] == plan.sym_at@[spc as int]) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
    }
    let p_det = lemma_wg_model_commit(wg_sync_desc(ctx, wg, spc), pre);
    assert(post == p_det);
    let g2 = WgGhost { wgmma_committed: g.wgmma_committed.update(cwg0, true), ..g };
    assert(cta_threads_well_formed(post)) by {
        reveal(wg_prologue_inv);
        assert(pending_wgmmas_words_bounded(post.pending_wgmmas)) by {
            assert forall|i: int, lt: int, id: u32|
                #![trigger post.pending_wgmmas[i].result_words[lt][id]]
                #![trigger post.pending_wgmmas[i].result_words[lt].dom().contains(id)]
                0 <= i < post.pending_wgmmas.len() && 0 <= lt < post.pending_wgmmas[i].result_words.len()
                && post.pending_wgmmas[i].result_words[lt].dom().contains(id)
                implies 0 <= post.pending_wgmmas[i].result_words[lt][id] < 4294967296 by {
                assert(post.pending_wgmmas[i].result_words == pre.pending_wgmmas[i].result_words);
                assert(pre.pending_wgmmas[i].result_words[lt].dom().contains(id));
            }
        }
        lemma_wg_pc_advance_wf(pre, post, ctx.n_threads());
    }
    assert(forall|pi: int| 0 <= pi < post.pending_wgmmas.len() ==> 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs()) by {
        reveal(wg_cons_inv);
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies 1 <= (#[trigger] post.pending_wgmmas[pi]).warpgroup < lay.n_wgs() by {
            assert(post.pending_wgmmas[pi].warpgroup == pre.pending_wgmmas[pi].warpgroup);
        }
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_slots_untouched(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g2);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g2);
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        let gid = pre.next_wgmma_group[wg];
        assert forall|cwg: int| #![trigger g2.wgmma_k[cwg]] 0 <= cwg < lay.cons_wgs as int implies
            wg_cons_wg_ok(ctx, plan, post, g2, cwg) by {
            let wg2 = (1 + cwg) as nat;
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
            lemma_wg_pending_commit(pre.pending_wgmmas, wg, gid, wg2);
            reveal(wg_pending_of);
            assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(post.pending_wgmmas, wg2));
            assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
            if cwg != cwg0 {
                assert(post.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2) =~= pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg2));
                lemma_cons_wg_ok_frame(ctx, plan, pre, post, g, g2, cwg);
            } else {
                let s0 = pre.pending_wgmmas.filter(wg_is_wg(wg as nat));
                let s1 = post.pending_wgmmas.filter(wg_is_wg(wg as nat));
                assert(pre.next_wgmma_group.len() == lay.n_wgs() && post.next_wgmma_group[wg] == gid + 1
                    && post.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg as nat) =~= s1
                    && pre.pending_wgmmas.filter(|p: PendingWgmma| p.warpgroup == wg as nat) =~= s0
                    && post.threads[leader + 0].pc == pcs.cons_wgmma_wait_pc);
                assert forall|pi: int| 0 <= pi < s1.len() implies ({
                    let pw = #[trigger] s1[pi];
                    pw == PendingWgmma { group_id: Some(gid), ..s0[pi] }
                }) by { assert(s0[pi].group_id is None); }
            }
        }
        assert forall|ct: int| #![trigger post.threads[128 + ct]] 0 <= ct < lay.cons_threads() implies
            wg_cons_thread_ok(ctx, plan, post, g2, ct) by {
            let cwg = ct / 128;
            let wg2 = (1 + cwg) as nat;
            lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
            lemma_wg_pending_commit(pre.pending_wgmmas, wg, gid, wg2);
            reveal(wg_cons_inv); reveal(wg_pending_of);
            let _ = pre.threads[128 + ct];
            assert(post.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(post.pending_wgmmas, wg2));
            assert(pre.pending_wgmmas.filter(wg_is_wg(wg2)) =~= wg_pending_of(pre.pending_wgmmas, wg2));
            assert forall|a: int| 0 <= a < lay.num_acc() implies ({
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                match wgmma_latest_pending(post.pending_wgmmas, wg2 as int, reg.id) {
                    Some(pw) => match wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id) {
                        Some(pw0) => pw.result_words == pw0.result_words && pw.result_ideals == pw0.result_ideals,
                        None => false,
                    },
                    None => wgmma_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id) is None,
                }
            }) by {
                let reg = pcs.cons_acc_regs@[a];
                lemma_regf32_seq_set_contains(pcs.cons_acc_regs@, a);
                assert forall|pi: int| 0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup == wg2
                    implies pre.pending_wgmmas[pi].d_reg_ids.contains(reg.id) && post.pending_wgmmas[pi].d_reg_ids.contains(reg.id) by {
                    lemma_filter_elem_in_seq(pre.pending_wgmmas, wg_is_wg(wg2), pi);
                }
                lemma_wg_latest_pending(pre.pending_wgmmas, wg2 as int, reg.id);
                lemma_wg_latest_pending(post.pending_wgmmas, wg2 as int, reg.id);
            }
            if leader <= 128 + ct < leader + 128 { reveal(WgSymFile::matches_thread); reveal(expected_branch_hist); }
        }
        lemma_wg_cons_inv_intro(ctx, plan, post, g2);
    }
    reveal(wg_cta_inv);
    g2
}

} // verus!
