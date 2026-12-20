//! Warpgroup PC ordering, register accounting and thread frames.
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
pub use super::wgmma_fence::*;
use super::wgmma_queue::*;
use super::wgmma_reg_model::*;
pub use super::wgmma_registers::*;
use super::wgmma_sync_model::*;
use crate::concurrency::reg_budget::*;
use crate::tiled::pipeline::cta_inv::*;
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
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            &&& ctx.n_threads() == lay.num_threads as nat
            &&& 1 <= lay.cons_wgs <= 16 && lay.num_threads == (1 + lay.cons_wgs) * 128
            &&& lay.tile_m == 64 * lay.cons_wgs && (lay.tile_n == 32 || lay.tile_n == 64)
            &&& 1 <= lay.k_steps <= 4 && lay.tile_k == 16 * lay.k_steps && 2 <= lay.stages < 4096
            &&& lay.trips() >= 1 && plan.sym_at@.len() == ctx.lines().len()
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
                < pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc < pcs.cons_commit_pc
                < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc < pcs.cons_back_bra_pc
                < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc < ctx.lines().len()
            &&& pcs.cons_inc_pc + 1 < pcs.cons_hdr_pc
            &&& pcs.cons_commit_pc + 1 == pcs.cons_wgmma_wait_pc
            &&& pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& lay.prod_regs < lay.base_regs < lay.cons_regs
            &&& ctx.l.target_arch.spec_supports_setmaxnreg()
                && ctx.l.target_arch.spec_supports_wgmma()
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
pub proof fn lemma_wg_reg_sum_bound(
    cap: Map<nat, nat>,
    k: nat,
    base: nat,
    prod_regs: nat,
    cons_regs: nat,
)
    requires
        1 <= k,
        prod_regs <= base <= cons_regs,
        cap.get(0nat) == Some(prod_regs),
        forall|wg: nat| 1 <= wg < k ==> #[trigger] spec_wg_regs(cap, wg, base) <= cons_regs,
    ensures
        spec_cta_wg_reg_sum(cap, k, base) <= 128 * prod_regs + 128 * ((k - 1) as nat) * cons_regs,
    decreases k,
{
    reveal_with_fuel(spec_cta_wg_reg_sum, 2);
    reveal(spec_wg_regs);
    if k == 1 {
        assert(spec_cta_wg_reg_sum(cap, 0nat, base) == 0nat && spec_wg_regs(cap, 0nat, base)
            == prod_regs);
    } else {
        let k1 = (k - 1) as nat;
        lemma_wg_reg_sum_bound(cap, k1, base, prod_regs, cons_regs);
        assert(128 * cons_regs + (128 * prod_regs + 128 * ((k1 - 1) as nat) * cons_regs) == 128
            * prod_regs + 128 * k1 * cons_regs) by (nonlinear_arith)
            requires
                k1 >= 1,
        ;
    }
}

/// Build `WgWgmmaDesc` for non-issue warpgroup collective instructions.
pub open spec fn wg_sync_desc(ctx: WgCtx, wg: int, spc: nat) -> WgWgmmaDesc {
    WgWgmmaDesc {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        g: wg,
        spc,
        d_regs: Seq::empty(),
        desc_a: Reg64 { id: 0 },
        desc_b: Reg64 { id: 0 },
        n_dim: 0,
    }
}

/// Shared `cta_threads_well_formed` preservation when only `pc` changes on threads.
pub proof fn lemma_wg_pc_advance_wf(pre: CtaState, post: CtaState, n: nat)
    requires
        cta_state_shapes(pre, n) && cta_threads_well_formed(pre) && cta_state_shapes(post, n),
        pending_wgmmas_words_bounded(post.pending_wgmmas),
        forall|t: int|
            0 <= t < n ==> post.threads[t] == pre.threads[t] || post.threads[t] == spec_with_pc(
                pre.threads[t],
                pre.threads[t].pc + 1,
            ),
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
    requires
        0 <= i < regs.len(),
    ensures
        regf32_seq_set(regs).contains(regs[i].id),
    decreases regs.len(),
{
    if i < regs.len() - 1 {
        lemma_regf32_seq_set_contains(regs.drop_last(), i);
    }
}

/// Helper: membership in `regf32_seq_set(regs)` gives an index `i` with `regs[i].id == id`.
pub proof fn lemma_regf32_seq_set_index(regs: Seq<RegF32>, id: u32)
    requires
        regf32_seq_set(regs).contains(id),
    ensures
        exists|i: int| 0 <= i < regs.len() && (#[trigger] regs[i]).id == id,
    decreases regs.len(),
{
    if regs.len() > 0 {
        if regs.last().id == id {
            assert(regs[regs.len() - 1].id == id);
        } else {
            lemma_regf32_seq_set_index(regs.drop_last(), id);
            let i = choose|i: int|
                0 <= i < regs.drop_last().len() && (#[trigger] regs.drop_last()[i]).id == id;
            assert(regs[i].id == id);
        }
    }
}

/// Helper: any element of `s` satisfying `pred` appears at some index of `s.filter(pred)`.
pub proof fn lemma_filter_elem_in_seq<T>(s: Seq<T>, pred: spec_fn(T) -> bool, idx: int)
    requires
        0 <= idx < s.len(),
        pred(s[idx]),
    ensures
        exists|k: int| 0 <= k < s.filter(pred).len() && (#[trigger] s.filter(pred)[k]) == s[idx],
    decreases s.len(),
{
    reveal(Seq::filter);
    if idx == s.len() - 1 {
        assert(s.last() == s[idx] && s.filter(pred)[s.filter(pred).len() - 1] == s[idx]);
    } else {
        lemma_filter_elem_in_seq(s.drop_last(), pred, idx);
        let k = choose|k: int|
            0 <= k < s.drop_last().filter(pred).len() && (#[trigger] s.drop_last().filter(pred)[k])
                == s.drop_last()[idx];
        assert(s.filter(pred)[k] == s[idx]);
    }
}

} // verus!
