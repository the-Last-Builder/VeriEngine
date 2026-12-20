//! Shared step arguments, symbolic register agreement, and store progress before loop exit.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring_init::*;
pub use super::prefetch_step_frame_events::*;
pub use super::prefetch_step_frame_service::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use verikernel_model::ideal::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bundled `(pre, post)` CTA states (keeps every step lemma `<= 6` args).
pub ghost struct PfStepPair {
    pub pre: CtaState,
    pub post: CtaState,
}

/// Bundled `(g, g2)` ghost states (keeps every step lemma `<= 6` args).
pub ghost struct PfGhostPair {
    pub g: PrefetchGhost,
    pub g2: PrefetchGhost,
}

/// Extract symbolic agreement at thread `t` (single reveal of `pf_sym_inv`).
pub proof fn lemma_pf_sym_extract(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    t: int,
)
    requires
        pf_sym_inv(se, plan, g, st),
        0 <= t < se.rc.lay.num_threads,
    ensures
        plan.sym_at@[st.threads[t].pc as int].agrees(
            PfAgreeCtx {
                l: se.rc.l,
                place: se.rc.place,
                ctx: se.contexts[t],
                ec: pf_eval_ctx(se.rc, g, t),
            },
            st.threads[t],
            IdealValues { regs: st.ideal_regs[t], words: st.global_ideal },
        ),
{
    reveal(pf_sym_inv);
}

/// Frame `pf_sym_inv` across a single-thread step on thread `t`.
pub proof fn lemma_pf_sym_frame_single(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_sym_inv(se, plan, gp.g, sp.pre),
        0 <= t < se.rc.lay.num_threads,
        gp.g2.th_iter.len() == se.rc.lay.num_threads && gp.g.th_iter.len() == se.rc.lay.num_threads,
        gp.g2.acc_steps == gp.g.acc_steps && gp.g2.acc_words == gp.g.acc_words && gp.g2.acc_ideals
            == gp.g.acc_ideals,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads && u != t ==> gp.g2.th_iter[u] == gp.g.th_iter[u]
                && sp.post.threads[u] == sp.pre.threads[u] && sp.post.ideal_regs[u]
                == sp.pre.ideal_regs[u],
        plan.sym_at@[sp.post.threads[t].pc as int].agrees(
            PfAgreeCtx {
                l: se.rc.l,
                place: se.rc.place,
                ctx: se.contexts[t],
                ec: pf_eval_ctx(se.rc, gp.g2, t),
            },
            sp.post.threads[t],
            IdealValues { regs: sp.post.ideal_regs[t], words: sp.post.global_ideal },
        ),
    ensures
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_sym_inv);
    let n = se.rc.lay.num_threads as nat;
    assert forall|u: int| 0 <= u < n implies {
        let th = #[trigger] sp.post.threads[u];
        let ac = PfAgreeCtx {
            l: se.rc.l,
            place: se.rc.place,
            ctx: se.contexts[u],
            ec: pf_eval_ctx(se.rc, gp.g2, u),
        };
        let iv = IdealValues { regs: sp.post.ideal_regs[u], words: sp.post.global_ideal };
        plan.sym_at@[th.pc as int].agrees(ac, th, iv)
    } by {
        if u != t {
            let ac = PfAgreeCtx {
                l: se.rc.l,
                place: se.rc.place,
                ctx: se.contexts[u],
                ec: pf_eval_ctx(se.rc, gp.g, u),
            };
            assert(pf_eval_ctx(se.rc, gp.g2, u) == pf_eval_ctx(se.rc, gp.g, u));
            lemma_pf_agrees_frame_misc(
                plan.sym_at@[sp.pre.threads[u].pc as int],
                ac,
                sp.pre.threads[u],
                sp.post.threads[u],
                IdealValues { regs: sp.pre.ideal_regs[u], words: sp.pre.global_ideal },
                IdealValues { regs: sp.post.ideal_regs[u], words: sp.post.global_ideal },
            );
        }
    }
}

/// Frame `pf_sym_inv` when every thread keeps its registers & `th_iter` and moves along `pf_sym_subsumes`.
pub proof fn lemma_pf_sym_frame_subsumes(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_sym_inv(se, plan, gp.g, sp.pre),
        gp.g2.th_iter == gp.g.th_iter && gp.g2.acc_steps == gp.g.acc_steps && gp.g2.acc_words
            == gp.g.acc_words && gp.g2.acc_ideals == gp.g.acc_ideals,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> {
                let th1 = sp.pre.threads[u];
                let th2 = (#[trigger] sp.post.threads[u]);
                &&& th2.r == th1.r && th2.rd == th1.rd && th2.p == th1.p && th2.f == th1.f
                &&& sp.post.ideal_regs[u] == sp.pre.ideal_regs[u]
                &&& pf_sym_subsumes(plan.sym_at@[th1.pc as int], plan.sym_at@[th2.pc as int])
            },
    ensures
        pf_sym_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_sym_inv);
    let n = se.rc.lay.num_threads as nat;
    assert forall|u: int| 0 <= u < n implies {
        let th = #[trigger] sp.post.threads[u];
        let ac = PfAgreeCtx {
            l: se.rc.l,
            place: se.rc.place,
            ctx: se.contexts[u],
            ec: pf_eval_ctx(se.rc, gp.g2, u),
        };
        let iv = IdealValues { regs: sp.post.ideal_regs[u], words: sp.post.global_ideal };
        plan.sym_at@[th.pc as int].agrees(ac, th, iv)
    } by {
        let th1 = sp.pre.threads[u];
        let th2 = sp.post.threads[u];
        let ac = PfAgreeCtx {
            l: se.rc.l,
            place: se.rc.place,
            ctx: se.contexts[u],
            ec: pf_eval_ctx(se.rc, gp.g, u),
        };
        let iv1 = IdealValues { regs: sp.pre.ideal_regs[u], words: sp.pre.global_ideal };
        let iv2 = IdealValues { regs: sp.post.ideal_regs[u], words: sp.post.global_ideal };
        lemma_pf_agrees_frame_misc(plan.sym_at@[th1.pc as int], ac, th1, th2, iv1, iv2);
        lemma_pf_agrees_subsumes(
            plan.sym_at@[th1.pc as int],
            plan.sym_at@[th2.pc as int],
            ac,
            th2,
            iv2,
        );
    }
}

/// Helper: `pf_tma_stores_before(sites, pc) == 0` whenever `pc <= lim` and all sites have `pc > lim`.
pub proof fn lemma_pf_tma_before_zero_le(sites: Seq<PfTmaStoreSite>, pc: nat, lim: nat)
    requires
        pc <= lim,
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc > lim,
    ensures
        pf_tma_stores_before(sites, pc) == 0nat,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let prev = sites.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).pc > lim by {
            assert(prev[k] == sites[k]);
        }
        lemma_pf_tma_before_zero_le(prev, pc, lim);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

/// Before loop exit no TMA store can be pending or retired, even if a load appends events.
pub(super) proof fn lemma_pf_tma_stores_before_exit(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_epi_tma_stores_inv(se, plan, gp.g, sp.pre),
        sp.pre.threads[0].pc <= plan.loop_exit_pc && sp.post.threads[0].pc <= plan.loop_exit_pc,
        sp.post.pending_stores == sp.pre.pending_stores,
        sp.post.next_bulk_group == sp.pre.next_bulk_group,
        gp.g2.epi_stores_issued == gp.g.epi_stores_issued,
        gp.g2.epi_store_retired == gp.g.epi_store_retired,
        gp.g2.epi_committed == gp.g.epi_committed && gp.g2.epi_waited == gp.g.epi_waited,
    ensures
        pf_epi_tma_stores_inv(se, plan, gp.g2, sp.post),
{
    reveal(pf_epi_tma_stores_inv);
    if let PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, epi_commit_pc, epi_bulk_wait_pc, .. } =
        plan.flavor {
        let exit = plan.loop_exit_pc as nat;
        assert(epi_commit_pc > exit && epi_bulk_wait_pc > exit && (forall|k: int|
            0 <= k < epi_store_sites@.len() ==> (#[trigger] epi_store_sites@[k]).pc > exit)) by {
            reveal(pf_epi_valid);
        }
        lemma_pf_tma_before_zero_le(epi_store_sites@, sp.pre.threads[0].pc, exit);
        lemma_pf_tma_before_zero_le(epi_store_sites@, sp.post.threads[0].pc, exit);
        assert(gp.g.epi_stores_issued == 0 && !gp.g.epi_committed && !gp.g.epi_waited);
        assert(sp.pre.pending_stores.len() == 0) by {
            if sp.pre.pending_stores.len() > 0 {
                assert(sp.pre.pending_stores[0].issuer == 0);
            }
        }
        assert forall|blk: int| 0 <= blk < se.rc.lay.n_blks implies !(
        #[trigger] gp.g2.epi_store_retired[blk]) by {
            assert(!gp.g.epi_store_retired[blk]);
        }
    }
}

} // verus!
