//! Fence and commit effects on the pending sequence and destination register hazards.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan_body::*;
use super::prefetch_step_wgmma_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_wg_fence(x: PfWg)
    requires
        x.input(),
        x.fence(),
    ensures
        !x.wait(),
        x.step(x.sync_post()),
        x.cta(x.sync_post()),
        pf_cta_inv(x.se, &x.plan, x.g, x.sync_post()),
        forall|p2: CtaState| #[trigger] x.step(p2) ==> p2 == x.sync_post(),
{
    lemma_wg_sync(x);
    let post = x.sync_post();
    let sites = x.plan.flavor->WgmmaTmaEpi_issue_pcs@;
    assert(x.pc() < x.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc < pf_comp_bounds(&x.plan).1
        && sites.len() == 4 && (forall|k: int| 0 <= k < 4 ==> x.pc() < #[trigger] sites[k])) by {
        reveal(pf_compute_valid);
    }
    lemma_issue_count(sites, x.pc() + 1, 0);
    assert(pf_acc_wgmma_inv(x.se, &x.plan, x.g, post)) by {
        reveal(pf_acc_wgmma_inv);
        assert(post.threads[0].pc == x.pc() + 1);
        assert(post.wgmma_seen_fence[0] && post.wgmma_unfenced_f[0] == Set::<u32>::empty());
        assert(post.pending_wgmmas.len() == 0);
    }
    lemma_wg_before_wait(x, post);
}

pub(super) proof fn lemma_four_issued(x: PfWg)
    requires
        x.input(),
        x.commit() || x.wait(),
    ensures
        pf_comp_bounds(&x.plan).0 < x.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc < pf_comp_bounds(
            &x.plan,
        ).1,
        x.pre.pending_wgmmas.len() == 4,
        pf_wgmma_issued_before(x.plan.flavor->WgmmaTmaEpi_issue_pcs@, x.pc()) == 4,
        pf_wgmma_issued_before(x.plan.flavor->WgmmaTmaEpi_issue_pcs@, x.pc() + 1) == 4,
{
    let sites = x.plan.flavor->WgmmaTmaEpi_issue_pcs@;
    assert(pf_comp_bounds(&x.plan).0 < x.plan.flavor->WgmmaTmaEpi_wgmma_commit_pc < pf_comp_bounds(
        &x.plan,
    ).1 && sites.len() == 4 && (forall|k: int| 0 <= k < 4 ==> (#[trigger] sites[k]) < x.pc())) by {
        reveal(pf_compute_valid);
    }
    lemma_issue_count(sites, x.pc(), 4);
    lemma_issue_count(sites, x.pc() + 1, 4);
    reveal(pf_acc_wgmma_inv);
}

pub(super) proof fn lemma_wg_commit(x: PfWg)
    requires
        x.input(),
        x.commit(),
    ensures
        !x.wait(),
        x.step(x.sync_post()),
        x.cta(x.sync_post()),
        pf_cta_inv(x.se, &x.plan, x.g, x.sync_post()),
        forall|p2: CtaState| #[trigger] x.step(p2) ==> p2 == x.sync_post(),
{
    lemma_four_issued(x);
    lemma_wg_sync(x);
    let post = x.sync_post();
    let pre = x.pre;
    let gid = pre.next_wgmma_group[0];
    assert(pf_acc_wgmma_inv(x.se, &x.plan, x.g, post)) by {
        reveal(pf_acc_wgmma_inv);
        assert(post.threads[0].pc == x.pc() + 1);
        assert(post.next_wgmma_group[0] == gid + 1);
        assert forall|i: int| 0 <= i < 4 implies (#[trigger] post.pending_wgmmas[i]) == (
        PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }) by {
            assert(pre.pending_wgmmas[i].group_id is None && pre.pending_wgmmas[i].warpgroup == 0);
        }
    }
    lemma_wg_before_wait(x, post);
}

} // verus!
