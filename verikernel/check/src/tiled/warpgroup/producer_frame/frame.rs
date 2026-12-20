//! Frame the register budget and the consumer and epilogue state across a producer step.
use super::super::slot_ownership::frame_helpers::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::WgEpiloguePlan;
use super::step::*;
use super::*;
use crate::tiled::pipeline::sym_val::region_base_addr;

verus! {

impl Step {
    /// Fields shared with the consumer. A producer can change a full barrier
    /// only while it owns the corresponding slot.
    pub open spec fn framed(self, post: CtaState, g2: WgGhost) -> bool {
        let (ctx, plan, pre, g) = (self.ctx, self.plan, self.pre, self.g);
        let lay = plan.layout;
        &&& g2 == (WgGhost { prod_iter: g2.prod_iter, slots: g2.slots, ..g })
        &&& post.wg_reg_cap == pre.wg_reg_cap
        &&& post.pending_wgmmas == pre.pending_wgmmas
        &&& post.next_wgmma_group == pre.next_wgmma_group
        &&& post.wgmma_seen_fence == pre.wgmma_seen_fence
        &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f
        &&& post.pending_stores == pre.pending_stores && post.next_bulk_group == pre.next_bulk_group
        &&& post.global_ideal == pre.global_ideal && post.events == pre.events
        &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
        &&& post.smem_last_reads == pre.smem_last_reads && post.smem_last_write
            == pre.smem_last_write
        &&& post.smem_unpublished_generic == pre.smem_unpublished_generic && post.smem_tma_sync
            == pre.smem_tma_sync
        &&& (g.bar_done ==> {
            &&& (forall|u: int|
                128 <= u < ctx.n_threads() ==> {
                    &&& #[trigger] post.threads[u] == pre.threads[u]
                    &&& post.packed_regs[u] == pre.packed_regs[u] && post.ideal_regs[u]
                        == pre.ideal_regs[u]
                    &&& post.warp_branch_history[u] == pre.warp_branch_history[u]
                    &&& post.wg_branch_history[u] == pre.wg_branch_history[u]
                    &&& post.consumer_cursor[u] == pre.consumer_cursor[u]
                    &&& post.tma_acquired[u] == pre.tma_acquired[u] && post.vclock[u]
                        == pre.vclock[u]
                })
            &&& (forall|si: nat|
                si < lay.stages as nat && (#[trigger] g.slots[si as int]) is Readable ==> {
                    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                    g2.slots[si as int] == g.slots[si as int] && post.barriers[fm]
                        == pre.barriers[fm]
                })
            &&& match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => {
                    let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                    post.barriers[eb] == pre.barriers[eb] && post.barrier_phase_vclock.get(
                        (eb, 0nat),
                    ) == pre.barrier_phase_vclock.get((eb, 0nat))
                },
                _ => true,
            }
        })
    }
}

pub proof fn lemma_finish(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.valid(),
        s.framed(post, g2),
        wg_prologue_inv(s.ctx, s.plan, post, g2),
        wg_slots_inv(s.ctx, s.plan, post, g2),
        wg_prod_inv(s.ctx, s.plan, post, g2),
    ensures
        wg_cta_inv(s.ctx, s.plan, post, g2),
{
    let (ctx, plan, pre, g) = (s.ctx, s.plan, s.pre, s.g);
    let lay = plan.layout;
    lemma_wg_n_threads(ctx, plan);
    reveal(wg_cta_inv);
    assert(wg_reg_inv(ctx, plan, post, g2)) by {
        reveal(wg_reg_inv);
    };
    assert(wg_cons_inv(ctx, plan, post, g2)) by {
        assert(g.wg_reg_done.len() == lay.n_wgs() && g.slots.len() == lay.stages as nat
            && g2.slots.len() == lay.stages as nat) by {
            reveal(wg_reg_inv);
            reveal(wg_slots_inv);
        };
        lemma_wg_cons_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
    assert(wg_epi_inv(ctx, plan, post, g2)) by {
        if g.bar_done {
            assert(post.threads[128] == pre.threads[128]);
        }
        reveal(wg_epi_inv);
        lemma_wg_epi_frame_unchanged(ctx, plan, pre, post, g, g2);
    };
}

/// A wait or an arrival may advance the producer's clock. Visibility is monotone.
pub proof fn lemma_visibility(s: Step, post: CtaState, g2: WgGhost)
    requires
        s.valid(),
        s.runs(post),
        s.g.bar_done,
        g2.bar_done,
        s.plan.pcs.bar_sync_pc < post.threads[s.t].pc < s.ctx.lines().len(),
        post.threads[s.t].mem == s.ctx.mem,
        post.bar_epoch == s.pre.bar_epoch,
        post.block_branch_history == s.pre.block_branch_history,
        post.barriers.dom() == s.pre.barriers.dom(),
        post.barrier_released == s.pre.barrier_released,
        post.barrier_init_owner == s.pre.barrier_init_owner,
        post.barrier_release_clock == s.pre.barrier_release_clock,
        forall|u: int, v: int|
            0 <= u < s.ctx.n_threads() && 0 <= v < s.ctx.n_threads()
                ==> #[trigger] post.vclock[u][v] >= s.pre.vclock[u][v],
        forall|key: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(key) ==> post.barrier_phase_vclock[key].len()
                == s.ctx.n_threads(),
    ensures
        wg_prologue_inv(s.ctx, s.plan, post, g2),
{
    let (ctx, plan, pre, g, t) = (s.ctx, s.plan, s.pre, s.g, s.t);
    lemma_thread_shape(s, post);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    assert forall|u: int, a: int|
        0 <= u < ctx.n_threads() && post.barriers.dom().contains(
            a,
        ) implies #[trigger] barrier_visible_to(post, u, a) by {
        assert(barrier_visible_to(pre, u, a));
        let owner = pre.barrier_init_owner[a] as int;
        assert(post.vclock[u][owner] >= pre.vclock[u][owner]);
    };
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let th = #[trigger] post.threads[u];
        &&& plan.pcs.bar_sync_pc < th.pc < ctx.lines().len()
        &&& verikernel_model::spec_state_reg_counts_match(th, &ctx.p)
        &&& (u < 128 ==> th.mem == ctx.mem)
        &&& post.bar_epoch[u] == 1nat
        &&& post.block_branch_history[u] == Seq::<(nat, bool)>::empty()
    } by {
        assert(pre.threads[u].pc < ctx.lines().len());
    };
}

} // verus!
