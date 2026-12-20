//! Construct an issue and check the pending record of every allowed successor.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_step_wgmma_cell::*;
use super::prefetch_step_wgmma_dot::*;
use super::prefetch_step_wgmma_frame::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_read::*;
use super::prefetch_step_wgmma_tile::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn prepared(self, ks: int) -> bool {
        &&& self.operands(ks)
        &&& (PfWgTile { x: self, ks, b: false }).readable()
        &&& (PfWgTile { x: self, ks, b: true }).readable()
        &&& self.se.rc.l.target_arch.spec_supports_wgmma()
        &&& !has_setmaxnreg(self.se.lines)
        &&& (forall|i: int, j: int|
            0 <= i < j < self.plan.acc_regs().len() ==> (#[trigger] self.plan.acc_regs()[i]).id != (
            #[trigger] self.plan.acc_regs()[j]).id)
    }

    pub(super) open spec fn rows_in_slot(self, pw: PendingWgmma) -> bool {
        let rc = self.se.rc;
        let si = self.g.ring.cons_k % (rc.lay.stages as nat);
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        forall|r: int| #[trigger]
            pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + rc.lay.a_bytes) || (sb <= r && r
                + 16 <= sb + rc.lay.b_bytes)
    }
}

pub(super) proof fn lemma_prepare(x: PfWg, p: &KernelProgram, ks: int)
    requires
        x.input(),
        x.issue(ks),
        x.plan.geo_valid(&x.se.rc.s, p, &x.se.rc.l, x.se.lines),
    ensures
        x.prepared(ks),
{
    lemma_readable(PfWgTile { x, ks, b: false });
    lemma_readable(PfWgTile { x, ks, b: true });
    reveal(PrefetchPlan::geo_valid);
    assert(x.plan.err.steps_max * 16 == x.se.rc.lay.k_val);
}

pub(super) proof fn lemma_issue_exists(x: PfWg, ks: int) -> (post: CtaState)
    requires
        x.prepared(ks),
    ensures
        x.step(post),
{
    hide(general_wgmma_tile_readable);
    let pre = x.pre;
    let d = x.desc(ks);
    assert(general_wgmma_tile_readable(
        &d.l,
        d.place,
        pre.threads.subrange(0, 128),
        vclock_join_range(pre.vclock, 0, 128, 128),
        tma_acq_join_range(pre.tma_acquired, 0, 128),
        pre,
        smem_halves(pre.smem),
        d.desc_a,
        64,
    ));
    lemma_issue_site(x, ks);
    lemma_all_ready(x, ks);
    assert forall|r: int, c: int|
        0 <= r < 64 && 0 <= c < d.n_dim implies #[trigger] wgmma_cell_ready(
        &d.l,
        d.svc,
        d.c,
        d.place,
        pre,
        d.d_regs,
        d.desc_a,
        d.desc_b,
        d.n_dim,
        r,
        c,
    ) by {
        assert(x.ready(ks, r, c));
    }
    lemma_pack_regs(x, ks);
    assert(spec_wgmma_reg_cap_ok(&d.l, d.lines, pre.wg_reg_cap, 0, d.n_dim as int)) by {
        reveal(spec_wgmma_reg_cap_ok);
    }
    lemma_wgmma_issue_pack(d, pre)
}

proof fn lemma_pack_regs(x: PfWg, ks: int)
    requires
        x.input(),
        x.issue(ks),
    ensures
        x.pre.wgmma_seen_fence[0],
        x.pre.wgmma_unfenced_f[0] == Set::<u32>::empty(),
        forall|pi: int|
            0 <= pi < x.pre.pending_wgmmas.len() ==> (#[trigger] x.pre.pending_wgmmas[pi]).n_dim
                == x.desc(ks).n_dim,
        forall|t: int, i: int|
            0 <= t < 128 && 0 <= i < x.plan.acc_regs().len() ==> (
            #[trigger] x.plan.acc_regs()[i]).id < (#[trigger] x.pre.threads[t]).f.len(),
{
    let pre = x.pre;
    let d = x.desc(ks);
    lemma_issue_site(x, ks);
    reveal(pf_acc_wgmma_inv);
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < d.d_regs.len() implies (
    #[trigger] d.d_regs[i]).id < (#[trigger] pre.threads[t]).f.len() by {
        reveal(pf_acc_regs_inv);
        assert(x.g.acc_words[t].len() == d.d_regs.len());
        assert(x.g.acc_steps[i] == 4 * x.g.ring.cons_k);
        assert(spec_current_f(pre.threads[t], d.d_regs[i]) is Ok);
    }
}

proof fn lemma_pending_rows(x: PfWg, ks: int, pw: PendingWgmma)
    requires
        x.operands(ks),
        ({
            let d = x.desc(ks);
            let wa = spec_current_rd(x.pre.threads[0], d.desc_a)->Ok_0;
            let wb = spec_current_rd(x.pre.threads[0], d.desc_b)->Ok_0;
            forall|a: int| #[trigger]
                pw.smem_rows.contains(a) ==> (exists|r: int, k: int|
                    descriptor::coordinate(64, r, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wa,
                        64,
                        r,
                        k,
                    ) == Some(a)) || (exists|c: int, k: int|
                    descriptor::coordinate(d.n_dim as int, c, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wb,
                        d.n_dim as int,
                        c,
                        k,
                    ) == Some(a))
        }),
    ensures
        x.rows_in_slot(pw),
{
    let rc = x.se.rc;
    let a = PfWgTile { x, ks, b: false };
    let b = PfWgTile { x, ks, b: true };
    let d = x.desc(ks);
    assert(rc.lay.a_bytes == 64 * 128 && rc.lay.b_bytes == 128 * rc.lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies (a.base() <= r && r + 16
        <= a.base() + rc.lay.a_bytes) || (b.base() <= r && r + 16 <= b.base() + rc.lay.b_bytes) by {
        if exists|u: int, k: int|
            descriptor::coordinate(64, u, k) && #[trigger] general_wgmma_row(
                &d.l,
                d.place,
                a.word(),
                64,
                u,
                k,
            ) == Some(r) {
            let (u, k) = choose|u: int, k: int|
                descriptor::coordinate(64, u, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    a.word(),
                    64,
                    u,
                    k,
                ) == Some(r);
            assert(a.row(u, k) == Some(r));
        } else {
            let (u, k) = choose|u: int, k: int|
                descriptor::coordinate(d.n_dim as int, u, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    b.word(),
                    d.n_dim as int,
                    u,
                    k,
                ) == Some(r);
            assert(b.row(u, k) == Some(r));
        }
    }
}

pub(super) proof fn lemma_issue_preserves(x: PfWg, ks: int, post: CtaState)
    requires
        x.prepared(ks),
        x.step(post),
    ensures
        x.cta(post),
        pf_cta_inv(x.se, &x.plan, x.g, post),
{
    let d = x.desc(ks);
    let pre = x.pre;
    let pw = post.pending_wgmmas.last();
    lemma_issue_site(x, ks);
    lemma_wgmma_issue_unpack(d, pre, post);
    assert(post.next_bulk_group == pre.next_bulk_group) by {
        reveal(cta_step_warpgroup);
    }
    assert(x.frame(post));
    lemma_pending_rows(x, ks, pw);
    lemma_all_results(x, ks, pw);
    assert(pf_acc_wgmma_inv(x.se, &x.plan, x.g, post)) by {
        reveal(pf_acc_wgmma_inv);
        assert(post.threads[0].pc == x.pc() + 1);
        assert(pw == post.pending_wgmmas[ks]);
        assert forall|i: int| 0 <= i < post.pending_wgmmas.len() implies (
        #[trigger] post.pending_wgmmas[i]) == if i == ks {
            pw
        } else {
            pre.pending_wgmmas[i]
        } by {}
        assert forall|t: int, ai: int|
            0 <= t < 128 && 0 <= ai < d.d_regs.len() implies pf_acc_val_ok(
            x.se.rc,
            &x.plan,
            4 * x.g.ring.cons_k + (ks + 1) as nat,
            t,
            ai,
            #[trigger] pw.result_words[t][d.d_regs[ai].id],
            pw.result_ideals[t][d.d_regs[ai].id],
        ) by {
            assert(x.result(ks, pw, t, ai));
        }
    }
    lemma_wg_before_wait(x, post);
}

} // verus!
