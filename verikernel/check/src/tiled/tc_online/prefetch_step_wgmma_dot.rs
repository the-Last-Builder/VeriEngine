//! Relate the model's per-cell choices and result maps to the numerical proof.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_step_wgmma_cell::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_tile::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn ready(self, ks: int, r: int, c: int) -> bool {
        let d = self.desc(ks);
        wgmma_cell_ready(
            &d.l,
            d.svc,
            d.c,
            d.place,
            self.pre,
            d.d_regs,
            d.desc_a,
            d.desc_b,
            d.n_dim,
            r,
            c,
        )
    }

    pub(super) open spec fn computed(self, ks: int, pw: PendingWgmma, r: int, c: int) -> bool {
        let d = self.desc(ks);
        wgmma_cell_dot_ok(
            &d.l,
            d.svc,
            d.c,
            d.place,
            self.pre,
            pw,
            d.d_regs,
            d.desc_a,
            d.desc_b,
            d.n_dim,
            r,
            c,
        )
    }

    pub(super) open spec fn result(self, ks: int, pw: PendingWgmma, lt: int, ai: int) -> bool {
        let rid = self.plan.acc_regs()[ai].id;
        pf_acc_val_ok(
            self.se.rc,
            &self.plan,
            4 * self.g.ring.cons_k + (ks + 1) as nat,
            lt,
            ai,
            pw.result_words[lt][rid],
            pw.result_ideals[lt][rid],
        )
    }
}

/// Match the model's sequence and sum comprehensions extensionally.
proof fn lemma_model_cell(z: PfWgCell, w: u32, id: Cut)
    requires
        z.valid(),
        z.source(w, id),
        z.resolved(w) is Some,
    ensures
        z.x.ready(z.ks, z.coord().0, z.coord().1),
        forall|pw: PendingWgmma| #[trigger]
            z.x.computed(z.ks, pw, z.coord().0, z.coord().1) ==> {
                let reg = z.x.plan.acc_regs()[z.ai];
                &&& pw.result_words[z.lt][reg.id] == z.resolved(w)->Some_0 as int
                &&& pw.result_ideals[z.lt][reg.id] == id.add(quantity::sum_cuts(16, z.terms()))
            },
{
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(smem_ideal_typed);
    let x = z.x;
    let ks = z.ks;
    let d = x.desc(ks);
    let (r, c) = z.coord();
    let pre = x.pre;
    let a = PfWgTile { x, ks, b: false };
    let b = PfWgTile { x, ks, b: true };
    lemma_pf_local_coord_injective(x.se.rc.lay, z.lt, z.ai as nat);
    assert(warpgroup::d_slot(r, c) == (z.lt, z.ai));
    assert(spec_current_rd(pre.threads[0], d.desc_a) == Ok(a.word()));
    assert(spec_current_rd(pre.threads[0], d.desc_b) == Ok(b.word()));
    let h = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[0], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], d.desc_b)->Ok_0;
    let dot = z.dot(w);
    assert(dot.a =~= Seq::new(
        16,
        |k: int| h[general_wgmma_half_addr(&d.l, d.place, wa, 64, r, k)],
    ));
    assert(dot.b =~= Seq::new(
        16,
        |k: int| h[general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, c, k)],
    ));
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(&d.l, d.place, wa, 64, r, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, c, k),
            )->Some_0,
        );
    lemma_sum_cuts_ext(16, terms, z.terms());
    assert(x.ready(ks, r, c)) by {
        reveal(wgmma_cell_ready);
    }
    reveal(wgmma_cell_dot_ok);
}

pub(super) proof fn lemma_all_ready(x: PfWg, ks: int)
    requires
        x.operands(ks),
    ensures
        forall|r: int, c: int|
            0 <= r < 64 && 0 <= c < x.se.rc.lay.tile_n ==> #[trigger] x.ready(ks, r, c),
{
    assert forall|r: int, c: int|
        0 <= r < 64 && 0 <= c < x.se.rc.lay.tile_n implies #[trigger] x.ready(ks, r, c) by {
        lemma_d_slot_bounds(r, c, x.se.rc.lay.tile_n);
        let (lt, ai) = warpgroup::d_slot(r, c);
        let z = PfWgCell { x, ks, lt, ai };
        let (w, id) = lemma_wg_source(z);
        lemma_wg_dot(z, w, id);
        lemma_model_cell(z, w, id);
    }
}

pub(super) proof fn lemma_all_results(x: PfWg, ks: int, pw: PendingWgmma)
    requires
        x.operands(ks),
        forall|r: int, c: int|
            0 <= r < 64 && 0 <= c < x.se.rc.lay.tile_n ==> #[trigger] x.computed(ks, pw, r, c),
    ensures
        forall|lt: int, ai: int|
            0 <= lt < 128 && 0 <= ai < x.plan.acc_regs().len() ==> #[trigger] x.result(
                ks,
                pw,
                lt,
                ai,
            ),
{
    assert forall|lt: int, ai: int|
        0 <= lt < 128 && 0 <= ai < x.plan.acc_regs().len() implies #[trigger] x.result(
        ks,
        pw,
        lt,
        ai,
    ) by {
        let z = PfWgCell { x, ks, lt, ai };
        lemma_pf_local_coord_injective(x.se.rc.lay, lt, ai as nat);
        let (w, id) = lemma_wg_source(z);
        lemma_wg_dot(z, w, id);
        lemma_model_cell(z, w, id);
        assert(x.computed(ks, pw, z.coord().0, z.coord().1));
    }
}

} // verus!
