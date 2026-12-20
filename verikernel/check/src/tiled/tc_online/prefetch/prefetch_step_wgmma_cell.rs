//! Connect one hardware dot to a 16-element slice of the exact contraction.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan_valid::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_read::*;
use super::prefetch_step_wgmma_tile::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_mma_sync_cell::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::tc_step::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn operands(self, ks: int) -> bool {
        &&& self.input() && self.issue(ks)
        &&& (PfWgTile { x: self, ks, b: false }).contents()
        &&& (PfWgTile { x: self, ks, b: true }).contents()
        &&& pf_tc_acc_ctx(&self.se.rc.l, &self.plan).sound()
        &&& 4 * self.g.ring.cons_k + ks < self.plan.err.steps_max
    }
}

/// One thread's accumulator at a specific warpgroup issue.
pub ghost struct PfWgCell {
    pub x: PfWg,
    pub ks: int,
    pub lt: int,
    pub ai: int,
}

impl PfWgCell {
    pub(super) open spec fn valid(self) -> bool {
        self.x.operands(self.ks) && 0 <= self.lt < 128 && 0 <= self.ai
            < self.x.plan.acc_regs().len()
    }

    pub(super) open spec fn coord(self) -> (int, int) {
        warpgroup::d_coord(self.lt, self.ai)
    }

    pub(super) open spec fn step(self) -> nat {
        4 * self.x.g.ring.cons_k + self.ks as nat
    }

    pub(super) open spec fn dot(self, word: u32) -> Bf16Dot {
        let x = self.x;
        let ks = self.ks;
        let (r, c) = self.coord();
        let h = smem_halves(x.pre.smem);
        let a = PfWgTile { x, ks, b: false };
        let b = PfWgTile { x, ks, b: true };
        Bf16Dot {
            a: Seq::new(16, |k: int| h[a.addr(r, k)]),
            b: Seq::new(16, |k: int| h[b.addr(c, k)]),
            c: word,
        }
    }

    pub(super) open spec fn terms(self) -> spec_fn(int) -> Cut {
        let x = self.x;
        let ks = self.ks;
        let (r, c) = self.coord();
        let m = x.pre.smem_ideal;
        let a = PfWgTile { x, ks, b: false };
        let b = PfWgTile { x, ks, b: true };
        |k: int|
            smem_ideal_typed(Storage::Bf16, m, a.addr(r, k))->Some_0.mul(
                smem_ideal_typed(Storage::Bf16, m, b.addr(c, k))->Some_0,
            )
    }

    pub(super) open spec fn resolved(self, word: u32) -> Option<u32> {
        let se = self.x.se;
        let (r, c) = self.coord();
        resolve_bf16_dot(
            self.dot(word),
            se.rc.l.target_arch,
            (se.svc.wgmma_choices)(se.c, 0, self.x.pre.wgmma_ordinal[0], r, c),
        )
    }

    pub(super) open spec fn source(self, w: u32, id: Cut) -> bool {
        let x = self.x;
        let lt = self.lt;
        let reg = x.plan.acc_regs()[self.ai];
        let pre = x.pre;
        let iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
        &&& pf_acc_val_ok(x.se.rc, &x.plan, self.step(), lt, self.ai, w as int, id)
        &&& match wgmma_latest_pending(pre.pending_wgmmas, 0, reg.id) {
            Some(pw) => {
                &&& pw.result_words[lt].dom().contains(reg.id)
                &&& pw.result_ideals[lt].dom().contains(reg.id)
                &&& pw.result_words[lt][reg.id] == w as int
                &&& pw.result_ideals[lt][reg.id] == id
            },
            None => spec_current_f(pre.threads[lt], reg) == Ok(w as int) && ideal_reg(
                pre.threads[lt],
                iv,
                reg,
            ) == Some(id),
        }
    }
}

pub(super) proof fn lemma_wg_source(z: PfWgCell) -> (v: (u32, Cut))
    requires
        z.valid(),
    ensures
        z.source(v.0, v.1),
{
    let x = z.x;
    let g = x.g;
    let lt = z.lt;
    let ai = z.ai;
    let reg = x.plan.acc_regs()[ai];
    let pending = x.pre.pending_wgmmas;
    lemma_issue_site(x, z.ks);
    reveal(pf_acc_wgmma_inv);
    let (w, id) = if z.ks == 0 {
        assert(wgmma_latest_pending(pending, 0, reg.id) is None);
        reveal(pf_acc_regs_inv);
        assert(g.acc_words[lt].len() == x.plan.acc_regs().len());
        assert(g.acc_steps[ai] == z.step());
        (g.acc_words[lt][ai], g.acc_ideals[lt][ai])
    } else {
        let pw = pending.last();
        assert(pw == pending[z.ks - 1]);
        lemma_regf32_seq_set_contains(x.plan.acc_regs(), ai);
        assert(pw.d_reg_ids == regf32_seq_set(x.plan.acc_regs()));
        assert(wgmma_latest_pending(pending, 0, reg.id) == Some(pw));
        (pw.result_words[lt][reg.id], pw.result_ideals[lt][reg.id])
    };
    assert(pf_acc_val_ok(x.se.rc, &x.plan, z.step(), lt, ai, w, id));
    assert(0 <= w < 4294967296) by {
        reveal(pf_acc_val_ok);
    }
    (w as u32, id)
}

proof fn lemma_dot_coordinates(z: PfWgCell, k: int)
    requires
        z.valid(),
        0 <= k < 16,
    ensures
        ({
            let rc = z.x.se.rc;
            let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
            let a = PfWgTile { x: z.x, ks: z.ks, b: false };
            let b = PfWgTile { x: z.x, ks: z.ks, b: true };
            let kk = 16 * (z.step() as int) + k;
            &&& a.half(z.coord().0, k) && b.half(z.coord().1, k)
            &&& a.bits(z.coord().0, k) == old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![row, kk])
            &&& b.bits(z.coord().1, k) == old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![col, kk])
        }),
{
    let (r, c) = z.coord();
    let x = z.x;
    let ks = z.ks;
    lemma_pf_local_coord_injective(x.se.rc.lay, z.lt, z.ai as nat);
    assert(0 <= r < 64 && 0 <= c < x.se.rc.lay.tile_n);
    assert((PfWgTile { x, ks, b: false }).half(r, k) && (PfWgTile { x, ks, b: true }).half(c, k));
}

proof fn lemma_dot_inputs(z: PfWgCell, w: u32, k: int)
    requires
        z.valid(),
        0 <= k < 16,
    ensures
        ({
            let rc = z.x.se.rc;
            let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
            let av = old_bits(
                &rc.inp,
                rc.lay.lhs_buf as int,
                Seq::<int>::empty().push(row).push((16 * z.step() + k as nat) as int),
            );
            let bv = old_bits(
                &rc.inp,
                rc.lay.rhs_buf as int,
                Seq::<int>::empty().push(col).push((16 * z.step() + k as nat) as int),
            );
            let dot = z.dot(w);
            &&& dot.a[k] as int == av && dot.b[k] as int == bv
            &&& Storage::Bf16.finite(av) && Storage::Bf16.finite(bv)
            &&& abs(Storage::Bf16.decode(av)) <= real_dy(rc.cs.bound_lhs)
            &&& abs(Storage::Bf16.decode(bv)) <= real_dy(rc.cs.bound_rhs)
            &&& z.terms()(k) == Cut::point(Storage::Bf16.decode(av)).mul(
                Cut::point(Storage::Bf16.decode(bv)),
            )
        }),
{
    hide(Storage::decode);
    hide(old_bits);
    hide(PfWgCell::dot);
    hide(PfWgCell::terms);
    lemma_dot_coordinates(z, k);
    let x = z.x;
    let ks = z.ks;
    let (r, c) = z.coord();
    let a = PfWgTile { x, ks, b: false };
    let b = PfWgTile { x, ks, b: true };

    let rc = x.se.rc;
    let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
    let kk = 16 * (z.step() as int) + k;
    assert(a.bits(r, k) == old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![row, kk]));
    assert(b.bits(c, k) == old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![col, kk]));
    assert(kk == (16 * z.step() + k as nat) as int);
    assert(seq![row, kk] =~= Seq::<int>::empty().push(row).push(kk));
    assert(seq![col, kk] =~= Seq::<int>::empty().push(col).push(kk));
    lemma_half_product(z, w, k);
    assert(z.dot(w).a[k] as int == a.bits(r, k));
    assert(z.terms()(k) == Cut::point(Storage::Bf16.decode(a.bits(r, k))).mul(
        Cut::point(Storage::Bf16.decode(b.bits(c, k))),
    ));
}

proof fn lemma_half_product(z: PfWgCell, w: u32, k: int)
    requires
        0 <= k < 16,
        (PfWgTile { x: z.x, ks: z.ks, b: false }).half(z.coord().0, k),
        (PfWgTile { x: z.x, ks: z.ks, b: true }).half(z.coord().1, k),
    ensures
        ({
            let a = (PfWgTile { x: z.x, ks: z.ks, b: false }).bits(z.coord().0, k);
            let b = (PfWgTile { x: z.x, ks: z.ks, b: true }).bits(z.coord().1, k);
            &&& z.dot(w).a[k] as int == a && z.dot(w).b[k] as int == b
            &&& Storage::Bf16.finite(a) && Storage::Bf16.finite(b)
            &&& abs(Storage::Bf16.decode(a)) <= real_dy(z.x.plan.cs.bound_lhs)
            &&& abs(Storage::Bf16.decode(b)) <= real_dy(z.x.plan.cs.bound_rhs)
            &&& z.terms()(k) == Cut::point(Storage::Bf16.decode(a)).mul(
                Cut::point(Storage::Bf16.decode(b)),
            )
        }),
{
    reveal(PfWgTile::half);
}

pub(super) proof fn lemma_wg_dot(z: PfWgCell, w: u32, id: Cut)
    requires
        z.valid(),
        z.source(w, id),
    ensures
        z.resolved(w) is Some,
        pf_acc_val_ok(
            z.x.se.rc,
            &z.x.plan,
            z.step() + 1,
            z.lt,
            z.ai,
            z.resolved(w)->Some_0 as int,
            id.add(quantity::sum_cuts(16, z.terms())),
        ),
{
    hide(PfWgCell::terms);
    hide(PfWgCell::dot);
    hide(Storage::decode);
    let x = z.x;
    let rc = x.se.rc;
    let ac = pf_tc_acc_ctx(&rc.l, &x.plan);
    let a = rc.lay.lhs_buf as int;
    let b = rc.lay.rhs_buf as int;
    let dot = z.dot(w);
    let terms = z.terms();
    let step = z.step();
    let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
    let batch = Seq::<int>::empty();
    assert(dot.a.len() == 16 && dot.b.len() == 16 && dot.c == w) by {
        reveal(PfWgCell::dot);
    }
    assert forall|k: int|
        #![trigger dot.a[k]]
        #![trigger dot.b[k]]
        #![trigger terms(k)]
        0 <= k < 16 implies {
        let av = old_bits(&rc.inp, a, batch.push(row).push((16 * step + k as nat) as int));
        let bv = old_bits(&rc.inp, b, batch.push(col).push((16 * step + k as nat) as int));
        &&& dot.a[k] as int == av && dot.b[k] as int == bv
        &&& Storage::Bf16.finite(av) && Storage::Bf16.finite(bv)
        &&& abs(Storage::Bf16.decode(av)) <= real_dy(ac.bound_a)
        &&& abs(Storage::Bf16.decode(bv)) <= real_dy(ac.bound_b)
        &&& terms(k) == Cut::point(Storage::Bf16.decode(av)).mul(
            Cut::point(Storage::Bf16.decode(bv)),
        )
    } by {
        lemma_dot_inputs(z, w, k);
    }
    lemma_numeric(z, id, dot, terms);
}

proof fn lemma_numeric(z: PfWgCell, id: Cut, dot: Bf16Dot, terms: spec_fn(int) -> Cut)
    requires
        z.x.pre.wgmma_ordinal.len() > 0,
        dot.a.len() == 16 && dot.b.len() == 16,
        pf_tc_acc_ctx(&z.x.se.rc.l, &z.x.plan).sound(),
        z.step() < z.x.plan.err.steps_max,
        pf_acc_val_ok(z.x.se.rc, &z.x.plan, z.step(), z.lt, z.ai, dot.c as int, id),
        ({
            let rc = z.x.se.rc;
            let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
            forall|k: int|
                #![trigger dot.a[k]]
                #![trigger dot.b[k]]
                #![trigger terms(k)]
                0 <= k < 16 ==> {
                    let av = old_bits(
                        &rc.inp,
                        rc.lay.lhs_buf as int,
                        Seq::<int>::empty().push(row).push((16 * z.step() + k as nat) as int),
                    );
                    let bv = old_bits(
                        &rc.inp,
                        rc.lay.rhs_buf as int,
                        Seq::<int>::empty().push(col).push((16 * z.step() + k as nat) as int),
                    );
                    &&& dot.a[k] as int == av && dot.b[k] as int == bv
                    &&& Storage::Bf16.finite(av) && Storage::Bf16.finite(bv)
                    &&& abs(Storage::Bf16.decode(av)) <= real_dy(z.x.plan.cs.bound_lhs)
                    &&& abs(Storage::Bf16.decode(bv)) <= real_dy(z.x.plan.cs.bound_rhs)
                    &&& terms(k) == Cut::point(Storage::Bf16.decode(av)).mul(
                        Cut::point(Storage::Bf16.decode(bv)),
                    )
                }
        }),
    ensures
        ({
            let x = z.x;
            let (r, c) = z.coord();
            let v = resolve_bf16_dot(
                dot,
                x.se.rc.l.target_arch,
                (x.se.svc.wgmma_choices)(x.se.c, 0, x.pre.wgmma_ordinal[0], r, c),
            );
            &&& v is Some
            &&& pf_acc_val_ok(
                x.se.rc,
                &x.plan,
                z.step() + 1,
                z.lt,
                z.ai,
                v->Some_0 as int,
                id.add(quantity::sum_cuts(16, terms)),
            )
        }),
{
    hide(contraction_exact_real);
    hide(resolve_bf16_dot);
    hide(Storage::decode);
    let x = z.x;
    let rc = x.se.rc;
    let ac = pf_tc_acc_ctx(&rc.l, &x.plan);
    let a = rc.lay.lhs_buf as int;
    let b = rc.lay.rhs_buf as int;
    let step = z.step();
    let (row, col) = pf_out_coord(rc.lay, rc.ctx0, z.lt, z.ai as nat);
    let batch = Seq::<int>::empty();
    let prev = contraction_exact_real(&rc.inp, a, b, batch, row, col, 16 * step);
    reveal(pf_acc_val_ok);
    assert forall|k: int| #![trigger dot.a[k]] 0 <= k < 16 implies {
        let av = old_bits(&rc.inp, a, batch.push(row).push((16 * step + k as nat) as int));
        let bv = old_bits(&rc.inp, b, batch.push(col).push((16 * step + k as nat) as int));
        &&& dot.a[k] as int == av && dot.b[k] as int == bv
        &&& Storage::Bf16.finite(av) && Storage::Bf16.finite(bv)
        &&& terms(k) == Cut::point(Storage::Bf16.decode(av)).mul(
            Cut::point(Storage::Bf16.decode(bv)),
        )
    } by {
        assert(dot.a[k] as int == old_bits(
            &rc.inp,
            a,
            batch.push(row).push((16 * step + k as nat) as int),
        ));
        assert(dot.b[k] as int == old_bits(
            &rc.inp,
            b,
            batch.push(col).push((16 * step + k as nat) as int),
        ));
    }
    lemma_dot_exact_and_cut(&rc.inp, a, b, batch, row, col, 16 * step, dot, 16, terms);
    let (r, c) = z.coord();
    let choice = (x.se.svc.wgmma_choices)(x.se.c, 0, x.pre.wgmma_ordinal[0], r, c);
    let (word, exact) = lemma_tc_ktile_accum_step(ac, dot, step, prev, terms, choice);
    assert(resolve_bf16_dot(dot, ac.arch, choice) == Some(word));
    assert(exact == contraction_exact_real(&rc.inp, a, b, batch, row, col, 16 * (step + 1)));
}

} // verus!
