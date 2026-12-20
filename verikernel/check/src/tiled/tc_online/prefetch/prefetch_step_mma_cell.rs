//! Physical and ideal accumulation of one 16-element slice at a warp output cell.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_step_mma_operands::*;
use super::prefetch_step_mma_sites::*;
use crate::model_proofs::fragments::core::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_mma_inv::*;
use crate::tiled::pipeline::cta_mma_sync_cell::*;
use crate::tiled::tc_step::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp;
use verikernel_model::warp::product;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

impl PfMmaCtx {
    #[verifier::opaque]
    pub(super) open spec fn dot(self, row: int, col: int) -> Bf16Dot {
        let ws = mma_warp0_ws(self.pre);
        mma_dot(
            self.se.lines[self.pc() as int]->Inst_inst,
            warp::r_bank(ws.threads),
            warp::f_bank(ws.threads),
            row,
            col,
        )
    }

    #[verifier::opaque]
    pub(super) open spec fn result(self, row: int, col: int) -> Option<u32> {
        resolve_bf16_dot(
            self.dot(row, col),
            self.se.rc.l.target_arch,
            (self.se.svc.mma_choices)(self.se.c, 0, self.pre.mma_ordinal[0], row, col),
        )
    }

    #[verifier::opaque]
    pub(super) open spec fn ideal(self, row: int, col: int) -> Cut {
        product::ideal_dot(
            self.se.lines[self.pc() as int]->Inst_inst,
            mma_warp0_ws(self.pre),
            self.pre.packed_regs.subrange(0, 32),
            row,
            col,
        )
    }
}

#[verifier::opaque]
spec fn input_ok(rc: PfRingCtx, a: int, b: int) -> bool {
    &&& Storage::Bf16.finite(a) && Storage::Bf16.finite(b)
    &&& abs(Storage::Bf16.decode(a)) <= real_dy(rc.cs.bound_lhs)
    &&& abs(Storage::Bf16.decode(b)) <= real_dy(rc.cs.bound_rhs)
}

proof fn lemma_input_bounds(rc: PfRingCtx, row: int, col: int, k: int)
    requires
        pf_ring_ctx_ok(rc),
        0 <= row < rc.lay.m_val,
        0 <= col < rc.lay.n_val,
        0 <= k < rc.lay.k_val,
    ensures
        input_ok(
            rc,
            old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![row, k]),
            old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![col, k]),
        ),
{
    reveal(input_ok);
    reveal(PrefetchLayout::valid);
    assert(input_valid(&rc.s, &rc.inp)) by {
        reveal(binding);
    }
    let cs = rc.cs;
    let bsh = eval_dims(cs.batch_dims@, &rc.inp);
    assert(bsh =~= Seq::<int>::empty());
    let a = seq![row, k];
    let b = seq![col, k];
    assert(inside(bsh.push(cs.m_dim.eval(&rc.inp)).push(cs.k_dim.eval(&rc.inp)), a));
    assert(inside(bsh.push(cs.n_dim.eval(&rc.inp)).push(cs.k_dim.eval(&rc.inp)), b));
    assert(input_ok(
        rc,
        tensor_bits(&rc.inp, cs.lhs_buf as int, a),
        tensor_bits(&rc.inp, cs.rhs_buf as int, b),
    ));
}

proof fn lemma_coordinates(lay: PrefetchLayout, i: int, row: int, col: int, k: int)
    requires
        !lay.is_tma_epi(),
        lay.tile_m == 32,
        lay.tile_n == 32,
        0 <= i < 32,
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
    ensures
        ({
            let (t, j) = cd_slot(row, col);
            let (r, c) = pf_acc_local_coord(lay, t, (4 * (i % 8) + j) as nat);
            let (ta, ja, ha) = a_slot(row, k);
            let (tb, jb, hb) = b_slot(k, col);
            &&& r == 16 * ((i % 8) / 4) + row && c == 8 * (i % 4) + col
            &&& 8 * (ja % 2) + ta / 4 == row
            &&& 8 * (ja / 2) + 2 * (ta % 4) + ha == k
            &&& 16 * ((i % 4) / 2) + 8 * ((2 * jb + i % 2) % 2) + tb / 4 == 8 * (i % 4) + col
            &&& 8 * ((2 * jb + i % 2) / 2) + 2 * (tb % 4) + hb == k
        }),
{
    let (t, j) = cd_slot(row, col);
    lemma_fragment_coverage(row, col, k);
    let (tb, jb, hb) = b_slot(k, col);
    assert((2 * jb + i % 2) / 2 == jb && (2 * jb + i % 2) % 2 == i % 2);
    assert(2 * ((i % 4) / 2) + i % 2 == i % 4);
    assert((i % 8) % 4 == i % 4);
    assert(0 <= j < 4);
    assert((4 * (i % 8) + j) / 4 == i % 8);
    assert((4 * (i % 8) + j) % 4 == j);
}

proof fn lemma_positions(x: PfMmaCtx, plan: &PrefetchPlan, i: int, row: int, col: int, k: int)
    requires
        x.ready(plan),
        0 <= i < 32,
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
    ensures
        ({
            let rc = x.se.rc;
            let (t, j) = cd_slot(row, col);
            let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, (4 * (i % 8) + j) as nat);
            let (ta, ja, ha) = a_slot(row, k);
            let (tb, jb, hb) = b_slot(k, col);
            let kk = 64 * x.g.ring.cons_k + 16 * (i / 8) + k;
            let a = old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![r, kk]);
            let b = old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![c, kk]);
            &&& pf_ld_frag_cell(rc, x.g.ring.cons_k, i / 8, (i % 8) / 4, ta, ja, ha) == (
                a,
                Cut::point(Storage::Bf16.decode(a)),
            )
            &&& pf_ld_frag_cell(rc, x.g.ring.cons_k, i / 8, 2 + (i % 4) / 2, tb, 2 * jb + i % 2, hb)
                == (b, Cut::point(Storage::Bf16.decode(b)))
            &&& input_ok(rc, a, b)
        }),
{
    let rc = x.se.rc;
    let (t, j) = cd_slot(row, col);
    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, (4 * (i % 8) + j) as nat);
    let kk = 64 * x.g.ring.cons_k + 16 * (i / 8) + k;
    let (ta, ja, ha) = a_slot(row, k);
    let (tb, jb, hb) = b_slot(k, col);
    lemma_coordinates(rc.lay, i, row, col, k);
    assert(r == (rc.ctx0.coords.cta_y as int) * 32 + 16 * ((i % 8) / 4) + row);
    assert(c == (rc.ctx0.coords.cta_x as int) * 32 + 8 * (i % 4) + col);
    assert(0 <= r < rc.lay.m_val && 0 <= c < rc.lay.n_val && 0 <= kk < rc.lay.k_val);
    lemma_input_bounds(rc, r, c, kk);
    assert(((i % 8) / 4) % 2 == (i % 8) / 4);
    assert((2 + (i % 4) / 2) % 2 == (i % 4) / 2);
    assert(8 * (ja % 2) + ta / 4 == row);
    assert(8 * (ja / 2) + 2 * (ta % 4) + ha == k);
    assert(16 * ((i % 4) / 2) + 8 * ((2 * jb + i % 2) % 2) + tb / 4 == 8 * (i % 4) + col);
    assert(8 * ((2 * jb + i % 2) / 2) + 2 * (tb % 4) + hb == k);
}

proof fn lemma_product(x: PfMmaCtx, plan: &PrefetchPlan, i: int, row: int, col: int, k: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= row < 16,
        0 <= col < 8,
        0 <= k < 16,
    ensures
        ({
            let rc = x.se.rc;
            let (t, j) = cd_slot(row, col);
            let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, (4 * (i % 8) + j) as nat);
            let kk = 64 * x.g.ring.cons_k + 16 * (i / 8) + k;
            let a = old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![r, kk]);
            let b = old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![c, kk]);
            let dot = x.dot(row, col);
            &&& dot.a[k] as int == a && dot.b[k] as int == b && input_ok(rc, a, b)
            &&& product::ideal_product(
                x.se.lines[x.pc() as int]->Inst_inst,
                x.pre.packed_regs.subrange(0, 32),
                row,
                col,
                k,
            ) == Cut::point(Storage::Bf16.decode(a)).mul(Cut::point(Storage::Bf16.decode(b)))
        }),
{
    let (ta, ja, ha) = a_slot(row, k);
    let (tb, jb, hb) = b_slot(k, col);
    lemma_ab(x, plan, i, ta, ja, ha);
    lemma_ab(x, plan, i, tb, jb, hb);
    lemma_positions(x, plan, i, row, col, k);
    reveal(PfMmaCtx::dot);
}

proof fn lemma_dot_inputs(x: PfMmaCtx, plan: &PrefetchPlan, i: int, row: int, col: int)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= row < 16,
        0 <= col < 8,
    ensures
        ({
            let rc = x.se.rc;
            let (t, j) = cd_slot(row, col);
            let ai = 4 * (i % 8) + j;
            let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
            let step = 4 * x.g.ring.cons_k + (i / 8) as nat;
            let dot = x.dot(row, col);
            let ws = mma_warp0_ws(x.pre);
            let inst = x.se.lines[x.pc() as int]->Inst_inst;
            &&& dot.a.len() == 16 && dot.b.len() == 16
            &&& dot.c as int == x.g.acc_words[t][ai]
            &&& ideal_reg(ws.threads[t], ws.ideals[t], inst->MmaSyncBf16M16N8K16_c_f4[j]) == Some(
                x.g.acc_ideals[t][ai],
            )
            &&& pf_acc_val_ok(rc, plan, step, t, ai, dot.c as int, x.g.acc_ideals[t][ai])
            &&& forall|k: int|
                #![trigger dot.a[k]]
                #![trigger dot.b[k]]
                0 <= k < 16 ==> {
                    let a = old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![r, 16 * step + k]);
                    let b = old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![c, 16 * step + k]);
                    &&& dot.a[k] as int == a && dot.b[k] as int == b && input_ok(rc, a, b)
                    &&& product::ideal_product(inst, x.pre.packed_regs.subrange(0, 32), row, col, k)
                        == Cut::point(Storage::Bf16.decode(a)).mul(
                        Cut::point(Storage::Bf16.decode(b)),
                    )
                }
        }),
{
    let rc = x.se.rc;
    let (t, j) = cd_slot(row, col);
    reveal(PfMmaCtx::dot);
    lemma_c(x, plan, i, t, j);
    let ai = 4 * (i % 8) + j;
    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
    let step = 4 * x.g.ring.cons_k + (i / 8) as nat;
    assert(x.g.acc_steps[ai] == step);
    let dot = x.dot(row, col);
    let inst = x.se.lines[x.pc() as int]->Inst_inst;
    assert forall|k: int| #![trigger dot.a[k]] #![trigger dot.b[k]] 0 <= k < 16 implies {
        let a = old_bits(&rc.inp, rc.lay.lhs_buf as int, seq![r, 16 * step + k]);
        let b = old_bits(&rc.inp, rc.lay.rhs_buf as int, seq![c, 16 * step + k]);
        &&& dot.a[k] as int == a && dot.b[k] as int == b && input_ok(rc, a, b)
        &&& product::ideal_product(inst, x.pre.packed_regs.subrange(0, 32), row, col, k)
            == Cut::point(Storage::Bf16.decode(a)).mul(Cut::point(Storage::Bf16.decode(b)))
    } by {
        lemma_product(x, plan, i, row, col, k);
    }
}

pub(super) open spec fn pf_cell_result(
    x: PfMmaCtx,
    plan: &PrefetchPlan,
    i: int,
    row: int,
    col: int,
) -> bool {
    let (t, j) = cd_slot(row, col);
    let step = 4 * x.g.ring.cons_k + (i / 8) as nat;
    &&& x.result(row, col) is Some
    &&& pf_acc_val_ok(
        x.se.rc,
        plan,
        step + 1,
        t,
        4 * (i % 8) + j,
        x.result(row, col)->Some_0 as int,
        x.ideal(row, col),
    )
}

pub(super) proof fn lemma_cell(
    x: PfMmaCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    i: int,
    row: int,
    col: int,
)
    requires
        x.ready(plan),
        pf_sync_at(x, plan, i),
        0 <= row < 16,
        0 <= col < 8,
        pf_plan_valid(plan, &x.se.rc.s, p, &x.se.rc.l, x.se.lines),
    ensures
        pf_cell_result(x, plan, i, row, col),
{
    let rc = x.se.rc;
    let (t, j) = cd_slot(row, col);
    let ai = 4 * (i % 8) + j;
    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
    let step = 4 * x.g.ring.cons_k + (i / 8) as nat;
    let dot = x.dot(row, col);
    let inst = x.se.lines[x.pc() as int]->Inst_inst;
    let packed = x.pre.packed_regs.subrange(0, 32);
    let prod = |k: int| product::ideal_product(inst, packed, row, col, k);
    let prev = contraction_exact_real(
        &rc.inp,
        rc.lay.lhs_buf as int,
        rc.lay.rhs_buf as int,
        seq![],
        r,
        c,
        16 * step,
    );
    let ac = pf_tc_acc_ctx(&rc.l, plan);
    assert(ac.sound() && step < ac.err.steps_max) by {
        reveal(PrefetchPlan::geo_valid);
    }
    lemma_dot_inputs(x, plan, i, row, col);
    reveal(input_ok);
    reveal(pf_acc_val_ok);
    let choice = (x.se.svc.mma_choices)(x.se.c, 0, x.pre.mma_ordinal[0], row, col);
    assert forall|k: int| #![trigger dot.a[k]] 0 <= k < 16 implies {
        let pa = Seq::<int>::empty().push(r).push((16 * step + k as nat) as int);
        let pb = Seq::<int>::empty().push(c).push((16 * step + k as nat) as int);
        let a = old_bits(&rc.inp, rc.lay.lhs_buf as int, pa);
        let b = old_bits(&rc.inp, rc.lay.rhs_buf as int, pb);
        &&& dot.a[k] as int == a && dot.b[k] as int == b
        &&& Storage::Bf16.finite(a) && Storage::Bf16.finite(b)
        &&& prod(k) == Cut::point(Storage::Bf16.decode(a)).mul(Cut::point(Storage::Bf16.decode(b)))
    } by {
        assert(seq![r, 16 * step + k] =~= Seq::<int>::empty().push(r).push(
            (16 * step + k as nat) as int,
        ));
        assert(seq![c, 16 * step + k] =~= Seq::<int>::empty().push(c).push(
            (16 * step + k as nat) as int,
        ));
    }
    lemma_dot_exact_and_cut(
        &rc.inp,
        rc.lay.lhs_buf as int,
        rc.lay.rhs_buf as int,
        seq![],
        r,
        c,
        16 * step,
        dot,
        16,
        prod,
    );
    let (word, exact) = lemma_tc_ktile_accum_step(ac, dot, step, prev, prod, choice);
    reveal(PfMmaCtx::result);
    reveal(PfMmaCtx::ideal);
    assert(x.result(row, col) == Some(word));
    assert(x.ideal(row, col) == Cut::point(exact));
}

} // verus!
