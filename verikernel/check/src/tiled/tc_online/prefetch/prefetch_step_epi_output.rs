//! Final accumulation error and BF16 output bytes for both store paths.
use super::prefetch_inv::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_step_epi_geometry::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::dot_error::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_pair_bytes(h: int) -> Seq<int> {
    seq![h % 256, h / 256]
}

proof fn lemma_pf_pair(h: int)
    requires
        0 <= h < 65536,
    ensures
        le_bytes_to_bits(pf_pair_bytes(h)) == h,
{
    let bs = pf_pair_bytes(h);
    assert(bs.skip(1) =~= seq![h / 256]);
    assert(bs.skip(1).skip(1) =~= Seq::<int>::empty());
    reveal_with_fuel(le_bytes_to_bits, 3);
}

/// Identify the exact expression for a cell and the length of its reduction.
proof fn lemma_pf_reference(rc: PfRingCtx, row: int, col: int)
    requires
        pf_ring_ctx_ok(rc),
        0 <= row < rc.lay.m_val,
        0 <= col < rc.lay.n_val,
    ensures
        ({
            let ev = out_expr_eval(&rc.s, &rc.inp, seq![row, col]);
            &&& ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real
            &&& ev->Real_0.x == contraction_exact_real(
                &rc.inp,
                rc.lay.lhs_buf as int,
                rc.lay.rhs_buf as int,
                seq![],
                row,
                col,
                16 * (4 * pf_num_iters(rc.lay)),
            )
            &&& resolved_policy(&rc.s, rc.lay.out_buf as int) == Some(
                TolerancePolicy::Bounded {
                    abs_tol: rc.cs.abs_tol,
                    rel_tol: rc.cs.rel_tol,
                    scale: rc.cs.scale,
                },
            )
            &&& real_dy(rc.cs.abs_tol) >= 0real && real_dy(rc.cs.rel_tol) >= 0real
        }),
{
    assert(input_valid(&rc.s, &rc.inp)) by {
        reveal(binding);
    }
    reveal(PrefetchLayout::valid);
    let sh = eval_dims(rc.cs.batch_dims@, &rc.inp);
    let pos = seq![row, col];
    assert(sh =~= Seq::<int>::empty());
    assert(inside(sh.push(rc.cs.m_dim.eval(&rc.inp)).push(rc.cs.n_dim.eval(&rc.inp)), pos));
    assert(pos.subrange(0, 0) =~= Seq::<int>::empty());
    assert(64 * pf_num_iters(rc.lay) == rc.lay.k_val);
}

pub(super) open spec fn pf_final_value(rc: PfRingCtx, pos: Shape, w: int, ideal: Cut) -> bool {
    let choices = cvt_rn_bf16_f32(rc.l.target_arch, w);
    &&& Storage::F32.finite(w)
    &&& Storage::Bf16.castable(Storage::F32.decode(w))
    &&& (exists|h: int| #[trigger] choices.allows(h))
    &&& (forall|h: int| #[trigger]
        choices.allows(h) ==> pf_out_cell_ok(rc, pos, pf_pair_bytes(h), ideal))
}

/// Use the full reduction length for every possible BF16 rounding of this word.
proof fn lemma_pf_round(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    pos: Shape,
    w: int,
    ideal: Cut,
    steps: nat,
)
    requires
        rc.lay == plan.lay && rc.cs == plan.cs,
        ({
            let ac = pf_tc_acc_ctx(&rc.l, plan);
            let ev = out_expr_eval(&rc.s, &rc.inp, pos);
            let x = ev->Real_0.x;
            &&& ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real
            &&& ideal == Cut::point(x)
            &&& resolved_policy(&rc.s, rc.lay.out_buf as int) == Some(
                TolerancePolicy::Bounded {
                    abs_tol: rc.cs.abs_tol,
                    rel_tol: rc.cs.rel_tol,
                    scale: rc.cs.scale,
                },
            )
            &&& real_dy(rc.cs.abs_tol) >= 0real && real_dy(rc.cs.rel_tol) >= 0real
            &&& plan.err.sound(
                ac.arch,
                ac.bound_a,
                ac.bound_b,
                ac.out_dtype,
                ac.k_max,
                ac.abs_tol,
                ac.has_scale,
                ac.scale_abs,
            )
            &&& steps <= plan.err.steps_max && Storage::F32.finite(w)
            &&& abs(x) <= (steps as real) * real_dy(plan.err.block_mag)
            &&& abs(Storage::F32.decode(w) - x) <= (steps as real) * real_dy(plan.err.eps_step)
        }),
    ensures
        pf_final_value(rc, pos, w, ideal),
{
    let ac = pf_tc_acc_ctx(&rc.l, plan);
    let ev = out_expr_eval(&rc.s, &rc.inp, pos);
    let x = ev->Real_0.x;
    let bm = real_dy(plan.err.block_mag);
    let es = real_dy(plan.err.eps_step);
    let mc = real_dy(plan.err.mag_cap);
    let omc = real_dy(plan.err.out_mag_cap);
    let ax = abs(x);
    let aw = abs(Storage::F32.decode(w));
    let ad = abs(Storage::F32.decode(w) - x);
    let n = plan.err.steps_max as real;
    assert(ax <= omc && aw <= omc && ad <= n * es) by (nonlinear_arith)
        requires
            0real <= (steps as real) <= n,
            bm >= 0real,
            es >= 0real,
            ax <= (steps as real) * bm,
            ad <= (steps as real) * es,
            n * bm + n * es + bm <= mc,
            1real * mc + 0real <= omc,
            aw <= ax + ad,
    ;
    lemma_dot_output_ok(
        &plan.err,
        ac.arch,
        ac.bound_a,
        ac.bound_b,
        ac.out_dtype,
        ac.k_max,
        ac.abs_tol,
        plan.cs.rel_tol,
        plan.cs.scale,
        ac.has_scale,
        ac.scale_abs,
        w,
        x,
        ev->Real_0.mag,
    );
    assert(ev == Value::Real(Number { x, mag: ev->Real_0.mag, valid: true }));
    assert(quantity::agrees(ev, Some(ideal)));
    assert forall|h: int| #[trigger]
        cvt_rn_bf16_f32(rc.l.target_arch, w).allows(h) implies pf_out_cell_ok(
        rc,
        pos,
        pf_pair_bytes(h),
        ideal,
    ) by {
        assert(Storage::Bf16.finite(h));
        lemma_pf_pair(h);
        reveal(pf_out_cell_ok);
    }
}

pub(super) proof fn lemma_pf_output_value(
    rc: PfRingCtx,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    lines: Seq<FlatPtxLine>,
    g: PrefetchGhost,
    cell: (int, int),
)
    requires
        pf_ring_ctx_ok(rc),
        plan.geo_valid(&rc.s, p, &rc.l, lines),
        rc.lay == plan.lay && rc.cs == plan.cs,
        0 <= cell.0 < rc.lay.num_threads,
        0 <= cell.1 < rc.lay.num_acc(),
        g.acc_steps[cell.1] == 4 * pf_num_iters(rc.lay),
        pf_acc_elem_ok(rc, plan, g, cell.0, cell.1),
    ensures
        ({
            let (t, ai) = cell;
            let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
            pf_final_value(rc, seq![r, c], g.acc_words[t][ai], g.acc_ideals[t][ai])
        }),
{
    let (t, ai) = cell;
    lemma_pf_output_layout(rc);
    lemma_pf_local_coord_injective(rc.lay, t, ai as nat);
    let (r, c) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
    lemma_pf_reference(rc, r, c);
    reveal(PrefetchPlan::geo_valid);
    reveal(pf_acc_val_ok);
    lemma_pf_round(rc, plan, seq![r, c], g.acc_words[t][ai], g.acc_ideals[t][ai], g.acc_steps[ai]);
}

} // verus!
