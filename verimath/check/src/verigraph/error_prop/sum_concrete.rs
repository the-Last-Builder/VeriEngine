//! Concrete reduction-step soundness lemmas for abstract summation.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_abs_sum_step_add(
    b: AbsReal,
    n: int,
    acc_c: Value,
    acc_i: Value,
    tc: Value,
    ti: Value,
)
    requires
        n >= 1,
        abs_sum_scaled(b, n, acc_c, acc_i),
        abs_real_sound(b, tc, ti),
    ensures
        abs_sum_scaled(
            b,
            n + 1,
            combine_reduce(ReduceKind::Sum, acc_c, tc),
            combine_reduce(ReduceKind::Sum, acc_i, ti),
        ),
{
    let qac = Quantity::read(acc_c)->Some_0;
    let qai = Quantity::read(acc_i)->Some_0;
    let qtc = Quantity::read(tc)->Some_0;
    let qti = Quantity::read(ti)->Some_0;
    agreement::lemma_binary(BinaryOp::Add, acc_c, tc);
    agreement::lemma_binary(BinaryOp::Add, acc_i, ti);
    let qc = Quantity { x: qac.x.add(qtc.x), mag: qac.mag.add(qtc.mag) };
    let qi = Quantity { x: qai.x.add(qti.x), mag: qai.mag.add(qti.mag) };
    lemma_add(qac.x, qtc.x);
    lemma_add(qac.mag, qtc.mag);
    lemma_add(qai.x, qti.x);
    lemma_add(qai.mag, qti.mag);
    lemma_abs(qac.x);
    lemma_abs(qtc.x);
    lemma_abs(qai.x);
    lemma_abs(qti.x);
    lemma_cut_abs_triangle(qac.x, qtc.x);
    lemma_cut_abs_triangle(qai.x, qti.x);
    lemma_add_order(qac.x.abs(), qac.mag, qtc.x.abs());
    lemma_add_order(qtc.x.abs(), qtc.mag, qac.mag);
    lemma_add(qtc.x.abs(), qac.mag);
    lemma_add(qtc.mag, qac.mag);
    lemma_add_order(qai.x.abs(), qai.mag, qti.x.abs());
    lemma_add_order(qti.x.abs(), qti.mag, qai.mag);
    lemma_add(qti.x.abs(), qai.mag);
    lemma_add(qti.mag, qai.mag);
    quantity_proofs::lemma_value(qc);
    quantity_proofs::lemma_value(qi);
    let nr = n as real;
    let n1r = (n + 1) as real;
    let lo = real_dy(b.env.ideal_lo);
    let hi = real_dy(b.env.ideal_hi);
    let mh = real_dy(b.env.mag_hi);
    let cmh = real_dy(b.conc_mag_hi);
    let err = real_dy(b.env.max_abs_err);
    assert(nr * lo + lo == n1r * lo && nr * hi + hi == n1r * hi && nr * mh + mh == n1r * mh && nr
        * cmh + cmh == n1r * cmh && nr * err + err == n1r * err) by (nonlinear_arith)
        requires
            n1r == nr + 1real,
    ;
    lemma_cut_in_range_iff(qai.x, nr * lo, nr * hi);
    lemma_cut_in_range_iff(qti.x, lo, hi);
    cut_proofs::lemma_point(nr * lo);
    cut_proofs::lemma_point(lo);
    cut_proofs::lemma_point(nr * hi);
    cut_proofs::lemma_point(hi);
    cut_proofs::lemma_point(n1r * lo);
    cut_proofs::lemma_point(n1r * hi);
    lemma_add_order(Cut::point(nr * lo), qai.x, Cut::point(lo));
    lemma_add_order(Cut::point(lo), qti.x, qai.x);
    lemma_add(Cut::point(lo), qai.x);
    lemma_add(qti.x, qai.x);
    lemma_add_points(nr * lo, lo);
    lemma_add_order(qai.x, Cut::point(nr * hi), qti.x);
    lemma_add_order(qti.x, Cut::point(hi), Cut::point(nr * hi));
    lemma_add(qti.x, Cut::point(nr * hi));
    lemma_add(Cut::point(hi), Cut::point(nr * hi));
    lemma_add_points(nr * hi, hi);
    lemma_cut_in_range_iff(qi.x, n1r * lo, n1r * hi);
    lemma_cut_in_range_iff(qti.mag, 0real, mh);
    cut_proofs::lemma_point(nr * mh);
    cut_proofs::lemma_point(mh);
    lemma_add_order(qai.mag, Cut::point(nr * mh), qti.mag);
    lemma_add_order(qti.mag, Cut::point(mh), Cut::point(nr * mh));
    lemma_add(qti.mag, Cut::point(nr * mh));
    lemma_add(Cut::point(mh), Cut::point(nr * mh));
    lemma_add_points(nr * mh, mh);
    cut_proofs::lemma_point(nr * cmh);
    cut_proofs::lemma_point(cmh);
    lemma_add_order(qac.mag, Cut::point(nr * cmh), qtc.mag);
    lemma_add_order(qtc.mag, Cut::point(cmh), Cut::point(nr * cmh));
    lemma_add(qtc.mag, Cut::point(nr * cmh));
    lemma_add(Cut::point(cmh), Cut::point(nr * cmh));
    lemma_add_points(nr * cmh, cmh);
    lemma_neg(qai.x);
    lemma_neg(qti.x);
    lemma_add(qai.x.neg(), qti.x.neg());
    lemma_neg_add(qai.x, qti.x);
    lemma_sub(qac.x, qai.x);
    lemma_sub(qtc.x, qti.x);
    lemma_add_assoc(qac.x, qtc.x, qai.x.neg().add(qti.x.neg()));
    lemma_add_assoc(qtc.x, qai.x.neg(), qti.x.neg());
    lemma_add(qtc.x, qai.x.neg());
    lemma_add_assoc(qai.x.neg(), qtc.x, qti.x.neg());
    lemma_add_assoc(qac.x, qai.x.neg(), qtc.x.add(qti.x.neg()));
    assert(qc.x.sub(qi.x) == qac.x.sub(qai.x).add(qtc.x.sub(qti.x)));
    lemma_cut_abs_triangle(qac.x.sub(qai.x), qtc.x.sub(qti.x));
    lemma_abs(qac.x.sub(qai.x));
    lemma_abs(qtc.x.sub(qti.x));
    cut_proofs::lemma_point(nr * err);
    cut_proofs::lemma_point(err);
    lemma_add_order(qac.x.sub(qai.x).abs(), Cut::point(nr * err), qtc.x.sub(qti.x).abs());
    lemma_add_order(qtc.x.sub(qti.x).abs(), Cut::point(err), Cut::point(nr * err));
    lemma_add(qtc.x.sub(qti.x).abs(), Cut::point(nr * err));
    lemma_add(Cut::point(err), Cut::point(nr * err));
    lemma_add_points(nr * err, err);
}

pub(super) proof fn lemma_eval_steps_abs_sum(
    s: &OpSpec,
    cinp: &InputState,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
    lc: Seq<Value>,
    li: Seq<Value>,
    body: ValueId,
    i: int,
    hi: int,
    n_so_far: int,
    acc_c: Value,
    acc_i: Value,
    b: AbsReal,
)
    requires
        i <= hi,
        n_so_far >= 1,
        abs_sum_scaled(b, n_so_far, acc_c, acc_i),
        forall|k: int|
            i <= k < hi ==> abs_real_sound(
                b,
                eval_node(s, s.math.nodes@, cinp, coords, seq![Value::Int(k)] + lc, &body),
                eval_node_ideal(
                    s,
                    s.math.nodes@,
                    cinp.dims,
                    cinp.scalar_bits,
                    ideal_bufs,
                    coords,
                    seq![Value::Int(k)] + li,
                    &body,
                ),
            ),
    ensures
        abs_sum_scaled(
            b,
            n_so_far + (hi - i),
            eval_steps(
                s,
                s.math.nodes@,
                cinp,
                coords,
                lc,
                Some(ReduceKind::Sum),
                body,
                i,
                hi,
                acc_c,
            ),
            eval_steps_ideal(
                s,
                s.math.nodes@,
                cinp.dims,
                cinp.scalar_bits,
                ideal_bufs,
                coords,
                li,
                Some(ReduceKind::Sum),
                body,
                i,
                hi,
                acc_i,
            ),
        ),
    decreases
            if hi > i {
                hi - i
            } else {
                0int
            },
{
    if i < hi {
        let tc = eval_node(s, s.math.nodes@, cinp, coords, seq![Value::Int(i)] + lc, &body);
        let ti = eval_node_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            seq![Value::Int(i)] + li,
            &body,
        );
        assert(abs_real_sound(b, tc, ti));
        lemma_abs_val_valid(AbsVal::Real(b), tc, ti);
        lemma_abs_sum_step_add(b, n_so_far, acc_c, acc_i, tc, ti);
        let next_c = combine_reduce(ReduceKind::Sum, acc_c, tc);
        let next_i = combine_reduce(ReduceKind::Sum, acc_i, ti);
        lemma_abs_sum_scaled_valid(b, n_so_far + 1, next_c, next_i);
        assert(eval_steps(
            s,
            s.math.nodes@,
            cinp,
            coords,
            lc,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_c,
        ) == eval_steps(
            s,
            s.math.nodes@,
            cinp,
            coords,
            lc,
            Some(ReduceKind::Sum),
            body,
            i + 1,
            hi,
            next_c,
        ));
        assert(eval_steps_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        ) == eval_steps_ideal(
            s,
            s.math.nodes@,
            cinp.dims,
            cinp.scalar_bits,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i + 1,
            hi,
            next_i,
        ));
        lemma_eval_steps_abs_sum(
            s,
            cinp,
            ideal_bufs,
            coords,
            lc,
            li,
            body,
            i + 1,
            hi,
            n_so_far + 1,
            next_c,
            next_i,
            b,
        );
    }
}

} // verus!
