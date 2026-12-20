//! Ideal reduction-step soundness lemma for abstract summation.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::lemmas::*;
use super::spec::*;
use super::sum_concrete::*;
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

pub(super) proof fn lemma_eval_steps_abs_sum_ideal(
    s: &OpSpec,
    cdims: spec_fn(u32) -> int,
    csc: spec_fn(u32) -> int,
    ideal_bufs: spec_fn(u32) -> IdealTensor,
    coords: Seq<int>,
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
            i <= k < hi ==> abs_val_ideal_sound(
                AbsVal::Real(b),
                eval_node_ideal(
                    s,
                    s.math.nodes@,
                    cdims,
                    csc,
                    ideal_bufs,
                    coords,
                    seq![Value::Int(k)] + li,
                    &body,
                ),
            ),
    ensures
        exists|res_c: Value| #[trigger]
            abs_sum_scaled(
                b,
                n_so_far + (hi - i),
                res_c,
                eval_steps_ideal(
                    s,
                    s.math.nodes@,
                    cdims,
                    csc,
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
    if i >= hi {
        let res_i = eval_steps_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        );
        assert(abs_sum_scaled(b, n_so_far + (hi - i), acc_c, res_i));
    } else {
        let ti = eval_node_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            seq![Value::Int(i)] + li,
            &body,
        );
        let tc = lemma_extract_abs_real_witness(b, ti);
        lemma_abs_val_valid(AbsVal::Real(b), tc, ti);
        lemma_abs_sum_step_add(b, n_so_far, acc_c, acc_i, tc, ti);
        let next_c = combine_reduce(ReduceKind::Sum, acc_c, tc);
        let next_i = combine_reduce(ReduceKind::Sum, acc_i, ti);
        lemma_abs_sum_scaled_valid(b, n_so_far + 1, next_c, next_i);
        lemma_eval_steps_abs_sum_ideal(
            s,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            body,
            i + 1,
            hi,
            n_so_far + 1,
            next_c,
            next_i,
            b,
        );
        let res_i = eval_steps_ideal(
            s,
            s.math.nodes@,
            cdims,
            csc,
            ideal_bufs,
            coords,
            li,
            Some(ReduceKind::Sum),
            body,
            i,
            hi,
            acc_i,
        );
        let rc = choose|rc: Value| #[trigger]
            abs_sum_scaled(b, (n_so_far + 1) + (hi - (i + 1)), rc, res_i);
        assert(abs_sum_scaled(b, n_so_far + (hi - i), rc, res_i));
    }
}

} // verus!
