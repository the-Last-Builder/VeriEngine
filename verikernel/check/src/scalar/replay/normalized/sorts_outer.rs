//! Outer reduction sort proofs and OpSpec validity bridge for normalized replay.
use super::geometry::*;
use super::program::*;
use super::sorts_dot::*;
use super::spec::*;
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::{self, *};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::graph::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::application::grouped::score;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Expr, OpSpec, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_outer_indices_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        ({
            let outer = seq![Sort::Int, Sort::Real];
            let g = ms.graph@;
            let a = g.apps;
            let ids = g.ids;
            &&& expr_sort(s, 1, outer, &ids.width) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &ids.component) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &a.mass_index) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &a.weight_index) == Some(Sort::Int)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    let ids = g.ids;
    let outer = seq![Sort::Int, Sort::Real];
    assert(outer[0] == Sort::Int && outer[1] == Sort::Real);
    assert(expr_sort(s, 1, outer, &ids.output) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.width) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.stride) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.row) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.first) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.mass_local) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.weight_local) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.mass_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.weight_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.component) == Some(Sort::Int));
}

proof fn lemma_outer_steps_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        ({
            let outer = seq![Sort::Int, Sort::Real];
            let a = ms.graph@.apps;
            &&& expr_sort(s, 1, outer, &a.sums.mass.step) == Some(Sort::Real)
            &&& expr_sort(s, 1, outer, &a.sums.numerator.step) == Some(Sort::Real)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    let ids = g.ids;
    let outer = seq![Sort::Int, Sort::Real];
    lemma_outer_indices_sort(s, l, ms);
    lemma_producer_sort(s, l, ms, outer);

    assert(readable_buffer(s, ms.v_buf as int));
    assert(scalar_sort(buffer_dtype_at(s, ms.v_buf as int)) == Sort::Real);
    assert(outer[0] == Sort::Int && outer[1] == Sort::Real);

    assert(expr_sort(s, 1, outer, &a.sums.mass.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.mass.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.mass.step) == Some(Sort::Real));

    assert(expr_sort(s, 1, outer, &ids.key_at) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.value_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.value_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.value) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.weight) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.step) == Some(Sort::Real));
}

proof fn lemma_root_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        output_def_well_formed(s, ms.o_buf, &ms.root),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    lemma_outer_steps_sort(s, l, ms);
    let empty = Seq::<Sort>::empty();
    assert(seq![Sort::Int, Sort::Real] + empty =~= seq![Sort::Int, Sort::Real]);
    lemma_zero_fold_sort(s, 1, empty, g.mass, g.apps.sums.mass.step, r.time);
    lemma_zero_fold_sort(s, 1, empty, g.numerator, g.apps.sums.numerator.step, r.time);
    assert(expr_sort(s, 1, empty, &ms.root) == Some(Sort::Real));
    assert(vector_buffer(&s.domain.buffers@[ms.o_buf as int]));
    assert(output_def_well_formed(s, ms.o_buf, &ms.root));
}

pub(super) proof fn lemma_spec_valid(
    s: &OpSpec,
    l: &CoreLaunch,
    slots: Seq<Option<usize>>,
    ms: &MatchedSpec,
)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        ms.valid(s, l),
    ensures
        spec_valid(s),
{
    lemma_root_sort(s, l, ms);
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        output_def_well_formed(s, o.target, &o.body)
    } by {
        assert(i == 0);
    }
    lemma_indexed_math(s, slots);
    lemma_vector_domain(s);
    lemma_vector_nonempty(s);
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert forall|oi: int|
            #![trigger s.math.outputs@[oi]]
            0 <= oi < s.math.outputs@.len() implies {
            let o = s.math.outputs@[oi];
            if 0 <= o.target < s.domain.buffers@.len() {
                let b = &s.domain.buffers@[o.target as int];
                let sh = buffer_shape(s, &inp, o.target as int);
                positive(sh) && forall|p: Shape|
                    inside(sh, p) ==> reference_value_defined(
                        b.dtype,
                        eval_expr(s, &inp, p, Seq::empty(), &o.body),
                    )
            } else {
                false
            }
        } by {
            assert(oi == 0);
            lemma_vector_shape(s, &inp, ms.o_buf as int);
            let sh = buffer_shape(s, &inp, ms.o_buf as int);
            assert forall|p: Shape| inside(sh, p) implies reference_value_defined(
                Storage::Bf16,
                eval_expr(s, &inp, p, Seq::empty(), &ms.root),
            ) by {
                assert(p.len() == 1 && 0 <= p[0] < ms.geom.heads as int * ms.geom.time as int
                    * 128);
                assert(p =~= seq![p[0]]);
                lemma_output_surjective(ms.geom, l, p[0]);
                let t = ms.geom.thread_of_output(p[0]);
                lemma_row_defined(s, l, ms, &inp, t);
            }
        }
    }
}

} // verus!
