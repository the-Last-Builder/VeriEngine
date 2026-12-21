//! Inner-product and producer expression sort proofs for normalized replay.
use super::geometry::*;
use super::program::*;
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

proof fn lemma_base_sorts(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec, locals: Seq<Sort>)
    requires
        ms.valid(s, l),
    ensures
        ({
            let ids = ms.graph@.ids;
            &&& expr_sort(s, 1, locals, &ids.i) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.j) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.key) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.feature_width) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.query_base) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.key_base) == Some(Sort::Int)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let ids = ms.graph@.ids;
    assert(expr_sort(s, 1, locals, &ids.pair) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.time) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.per_group) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.query) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.i) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.j) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.head) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.group) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.group_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.key) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.feature_width) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.query_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.key_base) == Some(Sort::Int));
}

pub(super) proof fn lemma_zero_fold_sort(
    s: &OpSpec,
    rank: int,
    locals: Seq<Sort>,
    id: ValueId,
    step: ValueId,
    end: i64,
)
    requires
        score::zero_fold(s.math.nodes@, id, step, end),
        expr_sort(s, rank, seq![Sort::Int, Sort::Real] + locals, &step) == Some(Sort::Real),
    ensures
        expr_sort(s, rank, locals, &id) == Some(Sort::Real),
{
    if let Some(Expr::Fold { init, lo, hi, .. }) = node_at(s.math.nodes@, id) {
        assert(expr_sort(s, rank, locals, &init) == Some(Sort::Real));
        assert(expr_sort(s, rank, locals, &lo) == Some(Sort::Int));
        assert(expr_sort(s, rank, locals, &hi) == Some(Sort::Int));
    }
}

proof fn lemma_dot_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec, locals: Seq<Sort>)
    requires
        ms.valid(s, l),
    ensures
        expr_sort(s, 1, locals, &ms.graph@.dot) == Some(Sort::Real),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let prod = g.product;
    let p = prod.product;
    let inner = seq![Sort::Int, Sort::Real] + locals;
    lemma_base_sorts(s, l, ms, inner);

    assert(readable_buffer(s, ms.q_buf as int));
    assert(readable_buffer(s, ms.k_buf as int));
    assert(scalar_sort(buffer_dtype_at(s, ms.q_buf as int)) == Sort::Real);
    assert(scalar_sort(buffer_dtype_at(s, ms.k_buf as int)) == Sort::Real);

    assert(inner[0] == Sort::Int && inner[1] == Sort::Real);
    assert(expr_sort(s, 1, inner, &prod.left.feature) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.index) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.lhs) == Some(Sort::Real));

    assert(expr_sort(s, 1, inner, &prod.right.feature) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.index) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.rhs) == Some(Sort::Real));

    assert(expr_sort(s, 1, inner, &p.sum.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.sum.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.sum.step) == Some(Sort::Real));

    lemma_zero_fold_sort(s, 1, locals, g.dot, p.sum.step, r.width);
}

pub(super) proof fn lemma_producer_sort(
    s: &OpSpec,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    locals: Seq<Sort>,
)
    requires
        ms.valid(s, l),
    ensures
        expr_sort(s, 1, locals, &ms.graph@.apps.choice) == Some(Sort::Real),
        expr_sort(s, 1, locals, &ms.graph@.ids.key) == Some(Sort::Int),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    lemma_base_sorts(s, l, ms, locals);
    lemma_dot_sort(s, l, ms, locals);

    assert(expr_sort(s, 1, locals, &g.dimension) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &g.divisor) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.score) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.exp) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.mask) == Some(Sort::Bool));
    assert(expr_sort(s, 1, locals, &a.zero) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.choice) == Some(Sort::Real));
}

} // verus!
