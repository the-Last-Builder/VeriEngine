//! Relate a scheduled register to the exact output expression, the bounded
//! policy, the ideal provenance and the store's F32 representability.
use super::accuracy::*;
use super::distance::*;
use super::domain::*;
use super::materialized::*;
use super::merge::*;
use super::number::*;
use super::ownership::*;
use super::prefix::*;
use super::reference::*;
use super::statistics;
use crate::tiled::tail_gemm::grid::*;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn semantics(s: &OpSpec, k: Stage) -> bool {
    if k is Merge {
        contract(s)
    } else {
        reference(s, k)
    }
}

impl Work {
    pub open spec fn expected(self, b: u32) -> Cut {
        if self.k is Merge {
            pair(self.g.inp, self.x().pos()).out()
        } else {
            self.x().result(b as int)
        }
    }

    pub open spec fn precise(self, b: u32, a: Float) -> bool {
        a.ideal == self.expected(b) && a.tracks(two(self.k.error(b as int) as int))
    }
}

pub proof fn bounded_result(x: Slice, s: &OpSpec, k: Stage, b: int)
    requires
        x.legal(s, k),
        5 <= b < k.count(),
    ensures
        bounded(x.result(b), 2048real),
{
    segment(s, k, x);
    ideal(s, k, x.row);
    if x.split {
        statistics::component(x.row.data(), x.lo(), x.hi());
        lemma_point_order(13real, 2048real);

    } else {
        statistics::attention(x.row.data());
        lemma_point_order(1real, 2048real);
    }
}

pub proof fn acceptable(l: Work, b: u32, a: Float)
    requires
        l.ready(),
        semantics(&l.g.s, l.k),
        l.k.inputs() <= b < l.k.count(),
        l.precise(b, a),
    ensures
        l.g.value(l.dst(b), a.bits, Some(a.ideal)),
{
    locations(l);
    let s = &l.g.s;
    let k = l.k;
    let x = l.x();
    let j = b as int;
    let v = output(s, l.g.inp, x.at(j), j - k.inputs());
    if k is Merge {
        super::coordinates::output_cell(x, k, j);
        super::inputs::axes_for(s, k, l.g.inp, 3);
        evaluation(s, l.g.inp, x.pos());
        stable(pair(l.g.inp, x.pos()));
        lemma_point_order(21real, 2048real);
    } else {
        assert(denotes(x.expression(s, j), x.result(j)));
        bounded_result(x, s, k, j);
    }
    assert(denotes(v, a.ideal));
    policy_bound(v, a.ideal, k.error(j), a.bits);
    storable(v, a.ideal);
    assert(declared(s, k, j));
    assert forall|i: int|
        0 <= i < s.math.outputs@.len() && (#[trigger] s.math.outputs@[i]).target == j implies i == j
        - k.inputs() by {
        assert(declared(s, k, k.inputs() + i));
    }
}

} // verus!
