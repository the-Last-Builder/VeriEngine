//! At a fixed output coordinate the two calls see exactly the query, keys
//! and values used by the unsplit reference, even when pages alias.
use super::initial::*;
use super::merge::Pair;
use super::prefix::*;
use super::row::*;
use super::split_index::*;
use super::statistics::*;
use super::wiring::*;
use super::{inputs, reference};
use verimath_model::opspec::expr::weighted::*;

verus! {

impl Request {
    pub open spec fn whole(self, p: Shape) -> Slice {
        reference::slice(self.inp, p, false)
    }

    pub open spec fn half(self, p: Shape, z: int) -> Slice {
        Slice { row: reference::slice(self.start(), p, false).row, split: true, part: z }
    }

    pub open spec fn pair(self, p: Shape) -> Pair {
        halves(self.whole(p).row.data())
    }

    pub open spec fn cell(self, p: Shape) -> bool {
        self.valid() && inside(Layout::Query.shape(self.rows()), p)
    }
}

proof fn identical(r: Row, t: Row)
    requires
        r.b == t.b,
        r.h == t.h,
        r.i == t.i,
        r.c == t.c,
        r.rows() == t.rows(),
        0 < r.end(),
        forall|b: u32| b < 5 ==> #[trigger] (t.inp.tensors)(b) == (r.inp.tensors)(b),
    ensures
        r.end() == t.end(),
        r.data() == t.data(),
{
    assert((t.inp.tensors)(0) == (r.inp.tensors)(0));
    assert((t.inp.tensors)(1) == (r.inp.tensors)(1));
    assert((t.inp.tensors)(2) == (r.inp.tensors)(2));
    assert((t.inp.tensors)(3) == (r.inp.tensors)(3));
    assert((t.inp.tensors)(4) == (r.inp.tensors)(4));
    assert(r.end() == t.end());
    assert forall|j: int| 0 <= j < r.end() implies #[trigger] r.exact_score(j) == t.exact_score(
        j,
    ) by {
        assert(r.factors(j).left =~= t.factors(j).left);
        assert(r.factors(j).right =~= t.factors(j).right);
    }
    assert forall|j: int| 0 <= j < r.end() implies #[trigger] r.data().scores[j]
        == t.data().scores[j] by {
        assert(r.exact_score(j) == t.exact_score(j));
    }
    assert(r.data().scores =~= t.data().scores);
    assert(r.data().values =~= t.data().values);
}

pub proof fn whole(x: Request, p: Shape)
    requires
        x.cell(p),
    ensures
        1 <= x.rows() <= 128,
        x.whole(p).legal(&x.c.r, Stage::Reference),
        x.whole(p).pos() == p,
        x.pair(p).legal(),
        super::distance::pt(1280real).le(x.pair(p).total().mass),
        x.pair(p).out() == x.whole(p).mean(),
        super::distance::bounded(x.pair(p).out(), 1real),
        denotes(reference::output(&x.c.r, x.inp, p, 0), x.pair(p).out()),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    let s = &x.c.r;
    let k = Stage::Reference;
    let u = x.whole(p);
    assert(dim_assignment_ok(s, &x.inp, 0));
    inputs::axes_for(s, k, x.inp, 5);
    reference::locate(s, k, x.inp, 5, p);
    causal(s, k, u.row);
    ideal(s, k, u.row);
    segment(s, k, u);
    disjoint(u.row.data());
    assert(denotes(u.expression(s, 5), u.result(5)));
}

pub proof fn piece(x: Request, p: Shape, z: int, b: int)
    requires
        x.cell(p),
        0 <= z < 2,
        0 <= b < 3,
    ensures
        x.half(p, z).legal(&x.c.first(), Stage::Parts),
        x.half(p, z).at(5 + b) == source(p, z, b),
        x.half(p, z).result(5 + b) == x.pair(p).item(z, b),
        denotes(
            reference::output(&x.c.first(), x.start(), source(p, z, b), b),
            x.pair(p).item(z, b),
        ),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    whole(x, p);
    begin(x);
    let s = &x.c.first();
    let u = x.half(p, z);
    let r = x.whole(p).row;
    assert(p.len() == 4);
    assert(z == 0 || z == 1);
    causal(&x.c.r, Stage::Reference, r);
    identical(r, u.row);
    segment(s, Stage::Parts, u);
    assert(r.data().active.len() == r.end());
    assert(x.pair(p).part(z) == summary(r.data(), u.lo(), u.hi()));
    assert(denotes(u.expression(s, 5 + b), u.result(5 + b)));
}

} // verus!
