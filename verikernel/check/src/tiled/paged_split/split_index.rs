//! Recover the two leading split coordinates from a single output position.
use super::distance::*;
use super::domain::*;
use super::inputs;
use super::layout::*;
use super::merge::*;
use super::nodes::*;
use crate::tiled::contraction_eval;
use crate::tiled::tc_online::spec_nd_index;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn source(p: Shape, z: int, b: int) -> Shape {
    let stat = seq![z, p[0], p[1], p[2]];
    if b == 0 {
        stat.push(p[3])
    } else {
        stat
    }
}

pub open spec fn index(p: Shape, m: int, z: int, b: int) -> int {
    let i = ((z * 2 + p[0]) * 4 + p[1]) * m + p[2];
    if b == 0 {
        i * 128 + p[3]
    } else {
        i
    }
}

pub proof fn inside_source(p: Shape, m: int, z: int, b: int)
    requires
        1 <= m <= 128,
        inside(Layout::Query.shape(m), p),
        0 <= z < 2,
        0 <= b < 3,
    ensures
        ({
            let q = source(p, z, b);
            let sh = Stage::Merge.layout(b).shape(m);
            &&& inside(sh, q)
            &&& contraction_eval::horner_flat(sh, q) == index(p, m, z, b)
        }),
{
    let t = source(p, z, 1);
    let u = Layout::Stats.shape(m);
    assert(0 <= p[0] < 2 && 0 <= p[1] < 4 && 0 <= p[2] < m && 0 <= p[3] < 128);
    spec_nd_index::lemma_horner_4d(2, 2, 4, m, t);
    if b == 0 {
        let q = source(p, z, b);
        let sh = Layout::Partial.shape(m);
        assert(q.drop_last() =~= t);
        assert(sh.drop_last() =~= u);
        assert(q.last() == p[3] && sh.last() == 128);
        assert forall|i: int| #![trigger q[i]] 0 <= i < 5 implies 0 <= q[i] < sh[i] by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
        }
    }
}

impl Pair {
    pub open spec fn part(self, z: int) -> Partial {
        if z == 0 {
            self.a
        } else {
            self.b
        }
    }

    pub open spec fn item(self, z: int, b: int) -> Cut {
        let a = self.part(z);
        if b == 0 {
            a.sum.numerator
        } else if b == 1 {
            a.peak
        } else {
            a.sum.mass
        }
    }
}

pub ghost struct Instance {
    pub frame: Frame,
    pub pair: Pair,
}

impl Instance {
    pub open spec fn valid(self, s: &OpSpec) -> bool {
        let a = self.frame.arg;
        let m = (a.inp.dims)(0);
        &&& Stage::Merge.declares(s)
        &&& self.pair.legal()
        &&& 1 <= m <= 128 && inside(Layout::Query.shape(m), a.pos)
        &&& forall|b: u32|
            b < 3 ==> {
                let t = #[trigger] self.frame.tensor(s, b);
                &&& t.defined && t.dims == Stage::Merge.layout(b as int).shape(m)
                &&& forall|z: int|
                    0 <= z < 2 ==> denotes(
                        #[trigger] (t.at)(source(a.pos, z, b as int)),
                        self.pair.item(z, b as int),
                    )
            }
    }
}

fn statistic(s: &OpSpec, v: ValueId, z: i64) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|e: Frame|
            e.arg.pos.len() == 4 ==> #[trigger] e.eval(s, v) == Value::Int(
                index(e.arg.pos, (e.arg.inp.dims)(0), z as int, 1),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some((r, i)) = axis(s, v, 0) else {
        return false;
    };
    let Some((u, h)) = axis(s, r, 4) else {
        return false;
    };
    let Some((w, b)) = axis(s, u, 2) else {
        return false;
    };
    if !integer(s, w, z) || !coord_node(s, b, 0) || !coord_node(s, h, 1) || !coord_node(s, i, 2) {
        return false;
    }
    proof {
        assert forall|e: Frame| e.arg.pos.len() == 4 implies #[trigger] e.eval(s, v) == Value::Int(
            index(e.arg.pos, (e.arg.inp.dims)(0), z as int, 1),
        ) by {
            assert(e.eval(s, w) is Int && e.eval(s, b) is Int);
            assert(e.eval(s, u) is Int && e.eval(s, h) is Int);
            assert(e.eval(s, r) is Int && e.eval(s, i) is Int);
        }
    }
    true
}

fn coordinate(s: &OpSpec, v: ValueId, z: i64, b: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|e: Frame|
            e.arg.pos.len() == 4 ==> #[trigger] e.eval(s, v) == Value::Int(
                index(e.arg.pos, (e.arg.inp.dims)(0), z as int, b as int),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    if b != 0 {
        return statistic(s, v, z);
    }
    let Some((r, c)) = axis(s, v, 128) else {
        return false;
    };
    if !statistic(s, r, z) || !coord_node(s, c, 3) {
        return false;
    }
    proof {
        assert forall|e: Frame| e.arg.pos.len() == 4 implies #[trigger] e.eval(s, v) == Value::Int(
            index(e.arg.pos, (e.arg.inp.dims)(0), z as int, b as int),
        ) by {
            assert(e.eval(s, r) is Int && e.eval(s, c) is Int);
        }
    }
    true
}

pub(super) fn operand(s: &OpSpec, v: ValueId, z: i64, b: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        0 <= z < 2,
        b < 3,
    ensures
        ok ==> forall|u: Instance|
            u.valid(s) ==> denotes(#[trigger] u.frame.eval(s, v), u.pair.item(z as int, b as int)),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some(idx) = read_node(s, v, b) else {
        return false;
    };
    if !coordinate(s, idx, z, b) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            u.pair.item(z as int, b as int),
        ) by {
            let e = u.frame;
            let a = e.arg;
            let p = source(a.pos, z as int, b as int);
            inputs::axes_for(s, Stage::Merge, a.inp, b as int);
            inside_source(a.pos, (a.inp.dims)(0), z as int, b as int);
            assert(e.tensor(s, b).defined);
            at_coord(s, e, v, b, idx, p);
            assert(denotes((e.tensor(s, b).at)(p), u.pair.item(z as int, b as int)));
        }
    }
    true
}

} // verus!
