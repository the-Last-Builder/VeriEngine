//! Output semantics at an arbitrary legal causal row. The peak and mass
//! have no feature dimension. Their expression must work at any column.
use super::accuracy;
use super::check::*;
use super::distance::*;
use super::domain::*;
use super::folding::*;
use super::inputs;
use super::nodes::*;
use super::position::*;
use super::prefix::*;
use super::row::*;
use super::statistics;
use super::terms::*;
use super::values;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn output(s: &OpSpec, inp: InputState, p: Shape, i: int) -> Value {
    eval_expr(s, &inp, p, seq![], &s.math.outputs@[i].body)
}

impl Slice {
    pub open spec fn at(self, b: int) -> Shape {
        if b <= 5 {
            self.pos()
        } else {
            self.stat()
        }
    }

    pub open spec fn result(self, b: int) -> Cut {
        if !self.split {
            self.mean()
        } else if b == 5 {
            self.fold(self.hi()).numerator
        } else if b == 6 {
            self.peak(self.hi())
        } else {
            self.fold(self.hi()).mass
        }
    }

    pub open spec fn expression(self, s: &OpSpec, b: int) -> Value {
        output(s, self.row.inp, self.at(b), b - 5)
    }
}

pub open spec fn reference(s: &OpSpec, k: Stage) -> bool {
    &&& !(k is Merge) && k.declares(s) && well_formed(s)
    &&& k is Reference ==> forall|x: Slice|
        x.legal(s, k) ==> values::magnitude(#[trigger] x.expression(s, 5)).le(pt(1real))
    &&& forall|x: Slice, b: int|
        x.legal(s, k) && 5 <= b < k.count() ==> denotes(#[trigger] x.expression(s, b), x.result(b))
}

pub open spec fn normalized(v: Value, x: Cut) -> bool {
    denotes(v, x) && values::magnitude(v).le(pt(1real))
}

fn direct(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        !(k is Merge),
        !(k is Parts),
    ensures
        ok ==> forall|x: Slice|
            x.legal(s, k) ==> normalized(
                #[trigger] eval_expr(s, &x.row.inp, x.pos(), seq![], &v),
                x.mean(),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(Expr::Binary { binary_op: BinaryOp::Div, lhs: a, rhs: b }) = node(
        &s.math.nodes,
        v,
    ) else {
        return false;
    };
    if !total(s, k, a, Field::Numerator) || !total(s, k, b, Field::Mass) {
        return false;
    }
    proof {
        assert forall|x: Slice| x.legal(s, k) implies normalized(
            #[trigger] eval_expr(s, &x.row.inp, x.pos(), seq![], &v),
            x.mean(),
        ) by {
            let t = At { x, pos: x.pos(), locals: seq![] };
            segment(s, k, x);
            ideal(s, k, x.row);
            statistics::attention(x.row.data());
            let p = x.row.data().fold(0, x.hi(), pt(0real));
            apply(s, t.frame(), v, BinaryOp::Div, a, b);
            values::divide(t.eval(s, a), t.eval(s, b), p.numerator, p.mass);
        }
    }
    true
}

fn recognize(s: &OpSpec, k: Stage) -> (ok: bool)
    requires
        !(k is Merge),
        k.declares(s),
        well_formed(s),
    ensures
        ok ==> reference(s, k),
{
    let o = &s.math.outputs;
    if matches!(k,Stage::Parts) {
        if !total(s, k, o[0].body, Field::Numerator) || !maximum(s, k, o[1].body) || !total(
            s,
            k,
            o[2].body,
            Field::Mass,
        ) {
            return false;
        }
        proof {
            assert forall|x: Slice, b: int| x.legal(s, k) && 5 <= b < k.count() implies denotes(
                #[trigger] x.expression(s, b),
                x.result(b),
            ) by {
                let t = At { x, pos: x.at(b), locals: seq![] };
                if b == 5 {
                    assert(denotes(t.eval(s, o@[0].body), Field::Numerator.prefix(x, x.hi())));
                } else if b == 6 {
                    assert(denotes(t.eval(s, o@[1].body), Field::Peak.prefix(x, x.hi())));
                } else {
                    assert(denotes(t.eval(s, o@[2].body), Field::Mass.prefix(x, x.hi())));
                }
            }
        }
    } else if !direct(s, k, o[0].body) {
        return false;
    } else {
        proof {
            assert forall|x: Slice| x.legal(s, k) implies values::magnitude(
                #[trigger] x.expression(s, 5),
            ).le(pt(1real)) by {
                assert(normalized(
                    eval_expr(s, &x.row.inp, x.pos(), seq![], &o@[0].body),
                    x.mean(),
                ));
            }
            assert forall|x: Slice, b: int| x.legal(s, k) && 5 <= b < k.count() implies denotes(
                #[trigger] x.expression(s, b),
                x.result(b),
            ) by {
                assert(normalized(
                    eval_expr(s, &x.row.inp, x.pos(), seq![], &o@[0].body),
                    x.mean(),
                ));
            }
        }
    }
    true
}

pub open spec fn slice(inp: InputState, p: Shape, split: bool) -> Slice {
    let z = if split {
        1int
    } else {
        0int
    };
    let r = Row {
        inp,
        b: p[z],
        h: p[z + 1],
        i: p[z + 2],
        c: if p.len() > z + 3 {
            p[z + 3]
        } else {
            0int
        },
    };
    Slice {
        row: r,
        part: if split {
            p[0]
        } else {
            0int
        },
        split,
    }
}

pub proof fn locate(s: &OpSpec, k: Stage, inp: InputState, b: int, p: Shape)
    requires
        !(k is Merge),
        k.declares(s),
        input_valid(s, &inp),
        5 <= b < k.count(),
        inside(buffer_shape(s, &inp, b), p),
    ensures
        slice(inp, p, k is Parts).legal(s, k),
        slice(inp, p, k is Parts).at(b) == p,
{
    assert(dim_assignment_ok(s, &inp, 0));
    inputs::axes_for(s, k, inp, b);
    super::coordinates::position(inp, k, b, p);
}

proof fn defined(s: &OpSpec, k: Stage, inp: InputState)
    requires
        reference(s, k),
        input_valid(s, &inp),
    ensures
        outputs_defined(s, &inp),
{
    assert(dim_assignment_ok(s, &inp, 0));
    assert forall|i: int| #![trigger s.math.outputs@[i]] 0 <= i < s.math.outputs@.len() implies {
        let o = s.math.outputs@[i];
        let sh = buffer_shape(s, &inp, o.target as int);
        &&& 0 <= o.target < s.domain.buffers@.len()
        &&& positive(sh)
        &&& forall|p: Shape|
            inside(sh, p) ==> reference_value_defined(
                s.domain.buffers@[o.target as int].dtype,
                output(s, inp, p, i),
            )
    } by {
        let b = i + 5;
        assert(declared(s, k, b));
        inputs::axes_for(s, k, inp, b);
        let sh = buffer_shape(s, &inp, b);
        assert forall|p: Shape| #[trigger] inside(sh, p) implies reference_value_defined(
            Storage::F32,
            output(s, inp, p, i),
        ) by {
            locate(s, k, inp, b, p);
            let x = slice(inp, p, k is Parts);
            accuracy::policy_bound(x.expression(s, b), x.result(b), k.error(b), 0);
        }
    }
}

pub(super) fn check(s: &OpSpec, k: Stage) -> (ok: bool)
    ensures
        ok ==> reference(s, k) && spec_valid(s),
{
    if matches!(k,Stage::Merge) || !check_domain(s, k) || !recognize(s, k) {
        return false;
    }
    proof {
        inputs::witness(s, k);
        assert forall|inp: InputState|
            domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
            s,
            &inp,
        ) by {
            defined(s, k, inp);
        }
    }
    true
}

} // verus!
