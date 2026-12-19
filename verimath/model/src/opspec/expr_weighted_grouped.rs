//! A flattened output selects a query and a component. The two sums run
//! over the entire key axis; only the score is conditional on the mask.
use super::expr::*;
use super::expr_weighted::application::*;
use super::expr_weighted::*;
use super::semantics::*;
use super::value::*;
use super::*;
use crate::analysis::exponential::weighted::*;
use crate::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Axes of the independent row-major domains. The three strides are integer
/// literals in the graph; gather extents must fit its unsigned extent fields.
pub ghost struct Row {
    pub heads: int,
    pub groups: int,
    pub per_group: i64,
    pub time: i64,
    pub width: i64,
    pub output: int,
}

impl Row {
    pub open spec fn legal(self) -> bool {
        &&& self.groups > 0 && self.per_group > 0
        &&& self.heads == self.groups * self.per_group
        &&& self.time > 0 && self.width > 0
        &&& 0 <= self.output < self.heads * self.time * self.width <= u64::MAX
        &&& self.heads * self.time * self.time <= u64::MAX
        &&& self.groups * self.time * self.width <= u64::MAX
    }

    pub open spec fn query(self) -> int {
        self.output / self.width as int
    }

    pub open spec fn component(self) -> int {
        self.output % self.width as int
    }

    pub open spec fn head(self) -> int {
        self.query() / self.time as int
    }

    pub open spec fn i(self) -> int {
        self.query() % self.time as int
    }

    pub open spec fn group(self) -> int {
        self.head() / self.per_group as int
    }

    pub open spec fn key(self, j: int) -> int {
        self.group() * self.time + j
    }

    pub open spec fn first(self) -> int {
        self.query() * self.time
    }

    pub open spec fn position(self, j: int) -> int {
        self.key(j) * self.width + self.component()
    }

    pub open spec fn sources(self, buffer: u32) -> Sources {
        Sources {
            base: self.first(),
            extent: (self.heads * self.time * self.time) as u64,
            buffer,
            length: (self.groups * self.time * self.width) as u64,
            position: |p: int| self.position(p - self.first()),
        }
    }

    pub open spec fn score_at(self, e: Environment, a: Applications, j: int, acc: Value) -> Value {
        let p = Environment { coords: seq![self.first() + j], ..e };
        p.at(seq![Value::Int(j), acc] + e.locals, a.score)
    }

    pub open spec fn samples(self, e: Environment, buffer: u32, scores: Seq<Cut>) -> Samples {
        let b = buffer as int;
        let dtype = buffer_dtype_at(&e.op, b);
        Samples {
            scores,
            active: Seq::new(self.time as nat, |j: int| j <= self.i()),
            values: Seq::new(
                self.time as nat,
                |j: int|
                    Cut::point(
                        dtype.decode(semantics::old_bits(&e.input, b, seq![self.position(j)])),
                    ),
            ),
        }
    }
}

/// Node projections, not a second evaluator. The producer coordinate and
/// output coordinate need not share an ID, nor do the two fold locals.
pub ghost struct Indices {
    pub pair: ValueId,
    pub time: ValueId,
    pub per_group: ValueId,
    pub query: ValueId,
    pub i: ValueId,
    pub j: ValueId,
    pub head: ValueId,
    pub group: ValueId,
    pub group_base: ValueId,
    pub key: ValueId,
    pub feature_width: ValueId,
    pub query_base: ValueId,
    pub key_base: ValueId,
    pub output: ValueId,
    pub width: ValueId,
    pub stride: ValueId,
    pub row: ValueId,
    pub first: ValueId,
    pub mass_local: ValueId,
    pub weight_local: ValueId,
    pub component: ValueId,
    pub key_at: ValueId,
    pub value_base: ValueId,
}

pub open spec fn binary(
    nodes: Seq<Expr>,
    id: ValueId,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> bool {
    node_at(nodes, id) == Some(Expr::Binary { binary_op: op, lhs, rhs })
}

impl Indices {
    pub open spec fn shape(self, nodes: Seq<Expr>, r: Row, a: Applications, buffer: u32) -> bool {
        let src = r.sources(buffer);
        &&& a.shape(nodes, src)
        &&& node_at(nodes, self.pair) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.time) == Some(Expr::IntLit { int_val: r.time })
        &&& node_at(nodes, self.per_group) == Some(Expr::IntLit { int_val: r.per_group })
        &&& binary(nodes, self.query, BinaryOp::FloorDiv, self.pair, self.time)
        &&& binary(nodes, self.i, BinaryOp::Mod, self.query, self.time)
        &&& binary(nodes, self.j, BinaryOp::Mod, self.pair, self.time)
        &&& binary(nodes, self.head, BinaryOp::FloorDiv, self.query, self.time)
        &&& binary(nodes, self.group, BinaryOp::FloorDiv, self.head, self.per_group)
        &&& binary(nodes, self.group_base, BinaryOp::Mul, self.group, self.time)
        &&& binary(nodes, self.key, BinaryOp::Add, self.group_base, self.j)
        &&& node_at(nodes, self.feature_width) == Some(Expr::IntLit { int_val: r.width })
        &&& binary(nodes, self.query_base, BinaryOp::Mul, self.query, self.feature_width)
        &&& binary(nodes, self.key_base, BinaryOp::Mul, self.key, self.feature_width)
        &&& binary(nodes, a.mask, BinaryOp::Lt, self.i, self.j)
        &&& node_at(nodes, a.zero) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
        &&& node_at(nodes, self.output) == Some(Expr::Coord { axis: 0 })
        &&& node_at(nodes, self.width) == Some(Expr::IntLit { int_val: r.width })
        &&& node_at(nodes, self.stride) == Some(Expr::IntLit { int_val: r.time })
        &&& binary(nodes, self.row, BinaryOp::FloorDiv, self.output, self.width)
        &&& binary(nodes, self.first, BinaryOp::Mul, self.row, self.stride)
        &&& node_at(nodes, self.mass_local) == Some(Expr::Local { depth: 0 })
        &&& node_at(nodes, self.weight_local) == Some(Expr::Local { depth: 0 })
        &&& binary(nodes, a.mass_index, BinaryOp::Add, self.first, self.mass_local)
        &&& binary(nodes, a.weight_index, BinaryOp::Add, self.first, self.weight_local)
        &&& binary(nodes, self.component, BinaryOp::Mod, self.output, self.width)
        &&& node_at(nodes, self.key_at) == Some(
            Expr::At { value: self.key, extent: src.extent, index: a.weight_index },
        )
        &&& binary(nodes, self.value_base, BinaryOp::Mul, self.key_at, self.width)
        &&& binary(nodes, a.value_index, BinaryOp::Add, self.value_base, self.component)
    }
}

} // verus!
pub mod score {
    //! Grouped query-key inner-product score graphs for weighted-sum applications.
    use super::super::expr::*;
    use super::super::expr_inner_product::indexed;
    use super::super::expr_inner_product::*;
    use super::super::expr_weighted::application::*;
    use super::super::expr_weighted::*;
    use super::super::semantics::*;
    use super::super::value::*;
    use super::super::*;
    use super::*;
    use crate::analysis::exponential::weighted::*;
    use crate::analysis::Cut;
    use vstd::prelude::*;

    verus! {

pub ghost struct Inputs {
    pub q: u32,
    pub k: u32,
    pub v: u32,
}

pub open spec fn input(e: Environment, buffer: u32, length: int) -> bool {
    let b = buffer as int;
    &&& semantics::buffer_input_ok(&e.op, &e.input, b)
    &&& readable_buffer(&e.op, b)
    &&& !buffer_dtype_at(&e.op, b).integer()
    &&& semantics::buffer_shape(&e.op, &e.input, b) == seq![length]
}

impl Inputs {
    pub open spec fn query(self, r: Row) -> indexed::Row {
        indexed::Row {
            buffer: self.q,
            length: (r.heads * r.time * r.width) as u64,
            base: r.query() * r.width,
        }
    }

    pub open spec fn key(self, r: Row, j: int) -> indexed::Row {
        indexed::Row {
            buffer: self.k,
            length: (r.groups * r.time * r.width) as u64,
            base: r.key(j) * r.width,
        }
    }

    pub open spec fn dot(self, e: Environment, r: Row, j: int) -> Number {
        indexed::factors(e, self.query(r), self.key(r, j)).prefix(0, r.width as int)
    }

    pub open spec fn scores(self, e: Environment, r: Row) -> Seq<Cut> {
        Seq::new(
            r.time as nat,
            |j: int| Cut::point(self.dot(e, r, j).x).div(Cut::point(r.width as real).sqrt()),
        )
    }

    pub open spec fn samples(self, e: Environment, r: Row) -> Samples {
        r.samples(e, self.v, self.scores(e, r))
    }
}

// Each fold can have its own literal IDs, even where their values agree.
pub open spec fn zero_fold(nodes: Seq<Expr>, id: ValueId, step: ValueId, end: i64) -> bool {
    match node_at(nodes, id) {
        Some(Expr::Fold { init, lo, hi, step: body }) => {
            &&& body == step
            &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
            &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
            &&& node_at(nodes, hi) == Some(Expr::IntLit { int_val: end })
        },
        _ => false,
    }
}

/// Projections of the frozen nodes, with no evaluation facts attached.
pub ghost struct Graph {
    pub ids: Indices,
    pub apps: Applications,
    pub product: indexed::IndexedProduct,
    pub dot: ValueId,
    pub dimension: ValueId,
    pub divisor: ValueId,
    pub mass: ValueId,
    pub numerator: ValueId,
}

impl Graph {
    pub open spec fn producer(self, nodes: Seq<Expr>, r: Row, b: Inputs) -> bool {
        let p = self.product.product;
        &&& self.ids.shape(nodes, r, self.apps, b.v)
        &&& self.product.left.base == self.ids.query_base
        &&& self.product.right.base == self.ids.key_base
        &&& self.product.left.shape(nodes, p.lhs, b.query(r))
        &&& self.product.right.shape(nodes, p.rhs, b.key(r, 0))
        &&& p.sum.shape(nodes)
        &&& binary(nodes, p.sum.term, BinaryOp::Mul, p.lhs, p.rhs)
        &&& zero_fold(nodes, self.dot, p.sum.step, r.width)
        &&& node_at(nodes, self.dimension) == Some(
            Expr::Unary { unary_op: UnaryOp::ToReal, arg: self.ids.feature_width },
        )
        &&& node_at(nodes, self.divisor) == Some(
            Expr::Unary { unary_op: UnaryOp::Sqrt, arg: self.dimension },
        )
        &&& binary(nodes, self.apps.score, BinaryOp::Div, self.dot, self.divisor)
    }

    pub open spec fn shape(self, nodes: Seq<Expr>, r: Row, b: Inputs, root: ValueId) -> bool {
        &&& self.producer(nodes, r, b)
        &&& zero_fold(nodes, self.mass, self.apps.sums.mass.step, r.time)
        &&& zero_fold(nodes, self.numerator, self.apps.sums.numerator.step, r.time)
        &&& binary(nodes, root, BinaryOp::Div, self.numerator, self.mass)
    }
}

pub open spec fn environment(s: &OpSpec, inp: &InputState, r: Row) -> Environment {
    Environment {
        op: *s,
        nodes: s.math.nodes@,
        input: *inp,
        coords: seq![r.output],
        locals: Seq::empty(),
    }
}

} // verus!
}
