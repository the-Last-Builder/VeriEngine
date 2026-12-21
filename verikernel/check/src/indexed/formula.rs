//! Local matching and evaluation of the scalar expression graph. Links
//! include their result projection, so an index never names a partial node.
use super::*;

verus! {

pub open spec fn id(i: u32) -> ValueId {
    ValueId { node: i, output: 0 }
}

pub open spec fn root(s: &OpSpec, b: u32, i: u32) -> bool {
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == b
    &&& s.math.outputs@[0].body == id(i)
}

pub fn output(s: &OpSpec, b: u32, i: u32) -> (ok: bool)
    ensures
        ok ==> root(s, b, i),
{
    s.math.outputs.len() == 1 && s.math.outputs[0].target == b && link(s.math.outputs[0].body, i)
}

#[derive(Copy,Clone)]
pub enum Node {
    Axis(u32),
    Length(u32, u32),
    Local(u32),
    Integer(i64),
    Literal(i128, i64),
    Read(u32, u32),
    Binary(BinaryOp, u32, u32),
    Select(u32, u32, u32),
    Neg(u32),
    Exp(u32),
    Rsqrt(u32),
    Sum(u32, u32, u32),
}

impl Node {
    pub open spec fn expr(self) -> Expr {
        match self {
            Node::Axis(axis) => Expr::Coord { axis },
            Node::Length(buf, axis) => Expr::Length { buf, axis },
            Node::Local(depth) => Expr::Local { depth },
            Node::Integer(int_val) => Expr::IntLit { int_val },
            Node::Literal(m, e) => Expr::RealLit { real_val: CoreDy { m, e } },
            Node::Read(buf, k) => Expr::Read { buf, index: id(k) },
            Node::Binary(binary_op, a, b) => Expr::Binary { binary_op, lhs: id(a), rhs: id(b) },
            Node::Select(c, t, f) => Expr::If { cond: id(c), then_expr: id(t), else_expr: id(f) },
            Node::Neg(k) => Expr::Unary { unary_op: UnaryOp::Neg, arg: id(k) },
            Node::Exp(k) => Expr::Unary { unary_op: UnaryOp::Exp, arg: id(k) },
            Node::Rsqrt(k) => Expr::Unary { unary_op: UnaryOp::Rsqrt, arg: id(k) },
            Node::Sum(a, b, c) => Expr::Reduce {
                kind: ReduceKind::Sum,
                lo: id(a),
                hi: id(b),
                body: id(c),
            },
        }
    }
}

pub open spec fn has(s: &OpSpec, i: u32, n: Node) -> bool {
    i < s.math.nodes@.len() && s.math.nodes@[i as int] == n.expr()
}

fn link(v: ValueId, k: u32) -> (ok: bool)
    ensures
        ok ==> v == id(k),
{
    v.node == k && v.output == 0
}

fn same_op(a: BinaryOp, b: BinaryOp) -> (ok: bool)
    ensures
        ok ==> a == b,
{
    use BinaryOp::*;
    matches!((a,b),(Add,Add)|(Sub,Sub)|(Mul,Mul)|(Max,Max)|(Div,Div)|
        (FloorDiv,FloorDiv)|(Mod,Mod)|(Lt,Lt)|(Eq,Eq))
}

pub fn check(s: &OpSpec, i: u32, n: Node) -> (ok: bool)
    ensures
        ok ==> has(s, i, n),
{
    if i as usize >= s.math.nodes.len() {
        return false;
    }
    match (n, s.math.nodes[i as usize]) {
        (Node::Axis(i), Expr::Coord { axis }) => i == axis,
        (Node::Length(b, i), Expr::Length { buf, axis }) => b == buf && i == axis,
        (Node::Local(i), Expr::Local { depth }) => i == depth,
        (Node::Integer(i), Expr::IntLit { int_val }) => i == int_val,
        (Node::Literal(m, e), Expr::RealLit { real_val }) => m == real_val.m && e == real_val.e,
        (Node::Read(b, k), Expr::Read { buf, index }) => b == buf && link(index, k),
        (Node::Binary(op, x, y), Expr::Binary { binary_op, lhs, rhs }) => same_op(op, binary_op)
            && link(lhs, x) && link(rhs, y),
        (Node::Select(c, t, f), Expr::If { cond, then_expr, else_expr }) => link(cond, c) && link(
            then_expr,
            t,
        ) && link(else_expr, f),
        (Node::Neg(k), Expr::Unary { unary_op: UnaryOp::Neg, arg }) => link(arg, k),
        (Node::Exp(k), Expr::Unary { unary_op: UnaryOp::Exp, arg }) => link(arg, k),
        (Node::Rsqrt(k), Expr::Unary { unary_op: UnaryOp::Rsqrt, arg }) => link(arg, k),
        (Node::Sum(a, b, c), Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body }) => link(lo, a)
            && link(hi, b) && link(body, c),
        _ => false,
    }
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Evaluation {
    pub grid: Grid,
    pub coords: Shape,
    pub locals: Seq<Value>,
}

impl Evaluation {
    pub open spec fn node(self, i: u32) -> Value {
        eval_expr(&self.grid.s, &self.grid.inp, self.coords, self.locals, &id(i))
    }

    pub open spec fn uses(self, i: u32, n: Node) -> bool {
        self.grid.bound() && has(&self.grid.s, i, n)
    }
}

pub open spec fn evaluation(h: Grid, p: Shape) -> Evaluation {
    Evaluation { grid: h, coords: p, locals: Seq::empty() }
}

pub proof fn lookup(e: Evaluation, i: u32, n: Node)
    requires
        e.uses(i, n),
    ensures
        node_at(e.grid.s.math.nodes@, id(i)) == Some(n.expr()),
{
    assert(graph_ordered(e.grid.s.math.nodes@));
}

pub proof fn axis(e: Evaluation, i: u32, k: u32)
    requires
        e.uses(i, Node::Axis(k)),
        k < e.coords.len(),
    ensures
        e.node(i) == Value::Int(e.coords[k as int]),
{
    lookup(e, i, Node::Axis(k));
}

pub proof fn local(e: Evaluation, i: u32, k: u32)
    requires
        e.uses(i, Node::Local(k)),
        k < e.locals.len(),
    ensures
        e.node(i) == e.locals[k as int],
{
    lookup(e, i, Node::Local(k));
}

pub proof fn length(e: Evaluation, i: u32, b: u32, k: u32)
    requires
        e.uses(i, Node::Length(b, k)),
        b < e.grid.s.domain.buffers@.len(),
        k < buffer_shape(&e.grid.s, &e.grid.inp, b as int).len(),
    ensures
        e.node(i) == Value::Int(buffer_shape(&e.grid.s, &e.grid.inp, b as int)[k as int]),
{
    lookup(e, i, Node::Length(b, k));
}

pub proof fn integer(e: Evaluation, i: u32, k: i64)
    requires
        e.uses(i, Node::Integer(k)),
    ensures
        e.node(i) == Value::Int(k as int),
{
    lookup(e, i, Node::Integer(k));
}

pub proof fn literal(e: Evaluation, i: u32, m: i128, k: i64)
    requires
        e.uses(i, Node::Literal(m, k)),
    ensures
        e.node(i) == Value::Real(exact(real_dy(CoreDy { m, e: k }))),
{
    lookup(e, i, Node::Literal(m, k));
}

pub proof fn binary(e: Evaluation, i: u32, op: BinaryOp, x: u32, y: u32)
    requires
        e.uses(i, Node::Binary(op, x, y)),
        !(op is And),
        !(op is Or),
    ensures
        e.node(i) == eval_binary(op, e.node(x), e.node(y)),
{
    hide(eval_binary);
    lookup(e, i, Node::Binary(op, x, y));
}

pub proof fn select(e: Evaluation, i: u32, c: u32, x: u32, y: u32)
    requires
        e.uses(i, Node::Select(c, x, y)),
        e.node(c) is Bool,
    ensures
        e.node(i) == if e.node(c)->Bool_0 {
            e.node(x)
        } else {
            e.node(y)
        },
{
    lookup(e, i, Node::Select(c, x, y));
}

pub proof fn read(e: Evaluation, i: u32, k: u32, x: Location)
    requires
        e.uses(i, Node::Read(x.b, k)),
        e.grid.valid(x),
        readable_buffer(&e.grid.s, x.b as int),
        e.node(k) == Value::Int(offset(buffer_shape(&e.grid.s, &e.grid.inp, x.b as int), x.p)),
    ensures
        ({
            let d = buffer_dtype_at(&e.grid.s, x.b as int);
            let w = e.grid.old(x);
            &&& d.finite(w)
            &&& d is U32 ==> e.node(i) == Value::Int(w)
            &&& element::supported(d) ==> e.node(i) == Value::Real(exact(d.decode(w)))
        }),
{
    hide(well_formed);
    lookup(e, i, Node::Read(x.b, k));
    let h = e.grid;
    input(h, x);
    assert(buffer_input_ok(&h.s, &h.inp, x.b as int));
    binding::coordinates(buffer_shape(&h.s, &h.inp, x.b as int), x.p);
}

} // verus!
