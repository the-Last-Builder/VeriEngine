//! Interpret an ordered graph in one fixed rank-one coordinate and empty scope.
//! Unknown results belong to individual nodes, not to the whole prefix.
use super::domain::*;
use crate::numerics::affine::{self, Affine, Cell};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn old_at(inp: &InputState) -> spec_fn(Cell) -> real {
    |c: Cell| Storage::F32.decode(old_bits(inp, c.buffer as int, seq![c.index as int]))
}

#[derive(Copy, Clone)]
enum Slot {
    Unknown,
    Int(i128),
    Real(Affine),
}

impl Slot {
    spec fn sound(self, s: &OpSpec, i: u32, id: ValueId) -> bool {
        match self {
            Slot::Unknown => true,
            Slot::Int(k) => {
                &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Int)
                &&& forall|inp: InputState| #[trigger]
                    input_valid(s, &inp) ==> eval_expr(s, &inp, seq![i as int], Seq::empty(), &id)
                        == Value::Int(k as int)
            },
            Slot::Real(v) => {
                &&& expr_sort(s, 1, Seq::empty(), &id) == Some(Sort::Real)
                &&& forall|inp: InputState| #[trigger]
                    input_valid(s, &inp) ==> match eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    ) {
                        Value::Real(n) => n.valid && abs(n.x) <= n.mag && n.x == affine::eval(
                            v,
                            old_at(&inp),
                        ),
                        _ => false,
                    }
            },
        }
    }
}

spec fn prefix(s: &OpSpec, i: u32, slots: Seq<Slot>) -> bool {
    forall|k: int|
        0 <= k < slots.len() ==> (#[trigger] slots[k]).sound(
            s,
            i,
            ValueId { node: k as u32, output: 0 },
        )
}

proof fn lemma_read(s: &OpSpec, i: u32, id: ValueId, index: ValueId, c: Cell)
    requires
        static_f32(s),
        node_at(s.math.nodes@, id) == Some(Expr::Read { buf: c.buffer, index }),
        Slot::Int(c.index as i128).sound(s, i, index),
        c.buffer < s.domain.buffers@.len(),
        readable_buffer(s, c.buffer as int),
        c.index < static_f32_len(s, c.buffer as int),
    ensures
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> eval_expr(s, &inp, seq![i as int], Seq::empty(), &id)
                == Value::Real(exact(old_at(&inp)(c))),
{
    let b = c.buffer as int;
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies eval_expr(
        s,
        &inp,
        seq![i as int],
        Seq::empty(),
        &id,
    ) == Value::Real(exact(old_at(&inp)(c))) by {
        lemma_static_f32_shape(s, &inp, b);
        lemma_static_f32_index(s, &inp, b, c.index as int);
        assert(buffer_input_ok(s, &inp, b));
        assert(eval_expr(s, &inp, seq![i as int], Seq::empty(), &index) == Value::Int(
            c.index as int,
        ));
    }
}

proof fn lemma_product(a: Number, b: Number)
    requires
        abs(a.x) <= a.mag,
        abs(b.x) <= b.mag,
    ensures
        abs(a.times(b).x) <= a.times(b).mag,
{
    assert(-(a.mag * b.mag) <= a.x * b.x <= a.mag * b.mag) by (nonlinear_arith)
        requires
            -a.mag <= a.x <= a.mag,
            -b.mag <= b.x <= b.mag,
    ;
}

fn step(s: &OpSpec, i: u32, slots: &[Slot]) -> (out: Slot)
    requires
        slots.len() < s.math.nodes.len(),
        slots.len() <= u32::MAX,
        static_f32(s) ==> prefix(s, i, slots@),
    ensures
        static_f32(s) ==> out.sound(s, i, ValueId { node: slots.len() as u32, output: 0 }),
{
    let op = s.math.nodes[slots.len()];
    if !super::ordered(op, slots.len()) {
        return Slot::Unknown;
    }
    let ghost id = ValueId { node: slots.len() as u32, output: 0 };
    assert(node_at(s.math.nodes@, id) == Some(op));
    match op {
        Expr::Coord { axis: 0 } => Slot::Int(i as i128),
        Expr::IntLit { int_val } => Slot::Int(int_val as i128),
        Expr::RealLit { real_val } => Slot::Real(affine::constant(real_val)),
        Expr::Length { buf, axis: 0 } => {
            let b = buf as usize;
            if b >= s.domain.buffers.len() {
                return Slot::Unknown;
            }
            let shape = &s.domain.buffers[b].shape;
            if shape.len() != 1 {
                return Slot::Unknown;
            }
            match &shape[0] {
                Extent::Const { val } => {
                    assert forall|inp: InputState| #[trigger]
                        input_valid(s, &inp) && static_f32(s) implies eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    ) == Value::Int(*val as int) by {
                        lemma_static_f32_shape(s, &inp, b as int);
                    }
                    Slot::Int(*val as i128)
                },
                _ => Slot::Unknown,
            }
        },
        Expr::Read { buf, index } => {
            let Slot::Int(k) = slots[index.node as usize] else {
                return Slot::Unknown;
            };
            let b = buf as usize;
            if b >= s.domain.buffers.len() || b >= s.effects.access.len()
                || !matches!(s.effects.access[b], Access::In | Access::InOut) {
                return Slot::Unknown;
            }
            let decl = &s.domain.buffers[b];
            if !matches!(decl.dtype, Storage::F32) || decl.shape.len() != 1 {
                return Slot::Unknown;
            }
            let Extent::Const { val } = &decl.shape[0] else {
                return Slot::Unknown;
            };
            if k < 0 || k >= *val as i128 || k > u32::MAX as i128 {
                return Slot::Unknown;
            }
            let c = Cell { buffer: buf, index: k as u32 };
            proof {
                if static_f32(s) {
                    assert(slots@[index.node as int].sound(s, i, index));
                    lemma_read(s, i, id, index, c);
                }
            }
            Slot::Real(affine::variable(c))
        },
        Expr::Binary { binary_op, lhs, rhs } => {
            let left = slots[lhs.node as usize];
            let right = slots[rhs.node as usize];
            assert(static_f32(s) ==> left.sound(s, i, lhs) && right.sound(s, i, rhs));
            match (left, right) {
                (Slot::Int(a), Slot::Int(b)) => {
                    let v = match binary_op {
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::Min => Some(
                            if a <= b {
                                a
                            } else {
                                b
                            },
                        ),
                        BinaryOp::Max => Some(
                            if a >= b {
                                a
                            } else {
                                b
                            },
                        ),
                        _ => None,
                    };
                    match v {
                        Some(k) => Slot::Int(k),
                        None => Slot::Unknown,
                    }
                },
                (Slot::Real(a), Slot::Real(b)) => {
                    let v = match binary_op {
                        BinaryOp::Add => affine::add(a, b),
                        BinaryOp::Sub => affine::sub(a, b),
                        BinaryOp::Mul => affine::mul(a, b),
                        _ => None,
                    };
                    let Some(v) = v else {
                        return Slot::Unknown;
                    };
                    assert forall|inp: InputState| #[trigger]
                        input_valid(s, &inp) && static_f32(s) implies match eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &id,
                    ) {
                        Value::Real(n) => n.valid && abs(n.x) <= n.mag && n.x == affine::eval(
                            v,
                            old_at(&inp),
                        ),
                        _ => false,
                    } by {
                        let l = eval_expr(s, &inp, seq![i as int], Seq::empty(), &lhs);
                        let r = eval_expr(s, &inp, seq![i as int], Seq::empty(), &rhs);
                        assert(l is Real && r is Real);
                        lemma_product(l->Real_0, r->Real_0);
                    }
                    Slot::Real(v)
                },
                _ => Slot::Unknown,
            }
        },
        _ => Slot::Unknown,
    }
}

/// Project a rank-one real body onto at most one old input cell. A missing
/// projection is inconclusive, including integer or coefficient overflow.
pub fn formula(s: &OpSpec, body: ValueId, i: u32) -> (out: Option<Affine>)
    ensures
        graph_ordered(s.math.nodes@) && static_f32(s) ==> match out {
            Some(v) => {
                &&& expr_sort(s, 1, Seq::empty(), &body) == Some(Sort::Real)
                &&& forall|inp: InputState| #[trigger]
                    input_valid(s, &inp) ==> match eval_expr(
                        s,
                        &inp,
                        seq![i as int],
                        Seq::empty(),
                        &body,
                    ) {
                        Value::Real(n) => n.valid && abs(n.x) <= n.mag && n.x == affine::eval(
                            v,
                            old_at(&inp),
                        ),
                        _ => false,
                    }
            },
            None => true,
        },
{
    let end = body.node as usize;
    if body.output != 0 || end >= s.math.nodes.len() {
        return None;
    }
    let mut slots = Vec::with_capacity(end);
    while slots.len() < end
        invariant
            end == body.node,
            end < s.math.nodes.len(),
            slots.len() <= end,
            static_f32(s) ==> prefix(s, i, slots@),
        decreases end - slots.len(),
    {
        let value = step(s, i, &slots);
        slots.push(value);
    }
    match step(s, i, &slots) {
        Slot::Real(v) => Some(v),
        _ => None,
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::CoreDy;

    fn id(node: u32) -> ValueId {
        ValueId { node, output: 0 }
    }

    fn binary(binary_op: BinaryOp, lhs: u32, rhs: u32) -> Expr {
        Expr::Binary {
            binary_op,
            lhs: id(lhs),
            rhs: id(rhs),
        }
    }

    fn graph(nodes: Vec<Expr>) -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [7, 1 << 32, 7]
                    .into_iter()
                    .map(|val| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
            },
            effects: Effects {
                access: vec![Access::In, Access::InOut, Access::Out],
                null_slot_protected: vec![false; 3],
            },
            math: Math {
                nodes,
                outputs: vec![],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: None,
                output_tolerance: vec![],
            },
        }
    }

    #[test]
    fn shared_dag_and_unrelated_unknowns() {
        let mut s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            Expr::Local { depth: 0 },
            binary(BinaryOp::Mul, 1, 1),
            Expr::RealLit {
                real_val: CoreDy { m: -3, e: -1 },
            },
            binary(BinaryOp::Mul, 1, 5),
            binary(BinaryOp::Sub, 6, 5),
        ]);
        for node in 7..47 {
            s.math.nodes.push(binary(BinaryOp::Add, node, node));
        }
        let v = formula(&s, id(47), u32::MAX).unwrap();
        assert!(affine::equivalent(
            v,
            Affine {
                variable: Some(Cell {
                    buffer: 1,
                    index: u32::MAX
                }),
                scale: CoreDy { m: -3, e: 39 },
                bias: CoreDy { m: 3, e: 39 },
            }
        ));
        assert!(formula(&s, id(4), 0).is_none());
        assert!(formula(
            &s,
            ValueId {
                node: 47,
                output: 1
            },
            0
        )
        .is_none());
    }

    #[test]
    fn flat_index_bounds_access_and_cell_identity() {
        let s = graph(vec![
            Expr::Coord { axis: 0 },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Sub, 0, 1),
            Expr::Read {
                buf: 0,
                index: id(2),
            },
            Expr::Read {
                buf: 0,
                index: id(0),
            },
            Expr::Read {
                buf: 1,
                index: id(0),
            },
            Expr::Read {
                buf: 2,
                index: id(0),
            },
            binary(BinaryOp::Sub, 3, 4),
            binary(BinaryOp::Add, 4, 5),
            binary(BinaryOp::Add, 4, 0),
            Expr::Read {
                buf: 0,
                index: id(4),
            },
        ]);
        assert_eq!(
            formula(&s, id(3), 7).unwrap().variable,
            Some(Cell {
                buffer: 0,
                index: 6
            })
        );
        assert!(formula(&s, id(3), 0).is_none());
        assert!(formula(&s, id(3), 8).is_none());
        for node in 6..=10 {
            assert!(formula(&s, id(node), 1).is_none());
        }
    }

    #[test]
    fn checked_indices_never_wrap_to_readable_cells() {
        let s = graph(vec![
            Expr::Length { buf: 1, axis: 0 },
            binary(BinaryOp::Mul, 0, 0),
            binary(BinaryOp::Mul, 1, 1),
            Expr::Read {
                buf: 1,
                index: id(2),
            },
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Sub, 0, 4),
            Expr::Read {
                buf: 1,
                index: id(5),
            },
        ]);
        assert!(formula(&s, id(3), 0).is_none());
        assert_eq!(
            formula(&s, id(6), 0).unwrap().variable,
            Some(Cell {
                buffer: 1,
                index: u32::MAX
            })
        );
    }
}
