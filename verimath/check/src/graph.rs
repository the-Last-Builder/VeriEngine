//! Check every stored edge once, then bind outputs to buffers in declaration
//! order. An index locates a formula; it does not establish typing, a nonempty
//! domain or definedness of that formula on the domain.
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

pub mod domain;
pub mod formula;

verus! {

/// Indices refer to the submitted tables, not traversal or sorted positions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    NodeCapacity,
    Operand { node: usize },
    Constraint { index: usize },
    EffectCount,
    ProtectedSlot { buffer: usize },
    NoOutputs,
    OutputValue { index: usize },
    OutputTarget { index: usize },
    DuplicateTarget { first: usize, second: usize },
    MissingTarget { buffer: usize },
}

fn precedes(v: ValueId, end: usize) -> (ok: bool)
    ensures
        ok == before(v, end as int),
{
    v.output == 0 && (v.node as usize) < end
}

fn ordered(op: Expr, i: usize) -> (ok: bool)
    ensures
        ok == operands_before(op, i as int),
{
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => true,
        Expr::Read { index: arg, .. }
        | Expr::Unary { arg, .. }
        | Expr::Cast { arg, .. }
        | Expr::Quantize { arg, .. }
        | Expr::Decode { bits: arg, .. } => precedes(arg, i),
        Expr::At { value: lhs, index: rhs, .. }
        | Expr::Binary { lhs, rhs, .. }
        | Expr::Let { value: lhs, body: rhs } => precedes(lhs, i) && precedes(rhs, i),
        Expr::If { cond, then_expr, else_expr } => precedes(cond, i) && precedes(then_expr, i)
            && precedes(else_expr, i),
        Expr::Reduce { lo, hi, body, .. } => precedes(lo, i) && precedes(hi, i) && precedes(
            body,
            i,
        ),
        Expr::Fold { init, lo, hi, step } => precedes(init, i) && precedes(lo, i) && precedes(hi, i)
            && precedes(step, i),
    }
}

pub open spec fn valid_edges(s: &OpSpec) -> bool {
    &&& graph_ordered(s.math.nodes@)
    &&& forall|i: int|
        0 <= i < s.domain.constraints@.len() ==> before(
            #[trigger] s.domain.constraints@[i],
            s.math.nodes@.len() as int,
        )
}

fn check_edges(s: &OpSpec) -> (r: Result<(), GraphError>)
    ensures
        r is Ok ==> valid_edges(s),
        r is Err ==> !well_formed(s),
{
    let nodes = &s.math.nodes;
    if nodes.len() as u64 > 4294967296u64 {
        return Err(GraphError::NodeCapacity);
    }
    let mut i = 0;
    while i < nodes.len()
        invariant
            nodes == &s.math.nodes,
            i <= nodes.len() <= 4294967296,
            forall|j: int| 0 <= j < i ==> operands_before(#[trigger] nodes@[j], j),
        decreases nodes.len() - i,
    {
        if !ordered(nodes[i], i) {
            return Err(GraphError::Operand { node: i });
        }
        i += 1;
    }
    let roots = &s.domain.constraints;
    let mut k = 0;
    while k < roots.len()
        invariant
            nodes == &s.math.nodes,
            roots == &s.domain.constraints,
            graph_ordered(nodes@),
            k <= roots.len(),
            forall|j: int| 0 <= j < k ==> before(#[trigger] roots@[j], nodes@.len() as int),
        decreases roots.len() - k,
    {
        if !precedes(roots[k], nodes.len()) {
            assert(expr_sort(s, 0, Seq::empty(), &roots@[k as int]) == None);
            return Err(GraphError::Constraint { index: k });
        }
        k += 1;
    }
    Ok(())
}

// An output is indexed in both directions. In particular, two definitions of
// the same buffer cannot share a slot, even when their value IDs are equal.
pub open spec fn inverse(s: &OpSpec, slots: Seq<Option<usize>>, n: int) -> bool {
    &&& slots.len() == s.domain.buffers@.len()
    &&& 0 <= n <= s.math.outputs@.len()
    &&& n <= usize::MAX
    &&& forall|i: int|
        0 <= i < n ==> {
            let o = #[trigger] s.math.outputs@[i];
            &&& before(o.body, s.math.nodes@.len() as int)
            &&& o.target < slots.len()
            &&& out_or_inout_at(s, o.target as int)
            &&& slots[o.target as int] == Some(i as usize)
        }
    &&& forall|b: int|
        0 <= b < slots.len() ==> match #[trigger] slots[b] {
            None => true,
            Some(i) => i < n && s.math.outputs@[i as int].target == b,
        }
}

/// Slot `b` is `Some(i)` exactly for a writable buffer `b` defined by
/// `math.outputs[i]`. A protected `InOut` still needs a complete formula.
pub open spec fn indexed(s: &OpSpec, slots: Seq<Option<usize>>) -> bool {
    &&& valid_edges(s)
    &&& effects_well_formed(s)
    &&& s.math.outputs@.len() > 0
    &&& inverse(s, slots, s.math.outputs@.len() as int)
    &&& forall|b: int|
        0 <= b < slots.len() ==> ((#[trigger] slots[b]) is Some) == out_or_inout_at(s, b)
}

/// Add the per-output typing proof to recover exactly the model's math
/// predicate. Use the supplied ranks and scopes, not node-global sorts.
pub proof fn lemma_indexed_math(s: &OpSpec, slots: Seq<Option<usize>>)
    requires
        indexed(s, slots),
        forall|i: int|
            0 <= i < s.math.outputs@.len() ==> {
                let o = #[trigger] s.math.outputs@[i];
                output_def_well_formed(s, o.target, &o.body)
            },
    ensures
        math_well_formed(s),
{
    assert(graph_ordered(s.math.nodes@));
    assert forall|oi: int|
        #![trigger s.math.outputs@[oi]]
        0 <= oi < s.math.outputs@.len() implies output_def_well_formed(
        s,
        s.math.outputs@[oi].target,
        &s.math.outputs@[oi].body,
    ) by {}
    assert forall|oi: int, oj: int|
        #![trigger s.math.outputs@[oi], s.math.outputs@[oj]]
        0 <= oi < s.math.outputs@.len() && 0 <= oj < s.math.outputs@.len() && oi
            != oj implies s.math.outputs@[oi].target != s.math.outputs@[oj].target by {
        assert(slots[s.math.outputs@[oi].target as int] == Some(oi as usize));
        assert(slots[s.math.outputs@[oj].target as int] == Some(oj as usize));
    }
    assert forall|bid: int|
        #![trigger access_at(s, bid)]
        0 <= bid < s.domain.buffers@.len() implies match access_at(s, bid) {
        Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
            0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
        Some(Access::In) => true,
        None => false,
    } by {
        if out_or_inout_at(s, bid) {
            assert(slots[bid] is Some);
            let i = slots[bid]->Some_0;
            assert(s.math.outputs@[i as int].target == bid);
        }
    }
    assert(math_well_formed(s));
}

fn empty_slots(s: &OpSpec) -> (r: Result<Vec<Option<usize>>, GraphError>)
    ensures
        r is Ok ==> effects_well_formed(s) && inverse(s, r->Ok_0@, 0),
        r is Err ==> !well_formed(s),
{
    let buffers = &s.domain.buffers;
    let e = &s.effects;
    if e.access.len() != buffers.len() || e.null_slot_protected.len() != buffers.len() {
        return Err(GraphError::EffectCount);
    }
    let mut slots = Vec::new();
    while slots.len() < buffers.len()
        invariant
            buffers == &s.domain.buffers,
            e == &s.effects,
            slots.len() <= buffers.len() == e.access.len() == e.null_slot_protected.len(),
            forall|b: int| 0 <= b < slots.len() ==> (#[trigger] slots@[b]) is None,
            forall|b: int|
                0 <= b < slots.len() && #[trigger] e.null_slot_protected@[b]
                    ==> buffers@[b].shape@.len() > 0 && e.access@[b] == Access::InOut,
        decreases buffers.len() - slots.len(),
    {
        let b = slots.len();
        if e.null_slot_protected[b] && (!matches!(e.access[b], Access::InOut)
            || buffers[b].shape.is_empty()) {
            assert(e.null_slot_protected@[b as int]);
            assert(buffers@[b as int].shape@.len() == 0 || e.access@[b as int] != Access::InOut);
            assert(!effects_well_formed(s));
            return Err(GraphError::ProtectedSlot { buffer: b });
        }
        slots.push(None);
    }
    Ok(slots)
}

/// One pass per table. An error refutes structural well-formedness; success
/// supplies the output index and checked graph bounds, not a verdict.
pub fn index_outputs(s: &OpSpec) -> (r: Result<Vec<Option<usize>>, GraphError>)
    ensures
        r is Ok ==> indexed(s, r->Ok_0@),
        r is Err ==> !well_formed(s),
{
    check_edges(s)?;
    let outputs = &s.math.outputs;
    if outputs.is_empty() {
        return Err(GraphError::NoOutputs);
    }
    let mut slots = empty_slots(s)?;
    let mut i = 0;
    while i < outputs.len()
        invariant
            outputs == &s.math.outputs,
            valid_edges(s),
            effects_well_formed(s),
            outputs.len() > 0,
            inverse(s, slots@, i as int),
        decreases outputs.len() - i,
    {
        let o = &outputs[i];
        let b = o.target as usize;
        if b >= slots.len() || matches!(s.effects.access[b], Access::In) {
            assert(!output_def_well_formed(s, o.target, &o.body));
            return Err(GraphError::OutputTarget { index: i });
        }
        if !precedes(o.body, s.math.nodes.len()) {
            assert(expr_sort(
                s,
                s.domain.buffers@[b as int].shape@.len() as int,
                Seq::empty(),
                &o.body,
            ) == None);
            return Err(GraphError::OutputValue { index: i });
        }
        if let Some(first) = slots[b] {
            assert(first < i && outputs@[first as int].target == o.target);
            return Err(GraphError::DuplicateTarget { first, second: i });
        }
        assert forall|j: int| 0 <= j < i implies (#[trigger] outputs@[j]).target != b by {
            assert(slots@[outputs@[j].target as int] == Some(j as usize));
        }
        slots[b] = Some(i);
        i += 1;
    }
    let mut b = 0;
    while b < slots.len()
        invariant
            outputs == &s.math.outputs,
            valid_edges(s),
            effects_well_formed(s),
            outputs.len() > 0,
            inverse(s, slots@, outputs@.len() as int),
            b <= slots.len(),
            forall|j: int| 0 <= j < b ==> ((#[trigger] slots@[j]) is Some) == out_or_inout_at(s, j),
        decreases slots.len() - b,
    {
        if let Some(i) = slots[b] {
            assert(outputs@[i as int].target == b);
        } else if !matches!(s.effects.access[b], Access::In) {
            assert forall|i: int| 0 <= i < outputs.len() implies (#[trigger] outputs@[i]).target
                != b by {
                assert(slots@[outputs@[i].target as int] == Some(i as usize));
            }
            proof {
                if well_formed(s) {
                    let bid = b as int;
                    assert(out_or_inout_at(s, bid));
                    assert(s.domain.buffers@[bid].shape@.len() > 0);
                    assert(exists|i: int| 0 <= i < outputs.len() && outputs@[i].target == bid);
                    assert(false);
                }
            }
            return Err(GraphError::MissingTarget { buffer: b });
        }
        b += 1;
    }
    Ok(slots)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn id(node: u32) -> ValueId {
        ValueId { node, output: 0 }
    }

    fn contract() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                buffers: (0..3)
                    .map(|_| BufferDecl {
                        dtype: Storage::F32,
                        shape: vec![Extent::Const { val: 2 }],
                        value_range: None,
                        elem_invariant: None,
                    })
                    .collect(),
                constraints: vec![id(2)],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 2,
                        index: id(0),
                    },
                    Expr::BoolLit { bool_val: true },
                ],
                outputs: vec![
                    OutputDef {
                        target: 2,
                        body: id(1),
                    },
                    OutputDef {
                        target: 0,
                        body: id(1),
                    },
                ],
            },
            effects: Effects {
                access: vec![Access::Out, Access::In, Access::InOut],
                null_slot_protected: vec![false, false, true],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::ExactBits),
                output_tolerance: vec![None; 3],
            },
        }
    }

    #[test]
    fn unordered_outputs_share_a_value_but_not_a_target() {
        let mut s = contract();
        assert_eq!(index_outputs(&s), Ok(vec![Some(1), None, Some(0)]));
        s.math.outputs[1].target = 2;
        assert_eq!(
            index_outputs(&s),
            Err(GraphError::DuplicateTarget {
                first: 0,
                second: 1
            })
        );
        s.math.outputs[1].target = 1;
        assert_eq!(
            index_outputs(&s),
            Err(GraphError::OutputTarget { index: 1 })
        );
        s.math.outputs.pop();
        assert_eq!(
            index_outputs(&s),
            Err(GraphError::MissingTarget { buffer: 0 })
        );
    }

    #[test]
    fn reject_cycles_dead_edges_and_unknown_projections() {
        let mut s = contract();
        s.math.nodes.push(Expr::Let {
            value: id(0),
            body: id(3),
        });
        assert_eq!(index_outputs(&s), Err(GraphError::Operand { node: 3 }));
        s.math.nodes[3] = Expr::If {
            cond: id(2),
            then_expr: id(1),
            else_expr: id(4),
        };
        assert_eq!(index_outputs(&s), Err(GraphError::Operand { node: 3 }));
        for (value, index) in [
            (id(3), id(1)),
            (id(1), id(4)),
            (ValueId { node: 0, output: 1 }, id(2)),
        ] {
            s.math.nodes[3] = Expr::At {
                value,
                index,
                extent: 1,
            };
            assert_eq!(index_outputs(&s), Err(GraphError::Operand { node: 3 }));
        }
        s.math.nodes.pop();
        s.domain.constraints[0].output = 1;
        assert_eq!(index_outputs(&s), Err(GraphError::Constraint { index: 0 }));
        s.domain.constraints.clear();
        s.math.outputs[1].body = id(3);
        assert_eq!(index_outputs(&s), Err(GraphError::OutputValue { index: 1 }));
    }

    #[test]
    fn protected_slot_requires_an_inout_axis() {
        let mut s = contract();
        s.effects.null_slot_protected[0] = true;
        assert_eq!(
            index_outputs(&s),
            Err(GraphError::ProtectedSlot { buffer: 0 })
        );
        s.effects.null_slot_protected[0] = false;
        s.domain.buffers[2].shape.clear();
        assert_eq!(
            index_outputs(&s),
            Err(GraphError::ProtectedSlot { buffer: 2 })
        );
        s.effects.access.clear();
        assert_eq!(index_outputs(&s), Err(GraphError::EffectCount));
    }
}
