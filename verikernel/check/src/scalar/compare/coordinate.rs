//! A rank-one Read at the output coordinate denotes the original source cell
//! for every index. The stored value must independently establish that ideal.
use super::*;

verus! {

pub open spec fn verified(s: &OpSpec, target: u32, body: ValueId, source: u32, n: u64) -> bool {
    &&& static_vectors(s)
    &&& 1 <= n <= 4294967296
    &&& source < s.domain.buffers@.len()
    &&& readable_buffer(s, source as int)
    &&& buffer_dtype_at(s, source as int) == Storage::F32
    &&& vector_len(s, source as int) == n
    &&& target < s.domain.buffers@.len()
    &&& out_or_inout_at(s, target as int)
    &&& buffer_dtype_at(s, target as int) == Storage::F32
    &&& vector_len(s, target as int) == n
    &&& s.math.outputs@.contains(OutputDef { target, body })
    &&& output_def_well_formed(s, target, &body)
    &&& forall|i: u32, inp: InputState|
        i < n && input_valid(s, &inp) ==> #[trigger] eval_expr(
            s,
            &inp,
            seq![i as int],
            Seq::empty(),
            &body,
        ) == Value::Real(exact(old_at(s, &inp)(Cell { buffer: source, index: i })))
    &&& s.numerics.mode is ExactAlgebraic
    &&& match resolved_policy(s, target as int) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => {
            &&& 0real <= real_dy(abs_tol)
            &&& 0real <= real_dy(rel_tol)
        },
        _ => false,
    }
}

fn f32_vector(s: &OpSpec, buffer: u32, n: u64) -> (ok: bool)
    ensures
        ok && static_vectors(s) ==> {
            &&& buffer < s.domain.buffers@.len()
            &&& buffer_dtype_at(s, buffer as int) == Storage::F32
            &&& vector_len(s, buffer as int) == n
        },
{
    let b = buffer as usize;
    if b >= s.domain.buffers.len() {
        return false;
    }
    let decl = &s.domain.buffers[b];
    matches!(decl.dtype, Storage::F32) && decl.shape.len() == 1
        && matches!(&decl.shape[0], Extent::Const { val } if *val == n)
}

fn has_output(s: &OpSpec, target: u32, body: ValueId) -> (ok: bool)
    ensures
        ok ==> s.math.outputs@.contains(OutputDef { target, body }),
{
    let outputs = &s.math.outputs;
    let mut i = 0;
    while i < outputs.len()
        invariant
            outputs == &s.math.outputs,
            i <= outputs.len(),
        decreases outputs.len() - i,
    {
        let o = &outputs[i];
        if o.target == target && o.body.node == body.node && o.body.output == body.output {
            assert(outputs@[i as int] == (OutputDef { target, body }));
            return true;
        }
        i += 1;
    }
    false
}

/// Check only the selected definition and its operands. The global graph,
/// domain and policy checks are shared across outputs.
pub fn check(s: &OpSpec, target: u32, body: ValueId, source: u32, n: u64) -> (ok: bool)
    ensures
        ok && static_vectors(s) && graph_ordered(s.math.nodes@) && numerics_well_formed(s) && 1 <= n
            <= 4294967296 ==> verified(s, target, body, source, n),
{
    let b = source as usize;
    let t = target as usize;
    let access = &s.effects.access;
    if n == 0 || n > 4294967296u64 || !f32_vector(s, source, n) || !f32_vector(s, target, n) || b
        >= access.len() || !matches!(access[b], Access::In | Access::InOut) || t >= access.len()
        || !matches!(access[t], Access::Out | Access::InOut) {
        return false;
    }
    let nodes = &s.math.nodes;
    if body.output != 0 || body.node as usize >= nodes.len() {
        return false;
    }
    let Expr::Read { buf, index } = nodes[body.node as usize] else {
        return false;
    };
    if buf != source || index.output != 0 || index.node >= body.node
        || !matches!(nodes[index.node as usize], Expr::Coord { axis: 0 }) {
        return false;
    }
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic)
        || !matches!(policy::policy_at(s, t), Some(TolerancePolicy::Bounded { .. })) || !has_output(
        s,
        target,
        body,
    ) {
        return false;
    }
    proof {
        if static_vectors(s) && graph_ordered(nodes@) && numerics_well_formed(s) {
            assert(node_at(nodes@, index) == Some(Expr::Coord { axis: 0 }));
            assert(node_at(nodes@, body) == Some(Expr::Read { buf, index }));
            assert(expr_sort(s, 1, Seq::empty(), &index) == Some(Sort::Int));
            assert(vector_buffer(&s.domain.buffers@[t as int]));
            assert(output_def_well_formed(s, target, &body));
            assert forall|i: u32, inp: InputState|
                i < n && input_valid(s, &inp) implies #[trigger] eval_expr(
                s,
                &inp,
                seq![i as int],
                Seq::empty(),
                &body,
            ) == Value::Real(exact(old_at(s, &inp)(Cell { buffer: source, index: i }))) by {
                lemma_vector_shape(s, &inp, b as int);
                lemma_vector_index(s, &inp, b as int, i as int);
                assert(buffer_input_ok(s, &inp, b as int));
                assert(eval_expr(s, &inp, seq![i as int], Seq::empty(), &index) == Value::Int(
                    i as int,
                ));
            }
        }
    }
    true
}

pub proof fn lemma_proved(
    s: &OpSpec,
    target: u32,
    body: ValueId,
    source: u32,
    n: u64,
    index: u32,
    v: Float,
)
    requires
        verified(s, target, body, source, n),
        index < n,
        real_dy(v.error) == 0real,
        forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(v.ideal, at) == at(Cell { buffer: source, index }),
    ensures
        proved(s, Cell { buffer: target, index }, body, v),
{
    let d = Storage::F32;
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        let r = eval_expr(s, &inp, seq![index as int], Seq::empty(), &body);
        &&& r is Real
        &&& reference_value_defined(d, r)
        &&& value_to_number(r).x == affine::eval(v.ideal, old_at(s, &inp))
    } by {
        assert(affine::eval(v.ideal, old_at(s, &inp)) == old_at(s, &inp)(
            Cell { buffer: source, index },
        ));
    }
    // A finite word with zero decoded error puts the ideal strictly inside
    // the cast threshold. This does not determine the bit pattern of zero.
    assert forall|at: spec_fn(Cell) -> real, bits: int, ideal: Option<Cut>| #[trigger]
        float::stored(v, at, d, bits, ideal) implies d.castable(affine::eval(v.ideal, at)) by {
        assert(d.decode(bits) == affine::eval(v.ideal, at));
        verimath_model::rounding::lemma_f32_range(bits);
        verimath_model::rounding::lemma_scale(103);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::CoreDy;

    const N: u64 = 1 << 32;
    const COORD: ValueId = ValueId { node: 1, output: 0 };
    const BODY: ValueId = ValueId { node: 3, output: 0 };

    fn contract() -> OpSpec {
        let buffer = || BufferDecl {
            dtype: Storage::F32,
            shape: vec![Extent::Const { val: N }],
            value_range: None,
            elem_invariant: None,
        };
        let zero = CoreDy { m: 0, e: 0 };
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![buffer(), buffer(), buffer()],
            },
            effects: Effects {
                access: vec![Access::In, Access::InOut, Access::Out],
                null_slot_protected: vec![false; 3],
            },
            math: Math {
                nodes: vec![
                    Expr::IntLit { int_val: 0 },
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 1,
                        index: COORD,
                    },
                    Expr::Read {
                        buf: 0,
                        index: COORD,
                    },
                ],
                outputs: vec![
                    OutputDef {
                        target: 1,
                        body: ValueId { node: 2, output: 0 },
                    },
                    OutputDef {
                        target: 2,
                        body: BODY,
                    },
                ],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::Bounded {
                    abs_tol: zero,
                    rel_tol: zero,
                    scale: ToleranceScale::Exact,
                }),
                output_tolerance: vec![None; 3],
            },
        }
    }

    #[test]
    fn binds_both_ports_and_the_original_read() {
        let mut s = contract();
        assert!(check(&s, 2, BODY, 0, N));
        assert!(check(&s, 1, s.math.outputs[0].body, 1, N));
        assert!(!check(&s, 2, BODY, 1, N));
        assert!(!check(&s, 1, BODY, 0, N));
        s.effects.access[0] = Access::Out;
        assert!(!check(&s, 2, BODY, 0, N));
        s.effects.access[0] = Access::In;
        s.effects.access[2] = Access::In;
        assert!(!check(&s, 2, BODY, 0, N));
    }

    #[test]
    fn requires_the_coordinate_and_valid_projections() {
        let mut s = contract();
        s.math.outputs[1].body.output = 1;
        assert!(!check(&s, 2, s.math.outputs[1].body, 0, N));
        s.math.outputs[1].body = BODY;
        for index in [
            ValueId { node: 0, output: 0 },
            ValueId { output: 1, ..COORD },
        ] {
            s.math.nodes[BODY.node as usize] = Expr::Read { buf: 0, index };
            assert!(!check(&s, 2, BODY, 0, N));
        }
        s.math.nodes[BODY.node as usize] = Expr::Read {
            buf: 0,
            index: COORD,
        };
        s.math.nodes[COORD.node as usize] = Expr::Coord { axis: 1 };
        assert!(!check(&s, 2, BODY, 0, N));
    }

    #[test]
    fn both_declarations_fix_the_full_f32_domain() {
        assert!(!check(&contract(), 2, BODY, 0, N - 1));
        for b in [0, 2] {
            let mut s = contract();
            s.domain.buffers[b].shape[0] = Extent::Const { val: N - 1 };
            assert!(!check(&s, 2, BODY, 0, N));
            s.domain.buffers[b].shape[0] = Extent::Const { val: N };
            s.domain.buffers[b].dtype = Storage::Bf16;
            assert!(!check(&s, 2, BODY, 0, N));
        }
    }

    #[test]
    fn only_the_selected_bounded_policy_counts() {
        let mut s = contract();
        s.numerics.output_tolerance[1] = Some(TolerancePolicy::ExactBits);
        assert!(check(&s, 2, BODY, 0, N));
        s.numerics.output_tolerance[2] = Some(TolerancePolicy::ExactBits);
        assert!(!check(&s, 2, BODY, 0, N));
        s.numerics.output_tolerance.pop();
        assert!(!check(&s, 2, BODY, 0, N));
    }
}
