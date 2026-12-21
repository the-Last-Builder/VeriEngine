//! A reference outside every F32 result's closed tolerance interval at all ones.
use super::{coverage, gap};
use crate::model_proofs::satisfaction::core::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::numerics::{
    affine::{self, Affine, Cell},
    core_dy_one, exact, policy,
};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Retain the independent dimensions and definedness of every static tensor.
pub open spec fn ones(s: &OpSpec) -> InputState
    recommends
        static_f32(s),
{
    let input = vector_zero_input(s);
    InputState {
        tensors: |bid: u32| BitTensor { at: |_: Shape| 0x3f800000int, ..(input.tensors)(bid) },
        ..input
    }
}

// Static domains already require lo <= 0. Even inputs not referenced by
// this output must admit the same all-ones counterexample.
spec fn reaches_one(b: &BufferDecl) -> bool {
    match b.value_range {
        Some(r) => 1real <= real_dy(r.hi),
        None => true,
    }
}

fn ranges_reach_one(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> forall|bid: int|
            0 <= bid < s.domain.buffers@.len() ==> reaches_one(#[trigger] &s.domain.buffers@[bid]),
{
    let one = core_dy_one();
    proof {
        assert(1real / 1real == 1real) by (nonlinear_arith);
    }
    let mut i = 0;
    while i < s.domain.buffers.len()
        invariant
            i <= s.domain.buffers.len(),
            real_dy(one) == 1real,
            forall|j: int| 0 <= j < i ==> reaches_one(#[trigger] &s.domain.buffers@[j]),
        decreases s.domain.buffers.len() - i,
    {
        if let Some(r) = &s.domain.buffers[i].value_range {
            if exact::cmp(r.hi, one) < 0 {
                return false;
            }
        }
        i += 1;
    }
    true
}

proof fn lemma_ones(s: &OpSpec)
    requires
        static_f32(s),
        spec_valid(s),
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() ==> reaches_one(#[trigger] &s.domain.buffers@[bid]),
    ensures
        input_valid(s, &ones(s)),
        forall|c: Cell| #[trigger] coverage::declared(s, c) ==> old_at(s, &ones(s))(c) == 1real,
{
    let inp = ones(s);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && Storage::F32.decode(0x3f800000) == 1real)
        by (compute);
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &inp, bid) by {
        lemma_vector_shape(s, &inp, bid);
        let range = s.domain.buffers@[bid].value_range;
        assert(input_bits_value_ok(Storage::F32, 0x3f800000, range));
        let t = (inp.tensors)(bid as u32);
        assert(t.defined && t.dims == buffer_shape(s, &inp, bid));
        assert forall|p: Shape| inside(t.dims, p) implies input_bits_value_ok(
            Storage::F32,
            #[trigger] (t.at)(p),
            range,
        ) by {}
    }
    assert(domain_assumptions(s, &inp));
    assert forall|c: Cell| #[trigger] coverage::declared(s, c) implies old_at(s, &inp)(c)
        == 1real by {
        lemma_vector_shape(s, &inp, c.buffer as int);
        lemma_vector_index(s, &inp, c.buffer as int, c.index as int);
        assert(old_bits(&inp, c.buffer as int, seq![c.index as int]) == 0x3f800000);
    }
}

/// The named cell fails even if the observation can choose its bits arbitrarily.
pub open spec fn impossible(s: &OpSpec, oi: int, c: Cell) -> bool {
    let inp = ones(s);
    let coords = seq![c.index as int];
    &&& coverage::declared(s, c)
    &&& 0 <= oi < s.math.outputs@.len()
    &&& s.math.outputs@[oi].target == c.buffer
    &&& input_valid(s, &inp)
    &&& inside(buffer_shape(s, &inp, c.buffer as int), coords)
    &&& forall|exec: Execution|
        !#[trigger] output_value_ok(
            s,
            &inp,
            &exec,
            c.buffer as int,
            coords,
            &s.math.outputs@[oi].body,
        )
    &&& forall|exec: Execution| !#[trigger] outputs_numeric_satisfied(s, &inp, &exec)
}

/// False is inconclusive. In particular, a relative allowance cannot simply be
/// dropped when proving a violation, regardless of which scale it uses.
pub(super) fn excludes(projection: Option<Affine>, s: &OpSpec, oi: usize, c: Cell) -> (ok: bool)
    requires
        projection is Some && oi < s.math.outputs@.len() ==> projects(
            s,
            s.math.outputs@[oi as int].body,
            c.index,
            projection->Some_0,
        ),
    ensures
        ok && spec_valid(s) && static_f32(s) && oi < s.math.outputs@.len()
            && s.math.outputs@[oi as int].target == c.buffer && coverage::declared(s, c)
            ==> impossible(s, oi as int, c),
{
    if oi >= s.math.outputs.len() || s.math.outputs[oi].target != c.buffer || !coverage::in_vector(
        s,
        c,
    ) {
        return false;
    }
    let Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) = policy::policy_at(
        s,
        c.buffer as usize,
    ) else {
        return false;
    };
    if rel_tol.m != 0 {
        return false;
    }
    let body = s.math.outputs[oi].body;
    let Some(v) = projection else {
        return false;
    };
    if !affine::singleton(v) {
        return false;
    }
    let x = if let Some(source) = v.variable {
        if !coverage::in_vector(s, source) {
            return false;
        }
        let Some(sum) = exact::add(v.bias, v.scale) else {
            return false;
        };
        sum
    } else {
        v.bias
    };
    if !gap::excludes(x, abs_tol) || !ranges_reach_one(s) {
        return false;
    }
    proof {
        if spec_valid(s) && static_f32(s) {
            lemma_ones(s);
            let inp = ones(s);
            let coords = seq![c.index as int];
            let b = c.buffer as int;
            lemma_vector_index(s, &inp, b, c.index as int);
            assert(vector_buffer(&s.domain.buffers@[b]));
            if let Some(source) = v.variable {
                assert(coverage::declared(s, source));
                assert(old_at(s, &inp)(source) == 1real);
            }
            assert(real_dy(x) == affine::eval(v, old_at(s, &inp)));
            let n = value_to_number(eval_expr(s, &inp, coords, Seq::empty(), &body));
            assert(n.x == real_dy(x));
            lemma_dy_scale(rel_tol);
            assert(real_dy(rel_tol) == 0real) by (nonlinear_arith)
                requires
                    rel_tol.m as real == 0real,
                    real_dy(rel_tol) == rel_tol.m as real * two(rel_tol.e as int),
            ;
            assert(real_dy(rel_tol) * n.mag == 0real && real_dy(rel_tol) * abs(n.x) == 0real)
                by (nonlinear_arith)
                requires
                    real_dy(rel_tol) == 0real,
            ;
            assert forall|exec: Execution|
                !#[trigger] output_value_ok(s, &inp, &exec, b, coords, &body) by {
                let bits = (exec.bits)(c.buffer, coords);
                if Storage::F32.finite(bits) {
                    assert(abs(Storage::F32.decode(bits) - n.x) > real_dy(abs_tol));
                }
            }
            assert forall|exec: Execution|
                !#[trigger] outputs_numeric_satisfied(s, &inp, &exec) by {
                assert(!output_value_ok(
                    s,
                    &inp,
                    &exec,
                    b,
                    coords,
                    &s.math.outputs@[oi as int].body,
                ));
            }
        }
    }
    true
}

/// Satisfaction would have to realize this input and return an observation
/// satisfying the very same output, even if no concrete binding was supplied.
pub proof fn lemma_failure(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, oi: int, c: Cell)
    requires
        impossible(s, oi, c),
        static_f32(s),
        spec_valid(s),
    ensures
        !kernel_satisfies_spec(s, p, l),
{
    hide(verikernel_model::satisfaction::grid::grid_execution);
    hide(outputs_numeric_satisfied);
    if kernel_satisfies_spec(s, p, l) {
        let inp = ones(s);
        let choices = |_: nat, _: nat| 0int;
        let (base, mem, ns, after) = lemma_kernel_realization(s, p, l, &inp, choices);
        let contexts = grid_contexts(l, base, choices);
        let traces = crate::model_proofs::satisfaction_grid::grid::lemma_observation(
            s,
            p,
            l,
            &inp,
            contexts,
            mem,
            ns,
            after,
        );
        let exec = cells::image::observation(s, &inp, contexts[0], after, traces, Storage::F32);
        assert(run_obligations(s, &inp, &exec));
        assert(!outputs_numeric_satisfied(s, &inp, &exec));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::{CoreDy, CoreValueRange};

    const CELL: Cell = Cell {
        buffer: 1,
        index: 2,
    };

    fn budget(e: i64, rel: i128) -> TolerancePolicy {
        TolerancePolicy::Bounded {
            abs_tol: CoreDy { m: 1, e },
            rel_tol: CoreDy { m: rel, e: 0 },
            scale: ToleranceScale::Magnitude,
        }
    }

    fn increment() -> OpSpec {
        let id = |node| ValueId { node, output: 0 };
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: [4, 3]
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
                access: vec![Access::In, Access::Out],
                null_slot_protected: vec![false, false],
            },
            math: Math {
                nodes: vec![
                    Expr::Coord { axis: 0 },
                    Expr::Read {
                        buf: 0,
                        index: id(0),
                    },
                    Expr::RealLit {
                        real_val: CoreDy { m: 1, e: -24 },
                    },
                    Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: id(1),
                        rhs: id(2),
                    },
                ],
                outputs: vec![OutputDef {
                    target: CELL.buffer,
                    body: id(3),
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactAlgebraic,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(budget(-25, 0)),
                output_tolerance: vec![None, None],
            },
        }
    }

    #[test]
    fn two_scaled_unit_inputs_reach_the_next_float_not_the_midpoint() {
        let mut s = increment();
        let id = |node| ValueId { node, output: 0 };
        let binary = |binary_op, a, b| Expr::Binary {
            binary_op,
            lhs: id(a),
            rhs: id(b),
        };
        s.math.nodes.truncate(3);
        s.math.nodes.extend([
            Expr::IntLit { int_val: 1 },
            binary(BinaryOp::Add, 0, 3),
            Expr::Read {
                buf: 0,
                index: id(4),
            },
            binary(BinaryOp::Add, 1, 5),
            binary(BinaryOp::Mul, 2, 6),
            Expr::RealLit {
                real_val: CoreDy { m: 1, e: 0 },
            },
            binary(BinaryOp::Add, 8, 7),
        ]);
        s.math.outputs[0].body = id(9);
        let value = formula(&s, id(9), CELL.index).unwrap();
        assert_eq!(value.run.last, 1);
        // 1 + (1 + 1)*2^-24 is 0x3f800001. Counting only one term
        // instead would refute an exactly representable all-ones result.
        assert!(!excludes(Some(value), &s, 0, CELL));
    }

    #[test]
    fn halfway_requires_strict_exclusion_from_the_resolved_budget() {
        let mut s = increment();
        assert!(excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
        s.numerics.output_tolerance[1] = Some(budget(-24, 0));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
        s.numerics.output_tolerance[1] = Some(budget(-25, 1));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
    }

    #[test]
    fn every_readable_buffer_must_admit_the_ones_witness() {
        let mut s = increment();
        let unit = CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 2, e: -1 },
        };
        let half = CoreValueRange {
            lo: CoreDy { m: -1, e: -1 },
            hi: CoreDy { m: 1, e: -1 },
        };
        s.domain.buffers[0].value_range = Some(unit);
        assert!(excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
        s.domain.buffers[0].value_range = Some(half);
        assert!(matches!(vector_domain(&s), VectorDomain::F32));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));

        s.domain.buffers[0].value_range = None;
        s.effects.access[1] = Access::InOut;
        s.domain.buffers[1].value_range = Some(unit);
        assert!(excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
        s.domain.buffers[1].value_range = Some(half);
        assert!(matches!(vector_domain(&s), VectorDomain::F32));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            CELL
        ));
    }

    #[test]
    fn both_signed_zeros_decode_to_a_supported_singleton_not_a_spacing_witness() {
        let mut s = increment();
        for bits in [0, 0x80000000] {
            let zero = super::super::rounding::decode_f32(bits).unwrap();
            s.domain.buffers[0].value_range = Some(CoreValueRange { lo: zero, hi: zero });
            assert!(matches!(vector_domain(&s), VectorDomain::F32));
            assert!(!excludes(
                formula(&s, s.math.outputs[0].body, CELL.index),
                &s,
                0,
                CELL
            ));
        }
    }

    #[test]
    fn only_an_actual_output_cell_can_witness_failure() {
        let s = increment();
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            1,
            CELL
        ));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            Cell { buffer: 0, ..CELL }
        ));
        assert!(!excludes(
            formula(&s, s.math.outputs[0].body, CELL.index),
            &s,
            0,
            Cell { index: 3, ..CELL }
        ));
    }
}
