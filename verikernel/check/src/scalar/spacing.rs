//! A reference outside every F32 result's closed tolerance interval at all ones.
use super::{coverage, gap};
use verikernel_model::effects::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::{domain::*, formula::*};
use verimath_check::numerics::{
    affine::{self, Cell},
    exact, policy,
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
    let input = static_f32_zero_input(s);
    InputState {
        tensors: |bid: u32| BitTensor { at: |_: Shape| 0x3f800000int, ..(input.tensors)(bid) },
        ..input
    }
}

pub proof fn lemma_ones(s: &OpSpec)
    requires
        static_f32(s),
        spec_valid(s),
    ensures
        input_valid(s, &ones(s)),
        forall|c: Cell| #[trigger] coverage::declared(s, c) ==> old_at(&ones(s))(c) == 1real,
{
    let inp = ones(s);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && Storage::F32.decode(0x3f800000) == 1real)
        by (compute);
    assert(input_bits_value_ok(Storage::F32, 0x3f800000, None));
    assert forall|bid: int|
        #![trigger s.domain.buffers@[bid]]
        0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(s, &inp, bid) by {
        lemma_static_f32_shape(s, &inp, bid);
        let t = (inp.tensors)(bid as u32);
        assert(t.defined && t.dims == buffer_shape(s, &inp, bid));
        assert forall|p: Shape| inside(t.dims, p) implies input_bits_value_ok(
            Storage::F32,
            #[trigger] (t.at)(p),
            None,
        ) by {}
    }
    assert(domain_assumptions(s, &inp));
    assert forall|c: Cell| #[trigger] coverage::declared(s, c) implies old_at(&inp)(c) == 1real by {
        lemma_static_f32_shape(s, &inp, c.buffer as int);
        lemma_static_f32_index(s, &inp, c.buffer as int, c.index as int);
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

// The projection's variable need not be the output cell. A BitTensor returns
// -1 outside its shape, so only substitute one at an actual declared coordinate.
fn in_vector(s: &OpSpec, c: Cell) -> (ok: bool)
    ensures
        static_f32(s) && ok ==> coverage::declared(s, c),
{
    let b = c.buffer as usize;
    if b >= s.domain.buffers.len() {
        return false;
    }
    let shape = &s.domain.buffers[b].shape;
    shape.len() == 1 && matches!(&shape[0], Extent::Const { val } if (c.index as u64) < *val)
}

/// False is inconclusive. In particular, a relative allowance cannot simply be
/// dropped when proving a violation, regardless of which scale it uses.
pub fn excludes(s: &OpSpec, oi: usize, c: Cell) -> (ok: bool)
    ensures
        ok && spec_valid(s) && static_f32(s) && oi < s.math.outputs@.len()
            && s.math.outputs@[oi as int].target == c.buffer && coverage::declared(s, c)
            ==> impossible(s, oi as int, c),
{
    if oi >= s.math.outputs.len() || s.math.outputs[oi].target != c.buffer || !in_vector(s, c) {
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
    let Some(v) = formula(s, body, c.index) else {
        return false;
    };
    let x = if let Some(source) = v.variable {
        if !in_vector(s, source) {
            return false;
        }
        let Some(sum) = exact::add(v.bias, v.scale) else {
            return false;
        };
        sum
    } else {
        v.bias
    };
    if !gap::excludes(x, abs_tol) {
        return false;
    }
    proof {
        if spec_valid(s) && static_f32(s) {
            lemma_ones(s);
            let inp = ones(s);
            let coords = seq![c.index as int];
            let b = c.buffer as int;
            lemma_static_f32_index(s, &inp, b, c.index as int);
            assert(static_f32_buffer(&s.domain.buffers@[b]));
            if let Some(source) = v.variable {
                assert(coverage::declared(s, source));
                assert(old_at(&inp)(source) == 1real);
            }
            assert(real_dy(x) == affine::eval(v, old_at(&inp)));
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
    hide(kernel_binding);
    hide(outputs_numeric_satisfied);
    if kernel_satisfies_spec(s, p, l) {
        let inp = ones(s);
        let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem);
        assert(kernel_execution(s, p, &inp, ctx, mem));
        let n = choose|n: nat| kernel_return(s, p, &inp, ctx, mem, n);
        let exec = f32_observation(
            s,
            &inp,
            kernel_lines(p),
            ctx,
            spec_initial_state_for_program(p, mem),
            n,
            Storage::F32,
        );
        assert(run_obligations(s, &inp, &exec));
        assert(!outputs_numeric_satisfied(s, &inp, &exec));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verimath_model::CoreDy;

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
    fn halfway_requires_strict_exclusion_from_the_resolved_budget() {
        let mut s = increment();
        assert!(excludes(&s, 0, CELL));
        s.numerics.output_tolerance[1] = Some(budget(-24, 0));
        assert!(!excludes(&s, 0, CELL));
        s.numerics.output_tolerance[1] = Some(budget(-25, 1));
        assert!(!excludes(&s, 0, CELL));
    }

    #[test]
    fn only_an_actual_output_cell_can_witness_failure() {
        let s = increment();
        assert!(!excludes(&s, 1, CELL));
        assert!(!excludes(&s, 0, Cell { buffer: 0, ..CELL }));
        assert!(!excludes(&s, 0, Cell { index: 3, ..CELL }));
    }
}
