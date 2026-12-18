//! Close the independent execution contract on the same image, not just
//! the cells or access sites that happened to be easy to match.
use super::{coverage, disagreement, image, outputs, replay::Run, spacing};
use verikernel_model::counted_loop::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{binding::*, *};
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Mode, OpSpec, Storage};
use vstd::prelude::*;

verus! {

proof fn lemma_realization(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        static_f32(s),
        f32_launch_valid(s, l),
        input_valid(s, inp),
    ensures
        exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, inp, ctx, mem),
{
    hide(kernel_binding);
    hide(input_valid);
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies {
        let sh = #[trigger] buffer_shape(s, inp, i);
        &&& sh.len() == 1
        &&& 1 <= sh[0] <= 4294967296
    } by {
        lemma_static_f32_shape(s, inp, i);
    }
    lemma_f32_buffers_binding(s, l, inp);
}

proof fn lemma_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    r: &Run,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    requires
        spec_valid(s),
        static_f32(s),
        r.returned(s, p, l),
        coverage::covered(s, r.writes@),
        outputs::verified(s, r.writes@, r.values@),
        kernel_binding(s, l, inp, ctx, mem),
    ensures
        kernel_execution(s, p, inp, ctx, mem),
{
    hide(f32_binding);
    hide(f32_accesses_allowed);
    hide(ideal_after);
    hide(image::represented);
    hide(spec_valid);
    hide(spec_trace_events);
    hide(spec_trace_outcome);
    hide(ideal_image_matches);
    hide(outputs_numeric_satisfied);
    let n = r.steps as nat;
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let end = spec_trace_state_after(lines, ctx, init, n);
    let events = spec_collect_trace_events(lines, ctx, init, n);
    let v = ideal_after(lines, ctx, init, n)->Some_0;
    coverage::lemma_complete(s, inp, ctx, events, r.writes@);
    outputs::lemma_image(s, inp, l.params@, ctx, mem, end, v, events, r.writes@, r.values@);
    lemma_kernel_execution_intro(s, p, l, inp, ctx, mem, n, events);
}

pub proof fn lemma_satisfied(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, r: &Run)
    requires
        spec_valid(s),
        static_f32(s),
        f32_launch_valid(s, l),
        kernel_program_valid(p, l),
        r.returned(s, p, l),
        coverage::covered(s, r.writes@),
        outputs::verified(s, r.writes@, r.values@),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(spec_valid);
    hide(kernel_binding);
    hide(kernel_execution);
    hide(Run::returned);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        ctx: ThreadContext,
        mem: Map<int, int>,
    |
        kernel_binding(s, l, &inp, ctx, mem) by {
        lemma_realization(s, l, &inp);
    }
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies kernel_execution(s, p, &inp, ctx, mem) by {
        lemma_execution(s, p, l, r, &inp, ctx, mem);
    }
}

/// A concrete input and output position, with a terminal step count for an
/// algebraic mismatch. The other case excludes *all* physical return words.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    IdealAtZero { output: usize, cell: Cell, steps: usize },
    NoWordAtOne { output: usize, cell: Cell },
}

/// Independent of replay state and affine projections. The named output,
/// coordinate and exact data-flow mismatch all refer to this one execution.
pub open spec fn wrong_at_zero(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    oi: int,
    c: Cell,
    n: nat,
) -> bool {
    let inp = static_f32_zero_input(s);
    let coords = seq![c.index as int];
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& 0 <= oi < s.math.outputs@.len()
    &&& s.math.outputs@[oi].target == c.buffer
    &&& input_valid(s, &inp)
    &&& inside(buffer_shape(s, &inp, c.buffer as int), coords)
    &&& exists|ctx: ThreadContext, mem: Map<int, int>|
        {
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let state = spec_trace_state_after(lines, ctx, init, n);
            let ideal = ideal_after(lines, ctx, init, n);
            let y = eval_expr(s, &inp, coords, Seq::empty(), &s.math.outputs@[oi].body);
            &&& #[trigger] kernel_binding(s, l, &inp, ctx, mem)
            &&& spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(state))
            &&& ideal is Some
            &&& reference_value_defined(Storage::F32, y)
            &&& ideal_word(state, ideal->Some_0, f32_address(ctx, c.buffer, coords)) != Some(
                value_to_number(y).x,
            )
        }
}

impl Violation {
    pub open spec fn refutes(self, s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
        &&& spec_valid(s)
        &&& f32_launch_valid(s, l)
        &&& kernel_program_valid(p, l)
        &&& !kernel_satisfies_spec(s, p, l)
        &&& match self {
            Self::IdealAtZero { output, cell, steps } => wrong_at_zero(
                s,
                p,
                l,
                output as int,
                cell,
                steps as nat,
            ),
            Self::NoWordAtOne { output, cell } => {
                &&& spacing::impossible(s, output as int, cell)
                &&& exists|ctx: ThreadContext, mem: Map<int, int>|
                    kernel_binding(s, l, &spacing::ones(s), ctx, mem)
            },
        }
    }
}

pub proof fn lemma_disagreement(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    r: &Run,
    oi: int,
    c: Cell,
)
    requires
        spec_valid(s),
        static_f32(s),
        f32_launch_valid(s, l),
        r.returned(s, p, l),
        coverage::covered(s, r.writes@),
        disagreement::mismatch(s, oi, c, r.writes@, r.values@),
    ensures
        !kernel_satisfies_spec(s, p, l),
        wrong_at_zero(s, p, l, oi, c, r.steps as nat),
{
    hide(spec_valid);
    hide(kernel_satisfies_spec);
    hide(ideal_word);
    hide(ideal_after);
    hide(image::represented);
    hide(ideal_image_matches);
    hide(kernel_binding);
    hide(spec_trace_ends);
    let inp = static_f32_zero_input(s);
    lemma_realization(s, l, &inp);
    let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
        kernel_binding(s, l, &inp, ctx, mem);
    let n = r.steps as nat;
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let state = spec_trace_state_after(lines, ctx, init, n);
    let v = ideal_after(lines, ctx, init, n)->Some_0;
    disagreement::lemma_failure(s, l, oi, c, r.writes@, r.values@, ctx, mem, state, v);
    assert(wrong_at_zero(s, p, l, oi, c, n));
    if kernel_satisfies_spec(s, p, l) {
        lemma_kernel_outcome(s, p, l, &inp, ctx, mem, n, StepOutcome::Terminated(state));
        assert(ideal_outputs_match(s, &inp, lines, ctx, init, n));
    }
}

pub proof fn lemma_impossible(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, oi: int, c: Cell)
    requires
        spec_valid(s),
        static_f32(s),
        f32_launch_valid(s, l),
        spacing::impossible(s, oi, c),
    ensures
        !kernel_satisfies_spec(s, p, l),
        exists|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &spacing::ones(s), ctx, mem),
{
    hide(kernel_satisfies_spec);
    hide(kernel_binding);
    spacing::lemma_failure(s, p, l, oi, c);
    lemma_realization(s, l, &spacing::ones(s));
}

} // verus!
