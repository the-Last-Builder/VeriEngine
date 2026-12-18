//! Vector launch formation and isolated returns, before schedule composition.
use super::grid::*;
use super::math::*;
use super::vector::*;
use super::ONE;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::interference::grid_events;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::binding::lemma_f32_vector_binding;
use verikernel_model::satisfaction::grid::grid_return;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// The stride need not be correct for the program and its inputs to be legal.
proof fn lemma_vector_formation(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    count: u64,
    stride: u32,
)
    requires
        vector_copy_spec(s, count),
        vector_copy_program(p, stride),
        vector_copy_launch(l),
        count == grid_threads(l),
    ensures
        spec_valid(s),
        input_domain_nonempty(s),
        f32_launch_valid(s, &CoreLaunch { block: [1, 1, 1], grid: [ONE, ONE, ONE], ..*l }),
        kernel_program_valid(p, l),
        grid_geometry(l),
        grid_register_budget(p, l),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                f32_binding(s, &inp, l.params@, base, mem),
{
    hide(input_valid);
    hide(f32_binding);
    hide(spec_valid);
    hide(kernel_program_valid);
    lemma_vector_copy_valid(s, count);
    lemma_vector_copy_program_valid(p, l, stride);
    assert(kernel_symbol(l.entry_name@));
    assert(kernel_symbol(l.params@[0].name@));
    assert(kernel_symbol(l.params@[1].name@));
    assert(l.params@[0].name@[0] != l.params@[1].name@[0]);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        base: ThreadContext,
        mem: Map<int, int>,
    |
        f32_binding(s, &inp, l.params@, base, mem) by {
        lemma_f32_vector_binding(
            s,
            &inp,
            l.params@,
            0,
            1,
            count as int,
            l.target_arch,
            thread_coords(l, 0),
            |_: nat| 0int,
        );
    }
}

pub(super) open spec fn vector_contexts(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(grid_threads(l), |i: int| grid_context(l, base, i as nat, choices))
}

/// The realization witness does not restrict which initial memories must work.
pub(super) proof fn lemma_vector_copy_launch(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    count: u64,
)
    requires
        vector_copy_spec(s, count),
        vector_copy_program(p, l.block[0]),
        vector_copy_launch(l),
        count == grid_threads(l),
    ensures
        spec_valid(s),
        f32_launch_valid(s, &CoreLaunch { block: [1, 1, 1], grid: [ONE, ONE, ONE], ..*l }),
        kernel_program_valid(p, l),
        grid_geometry(l),
        grid_register_budget(p, l),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                f32_binding(s, &inp, l.params@, base, mem),
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            f32_binding(s, &inp, l.params@, base, mem) ==> {
                let contexts = #[trigger] vector_contexts(l, base, choices);
                &&& contexts.len() == count
                &&& exists|ns: Seq<nat>, after: Map<int, int>|
                    grid_return(s, p, &inp, contexts, mem, ns, after)
            },
{
    hide(spec_valid);
    hide(input_valid);
    hide(f32_binding);
    hide(f32_launch_valid);
    hide(kernel_program_valid);
    hide(grid_return);
    lemma_vector_formation(s, p, l, count, l.block[0]);
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        f32_binding(s, &inp, l.params@, base, mem) implies {
        let contexts = #[trigger] vector_contexts(l, base, choices);
        &&& contexts.len() == count
        &&& exists|ns: Seq<nat>, after: Map<int, int>|
            grid_return(s, p, &inp, contexts, mem, ns, after)
    } by {
        lemma_vector_copy_grid_return(s, p, l, count, &inp, base, mem, choices);
        let contexts = Seq::new(grid_threads(l), |i: int| grid_context(l, base, i as nat, choices));
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            grid_return(s, p, &inp, contexts, mem, ns, after);
        assert(grid_return(s, p, &inp, vector_contexts(l, base, choices), mem, ns, after));
    }
}

/// One fixed legal binding witnesses the collision and missing word for every choice stream.
pub(super) proof fn lemma_vector_copy_bad_stride(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
) -> (witness: (InputState, ThreadContext, Map<int, int>))
    requires
        vector_copy_spec(s, 66),
        vector_copy_program(p, 32),
        vector_copy_launch(l),
        grid_ctas(l) == 2,
        l.block[0] == 33,
    ensures
        spec_valid(s),
        f32_launch_valid(s, &CoreLaunch { block: [1, 1, 1], grid: [ONE, ONE, ONE], ..*l }),
        kernel_program_valid(p, l),
        grid_geometry(l),
        grid_threads(l) == 66,
        grid_register_budget(p, l),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                f32_binding(s, &inp, l.params@, base, mem),
        ({
            let (inp, base, mem) = witness;
            &&& input_valid(s, &inp)
            &&& f32_binding(s, &inp, l.params@, base, mem)
            &&& forall|choices: spec_fn(nat, nat) -> int|
                {
                    let contexts = #[trigger] vector_contexts(l, base, choices);
                    let lengths = Seq::new(grid_threads(l), |_: int| 11nat);
                    let lines = kernel_lines(p);
                    let init = spec_initial_state_for_program(p, mem);
                    let events = grid_events(isolated_traces(lines, contexts, init, lengths));
                    &&& !(exists|ns: Seq<nat>, after: Map<int, int>|
                        grid_return(s, p, &inp, contexts, mem, ns, after))
                    &&& isolated_returns(lines, contexts, init, lengths)
                    &&& forall|k: int|
                        !#[trigger] f32_store_at(events, k, f32_address(base, 1, seq![65int]))
                }
        }),
{
    hide(spec_valid);
    hide(well_formed);
    hide(domain_assumptions);
    hide(constraints_hold);
    hide(f32_binding);
    hide(f32_launch_valid);
    hide(kernel_program_valid);
    hide(grid_return);
    hide(isolated_returns);
    hide(isolated_traces);
    hide(f32_store_at);
    lemma_vector_formation(s, p, l, 66, 32);
    let inp = choose|inp: InputState| domain_assumptions(s, &inp) && constraints_hold(s, &inp);
    assert(input_valid(s, &inp));
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        f32_binding(s, &inp, l.params@, base, mem);
    assert forall|choices: spec_fn(nat, nat) -> int|
        {
            let contexts = #[trigger] vector_contexts(l, base, choices);
            let lengths = Seq::new(grid_threads(l), |_: int| 11nat);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = grid_events(isolated_traces(lines, contexts, init, lengths));
            &&& !(exists|ns: Seq<nat>, after: Map<int, int>|
                grid_return(s, p, &inp, contexts, mem, ns, after))
            &&& isolated_returns(lines, contexts, init, lengths)
            &&& forall|k: int|
                !#[trigger] f32_store_at(events, k, f32_address(base, 1, seq![65int]))
        } by {
        lemma_vector_copy_stride_no_return(s, p, l, &inp, base, mem, choices);
        lemma_vector_copy_stride_omits_last(s, p, l, &inp, base, mem, choices);
    }
    (inp, base, mem)
}

fn vector_launch_examples(arch: TargetArch)
    requires
        arch == TargetArch::Sm90a || arch == TargetArch::Sm120a,
{
    let s = vector_copy_spec_example(66);
    let l = vector_copy_launch_example(arch, 2, 33);
    let p = vector_copy_program_example(33);
    let bad = vector_copy_program_example(32);
    proof {
        lemma_vector_copy_launch(&s, &p, &l, 66);
        lemma_vector_copy_bad_stride(&s, &bad, &l);
    }
    let s = vector_copy_spec_example(1);
    let l = vector_copy_launch_example(arch, 1, 1);
    let p = vector_copy_program_example(1);
    proof {
        lemma_vector_copy_launch(&s, &p, &l, 1);
    }
    let s = vector_copy_spec_example(4_294_967_296);
    let l = vector_copy_launch_example(arch, 4_194_304, 1024);
    let p = vector_copy_program_example(1024);
    proof {
        lemma_vector_copy_launch(&s, &p, &l, 4_294_967_296);
    }
}

fn vector_launch_targets() {
    vector_launch_examples(TargetArch::Sm90a);
    vector_launch_examples(TargetArch::Sm120a);
}

} // verus!
