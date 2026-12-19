//! Lift a fixed physical schedule to the universal program relation. Only
//! the sites are shared across executions, never the register values, byte
//! images or scalar choices. No execution need be enumerated by this proof.
use super::*;
use ownership::separation;
use verimath_model::opspec::Access;

verus! {

/// The final three instructions begin at the recorded normalization site.
/// Ret is fetched at the next step; the end of a trace is not a witness.
pub open spec fn instance(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    sites: Seq<Sites>,
) -> Grid {
    Grid {
        op: *s,
        input: *inp,
        program: *p,
        launch: *l,
        contexts,
        mem,
        ns: Seq::new(sites.len(), |i: int| sites[i].store + 3),
    }
}

/// Required for every binding. The same schedule must cover the physical
/// reads, redefinitions, both reductions, store and actual return opcode.
pub open spec fn observed(
    d: Grid,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
) -> bool {
    forall|t: int|
        0 <= t < sites.len() ==> {
            let x = interleave::output(&d.launch, time, t as nat);
            let row = interleave::row(time, groups, x);
            let w = #[trigger] sites[t];
            &&& d.issued(t, row, b, g, 0, w)
            &&& run::scheduled(d, t, time, w)
        }
}

pub open spec fn extents(s: &OpSpec, inp: &InputState, time: i64) -> bool {
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target < s.domain.buffers@.len()
    &&& buffer_shape(s, inp, s.math.outputs@[0].target as int) == seq![4 * time * 128]
    &&& forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> {
            let sh = #[trigger] buffer_shape(s, inp, i);
            &&& sh.len() == 1 && 1 <= sh[0] <= 4294967296
        }
}

proof fn realize(s: &OpSpec, l: &CoreLaunch, inp: &InputState, time: i64)
    requires
        satisfaction::vector_parameters(s, l),
        input_valid(s, inp),
        extents(s, inp, time),
    ensures
        exists|base: ThreadContext, mem: Map<int, int>|
            ownership::binding(s, inp, l.params@, base, mem),
{
    hide(input_valid);
    hide(ownership::binding);
    hide(buffer_shape);
    satisfaction::binding::lemma_buffers_binding(s, l, inp);
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        satisfaction::kernel_binding(s, l, inp, base, mem);
    assert(ownership::binding(s, inp, l.params@, base, mem));
}

// Derive validity at the same binding used by the scheduled execution.
// This projection need not expose buffer contents to the outer quantifier.
proof fn input(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        ownership::binding(s, inp, l.params@, base, mem),
    ensures
        input_valid(s, inp),
        math_well_formed(s),
{
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    hide(effects_well_formed);
    hide(domain_assumptions);
    hide(constraints_hold);
}

proof fn execute(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    mem: Map<int, int>,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
)
    requires
        math_well_formed(s),
        forall|i: int|
            0 <= i < s.effects.access@.len() ==> #[trigger] s.effects.access@[i] != Access::InOut,
        !satisfaction::has_joint_site(satisfaction::kernel_lines(p)),
        interleave::launch(l, time, groups),
        extents(s, inp, time),
        sites.len() == geometry::grid_threads(l),
        observed(
            instance(s, p, l, inp, geometry::grid_contexts(l, base, choices), mem, sites),
            time,
            groups,
            b,
            g,
            sites,
        ),
    ensures
        outputs_defined(s, inp),
        reference::grid_execution(s, p, inp, geometry::grid_contexts(l, base, choices), mem),
{
    hide(satisfaction::kernel_lines);
    hide(satisfaction::has_joint_site);
    hide(math_well_formed);
    hide(buffer_shape);
    hide(run::scheduled);
    hide(Grid::issued);
    hide(interleave::output);
    hide(interleave::row);
    hide(reference::grid_execution);
    hide(outputs_defined);
    hide(Grid::covered);
    hide(interference::conflict_free);
    let d = instance(s, p, l, inp, geometry::grid_contexts(l, base, choices), mem, sites);
    assert(separation::disjoint(&d.op, &d.input));
    assert forall|t: int| 0 <= t < sites.len() implies {
        let ctx = #[trigger] d.contexts[t];
        &&& ctx.coords == geometry::thread_coords(&d.launch, t as nat)
        &&& ctx.target_arch == d.launch.target_arch
    } by {}
    assert(interleaved(d, time, groups, b, g, sites));
    run::lemma_run(d, base, choices, time, groups, b, g, sites);
}

// Keep the input and its choice stream in the same trigger. Definedness
// alone does not mention the stream, so splitting this conjunction while
// constructing the universal result loses the physical instantiation.
spec fn result(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    &&& outputs_defined(s, inp)
    &&& reference::grid_execution(s, p, inp, contexts, mem)
}

// A single arbitrary stream suffices for mathematical definedness. This
// implication uses the existence of a binding, never a preferred memory
// layout in the physical theorem.
proof fn validity(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, time: i64)
    requires
        input_domain_nonempty(s),
        constraints_defined(s),
        satisfaction::vector_parameters(s, l),
        forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> extents(s, &inp, time),
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            ownership::binding(s, &inp, l.params@, base, mem) ==> result(
                s,
                p,
                &inp,
                #[trigger] geometry::grid_contexts(l, base, choices),
                mem,
            ),
    ensures
        spec_valid(s),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                ownership::binding(s, &inp, l.params@, base, mem),
{
    hide(well_formed);
    hide(satisfaction::vector_parameters);
    hide(outputs_defined);
    hide(constraints_defined);
    hide(domain_assumptions);
    hide(constraints_hold);
    hide(ownership::binding);
    hide(geometry::grid_contexts);
    hide(reference::grid_execution);
    hide(extents);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        base: ThreadContext,
        mem: Map<int, int>,
    |
        ownership::binding(s, &inp, l.params@, base, mem) by {
        realize(s, l, &inp, time);
    }
    assert forall|inp: InputState| #[trigger]
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert(input_valid(s, &inp));
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            ownership::binding(s, &inp, l.params@, base, mem);
        let contexts = geometry::grid_contexts(l, base, |_: nat, _: nat| 0int);
        assert(reference::grid_execution(s, p, &inp, contexts, mem));
    }
}

/// Formula definedness follows from the same executions as the actual
/// output comparison. One sparse allocation witnesses existence only;
/// output bytes in the universal execution are not required to be absent.
pub proof fn lemma_program(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
)
    requires
        input_domain_nonempty(s),
        constraints_defined(s),
        forall|i: int|
            0 <= i < s.effects.access@.len() ==> #[trigger] s.effects.access@[i] != Access::InOut,
        forall|inp: InputState| #[trigger] input_valid(s, &inp) ==> extents(s, &inp, time),
        satisfaction::unshared_abi_valid(s, l),
        satisfaction::kernel_program_valid(p, l),
        geometry::grid_register_budget(p, l),
        !satisfaction::has_joint_site(satisfaction::kernel_lines(p)),
        interleave::launch(l, time, groups),
        sites.len() == geometry::grid_threads(l),
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            ownership::binding(s, &inp, l.params@, base, mem) ==> observed(
                instance(
                    s,
                    p,
                    l,
                    &inp,
                    #[trigger] geometry::grid_contexts(l, base, choices),
                    mem,
                    sites,
                ),
                time,
                groups,
                b,
                g,
                sites,
            ),
    ensures
        satisfaction::kernel_satisfies_spec(s, p, l),
{
    hide(ownership::binding);
    hide(geometry::grid_contexts);
    hide(satisfaction::kernel_program_valid);
    hide(satisfaction::kernel_lines);
    hide(satisfaction::needs_cta);
    hide(observed);
    hide(reference::grid_execution);
    hide(spec_valid);
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        ownership::binding(s, &inp, l.params@, base, mem) implies result(
        s,
        p,
        &inp,
        #[trigger] geometry::grid_contexts(l, base, choices),
        mem,
    ) by {
        input(s, l, &inp, base, mem);
        execute(s, p, l, &inp, mem, base, choices, time, groups, b, g, sites);
    }
    validity(s, p, l, time);
}

} // verus!
