//! Verified proof lemmas for `satisfaction` declarative specifications.
pub use super::satisfaction_bridge as bridge;

pub mod core {
    use crate::model_proofs::effects::core::*;
    use crate::model_proofs::global_effects::core::*;
    use crate::model_proofs::operational::core::*;
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;

    verus! {

/// Choose a physical run for a prescribed legal input and a prescribed joint
/// stream. The program, launch and initial register banks remain fixed.
pub proof fn lemma_kernel_realization(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    choices: spec_fn(nat, nat) -> int,
) -> (witness: (ThreadContext, Map<int, int>, Seq<nat>, Map<int, int>))
    requires
        kernel_satisfies_spec(s, p, l),
        input_valid(s, inp),
    ensures
        ({
            let (base, mem, ns, after) = witness;
            &&& static_abi_launch(s, l) ==> cells::binding(s, inp, l.params@, base, mem)
            &&& !static_abi_launch(s, l) ==> general::binding(s, l, inp, base, mem)
            &&& verikernel_model::satisfaction::grid::executed(
                s,
                p,
                l,
                inp,
                general::grid_contexts(l, inp, base, choices),
                mem,
                ns,
                after,
            )
            &&& (static_abi_launch(s, l) || s.domain.dims@.len() == 0)
                ==> verikernel_model::satisfaction::grid::executed(
                s,
                p,
                l,
                inp,
                grid_contexts(l, base, choices),
                mem,
                ns,
                after,
            )
        }),
{
    hide(input_valid);
    hide(cells::binding);
    hide(verikernel_model::satisfaction::grid::grid_return);
    hide(general::kernel_satisfies_spec);
    if static_abi_launch(s, l) {
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, inp, l.params@, base, mem);
        let contexts = grid_contexts(l, base, choices);
        crate::model_proofs::satisfaction::bridge::lemma_static_general_contexts_eq(
            l,
            inp,
            base,
            choices,
        );
        if needs_cta(kernel_lines(p)) {
            let e = crate::model_proofs::satisfaction_grid::cta::lemma_environment(l);
            let (blocks, ns, after, ends, words) =
                crate::model_proofs::satisfaction_grid::grid::lemma_block_return(
                s,
                p,
                l,
                inp,
                base,
                mem,
                choices,
                e,
            );
            (base, mem, ns, after)
        } else if !verikernel_model::satisfaction::grid::warp_service(p, contexts) {
            let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
                verikernel_model::satisfaction::grid::grid_return(
                    s,
                    p,
                    inp,
                    contexts,
                    mem,
                    ns,
                    after,
                );
            (base, mem, ns, after)
        } else {
            let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
                verikernel_model::satisfaction::grid::joint::returned(
                    s,
                    p,
                    inp,
                    contexts,
                    mem,
                    ns,
                    after,
                );
            (base, mem, ns, after)
        }
    } else {
        crate::model_proofs::satisfaction::bridge::lemma_general_realization(s, p, l, inp, choices)
    }
}

/// Prove permissions and coverage for the actual trace, then functional and numerical
/// correctness for the same final observation. Physical effects follow from the trace.
pub proof fn lemma_kernel_execution_intro(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    n: nat,
    events: Seq<MemoryEvent>,
)
    requires
        kernel_binding(s, l, inp, ctx, mem),
        spec_trace_events(kernel_lines(p), ctx, spec_initial_state_for_program(p, mem), n, events),
        spec_trace_outcome(
            kernel_lines(p),
            ctx,
            spec_initial_state_for_program(p, mem),
            n,
        ) is Terminated,
        cells::accesses_allowed(s, inp, ctx, events),
        cells::store_coverage(s, inp, ctx, events),
        ideal_outputs_match(
            s,
            inp,
            kernel_lines(p),
            ctx,
            spec_initial_state_for_program(p, mem),
            n,
        ),
        outputs_numeric_satisfied(
            s,
            inp,
            &unit_observation(
                s,
                inp,
                kernel_lines(p),
                ctx,
                spec_initial_state_for_program(p, mem),
                n,
            ),
        ),
    ensures
        kernel_return(s, p, inp, ctx, mem, n),
        kernel_execution(s, p, inp, ctx, mem),
{
    hide(ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(effects_satisfied);
    hide(spec_step);
    let init = spec_initial_state_for_program(p, mem);
    lemma_initial_state_well_formed(p, mem);
    let lines = kernel_lines(p);
    lemma_return_state(lines, ctx, init, n);
    lemma_singleton_completion(s, inp, lines, ctx, init, n, Storage::F32);
    let traces = isolated_traces(lines, seq![ctx], init, seq![n]);
    let after = spec_trace_state_after(lines, ctx, init, n).mem;
    crate::model_proofs::effects_ownership::image::lemma_effects(
        s,
        inp,
        l.params@,
        ctx,
        mem,
        after,
        traces,
        Storage::F32,
    );
    // The remaining part of run_obligations is acc_dtype_satisfied: F32
    // covers the fraction and exponent widths of each legal minimum.
    assert(s.numerics.min_acc_dtype.is_acc_float());
    match s.numerics.min_acc_dtype {
        Storage::F32 | Storage::F16 | Storage::Bf16 => {},
        _ => {},
    }
    assert(kernel_return(s, p, inp, ctx, mem, n));
}

/// Any finite endpoint must be the same normal return, with the same state and events.
pub proof fn lemma_kernel_outcome(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    n: nat,
    outcome: StepOutcome,
)
    requires
        kernel_satisfies_spec(s, p, l),
        unit_launch_valid(s, l),
        kernel_binding(s, l, inp, ctx, mem),
        spec_trace_ends(kernel_lines(p), ctx, spec_initial_state_for_program(p, mem), n, outcome),
    ensures
        kernel_return(s, p, inp, ctx, mem, n),
        outcome == StepOutcome::Terminated(
            spec_trace_state_after(kernel_lines(p), ctx, spec_initial_state_for_program(p, mem), n),
        ),
{
    hide(spec_step);
    hide(run_obligations);
    crate::model_proofs::satisfaction_grid::grid::lemma_unit_satisfaction(s, p, l);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    // Satisfaction supplies a good endpoint m. Compare it with the caller's
    // possibly faulting endpoint n. Uniqueness is for complete traces from
    // the same init and ctx, not for arbitrary prefixes with equal events.
    let m = choose|m: nat| kernel_return(s, p, inp, ctx, mem, m);
    let ret = StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, m));
    lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, outcome);
    lemma_trace_ends_events_adequate_unique(lines, ctx, init, m, ret);
    lemma_trace_events_unique(
        lines,
        ctx,
        init,
        n,
        m,
        spec_collect_trace_events(lines, ctx, init, n),
        spec_collect_trace_events(lines, ctx, init, m),
    );
    lemma_trace_ends_deterministic(lines, ctx, init, n, ret, outcome);
}

/// The domain has a legal input. Every joint stream has a finite run, and
/// on a static unit launch the same fact holds for the original thread relation.
pub proof fn lemma_kernel_nonvacuous(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        kernel_satisfies_spec(s, p, l),
    ensures
        exists|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            ns: Seq<nat>,
            after: Map<int, int>,
        |
            {
                &&& input_valid(s, &inp)
                &&& (static_abi_launch(s, l) ==> cells::binding(s, &inp, l.params@, base, mem))
                &&& (!static_abi_launch(s, l) ==> general::binding(s, l, &inp, base, mem))
                &&& #[trigger] verikernel_model::satisfaction::grid::executed(
                    s,
                    p,
                    l,
                    &inp,
                    general::grid_contexts(l, &inp, base, choices),
                    mem,
                    ns,
                    after,
                )
            },
        unit_launch(l) && static_abi_launch(s, l) ==> (exists|
            inp: InputState,
            ctx: ThreadContext,
            mem: Map<int, int>,
            n: nat,
        |
            {
                &&& input_valid(s, &inp)
                &&& kernel_binding(s, l, &inp, ctx, mem)
                &&& #[trigger] kernel_return(s, p, &inp, ctx, mem, n)
            }),
{
    hide(kernel_return);
    hide(cells::binding);
    hide(verikernel_model::satisfaction::grid::grid_return);
    let inp = choose|inp: InputState| domain_assumptions(s, &inp) && constraints_hold(s, &inp);
    assert(input_valid(s, &inp));
    lemma_kernel_realization(s, p, l, &inp, choices);
    if unit_launch(l) && static_abi_launch(s, l) {
        crate::model_proofs::satisfaction_grid::grid::lemma_unit_satisfaction(s, p, l);
        let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem);
        assert(kernel_execution(s, p, &inp, ctx, mem));
        let n = choose|n: nat| kernel_return(s, p, &inp, ctx, mem, n);
    }
}

/// Little-endian physical realization preserves all 32 bits, including either signed zero.
pub proof fn lemma_u32_store_readback(mem: Map<int, int>, addr: int, word: int)
    requires
        0 <= word < 4294967296,
    ensures
        spec_bytes_initialized(spec_store_u32_le(mem, addr, word), addr, 4),
        spec_load_u32_le(spec_store_u32_le(mem, addr, word), addr) == word,
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(word == word % 256 + 256 * (word / 256));
    assert(word / 256 == (word / 256) % 256 + 256 * (word / 65536));
    assert(word / 65536 == (word / 65536) % 256 + 256 * (word / 16777216));
    assert(0 <= word / 16777216 < 256);
}

/// Specialize the vector realization to one input and one output cell. The particular
/// addresses are used only for existence; execution still ranges over every binding.
pub proof fn lemma_singleton_binding(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        unit_launch_valid(s, l),
        input_valid(s, inp),
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
    ensures
        exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, inp, ctx, mem),
{
    hide(buffer_shape);
    assert forall|i: int| 0 <= i < s.domain.buffers@.len() implies #[trigger] buffer_shape(
        s,
        inp,
        i,
    ) == seq![1int] by {
        assert(i == 0 || i == 1);
    }
    crate::model_proofs::satisfaction::binding::lemma_buffers_binding(s, l, inp);
}

/// For two singleton buffers, the physical existence clause follows from the domain and
/// launch alone. Use `lemma_kernel_execution_intro` separately for every legal binding.
pub proof fn lemma_singleton_kernel_intro(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        spec_valid(s),
        unit_launch_valid(s, l),
        kernel_program_valid(p, l),
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> buffer_shape(s, &inp, 0) == seq![1int] && buffer_shape(
                s,
                &inp,
                1,
            ) == seq![1int],
        forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            kernel_binding(s, l, &inp, ctx, mem) ==> kernel_execution(s, p, &inp, ctx, mem),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(kernel_binding);
    hide(kernel_execution);
    assert forall|inp: InputState| input_valid(s, &inp) implies exists|
        ctx: ThreadContext,
        mem: Map<int, int>,
    |
        kernel_binding(s, l, &inp, ctx, mem) by {
        lemma_singleton_binding(s, l, &inp);
    }
    crate::model_proofs::satisfaction_grid::grid::lemma_unit_satisfaction(s, p, l);
}

} // verus!
}

pub mod binding {
    use verikernel_model::effects::element::ownership as cells;
    use verikernel_model::effects::*;
    use verikernel_model::geometry::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::hardware::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::launch::CoreLaunch;
    use verikernel_model::launch::CoreParamDecl;
    use verikernel_model::launch::CoreParamKind;
    use verikernel_model::launch::DimExpr;
    use verikernel_model::launch::TargetArch;
    use verikernel_model::machine::*;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::binding::*;
    use verikernel_model::satisfaction::*;
    use verimath_model::opspec::expr::*;
    use verimath_model::opspec::semantics::*;
    use verimath_model::opspec::tensor::*;
    use verimath_model::opspec::value::*;
    use verimath_model::opspec::Access;
    use verimath_model::opspec::Expr;
    use verimath_model::opspec::Mode;
    use verimath_model::opspec::OpSpec;
    use verimath_model::opspec::Storage;
    use verimath_model::opspec::TolerancePolicy;
    use verimath_model::opspec::ToleranceScale;
    use verimath_model::CoreDy;
    use vstd::arithmetic::power2::*;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

pub(crate) open spec fn input_byte(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    a: int,
) -> int {
    let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
    let offset = a - ctx.params_u64[b] as int;
    let d = buffer_dtype_at(s, b as int);
    let w = element::width(d) as int;
    let word = old_bits(inp, b as int, seq![offset / w]);
    element::bytes(d, word)[offset % w]
}

/// Disjointness makes the chosen owner unique even when a halfword is
/// immediately adjacent to a word. This image is an existence witness;
/// the execution theorem still quantifies over every admissible image.
pub proof fn lemma_input_image(s: &OpSpec, inp: &InputState, ctx: ThreadContext) -> (mem: Map<
    int,
    int,
>)
    requires
        input_valid(s, inp),
        forall|b: u32| b < s.domain.buffers@.len() ==> interval(s, inp, ctx, b),
        forall|a: u32, b: u32|
            #![trigger ctx.params_u64[a],ctx.params_u64[b]]
            a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a != b ==> element::end(
                s,
                inp,
                ctx,
                a,
            ) <= ctx.params_u64[b] as int || element::end(s, inp, ctx, b)
                <= ctx.params_u64[a] as int,
    ensures
        spec_mem_well_formed(mem),
        forall|a: int| #[trigger]
            mem.dom().contains(a) ==> exists|b: u32| supplies_byte(s, inp, ctx, b, a),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
                let d = buffer_dtype_at(s, b as int);
                let addr = element::at(s, ctx, b, p);
                &&& spec_bytes_initialized(mem, addr, element::width(d))
                &&& element::load(d, mem, addr) == old_bits(inp, b as int, p)
            },
{
    hide(well_formed);
    hide(constraints_hold);
    hide(buffer_shape);
    hide(element::load);
    lemma_int_range(0, 18446744073709551616);
    let mem = Map::new(
        set_int_range(0, 18446744073709551616).filter(
            |a: int| exists|b: u32| supplies_byte(s, inp, ctx, b, a),
        ),
        |a: int| input_byte(s, inp, ctx, a),
    );
    assert forall|a: int| #[trigger] mem.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= mem[a] < 256 by {
        let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
        assert(interval(s, inp, ctx, b));
        let d = buffer_dtype_at(s, b as int);
        let byte = (a - ctx.params_u64[b] as int) % element::width(d) as int;
        assert(0 <= byte < element::width(d) <= 4);
        assert(byte == 0 || byte == 1 || byte == 2 || byte == 3);
    }
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let d = buffer_dtype_at(s, b as int);
        let addr = element::at(s, ctx, b, p);
        &&& spec_bytes_initialized(mem, addr, element::width(d))
        &&& element::load(d, mem, addr) == old_bits(inp, b as int, p)
    } by {
        let addr = element::at(s, ctx, b, p);
        let d = buffer_dtype_at(s, b as int);
        let word = old_bits(inp, b as int, p);
        let base = ctx.params_u64[b] as int;
        let n = buffer_shape(s, inp, b as int)[0];
        assert(interval(s, inp, ctx, b));
        assert(0 <= p[0] < n);
        assert(p =~= seq![p[0]]);
        assert(buffer_input_ok(s, inp, b as int));
        assert(word == ((inp.tensors)(b).at)(p));
        assert(d.finite(word));
        lemma2_to64();
        crate::model_proofs::effects_ownership::element::lemma_bounds(d, base, n, p[0]);
        assert forall|a: int|
            #![trigger mem.dom().contains(a)]
            #![trigger mem[a]]
            addr <= a < addr + element::width(d) implies mem.dom().contains(a) && mem[a]
            == element::bytes(d, word)[a - addr] by {
            assert(supplies_byte(s, inp, ctx, b, a));
            let c = choose|c: u32| supplies_byte(s, inp, ctx, c, a);
            assert(c == b);
            crate::model_proofs::effects_ownership::element::lemma_index(d, base, p[0], a);
            assert(seq![(a - base) / element::width(d) as int] =~= p);
        }
        crate::model_proofs::effects_ownership::element::lemma_readback(d, mem, addr, word);
    }
    mem
}

/// Realize every buffer in its own 2^34-byte slot. This is a witness only:
/// the execution obligation still ranges over every admissible layout.
pub proof fn lemma_buffers_binding(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        vector_parameters(s, l),
        input_valid(s, inp),
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> {
                let sh = #[trigger] buffer_shape(s, inp, i);
                &&& sh.len() == 1
                &&& 1 <= sh[0] <= 4294967296
            },
    ensures
        exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, inp, ctx, mem),
{
    hide(input_valid);
    hide(buffer_shape);
    assert(cells::pointers(s, l.params@));
    assert forall|i: int| 0 <= i < l.params@.len() implies element::supported(
        #[trigger] buffer_dtype_at(s, i),
    ) by {
        assert(l.params@[i].param_id == i);
    }
    let (ctx, mem) = crate::model_proofs::effects_ownership::ownership::lemma_binding_exists(
        s,
        inp,
        l.params@,
        l.target_arch,
        single_thread_coords(),
        |_: nat| 0int,
    );
    assert(kernel_binding(s, l, inp, ctx, mem));
}

/// Either declaration order is allowed. Target, coordinates and scalar
/// requests pass through unchanged. The adjacent layout and absent output
/// bytes are properties of this witness, not requirements on other bindings.
pub proof fn lemma_f32_vector_binding(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    input: u32,
    output: u32,
    n: int,
    target: TargetArch,
    coords: ThreadCoords,
    choices: spec_fn(nat) -> int,
) -> (binding: (ThreadContext, Map<int, int>))
    requires
        input_valid(s, inp),
        s.domain.scalars@.len() == 0 && s.domain.dims@.len() == 0,
        s.domain.buffers@.len() == 2 && params.len() == 2,
        forall|i: int|
            0 <= i < 2 ==> {
                let param = #[trigger] params[i];
                &&& param.param_id == i && param.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
                &&& s.domain.buffers@[i].dtype == Storage::F32
            },
        input < 2 && output < 2,
        access_at(s, input as int) == Some(Access::In),
        access_at(s, output as int) == Some(Access::Out),
        1 <= n <= 4294967296,
        buffer_shape(s, inp, input as int) == seq![n],
        buffer_shape(s, inp, output as int) == seq![n],
    ensures
        ({
            let (ctx, mem) = binding;
            &&& ctx.target_arch == target && ctx.coords == coords && ctx.scalar_choices == choices
            &&& f32_binding(s, inp, params, ctx, mem)
            &&& forall|a: int|
                ctx.params_u64[output] as int <= a < f32_end(s, inp, ctx, output)
                    ==> !#[trigger] mem.dom().contains(a)
        }),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(spec_load_u32_le);
    assert((input == 0 && output == 1) || (input == 1 && output == 0));
    // Adjacent half-open intervals meet at split without sharing a byte.
    // At n = 2^32 the last index still fits u32, but n and both byte
    // lengths do not. Compute in int and narrow only the proven base.
    let split = 4 + 4 * n;
    assert(0 <= n - 1 <= u32::MAX);
    assert(4 < split < split + 4 * n <= u64::MAX);
    let ctx = ThreadContext {
        target_arch: target,
        coords,
        scalar_choices: choices,
        params_u32: Map::empty(),
        params_u64: Map::empty().insert(input, 4u64).insert(output, split as u64),
    };
    assert(f32_end(s, inp, ctx, input) == ctx.params_u64[output] as int);
    assert(f32_end(s, inp, ctx, output) == split + 4 * n);
    assert(params[input as int].param_id == input);
    assert(params[output as int].param_id == output);
    let mem = lemma_input_image(s, inp, ctx);
    assert forall|a: int|
        split <= a < f32_end(s, inp, ctx, output) implies !#[trigger] mem.dom().contains(a) by {
        if mem.dom().contains(a) {
            let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
            assert(b == input);
        }
    }
    assert(f32_binding(s, inp, params, ctx, mem));
    (ctx, mem)
}

} // verus!
}

pub mod guards {
    use verikernel_model::ir::FlatPtxLine;
    use verikernel_model::operational::*;
    use verikernel_model::satisfaction::grouped::barrier::warpgroup;
    use verikernel_model::satisfaction::guards::*;
    use vstd::prelude::*;

    verus! {

/// The first aligned instruction after the test suffices even if a nested
/// region contains many more. The length represents an empty suffix of sites.
pub proof fn lemma_nearest(lines: Seq<FlatPtxLine>, pc: int, nearest: int, scope: Scope)
    requires
        0 <= pc < nearest <= lines.len(),
        nearest < lines.len() ==> aligned(lines[nearest], scope),
        forall|i: int| pc < i < nearest ==> !aligned(#[trigger] lines[i], scope),
    ensures
        controls(lines, pc, scope) == (nearest < join(lines, pc)),
{
    if nearest < join(lines, pc) {
        assert(lines[pc] is BranchIf);
        assert(aligned(lines[nearest], scope));
    }
}

} // verus!
}
