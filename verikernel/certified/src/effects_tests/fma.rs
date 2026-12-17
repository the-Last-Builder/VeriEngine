//! A single rounded FMA implements the independent real formula x + 2^-24.
mod execution;
mod math;

use self::execution::*;
use self::math::*;
use verikernel_hardware_numerics::scalar::*;
use verikernel_ptx_semantics::effects::*;
use verikernel_ptx_semantics::ideal::*;
use verikernel_ptx_semantics::ir::KernelProgram;
use verikernel_ptx_semantics::operational::*;
use verikernel_ptx_semantics::satisfaction::*;
use verikernel_spec_model::opspec::expr::*;
use verikernel_spec_model::opspec::semantics::*;
use verikernel_spec_model::opspec::value::*;
use verikernel_spec_model::opspec::{OpSpec, Storage};
use verikernel_spec_model::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
use vstd::prelude::*;

verus! {

const ONE: DimExpr = DimExpr::Const { val: 1 };

spec fn fma_launch(l: &CoreLaunch) -> bool {
    &&& l.target_arch == TargetArch::Sm90a || l.target_arch == TargetArch::Sm120a
    &&& l.entry_name@ == seq![b's', b'h', b'i', b'f', b't']
    &&& l.block == [1, 1, 1] && l.grid == [ONE, ONE, ONE]
    &&& l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0 && l.max_smem_limit == 0
    &&& l.maxnreg is None
    &&& l.shared_regions@.len() == 0 && l.tensor_maps@.len() == 0
    &&& l.params@.len() == 2
    &&& l.params@[0].name@ == seq![b's', b'r', b'c']
    &&& l.params@[0].param_id == 0 && l.params@[0].kind == (CoreParamKind::Ptr { buf_id: 0 })
    &&& l.params@[1].name@ == seq![b'd', b's', b't']
    &&& l.params@[1].param_id == 1 && l.params@[1].kind == (CoreParamKind::Ptr { buf_id: 1 })
}

proof fn lemma_fma_static(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, tight: bool, addend: u32)
    requires
        fma_spec(s, tight),
        fma_program(p, addend),
        fma_launch(l),
    ensures
        f32_launch_valid(s, l),
        kernel_program_valid(p, l),
{
    assert(kernel_symbol(l.entry_name@));
    assert(kernel_symbol(l.params@[0].name@));
    assert(kernel_symbol(l.params@[1].name@));
    assert(l.params@[0].name@[0] != l.params@[1].name@[0]);
    assert(f32_launch_valid(s, l));
    lemma_fma_program_valid(s, p, l, addend);
}

/// Compare both variants to the same formula. The physical policy alone accepts
/// either program for every legal input at the original budget.
proof fn lemma_fma_observation(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    tight: bool,
    addend: u32,
)
    requires
        fma_spec(s, tight),
        fma_program(p, addend),
        kernel_binding(s, l, inp, ctx, mem),
        addend == 0x33800000 || addend == 0,
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = spec_collect_trace_events(lines, ctx, init, 7);
            let end = spec_trace_state_after(lines, ctx, init, 7);
            let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
            &&& spec_trace_events(lines, ctx, init, 7, events)
            &&& spec_trace_outcome(lines, ctx, init, 7) == StepOutcome::Terminated(end)
            &&& f32_accesses_allowed(s, inp, ctx, events) && f32_store_coverage(s, inp, ctx, events)
            &&& ideal_outputs_match(s, inp, lines, ctx, init, 7) == (addend == 0x33800000)
            &&& !tight ==> outputs_numeric_satisfied(s, inp, &exec)
            &&& old_bits(inp, 0, seq![0int]) == 0x3f800000 ==> (exec.bits)(1, seq![0int])
                == 0x3f800000
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ideal_after);
    hide(ideal_word);
    hide(input_valid);
    hide(old_bits);
    hide(buffer_shape);
    hide(f32_observation);
    hide(fma_rn_f32);
    hide(outputs_numeric_satisfied);
    hide(Storage::decode);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
    let pos = seq![0int];
    let x = old_bits(inp, 0, pos);
    lemma_fma_trace(s, p, l, inp, ctx, mem, tight, addend);
    lemma_fma_shape(s, tight, inp);
    lemma_fma_reference(s, tight, inp);
    lemma_fma_result(l.target_arch, x, addend as int);
    let reference = eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body);
    assert(reference_value_defined(Storage::F32, reference));
    assert(ctx.params_u64.dom().contains(1));
    let v = ideal_after(lines, ctx, init, 7)->Some_0;
    let end = spec_trace_state_after(lines, ctx, init, 7);
    let expected = Some(value_to_number(reference).x);
    assert((ideal_word(end, v, f32_address(ctx, 1, pos)) == expected) == (addend == 0x33800000));
    if addend == 0x33800000 {
        assert(ideal_outputs_match(s, inp, lines, ctx, init, 7));
    } else if ideal_outputs_match(s, inp, lines, ctx, init, 7) {
        assert(ideal_word(end, v, f32_address(ctx, s.math.outputs@[0].target, pos)) == expected);
    }
    if x == 0x3f800000 {
        lemma_fma_tie(l.target_arch);
    }
    if !tight {
        lemma_fma_outputs(s, inp, &exec, l.target_arch, addend as int);
    }
}

proof fn lemma_fma_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        fma_spec(s, false),
        fma_program(p, 0x33800000),
        fma_launch(l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(kernel_binding);
    hide(kernel_execution);
    hide(spec_valid);
    hide(f32_launch_valid);
    hide(kernel_program_valid);
    hide(input_valid);
    hide(ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(f32_observation);
    hide(spec_step);
    lemma_fma_valid(s, false);
    lemma_fma_static(s, p, l, false, 0x33800000);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies kernel_execution(s, p, &inp, ctx, mem) by {
        lemma_fma_observation(s, p, l, &inp, ctx, mem, false, 0x33800000);
        let events = spec_collect_trace_events(
            kernel_lines(p),
            ctx,
            spec_initial_state_for_program(p, mem),
            7,
        );
        lemma_kernel_execution_intro(s, p, l, &inp, ctx, mem, 7, events);
    }
    lemma_f32_singleton_kernel_intro(s, p, l);
}

/// Change only the addend or only the absolute budget. Both kernels are legal,
/// return normally at one, and satisfy the access, coverage and precision obligations.
proof fn lemma_fma_counterexample(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, tight: bool)
    requires
        fma_spec(s, tight),
        fma_program(
            p,
            if tight {
                0x33800000
            } else {
                0
            },
        ),
        fma_launch(l),
    ensures
        spec_valid(s),
        f32_launch_valid(s, l),
        kernel_program_valid(p, l),
        !kernel_satisfies_spec(s, p, l),
{
    hide(kernel_satisfies_spec);
    hide(spec_valid);
    hide(input_valid);
    hide(f32_launch_valid);
    hide(kernel_program_valid);
    hide(ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(effects_satisfied);
    hide(spec_step);
    hide(f32_observation);
    let addend = if tight {
        0x33800000u32
    } else {
        0u32
    };
    lemma_fma_valid(s, tight);
    lemma_fma_static(s, p, l, tight, addend);
    lemma_fma_constants();
    lemma_fma_input(s, tight, 0x3f800000);
    let inp = fma_input(0x3f800000);
    lemma_f32_singleton_binding(s, l, &inp);
    let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
        kernel_binding(s, l, &inp, ctx, mem);
    lemma_fma_observation(s, p, l, &inp, ctx, mem, tight, addend);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let exec = f32_observation(s, &inp, lines, ctx, init, 7, Storage::F32);
    let events = spec_collect_trace_events(lines, ctx, init, 7);
    lemma_initial_state_well_formed(p, mem);
    lemma_f32_trace_effects(s, &inp, l.params@, lines, ctx, init, 7, events, Storage::F32);
    assert(acc_dtype_satisfied(s, &exec)) by {
        reveal(f32_observation);
    }
    assert((exec.bits)(1, seq![0int]) == 0x3f800000);
    lemma_fma_at_one(s, tight, &exec);
    assert(ideal_outputs_match(s, &inp, lines, ctx, init, 7) == tight);
    assert(outputs_numeric_satisfied(s, &inp, &exec) == !tight);
    assert(run_obligations(s, &inp, &exec) == !tight);
    if kernel_satisfies_spec(s, p, l) {
        lemma_kernel_outcome(
            s,
            p,
            l,
            &inp,
            ctx,
            mem,
            7,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, 7)),
        );
    }
}

fn fma_launch_example(arch: TargetArch) -> (l: CoreLaunch)
    requires
        arch == TargetArch::Sm90a || arch == TargetArch::Sm120a,
    ensures
        fma_launch(&l),
        l.target_arch == arch,
{
    let src = CoreParamDecl {
        param_id: 0,
        name: vec![b's', b'r', b'c'],
        kind: CoreParamKind::Ptr { buf_id: 0 },
    };
    let dst = CoreParamDecl {
        param_id: 1,
        name: vec![b'd', b's', b't'],
        kind: CoreParamKind::Ptr { buf_id: 1 },
    };
    let l = CoreLaunch {
        entry_name: vec![b's', b'h', b'i', b'f', b't'],
        target_arch: arch,
        block: [1, 1, 1],
        grid: [ONE, ONE, ONE],
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 0,
        maxnreg: None,
        params: vec![src, dst],
        shared_regions: vec![],
        tensor_maps: vec![],
    };
    proof {
        assert(l.entry_name@ =~= seq![b's', b'h', b'i', b'f', b't']);
        assert(l.params@[0].name@ =~= seq![b's', b'r', b'c']);
        assert(l.params@[1].name@ =~= seq![b'd', b's', b't']);
    }
    l
}

fn fma_examples()
    ensures
        exists|
            s: OpSpec,
            tight: OpSpec,
            p: KernelProgram,
            wrong: KernelProgram,
            h: CoreLaunch,
            b: CoreLaunch,
        |
            #![trigger kernel_satisfies_spec(&s, &p, &h), kernel_satisfies_spec(&s, &wrong, &b), kernel_satisfies_spec(&tight, &p, &b)]
            {
                &&& fma_spec(&s, false) && fma_spec(&tight, true)
                &&& fma_program(&p, 0x33800000) && fma_program(&wrong, 0)
                &&& fma_launch(&h) && h.target_arch == TargetArch::Sm90a
                &&& fma_launch(&b) && b.target_arch == TargetArch::Sm120a
                &&& kernel_satisfies_spec(&s, &p, &h) && kernel_satisfies_spec(&s, &p, &b)
                &&& !kernel_satisfies_spec(&s, &wrong, &h) && !kernel_satisfies_spec(&s, &wrong, &b)
                &&& !kernel_satisfies_spec(&tight, &p, &h) && !kernel_satisfies_spec(&tight, &p, &b)
            },
{
    let s = fma_spec_example(false);
    let tight = fma_spec_example(true);
    let p = fma_program_example(0x33800000);
    let wrong = fma_program_example(0);
    let hopper = fma_launch_example(TargetArch::Sm90a);
    let blackwell = fma_launch_example(TargetArch::Sm120a);
    proof {
        lemma_fma_satisfies_spec(&s, &p, &hopper);
        lemma_fma_satisfies_spec(&s, &p, &blackwell);
        lemma_fma_counterexample(&s, &wrong, &hopper, false);
        lemma_fma_counterexample(&s, &wrong, &blackwell, false);
        lemma_fma_counterexample(&tight, &p, &hopper, true);
        lemma_fma_counterexample(&tight, &p, &blackwell, true);
    }
}

} // verus!
