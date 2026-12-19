//! A single rounded FMA implements the independent real formula x + 2^-24.
mod execution;
mod math;

use self::execution::*;
use self::math::*;
use super::{cells, lemma_f32_pair, lemma_unit_words};
use crate::model_proofs::effects::core::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::satisfaction::core::*;
use verikernel_model::effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::{FlatPtxLine, KernelProgram};
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::inside;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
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
        unit_launch_valid(s, l),
        kernel_program_valid(p, l),
{
    assert(kernel_symbol(l.entry_name@));
    assert(kernel_symbol(l.params@[0].name@));
    assert(kernel_symbol(l.params@[1].name@));
    assert(l.params@[0].name@[0] != l.params@[1].name@[0]);
    assert(unit_launch_valid(s, l));
    lemma_fma_program_valid(s, p, l, addend);
}

// Reduce the quantified ideal image check to the one declared F32 output.
proof fn lemma_fma_image(
    s: &OpSpec,
    tight: bool,
    inp: &InputState,
    ctx: ThreadContext,
    end: ThreadState,
    v: IdealValues,
)
    requires
        fma_spec(s, tight),
        input_valid(s, inp),
        ctx.params_u64.dom().contains(1),
    ensures
        ideal_image_matches(s, inp, ctx, end, v) == (ideal_word(end, v, ctx.params_u64[1] as int)
            == Some(Cut::point(Storage::F32.decode(old_bits(inp, 0, seq![0int])) + two(-24)))),
{
    hide(ideal_word);
    hide(input_valid);
    hide(buffer_shape);
    hide(old_bits);
    hide(Storage::decode);
    hide(eval_expr);
    lemma_fma_shape(s, tight, inp);
    lemma_fma_reference(s, tight, inp);
    let pos = seq![0int];
    let reference = eval_expr(s, inp, pos, seq![], &s.math.outputs@[0].body);
    let word = ideal_word(end, v, ctx.params_u64[1] as int);
    assert(reference_value_defined(Storage::F32, reference));
    assert(element::at(s, ctx, 1, pos) == ctx.params_u64[1] as int);
    assert(ideal_cell(end, v, buffer_dtype_at(s, 1), element::at(s, ctx, 1, pos)) == word);
    assert(quantity::agrees(reference, word) == (word == Some(
        Cut::point(value_to_number(reference).x),
    )));
    if ideal_image_matches(s, inp, ctx, end, v) {
        assert(inside(buffer_shape(s, inp, s.math.outputs@[0].target as int), pos));
        assert(quantity::agrees(reference, word));
    } else if quantity::agrees(reference, word) {
        assert(ideal_image_matches(s, inp, ctx, end, v));
    }
}

proof fn lemma_fma_values(
    s: &OpSpec,
    inp: &InputState,
    exec: &Execution,
    arch: TargetArch,
    tight: bool,
    addend: u32,
)
    requires
        fma_spec(s, tight),
        input_valid(s, inp),
        addend == 0x33800000 || addend == 0,
        fma_rn_f32(arch, old_bits(inp, 0, seq![0int]), 0x3f800000, addend as int).allows(
            (exec.bits)(1, seq![0int]),
        ),
    ensures
        !tight ==> outputs_numeric_satisfied(s, inp, exec),
        old_bits(inp, 0, seq![0int]) == 0x3f800000 ==> (exec.bits)(1, seq![0int]) == 0x3f800000,
        ({
            let t = Storage::F32;
            let x = t.decode(old_bits(inp, 0, seq![0int]));
            (x * t.decode(0x3f800000) + t.decode(addend as int) == x + two(-24)) == (addend
                == 0x33800000)
        }),
{
    hide(fma_spec);
    hide(input_valid);
    hide(old_bits);
    hide(ScalarResult::allows);
    hide(fma_rn_f32);
    hide(outputs_numeric_satisfied);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Storage::castable);
    hide(eval_expr);
    hide(two);
    let x = old_bits(inp, 0, seq![0int]);
    lemma_fma_reference(s, tight, inp);
    lemma_fma_result(arch, x, addend as int);
    if x == 0x3f800000 {
        lemma_fma_tie(arch);
        let y = (exec.bits)(1, seq![0int]);
        if addend == 0 {
            assert(fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0).allows(y));
        } else {
            assert(fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(y));
        }
        assert(y == 0x3f800000);
    }
    if !tight {
        lemma_fma_outputs(s, inp, exec, arch, addend as int);
    }
}

/// Compare both variants to the same formula. The physical policy alone accepts
/// either program for every legal input at the original budget.
proof fn lemma_fma_observation(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    arch: TargetArch,
    tight: bool,
    addend: u32,
)
    requires
        fma_spec(s, tight),
        input_valid(s, inp),
        ctx.params_u64.dom().contains(1),
        addend == 0x33800000 || addend == 0,
        ({
            let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
            let x = old_bits(inp, 0, seq![0int]);
            let t = Storage::F32;
            let v = ideal_after(lines, ctx, init, 7);
            let end = spec_trace_state_after(lines, ctx, init, 7);
            &&& fma_rn_f32(arch, x, 0x3f800000, addend as int).allows((exec.bits)(1, seq![0int]))
            &&& v is Some && ideal_word(end, v->Some_0, ctx.params_u64[1] as int) == Some(
                Cut::point(t.decode(x) * t.decode(0x3f800000) + t.decode(addend as int)),
            )
        }),
    ensures
        ({
            let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
            &&& ideal_outputs_match(s, inp, lines, ctx, init, 7) == (addend == 0x33800000)
            &&& !tight ==> outputs_numeric_satisfied(s, inp, &exec)
            &&& old_bits(inp, 0, seq![0int]) == 0x3f800000 ==> (exec.bits)(1, seq![0int])
                == 0x3f800000
        }),
{
    hide(spec_trace_state_after);
    hide(ideal_after);
    hide(ideal_word);
    hide(ideal_image_matches);
    hide(f32_observation);
    hide(input_valid);
    hide(old_bits);
    hide(fma_rn_f32);
    hide(outputs_numeric_satisfied);
    hide(Storage::decode);
    hide(two);
    let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
    lemma_fma_values(s, inp, &exec, arch, tight, addend);
    let v = ideal_after(lines, ctx, init, 7)->Some_0;
    let end = spec_trace_state_after(lines, ctx, init, 7);
    let t = Storage::F32;
    let x = t.decode(old_bits(inp, 0, seq![0int]));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(
        x * t.decode(0x3f800000) + t.decode(addend as int),
        x + two(-24),
    );
    lemma_fma_image(s, tight, inp, ctx, end, v);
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
    hide(unit_launch_valid);
    hide(kernel_program_valid);
    hide(input_valid);
    hide(ideal_outputs_match);
    hide(unit_observation);
    hide(outputs_numeric_satisfied);
    hide(f32_observation);
    hide(spec_step);
    lemma_fma_valid(s, false);
    lemma_fma_static(s, p, l, false, 0x33800000);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies kernel_execution(s, p, &inp, ctx, mem) by {
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        lemma_fma_trace(s, p, l, &inp, ctx, mem, false, 0x33800000);
        let events = spec_collect_trace_events(lines, ctx, init, 7);
        lemma_kernel_execution_intro(s, p, l, &inp, ctx, mem, 7, events);
    }
    lemma_singleton_kernel_intro(s, p, l);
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
        unit_launch_valid(s, l),
        kernel_program_valid(p, l),
        !kernel_satisfies_spec(s, p, l),
{
    hide(kernel_satisfies_spec);
    hide(spec_valid);
    hide(input_valid);
    hide(unit_launch_valid);
    hide(kernel_program_valid);
    hide(ideal_outputs_match);
    hide(unit_observation);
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
    lemma_singleton_binding(s, l, &inp);
    let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
        kernel_binding(s, l, &inp, ctx, mem);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    lemma_fma_trace(s, p, l, &inp, ctx, mem, tight, addend);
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
