//! Total correctness of scalar and grid copies over structured inputs. The fixtures match
//! the frozen slice example; neither source parsing nor assembly is part of the theorem.
mod execution;
mod formation;
mod grid;
mod math;
mod vector;

use self::execution::*;
use self::math::*;
use super::{cells, lemma_f32_pair, lemma_unit_words};
use crate::model_proofs::effects::core::*;
use crate::model_proofs::ideal::core::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::satisfaction::core::*;
use verikernel_model::effects::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::readable_buffer;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

const ONE: DimExpr = DimExpr::Const { val: 1 };

spec fn copy_launch(l: &CoreLaunch) -> bool {
    copy_launch_fields(l) && l.entry_name@ == seq![b'c', b'o', b'p', b'y']
}

spec fn indexed_copy_name() -> Seq<u8> {
    seq![b'i', b'n', b'd', b'e', b'x', b'e', b'd', b'_', b'c', b'o', b'p', b'y']
}

spec fn indexed_copy_launch(l: &CoreLaunch) -> bool {
    copy_launch_fields(l) && l.entry_name@ == indexed_copy_name()
}

spec fn copy_launch_fields(l: &CoreLaunch) -> bool {
    &&& l.target_arch == TargetArch::Sm90a || l.target_arch == TargetArch::Sm120a
    &&& l.block == [1, 1, 1]
    &&& l.grid == [ONE, ONE, ONE]
    &&& l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0 && l.max_smem_limit == 0
    &&& l.maxnreg is None
    &&& l.shared_regions@.len() == 0 && l.tensor_maps@.len() == 0
    &&& l.params@.len() == 2
    &&& l.params@[0].name@ == seq![b's', b'r', b'c']
    &&& l.params@[0].param_id == 0 && l.params@[0].kind == (CoreParamKind::Ptr { buf_id: 0 })
    &&& l.params@[1].name@ == seq![b'd', b's', b't']
    &&& l.params@[1].param_id == 1 && l.params@[1].kind == (CoreParamKind::Ptr { buf_id: 1 })
}

proof fn lemma_copy_launch_valid(s: &OpSpec, l: &CoreLaunch)
    requires
        copy_spec(s),
        copy_launch(l) || indexed_copy_launch(l),
    ensures
        unit_launch_valid(s, l),
{
    assert(kernel_symbol(l.entry_name@));
    assert(kernel_symbol(l.params@[0].name@));
    assert(kernel_symbol(l.params@[1].name@));
    assert(l.params@[0].name@[0] != l.params@[1].name@[0]);
}

/// Use the same final memory for both the ideal formula and the independent numerical budget.
proof fn lemma_copy_observation(s: &OpSpec, inp: &InputState, exec: &Execution)
    requires
        copy_spec(s),
        input_valid(s, inp),
        buffer_shape(s, inp, 1) == seq![1int],
        (exec.bits)(1, seq![0int]) == old_bits(inp, 0, seq![0int]),
    ensures
        f32_transport_algebraic(s, inp, exec),
        outputs_numeric_satisfied(s, inp, exec),
{
    hide(outputs_numeric_satisfied);
    lemma_copy_outputs(s, inp, exec);
    lemma_singleton_position();
}

proof fn lemma_copy_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        copy_spec(s),
        copy_program(p),
        copy_launch(l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    lemma_copy_transport(s, p, l);
}

proof fn lemma_indexed_copy_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        copy_spec(s),
        indexed_copy_program(p, 0),
        indexed_copy_launch(l),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    lemma_copy_transport(s, p, l);
}

proof fn lemma_copy_transport(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        copy_spec(s),
        (copy_program(p) && copy_launch(l)) || (indexed_copy_program(p, 0) && indexed_copy_launch(
            l,
        )),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(spec_valid);
    hide(input_valid);
    hide(unit_launch_valid);
    hide(kernel_program_valid);
    hide(kernel_execution);
    hide(f32_transport_algebraic);
    hide(ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(f32_observation);
    lemma_copy_valid(s);
    lemma_copy_launch_valid(s, l);
    lemma_copy_program_valid(s, p, l, 0);
    lemma_f32_pair(s);
    assert forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) implies kernel_execution(s, p, &inp, ctx, mem) by {
        crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
            s,
            &inp,
            l.params@,
            ctx,
            mem,
        );
        lemma_copy_trace(s, p, l, &inp, ctx, mem);
        let init = spec_initial_state_for_program(p, mem);
        let lines = kernel_lines(p);
        let n = p.body@.len();
        let events = spec_collect_trace_events(lines, ctx, init, n);
        let exec = f32_observation(s, &inp, lines, ctx, init, n, Storage::F32);
        lemma_copy_observation(s, &inp, &exec);
        lemma_initial_state_well_formed(p, mem);
        lemma_f32_trace_effects(s, &inp, l.params@, lines, ctx, init, n, events, Storage::F32);
        lemma_transport_outputs_match(s, &inp, l.params@, lines, ctx, init, n);
        lemma_unit_words(s, &inp, lines, ctx, init, n);
        lemma_kernel_execution_intro(s, p, l, &inp, ctx, mem, n, events);
    }
    lemma_singleton_kernel_intro(s, p, l);
}

fn copy_launch_example(arch: TargetArch) -> (l: CoreLaunch)
    requires
        arch == TargetArch::Sm90a || arch == TargetArch::Sm120a,
    ensures
        copy_launch(&l),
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
        entry_name: vec![b'c', b'o', b'p', b'y'],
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
        assert(l.entry_name@ =~= seq![b'c', b'o', b'p', b'y']);
        assert(l.params@[0].name@ =~= seq![b's', b'r', b'c']);
        assert(l.params@[1].name@ =~= seq![b'd', b's', b't']);
    }
    l
}

/// One frozen specification and one program witness the theorem on both targets.
fn copy_examples()
    ensures
        exists|s: OpSpec, p: KernelProgram, h: CoreLaunch, b: CoreLaunch|
            {
                &&& copy_spec(&s) && copy_program(&p)
                &&& copy_launch(&h) && h.target_arch == TargetArch::Sm90a
                &&& copy_launch(&b) && b.target_arch == TargetArch::Sm120a
                &&& #[trigger] kernel_satisfies_spec(&s, &p, &h)
                &&& #[trigger] kernel_satisfies_spec(&s, &p, &b)
            },
{
    let s = copy_spec_example();
    let p = copy_program_example();
    let hopper = copy_launch_example(TargetArch::Sm90a);
    let blackwell = copy_launch_example(TargetArch::Sm120a);
    proof {
        lemma_copy_satisfies_spec(&s, &p, &hopper);
        lemma_copy_satisfies_spec(&s, &p, &blackwell);
        lemma_kernel_nonvacuous(&s, &p, &hopper, |_: nat, _: nat| 0int);
        lemma_kernel_nonvacuous(&s, &p, &blackwell, |_: nat, _: nat| 0int);
    }
}

fn indexed_copy_launch_example(arch: TargetArch) -> (l: CoreLaunch)
    requires
        arch == TargetArch::Sm90a || arch == TargetArch::Sm120a,
    ensures
        indexed_copy_launch(&l),
        l.target_arch == arch,
{
    let mut l = copy_launch_example(arch);
    l.entry_name = vec![b'i', b'n', b'd', b'e', b'x', b'e', b'd', b'_', b'c', b'o', b'p', b'y'];
    proof {
        assert(l.entry_name@ =~= indexed_copy_name());
    }
    l
}

/// A legal zero input with the adjacent output bytes also initialized to zero.
proof fn lemma_adjacent_words(s: &OpSpec, l: &CoreLaunch) -> (binding: (
    InputState,
    ThreadContext,
    Map<int, int>,
))
    requires
        copy_spec(s),
        spec_valid(s),
        unit_launch_valid(s, l),
    ensures
        ({
            let (inp, ctx, mem) = binding;
            &&& kernel_binding(s, l, &inp, ctx, mem)
            &&& ctx.params_u64[0] == 4 && ctx.params_u64[1] == 8
            &&& spec_bytes_initialized(mem, 8, 4)
        }),
{
    hide(well_formed);
    hide(formula_defined);
    let inp = InputState {
        dims: |_: u32| 0int,
        scalar_bits: |_: u32| 0int,
        tensors: |_: u32| bit_tensor(seq![1int], true, |_: Shape| 0int),
    };
    let ctx = ThreadContext {
        target_arch: l.target_arch,
        scalar_choices: |_: nat| 0int,
        coords: single_thread_coords(),
        params_u32: Map::empty(),
        params_u64: Map::empty().insert(0u32, 4u64).insert(1u32, 8u64),
    };
    let mem = Map::new(set![4int, 5, 6, 7, 8, 9, 10, 11], |_: int| 0int);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(input_valid(s, &inp)) by {
        vstd::arithmetic::power2::lemma2_to64();
        assert(buffer_shape(s, &inp, 0) =~= seq![1int]);
        assert(buffer_shape(s, &inp, 1) =~= seq![1int]);
        assert(buffer_input_ok(s, &inp, 0));
        assert(buffer_input_ok(s, &inp, 1));
    }
    assert(f32_binding(s, &inp, l.params@, ctx, mem)) by {
        assert(l.params@[0].param_id == 0 && l.params@[1].param_id == 1);
        assert forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, &inp, b, pos) && readable_buffer(s, b as int) implies {
            let addr = f32_address(ctx, b, pos);
            &&& spec_bytes_initialized(mem, addr, 4)
            &&& spec_load_u32_le(mem, addr) == old_bits(&inp, b as int, pos)
        } by {
            assert(b == 0 && pos[0] == 0);
        }
    }
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        &inp,
        l.params@,
        ctx,
        mem,
    );
    (inp, ctx, mem)
}

/// Both triples execute and Ret is reached. With adjacent, initialized words at
/// 4 and 8, index one reads the output at 8 and writes an unowned byte at 12.
proof fn lemma_index_one_violation(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        copy_spec(s),
        indexed_copy_program(p, 1),
        indexed_copy_launch(l),
    ensures
        spec_valid(s),
        unit_launch_valid(s, l),
        kernel_program_valid(p, l),
        !kernel_satisfies_spec(s, p, l),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(kernel_satisfies_spec);
    hide(kernel_program_valid);
    hide(ideal_outputs_match);
    hide(run_obligations);
    hide(input_valid);
    hide(spec_valid);
    hide(buffer_shape);
    lemma_copy_valid(s);
    lemma_copy_launch_valid(s, l);
    lemma_copy_program_valid(s, p, l, 1);
    let (inp, ctx, mem) = lemma_adjacent_words(s, l);
    lemma_f32_pair(s);
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        &inp,
        l.params@,
        ctx,
        mem,
    );
    lemma_indexed_copy_steps(p, ctx, mem, 1);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(lines, ctx, init, 9);
    assert(events[0].addr == 8 && f32_store_at(events, 1, 12));
    lemma_f32_unowned_byte(s, &inp, l.params@, ctx, mem, events, 1, 12);
    crate::model_proofs::effects_ownership::words::lemma_permissions(s, &inp, ctx, events);
    assert(!cells::accesses_allowed(s, &inp, ctx, events));
    if kernel_satisfies_spec(s, p, l) {
        lemma_kernel_outcome(s, p, l, &inp, ctx, mem, 9, spec_trace_outcome(lines, ctx, init, 9));
    }
}

/// The same specification and launches distinguish the two index immediates.
fn indexed_copy_examples(hints: &[[u32; 6]])
    ensures
        exists|s: OpSpec, p: KernelProgram, bad: KernelProgram, h: CoreLaunch, b: CoreLaunch|
            {
                &&& copy_spec(&s) && indexed_copy_program(&p, 0) && indexed_copy_program(&bad, 1)
                &&& indexed_copy_launch(&h) && h.target_arch == TargetArch::Sm90a
                &&& indexed_copy_launch(&b) && b.target_arch == TargetArch::Sm120a
                &&& #[trigger] kernel_satisfies_spec(&s, &p, &h)
                &&& #[trigger] kernel_satisfies_spec(&s, &p, &b)
                &&& #[trigger] kernel_program_valid(&bad, &h) && kernel_program_valid(&bad, &b)
                &&& !kernel_satisfies_spec(&s, &bad, &h) && !kernel_satisfies_spec(&s, &bad, &b)
            },
{
    let s = copy_spec_example();
    let p = indexed_copy_program_example(0);
    let bad = indexed_copy_program_example(1);
    let hopper = indexed_copy_launch_example(TargetArch::Sm90a);
    let blackwell = indexed_copy_launch_example(TargetArch::Sm120a);
    let _ = indexed_copy_accesses(&hopper, &p, 0, hints);
    let _ = indexed_copy_accesses(&blackwell, &p, 0, hints);
    let _ = indexed_copy_accesses(&hopper, &bad, 1, hints);
    let _ = indexed_copy_accesses(&blackwell, &bad, 1, hints);
    proof {
        lemma_indexed_copy_satisfies_spec(&s, &p, &hopper);
        lemma_indexed_copy_satisfies_spec(&s, &p, &blackwell);
        lemma_kernel_nonvacuous(&s, &p, &hopper, |_: nat, _: nat| 0int);
        lemma_kernel_nonvacuous(&s, &p, &blackwell, |_: nat, _: nat| 0int);
        lemma_index_one_violation(&s, &bad, &hopper);
        lemma_index_one_violation(&s, &bad, &blackwell);
    }
}

} // verus!
