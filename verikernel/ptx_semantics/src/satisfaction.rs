//! Total correctness of a structured kernel under the deterministic, single-thread PTX
//! semantics. The program supplies the body and register banks; the launch supplies its
//! entire signature and target. This is not a claim about source bytes or assembled code.
use crate::effects::*;
use crate::ir::*;
use crate::machine::*;
use crate::operational::*;
use verikernel_hardware_numerics::spec_hw_profile;
use verikernel_spec_model::opspec::expr::{access_at, readable_buffer};
use verikernel_spec_model::opspec::semantics::*;
use verikernel_spec_model::opspec::tensor::Shape;
use verikernel_spec_model::opspec::{Access, OpSpec, Storage};
use verikernel_spec_model::{CoreLaunch, CoreParamKind, DimExpr};
use vstd::arithmetic::power2::lemma2_to64;
use vstd::prelude::*;

verus! {

/// Reserve the generated `L_` label namespace and the PTX discard operand `_`.
pub open spec fn kernel_symbol(name: Seq<u8>) -> bool {
    &&& name.len() > 0
    &&& !(name.len() == 1 && name[0] == b'_')
    &&& !(name.len() >= 2 && name[0] == b'L' && name[1] == b'_')
    &&& forall|i: int|
        0 <= i < name.len() ==> {
            let c = #[trigger] name[i];
            b'A' <= c <= b'Z' || b'a' <= c <= b'z' || c == b'_' || (i > 0 && b'0' <= c <= b'9')
        }
}

/// One .u64 pointer per buffer, in declaration order. The parameter area is bounded by
/// the 32,764-byte kernel argument limit on these targets. Positive extents and physical
/// address-space fit are required for *each* input by the realization clause below.
pub open spec fn f32_launch_valid(s: &OpSpec, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    &&& hw.target_arch == l.target_arch
    &&& kernel_symbol(l.entry_name@)
    &&& l.block[0] == 1 && l.block[1] == 1 && l.block[2] == 1
    &&& l.grid[0] == (DimExpr::Const { val: 1 })
    &&& l.grid[1] == (DimExpr::Const { val: 1 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0
    &&& l.max_smem_limit <= hw.caps.max_smem_bytes
    &&& l.shared_regions@.len() == 0 && l.tensor_maps@.len() == 0
    &&& s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0
    &&& l.params@.len() == s.domain.buffers@.len() && 8 * l.params@.len() <= 32764
    &&& forall|i: int|
        0 <= i < l.params@.len() ==> {
            let param = #[trigger] l.params@[i];
            &&& param.param_id == i && param.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
            &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
            &&& s.domain.buffers@[i].dtype == Storage::F32
            &&& s.domain.buffers@[i].shape@.len() == 1
        }
    &&& forall|i: int, j: int|
        0 <= i < j < l.params@.len() ==> (#[trigger] l.params@[i]).name@ != (
        #[trigger] l.params@[j]).name@
}

pub open spec fn kernel_lines(p: &KernelProgram) -> Seq<FlatPtxLine> {
    spec_lower_body(p.body@, 1) + seq![FlatPtxLine::Ret]
}

/// Loop annotations are not executed, but their register references must exist too.
pub open spec fn loop_registers_valid(body: Seq<KernelStmt>, p: &KernelProgram) -> bool
    decreases body,
{
    if body.len() == 0 {
        true
    } else {
        &&& match body[0] {
            KernelStmt::Inst { .. } => true,
            KernelStmt::If { then_body, else_body, .. } => loop_registers_valid(then_body@, p)
                && loop_registers_valid(else_body@, p),
            KernelStmt::WhileLtU32 { loop_state_u32, loop_state_f32, body: inner, .. } => {
                &&& spec_r_slice_ok(loop_state_u32@, p)
                &&& spec_f_slice_ok(loop_state_f32@, p)
                &&& loop_registers_valid(inner@, p)
            },
        }
        &&& loop_registers_valid(body.skip(1), p)
    }
}

/// Static support includes even untaken paths. Charge each virtual bank conservatively in
/// 32-bit words (two for a pointer); this does not predict assembler register allocation.
pub open spec fn kernel_program_valid(p: &KernelProgram, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    let lines = kernel_lines(p);
    let words = p.reg_p_count as nat + p.reg_h_count as nat + p.reg_r_count as nat + 2
        * p.reg_rd_count as nat + p.reg_f_count as nat;
    &&& spec_program_regs_and_arch_valid(p, l, hw)
    &&& words <= hw.caps.max_regs_per_thread && words <= hw.caps.max_regs_per_cta
    &&& match l.maxnreg {
        Some(limit) => words <= limit,
        None => true,
    }
    &&& loop_registers_valid(p.body@, p)
    &&& 1 + spec_label_need(p.body@) <= u32::MAX as nat
    &&& spec_labels_unique(lines) && spec_branches_well_scoped(lines)
    &&& forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => spec_supported_inst(inst) && match inst {
                KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
                KernelInst::LoadParamU32 { .. } => false,
                _ => true,
            },
            _ => true,
        }
}

pub open spec fn single_thread_coords() -> ThreadCoords {
    ThreadCoords {
        tid_x: 0,
        tid_y: 0,
        tid_z: 0,
        lane_id: 0,
        cta_x: 0,
        cta_y: 0,
        cta_z: 0,
        ncta_x: 1,
        ncta_y: 1,
        ncta_z: 1,
    }
}

/// Only initial readable cells are constrained. Other bytes, including output-only cells,
/// may be absent or have arbitrary initial contents. No execution facts enter this relation.
pub open spec fn kernel_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    ctx.coords == single_thread_coords() && f32_binding(s, inp, l.params@, ctx, mem)
}

/// `spec_supported_inst` has no floating arithmetic or narrowing: the only floating data
/// paths are F32 loads, moves, selects and stores. Thus no accumulator can be narrower
/// than F32. The observation uses that fixed precision, not one supplied by a proof.
pub open spec fn kernel_return(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    n: nat,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(lines, ctx, init, n);
    &&& spec_trace_ends(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
    )
    &&& f32_accesses_allowed(s, inp, ctx, events)
    &&& f32_store_coverage(s, inp, ctx, events)
    &&& run_obligations(s, inp, &f32_observation(s, inp, lines, ctx, init, n, Storage::F32))
}

/// One finite normal return suffices only because `spec_step` is deterministic. The
/// prefix and outcome lemmas below show progress, exclude divergence and cover every
/// possible endpoint, including attempts to end at a different step count.
pub open spec fn kernel_execution(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    exists|n: nat| kernel_return(s, p, inp, ctx, mem, n)
}

/// Physical realizability is an obligation, not a restriction on legal mathematical inputs.
/// Independently quantify over *all* pointer bindings and initial memory images.
pub open spec fn kernel_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    &&& spec_valid(s)
    &&& f32_launch_valid(s, l)
    &&& kernel_program_valid(p, l)
    &&& forall|inp: InputState|
        input_valid(s, &inp) ==> exists|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem)
    &&& forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) ==> kernel_execution(s, p, &inp, ctx, mem)
}

/// To introduce one execution, prove the actual trace, permissions, coverage and numerical
/// formula. Physical effects follow from the trace, not an extra observation supplied by the caller.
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
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
        outputs_numeric_satisfied(
            s,
            inp,
            &f32_observation(
                s,
                inp,
                kernel_lines(p),
                ctx,
                spec_initial_state_for_program(p, mem),
                n,
                Storage::F32,
            ),
        ),
    ensures
        kernel_return(s, p, inp, ctx, mem, n),
        kernel_execution(s, p, inp, ctx, mem),
{
    hide(outputs_numeric_satisfied);
    hide(effects_satisfied);
    hide(spec_step);
    let init = spec_initial_state_for_program(p, mem);
    lemma_initial_state_well_formed(p, mem);
    lemma_f32_trace_effects(s, inp, l.params@, kernel_lines(p), ctx, init, n, events, Storage::F32);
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
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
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

proof fn lemma_return_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    end: ThreadState,
    k: nat,
)
    requires
        spec_state_well_formed(init),
        spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end)),
        k <= n,
    ensures
        ({
            let t = spec_trace_state_after(lines, ctx, init, k);
            &&& t.pc < lines.len()
            &&& spec_state_well_formed(t) && spec_same_register_shape(init, t)
            &&& if k < n {
                spec_step(lines, ctx, t) == StepOutcome::Next(
                    spec_trace_state_after(lines, ctx, init, k + 1),
                )
            } else {
                spec_step(lines, ctx, t) == StepOutcome::Terminated(end)
            }
        }),
    decreases k,
{
    if k == 0 {
        reveal_with_fuel(spec_trace_state_after, 2);
        assert(init.pc < lines.len());
        if n == 0 {
            assert(spec_state_eq(init, end));
            assert(init == end);
        } else {
            assert(spec_is_next(lines, ctx, init));
        }
    } else {
        let next = spec_next_state(lines, ctx, init);
        assert(spec_step(lines, ctx, init) == StepOutcome::Next(next));
        lemma_step_result_well_formed(lines, ctx, init);
        lemma_return_prefix(lines, ctx, next, (n - 1) as nat, end, (k - 1) as nat);
    }
}

/// No prefix can fault or get stuck. At the finite bound the next step is Ret, so an
/// infinite chain of successful steps is impossible, even after all stores have committed.
pub proof fn lemma_kernel_progress(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    requires
        kernel_satisfies_spec(s, p, l),
        kernel_binding(s, l, inp, ctx, mem),
    ensures
        exists|n: nat|
            {
                let lines = kernel_lines(p);
                let init = spec_initial_state_for_program(p, mem);
                &&& #[trigger] kernel_return(s, p, inp, ctx, mem, n)
                &&& forall|k: nat|
                    k <= n ==> {
                        let t = #[trigger] spec_trace_state_after(lines, ctx, init, k);
                        &&& t.pc < lines.len()
                        &&& spec_state_well_formed(t) && spec_state_reg_counts_match(t, p)
                        &&& if k < n {
                            spec_step(lines, ctx, t) == StepOutcome::Next(
                                spec_trace_state_after(lines, ctx, init, k + 1),
                            )
                        } else {
                            spec_step(lines, ctx, t) == StepOutcome::Terminated(t)
                        }
                    }
            },
{
    hide(spec_step);
    hide(run_obligations);
    let n = choose|n: nat| kernel_return(s, p, inp, ctx, mem, n);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    lemma_initial_state_well_formed(p, mem);
    assert forall|k: nat| k <= n implies {
        let t = #[trigger] spec_trace_state_after(lines, ctx, init, k);
        &&& t.pc < lines.len()
        &&& spec_state_well_formed(t) && spec_state_reg_counts_match(t, p)
        &&& if k < n {
            spec_step(lines, ctx, t) == StepOutcome::Next(
                spec_trace_state_after(lines, ctx, init, k + 1),
            )
        } else {
            spec_step(lines, ctx, t) == StepOutcome::Terminated(t)
        }
    } by {
        lemma_return_prefix(lines, ctx, init, n, spec_trace_state_after(lines, ctx, init, n), k);
    }
}

/// Satisfaction cannot follow from an empty mathematical domain, an impossible binding,
/// or a program with no finite execution.
pub proof fn lemma_kernel_nonvacuous(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        kernel_satisfies_spec(s, p, l),
    ensures
        exists|inp: InputState, ctx: ThreadContext, mem: Map<int, int>, n: nat|
            {
                &&& input_valid(s, &inp)
                &&& kernel_binding(s, l, &inp, ctx, mem)
                &&& #[trigger] kernel_return(s, p, &inp, ctx, mem, n)
            },
{
    hide(kernel_return);
    let inp = choose|inp: InputState| domain_assumptions(s, &inp) && constraints_hold(s, &inp);
    assert(input_valid(s, &inp));
    let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
        kernel_binding(s, l, &inp, ctx, mem);
    assert(kernel_execution(s, p, &inp, ctx, mem));
    let n = choose|n: nat| kernel_return(s, p, &inp, ctx, mem, n);
}

/// Even an unreachable instruction without operational semantics is outside this contract.
/// This is a scope boundary, not evidence of a faulty hardware execution.
pub proof fn lemma_unsupported_line_excluded(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    i: int,
    inst: KernelInst,
)
    requires
        0 <= i < kernel_lines(p).len(),
        kernel_lines(p)[i] == (FlatPtxLine::Inst { inst }),
        !spec_supported_inst(inst),
    ensures
        !kernel_satisfies_spec(s, p, l),
{
    hide(spec_supported_inst);
    hide(kernel_lines);
}

/// Empty code lowers to Ret and returns safely. Even if output memory already contains
/// the mathematical result, this does not discharge a single required physical store.
pub proof fn lemma_empty_body_misses_store(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    b: u32,
    pos: Shape,
)
    requires
        p.body@.len() == 0,
        input_valid(s, inp),
        f32_cell(s, inp, b, pos),
        !protected_location(s, b as int, pos),
    ensures
        !kernel_satisfies_spec(s, p, l),
{
    hide(run_obligations);
    hide(kernel_program_valid);
    hide(f32_launch_valid);
    hide(kernel_binding);
    hide(spec_valid);
    hide(input_valid);
    hide(f32_cell);
    hide(f32_accesses_allowed);
    hide(protected_location);
    if kernel_satisfies_spec(s, p, l) {
        let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, inp, ctx, mem);
        let init = spec_initial_state_for_program(p, mem);
        let lines = kernel_lines(p);
        assert(lines[0] == FlatPtxLine::Ret);
        assert(spec_trace_ends(lines, ctx, init, 0, StepOutcome::Terminated(init)));
        lemma_kernel_outcome(s, p, l, inp, ctx, mem, 0, StepOutcome::Terminated(init));
        let events = spec_collect_trace_events(lines, ctx, init, 0);
        assert(events.len() == 0);
        assert(f32_store_coverage(s, inp, ctx, events));
        let i = choose|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
                ctx,
                b,
                pos,
            );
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

/// Construct one binding for any legal one-word input and one-word output. The particular
/// addresses here are used only for existence; execution still ranges over every binding.
pub proof fn lemma_f32_singleton_binding(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        f32_launch_valid(s, l),
        input_valid(s, inp),
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
    ensures
        exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, inp, ctx, mem),
{
    let pos = seq![0int];
    let word = old_bits(inp, 0, pos);
    assert(l.params@[0].param_id == 0 && l.params@[1].param_id == 1);
    assert(buffer_input_ok(s, inp, 0));
    let t = (inp.tensors)(0);
    assert(word == (t.at)(pos));
    assert(Storage::F32.finite(word));
    lemma2_to64();
    lemma_u32_store_readback(Map::empty(), 4, word);
    let mem = spec_store_u32_le(Map::empty(), 4, word);
    assert(spec_mem_well_formed(mem)) by {
        assert forall|k: int| #[trigger] mem.dom().contains(k) implies 0 <= k < 18446744073709551616
            && 0 <= mem[k] < 256 by {
            assert(k == 4 || k == 5 || k == 6 || k == 7);
        }
    }
    let ctx = ThreadContext {
        coords: single_thread_coords(),
        params_u32: Map::empty(),
        params_u64: Map::empty().insert(0u32, 4u64).insert(1u32, 8u64),
    };
    assert forall|b: u32, pos2: Shape| #[trigger]
        f32_cell(s, inp, b, pos2) && readable_buffer(s, b as int) implies {
        let addr = f32_address(ctx, b, pos2);
        &&& spec_bytes_initialized(mem, addr, 4)
        &&& spec_load_u32_le(mem, addr) == old_bits(inp, b as int, pos2)
    } by {
        assert(b == 0);
        assert(pos2[0] == 0);
        assert(pos2 =~= pos);
    }
    assert(kernel_binding(s, l, inp, ctx, mem));
}

/// For two singleton buffers, the physical existence clause follows from the domain and
/// launch alone. Use `lemma_kernel_execution_intro` separately for every legal binding.
pub proof fn lemma_f32_singleton_kernel_intro(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        spec_valid(s),
        f32_launch_valid(s, l),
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
        lemma_f32_singleton_binding(s, l, &inp);
    }
}

} // verus!
