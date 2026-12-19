//! Total correctness of the structured kernel with F32 arithmetic and F32 or BF16 storage on its declared one-dimensional grid.
//! `kernel_satisfies_spec` quantifies over every joint stream, caller binding and
//! memory image. `grid::executed` checks access permissions, counts all
//! store occurrences and compares ideal and physical results on one completion.
//! Unit launches recover the original thread execution by `grid::lemma_unit_satisfaction`.
//! This is a program relation, not a claim about assembled code or hardware.
use crate::effects::element::ownership as cells;
use crate::effects::*;
use crate::geometry::*;
use crate::global_effects::*;
use crate::hardware::*;
use crate::ideal::*;
use crate::interference::*;
use crate::ir::*;
use crate::launch::{CoreLaunch, CoreParamKind, DimExpr};
use crate::machine::*;
use crate::operational::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, Expr, Mode, OpSpec, Storage, TolerancePolicy, ToleranceScale,
};
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

pub mod binding;
mod bridge;
pub mod general;
pub mod grid;
pub mod grouped;
pub mod guards;
pub mod schedule;

pub use bridge::*;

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
pub open spec fn vector_parameters(s: &OpSpec, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    &&& hw.target_arch == l.target_arch
    &&& kernel_symbol(l.entry_name@)
    &&& l.max_smem_limit <= hw.caps.max_smem_bytes
    &&& l.tensor_maps@.len() == 0
    &&& s.domain.dims@.len() == 0 && s.domain.scalars@.len() == 0
    &&& l.params@.len() == s.domain.buffers@.len() && 8 * l.params@.len() <= 32764
    &&& forall|i: int|
        0 <= i < l.params@.len() ==> {
            let param = #[trigger] l.params@[i];
            &&& param.param_id == i && param.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
            &&& kernel_symbol(param.name@) && param.name@ != l.entry_name@
            &&& element::supported(s.domain.buffers@[i].dtype)
            &&& s.domain.buffers@[i].shape@.len() == 1
        }
    &&& forall|i: int, j: int|
        0 <= i < j < l.params@.len() ==> (#[trigger] l.params@[i]).name@ != (
        #[trigger] l.params@[j]).name@
}

pub open spec fn unshared_abi_valid(s: &OpSpec, l: &CoreLaunch) -> bool {
    &&& vector_parameters(s, l)
    &&& l.static_smem_bytes == 0 && l.dynamic_smem_bytes == 0
    &&& l.shared_regions@.len() == 0
}

/// Possession of a shared declaration alone cannot select block service.
pub open spec fn kernel_abi_valid(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    if needs_cta(kernel_lines(p)) {
        vector_parameters(s, l) && crate::launch::placement::static_shared(l)
    } else {
        unshared_abi_valid(s, l)
    }
}

pub open spec fn unit_launch(l: &CoreLaunch) -> bool {
    &&& l.block[0] == 1 && l.block[1] == 1 && l.block[2] == 1
    &&& l.grid[0] == (DimExpr::Const { val: 1 })
    &&& l.grid[1] == (DimExpr::Const { val: 1 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
}

/// Launch conditions of the single-thread execution rules.
pub open spec fn unit_launch_valid(s: &OpSpec, l: &CoreLaunch) -> bool {
    unshared_abi_valid(s, l) && unit_launch(l)
}

// The 1 seeds the label namespace, not the program counter. Execution starts
// at line zero. Appending Ret gives a fall-through endpoint, not a proof that
// a loop ever reaches it.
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

/// A block-local execution is required for each of these sites, even
/// inside an untaken arm. Scheduler-only work is not static support.
pub open spec fn work_instruction(inst: KernelInst) -> bool {
    inst is SmemBase || inst is CvtRnBf16x2F32 || inst is LdMatrixX4B16 || inst is StMatrixX4B16
        || inst is MmaSyncBf16M16N8K16
}

/// Packet ordering is a return obligation, not permission to execute a site.
pub open spec fn packet_instruction(inst: KernelInst) -> bool {
    grouped::barrier::warpgroup::collective(inst) || inst is FenceProxyAsyncSharedCta
}

/// Straight-line CTA barriers already compare every arrival. A guarded
/// one additionally needs the actual predicates of its enclosing regions.
pub open spec fn needs_monitor(lines: Seq<FlatPtxLine>) -> bool {
    guards::guarded_barrier(lines) || exists|i: int|
        0 <= i < lines.len() && match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => packet_instruction(inst),
            _ => false,
        }
}

pub open spec fn cta_instruction(inst: KernelInst) -> bool {
    inst is BarSync || work_instruction(inst) || packet_instruction(inst)
}

/// Source preflight recognizes opcodes before detailed operand diagnostics.
pub open spec fn grid_opcode(inst: KernelInst) -> bool {
    spec_supported_inst(inst) || crate::warp::shuffle::supported(inst) || cta_instruction(inst)
}

pub open spec fn spec_grid_inst(inst: KernelInst) -> bool {
    grid_opcode(inst) && wgmma_qualified(inst)
}

pub open spec fn needs_cta(lines: Seq<FlatPtxLine>) -> bool {
    exists|i: int|
        0 <= i < lines.len() && match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => cta_instruction(inst),
            _ => false,
        }
}

pub open spec fn has_joint_site(lines: Seq<FlatPtxLine>) -> bool {
    needs_cta(lines) || exists|i: int|
        0 <= i < lines.len() && match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => inst is ShflSyncBflyF32,
            _ => false,
        }
}

/// Static support includes even untaken paths. Charge each virtual bank conservatively in
/// 32-bit words (two for a pointer); this does not predict assembler register allocation.
pub open spec fn kernel_program_valid(p: &KernelProgram, l: &CoreLaunch) -> bool {
    let hw = spec_hw_profile(l.target_arch);
    // Register legality alone does not give an instruction scalar semantics.
    // Even the transport subset admits a U32 parameter load that this launch
    // cannot supply: every parameter here is a pointer.
    let lines = kernel_lines(p);
    let words = virtual_register_words(p);
    &&& spec_program_regs_and_arch_valid(p, l, hw)
    &&& needs_cta(lines) ==> l.block[0] % 32 == 0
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
            FlatPtxLine::Inst { inst } => spec_grid_inst(inst) && match inst {
                KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
                KernelInst::LoadParamU32 { .. } => false,
                KernelInst::SmemBase { region_id, .. } => crate::encoding::spec_find_shared_decl(
                    l,
                    region_id,
                ) is Some,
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

/// Only readable cells must match the input. Other bytes, including output-only cells,
/// may be absent or have arbitrary byte values in a well-formed memory image.
/// No execution facts enter this relation.
pub open spec fn kernel_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
) -> bool {
    &&& ctx.target_arch == l.target_arch
    &&& ctx.coords == single_thread_coords()
    &&& cells::binding(s, inp, l.params@, ctx, mem)
}

/// Realizability and initial validity never depend on any numerical choice.
/// A stream requests a code by dynamic scalar ordinal, not by PC. In
/// `spec_resolve_scalar` every allowed code can be requested directly;
/// a request outside a nonempty set cannot force an out-of-set result.
/// The launch target fixes the numerical model defining that set. This
/// quantification does not prove that a device implements the model.
pub proof fn lemma_kernel_binding_choices(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat) -> int,
)
    ensures
        kernel_binding(s, l, inp, ctx, mem) <==> kernel_binding(
            s,
            l,
            inp,
            spec_with_choices(ctx, choices),
            mem,
        ),
{
    lemma_common_maps(s, l, inp, ctx, mem, spec_with_choices(ctx, choices));
}

/// Single-thread observation of the same physical image and event history
/// as a singleton grid. A narrow store changes its cell, not the accumulator.
pub open spec fn unit_observation(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
) -> Execution {
    let mem = spec_trace_state_after(lines, ctx, init, n).mem;
    let traces = isolated_traces(lines, seq![ctx], init, seq![n]);
    cells::image::observation(s, inp, ctx, mem, traces, Storage::F32)
}

/// Compare exact data flow and physical outputs on one normally returning trace.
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
    // For ExactAlgebraic, exact data flow must compute the formula even if
    // the error budget is loose. Independently, run_obligations compares
    // the physical result to the OpSpec reference, not to the ideal trace.
    let exec = unit_observation(s, inp, lines, ctx, init, n);
    // Count n successful Next steps, then demand Terminated at that state.
    // The state projection alone stops advancing at a fault or Ret, so a
    // final memory image cannot establish either normal return or its time.
    &&& spec_trace_ends(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
    )
    &&& cells::accesses_allowed(s, inp, ctx, events)
    &&& cells::store_coverage(s, inp, ctx, events)
    &&& ideal_outputs_match(s, inp, lines, ctx, init, n)
    &&& run_obligations(s, inp, &exec)
}

/// One finite normal return suffices for a fixed context, including its choice stream. The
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

/// True when a submission uses the static 1D pointer-only ABI with zero symbolic
/// dimensions, zero scalar declarations, zero tensor maps, and zero dynamic shared memory.
pub open spec fn static_abi_launch(s: &OpSpec, l: &CoreLaunch) -> bool {
    &&& s.domain.dims@.len() == 0
    &&& s.domain.scalars@.len() == 0
    &&& l.tensor_maps@.len() == 0
    &&& l.dynamic_smem_bytes == 0
}

/// Static 1D pointer-only structural prelude (everything except the execution
/// quantifier shared at the top level of `kernel_satisfies_spec`).
pub open spec fn static_kernel_prelude(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    // A physical realization is owed for every legal input. Start afresh for
    // execution: an arbitrary binding is not restricted to those witnesses.
    &&& spec_valid(s)
    &&& kernel_abi_valid(s, p, l)
    &&& grid_geometry(l)
    &&& kernel_program_valid(p, l)
    &&& grid_register_budget(p, l)
    &&& forall|inp: InputState|
        input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &inp, l.params@, base, mem)
}

/// Static 1D pointer-only satisfaction relation preserved identically when
/// `static_abi_launch(s, l)` holds.
pub open spec fn static_kernel_satisfies_spec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
) -> bool {
    &&& static_kernel_prelude(s, p, l)
    &&& if needs_cta(kernel_lines(p)) {
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
            e: grid::cta::Environment,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) && #[trigger] grid::cta::configured(l, e)
                ==> grid::cta::execution(
                s,
                p,
                l,
                &inp,
                #[trigger] grid_contexts(l, base, choices),
                mem,
                e,
            )
    } else {
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) ==> grid::grid_execution(
                s,
                p,
                &inp,
                #[trigger] grid_contexts(l, base, choices),
                mem,
            )
    }
}

/// Physical realizability is an obligation, not a restriction on legal mathematical inputs.
/// Independently quantify over *all* pointer bindings, initial memory images and streams.
///
/// When `static_abi_launch(s, l)` holds, this reduces identically to
/// `static_kernel_satisfies_spec(s, p, l)`. Otherwise it dispatches to
/// `general::kernel_satisfies_spec(s, p, l)`.
pub open spec fn kernel_satisfies_spec(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    &&& (static_kernel_prelude(s, p, l) || (!static_abi_launch(s, l)
        && general::kernel_satisfies_spec(s, p, l)))
    &&& if needs_cta(kernel_lines(p)) {
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
            e: grid::cta::Environment,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) && #[trigger] grid::cta::configured(l, e)
                ==> grid::cta::execution(
                s,
                p,
                l,
                &inp,
                #[trigger] grid_contexts(l, base, choices),
                mem,
                e,
            )
    } else {
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) ==> grid::grid_execution(
                s,
                p,
                &inp,
                #[trigger] grid_contexts(l, base, choices),
                mem,
            )
    }
}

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
            &&& grid::executed(
                s,
                p,
                l,
                inp,
                general::grid_contexts(l, inp, base, choices),
                mem,
                ns,
                after,
            )
            &&& (static_abi_launch(s, l) || s.domain.dims@.len() == 0) ==> grid::executed(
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
    hide(grid::grid_return);
    hide(general::kernel_satisfies_spec);
    if static_abi_launch(s, l) {
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, inp, l.params@, base, mem);
        let contexts = grid_contexts(l, base, choices);
        bridge::lemma_static_general_contexts_eq(l, inp, base, choices);
        if needs_cta(kernel_lines(p)) {
            let e = grid::cta::lemma_environment(l);
            let (blocks, ns, after, ends, words) = grid::lemma_block_return(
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
        } else if !grid::warp_service(p, contexts) {
            let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
                grid::grid_return(s, p, inp, contexts, mem, ns, after);
            (base, mem, ns, after)
        } else {
            let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
                grid::joint::returned(s, p, inp, contexts, mem, ns, after);
            (base, mem, ns, after)
        }
    } else {
        bridge::lemma_general_realization(s, p, l, inp, choices)
    }
}

/// Every stream must return on the same physical binding. Its step count can vary.
pub proof fn lemma_kernel_execution_choices(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat) -> int,
)
    requires
        kernel_satisfies_spec(s, p, l),
        unit_launch_valid(s, l),
        kernel_binding(s, l, inp, ctx, mem),
    ensures
        kernel_binding(s, l, inp, spec_with_choices(ctx, choices), mem),
        kernel_execution(s, p, inp, spec_with_choices(ctx, choices), mem),
{
    hide(kernel_return);
    hide(kernel_binding);
    grid::lemma_unit_satisfaction(s, p, l);
    lemma_kernel_binding_choices(s, l, inp, ctx, mem, choices);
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
    cells::image::lemma_effects(s, inp, l.params@, ctx, mem, after, traces, Storage::F32);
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
    grid::lemma_unit_satisfaction(s, p, l);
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
        // Remove the same successful step from the whole run and the
        // requested prefix. Their lengths shrink together even on a back edge
        // where induction on the program counter would fail.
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
        unit_launch_valid(s, l),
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
    grid::lemma_unit_satisfaction(s, p, l);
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
                &&& #[trigger] grid::executed(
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
    hide(grid::grid_return);
    let inp = choose|inp: InputState| domain_assumptions(s, &inp) && constraints_hold(s, &inp);
    assert(input_valid(s, &inp));
    lemma_kernel_realization(s, p, l, &inp, choices);
    if unit_launch(l) && static_abi_launch(s, l) {
        grid::lemma_unit_satisfaction(s, p, l);
        let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem);
        assert(kernel_execution(s, p, &inp, ctx, mem));
        let n = choose|n: nat| kernel_return(s, p, &inp, ctx, mem, n);
    }
}

/// Even unreachable instructions outside the supported subset are excluded from satisfaction.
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
        !general::spec_general_inst(inst),
    ensures
        !kernel_satisfies_spec(s, p, l),
{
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
    hide(unshared_abi_valid);
    hide(cells::binding);
    hide(spec_valid);
    hide(input_valid);
    hide(f32_cell);
    hide(cells::accesses_allowed);
    hide(protected_location);
    hide(general::kernel_satisfies_spec);
    if kernel_satisfies_spec(s, p, l) {
        if static_abi_launch(s, l) {
            let choices = |_: nat, _: nat| 0int;
            let (base, mem, ns, after) = lemma_kernel_realization(s, p, l, inp, choices);
            let contexts = grid_contexts(l, base, choices);
            let init = spec_initial_state_for_program(p, mem);
            let lines = kernel_lines(p);
            assert(!has_joint_site(lines));
            let traces = isolated_traces(lines, contexts, init, ns);
            let events = grid_events(traces);
            let k = choose|k: int|
                0 <= k < events.len() && #[trigger] events[k].is_write && cells::event_at(
                    s,
                    inp,
                    contexts[0],
                    events[k],
                    b,
                    pos,
                );
            lemma_grid_origin(traces, k);
            let (t, i) = grid_origin(traces, k);
            let ctx = contexts[t];
            assert(lines[0] == FlatPtxLine::Ret);
            assert(spec_trace_ends(lines, ctx, init, 0, StepOutcome::Terminated(init)));
            lemma_trace_ends_events_adequate_unique(
                lines,
                ctx,
                init,
                0,
                StepOutcome::Terminated(init),
            );
            let n = ns[t as nat as int];
            let end = StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n));
            lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, end);
            lemma_trace_events_unique(
                lines,
                ctx,
                init,
                0,
                n,
                spec_collect_trace_events(lines, ctx, init, 0),
                traces[t],
            );
            assert(traces[t].len() == 0);
        } else {
            reveal(unshared_abi_valid);
            assert(!needs_cta(kernel_lines(p))) by {
                assert(kernel_lines(p) =~= seq![FlatPtxLine::Ret]);
            }
            bridge::lemma_general_empty_body_misses_store(s, p, l, inp, b, pos);
        }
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
    binding::lemma_buffers_binding(s, l, inp);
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
    grid::lemma_unit_satisfaction(s, p, l);
}

// Compare a copy with a constant store that never reads the input tensor.
spec fn identity_test_lines(copy: bool) -> Seq<FlatPtxLine> {
    let x = Reg64 { id: 0 };
    let y = Reg64 { id: 1 };
    let f = RegF32 { id: 0 };
    let source = if copy {
        KernelInst::LdGlobalF32 { dst_f: f, addr_rd: x }
    } else {
        KernelInst::MovF32 { dst_f: f, src_f32: F32Operand::Bits { bits: 0 } }
    };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: x, param_id: 0 } },
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: y, param_id: 1 } },
        FlatPtxLine::Inst { inst: source },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: y, val_f: f } },
        FlatPtxLine::Ret,
    ]
}

proof fn lemma_identity_test_transport(copy: bool)
    ensures
        transport_lines(identity_test_lines(copy)),
{
    let lines = identity_test_lines(copy);
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Inst { inst } => spec_transport_inst(inst),
        _ => true,
    } by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
    }
}

// Stop at the actual state with both parameters loaded. The memory-event
// projection and the physical step always inspect the same fetched instruction.
proof fn lemma_identity_test_access(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    b: ThreadState,
    copy: bool,
)
    requires
        lines == identity_test_lines(copy),
        b.pc == 2 && b.f.len() > 0 && b.rd.len() >= 2,
        ctx.params_u64.dom().contains(0) && ctx.params_u64.dom().contains(1),
        b.rd[0] == Some(ctx.params_u64[0] as int),
        b.rd[1] == Some(ctx.params_u64[1] as int),
        ctx.params_u64[0] % 4 == 0,
        ctx.params_u64[1] % 4 == 0,
        spec_first_uninit_byte(b.mem, ctx.params_u64[0] as int, 4) == None,
    ensures
        ({
            let c = spec_next_state(lines, ctx, b);
            let d = spec_next_state(lines, ctx, c);
            let x = ctx.params_u64[0] as int;
            let y = ctx.params_u64[1] as int;
            &&& spec_is_next(lines, ctx, b) && spec_is_next(lines, ctx, c)
            &&& spec_step(lines, ctx, d) == StepOutcome::Terminated(d)
            &&& match spec_step_mem_event(lines, ctx, b, 2) {
                Some(e) => copy && !e.is_write && e.addr == x && e.width == 4,
                None => !copy,
            }
            &&& spec_step_mem_event(lines, ctx, c, 3) matches Some(e) && e.is_write && e.addr == y
                && e.width == 4
            &&& d.mem == spec_store_u32_le(
                b.mem,
                y,
                if copy {
                    spec_load_u32_le(b.mem, x)
                } else {
                    0
                },
            )
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(spec_first_uninit_byte);
    let x = ctx.params_u64[0] as int;
    let y = ctx.params_u64[1] as int;
    let mem = b.mem;
    assert(spec_is_next(lines, ctx, b));
    let c = spec_next_state(lines, ctx, b);
    let word = if copy {
        spec_load_u32_le(mem, x)
    } else {
        0
    };
    assert(c.pc == 3 && c.f[0] == Some(word));
    assert(spec_is_next(lines, ctx, c));
    let d = spec_next_state(lines, ctx, c);
    assert(d.pc == 4 && d.mem == spec_store_u32_le(mem, y, word));
    assert(spec_step(lines, ctx, d) == StepOutcome::Terminated(d));
}

// A parameter load never emits a memory event. Prove the transition once
// without exposing the complete execution function on later trace states.
proof fn lemma_identity_param(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    id: u32,
    j: nat,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamU64 { dst_rd: Reg64 { id }, param_id: id },
        }),
        ctx.params_u64.dom().contains(id),
        id < s.rd.len(),
    ensures
        spec_is_next(lines, ctx, s),
        spec_step_mem_event(lines, ctx, s, j) == None,
        spec_next_state(lines, ctx, s) == spec_with_pc(
            spec_set_rd(s, id, ctx.params_u64[id] as int),
            s.pc + 1,
        ),
{
}

// Record the four local transitions once. In particular, a constant
// store has no source load and both parameter fetches are event-free.
proof fn lemma_identity_test_steps(
    p: &KernelProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    copy: bool,
)
    requires
        kernel_lines(p) == identity_test_lines(copy),
        p.reg_rd_count >= 2,
        p.reg_f_count >= 1,
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        ctx.params_u64[0] % 4 == 0,
        ctx.params_u64[1] % 4 == 0,
        spec_bytes_initialized(mem, ctx.params_u64[0] as int, 4),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let a = spec_next_state(lines, ctx, init);
            let b = spec_next_state(lines, ctx, a);
            let c = spec_next_state(lines, ctx, b);
            let d = spec_next_state(lines, ctx, c);
            let x = ctx.params_u64[0] as int;
            let y = ctx.params_u64[1] as int;
            &&& spec_is_next(lines, ctx, init) && spec_is_next(lines, ctx, a)
            &&& spec_is_next(lines, ctx, b) && spec_is_next(lines, ctx, c)
            &&& spec_step(lines, ctx, d) == StepOutcome::Terminated(d)
            &&& spec_step_mem_event(lines, ctx, init, 0) == None
            &&& spec_step_mem_event(lines, ctx, a, 1) == None
            &&& match spec_step_mem_event(lines, ctx, b, 2) {
                Some(e) => copy && !e.is_write && e.addr == x && e.width == 4,
                None => !copy,
            }
            &&& spec_step_mem_event(lines, ctx, c, 3) matches Some(e) && e.is_write && e.addr == y
                && e.width == 4
            &&& d.mem == spec_store_u32_le(
                mem,
                y,
                if copy {
                    spec_load_u32_le(mem, x)
                } else {
                    0
                },
            )
        }),
{
    hide(kernel_lines);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_first_uninit_byte);
    let x = ctx.params_u64[0] as int;
    lemma_first_uninit_byte_none_iff_initialized(mem, x, 4);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let a = spec_next_state(lines, ctx, init);
    let b = spec_next_state(lines, ctx, a);
    lemma_identity_param(lines, ctx, init, 0, 0);
    lemma_identity_param(lines, ctx, a, 1, 1);
    lemma_identity_test_access(lines, ctx, b, copy);
}

proof fn lemma_identity_test_trace(
    p: &KernelProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    copy: bool,
)
    requires
        kernel_lines(p) == identity_test_lines(copy),
        p.reg_rd_count >= 2,
        p.reg_f_count >= 1,
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        ctx.params_u64[0] % 4 == 0,
        ctx.params_u64[1] % 4 == 0,
        spec_bytes_initialized(mem, ctx.params_u64[0] as int, 4),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = spec_collect_trace_events(lines, ctx, init, 4);
            let x = ctx.params_u64[0] as int;
            let y = ctx.params_u64[1] as int;
            &&& spec_trace_events(lines, ctx, init, 4, events)
            &&& spec_trace_outcome(lines, ctx, init, 4) is Terminated
            &&& events.len() == (if copy {
                2nat
            } else {
                1nat
            })
            &&& copy ==> !events[0].is_write && events[0].addr == x && events[0].width == 4
            &&& f32_store_at(events, events.len() - 1, y)
            &&& spec_trace_state_after(lines, ctx, init, 4).mem == spec_store_u32_le(
                mem,
                y,
                if copy {
                    spec_load_u32_le(mem, x)
                } else {
                    0
                },
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    lemma_identity_test_steps(p, ctx, mem, copy);
    reveal_with_fuel(spec_trace_state_after, 5);
    reveal_with_fuel(spec_trace_ends, 5);
    reveal_with_fuel(spec_collect_trace_events_from, 5);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let a = spec_next_state(lines, ctx, init);
    let b = spec_next_state(lines, ctx, a);
    let c = spec_next_state(lines, ctx, b);
    let d = spec_next_state(lines, ctx, c);
    assert(spec_trace_state_after(lines, ctx, init, 4) == d);
    assert(spec_trace_ends(lines, ctx, init, 4, StepOutcome::Terminated(d)));
}

// The bound is |result - reference| <= |reference|. At input one a
// constant zero lands exactly on the boundary, despite losing the input.
// At negative zero the algebraic comparison cannot see a sign change.
spec fn identity_test_policy() -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 0, e: 0 },
        rel_tol: CoreDy { m: 1, e: 0 },
        scale: ToleranceScale::Exact,
    }
}

proof fn lemma_identity_test_budget(word: int, result: int)
    requires
        word == 0x3f800000 || word == 0x80000000 || word == 0,
        result == word || result == 0,
    ensures
        Storage::F32.finite(result),
        Storage::F32.castable(Storage::F32.decode(word)),
        tolerance_holds(
            &identity_test_policy(),
            Storage::F32.decode(result),
            exact(Storage::F32.decode(word)),
        ),
        (Storage::F32.decode(result) == Storage::F32.decode(word)) == (result == word || word
            != 0x3f800000),
{
    lemma2_to64();
    lemma_pow2_strictly_increases(103, 104);
    lemma_pow2_strictly_increases(104, 128);
    verimath_model::lemma_dy_to_rat_def(CoreDy { m: 0, e: 0 });
    verimath_model::lemma_dy_to_rat_def(CoreDy { m: 1, e: 0 });
    let unit = pow2(Storage::F32.fraction_bits()) as int;
    assert(unit == 8388608);
    assert(Storage::F32.sign_bit() == 2147483648);
    assert(2 * unit == 16777216);
    assert(2147483648int / 16777216int == 128);
    assert(Storage::F32.sign_bit() / (2 * unit) - 1 == 127);
    assert(0x3f800000int % Storage::F32.sign_bit() == 0x3f800000int);
    assert(0x3f800000int / unit == 127);
    assert(0x3f800000int % unit == 0);
    assert(0real / unit as real == 0real);
    assert(0real * two(-126) == 0real);
    assert(two(0) == 1real);
    assert(Storage::F32.decode(0) == 0real);
    assert(Storage::F32.decode(0x80000000) == 0real);
    assert(Storage::F32.decode(0x3f800000) == 1real);
}

spec fn identity_test_spec(s: &OpSpec, inp: &InputState, word: int) -> bool {
    &&& s.domain.buffers@.len() == 2
    &&& cells::words::all(s)
    &&& access_at(s, 0) == Some(Access::In)
    &&& access_at(s, 1) == Some(Access::Out)
    &&& buffer_shape(s, inp, 0) == seq![1int]
    &&& buffer_shape(s, inp, 1) == seq![1int]
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 1
    &&& match node_at(s.math.nodes@, s.math.outputs@[0].body) {
        Some(Expr::Read { buf, index }) => buf == 0 && node_at(s.math.nodes@, index) == Some(
            Expr::IntLit { int_val: 0 },
        ),
        _ => false,
    }
    &&& s.numerics.mode == Mode::ExactAlgebraic
    &&& resolved_policy(s, 1) == Some(identity_test_policy())
    &&& old_bits(inp, 0, seq![0int]) == word
    &&& word == 0x3f800000 || word == 0x80000000 || word == 0
}

proof fn lemma_identity_test_values(
    s: &OpSpec,
    inp: &InputState,
    ex: &Execution,
    word: int,
    result: int,
)
    requires
        identity_test_spec(s, inp, word),
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[1].dtype == Storage::F32,
        buffer_input_ok(s, inp, 0),
        (ex.bits)(1, seq![0int]) == result,
        result == word || result == 0,
    ensures
        outputs_numeric_satisfied(s, inp, ex),
        f32_transport_algebraic(s, inp, ex) == (result == word || word != 0x3f800000),
{
    hide(resolved_policy);
    hide(Storage::decode);
    hide(Storage::finite);
    hide(Storage::castable);
    hide(tolerance_holds);
    hide(buffer_input_ok);
    hide(eval_expr);
    let pos = seq![0int];
    let body = &s.math.outputs@[0].body;
    assert(eval_expr(s, inp, pos, Seq::empty(), body) == Value::Real(
        exact(Storage::F32.decode(word)),
    )) by {
        reveal(buffer_input_ok);
        reveal_with_fuel(size, 2);
        reveal(eval_expr);
        reveal_with_fuel(eval_node, 2);
        assert(coord(seq![1int], 0) =~= pos);
        assert(Storage::F32.finite(word));
    }
    assert(inside(buffer_shape(s, inp, 1), pos));
    lemma_identity_test_budget(word, result);
    verimath_model::analysis::limits::lemma_point_order(
        Storage::F32.decode(result),
        Storage::F32.decode(word),
    );
    assert(output_value_ok(s, inp, ex, 1, pos, body));
    assert forall|q: Shape| inside(seq![1int], q) implies q == pos by {
        assert(q[0] == 0);
        assert(q =~= pos);
    }
}

/// The constant store ignores coordinates. Two threads would both write
/// the same cell, so a satisfying launch has exactly one thread.
proof fn lemma_constant_store_unit(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
)
    requires
        kernel_satisfies_spec(s, p, l),
        kernel_binding(s, l, inp, base, mem),
        kernel_lines(p) == identity_test_lines(false),
        p.reg_rd_count >= 2,
        p.reg_f_count >= 1,
        base.params_u64.dom().contains(0),
        base.params_u64.dom().contains(1),
        base.params_u64[0] % 4 == 0,
        base.params_u64[1] % 4 == 0,
        spec_bytes_initialized(mem, base.params_u64[0] as int, 4),
    ensures
        unit_launch_valid(s, l),
{
    hide(cells::binding);
    hide(unshared_abi_valid);
    hide(spec_valid);
    hide(kernel_lines);
    hide(identity_test_lines);
    hide(spec_step);
    hide(spec_trace_ends);
    hide(spec_trace_events);
    hide(spec_collect_trace_events);
    hide(spec_trace_state_after);
    hide(cells::store_coverage);
    hide(cells::accesses_allowed);
    hide(run_obligations);
    hide(general::kernel_satisfies_spec);
    assert(!has_joint_site(kernel_lines(p))) by {
        reveal(identity_test_lines);
        assert forall|i: int| 0 <= i < kernel_lines(p).len() implies match #[trigger] kernel_lines(
            p,
        )[i] {
            FlatPtxLine::Inst { inst } => !(inst is ShflSyncBflyF32) && !cta_instruction(inst),
            _ => true,
        } by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
        }
    }
    if !static_abi_launch(s, l) {
        reveal(unshared_abi_valid);
        reveal(general::kernel_satisfies_spec);
        reveal(cells::binding);
        lemma_general_disjoint_from_static_binding(s, p, l, inp, base, mem);
    }
    lemma_grid_threads(l);
    if grid_threads(l) > 1 {
        let choices = |_: nat, _: nat| 0int;
        let contexts = grid_contexts(l, base, choices);
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            grid::grid_return(s, p, inp, contexts, mem, ns, after);
        let lines = kernel_lines(p);
        let init = spec_initial_state_for_program(p, mem);
        let traces = isolated_traces(lines, contexts, init, ns);
        assert forall|t: int| 0 <= t < 2 implies #[trigger] f32_store_at(
            traces[t],
            0,
            base.params_u64[1] as int,
        ) by {
            let ctx = contexts[t];
            let n = ns[t as nat as int];
            lemma_identity_test_trace(p, ctx, mem, false);
            let end = StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n));
            lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, end);
            lemma_trace_events_unique(
                lines,
                ctx,
                init,
                4,
                n,
                spec_collect_trace_events(lines, ctx, init, 4),
                traces[t],
            );
        }
        assert(f32_store_at(traces[0], 0, base.params_u64[1] as int));
        assert(f32_store_at(traces[1], 0, base.params_u64[1] as int));
        lemma_grid_store_unique(s, inp, contexts[0], traces, 0, 0, 1, 0);
    }
}

// Project the two actual words before quantifying over trace events.
proof fn lemma_identity_transport_binding(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    word: int,
)
    requires
        kernel_binding(s, l, inp, ctx, mem),
        identity_test_spec(s, inp, word),
    ensures
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        ctx.params_u64[0] % 4 == 0,
        ctx.params_u64[1] % 4 == 0,
        spec_mem_well_formed(mem),
        spec_bytes_initialized(mem, ctx.params_u64[0] as int, 4),
        spec_load_u32_le(mem, ctx.params_u64[0] as int) == word,
        !null_slot_protected_at(s, 1),
        s.numerics.min_acc_dtype.is_acc_float(),
        buffer_input_ok(s, inp, 0),
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[1].dtype == Storage::F32,
{
    hide(buffer_input_ok);
    hide(math_well_formed);
    hide(domain_well_formed);
    hide(constraints_hold);
    hide(resolved_policy);
    hide(spec_load_u32_le);
    let pos = seq![0int];
    assert(f32_cell(s, inp, 0, pos) && f32_cell(s, inp, 1, pos));
    cells::lemma_f32_binding(s, inp, l.params@, ctx, mem);
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 0, pos);
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 1, pos);
    assert(l.params@[0].param_id == 0 && l.params@[1].param_id == 1);
}

// Prove permission and coverage from the trace shape alone. Quantifying over
// events and cells here does not require the binding's pairwise disjointness.
proof fn lemma_identity_transport_accesses(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    copy: bool,
    word: int,
)
    requires
        identity_test_spec(s, inp, word),
        !null_slot_protected_at(s, 1),
        events.len() == (if copy {
            2nat
        } else {
            1nat
        }),
        copy ==> !events[0].is_write && events[0].addr == ctx.params_u64[0] as int
            && events[0].width == 4,
        f32_store_at(events, events.len() - 1, ctx.params_u64[1] as int),
    ensures
        f32_accesses_allowed(s, inp, ctx, events),
        f32_store_coverage(s, inp, ctx, events),
{
    hide(resolved_policy);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    let pos = seq![0int];
    let last = events.len() - 1;
    assert(f32_permitted_at(s, inp, ctx, events[last], 1, pos));
    if copy {
        assert(f32_permitted_at(s, inp, ctx, events[0], 0, pos));
    }
    assert(f32_accesses_allowed(s, inp, ctx, events)) by {
        reveal(f32_accesses_allowed);
        assert forall|i: int| #![trigger events[i]] 0 <= i < events.len() implies exists|
            b: u32,
            q: Shape,
        |
            f32_permitted_at(s, inp, ctx, events[i], b, q) by {
            if i == last {
                assert(f32_permitted_at(s, inp, ctx, events[i], 1, pos));
            } else {
                assert(f32_permitted_at(s, inp, ctx, events[i], 0, pos));
            }
        }
    }
    assert(f32_store_coverage(s, inp, ctx, events)) by {
        reveal(f32_store_coverage);
        assert forall|b: u32, q: Shape| #[trigger]
            f32_cell(s, inp, b, q) && !protected_location(s, b as int, q) implies exists|i: int|
            0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
                ctx,
                b,
                q,
            ) by {
            assert(b == 1 && q[0] == 0);
            assert(events[last].addr == f32_address(ctx, b, q));
        }
        assert forall|i: int| 0 <= i < events.len() && #[trigger] events[i].is_write implies i
            == last by {
            if i != last {
                assert(i == 0 && copy);
            }
        }
    }
}

// Read the observed word from the final image, not from the store event.
proof fn lemma_identity_transport_image(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    events: Seq<MemoryEvent>,
    word: int,
    result: int,
)
    requires
        identity_test_spec(s, inp, word),
        s.numerics.min_acc_dtype.is_acc_float(),
        buffer_input_ok(s, inp, 0),
        s.domain.buffers@[0].dtype == Storage::F32,
        s.domain.buffers@[1].dtype == Storage::F32,
        result == word || result == 0,
    ensures
        ({
            let after = spec_store_u32_le(mem, ctx.params_u64[1] as int, result);
            let ex = f32_image_observation(s, inp, ctx, after, events, Storage::F32);
            &&& (ex.bits)(1, seq![0int]) == result
            &&& acc_dtype_satisfied(s, &ex)
            &&& outputs_numeric_satisfied(s, inp, &ex)
            &&& f32_transport_algebraic(s, inp, &ex) == (result == word || word != 0x3f800000)
        }),
{
    hide(f32_write_indices);
    hide(resolved_policy);
    hide(buffer_input_ok);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(outputs_numeric_satisfied);
    hide(f32_transport_algebraic);
    let after = spec_store_u32_le(mem, ctx.params_u64[1] as int, result);
    let ex = f32_image_observation(s, inp, ctx, after, events, Storage::F32);
    lemma_u32_store_readback(mem, ctx.params_u64[1] as int, result);
    assert((ex.bits)(1, seq![0int]) == result);
    match s.numerics.min_acc_dtype {
        Storage::F32 | Storage::F16 | Storage::Bf16 => {},
        _ => {},
    }
    assert(acc_dtype_satisfied(s, &ex));
    lemma_identity_test_values(s, inp, &ex, word, result);
}

/// For y[0] = x[0] and relative tolerance one, both programs meet every numerical
/// and physical obligation. Only the constant store at +1 fails the formula. Copying -0
/// preserves its sign bit; replacing -0 by +0 also preserves the algebraic value.
proof fn lemma_identity_transport_control(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    copy: bool,
    word: int,
)
    requires
        kernel_binding(s, l, inp, ctx, mem),
        kernel_lines(p) == identity_test_lines(copy),
        p.reg_rd_count >= 2,
        p.reg_f_count >= 1,
        identity_test_spec(s, inp, word),
    ensures
        ({
            let ex = f32_observation(
                s,
                inp,
                kernel_lines(p),
                ctx,
                spec_initial_state_for_program(p, mem),
                4,
                Storage::F32,
            );
            &&& (ex.bits)(1, seq![0int]) == (if copy {
                word
            } else {
                0
            })
            &&& run_obligations(s, inp, &ex)
            &&& f32_transport_algebraic(s, inp, &ex) == (copy || word != 0x3f800000)
        }),
        ideal_outputs_match(s, inp, kernel_lines(p), ctx, spec_initial_state_for_program(p, mem), 4)
            == (copy || word != 0x3f800000),
        kernel_return(s, p, inp, ctx, mem, 4) == (copy || word != 0x3f800000),
        !copy && word == 0x3f800000 ==> !kernel_satisfies_spec(s, p, l),
{
    hide(kernel_lines);
    hide(kernel_satisfies_spec);
    hide(f32_binding);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(ideal_outputs_match);
    hide(spec_step);
    hide(spec_mem_well_formed);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(lines, ctx, init, 4);
    cells::lemma_f32_binding(s, inp, l.params@, ctx, mem);
    lemma_identity_transport_binding(s, l, inp, ctx, mem, word);
    lemma_identity_test_trace(p, ctx, mem, copy);
    lemma_identity_transport_accesses(s, inp, ctx, events, copy, word);
    lemma_initial_state_well_formed(p, mem);
    lemma_f32_trace_effects(s, inp, l.params@, lines, ctx, init, 4, events, Storage::F32);
    // Neither choice of source performs floating arithmetic. Only in this
    // transport case can we now use decoded final bits for the ideal check.
    lemma_identity_test_transport(copy);
    lemma_transport_outputs_match(s, inp, l.params@, lines, ctx, init, 4);
    let result = if copy {
        word
    } else {
        0
    };
    lemma_identity_transport_image(s, inp, ctx, mem, events, word, result);
    lemma_singleton_completion(s, inp, lines, ctx, init, 4, Storage::F32);
    let traces = isolated_traces(lines, seq![ctx], init, seq![4nat]);
    let after = spec_trace_state_after(lines, ctx, init, 4).mem;
    cells::words::lemma_observation(s, inp, ctx, after, traces, Storage::F32);
    if copy || word != 0x3f800000 {
        lemma_kernel_execution_intro(s, p, l, inp, ctx, mem, 4, events);
    } else if kernel_satisfies_spec(s, p, l) {
        // One returning counterexample refutes the universal claim. A
        // different length cannot avoid this failed algebraic comparison.
        lemma_constant_store_unit(s, p, l, inp, ctx, mem);
        lemma_kernel_outcome(s, p, l, inp, ctx, mem, 4, spec_trace_outcome(lines, ctx, init, 4));
    }
}

} // verus!
