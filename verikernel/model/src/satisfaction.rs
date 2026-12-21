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
pub mod general_contract;
pub mod general_memory;
pub mod general_numerics;
// General execution and satisfaction facade (depends on and re-exports general_*).
pub mod general;
pub mod grid;
pub mod grouped;
pub mod grouped_barrier;
pub mod grouped_realization;
pub mod grouped_realization_dispatch;
pub mod grouped_work;
pub mod guards;
pub mod peer;
pub mod schedule;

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

} // verus!
