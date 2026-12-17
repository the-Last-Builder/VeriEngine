//! Four successful PTX steps and the implicit return for a one-word F32 copy.
//! The proof starts with uninitialized register banks and the caller's actual byte map.
use verikernel_hardware_numerics::spec_hw_profile;
use verikernel_ptx_semantics::effects::*;
use verikernel_ptx_semantics::ideal::*;
use verikernel_ptx_semantics::ir::*;
use verikernel_ptx_semantics::machine::*;
use verikernel_ptx_semantics::operational::*;
use verikernel_ptx_semantics::satisfaction::*;
use verikernel_spec_model::opspec::expr::{access_at, readable_buffer};
use verikernel_spec_model::opspec::semantics::*;
use verikernel_spec_model::opspec::tensor::Shape;
use verikernel_spec_model::opspec::{Access, OpSpec, Storage};
use verikernel_spec_model::CoreLaunch;
use vstd::prelude::*;

verus! {

const SRC: Reg64 = Reg64 { id: 0 };

const DST: Reg64 = Reg64 { id: 1 };

const DATA: RegF32 = RegF32 { id: 0 };

const LOAD_SRC: KernelInst = KernelInst::LoadParamU64 { dst_rd: SRC, param_id: 0 };

const LOAD_DST: KernelInst = KernelInst::LoadParamU64 { dst_rd: DST, param_id: 1 };

const LOAD_WORD: KernelInst = KernelInst::LdGlobalF32 { dst_f: DATA, addr_rd: SRC };

const STORE_WORD: KernelInst = KernelInst::StGlobalF32 { addr_rd: DST, val_f: DATA };

/// Site IDs are annotations, not operands or program counters.
pub(super) closed spec fn copy_program(p: &KernelProgram) -> bool {
    &&& p.reg_p_count == 0 && p.reg_h_count == 0 && p.reg_r_count == 0
    &&& p.reg_rd_count == 2 && p.reg_f_count == 1
    &&& p.body@.len() == 4
    &&& p.body@[0] is Inst && p.body@[0]->Inst_inst == LOAD_SRC
    &&& p.body@[1] is Inst && p.body@[1]->Inst_inst == LOAD_DST
    &&& p.body@[2] is Inst && p.body@[2]->Inst_inst == LOAD_WORD
    &&& p.body@[3] is Inst && p.body@[3]->Inst_inst == STORE_WORD
}

pub(super) fn copy_program_example() -> (p: KernelProgram)
    ensures
        copy_program(&p),
        forall|i: int| 0 <= i < 4 ==> (#[trigger] p.body@[i])->Inst_site_id == i,
{
    let body =
        vec![
        KernelStmt::Inst { site_id: 0, inst: LOAD_SRC },
        KernelStmt::Inst { site_id: 1, inst: LOAD_DST },
        KernelStmt::Inst { site_id: 2, inst: LOAD_WORD },
        KernelStmt::Inst { site_id: 3, inst: STORE_WORD },
    ];
    KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 2,
        reg_f_count: 1,
        body,
    }
}

proof fn lemma_copy_lowering(p: &KernelProgram)
    requires
        copy_program(p),
    ensures
        kernel_lines(p) =~= seq![
            FlatPtxLine::Inst { inst: p.body@[0]->Inst_inst },
            FlatPtxLine::Inst { inst: p.body@[1]->Inst_inst },
            FlatPtxLine::Inst { inst: p.body@[2]->Inst_inst },
            FlatPtxLine::Inst { inst: p.body@[3]->Inst_inst },
            FlatPtxLine::Ret,
        ],
{
    reveal_with_fuel(spec_lower_body, 5);
}

pub(super) proof fn lemma_copy_program_valid(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        copy_program(p),
        f32_launch_valid(s, l),
        s.domain.buffers@.len() == 2,
        l.maxnreg is None,
    ensures
        kernel_program_valid(p, l),
        transport_lines(kernel_lines(p)),
{
    reveal_with_fuel(spec_label_need, 5);
    reveal_with_fuel(loop_registers_valid, 5);
    reveal_with_fuel(spec_body_regs_and_arch_ok, 5);
    let hw = spec_hw_profile(l.target_arch);
    assert(spec_launch_hw_bounds_ok(*l, hw));
    assert(spec_body_regs_and_arch_ok(p.body@, p, hw));
    assert(loop_registers_valid(p.body@, p));
    assert(spec_label_need(p.body@) == 0);
    lemma_copy_lowering(p);
    let lines = kernel_lines(p);
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Inst { inst } => spec_transport_inst(inst) && spec_supported_inst(inst)
            && match inst {
            KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
            KernelInst::LoadParamU32 { .. } => false,
            _ => true,
        },
        FlatPtxLine::Ret => true,
        _ => false,
    } by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
    }
    assert(spec_labels_unique(lines) && spec_branches_well_scoped(lines));
}

/// The parameter loads commit no global accesses. The load and store occur at PCs 2 and 3.
pub(super) open spec fn copy_events(ctx: ThreadContext, mem: Map<int, int>) -> Seq<MemoryEvent> {
    let src = ctx.params_u64[0] as int;
    seq![
        MemoryEvent {
            step_index: 2,
            pc: 2,
            is_write: false,
            addr: src,
            width: 4,
            bytes: spec_mem_bytes_le(mem, src),
        },
        MemoryEvent {
            step_index: 3,
            pc: 3,
            is_write: true,
            addr: ctx.params_u64[1] as int,
            width: 4,
            bytes: spec_u32_le_bytes(spec_load_u32_le(mem, src)),
        },
    ]
}

proof fn lemma_copy_steps(p: &KernelProgram, ctx: ThreadContext, mem: Map<int, int>)
    requires
        copy_program(p),
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        ctx.params_u64[0] as int % 4 == 0,
        ctx.params_u64[1] as int % 4 == 0,
        ctx.params_u64[0] as int + 4 <= 18446744073709551616,
        ctx.params_u64[1] as int + 4 <= 18446744073709551616,
        spec_bytes_initialized(mem, ctx.params_u64[0] as int, 4),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let after = spec_trace_state_after(lines, ctx, init, 4);
            let word = spec_load_u32_le(mem, ctx.params_u64[0] as int);
            &&& spec_trace_events(lines, ctx, init, 4, copy_events(ctx, mem))
            &&& spec_trace_outcome(lines, ctx, init, 4) == StepOutcome::Terminated(after)
            &&& after.mem == spec_store_u32_le(mem, ctx.params_u64[1] as int, word)
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_copy_lowering(p);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let src = ctx.params_u64[0] as int;
    let dst = ctx.params_u64[1] as int;
    let word = spec_load_u32_le(mem, src);
    let t = spec_next_state(lines, ctx, init);
    let u = spec_next_state(lines, ctx, t);
    let v = spec_next_state(lines, ctx, u);
    let end = spec_next_state(lines, ctx, v);
    let events = copy_events(ctx, mem);
    assert({
        &&& spec_step(lines, ctx, init) == StepOutcome::Next(t)
        &&& spec_step(lines, ctx, t) == StepOutcome::Next(u)
        &&& spec_step(lines, ctx, u) == StepOutcome::Next(v)
        &&& spec_step(lines, ctx, v) == StepOutcome::Next(end)
        &&& spec_step(lines, ctx, end) == StepOutcome::Terminated(end)
        &&& spec_step_mem_event(lines, ctx, init, 0) == None
        &&& spec_step_mem_event(lines, ctx, t, 1) == None
        &&& spec_step_mem_event(lines, ctx, u, 2) == Some(events[0])
        &&& spec_step_mem_event(lines, ctx, v, 3) == Some(events[1])
        &&& end.mem == spec_store_u32_le(mem, dst, word)
    }) by {
        reveal(spec_step);
        reveal(spec_step_mem_event);
        assert(t.pc == 1 && t.rd[0] == Some(src));
        assert(u.pc == 2 && u.rd[0] == Some(src) && u.rd[1] == Some(dst));
        lemma_first_uninit_byte_none_iff_initialized(mem, src, 4);
        assert(v.pc == 3 && v.f[0] == Some(word));
        assert(end.pc == 4 && end.mem == spec_store_u32_le(mem, dst, word));
    }
    reveal_with_fuel(spec_trace_ends, 5);
    reveal_with_fuel(spec_trace_state_after, 5);
    reveal_with_fuel(spec_collect_trace_events_from, 5);
    assert(spec_trace_state_after(lines, ctx, init, 4) == end);
    assert(spec_trace_ends(lines, ctx, init, 4, StepOutcome::Terminated(end)));
    assert(spec_collect_trace_events(lines, ctx, init, 4) =~= events);
}

/// The numerical proof can use the bit identity on this same observation, then pass
/// the trace, permissions and coverage directly to `lemma_kernel_execution_intro`.
pub(super) proof fn lemma_copy_trace(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    requires
        copy_program(p),
        f32_launch_valid(s, l),
        kernel_binding(s, l, inp, ctx, mem),
        s.domain.buffers@.len() == 2,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = spec_collect_trace_events(lines, ctx, init, 4);
            let ex = f32_observation(s, inp, lines, ctx, init, 4, Storage::F32);
            &&& spec_trace_events(lines, ctx, init, 4, events)
            &&& events == copy_events(ctx, mem)
            &&& spec_trace_outcome(lines, ctx, init, 4) is Terminated
            &&& f32_accesses_allowed(s, inp, ctx, events)
            &&& f32_store_coverage(s, inp, ctx, events)
            &&& (ex.bits)(1, seq![0int]) == old_bits(inp, 0, seq![0int])
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(old_bits);
    hide(buffer_shape);
    hide(domain_assumptions);
    hide(constraints_hold);
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    let pos = seq![0int];
    let src = ctx.params_u64[0] as int;
    let dst = ctx.params_u64[1] as int;
    let word = spec_load_u32_le(mem, src);
    assert(f32_cell(s, inp, 0, pos) && readable_buffer(s, 0));
    assert(f32_cell(s, inp, 1, pos));
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 0, pos);
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 1, pos);
    assert(word == old_bits(inp, 0, pos));
    lemma_copy_steps(p, ctx, mem);
    assert(0 <= word < 4294967296) by {
        reveal(spec_load_u32_le);
    }
    lemma_u32_store_readback(mem, dst, word);

    assert(l.params@[1].param_id == 1);
    lemma_copy_accesses(s, inp, ctx, mem);
}

proof fn lemma_copy_accesses(s: &OpSpec, inp: &InputState, ctx: ThreadContext, mem: Map<int, int>)
    requires
        effects_well_formed(s),
        s.domain.buffers@.len() == 2,
        s.domain.buffers@[1].shape@.len() == 1,
        access_at(s, 0) == Some(Access::In),
        access_at(s, 1) == Some(Access::Out),
        buffer_shape(s, inp, 0) == seq![1int],
        buffer_shape(s, inp, 1) == seq![1int],
    ensures
        f32_accesses_allowed(s, inp, ctx, copy_events(ctx, mem)),
        f32_store_coverage(s, inp, ctx, copy_events(ctx, mem)),
{
    hide(buffer_shape);
    hide(spec_load_u32_le);
    let events = copy_events(ctx, mem);
    let pos = seq![0int];
    assert(!s.effects.null_slot_protected@[1]);
    assert forall|i: int| #![trigger events[i]] 0 <= i < events.len() implies exists|
        b: u32,
        q: Shape,
    |
        f32_permitted_at(s, inp, ctx, events[i], b, q) by {
        if i == 0 {
            assert(f32_permitted_at(s, inp, ctx, events[i], 0, pos));
        } else {
            assert(i == 1);
            assert(f32_permitted_at(s, inp, ctx, events[i], 1, pos));
        }
    }
    assert forall|b: u32, q: Shape| #[trigger]
        f32_cell(s, inp, b, q) && !protected_location(s, b as int, q) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && events[i].addr == f32_address(
            ctx,
            b,
            q,
        ) by {
        assert(b == 1);
        assert(q[0] == 0);
        assert(events[1].is_write && events[1].addr == f32_address(ctx, b, q));
    }
    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        assert(i == 0);
    }
}

} // verus!
