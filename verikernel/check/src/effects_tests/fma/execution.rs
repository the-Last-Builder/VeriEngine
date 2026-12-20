//! From empty register banks through a fetched, aliased FMA and a single global store.
use super::math::*;
use crate::model_proofs::effects::core::*;
use crate::model_proofs::ideal::core::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::scalar::*;
use crate::model_proofs::satisfaction::core::*;
use verikernel_model::effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::scalar::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

const SRC: Reg64 = Reg64 { id: 0 };

const DST: Reg64 = Reg64 { id: 1 };

const X: RegF32 = RegF32 { id: 0 };

const FACTOR: RegF32 = RegF32 { id: 1 };

const ADDEND: RegF32 = RegF32 { id: 2 };

const LOAD_SRC: KernelInst = KernelInst::LoadParamU64 { dst_rd: SRC, param_id: 0 };

const LOAD_DST: KernelInst = KernelInst::LoadParamU64 { dst_rd: DST, param_id: 1 };

const LOAD_X: KernelInst = KernelInst::LdGlobalF32 { dst_f: X, addr_rd: SRC };

const SET_FACTOR: KernelInst = KernelInst::MovF32 {
    dst_f: FACTOR,
    src_f32: F32Operand::Bits { bits: 0x3f800000 },
};

const FMA: KernelInst = KernelInst::FmaRnF32 { dst_f: X, a_f: X, b_f: FACTOR, c_f: ADDEND };

const STORE: KernelInst = KernelInst::StGlobalF32 { addr_rd: DST, val_f: X };

pub(super) closed spec fn fma_program(p: &KernelProgram, addend: u32) -> bool {
    &&& addend == 0x33800000 || addend == 0
    &&& p.reg_p_count == 0 && p.reg_h_count == 0 && p.reg_r_count == 0
    &&& p.reg_rd_count == 2 && p.reg_f_count == 3
    &&& p.body@.len() == 7
    &&& p.body@[0] is Inst && p.body@[0]->Inst_inst == LOAD_SRC
    &&& p.body@[1] is Inst && p.body@[1]->Inst_inst == LOAD_DST
    &&& p.body@[2] is Inst && p.body@[2]->Inst_inst == LOAD_X
    &&& p.body@[3] is Inst && p.body@[3]->Inst_inst == SET_FACTOR
    &&& p.body@[4] is Inst && p.body@[4]->Inst_inst == (KernelInst::MovF32 {
        dst_f: ADDEND,
        src_f32: F32Operand::Bits { bits: addend },
    })
    &&& p.body@[5] is Inst && p.body@[5]->Inst_inst == FMA
    &&& p.body@[6] is Inst && p.body@[6]->Inst_inst == STORE
}

pub(super) fn fma_program_example(addend: u32) -> (p: KernelProgram)
    requires
        addend == 0x33800000 || addend == 0,
    ensures
        fma_program(&p, addend),
{
    let set_addend = KernelInst::MovF32 {
        dst_f: ADDEND,
        src_f32: F32Operand::Bits { bits: addend },
    };
    let body =
        vec![
        KernelStmt::Inst { site_id: 0, inst: LOAD_SRC },
        KernelStmt::Inst { site_id: 1, inst: LOAD_DST },
        KernelStmt::Inst { site_id: 2, inst: LOAD_X },
        KernelStmt::Inst { site_id: 3, inst: SET_FACTOR },
        KernelStmt::Inst { site_id: 4, inst: set_addend },
        KernelStmt::Inst { site_id: 5, inst: FMA },
        KernelStmt::Inst { site_id: 6, inst: STORE },
    ];
    KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 2,
        reg_f_count: 3,
        body,
    }
}

proof fn lemma_lowering(p: &KernelProgram, addend: u32)
    requires
        fma_program(p, addend),
    ensures
        kernel_lines(p) =~= seq![
            FlatPtxLine::Inst { inst: LOAD_SRC },
            FlatPtxLine::Inst { inst: LOAD_DST },
            FlatPtxLine::Inst { inst: LOAD_X },
            FlatPtxLine::Inst { inst: SET_FACTOR },
            FlatPtxLine::Inst { inst: p.body@[4]->Inst_inst },
            FlatPtxLine::Inst { inst: FMA },
            FlatPtxLine::Inst { inst: STORE },
            FlatPtxLine::Ret,
        ],
{
    reveal_with_fuel(spec_lower_body, 8);
}

pub(super) proof fn lemma_fma_program_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    addend: u32,
)
    requires
        fma_program(p, addend),
        l.params@.len() == 2,
        l.maxnreg is None,
        unit_launch_valid(s, l),
    ensures
        kernel_program_valid(p, l),
{
    reveal_with_fuel(spec_label_need, 8);
    reveal_with_fuel(loop_registers_valid, 8);
    reveal_with_fuel(spec_body_regs_and_arch_ok, 8);
    let hw = spec_hw_profile(l.target_arch);
    assert(spec_launch_hw_bounds_ok(*l, hw));
    assert(spec_body_regs_and_arch_ok(p.body@, p, hw));
    assert(loop_registers_valid(p.body@, p));
    assert(spec_label_need(p.body@) == 0);
    lemma_lowering(p, addend);
    let lines = kernel_lines(p);
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Inst { inst } => spec_supported_inst(inst) && match inst {
            KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
            KernelInst::LoadParamU32 { .. } => false,
            _ => true,
        },
        FlatPtxLine::Ret => true,
        _ => false,
    } by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7);
    }
    assert(spec_labels_unique(lines) && spec_branches_well_scoped(lines));
}

proof fn lemma_fma_steps(
    p: &KernelProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    addend: u32,
) -> (y: int)
    requires
        fma_program(p, addend),
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        ctx.params_u64[0] as int % 4 == 0,
        ctx.params_u64[1] as int % 4 == 0,
        ctx.params_u64[0] as int + 4 <= 18446744073709551616,
        ctx.params_u64[1] as int + 4 <= 18446744073709551616,
        spec_bytes_initialized(mem, ctx.params_u64[0] as int, 4),
        Storage::F32.finite(spec_load_u32_le(mem, ctx.params_u64[0] as int)),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let src = ctx.params_u64[0] as int;
            let dst = ctx.params_u64[1] as int;
            let end = spec_trace_state_after(lines, ctx, init, 7);
            let x = spec_load_u32_le(mem, src);
            let events = spec_collect_trace_events(lines, ctx, init, 7);
            let pre = spec_trace_state_after(lines, ctx, init, 5);
            let store = spec_trace_state_after(lines, ctx, init, 6);
            &&& spec_trace_events(lines, ctx, init, 7, events)
            &&& spec_trace_outcome(lines, ctx, init, 7) == StepOutcome::Terminated(end)
            &&& events.len() == 2
            &&& events[0] == (MemoryEvent {
                step_index: 2,
                pc: 2,
                is_write: false,
                addr: src,
                width: 4,
                bytes: spec_mem_bytes_le(mem, src),
            })
            &&& events[1] == (MemoryEvent {
                step_index: 6,
                pc: 6,
                is_write: true,
                addr: dst,
                width: 4,
                bytes: spec_u32_le_bytes(y),
            })
            &&& forall|i: nat|
                i <= 7 ==> (#[trigger] spec_trace_state_after(lines, ctx, init, i)).pc == i
            &&& spec_current_rd(spec_trace_state_after(lines, ctx, init, 2), SRC) == Ok(src)
            &&& spec_current_f(pre, X) == Ok(x) && spec_current_f(pre, FACTOR) == Ok(0x3f800000int)
            &&& spec_current_f(pre, ADDEND) == Ok(addend as int)
            &&& spec_current_rd(store, DST) == Ok(dst)
            &&& pre.scalar_ordinal == 0 && end.scalar_ordinal == 1
            &&& end.mem == spec_store_u32_le(mem, dst, y)
            &&& Storage::F32.finite(y) && fma_rn_f32(
                ctx.target_arch,
                x,
                0x3f800000,
                addend as int,
            ).allows(y)
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(fma_rn_f32);
    hide(spec_resolve_scalar);
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_lowering(p, addend);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let src = ctx.params_u64[0] as int;
    let dst = ctx.params_u64[1] as int;
    let x = spec_load_u32_le(mem, src);
    let y = lemma_fma_result(ctx.target_arch, x, addend as int);
    let a = spec_next_state(lines, ctx, init);
    let b = spec_next_state(lines, ctx, a);
    let c = spec_next_state(lines, ctx, b);
    let d = spec_next_state(lines, ctx, c);
    let pre = spec_next_state(lines, ctx, d);
    let store = spec_next_state(lines, ctx, pre);
    let end = spec_next_state(lines, ctx, store);
    let load_event = MemoryEvent {
        step_index: 2,
        pc: 2,
        is_write: false,
        addr: src,
        width: 4,
        bytes: spec_mem_bytes_le(mem, src),
    };
    let store_event = MemoryEvent {
        step_index: 6,
        pc: 6,
        is_write: true,
        addr: dst,
        width: 4,
        bytes: spec_u32_le_bytes(y),
    };
    assert({
        &&& spec_step(lines, ctx, init) == StepOutcome::Next(a) && a.pc == 1
        &&& spec_step(lines, ctx, a) == StepOutcome::Next(b) && b.pc == 2
        &&& spec_step(lines, ctx, b) == StepOutcome::Next(c) && c.pc == 3
        &&& spec_step(lines, ctx, c) == StepOutcome::Next(d) && d.pc == 4
        &&& spec_step(lines, ctx, d) == StepOutcome::Next(pre) && pre.pc == 5
        &&& spec_current_rd(b, SRC) == Ok(src)
        &&& spec_current_f(pre, X) == Ok(x) && spec_current_f(pre, FACTOR) == Ok(0x3f800000int)
        &&& spec_current_f(pre, ADDEND) == Ok(addend as int)
        &&& pre.scalar_ordinal == 0 && pre.mem == mem && spec_current_rd(pre, DST) == Ok(dst)
        &&& spec_step_mem_event(lines, ctx, init, 0) == None && spec_step_mem_event(
            lines,
            ctx,
            a,
            1,
        ) == None
        &&& spec_step_mem_event(lines, ctx, b, 2) == Some(load_event)
        &&& spec_step_mem_event(lines, ctx, c, 3) == None && spec_step_mem_event(lines, ctx, d, 4)
            == None
    }) by {
        reveal(spec_step);
        reveal(spec_step_mem_event);
        assert(a.pc == 1 && a.rd[0] == Some(src));
        assert(b.pc == 2 && b.rd[1] == Some(dst));
        lemma_first_uninit_byte_none_iff_initialized(mem, src, 4);
        assert(c.pc == 3 && c.f[0] == Some(x));
        assert(d.pc == 4 && d.f[1] == Some(0x3f800000int));
        assert(pre.pc == 5 && pre.f[2] == Some(addend as int));
    }
    let result = fma_rn_f32(ctx.target_arch, x, 0x3f800000, addend as int);
    lemma_resolve_scalar(result, (ctx.scalar_choices)(0));
    assert(spec_resolve_scalar(result, (ctx.scalar_choices)(0)) == Ok(y));
    assert(spec_scalar_word(FMA, ctx, pre) == Ok(y)) by {
        reveal(spec_scalar_result);
    }
    lemma_scalar_step(lines, ctx, pre, FMA, X, 5);
    assert(spec_step(lines, ctx, pre) == StepOutcome::Next(store));
    assert(store.pc == 6 && store.scalar_ordinal == 1 && store.f[0] == Some(y));
    assert({
        &&& spec_step(lines, ctx, store) == StepOutcome::Next(end)
        &&& spec_step_mem_event(lines, ctx, store, 6) == Some(store_event)
        &&& end.pc == 7 && end.mem == spec_store_u32_le(mem, dst, y) && end.scalar_ordinal == 1
        &&& spec_step(lines, ctx, end) == StepOutcome::Terminated(end)
    }) by {
        reveal(spec_step);
        reveal(spec_step_mem_event);
    }
    reveal_with_fuel(spec_trace_ends, 8);
    reveal_with_fuel(spec_trace_state_after, 8);
    reveal_with_fuel(spec_collect_trace_events_from, 8);
    assert(spec_trace_state_after(lines, ctx, init, 7) == end);
    assert(spec_trace_ends(lines, ctx, init, 7, StepOutcome::Terminated(end)));
    assert(spec_collect_trace_events(lines, ctx, init, 7) =~= seq![load_event, store_event]);
    assert forall|i: nat| i <= 7 implies (#[trigger] spec_trace_state_after(lines, ctx, init, i)).pc
        == i by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7);
    }
    y
}

/// Project only the reached register values and addresses into the ideal trace.
/// This step is independent of the reference formula and its tolerance.
proof fn lemma_fma_ideal_store(
    p: &KernelProgram,
    ctx: ThreadContext,
    init: ThreadState,
    addend: u32,
    x: int,
)
    requires
        fma_program(p, addend),
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        Storage::F32.finite(x),
        ({
            let lines = kernel_lines(p);
            let pre = spec_trace_state_after(lines, ctx, init, 5);
            let store = spec_trace_state_after(lines, ctx, init, 6);
            let end = spec_trace_state_after(lines, ctx, init, 7);
            &&& spec_trace_ends(lines, ctx, init, 7, StepOutcome::Terminated(end))
            &&& forall|i: nat|
                i <= 7 ==> (#[trigger] spec_trace_state_after(lines, ctx, init, i)).pc == i
            &&& spec_current_rd(spec_trace_state_after(lines, ctx, init, 2), SRC) == Ok(
                ctx.params_u64[0] as int,
            )
            &&& spec_current_f(pre, X) == Ok(x) && spec_current_f(pre, FACTOR) == Ok(0x3f800000int)
            &&& spec_current_f(pre, ADDEND) == Ok(addend as int)
            &&& spec_current_rd(store, DST) == Ok(ctx.params_u64[1] as int)
        }),
    ensures
        ({
            let v = ideal_after(kernel_lines(p), ctx, init, 7);
            let t = Storage::F32;
            &&& v is Some
            &&& v->Some_0.words.get(ctx.params_u64[1] as int) == Some(
                Cut::point(t.decode(x) * t.decode(0x3f800000) + t.decode(addend as int)),
            )
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(Storage::decode);
    let lines = kernel_lines(p);
    let end = spec_trace_state_after(lines, ctx, init, 7);
    let dst = ctx.params_u64[1] as int;
    lemma_lowering(p, addend);
    lemma_trace_successful_prefix(lines, ctx, init, 7, StepOutcome::Terminated(end));
    lemma_fma_constants();
    let t = Storage::F32;
    let fused = t.decode(x) * t.decode(0x3f800000) + t.decode(addend as int);
    let empty = empty_ideal();
    assert forall|id: u32| empty.regs.remove(id) == empty.regs by {
        assert(empty.regs.remove(id) =~= empty.regs);
    }
    assert(ideal_after(lines, ctx, init, 0) == Some(empty));
    assert(ideal_after(lines, ctx, init, 1) == Some(empty));
    assert(ideal_after(lines, ctx, init, 2) == Some(empty));
    assert(ideal_after(lines, ctx, init, 3) == Some(empty));
    assert(ideal_after(lines, ctx, init, 4) == Some(empty));
    assert(ideal_after(lines, ctx, init, 5) == Some(empty));
    let pre = spec_trace_state_after(lines, ctx, init, 5);
    assert(ideal_reg(pre, empty, X) == Some(Cut::point(t.decode(x))));
    assert(ideal_reg(pre, empty, FACTOR) == Some(Cut::point(t.decode(0x3f800000))));
    assert(ideal_reg(pre, empty, ADDEND) == Some(Cut::point(t.decode(addend as int))));
    verimath_check::model_proofs::analysis::ring::lemma_mul_points(
        t.decode(x),
        t.decode(0x3f800000),
    );
    verimath_check::model_proofs::analysis::addition::lemma_add_points(
        t.decode(x) * t.decode(0x3f800000),
        t.decode(addend as int),
    );
    let computed = write_ideal_reg(empty, X, Some(Cut::point(fused)));
    assert(ideal_after(lines, ctx, init, 6) == Some(computed));
    let stored = IdealValues { words: empty.words.insert(dst, Cut::point(fused)), ..computed };
    assert(ideal_after(lines, ctx, init, 7) == Some(stored));
}

/// Follow the fetched instructions, not a second computation with injected operands.
pub(super) proof fn lemma_fma_trace(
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
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let events = spec_collect_trace_events(lines, ctx, init, 7);
            let end = spec_trace_state_after(lines, ctx, init, 7);
            let exec = f32_observation(s, inp, lines, ctx, init, 7, Storage::F32);
            let x = old_bits(inp, 0, seq![0int]);
            let y = (exec.bits)(1, seq![0int]);
            &&& spec_trace_events(lines, ctx, init, 7, events)
            &&& spec_trace_outcome(lines, ctx, init, 7) == StepOutcome::Terminated(end)
            &&& end.scalar_ordinal == 1 && events.len() == 2
            &&& ideal_outputs_match(s, inp, lines, ctx, init, 7) == (addend == 0x33800000)
            &&& !tight ==> outputs_numeric_satisfied(s, inp, &exec)
            &&& x == 0x3f800000 ==> y == 0x3f800000
            &&& f32_binding(s, inp, l.params@, ctx, mem)
            &&& exec == unit_observation(s, inp, lines, ctx, init, 7)
            &&& super::cells::accesses_allowed(s, inp, ctx, events)
            &&& super::cells::store_coverage(s, inp, ctx, events)
            &&& f32_accesses_allowed(s, inp, ctx, events) && f32_store_coverage(s, inp, ctx, events)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(f32_accesses_allowed);
    hide(f32_store_coverage);
    hide(ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(super::cells::accesses_allowed);
    hide(super::cells::store_coverage);
    hide(unit_observation);
    hide(ideal_after);
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(fma_rn_f32);
    hide(old_bits);
    hide(buffer_shape);
    hide(input_valid);
    hide(Storage::decode);
    let pos = seq![0int];
    let src = ctx.params_u64[0] as int;
    let dst = ctx.params_u64[1] as int;
    let x = spec_load_u32_le(mem, src);
    super::lemma_f32_pair(s);
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        inp,
        l.params@,
        ctx,
        mem,
    );
    lemma_fma_shape(s, tight, inp);
    assert(f32_cell(s, inp, 0, pos) && readable_buffer(s, 0));
    assert(f32_cell(s, inp, 1, pos));
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 0, pos);
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 1, pos);
    assert(x == old_bits(inp, 0, pos));
    assert(Storage::F32.finite(x)) by {
        lemma_fma_reference(s, tight, inp);
    }
    let y = lemma_fma_steps(p, ctx, mem, addend);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let end = spec_trace_state_after(lines, ctx, init, 7);
    let events = spec_collect_trace_events(lines, ctx, init, 7);
    super::super::lemma_singleton_accesses(s, inp, ctx, events);
    super::lemma_unit_words(s, inp, lines, ctx, init, 7);
    assert(0 <= y < 4294967296) by {
        reveal(vstd::arithmetic::power::pow);
        assert(vstd::arithmetic::power2::pow2(32) == 4294967296) by (compute);
    }
    lemma_u32_store_readback(mem, dst, y);
    assert(spec_load_u32_le(end.mem, dst) == y);
    lemma_fma_ideal_store(p, ctx, init, addend, x);
    let stored = ideal_after(lines, ctx, init, 7)->Some_0;
    let t = Storage::F32;
    let fused = t.decode(x) * t.decode(0x3f800000) + t.decode(addend as int);
    assert(ideal_word(end, stored, dst) == Some(Cut::point(fused)));
    // Discharge the raw scalar outcome and ideal word premises here; callers
    // need only their comparison with the independently specified formula.
    super::lemma_fma_observation(s, inp, lines, ctx, init, l.target_arch, tight, addend);
}

} // verus!
