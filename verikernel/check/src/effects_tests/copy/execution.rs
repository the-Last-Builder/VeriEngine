//! Direct and indexed one-word F32 copies, through the implicit return.
//! The proof starts with uninitialized register banks and the caller's actual byte map.
use crate::access::{self, AccessQuery, AccessSite};
use crate::bind_ptx;
use verikernel_format::emit::*;
use verikernel_model::address::*;
use verikernel_model::effects::*;
use verikernel_model::hardware::spec_hw_profile;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::{access_at, readable_buffer};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, OpSpec, Storage};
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

const INDEX: Reg32 = Reg32 { id: 0 };

const SRC_OFFSET: Reg64 = Reg64 { id: 2 };

const SRC_ADDR: Reg64 = Reg64 { id: 3 };

const DST_OFFSET: Reg64 = Reg64 { id: 4 };

const DST_ADDR: Reg64 = Reg64 { id: 5 };

const SCALE_SRC: KernelInst = KernelInst::MulWideU32 {
    dst_rd: SRC_OFFSET,
    lhs_r: INDEX,
    rhs_u32: U32Operand::Imm { val: 4 },
};

const ADD_SRC: KernelInst = KernelInst::AddU64 {
    dst_rd: SRC_ADDR,
    lhs_rd: SRC,
    rhs_rd: SRC_OFFSET,
};

const INDEXED_LOAD: KernelInst = KernelInst::LdGlobalF32 { dst_f: DATA, addr_rd: SRC_ADDR };

const SCALE_DST: KernelInst = KernelInst::MulWideU32 {
    dst_rd: DST_OFFSET,
    lhs_r: INDEX,
    rhs_u32: U32Operand::Imm { val: 4 },
};

const ADD_DST: KernelInst = KernelInst::AddU64 {
    dst_rd: DST_ADDR,
    lhs_rd: DST,
    rhs_rd: DST_OFFSET,
};

const INDEXED_STORE: KernelInst = KernelInst::StGlobalF32 { addr_rd: DST_ADDR, val_f: DATA };

const READ: AccessQuery = AccessQuery { base: SRC, index: INDEX, stride: 4, store: false };

const WRITE: AccessQuery = AccessQuery { base: DST, index: INDEX, stride: 4, store: true };

const READ_SITE: AccessSite = AccessSite { start: 3, tmp: SRC_OFFSET, dst: SRC_ADDR, word: DATA };

const WRITE_SITE: AccessSite = AccessSite { start: 6, tmp: DST_OFFSET, dst: DST_ADDR, word: DATA };

/// Only the immediate changes between the copy and its out-of-bounds control.
pub(super) closed spec fn indexed_copy_program(p: &KernelProgram, index: u32) -> bool {
    &&& p.reg_p_count == 0 && p.reg_h_count == 0 && p.reg_r_count == 1
    &&& p.reg_rd_count == 6 && p.reg_f_count == 1
    &&& p.body@.len() == 9
    &&& p.body@[0] is Inst && p.body@[0]->Inst_inst == LOAD_SRC
    &&& p.body@[1] is Inst && p.body@[1]->Inst_inst == LOAD_DST
    &&& p.body@[2] is Inst && p.body@[2]->Inst_inst == (KernelInst::MovU32 {
        dst_r: INDEX,
        src_u32: U32Operand::Imm { val: index },
    })
    &&& p.body@[3] is Inst && p.body@[3]->Inst_inst == SCALE_SRC
    &&& p.body@[4] is Inst && p.body@[4]->Inst_inst == ADD_SRC
    &&& p.body@[5] is Inst && p.body@[5]->Inst_inst == INDEXED_LOAD
    &&& p.body@[6] is Inst && p.body@[6]->Inst_inst == SCALE_DST
    &&& p.body@[7] is Inst && p.body@[7]->Inst_inst == ADD_DST
    &&& p.body@[8] is Inst && p.body@[8]->Inst_inst == INDEXED_STORE
}

pub(super) fn indexed_copy_program_example(index: u32) -> (p: KernelProgram)
    ensures
        indexed_copy_program(&p, index),
{
    let set_index = KernelInst::MovU32 { dst_r: INDEX, src_u32: U32Operand::Imm { val: index } };
    let body =
        vec![
        KernelStmt::Inst { site_id: 0, inst: LOAD_SRC },
        KernelStmt::Inst { site_id: 1, inst: LOAD_DST },
        KernelStmt::Inst { site_id: 2, inst: set_index },
        KernelStmt::Inst { site_id: 3, inst: SCALE_SRC },
        KernelStmt::Inst { site_id: 4, inst: ADD_SRC },
        KernelStmt::Inst { site_id: 5, inst: INDEXED_LOAD },
        KernelStmt::Inst { site_id: 6, inst: SCALE_DST },
        KernelStmt::Inst { site_id: 7, inst: ADD_DST },
        KernelStmt::Inst { site_id: 8, inst: INDEXED_STORE },
    ];
    KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 1,
        reg_rd_count: 6,
        reg_f_count: 1,
        body,
    }
}

proof fn lemma_indexed_copy_lowering(p: &KernelProgram, index: u32)
    requires
        indexed_copy_program(p, index),
    ensures
        access::access_at(p, READ, READ_SITE),
        access::access_at(p, WRITE, WRITE_SITE),
        kernel_lines(p) =~= seq![
            FlatPtxLine::Inst { inst: LOAD_SRC },
            FlatPtxLine::Inst { inst: LOAD_DST },
            FlatPtxLine::Inst { inst: p.body@[2]->Inst_inst },
            FlatPtxLine::Inst { inst: SCALE_SRC },
            FlatPtxLine::Inst { inst: ADD_SRC },
            FlatPtxLine::Inst { inst: INDEXED_LOAD },
            FlatPtxLine::Inst { inst: SCALE_DST },
            FlatPtxLine::Inst { inst: ADD_DST },
            FlatPtxLine::Inst { inst: INDEXED_STORE },
            FlatPtxLine::Ret,
        ],
{
    reveal_with_fuel(spec_lower_body, 10);
}

/// The same two sites are found for every index immediate and candidate batch.
pub(super) fn indexed_copy_accesses(
    l: &CoreLaunch,
    p: &KernelProgram,
    index: u32,
    hints: &[[u32; 6]],
) -> (res: Result<(), EmitError>)
    requires
        super::indexed_copy_launch(l),
        indexed_copy_program(p, index),
    ensures
        res == Ok(()),
{
    proof {
        reveal_with_fuel(spec_label_need, 10);
        reveal_with_fuel(spec_body_valid, 10);
        assert(spec_symbol(l.entry_name@));
        assert(spec_param_decl(*l, l.params@[0]));
        assert(spec_param_decl(*l, l.params@[1]));
        assert(spec_param(*l, 0) && spec_param(*l, 1));
        assert(spec_program_emittable(*l, *p));
        lemma_indexed_copy_lowering(p, index);
        assert forall|q: AccessQuery, w: AccessSite| #[trigger] access::access_at(p, q, w) implies {
            &&& q == READ ==> w == READ_SITE
            &&& q == WRITE ==> w == WRITE_SITE
        } by {
            let k = w.start;
            assert(k == 0 || k == 1 || k == 2 || k == 3 || k == 4 || k == 5 || k == 6 || k == 7);
        }
    }
    let bytes = encode_ptx(l, p)?;
    let matched = bind_ptx(l, p, &bytes)?;
    assert(matched.is_some());
    if let Some(bound) = matched {
        assert(bound.rep(l, p, bytes@));
        let read = bound.find_access(READ, hints);
        let write = bound.find_access(WRITE, hints);
        assert(read == Some(READ_SITE));
        assert(write == Some(WRITE_SITE));
    }
    Ok(())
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

pub(super) proof fn lemma_copy_program_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    index: u32,
)
    requires
        copy_program(p) || indexed_copy_program(p, index),
        f32_launch_valid(s, l),
        s.domain.buffers@.len() == 2,
        l.maxnreg is None,
    ensures
        kernel_program_valid(p, l),
        transport_lines(kernel_lines(p)),
{
    reveal_with_fuel(spec_label_need, 10);
    reveal_with_fuel(loop_registers_valid, 10);
    reveal_with_fuel(spec_body_regs_and_arch_ok, 10);
    if copy_program(p) {
        lemma_copy_lowering(p);
    } else {
        lemma_indexed_copy_lowering(p, index);
    }
    let hw = spec_hw_profile(l.target_arch);
    assert(spec_launch_hw_bounds_ok(*l, hw));
    assert(spec_body_regs_and_arch_ok(p.body@, p, hw));
    assert(loop_registers_valid(p.body@, p));
    assert(spec_label_need(p.body@) == 0);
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
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6 || i == 7 || i
            == 8 || i == 9);
    }
    assert(spec_labels_unique(lines) && spec_branches_well_scoped(lines));
}

/// The only two committed accesses in either straight-line trace.
spec fn copy_events(mem: Map<int, int>, src: int, dst: int, load_pc: nat, store_pc: nat) -> Seq<
    MemoryEvent,
> {
    seq![
        MemoryEvent {
            step_index: load_pc,
            pc: load_pc,
            is_write: false,
            addr: src,
            width: 4,
            bytes: spec_mem_bytes_le(mem, src),
        },
        MemoryEvent {
            step_index: store_pc,
            pc: store_pc,
            is_write: true,
            addr: dst,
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
            &&& spec_trace_events(
                lines,
                ctx,
                init,
                4,
                copy_events(mem, ctx.params_u64[0] as int, ctx.params_u64[1] as int, 2, 3),
            )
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
    let events = copy_events(mem, src, dst, 2, 3);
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

/// Start with the reached register bank, not its construction. The two
/// triples still commit at absolute steps 5 and 8, including in the control.
proof fn lemma_indexed_accesses(
    p: &KernelProgram,
    ctx: ThreadContext,
    load: ThreadState,
    x: int,
    y: int,
    index: u32,
)
    requires
        access::access_at(p, READ, READ_SITE),
        access::access_at(p, WRITE, WRITE_SITE),
        kernel_lines(p).len() == 10,
        kernel_lines(p)[9] is Ret,
        spec_state_well_formed(load),
        spec_state_reg_counts_match(load, p),
        load.pc == 3,
        load.rd.len() >= 2,
        load.r.len() >= 1,
        load.f.len() >= 1,
        load.rd[0] == Some(x),
        load.rd[1] == Some(y),
        load.r[0] == Some(index as int),
        0 <= x,
        0 <= y,
        x % 4 == 0,
        y % 4 == 0,
        x + 4 * index + 4 <= 18446744073709551616,
        y + 4 * index + 4 <= 18446744073709551616,
        spec_bytes_initialized(load.mem, x + 4 * index, 4),
    ensures
        ({
            let lines = kernel_lines(p);
            let src = x + 4 * index;
            let dst = y + 4 * index;
            let end = spec_trace_state_after(lines, ctx, load, 6);
            &&& spec_trace_ends(lines, ctx, load, 6, StepOutcome::Terminated(end))
            &&& spec_step(lines, ctx, end) == StepOutcome::Terminated(end)
            &&& spec_collect_trace_events_from(lines, ctx, load, 3, 6) == copy_events(
                load.mem,
                src,
                dst,
                5,
                8,
            )
            &&& end.mem == spec_store_u32_le(load.mem, dst, spec_load_u32_le(load.mem, src))
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_mem_well_formed);
    hide(spec_opt_seq_bounded);
    let lines = kernel_lines(p);
    let mem = load.mem;
    let src = x + 4 * index;
    let dst = y + 4 * index;
    let word = spec_load_u32_le(mem, src);
    let events = copy_events(mem, src, dst, 5, 8);
    access::lemma_access_at_steps(p, READ, READ_SITE, ctx, load, 3, x, index as int);
    let read = spec_trace_state_after(lines, ctx, load, 2);
    assert(index * READ.stride == 4 * index) by (nonlinear_arith)
        requires
            READ.stride == 4,
    ;
    lemma_first_uninit_byte_none_iff_initialized(mem, src, 4);
    assert(spec_step_mem_event(lines, ctx, read, 5) == Some(events[0]));
    let store = spec_next_state(lines, ctx, read);
    assert(store.pc == 6 && store.f[0] == Some(word));
    assert(store.rd[1] == Some(y) && store.r[0] == Some(index as int));
    lemma_step_result_well_formed(lines, ctx, load);
    lemma_step_result_well_formed(lines, ctx, spec_next_state(lines, ctx, load));
    lemma_step_result_well_formed(lines, ctx, read);
    access::lemma_access_at_steps(p, WRITE, WRITE_SITE, ctx, store, 6, y, index as int);
    let write = spec_trace_state_after(lines, ctx, store, 2);
    assert(index * WRITE.stride == 4 * index);
    assert(spec_step_mem_event(lines, ctx, write, 8) == Some(events[1]));
    let end = spec_next_state(lines, ctx, write);
    assert(end.pc == 9 && end.mem == spec_store_u32_le(mem, dst, word));
    assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end)) by {
        reveal(spec_step);
    }
    reveal_with_fuel(spec_trace_ends, 7);
    reveal_with_fuel(spec_trace_state_after, 7);
    reveal_with_fuel(spec_collect_trace_events_from, 7);
    assert(spec_trace_state_after(lines, ctx, load, 6) == end);
    assert(spec_trace_ends(lines, ctx, load, 6, StepOutcome::Terminated(end)));
    assert(spec_collect_trace_events_from(lines, ctx, load, 3, 6) =~= events);
}

/// The address lemmas establish local steps, not buffer ownership. The control also
/// takes both triples successfully, but its store lies beyond the output extent.
proof fn lemma_indexed_copy_steps(
    p: &KernelProgram,
    ctx: ThreadContext,
    mem: Map<int, int>,
    index: u32,
)
    requires
        indexed_copy_program(p, index),
        ctx.params_u64.dom().contains(0),
        ctx.params_u64.dom().contains(1),
        spec_mem_well_formed(mem),
        ctx.params_u64[0] as int % 4 == 0,
        ctx.params_u64[1] as int % 4 == 0,
        ctx.params_u64[0] as int + 4 * index + 4 <= 18446744073709551616,
        ctx.params_u64[1] as int + 4 * index + 4 <= 18446744073709551616,
        spec_bytes_initialized(mem, ctx.params_u64[0] as int + 4 * index, 4),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let after = spec_trace_state_after(lines, ctx, init, 9);
            let src = ctx.params_u64[0] as int + 4 * index;
            let dst = ctx.params_u64[1] as int + 4 * index;
            &&& spec_trace_events(lines, ctx, init, 9, copy_events(mem, src, dst, 5, 8))
            &&& spec_trace_outcome(lines, ctx, init, 9) == StepOutcome::Terminated(after)
            &&& after.mem == spec_store_u32_le(mem, dst, spec_load_u32_le(mem, src))
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_state_well_formed);
    hide(copy_events);
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_indexed_copy_lowering(p, index);
    lemma_initial_state_well_formed(p, mem);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let x = ctx.params_u64[0] as int;
    let y = ctx.params_u64[1] as int;
    let events = copy_events(mem, x + 4 * index, y + 4 * index, 5, 8);
    let a = spec_next_state(lines, ctx, init);
    let b = spec_next_state(lines, ctx, a);
    let load = spec_next_state(lines, ctx, b);
    assert({
        &&& spec_step(lines, ctx, init) == StepOutcome::Next(a)
        &&& spec_step(lines, ctx, a) == StepOutcome::Next(b)
        &&& spec_step(lines, ctx, b) == StepOutcome::Next(load)
        &&& spec_step_mem_event(lines, ctx, init, 0) == None
        &&& spec_step_mem_event(lines, ctx, a, 1) == None
        &&& spec_step_mem_event(lines, ctx, b, 2) == None
        &&& a.pc == 1 && b.pc == 2 && load.pc == 3
        &&& load.mem == mem && load.rd[0] == Some(x) && load.rd[1] == Some(y)
        &&& load.r[0] == Some(index as int)
    }) by {
        reveal(spec_step);
        reveal(spec_step_mem_event);
        assert(a.pc == 1 && a.rd[0] == Some(x));
        assert(b.pc == 2 && b.rd[1] == Some(y));
    }
    lemma_step_result_well_formed(lines, ctx, init);
    lemma_step_result_well_formed(lines, ctx, a);
    lemma_step_result_well_formed(lines, ctx, b);
    lemma_indexed_accesses(p, ctx, load, x, y, index);
    let end = spec_trace_state_after(lines, ctx, load, 6);
    reveal_with_fuel(spec_trace_ends, 4);
    reveal_with_fuel(spec_trace_state_after, 4);
    reveal_with_fuel(spec_collect_trace_events_from, 4);
    assert(spec_trace_state_after(lines, ctx, init, 9) == end);
    assert(spec_trace_ends(lines, ctx, init, 9, StepOutcome::Terminated(end)));
    assert(spec_collect_trace_events(lines, ctx, init, 9) == events);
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
        copy_program(p) || indexed_copy_program(p, 0),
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
            let n = p.body@.len();
            let events = spec_collect_trace_events(lines, ctx, init, n);
            let ex = f32_observation(s, inp, lines, ctx, init, n, Storage::F32);
            &&& spec_trace_events(lines, ctx, init, n, events)
            &&& spec_trace_outcome(lines, ctx, init, n) is Terminated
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
    if copy_program(p) {
        lemma_copy_steps(p, ctx, mem);
    } else {
        lemma_bounded_f32_address(src, 0, buffer_shape(s, inp, 0)[0]);
        lemma_bounded_f32_address(dst, 0, buffer_shape(s, inp, 1)[0]);
        lemma_indexed_copy_steps(p, ctx, mem, 0);
    }
    assert(0 <= word < 4294967296) by {
        reveal(spec_load_u32_le);
    }
    lemma_u32_store_readback(mem, dst, word);

    assert(l.params@[1].param_id == 1);
    assert(!s.effects.null_slot_protected@[1]);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(kernel_lines(p), ctx, init, p.body@.len());
    super::super::lemma_singleton_accesses(s, inp, ctx, events);
}

/// A legal zero input with the adjacent output bytes also initialized to zero.
proof fn lemma_adjacent_words(s: &OpSpec, l: &CoreLaunch) -> (binding: (
    InputState,
    ThreadContext,
    Map<int, int>,
))
    requires
        super::math::copy_spec(s),
        spec_valid(s),
        f32_launch_valid(s, l),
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
    assert(kernel_binding(s, l, &inp, ctx, mem)) by {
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
    (inp, ctx, mem)
}

/// Both triples execute and Ret is reached. With adjacent, initialized words at
/// 4 and 8, index one reads the output at 8 and writes an unowned byte at 12.
pub(super) proof fn lemma_index_one_violation(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        super::math::copy_spec(s),
        indexed_copy_program(p, 1),
        super::indexed_copy_launch(l),
    ensures
        spec_valid(s),
        f32_launch_valid(s, l),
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
    super::math::lemma_copy_valid(s);
    super::lemma_copy_launch_valid(s, l);
    lemma_copy_program_valid(s, p, l, 1);
    let (inp, ctx, mem) = lemma_adjacent_words(s, l);
    lemma_indexed_copy_steps(p, ctx, mem, 1);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(lines, ctx, init, 9);
    assert(events[0].addr == 8 && f32_store_at(events, 1, 12));
    lemma_f32_unowned_byte(s, &inp, l.params@, ctx, mem, events, 1, 12);
    if kernel_satisfies_spec(s, p, l) {
        lemma_kernel_outcome(s, p, l, &inp, ctx, mem, 9, spec_trace_outcome(lines, ctx, init, 9));
    }
}

} // verus!
