//! One thread of a structured vector copy, from uninitialized registers through `ret`.
//! Permission and exact data here are local: even two such traces can overlap.
use super::{copy_launch_example, copy_launch_fields, ONE};
use crate::access::{self, AccessQuery, AccessSite};
use crate::model_proofs::address::*;
use crate::model_proofs::effects::core::*;
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::geometry::index::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::satisfaction::core::*;
use verikernel_format::emit::*;
use verikernel_model::address::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::index::*;
use verikernel_model::geometry::*;
use verikernel_model::hardware::spec_hw_profile;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, DimExpr, TargetArch};
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::{access_at, readable_buffer};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, OpSpec};
use vstd::prelude::*;

verus! {

const SRC: Reg64 = Reg64 { id: 0 };

const DST: Reg64 = Reg64 { id: 1 };

const CTA: Reg32 = Reg32 { id: 0 };

const TID: Reg32 = Reg32 { id: 1 };

const INDEX: Reg32 = Reg32 { id: 2 };

const DATA: RegF32 = RegF32 { id: 0 };

const READ: AccessQuery = AccessQuery { base: SRC, index: INDEX, stride: 4, store: false };

const WRITE: AccessQuery = AccessQuery { base: DST, index: INDEX, stride: 4, store: true };

const READ_SITE: AccessSite = AccessSite {
    start: 5,
    tmp: Reg64 { id: 2 },
    dst: Reg64 { id: 3 },
    word: DATA,
};

const WRITE_SITE: AccessSite = AccessSite {
    start: 8,
    tmp: Reg64 { id: 4 },
    dst: Reg64 { id: 5 },
    word: DATA,
};

const LOAD_SRC: KernelInst = KernelInst::LoadParamU64 { dst_rd: SRC, param_id: 0 };

const LOAD_DST: KernelInst = KernelInst::LoadParamU64 { dst_rd: DST, param_id: 1 };

const READ_CTA: KernelInst = KernelInst::ReadSpecial { dst_r: CTA, reg: SpecialReg::CtaIdX };

const READ_TID: KernelInst = KernelInst::ReadSpecial { dst_r: TID, reg: SpecialReg::TidX };

const SCALE_SRC: KernelInst = KernelInst::MulWideU32 {
    dst_rd: READ_SITE.tmp,
    lhs_r: INDEX,
    rhs_u32: U32Operand::Imm { val: 4 },
};

const ADD_SRC: KernelInst = KernelInst::AddU64 {
    dst_rd: READ_SITE.dst,
    lhs_rd: SRC,
    rhs_rd: READ_SITE.tmp,
};

const LOAD_WORD: KernelInst = KernelInst::LdGlobalF32 { dst_f: DATA, addr_rd: READ_SITE.dst };

const SCALE_DST: KernelInst = KernelInst::MulWideU32 {
    dst_rd: WRITE_SITE.tmp,
    lhs_r: INDEX,
    rhs_u32: U32Operand::Imm { val: 4 },
};

const ADD_DST: KernelInst = KernelInst::AddU64 {
    dst_rd: WRITE_SITE.dst,
    lhs_rd: DST,
    rhs_rd: WRITE_SITE.tmp,
};

const STORE_WORD: KernelInst = KernelInst::StGlobalF32 { addr_rd: WRITE_SITE.dst, val_f: DATA };

/// The CTA stride counts elements. Both address triples scale by four bytes per F32.
pub(super) closed spec fn vector_copy_program(p: &KernelProgram, stride: u32) -> bool {
    &&& p.reg_p_count == 0 && p.reg_h_count == 0 && p.reg_r_count == 3
    &&& p.reg_rd_count == 6 && p.reg_f_count == 1
    &&& p.body@.len() == 11
    &&& p.body@[0] is Inst && p.body@[0]->Inst_inst == LOAD_SRC
    &&& p.body@[1] is Inst && p.body@[1]->Inst_inst == LOAD_DST
    &&& p.body@[2] is Inst && p.body@[2]->Inst_inst == READ_CTA
    &&& p.body@[3] is Inst && p.body@[3]->Inst_inst == READ_TID
    &&& p.body@[4] is Inst && p.body@[4]->Inst_inst == (KernelInst::MadLoU32 {
        dst_r: INDEX,
        a_r: CTA,
        b_u32: U32Operand::Imm { val: stride },
        c_r: TID,
    })
    &&& p.body@[5] is Inst && p.body@[5]->Inst_inst == SCALE_SRC
    &&& p.body@[6] is Inst && p.body@[6]->Inst_inst == ADD_SRC
    &&& p.body@[7] is Inst && p.body@[7]->Inst_inst == LOAD_WORD
    &&& p.body@[8] is Inst && p.body@[8]->Inst_inst == SCALE_DST
    &&& p.body@[9] is Inst && p.body@[9]->Inst_inst == ADD_DST
    &&& p.body@[10] is Inst && p.body@[10]->Inst_inst == STORE_WORD
}

pub(super) fn vector_copy_program_example(stride: u32) -> (p: KernelProgram)
    ensures
        vector_copy_program(&p, stride),
{
    let index = KernelInst::MadLoU32 {
        dst_r: INDEX,
        a_r: CTA,
        b_u32: U32Operand::Imm { val: stride },
        c_r: TID,
    };
    let body =
        vec![
        KernelStmt::Inst { site_id: 0, inst: LOAD_SRC },
        KernelStmt::Inst { site_id: 1, inst: LOAD_DST },
        KernelStmt::Inst { site_id: 2, inst: READ_CTA },
        KernelStmt::Inst { site_id: 3, inst: READ_TID },
        KernelStmt::Inst { site_id: 4, inst: index },
        KernelStmt::Inst { site_id: 5, inst: SCALE_SRC },
        KernelStmt::Inst { site_id: 6, inst: ADD_SRC },
        KernelStmt::Inst { site_id: 7, inst: LOAD_WORD },
        KernelStmt::Inst { site_id: 8, inst: SCALE_DST },
        KernelStmt::Inst { site_id: 9, inst: ADD_DST },
        KernelStmt::Inst { site_id: 10, inst: STORE_WORD },
    ];
    KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 3,
        reg_rd_count: 6,
        reg_f_count: 1,
        body,
    }
}

pub(super) open spec fn vector_copy_name() -> Seq<u8> {
    seq![b'v', b'e', b'c', b't', b'o', b'r', b'_', b'c', b'o', b'p', b'y']
}

/// Reuse the singleton's exact `src, dst` ABI, not its unit geometry.
pub(super) open spec fn vector_copy_launch(l: &CoreLaunch) -> bool {
    &&& grid_geometry(l)
    &&& l.entry_name@ == vector_copy_name()
    &&& copy_launch_fields(&CoreLaunch { grid: [ONE, ONE, ONE], block: [1, 1, 1], ..*l })
}

pub(super) fn vector_copy_launch_example(arch: TargetArch, ctas: u64, block: u32) -> (l: CoreLaunch)
    requires
        arch == TargetArch::Sm90a || arch == TargetArch::Sm120a,
        1 <= ctas <= 2_147_483_647,
        1 <= block <= 1024,
    ensures
        vector_copy_launch(&l),
        l.target_arch == arch,
        grid_ctas(&l) == ctas,
        l.block[0] == block,
{
    let mut l = copy_launch_example(arch);
    l.entry_name = vec![b'v', b'e', b'c', b't', b'o', b'r', b'_', b'c', b'o', b'p', b'y'];
    l.grid = [DimExpr::Const { val: ctas }, ONE, ONE];
    l.block = [block, 1, 1];
    proof {
        assert(l.entry_name@ =~= vector_copy_name());
    }
    l
}

spec fn index_regs() -> GridIndexRegs {
    GridIndexRegs { cta: CTA, tid: TID, index: INDEX }
}

proof fn lemma_vector_copy_lowering(p: &KernelProgram, stride: u32)
    requires
        vector_copy_program(p, stride),
    ensures
        access::access_at(p, READ, READ_SITE),
        access::access_at(p, WRITE, WRITE_SITE),
        kernel_lines(p).subrange(2, 5) == grid_index_lines(index_regs(), stride),
        kernel_lines(p) =~= seq![
            FlatPtxLine::Inst { inst: LOAD_SRC },
            FlatPtxLine::Inst { inst: LOAD_DST },
            FlatPtxLine::Inst { inst: READ_CTA },
            FlatPtxLine::Inst { inst: READ_TID },
            FlatPtxLine::Inst { inst: p.body@[4]->Inst_inst },
            FlatPtxLine::Inst { inst: SCALE_SRC },
            FlatPtxLine::Inst { inst: ADD_SRC },
            FlatPtxLine::Inst { inst: LOAD_WORD },
            FlatPtxLine::Inst { inst: SCALE_DST },
            FlatPtxLine::Inst { inst: ADD_DST },
            FlatPtxLine::Inst { inst: STORE_WORD },
            FlatPtxLine::Ret,
        ],
{
    reveal_with_fuel(spec_lower_body, 12);
    assert(kernel_lines(p).subrange(2, 5) =~= grid_index_lines(index_regs(), stride));
}

pub(super) proof fn lemma_vector_copy_program_valid(p: &KernelProgram, l: &CoreLaunch, stride: u32)
    requires
        vector_copy_program(p, stride),
        vector_copy_launch(l),
    ensures
        spec_program_emittable(*l, *p),
        kernel_program_valid(p, l),
        grid_register_budget(p, l),
        transport_lines(kernel_lines(p)),
{
    reveal_with_fuel(spec_label_need, 12);
    reveal_with_fuel(spec_body_valid, 12);
    reveal_with_fuel(loop_registers_valid, 12);
    reveal_with_fuel(spec_body_regs_and_arch_ok, 12);
    assert(spec_symbol(l.entry_name@));
    assert(spec_param_decl(*l, l.params@[0]));
    assert(spec_param_decl(*l, l.params@[1]));
    assert(spec_param(*l, 0) && spec_param(*l, 1));
    assert(spec_label_need(p.body@) == 0);
    assert(spec_program_emittable(*l, *p));
    let hw = spec_hw_profile(l.target_arch);
    assert(spec_launch_hw_bounds_ok(*l, hw));
    assert(spec_body_regs_and_arch_ok(p.body@, p, hw));
    assert(loop_registers_valid(p.body@, p));
    assert(virtual_register_words(p) == 16);
    lemma_vector_copy_lowering(p, stride);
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
            == 8 || i == 9 || i == 10 || i == 11);
    }
    assert(spec_labels_unique(lines) && spec_branches_well_scoped(lines));
}

/// The stride mismatch is not a structural error on either target.
fn vector_copy_examples() {
    let hopper = vector_copy_launch_example(TargetArch::Sm90a, 2, 33);
    let blackwell = vector_copy_launch_example(TargetArch::Sm120a, 2, 33);
    let matched = vector_copy_program_example(33);
    let alias = vector_copy_program_example(32);
    proof {
        lemma_vector_copy_program_valid(&matched, &hopper, 33);
        lemma_vector_copy_program_valid(&matched, &blackwell, 33);
        lemma_vector_copy_program_valid(&alias, &hopper, 32);
        lemma_vector_copy_program_valid(&alias, &blackwell, 32);
    }
}

/// The MAD produces a low word even when the immediate disagrees with the launch.
pub(super) open spec fn vector_index(l: &CoreLaunch, t: nat, stride: u32) -> int {
    let c = thread_coords(l, t);
    spec_wrap32(c.cta_x as int * stride as int + c.tid_x as int)
}

pub(super) open spec fn vector_events(mem: Map<int, int>, src: int, dst: int, bits: int) -> Seq<
    MemoryEvent,
> {
    seq![
        MemoryEvent {
            step_index: 7,
            pc: 7,
            is_write: false,
            addr: src,
            width: 4,
            bytes: spec_mem_bytes_le(mem, src),
        },
        MemoryEvent {
            step_index: 10,
            pc: 10,
            is_write: true,
            addr: dst,
            width: 4,
            bytes: spec_u32_le_bytes(bits),
        },
    ]
}

/// The two address sums must fit independently. The destination need not be initialized.
proof fn lemma_vector_copy_steps(
    p: &KernelProgram,
    l: &CoreLaunch,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
    stride: u32,
    i: int,
)
    requires
        vector_copy_program(p, stride),
        grid_geometry(l),
        t < grid_threads(l),
        i == vector_index(l, t, stride),
        spec_mem_well_formed(mem),
        base.params_u64.dom().contains(0),
        base.params_u64.dom().contains(1),
        base.params_u64[0] as int % 4 == 0,
        base.params_u64[1] as int % 4 == 0,
        base.params_u64[0] as int + 4 * grid_threads(l) <= 18446744073709551616,
        base.params_u64[1] as int + 4 * grid_threads(l) <= 18446744073709551616,
        0 <= i < grid_threads(l),
        spec_bytes_initialized(mem, base.params_u64[0] as int + 4 * i, 4),
    ensures
        ({
            let ctx = grid_context(l, base, t, choices);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let end = spec_trace_state_after(lines, ctx, init, 11);
            let src = base.params_u64[0] as int + 4 * i;
            let dst = base.params_u64[1] as int + 4 * i;
            let bits = spec_load_u32_le(mem, src);
            &&& spec_trace_events(lines, ctx, init, 11, vector_events(mem, src, dst, bits))
            &&& spec_trace_outcome(lines, ctx, init, 11) == StepOutcome::Terminated(end)
            &&& end.mem == spec_store_u32_le(mem, dst, bits)
        }),
{
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_vector_copy_lowering(p, stride);
    lemma_initial_state_well_formed(p, mem);
    let ctx = grid_context(l, base, t, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let x = base.params_u64[0] as int;
    let y = base.params_u64[1] as int;
    let src = x + 4 * i;
    let dst = y + 4 * i;
    let bits = spec_load_u32_le(mem, src);
    let events = vector_events(mem, src, dst, bits);
    let a = spec_next_state(lines, ctx, init);
    let b = spec_next_state(lines, ctx, a);
    assert({
        &&& spec_step(lines, ctx, init) == StepOutcome::Next(a)
        &&& spec_step(lines, ctx, a) == StepOutcome::Next(b)
        &&& spec_step_mem_event(lines, ctx, init, 0) == None
        &&& spec_step_mem_event(lines, ctx, a, 1) == None
        &&& b.pc == 2 && b.mem == mem && b.rd[0] == Some(x) && b.rd[1] == Some(y)
    }) by {
        reveal(spec_step);
        reveal(spec_step_mem_event);
        assert(a.pc == 1 && a.rd[0] == Some(x));
    }
    lemma_step_result_well_formed(lines, ctx, init);
    lemma_step_result_well_formed(lines, ctx, a);
    lemma_grid_index_steps(l, base, choices, t, lines, b, index_regs(), stride);
    let load = spec_trace_state_after(lines, ctx, b, 3);
    assert(load.pc == 5 && spec_current_r(load, INDEX) == Ok(i));
    assert(load.mem == mem && load.rd[0] == Some(x) && load.rd[1] == Some(y));

    lemma_bounded_f32_address(x, i, grid_threads(l) as int);
    lemma_bounded_f32_address(y, i, grid_threads(l) as int);
    assert(i * READ.stride == 4 * i) by (nonlinear_arith)
        requires
            READ.stride == 4,
    ;
    access::lemma_access_at_steps(p, READ, READ_SITE, ctx, load, 5, x, i);
    let read = spec_trace_state_after(lines, ctx, load, 2);
    lemma_first_uninit_byte_none_iff_initialized(mem, src, 4);
    assert(spec_step_mem_event(lines, ctx, read, 7) == Some(events[0]));
    let store = spec_next_state(lines, ctx, read);
    assert(store.pc == 8 && store.f[0] == Some(bits));
    assert(store.rd[1] == Some(y) && store.r[2] == Some(i));
    lemma_step_result_well_formed(lines, ctx, load);
    lemma_step_result_well_formed(lines, ctx, spec_next_state(lines, ctx, load));
    lemma_step_result_well_formed(lines, ctx, read);
    access::lemma_access_at_steps(p, WRITE, WRITE_SITE, ctx, store, 8, y, i);
    let write = spec_trace_state_after(lines, ctx, store, 2);
    assert(i * WRITE.stride == 4 * i);
    assert(spec_step_mem_event(lines, ctx, write, 10) == Some(events[1]));
    let end = spec_next_state(lines, ctx, write);
    assert(end.pc == 11 && end.mem == spec_store_u32_le(mem, dst, bits));
    assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end)) by {
        reveal(spec_step);
    }
    reveal_with_fuel(spec_trace_ends, 12);
    reveal_with_fuel(spec_trace_state_after, 12);
    reveal_with_fuel(spec_collect_trace_events_from, 12);
    assert(spec_trace_state_after(lines, ctx, init, 11) == end);
    assert(spec_trace_ends(lines, ctx, init, 11, StepOutcome::Terminated(end)));
    assert(spec_collect_trace_events(lines, ctx, init, 11) =~= events);
}

/// No assumption about the formula or tolerance is needed for a bitwise transport trace.
pub(super) open spec fn vector_copy_buffers(s: &OpSpec, inp: &InputState, l: &CoreLaunch) -> bool {
    &&& access_at(s, 0) == Some(Access::In) && access_at(s, 1) == Some(Access::Out)
    &&& !null_slot_protected_at(s, 1)
    &&& buffer_shape(s, inp, 0) == seq![grid_threads(l) as int]
    &&& buffer_shape(s, inp, 1) == seq![grid_threads(l) as int]
}

pub(super) open spec fn vector_copy_trace(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    i: int,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let events = spec_collect_trace_events(lines, ctx, init, 11);
    let end = spec_trace_state_after(lines, ctx, init, 11);
    let pos = seq![i];
    let src = f32_address(ctx, 0, pos);
    let dst = f32_address(ctx, 1, pos);
    let bits = old_bits(inp, 0, pos);
    &&& transport_lines(lines)
    &&& spec_trace_events(lines, ctx, init, 11, events)
    &&& spec_trace_outcome(lines, ctx, init, 11) == StepOutcome::Terminated(end)
    &&& events == vector_events(mem, src, dst, bits)
    &&& f32_accesses_allowed(s, inp, ctx, events)
    &&& f32_permitted_at(s, inp, ctx, events[0], 0, pos)
    &&& f32_permitted_at(s, inp, ctx, events[1], 1, pos)
    &&& spec_load_u32_le(mem, src) == bits
    &&& end.mem == spec_store_u32_le(mem, dst, bits)
    &&& spec_bytes_initialized(end.mem, dst, 4)
    &&& spec_load_u32_le(end.mem, dst) == bits
}

/// Local permission depends on the actual low word, not on the intended thread index.
pub(super) proof fn lemma_vector_copy_trace_at(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
    stride: u32,
)
    requires
        vector_copy_program(p, stride),
        vector_copy_launch(l),
        f32_binding(s, inp, l.params@, base, mem),
        vector_copy_buffers(s, inp, l),
        t < grid_threads(l),
        0 <= vector_index(l, t, stride) < grid_threads(l),
    ensures
        vector_copy_trace(
            s,
            p,
            inp,
            grid_context(l, base, t, choices),
            mem,
            vector_index(l, t, stride),
        ),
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
    hide(input_valid);
    hide(kernel_program_valid);
    hide(spec_program_emittable);
    lemma_vector_copy_program_valid(p, l, stride);
    lemma_grid_context_binding(s, l, inp, base, mem, t, choices, base.scalar_choices);
    let ctx = grid_context(l, base, t, choices);
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        inp,
        l.params@,
        base,
        mem,
    );
    crate::model_proofs::effects_ownership::ownership::lemma_f32_binding(
        s,
        inp,
        l.params@,
        ctx,
        mem,
    );
    let i = vector_index(l, t, stride);
    let pos = seq![i];
    let src = f32_address(ctx, 0, pos);
    let dst = f32_address(ctx, 1, pos);
    let bits = old_bits(inp, 0, pos);
    assert(f32_cell(s, inp, 0, pos) && readable_buffer(s, 0));
    assert(f32_cell(s, inp, 1, pos));
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 0, pos);
    lemma_f32_cell_bounds(s, inp, l.params@, ctx, mem, 1, pos);
    assert(spec_load_u32_le(mem, src) == bits);
    lemma_vector_copy_steps(p, l, base, mem, choices, t, stride, i);
    assert(0 <= bits < 4294967296) by {
        reveal(spec_load_u32_le);
    }
    lemma_u32_store_readback(mem, dst, bits);
    let events = vector_events(mem, src, dst, bits);
    assert(f32_permitted_at(s, inp, ctx, events[0], 0, pos));
    assert(f32_permitted_at(s, inp, ctx, events[1], 1, pos));
    assert forall|k: int| #![trigger events[k]] 0 <= k < events.len() implies exists|
        b: u32,
        q: Shape,
    |
        f32_permitted_at(s, inp, ctx, events[k], b, q) by {
        assert(k == 0 || k == 1);
    }
}

/// With the matching immediate even the last thread at length 2^32 fits in `%r2`.
pub(super) proof fn lemma_vector_copy_trace(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
)
    requires
        vector_copy_program(p, l.block[0]),
        vector_copy_launch(l),
        f32_binding(s, inp, l.params@, base, mem),
        vector_copy_buffers(s, inp, l),
        t < grid_threads(l) <= 4_294_967_296,
    ensures
        vector_copy_trace(s, p, inp, grid_context(l, base, t, choices), mem, t as int),
{
    hide(f32_binding);
    hide(vector_copy_trace);
    lemma_thread_coords(l, t);
    assert(vector_index(l, t, l.block[0]) == t);
    lemma_vector_copy_trace_at(s, p, l, inp, base, mem, choices, t, l.block[0]);
}

/// At a partial warp boundary, two individually permitted stores hit the same word.
pub(super) proof fn lemma_vector_copy_stride_alias(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        super::math::vector_copy_spec(s, 66),
        f32_binding(s, inp, l.params@, base, mem),
        vector_copy_program(p, 32),
        vector_copy_launch(l),
        grid_ctas(l) == 2,
        l.block[0] == 33,
    ensures
        ({
            let a = grid_context(l, base, 32, choices);
            let b = grid_context(l, base, 33, choices);
            let init = spec_initial_state_for_program(p, mem);
            let dst = f32_address(base, 1, seq![32int]);
            &&& vector_copy_trace(s, p, inp, a, mem, 32)
            &&& vector_copy_trace(s, p, inp, b, mem, 32)
            &&& f32_store_at(spec_collect_trace_events(kernel_lines(p), a, init, 11), 1, dst)
            &&& f32_store_at(spec_collect_trace_events(kernel_lines(p), b, init, 11), 1, dst)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(input_valid);
    hide(buffer_shape);
    hide(well_formed);
    hide(formula_defined);
    hide(spec_load_u32_le);
    hide(spec_store_u32_le);
    hide(spec_mem_bytes_le);
    hide(spec_u32_le_bytes);
    super::math::lemma_vector_copy_valid(s, 66);
    assert(grid_threads(l) == 66);
    assert(vector_copy_buffers(s, inp, l));
    assert(vector_index(l, 32, 32) == 32 && vector_index(l, 33, 32) == 32);
    lemma_vector_copy_trace_at(s, p, l, inp, base, mem, choices, 32, 32);
    lemma_vector_copy_trace_at(s, p, l, inp, base, mem, choices, 33, 32);
}

} // verus!
