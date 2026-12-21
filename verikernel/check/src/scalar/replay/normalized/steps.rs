//! Isolated single-step operational + ideal + memory-event lemmas for
//! `normalized::program`. Keeping each `spec_step` / `ideal_step` unfolding in
//! its own small helper prevents SMT quantifier blowup in loop inductions.
use crate::model_proofs::counted_loop::core::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CmpOp, CoreParamKind};
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Shared silent step (no memory event, `ideal_step` returns `Some(v)`).
pub(super) proof fn lemma_silent_inst_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    post: ThreadState,
)
    requires
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
        spec_step(lines, ctx, pre) == StepOutcome::Next(post),
        spec_step_mem_event(lines, ctx, pre, k) == None,
        ideal_step(lines, ctx, pre, v) == Some(v),
    ensures
        next_prefix(lines, ctx, init, k + 1, post),
        spec_trace_state_after(lines, ctx, init, k + 1) == post,
        ideal_after(lines, ctx, init, k + 1) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k + 1) == events,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == ideal_step(lines, ctx, pre, v));
}

/// 3-step `WhileLtU32` header when `iv < bound` (enter body).
pub(in crate::scalar::replay) proof fn lemma_header_enter(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    iv_val: int,
    bound: int,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        spec_state_well_formed(pre),
        c.iv.id != c.limit.id,
        c.cond_pred.id < pre.p.len(),
        c.iv.id < pre.r.len(),
        c.limit.id < pre.r.len(),
        pre.pc == c.header,
        pre.r[c.iv.id as int] == Some(iv_val),
        pre.r[c.limit.id as int] == Some(bound),
        iv_val < bound,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 3);
            &&& next_prefix(lines, ctx, init, k + 3, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 3) == post
            &&& ideal_after(lines, ctx, init, k + 3) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 3) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    lemma_loop_header(lines, ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(pre, c.header + 1);
    let s2 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 2);
    let s3 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 3);
    assert(ideal_step(lines, ctx, pre, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 1, s1, v, events, s2);
    assert(ideal_step(lines, ctx, s2, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 2, s2, v, events, s3);
}

/// 4-step `WhileLtU32` header when `iv >= bound` (exit loop past exit label).
pub(in crate::scalar::replay) proof fn lemma_header_exit(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    iv_val: int,
    bound: int,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        spec_state_well_formed(pre),
        c.iv.id != c.limit.id,
        c.cond_pred.id < pre.p.len(),
        c.iv.id < pre.r.len(),
        c.limit.id < pre.r.len(),
        pre.pc == c.header,
        pre.r[c.iv.id as int] == Some(iv_val),
        pre.r[c.limit.id as int] == Some(bound),
        iv_val >= bound,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.latch + 3);
            &&& next_prefix(lines, ctx, init, k + 4, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 4) == post
            &&& ideal_after(lines, ctx, init, k + 4) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 4) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    lemma_loop_header(lines, ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(pre, c.header + 1);
    let s2 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.header + 2);
    let s3 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.latch + 2);
    let s4 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.latch + 3);
    assert(ideal_step(lines, ctx, pre, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 1, s1, v, events, s2);
    assert(ideal_step(lines, ctx, s2, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 2, s2, v, events, s3);
    assert(ideal_step(lines, ctx, s3, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 3, s3, v, events, s4);
}

/// 2-step `WhileLtU32` latch (`AddU32` + `Branch` back to header).
pub(in crate::scalar::replay) proof fn lemma_latch_back(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    iv_val: int,
    bound: int,
)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        spec_state_well_formed(pre),
        c.cond_pred.id < pre.p.len(),
        c.iv.id < pre.r.len(),
        c.limit.id < pre.r.len(),
        pre.pc == c.latch,
        pre.r[c.iv.id as int] == Some(iv_val),
        pre.r[c.limit.id as int] == Some(bound),
        0 <= iv_val + c.step as int <= u32::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, c.iv.id, iv_val + c.step as int), c.header);
            &&& next_prefix(lines, ctx, init, k + 2, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 2) == post
            &&& ideal_after(lines, ctx, init, k + 2) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 2) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    lemma_small_mod((iv_val + c.step as int) as nat, 4294967296);
    lemma_loop_latch(lines, ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(spec_set_r(pre, c.iv.id, iv_val + c.step as int), c.latch + 1);
    let s2 = spec_with_pc(spec_set_r(pre, c.iv.id, iv_val + c.step as int), c.header);
    assert(ideal_step(lines, ctx, pre, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_inst_step(lines, ctx, init, k + 1, s1, v, events, s2);
}

/// Step `MovU32 { dst_r, src_u32: Imm { val } }`.
pub(super) proof fn lemma_step_mov_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    val: u32,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: dst, src_u32: U32Operand::Imm { val } },
        }),
        dst.id < pre.r.len(),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, dst.id, val as int), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    let post = spec_with_pc(spec_set_r(pre, dst.id, val as int), pre.pc + 1);
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MovF32 { dst_f, src_f32: Bits { bits } }` (for finite F32 constant bits).
pub(super) proof fn lemma_step_mov_f32_bits(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: RegF32,
    bits: u32,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: dst, src_f32: F32Operand::Bits { bits } },
        }),
        dst.id < pre.f.len(),
        Storage::F32.finite(bits as int),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_f(pre, dst.id, bits as int), pre.pc + 1);
            let u = write_ideal_reg(v, dst, None);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& ideal_reg(post, u, dst) == Some(Cut::point(Storage::F32.decode(bits as int)))
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    let post = spec_with_pc(spec_set_f(pre, dst.id, bits as int), pre.pc + 1);
    let u = write_ideal_reg(v, dst, None);
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == Some(u));
}

/// Step `MadLoU32 { dst_r, a_r, b_u32: Imm { val }, c_r }` (no 32-bit overflow).
pub(super) proof fn lemma_step_mad_lo_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    a: Reg32,
    b: u32,
    c: Reg32,
    av: int,
    cv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 {
                dst_r: dst,
                a_r: a,
                b_u32: U32Operand::Imm { val: b },
                c_r: c,
            },
        }),
        dst.id < pre.r.len() && a.id < pre.r.len() && c.id < pre.r.len(),
        pre.r[a.id as int] == Some(av),
        pre.r[c.id as int] == Some(cv),
        0 <= av * b as int + cv <= u32::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, dst.id, av * b as int + cv), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_small_mod((av * b as int + cv) as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(pre, dst.id, av * b as int + cv), pre.pc + 1);
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MulWideU32 { dst_rd, lhs_r, rhs_u32: Imm { val } }` (no 64-bit overflow).
pub(in crate::scalar::replay) proof fn lemma_step_mul_wide(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg64,
    lhs: Reg32,
    val: u32,
    lv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: dst,
                lhs_r: lhs,
                rhs_u32: U32Operand::Imm { val },
            },
        }),
        dst.id < pre.rd.len() && lhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        0 <= lv * val as int <= u64::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_rd(pre, dst.id, lv * val as int), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_small_mod((lv * val as int) as nat, 18446744073709551616);
    let post = spec_with_pc(spec_set_rd(pre, dst.id, lv * val as int), pre.pc + 1);
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `AddU64 { dst_rd, lhs_rd, rhs_rd }` (no 64-bit overflow).
pub(in crate::scalar::replay) proof fn lemma_step_add_u64(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg64,
    lhs: Reg64,
    rhs: Reg64,
    lv: int,
    rv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 { dst_rd: dst, lhs_rd: lhs, rhs_rd: rhs },
        }),
        dst.id < pre.rd.len() && lhs.id < pre.rd.len() && rhs.id < pre.rd.len(),
        pre.rd[lhs.id as int] == Some(lv),
        pre.rd[rhs.id as int] == Some(rv),
        0 <= lv + rv <= u64::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_rd(pre, dst.id, lv + rv), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_small_mod((lv + rv) as nat, 18446744073709551616);
    let post = spec_with_pc(spec_set_rd(pre, dst.id, lv + rv), pre.pc + 1);
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `SetpU32 { dst_p, op: CmpOp::Gt, lhs_r, rhs_u32: Reg { reg } }`.
pub(super) proof fn lemma_step_setp_gt_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Pred,
    lhs: Reg32,
    rhs: Reg32,
    lv: int,
    rv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: dst,
                op: CmpOp::Gt,
                lhs_r: lhs,
                rhs_u32: U32Operand::Reg { reg: rhs },
            },
        }),
        dst.id < pre.p.len() && lhs.id < pre.r.len() && rhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        pre.r[rhs.id as int] == Some(rv),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_p(pre, dst.id, lv > rv), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    let post = spec_with_pc(spec_set_p(pre, dst.id, lv > rv), pre.pc + 1);
    lemma_silent_inst_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `LdGlobalBf16ToF32` on an untouched initialized BF16 input cell.
pub(super) proof fn lemma_step_ld_bf16(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    addr: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f: dst, tmp_h, addr_rd },
        }),
        dst.id < pre.f.len() && tmp_h.id < pre.h.len() && addr_rd.id < pre.rd.len(),
        pre.rd[addr_rd.id as int] == Some(addr),
        0 <= addr && addr + 2 <= 18446744073709551616 && addr % 2 == 0,
        spec_bytes_initialized(pre.mem, addr, 2),
        !v.words.dom().contains(addr),
        Storage::Bf16.finite(element::load(Storage::Bf16, pre.mem, addr)),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let raw = element::load(Storage::Bf16, pre.mem, addr);
            let wide = raw * 65536;
            let post = spec_with_pc(
                ThreadState {
                    h: pre.h.update(tmp_h.id as int, Some(raw)),
                    f: pre.f.update(dst.id as int, Some(wide)),
                    ..pre
                },
                pre.pc + 1,
            );
            let u = write_ideal_reg(v, dst, None);
            let e = MemoryEvent {
                step_index: k,
                pc: pre.pc,
                is_write: false,
                addr,
                width: 2,
                bytes: seq![pre.mem[addr] % 256, pre.mem[addr + 1] % 256],
            };
            &&& Storage::F32.finite(wide)
            &&& Storage::F32.decode(wide) == Storage::Bf16.decode(raw)
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& ideal_reg(post, u, dst) == Some(Cut::point(Storage::Bf16.decode(raw)))
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events.push(e)
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(pre.mem.dom().contains(addr) && pre.mem.dom().contains(addr + 1));
    let raw = element::load(Storage::Bf16, pre.mem, addr);
    lemma_first_uninit_byte_none_iff_initialized(pre.mem, addr, 2);
    lemma_widen_value(raw);
    let wide = crate::model_proofs::hardware::scalar::lemma_widen(ctx.target_arch, raw);
    assert(wide == raw * 65536);
    assert(verikernel_model::hardware::scalar::cvt_f32_bf16(ctx.target_arch, raw).allows(wide));
    let inner = ThreadState {
        h: pre.h.update(tmp_h.id as int, Some(raw)),
        f: pre.f.update(dst.id as int, Some(wide)),
        ..pre
    };
    let post = spec_with_pc(inner, pre.pc + 1);
    let u = write_ideal_reg(v, dst, None);
    let e = MemoryEvent {
        step_index: k,
        pc: pre.pc,
        is_write: false,
        addr,
        width: 2,
        bytes: seq![pre.mem[addr] % 256, pre.mem[addr + 1] % 256],
    };
    assert(bf16::spec_load(ctx, pre, dst, tmp_h, addr_rd, k) == Ok((inner, e)));
    assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post)) by {
        reveal(spec_step);
    }
    assert(spec_step_mem_event(lines, ctx, pre, k) == Some(e)) by {
        reveal(spec_step_mem_event);
    }
    assert(ideal_step(lines, ctx, pre, v) == Some(u)) by {
        reveal(ideal_step);
    }
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == Some(u));
}

/// Step `SelpF32 { dst_f, a_f32: Reg { reg: a }, b_f: b, pred }`.
pub(super) proof fn lemma_step_selp_reg(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: RegF32,
    a: RegF32,
    b: RegF32,
    pred: Pred,
    pv: bool,
    aw: int,
    bw: int,
    ai: Cut,
    bi: Cut,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: dst,
                a_f32: F32Operand::Reg { reg: a },
                b_f: b,
                pred,
            },
        }),
        dst.id < pre.f.len() && a.id < pre.f.len() && b.id < pre.f.len() && pred.id < pre.p.len(),
        pre.p[pred.id as int] == Some(pv),
        pre.f[a.id as int] == Some(aw),
        pre.f[b.id as int] == Some(bw),
        ideal_reg(pre, v, a) == Some(ai),
        ideal_reg(pre, v, b) == Some(bi),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let w = if pv {
                aw
            } else {
                bw
            };
            let xi = if pv {
                ai
            } else {
                bi
            };
            let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& u.words == v.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == v.regs.get(id))
            &&& ideal_reg(post, u, dst) == Some(xi)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    let w = if pv {
        aw
    } else {
        bw
    };
    let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == ideal_step(lines, ctx, pre, v));
}

/// Step `SelpF32 { dst_f, a_f32: Bits { bits: 0 }, b_f: b, pred }`.
pub(super) proof fn lemma_step_selp_zero(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: RegF32,
    b: RegF32,
    pred: Pred,
    pv: bool,
    bw: int,
    bi: Cut,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: dst,
                a_f32: F32Operand::Bits { bits: 0 },
                b_f: b,
                pred,
            },
        }),
        dst.id < pre.f.len() && b.id < pre.f.len() && pred.id < pre.p.len(),
        pre.p[pred.id as int] == Some(pv),
        pre.f[b.id as int] == Some(bw),
        ideal_reg(pre, v, b) == Some(bi),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let w = if pv {
                0int
            } else {
                bw
            };
            let xi = if pv {
                Cut::point(0real)
            } else {
                bi
            };
            let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
            let u = ideal_step(lines, ctx, pre, v)->Some_0;
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& u.words == v.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == v.regs.get(id))
            &&& ideal_reg(post, u, dst) == Some(xi)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
    let w = if pv {
        0int
    } else {
        bw
    };
    let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == ideal_step(lines, ctx, pre, v));
}

/// Step any scalar F32 arithmetic instruction whose `spec_scalar_result` is nonempty.
pub(in crate::scalar::replay) proof fn lemma_step_scalar_arith(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    inst: KernelInst,
    dst: RegF32,
    res: ScalarResult,
    expected_ideal: Cut,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst { inst }),
        spec_scalar_result(inst, ctx.target_arch, pre) == Ok(res),
        exists|w: int| res.allows(w),
        spec_scalar_dst(inst) == Some(dst),
        dst.id < pre.f.len(),
        ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst, Some(expected_ideal))),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let w = spec_scalar_word(inst, ctx, pre)->Ok_0;
            let post = spec_with_pc(
                ThreadState {
                    scalar_ordinal: pre.scalar_ordinal + 1,
                    ..spec_set_f(pre, dst.id, w)
                },
                pre.pc + 1,
            );
            let u = write_ideal_reg(v, dst, Some(expected_ideal));
            &&& res.allows(w)
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& ideal_reg(post, u, dst) == Some(expected_ideal)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(ideal_transfer);
    lemma_resolve_scalar(res, (ctx.scalar_choices)(pre.scalar_ordinal));
    lemma_scalar_step(lines, ctx, pre, inst, dst, k);
    assert(spec_is_next(lines, ctx, pre));
    let w = spec_scalar_word(inst, ctx, pre)->Ok_0;
    let post = spec_with_pc(
        ThreadState { scalar_ordinal: pre.scalar_ordinal + 1, ..spec_set_f(pre, dst.id, w) },
        pre.pc + 1,
    );
    assert(post == spec_next_state(lines, ctx, pre));
    assert(Storage::F32.finite(w));
    vstd::arithmetic::power2::lemma2_to64();
    assert(0 <= w < 4294967296);
    assert(spec_step(lines, ctx, pre) == StepOutcome::Next(post));
    assert(ideal_step(lines, ctx, pre, v) == Some(write_ideal_reg(v, dst, Some(expected_ideal))))
        by {
        reveal(ideal_step);
    }
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == ideal_step(lines, ctx, pre, v));
}

/// Step `StGlobalF32AsBf16 { addr_rd, src_f, tmp_h }` at aligned `addr`.
pub(super) proof fn lemma_step_st_bf16(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    addr_rd: Reg64,
    src_f: RegF32,
    tmp_h: Reg16,
    addr: int,
    src_w: int,
    ideal_val: Cut,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f: src_f },
        }),
        addr_rd.id < pre.rd.len() && src_f.id < pre.f.len() && tmp_h.id < pre.h.len(),
        pre.rd[addr_rd.id as int] == Some(addr),
        pre.f[src_f.id as int] == Some(src_w),
        ideal_reg(pre, v, src_f) == Some(ideal_val),
        0 <= addr && addr + 2 <= 18446744073709551616 && addr % 2 == 0,
        exists|b: int| cvt_rn_bf16_f32(ctx.target_arch, src_w).allows(b),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let st_ok = bf16::spec_store(ctx, pre, addr_rd, tmp_h, src_f, k);
            let post = spec_with_pc(st_ok->Ok_0.0, pre.pc + 1);
            let e = st_ok->Ok_0.1;
            let b = element::load(Storage::Bf16, post.mem, addr);
            let u = IdealValues { words: replace_override(v.words, addr, Some(ideal_val)), ..v };
            &&& st_ok is Ok
            &&& cvt_rn_bf16_f32(ctx.target_arch, src_w).allows(b)
            &&& 0 <= b < 65536
            &&& e.is_write && e.addr == addr && e.width == 2
            &&& e.bytes == seq![b % 256, b / 256]
            &&& post.pc == pre.pc + 1
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events.push(e)
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    let res = cvt_rn_bf16_f32(ctx.target_arch, src_w);
    lemma_resolve_scalar(res, (ctx.scalar_choices)(pre.scalar_ordinal));
    let b = spec_resolve_scalar(res, (ctx.scalar_choices)(pre.scalar_ordinal))->Ok_0;
    assert(res.allows(b));
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    let st_ok = bf16::spec_store(ctx, pre, addr_rd, tmp_h, src_f, k);
    assert(st_ok is Ok);
    let inner = st_ok->Ok_0.0;
    let post = spec_with_pc(inner, pre.pc + 1);
    let e = st_ok->Ok_0.1;
    assert(element::load(Storage::Bf16, post.mem, addr) == b) by {
        lemma_fundamental_div_mod(b, 256);
        lemma_mod_bound(b, 256);
        lemma_small_mod((b % 256) as nat, 256);
        lemma_small_mod((b / 256) as nat, 256);
    }
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    let u = IdealValues { words: replace_override(v.words, addr, Some(ideal_val)), ..v };
    assert(ideal_after(lines, ctx, init, k + 1) == Some(u));
}

/// Step `Ret` to terminate the prefix cleanly.
pub(super) proof fn lemma_step_ret(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
)
    requires
        pre.pc < lines.len(),
        lines[pre.pc as int] is Ret,
        next_prefix(lines, ctx, init, k, pre),
    ensures
        spec_trace_ends(lines, ctx, init, k, StepOutcome::Terminated(pre)),
        spec_trace_events(lines, ctx, init, k, spec_collect_trace_events(lines, ctx, init, k)),
{
    lemma_terminate_prefix(lines, ctx, init, k, pre);
}

} // verus!
