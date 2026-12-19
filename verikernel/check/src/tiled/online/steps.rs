//! Isolated single-step operational + ideal + memory-event lemmas for tiled
//! online and two-pass rescaled-monoid kernels (both F32 and BF16 outputs).
use crate::model_proofs::counted_loop::core::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::counted_loop::*;
use verikernel_model::effects::element;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Shared silent step (no memory event, `ideal_step` returns `Some(v)`).
pub(super) proof fn lemma_silent_step(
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
pub(super) proof fn lemma_header_enter(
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
    lemma_silent_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 1, s1, v, events, s2);
    assert(ideal_step(lines, ctx, s2, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 2, s2, v, events, s3);
}

/// 4-step `WhileLtU32` header when `iv >= bound` (exit loop past exit label).
pub(super) proof fn lemma_header_exit(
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
    lemma_silent_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 1, s1, v, events, s2);
    assert(ideal_step(lines, ctx, s2, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 2, s2, v, events, s3);
    assert(ideal_step(lines, ctx, s3, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 3, s3, v, events, s4);
}

/// 2-step `WhileLtU32` latch (`AddU32` + `Branch` back to header).
pub(super) proof fn lemma_latch_back(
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
    lemma_silent_step(lines, ctx, init, k, pre, v, events, s1);
    assert(ideal_step(lines, ctx, s1, v) == Some(v));
    lemma_silent_step(lines, ctx, init, k + 1, s1, v, events, s2);
}

/// Step `MovU32 { dst_r, src_u32 }` for either `Imm` or `Reg`.
pub(super) proof fn lemma_step_mov_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    src: U32Operand,
    val: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: dst, src_u32: src },
        }),
        dst.id < pre.r.len(),
        match src {
            U32Operand::Imm { val: c } => val == c as int,
            U32Operand::Reg { reg } => reg.id < pre.r.len() && pre.r[reg.id as int] == Some(val),
        },
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, dst.id, val), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    let post = spec_with_pc(spec_set_r(pre, dst.id, val), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MovF32 { dst_f, src_f32: Bits { bits } }` (finite constant).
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

/// Step `MovF32 { dst_f, src_f32: Reg { reg } }`, preserving physical word & ideal value.
pub(super) proof fn lemma_step_mov_f32_reg(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: RegF32,
    src: RegF32,
    w: int,
    xi: Cut,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: dst, src_f32: F32Operand::Reg { reg: src } },
        }),
        dst.id < pre.f.len() && src.id < pre.f.len(),
        pre.f[src.id as int] == Some(w),
        ideal_reg(pre, v, src) == Some(xi),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
            let u = write_ideal_reg(v, dst, v.regs.get(src.id));
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(u)
            &&& ideal_reg(post, u, dst) == Some(xi)
            &&& u.words == v.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == v.regs.get(id))
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    hide(next_prefix);
    let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
    let u = write_ideal_reg(v, dst, v.regs.get(src.id));
    lemma_prefix_state(lines, ctx, init, k, pre);
    lemma_extend_prefix(lines, ctx, init, k, pre, post);
    assert(ideal_after(lines, ctx, init, k + 1) == Some(u));
}

/// Step `AddU32 { dst_r, lhs_r, rhs_u32: Imm { val } }` (no 32-bit overflow).
pub(super) proof fn lemma_step_add_u32_imm(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    lhs: Reg32,
    val: u32,
    lv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r: dst, lhs_r: lhs, rhs_u32: U32Operand::Imm { val } },
        }),
        dst.id < pre.r.len() && lhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        0 <= lv + val as int <= u32::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, dst.id, lv + val as int), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_small_mod((lv + val as int) as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(pre, dst.id, lv + val as int), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MinU32 { dst_r, lhs_r, rhs_r }`.
pub(super) proof fn lemma_step_min_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    lhs: Reg32,
    rhs: Reg32,
    lv: int,
    rv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MinU32 { dst_r: dst, lhs_r: lhs, rhs_r: rhs },
        }),
        dst.id < pre.r.len() && lhs.id < pre.r.len() && rhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        pre.r[rhs.id as int] == Some(rv),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let m = if lv <= rv {
                lv
            } else {
                rv
            };
            let post = spec_with_pc(spec_set_r(pre, dst.id, m), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    let m = if lv <= rv {
        lv
    } else {
        rv
    };
    let post = spec_with_pc(spec_set_r(pre, dst.id, m), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `SubU32 { dst_r, lhs_r, rhs_u32: Reg { reg } }` (wrapping mod `2^32`).
pub(super) proof fn lemma_step_sub_u32_reg(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Reg32,
    lhs: Reg32,
    rhs: Reg32,
    lv: int,
    rv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SubU32 {
                dst_r: dst,
                lhs_r: lhs,
                rhs_u32: U32Operand::Reg { reg: rhs },
            },
        }),
        dst.id < pre.r.len() && lhs.id < pre.r.len() && rhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        pre.r[rhs.id as int] == Some(rv),
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let w = spec_wrap32(lv - rv);
            let post = spec_with_pc(spec_set_r(pre, dst.id, w), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_mod_bound(lv - rv, 4294967296);
    let post = spec_with_pc(spec_set_r(pre, dst.id, spec_wrap32(lv - rv)), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MadLoU32 { dst_r, a_r, b_u32, c_r }` for either `Imm` or `Reg` multiplier.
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
    b: U32Operand,
    c: Reg32,
    av: int,
    bv: int,
    cv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 { dst_r: dst, a_r: a, b_u32: b, c_r: c },
        }),
        dst.id < pre.r.len() && a.id < pre.r.len() && c.id < pre.r.len(),
        pre.r[a.id as int] == Some(av),
        pre.r[c.id as int] == Some(cv),
        match b {
            U32Operand::Imm { val } => bv == val as int,
            U32Operand::Reg { reg } => reg.id < pre.r.len() && pre.r[reg.id as int] == Some(bv),
        },
        0 <= av * bv + cv <= u32::MAX,
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(pre, dst.id, av * bv + cv), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    lemma_small_mod((av * bv + cv) as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(pre, dst.id, av * bv + cv), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `MulWideU32 { dst_rd, lhs_r, rhs_u32: Imm { val } }`.
pub(super) proof fn lemma_step_mul_wide(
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
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `AddU64 { dst_rd, lhs_rd, rhs_rd }`.
pub(super) proof fn lemma_step_add_u64(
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
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
}

/// Step `SetpU32 { dst_p, op, lhs_r, rhs_u32 }` for any `CmpOp` and `Imm`/`Reg`.
pub(super) proof fn lemma_step_setp_u32(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    pre: ThreadState,
    v: IdealValues,
    events: Seq<MemoryEvent>,
    dst: Pred,
    op: CmpOp,
    lhs: Reg32,
    rhs: U32Operand,
    lv: int,
    rv: int,
)
    requires
        spec_state_well_formed(pre),
        pre.pc < lines.len(),
        lines[pre.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 { dst_p: dst, op, lhs_r: lhs, rhs_u32: rhs },
        }),
        dst.id < pre.p.len() && lhs.id < pre.r.len(),
        pre.r[lhs.id as int] == Some(lv),
        match rhs {
            U32Operand::Imm { val } => rv == val as int,
            U32Operand::Reg { reg } => reg.id < pre.r.len() && pre.r[reg.id as int] == Some(rv),
        },
        next_prefix(lines, ctx, init, k, pre),
        ideal_after(lines, ctx, init, k) == Some(v),
        spec_collect_trace_events(lines, ctx, init, k) == events,
    ensures
        ({
            let bit = match op {
                CmpOp::Eq => lv == rv,
                CmpOp::Ne => lv != rv,
                CmpOp::Lt => lv < rv,
                CmpOp::Le => lv <= rv,
                CmpOp::Gt => lv > rv,
                CmpOp::Ge => lv >= rv,
            };
            let post = spec_with_pc(spec_set_p(pre, dst.id, bit), pre.pc + 1);
            &&& next_prefix(lines, ctx, init, k + 1, post)
            &&& spec_trace_state_after(lines, ctx, init, k + 1) == post
            &&& ideal_after(lines, ctx, init, k + 1) == Some(v)
            &&& spec_collect_trace_events(lines, ctx, init, k + 1) == events
            &&& spec_state_well_formed(post)
        }),
{
    let bit = match op {
        CmpOp::Eq => lv == rv,
        CmpOp::Ne => lv != rv,
        CmpOp::Lt => lv < rv,
        CmpOp::Le => lv <= rv,
        CmpOp::Gt => lv > rv,
        CmpOp::Ge => lv >= rv,
    };
    let post = spec_with_pc(spec_set_p(pre, dst.id, bit), pre.pc + 1);
    lemma_silent_step(lines, ctx, init, k, pre, v, events, post);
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
