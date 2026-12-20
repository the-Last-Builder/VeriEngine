//! Isolated single-step operational + ideal + memory-event lemmas for tiled
//! online and two-pass rescaled-monoid kernels (both F32 and BF16 outputs),
//! threaded through `OnlineExecCtx` and opaque `online_trace_at`.
use crate::model_proofs::counted_loop::core::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::operational::core::*;
use crate::model_proofs::operational::prefix::*;
use crate::model_proofs::operational::scalar::*;
use crate::tiled::ctx::*;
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

/// Establish `ec.trace_at` at step `0` for any well-formed initial thread state.
pub(super) proof fn lemma_trace_at_init(ec: OnlineExecCtx) -> (tr: OnlineTraceAt)
    requires
        spec_state_well_formed(ec.init),
    ensures
        tr == (OnlineTraceAt {
            k: 0,
            st: ec.init,
            iv: empty_ideal(),
            ev: Seq::<MemoryEvent>::empty(),
        }),
        ec.trace_at(tr),
{
    let tr = OnlineTraceAt {
        k: 0,
        st: ec.init,
        iv: empty_ideal(),
        ev: Seq::<MemoryEvent>::empty(),
    };
    reveal(next_prefix);
    reveal(online_trace_at);
    tr
}

/// Extract `spec_state_well_formed(tr.st)` from opaque `ec.trace_at(tr)`.
pub(super) proof fn lemma_trace_at_wf(ec: OnlineExecCtx, tr: OnlineTraceAt)
    requires
        ec.trace_at(tr),
    ensures
        spec_state_well_formed(tr.st),
{
    reveal(online_trace_at);
}

/// Shared silent step (no memory event, `ideal_step` returns `Some(tr.iv)`).
pub(super) proof fn lemma_silent_step(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    post: ThreadState,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        spec_step(ec.lines, ec.ctx, tr.st) == StepOutcome::Next(post),
        spec_step_mem_event(ec.lines, ec.ctx, tr.st, tr.k) == None,
        ideal_step(ec.lines, ec.ctx, tr.st, tr.iv) == Some(tr.iv),
        spec_state_well_formed(post),
    ensures
        tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }),
        ec.trace_at(tr2),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(next_prefix);
    reveal(online_trace_at);
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, tr.st);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, tr.st, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == ideal_step(
        ec.lines,
        ec.ctx,
        tr.st,
        tr.iv,
    ));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }
}

/// 3-step `WhileLtU32` header when `iv < bound` (enter body).
pub(super) proof fn lemma_header_enter(
    ec: OnlineExecCtx,
    c: CountedLoop,
    tr: OnlineTraceAt,
    iv_val: int,
    bound: int,
) -> (tr2: OnlineTraceAt)
    requires
        spec_labels_unique(ec.lines),
        loop_layout(ec.lines, c),
        ec.trace_at(tr),
        c.iv.id != c.limit.id,
        c.cond_pred.id < tr.st.p.len(),
        c.iv.id < tr.st.r.len(),
        c.limit.id < tr.st.r.len(),
        tr.st.pc == c.header,
        tr.st.r[c.iv.id as int] == Some(iv_val),
        tr.st.r[c.limit.id as int] == Some(bound),
        iv_val < bound,
    ensures
        ({
            let post = spec_with_pc(spec_set_p(tr.st, c.cond_pred.id, true), c.header + 3);
            tr2 == (OnlineTraceAt { k: tr.k + 3, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_trace_at_wf(ec, tr);
    let pre = tr.st;
    lemma_loop_header(ec.lines, ec.ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(pre, c.header + 1);
    let s2 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 2);
    let s3 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, true), c.header + 3);
    assert(ideal_step(ec.lines, ec.ctx, pre, tr.iv) == Some(tr.iv));
    let t1 = lemma_silent_step(ec, tr, s1);
    assert(ideal_step(ec.lines, ec.ctx, s1, tr.iv) == Some(tr.iv));
    let t2 = lemma_silent_step(ec, t1, s2);
    assert(ideal_step(ec.lines, ec.ctx, s2, tr.iv) == Some(tr.iv));
    lemma_silent_step(ec, t2, s3)
}

/// 4-step `WhileLtU32` header when `iv >= bound` (exit loop past exit label).
pub(super) proof fn lemma_header_exit(
    ec: OnlineExecCtx,
    c: CountedLoop,
    tr: OnlineTraceAt,
    iv_val: int,
    bound: int,
) -> (tr2: OnlineTraceAt)
    requires
        spec_labels_unique(ec.lines),
        loop_layout(ec.lines, c),
        ec.trace_at(tr),
        c.iv.id != c.limit.id,
        c.cond_pred.id < tr.st.p.len(),
        c.iv.id < tr.st.r.len(),
        c.limit.id < tr.st.r.len(),
        tr.st.pc == c.header,
        tr.st.r[c.iv.id as int] == Some(iv_val),
        tr.st.r[c.limit.id as int] == Some(bound),
        iv_val >= bound,
    ensures
        ({
            let post = spec_with_pc(spec_set_p(tr.st, c.cond_pred.id, false), c.latch + 3);
            tr2 == (OnlineTraceAt { k: tr.k + 4, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_trace_at_wf(ec, tr);
    let pre = tr.st;
    lemma_loop_header(ec.lines, ec.ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(pre, c.header + 1);
    let s2 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.header + 2);
    let s3 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.latch + 2);
    let s4 = spec_with_pc(spec_set_p(pre, c.cond_pred.id, false), c.latch + 3);
    assert(ideal_step(ec.lines, ec.ctx, pre, tr.iv) == Some(tr.iv));
    let t1 = lemma_silent_step(ec, tr, s1);
    assert(ideal_step(ec.lines, ec.ctx, s1, tr.iv) == Some(tr.iv));
    let t2 = lemma_silent_step(ec, t1, s2);
    assert(ideal_step(ec.lines, ec.ctx, s2, tr.iv) == Some(tr.iv));
    let t3 = lemma_silent_step(ec, t2, s3);
    assert(ideal_step(ec.lines, ec.ctx, s3, tr.iv) == Some(tr.iv));
    lemma_silent_step(ec, t3, s4)
}

/// 2-step `WhileLtU32` latch (`AddU32` + `Branch` back to header).
pub(super) proof fn lemma_latch_back(
    ec: OnlineExecCtx,
    c: CountedLoop,
    tr: OnlineTraceAt,
    iv_val: int,
    bound: int,
) -> (tr2: OnlineTraceAt)
    requires
        spec_labels_unique(ec.lines),
        loop_layout(ec.lines, c),
        ec.trace_at(tr),
        c.cond_pred.id < tr.st.p.len(),
        c.iv.id < tr.st.r.len(),
        c.limit.id < tr.st.r.len(),
        tr.st.pc == c.latch,
        tr.st.r[c.iv.id as int] == Some(iv_val),
        tr.st.r[c.limit.id as int] == Some(bound),
        0 <= iv_val + c.step as int <= u32::MAX,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(tr.st, c.iv.id, iv_val + c.step as int), c.header);
            tr2 == (OnlineTraceAt { k: tr.k + 2, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_trace_at_wf(ec, tr);
    let pre = tr.st;
    lemma_small_mod((iv_val + c.step as int) as nat, 4294967296);
    lemma_loop_latch(ec.lines, ec.ctx, c, pre, iv_val, bound);
    let s1 = spec_with_pc(spec_set_r(pre, c.iv.id, iv_val + c.step as int), c.latch + 1);
    let s2 = spec_with_pc(spec_set_r(pre, c.iv.id, iv_val + c.step as int), c.header);
    assert(ideal_step(ec.lines, ec.ctx, pre, tr.iv) == Some(tr.iv));
    let t1 = lemma_silent_step(ec, tr, s1);
    assert(ideal_step(ec.lines, ec.ctx, s1, tr.iv) == Some(tr.iv));
    lemma_silent_step(ec, t1, s2)
}

/// Step `MovU32 { dst_r, src_u32 }` for either `Imm` or `Reg`.
pub(super) proof fn lemma_step_mov_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    src: U32Operand,
    val: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovU32 { dst_r: dst, src_u32: src },
        }),
        dst.id < tr.st.r.len(),
        match src {
            U32Operand::Imm { val: c } => val == c as int,
            U32Operand::Reg { reg } => reg.id < tr.st.r.len() && tr.st.r[reg.id as int] == Some(
                val,
            ),
        },
    ensures
        ({
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `MovF32 { dst_f, src_f32: Bits { bits } }` (finite constant).
pub(super) proof fn lemma_step_mov_f32_bits(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: RegF32,
    bits: u32,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: dst, src_f32: F32Operand::Bits { bits } },
        }),
        dst.id < tr.st.f.len(),
        Storage::F32.finite(bits as int),
    ensures
        ({
            let post = spec_with_pc(spec_set_f(tr.st, dst.id, bits as int), tr.st.pc + 1);
            let u = write_ideal_reg(tr.iv, dst, None);
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev })
            &&& ec.trace_at(tr2)
            &&& ideal_reg(post, u, dst) == Some(Cut::point(Storage::F32.decode(bits as int)))
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let post = spec_with_pc(spec_set_f(tr.st, dst.id, bits as int), tr.st.pc + 1);
    let u = write_ideal_reg(tr.iv, dst, None);
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, tr.st);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, tr.st, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == Some(u));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev }
}

/// Step `MovF32 { dst_f, src_f32: Reg { reg } }`, preserving physical word & ideal value.
pub(super) proof fn lemma_step_mov_f32_reg(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: RegF32,
    src: RegF32,
    w: int,
    xi: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: dst, src_f32: F32Operand::Reg { reg: src } },
        }),
        dst.id < tr.st.f.len() && src.id < tr.st.f.len(),
        tr.st.f[src.id as int] == Some(w),
        ideal_reg(tr.st, tr.iv, src) == Some(xi),
    ensures
        ({
            let post = spec_with_pc(spec_set_f(tr.st, dst.id, w), tr.st.pc + 1);
            let u = write_ideal_reg(tr.iv, dst, tr.iv.regs.get(src.id));
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev })
            &&& ec.trace_at(tr2)
            &&& ideal_reg(post, u, dst) == Some(xi)
            &&& u.words == tr.iv.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == tr.iv.regs.get(id))
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let post = spec_with_pc(spec_set_f(tr.st, dst.id, w), tr.st.pc + 1);
    let u = write_ideal_reg(tr.iv, dst, tr.iv.regs.get(src.id));
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, tr.st);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, tr.st, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == Some(u));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev }
}

/// Step `AddU32 { dst_r, lhs_r, rhs_u32: Imm { val } }` (no 32-bit overflow).
pub(super) proof fn lemma_step_add_u32_imm(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    lhs: Reg32,
    val: u32,
    lv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU32 { dst_r: dst, lhs_r: lhs, rhs_u32: U32Operand::Imm { val } },
        }),
        dst.id < tr.st.r.len() && lhs.id < tr.st.r.len(),
        tr.st.r[lhs.id as int] == Some(lv),
        0 <= lv + val as int <= u32::MAX,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, lv + val as int), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    lemma_small_mod((lv + val as int) as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, lv + val as int), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `MinU32 { dst_r, lhs_r, rhs_r }`.
pub(super) proof fn lemma_step_min_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    lhs: Reg32,
    rhs: Reg32,
    lv: int,
    rv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MinU32 { dst_r: dst, lhs_r: lhs, rhs_r: rhs },
        }),
        dst.id < tr.st.r.len() && lhs.id < tr.st.r.len() && rhs.id < tr.st.r.len(),
        tr.st.r[lhs.id as int] == Some(lv),
        tr.st.r[rhs.id as int] == Some(rv),
    ensures
        ({
            let m = if lv <= rv {
                lv
            } else {
                rv
            };
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, m), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let m = if lv <= rv {
        lv
    } else {
        rv
    };
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, m), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `SubU32 { dst_r, lhs_r, rhs_u32: Reg { reg } }` (wrapping mod `2^32`).
pub(super) proof fn lemma_step_sub_u32_reg(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    lhs: Reg32,
    rhs: Reg32,
    lv: int,
    rv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SubU32 {
                dst_r: dst,
                lhs_r: lhs,
                rhs_u32: U32Operand::Reg { reg: rhs },
            },
        }),
        dst.id < tr.st.r.len() && lhs.id < tr.st.r.len() && rhs.id < tr.st.r.len(),
        tr.st.r[lhs.id as int] == Some(lv),
        tr.st.r[rhs.id as int] == Some(rv),
    ensures
        ({
            let w = spec_wrap32(lv - rv);
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, w), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    lemma_mod_bound(lv - rv, 4294967296);
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, spec_wrap32(lv - rv)), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `MadLoU32 { dst_r, a_r, b_u32, c_r }` for either `Imm` or `Reg` multiplier.
pub(super) proof fn lemma_step_mad_lo_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    a: Reg32,
    b: U32Operand,
    c: Reg32,
    av: int,
    bv: int,
    cv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MadLoU32 { dst_r: dst, a_r: a, b_u32: b, c_r: c },
        }),
        dst.id < tr.st.r.len() && a.id < tr.st.r.len() && c.id < tr.st.r.len(),
        tr.st.r[a.id as int] == Some(av),
        tr.st.r[c.id as int] == Some(cv),
        match b {
            U32Operand::Imm { val } => bv == val as int,
            U32Operand::Reg { reg } => reg.id < tr.st.r.len() && tr.st.r[reg.id as int] == Some(bv),
        },
        0 <= av * bv + cv <= u32::MAX,
    ensures
        ({
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, av * bv + cv), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    lemma_small_mod((av * bv + cv) as nat, 4294967296);
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, av * bv + cv), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `MulWideU32 { dst_rd, lhs_r, rhs_u32: Imm { val } }`.
pub(super) proof fn lemma_step_mul_wide(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg64,
    lhs: Reg32,
    val: u32,
    lv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: dst,
                lhs_r: lhs,
                rhs_u32: U32Operand::Imm { val },
            },
        }),
        dst.id < tr.st.rd.len() && lhs.id < tr.st.r.len(),
        tr.st.r[lhs.id as int] == Some(lv),
        0 <= lv * val as int <= u64::MAX,
    ensures
        ({
            let post = spec_with_pc(spec_set_rd(tr.st, dst.id, lv * val as int), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    lemma_small_mod((lv * val as int) as nat, 18446744073709551616);
    let post = spec_with_pc(spec_set_rd(tr.st, dst.id, lv * val as int), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `AddU64 { dst_rd, lhs_rd, rhs_rd }`.
pub(super) proof fn lemma_step_add_u64(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg64,
    lhs: Reg64,
    rhs: Reg64,
    lv: int,
    rv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 { dst_rd: dst, lhs_rd: lhs, rhs_rd: rhs },
        }),
        dst.id < tr.st.rd.len() && lhs.id < tr.st.rd.len() && rhs.id < tr.st.rd.len(),
        tr.st.rd[lhs.id as int] == Some(lv),
        tr.st.rd[rhs.id as int] == Some(rv),
        0 <= lv + rv <= u64::MAX,
    ensures
        ({
            let post = spec_with_pc(spec_set_rd(tr.st, dst.id, lv + rv), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    lemma_small_mod((lv + rv) as nat, 18446744073709551616);
    let post = spec_with_pc(spec_set_rd(tr.st, dst.id, lv + rv), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `SetpU32 { dst_p, op, lhs_r, rhs_u32 }` for any `CmpOp` and `Imm`/`Reg`.
pub(super) proof fn lemma_step_setp_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Pred,
    op: CmpOp,
    lhs: Reg32,
    rhs: U32Operand,
    lv: int,
    rv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 { dst_p: dst, op, lhs_r: lhs, rhs_u32: rhs },
        }),
        dst.id < tr.st.p.len() && lhs.id < tr.st.r.len(),
        tr.st.r[lhs.id as int] == Some(lv),
        match rhs {
            U32Operand::Imm { val } => rv == val as int,
            U32Operand::Reg { reg } => reg.id < tr.st.r.len() && tr.st.r[reg.id as int] == Some(rv),
        },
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
            let post = spec_with_pc(spec_set_p(tr.st, dst.id, bit), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let bit = match op {
        CmpOp::Eq => lv == rv,
        CmpOp::Ne => lv != rv,
        CmpOp::Lt => lv < rv,
        CmpOp::Le => lv <= rv,
        CmpOp::Gt => lv > rv,
        CmpOp::Ge => lv >= rv,
    };
    let post = spec_with_pc(spec_set_p(tr.st, dst.id, bit), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `Ret` to terminate the prefix cleanly and unpack final trace projections.
pub(super) proof fn lemma_step_ret(ec: OnlineExecCtx, tr: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] is Ret,
    ensures
        spec_trace_state_after(ec.lines, ec.ctx, ec.init, tr.k) == tr.st,
        ideal_after(ec.lines, ec.ctx, ec.init, tr.k) == Some(tr.iv),
        spec_collect_trace_events(ec.lines, ec.ctx, ec.init, tr.k) == tr.ev,
        spec_trace_ends(ec.lines, ec.ctx, ec.init, tr.k, StepOutcome::Terminated(tr.st)),
        spec_trace_events(ec.lines, ec.ctx, ec.init, tr.k, tr.ev),
{
    reveal(online_trace_at);
    lemma_terminate_prefix(ec.lines, ec.ctx, ec.init, tr.k, tr.st);
}

} // verus!
