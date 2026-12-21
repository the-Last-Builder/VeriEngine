//! Memory, scalar-arithmetic, select, parameter-load, and bitwise single-step
//! operational + ideal lemmas for tiled online rescaled-monoid kernels,
//! threaded through `OnlineExecCtx` and opaque `online_trace_at`.
use super::steps::*;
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
use verikernel_model::machine::*;
use verikernel_model::operational::{scalar::*, *};
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Step `LdGlobalBf16ToF32` on an untouched initialized BF16 input cell.
pub(super) proof fn lemma_step_ld_bf16(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    addr: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalBf16ToF32 { dst_f: dst, tmp_h, addr_rd },
        }),
        dst.id < tr.st.f.len() && tmp_h.id < tr.st.h.len() && addr_rd.id < tr.st.rd.len(),
        tr.st.rd[addr_rd.id as int] == Some(addr),
        0 <= addr && addr + 2 <= 18446744073709551616 && addr % 2 == 0,
        spec_bytes_initialized(tr.st.mem, addr, 2),
        !tr.iv.words.dom().contains(addr),
        Storage::Bf16.finite(element::load(Storage::Bf16, tr.st.mem, addr)),
    ensures
        ({
            let pre = tr.st;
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
            let u = write_ideal_reg(tr.iv, dst, None);
            let e = MemoryEvent {
                step_index: tr.k,
                pc: pre.pc,
                is_write: false,
                addr,
                width: 2,
                bytes: seq![pre.mem[addr] % 256, pre.mem[addr + 1] % 256],
            };
            &&& Storage::F32.finite(wide)
            &&& Storage::F32.decode(wide) == Storage::Bf16.decode(raw)
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) })
            &&& ec.trace_at(tr2)
            &&& ideal_reg(post, u, dst) == Some(Cut::point(Storage::Bf16.decode(raw)))
        }),
{
    hide(next_prefix);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    reveal(online_trace_at);
    let pre = tr.st;
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(pre.mem.dom().contains(addr) && pre.mem.dom().contains(addr + 1));
    let raw = element::load(Storage::Bf16, pre.mem, addr);
    lemma_first_uninit_byte_none_iff_initialized(pre.mem, addr, 2);
    lemma_widen_value(raw);
    let wide = crate::model_proofs::hardware::scalar::lemma_widen(ec.ctx.target_arch, raw);
    assert(wide == raw * 65536);
    assert(cvt_f32_bf16(ec.ctx.target_arch, raw).allows(wide));
    let inner = ThreadState {
        h: pre.h.update(tmp_h.id as int, Some(raw)),
        f: pre.f.update(dst.id as int, Some(wide)),
        ..pre
    };
    let post = spec_with_pc(inner, pre.pc + 1);
    let u = write_ideal_reg(tr.iv, dst, None);
    let e = MemoryEvent {
        step_index: tr.k,
        pc: pre.pc,
        is_write: false,
        addr,
        width: 2,
        bytes: seq![pre.mem[addr] % 256, pre.mem[addr + 1] % 256],
    };
    assert(bf16::spec_load(ec.ctx, pre, dst, tmp_h, addr_rd, tr.k) == Ok((inner, e)));
    assert(spec_step(ec.lines, ec.ctx, pre) == StepOutcome::Next(post)) by {
        reveal(spec_step);
    }
    assert(spec_step_mem_event(ec.lines, ec.ctx, pre, tr.k) == Some(e)) by {
        reveal(spec_step_mem_event);
    }
    assert(ideal_step(ec.lines, ec.ctx, pre, tr.iv) == Some(u)) by {
        reveal(ideal_step);
    }
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == Some(u));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) }
}

/// Step `SelpF32 { dst_f, a_f32: Reg { reg: a }, b_f: b, pred }`.
pub(super) proof fn lemma_step_selp_reg(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: RegF32,
    a: RegF32,
    b: RegF32,
    pred: Pred,
    pv: bool,
    aw: int,
    bw: int,
    ai: Cut,
    bi: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: dst,
                a_f32: F32Operand::Reg { reg: a },
                b_f: b,
                pred,
            },
        }),
        dst.id < tr.st.f.len() && a.id < tr.st.f.len() && b.id < tr.st.f.len() && pred.id
            < tr.st.p.len(),
        tr.st.p[pred.id as int] == Some(pv),
        tr.st.f[a.id as int] == Some(aw),
        tr.st.f[b.id as int] == Some(bw),
        ideal_reg(tr.st, tr.iv, a) == Some(ai),
        ideal_reg(tr.st, tr.iv, b) == Some(bi),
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
            let post = spec_with_pc(spec_set_f(tr.st, dst.id, w), tr.st.pc + 1);
            let u = ideal_step(ec.lines, ec.ctx, tr.st, tr.iv)->Some_0;
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev })
            &&& ec.trace_at(tr2)
            &&& u.words == tr.iv.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == tr.iv.regs.get(id))
            &&& ideal_reg(post, u, dst) == Some(xi)
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let pre = tr.st;
    let w = if pv {
        aw
    } else {
        bw
    };
    let post = spec_with_pc(spec_set_f(pre, dst.id, w), pre.pc + 1);
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    let u = ideal_step(ec.lines, ec.ctx, pre, tr.iv)->Some_0;
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == ideal_step(
        ec.lines,
        ec.ctx,
        pre,
        tr.iv,
    ));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev }
}

/// Step `SelpF32 { dst_f, a_f32: Bits { bits: 0 }, b_f: b, pred }`.
pub(super) proof fn lemma_step_selp_zero(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: RegF32,
    b: RegF32,
    pred: Pred,
    pv: bool,
    bw: int,
    bi: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: dst,
                a_f32: F32Operand::Bits { bits: 0 },
                b_f: b,
                pred,
            },
        }),
        dst.id < tr.st.f.len() && b.id < tr.st.f.len() && pred.id < tr.st.p.len(),
        tr.st.p[pred.id as int] == Some(pv),
        tr.st.f[b.id as int] == Some(bw),
        ideal_reg(tr.st, tr.iv, b) == Some(bi),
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
            let post = spec_with_pc(spec_set_f(tr.st, dst.id, w), tr.st.pc + 1);
            let u = ideal_step(ec.lines, ec.ctx, tr.st, tr.iv)->Some_0;
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev })
            &&& ec.trace_at(tr2)
            &&& u.words == tr.iv.words
            &&& (forall|id: u32| id != dst.id ==> #[trigger] u.regs.get(id) == tr.iv.regs.get(id))
            &&& ideal_reg(post, u, dst) == Some(xi)
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let pre = tr.st;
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
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    let u = ideal_step(ec.lines, ec.ctx, pre, tr.iv)->Some_0;
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == ideal_step(
        ec.lines,
        ec.ctx,
        pre,
        tr.iv,
    ));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev }
}

/// Step any scalar F32 arithmetic instruction whose `spec_scalar_result` is nonempty.
pub(super) proof fn lemma_step_scalar_arith(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    inst: KernelInst,
    dst: RegF32,
    res: ScalarResult,
    expected_ideal: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst { inst }),
        spec_scalar_result(inst, ec.ctx.target_arch, tr.st) == Ok(res),
        exists|w: int| res.allows(w),
        spec_scalar_dst(inst) == Some(dst),
        dst.id < tr.st.f.len(),
        ideal_transfer(inst, tr.st, tr.iv) == Some(
            write_ideal_reg(tr.iv, dst, Some(expected_ideal)),
        ),
    ensures
        ({
            let w = spec_scalar_word(inst, ec.ctx, tr.st)->Ok_0;
            let post = spec_with_pc(
                ThreadState {
                    scalar_ordinal: tr.st.scalar_ordinal + 1,
                    ..spec_set_f(tr.st, dst.id, w)
                },
                tr.st.pc + 1,
            );
            let u = write_ideal_reg(tr.iv, dst, Some(expected_ideal));
            &&& res.allows(w)
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev })
            &&& ec.trace_at(tr2)
            &&& ideal_reg(post, u, dst) == Some(expected_ideal)
        }),
{
    hide(next_prefix);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(ideal_step);
    hide(ideal_transfer);
    reveal(online_trace_at);
    let pre = tr.st;
    lemma_resolve_scalar(res, (ec.ctx.scalar_choices)(pre.scalar_ordinal));
    lemma_scalar_step(ec.lines, ec.ctx, pre, inst, dst, tr.k);
    assert(spec_is_next(ec.lines, ec.ctx, pre));
    let w = spec_scalar_word(inst, ec.ctx, pre)->Ok_0;
    let post = spec_with_pc(
        ThreadState { scalar_ordinal: pre.scalar_ordinal + 1, ..spec_set_f(pre, dst.id, w) },
        pre.pc + 1,
    );
    assert(post == spec_next_state(ec.lines, ec.ctx, pre));
    assert(Storage::F32.finite(w));
    lemma2_to64();
    assert(0 <= w < 4294967296);
    assert(spec_step(ec.lines, ec.ctx, pre) == StepOutcome::Next(post));
    let u = write_ideal_reg(tr.iv, dst, Some(expected_ideal));
    assert(ideal_step(ec.lines, ec.ctx, pre, tr.iv) == Some(u)) by {
        reveal(ideal_step);
    }
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == ideal_step(
        ec.lines,
        ec.ctx,
        pre,
        tr.iv,
    ));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev }
}

/// Step `StGlobalF32AsBf16 { addr_rd, src_f, tmp_h }` at aligned `addr`.
pub(super) proof fn lemma_step_st_bf16(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    addr_rd: Reg64,
    src_f: RegF32,
    tmp_h: Reg16,
    addr: int,
    src_w: int,
    ideal_val: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f: src_f },
        }),
        addr_rd.id < tr.st.rd.len() && src_f.id < tr.st.f.len() && tmp_h.id < tr.st.h.len(),
        tr.st.rd[addr_rd.id as int] == Some(addr),
        tr.st.f[src_f.id as int] == Some(src_w),
        ideal_reg(tr.st, tr.iv, src_f) == Some(ideal_val),
        0 <= addr && addr + 2 <= 18446744073709551616 && addr % 2 == 0,
        exists|b: int| cvt_rn_bf16_f32(ec.ctx.target_arch, src_w).allows(b),
    ensures
        ({
            let st_ok = bf16::spec_store(ec.ctx, tr.st, addr_rd, tmp_h, src_f, tr.k);
            let post = spec_with_pc(st_ok->Ok_0.0, tr.st.pc + 1);
            let e = st_ok->Ok_0.1;
            let b = element::load(Storage::Bf16, post.mem, addr);
            let u = IdealValues {
                words: replace_override(tr.iv.words, addr, Some(ideal_val)),
                ..tr.iv
            };
            &&& st_ok is Ok
            &&& cvt_rn_bf16_f32(ec.ctx.target_arch, src_w).allows(b)
            &&& 0 <= b < 65536
            &&& e.is_write && e.addr == addr && e.width == 2
            &&& e.bytes == seq![b % 256, b / 256]
            &&& post.pc == tr.st.pc + 1
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) })
            &&& ec.trace_at(tr2)
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let pre = tr.st;
    let res = cvt_rn_bf16_f32(ec.ctx.target_arch, src_w);
    lemma_resolve_scalar(res, (ec.ctx.scalar_choices)(pre.scalar_ordinal));
    let b = spec_resolve_scalar(res, (ec.ctx.scalar_choices)(pre.scalar_ordinal))->Ok_0;
    assert(res.allows(b));
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use crate::model_proofs::hardware::scalar::lemma_from_codes;

    let st_ok = bf16::spec_store(ec.ctx, pre, addr_rd, tmp_h, src_f, tr.k);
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
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    let u = IdealValues { words: replace_override(tr.iv.words, addr, Some(ideal_val)), ..tr.iv };
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == Some(u));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) }
}

proof fn lemma_store_u32_load(mem: Map<int, int>, addr: int, src_w: int)
    requires
        0 <= src_w < 4294967296,
    ensures
        element::load(Storage::F32, spec_store_u32_le(mem, addr, src_w), addr) == src_w,
{
    let post_mem = spec_store_u32_le(mem, addr, src_w);
    let b0 = src_w % 256;
    let q1 = src_w / 256;
    let b1 = q1 % 256;
    let q2 = q1 / 256;
    let b2 = q2 % 256;
    let q3 = q2 / 256;
    lemma_fundamental_div_mod(src_w, 256);
    lemma_mod_bound(src_w, 256);
    lemma_fundamental_div_mod(q1, 256);
    lemma_mod_bound(q1, 256);
    lemma_fundamental_div_mod(q2, 256);
    lemma_mod_bound(q2, 256);
    lemma_div_denominator(src_w, 256, 256);
    assert(256 * 256 == 65536);
    lemma_div_denominator(src_w, 65536, 256);
    assert(65536 * 256 == 16777216);
    assert(0 <= q3 < 256) by (nonlinear_arith)
        requires
            0 <= src_w < 4294967296,
            src_w == 256 * (256 * (256 * q3 + b2) + b1) + b0,
            0 <= b0 < 256 && 0 <= b1 < 256 && 0 <= b2 < 256,
    ;
    lemma_small_mod(q3 as nat, 256);
    assert(post_mem[addr] == b0 && post_mem[addr + 1] == b1 && post_mem[addr + 2] == b2
        && post_mem[addr + 3] == q3);
}

/// Step `StGlobalF32 { addr_rd, val_f }` at 4-byte aligned `addr`.
pub(super) proof fn lemma_step_st_f32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    addr_rd: Reg64,
    src_f: RegF32,
    addr: int,
    src_w: int,
    ideal_val: Cut,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd, val_f: src_f },
        }),
        addr_rd.id < tr.st.rd.len() && src_f.id < tr.st.f.len(),
        tr.st.rd[addr_rd.id as int] == Some(addr),
        tr.st.f[src_f.id as int] == Some(src_w),
        tr.iv.regs.get(src_f.id) == Some(ideal_val),
        0 <= addr && addr + 4 <= 18446744073709551616 && addr % 4 == 0,
    ensures
        ({
            let post_mem = spec_store_u32_le(tr.st.mem, addr, src_w);
            let post = spec_with_pc(ThreadState { mem: post_mem, ..tr.st }, tr.st.pc + 1);
            let e = MemoryEvent {
                step_index: tr.k,
                pc: tr.st.pc,
                is_write: true,
                addr,
                width: 4,
                bytes: spec_u32_le_bytes(src_w),
            };
            let u = IdealValues {
                words: replace_override(tr.iv.words, addr, Some(ideal_val)),
                ..tr.iv
            };
            &&& element::load(Storage::F32, post.mem, addr) == src_w
            &&& e.is_write && e.addr == addr && e.width == 4
            &&& tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) })
            &&& ec.trace_at(tr2)
        }),
{
    hide(next_prefix);
    reveal(online_trace_at);
    let pre = tr.st;
    let post_mem = spec_store_u32_le(pre.mem, addr, src_w);
    let post = spec_with_pc(ThreadState { mem: post_mem, ..pre }, pre.pc + 1);
    let e = MemoryEvent {
        step_index: tr.k,
        pc: pre.pc,
        is_write: true,
        addr,
        width: 4,
        bytes: spec_u32_le_bytes(src_w),
    };
    let u = IdealValues { words: replace_override(tr.iv.words, addr, Some(ideal_val)), ..tr.iv };
    lemma_store_u32_load(pre.mem, addr, src_w);
    assert(spec_step(ec.lines, ec.ctx, pre) == StepOutcome::Next(post)) by {
        reveal(spec_step);
    }
    assert(spec_step_mem_event(ec.lines, ec.ctx, pre, tr.k) == Some(e)) by {
        reveal(spec_step_mem_event);
    }
    assert(spec_state_well_formed(post)) by {
        assert(spec_mem_well_formed(post_mem));
    }
    lemma_prefix_state(ec.lines, ec.ctx, ec.init, tr.k, pre);
    lemma_extend_prefix(ec.lines, ec.ctx, ec.init, tr.k, pre, post);
    assert(ideal_after(ec.lines, ec.ctx, ec.init, tr.k + 1) == Some(u));
    OnlineTraceAt { k: tr.k + 1, st: post, iv: u, ev: tr.ev.push(e) }
}

/// Step `LoadParamU64 { dst_rd, param_id }`.
pub(super) proof fn lemma_step_ld_param_u64(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg64,
    param_id: u32,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamU64 { dst_rd: dst, param_id },
        }),
        dst.id < tr.st.rd.len(),
        ec.ctx.params_u64.dom().contains(param_id),
    ensures
        ({
            let val = ec.ctx.params_u64[param_id] as int;
            let post = spec_with_pc(spec_set_rd(tr.st, dst.id, val), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let val = ec.ctx.params_u64[param_id] as int;
    let post = spec_with_pc(spec_set_rd(tr.st, dst.id, val), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `LoadParamU32 { dst_r, param_id }`.
pub(super) proof fn lemma_step_ld_param_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    param_id: u32,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamU32 { dst_r: dst, param_id },
        }),
        dst.id < tr.st.r.len(),
        ec.ctx.params_u32.dom().contains(param_id),
    ensures
        ({
            let val = ec.ctx.params_u32[param_id] as int;
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let val = ec.ctx.params_u32[param_id] as int;
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `ReadSpecial { dst_r, reg }`.
pub(super) proof fn lemma_step_read_special(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    reg: SpecialReg,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::ReadSpecial { dst_r: dst, reg },
        }),
        dst.id < tr.st.r.len(),
    ensures
        ({
            let val = spec_read_special(ec.ctx.coords, reg) as int;
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let val = spec_read_special(ec.ctx.coords, reg) as int;
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, val), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Prove `spec_and_low(x, pow2(b) - 1, bits) == x % pow2(b)` for `0 <= x`, `b <= bits`.
proof fn lemma_and_low_pow2_mask(x: int, b: nat, bits: nat)
    requires
        0 <= x,
        b <= bits,
    ensures
        spec_and_low(x, (pow2(b) - 1) as int, bits) == x % (pow2(b) as int),
    decreases bits,
{
    if bits == 0 {
        assert(pow2(0) == 1) by {
            lemma2_to64();
        }
        lemma_mod_bound(x, 1);
    } else if b == 0 {
        assert(pow2(0) == 1) by {
            lemma2_to64();
        }
        lemma_and_low_pow2_mask(x / 2, 0, (bits - 1) as nat);
        lemma_mod_bound(x, 1);
    } else {
        lemma_pow2_unfold(b);
        lemma_pow2_pos((b - 1) as nat);
        let p = pow2((b - 1) as nat) as int;
        assert(pow2(b) as int == 2 * p);
        assert((2 * p - 1) % 2 == 1 && (2 * p - 1) / 2 == p - 1) by (nonlinear_arith)
            requires
                p >= 1,
        ;
        lemma_and_low_pow2_mask(x / 2, (b - 1) as nat, (bits - 1) as nat);
        lemma_fundamental_div_mod(x, 2);
        lemma_mod_bound(x, 2);
        lemma_fundamental_div_mod(x / 2, p);
        lemma_mod_bound(x / 2, p);
        assert(x == ((x / 2) / p) * (2 * p) + (x % 2 + 2 * ((x / 2) % p))) by (nonlinear_arith)
            requires
                x == 2 * (x / 2) + x % 2,
                x / 2 == p * ((x / 2) / p) + (x / 2) % p,
        ;
        lemma_fundamental_div_mod_converse(x, 2 * p, (x / 2) / p, x % 2 + 2 * ((x / 2) % p));
    }
}

/// Prove `spec_shr_iter(x, s) == x / pow2(s)` for `x >= 0`.
proof fn lemma_shr_iter_div(x: int, s: nat)
    requires
        0 <= x,
    ensures
        spec_shr_iter(x, s) == x / (pow2(s) as int),
    decreases s,
{
    if s == 0 {
        assert(pow2(0) == 1) by {
            lemma2_to64();
        }
    } else {
        lemma_pow2_unfold(s);
        lemma_pow2_pos((s - 1) as nat);
        let p = pow2((s - 1) as nat) as int;
        assert(pow2(s) as int == 2 * p);
        lemma_shr_iter_div(x / 2, (s - 1) as nat);
        lemma_div_denominator(x, 2, p);
        assert(2 * p == p * 2) by (nonlinear_arith);
    }
}

/// Step `AndB32 { dst_r, src_r, mask }` where `mask == pow2(bits) - 1` (`0 <= bits <= 16`).
pub(super) proof fn lemma_step_and_pow2_mask(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    src: Reg32,
    bits: nat,
    mask: u32,
    sv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        bits <= 16 && mask as int == pow2(bits) as int - 1,
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::AndB32 { dst_r: dst, src_r: src, mask },
        }),
        dst.id < tr.st.r.len() && src.id < tr.st.r.len(),
        tr.st.r[src.id as int] == Some(sv),
    ensures
        ({
            let res = sv % (pow2(bits) as int);
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, res), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let res = sv % (pow2(bits) as int);
    assert(spec_and_b32(sv, mask) == res && 0 <= res < 4294967296) by {
        lemma_and_low_pow2_mask(sv, bits, 32);
        lemma_pow2_pos(bits);
        lemma_mod_bound(sv, pow2(bits) as int);
        lemma2_to64();
        lemma_pow2_strictly_increases(bits, 32);
    }
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, res), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

/// Step `ShrU32 { dst_r, src_r, shift }` (`shift <= 16`).
pub(super) proof fn lemma_step_shr_u32(
    ec: OnlineExecCtx,
    tr: OnlineTraceAt,
    dst: Reg32,
    src: Reg32,
    shift: u32,
    sv: int,
) -> (tr2: OnlineTraceAt)
    requires
        ec.trace_at(tr),
        tr.st.pc < ec.lines.len(),
        shift <= 16,
        ec.lines[tr.st.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::ShrU32 { dst_r: dst, src_r: src, shift },
        }),
        dst.id < tr.st.r.len() && src.id < tr.st.r.len(),
        tr.st.r[src.id as int] == Some(sv),
    ensures
        ({
            let res = sv / (pow2(shift as nat) as int);
            let post = spec_with_pc(spec_set_r(tr.st, dst.id, res), tr.st.pc + 1);
            tr2 == (OnlineTraceAt { k: tr.k + 1, st: post, iv: tr.iv, ev: tr.ev }) && ec.trace_at(
                tr2,
            )
        }),
{
    lemma_trace_at_wf(ec, tr);
    let res = sv / (pow2(shift as nat) as int);
    assert(spec_shr_u32(sv, shift) == res && 0 <= res < 4294967296) by {
        lemma_shr_iter_div(sv, shift as nat);
        lemma_pow2_pos(shift as nat);
        assert(0 <= res < 4294967296) by (nonlinear_arith)
            requires
                0 <= sv < 4294967296,
                pow2(shift as nat) >= 1,
                res == sv / (pow2(shift as nat) as int),
        ;
    }
    let post = spec_with_pc(spec_set_r(tr.st, dst.id, res), tr.st.pc + 1);
    lemma_silent_step(ec, tr, post)
}

} // verus!
