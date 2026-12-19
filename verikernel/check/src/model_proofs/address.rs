//! Verified proof lemmas for `verikernel_model::address`.
use crate::model_proofs::operational::core::*;
use verikernel_model::address::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

/// The offset fits even when the subsequent addition wraps.
pub(crate) proof fn lemma_wide_offset(index: int, stride: u32)
    requires
        0 <= index < 4294967296,
    ensures
        0 <= index * stride < 18446744073709551616,
        spec_wrap64(index * stride) == index * stride,
{
    // Two unsigned 32-bit factors have product at most (2^32 - 1)^2.
    // Isolate this nonlinear fact from the later modular addition, which
    // has a full 64-bit base and no comparable headroom guarantee.
    let k = stride as int;
    assert(0 <= index * k < 18446744073709551616) by (nonlinear_arith)
        requires
            0 <= index < 4294967296,
            0 <= k < 4294967296,
    ;
}

/// A separate extent bound suffices for non-wrapping, aligned four-byte addressing.
/// `count` is in elements. Its exclusive byte end may be 2^64 because
/// `index < count` leaves room for the entire last word, not just its start.
pub proof fn lemma_bounded_f32_address(base: int, index: int, count: int)
    requires
        0 <= base,
        base % 4 == 0,
        0 <= index < count,
        base + 4 * count <= 18446744073709551616,
    ensures
        spec_wrap64(base + index * 4) == base + index * 4,
        (base + index * 4) % 4 == 0,
        base <= base + index * 4,
        base + index * 4 + 4 <= base + count * 4,
{
}

pub(crate) proof fn lemma_f32_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    dst: Reg64,
    addr: int,
    word: RegF32,
    is_write: bool,
)
    requires
        spec_current_rd(s, dst) == Ok(addr),
        word.id < s.f.len(),
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: if is_write {
                KernelInst::StGlobalF32 { addr_rd: dst, val_f: word }
            } else {
                KernelInst::LdGlobalF32 { dst_f: word, addr_rd: dst }
            },
        }),
    ensures
        f32_access_effects(
            s,
            addr,
            word,
            is_write,
            n,
            spec_step(lines, ctx, s),
            spec_step_mem_event(lines, ctx, s, n),
        ),
        spec_is_next(lines, ctx, s) == (0 <= addr && addr + 4 <= 18446744073709551616 && addr % 4
            == 0 && if is_write {
            spec_current_f(s, word) is Ok
        } else {
            spec_bytes_initialized(s.mem, addr, 4)
        }),
{
    hide(spec_store_u32_le);
    hide(spec_load_u32_le);
    hide(spec_u32_le_bytes);
    hide(spec_mem_bytes_le);
    hide(spec_first_uninit_byte);
    hide(spec_bytes_initialized);
    // Connect the diagnostic search (which can name a missing byte) to
    // the all-four-bytes condition in the success equivalence. Neither
    // condition tests whether the operator contract permits this access.
    lemma_first_uninit_byte_none_iff_initialized(s.mem, addr, 4);
    if is_write {
        assert(spec_step(lines, ctx, s) == match spec_store_global_f32(s, dst, word) {
            Err(f) => StepOutcome::Faulted(s, f),
            Ok(t) => StepOutcome::Next(spec_with_pc(t, s.pc + 1)),
        });
    } else {
        assert(spec_step(lines, ctx, s) == match spec_load_global_f32(s, dst) {
            Err(f) => StepOutcome::Faulted(s, f),
            Ok(bits) => StepOutcome::Next(spec_with_pc(spec_set_f(s, word.id, bits), s.pc + 1)),
        });
    }
}

/// Execute the three fetched instructions from any PC. `n` is the starting dynamic
/// step index, not the PC or the count of numerical choices consumed.
/// The stride counts bytes per index unit: 1 calls for a plain widening
/// conversion, not a one-F32 step. Even stride 0 matches the multiply form.
/// Distinct 64-bit registers keep the base, offset and sum available together.
/// Only the first two steps are guaranteed to advance. The third may fault.
pub proof fn lemma_indexed_f32_access(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    n: nat,
    base: Reg64,
    index: Reg32,
    tmp: Reg64,
    dst: Reg64,
    stride: u32,
    word: RegF32,
    is_write: bool,
    b: int,
    i: int,
)
    requires
        spec_state_well_formed(s),
        spec_current_rd(s, base) == Ok(b),
        spec_current_r(s, index) == Ok(i),
        tmp.id < s.rd.len(),
        dst.id < s.rd.len(),
        word.id < s.f.len(),
        tmp != base,
        dst != base,
        tmp != dst,
        s.pc + 2 < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: if stride == 1 {
                KernelInst::CvtU64U32 { dst_rd: tmp, src_r: index }
            } else {
                KernelInst::MulWideU32 {
                    dst_rd: tmp,
                    lhs_r: index,
                    rhs_u32: U32Operand::Imm { val: stride },
                }
            },
        }),
        lines[s.pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::AddU64 { dst_rd: dst, lhs_rd: base, rhs_rd: tmp },
        }),
        lines[s.pc as int + 2] == (FlatPtxLine::Inst {
            inst: if is_write {
                KernelInst::StGlobalF32 { addr_rd: dst, val_f: word }
            } else {
                KernelInst::LdGlobalF32 { dst_f: word, addr_rd: dst }
            },
        }),
    ensures
        0 <= b < 18446744073709551616,
        0 <= i < 4294967296,
        0 <= i * stride < 18446744073709551616,
        ({
            let addr = spec_wrap64(b + i * stride);
            let t = spec_trace_state_after(lines, ctx, s, 1);
            let u = spec_trace_state_after(lines, ctx, s, 2);
            let event = spec_step_mem_event(lines, ctx, u, n + 2);
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(t)
            &&& t == spec_with_pc(spec_set_rd(s, tmp.id, i * stride), s.pc + 1)
            &&& spec_step_mem_event(lines, ctx, s, n) == None
            &&& spec_step(lines, ctx, t) == StepOutcome::Next(u)
            &&& u == spec_with_pc(spec_set_rd(t, dst.id, addr), s.pc + 2)
            &&& spec_current_rd(u, base) == Ok(b)
            &&& spec_current_rd(u, tmp) == Ok(i * stride)
            &&& spec_current_rd(u, dst) == Ok(addr)
            &&& spec_step_mem_event(lines, ctx, t, n + 1) == None
            &&& spec_state_well_formed(t) && spec_state_well_formed(u)
            &&& f32_access_effects(u, addr, word, is_write, n + 2, spec_step(lines, ctx, u), event)
            &&& spec_state_well_formed(spec_next_state(lines, ctx, u))
            &&& spec_is_next(lines, ctx, u) == (addr + 4 <= 18446744073709551616 && addr % 4 == 0
                && if is_write {
                spec_current_f(s, word) is Ok
            } else {
                spec_bytes_initialized(s.mem, addr, 4)
            })
            &&& spec_collect_trace_events_from(lines, ctx, s, n, 3) =~= match event {
                None => Seq::empty(),
                Some(e) => seq![e],
            }
        }),
{
    hide(f32_access_effects);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_load_global_f32);
    hide(spec_store_global_f32);
    assert(s.r[index.id as int] == Some(i));
    assert(s.rd[base.id as int] == Some(b));
    lemma_wide_offset(i, stride);
    // Record the two intermediate register files explicitly. A fault at
    // the third instruction will retain both writes in u, not roll back to s.
    let addr = spec_wrap64(b + i * stride);
    let t = spec_with_pc(spec_set_rd(s, tmp.id, i * stride), s.pc + 1);
    let u = spec_with_pc(spec_set_rd(t, dst.id, addr), s.pc + 2);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(t)) by {
        reveal(spec_step);
        if stride == 1 {
            assert(i * stride == i) by (nonlinear_arith)
                requires
                    stride == 1,
            ;
        } else {
            assert(spec_eval_mul_wide_u32(s, index, U32Operand::Imm { val: stride }) == Ok(
                i * stride,
            ));
        }
    }
    lemma_step_result_well_formed(lines, ctx, s);
    assert(spec_current_rd(t, base) == Ok(b));
    assert(spec_current_rd(t, tmp) == Ok(i * stride));
    assert(spec_step(lines, ctx, t) == StepOutcome::Next(u)) by {
        reveal(spec_step);
    }
    lemma_step_result_well_formed(lines, ctx, t);
    assert(spec_current_rd(u, dst) == Ok(addr));
    // Unfold just this fixed-length prefix. The address calculations
    // consume two steps but no event slots; the first possible event is
    // stamped n + 2. No endpoint beyond the triple is required.
    reveal_with_fuel(spec_trace_state_after, 3);
    reveal_with_fuel(spec_collect_trace_events_from, 4);
    lemma_f32_step(lines, ctx, u, n + 2, dst, addr, word, is_write);
    lemma_step_result_well_formed(lines, ctx, u);
    assert(spec_step_mem_event(lines, ctx, s, n) == None) by {
        reveal(spec_step_mem_event);
    }
    assert(spec_step_mem_event(lines, ctx, t, n + 1) == None) by {
        reveal(spec_step_mem_event);
    }
    assert(spec_step_mem_event(lines, ctx, u, n + 2) is Some ==> spec_is_next(lines, ctx, u)) by {
        reveal(spec_step_mem_event);
    }
}

} // verus!
