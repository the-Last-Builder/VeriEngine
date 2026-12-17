//! Indexed F32 accesses on the scalar machine. The address arithmetic alone establishes
//! neither a buffer binding nor permission to access the resulting bytes.
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

mod controls;

verus! {

/// The offset fits even when the subsequent addition wraps.
proof fn lemma_wide_offset(index: int, stride: u32)
    requires
        0 <= index < 4294967296,
    ensures
        0 <= index * stride < 18446744073709551616,
        spec_wrap64(index * stride) == index * stride,
{
    let k = stride as int;
    assert(0 <= index * k < 18446744073709551616) by (nonlinear_arith)
        requires
            0 <= index < 4294967296,
            0 <= k < 4294967296,
    ;
}

/// A separate extent bound suffices for non-wrapping, aligned four-byte addressing.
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

/// Exact postcondition at the access PC, including the machine's fault precedence.
/// A store requires a source but no old bytes. A load requires all four old bytes.
pub open spec fn f32_access_effects(
    s: ThreadState,
    addr: int,
    word: RegF32,
    is_write: bool,
    step_index: nat,
    outcome: StepOutcome,
    event: Option<MemoryEvent>,
) -> bool {
    if word.id >= s.f.len() {
        false
    } else if addr < 0 || addr + 4 > 18446744073709551616 {
        &&& outcome == StepOutcome::Faulted(
            s,
            StepFault::AddressOutOfRange { addr, width_bytes: 4 },
        )
        &&& event == None
    } else if addr % 4 != 0 {
        &&& outcome == StepOutcome::Faulted(s, StepFault::MisalignedAccess { addr, align_bytes: 4 })
        &&& event == None
    } else if is_write {
        match s.f[word.id as int] {
            None => {
                &&& outcome == StepOutcome::Faulted(
                    s,
                    StepFault::UninitializedRegister { bank: RegisterBank::F32, id: word.id },
                )
                &&& event == None
            },
            Some(bits) => {
                &&& outcome == StepOutcome::Next(
                    ThreadState { pc: s.pc + 1, mem: spec_store_u32_le(s.mem, addr, bits), ..s },
                )
                &&& event == Some(
                    MemoryEvent {
                        step_index,
                        pc: s.pc,
                        is_write,
                        addr,
                        width: 4,
                        bytes: spec_u32_le_bytes(bits),
                    },
                )
            },
        }
    } else {
        match spec_first_uninit_byte(s.mem, addr, 4) {
            Some(bad) => {
                &&& outcome == StepOutcome::Faulted(s, StepFault::UninitializedRead { addr: bad })
                &&& event == None
            },
            None => {
                &&& outcome == StepOutcome::Next(
                    spec_with_pc(spec_set_f(s, word.id, spec_load_u32_le(s.mem, addr)), s.pc + 1),
                )
                &&& event == Some(
                    MemoryEvent {
                        step_index,
                        pc: s.pc,
                        is_write,
                        addr,
                        width: 4,
                        bytes: spec_mem_bytes_le(s.mem, addr),
                    },
                )
            },
        }
    }
}

proof fn lemma_f32_step(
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
