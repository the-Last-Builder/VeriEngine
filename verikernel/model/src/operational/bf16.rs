//! Operand-level semantics for the two global BF16 instruction pairs. As in
//! `spec_exec_inst`, the caller advances PC on success and retains the input
//! state on fault. Only `Ok` carries a committed access, including a same-value
//! store. The fetched step projects state and events from this result.
use super::scalar::*;
use super::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use verimath_model::number::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;

verus! {

// The scratch register is a destination, not an input. Check its bounds
// before reading the address, then check range before alignment.
pub open spec fn spec_address(s: ThreadState, tmp_h: Reg16, addr_rd: Reg64) -> Result<
    int,
    StepFault,
> {
    if tmp_h.id >= s.h.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::H16, id: tmp_h.id })
    } else {
        match spec_current_rd(s, addr_rd) {
            Err(f) => Err(f),
            Ok(addr) => if addr < 0 || addr + 2 > 18446744073709551616 {
                Err(StepFault::AddressOutOfRange { addr, width_bytes: 2 })
            } else if addr % 2 != 0 {
                Err(StepFault::MisalignedAccess { addr, align_bytes: 2 })
            } else {
                Ok(addr)
            },
        }
    }
}

/// `LdGlobalBf16ToF32`: the exact conversion has a singleton result or is
/// unsupported. No stream entry is consumed, even for a subnormal or -0.
pub open spec fn spec_load(
    ctx: ThreadContext,
    s: ThreadState,
    dst_f: RegF32,
    tmp_h: Reg16,
    addr_rd: Reg64,
    step_index: nat,
) -> Result<(ThreadState, MemoryEvent), StepFault> {
    if dst_f.id >= s.f.len() {
        Err(StepFault::OperandOutOfRange { bank: RegisterBank::F32, id: dst_f.id })
    } else {
        match spec_address(s, tmp_h, addr_rd) {
            Err(f) => Err(f),
            Ok(addr) => match spec_first_uninit_byte(s.mem, addr, 2) {
                Some(bad) => Err(StepFault::UninitializedRead { addr: bad }),
                None => {
                    let lo = s.mem[addr] % 256;
                    let hi = s.mem[addr + 1] % 256;
                    let h = spec_load_u16_le(s.mem, addr);
                    let y = h * 65536;
                    if cvt_f32_bf16(ctx.target_arch, h).allows(y) {
                        let t = ThreadState {
                            h: s.h.update(tmp_h.id as int, Some(h)),
                            f: s.f.update(dst_f.id as int, Some(y)),
                            ..s
                        };
                        Ok(
                            (
                                t,
                                MemoryEvent {
                                    step_index,
                                    pc: s.pc,
                                    is_write: false,
                                    addr,
                                    width: 2,
                                    bytes: seq![lo, hi],
                                },
                            ),
                        )
                    } else {
                        Err(StepFault::UnsupportedScalar)
                    }
                },
            },
        }
    }
}

/// `StGlobalF32AsBf16`: both the scratch write and the access use the same
/// resolved word. Only the conversion reads the request at the old ordinal.
pub open spec fn spec_store(
    ctx: ThreadContext,
    s: ThreadState,
    addr_rd: Reg64,
    tmp_h: Reg16,
    val_f: RegF32,
    step_index: nat,
) -> Result<(ThreadState, MemoryEvent), StepFault> {
    match spec_address(s, tmp_h, addr_rd) {
        Err(f) => Err(f),
        Ok(addr) => match spec_current_f(s, val_f) {
            Err(f) => Err(f),
            Ok(x) => match spec_resolve_scalar(
                cvt_rn_bf16_f32(ctx.target_arch, x),
                (ctx.scalar_choices)(s.scalar_ordinal),
            ) {
                Err(f) => Err(f),
                Ok(h) => {
                    let lo = h % 256;
                    let hi = h / 256;
                    let t = ThreadState {
                        scalar_ordinal: s.scalar_ordinal + 1,
                        h: s.h.update(tmp_h.id as int, Some(h)),
                        mem: s.mem.insert(addr, lo).insert(addr + 1, hi),
                        ..s
                    };
                    Ok(
                        (
                            t,
                            MemoryEvent {
                                step_index,
                                pc: s.pc,
                                is_write: true,
                                addr,
                                width: 2,
                                bytes: seq![lo, hi],
                            },
                        ),
                    )
                },
            },
        },
    }
}

} // verus!
