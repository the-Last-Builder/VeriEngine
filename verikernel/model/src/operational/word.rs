//! Integer global words: `ld.global.u32`, `st.global.u32`, `ld.global.u64` and
//! the system-scope acquire load and release store of a 32-bit word. As in
//! `spec_exec_inst`, the caller advances PC on success and keeps the input
//! state on fault; only `Ok` carries a committed access. A single thread sees
//! each ordered access as one plain transfer, with no polling or retry.
//! `coherence::sys` states what the orderings of `spec_sys_order` guarantee.
use super::*;

verus! {

/// Address register, direction and byte width of a fetched integer word access.
pub open spec fn spec_access(inst: KernelInst) -> Option<(Reg64, bool, nat)> {
    match inst {
        KernelInst::LdGlobalU32 { addr_rd, .. }
        | KernelInst::LdAcquireSysGlobalU32 { addr_rd, .. } => Some((addr_rd, false, 4)),
        KernelInst::StGlobalU32 { addr_rd, .. }
        | KernelInst::StReleaseSysGlobalU32 { addr_rd, .. } => Some((addr_rd, true, 4)),
        KernelInst::LdGlobalU64 { addr_rd, .. } => Some((addr_rd, false, 8)),
        _ => None,
    }
}

/// `Some(true)` for a release store, `Some(false)` for an acquire load.
pub open spec fn spec_sys_order(inst: KernelInst) -> Option<bool> {
    match inst {
        KernelInst::StReleaseSysGlobalU32 { .. } => Some(true),
        KernelInst::LdAcquireSysGlobalU32 { .. } => Some(false),
        _ => None,
    }
}

/// Range before alignment, as for F32: the transfer cannot straddle 2^64.
pub open spec fn spec_address(s: ThreadState, addr_rd: Reg64, width: nat) -> Result<
    int,
    StepFault,
> {
    match spec_current_rd(s, addr_rd) {
        Err(f) => Err(f),
        Ok(addr) => if addr < 0 || addr + width > 18446744073709551616 {
            Err(StepFault::AddressOutOfRange { addr, width_bytes: width as int })
        } else if addr % (width as int) != 0 {
            Err(StepFault::MisalignedAccess { addr, align_bytes: width as int })
        } else {
            Ok(addr)
        },
    }
}

pub open spec fn spec_load_u64_le(mem: Map<int, int>, addr: int) -> int {
    spec_load_u32_le(mem, addr) + 4294967296 * spec_load_u32_le(mem, addr + 4)
}

/// Bytes of a 4- or 8-byte load in address order.
pub open spec fn spec_load_bytes(mem: Map<int, int>, addr: int, width: nat) -> Seq<int> {
    if width == 8 {
        spec_mem_bytes_le(mem, addr) + spec_mem_bytes_le(mem, addr + 4)
    } else {
        spec_mem_bytes_le(mem, addr)
    }
}

/// Value and access of a load; every byte must be present.
pub open spec fn spec_read(s: ThreadState, addr_rd: Reg64, width: nat, step_index: nat) -> Result<
    (int, MemoryEvent),
    StepFault,
> {
    match spec_address(s, addr_rd, width) {
        Err(f) => Err(f),
        Ok(addr) => match spec_first_uninit_byte(s.mem, addr, width) {
            Some(bad) => Err(StepFault::UninitializedRead { addr: bad }),
            None => {
                let bytes = spec_load_bytes(s.mem, addr, width);
                let e = MemoryEvent { step_index, pc: s.pc, is_write: false, addr, width, bytes };
                if width == 8 {
                    Ok((spec_load_u64_le(s.mem, addr), e))
                } else {
                    Ok((spec_load_u32_le(s.mem, addr), e))
                }
            },
        },
    }
}

/// Successor state and access. A load checks its destination before the
/// address; a store checks the address before the value and initializes
/// every byte it transfers. Other instructions are unsupported here.
pub open spec fn spec_exec(s: ThreadState, inst: KernelInst, step_index: nat) -> Result<
    (ThreadState, MemoryEvent),
    StepFault,
> {
    match inst {
        KernelInst::StGlobalU32 { addr_rd, val_r }
        | KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => match (
            spec_address(s, addr_rd, 4),
            spec_current_r(s, val_r),
        ) {
            (Err(f), _) | (_, Err(f)) => Err(f),
            (Ok(addr), Ok(word)) => {
                let bytes = spec_u32_le_bytes(word);
                let e = MemoryEvent { step_index, pc: s.pc, is_write: true, addr, width: 4, bytes };
                Ok((ThreadState { mem: spec_store_u32_le(s.mem, addr, word), ..s }, e))
            },
        },
        KernelInst::LdGlobalU32 { dst_r, addr_rd }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => match spec_read(
            s,
            addr_rd,
            4,
            step_index,
        ) {
            _ if (dst_r.id as nat) >= s.r.len() => Err(
                StepFault::OperandOutOfRange { bank: RegisterBank::R32, id: dst_r.id },
            ),
            Err(f) => Err(f),
            Ok((value, e)) => Ok((spec_set_r(s, dst_r.id, value), e)),
        },
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => match spec_read(s, addr_rd, 8, step_index) {
            _ if (dst_rd.id as nat) >= s.rd.len() => Err(
                StepFault::OperandOutOfRange { bank: RegisterBank::R64, id: dst_rd.id },
            ),
            Err(f) => Err(f),
            Ok((value, e)) => Ok((spec_set_rd(s, dst_rd.id, value), e)),
        },
        _ => Err(StepFault::UnsupportedInstruction),
    }
}

} // verus!
