//! Indexed F32 accesses on the scalar machine. The address arithmetic alone establishes
//! neither a buffer binding nor permission to access the resulting bytes.
//!
//! `lemma_indexed_f32_access` starts at an already reached sequence: widen
//! or multiply the index, add the base, then load or store. It proves the
//! actual `spec_step` outcomes and `spec_step_mem_event` at those PCs. To
//! identify the result with `effects::f32_address`, separately connect the
//! base to a bound pointer, the stride to four bytes and the index to an
//! in-bounds coordinate. `lemma_bounded_f32_address` then removes the wrap.
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

verus! {

/// Exact postcondition at the access PC, including the machine's fault precedence.
/// A store requires a source but no old bytes. A load requires all four old bytes.
/// The caller has resolved the address and must supply a declared F32
/// register (`false` outside that domain is not a modeled fault). Check
/// the full span at the resolved address before alignment, then check the
/// data. A failed access leaves the pre-access state intact and emits nothing.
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
        // Report the first missing byte, not necessarily the word base.
        // Only a complete load can replace the destination and produce an
        // event with the four pre-step bytes in increasing address order.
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

} // verus!
