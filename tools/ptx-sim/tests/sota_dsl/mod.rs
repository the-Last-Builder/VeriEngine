#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

pub mod acceptance;
pub mod mutations;

use verikernel_dsl::{KernelBuilder, Mbarrier, Reg32};

pub fn offset(kb: &mut KernelBuilder, base: Reg32, bytes: u32) -> Reg32 {
    if bytes == 0 {
        base
    } else {
        kb.add_u32_imm(base, bytes)
    }
}

// One producer fills each slot; both consumer groups must release it before reuse.
pub fn init_ring_mbarriers(kb: &mut KernelBuilder, full: Reg32, empty: Reg32, slots: u32) {
    for slot in 0..slots {
        let full = offset(kb, full, slot * 8);
        let empty = offset(kb, empty, slot * 8);
        Mbarrier::from_addr(full).init_cta_nofence(kb, 1);
        Mbarrier::from_addr(empty).init_cta_nofence(kb, 256);
    }
}

pub fn advance_ring_slot(kb: &mut KernelBuilder, slot: Reg32, parity: Reg32, slots: u32) {
    let next = kb.add_u32_imm(slot, 1);
    let wrap = kb.setp_eq_u32_imm(next, slots);
    let flipped = kb.const_u32(0);
    kb.xor_b32_imm_into(flipped, parity, 1);
    kb.selp_u32_into(parity, flipped, parity, wrap);
    kb.selp_u32_imm_into(slot, 0, next, wrap);
}
