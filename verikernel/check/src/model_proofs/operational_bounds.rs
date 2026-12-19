//! Operational arithmetic, bitwise, and operand bound lemmas.
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::launch::TargetArch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

// ============================================================================
// 10. Arithmetic Bound Lemmas
// ============================================================================
// These lemmas justify the representation invariant, not absence of overflow.
// For wrapped results the outer modulus alone gives the bound. For a value
// selected unchanged (e.g. MinU32) the proof needs bounds on the inputs.
pub(crate) proof fn lemma_wrap32_bounded(x: int)
    ensures
        0 <= spec_wrap32(x) && spec_wrap32(x) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(x, 4294967296);
}

pub(crate) proof fn lemma_wrap64_bounded(x: int)
    ensures
        0 <= spec_wrap64(x) && spec_wrap64(x) < 18446744073709551616,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(x, 18446744073709551616);
}

pub(crate) proof fn lemma_shl_b32_bounded(a: int, shift: u32)
    ensures
        0 <= spec_shl_b32(a, shift) && spec_shl_b32(a, shift) < 4294967296,
{
    if shift >= 32 {
    } else {
        vstd::arithmetic::div_mod::lemma_mod_bound(spec_shl_iter(a, shift as nat), 4294967296);
    }
}

pub(crate) proof fn lemma_shr_u32_bounded(a: int, shift: u32)
    ensures
        0 <= spec_shr_u32(a, shift) && spec_shr_u32(a, shift) < 4294967296,
{
    if shift >= 32 {
    } else {
        vstd::arithmetic::div_mod::lemma_mod_bound(spec_shr_iter(a, shift as nat), 4294967296);
    }
}

pub(crate) proof fn lemma_and_b32_bounded(a: int, mask: u32)
    ensures
        0 <= spec_and_b32(a, mask) && spec_and_b32(a, mask) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(spec_and_low(a, mask as int, 32), 4294967296);
}

pub(crate) proof fn lemma_xor_b32_bounded(a: int, b: int)
    ensures
        0 <= spec_xor_b32(a, b) && spec_xor_b32(a, b) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(spec_xor_low(a, b, 32), 4294967296);
}

// Use a wider bound so 2^64 itself is representable. Dropping the low pair
// leaves two words that fit in one fewer bit, even when bit 63 was set.
pub(crate) proof fn lemma_or_low(a: u64, b: u64, bits: u32)
    requires
        bits <= 64,
        a < (1u128 << bits),
        b < (1u128 << bits),
    ensures
        (a | b) == spec_or_low(a as int, b as int, bits as nat),
    decreases bits,
{
    if bits == 0 {
        assert(1u128 << 0 == 1) by (bit_vector);
        assert((0u64 | 0u64) == 0) by (bit_vector);
    } else {
        let hi_a = (a / 2) as u64;
        let hi_b = (b / 2) as u64;
        let rest = (bits - 1) as u32;
        assert(hi_a < (1u128 << rest) && hi_b < (1u128 << rest)) by (bit_vector)
            requires
                1 <= bits <= 64,
                rest == bits - 1,
                a < (1u128 << bits),
                b < (1u128 << bits),
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        lemma_or_low(hi_a, hi_b, rest);
        assert((a | b) / 2 == (hi_a | hi_b)) by (bit_vector)
            requires
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        assert(((a | b) % 2 == 1) == (a % 2 == 1 || b % 2 == 1)) by (bit_vector);
    }
}

pub(crate) proof fn lemma_or_b64(a: u64, b: u64)
    ensures
        (a | b) == spec_or_low(a as int, b as int, 64),
{
    assert(1u128 << 64 == 18446744073709551616) by (bit_vector);
    lemma_or_low(a, b, 64);
}

/// Relate native OR to the complete register update. The source names a
/// pre-state value, including when the destination is the same register.
pub proof fn lemma_exec_or_b64_imm(
    ctx: ThreadContext,
    s: ThreadState,
    dst_rd: Reg64,
    src_rd: Reg64,
    x: u64,
    imm64: u64,
)
    requires
        dst_rd.id < s.rd.len(),
        src_rd.id < s.rd.len(),
        s.rd[src_rd.id as int] == Some(x as int),
    ensures
        spec_exec_inst(KernelInst::OrB64Imm { dst_rd, src_rd, imm64 }, ctx, s) == Ok(
            spec_set_rd(s, dst_rd.id, (x | imm64) as int),
        ),
{
    lemma_or_b64(x, imm64);
}

pub(crate) proof fn lemma_min_u32_bounded(a: int, b: int)
    requires
        0 <= a < 4294967296,
        0 <= b < 4294967296,
    ensures
        0 <= (if a <= b {
            a
        } else {
            b
        }) < 4294967296,
{
}

pub(crate) proof fn lemma_load_u32_le_bounded(mem: Map<int, int>, addr: int)
    ensures
        0 <= spec_load_u32_le(mem, addr) && spec_load_u32_le(mem, addr) < 4294967296,
{
    vstd::arithmetic::div_mod::lemma_mod_bound(
        mem[addr] % 256 + (mem[addr + 1] % 256) * 256 + (mem[addr + 2] % 256) * 65536 + (mem[addr
            + 3] % 256) * 16777216,
        4294967296,
    );
}

pub(crate) proof fn lemma_read_special_bounded(coords: ThreadCoords, reg: SpecialReg)
    ensures
        0 <= spec_read_special(coords, reg) && spec_read_special(coords, reg) < 4294967296,
{
    match reg {
        SpecialReg::TidX => {},
        SpecialReg::TidY => {},
        SpecialReg::TidZ => {},
        SpecialReg::LaneId => {},
        SpecialReg::CtaIdX => {},
        SpecialReg::CtaIdY => {},
        SpecialReg::CtaIdZ => {},
        SpecialReg::NCtaIdX => {},
        SpecialReg::NCtaIdY => {},
        SpecialReg::NCtaIdZ => {},
    }
}

// ============================================================================
// 11. Shape Preservation & Operand Bound Lemmas
// ============================================================================
pub(crate) proof fn lemma_read_opt_int_bounded(
    seq: Seq<Option<int>>,
    id: u32,
    bank: RegisterBank,
    bound: int,
)
    requires
        spec_opt_seq_bounded(seq, bound),
    ensures
        spec_result_int_in_range(spec_read_opt_int(seq, id, bank), bound),
{
    if (id as nat) < seq.len() {
        match seq[id as int] {
            Some(v) => {},
            None => {},
        }
    }
}

pub(crate) proof fn lemma_read_u32_operand_bounded(op: U32Operand, r: Seq<Option<int>>)
    requires
        spec_opt_seq_bounded(r, 4294967296),
    ensures
        spec_result_int_in_range(spec_read_u32_operand(op, r), 4294967296),
{
    match op {
        U32Operand::Reg { reg } => {
            lemma_read_opt_int_bounded(r, reg.id, RegisterBank::R32, 4294967296);
        },
        U32Operand::Imm { val } => {
            assert(0 <= val as int && (val as int) < 4294967296);
        },
    }
}

pub(crate) proof fn lemma_read_f32_operand_bounded(op: F32Operand, f: Seq<Option<int>>)
    requires
        spec_opt_seq_bounded(f, 4294967296),
    ensures
        spec_result_int_in_range(spec_read_f32_operand(op, f), 4294967296),
{
    match op {
        F32Operand::Reg { reg } => {
            lemma_read_opt_int_bounded(f, reg.id, RegisterBank::F32, 4294967296);
        },
        F32Operand::Bits { bits } | F32Operand::Rounded { bits, .. } => {
            assert(0 <= bits as int && (bits as int) < 4294967296);
        },
    }
}

pub(crate) proof fn lemma_current_r_bounded(s: ThreadState, reg: Reg32)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_r(s, reg), 4294967296),
{
    lemma_read_opt_int_bounded(s.r, reg.id, RegisterBank::R32, 4294967296);
}

pub(crate) proof fn lemma_current_rd_bounded(s: ThreadState, reg: Reg64)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_rd(s, reg), 18446744073709551616),
{
    lemma_read_opt_int_bounded(s.rd, reg.id, RegisterBank::R64, 18446744073709551616);
}

pub(crate) proof fn lemma_current_f_bounded(s: ThreadState, reg: RegF32)
    requires
        spec_state_well_formed(s),
    ensures
        spec_result_int_in_range(spec_current_f(s, reg), 4294967296),
{
    lemma_read_opt_int_bounded(s.f, reg.id, RegisterBank::F32, 4294967296);
}

} // verus!
