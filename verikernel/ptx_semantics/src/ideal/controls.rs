//! Transfer facts, independent of whether an arithmetic instruction can physically step.
use super::*;
use verikernel_spec_model::opspec::{TolerancePolicy, ToleranceScale};
use verikernel_spec_model::CoreDy;

verus! {

/// Both pointer registers name the same initialized word. The FMA destination aliases
/// its first source, and its rounded code at the half-ulp tie is still the code for one.
spec fn operands(bit: bool) -> ThreadState {
    ThreadState {
        pc: 0,
        scalar_ordinal: 0,
        p: seq![Some(bit)],
        h: Seq::empty(),
        r: Seq::empty(),
        rd: seq![Some(4int), Some(4int)],
        f: seq![Some(0x3f800000int), Some(0x3f800000int), Some(0x33800000int), Some(0int)],
        mem: spec_store_u32_le(Map::empty(), 4, 0x3f800000),
    }
}

spec fn fma(addend: u32) -> KernelInst {
    KernelInst::FmaRnF32 {
        dst_f: RegF32 { id: 0 },
        a_f: RegF32 { id: 0 },
        b_f: RegF32 { id: 1 },
        c_f: RegF32 { id: addend },
    }
}

spec fn with_result(x: real) -> IdealValues {
    IdealValues { regs: Map::empty().insert(0u32, x), words: Map::empty() }
}

spec fn absolute_budget(e: i64) -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    }
}

proof fn lemma_operands()
    ensures
        Storage::F32.finite(0x3f800000),
        Storage::F32.decode(0x3f800000) == 1real,
        Storage::F32.finite(0x33800000),
        Storage::F32.decode(0x33800000) == two(-24),
        Storage::F32.finite(0),
        Storage::F32.decode(0) == 0real,
        two(-24) > 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0x33800000) && t.decode(0x33800000) == two(-24)
        &&& t.finite(0) && t.decode(0) == 0real
        &&& two(-24) > 0real
    }) by (compute);
}

/// At x = 1 both the specified and the zero-addend variant can meet the budget with
/// observed value one, but only one transfer implements the exact formula.
proof fn lemma_half_ulp_transfer(bit: bool)
    ensures
        ({
            let s = operands(bit);
            let x = 1real + two(-24);
            let observed = Storage::F32.decode(0x3f800000);
            &&& tolerance_holds(&absolute_budget((-24) as i64), observed, exact(x))
            &&& !tolerance_holds(&absolute_budget((-25) as i64), observed, exact(x))
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(with_result(x))
            &&& ideal_transfer(fma(3), s, empty_ideal()) == Some(with_result(observed))
            &&& ideal_transfer(fma(3), s, empty_ideal()) != Some(with_result(x))
            &&& ideal_reg(s, with_result(x), RegF32 { id: 0 }) == Some(x)
            &&& x != observed
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    reveal(vstd::arithmetic::power::pow);
    reveal(verikernel_spec_model::dy_to_rat);
    reveal(verikernel_spec_model::dy_int_to_rat);
    assert(tolerance_holds(&absolute_budget((-24) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    assert(!tolerance_holds(&absolute_budget((-25) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    let s = operands(bit);
    let x = 1real + two(-24);
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 0 }) == Some(1real));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 1 }) == Some(1real));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 2 }) == Some(two(-24)));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 3 }) == Some(0real));
    assert(1real * 1real == 1real) by (nonlinear_arith);
    assert(ideal_transfer(fma(2), s, empty_ideal()) == Some(with_result(x)));
    assert(ideal_transfer(fma(3), s, empty_ideal()) == Some(with_result(1real)));
    assert(with_result(1real).regs[0] == 1real);
    assert(with_result(1real + two(-24)).regs[0] == 1real + two(-24));
}

/// The next FMA accumulates both increments. Max must distinguish two different
/// ideals even though the physical operands tie (the right ideal is greater).
proof fn lemma_chained_arithmetic()
    ensures
        ({
            let s = operands(true);
            let x = 1real + two(-24);
            let v = with_result(x);
            let left = RegF32 { id: 1 };
            let right = RegF32 { id: 0 };
            let square = KernelInst::FmaRnF32 {
                dst_f: right,
                a_f: right,
                b_f: right,
                c_f: RegF32 { id: 3 },
            };
            let max_inst = KernelInst::MaxF32 { dst_f: left, lhs_f: left, rhs_f: right };
            let reverse = KernelInst::MaxF32 { dst_f: left, lhs_f: right, rhs_f: left };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& ideal_transfer(fma(2), s, v) == Some(with_result(x + two(-24)))
            &&& ideal_transfer(fma(2), s, v) != Some(v)
            &&& ideal_transfer(square, s, v) == Some(with_result(x * x))
            &&& ideal_transfer(reverse, s, v) == ideal_transfer(max_inst, s, v)
            &&& ideal_transfer(max_inst, s, v) == Some(
                IdealValues { regs: v.regs.insert(1, x), ..v },
            )
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.regs.insert(0, x + two(-24)) =~= with_result(x + two(-24)).regs);
    assert(v.regs.insert(0, x * x) =~= with_result(x * x).regs);
    assert(v.regs[0] == x);
    assert(with_result(x + two(-24)).regs[0] == x + two(-24));
    assert(ideal_reg(operands(true), v, RegF32 { id: 1 }) == Some(1real));
    assert(ideal_reg(operands(true), v, RegF32 { id: 2 }) == Some(two(-24)));
    assert(x * 1real == x) by (nonlinear_arith);
    assert(ideal_transfer(fma(2), operands(true), v) == Some(with_result(x + two(-24))));
}

proof fn lemma_undefined_operands()
    ensures
        ({
            let s = operands(true);
            let v = with_result(1real);
            let uninit = ThreadState { f: s.f.update(0, None), ..s };
            let inf = spec_set_f(s, 0, 0x7f800000);
            let max_inst = KernelInst::MaxF32 {
                dst_f: RegF32 { id: 1 },
                lhs_f: RegF32 { id: 1 },
                rhs_f: RegF32 { id: 0 },
            };
            &&& ideal_transfer(fma(2), uninit, empty_ideal()) is None
            &&& ideal_transfer(fma(2), inf, empty_ideal()) is None
            &&& ideal_transfer(fma(2), uninit, v) is None
            &&& ideal_transfer(fma(2), inf, v) is None
            &&& ideal_transfer(max_inst, uninit, v) is None
            &&& ideal_transfer(max_inst, inf, v) is None
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::F32.finite(0x7f800000)) by (compute);
}

/// A predicate selects the provenance, not just the bits: all alternatives encode one.
proof fn lemma_selected_operand(bit: bool)
    ensures
        ({
            let s = operands(bit);
            let x = 1real + two(-24);
            let v = with_result(x);
            let dst = RegF32 { id: 0 };
            let other = RegF32 { id: 1 };
            let reg = F32Operand::Reg { reg: dst };
            let imm = F32Operand::Bits { bits: 0x3f800000 };
            let pred = Pred { id: 0 };
            let choose_reg = KernelInst::SelpF32 { dst_f: dst, a_f32: reg, b_f: other, pred };
            let choose_imm = KernelInst::SelpF32 { dst_f: dst, a_f32: imm, b_f: dst, pred };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& ideal_transfer(choose_reg, s, v) == Some(
                if bit {
                    v
                } else {
                    empty_ideal()
                },
            )
            &&& ideal_transfer(choose_imm, s, v) == Some(
                if bit {
                    empty_ideal()
                } else {
                    v
                },
            )
            &&& ideal_transfer(KernelInst::MovF32 { dst_f: other, src_f32: reg }, s, v) == Some(
                IdealValues { regs: v.regs.insert(1, x), ..v },
            )
            &&& ideal_transfer(KernelInst::MovF32 { dst_f: dst, src_f32: imm }, s, v) == Some(
                empty_ideal(),
            )
        }),
{
    lemma_half_ulp_transfer(bit);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.regs.insert(0, x) =~= v.regs);
    assert(v.regs.remove(0) =~= empty_ideal().regs);
}

/// An InOut store of unchanged bytes followed by a reload through another pointer
/// register must retain the increment. An ordinary word replacing either override clears it.
proof fn lemma_inout_reload()
    ensures
        ({
            let s = operands(true);
            let x = 1real + two(-24);
            let v = with_result(x);
            let stored = IdealValues { words: v.words.insert(4, x), ..v };
            let loaded = IdealValues { regs: v.regs.insert(1, x), ..stored };
            let a = Reg64 { id: 0 };
            let b = Reg64 { id: 1 };
            let src = RegF32 { id: 0 };
            let dst = RegF32 { id: 1 };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& spec_store_global_f32(s, a, src) == Ok(s)
            &&& spec_load_global_f32(s, b) == Ok(0x3f800000int)
            &&& ideal_word(s, v, 4) == Some(1real)
            &&& ideal_transfer(KernelInst::StGlobalF32 { addr_rd: a, val_f: src }, s, v) == Some(
                stored,
            )
            &&& ideal_word(s, stored, 4) == Some(x)
            &&& ideal_transfer(KernelInst::LdGlobalF32 { dst_f: dst, addr_rd: b }, s, stored)
                == Some(loaded)
            &&& ideal_reg(s, loaded, dst) == Some(x)
            &&& x != 1real
            &&& ideal_transfer(KernelInst::StGlobalF32 { addr_rd: b, val_f: dst }, s, stored)
                == Some(v)
            &&& ideal_transfer(KernelInst::LdGlobalF32 { dst_f: src, addr_rd: a }, s, v) == Some(
                empty_ideal(),
            )
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let s = operands(true);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(spec_bytes_initialized(s.mem, 4, 4));
    lemma_first_uninit_byte_none_iff_initialized(s.mem, 4, 4);
    assert(spec_load_u32_le(s.mem, 4) == 0x3f800000);
    assert(spec_store_u32_le(s.mem, 4, 0x3f800000) =~= s.mem);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.words.insert(4, x).remove(4) =~= v.words);
    assert(v.regs.remove(0) =~= empty_ideal().regs);
}

} // verus!
