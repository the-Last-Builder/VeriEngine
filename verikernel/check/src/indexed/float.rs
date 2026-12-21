//! An arithmetic commit records the realized finite word and the exact
//! operation on its source values. The scalar stream is arbitrary.
use super::code::*;
use super::rounding::*;
use super::trace::*;
use super::*;
use crate::model_proofs::hardware_rounding::rounding::*;
use crate::model_proofs::operational::scalar::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::operational::scalar::*;

verus! {

pub open spec fn operand(a: Run, i: u32) -> bool {
    a.f(i, a.bits(i)) && Storage::F32.finite(a.bits(i)) && a.ideal(i) is Some
}

pub open spec fn real_at(a: Run, i: u32) -> real {
    value(a.bits(i))
}

pub open spec fn exact_at(a: Run, i: u32) -> Cut {
    a.ideal(i)->Some_0
}

pub open spec fn updated(a: Run, b: Run, d: u32, z: Cut) -> bool {
    &&& b.after(a, 1) && b.ev() == a.ev()
    &&& b.s() == (ThreadState {
        f: a.s().f.update(d as int, Some(b.bits(d))),
        pc: a.pc() + 1,
        scalar_ordinal: a.s().scalar_ordinal + 1,
        ..a.s()
    })
    &&& b.v() == write_ideal_reg(a.v(), RegF32 { id: d }, Some(z))
    &&& operand(b, d) && exact_at(b, d) == z
}

pub proof fn arithmetic(a: Run, inst: KernelInst, d: u32, res: ScalarResult, z: Cut) -> (b: Run)
    requires
        a.valid(),
        a.pc() < a.lines().len(),
        a.lines()[a.pc() as int] == (FlatPtxLine::Inst { inst }),
        d < a.s().f.len(),
        spec_scalar_dst(inst) == Some(RegF32 { id: d }),
        spec_scalar_result(inst, a.ctx().target_arch, a.s()) == Ok(res),
        exists|w: int| res.allows(w),
        ideal_transfer(inst, a.s(), a.v()) == Some(
            write_ideal_reg(a.v(), RegF32 { id: d }, Some(z)),
        ),
    ensures
        updated(a, b, d, z),
        res.allows(b.bits(d)),
{
    hide(ideal_transfer);
    hide(spec_step);
    hide(spec_step_mem_event);
    let r = RegF32 { id: d };
    lemma_scalar_step(a.lines(), a.ctx(), a.s(), inst, r, a.index());
    lemma_resolve_scalar(res, (a.ctx().scalar_choices)(a.s().scalar_ordinal));
    lemma_scalar_word(inst, a.ctx(), a.s());
    let w = spec_scalar_word(inst, a.ctx(), a.s())->Ok_0;
    let s = ThreadState {
        f: a.s().f.update(d as int, Some(w)),
        pc: a.pc() + 1,
        scalar_ordinal: a.s().scalar_ordinal + 1,
        ..a.s()
    };
    assert(spec_step(a.lines(), a.ctx(), a.s()) == StepOutcome::Next(s));
    commit(a, s, write_ideal_reg(a.v(), r, Some(z)), a.ev())
}

pub proof fn constant(a: Run, d: u32, w: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Float(d, w)),
        d < a.s().f.len(),
        Storage::F32.finite(w as int),
    ensures
        b.after(a, 1),
        b.ev() == a.ev(),
        b.v() == write_ideal_reg(a.v(), RegF32 { id: d }, None),
        b.s() == spec_with_pc(spec_set_f(a.s(), d, w as int), a.pc() + 1),
        operand(b, d),
        b.bits(d) == w,
        exact_at(b, d) == Cut::point(value(w as int)),
{
    let s = spec_with_pc(spec_set_f(a.s(), d, w as int), a.pc() + 1);
    commit(a, s, write_ideal_reg(a.v(), RegF32 { id: d }, None), a.ev())
}

pub proof fn add(a: Run, d: u32, x: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::AddF(d, x, y)),
        d < a.s().f.len(),
        operand(a, x),
        operand(a, y),
        Storage::F32.castable(real_at(a, x) + real_at(a, y)),
    ensures
        updated(a, b, d, exact_at(a, x).add(exact_at(a, y))),
        rounded(b.bits(d), real_at(a, x) + real_at(a, y)),
{
    hide(add_rn_f32);
    reveal(spec_scalar_result);
    let inst = Op::AddF(d, x, y).line()->Inst_inst;
    let arch = a.ctx().target_arch;
    let w = super::rounding::add(arch, a.bits(x), a.bits(y));
    let res = add_rn_f32(arch, a.bits(x), a.bits(y));
    arithmetic(a, inst, d, res, exact_at(a, x).add(exact_at(a, y)))
}

pub proof fn product(a: Run, d: u32, x: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::MulF(d, x, y)),
        d < a.s().f.len(),
        operand(a, x),
        operand(a, y),
        Storage::F32.castable(real_at(a, x) * real_at(a, y)),
    ensures
        updated(a, b, d, exact_at(a, x).mul(exact_at(a, y))),
        rounded(b.bits(d), real_at(a, x) * real_at(a, y)),
{
    hide(mul_rn_f32);
    reveal(spec_scalar_result);
    let inst = Op::MulF(d, x, y).line()->Inst_inst;
    let arch = a.ctx().target_arch;
    let w = super::rounding::product(arch, a.bits(x), a.bits(y));
    let res = mul_rn_f32(arch, a.bits(x), a.bits(y));
    arithmetic(a, inst, d, res, exact_at(a, x).mul(exact_at(a, y)))
}

pub proof fn scale(a: Run, d: u32, x: u32, w: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::ScaleF(d, x, w)),
        d < a.s().f.len(),
        operand(a, x),
        Storage::F32.finite(w as int),
        Storage::F32.castable(real_at(a, x) * value(w as int)),
    ensures
        updated(a, b, d, exact_at(a, x).mul(Cut::point(value(w as int)))),
        rounded(b.bits(d), real_at(a, x) * value(w as int)),
{
    hide(mul_rn_f32);
    reveal(spec_scalar_result);
    let inst = Op::ScaleF(d, x, w).line()->Inst_inst;
    let arch = a.ctx().target_arch;
    let y = super::rounding::product(arch, a.bits(x), w as int);
    let res = mul_rn_f32(arch, a.bits(x), w as int);
    arithmetic(a, inst, d, res, exact_at(a, x).mul(Cut::point(value(w as int))))
}

pub proof fn fma(a: Run, d: u32, x: u32, y: u32, z: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Fma(d, x, y, z)),
        d < a.s().f.len(),
        operand(a, x),
        operand(a, y),
        operand(a, z),
        Storage::F32.castable(real_at(a, x) * real_at(a, y) + real_at(a, z)),
    ensures
        updated(a, b, d, exact_at(a, x).mul(exact_at(a, y)).add(exact_at(a, z))),
        rounded(b.bits(d), real_at(a, x) * real_at(a, y) + real_at(a, z)),
        real_at(a, x) * real_at(a, y) + real_at(a, z) <= 0real ==> real_at(b, d) <= 0real,
{
    hide(fma_rn_f32);
    reveal(spec_scalar_result);
    let inst = Op::Fma(d, x, y, z).line()->Inst_inst;
    let arch = a.ctx().target_arch;
    let w = super::rounding::fma(arch, a.bits(x), a.bits(y), a.bits(z));
    let res = fma_rn_f32(arch, a.bits(x), a.bits(y), a.bits(z));
    arithmetic(a, inst, d, res, exact_at(a, x).mul(exact_at(a, y)).add(exact_at(a, z)))
}

pub proof fn maximum(a: Run, d: u32, x: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Max(d, x, y)),
        d < a.s().f.len(),
        operand(a, x),
        operand(a, y),
        exact_at(a, x) == Cut::point(real_at(a, x)),
        exact_at(a, y) == Cut::point(real_at(a, y)),
    ensures
        updated(a, b, d, Cut::point(max(real_at(a, x), real_at(a, y)))),
        real_at(b, d) == max(real_at(a, x), real_at(a, y)),
{
    hide(max_f32);
    reveal(spec_scalar_result);
    let inst = Op::Max(d, x, y).line()->Inst_inst;
    let arch = a.ctx().target_arch;
    let w = lemma_max_singleton(arch, a.bits(x), a.bits(y));
    let res = max_f32(arch, a.bits(x), a.bits(y));
    let m = real_at(a, x);
    let n = real_at(a, y);
    if m > n {
        assert(Cut::point(m).above(n));
        assert(!Cut::point(n).above(n));
        assert(!Cut::point(m).le(Cut::point(n)));
    } else {
        assert(Cut::point(m).le(Cut::point(n)));
    }
    arithmetic(a, inst, d, res, Cut::point(max(m, n)))
}

} // verus!
