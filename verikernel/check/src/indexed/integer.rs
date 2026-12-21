//! Address arithmetic. The index and byte address must fit before wrapping.
use super::code::Op;
use super::trace::*;
use super::*;

verus! {

pub proof fn pointer(a: Run, dst: u32, id: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Ptr(dst, id)),
        dst < a.s().rd.len(),
        a.ctx().params_u64.dom().contains(id),
    ensures
        b.silent(a, spec_set_rd(a.s(), dst, a.ctx().params_u64[id] as int)),
{
    transport(a, spec_set_rd(a.s(), dst, a.ctx().params_u64[id] as int))
}

pub proof fn dimension(a: Run, dst: u32, id: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Dim(dst, id)),
        dst < a.s().r.len(),
        a.ctx().params_u32.dom().contains(id),
    ensures
        b.silent(a, spec_set_r(a.s(), dst, a.ctx().params_u32[id] as int)),
{
    transport(a, spec_set_r(a.s(), dst, a.ctx().params_u32[id] as int))
}

pub proof fn coordinate(a: Run, dst: u32, reg: SpecialReg) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Coord(dst, reg)),
        dst < a.s().r.len(),
    ensures
        b.silent(a, spec_set_r(a.s(), dst, spec_read_special(a.ctx().coords, reg))),
{
    transport(a, spec_set_r(a.s(), dst, spec_read_special(a.ctx().coords, reg)))
}

pub proof fn constant(a: Run, dst: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Mov(dst, k)),
        dst < a.s().r.len(),
    ensures
        b.silent(a, spec_set_r(a.s(), dst, k as int)),
{
    transport(a, spec_set_r(a.s(), dst, k as int))
}

pub proof fn increment(a: Run, dst: u32, x: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::AddImm(dst, x, k)),
        dst < a.s().r.len(),
        a.r(x, a.val(x)),
        0 <= a.val(x) + k <= u32::MAX,
    ensures
        b.silent(a, spec_set_r(a.s(), dst, a.val(x) + k)),
{
    transport(a, spec_set_r(a.s(), dst, a.val(x) + k))
}

pub proof fn mad(a: Run, dst: u32, x: u32, k: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Mad(dst, x, k, y)),
        dst < a.s().r.len(),
        a.r(x, a.val(x)),
        a.r(y, a.val(y)),
        0 <= a.val(x) * k + a.val(y) <= u32::MAX,
    ensures
        b.silent(a, spec_set_r(a.s(), dst, a.val(x) * k + a.val(y))),
{
    transport(a, spec_set_r(a.s(), dst, a.val(x) * k + a.val(y)))
}

pub proof fn mad_reg(a: Run, dst: u32, x: u32, z: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::MadReg(dst, x, z, y)),
        dst < a.s().r.len(),
        a.r(x, a.val(x)),
        a.r(y, a.val(y)),
        a.r(z, a.val(z)),
        0 <= a.val(x) * a.val(z) + a.val(y) <= u32::MAX,
    ensures
        b.silent(a, spec_set_r(a.s(), dst, a.val(x) * a.val(z) + a.val(y))),
{
    transport(a, spec_set_r(a.s(), dst, a.val(x) * a.val(z) + a.val(y)))
}

pub proof fn wide(a: Run, dst: u32, x: u32, k: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Wide(dst, x, k)),
        dst < a.s().rd.len(),
        a.r(x, a.val(x)),
        0 <= a.val(x) * k <= u64::MAX,
    ensures
        b.silent(a, spec_set_rd(a.s(), dst, a.val(x) * k)),
{
    transport(a, spec_set_rd(a.s(), dst, a.val(x) * k))
}

pub proof fn plus(a: Run, dst: u32, x: u32, y: u32) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Plus(dst, x, y)),
        dst < a.s().rd.len(),
        a.d(x, a.ptr(x)),
        a.d(y, a.ptr(y)),
        0 <= a.ptr(x) + a.ptr(y) <= u64::MAX,
    ensures
        b.silent(a, spec_set_rd(a.s(), dst, a.ptr(x) + a.ptr(y))),
{
    transport(a, spec_set_rd(a.s(), dst, a.ptr(x) + a.ptr(y)))
}

} // verus!
