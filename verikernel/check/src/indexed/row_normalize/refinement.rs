//! Scale the accumulated sum, add epsilon and execute the hardware root
//! followed by one Newton correction. The two FMAs compute the residual
//! and apply it without separately rounding the final product.
use super::super::float::*;
use super::root::*;
use super::*;
use verikernel_model::hardware::rsqrt::*;
use verikernel_model::operational::scalar::*;
use verimath_check::model_proofs::analysis::{addition::*, ring::*};

verus! {

pub open spec fn factor(r: Row, a: Run) -> bool {
    let d = r.c.out();
    &&& operand(a, d) && exact_at(a, d) == inverse(r.mean())
    &&& mean::accurate(r, real_at(a, d))
}

proof fn shifted(r: Row, l: int, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        a.valid(),
        exchange::active(r, l, 5, a),
    ensures
        b.after(a, 3),
        r.clean(l, b),
        b.pc() == a.pc() + 3,
        operand(b, 0),
        exact_at(b, 0) == Cut::point(r.mean()),
        mean::stable(r, real_at(b, 0)),
{
    hide(Op::line);
    hide(Storage::decode);
    hide(graph::graph);
    let c = r.c;
    let w = a.bits(0);
    butterfly::total(r, l, w);
    reference::constants(c);
    mean::scaled(r, w);
    let a = float::scale(a, 0, 0, c.bits());
    let p = a.bits(0);
    lemma_mul_points(r.total().x, c.scale());
    let a = float::constant(a, c.out(), 0x37800000);
    mean::add_epsilon(r, w, p);
    let a = float::add(a, 0, 0, c.out());
    lemma_add_points(r.total().x * c.scale(), 1real / 65536real);
    mean::shifted(r, w, p, a.bits(0));
    a
}

proof fn approximate(a: Run, d: u32, x: real) -> (b: Run)
    requires
        a.valid(),
        a.has(Op::Rsqrt(d, 0)),
        d < a.s().f.len(),
        operand(a, 0),
        exact_at(a, 0) == Cut::point(x),
        x > 0real,
        witness::safe(real_at(a, 0)),
    ensures
        updated(a, b, d, inverse(x)),
        seed::seed(real_at(a, 0), real_at(b, d)),
{
    hide(rsqrt_approx_ftz_f32);
    reveal(spec_scalar_result);
    let arch = a.ctx().target_arch;
    let inst = Op::Rsqrt(d, 0).line()->Inst_inst;
    let z = rsqrt_approx_ftz_f32(arch, a.bits(0));
    identity(x);
    seed::available(arch, a.bits(0));
    let b = arithmetic(a, inst, d, z, inverse(x));
    seed::resolved(arch, a.bits(0), b.bits(d));
    b
}

proof fn halves()
    ensures
        Storage::F32.finite(0x3f000000),
        value(0x3f000000) == 1real / 2real,
        Storage::F32.finite(0xbf000000),
        value(0xbf000000) == -1real / 2real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f000000) && value(0x3f000000) == 1real / 2real) by (compute);
    assert(Storage::F32.finite(0xbf000000) && value(0xbf000000) == -1real / 2real) by (compute);
}

#[verifier::rlimit(30)]
proof fn improve(r: Row, l: int, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        r.clean(l, a),
        a.valid(),
        a.pc() == r.c.shuffle() + 14,
        operand(a, 0),
        exact_at(a, 0) == Cut::point(r.mean()),
        mean::stable(r, real_at(a, 0)),
        operand(a, r.c.out()),
        exact_at(a, r.c.out()) == inverse(r.mean()),
        seed::seed(real_at(a, 0), real_at(a, r.c.out())),
    ensures
        b.after(a, 5),
        r.clean(l, b),
        b.pc() == a.pc() + 5,
        factor(r, b),
{
    hide(Op::line);
    hide(Storage::decode);
    hide(graph::graph);
    hide(inverse);
    let d = r.c.out();
    let h = r.c.count();
    let k = if r.c.add {
        5u32
    } else {
        4u32
    };
    let x = real_at(a, 0);
    let y = real_at(a, d);
    row::total(r);
    halves();
    newton::products(x, y);
    let a = float::constant(a, h, 0x3f000000);
    let a = float::scale(a, k, d, 0xbf000000);
    let a = float::product(a, 0, 0, d);
    let u = a.bits(k);
    let v = a.bits(0);
    newton::correction(x, y, u, v);
    let a = float::fma(a, h, k, 0, h);
    root::exact_step(r.mean());
    assert(exact_at(a, h) == Cut::point(0real));
    newton::delta(x, y, u, v, a.bits(h));
    let b = float::fma(a, d, d, h, d);
    newton::step(x, y, real_at(a, h), b.bits(d));
    mean::refined_root(r, x, real_at(b, d));
    b
}

pub proof fn compute(r: Row, l: int, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        a.valid(),
        exchange::active(r, l, 5, a),
    ensures
        b.after(a, 9),
        r.clean(l, b),
        b.pc() == r.c.shuffle() + 19,
        factor(r, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    hide(inverse);
    let a = shifted(r, l, a);
    row::total(r);
    let b = approximate(a, r.c.out(), r.mean());
    improve(r, l, b)
}

} // verus!
