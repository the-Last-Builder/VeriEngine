//! Each output has one BF16 narrowing after the two pointwise products.
use super::super::float::*;
use super::*;
use verikernel_model::hardware::scalar::packed;

verus! {

pub open spec fn scaled(r: Row, l: int, n: nat, b: Run) -> bool {
    let j = l + 32 * n;
    let d = r.c.data_reg();
    let y = real_at(b, r.c.out());
    let c = y * r.factor(j).x;
    &&& r.writing(l, n, b) && b.r(4, flat(r.h, r.output(j)))
    &&& operand(b, d) && exact_at(b, d) == r.ideal(j)
    &&& packed::castable(b.bits(d))
    &&& abs(real_at(b, d) - c) <= abs(c) / 1048576real + 1real / 1073741824real
}

proof fn products(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.loaded(l, n, a),
        a.pc() + 7 == r.c.last(),
    ensures
        b.after(a, 2),
        b.pc() + 5 == r.c.last(),
        scaled(r, l, n, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(root::inverse);
    hide(Row::ideal);
    let c = r.c;
    let j = l + 32 * n;
    row::range(r, j);
    let d = c.data_reg();
    let g = c.weight_reg();
    let x = r.input(j).x;
    let v = a.bits(d);
    let z = real_at(a, c.out());
    let t = r.gain(j);
    scaling::scale(x, v, z);
    let a = float::product(a, d, d, c.out());
    let y = a.bits(d);
    scaling::multiply(x, v, z, t, y);
    let b = float::product(a, d, d, g);
    scaling::cast(x, v, z, t, y, b.bits(d));
    projection::apply(r, j);
    assert(exact_at(b, d) == r.ideal(j));
    b
}

#[verifier::rlimit(25)]
proof fn write(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        scaled(r, l, n, a),
        a.pc() + 5 == r.c.last(),
    ensures
        b.after(a, 4),
        b.pc() + 1 == r.c.last(),
        r.writing(l, n + 1, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(well_formed);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(root::inverse);
    hide(correct);
    hide(Row::ideal);
    let c = r.c;
    let j = l + 32 * n;
    let p = r.coords(j);
    row::addressable(r, j);
    let d = c.data_reg();
    let ptr = if c.add {
        9u32
    } else {
        6u32
    };
    let a = address::compute(r.h, a, r.output(j), ptr, 4);
    let (b, w) = store::narrow(r.h, a, p, ptr, 0, d);
    scaling::narrow(r, j, real_at(a, c.out()), a.ctx().target_arch, a.bits(d), w);
    publish::publish(r, l, n, a, b, w);
    integer::increment(b, 1, 1, 32)
}

pub proof fn stripe(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.writing(l, n, a),
        a.pc() == r.c.second_loop() + 3,
    ensures
        b.valid(),
        b.src == a.src,
        b.n + 4 == a.n + r.c.second_steps(),
        b.pc() + 1 == r.c.last(),
        r.writing(l, n + 1, b),
{
    hide(Row::ready);
    hide(Row::writing);
    hide(Row::loaded);
    hide(scaled);
    let a = reload::operands(r, l, n, a);
    let a = products(r, l, n, a);
    write(r, l, n, a)
}

} // verus!
