//! The first loop is uniform. Although the lanes start with distinct
//! column indices, every lane executes exactly width / 32 iterations.
use super::super::float::*;
use super::state::*;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp;
use verimath_check::model_proofs::analysis::{addition::*, ring::*};

verus! {

proof fn initialize(r: Row, l: int) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
    ensures
        r.first(l, 0, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(well_formed);
    hide(Storage::decode);
    let h = r.h;
    let c = r.c;
    geometry::locate(r, l);
    let t = r.thread(l);
    let a = address::begin(h, t, c.count());
    assert(a.d(0, h.c().params_u64[0] as int));
    assert(a.d(1, h.c().params_u64[1] as int));
    assert(a.d(2, h.c().params_u64[2] as int));
    if c.add {
        assert(a.d(3, h.c().params_u64[3] as int));
    }
    let a = integer::coordinate(a, 0, CtaIdY);
    let a = integer::coordinate(a, 1, TidX);
    let a = integer::constant(a, 2, c.width);
    domain::zero(Storage::F32);
    let a = float::constant(a, 0, 0);
    stripe::lane(r, l, 0);
    a
}

pub proof fn header(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n <= r.c.trips(),
        r.first(l, n, a),
    ensures
        b.after(a, 3),
        b.ev() == a.ev(),
        b.v() == a.v(),
        r.clean(l, b),
        b.r(1, l + 32 * n),
        accumulated(r, l, n, b),
        b.pc() == if n < r.c.trips() {
            r.c.first_loop() + 3
        } else {
            (r.c.shuffle() - 1) as nat
        },
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    let c = r.c;
    assert(c.width == c.trips() * 32);
    let a = control::label(a, 1);
    let a = control::compare(a, 0, CmpOp::Lt, 1, 2);
    control::test(a, 0, true, 2, (c.shuffle() - 1) as nat)
}

#[verifier::rlimit(30)]
proof fn iteration(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.first(l, n, a),
    ensures
        r.first(l, n + 1, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    hide(well_formed);
    let c = r.c;
    let a = header(r, l, n, a);
    let a = read::term(r, l, n, a);
    let j = l + 32 * n;
    let x = r.input(j).x;
    let z = r.stripe(l, n);
    let v = a.bits(1);
    let w = a.bits(0);
    accumulation::square(r, l, n, w, v);
    let a = float::fma(a, 0, 1, 1, 0);
    accumulation::accumulate(r, l, n, w, v, a.bits(0));
    stripe::lane(r, l, n + 1);
    lemma_mul_points(x, x);
    lemma_add_points(x * x, z);
    assert(exact_at(a, 0) == Cut::point(r.stripe(l, n + 1)));
    assert(accumulated(r, l, n + 1, a));
    let a = integer::increment(a, 1, 1, 32);
    advance(c, n);
    control::jump(a, 1, c.first_loop())
}

proof fn steps(r: Row, l: int, n: nat) -> (a: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n <= r.c.trips(),
    ensures
        r.first(l, n, a),
    decreases n,
{
    hide(Row::first);
    hide(Row::ready);
    if n == 0 {
        initialize(r, l)
    } else {
        let k = (n - 1) as nat;
        let a = steps(r, l, k);
        iteration(r, l, k, a)
    }
}

pub proof fn finish(r: Row, l: int) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
    ensures
        b.src == trace::initial(r.h, r.thread(l)),
        b.valid(),
        r.clean(l, b),
        b.n == r.c.first_loop() + r.c.trips() * r.c.first_steps() + 4,
        b.pc() == r.c.shuffle(),
        accumulated(r, l, r.c.trips(), b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    let n = r.c.trips();
    let a = steps(r, l, n);
    let a = header(r, l, n, a);
    control::label(a, 2)
}

} // verus!
