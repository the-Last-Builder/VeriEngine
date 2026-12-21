//! Widen one BF16 input, or two followed by a rounded residual add.
use super::super::float::*;
use super::state::*;
use super::*;
use verimath_check::model_proofs::analysis::addition::*;

verus! {

#[verifier::rlimit(25)]
pub proof fn term(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        a.valid(),
        r.clean(l, a),
        a.r(1, l + 32 * n),
        accumulated(r, l, n, a),
        a.pc() == r.c.first_loop() + 3,
    ensures
        b.after(
            a,
            if r.c.add {
                8nat
            } else {
                4nat
            },
        ),
        r.clean(l, b),
        b.r(1, l + 32 * n),
        b.pc() + 4 == r.c.shuffle(),
        accumulated(r, l, n, b),
        observed(b, 1, r.input(l + 32 * n).x),
{
    hide(Op::line);
    hide(graph::graph);
    hide(well_formed);
    hide(Storage::decode);
    let h = r.h;
    let c = r.c;
    let t = r.thread(l);
    let j = l + 32 * n;
    let x = r.data(0, j);
    row::addressable(r, j);
    row::range(r, j);
    assert(a.val(0) * c.width + a.val(1) == flat(h, x));
    let a = integer::mad(a, 3, 0, c.width, 1);
    let a = address::compute(h, a, x, c.count(), 3);
    lane::record(h, t, a, x);
    let a = load::widen(h, a, x, 1, 0, c.count());
    assert(r.clean(l, a));
    assert(accumulated(r, l, n, a));
    assert(operand(a, 1) && real_at(a, 1) == r.real(0, j));
    assert(a.pc() == c.first_loop() + 7);
    if c.add {
        let y = r.data(2, j);
        let a = address::compute(h, a, y, 5, 3);
        lane::record(h, t, a, y);
        let a = load::widen(h, a, y, 2, 0, 5);
        budget::small(r.input(j).x);
        lemma_add_points(r.real(0, j), r.real(2, j));
        float::add(a, 1, 1, 2)
    } else {
        a
    }
}

} // verus!
