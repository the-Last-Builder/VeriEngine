//! Advance the weighted numerator and the mass from the same SFU result.
//! The physical FMA and add also extend the exact left folds in order.
use super::accumulator::*;
use super::arithmetic::*;
use super::distance::*;
use super::domain::*;
use super::history::*;
use super::key;
use super::number::*;
use super::ownership::*;
use super::peak;
use super::prefix::*;
use super::rounded;
use super::row::*;
use super::sfu::*;
use super::visit::*;
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, store::*, trace::*};

verus! {

pub open spec fn sums(z: Trace) -> Sums {
    Sums { peak: value(z, 0), num: value(z, 5), mass: value(z, 6) }
}

pub open spec fn running(l: Work, z: Trace, j: int) -> bool {
    l.looping(z, j) && live(z, 0) && live(z, 5) && live(z, 6) && sums(z).accurate(l, j)
}

proof fn next(v: Visit, s: Sums, w: Float) -> (n: Sums)
    requires
        v.ok(),
        s.accurate(v.l, v.j),
        w == weight(v.score(), s.peak, w.bits),
        factor(v.score(), s.peak, w.bits),
        exponential(v.arch(), v.score(), s.peak, w.bits),
    ensures
        n.accurate(v.l, v.j + 1),
        n.peak == s.peak,
        fma(v, s, w.bits).allows(n.num.bits),
        super::accumulator::plus(v, s, w.bits).allows(n.mass.bits),
        forall|u: int| #[trigger] fma(v, s, w.bits).allows(u) ==> u == n.num.bits,
        forall|u: int| #[trigger]
            super::accumulator::plus(v, s, w.bits).allows(u) ==> u == n.mass.bits,
        n.num.ideal == s.num.ideal.add(w.ideal.mul(pt(val(v.r().value(v.j))))),
        n.mass.ideal == s.mass.ideal.add(w.ideal),
{
    valid(v);
    let x = v.l.x();
    let j = v.j;
    let i = j - x.lo();
    let a = v.arch();
    limits(v.l, j, s);
    samples_at(&v.l.g.s, v.l.k, v.r(), j);
    let num = rounded::accumulate(a, w, v.r().value(j), s.num, i);
    let mass = rounded::add(a, s.mass, w, rounded::drift(i), 1real / 896real);
    let n = Sums { peak: s.peak, num, mass };
    assert(mass.tracks(rounded::drift(i + 1)));
    let xs = v.r().data();
    assert(xs.active[j] && xs.scores[j] == v.score().ideal && xs.values[j] == pt(
        val(v.r().value(j)),
    ));
    assert(n.num.ideal == x.fold(j + 1).numerator && n.mass.ideal == x.fold(j + 1).mass);
    assert forall|u: int| #[trigger] fma(v, s, w.bits).allows(u) implies u == n.num.bits by {
        assert(fma_rn_f32(a, w.bits, v.r().value(j), s.num.bits).allows(u));
    }
    assert forall|u: int| #[trigger] super::accumulator::plus(v, s, w.bits).allows(u) implies u
        == n.mass.bits by {
        assert(set![mass.bits].contains(u));
    }
    residual(v, s, w.bits, n);
    n
}

pub open spec fn term(v: Visit, z: Trace) -> bool {
    let m = sums(z).peak;
    let w = word_at(z, 11);
    &&& running(v.l, z, v.j) && v.component(z) && live(z, 11) && z.st.pc == 113
    &&& value(z, 11) == weight(v.score(), m, w)
    &&& factor(v.score(), m, w)
    &&& exponential(v.arch(), v.score(), m, w)
}

proof fn evaluate(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.second,
        v.stage(z, 3),
        running(v.l, z, v.j),
    ensures
        term(v, u),
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    valid(v);
    dot(v);
    let a = key::read(v, z);
    assert(val(v.l.score(v.j)) <= val(sums(z).peak.bits));
    let u = exponentiate(v.ec(), a, 11, 7, 0);
    super::sfu::unchanged(a, u, 11, 0);
    super::sfu::unchanged(a, u, 11, 5);
    super::sfu::unchanged(a, u, 11, 6);
    super::sfu::unchanged(a, u, 11, 8);
    u
}

proof fn accumulate(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.second,
        term(v, z),
    ensures
        v.l.looping(u, v.j),
        u.st.pc == 115,
        live(u, 0),
        live(u, 5),
        live(u, 6),
        sums(u).accurate(v.l, v.j + 1),
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    let s = sums(z);
    let w = value(z, 11);
    let n = next(v, s, w);
    lemma_point(val(v.r().value(v.j)));
    let a = super::arithmetic::accumulate(v.ec(), z, 5, 11, 8);
    preserved(z, a, 5);
    assert(fma(v, s, w.bits).allows(word_at(a, 5)));
    assert(value(a, 5) == n.num);
    assert(live(a, 0) && live(a, 6) && live(a, 11));
    let u = super::arithmetic::add(v.ec(), a, 6, 11);
    preserved(a, u, 6);
    assert(super::accumulator::plus(v, s, w.bits).allows(word_at(u, 6)));
    assert(value(u, 6) == n.mass);
    assert(live(u, 0) && live(u, 5));
    assert(sums(u) == n);
    u
}

proof fn step(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.second,
        v.stage(z, 3),
        running(v.l, z, v.j),
    ensures
        running(v.l, u, v.j + 1),
        u.st.pc == 74,
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    reveal(super::passes::control);
    valid(v);
    let z = evaluate(v, z);
    let z = accumulate(v, z);
    let z = index(v.ec(), z, Op::Inc(17, 17, 1), 17, v.j + 1);
    jump(v.ec(), z, 6, 74)
}

proof fn walk(l: Work, z: Trace, j: int) -> (u: Trace)
    requires
        l.paged(),
        l.x().lo() <= j <= l.x().hi(),
        z.st.pc == 74,
        running(l, z, j),
    ensures
        running(l, u, l.x().hi()),
        u.st.pc == 117,
    decreases l.x().hi() - j,
{
    let v = Visit { l, second: true, j };
    let a = test(v, z);
    if j == l.x().hi() {
        a
    } else {
        let b = step(v, a);
        walk(l, b, j + 1)
    }
}

pub proof fn execute(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        running(l, u, l.x().hi()),
        u.st.pc == 118,
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    locations(l);
    segment(&l.g.s, l.k, l.x());
    let z = peak::execute(l);
    initialize(l, value(z, 0));
    let a = walk(l, z, l.x().lo());
    label(l.ec(), a)
}

} // verus!
