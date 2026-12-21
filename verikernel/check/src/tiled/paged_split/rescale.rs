//! Recover the common maximum and the two split factors. Both factors stay
//! live through the numerator sum so the mass uses the same approximations.
use super::arithmetic::*;
use super::domain::*;
use super::merge_code::*;
use super::merge_load::*;
use super::number::*;
use super::ownership::*;
use super::sfu::*;
use crate::tiled::tail_gemm::{grid::*, store::*};

verus! {

pub open spec fn channel(l: Work, z: Trace, i: u32) -> bool {
    let a = l.operand(i);
    &&& live(z, i) && value(z, i) == a
    &&& abs(val(a.bits)) <= 2304real
    &&& a.ideal == l.pair().item(i as int % 2, buffer(i) as int)
}

pub open spec fn scale(l: Work, z: Trace, i: u32) -> bool {
    let x = value(z, i);
    &&& live(z, i)
    &&& x.ideal == l.pair().part(i - 7).weight(l.pair().top())
    &&& x.tracks(1real / 16000real)
    &&& 0real <= val(x.bits) <= 1real + 1real / 1048576real
}

pub open spec fn weighted(l: Work, z: Trace) -> bool {
    l.merging(z) && scale(l, z, 7) && scale(l, z, 8) && l.pair().legal()
}

pub proof fn factors(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
    ensures
        weighted(l, u),
        u.st.pc == 39,
        channel(l, u, 2),
        channel(l, u, 3),
        channel(l, u, 4),
        channel(l, u, 5),
{
    reveal(Stage::code);
    reveal(factors_code);
    let ec = l.ec();
    let z = fetch(l);
    let x = l.operand(0);
    let y = l.operand(1);
    assert(value(z, 0) == x && value(z, 1) == y) by {
        assert(live(z, 0) && live(z, 1));
    }
    literal(x.bits);
    literal(y.bits);
    assert(x.ideal == l.pair().a.peak && y.ideal == l.pair().b.peak);
    let m = maximum(ec, z, 6, 0, 1);
    preserved(z, m, 6);
    assert(live(m, 0) && live(m, 1));
    assert(value(m, 6).ideal == l.pair().top());
    let a = exponentiate(ec, m, 7, 0, 6);
    assert(scale(l, a, 7));
    assert(live(a, 1) && live(a, 6));
    assert(value(a, 1) == y);
    assert(value(a, 6) == value(m, 6));
    assert(value(a, 6) == raw(word_at(a, 6)));
    let u = exponentiate(ec, a, 8, 1, 6);
    assert(value(u, 8).ideal == l.pair().b.weight(l.pair().top()));
    assert(value(u, 8).tracks(1real / 16000real));
    assert(scale(l, u, 8));
    super::sfu::unchanged(a, u, 8, 7);
    assert(scale(l, u, 7));
    assert(l.merging(u));
    assert forall|i: u32| 2 <= i < 6 implies #[trigger] channel(l, u, i) by {
        assert(live(z, i));
        assert(live(m, i));
        assert(value(m, i) == l.operand(i));
        assert(live(a, i));
        assert(live(u, i));
    }
    u
}

} // verus!
