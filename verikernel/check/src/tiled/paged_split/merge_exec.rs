//! The two weighted sums share a pair of SFU results. Normalize only
//! after consuming both complete, independently stored split summaries.
use super::accuracy;
use super::address::*;
use super::arithmetic::*;
use super::divide;
use super::domain::*;
use super::materialized::*;
use super::merge::*;
use super::merge_code::*;
use super::normalize;
use super::number::*;
use super::output::*;
use super::ownership::*;
use super::rescale::*;
use super::rounded;
use super::sfu;
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, store::*};

verus! {

pub open spec fn product_at(z: Trace, d: u32) -> bool {
    let y = value(z, d);
    live(z, d) && y.tracks(2304real / 16000real + 1real / 2048real) && abs(val(y.bits)) <= 2400real
}

proof fn product(l: Work, z: Trace, d: u32, r: u32) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
        weighted(l, z),
        channel(l, z, d),
        r == 7 || r == 8,
        2 <= d <= 5,
        Op::Product(d, r, d).at(l.g.lines(), z.st.pc as int),
    ensures
        l.ec().trace_at(u),
        product_at(u, d),
        written(z, u, d, value(z, r).ideal.mul(value(z, d).ideal)),
{
    let ec = l.ec();
    let y = rounded::product(ec.ctx.target_arch, value(z, r), word_at(z, d));
    let u = multiply(ec, z, d, r, d);
    assert(word_at(u, d) == y.bits);
    u
}

pub open spec fn total(l: Work, z: Trace, d: u32) -> bool {
    &&& live(z, d) && value(z, d).tracks(3real / 10real)
    &&& value(z, d).ideal == normalize::component(
        l.pair().total(),
        if d == 2 {
            0u32
        } else {
            2u32
        },
    )
}

proof fn add_pair(l: Work, z: Trace, d: u32, e: u32) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
        weighted(l, z),
        channel(l, z, d),
        channel(l, z, e),
        d == 2 && z.st.pc == 39 || d == 4 && z.st.pc == 42,
        e == d + 1,
    ensures
        weighted(l, u),
        total(l, u, d),
        u.st.pc == z.st.pc + 3,
        d == 2 && channel(l, z, 4) && channel(l, z, 5) ==> channel(l, u, 4) && channel(l, u, 5),
        d == 4 && total(l, z, 2) ==> total(l, u, 2),
{
    reveal(Stage::code);
    reveal(sums);
    let ec = l.ec();
    if d == 2 {
    } else {
    }
    let a = product(l, z, d, 7);
    preserved(z, a, d);
    let b = product(l, a, e, 8);
    preserved(a, b, e);
    let s = rounded::pair_sum(ec.ctx.target_arch, value(b, d), value(b, e));
    let u = super::arithmetic::add(ec, b, d, e);
    preserved(b, u, d);
    assert(word_at(u, d) == s.bits);
    u
}

proof fn normalize(l: Work, z: Trace) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
        weighted(l, z),
        total(l, z, 2),
        total(l, z, 4),
        z.st.pc == 45,
    ensures
        l.ec().trace_at(u),
        u.st.pc == 47,
        l.g.reads(u.ev),
        l.base(u, 3),
        u.st.r[7] == Some(l.t),
        spec_state_reg_counts_match(u.st, &l.g.p),
        live(u, 2),
        u.iv.regs.get(2) == Some(value(u, 2).ideal),
        l.precise(3, value(u, 2)),
{
    reveal(Stage::code);
    reveal(normalize_code);
    let ec = l.ec();
    let n = value(z, 2);
    let d = value(z, 4);
    let p = l.pair().total();
    stable(l.pair());
    divide::inputs(n, d, p);
    divide::reciprocal(ec.ctx.target_arch, n.bits, d.bits);
    let u = sfu::normalize(ec, z, 2, 4);
    divide::result(ec.ctx.target_arch, n, d, p, word_at(u, 4), word_at(u, 2));
    accuracy::precision();
    u
}

pub proof fn execute(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
        contract(&l.g.s),
    ensures
        l.g.finished(l.t, u),
{
    reveal(Stage::code);
    reveal(normalize_code);
    let z = factors(l);
    let z = add_pair(l, z, 2, 3);
    let z = add_pair(l, z, 4, 5);
    let z = normalize(l, z);
    writes(l);
    destination(l, 3);
    acceptable(l, 3, value(z, 2));
    let z = address(l.ec(), z, 10, 3, 7, 4);
    let u = one(l.g, l.t, z, l.value(), 10, 2);
    finish(l.g, l.t, u);
    u
}

} // verus!
