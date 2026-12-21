//! The per-channel invariant measures absolute error for materialized
//! splits. The direct kernel also tracks the normalized residual.
use super::distance::*;
use super::estimate::*;
use super::number::*;
use super::ownership::*;
use super::prefix::*;
use super::rounded;
use super::row::*;
use super::sfu::*;
use super::statistics::*;
use super::visit::*;
use crate::tiled::online::*;
use crate::tiled::tail_gemm::grid::*;

verus! {

pub ghost struct Sums {
    pub peak: Float,
    pub num: Float,
    pub mass: Float,
}

impl Sums {
    pub open spec fn residual(self, l: Work, j: int) -> bool {
        let x = l.x();
        let rv = x.row.vector(l.ec().ctx.target_arch);
        !x.split ==> rv.inv(
            0,
            j,
            self.peak.bits,
            self.num.bits,
            self.mass.bits,
            l.seen(j, self.peak.bits),
        )
    }

    pub open spec fn accurate(self, l: Work, j: int) -> bool {
        let x = l.x();
        let d = rounded::drift(j - x.lo());
        &&& l.found(self.peak)
        &&& self.num.ideal == x.fold(j).numerator && self.mass.ideal == x.fold(j).mass
        &&& self.num.tracks(d) && self.mass.tracks(d)
        &&& self.residual(l, j)
    }
}

pub proof fn initialize(l: Work, m: Float)
    requires
        l.paged(),
        l.found(m),
    ensures
        (Sums { peak: m, num: raw(0), mass: raw(0) }).accurate(l, l.x().lo()),
{
    locations(l);
    super::setup::seeds();
    literal(0);
    let x = l.x();
    assert(!l.seen(x.lo(), m.bits));
    if !x.split {
        let arch = l.ec().ctx.target_arch;
        online(&l.g.s, l.k, x.row, arch);
        lemma_online_init(x.row.vector(arch), m.bits);
    }
}

proof fn small(a: Float, i: int)
    requires
        0 <= i <= 4096,
        a.tracks(rounded::drift(i)),
        bounded(a.ideal, i as real),
    ensures
        abs(val(a.bits)) <= 5000real,
{
    let x = val(a.bits);
    let e = rounded::drift(i);
    interval(a.ideal, x, e);
    enclosure(a.ideal, i as real);
    lemma_point_order(x - e, i as real);
    lemma_point_order(-(i as real), x + e);
}

pub proof fn limits(l: Work, j: int, s: Sums)
    requires
        l.paged(),
        l.x().lo() <= j <= l.x().hi(),
        s.accurate(l, j),
    ensures
        abs(val(s.num.bits)) <= 5000real,
        abs(val(s.mass.bits)) <= 5000real,
{
    locations(l);
    let x = l.x();
    segment(&l.g.s, l.k, x);
    ideal(&l.g.s, l.k, x.row);
    let a = x.row.data();
    maximum_at(a, x.lo(), x.hi());
    let m = x.peak(x.hi());
    assert(covers(a, x.lo(), j, m));
    totals(a, x.lo(), j, m);
    small(s.num, j - x.lo());
    small(s.mass, j - x.lo());
}

/// Match the actual approximate result with the operand used by the
/// normalized residual proof, including the exact unit weight at a maximum.
proof fn argument(v: Visit, m: Float, w: int)
    requires
        v.ok(),
        v.l.found(m),
        exponential(v.arch(), v.score(), m, w),
    ensures
        ({
            let e = v.score().ideal.sub(pt(val(m.bits))).exp();
            &&& Storage::F32.finite(w) && 0real <= val(w) <= 129real / 128real
            &&& val(v.score().bits) == val(m.bits) ==> val(w) == 1real
            &&& pt(val(w)).sub(e).abs().le(pt((3real / 1024real) * val(w) + 1real / 4194304real))
        }),
{
    valid(v);
    let r = v.r();
    let j = v.j;
    let a = v.arch();
    samples_at(&v.l.g.s, v.l.k, r, j);
    score_at(r, a, j);
    assert(val(v.l.score(j)) <= val(m.bits));
    let (d, t) = lemma_weight_error_at_max(a, m.bits, r.dot(j), r.score(a, j));
    let (u, h) = choose|u: int, h: int|
        sub_rn_f32(a, v.score().bits, m.bits) == ScalarResult::Finite(set![u]) && mul_rn_f32(
            a,
            u,
            0x3fb8aa3b,
        ) == ScalarResult::Finite(set![h]) && #[trigger] ex2_approx_ftz_f32(a, h).allows(w)
            && #[trigger] Storage::F32.finite(u);
    assert(set![u].contains(d));
    assert(set![h].contains(t));
    assert(ex2_approx_ftz_f32(a, t).allows(w));
}

pub open spec fn fma(v: Visit, s: Sums, w: int) -> ScalarResult {
    fma_rn_f32(v.arch(), w, v.r().value(v.j), s.num.bits)
}

pub open spec fn plus(v: Visit, s: Sums, w: int) -> ScalarResult {
    add_rn_f32(v.arch(), s.mass.bits, w)
}

pub proof fn residual(v: Visit, s: Sums, w: int, n: Sums)
    requires
        v.ok(),
        s.accurate(v.l, v.j),
        exponential(v.arch(), v.score(), s.peak, w),
        n.peak == s.peak,
        fma(v, s, w).allows(n.num.bits),
        plus(v, s, w).allows(n.mass.bits),
    ensures
        n.residual(v.l, v.j + 1),
{
    let l = v.l;
    if !l.x().split {
        valid(v);
        let j = v.j;
        let m = s.peak.bits;
        let rv = v.r().vector(v.arch());
        online(&l.g.s, l.k, v.r(), v.arch());
        argument(v, s.peak, w);
        assert(rv.active[j] && rv.dots[j] == v.r().dot(j) && rv.v_words[j] == v.r().value(j));
        assert(rv.scores[j] == l.score(j));
        lemma_online_key_step(rv, 0, j, m, s.num.bits, s.mass.bits, w, l.seen(j, m));
        assert(l.seen(j + 1, m) == (l.seen(j, m) || val(l.score(j)) == val(m))) by {
            if l.seen(j + 1, m) {
                let i = choose|i: int|
                    l.x().lo() <= i < j + 1 && val(#[trigger] l.score(i)) == val(m);
                if i < j {
                    assert(l.seen(j, m));
                }
            }
        }
    }
}

} // verus!
