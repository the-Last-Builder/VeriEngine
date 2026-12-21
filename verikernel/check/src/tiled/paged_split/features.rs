//! The inner loop consumes one aligned BF16 pair per iteration. A single
//! offset register indexes both vectors before the two widening loads.
use super::arithmetic::*;
use super::history::*;
use super::number::*;
use super::passes::*;
use super::tensors::*;
use super::visit::*;
use crate::tiled::tail_gemm::{grid::*, index::*, load::*, op::*, store::*, trace::*};

verus! {

impl Visit {
    pub open spec fn acc(self, z: Trace, d: int) -> bool {
        live(z, self.q().score) && value(z, self.q().score) == self.dot(d)
    }

    pub open spec fn iteration(self, z: Trace, d: int) -> bool {
        self.feature(z, d) && self.acc(z, d)
    }

    pub open spec fn before_fma(self, z: Trace, d: int) -> bool {
        let q = self.q();
        let o = self.r().operands(self.j);
        &&& self.acc(z, d)
        &&& live(z, q.x) && value(z, q.x) == raw((o.left)(d))
        &&& live(z, q.y) && value(z, q.y) == raw((o.right)(d))
    }
}

proof fn test(v: Visit, z: Trace, d: int) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, d),
        v.stage(z, 18),
        0 <= d <= 128,
    ensures
        v.iteration(u, d),
        v.keep(z, u),
        d < 128 ==> v.stage(u, 21),
        d == 128 ==> v.stage(u, 29),
{
    valid(v);
    reveal(dot_control);
    reveal(scaled);
    let q = v.q();
    let ec = v.ec();
    let w = label(ec, z);
    let w = compare(ec, w, q.more, q.d, 15);
    guard(ec, w, q.more, q.end, (v.pc() + 29) as nat, d < 128)
}

proof fn addresses(v: Visit, z: Trace, d: int) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, d),
        v.stage(z, 21),
        0 <= d < 128,
    ensures
        v.iteration(u, d),
        v.stage(u, 24),
        v.keep(z, u),
        v.l.g.reading(u, v.r().feature(0, v.j, d), v.q().left),
        v.l.g.reading(u, v.r().feature(1, v.j, d), v.q().right),
{
    valid(v);
    reveal(features);
    let q = v.q();
    let ec = v.ec();
    let r = v.r();
    let g = v.l.g;
    feature(v.l, 0, v.j, d);
    feature(v.l, 1, v.j, d);
    let w = pointer(ec, z, Op::Wide(q.delta, q.d, 2), q.delta, d * 2);
    let w = pointer(ec, w, Op::AddPtr(q.left, 7, q.delta), q.left, g.addr(r.feature(0, v.j, d)));
    pointer(ec, w, Op::AddPtr(q.right, q.keys, q.delta), q.right, g.addr(r.feature(1, v.j, d)))
}

proof fn read(v: Visit, z: Trace, d: int) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, d),
        v.stage(z, 21),
        0 <= d < 128,
    ensures
        v.feature(u, d),
        v.stage(u, 26),
        v.keep(z, u),
        v.before_fma(u, d),
{
    valid(v);
    reveal(features);
    let q = v.q();
    let g = v.l.g;
    let r = v.r();
    let x = r.feature(0, v.j, d);
    let y = r.feature(1, v.j, d);
    feature(v.l, 0, v.j, d);
    feature(v.l, 1, v.j, d);
    let w = addresses(v, z, d);
    let a = bf16(g, v.l.t, w, x, q.x, q.left);
    let u = bf16(g, v.l.t, a, y, q.y, q.right);
    assert(g.bits(x) * 65536 == (r.operands(v.j).left)(d));
    assert(g.bits(y) * 65536 == (r.operands(v.j).right)(d));
    assert forall|i: u32| i != q.x && i != q.y && live(w, i) implies #[trigger] same(w, u, i) by {
        assert(u.st.f[i as int] == w.st.f[i as int]);
        assert(u.iv.regs.get(i) == w.iv.regs.get(i));
    }
    assert(same(w, u, q.score));
    assert(same(w, u, 0));
    if v.second {
        assert(same(w, u, 5) && same(w, u, 6));
    }
    assert(u.st.f[q.x as int] == a.st.f[q.x as int]);
    assert(u.iv.regs.get(q.x) == a.iv.regs.get(q.x));
    u
}

proof fn update(v: Visit, z: Trace, d: int) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, d),
        v.stage(z, 21),
        0 <= d < 128,
    ensures
        v.iteration(u, d + 1),
        v.stage(u, 18),
        v.keep(z, u),
{
    valid(v);
    reveal(features);
    reveal(dot_control);
    let q = v.q();
    let ec = v.ec();
    let w = read(v, z, d);
    extension(v, d);
    dot(v);
    let result = v.r().operands(v.j).step(v.arch(), d, v.dot(d).bits);
    assert(result.allows(v.dot(d + 1).bits));
    let a = accumulate(ec, w, q.score, q.x, q.y);
    assert(result.allows(word_at(a, q.score)));
    assert(word_at(a, q.score) == v.dot(d + 1).bits);
    preserved(w, a, q.score);
    assert(v.keep(w, a));
    let b = index(ec, a, Op::Inc(q.d, q.d, 1), q.d, d + 1);
    jump(ec, b, q.dot, (v.pc() + 18) as nat)
}

proof fn loop_body(v: Visit, z: Trace, d: int) -> (u: Trace)
    requires
        v.ok(),
        v.iteration(z, d),
        v.stage(z, 18),
        0 <= d <= 128,
    ensures
        v.iteration(u, 128),
        v.stage(u, 29),
        v.keep(z, u),
    decreases 128 - d,
{
    let w = test(v, z, d);
    if d == 128 {
        w
    } else {
        let a = update(v, w, d);
        loop_body(v, a, d + 1)
    }
}

pub proof fn execute(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.stage(z, 3),
    ensures
        v.iteration(u, 128),
        v.stage(u, 29),
        v.keep(z, u),
{
    dot(v);
    super::setup::seeds();
    let a = keys(v, z);
    loop_body(v, a, 0)
}

} // verus!
