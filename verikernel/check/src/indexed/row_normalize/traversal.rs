//! The second counted loop has the same trip count in every lane. The
//! terminating test follows the loop backedge and leaves no pending writes.
use super::warp::*;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp;

verus! {

impl Row {
    pub open spec fn loop_head(self, l: int, n: nat, a: Run) -> bool {
        self.writing(l, n, a) && a.pc() == self.c.second_loop()
    }
}

proof fn begin(w: Warp, l: int) -> (a: Run)
    requires
        w.reduced(5),
        0 <= l < 32,
    ensures
        w.accepts(a, l, 10),
        w.r.loop_head(l, 0, a),
{
    hide(Op::line);
    hide(graph::graph);
    hide(mean::accurate);
    hide(Row::progress);
    let r = w.r;
    geometry::locate(r, l);
    resume(w, l);
    let a = refinement::compute(r, l, w.lane(l));
    let b = integer::coordinate(a, 1, TidX);
    assert(b.r(1, l));
    history::empty(r, l, b);
    b
}

proof fn header(r: Row, l: int, n: nat, a: Run) -> (b: Run)
    requires
        r.ready(),
        0 <= l < 32,
        n <= r.c.trips(),
        r.loop_head(l, n, a),
    ensures
        b.after(a, 3),
        r.writing(l, n, b),
        b.pc() == if n < r.c.trips() {
            r.c.second_loop() + 3
        } else {
            r.c.last()
        },
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(mean::accurate);
    hide(root::inverse);
    let c = r.c;
    assert(c.width == 32 * c.trips());
    let a = control::label(a, 3);
    let a = control::compare(a, 1, CmpOp::Lt, 1, 2);
    control::test(a, 1, true, 4, c.last())
}

pub open spec fn count(c: Config, n: nat) -> nat {
    10 + n * c.second_steps()
}

proof fn steps(w: Warp, l: int, n: nat) -> (a: Run)
    requires
        w.reduced(5),
        0 <= l < 32,
        n <= w.r.c.trips(),
    ensures
        w.accepts(a, l, count(w.r.c, n)),
        w.r.loop_head(l, n, a),
    decreases n,
{
    hide(Op::line);
    hide(graph::graph);
    hide(Storage::decode);
    hide(Row::history);
    hide(Row::intact);
    hide(mean::accurate);
    hide(root::inverse);
    if n == 0 {
        begin(w, l)
    } else {
        let r = w.r;
        let c = r.c;
        let k = (n - 1) as nat;
        let a = steps(w, l, k);
        let a = header(r, l, k, a);
        let a = output::stripe(r, l, k, a);
        state::advance(c, k);
        control::jump(a, 3, c.second_loop())
    }
}

pub open spec fn complete(w: Warp, l: int, a: Run) -> bool {
    let r = w.r;
    &&& w.accepts(a, l, count(r.c, r.c.trips()) + 4)
    &&& a.has(Op::Ret)
    &&& r.h.lane(r.thread(l), a.ev(), a.v())
}

pub proof fn end(w: Warp, l: int) -> (b: Run)
    requires
        w.reduced(5),
        0 <= l < 32,
    ensures
        complete(w, l, b),
{
    hide(Op::line);
    hide(graph::graph);
    hide(Row::history);
    hide(Row::intact);
    hide(mean::accurate);
    hide(root::inverse);
    hide(Grid::lane);
    let r = w.r;
    let n = r.c.trips();
    let a = steps(w, l, n);
    let a = header(r, l, n, a);
    history::finished(r, l, a);
    control::label(a, 4)
}

} // verus!
