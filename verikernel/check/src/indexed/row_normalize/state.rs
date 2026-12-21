//! Preserved parameter registers and row coordinates. A resumed lane
//! starts a new ordinary path after a collective.
use super::super::float::*;
use super::*;

verus! {

impl Row {
    pub open spec fn registers(self, l: int, a: Run) -> bool {
        let h = self.h;
        &&& a.lines() == h.lines() && a.ctx() == h.contexts()[self.thread(l)]
        &&& spec_state_reg_counts_match(a.s(), &h.p)
        &&& a.r(0, self.i) && a.r(2, self.width())
        &&& address::base(h, a, 0) && address::base(h, a, 1)
        &&& address::base(h, a, 2) && (self.c.add ==> address::base(h, a, 3))
    }

    pub open spec fn clean(self, l: int, a: Run) -> bool {
        self.registers(l, a) && lane::clean(self.h, self.thread(l), a)
    }

    pub open spec fn first(self, l: int, n: nat, a: Run) -> bool {
        let c = self.c;
        &&& self.clean(l, a) && a.valid() && a.src == trace::initial(self.h, self.thread(l))
        &&& a.pc() == c.first_loop() && a.r(1, l + 32 * n)
        &&& a.n == c.first_loop() + n * c.first_steps()
        &&& accumulated(self, l, n, a)
    }
}

pub open spec fn accumulated(r: Row, l: int, n: nat, a: Run) -> bool {
    &&& operand(a, 0)
    &&& exact_at(a, 0) == Cut::point(r.stripe(l, n))
    &&& accumulation::lane(r, l, n, a.bits(0))
}

pub open spec fn observed(a: Run, k: u32, x: real) -> bool {
    operand(a, k) && exact_at(a, k) == Cut::point(x) && rounded(a.bits(k), x)
}

pub proof fn full(r: Row, l: int, a: Run)
    requires
        r.ready(),
        r.registers(l, a),
    ensures
        a.s().p.len() >= 2,
        a.s().h.len() >= 1,
        a.s().r.len() >= 5,
        a.s().rd.len() >= if r.c.add {
            10int
        } else {
            7int
        },
        a.s().f.len() >= if r.c.add {
            9int
        } else {
            7int
        },
{
    hide(Op::line);
    hide(graph::graph);
}

pub proof fn advance(c: Config, n: nat)
    ensures
        c.first_loop() + n * c.first_steps() + c.first_steps() == c.first_loop() + (n + 1)
            * c.first_steps(),
        n * c.second_steps() + c.second_steps() == (n + 1) * c.second_steps(),
{
    let a = c.first_steps();
    let b = c.second_steps();
    assert(n * a + a == (n + 1) * a && n * b + b == (n + 1) * b) by (nonlinear_arith);
}

} // verus!
