//! Decode the launch's three CTA axes and the thread's two local axes.
//! Register 7 is the global row, predicate 0 is precisely row < M.
use super::geometry::*;
use super::grid::*;
use super::index::*;
use super::op::*;
use super::plan::*;
use super::trace::*;
use crate::model_proofs::operational::core::*;

verus! {

impl Lane {
    pub open spec fn prefix(self, z: Trace) -> bool {
        let s = z.st;
        let p = self.point();
        &&& self.ec().trace_at(z)
        &&& s.pc == 9
        &&& spec_state_reg_counts_match(s, &self.g.p)
        &&& s.r[0] == Some(self.h().m)
        &&& s.r[3] == Some(p.split)
        &&& s.r[6] == Some(p.col)
        &&& s.r[7] == Some(p.row)
        &&& s.p[0] == Some(self.active())
        &&& s.mem == self.g.mem
        &&& z.ev.len() == 0 && z.iv == empty_ideal()
    }

    pub open spec fn pointers(self) -> bool {
        let q = self.plan.params();
        let c = self.ec().ctx;
        &&& c.params_u64 == self.g.base.params_u64
        &&& c.params_u64.dom().contains(0)
        &&& c.params_u64.dom().contains(1)
        &&& q == 3 ==> c.params_u64.dom().contains(2)
    }
}

pub proof fn start(l: Lane) -> (z: Trace)
    requires
        l.launched(),
    ensures
        l.ec().trace_at(z),
        z.st == l.g.init(),
        spec_state_reg_counts_match(z.st, &l.g.p),
        z.iv == empty_ideal(),
        z.ev.len() == 0,
        l.pointers(),
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    let g = l.g;
    let c = l.ec().ctx;
    coords(l);
    lemma_initial_state_well_formed(&g.p, g.mem);
    assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, 0));
    assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, 1));
    if l.plan.params() == 3 {
        assert(gen_grid::buffer_interval(&g.s, &g.l, &g.inp, g.base, 2));
    }
    initial(l.ec())
}

#[verifier::rlimit(18)]
pub proof fn prologue(l: Lane) -> (u: Trace)
    requires
        l.launched(),
    ensures
        l.prefix(u),
        l.pointers(),
        l.h().contains(l.point()),
{
    hide(super::schedule::dot);
    hide(super::schedule::join);
    reveal(Plan::code);
    coords(l);
    tile_limits(l.h());
    let ec = l.ec();
    let c = ec.ctx.coords;
    let p = l.point();
    let z = start(l);
    let z = index(ec, z, Op::Param(0, l.plan.params()), 0, l.h().m);
    let z = index(ec, z, Op::Special(1, SpecialReg::CtaIdX), 1, c.cta_x as int);
    let z = index(ec, z, Op::Special(2, SpecialReg::CtaIdY), 2, c.cta_y as int);
    let z = index(ec, z, Op::Special(3, SpecialReg::CtaIdZ), 3, p.split);
    let z = index(ec, z, Op::Special(4, SpecialReg::TidX), 4, c.tid_x as int);
    let z = index(ec, z, Op::Special(5, SpecialReg::TidY), 5, c.tid_y as int);
    let z = index(ec, z, Op::Stride(6, 1, 32, 4), 6, p.col);
    let z = index(ec, z, Op::Stride(7, 2, l.plan.height(), 5), 7, p.row);
    compare(ec, z, 0, 7, 0)
}

} // verus!
